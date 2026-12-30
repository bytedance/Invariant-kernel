# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Qwen3.8 complete QSA and GDN projection adapters for HF/FSDP.

All official split input-projection Parameters remain separate and retain
their checkpoint shapes.  The QSA module replaces the Transformers eager body
with the pinned vLLM pre-indexer, score/top-k/ordered expansion and sparse
attention arithmetic through a contiguous-KV frontend.  GDN retains its HF
body.  Both use ordinary DeepGEMM for separate input projections, while the
official ``o_proj.weight`` and ``out_proj.weight`` Parameters remain single
contiguous ``[2560, 6144]`` tensors and use the narrow four-leaf DeepGEMM.

The QSA custom autograd boundary rebuilds the native HF VJP using the actual
forward's selected token IDs, without rerunning the discrete indexer.
Activation checkpointing separately re-enters the installed invariant forward.
Installation must happen before FSDP wrapping.

This remains a naked-HF candidate until the complete FSDP lifecycle is gated.
"""

from __future__ import annotations

from contextlib import contextmanager
from types import MethodType
from typing import Any

import torch

from invariant_kernel.kernels.qwen38.spec import (
    ALL_QWEN4_SPECS,
    QWEN38_FLASH_NEXT_SPEC,
    Qwen4ModelSpec,
    resolve_qwen4_spec,
    resolve_qwen4_spec_from_dims,
)

from ..controlled_linear import can_fuse_multi_linears, run_fused_multi_linears


class _FusedMultiFp8Linear(torch.autograd.Function):
    """Run N split 0-ULP FP8 projections sharing one 1x128 quantized ``x`` + STE BF16 backward."""

    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        x_fp8: torch.Tensor,
        x_scale: torch.Tensor,
        *weights: torch.Tensor,
    ):
        from invariant_kernel.kernels.common.fp8.linear import (
            sm100_fp8_linear_forward_prequant,
        )
        from invariant_kernel.kernels.common.fp8.quant import (
            fp8_quantize_weight_128x128,
        )

        ctx.set_materialize_grads(False)
        shape = hidden_states.shape
        flat = hidden_states.reshape(-1, shape[-1]).contiguous()
        ctx.save_for_backward(flat, *weights)
        ctx.input_shape = shape
        outputs = []
        for weight in weights:
            w_fp8, w_scale = fp8_quantize_weight_128x128(
                weight,
                use_ue8m0=True,
                round_bf16=True,
                transform_for_deepgemm=True,
            )
            out = sm100_fp8_linear_forward_prequant(x_fp8, x_scale, w_fp8, w_scale)
            outputs.append(out.view(*shape[:-1], out.shape[-1]))
        return tuple(outputs)

    @staticmethod
    def backward(ctx, *grad_outputs: torch.Tensor | None):
        flat, *weights = ctx.saved_tensors
        needs_x = ctx.needs_input_grad[0]
        needs_ws = ctx.needs_input_grad[3:]
        x_bf16 = flat if flat.dtype is torch.bfloat16 else flat.to(torch.bfloat16)
        dx: torch.Tensor | None = None
        dws: list[torch.Tensor | None] = []
        for grad_out, weight, need_w in zip(grad_outputs, weights, needs_ws, strict=True):
            if grad_out is None:
                dws.append(None)
                continue
            flat_g = grad_out.reshape(-1, grad_out.shape[-1])
            if flat_g.dtype is not torch.bfloat16 or not flat_g.is_contiguous():
                flat_g = flat_g.to(torch.bfloat16).contiguous()
            if needs_x:
                w_bf16 = (
                    weight
                    if weight.dtype is torch.bfloat16 and weight.device == flat_g.device
                    else weight.to(device=flat_g.device, dtype=torch.bfloat16)
                )
                if dx is None:
                    dx = torch.mm(flat_g, w_bf16)
                else:
                    torch.addmm(dx, flat_g, w_bf16, out=dx)
            if need_w:
                dw = torch.mm(flat_g.t(), x_bf16)
                if weight.dtype is not torch.bfloat16:
                    dw = dw.to(weight.dtype)
                dws.append(dw)
            else:
                dws.append(None)
        dx_out: torch.Tensor | None = None
        if needs_x and dx is not None:
            dx_out = dx.view(ctx.input_shape)
            if dx_out.dtype is not flat.dtype:
                dx_out = dx_out.to(flat.dtype)
        return (dx_out, None, None, *dws)


def _can_use_multi_fp8_input_proj(linears: tuple[torch.nn.Module, ...]) -> bool:
    if not linears:
        return False
    if not can_fuse_multi_linears(
        linears,
        expected_forward_func=_fp8_attention_projection_forward,
        required_attr="_qwen38_direct_backward",
    ):
        return False
    return all(bool(getattr(lin, "_qwen38_fp8_use_ue8m0", True)) for lin in linears)


def _can_use_multi_input_proj(linears: tuple[torch.nn.Module, ...]) -> bool:
    return can_fuse_multi_linears(
        linears,
        expected_forward_func=_attention_projection_forward,
        required_attr="_qwen38_direct_backward",
    ) or _can_use_multi_fp8_input_proj(linears)


def _run_multi_input_projections(
    hidden_states: torch.Tensor,
    linears: tuple[torch.nn.Module, ...],
    *,
    prequant_x: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, ...]:
    if hidden_states.is_cuda and _can_use_multi_fp8_input_proj(linears):
        from invariant_kernel.kernels.common.fp8.linear import (
            sm100_fp8_linear_forward_prequant,
        )
        from invariant_kernel.kernels.common.fp8.quant import (
            fp8_quantize_act_1x128,
            fp8_quantize_weight_128x128,
        )

        shape = hidden_states.shape
        if prequant_x is None:
            flat = hidden_states.reshape(-1, shape[-1]).contiguous()
            with torch.no_grad():
                x_fp8, x_scale = fp8_quantize_act_1x128(
                    flat, use_ue8m0=True, pack_ue8m0=True
                )
        else:
            x_fp8, x_scale = prequant_x

        if torch.is_grad_enabled() and (
            hidden_states.requires_grad
            or any(lin.weight.requires_grad for lin in linears)
        ):
            return _FusedMultiFp8Linear.apply(
                hidden_states, x_fp8, x_scale, *(lin.weight for lin in linears)
            )

        outputs = []
        for lin in linears:
            w_fp8, w_scale = fp8_quantize_weight_128x128(
                lin.weight,
                use_ue8m0=True,
                round_bf16=True,
                transform_for_deepgemm=True,
            )
            out = sm100_fp8_linear_forward_prequant(x_fp8, x_scale, w_fp8, w_scale)
            outputs.append(out.view(*shape[:-1], out.shape[-1]))
        return tuple(outputs)

    from invariant_kernel.kernels.qwen38.linear import qwen38_bf16_linear_forward

    return run_fused_multi_linears(
        hidden_states,
        linears,
        forward_fn=qwen38_bf16_linear_forward,
        expected_forward_func=_attention_projection_forward,
        required_attr="_qwen38_direct_backward",
    )


_QSA_CLASS = "Qwen4ExpTextAttention"
_GDN_CLASS = "Qwen4ExpTextGatedDeltaNet"
_O_WEIGHT_SHAPE = (2560, 6144)
_ALLOWED_HIDDEN_SIZES: frozenset[int] = frozenset(
    s.hidden_size for s in ALL_QWEN4_SPECS
)


def _o_weight_shape(spec: Qwen4ModelSpec) -> tuple[int, int]:
    return (spec.hidden_size, spec.linear.attn_total_width)


def _qsa_input_projections(spec: Qwen4ModelSpec) -> tuple[tuple[str, tuple[int, int]], ...]:
    h = spec.hidden_size
    return (
        ("indexer.index_qk_proj", (spec.qsa.index_q_width + spec.qsa.index_head_dim, h)),
        ("q_proj", (spec.qsa.q_gate_width, h)),
        ("k_proj", (spec.qsa.kv_width, h)),
        ("v_proj", (spec.qsa.kv_width, h)),
    )


def _gdn_input_projections(spec: Qwen4ModelSpec) -> tuple[tuple[str, tuple[int, int]], ...]:
    h = spec.hidden_size
    qkv_dim = (
        spec.gdn_key_heads * spec.gdn_head_dim * 2
        + spec.gdn_value_heads * spec.gdn_head_dim
    )
    z_dim = spec.gdn_value_heads * spec.gdn_head_dim
    return (
        ("in_proj_qkv", (qkv_dim, h)),
        ("in_proj_z", (z_dim, h)),
        ("in_proj_b", (spec.gdn_value_heads, h)),
        ("in_proj_a", (spec.gdn_value_heads, h)),
    )


def _resolve_model_spec(
    model: torch.nn.Module,
    spec: Qwen4ModelSpec | None,
) -> Qwen4ModelSpec:
    if spec is not None:
        return spec
    try:
        return resolve_qwen4_spec(model)
    except ValueError:
        pass
    for module in model.modules():
        cls_name = module.__class__.__name__
        if cls_name == _QSA_CLASS and hasattr(module, "o_proj"):
            w = getattr(module.o_proj, "weight", None)
            if isinstance(w, torch.Tensor) and w.ndim == 2:
                try:
                    return resolve_qwen4_spec_from_dims(int(w.shape[0]))
                except ValueError:
                    pass
        elif cls_name == _GDN_CLASS and hasattr(module, "out_proj"):
            w = getattr(module.out_proj, "weight", None)
            if isinstance(w, torch.Tensor) and w.ndim == 2:
                try:
                    return resolve_qwen4_spec_from_dims(int(w.shape[0]))
                except ValueError:
                    pass
    return QWEN38_FLASH_NEXT_SPEC


@contextmanager
def _qsa_original_projection_forwards(module: torch.nn.Module):
    """Restore canonical HF Linear forwards only while replaying the VJP."""

    linears = (
        module.indexer.index_qk_proj,
        module.q_proj,
        module.k_proj,
        module.v_proj,
        module.o_proj,
    )
    active = tuple(linear.forward for linear in linears)
    originals = (
        linears[0]._qwen38_original_projection_forward,
        linears[1]._qwen38_original_projection_forward,
        linears[2]._qwen38_original_projection_forward,
        linears[3]._qwen38_original_projection_forward,
        linears[4]._qwen38_original_o_projection_forward,
    )
    try:
        for linear, original in zip(linears, originals, strict=True):
            linear.forward = original
        yield
    finally:
        for linear, forward in zip(linears, active, strict=True):
            linear.forward = forward


def _linear_vjp(ctx, grad_output):
    from torch.nn.utils.stateless import _reparametrize_module

    hidden_states, weight = ctx.saved_tensors
    needs_hidden, needs_weight = ctx.needs_input_grad[:2]
    if getattr(ctx.linear, "_qwen38_direct_backward", False):
        flat_grad = grad_output.reshape(-1, grad_output.shape[-1])
        w_compute = weight.to(flat_grad.dtype)
        dx = (flat_grad @ w_compute).reshape_as(hidden_states) if needs_hidden else None
        dw = (
            (flat_grad.T @ hidden_states.reshape(-1, hidden_states.shape[-1])).to(weight.dtype)
            if needs_weight
            else None
        )
        return dx, dw, None
    with torch.enable_grad():
        hidden_leaf = hidden_states.detach().requires_grad_(needs_hidden)
        weight_leaf = weight.detach().requires_grad_(needs_weight)
        with _reparametrize_module(
            ctx.linear,
            {"weight": weight_leaf},
            tie_weights=False,
            strict=False,
        ):
            reference = ctx.original_forward(hidden_leaf)
        differentiable = [
            leaf for leaf in (hidden_leaf, weight_leaf) if leaf.requires_grad
        ]
        computed = torch.autograd.grad(
            reference,
            differentiable,
            grad_output,
            allow_unused=True,
        )
    iterator = iter(computed)
    gradients = []
    for value, need in (
        (hidden_states, needs_hidden),
        (weight, needs_weight),
    ):
        gradient = next(iterator) if need else None
        gradients.append(None if gradient is None else gradient.to(value.dtype))
    return (*gradients, None)


class _AttentionProjection(torch.autograd.Function):
    """Ordinary DeepGEMM forward with the untouched HF Linear VJP graph."""

    @staticmethod
    def forward(ctx, hidden_states, weight, linear):
        from invariant_kernel.kernels.qwen38.linear import (
            qwen38_bf16_linear_forward,
        )

        shape = hidden_states.shape
        flat = hidden_states.reshape(-1, shape[-1]).contiguous()
        ctx.save_for_backward(hidden_states, weight)
        ctx.linear = linear
        ctx.original_forward = linear._qwen38_original_projection_forward
        wire_weight = (
            weight
            if weight.dtype is torch.bfloat16 and weight.is_contiguous()
            else weight.to(dtype=torch.bfloat16).contiguous()
        )
        output = qwen38_bf16_linear_forward(flat, wire_weight)
        return output.view(*shape[:-1], output.shape[-1])

    @staticmethod
    def backward(ctx, grad_output):
        return _linear_vjp(ctx, grad_output)


def _run_bf16_o_projection(
    hidden_states: torch.Tensor,
    wire_weight: torch.Tensor,
    tp_size: int,
) -> torch.Tensor:
    if tp_size == 1 and tuple(wire_weight.shape) == (2048, 4096):
        from invariant_kernel.kernels.qwen38.linear import qwen38_bf16_linear_forward

        shape = hidden_states.shape
        flat = hidden_states.reshape(-1, shape[-1]).contiguous()
        out = qwen38_bf16_linear_forward(flat, wire_weight)
        return out.view(*shape[:-1], out.shape[-1])
    from invariant_kernel.kernels.qwen38.linear import (
        qwen38_fsdp_attention_output_projection,
    )

    if tp_size != 4 and tuple(wire_weight.shape) == (2048, 4096):
        return qwen38_fsdp_attention_output_projection(
            hidden_states, wire_weight, tp_size=tp_size
        )
    return qwen38_fsdp_attention_output_projection(hidden_states, wire_weight)


class _AttentionOProjection(torch.autograd.Function):
    """Exact forward with the untouched HF Linear as its VJP graph."""

    @staticmethod
    def forward(ctx, hidden_states, weight, linear):
        ctx.save_for_backward(hidden_states, weight)
        ctx.linear = linear
        ctx.original_forward = linear._qwen38_original_o_projection_forward
        wire_weight = (
            weight
            if weight.dtype is torch.bfloat16 and weight.is_contiguous()
            else weight.to(dtype=torch.bfloat16).contiguous()
        )
        tp_size = int(getattr(linear, "_qwen38_o_tp_size", 4))
        return _run_bf16_o_projection(hidden_states, wire_weight, tp_size)

    @staticmethod
    def backward(ctx, grad_output):
        return _linear_vjp(ctx, grad_output)


def _qsa_selected_mask(
    selected: torch.Tensor, attention_mask: torch.Tensor
) -> torch.Tensor:
    """Translate saved logical token IDs to the original HF indexer's mask ABI."""

    batch, _, sequence, kv_length = attention_mask.shape
    selected = selected.view(batch, sequence, -1)
    selected_mask = torch.zeros(
        (batch, sequence, kv_length + 1),
        device=attention_mask.device,
        dtype=torch.bool,
    )
    # Match HF's sentinel slot: padding IDs must not overwrite selected key 0.
    scatter_indices = torch.where(selected >= 0, selected, kv_length).long()
    selected_mask.scatter_(-1, scatter_indices, True)
    selected_mask = selected_mask[..., :kv_length].unsqueeze(1)
    if attention_mask.is_floating_point():
        selected_mask = torch.where(
            selected_mask,
            attention_mask.new_zeros(()),
            torch.finfo(attention_mask.dtype).min,
        )
    return selected_mask


def _module_uses_topk_indexer_abi(module: torch.nn.Module) -> bool:
    """Return True on ``transformers>=5.26`` (PR #51202) where ``indexer.forward`` returns ``topk_indices``."""
    import sys

    owner_mod = sys.modules.get(module.__class__.__module__)
    return owner_mod is not None and hasattr(owner_mod, "build_attention_mask_from_topk")


@contextmanager
def _qsa_saved_route_indexer(
    module,
    selected,
    attention_mask,
    *,
    batch: int | None = None,
    sequence: int | None = None,
):
    """Substitute only the discrete indexer while the HF VJP graph is built.

    IDs belong to this autograd invocation and its saved-tensor hooks, never to
    persistent module state or a later forward. Restore the instance's original
    method binding even if HF graph construction fails.
    """

    if _module_uses_topk_indexer_abi(module):
        if batch is None or sequence is None:
            batch, _, sequence, _ = attention_mask.shape
        # PR #51202: Qwen4ExpTextAttention passes indexer output directly to
        # build_attention_mask_from_topk(topk_indices=..., kv_length=...).
        saved_result = selected.view(batch, sequence, -1).to(dtype=torch.int32)
    else:
        saved_result = _qsa_selected_mask(selected, attention_mask)
    indexer = module.indexer
    had_instance_forward = "forward" in indexer.__dict__
    original_forward = indexer.forward
    try:
        indexer.forward = lambda *args, **kwargs: saved_result
        yield
    finally:
        if had_instance_forward:
            indexer.forward = original_forward
        else:
            del indexer.forward


class _QsaAttention(torch.autograd.Function):
    """Invariant QSA forward with native HF VJP on the same selected tokens."""

    @staticmethod
    def forward(
        ctx,
        hidden_states,
        cos,
        sin,
        attention_mask,
        module,
        kwargs,
        packed_rows,
        *parameters,
    ):
        extra = {"_packed_rows": packed_rows} if packed_rows is not None else {}
        output, selected = _qsa_contiguous_forward(
            module,
            hidden_states,
            (cos, sin),
            attention_mask,
            return_selected=True,
            **extra,
        )
        ctx.save_for_backward(
            hidden_states,
            cos,
            sin,
            attention_mask,
            selected,
            *parameters,
        )
        ctx.module = module
        ctx.kwargs = kwargs
        ctx.packed_rows = packed_rows
        return output

    @staticmethod
    def backward(ctx, grad_output):
        from torch.nn.utils.stateless import _reparametrize_module

        saved = ctx.saved_tensors
        hidden_states, cos, sin, attention_mask, selected = saved[:5]
        parameters = saved[5:]
        uses_topk_abi = _module_uses_topk_indexer_abi(ctx.module)
        batch_size, seq_len = int(hidden_states.shape[0]), int(hidden_states.shape[1])
        if ctx.packed_rows is not None:
            _, qpos, reqs, starts, _ = _qsa_packed_metadata(
                ctx.packed_rows, hidden_states.device
            )
            if selected.numel() > 0 and starts.numel() > 1:
                row_starts = starts.index_select(0, reqs.long()).to(dtype=selected.dtype)[:, None]
                selected = torch.where(selected >= 0, selected + row_starts, selected)
            if not uses_topk_abi:
                attention_mask = (
                    (reqs[:, None] == reqs[None, :]) & (qpos[:, None] >= qpos[None, :])
                )[None, None]
        elif not uses_topk_abi and (attention_mask is None or attention_mask.ndim == 2):
            # The legacy (<5.26) HF VJP consumes a dense 4D causal mask. Build it
            # only for this backward invocation; forward retains padding only.
            import inspect
            from transformers.masking_utils import create_causal_mask

            mask_params = inspect.signature(create_causal_mask).parameters
            mask_kwargs: dict[str, Any] = {
                "config": ctx.module.config,
                "inputs_embeds": hidden_states,
                "attention_mask": attention_mask,
                "allow_is_causal_skip": False,
            }
            if "cache" in mask_params:
                mask_kwargs["cache"] = None
            else:
                mask_kwargs["past_key_values"] = None
            attention_mask = create_causal_mask(**mask_kwargs)
        needs_hidden = ctx.needs_input_grad[0]
        parameter_needs = ctx.needs_input_grad[7:]
        with torch.enable_grad():
            hidden_leaf = hidden_states.detach().requires_grad_(needs_hidden)
            parameter_leaves = tuple(
                parameter.detach().requires_grad_(need)
                for parameter, need in zip(parameters, parameter_needs, strict=True)
            )
            replacements = dict(
                zip(
                    ctx.module._qwen38_qsa_parameter_names,
                    parameter_leaves,
                    strict=True,
                )
            )
            import inspect

            orig_qsa_params = inspect.signature(
                ctx.module._qwen38_original_qsa_forward
            ).parameters
            cache_kw = {"cache": None} if "cache" in orig_qsa_params else {"past_key_values": None}
            with (
                _reparametrize_module(
                    ctx.module,
                    replacements,
                    tie_weights=False,
                    strict=False,
                ),
                _qsa_original_projection_forwards(ctx.module),
                _qsa_saved_route_indexer(
                    ctx.module,
                    selected,
                    attention_mask,
                    batch=batch_size,
                    sequence=seq_len,
                ),
            ):
                reference = ctx.module._qwen38_original_qsa_forward(
                    hidden_leaf,
                    position_embeddings=(cos, sin),
                    attention_mask=attention_mask,
                    **cache_kw,
                    **ctx.kwargs,
                )[0]
            differentiable = []
            if needs_hidden:
                differentiable.append(hidden_leaf)
            differentiable.extend(
                parameter
                for parameter, need in zip(
                    parameter_leaves, parameter_needs, strict=True
                )
                if need
            )
            computed = torch.autograd.grad(
                reference,
                differentiable,
                grad_output,
                allow_unused=True,
            )
        iterator = iter(computed)
        hidden_gradient = next(iterator) if needs_hidden else None
        parameter_gradients = []
        for parameter, need in zip(parameters, parameter_needs, strict=True):
            gradient = next(iterator) if need else None
            parameter_gradients.append(
                None if gradient is None else gradient.to(parameter.dtype)
            )
        return (
            hidden_gradient,
            None,
            None,
            None,
            None,
            None,
            None,
            *parameter_gradients,
        )


def _attention_projection_forward(self, hidden_states):
    from invariant_kernel.kernels.qwen38.linear import (
        qwen38_bf16_linear_forward,
    )

    if torch.is_grad_enabled() and (
        hidden_states.requires_grad or self.weight.requires_grad
    ):
        return _AttentionProjection.apply(hidden_states, self.weight, self)
    shape = hidden_states.shape
    flat = hidden_states.reshape(-1, shape[-1]).contiguous()
    wire_weight = (
        self.weight
        if self.weight.dtype is torch.bfloat16 and self.weight.is_contiguous()
        else self.weight.to(dtype=torch.bfloat16).contiguous()
    )
    output = qwen38_bf16_linear_forward(flat, wire_weight)
    return output.view(*shape[:-1], output.shape[-1])


def _attention_o_projection_forward(self, hidden_states):
    if torch.is_grad_enabled() and (
        hidden_states.requires_grad or self.weight.requires_grad
    ):
        return _AttentionOProjection.apply(hidden_states, self.weight, self)
    wire_weight = (
        self.weight
        if self.weight.dtype is torch.bfloat16 and self.weight.is_contiguous()
        else self.weight.to(dtype=torch.bfloat16).contiguous()
    )
    tp_size = int(getattr(self, "_qwen38_o_tp_size", 4))
    return _run_bf16_o_projection(hidden_states, wire_weight, tp_size)


def _fp8_attention_projection_forward(self, hidden_states):
    from invariant_kernel.kernels.common.fp8.linear import (
        sm100_fp8_linear_autograd,
    )

    return sm100_fp8_linear_autograd(
        hidden_states,
        self.weight,
        use_ue8m0=bool(getattr(self, "_qwen38_fp8_use_ue8m0", True)),
    )


def _fp8_attention_o_projection_forward(self, hidden_states):
    from invariant_kernel.kernels.qwen38.linear_fp8 import (
        qwen38_fp8_fsdp_o_projection_autograd,
    )

    return qwen38_fp8_fsdp_o_projection_autograd(
        hidden_states,
        self.weight,
        tp_size=int(getattr(self, "_qwen38_fp8_tp_size", 4)),
        use_ue8m0=bool(getattr(self, "_qwen38_fp8_use_ue8m0", True)),
    )


def _gdn_right_padded_lengths(
    attention_mask: torch.Tensor | None,
    batch: int,
    tokens: int,
) -> list[int]:
    """Validate the dense/right-padded F contract used by the shared GDN."""

    if attention_mask is None:
        return [tokens] * batch
    if attention_mask.ndim != 2 or tuple(attention_mask.shape) != (batch, tokens):
        raise RuntimeError(
            "Qwen3.8 invariant GDN accepts only a dense 2D right-padding mask"
        )
    mask = attention_mask.to(dtype=torch.bool)
    lengths = [int(value) for value in mask.sum(-1).cpu().tolist()]
    columns = torch.arange(tokens, device=mask.device)[None, :]
    canonical = columns < torch.tensor(lengths, device=mask.device)[:, None]
    if not torch.equal(mask, canonical):
        raise RuntimeError(
            "Qwen3.8 invariant GDN rejects left padding, holes, and packed resets"
        )
    return lengths


class _GdnSigmoidNorm(torch.autograd.Function):
    """Rollout's pinned sigmoid RMSNorm forward with the native eager VJP."""

    @staticmethod
    def forward(ctx, hidden_states, gate, weight, eps):
        from invariant_kernel.kernels.gdn.batch_invariant import (
            pin_gdn_rmsnorm_rows_per_block,
        )
        from vllm.third_party.flash_linear_attention.ops.layernorm_guard import (
            rmsnorm_fn,
        )

        if not pin_gdn_rmsnorm_rows_per_block():
            raise RuntimeError("failed to pin Qwen3.8 GDN RMSNorm row geometry")
        output = rmsnorm_fn(
            hidden_states,
            weight.contiguous(),
            None,
            z=gate,
            eps=float(eps),
            group_size=None,
            norm_before_gate=True,
            activation="sigmoid",
        )
        ctx.save_for_backward(hidden_states, gate, weight)
        ctx.eps = float(eps)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        from .native_backward import native_sigmoid_norm_vjp

        return (*native_sigmoid_norm_vjp(*ctx.saved_tensors, grad_output,
                                          ctx.eps, ctx.needs_input_grad[:3]), None)


def _gdn_sigmoid_norm_forward(self, hidden_states, gate=None):
    if gate is None:
        raise RuntimeError("Qwen3.8 GDN gated norm requires a gate tensor")
    if getattr(self, "activation", None) != "sigmoid":
        raise RuntimeError("Qwen3.8 GDN gated norm requires sigmoid activation")
    eps = float(getattr(self, "eps", getattr(self, "variance_epsilon", 1e-6)))
    return _GdnSigmoidNorm.apply(hidden_states, gate, self.weight, eps)


def _gdn_attention_forward(
    self,
    hidden_states: torch.Tensor,
    cache_params: Any | None = None,
    attention_mask: torch.Tensor | None = None,
    **kwargs: Any,
) -> torch.Tensor:
    """Run Q38 HF/FSDP through the same conv/core arithmetic as rollout."""

    if cache_params is not None:
        raise RuntimeError(
            "Qwen3.8 invariant HF/FSDP GDN is stateless; rollout owns decode state"
        )
    rows_arg = kwargs.pop('_qwen38_rows', None)
    unsupported = {
        name: value
        for name, value in kwargs.items()
        if value is not None and value is not False
    }
    if unsupported:
        raise RuntimeError(
            "Qwen3.8 invariant GDN received unsupported forward options: "
            + ", ".join(sorted(unsupported))
        )

    from invariant_kernel.kernels.gdn.ops import (
        gdn_native_chunk_synced_mixed,
    )

    from .row_metadata import rows_for_layer
    from ..qwen3_5.native_backward import gdn_native_conv_fla_backward as gdn_native_conv

    rows = rows_for_layer(hidden_states, attention_mask, {'_qwen38_rows': rows_arg},
                          validator=_gdn_right_padded_lengths)
    if any(length <= 0 for length in rows.lengths):
        raise RuntimeError("Qwen3.8 invariant GDN does not accept empty rows")
    valid = rows.pack(hidden_states)
    hk = int(getattr(self, "num_k_heads", 16))
    default_hv = int(self.in_proj_a.weight.shape[0]) if hasattr(self, "in_proj_a") else 48
    hv = int(getattr(self, "num_v_heads", default_hv))
    qkv_all, z_raw, b_all, a_all = _run_multi_input_projections(
        valid, (self.in_proj_qkv, self.in_proj_z, self.in_proj_b, self.in_proj_a)
    )
    z_all = z_raw.view(-1, hv, 128)
    cu = rows.cu_seqlens
    mixed = gdn_native_conv(
        qkv_all,
        self.conv1d.weight.squeeze(1).contiguous(),
        getattr(self.conv1d, "bias", None),
        cu_seqlens=cu,
        activation=self.activation,
    )
    core = gdn_native_chunk_synced_mixed(
        mixed,
        a_all,
        b_all,
        self.A_log,
        self.dt_bias,
        Hk=hk,
        Hv=hv,
        cu_seqlens=cu,
    )
    core = core.view(-1, hv, 128)
    gate = z_all
    normed = self.norm(core, gate).view(-1, hv * 128)
    projected = self.out_proj(normed)
    return rows.scatter(projected)


def _qsa_dense_metadata_uncached(
    attention_mask: torch.Tensor | None,
    batch: int,
    sequence: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Accept compact padding or a legacy dense causal HF mask."""

    positions = torch.arange(sequence, dtype=torch.int64, device=device)
    if attention_mask is not None and attention_mask.device != device:
        raise ValueError("Qwen3.8 QSA mask must share the hidden-state device")
    if attention_mask is None:
        sequence_lengths = torch.full((batch,), sequence, dtype=torch.int32, device=device)
    elif attention_mask.ndim == 2:
        if attention_mask.shape == (batch, sequence):
            padding = attention_mask.to(dtype=torch.bool)
        elif (
            attention_mask.shape == (batch, sequence + 1)
            and not attention_mask.is_floating_point()
            and attention_mask.dtype != torch.bool
        ):
            # transformers>=5.26 (PR #51202) create_compression_mask returns
            # cumulative valid-token counts [batch, seq + 1] starting at 0.
            increments = attention_mask[:, 1:] - attention_mask[:, :-1]
            torch._assert_async(
                torch.all(attention_mask[:, 0] == 0)
                & torch.all((increments == 0) | (increments == 1)),
                "Qwen3.8 contiguous QSA supports only stateless causal dense/right-padded compression masks",
            )
            padding = increments.to(dtype=torch.bool)
        else:
            raise ValueError("Qwen3.8 QSA padding mask requires [batch, seq] or [batch, seq + 1]")
        sequence_lengths = padding.sum(dim=-1, dtype=torch.int32)
        torch._assert_async(
            torch.all(padding == (positions[None, :] < sequence_lengths[:, None])),
            "Qwen3.8 contiguous QSA supports only causal dense/right-padded rows",
        )
    elif attention_mask.shape != (batch, 1, sequence, sequence):
        raise ValueError(
            "Qwen3.8 contiguous QSA requires [batch, seq] or [batch, 1, seq, seq] masks"
        )
    else:
        if attention_mask.dtype == torch.bool:
            allowed = attention_mask[:, 0]
        elif attention_mask.is_floating_point():
            allowed = attention_mask[:, 0] == 0
        else:
            raise ValueError("Qwen3.8 QSA mask must be boolean or floating point")
        diagonal = torch.diagonal(allowed, dim1=-2, dim2=-1)
        sequence_lengths = diagonal.sum(dim=-1, dtype=torch.int32)
        expected = (
            (positions[None, None, :] <= positions[None, :, None])
            & (positions[None, None, :] < sequence_lengths[:, None, None])
        )
        torch._assert_async(
            torch.all(allowed == expected),
            "Qwen3.8 contiguous QSA supports only causal dense/right-padded rows",
        )
    request_ids = torch.arange(batch, dtype=torch.int32, device=device)[:, None]
    query_positions = positions[None, :].expand(batch, sequence)
    # Standard HF right padding masks padded K positions, but padded query rows
    # can still see the preceding valid prefix.  Keep their request identity;
    # downstream loss masking, not attention, discards those query outputs.
    token_to_req = request_ids.expand(batch, sequence).reshape(-1).contiguous()
    sequence_starts = (
        torch.arange(batch, dtype=torch.int64, device=device) * sequence
    )
    return (
        sequence_lengths,
        query_positions.reshape(-1),
        token_to_req,
        sequence_starts,
    )


def _qsa_dense_metadata(attention_mask, batch, sequence, device):
    from .row_metadata import current_rows, _version

    rows = current_rows()
    if rows is None:
        return _qsa_dense_metadata_uncached(attention_mask, batch, sequence, device)
    if (batch, sequence) != (rows.batch, rows.tokens):
        raise RuntimeError('Qwen3.8 QSA received a different invocation shape')
    version = _version(attention_mask)
    for mask, old_version, metadata in rows.qsa_masks:
        if mask is attention_mask and old_version == version:
            return metadata
    metadata = _qsa_dense_metadata_uncached(attention_mask, batch, sequence, device)
    torch._assert_async(
        torch.all(metadata[0] == rows.cu_seqlens.diff()),
        'Qwen3.8 QSA mask differs from its invocation rows',
    )
    rows.qsa_masks.append((attention_mask, version, metadata))
    return metadata


_PACKED_QSA_SENTINEL = object()


def _qsa_packed_metadata(rows, device: torch.device):
    for mask, old_version, metadata in rows.qsa_masks:
        if mask is _PACKED_QSA_SENTINEL and old_version == device:
            return metadata
    cu_seqlens = rows.cu_seqlens.to(device=device, dtype=torch.int32).contiguous()
    sequence_lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).to(dtype=torch.int32)
    sequence_starts = cu_seqlens[:-1].to(dtype=torch.int64)
    valid_tokens = rows.valid_tokens
    physical_rows = torch.arange(valid_tokens, dtype=torch.int64, device=device)
    if valid_tokens > 0 and sequence_lengths.numel() > 0:
        req64 = torch.clamp(
            torch.searchsorted(cu_seqlens[1:].to(torch.int64), physical_rows, right=True),
            0,
            sequence_lengths.numel() - 1,
        )
        token_to_req = req64.to(dtype=torch.int32)
        query_positions = physical_rows - sequence_starts.index_select(0, req64)
    else:
        token_to_req = torch.empty((0,), dtype=torch.int32, device=device)
        query_positions = torch.empty((0,), dtype=torch.int64, device=device)
    metadata = (
        sequence_lengths,
        query_positions,
        token_to_req,
        sequence_starts,
        cu_seqlens,
    )
    rows.qsa_masks.append((_PACKED_QSA_SENTINEL, device, metadata))
    return metadata


def _qsa_contiguous_forward(
    module: torch.nn.Module,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    attention_mask: torch.Tensor | None,
    *,
    return_selected: bool = False,
    saved_backward: bool = False,
    _packed_rows: Any | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Execute one full-head, contiguous-KV QSA body."""

    from invariant_kernel.kernels.qwen38.qsa.contiguous import (
        qwen38_qsa_contiguous_pre_indexer,
        qwen38_qsa_contiguous_qk_gate,
        qwen38_qsa_fixed_sparse_contiguous_attention,
        qwen38_qsa_select_contiguous_tokens,
    )

    expected_hidden = int(module.q_proj.weight.shape[1])
    if (
        hidden_states.ndim != 3
        or expected_hidden not in _ALLOWED_HIDDEN_SIZES
        or hidden_states.shape[-1] != expected_hidden
        or not hidden_states.is_cuda
        or hidden_states.dtype != torch.bfloat16
    ):
        raise ValueError(
            f"Qwen4 contiguous QSA requires CUDA BF16 [batch, seq, {expected_hidden}] input"
        )
    if not isinstance(position_embeddings, tuple) or len(position_embeddings) != 2:
        raise ValueError("Qwen3.8 contiguous QSA requires a (cos, sin) tuple")
    batch, sequence, _ = hidden_states.shape
    cos, sin = position_embeddings
    expected_rope = (batch, sequence, 64)
    if cos.shape != expected_rope or sin.shape != expected_rope:
        raise ValueError(
            f"Qwen3.8 contiguous QSA requires cos/sin {expected_rope}"
        )
    if (
        cos.dtype != torch.bfloat16
        or sin.dtype != torch.bfloat16
        or cos.device != hidden_states.device
        or sin.device != hidden_states.device
    ):
        raise ValueError("Qwen3.8 QSA cos/sin must be CUDA BF16 on the input device")
    if module.training and float(module.attention_dropout) != 0.0:
        raise RuntimeError("Qwen3.8 contiguous QSA does not support attention dropout")
    if saved_backward and (cos.requires_grad or sin.requires_grad):
        raise ValueError("QSA saved-context backward requires constant RoPE tables")

    if _packed_rows is not None:
        (
            sequence_lengths,
            query_positions,
            token_to_req,
            sequence_starts,
            cu_seqlens,
        ) = _qsa_packed_metadata(_packed_rows, hidden_states.device)
    else:
        (
            sequence_lengths,
            query_positions,
            token_to_req,
            sequence_starts,
        ) = _qsa_dense_metadata(
            attention_mask,
            batch,
            sequence,
            hidden_states.device,
        )
        cu_seqlens = None
    shared_prequant_x: tuple[torch.Tensor, torch.Tensor] | None = None
    qsa_fp8_all_four = _can_use_multi_fp8_input_proj(
        (module.indexer.index_qk_proj, module.q_proj, module.k_proj, module.v_proj)
    )
    # Discrete routing has no derivative; do not build its projection graph.
    with torch.no_grad():
        if qsa_fp8_all_four:
            from invariant_kernel.kernels.common.fp8.linear import (
                sm100_fp8_linear_forward_prequant,
            )
            from invariant_kernel.kernels.common.fp8.quant import (
                fp8_quantize_act_1x128,
                fp8_quantize_weight_128x128,
            )

            flat_hidden = hidden_states.reshape(-1, hidden_states.shape[-1]).contiguous()
            shared_prequant_x = fp8_quantize_act_1x128(
                flat_hidden, use_ue8m0=True, pack_ue8m0=True
            )
            idx_w_fp8, idx_w_scale = fp8_quantize_weight_128x128(
                module.indexer.index_qk_proj.weight,
                use_ue8m0=True,
                round_bf16=True,
                transform_for_deepgemm=True,
            )
            index_projected = sm100_fp8_linear_forward_prequant(
                shared_prequant_x[0],
                shared_prequant_x[1],
                idx_w_fp8,
                idx_w_scale,
            ).view(batch, sequence, -1)
        else:
            index_projected = module.indexer.index_qk_proj(hidden_states)
        projected_index_q, raw_index_k = index_projected.split((512, 128), dim=-1)
        index_q, compressed_k = qwen38_qsa_contiguous_pre_indexer(
            projected_index_q,
            raw_index_k,
            cos,
            sin,
            module.indexer.q_layernorm.weight,
            module.indexer.k_layernorm.weight,
            sequence_lengths,
            eps=float(module.indexer.q_layernorm.eps),
            cu_seqlens=cu_seqlens,
        )
        selected = qwen38_qsa_select_contiguous_tokens(
            index_q,
            compressed_k,
            token_to_req,
            query_positions,
            sequence_lengths,
        )

    q_raw, k_raw, v_raw = _run_multi_input_projections(
        hidden_states,
        (module.q_proj, module.k_proj, module.v_proj),
        prequant_x=shared_prequant_x,
    )
    q_gate_width = int(q_raw.shape[-1])
    q_width = q_gate_width // 2
    kv_width = int(k_raw.shape[-1])
    k_heads = kv_width // 256
    q_gate = q_raw.reshape(batch * sequence, q_gate_width)
    raw_k = k_raw.reshape(batch * sequence, kv_width)
    value = v_raw.reshape(batch * sequence, k_heads, 256)
    if saved_backward:
        from .qsa_backward import SavedQsaBody
        routes = selected.reshape(batch, sequence, -1)
        gated = SavedQsaBody.apply(
            q_gate.reshape(batch, sequence, q_gate_width),
            raw_k.reshape(batch, sequence, kv_width),
            value.reshape(batch, sequence, kv_width),
            cos, sin, module.q_norm.weight, module.k_norm.weight,
            routes, None, sequence_starts, sequence_lengths, token_to_req,
            float(module.q_norm.eps),
        )
        output = module.o_proj(gated)
        return (output, selected) if return_selected else output
    query, key, gate = qwen38_qsa_contiguous_qk_gate(
        q_gate,
        raw_k,
        cos.reshape(batch * sequence, 64),
        sin.reshape(batch * sequence, 64),
        module.q_norm.weight,
        module.k_norm.weight,
        eps=float(module.q_norm.eps),
    )
    attention = qwen38_qsa_fixed_sparse_contiguous_attention(
        query,
        key,
        value,
        selected,
        sequence_starts,
        sequence_lengths,
        token_to_req,
    )
    if attention.is_cuda:
        from invariant_kernel.kernels.qwen38.qsa.cute_fwd import (
            qwen38_qsa_apply_sigmoid_gate,
        )

        flat_attn = attention.reshape(batch * sequence, q_width)
        qwen38_qsa_apply_sigmoid_gate(
            flat_attn, gate.reshape(batch * sequence, q_width), out=flat_attn
        )
        gated = flat_attn.reshape(batch, sequence, q_width)
    else:
        gated = (
            attention.reshape(batch * sequence, q_width)
            * torch.sigmoid(gate.reshape(batch * sequence, q_width))
        ).reshape(batch, sequence, q_width)
    output = module.o_proj(gated)
    return (output, selected) if return_selected else output


def _qsa_attention_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    attention_mask: torch.Tensor | None,
    past_key_values: Any | None = None,
    **kwargs: Any,
) -> tuple[torch.Tensor, None]:
    if past_key_values is not None:
        raise RuntimeError(
            "Qwen3.8 HF/FSDP contiguous QSA does not accept rollout KV caches"
        )
    rows_arg = kwargs.pop('_qwen38_rows', None)
    unsupported = {
        name: value
        for name, value in kwargs.items()
        if value is not None and value is not False
    }
    if unsupported:
        raise RuntimeError(
            "Qwen3.8 contiguous QSA received unsupported forward options: "
            + ", ".join(sorted(unsupported))
        )
    from .row_metadata import current_rows, rows_for_layer

    active_rows = rows_arg if rows_arg is not None else current_rows()
    packed_rows = None
    cos, sin = position_embeddings
    work_hidden = hidden_states
    work_cos = cos
    work_sin = sin
    work_mask = attention_mask
    if active_rows is not None and getattr(active_rows, "packed", False):
        packed_rows = rows_for_layer(
            hidden_states,
            attention_mask,
            {'_qwen38_rows': active_rows},
            validator=_gdn_right_padded_lengths,
        )
        if any(length <= 0 for length in packed_rows.lengths):
            raise RuntimeError("Qwen3.8 contiguous QSA does not accept empty rows")
        work_hidden = packed_rows.pack(hidden_states).unsqueeze(0)
        work_cos = packed_rows.pack(cos).unsqueeze(0)
        work_sin = packed_rows.pack(sin).unsqueeze(0)
        work_mask = None

    parameters = tuple(
        dict(self.named_parameters())[name]
        for name in self._qwen38_qsa_parameter_names
    )
    packed_kwargs = {"_packed_rows": packed_rows} if packed_rows is not None else {}
    if torch.is_grad_enabled() and (
        work_hidden.requires_grad
        or any(parameter.requires_grad for parameter in parameters)
    ):
        from invariant_kernel.kernels.common.arch import is_sm100

        use_saved_cute = (
            is_sm100(work_hidden.device)
            and getattr(self, "_qwen38_qsa_backward", "cute") == "cute"
        )
        if use_saved_cute:
            output = _qsa_contiguous_forward(
                self,
                work_hidden,
                (work_cos, work_sin),
                work_mask,
                saved_backward=True,
                **packed_kwargs,
            )
        else:
            output = _QsaAttention.apply(
                work_hidden,
                work_cos,
                work_sin,
                work_mask,
                self,
                kwargs,
                packed_rows,
                *parameters,
            )
    else:
        output = _qsa_contiguous_forward(
            self,
            work_hidden,
            (work_cos, work_sin),
            work_mask,
            **packed_kwargs,
        )
    if packed_rows is not None:
        output = packed_rows.scatter(output.squeeze(0))
    return output, None


def _assert_o_projection(
    linear: torch.nn.Module,
    owner: str,
    expected_shape: tuple[int, int] = _O_WEIGHT_SHAPE,
) -> None:
    weight = getattr(linear, "weight", None)
    bias = getattr(linear, "bias", None)
    if not isinstance(weight, torch.nn.Parameter) or tuple(weight.shape) != expected_shape:
        observed = None if weight is None else tuple(weight.shape)
        raise RuntimeError(
            f"Qwen4 {owner} O-projection weight must be {expected_shape}, "
            f"got {observed}"
        )
    if bias is not None:
        raise RuntimeError(f"Qwen4 {owner} O-projection must not have bias")


def _resolve_child(module: torch.nn.Module, path: str) -> torch.nn.Module:
    child = module
    for name in path.split("."):
        child = getattr(child, name)
    return child


def _assert_input_projection(
    linear: torch.nn.Module,
    owner: str,
    name: str,
    expected_shape: tuple[int, int],
) -> None:
    weight = getattr(linear, "weight", None)
    bias = getattr(linear, "bias", None)
    if not isinstance(weight, torch.nn.Parameter) or tuple(weight.shape) != expected_shape:
        observed = None if weight is None else tuple(weight.shape)
        raise RuntimeError(
            f"Qwen3.8 {owner} {name} weight must be {expected_shape}, got {observed}"
        )
    if bias is not None:
        raise RuntimeError(f"Qwen3.8 {owner} {name} must not have bias")


def _is_fp8_attention_linear(
    module_name: str,
    proj_name: str,
    weight_shape: tuple[int, int],
    *,
    owner: str,
    include_gdn: bool,
) -> bool:
    """Resolve Qwen3.8 FP8 linear eligibility via ``qwen38_is_fp8_linear_name``."""
    full_name = f"{module_name}.{proj_name}" if module_name else proj_name
    parts = full_name.split(".")
    if "visual" in parts:
        return False
    canonical_parent = "self_attn" if owner == "QSA" else "linear_attn"
    if module_name.endswith("self_attn") or module_name.endswith("linear_attn"):
        query_name = full_name
    else:
        query_name = f"{canonical_parent}.{proj_name}"
    from invariant_kernel.kernels.qwen38.linear_fp8 import (
        qwen38_is_fp8_linear_name,
    )

    return bool(
        qwen38_is_fp8_linear_name(
            query_name,
            weight_shape,
            include_gdn=include_gdn,
            include_lm_head=False,
        )
    )


def install_qwen38_attention_hf_forward(
    model: torch.nn.Module,
    *,
    strict: bool = True,
    selective_checkpoint: bool = True,
    min_sequence: int = 2048,
    fp8_w8a8: bool = False,
    fp8_use_ue8m0: bool = True,
    fp8_include_gdn: bool = False,
    tp_size: int | None = None,
    spec: Qwen4ModelSpec | None = None,
) -> dict[str, int | str | bool]:
    """Install the complete QSA and GDN F-side candidates before FSDP."""

    resolved_spec = _resolve_model_spec(model, spec)
    raw_tp_size = resolved_spec.default_rollout_tp if tp_size is None else tp_size
    if isinstance(raw_tp_size, bool) or int(raw_tp_size) not in (1, 2, 4, 8):
        raise ValueError(
            f"Qwen4 attention requires tp_size in (1, 2, 4, 8), got {raw_tp_size!r}"
        )
    resolved_tp_size = int(raw_tp_size)
    expected_o_shape = _o_weight_shape(resolved_spec)
    qsa_input_projections = _qsa_input_projections(resolved_spec)
    gdn_input_projections = _gdn_input_projections(resolved_spec)

    from invariant_kernel.kernels.qwen38 import linear as qwen38_linear
    from invariant_kernel.kernels.qwen38.o_projection_cute import (
        qwen38_o_projection_cute_status,
    )
    from .qsa_config import qsa_training_config
    qsa_config = qsa_training_config(
        selective_checkpoint=selective_checkpoint,
        min_sequence=min_sequence,
    )

    # FP8 W8A8 validates via the arch-scoped FP8 DeepGEMM loader; BF16 on SM103
    # routes directly to calibrated 0-ULP QuACK/Lean while B200 stays fail-closed on DeepGEMM.
    if fp8_w8a8:
        from invariant_kernel.kernels.common.fp8.quant import _load_fp8_deep_gemm

        _load_fp8_deep_gemm()
    else:
        from invariant_kernel.kernels.common.arch import is_sm103

        if is_sm103():
            import importlib.util as _iu

            if _iu.find_spec("quack") is None:
                raise RuntimeError("Qwen3.8 BF16 projections on SM103 require quack CuTe kernels")
        else:
            qwen38_linear._load_deep_gemm()
    if resolved_tp_size > 1 or resolved_spec.slug == "qwen38":
        cute_status = qwen38_o_projection_cute_status()
        if not cute_status["available"]:
            raise RuntimeError(
                "Qwen3.8 attention F forward requires the standalone CuTe O "
                f"projection: {cute_status['error']}"
            )

    parameter_identity = tuple(
        (name, id(parameter)) for name, parameter in model.named_parameters()
    )
    counts = {_QSA_CLASS: 0, _GDN_CLASS: 0}
    input_counts = {_QSA_CLASS: 0, _GDN_CLASS: 0}
    fp8_input_counts = {_QSA_CLASS: 0, _GDN_CLASS: 0}
    fp8_o_counts = {_QSA_CLASS: 0, _GDN_CLASS: 0}
    for module_name, module in model.named_modules():
        class_name = module.__class__.__name__
        if class_name == _QSA_CLASS:
            linear = module.o_proj
            owner = "QSA"
            o_proj_name = "o_proj"
            input_projections = qsa_input_projections
        elif class_name == _GDN_CLASS:
            linear = module.out_proj
            owner = "GDN"
            o_proj_name = "out_proj"
            input_projections = gdn_input_projections
        else:
            continue
        for name, expected_shape in input_projections:
            input_linear = _resolve_child(module, name)
            _assert_input_projection(input_linear, owner, name, expected_shape)
            use_fp8_in = bool(fp8_w8a8) and _is_fp8_attention_linear(
                module_name,
                name,
                tuple(input_linear.weight.shape),
                owner=owner,
                include_gdn=fp8_include_gdn,
            )
            if not hasattr(input_linear, "_qwen38_original_projection_forward"):
                input_linear._qwen38_original_projection_forward = input_linear.forward
            input_linear.forward = MethodType(
                _fp8_attention_projection_forward
                if use_fp8_in
                else _attention_projection_forward,
                input_linear,
            )
            input_linear._qwen38_projection_owner = owner
            input_linear._qwen38_projection_name = name
            input_linear._qwen38_direct_backward = True
            input_linear._qwen38_fp8_w8a8 = bool(use_fp8_in)
            input_linear._qwen38_fp8_use_ue8m0 = bool(fp8_use_ue8m0)
            input_counts[class_name] += 1
            if use_fp8_in:
                fp8_input_counts[class_name] += 1
        _assert_o_projection(linear, owner, expected_o_shape)
        use_fp8_o = bool(fp8_w8a8) and _is_fp8_attention_linear(
            module_name,
            o_proj_name,
            tuple(linear.weight.shape),
            owner=owner,
            include_gdn=fp8_include_gdn,
        )
        if not hasattr(linear, "_qwen38_original_o_projection_forward"):
            linear._qwen38_original_o_projection_forward = linear.forward
        linear.forward = MethodType(
            _fp8_attention_o_projection_forward
            if use_fp8_o
            else _attention_o_projection_forward,
            linear,
        )
        linear._qwen38_o_projection_owner = owner
        linear._qwen38_direct_backward = True
        linear._qwen38_o_tp_size = resolved_tp_size
        linear._qwen38_fp8_w8a8 = bool(use_fp8_o)
        linear._qwen38_fp8_use_ue8m0 = bool(fp8_use_ue8m0)
        linear._qwen38_fp8_tp_size = resolved_tp_size
        if use_fp8_o:
            fp8_o_counts[class_name] += 1
        if class_name == _GDN_CLASS:
            norm = module.norm
            norm_weight = getattr(norm, "weight", None)
            if (
                not isinstance(norm_weight, torch.nn.Parameter)
                or tuple(norm_weight.shape) != (128,)
                or getattr(norm, "activation", None) != "sigmoid"
            ):
                raise RuntimeError(
                    "Qwen3.8 GDN requires a sigmoid gated RMSNorm with weight [128]"
                )
            if not hasattr(norm, "_qwen38_original_gdn_norm_forward"):
                norm._qwen38_original_gdn_norm_forward = norm.forward
                norm.forward = MethodType(_gdn_sigmoid_norm_forward, norm)
            norm._qwen38_gdn_norm_provider = "vllm_pinned_rows1_sigmoid_rmsnorm"
        if class_name == _QSA_CLASS and not hasattr(
            module, "_qwen38_original_qsa_forward"
        ):
            module._qwen38_original_qsa_forward = module.forward
            module._qwen38_qsa_parameter_names = tuple(
                name for name, _ in module.named_parameters()
            )
            module.forward = MethodType(_qsa_attention_forward, module)
        if class_name == _GDN_CLASS and not hasattr(
            module, "_qwen38_original_gdn_forward"
        ):
            module._qwen38_original_gdn_forward = module.forward
            module.forward = MethodType(_gdn_attention_forward, module)
        if class_name == _QSA_CLASS:
            module._qwen38_qsa_backward = qsa_config["backward"]
            module._qwen38_qsa_forward_provider = (
                "vllm_qsa_arithmetic_contiguous_kv_full_head"
            )
        else:
            module._qwen38_gdn_forward_provider = (
                "shared_native_conv_chunk_synced_cute_full_head"
            )
        counts[class_name] += 1

    expected_qsa = resolved_spec.num_qsa_layers
    expected_gdn = resolved_spec.num_gdn_layers
    if strict and (
        counts[_QSA_CLASS] != expected_qsa
        or counts[_GDN_CLASS] != expected_gdn
        or input_counts[_QSA_CLASS] != expected_qsa * 4
        or input_counts[_GDN_CLASS] != expected_gdn * 4
    ):
        raise RuntimeError(
            f"{resolved_spec.display_name} expected {expected_qsa}/{expected_gdn} "
            f"QSA/GDN O projections and {expected_qsa * 4}/{expected_gdn * 4} "
            "split input projections, found "
            f"{counts[_QSA_CLASS]}/{counts[_GDN_CLASS]} and "
            f"{input_counts[_QSA_CLASS]}/{input_counts[_GDN_CLASS]}"
        )
    after_identity = tuple(
        (name, id(parameter)) for name, parameter in model.named_parameters()
    )
    if parameter_identity != after_identity:
        raise RuntimeError("Qwen3.8 attention adapter changed Parameter topology")
    summary: dict[str, int | str | bool] = {
        "qsa_o_projections": counts[_QSA_CLASS],
        "gdn_o_projections": counts[_GDN_CLASS],
        "qsa_input_projections": input_counts[_QSA_CLASS],
        "gdn_input_projections": input_counts[_GDN_CLASS],
        "input_projection_provider": (
            "sm100_fp8_w8a8_split_parameters"
            if fp8_w8a8
            else "deepgemm_bf16_nt_split_parameters"
        ),
        "qsa_forward_provider": "vllm_qsa_arithmetic_contiguous_kv_full_head",
        "qsa_backward_provider": qsa_config["backward"],
        "qsa_selective_checkpoint": qsa_config["selective_checkpoint"],
        "qsa_checkpoint_min_sequence": qsa_config["min_sequence"],
        "gdn_forward_provider": "shared_native_conv_chunk_synced_cute_full_head",
        "gdn_norm_provider": "vllm_pinned_rows1_sigmoid_rmsnorm",
        "o_projection_provider": (
            f"sm100_fp8_w8a8_tp{resolved_tp_size}_tree_o_projection"
            if fp8_w8a8
            else (
                "deepgemm_bf16_nt_direct_tp1_o_projection"
                if resolved_tp_size == 1 and expected_o_shape == (2048, 4096)
                else "cute_sm100_qwen38_four_leaf_o_projection"
            )
        ),
        "admission": "naked_hf_only",
    }
    if fp8_w8a8:
        summary["fp8_w8a8"] = True
        summary["fp8_use_ue8m0"] = bool(fp8_use_ue8m0)
        summary["fp8_include_gdn"] = bool(fp8_include_gdn)
        summary["fp8_tp_size"] = resolved_tp_size
        summary["fp8_qsa_input_projections"] = fp8_input_counts[_QSA_CLASS]
        summary["fp8_gdn_input_projections"] = fp8_input_counts[_GDN_CLASS]
        summary["fp8_qsa_o_projections"] = fp8_o_counts[_QSA_CLASS]
        summary["fp8_gdn_o_projections"] = fp8_o_counts[_GDN_CLASS]
    return summary


def install_qwen38_attention_o_projection_hf_forward(
    model: torch.nn.Module,
    *,
    strict: bool = True,
    tp_size: int | None = None,
    spec: Qwen4ModelSpec | None = None,
) -> dict[str, int | str]:
    """Install only QSA/GDN O projections for the bounded child smoke."""

    resolved_spec = _resolve_model_spec(model, spec)
    resolved_tp_size = (
        resolved_spec.default_rollout_tp if tp_size is None else int(tp_size)
    )
    expected_o_shape = _o_weight_shape(resolved_spec)

    if resolved_tp_size > 1 or resolved_spec.slug == "qwen38":
        from invariant_kernel.kernels.qwen38.o_projection_cute import (
            qwen38_o_projection_cute_status,
        )

        status = qwen38_o_projection_cute_status()
        if not status["available"]:
            raise RuntimeError(
                "Qwen3.8 attention O projection requires standalone CuTe: "
                f"{status['error']}"
            )
    parameter_identity = tuple(
        (name, id(parameter)) for name, parameter in model.named_parameters()
    )
    counts = {_QSA_CLASS: 0, _GDN_CLASS: 0}
    for module in model.modules():
        class_name = module.__class__.__name__
        if class_name == _QSA_CLASS:
            linear = module.o_proj
            owner = "QSA"
        elif class_name == _GDN_CLASS:
            linear = module.out_proj
            owner = "GDN"
        else:
            continue
        _assert_o_projection(linear, owner, expected_o_shape)
        if not hasattr(linear, "_qwen38_original_o_projection_forward"):
            linear._qwen38_original_o_projection_forward = linear.forward
            linear.forward = MethodType(_attention_o_projection_forward, linear)
        linear._qwen38_o_projection_owner = owner
        linear._qwen38_o_tp_size = resolved_tp_size
        linear._qwen38_direct_backward = True
        counts[class_name] += 1
    expected_qsa = resolved_spec.num_qsa_layers
    expected_gdn = resolved_spec.num_gdn_layers
    if strict and (counts[_QSA_CLASS] != expected_qsa or counts[_GDN_CLASS] != expected_gdn):
        raise RuntimeError(
            f"{resolved_spec.display_name} expected {expected_qsa}/{expected_gdn} "
            "QSA/GDN O projections, found "
            f"{counts[_QSA_CLASS]}/{counts[_GDN_CLASS]}"
        )
    after_identity = tuple(
        (name, id(parameter)) for name, parameter in model.named_parameters()
    )
    if parameter_identity != after_identity:
        raise RuntimeError("Qwen3.8 O-projection adapter changed Parameter topology")
    return {
        "qsa_o_projections": counts[_QSA_CLASS],
        "gdn_o_projections": counts[_GDN_CLASS],
        "o_projection_provider": (
            "deepgemm_bf16_nt_direct_tp1_o_projection"
            if resolved_tp_size == 1 and expected_o_shape == (2048, 4096)
            else "cute_sm100_qwen38_four_leaf_o_projection"
        ),
        "admission": "projection_child_smoke_only",
    }


__all__ = [
    "install_qwen38_attention_hf_forward",
    "install_qwen38_attention_o_projection_hf_forward",
]
