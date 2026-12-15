# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Install the shared Qwen3.5-35B forward into an official HF model.

The installer binds methods before FSDP and never replaces a Parameter.  The
official single-stream decoder and gradient-checkpoint layer boundary remain
owned by Transformers; only complete operator forwards are redirected.
"""

from __future__ import annotations
from invariant_kernel.kernels.common.arch import is_sm100

from types import MethodType
from typing import Any

import torch
import torch.nn.functional as F

from invariant_kernel.kernels.common.moe.shared_expert_vjp import (
    _router_softmax_vjp_kernel as _qwen35_router_softmax_vjp_kernel,
    _shared_add_scalar_dx_kernel as _qwen35_shared_add_scalar_dx_kernel,
    _shared_scalar_gate_bwd_kernel as _qwen35_shared_scalar_gate_bwd_kernel,
    _shared_silu_mul_bwd_kernel as _qwen35_shared_silu_mul_bwd_kernel,
    _shared_silu_mul_fwd_kernel as _qwen35_shared_silu_mul_fwd_kernel,
    router_softmax_vjp_sm100,
    shared_expert_vjp_sm100,
)
from invariant_kernel.kernels.qwen35.attention_ops import (
    _qwen35_split_q_gate_bwd_kernel,
    _qwen35_split_q_gate_fwd_kernel,
    qwen35_split_q_gate_bwd_triton,
    qwen35_split_q_gate_fwd_triton,
)
from .._moe_ep_base import resolve_ep_state
from ..controlled_linear import can_fuse_multi_linears, run_fused_multi_linears


def prepare_qwen35_hf_load() -> type[torch.nn.Module]:
    """Install the checkpoint dtype policy before ``from_pretrained``.

    The official checkpoint stores every GDN ``A_log`` in FP32 and vLLM keeps
    that Parameter in FP32.  Transformers otherwise applies the requested
    model-wide BF16 dtype to it while loading, irreversibly rounding the
    checkpoint before the invariant forward is installed.  Use Transformers'
    native dtype-plan seam so the original bytes reach the model.
    """
    from transformers import Qwen3_5MoeForCausalLM

    keep = set(Qwen3_5MoeForCausalLM._keep_in_fp32_modules_strict or ())
    keep.add("A_log")
    Qwen3_5MoeForCausalLM._keep_in_fp32_modules_strict = keep
    return Qwen3_5MoeForCausalLM


def prepare_qwen35_hf_multimodal_load() -> type[torch.nn.Module]:
    """Preserve checkpoint-exact ``A_log`` in the full conditional model."""
    from transformers import Qwen3_5MoeForConditionalGeneration

    keep = set(
        Qwen3_5MoeForConditionalGeneration._keep_in_fp32_modules_strict or ()
    )
    keep.add("A_log")
    Qwen3_5MoeForConditionalGeneration._keep_in_fp32_modules_strict = keep
    return Qwen3_5MoeForConditionalGeneration


def preserve_qwen35_a_log_across_module_to(
    model: torch.nn.Module,
) -> torch.nn.Module:
    """Keep required FP32 state across VeRL's model-wide ``to``.

    VeRL applies ``module.to(model_dtype)`` after ``from_pretrained``.  The
    Transformers keep-in-FP32 load policy does not cover that later move, and
    casting the checkpoint value to BF16 and back is not repairable.  Preserve
    the 30 tiny tensors while retaining every Parameter identity for FSDP and
    the optimizer.  Non-source FSDP2 ranks hold meta Parameters at this point;
    those have no checkpoint value to snapshot, but their dtype must remain
    FP32 so the later rank-0 state-dict broadcast materializes them correctly.
    Qwen's text and vision RoPE ``inv_freq`` tensors are non-persistent FP32
    buffers, so they are not repaired by state-dict loading after VeRL casts
    the whole module to BF16.  Preserve their original bytes as well; recovering
    them from an already-rounded BF16 value is not exact.
    """
    if getattr(model, "_qwen35_preserve_a_log_across_to", False):
        return model

    original_to = model.to

    def _to_with_fp32_a_log(_self, *args, **kwargs):
        # Device-only moves already preserve dtype. In particular, native FSDP
        # CPU offload may be between shard materialization/device transitions;
        # do not inspect or overwrite its Parameter storage during that move.
        _, target_dtype, _, _ = torch._C._nn._parse_to(*args, **kwargs)
        if target_dtype is None or target_dtype is torch.float32:
            return original_to(*args, **kwargs)
        a_logs = [
            parameter
            for name, parameter in _self.named_parameters()
            if name.endswith(".A_log") and parameter.dtype is torch.float32
        ]
        snapshots = [
            (parameter, parameter.detach().clone())
            for parameter in a_logs
            if not parameter.is_meta
        ]
        meta_parameters = [parameter for parameter in a_logs if parameter.is_meta]
        modules = dict(_self.named_modules())
        inv_freq_buffers = [
            (modules[name.rpartition(".")[0]], name.rpartition(".")[2], buffer)
            for name, buffer in _self.named_buffers()
            if name.rsplit(".", 1)[-1] in {"inv_freq", "original_inv_freq"}
            and buffer.dtype is torch.float32
        ]
        buffer_snapshots = [
            (owner, key, buffer.detach().clone())
            for owner, key, buffer in inv_freq_buffers
            if not buffer.is_meta
        ]
        meta_buffers = [
            (owner, key) for owner, key, buffer in inv_freq_buffers if buffer.is_meta
        ]
        result = original_to(*args, **kwargs)
        with torch.no_grad():
            for parameter, snapshot in snapshots:
                parameter.data = snapshot.to(
                    device=parameter.device,
                    dtype=torch.float32,
                )
            for parameter in meta_parameters:
                parameter.data = parameter.data.to(dtype=torch.float32)
            for owner, key, snapshot in buffer_snapshots:
                buffer = owner._buffers[key]
                buffer.data = snapshot.to(device=buffer.device, dtype=torch.float32)
            for owner, key in meta_buffers:
                buffer = owner._buffers[key]
                buffer.data = buffer.data.to(dtype=torch.float32)
        return result

    model.to = MethodType(_to_with_fp32_a_log, model)
    model._qwen35_preserve_a_log_across_to = True
    return model


def load_qwen35_hf_forward_model(
    pretrained_model_name_or_path: str,
    **from_pretrained_kwargs: Any,
) -> torch.nn.Module:
    """Load the official multimodal checkpoint as the admitted text-only F.

    This helper preserves ``A_log`` in FP32, removes only the official
    ``model.language_model`` wrapper prefix, and installs the shared forward.
    Vision and MTP tensors remain outside the instantiated text model.
    """
    from invariant_kernel.kernels.qwen35.moe_cute import (
        qwen35_require_cute_api,
    )
    from transformers import Qwen3_5MoeConfig

    model_class = prepare_qwen35_hf_load()
    qwen35_require_cute_api()
    config = from_pretrained_kwargs.pop("config", None)
    if config is None:
        config = Qwen3_5MoeConfig.from_pretrained(
            pretrained_model_name_or_path
        ).text_config
    if getattr(config, "model_type", None) != "qwen3_5_moe_text":
        raise RuntimeError("Qwen3.5 invariant HF F requires qwen3_5_moe_text")
    dtype = from_pretrained_kwargs.pop("dtype", torch.bfloat16)
    if dtype is not torch.bfloat16:
        raise RuntimeError("Qwen3.5 invariant HF F requires dtype=torch.bfloat16")
    if "key_mapping" in from_pretrained_kwargs:
        raise RuntimeError(
            "Qwen3.5 invariant HF loader owns the official wrapper key mapping"
        )
    requested_attention = from_pretrained_kwargs.pop(
        "attn_implementation", "sdpa"
    )
    if requested_attention != "sdpa":
        raise RuntimeError(
            "Qwen3.5 invariant HF F requires attn_implementation='sdpa' during "
            "construction; the installed invariant attention owns the arithmetic"
        )
    config.use_cache = False
    model = model_class.from_pretrained(
        pretrained_model_name_or_path,
        config=config,
        dtype=dtype,
        attn_implementation="sdpa",
        key_mapping={r"^model\.language_model\.": "model."},
        **from_pretrained_kwargs,
    )
    install_qwen35_hf_forward(model)
    preserve_qwen35_a_log_across_module_to(model)
    return model


def load_qwen35_hf_multimodal_forward_model(
    pretrained_model_name_or_path: str,
    **from_pretrained_kwargs: Any,
) -> torch.nn.Module:
    """Load the official full Qwen3.5 model and install invariant text F."""
    from invariant_kernel.kernels.qwen35.moe_cute import (
        qwen35_require_cute_api,
    )
    from transformers import Qwen3_5MoeConfig

    model_class = prepare_qwen35_hf_multimodal_load()
    qwen35_require_cute_api()
    config = from_pretrained_kwargs.pop("config", None)
    if config is None:
        config = Qwen3_5MoeConfig.from_pretrained(pretrained_model_name_or_path)
    if getattr(config, "model_type", None) != "qwen3_5_moe":
        raise RuntimeError(
            "Qwen3.5 invariant multimodal F requires qwen3_5_moe"
        )
    dtype = from_pretrained_kwargs.pop("dtype", torch.bfloat16)
    if dtype not in (torch.bfloat16, torch.float32):
        raise RuntimeError("Qwen3.5 multimodal parameter storage requires BF16 or FP32")
    if "key_mapping" in from_pretrained_kwargs:
        raise RuntimeError(
            "Qwen3.5 full multimodal HF loader preserves official checkpoint keys"
        )
    requested_attention = from_pretrained_kwargs.pop(
        "attn_implementation", "sdpa"
    )
    if requested_attention != "sdpa":
        raise RuntimeError(
            "Qwen3.5 invariant multimodal F currently requires the native HF "
            "vision SDPA route during construction"
        )
    config.use_cache = False
    config.text_config.use_cache = False
    model = model_class.from_pretrained(
        pretrained_model_name_or_path,
        config=config,
        dtype=dtype,
        attn_implementation="sdpa",
        **from_pretrained_kwargs,
    )
    install_qwen35_hf_forward(model)
    from .invariant_vision import install_qwen35_vllm_vision_frontend

    install_qwen35_vllm_vision_frontend(model, strict=True)
    preserve_qwen35_a_log_across_module_to(model)
    return model


def _text_model(model: torch.nn.Module) -> torch.nn.Module:
    root = getattr(model, "model", None)
    if root is None:
        raise RuntimeError("Qwen3.5 HF candidate requires a model attribute")
    language_model = getattr(root, "language_model", None)
    if language_model is not None:
        return language_model
    if hasattr(root, "layers"):
        return root
    nested = getattr(model, "language_model", None)
    if nested is not None and hasattr(nested, "model"):
        return nested.model
    raise RuntimeError("could not resolve the official Qwen3.5 text model")


class _SharedLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden_states, weight):
        from invariant_kernel.kernels.qwen35.linear import (
            qwen35_bf16_linear_forward,
        )

        shape = hidden_states.shape
        x = hidden_states.reshape(-1, shape[-1]).contiguous()
        w = weight.to(device=x.device, dtype=torch.bfloat16).contiguous()
        output = qwen35_bf16_linear_forward(x, w)
        ctx.save_for_backward(x, weight)
        ctx.input_shape = shape
        return output.view(*shape[:-1], output.shape[-1])

    @staticmethod
    def backward(ctx, grad_output):
        x, weight = ctx.saved_tensors
        grad = grad_output.reshape(-1, grad_output.shape[-1]).contiguous()
        w = weight.to(device=x.device, dtype=x.dtype).contiguous()
        grad_input = grad_weight = None
        if ctx.needs_input_grad[0]:
            grad_input = torch.mm(grad, w).view(ctx.input_shape)
        if ctx.needs_input_grad[1]:
            grad_weight = torch.mm(grad.transpose(0, 1), x).to(weight.dtype)
        return grad_input, grad_weight


def _linear_forward(self, hidden_states):
    return _SharedLinear.apply(hidden_states, self.weight)


def _fp8_linear_forward(self, hidden_states):
    from invariant_kernel.kernels.common.fp8.linear import (
        sm100_fp8_linear_autograd,
    )

    return sm100_fp8_linear_autograd(
        hidden_states,
        self.weight,
        use_ue8m0=bool(getattr(self, "_qwen35_fp8_use_ue8m0", True)),
    )


def _can_use_multi_shared_linear(linears: tuple[torch.nn.Module, ...]) -> bool:
    return can_fuse_multi_linears(
        linears, expected_forward_func=_linear_forward
    ) or can_fuse_multi_linears(linears, expected_forward_func=_fp8_linear_forward)


def _run_multi_shared_linears(
    hidden_states: torch.Tensor,
    linears: tuple[torch.nn.Module, ...],
) -> tuple[torch.Tensor, ...]:
    if can_fuse_multi_linears(linears, expected_forward_func=_fp8_linear_forward):
        from invariant_kernel.kernels.common.fp8.linear import (
            sm100_fp8_linear_autograd,
        )

        # Packed multi-linear matches vLLM qkv_proj when every slice aligns to 128-row FP8 blocks.
        if all(int(m.weight.shape[0]) % 128 == 0 for m in linears):
            use_ue8m0 = bool(getattr(linears[0], "_qwen35_fp8_use_ue8m0", True))
            packed_w = torch.cat([m.weight for m in linears], dim=0)
            packed_out = sm100_fp8_linear_autograd(
                hidden_states, packed_w, use_ue8m0=use_ue8m0
            )
            return packed_out.split([int(m.weight.shape[0]) for m in linears], dim=-1)
        return tuple(m(hidden_states) for m in linears)

    from invariant_kernel.kernels.qwen35.linear import qwen35_bf16_linear_forward

    return run_fused_multi_linears(
        hidden_states,
        linears,
        forward_fn=qwen35_bf16_linear_forward,
        expected_forward_func=_linear_forward,
    )


class _Qwen35SplitQGate(torch.autograd.Function):
    """0-ULP coalesced 1-pass split of Qwen3.5 full-attention ``[M, 16, 512]`` into contiguous ``q, gate``."""

    @staticmethod
    def forward(ctx, projected: torch.Tensor):
        ctx.set_materialize_grads(False)
        ctx.input_shape = projected.shape
        ctx.m = projected.reshape(-1, 8192).shape[0]
        ctx.dtype = projected.dtype
        ctx.device = projected.device
        return qwen35_split_q_gate_fwd_triton(projected)

    @staticmethod
    def backward(ctx, dq: torch.Tensor | None, dg: torch.Tensor | None):
        return qwen35_split_q_gate_bwd_triton(
            dq,
            dg,
            m=ctx.m,
            input_shape=ctx.input_shape,
            device=ctx.device,
            dtype=ctx.dtype,
        )


def _qwen35_split_q_gate(projected: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if projected.is_cuda and projected.ndim in (2, 3) and projected.numel() % 8192 == 0:
        if projected.ndim == 2 and projected.shape[1] == 8192:
            ok = True
        elif projected.ndim == 3 and projected.shape[1:] == (16, 512):
            ok = True
        else:
            ok = False
        if ok:
            if torch.is_grad_enabled() and projected.requires_grad:
                return _Qwen35SplitQGate.apply(projected)
            return qwen35_split_q_gate_fwd_triton(projected)
    q, gate = projected.view(-1, 16, 512).chunk(2, dim=-1)
    return q, gate.contiguous()


class _ZeroCenteredNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps):
        from invariant_kernel.kernels.qwen35.norm_rope import (
            qwen35_zero_centered_rms_norm_forward,
        )

        wire_weight = weight.to(device=x.device, dtype=torch.bfloat16).contiguous()
        output = qwen35_zero_centered_rms_norm_forward(x, wire_weight, eps)
        ctx.save_for_backward(x, weight)
        ctx.eps = float(eps)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        x, weight = ctx.saved_tensors
        if (
            x.is_cuda
            and grad_output.is_cuda
            and x.dtype is torch.bfloat16
            and grad_output.device == x.device
            and grad_output.shape == x.shape
            and x.ndim >= 1
            and x.shape[-1] in (256, 512, 2048, 2560, 2816)
            and weight.device == x.device
            and weight.shape == (x.shape[-1],)
            and weight.dtype in (torch.float32, torch.bfloat16)
            and ctx.eps > 0
            and is_sm100(x.device)
        ):
            from invariant_kernel.kernels.common.rms_norm import sm100_rms_norm_backward

            grad = grad_output.to(x.dtype) if grad_output.dtype is not x.dtype else grad_output
            dx, dw = sm100_rms_norm_backward(
                x,
                grad,
                weight,
                ctx.eps,
                needs_input_grad=ctx.needs_input_grad[0],
                needs_weight_grad=ctx.needs_input_grad[1],
                zero_centered=True,
                round_weight_to_input=False,
                cast_dw_to_input_dtype=False,
            )
            return dx, dw, None
        with torch.enable_grad():
            xd = x.detach().float().requires_grad_(ctx.needs_input_grad[0])
            wd = weight.detach().float().requires_grad_(ctx.needs_input_grad[1])
            y = xd * torch.rsqrt(xd.square().mean(-1, keepdim=True) + ctx.eps)
            y = y * (1.0 + wd)
            inputs = [value for value in (xd, wd) if value.requires_grad]
            computed = torch.autograd.grad(y, inputs, grad_output.float()) if inputs else ()
        iterator = iter(computed)
        dx = next(iterator).to(x.dtype) if ctx.needs_input_grad[0] else None
        dw = next(iterator).to(weight.dtype) if ctx.needs_input_grad[1] else None
        return dx, dw, None


def _zero_centered_norm_forward(self, hidden_states):
    eps = float(getattr(self, "eps", getattr(self, "variance_epsilon", 1e-6)))
    return _ZeroCenteredNorm.apply(hidden_states, self.weight, eps)


class _FusedAddZeroCenteredNorm(torch.autograd.Function):
    """0-ULP SM100 fused residual add + zero-centered RMSNorm for decoder layers."""

    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
    ):
        from invariant_kernel.kernels.qwen35.norm_rope import (
            qwen35_fused_add_zero_centered_rms_norm_forward,
        )

        ctx.set_materialize_grads(False)
        wire_weight = (
            weight
            if weight.dtype is torch.bfloat16
            and weight.device == hidden_states.device
            and weight.is_contiguous()
            else weight.to(device=hidden_states.device, dtype=torch.bfloat16).contiguous()
        )
        normed, added = qwen35_fused_add_zero_centered_rms_norm_forward(
            hidden_states, residual, wire_weight, eps
        )
        ctx.save_for_backward(added, weight)
        ctx.eps = float(eps)
        return normed, added

    @staticmethod
    def backward(
        ctx,
        grad_normed: torch.Tensor | None,
        grad_added: torch.Tensor | None,
    ):
        added, weight = ctx.saved_tensors
        need_h, need_r, need_w = ctx.needs_input_grad[:3]
        need_x = need_h or need_r
        if grad_normed is None and grad_added is None:
            return None, None, None, None

        dx: torch.Tensor | None = None
        dw: torch.Tensor | None = None
        if grad_normed is not None and (need_x or need_w):
            from invariant_kernel.kernels.common.rms_norm import sm100_rms_norm_backward

            g_in = grad_normed if grad_normed.dtype is added.dtype else grad_normed.to(added.dtype)
            dx, dw = sm100_rms_norm_backward(
                added,
                g_in,
                weight,
                ctx.eps,
                needs_input_grad=need_x,
                needs_weight_grad=need_w,
                zero_centered=True,
                round_weight_to_input=False,
                cast_dw_to_input_dtype=False,
            )
        if need_x and grad_added is not None:
            g_add = grad_added if grad_added.dtype is added.dtype else grad_added.to(added.dtype)
            if dx is None:
                dx = g_add
            else:
                dx.add_(g_add)
        return (
            dx if need_h else None,
            dx if need_r else None,
            dw if need_w else None,
            None,
        )


def _fused_add_zero_centered_norm(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    norm_module: torch.nn.Module,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse ``added = residual + hidden_states; normed = norm_module(added)`` with 0-ULP parity."""
    weight = getattr(norm_module, "weight", None)
    eps = float(getattr(norm_module, "eps", getattr(norm_module, "variance_epsilon", 1e-6)))
    if (
        getattr(norm_module, "_qwen35_invariant_norm", False)
        and isinstance(weight, torch.Tensor)
        and not (
            getattr(norm_module, "_forward_hooks", None)
            or getattr(norm_module, "_forward_pre_hooks", None)
            or getattr(norm_module, "_backward_hooks", None)
            or getattr(norm_module, "_backward_pre_hooks", None)
        )
        and hidden_states.is_cuda
        and residual.is_cuda
        and hidden_states.dtype is torch.bfloat16
        and residual.dtype is torch.bfloat16
        and hidden_states.device == residual.device == weight.device
        and hidden_states.shape == residual.shape
        and hidden_states.shape[-1] == 2048
        and weight.shape == (2048,)
        and weight.dtype in (torch.bfloat16, torch.float32)
        and eps > 0
        and is_sm100(hidden_states.device)
    ):
        if torch.is_grad_enabled() and any(
            t.requires_grad for t in (hidden_states, residual, weight)
        ):
            return _FusedAddZeroCenteredNorm.apply(hidden_states, residual, weight, eps)
        from invariant_kernel.kernels.qwen35.norm_rope import (
            qwen35_fused_add_zero_centered_rms_norm_forward,
        )

        wire_weight = (
            weight
            if weight.dtype is torch.bfloat16 and weight.is_contiguous()
            else weight.to(dtype=torch.bfloat16).contiguous()
        )
        return qwen35_fused_add_zero_centered_rms_norm_forward(
            hidden_states, residual, wire_weight, eps
        )
    added = residual + hidden_states
    return norm_module(added), added


class _GatedNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gate, weight, eps):
        from invariant_kernel.kernels.qwen35.norm_rope import (
            qwen35_gdn_gated_rms_norm_forward,
        )

        wire_weight = weight.to(device=x.device, dtype=torch.bfloat16).contiguous()
        output = qwen35_gdn_gated_rms_norm_forward(x, gate, wire_weight, eps)
        ctx.save_for_backward(x, gate, weight)
        ctx.eps = float(eps)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        x, gate, weight = ctx.saved_tensors
        if x.is_cuda:
            from .native_backward import native_gated_norm_vjp

            gradients = native_gated_norm_vjp(
                x, gate, weight, grad_output, ctx.eps, ctx.needs_input_grad[:3]
            )
            return (*gradients, None)
        with torch.enable_grad():
            leaves = [
                value.detach().requires_grad_(need)
                for value, need in zip((x, gate, weight), ctx.needs_input_grad[:3])
            ]
            xf, gf, wf = leaves
            norm = xf.float() * torch.rsqrt(
                xf.float().square().mean(-1, keepdim=True) + ctx.eps
            )
            y = (norm.to(x.dtype) * wf.to(x.dtype)) * F.silu(gf.float())
            differentiable = [leaf for leaf in leaves if leaf.requires_grad]
            computed = (
                torch.autograd.grad(y, differentiable, grad_output.float())
                if differentiable
                else ()
            )
        iterator = iter(computed)
        grads = [
            next(iterator).to(value.dtype) if need else None
            for value, need in zip((x, gate, weight), ctx.needs_input_grad[:3])
        ]
        return *grads, None


def _gated_norm_forward(self, hidden_states, gate=None):
    if gate is None:
        raise RuntimeError("Qwen3.5 GDN gated norm requires a gate tensor")
    eps = float(getattr(self, "eps", getattr(self, "variance_epsilon", 1e-6)))
    return _GatedNorm.apply(hidden_states, gate, self.weight, eps)


def _right_padded_lengths(
    attention_mask: torch.Tensor | None,
    batch: int,
    tokens: int,
) -> list[int]:
    if attention_mask is None:
        return [tokens] * batch
    if attention_mask.ndim == 4:
        if (
            attention_mask.shape[0] != batch
            or attention_mask.shape[-2:] != (tokens, tokens)
        ):
            raise RuntimeError(
                "Qwen3.5 invariant HF forward received an incompatible causal mask"
            )
        allowed = (
            attention_mask
            if attention_mask.dtype is torch.bool
            else attention_mask == 0
        )
        key_valid = allowed.any(dim=1).any(dim=-2)
        lengths = [int(value) for value in key_valid.sum(-1).cpu().tolist()]
        query = torch.arange(tokens, device=allowed.device)[None, None, :, None]
        key = torch.arange(tokens, device=allowed.device)[None, None, None, :]
        row_lengths = torch.tensor(lengths, device=allowed.device)[:, None, None, None]
        expected = (key < row_lengths) & (key <= query)
        expected = expected.expand(-1, allowed.shape[1], -1, -1)
        if not torch.equal(allowed, expected):
            raise RuntimeError(
                "Qwen3.5 invariant HF forward rejects non-causal, packed, and "
                "non-right-padded 4D masks"
            )
        return lengths
    if attention_mask.ndim != 2 or tuple(attention_mask.shape) != (batch, tokens):
        raise RuntimeError(
            "Qwen3.5 invariant HF forward accepts only a dense 2D right-padding mask"
        )
    mask = attention_mask.to(dtype=torch.bool)
    lengths = [int(value) for value in mask.sum(-1).cpu().tolist()]
    columns = torch.arange(tokens, device=mask.device)[None, :]
    canonical = columns < torch.tensor(lengths, device=mask.device)[:, None]
    if not torch.equal(mask, canonical):
        raise RuntimeError(
            "Qwen3.5 invariant HF forward rejects left padding, holes, and packed resets"
        )
    return lengths


def _gdn_forward(
    self,
    hidden_states,
    cache_params=None,
    attention_mask=None,
    **kwargs,
):
    if cache_params is not None:
        raise RuntimeError("HF Qwen3.5 invariant F is stateless; rollout owns decode state")
    from invariant_kernel.kernels.gdn.ops import (
        gdn_native_chunk_synced_mixed,
    )

    from .native_backward import gdn_native_conv_fla_backward as gdn_native_conv
    from .row_metadata import rows_for_layer

    batch, tokens, _ = hidden_states.shape
    rows = rows_for_layer(hidden_states, attention_mask, kwargs, validator=_right_padded_lengths)
    packed_hidden = rows.pack(hidden_states).contiguous()
    hk = int(getattr(self, "num_k_heads", 16))
    hv = int(getattr(self, "num_v_heads", 32))
    qkv_all, z_raw, b_all, a_all = _run_multi_shared_linears(
        packed_hidden, (self.in_proj_qkv, self.in_proj_z, self.in_proj_b, self.in_proj_a)
    )
    z_all = z_raw.view(-1, hv, 128)

    conv_weight = self.conv1d.weight.squeeze(1).contiguous()
    cu = rows.cu_seqlens
    mixed = gdn_native_conv(
        qkv_all,
        conv_weight,
        getattr(self.conv1d, "bias", None),
        cu_seqlens=cu,
        activation=self.activation,
    )
    # IsoExec's native composition keeps q/k raw and GQA-compressed; L2,
    # GQA mapping, gating and the within-chunk recurrent scan all execute in
    # the same fused core used by rollout decode, reading packed `mixed` directly
    # with zero forward split or backward unsplit copy on SM100.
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
    z = z_all
    normed = self.norm(core, z).view(-1, hv * 128)
    projected = self.out_proj(normed)
    return rows.scatter(projected)


class _RaggedGatedAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, gate, indptr, lengths=None):
        from .attention_fa4 import (
            qwen35_ragged_attention_forward,
        )

        needs_backward = any(ctx.needs_input_grad[:4])
        result = qwen35_ragged_attention_forward(
            q, k, v, gate, indptr, return_aux=needs_backward, lengths=lengths
        )
        output = result[0]
        if needs_backward:
            _, lse, ungated, max_seqlen = result
            ctx.save_for_backward(q, k, v, gate, indptr, ungated, lse)
            ctx.max_seqlen = max_seqlen
        return output

    @staticmethod
    def backward(ctx, grad_output):
        from .attention_backward import gated_attention_vjp

        gradients = gated_attention_vjp(
            *ctx.saved_tensors, grad_output, max_seqlen=ctx.max_seqlen,
            needs=ctx.needs_input_grad[:4],
        )
        return (*gradients, *((None,) * (len(ctx.needs_input_grad) - 4)))


def _reference_text_rope(
    value: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    rotary = value[..., :64]
    first, second = rotary.chunk(2, dim=-1)
    rotated = torch.cat((-second, first), dim=-1)
    cos_rows = cos.reshape(value.shape[0], 1, 64).float()
    sin_rows = sin.reshape(value.shape[0], 1, 64).float()
    applied = (
        rotary.float() * cos_rows + rotated.float() * sin_rows
    ).to(value.dtype)
    return torch.cat((applied, value[..., 64:]), dim=-1)


class _TextRope(torch.autograd.Function):
    """Exact shared RoPE forward with the official partial-NeoX VJP."""

    @staticmethod
    def forward(ctx, query, key, cos, sin):
        from invariant_kernel.kernels.qwen35.norm_rope import (
            qwen35_text_rope_forward,
        )

        q_out, k_out = qwen35_text_rope_forward(query, key, cos, sin)
        ctx.input_only_vjp = query.is_cuda and not (cos.requires_grad or sin.requires_grad)
        if ctx.input_only_vjp:
            ctx.save_for_backward(cos, sin)
        else:
            ctx.save_for_backward(query, key, cos, sin)
        return q_out, k_out

    @staticmethod
    def backward(ctx, grad_query, grad_key):
        saved = ctx.saved_tensors
        needs = ctx.needs_input_grad
        if ctx.input_only_vjp:
            from invariant_kernel.kernels.qwen35.rope_backward import qwen35_text_rope_vjp

            dq, dk = qwen35_text_rope_vjp(grad_query, grad_key, *saved, needs=needs[:2])
            return dq, dk, None, None
        with torch.enable_grad():
            leaves = [
                value.detach().requires_grad_(need)
                for value, need in zip(saved, needs, strict=True)
            ]
            q_ref = _reference_text_rope(leaves[0], leaves[2], leaves[3])
            k_ref = _reference_text_rope(leaves[1], leaves[2], leaves[3])
            differentiable = [leaf for leaf in leaves if leaf.requires_grad]
            computed = torch.autograd.grad(
                (q_ref, k_ref),
                differentiable,
                (grad_query, grad_key),
                allow_unused=True,
            )
        iterator = iter(computed)
        gradients = []
        for value, need in zip(saved, needs, strict=True):
            gradient = next(iterator) if need else None
            gradients.append(
                None if gradient is None else gradient.to(value.dtype)
            )
        return tuple(gradients)


def _attention_forward(
    self,
    hidden_states,
    position_embeddings,
    attention_mask,
    past_key_values=None,
    **kwargs,
):
    if past_key_values is not None:
        raise RuntimeError("HF Qwen3.5 invariant F does not consume rollout KV cache")
    from .row_metadata import rows_for_layer

    rows = rows_for_layer(hidden_states, attention_mask, kwargs, validator=_right_padded_lengths)
    packed_hidden = rows.pack(hidden_states).contiguous()
    projected_raw, k_raw, v_raw = _run_multi_shared_linears(
        packed_hidden, (self.q_proj, self.k_proj, self.v_proj)
    )
    q, gate_packed = _qwen35_split_q_gate(projected_raw)
    k = k_raw.view(-1, 2, 256)
    v = v_raw.view(-1, 2, 256)
    q_packed = self.q_norm(q)
    if not q_packed.is_contiguous():
        q_packed = q_packed.contiguous()
    k_packed = self.k_norm(k)
    if not k_packed.is_contiguous():
        k_packed = k_packed.contiguous()
    v_packed = v if v.is_contiguous() else v.contiguous()
    cos, sin = position_embeddings
    cos_packed = rows.pack(cos).contiguous()
    sin_packed = rows.pack(sin).contiguous()
    q_packed, k_packed = _TextRope.apply(q_packed, k_packed, cos_packed, sin_packed)
    cu = rows.cu_seqlens
    attended = _RaggedGatedAttention.apply(
        q_packed, k_packed, v_packed, gate_packed, cu, tuple(rows.lengths)
    )
    projected = self.o_proj(attended.reshape(-1, 4096))
    output = rows.scatter(projected)
    return output, None


_MOE_PARAMETER_NAMES = (
    "gate.weight",
    "experts.gate_up_proj",
    "experts.down_proj",
    "shared_expert.gate_proj.weight",
    "shared_expert.up_proj.weight",
    "shared_expert.down_proj.weight",
    "shared_expert_gate.weight",
)

QWEN35_MOE_NUM_EXPERTS = 256


def _resolve_ep_state(module: torch.nn.Module) -> tuple[int, int, Any | None]:
    """Resolve active ``(ep_size, ep_rank, ep_group)`` for a Qwen3.5 MoE block."""
    return resolve_ep_state(
        module,
        attr_name="_qwen35_ep_state_fn",
        num_experts=QWEN35_MOE_NUM_EXPERTS,
        label="Q35",
    )


def _qwen35_ep_route_and_shared(
    x_flat: torch.Tensor,
    router_b: torch.Tensor,
    gate_b: torch.Tensor,
    up_b: torch.Tensor,
    down_b: torch.Tensor,
    scalar_b: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute canonical 0-ULP Qwen3.5 router outputs and shared-expert branch."""
    if x_flat.shape[0] == 0:
        return (
            torch.empty((0, 8), device=x_flat.device, dtype=torch.float32),
            torch.empty((0, 8), device=x_flat.device, dtype=torch.int32),
            torch.empty((0, 2048), device=x_flat.device, dtype=x_flat.dtype),
        )
    from invariant_kernel.kernels.common.moe.pointwise import bf16_silu_mul
    from invariant_kernel.kernels.qwen35.linear import qwen35_bf16_linear_forward
    from invariant_kernel.kernels.qwen35.moe import (
        qwen35_fused_scalar_gate_mul_into,
        qwen35_route,
    )

    _, weights, ids = qwen35_route(x_flat, router_b)
    gate_act = qwen35_bf16_linear_forward(x_flat, gate_b)
    up_act = qwen35_bf16_linear_forward(x_flat, up_b)
    activation = bf16_silu_mul(gate_act, up_act)
    shared = qwen35_bf16_linear_forward(activation, down_b)
    qwen35_fused_scalar_gate_mul_into(x_flat, scalar_b, shared, shared)
    return weights, ids, shared


def _qwen35_ep_all2all_forward(
    x_flat: torch.Tensor,
    w13_b: torch.Tensor,
    w2_b: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    ep_group: Any,
) -> torch.Tensor:
    from invariant_kernel.kernels.common.moe.ep_all2all import ep_all2all_moe_forward

    return ep_all2all_moe_forward(
        x_flat,
        w13_b,
        w2_b,
        topk_weights,
        topk_ids,
        ep_group=ep_group,
        use_symm_p2p=True,
        ep_tree_leaves=0,
        shared_leaves=None,
    )


def _qwen35_ep_all2all_autograd(
    x_flat: torch.Tensor,
    w13_b: torch.Tensor,
    w2_b: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    ep_group: Any,
) -> torch.Tensor:
    from invariant_kernel.kernels.common.moe.ep_all2all import ep_all2all_moe

    return ep_all2all_moe(
        x_flat,
        w13_b,
        w2_b,
        topk_weights,
        topk_ids,
        ep_group=ep_group,
        use_symm_p2p=True,
        ep_tree_leaves=0,
        shared_leaves=None,
    )


def _moe_experts_ep_forward(
    self,
    x_flat: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: Any,
    *,
    ep_group: Any | None = None,
) -> torch.Tensor:
    """FSDP2-native EP expert forward invoked via ``module.experts(...)``."""
    from .._moe_ep_base import Fp32WeightCarrier, local_expert_bf16

    weights = topk_weights.tensor if isinstance(topk_weights, Fp32WeightCarrier) else topk_weights
    if weights.dtype is not torch.float32:
        raise RuntimeError(
            f"Q35 EP experts require FP32 routing weights for 0-ULP combine, got {weights.dtype}"
        )
    ep_size, _, resolved_group = _resolve_ep_state(self)
    active_group = resolved_group if ep_group is None else ep_group
    if ep_size <= 1 or active_group is None:
        raise RuntimeError("Q35 EP experts forward requires active expert_parallel_size > 1")

    w13_b = local_expert_bf16(self.gate_up_proj)
    w2_b = local_expert_bf16(self.down_proj)
    expected_local = QWEN35_MOE_NUM_EXPERTS // ep_size
    if w13_b.shape != (expected_local, 1024, 2048) or w2_b.shape != (expected_local, 2048, 512):
        raise RuntimeError(
            f"Q35 EP={ep_size} experts expected local shapes "
            f"({expected_local}, 1024, 2048) and ({expected_local}, 2048, 512), "
            f"got {tuple(w13_b.shape)} and {tuple(w2_b.shape)}"
        )

    need_grad = torch.is_grad_enabled() and any(
        t.requires_grad for t in (x_flat, w13_b, w2_b, weights)
    )
    if need_grad:
        return _qwen35_ep_all2all_autograd(
            x_flat, w13_b, w2_b, weights, topk_ids, ep_group=active_group
        )
    return _qwen35_ep_all2all_forward(
        x_flat, w13_b, w2_b, weights, topk_ids, ep_group=active_group
    )


def _moe_ep_valid_forward(
    self,
    hidden_states: torch.Tensor,
    *,
    ep_size: int,
    ep_group: Any,
) -> torch.Tensor:
    """Execute 0-ULP Qwen3.5 SparseMoeBlock across distributed EP expert shards."""
    from .._moe_ep_base import Fp32WeightCarrier, ZeroUlpRouterBridge, ZeroUlpSharedBridge

    del ep_size
    shape = hidden_states.shape
    x_flat = hidden_states.reshape(-1, 2048).contiguous()
    if x_flat.shape[0] > self._qwen35_moe_max_tokens:
        raise ValueError(
            f"Q35 MoE token count {x_flat.shape[0]} exceeds max_tokens={self._qwen35_moe_max_tokens}"
        )

    router = self.gate.weight
    gate = self.shared_expert.gate_proj.weight
    up = self.shared_expert.up_proj.weight
    down = self.shared_expert.down_proj.weight
    scalar = self.shared_expert_gate.weight

    with torch.no_grad():
        weights_0ulp, ids, shared_0ulp = _qwen35_ep_route_and_shared(
            x_flat.detach(),
            router.detach().to(torch.bfloat16),
            gate.detach().to(torch.bfloat16),
            up.detach().to(torch.bfloat16),
            down.detach().to(torch.bfloat16),
            scalar.detach().to(torch.bfloat16),
        )

    grad_enabled = torch.is_grad_enabled()
    router_needs_grad = grad_enabled and (x_flat.requires_grad or router.requires_grad)
    weights_for_experts = (
        ZeroUlpRouterBridge.apply(x_flat, router, ids, weights_0ulp)
        if router_needs_grad
        else weights_0ulp
    )

    # Always invoke self.experts(...) -- even when x_flat.shape[0] == 0 -- so
    # FSDP2 hooks fire natively on the separate ep_fsdp FSDPModule and peers
    # never deadlock on collective all-to-all.
    routed_out = self.experts(
        x_flat,
        ids,
        Fp32WeightCarrier(weights_for_experts),
        ep_group=ep_group,
    )

    combined_0ulp = routed_out + shared_0ulp
    shared_needs_grad = grad_enabled and any(
        t.requires_grad for t in (x_flat, gate, up, down, scalar)
    )
    if shared_needs_grad:
        out = ZeroUlpSharedBridge.apply(combined_0ulp, x_flat, gate, up, down, scalar)
    else:
        out = combined_0ulp
    return _non_aliased_view(out, hidden_states, shape)


def _non_aliased_view(out: torch.Tensor, ref: torch.Tensor, shape: torch.Size) -> torch.Tensor:
    view = out.view(shape)
    if view.untyped_storage().data_ptr() == ref.untyped_storage().data_ptr():
        return view.clone()
    return view


def _complete_moe_forward(x, *parameters, max_tokens):
    from invariant_kernel.integrations.transformers.moe_ops import canonical_qwen_moe
    return canonical_qwen_moe(x, *parameters, 35, 0, max_tokens)


def _complete_moe_forward_with_state(x, *parameters, max_tokens):
    """Run Qwen3.5 complete MoE via ``sm100_swiglu_moe_forward_with_state``."""
    from invariant_kernel.kernels.qwen35.moe_cute import (
        qwen35_canonical_moe_forward_with_state,
    )
    return qwen35_canonical_moe_forward_with_state(x, *parameters, max_tokens=max_tokens)


_DEFAULT_COMPLETE_MOE_FORWARD = _complete_moe_forward


def _qwen35_sm100_moe_vjp_from_state(saved, needs, grad_output, ids, routed_state):
    """Fast SM100 MoE VJP combining saved-state routed VJP with fused router/shared VJPs."""
    from invariant_kernel.kernels.common.moe.sm100_swiglu_backward import (
        sm100_swiglu_moe_backward_from_state,
    )

    if not any(needs):
        return (None,) * len(saved)

    hidden_states, router, w13, w2, sgate, sup, sdown, sscalar = saved
    (
        need_x,
        need_router,
        need_w13,
        need_w2,
        need_sgate,
        need_sup,
        need_sdown,
        need_sscalar,
    ) = [bool(n) for n in needs]
    x = hidden_states.reshape(-1, 2048).contiguous()
    dy = grad_output.reshape_as(x).contiguous()
    rows = int(x.shape[0])

    if rows == 0:
        return tuple(torch.zeros_like(t) if n else None for t, n in zip(saved, needs, strict=True))

    need_droute = need_x or need_router
    routed_dx, dw13, dw2, droute = sm100_swiglu_moe_backward_from_state(
        routed_state,
        dy,
        needs=(need_x, need_w13, need_w2, need_droute),
        dw_dtype=torch.bfloat16,
        droute_dtype=torch.float32,
        release_state=True,
    )

    dx: torch.Tensor | None = None
    if need_x:
        dx = routed_dx if routed_dx.is_contiguous() else routed_dx.contiguous()

    d_sgate = d_sup = d_sdown = d_sscalar = None
    if need_x or need_sgate or need_sup or need_sdown or need_sscalar:
        dx, d_sgate, d_sup, d_sdown, d_sscalar = shared_expert_vjp_sm100(
            x,
            sgate,
            sup,
            sdown,
            sscalar,
            dy,
            need_x=need_x,
            need_gate=need_sgate,
            need_up=need_sup,
            need_down=need_sdown,
            need_scalar=need_sscalar,
            dx_accum=dx,
        )

    d_router = None
    if need_droute:
        dx, d_router = router_softmax_vjp_sm100(
            x,
            router,
            ids,
            droute,
            num_experts=256,
            top_k=8,
            needs_x=need_x,
            needs_router=need_router,
            dx_accum=dx,
        )

    dx_out = dx.view(hidden_states.shape).to(hidden_states.dtype) if (need_x and dx is not None) else None
    dw13_out = dw13.to(w13.dtype) if (need_w13 and dw13 is not None) else None
    dw2_out = dw2.to(w2.dtype) if (need_w2 and dw2 is not None) else None
    return (dx_out, d_router, dw13_out, dw2_out, d_sgate, d_sup, d_sdown, d_sscalar)


class _CompleteMoE(torch.autograd.Function):
    """Invariant forward with saved-state SM100 QuACK VJP and saved actual routes."""

    @staticmethod
    def forward(
        ctx,
        hidden_states,
        router_weight,
        expert_gate_up_weight,
        expert_down_weight,
        shared_gate_weight,
        shared_up_weight,
        shared_down_weight,
        shared_scalar_gate_weight,
        module,
    ):
        shape = hidden_states.shape
        x = hidden_states.reshape(-1, shape[-1]).contiguous()
        parameters = (router_weight, expert_gate_up_weight, expert_down_weight,
                      shared_gate_weight, shared_up_weight, shared_down_weight,
                      shared_scalar_gate_weight)
        if x.is_cuda and _complete_moe_forward is _DEFAULT_COMPLETE_MOE_FORWARD:
            from invariant_kernel.kernels.common.moe.sm100_swiglu import sm100_cast_expert_weights_bf16

            w13_b, w2_b = sm100_cast_expert_weights_bf16(expert_gate_up_weight, expert_down_weight)
            output, _, _, ids, routed_state = _complete_moe_forward_with_state(
                x,
                router_weight.to(torch.bfloat16),
                w13_b,
                w2_b,
                shared_gate_weight.to(torch.bfloat16),
                shared_up_weight.to(torch.bfloat16),
                shared_down_weight.to(torch.bfloat16),
                shared_scalar_gate_weight.to(torch.bfloat16),
                max_tokens=module._qwen35_moe_max_tokens,
            )
            ctx.has_routed_state = True
            ctx.input_shape = shape
            ctx.input_dtype = hidden_states.dtype
            ctx.w13_dtype = expert_gate_up_weight.dtype
            ctx.w2_dtype = expert_down_weight.dtype
            ctx.expert_offset = routed_state[10]
            ctx.save_for_backward(
                router_weight,
                shared_gate_weight,
                shared_up_weight,
                shared_down_weight,
                shared_scalar_gate_weight,
                ids,
                *routed_state[:10],
            )
            del w13_b, w2_b, routed_state
            return _non_aliased_view(output, hidden_states, shape)

        ctx.has_routed_state = False
        output, _, _, ids = _complete_moe_forward(
            x, *(p.to(torch.bfloat16) for p in parameters),
            max_tokens=module._qwen35_moe_max_tokens,
        )
        ctx.save_for_backward(hidden_states, *parameters, ids)
        return _non_aliased_view(output, hidden_states, shape)

    @staticmethod
    def backward(ctx, grad_output):
        from ..moe_backward import dispatch_qwen_moe_vjp

        # Unpack hooks exactly once; routes belong to this autograd invocation,
        # not to mutable module telemetry or a later checkpoint recomputation.
        if getattr(ctx, "has_routed_state", False):
            (
                router_weight,
                shared_gate_weight,
                shared_up_weight,
                shared_down_weight,
                shared_scalar_gate_weight,
                ids,
                *routed_prefix,
            ) = ctx.saved_tensors
            routed_state = [*routed_prefix, ctx.expert_offset]
            saved = (
                routed_prefix[0].view(ctx.input_shape),
                router_weight,
                routed_prefix[1],
                routed_prefix[2],
                shared_gate_weight,
                shared_up_weight,
                shared_down_weight,
                shared_scalar_gate_weight,
            )
            if (
                saved[0].is_cuda
                and saved[0].dtype is torch.bfloat16
                and saved[0].shape[-1] == 2048
                and saved[1].shape == (256, 2048)
                and ids.ndim == 2
                and ids.shape[1] == 8
                and is_sm100(saved[0].device)
            ):
                gradients = _qwen35_sm100_moe_vjp_from_state(
                    saved, ctx.needs_input_grad[:-1], grad_output, ids, routed_state
                )
            else:
                gradients = dispatch_qwen_moe_vjp(
                    saved, ctx.needs_input_grad[:-1], grad_output, ids, routed_state=routed_state,
                )
            dx, d_router, dw13, dw2, *d_shared = gradients
            if dx is not None and dx.dtype is not ctx.input_dtype:
                dx = dx.to(ctx.input_dtype)
            if dw13 is not None and dw13.dtype is not ctx.w13_dtype:
                dw13 = dw13.to(ctx.w13_dtype)
            if dw2 is not None and dw2.dtype is not ctx.w2_dtype:
                dw2 = dw2.to(ctx.w2_dtype)
            gradients = (dx, d_router, dw13, dw2, *d_shared)
        else:
            *saved, ids = ctx.saved_tensors
            gradients = dispatch_qwen_moe_vjp(saved, ctx.needs_input_grad[:-1], grad_output, ids)
        return (*gradients, None)


def _moe_parameters(module: torch.nn.Module) -> tuple[torch.Tensor, ...]:
    return (
        module.gate.weight,
        module.experts.gate_up_proj,
        module.experts.down_proj,
        module.shared_expert.gate_proj.weight,
        module.shared_expert.up_proj.weight,
        module.shared_expert.down_proj.weight,
        module.shared_expert_gate.weight,
    )


def _moe_forward(self, hidden_states):
    from .row_metadata import current_rows

    rows = current_rows()
    if rows is not None:
        hidden_states = rows.pack(hidden_states).contiguous()
    ep_size, _, ep_group = _resolve_ep_state(self)
    if getattr(self, "_qwen35_fp8_w8a8", False):
        if ep_size > 1:
            raise NotImplementedError(
                "Qwen3.5 FP8 W8A8 MoE with EP > 1 is not yet wired; keep ep_size=1."
            )
        from invariant_kernel.kernels.qwen35.moe_fp8 import (
            qwen35_fp8_complete_moe_autograd,
        )

        parameters = _moe_parameters(self)
        output = qwen35_fp8_complete_moe_autograd(
            hidden_states,
            *parameters,
            use_ue8m0=bool(getattr(self, "_qwen35_fp8_use_ue8m0", True)),
        )
        return rows.scatter(output) if rows is not None else output
    if ep_size > 1:
        output = _moe_ep_valid_forward(self, hidden_states, ep_size=ep_size, ep_group=ep_group)
        return rows.scatter(output) if rows is not None else output
    parameters = _moe_parameters(self)
    if torch.is_grad_enabled() and any(
        value.requires_grad for value in (hidden_states, *parameters)
    ):
        output = _CompleteMoE.apply(hidden_states, *parameters, self)
        return rows.scatter(output) if rows is not None else output

    shape = hidden_states.shape
    x = hidden_states.reshape(-1, shape[-1]).contiguous()
    if x.is_cuda:
        from invariant_kernel.kernels.common.moe.sm100_swiglu import sm100_cast_expert_weights_bf16

        w13_b, w2_b = sm100_cast_expert_weights_bf16(parameters[1], parameters[2])
        wire_params = (
            parameters[0].to(torch.bfloat16),
            w13_b,
            w2_b,
            *(p.to(torch.bfloat16) for p in parameters[3:]),
        )
    else:
        wire_params = tuple(p.to(torch.bfloat16) for p in parameters)
    output, *_ = _complete_moe_forward(
        x,
        *wire_params,
        max_tokens=self._qwen35_moe_max_tokens,
    )
    del wire_params
    output = output.view(shape)
    return rows.scatter(output) if rows is not None else output


_TEXT_LINEAR_OWNERS: frozenset[str] = frozenset(
    {"linear_attn", "self_attn", "shared_expert"}
)
_EXCLUDED_LINEAR_SUBTREES: frozenset[str] = frozenset({"visual", "mtp"})


def _is_text_linear(name: str, module: torch.nn.Module) -> bool:
    """Match Qwen3.5 text-backbone ``nn.Linear`` projections structurally.

    Matches ``lm_head`` plus decoder-layer projections under ``linear_attn.*``,
    ``self_attn.*``, ``mlp.shared_expert.*``, and ``mlp.shared_expert_gate``
    without hardcoding projection shapes, while excluding the vision tower
    (``visual.*``), MTP heads (``mtp.*``), and MoE routers (``mlp.gate``).
    """
    weight = getattr(module, "weight", None)
    if module.__class__.__name__ != "Linear" or not isinstance(weight, torch.Tensor):
        return False
    parts = name.split(".")
    if any(part in _EXCLUDED_LINEAR_SUBTREES for part in parts):
        return False
    if parts[-1] == "lm_head":
        return True
    if "layers" not in parts or len(parts) < 2:
        return False
    parent, leaf = parts[-2], parts[-1]
    if parent in _TEXT_LINEAR_OWNERS:
        return True
    return parent == "mlp" and leaf == "shared_expert_gate"


def install_qwen35_hf_forward(
    model: torch.nn.Module,
    *,
    strict: bool = True,
    max_tokens: int | None = None,
    fp8_w8a8: bool = False,
    fp8_use_ue8m0: bool = True,
    fp8_include_gdn: bool = False,
    fp8_include_lm_head: bool = False,
) -> dict[str, int]:
    """Bind the complete text forward without changing official Parameters."""
    from invariant_kernel.kernels.qwen35.moe import (
        QWEN35_MOE_STRUCTURAL_MAX_TOKENS,
    )
    from invariant_kernel.kernels.qwen35.moe_cute import qwen35_require_cute_api

    resolved_max_tokens = (
        QWEN35_MOE_STRUCTURAL_MAX_TOKENS if max_tokens is None else int(max_tokens)
    )
    if resolved_max_tokens <= 0 or resolved_max_tokens > QWEN35_MOE_STRUCTURAL_MAX_TOKENS:
        raise RuntimeError(
            "Qwen3.5 HF canonical CuTe MoE token capacity must be in "
            f"[1, {QWEN35_MOE_STRUCTURAL_MAX_TOKENS}], found {resolved_max_tokens}"
        )
    max_tokens = resolved_max_tokens

    text = _text_model(model)
    layers = list(getattr(text, "layers", ()))
    linear_layers = [
        layer
        for layer in layers
        if getattr(layer, "block_type", getattr(layer, "layer_type", None)) == "linear_attention"
    ]
    full_layers = [
        layer
        for layer in layers
        if getattr(layer, "block_type", getattr(layer, "layer_type", None)) == "full_attention"
    ]
    moes = [getattr(layer, "mlp", None) for layer in layers]
    zero_norms = [
        module
        for module in text.modules()
        if module.__class__.__name__ == "Qwen3_5MoeRMSNorm"
    ]
    gated_norms = [
        module
        for module in text.modules()
        if module.__class__.__name__ == "Qwen3_5MoeRMSNormGated"
    ]
    named_linears = [
        (name, module)
        for name, module in model.named_modules()
        if _is_text_linear(name, module)
    ]
    linears = [module for _, module in named_linears]
    census = {
        "layers": len(layers),
        "gdn_layers": len(linear_layers),
        "full_attention_layers": len(full_layers),
        "moe_layers": sum(module is not None for module in moes),
        "zero_centered_norms": len(zero_norms),
        "gdn_gated_norms": len(gated_norms),
        "shared_linears": len(linears),
        "fp32_A_log": sum(
            layer.linear_attn.A_log.dtype is torch.float32 for layer in linear_layers
        ),
    }
    expected = {
        "layers": 40,
        "gdn_layers": 30,
        "full_attention_layers": 10,
        "moe_layers": 40,
        "zero_centered_norms": 101,
        "gdn_gated_norms": 30,
        "shared_linears": 351,
        "fp32_A_log": 30,
    }
    bad_a_log = [
        index
        for index, layer in enumerate(linear_layers)
        if layer.linear_attn.A_log.dtype is not torch.float32
    ]
    if bad_a_log:
        raise RuntimeError(
            "Qwen3.5 invariant HF F requires checkpoint-exact FP32 A_log; "
            f"layers {bad_a_log[:8]} were already loaded in another dtype. Call "
            "prepare_qwen35_hf_load() before from_pretrained(), or use "
            "load_qwen35_hf_forward_model(). Casting the rounded Parameter back "
            "to FP32 is not an admissible repair."
        )
    if strict and census != expected:
        raise RuntimeError(f"Qwen3.5 HF operator census mismatch: {census}, expected {expected}")
    if any(module is not None for module in moes):
        qwen35_require_cute_api()

    if fp8_w8a8:
        from invariant_kernel.kernels.qwen35.moe_fp8 import (
            qwen35_is_fp8_linear_name,
        )

        for name, module in named_linears:
            use_fp8 = qwen35_is_fp8_linear_name(
                name,
                tuple(module.weight.shape),
                include_gdn=fp8_include_gdn,
                include_lm_head=fp8_include_lm_head,
            )
            module.forward = MethodType(
                _fp8_linear_forward if use_fp8 else _linear_forward, module
            )
            module._qwen35_invariant_linear = True
            module._qwen35_fp8_w8a8 = bool(use_fp8)
            module._qwen35_fp8_use_ue8m0 = bool(fp8_use_ue8m0)
    else:
        for module in linears:
            module.forward = MethodType(_linear_forward, module)
            module._qwen35_invariant_linear = True
    for module in zero_norms:
        module.forward = MethodType(_zero_centered_norm_forward, module)
        module._qwen35_invariant_norm = True
    for module in gated_norms:
        module.forward = MethodType(_gated_norm_forward, module)
        module._qwen35_invariant_gated_norm = True
    for layer in linear_layers:
        layer.linear_attn.forward = MethodType(_gdn_forward, layer.linear_attn)
        layer.linear_attn._qwen35_invariant_gdn = True
    for layer in full_layers:
        layer.self_attn.forward = MethodType(_attention_forward, layer.self_attn)
        layer.self_attn._qwen35_invariant_attention = True
    for module in moes:
        if not hasattr(module, "_qwen35_original_moe_forward"):
            module._qwen35_original_moe_forward = module.forward
        module.forward = MethodType(_moe_forward, module)
        module._qwen35_invariant_moe = True
        module._qwen35_moe_max_tokens = max_tokens
        module._qwen35_fp8_w8a8 = bool(fp8_w8a8)
        module._qwen35_fp8_use_ue8m0 = bool(fp8_use_ue8m0)
    # HF builds a causal mask for the native decoder, and under the default
    # sdpa dispatch it is a dense [batch, 1, tokens, tokens] boolean: quadratic
    # in the padded extent, 1.57 GiB at this arm's micro-batch, and never read.
    # Both token mixers are replaced below and consume only cu_seqlens. The
    # flash dispatch's mask function returns the 2D padding mask instead, or
    # None when nothing is padded, which is what the per-layer row validation
    # already accepts. Only mask construction changes: the attention function
    # registry this also selects is dead code once the forwards below are bound.
    # The native arm avoids the same cost with veomni_flash_attention_2_with_sp.
    owners = [text.config]
    root_config = getattr(model, "config", None)
    if root_config is not None and not any(root_config is o for o in owners):
        owners.append(root_config)
    for owner in owners:
        owner._attn_implementation = "flash_attention_2"
    from .row_metadata import install_row_metadata

    install_row_metadata(text, validator=_right_padded_lengths)
    from .chunked_output import install_chunked_output

    install_chunked_output(model)
    return census


__all__ = [
    "install_qwen35_hf_forward",
    "load_qwen35_hf_forward_model",
    "load_qwen35_hf_multimodal_forward_model",
    "preserve_qwen35_a_log_across_module_to",
    "prepare_qwen35_hf_load",
    "prepare_qwen35_hf_multimodal_load",
]
