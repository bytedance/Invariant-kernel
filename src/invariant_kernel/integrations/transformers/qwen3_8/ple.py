# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Qwen3.8 HF/FSDP PLE grouped norms and fixed gate reduction."""

from __future__ import annotations

from types import MethodType
import math

import torch

from invariant_kernel.kernels.common.arch import is_sm100
from invariant_kernel.kernels.qwen38.gr.gated_residual import (
    QWEN38_GR_RMS_NORM_PROVIDER,
)
from invariant_kernel.kernels.qwen38.spec import (
    ALL_QWEN4_SPECS,
    Qwen4ModelSpec,
    resolve_qwen4_spec,
)


_PLE_CLASS = "Qwen4ExpTextPLELayer"
_PLE_MODULES = 1
_PLE_NORMS_PER_MODULE = 3
_ALLOWED_PLE_HIDDEN_SIZES: frozenset[int] = frozenset(
    s.hidden_size for s in ALL_QWEN4_SPECS
)


def _ple_forward(self, hidden_states, input_ids, past_key_values, conv_mask=None, **_kwargs):
    from invariant_kernel.kernels.common.reductions import sum_last_dim
    from transformers.models.qwen4_exp.modeling_qwen4_exp import apply_mask_to_padding_states
    from .row_metadata import current_rows

    rows = current_rows()
    if rows is not None and rows.packed:
        if past_key_values is not None:
            raise RuntimeError("Qwen3.8 packed PLE forward is stateless")
        valid_tokens = rows.valid_tokens
        if valid_tokens <= 0:
            raise RuntimeError("Qwen3.8 packed PLE forward requires positive valid tokens")
        valid_hidden = hidden_states[:, :valid_tokens]
        emb_parts = []
        cursor = 0
        for length in rows.lengths:
            if length <= 0:
                raise RuntimeError("Qwen3.8 packed PLE forward rejects empty subsequences")
            emb_parts.append(self.ple_embedding(input_ids[:, cursor : cursor + length], None))
            cursor += length
        embeddings = torch.cat(emb_parts, dim=1) if len(emb_parts) > 1 else emb_parts[0]
        if not hidden_states.is_cuda and self._qwen38_ple_allow_reference_on_cpu:
            key = self.norm_key(self.key_proj(embeddings)).unflatten(-1, (self.hc_count, self.hidden_size))
            value = self.value_proj(embeddings)
            query = self.norm_query(valid_hidden).unflatten(-1, (self.hc_count, self.hidden_size))
            gate = (key * query).sum(dim=-1, keepdim=True) / math.sqrt(self.hidden_size)
        else:
            key = self.norm_key(self.key_proj(embeddings)).unflatten(-1, (self.hc_count, self.hidden_size))
            value = self.value_proj(embeddings)
            query = self.norm_query(valid_hidden).unflatten(-1, (self.hc_count, self.hidden_size))
            gate = sum_last_dim(key * query) / math.sqrt(self.hidden_size)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gated_value = torch.sigmoid(gate) * value.unsqueeze(-2)
        normalized = self.norm_conv(gated_value.flatten(-2))
        gated_value = gated_value.flatten(-2)
        conv_parts = []
        cursor = 0
        for length in rows.lengths:
            conv_parts.append(self._short_conv(normalized[:, cursor : cursor + length], None))
            cursor += length
        conv_out = torch.cat(conv_parts, dim=1) if len(conv_parts) > 1 else conv_parts[0]
        valid_out = gated_value + conv_out
        return rows.scatter(valid_out.squeeze(0))

    if not hidden_states.is_cuda and self._qwen38_ple_allow_reference_on_cpu:
        return self._qwen38_ple_original_forward(hidden_states, input_ids, past_key_values, conv_mask)
    embeddings = self.ple_embedding(input_ids, past_key_values)
    key = self.norm_key(self.key_proj(embeddings)).unflatten(-1, (self.hc_count, self.hidden_size))
    value = self.value_proj(embeddings)
    query = self.norm_query(hidden_states).unflatten(-1, (self.hc_count, self.hidden_size))
    gate = sum_last_dim(key * query) / math.sqrt(self.hidden_size)
    gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
    gated_value = torch.sigmoid(gate) * value.unsqueeze(-2)
    normalized = self.norm_conv(gated_value.flatten(-2))
    gated_value = gated_value.flatten(-2)
    if conv_mask is not None:
        gated_value = apply_mask_to_padding_states(gated_value, conv_mask)
        normalized = apply_mask_to_padding_states(normalized, conv_mask)
    return gated_value + self._short_conv(normalized, past_key_values)


def _ple_norm_forward(
    self: torch.nn.Module,
    hidden_states: torch.Tensor,
) -> torch.Tensor:
    if not hidden_states.is_cuda:
        if self._qwen38_ple_allow_reference_on_cpu:
            return self._qwen38_ple_original_forward(hidden_states)
        raise RuntimeError(
            "Qwen3.8 invariant PLE RMSNorm requires B200/SM100 CUDA; "
            "the CPU reference is test-only"
        )
    from invariant_kernel.kernels.qwen38.gr.gated_residual import (
        qwen38_gr_grouped_rms_norm_forward,
    )

    wire_weight = self.weight.to(
        device=hidden_states.device,
        dtype=torch.bfloat16,
    ).contiguous()
    return qwen38_gr_grouped_rms_norm_forward(
        hidden_states.contiguous(),
        wire_weight,
        float(self.eps),
    )


def _ple_key_proj_forward(
    self: torch.nn.Module,
    embeddings: torch.Tensor,
) -> torch.Tensor:
    """Run PLE key_proj (4H, H) via 0-ULP SM100 controlled linear on B200, falling back off-SM100."""
    hidden_size = int(embeddings.shape[-1])
    hyper_size = 4 * hidden_size
    if (
        embeddings.is_cuda
        and embeddings.dtype is torch.bfloat16
        and hidden_size in _ALLOWED_PLE_HIDDEN_SIZES
        and self.bias is None
        and tuple(self.weight.shape) == (hyper_size, hidden_size)
        and is_sm100(embeddings.device)
    ):
        from invariant_kernel.integrations.transformers.controlled_linear import controlled_linear
        from invariant_kernel.kernels.qwen38.linear_sm100 import (
            run_qwen38_vllm_sm100_linear_into,
        )

        def _forward_gemm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            out = torch.empty(
                (x.shape[0], hyper_size),
                device=x.device,
                dtype=torch.bfloat16,
            )
            run_qwen38_vllm_sm100_linear_into(x, w, out)
            return out

        return controlled_linear(
            embeddings,
            self.weight,
            _forward_gemm,
            allow_cpu_reference=False,
        )
    return self._qwen38_ple_key_proj_original_forward(embeddings)


def _install_key_proj(module: torch.nn.Module) -> None:
    key_proj = getattr(module, "key_proj", None)
    if not isinstance(key_proj, torch.nn.Linear):
        return
    if not hasattr(key_proj, "_qwen38_ple_key_proj_original_forward"):
        key_proj._qwen38_ple_key_proj_original_forward = key_proj.forward
        key_proj.forward = MethodType(_ple_key_proj_forward, key_proj)
    key_proj._qwen38_ple_key_proj_provider = "qwen38_ple_key_sm100_linear"


def _ple_value_proj_forward(
    self: torch.nn.Module,
    embeddings: torch.Tensor,
) -> torch.Tensor:
    """Run PLE value_proj (H, H) via 0-ULP SM100 controlled linear on B200, falling back off-SM100."""
    hidden_size = int(embeddings.shape[-1])
    if (
        embeddings.is_cuda
        and embeddings.dtype is torch.bfloat16
        and hidden_size in _ALLOWED_PLE_HIDDEN_SIZES
        and self.bias is None
        and tuple(self.weight.shape) == (hidden_size, hidden_size)
        and is_sm100(embeddings.device)
    ):
        from invariant_kernel.integrations.transformers.controlled_linear import controlled_linear
        from invariant_kernel.kernels.qwen38.linear_sm100 import (
            run_qwen38_ple_value_sm100_linear_into,
        )

        def _forward_gemm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            out = torch.empty(
                (x.shape[0], hidden_size),
                device=x.device,
                dtype=torch.bfloat16,
            )
            run_qwen38_ple_value_sm100_linear_into(x, w, out)
            return out

        return controlled_linear(
            embeddings,
            self.weight,
            _forward_gemm,
            allow_cpu_reference=False,
        )
    return self._qwen38_ple_value_proj_original_forward(embeddings)


def _install_value_proj(module: torch.nn.Module) -> None:
    value_proj = getattr(module, "value_proj", None)
    if not isinstance(value_proj, torch.nn.Linear):
        return
    if not hasattr(value_proj, "_qwen38_ple_value_proj_original_forward"):
        value_proj._qwen38_ple_value_proj_original_forward = value_proj.forward
        value_proj.forward = MethodType(_ple_value_proj_forward, value_proj)
    value_proj._qwen38_ple_value_proj_provider = "qwen38_ple_value_sm100_linear"


def _install_norm(
    norm: torch.nn.Module,
    *,
    name: str,
    allow_reference_on_cpu: bool,
    expected_hidden_size: int | None = None,
) -> None:
    group_size = int(getattr(norm, "group_size", -1))
    if expected_hidden_size is not None:
        if group_size != expected_hidden_size:
            raise RuntimeError(
                f"Qwen4 PLE {name} requires group_size={expected_hidden_size}, got {group_size}"
            )
    elif group_size not in _ALLOWED_PLE_HIDDEN_SIZES:
        raise RuntimeError(
            f"Qwen4 PLE {name} requires group_size in {sorted(_ALLOWED_PLE_HIDDEN_SIZES)}, "
            f"got {group_size}"
        )
    expected_hyper = 4 * group_size
    weight = getattr(norm, "weight", None)
    if not isinstance(weight, torch.Tensor) or tuple(weight.shape) != (expected_hyper,):
        observed = None if weight is None else tuple(weight.shape)
        raise RuntimeError(
            f"Qwen4 PLE {name}.weight must have shape ({expected_hyper},), got {observed}"
        )
    if float(getattr(norm, "eps", -1.0)) != 1e-6:
        raise RuntimeError(f"Qwen4 PLE {name} requires eps=1e-6")
    if not hasattr(norm, "_qwen38_ple_original_forward"):
        norm._qwen38_ple_original_forward = norm.forward
        norm.forward = MethodType(_ple_norm_forward, norm)
    norm._qwen38_ple_allow_reference_on_cpu = bool(allow_reference_on_cpu)
    norm._qwen38_ple_norm_name = name
    norm._qwen38_ple_norm_provider = QWEN38_GR_RMS_NORM_PROVIDER


def install_qwen38_ple_hf_forward(
    model: torch.nn.Module,
    *,
    strict: bool = True,
    allow_reference_on_cpu: bool = False,
    spec: Qwen4ModelSpec | None = None,
) -> dict[str, int | str]:
    """Bind shared PLE norms and gate sum before FSDP inventories Parameters."""

    resolved_spec = spec
    if resolved_spec is None:
        try:
            resolved_spec = resolve_qwen4_spec(model)
        except ValueError:
            resolved_spec = None
    expected_hidden_size = None if resolved_spec is None else resolved_spec.hidden_size
    expected_ple_modules = (
        len(resolved_spec.ple_layer_ids) if resolved_spec is not None else _PLE_MODULES
    )

    modules = norms = 0
    for module in model.modules():
        if module.__class__.__name__ != _PLE_CLASS:
            continue
        mod_hidden = getattr(module, "hidden_size", None)
        target_hidden = (
            expected_hidden_size
            if expected_hidden_size is not None
            else (int(mod_hidden) if mod_hidden is not None else None)
        )
        for name in ("norm_key", "norm_query", "norm_conv"):
            _install_norm(
                getattr(module, name),
                name=name,
                allow_reference_on_cpu=allow_reference_on_cpu,
                expected_hidden_size=target_hidden,
            )
            norms += 1
        _install_key_proj(module)
        _install_value_proj(module)
        module._qwen38_ple_provider = "shared_hc4_grouped_rmsnorm"
        if not hasattr(module, "_qwen38_ple_original_forward"):
            module._qwen38_ple_original_forward = module.forward
            module.forward = MethodType(_ple_forward, module)
        module._qwen38_ple_allow_reference_on_cpu = bool(allow_reference_on_cpu)
        module._qwen38_ple_gate_provider = "fixed_row_sum_last_dim"
        modules += 1

    if strict and (
        modules != expected_ple_modules
        or norms != expected_ple_modules * _PLE_NORMS_PER_MODULE
    ):
        raise RuntimeError(
            f"Qwen4 expected {expected_ple_modules} PLE module(s) / "
            f"{expected_ple_modules * _PLE_NORMS_PER_MODULE} grouped norms, "
            f"found {modules} / {norms}"
        )
    return {
        "ple_modules": modules,
        "norms": norms,
        "norm_provider": QWEN38_GR_RMS_NORM_PROVIDER,
        "module_glue": "transformers_eager_fixed_gate_sum",
        "backward_provider": "registered_grouped_rmsnorm_vjp",
        "admission": "naked_hf_only",
    }


__all__ = ["install_qwen38_ple_hf_forward"]
