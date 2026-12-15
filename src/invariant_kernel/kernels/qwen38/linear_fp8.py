# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Qwen3.8 SM100 FP8 W8A8 linear precision policy and FSDP canonical K-tree O-projection."""

from __future__ import annotations

import contextlib
from typing import Any

import torch

from ..common.arch import is_sm100
from ..common.fp8.linear import sm100_fp8_linear_eligible, sm100_fp8_linear_forward
from ..common.fp8.quant import FP8_BLOCK_SIZE, fp8_quantize_weight_128x128
from ..common.fp8.tp_tree_cute import sm100_fp8_tp_tree_cute_forward

SUPPORTED_FP8_O_PROJ_TP_SIZES: tuple[int, ...] = (1, 2, 4, 8)

_QWEN38_FP8_QSA_LEAVES: frozenset[str] = frozenset(
    {
        "q_proj",
        "k_proj",
        "v_proj",
        "index_qk_proj",
        "o_proj",
        "qkv_proj",
    }
)
_QWEN38_FP8_GDN_LEAVES: frozenset[str] = frozenset(
    {
        "in_proj_qkv",
        "in_proj_z",
        "in_proj_qkvz",
        "out_proj",
    }
)
_QWEN38_FP8_EXCLUDED_PARTS: frozenset[str] = frozenset(
    {
        "visual",
        "vision_tower",
        "vision_model",
        "shared_expert",
        "shared_expert_gate",
        "gr",
        "ple",
        "ple_embedding",
    }
)
_QWEN38_FP8_EXCLUDED_LEAVES: frozenset[str] = frozenset(
    {
        "shared_expert_gate",
        "in_proj_b",
        "in_proj_a",
        "in_proj_ba",
        "gate",
        "router",
    }
)


def qwen38_is_fp8_linear_name(
    name: str,
    weight_shape: tuple[int, int],
    *,
    include_gdn: bool = False,
    include_lm_head: bool = False,
) -> bool:
    """Return True when a Qwen3.8 linear module/parameter should use SM100 FP8 W8A8 forward."""
    if len(weight_shape) != 2:
        return False
    out_features, in_features = int(weight_shape[0]), int(weight_shape[1])
    if not sm100_fp8_linear_eligible(in_features, out_features):
        return False

    parts = [part for part in name.split(".") if part]
    if not parts:
        return False
    if parts[-1] == "weight":
        parts = parts[:-1]
        if not parts:
            return False

    for part in parts:
        if (
            part in _QWEN38_FP8_EXCLUDED_PARTS
            or "hyper_connection" in part
            or "ple_embedding" in part
            or part.startswith("gr_")
            or part.startswith("ple_")
        ):
            return False

    leaf = parts[-1]
    if leaf in _QWEN38_FP8_EXCLUDED_LEAVES:
        return False
    if len(parts) >= 2 and parts[-2:] == ["mlp", "gate"]:
        return False
    if leaf == "lm_head":
        return bool(include_lm_head)
    if leaf in _QWEN38_FP8_QSA_LEAVES:
        return True
    if leaf in _QWEN38_FP8_GDN_LEAVES:
        return bool(include_gdn)
    return False


def _validate_fp8_o_projection_inputs(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    *,
    tp_size: int,
    use_ue8m0: bool,
    output: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, int, int, int]:
    if isinstance(tp_size, bool) or tp_size not in SUPPORTED_FP8_O_PROJ_TP_SIZES:
        raise ValueError(
            f"qwen38_fp8_fsdp_o_projection requires tp_size in {SUPPORTED_FP8_O_PROJ_TP_SIZES}, "
            f"got {tp_size!r}"
        )
    if not use_ue8m0:
        raise ValueError(
            "SM100 DeepGEMM FP8 W8A8 requires UE8M0 hardware scales (use_ue8m0=True); "
            "unpacked FP32 scales are unsupported on SM100"
        )
    if hidden_states.ndim < 2 or weight.ndim != 2:
        raise ValueError(
            f"qwen38_fp8_fsdp_o_projection requires >=2D hidden_states and 2D weight, "
            f"got hidden={tuple(hidden_states.shape)} weight={tuple(weight.shape)}"
        )
    k = int(hidden_states.shape[-1])
    n, k_w = int(weight.shape[0]), int(weight.shape[1])
    if k != k_w:
        raise ValueError(f"Inner dimension mismatch: hidden K={k}, weight K={k_w}")
    if k <= 0 or k % tp_size != 0:
        raise ValueError(f"K={k} must be positive and divisible by tp_size={tp_size}")
    k_leaf = k // tp_size
    if k_leaf % FP8_BLOCK_SIZE != 0 or not sm100_fp8_linear_eligible(k_leaf, n):
        raise ValueError(
            f"Per-leaf O-projection shape [N={n}, K_leaf={k_leaf}] is ineligible for SM100 FP8 "
            f"(requires K_leaf % {FP8_BLOCK_SIZE} == 0, N >= 64, N % 64 == 0)"
        )
    if hidden_states.dtype is not torch.bfloat16:
        raise ValueError(
            f"qwen38_fp8_fsdp_o_projection requires BF16 hidden_states, got {hidden_states.dtype}"
        )
    if weight.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(
            f"qwen38_fp8_fsdp_o_projection requires BF16 or FP32 weight, got {weight.dtype}"
        )
    dev = hidden_states.device
    if not hidden_states.is_cuda or weight.device != dev or not is_sm100(dev):
        raise RuntimeError(
            "qwen38_fp8_fsdp_o_projection requires SM100 CUDA tensors on a single device"
        )

    m = hidden_states.numel() // k
    x_2d = (
        hidden_states
        if (hidden_states.ndim == 2 and hidden_states.is_contiguous())
        else hidden_states.reshape(m, k).contiguous()
    )
    expected_out_shape = (*hidden_states.shape[:-1], n)
    if output is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "qwen38_fp8_fsdp_o_projection output must be preallocated before graph capture"
            )
        out_tensor = torch.empty(expected_out_shape, dtype=torch.bfloat16, device=dev)
    else:
        if (
            tuple(output.shape) != expected_out_shape
            or output.dtype is not torch.bfloat16
            or output.device != dev
            or not output.is_contiguous()
        ):
            raise ValueError(
                f"qwen38_fp8_fsdp_o_projection output must be contiguous BF16 {expected_out_shape}"
            )
        out_tensor = output
    return x_2d, out_tensor, m, n, k_leaf


def qwen38_fp8_fsdp_o_projection(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    *,
    tp_size: int = 4,
    use_ue8m0: bool = True,
    output: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run F-side FP8 W8A8 O-projection reproducing rollout's TP binary reduction tree at 0-ULP.

    For ``tp_size in {2, 4, 8}``, executes a single-pass weight quantizer, single-pass
    activation quantizer, and fused SM100 CuTe ``tcgen05`` block-scaled virtual K-tree
    GEMM (folding canonical BF16 binary-tree reductions directly in epilogue registers)
    with exact ``0-ULP`` parity against per-rank :func:`sm100_fp8_linear_forward` plus
    ``canonical_bf16_tree_reduce``.
    """
    x_2d, out_tensor, m, n, _k_leaf = _validate_fp8_o_projection_inputs(
        hidden_states,
        weight,
        tp_size=tp_size,
        use_ue8m0=use_ue8m0,
        output=output,
    )
    if m == 0:
        return out_tensor

    dev = x_2d.device
    out_2d = out_tensor.view(m, n)
    dev_idx = dev.index
    need_dev_ctx = dev_idx is not None and dev_idx != torch.cuda.current_device()
    dev_ctx = torch.cuda.device(dev) if need_dev_ctx else contextlib.nullcontext()

    with dev_ctx:
        if tp_size == 1:
            w_contig = weight if weight.is_contiguous() else weight.contiguous()
            w_fp8, w_scale = fp8_quantize_weight_128x128(
                w_contig,
                use_ue8m0=use_ue8m0,
                round_bf16=True,
                transform_for_deepgemm=True,
            )
            sm100_fp8_linear_forward(x_2d, w_fp8, w_scale, use_ue8m0=use_ue8m0, out=out_2d)
            return out_tensor

        sm100_fp8_tp_tree_cute_forward(
            x_2d,
            weight,
            out_2d,
            tp_size=tp_size,
        )

    return out_tensor


class _Qwen38Fp8FsdpoProjFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        hidden_states: torch.Tensor,
        weight: torch.Tensor,
        tp_size: int,
        use_ue8m0: bool,
    ) -> torch.Tensor:
        out = qwen38_fp8_fsdp_o_projection(
            hidden_states,
            weight,
            tp_size=tp_size,
            use_ue8m0=use_ue8m0,
        )
        ctx.input_shape = hidden_states.shape
        ctx.save_for_backward(hidden_states, weight)
        return out

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor):
        if not any(ctx.needs_input_grad[:2]):
            return None, None, None, None
        if grad_output.is_cuda:
            torch.cuda.set_device(grad_output.device)
        hidden_states, weight = ctx.saved_tensors
        k = int(weight.shape[1])
        n = int(weight.shape[0])
        m = hidden_states.numel() // k
        if m == 0:
            grad_x = (
                torch.empty_like(hidden_states) if ctx.needs_input_grad[0] else None
            )
            grad_w = torch.zeros_like(weight) if ctx.needs_input_grad[1] else None
            return grad_x, grad_w, None, None

        grad_bf16 = grad_output.reshape(m, n)
        if grad_bf16.dtype is not torch.bfloat16 or not grad_bf16.is_contiguous():
            grad_bf16 = grad_bf16.to(torch.bfloat16).contiguous()

        grad_x = None
        grad_w = None
        if ctx.needs_input_grad[0]:
            w_bf16 = weight if weight.dtype is torch.bfloat16 else weight.to(torch.bfloat16)
            grad_x = torch.mm(grad_bf16, w_bf16).view(ctx.input_shape)
            if hidden_states.dtype is not torch.bfloat16:
                grad_x = grad_x.to(hidden_states.dtype)
        if ctx.needs_input_grad[1]:
            x_bf16 = hidden_states.reshape(m, k)
            if x_bf16.dtype is not torch.bfloat16 or not x_bf16.is_contiguous():
                x_bf16 = x_bf16.to(torch.bfloat16).contiguous()
            grad_w = torch.mm(grad_bf16.t(), x_bf16)
            if weight.dtype is not torch.bfloat16:
                grad_w = grad_w.to(weight.dtype)
        return grad_x, grad_w, None, None


def qwen38_fp8_fsdp_o_projection_autograd(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    *,
    tp_size: int = 4,
    use_ue8m0: bool = True,
) -> torch.Tensor:
    """Apply F-side FP8 W8A8 canonical K-tree O-projection with exact STE BF16 backward."""
    if torch.is_grad_enabled() and (hidden_states.requires_grad or weight.requires_grad):
        return _Qwen38Fp8FsdpoProjFn.apply(hidden_states, weight, tp_size, use_ue8m0)
    return qwen38_fp8_fsdp_o_projection(
        hidden_states,
        weight,
        tp_size=tp_size,
        use_ue8m0=use_ue8m0,
    )


__all__ = [
    "SUPPORTED_FP8_O_PROJ_TP_SIZES",
    "qwen38_fp8_fsdp_o_projection",
    "qwen38_fp8_fsdp_o_projection_autograd",
    "qwen38_is_fp8_linear_name",
]
