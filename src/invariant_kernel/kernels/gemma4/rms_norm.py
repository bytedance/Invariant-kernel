# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Shared invariant RMSNorm forward for Gemma 4 26B-A4B.

This is the device-arithmetic owner.  Rollout and training frontends are
responsible for their own module registration, Parameter state, and autograd
or cache lifecycle.
"""

from __future__ import annotations
from ..common.arch import is_sm100

import torch
import triton
import triton.language as tl

from ..common.rms_norm import sm100_rms_norm_backward, sm100_rms_norm_forward

GEMMA4_26B_RMS_NORM_WIDTHS = (256, 512, 2816)
GEMMA4_26B_RMS_NORM_BLOCK_SIZE = 1024


@triton.jit
def _gemma4_norm_sum(v, WIDTH: tl.constexpr):
    # Parallelize physical tiles, then reproduce ((0 + p0) + p1) + p2.
    # The fourth 1024-lane tile is padding, not an extra arithmetic region.
    if WIDTH > 1024:
        p = tl.sum(tl.reshape(v, (4, 1024)), 1)
        t = tl.full((1,), 0, tl.float32)
        for j in tl.static_range(3):
            t = t + tl.gather(p, tl.full((1,), j, tl.int32), 0)
        return tl.sum(t, 0)
    else:
        return tl.sum(v, 0)


@triton.jit
def _gemma4_post_resident(
    X, R, W0, W1, W2, W3, ROOT, Y0, Y1, Y2, Y3, EPS: tl.constexpr, H: tl.constexpr
):
    r = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, 4096 if H > 1024 else 1024)
    ok = c < H
    x = tl.load(X + r * H + c, ok, 0).to(tl.float32)
    inv = 1.0 / tl.sqrt(_gemma4_norm_sum(x * x, H) / H + EPS)
    w0 = tl.load(W0 + c, ok, 1).to(tl.float32)
    post = (x * inv * w0).to(tl.bfloat16).to(tl.float32)
    residual = tl.load(R + r * H + c, ok, 0).to(tl.float32)
    rb = (post + residual).to(tl.bfloat16)
    rf = rb.to(tl.float32)
    inv2 = 1.0 / tl.sqrt(_gemma4_norm_sum(tl.where(ok, rf * rf, 0), H) / H + EPS)
    n = rf * inv2
    a = (n * tl.load(W1 + c, ok, 1).to(tl.float32)).to(tl.bfloat16)
    root = tl.load(ROOT).to(tl.bfloat16).to(tl.float32)
    b = (n.to(tl.bfloat16).to(tl.float32) * root).to(tl.bfloat16)
    b = (b.to(tl.float32) * tl.load(W2 + c, ok, 1).to(tl.float32)).to(tl.bfloat16)
    d = (n * tl.load(W3 + c, ok, 1).to(tl.float32)).to(tl.bfloat16)
    tl.store(Y0 + r * H + c, rb, ok)
    tl.store(Y1 + r * H + c, a, ok)
    tl.store(Y2 + r * H + c, b, ok)
    tl.store(Y3 + r * H + c, d, ok)


@triton.jit
def _gemma4_tail_resident(X, WX, Z, WZ, WF, R, SC, Y, N, E0, E1, E2, H: tl.constexpr):
    r = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, 4096 if H > 1024 else 1024)
    ok = c < H
    x = tl.load(X + r * H + c, ok, 0).to(tl.float32)
    z = tl.load(Z + r * H + c, ok, 0).to(tl.float32)
    ix = 1.0 / tl.sqrt(_gemma4_norm_sum(x * x, H) / N + E0)
    iz = 1.0 / tl.sqrt(_gemma4_norm_sum(z * z, H) / N + E1)
    nx = (x * ix * tl.load(WX + c, ok, 1).to(tl.float32)).to(tl.bfloat16)
    nz = (z * iz * tl.load(WZ + c, ok, 1).to(tl.float32)).to(tl.bfloat16)
    combined = (nx.to(tl.float32) + nz.to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    ic = 1.0 / tl.sqrt(
        _gemma4_norm_sum(tl.where(ok, combined * combined, 0), H) / N + E2
    )
    nf = (
        (combined * ic * tl.load(WF + c, ok, 1).to(tl.float32))
        .to(tl.bfloat16)
        .to(tl.float32)
    )
    res = tl.load(R + r * H + c, ok, 0).to(tl.float32)
    y = (nf + res).to(tl.bfloat16).to(tl.float32) * tl.load(SC).to(tl.float32)
    tl.store(Y + r * H + c, y, ok)


def gemma4_26b_a4b_rms_norm_reference(
    hidden_states: torch.Tensor,
    weight: torch.Tensor | None,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Literal Transformers 5.12.1 semantic reference."""
    hidden_states_f32 = hidden_states.float()
    mean_squared = hidden_states_f32.pow(2).mean(-1, keepdim=True) + eps
    output = hidden_states_f32 * torch.pow(mean_squared, -0.5)
    if weight is not None:
        output = output * weight.float()
    return output.to(hidden_states.dtype)


def _validate_gemma4_26b_rms_norm(
    hidden_states: torch.Tensor,
    weight: torch.Tensor | None,
) -> None:
    if not hidden_states.is_cuda:
        raise RuntimeError("Gemma 4 invariant RMSNorm requires CUDA")
    if not is_sm100(hidden_states.device):
        raise RuntimeError("Gemma 4 invariant RMSNorm supports only B200/SM100")
    if hidden_states.dtype is not torch.bfloat16:
        raise RuntimeError("Gemma 4 invariant RMSNorm requires BF16 activations")
    if (
        hidden_states.ndim == 0
        or hidden_states.shape[-1] not in GEMMA4_26B_RMS_NORM_WIDTHS
    ):
        raise RuntimeError(
            "Gemma 4 invariant RMSNorm supports only widths "
            f"{GEMMA4_26B_RMS_NORM_WIDTHS}, got {tuple(hidden_states.shape)}"
        )
    if weight is not None:
        if weight.shape != (hidden_states.shape[-1],):
            raise RuntimeError(
                "Gemma 4 invariant RMSNorm weight shape must match the last dimension"
            )
        if weight.device != hidden_states.device or weight.dtype is not torch.bfloat16:
            raise RuntimeError(
                "Gemma 4 invariant RMSNorm weight must be BF16 on the activation device"
            )


def gemma4_26b_a4b_rms_norm_forward(
    hidden_states: torch.Tensor,
    weight: torch.Tensor | None,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Run the target-scoped fixed-DAG RMSNorm forward.

    The function is forward-only by design.  Training owns the mathematical
    backward and may keep an FP32 master Parameter while passing a BF16
    materialization here.
    """
    _validate_gemma4_26b_rms_norm(hidden_states, weight)
    return sm100_rms_norm_forward(
        hidden_states,
        weight,
        eps,
        zero_centered=False,
        use_rsqrt=False,
        use_gemma_sum=True,
    )


def gemma4_26b_a4b_post_attention_region_forward(
    attention_output: torch.Tensor,
    residual: torch.Tensor,
    post_attention_weight: torch.Tensor,
    dense_weight: torch.Tensor,
    router_scale: torch.Tensor,
    expert_weight: torch.Tensor,
    root_size: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run the exact inference region feeding Gemma 4's three FF branches.

    Returns the post-attention residual plus the dense, router, and expert
    inputs.  No Parameter is packed or remapped; all four outputs preserve the
    standalone graph's BF16 materialization boundaries.
    """
    for tensor, weight, name in (
        (attention_output, post_attention_weight, "post_attention"),
        (attention_output, dense_weight, "dense"),
        (attention_output, router_scale, "router"),
        (attention_output, expert_weight, "expert"),
    ):
        _validate_gemma4_26b_rms_norm(tensor, weight)
        if tensor.shape != attention_output.shape:
            raise RuntimeError(
                f"Gemma 4 post-attention region {name} shape must match input"
            )
    if residual.shape != attention_output.shape:
        raise RuntimeError(
            "Gemma 4 post-attention region residual shape must match input"
        )
    if (
        residual.device != attention_output.device
        or residual.dtype is not torch.bfloat16
    ):
        raise RuntimeError(
            "Gemma 4 post-attention region residual must be BF16 on the "
            "activation device"
        )
    if (
        root_size.numel() != 1
        or root_size.device != attention_output.device
        or root_size.dtype not in (torch.bfloat16, torch.float32)
    ):
        raise RuntimeError(
            "Gemma 4 post-attention region root size must be one BF16/FP32 "
            "value on the activation device"
        )

    original_shape = attention_output.shape
    attention_2d = attention_output.reshape(-1, original_shape[-1]).contiguous()
    residual_2d = residual.reshape(-1, original_shape[-1]).contiguous()
    outputs = tuple(torch.empty_like(attention_2d) for _ in range(4))
    if attention_2d.shape[0]:
        _gemma4_post_resident[(attention_2d.shape[0],)](
            attention_2d,
            residual_2d,
            post_attention_weight.contiguous(),
            dense_weight.contiguous(),
            router_scale.contiguous(),
            expert_weight.contiguous(),
            root_size.contiguous(),
            *outputs,
            eps,
            attention_2d.shape[1],
        )
    return tuple(output.reshape(original_shape) for output in outputs)


def gemma4_26b_a4b_moe_tail_forward(
    dense_hidden_states: torch.Tensor,
    dense_weight: torch.Tensor,
    moe_hidden_states: torch.Tensor,
    moe_weight: torch.Tensor,
    final_weight: torch.Tensor,
    residual: torch.Tensor,
    layer_scalar: torch.Tensor,
    dense_eps: float = 1e-6,
    moe_eps: float = 1e-6,
    final_eps: float = 1e-6,
) -> torch.Tensor:
    """Fuse the inference-only Gemma 4 MoE tail into one exact region.

    The logical region is ``norm(dense) + norm(moe)``, followed by the final
    ``norm + residual`` and layer scalar.  Explicit BF16 casts preserve all
    four materialization boundaries from the unfused operator graph.
    """
    _validate_gemma4_26b_rms_norm(dense_hidden_states, dense_weight)
    for name, tensor, weight in (
        ("moe", moe_hidden_states, moe_weight),
        ("final", dense_hidden_states, final_weight),
    ):
        _validate_gemma4_26b_rms_norm(tensor, weight)
        if tensor.shape != dense_hidden_states.shape:
            raise RuntimeError(
                f"Gemma 4 fused MoE tail {name} shape must match the dense branch"
            )
    if residual.shape != dense_hidden_states.shape:
        raise RuntimeError(
            "Gemma 4 fused MoE tail residual shape must match the branches"
        )
    if (
        residual.device != dense_hidden_states.device
        or residual.dtype is not torch.bfloat16
    ):
        raise RuntimeError(
            "Gemma 4 fused MoE tail residual must be BF16 on the activation device"
        )
    if (
        layer_scalar.numel() != 1
        or layer_scalar.device != dense_hidden_states.device
        or layer_scalar.dtype is not torch.bfloat16
    ):
        raise RuntimeError(
            "Gemma 4 fused MoE tail layer scalar must be one BF16 value on "
            "the activation device"
        )

    original_shape = dense_hidden_states.shape
    dense_2d = dense_hidden_states.reshape(-1, original_shape[-1]).contiguous()
    moe_2d = moe_hidden_states.reshape(-1, original_shape[-1]).contiguous()
    residual_2d = residual.reshape(-1, original_shape[-1]).contiguous()
    output = torch.empty_like(dense_2d)
    if dense_2d.shape[0]:
        _gemma4_tail_resident[(dense_2d.shape[0],)](
            dense_2d,
            dense_weight.contiguous(),
            moe_2d,
            moe_weight.contiguous(),
            final_weight.contiguous(),
            residual_2d,
            layer_scalar.contiguous(),
            output,
            dense_2d.shape[1],
            dense_eps,
            moe_eps,
            final_eps,
            dense_2d.shape[1],
        )
    return output.reshape(original_shape)


def gemma4_26b_a4b_rms_norm_math_backward(
    hidden_states: torch.Tensor,
    grad_output: torch.Tensor,
    weight: torch.Tensor | None,
    eps: float = 1e-6,
    *,
    needs_input_grad: bool = True,
    needs_weight_grad: bool = True,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Deterministic non-atomic SM100 mathematical RMSNorm backward.

    Matches ``_reference_rms_norm_backward`` semantics: loads BF16 forward
    weights cleanly, computes FP32 gradients deterministically via 2-stage
    split-M reduction, and rounds weight gradients at the BF16 cast boundary
    before storing in the master Parameter's dtype.
    """
    if (
        not hidden_states.is_cuda
        or hidden_states.dtype is not torch.bfloat16
        or hidden_states.ndim < 1
        or grad_output.shape != hidden_states.shape
        or grad_output.device != hidden_states.device
        or grad_output.dtype is not torch.bfloat16
    ):
        raise RuntimeError(
            "Gemma 4 mathematical RMSNorm backward requires matching CUDA BF16 "
            "activation and gradient tensors"
        )
    if not is_sm100(hidden_states.device):
        raise RuntimeError(
            "Gemma 4 mathematical RMSNorm backward supports only B200/SM100"
        )
    original_shape = hidden_states.shape
    width = original_shape[-1]
    if width not in GEMMA4_26B_RMS_NORM_WIDTHS:
        raise RuntimeError(
            "Gemma 4 mathematical RMSNorm backward supports only widths "
            f"{GEMMA4_26B_RMS_NORM_WIDTHS}, got {tuple(original_shape)}"
        )
    if weight is not None and (
        weight.shape != (width,)
        or weight.device != hidden_states.device
        or weight.dtype not in (torch.bfloat16, torch.float32)
    ):
        raise RuntimeError(
            "Gemma 4 mathematical RMSNorm backward weight must be 1D BF16/FP32 "
            "on the activation device"
        )

    return sm100_rms_norm_backward(
        hidden_states,
        grad_output,
        weight,
        eps,
        needs_input_grad=needs_input_grad,
        needs_weight_grad=needs_weight_grad,
        zero_centered=False,
        round_weight_to_input=True,
        cast_dw_to_input_dtype=True,
        wide_schedule="gemma4",
    )


def gemma4_rms_norm_backward(
    hidden_states: torch.Tensor,
    grad_output: torch.Tensor,
    weight: torch.Tensor | None,
    eps: float,
    *,
    needs_input_grad: bool,
    needs_weight_grad: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Return gradients with small grouped FP32 scale-gradient workspace."""
    if (
        not hidden_states.is_cuda
        or hidden_states.dtype != torch.bfloat16
        or hidden_states.ndim < 1
        or grad_output.shape != hidden_states.shape
        or grad_output.device != hidden_states.device
        or grad_output.dtype != hidden_states.dtype
    ):
        raise ValueError("Gemma RMS backward requires matching CUDA BF16 activation/gradient tensors")
    if not is_sm100(hidden_states.device):
        raise ValueError("Gemma RMS backward requires B200/SM100")
    if weight is not None and (
        weight.shape != (hidden_states.shape[-1],)
        or weight.device != hidden_states.device
        or weight.dtype not in (torch.bfloat16, torch.float32)
    ):
        raise ValueError("Gemma RMS backward scale must be BF16/FP32 on the activation device")
    width = hidden_states.shape[-1]
    if width not in GEMMA4_26B_RMS_NORM_WIDTHS:
        raise ValueError(f"unsupported Gemma4 invariant RMSNorm width: {width}")
    return sm100_rms_norm_backward(
        hidden_states,
        grad_output,
        weight,
        eps,
        needs_input_grad=needs_input_grad,
        needs_weight_grad=needs_weight_grad,
        zero_centered=False,
        round_weight_to_input=True,
        cast_dw_to_input_dtype=True,
        wide_schedule="gemma4",
    )


__all__ = [
    "GEMMA4_26B_RMS_NORM_BLOCK_SIZE",
    "GEMMA4_26B_RMS_NORM_WIDTHS",
    "gemma4_26b_a4b_moe_tail_forward",
    "gemma4_26b_a4b_post_attention_region_forward",
    "gemma4_26b_a4b_rms_norm_forward",
    "gemma4_26b_a4b_rms_norm_math_backward",
    "gemma4_26b_a4b_rms_norm_reference",
    "gemma4_rms_norm_backward",
]
