# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""SM100 0-ULP Static & Dynamic k=4 ShortConv kernels and autograd VJPs for Inkling-2-Small.

Implements the four per-layer causal depthwise ShortConv streams (`W = 4`, no bias,
no SiLU activation) across both vLLM paged `InklingConvState` rollout and HF/VeOmni
packed varlen training:

1. **Static `k=4` ShortConv** (`k_sconv`/`v_sconv` on 40 local layers, `attn_sconv`
   and `mlp_sconv` on all 48 layers):
   - Oldest-tap-first (`k = 0..3`, `lag = 3 - k`), FP32 FMA accumulation starting
     from `0.0f`, residual addition, and `mul_rn(..., float32(5.0 ** -0.5))` before
     rounding once to BF16.
   - Optional fused residual update (`(residual + addend) + y_bf16` in FP32 -> BF16)
     preserving the exact BF16 rounding boundary at the exit of `mlp_sconv`.
   - Unified `0-ULP` SM100 Triton forward for both vLLM paged `InklingConvState`
     (`[num_blocks, H, block_size, D_packed]`, CUDA-Graph safe, zero host sync,
     `int64` offsets) and training packed varlen (`cu_seqlens`, device-side binary
     search, zero host sync, `int64` offsets, arbitrary `+1` lengths).
   - Fused single-pass sliding-window backward (`dx`, deterministic two-stage `dw`,
     zero `[T, C, 4]` intermediate buffer, zero atomics).

2. **Dynamic `k=4` ShortConv** (`k_sconv`/`v_sconv` on 8 full global layers):
   - Per-token per-head dynamic tap projection `dyn = bf16_linear_fixed(x_in, weight_proj)`
     executed through `kernels/common/linear/sm100_core` (`UMMA_K = 16` single FP32
     K-chain; zero-padded to 8-aligned `N` when `N % 8 != 0`), guaranteeing bit-exact
     `0-ULP` parity between `N = 4` (`TP = 8`) and `N = 32` (`TP = 1`).
   - Newest-tap-first (`lag = 0..3`), `w_eff = add_rn(bf16(static_w[lag, c]).f32,
     bf16(dyn[t, h * 4 + lag]).f32)`, FP32 `mul_rn` at `lag = 0` then `fma_rn` for
     `lag = 1..3`, residual addition, and `mul_rn(..., float32(1.0 / 3.0))` -> BF16.
   - Unified `0-ULP` SM100 forward for both paged cache and packed varlen `cu_seqlens`,
     plus fused single-pass sliding-window backward (`dx`, deterministic 2-stage
     `d_static_w`, atomic-free per-head `d_dyn`).

3. **Exact CPU/PyTorch reference oracles** for both static and dynamic ShortConv
   (varlen and paged).

Acyclic boundary: imports strictly from `invariant_kernel.kernels.common` (zero
non-I/O env knobs per Decision 0011).
"""

from __future__ import annotations

from pathlib import Path
import threading
from typing import Any

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from ..common.arch import is_sm100, sm_count
from ..common.cute_aot_cache import load_or_compile_cute_aot
from ..common.linear.deep_gemm_loader import make_deep_gemm_loader
from ..common.linear.sm100_core import run_sm100_bf16_padded_n_linear

INKLING2_SCONV_KERNEL_SIZE: int = 4
INKLING2_SCONV_HEAD_DIM: int = 128
INKLING2_SCONV_HIDDEN_SIZE: int = 4608
# Exact IEEE-754 FP32 constants: 0x3EE4F92E (5**-0.5) and 0x3EAAAAAB (1/3).
INKLING2_STATIC_SCONV_SCALE: float = float(torch.tensor(5.0**-0.5, dtype=torch.float32).item())
INKLING2_DYNAMIC_SCONV_SCALE: float = float(torch.tensor(1.0 / 3.0, dtype=torch.float32).item())

K_STREAM: int = 0
V_STREAM: int = 1
ATTN_STREAM: int = 2
MLP_STREAM: int = 3

_load_deep_gemm = make_deep_gemm_loader(
    consumer_label="Inkling-2 dynamic sconv tap projection",
    allow_vllm_vendored=True,
    require_bf16_gemm_nt=False,
    track_sys_modules=True,
)


# ============================================================================
# Shared Helpers & Validation
# ============================================================================


def _normalize_static_weight(weight: torch.Tensor) -> tuple[torch.Tensor, bool]:
    """Normalize static conv weight from `[C, 1, 4]` or `[C, 4]` to `[C, 4]`."""
    if weight.ndim == 3 and weight.shape[1] == 1:
        w2d = weight.squeeze(1)
        was_3d = True
    elif weight.ndim == 2:
        w2d = weight
        was_3d = False
    else:
        raise ValueError(
            f"static sconv weight must have shape [C, 4] or [C, 1, 4], got {tuple(weight.shape)}"
        )
    if w2d.shape[1] != INKLING2_SCONV_KERNEL_SIZE:
        raise ValueError(
            f"static sconv expects kernel_size={INKLING2_SCONV_KERNEL_SIZE}, got {w2d.shape[1]}"
        )
    return w2d, was_3d


def _normalize_dyn_taps(
    dyn: torch.Tensor,
    num_tokens: int,
    num_heads: int,
) -> tuple[torch.Tensor, tuple[int, ...]]:
    """Normalize dynamic tap deltas from `[T, H * 4]` or `[T, H, 4]` to `[T, H * 4]`."""
    orig_shape = tuple(dyn.shape)
    expected_cols = num_heads * INKLING2_SCONV_KERNEL_SIZE
    if dyn.ndim == 3:
        if tuple(dyn.shape) != (num_tokens, num_heads, INKLING2_SCONV_KERNEL_SIZE):
            raise ValueError(
                f"dyn must have shape {(num_tokens, num_heads, INKLING2_SCONV_KERNEL_SIZE)}, "
                f"got {orig_shape}"
            )
        dyn_2d = dyn.reshape(num_tokens, expected_cols)
    elif dyn.ndim == 2:
        if tuple(dyn.shape) != (num_tokens, expected_cols):
            raise ValueError(
                f"dyn must have shape {(num_tokens, expected_cols)}, got {orig_shape}"
            )
        dyn_2d = dyn
    else:
        raise ValueError(f"dyn must be 2D [T, H*4] or 3D [T, H, 4], got {orig_shape}")
    if dyn_2d.stride(1) != 1:
        dyn_2d = dyn_2d.contiguous()
    return dyn_2d, orig_shape


def _validate_cu_seqlens(cu_seqlens: torch.Tensor | None) -> tuple[torch.Tensor | None, int]:
    """Validate optional `cu_seqlens` without host synchronization."""
    if cu_seqlens is None:
        return None, 1
    if cu_seqlens.ndim != 1 or int(cu_seqlens.numel()) < 2:
        raise ValueError(
            f"cu_seqlens must be 1D with at least 2 elements, got shape {tuple(cu_seqlens.shape)}"
        )
    if cu_seqlens.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"cu_seqlens must be int32 or int64, got {cu_seqlens.dtype}")
    cu = cu_seqlens if cu_seqlens.is_contiguous() else cu_seqlens.contiguous()
    return cu, int(cu.numel()) - 1


def _fma_f32_exact(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """FP32 round-to-nearest-even FMA helper for CPU reference oracles.

    For BF16-widened inputs (`a` has <= 8 mantissa bits, `b` has <= 24 bits),
    `a.double() * b.double()` is exact in IEEE-754 FP64, and single rounding
    `(a.double() * b.double() + c.double()).float()` matches `fma.rn.f32`.
    """
    return (a.to(torch.float64) * b.to(torch.float64) + c.to(torch.float64)).to(torch.float32)


def _select_dynamic_tap_proj_spec(m: int, k: int) -> str:
    """Select an M-invariant SM100 0-ULP `sm100_core` Lean spec (single `UMMA_K=16` FP32 K-chain).

    Pins one consistent `swap_ab=False`, `cluster=(1, 1)`, `(64, 32)` tile schedule
    across all batch sizes `m` so `P == D == F` and TP=8 (`N_pad=8`) vs TP=1 (`N=32`)
    execute the exact same MMA operand order and sequential FP32 K-reduction chain.
    """
    _ = m
    if k % 128 == 0:
        return "L_64x32_c11_xLast_wFirst"
    return "L_64x32_k64_c11_occ2"


# ============================================================================
# 0-ULP Dynamic Tap Projection (`N=4` at TP=8 == `N=32` at TP=1)
# ============================================================================


def _bf16_linear_fixed_fwd(x_in: torch.Tensor, weight_proj: torch.Tensor) -> torch.Tensor:
    """Compute `dyn = bf16_linear_fixed(x_in, weight_proj)` with TP-invariant 0-ULP bits.

    On SM100 (`K % 16 == 0`), executes `kernels/common/linear/sm100_core` with a
    single sequential `UMMA_K = 16` FP32 K-chain (padding `N` up to a multiple of 8
    when `N % 8 != 0`, e.g., `N = 4` at `TP = 8` -> `N_pad = 8`), so `N = 4` at
    `TP = 8` and `N = 32` at `TP = 1` produce bit-identical tap columns.
    """
    return run_sm100_bf16_padded_n_linear(
        x_in,
        weight_proj,
        n_align=8,
        k_align=16,
        spec=_select_dynamic_tap_proj_spec,
        load_deep_gemm_fn=_load_deep_gemm,
        caller_name="_bf16_linear_fixed_fwd",
    )


class _Inkling2DynamicTapProjFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        x_in: torch.Tensor,
        weight_proj: torch.Tensor,
    ) -> torch.Tensor:
        ctx.save_for_backward(x_in, weight_proj)
        return _bf16_linear_fixed_fwd(x_in, weight_proj)

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx,
        grad_output: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        x_in, weight_proj = ctx.saved_tensors
        k = int(x_in.shape[-1])
        n = int(weight_proj.shape[0])
        x_2d = x_in.reshape(-1, k)
        g_2d = grad_output.reshape(-1, n)

        need_dx = bool(ctx.needs_input_grad[0])
        need_dw = bool(ctx.needs_input_grad[1])
        dx = None
        dw = None
        if x_2d.is_cuda:
            g_bf16 = g_2d.to(torch.bfloat16)
            if need_dx:
                dx = torch.matmul(g_bf16, weight_proj.to(torch.bfloat16)).to(x_in.dtype).view_as(x_in)
            if need_dw:
                dw = torch.matmul(g_bf16.transpose(0, 1), x_2d.to(torch.bfloat16)).to(
                    weight_proj.dtype
                )
        else:
            acc_dtype = torch.float64 if x_in.dtype == torch.float64 else torch.float32
            g_acc = g_2d.to(acc_dtype)
            if need_dx:
                dx = torch.matmul(g_acc, weight_proj.to(acc_dtype)).to(x_in.dtype).view_as(x_in)
            if need_dw:
                dw = torch.matmul(g_acc.transpose(0, 1), x_2d.to(acc_dtype)).to(weight_proj.dtype)
        return dx, dw


def inkling2_dynamic_tap_proj(
    x_in: torch.Tensor,
    weight_proj: torch.Tensor,
) -> torch.Tensor:
    """Compute per-token dynamic ShortConv tap deltas `[..., H * 4]` in BF16.

    Preserves exact 0-ULP column parity across `N = 4` (`TP = 8`) and `N = 32` (`TP = 1`)
    using `kernels/common/linear/sm100_core` on SM100.
    """
    needs_grad = torch.is_grad_enabled() and (x_in.requires_grad or weight_proj.requires_grad)
    if needs_grad:
        return _Inkling2DynamicTapProjFn.apply(x_in, weight_proj)
    return _bf16_linear_fixed_fwd(x_in, weight_proj)


# ============================================================================
# Exact CPU / PyTorch Reference Oracles
# ============================================================================


def inkling2_static_sconv_reference(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    cu_seqlens: torch.Tensor | None = None,
    addend: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact 0-ULP CPU/PyTorch reference oracle for static `k=4` ShortConv (varlen).

    Matches the frozen SM100 arithmetic bit-for-bit: oldest-tap-first `k = 0..3`,
    FP32 FMA taps, residual add, `mul_rn(..., float32(5.0 ** -0.5))`, single BF16
    round, followed by optional FP32 `(residual + addend) + y_bf16` -> BF16.
    """
    if x.ndim != 2:
        raise ValueError(f"x must be 2D [T, C], got {tuple(x.shape)}")
    if residual is not None and addend is None:
        raise ValueError("residual requires addend to be provided")
    w2d, _ = _normalize_static_weight(weight)
    num_tokens, channels = int(x.shape[0]), int(x.shape[1])
    if int(w2d.shape[0]) != channels:
        raise ValueError(f"weight channels ({w2d.shape[0]}) != x channels ({channels})")
    if num_tokens == 0:
        return x.new_empty((0, channels), dtype=torch.bfloat16)

    x_f32 = x.to(torch.bfloat16).to(torch.float32)
    w_f32 = w2d.to(torch.bfloat16).to(torch.float32)
    scale = torch.tensor(INKLING2_STATIC_SCONV_SCALE, dtype=torch.float32, device=x.device)

    if cu_seqlens is None:
        bounds = [(0, num_tokens)]
    else:
        cu_list = cu_seqlens.tolist()  # host-sync-ok: CPU/reference oracle only
        bounds = list(zip(cu_list[:-1], cu_list[1:]))

    out_chunks: list[torch.Tensor] = []
    for s0, s1 in bounds:
        if s1 <= s0:
            continue
        seg = x_f32[s0:s1]
        seg_len = s1 - s0
        acc = torch.zeros_like(seg)
        for k in range(INKLING2_SCONV_KERNEL_SIZE):
            lag = INKLING2_SCONV_KERNEL_SIZE - 1 - k
            if lag == 0:
                x_tap = seg
            elif lag >= seg_len:
                x_tap = torch.zeros_like(seg)
            else:
                x_tap = torch.cat([torch.zeros_like(seg[:lag]), seg[:-lag]], dim=0)
            acc = _fma_f32_exact(x_tap, w_f32[:, k].unsqueeze(0), acc)
        y_bf16 = ((acc + seg) * scale).to(torch.bfloat16)
        out_chunks.append(y_bf16)

    y = torch.cat(out_chunks, dim=0) if out_chunks else x.new_empty((0, channels), dtype=torch.bfloat16)
    if addend is not None:
        acc_res = addend.to(torch.bfloat16).to(torch.float32)
        if residual is not None:
            acc_res = residual.to(torch.bfloat16).to(torch.float32) + acc_res
        y = (acc_res + y.to(torch.float32)).to(torch.bfloat16)
    return y


def inkling2_dynamic_sconv_reference(
    x: torch.Tensor,
    static_weight: torch.Tensor,
    dyn: torch.Tensor,
    *,
    cu_seqlens: torch.Tensor | None = None,
    head_dim: int = INKLING2_SCONV_HEAD_DIM,
) -> torch.Tensor:
    """Exact 0-ULP CPU/PyTorch reference oracle for dynamic `k=4` ShortConv (varlen).

    Matches the frozen SM100 arithmetic bit-for-bit: newest-tap-first `lag = 0..3`,
    `w_eff = add_rn(bf16(static_w[lag, c]).f32, bf16(dyn[t, h*4 + lag]).f32)`,
    `mul_rn` at `lag = 0`, `fma_rn` for `lag = 1..3`, residual add,
    `mul_rn(..., float32(1.0 / 3.0))` -> BF16.
    """
    if x.ndim != 2:
        raise ValueError(f"x must be 2D [T, C], got {tuple(x.shape)}")
    num_tokens, channels = int(x.shape[0]), int(x.shape[1])
    if head_dim <= 0 or (channels % head_dim) != 0:
        raise ValueError(f"channels ({channels}) must be divisible by head_dim ({head_dim})")
    num_heads = channels // head_dim
    if static_weight.ndim != 2 or tuple(static_weight.shape) != (
        INKLING2_SCONV_KERNEL_SIZE,
        channels,
    ):
        raise ValueError(
            f"static_weight must have shape {(INKLING2_SCONV_KERNEL_SIZE, channels)}, "
            f"got {tuple(static_weight.shape)}"
        )
    dyn_2d, _ = _normalize_dyn_taps(dyn, num_tokens, num_heads)
    if num_tokens == 0:
        return x.new_empty((0, channels), dtype=torch.bfloat16)

    x_f32 = x.to(torch.bfloat16).to(torch.float32)
    ws_f32 = static_weight.to(torch.bfloat16).to(torch.float32)  # [4, C]
    dyn_f32 = (
        dyn_2d.to(torch.bfloat16)
        .to(torch.float32)
        .view(num_tokens, num_heads, INKLING2_SCONV_KERNEL_SIZE)
    )
    scale = torch.tensor(INKLING2_DYNAMIC_SCONV_SCALE, dtype=torch.float32, device=x.device)

    if cu_seqlens is None:
        bounds = [(0, num_tokens)]
    else:
        cu_list = cu_seqlens.tolist()  # host-sync-ok: CPU/reference oracle only
        bounds = list(zip(cu_list[:-1], cu_list[1:]))

    out_chunks: list[torch.Tensor] = []
    for s0, s1 in bounds:
        if s1 <= s0:
            continue
        seg = x_f32[s0:s1]
        seg_dyn = dyn_f32[s0:s1]  # [L, H, 4]
        seg_len = s1 - s0
        acc: torch.Tensor | None = None
        for lag in range(INKLING2_SCONV_KERNEL_SIZE):
            if lag == 0:
                x_tap = seg
            elif lag >= seg_len:
                x_tap = torch.zeros_like(seg)
            else:
                x_tap = torch.cat([torch.zeros_like(seg[:lag]), seg[:-lag]], dim=0)
            dyn_lag = seg_dyn[:, :, lag].unsqueeze(-1).expand(seg_len, num_heads, head_dim)
            w_eff = ws_f32[lag].unsqueeze(0) + dyn_lag.reshape(seg_len, channels)
            if lag == 0:
                acc = x_tap * w_eff
            else:
                assert acc is not None
                acc = _fma_f32_exact(x_tap, w_eff, acc)
        assert acc is not None
        y_bf16 = ((acc + seg) * scale).to(torch.bfloat16)
        out_chunks.append(y_bf16)

    return torch.cat(out_chunks, dim=0) if out_chunks else x.new_empty((0, channels), dtype=torch.bfloat16)


def inkling2_sconv_paged_reference(
    x: torch.Tensor,
    weight: torch.Tensor,
    cache: torch.Tensor,
    positions: torch.Tensor,
    block_table: torch.Tensor,
    seq_idx: torch.Tensor,
    slot_mapping: torch.Tensor,
    query_start: torch.Tensor,
    stream_offset: int,
    stream_width: int,
    *,
    dyn: torch.Tensor | None = None,
    head_dim: int = INKLING2_SCONV_HEAD_DIM,
    addend: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact CPU/PyTorch reference oracle for paged `InklingConvState` static/dynamic sconv."""
    if x.ndim != 2 or cache.ndim != 4:
        raise ValueError(f"expected x [T, C] and cache [B, H, N, D], got {x.shape} and {cache.shape}")
    if residual is not None and addend is None:
        raise ValueError("residual requires addend to be provided")
    num_tokens, channels = int(x.shape[0]), int(x.shape[1])
    num_heads = int(cache.shape[1])
    block_size = int(cache.shape[2])
    if channels != num_heads * stream_width:
        raise ValueError(
            f"channels ({channels}) != num_heads ({num_heads}) * stream_width ({stream_width})"
        )
    dynamic = dyn is not None
    if dynamic:
        if residual is not None or addend is not None:
            raise ValueError("dynamic sconv does not accept fused addend/residual")
        if head_dim <= 0 or (channels % head_dim) != 0:
            raise ValueError(f"channels ({channels}) must be divisible by head_dim ({head_dim})")
        if weight.ndim != 2 or tuple(weight.shape) != (INKLING2_SCONV_KERNEL_SIZE, channels):
            raise ValueError(
                f"dynamic static_weight must have shape {(INKLING2_SCONV_KERNEL_SIZE, channels)}, "
                f"got {tuple(weight.shape)}"
            )
        dyn_2d, _ = _normalize_dyn_taps(dyn, num_tokens, channels // head_dim)
        dyn_f32 = (
            dyn_2d.to(torch.bfloat16)
            .to(torch.float32)
            .view(num_tokens, channels // head_dim, INKLING2_SCONV_KERNEL_SIZE)
        )
        w_f32 = weight.to(torch.bfloat16).to(torch.float32)
        scale = torch.tensor(INKLING2_DYNAMIC_SCONV_SCALE, dtype=torch.float32, device=x.device)
    else:
        w2d, _ = _normalize_static_weight(weight)
        if int(w2d.shape[0]) != channels:
            raise ValueError(f"weight channels ({w2d.shape[0]}) != x channels ({channels})")
        w_f32 = w2d.to(torch.bfloat16).to(torch.float32)
        dyn_f32 = None
        scale = torch.tensor(INKLING2_STATIC_SCONV_SCALE, dtype=torch.float32, device=x.device)

    if out is None:
        out = torch.empty((num_tokens, channels), dtype=cache.dtype, device=x.device)
    if num_tokens == 0:
        return out

    x_bf16 = x.to(torch.bfloat16)
    x_f32 = x_bf16.to(torch.float32)
    # Snapshot pre-forward cache taps before writing current forward slots, matching
    # intra-forward reads from `x` and pre-forward reads from `cache`.
    # Note: current forward slots never overlap prior positions read by cached taps.
    for t in range(num_tokens):
        slot = int(slot_mapping[t].item())
        if slot >= 0:
            blk = slot // block_size
            off = slot % block_size
            cur_h = x_bf16[t].view(num_heads, stream_width)
            cache[blk, :, off, stream_offset : stream_offset + stream_width] = cur_h

    y_buf = torch.empty((num_tokens, channels), dtype=torch.bfloat16, device=x.device)
    for t in range(num_tokens):
        slot = int(slot_mapping[t].item())
        valid = slot >= 0
        pos = int(positions[t].item())
        req = int(seq_idx[t].item())
        qstart = int(query_start[t].item())
        acc = torch.zeros((channels,), dtype=torch.float32, device=x.device)
        for k in range(INKLING2_SCONV_KERNEL_SIZE):
            lag = k if dynamic else (INKLING2_SCONV_KERNEL_SIZE - 1 - k)
            src = pos - lag
            row = t - lag
            in_win = valid and (src >= 0)
            if in_win and row >= qstart:
                x_tap = x_f32[row]
            elif in_win and row < qstart:
                lblk = src // block_size
                blk = int(block_table[req, lblk].item())
                off = src % block_size
                x_tap = (
                    cache[blk, :, off, stream_offset : stream_offset + stream_width]
                    .reshape(channels)
                    .to(torch.bfloat16)
                    .to(torch.float32)
                )
            else:
                x_tap = torch.zeros((channels,), dtype=torch.float32, device=x.device)

            if dynamic:
                assert dyn_f32 is not None
                dyn_lag = (
                    dyn_f32[t, :, lag]
                    .unsqueeze(-1)
                    .expand(channels // head_dim, head_dim)
                    .reshape(channels)
                )
                w_eff = w_f32[lag] + dyn_lag
                acc = (x_tap * w_eff) if (k == 0) else _fma_f32_exact(x_tap, w_eff, acc)
            else:
                acc = _fma_f32_exact(x_tap, w_f32[:, k], acc)
        y_t = ((acc + x_f32[t]) * scale).to(torch.bfloat16)
        if addend is not None:
            acc_res = addend[t].to(torch.bfloat16).to(torch.float32)
            if residual is not None:
                acc_res = residual[t].to(torch.bfloat16).to(torch.float32) + acc_res
            y_t = (acc_res + y_t.to(torch.float32)).to(torch.bfloat16)
        y_buf[t] = y_t

    out.copy_(y_buf)
    return out


# ============================================================================
# Unified SM100 0-ULP Triton Forward Kernels (Paged Cache & Packed Varlen)
# ============================================================================


@triton.jit(
    do_not_specialize=(
        "T",
        "C",
        "stride_x",
        "stride_c_blk",
        "stride_c_h",
        "stride_c_n",
        "cache_block_size",
        "num_blocks",
    )
)
def _inkling2_sconv_cache_write_kernel(
    x_ptr,
    cache_ptr,
    slot_ptr,
    T,
    C,
    stride_x,
    stride_c_blk,
    stride_c_h,
    stride_c_n,
    cache_block_size,
    OFF: tl.constexpr,
    WS: tl.constexpr,
    H: tl.constexpr,
    BT: tl.constexpr,
    BLOCK_C: tl.constexpr,
    num_blocks=-1,
):
    """Pass 1 of paged ShortConv: commit all `slot >= 0` current tokens into `cache`.

    Splitting the cache write into its own launch on the same CUDA stream provides a
    device-wide memory barrier before `_inkling2_sconv_paged_fwd_kernel` reads cached
    taps, eliminating inter-CTA RAW races when prefix-cached requests (`ncomp > 0`)
    share physical blocks populated by a cold-prefill request (`ncomp = 0`) in the
    same step. 100% WAR-free because prefix-cached hits only hold write slots for
    `pos >= ncomp` and never overwrite shared prefix blocks (`pos < ncomp`).
    """
    z64 = tl.zeros([], dtype=tl.int64)
    T64 = z64 + T
    C64 = z64 + C
    sx = z64 + stride_x
    sc_blk = z64 + stride_c_blk
    sc_h = z64 + stride_c_h
    sc_n = z64 + stride_c_n
    cbs64 = z64 + cache_block_size
    eff_nb = tl.where(num_blocks >= 0, z64 + num_blocks, (1 << 62) + z64)

    first = tl.program_id(0).to(tl.int64) * BT
    toff = first + tl.arange(0, BT).to(tl.int64)
    coff = tl.program_id(1).to(tl.int64) * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
    t_mask = toff < T64
    c_mask = coff < C64

    slot = tl.load(slot_ptr + toff, mask=t_mask, other=-1).to(tl.int64)
    slot_blk = slot // cbs64
    slot_in_bounds = (slot >= 0) & (slot_blk < eff_nb)
    tl.device_assert(
        slot_in_bounds | (slot == -1),
        "inkling2_sconv_cache_write: slot block out of bounds",
        mask=t_mask,
    )
    valid = t_mask & slot_in_bounds
    write_mask = valid[:, None] & c_mask[None, :]

    cache_col = tl.minimum(coff // WS, H - 1) * sc_h + OFF + (coff % WS)
    cur_bf16 = tl.load(
        x_ptr + toff[:, None] * sx + coff[None, :],
        mask=write_mask,
        other=0.0,
    ).to(tl.bfloat16)
    safe_slot = tl.where(valid, slot, z64)
    dst = (
        cache_ptr
        + (safe_slot // cbs64)[:, None] * sc_blk
        + (safe_slot % cbs64)[:, None] * sc_n
        + cache_col[None, :]
    )
    tl.store(dst, cur_bf16, mask=write_mask)


@triton.jit(do_not_specialize=("T", "C", "stride_x", "stride_out", "stride_res", "stride_addend", "stride_dyn", "stride_c_blk", "stride_c_h", "stride_c_n", "stride_w0", "stride_w1", "stride_bt", "max_blocks", "cache_block_size", "num_reqs", "num_blocks"))
def _inkling2_sconv_paged_fwd_kernel(
    x_ptr,
    cache_ptr,
    weight_ptr,
    dyn_ptr,
    out_ptr,
    res_ptr,
    addend_ptr,
    pos_ptr,
    seq_idx_ptr,
    slot_ptr,
    block_table_ptr,
    qstart_ptr,
    T,
    C,
    stride_x,
    stride_out,
    stride_res,
    stride_addend,
    stride_dyn,
    stride_c_blk,
    stride_c_h,
    stride_c_n,
    stride_w0,
    stride_w1,
    stride_bt,
    max_blocks,
    cache_block_size,
    scale,
    W: tl.constexpr,
    OFF: tl.constexpr,
    WS: tl.constexpr,
    H: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    DYNAMIC: tl.constexpr,
    HAS_RES: tl.constexpr,
    HAS_ADDEND: tl.constexpr,
    BT: tl.constexpr,
    BLOCK_C: tl.constexpr,
    SKIP_IDLE_CACHE: tl.constexpr,
    num_reqs=-1,
    num_blocks=-1,
):
    """Pass 2 of paged ShortConv: pure-read `k=4` causal depthwise convolution.

    All current-step `slot >= 0` tokens are committed to `cache_ptr` by Pass 1
    (`_inkling2_sconv_cache_write_kernel`) before this kernel launches on the
    same CUDA stream, guaranteeing global visibility across CTAs.
    """
    z64 = tl.zeros([], dtype=tl.int64)
    T64 = z64 + T
    C64 = z64 + C
    sx = z64 + stride_x
    so = z64 + stride_out
    sr = z64 + stride_res
    sa = z64 + stride_addend
    sdyn = z64 + stride_dyn
    sc_blk = z64 + stride_c_blk
    sc_h = z64 + stride_c_h
    sc_n = z64 + stride_c_n
    sw0 = z64 + stride_w0
    sw1 = z64 + stride_w1
    sbt = z64 + stride_bt
    max_blocks64 = z64 + max_blocks
    mb64 = tl.maximum(max_blocks64 - 1, z64)
    cbs64 = z64 + cache_block_size
    eff_reqs = tl.where(num_reqs >= 0, z64 + num_reqs, (1 << 62) + z64)
    eff_nb = tl.where(num_blocks >= 0, z64 + num_blocks, (1 << 62) + z64)

    first = tl.program_id(0).to(tl.int64) * BT
    toff = first + tl.arange(0, BT).to(tl.int64)
    coff = tl.program_id(1).to(tl.int64) * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
    t_mask = toff < T64
    c_mask = coff < C64
    tc_mask = t_mask[:, None] & c_mask[None, :]

    slot = tl.load(slot_ptr + toff, mask=t_mask, other=-1).to(tl.int64)
    valid = t_mask & (slot >= 0)
    pos = tl.load(pos_ptr + toff, mask=t_mask, other=0).to(tl.int64)
    req = tl.load(seq_idx_ptr + toff, mask=t_mask, other=0).to(tl.int64)
    qstart = tl.load(qstart_ptr + toff, mask=t_mask, other=0).to(tl.int64)
    req_in_bounds = (req >= 0) & (req < eff_reqs)
    tl.device_assert(
        req_in_bounds,
        "inkling2_sconv_paged_fwd: seq_idx out of bounds",
        mask=valid,
    )

    cache_col = tl.minimum(coff // WS, H - 1) * sc_h + OFF + (coff % WS)

    cur_bf16 = tl.load(x_ptr + toff[:, None] * sx + coff[None, :], mask=tc_mask, other=0.0).to(
        tl.bfloat16
    )

    needs_cache = valid & (pos >= 1) & ((toff - qstart) < (W - 1))
    tile_reads_cache = True
    if SKIP_IDLE_CACHE:
        tile_reads_cache = tl.max(needs_cache.to(tl.int32), axis=0) != 0

    acc = tl.zeros((BT, BLOCK_C), dtype=tl.float32)
    safe_req = tl.where(valid & req_in_bounds, req, z64)
    head_cols = coff // HEAD_DIM
    for k in tl.static_range(W):
        lag = k if DYNAMIC else (W - 1 - k)
        src = pos - lag
        row = toff - lag
        in_win = valid & (src >= 0)
        intra = in_win & (row >= qstart)
        cached = in_win & (row < qstart)

        x_intra = (
            tl.load(
                x_ptr + tl.maximum(row, z64)[:, None] * sx + coff[None, :],
                mask=c_mask[None, :] & intra[:, None],
                other=0.0,
            )
            .to(tl.bfloat16)
            .to(tl.float32)
        )
        if (not SKIP_IDLE_CACHE) or tile_reads_cache:
            safe_src = tl.maximum(src, z64)
            raw_lblk = safe_src // cbs64
            lblk_in_bounds = (raw_lblk >= 0) & (raw_lblk < max_blocks64)
            tl.device_assert(
                lblk_in_bounds,
                "inkling2_sconv_paged_fwd: logical block out of bounds",
                mask=cached & req_in_bounds,
            )
            lblk_valid = cached & req_in_bounds & lblk_in_bounds
            lblk = tl.minimum(tl.maximum(raw_lblk, z64), mb64)
            raw_blk = tl.load(
                block_table_ptr + safe_req * sbt + lblk,
                mask=lblk_valid,
                other=-1,
            ).to(tl.int64)
            blk_in_bounds = (raw_blk >= 0) & (raw_blk < eff_nb)
            tl.device_assert(
                blk_in_bounds,
                "inkling2_sconv_paged_fwd: physical block out of bounds",
                mask=lblk_valid,
            )
            blk_valid = lblk_valid & blk_in_bounds
            blk = tl.where(blk_valid, raw_blk, z64)
            x_cached = (
                tl.load(
                    cache_ptr
                    + blk[:, None] * sc_blk
                    + (safe_src % cbs64)[:, None] * sc_n
                    + cache_col[None, :],
                    mask=c_mask[None, :] & blk_valid[:, None],
                    other=0.0,
                )
                .to(tl.bfloat16)
                .to(tl.float32)
            )
            x_tap = tl.where(cached[:, None], x_cached, x_intra)
        else:
            x_tap = x_intra

        if DYNAMIC:
            w_s = (
                tl.load(weight_ptr + lag * sw0 + coff * sw1, mask=c_mask, other=0.0)
                .to(tl.bfloat16)
                .to(tl.float32)
            )
            dyn_v = (
                tl.load(
                    dyn_ptr + toff[:, None] * sdyn + head_cols[None, :] * W + lag,
                    mask=tc_mask,
                    other=0.0,
                )
                .to(tl.bfloat16)
                .to(tl.float32)
            )
            w_eff = w_s[None, :] + dyn_v
            acc = (x_tap * w_eff) if (k == 0) else tl.fma(x_tap, w_eff, acc)
        else:
            w_s = (
                tl.load(weight_ptr + coff * sw0 + k * sw1, mask=c_mask, other=0.0)
                .to(tl.bfloat16)
                .to(tl.float32)[None, :]
            )
            acc = tl.fma(x_tap, w_s, acc)

    scale_f32 = tl.full([], scale, tl.float32)
    y_bf16 = ((acc + cur_bf16.to(tl.float32)) * scale_f32).to(tl.bfloat16)
    if HAS_ADDEND:
        acc_res = (
            tl.load(
                addend_ptr + toff[:, None] * sa + coff[None, :],
                mask=tc_mask,
                other=0.0,
            )
            .to(tl.bfloat16)
            .to(tl.float32)
        )
        if HAS_RES:
            acc_res = (
                tl.load(
                    res_ptr + toff[:, None] * sr + coff[None, :],
                    mask=tc_mask,
                    other=0.0,
                )
                .to(tl.bfloat16)
                .to(tl.float32)
                + acc_res
            )
        y_bf16 = (acc_res + y_bf16.to(tl.float32)).to(tl.bfloat16)

    tl.store(out_ptr + toff[:, None] * so + coff[None, :], y_bf16, mask=tc_mask)


@triton.jit(do_not_specialize=("T", "C", "num_seqs", "stride_x", "stride_out", "stride_res", "stride_addend", "stride_dyn", "stride_w0", "stride_w1"))
def _inkling2_sconv_varlen_fwd_kernel(
    x_ptr,
    weight_ptr,
    dyn_ptr,
    cu_ptr,
    out_ptr,
    res_ptr,
    addend_ptr,
    T,
    C,
    num_seqs,
    stride_x,
    stride_out,
    stride_res,
    stride_addend,
    stride_dyn,
    stride_w0,
    stride_w1,
    scale,
    W: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    DYNAMIC: tl.constexpr,
    HAS_CU_SEQLENS: tl.constexpr,
    HAS_RES: tl.constexpr,
    HAS_ADDEND: tl.constexpr,
    BT: tl.constexpr,
    BLOCK_C: tl.constexpr,
    STRIDE_ALIGN8: tl.constexpr = False,
):
    z64 = tl.zeros([], dtype=tl.int64)
    T64 = z64 + T
    C64 = z64 + C
    sx = z64 + stride_x
    so = z64 + stride_out
    sr = z64 + stride_res
    sa = z64 + stride_addend
    sdyn = z64 + stride_dyn
    sw0 = z64 + stride_w0
    sw1 = z64 + stride_w1
    if STRIDE_ALIGN8:
        sx = tl.multiple_of(sx, 8)
        so = tl.multiple_of(so, 8)
        sr = tl.multiple_of(sr, 8)
        sa = tl.multiple_of(sa, 8)
        C64 = tl.multiple_of(C64, 8)

    first = tl.program_id(0).to(tl.int64) * BT
    toff = first + tl.arange(0, BT).to(tl.int64)
    coff_i32 = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    coff = coff_i32.to(tl.int64)
    t_mask = toff < T64
    c_mask = coff < C64
    tc_mask = t_mask[:, None] & c_mask[None, :]

    if HAS_CU_SEQLENS:
        lo = tl.zeros([BT], dtype=tl.int32)
        hi = tl.full([BT], num_seqs, dtype=tl.int32)
        while tl.max(hi - lo, axis=0) > 1:
            active = (hi - lo) > 1
            mid = (lo + hi) >> 1
            v = tl.load(cu_ptr + mid.to(tl.int64), mask=t_mask, other=0).to(tl.int64)
            go_right = v <= toff
            lo = tl.where(active & go_right, mid, lo)
            hi = tl.where(active & (~go_right), mid, hi)
        bos = tl.load(cu_ptr + lo.to(tl.int64), mask=t_mask, other=0).to(tl.int64)
    else:
        bos = tl.zeros([BT], dtype=tl.int64)

    cur_bf16 = tl.load(x_ptr + toff[:, None] * sx + coff_i32[None, :], mask=tc_mask, other=0.0).to(
        tl.bfloat16
    )

    acc = tl.zeros((BT, BLOCK_C), dtype=tl.float32)
    head_cols = coff // HEAD_DIM
    for k in tl.static_range(W):
        lag = k if DYNAMIC else (W - 1 - k)
        row = toff - lag
        in_win = t_mask & (row >= bos)
        x_tap = (
            tl.load(
                x_ptr + tl.maximum(row, z64)[:, None] * sx + coff_i32[None, :],
                mask=c_mask[None, :] & in_win[:, None],
                other=0.0,
            )
            .to(tl.bfloat16)
            .to(tl.float32)
        )
        if DYNAMIC:
            w_s = (
                tl.load(weight_ptr + lag * sw0 + coff * sw1, mask=c_mask, other=0.0)
                .to(tl.bfloat16)
                .to(tl.float32)
            )
            dyn_v = (
                tl.load(
                    dyn_ptr + toff[:, None] * sdyn + head_cols[None, :] * W + lag,
                    mask=tc_mask,
                    other=0.0,
                )
                .to(tl.bfloat16)
                .to(tl.float32)
            )
            w_eff = w_s[None, :] + dyn_v
            acc = (x_tap * w_eff) if (k == 0) else tl.fma(x_tap, w_eff, acc)
        else:
            w_s = (
                tl.load(weight_ptr + coff * sw0 + k * sw1, mask=c_mask, other=0.0)
                .to(tl.bfloat16)
                .to(tl.float32)[None, :]
            )
            acc = tl.fma(x_tap, w_s, acc)

    scale_f32 = tl.full([], scale, tl.float32)
    y_bf16 = ((acc + cur_bf16.to(tl.float32)) * scale_f32).to(tl.bfloat16)
    if HAS_ADDEND:
        acc_res = (
            tl.load(
                addend_ptr + toff[:, None] * sa + coff_i32[None, :],
                mask=tc_mask,
                other=0.0,
            )
            .to(tl.bfloat16)
            .to(tl.float32)
        )
        if HAS_RES:
            acc_res = (
                tl.load(
                    res_ptr + toff[:, None] * sr + coff_i32[None, :],
                    mask=tc_mask,
                    other=0.0,
                )
                .to(tl.bfloat16)
                .to(tl.float32)
                + acc_res
            )
        y_bf16 = (acc_res + y_bf16.to(tl.float32)).to(tl.bfloat16)

    tl.store(out_ptr + toff[:, None] * so + coff_i32[None, :], y_bf16, mask=tc_mask)


# ============================================================================
# Fused Sliding-Window Autograd Backward Kernels (Static & Dynamic, Zero Atomics)
# ============================================================================


@triton.jit(do_not_specialize=("T", "C", "chunk_t", "num_seqs", "stride_x", "stride_dy", "stride_dx", "stride_w0", "stride_w1"))
def _inkling2_static_sconv_bwd_stage1_kernel(
    x_ptr,
    dy_ptr,
    w_ptr,
    cu_ptr,
    dx_ptr,
    dw_part_ptr,
    T,
    C,
    chunk_t,
    num_seqs,
    stride_x,
    stride_dy,
    stride_dx,
    stride_w0,
    stride_w1,
    scale,
    HAS_CU_SEQLENS: tl.constexpr,
    NEED_DX: tl.constexpr,
    NEED_DW: tl.constexpr,
    BC: tl.constexpr,
    STRIDE_ALIGN8: tl.constexpr = False,
):
    i_c = tl.program_id(0).to(tl.int64)
    i_t = tl.program_id(1).to(tl.int64)

    z64 = tl.zeros([], dtype=tl.int64)
    T64 = z64 + T
    C64 = z64 + C
    ct64 = z64 + chunk_t
    sx = z64 + stride_x
    sdy = z64 + stride_dy
    sdx = z64 + stride_dx
    sw0 = z64 + stride_w0
    sw1 = z64 + stride_w1
    if STRIDE_ALIGN8:
        sx = tl.multiple_of(sx, 8)
        sdy = tl.multiple_of(sdy, 8)
        sdx = tl.multiple_of(sdx, 8)
        C64 = tl.multiple_of(C64, 8)
    num_seqs_i32 = tl.zeros([], dtype=tl.int32) + num_seqs

    t0 = i_t * ct64
    offs_c_i32 = i_c.to(tl.int32) * BC + tl.arange(0, BC)
    offs_c = offs_c_i32.to(tl.int64)
    mask_c = offs_c < C64

    dw0 = tl.zeros([BC], dtype=tl.float32)
    dw1 = tl.zeros([BC], dtype=tl.float32)
    dw2 = tl.zeros([BC], dtype=tl.float32)
    dw3 = tl.zeros([BC], dtype=tl.float32)

    if t0 < T64:
        t1 = tl.minimum(t0 + ct64, T64)
        scale_f32 = tl.full([], scale, tl.float32)
        w0 = tl.load(w_ptr + offs_c * sw0 + 0 * sw1, mask=mask_c, other=0.0).to(tl.bfloat16).to(
            tl.float32
        )
        w1 = tl.load(w_ptr + offs_c * sw0 + 1 * sw1, mask=mask_c, other=0.0).to(tl.bfloat16).to(
            tl.float32
        )
        w2 = tl.load(w_ptr + offs_c * sw0 + 2 * sw1, mask=mask_c, other=0.0).to(tl.bfloat16).to(
            tl.float32
        )
        w3_plus_1 = (
            tl.load(w_ptr + offs_c * sw0 + 3 * sw1, mask=mask_c, other=0.0)
            .to(tl.bfloat16)
            .to(tl.float32)
            + 1.0
        )

        if HAS_CU_SEQLENS:
            lo = tl.zeros([], dtype=tl.int32)
            hi = num_seqs_i32
            while lo + 1 < hi:
                mid = (lo + hi) >> 1
                v = tl.load(cu_ptr + mid.to(tl.int64)).to(tl.int64)
                if v <= t0:
                    lo = mid
                else:
                    hi = mid
            seq_idx = lo
            bos = tl.load(cu_ptr + seq_idx.to(tl.int64)).to(tl.int64)
            eos = tl.load(cu_ptr + (seq_idx + 1).to(tl.int64)).to(tl.int64)
        else:
            seq_idx = tl.zeros([], dtype=tl.int32)
            bos = z64
            eos = T64

        seg_start = t0
        while seg_start < t1:
            seg_end = tl.minimum(eos, t1)
            if seg_end > seg_start:
                xm3 = tl.zeros([BC], dtype=tl.float32)
                xm2 = tl.zeros([BC], dtype=tl.float32)
                xm1 = tl.zeros([BC], dtype=tl.float32)
                if NEED_DW:
                    if seg_start - 3 >= bos:
                        xm3 = (
                            tl.load(x_ptr + (seg_start - 3) * sx + offs_c_i32, mask=mask_c, other=0.0)
                            .to(tl.bfloat16)
                            .to(tl.float32)
                        )
                    if seg_start - 2 >= bos:
                        xm2 = (
                            tl.load(x_ptr + (seg_start - 2) * sx + offs_c_i32, mask=mask_c, other=0.0)
                            .to(tl.bfloat16)
                            .to(tl.float32)
                        )
                    if seg_start - 1 >= bos:
                        xm1 = (
                            tl.load(x_ptr + (seg_start - 1) * sx + offs_c_i32, mask=mask_c, other=0.0)
                            .to(tl.bfloat16)
                            .to(tl.float32)
                        )

                dxm3 = tl.zeros([BC], dtype=tl.float32)
                dxm2 = tl.zeros([BC], dtype=tl.float32)
                dxm1 = tl.zeros([BC], dtype=tl.float32)

                s = seg_start
                loop_end = seg_end + 3 if NEED_DX else seg_end
                while s < loop_end:
                    if s < eos:
                        gv = (
                            tl.load(dy_ptr + s * sdy + offs_c_i32, mask=mask_c, other=0.0).to(tl.float32)
                            * scale_f32
                        )
                        if NEED_DW and (s < seg_end):
                            xv = (
                                tl.load(x_ptr + s * sx + offs_c_i32, mask=mask_c, other=0.0)
                                .to(tl.bfloat16)
                                .to(tl.float32)
                            )
                        else:
                            xv = tl.zeros([BC], dtype=tl.float32)
                    else:
                        gv = tl.zeros([BC], dtype=tl.float32)
                        xv = tl.zeros([BC], dtype=tl.float32)

                    if NEED_DW and (s < seg_end):
                        dw0 += gv * xm3
                        dw1 += gv * xm2
                        dw2 += gv * xm1
                        dw3 += gv * xv
                        xm3 = xm2
                        xm2 = xm1
                        xm1 = xv

                    if NEED_DX:
                        dx_out = dxm3 + w0 * gv
                        if s >= seg_start + 3:
                            tl.store(
                                dx_ptr + (s - 3) * sdx + offs_c_i32,
                                dx_out.to(dx_ptr.dtype.element_ty),
                                mask=mask_c,
                            )
                        dxm3 = dxm2 + w1 * gv
                        dxm2 = dxm1 + w2 * gv
                        dxm1 = w3_plus_1 * gv

                    s += 1

            seg_start = seg_end
            if seg_start < t1:
                if HAS_CU_SEQLENS and (seq_idx + 1 < num_seqs_i32):
                    seq_idx += 1
                    bos = tl.load(cu_ptr + seq_idx.to(tl.int64)).to(tl.int64)
                    eos = tl.load(cu_ptr + (seq_idx + 1).to(tl.int64)).to(tl.int64)
                else:
                    seg_start = t1

    if NEED_DW:
        p_base = i_t * 4 * C64 + offs_c
        tl.store(dw_part_ptr + p_base + 0 * C64, dw0, mask=mask_c)
        tl.store(dw_part_ptr + p_base + 1 * C64, dw1, mask=mask_c)
        tl.store(dw_part_ptr + p_base + 2 * C64, dw2, mask=mask_c)
        tl.store(dw_part_ptr + p_base + 3 * C64, dw3, mask=mask_c)


@triton.jit(do_not_specialize=("C", "num_t"))
def _inkling2_sconv_bwd_stage2_kernel(
    dw_part_ptr,
    dw_ptr,
    C,
    num_t,
    TRANSPOSED_OUT: tl.constexpr,
    BC: tl.constexpr,
):
    """Deterministic Stage 2 reduction over `i_t = 0..num_t-1` into `[C, 4]` or `[4, C]`."""
    i_c = tl.program_id(0).to(tl.int64)
    z64 = tl.zeros([], dtype=tl.int64)
    C64 = z64 + C
    nt64 = z64 + num_t
    offs_c = i_c * BC + tl.arange(0, BC).to(tl.int64)
    mask_c = offs_c < C64

    a0 = tl.zeros([BC], dtype=tl.float32)
    a1 = tl.zeros([BC], dtype=tl.float32)
    a2 = tl.zeros([BC], dtype=tl.float32)
    a3 = tl.zeros([BC], dtype=tl.float32)

    k = z64
    while k < nt64:
        base = k * 4 * C64 + offs_c
        a0 += tl.load(dw_part_ptr + base + 0 * C64, mask=mask_c, other=0.0)
        a1 += tl.load(dw_part_ptr + base + 1 * C64, mask=mask_c, other=0.0)
        a2 += tl.load(dw_part_ptr + base + 2 * C64, mask=mask_c, other=0.0)
        a3 += tl.load(dw_part_ptr + base + 3 * C64, mask=mask_c, other=0.0)
        k += 1

    out_ty = dw_ptr.dtype.element_ty
    if TRANSPOSED_OUT:
        # Layout [4, C] (dynamic sconv static_weight).
        tl.store(dw_ptr + 0 * C64 + offs_c, a0.to(out_ty), mask=mask_c)
        tl.store(dw_ptr + 1 * C64 + offs_c, a1.to(out_ty), mask=mask_c)
        tl.store(dw_ptr + 2 * C64 + offs_c, a2.to(out_ty), mask=mask_c)
        tl.store(dw_ptr + 3 * C64 + offs_c, a3.to(out_ty), mask=mask_c)
    else:
        # Layout [C, 4] (static sconv weight).
        tl.store(dw_ptr + offs_c * 4 + 0, a0.to(out_ty), mask=mask_c)
        tl.store(dw_ptr + offs_c * 4 + 1, a1.to(out_ty), mask=mask_c)
        tl.store(dw_ptr + offs_c * 4 + 2, a2.to(out_ty), mask=mask_c)
        tl.store(dw_ptr + offs_c * 4 + 3, a3.to(out_ty), mask=mask_c)


@triton.jit(do_not_specialize=("T", "C", "chunk_t", "num_seqs", "stride_x", "stride_dy", "stride_dx", "stride_dyn", "stride_ddyn", "stride_w0", "stride_w1"))
def _inkling2_dynamic_sconv_bwd_stage1_kernel(
    x_ptr,
    dy_ptr,
    ws_ptr,
    dyn_ptr,
    cu_ptr,
    dx_ptr,
    dw_part_ptr,
    ddyn_ptr,
    T,
    C,
    chunk_t,
    num_seqs,
    stride_x,
    stride_dy,
    stride_dx,
    stride_dyn,
    stride_ddyn,
    stride_w0,
    stride_w1,
    scale,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HAS_CU_SEQLENS: tl.constexpr,
    NEED_DX: tl.constexpr,
    NEED_DW: tl.constexpr,
    NEED_DDYN: tl.constexpr,
):
    head = tl.program_id(0).to(tl.int64)
    i_t = tl.program_id(1).to(tl.int64)

    z64 = tl.zeros([], dtype=tl.int64)
    T64 = z64 + T
    C64 = z64 + C
    ct64 = z64 + chunk_t
    sx = z64 + stride_x
    sdy = z64 + stride_dy
    sdx = z64 + stride_dx
    sdyn = z64 + stride_dyn
    sddyn = z64 + stride_ddyn
    sw0 = z64 + stride_w0
    sw1 = z64 + stride_w1
    num_seqs_i32 = tl.zeros([], dtype=tl.int32) + num_seqs

    t0 = i_t * ct64
    d_idx = tl.arange(0, BLOCK_D).to(tl.int64)
    mask_d = d_idx < HEAD_DIM
    offs_c = head * HEAD_DIM + d_idx

    dw0 = tl.zeros([BLOCK_D], dtype=tl.float32)
    dw1 = tl.zeros([BLOCK_D], dtype=tl.float32)
    dw2 = tl.zeros([BLOCK_D], dtype=tl.float32)
    dw3 = tl.zeros([BLOCK_D], dtype=tl.float32)

    if t0 < T64:
        t1 = tl.minimum(t0 + ct64, T64)
        scale_f32 = tl.full([], scale, tl.float32)
        ws0_plus_1 = (
            tl.load(ws_ptr + 0 * sw0 + offs_c * sw1, mask=mask_d, other=0.0)
            .to(tl.bfloat16)
            .to(tl.float32)
            + 1.0
        )
        ws1 = (
            tl.load(ws_ptr + 1 * sw0 + offs_c * sw1, mask=mask_d, other=0.0)
            .to(tl.bfloat16)
            .to(tl.float32)
        )
        ws2 = (
            tl.load(ws_ptr + 2 * sw0 + offs_c * sw1, mask=mask_d, other=0.0)
            .to(tl.bfloat16)
            .to(tl.float32)
        )
        ws3 = (
            tl.load(ws_ptr + 3 * sw0 + offs_c * sw1, mask=mask_d, other=0.0)
            .to(tl.bfloat16)
            .to(tl.float32)
        )

        if HAS_CU_SEQLENS:
            lo = tl.zeros([], dtype=tl.int32)
            hi = num_seqs_i32
            while lo + 1 < hi:
                mid = (lo + hi) >> 1
                v = tl.load(cu_ptr + mid.to(tl.int64)).to(tl.int64)
                if v <= t0:
                    lo = mid
                else:
                    hi = mid
            seq_idx = lo
            bos = tl.load(cu_ptr + seq_idx.to(tl.int64)).to(tl.int64)
            eos = tl.load(cu_ptr + (seq_idx + 1).to(tl.int64)).to(tl.int64)
        else:
            seq_idx = tl.zeros([], dtype=tl.int32)
            bos = z64
            eos = T64

        need_x_history = NEED_DW or NEED_DDYN
        seg_start = t0
        while seg_start < t1:
            seg_end = tl.minimum(eos, t1)
            if seg_end > seg_start:
                xm3 = tl.zeros([BLOCK_D], dtype=tl.float32)
                xm2 = tl.zeros([BLOCK_D], dtype=tl.float32)
                xm1 = tl.zeros([BLOCK_D], dtype=tl.float32)
                if need_x_history:
                    if seg_start - 3 >= bos:
                        xm3 = (
                            tl.load(x_ptr + (seg_start - 3) * sx + offs_c, mask=mask_d, other=0.0)
                            .to(tl.bfloat16)
                            .to(tl.float32)
                        )
                    if seg_start - 2 >= bos:
                        xm2 = (
                            tl.load(x_ptr + (seg_start - 2) * sx + offs_c, mask=mask_d, other=0.0)
                            .to(tl.bfloat16)
                            .to(tl.float32)
                        )
                    if seg_start - 1 >= bos:
                        xm1 = (
                            tl.load(x_ptr + (seg_start - 1) * sx + offs_c, mask=mask_d, other=0.0)
                            .to(tl.bfloat16)
                            .to(tl.float32)
                        )

                dxm3 = tl.zeros([BLOCK_D], dtype=tl.float32)
                dxm2 = tl.zeros([BLOCK_D], dtype=tl.float32)
                dxm1 = tl.zeros([BLOCK_D], dtype=tl.float32)

                s = seg_start
                loop_end = seg_end + 3 if NEED_DX else seg_end
                while s < loop_end:
                    if s < eos:
                        gv = (
                            tl.load(dy_ptr + s * sdy + offs_c, mask=mask_d, other=0.0).to(
                                tl.float32
                            )
                            * scale_f32
                        )
                        if need_x_history and (s < seg_end):
                            xv = (
                                tl.load(x_ptr + s * sx + offs_c, mask=mask_d, other=0.0)
                                .to(tl.bfloat16)
                                .to(tl.float32)
                            )
                        else:
                            xv = tl.zeros([BLOCK_D], dtype=tl.float32)
                        if NEED_DX:
                            dyn_base = dyn_ptr + s * sdyn + head * 4
                            d0 = tl.load(dyn_base + 0).to(tl.bfloat16).to(tl.float32)
                            d1 = tl.load(dyn_base + 1).to(tl.bfloat16).to(tl.float32)
                            d2 = tl.load(dyn_base + 2).to(tl.bfloat16).to(tl.float32)
                            d3 = tl.load(dyn_base + 3).to(tl.bfloat16).to(tl.float32)
                        else:
                            d0 = tl.full([], 0.0, tl.float32)
                            d1 = tl.full([], 0.0, tl.float32)
                            d2 = tl.full([], 0.0, tl.float32)
                            d3 = tl.full([], 0.0, tl.float32)
                    else:
                        gv = tl.zeros([BLOCK_D], dtype=tl.float32)
                        xv = tl.zeros([BLOCK_D], dtype=tl.float32)
                        d0 = tl.full([], 0.0, tl.float32)
                        d1 = tl.full([], 0.0, tl.float32)
                        d2 = tl.full([], 0.0, tl.float32)
                        d3 = tl.full([], 0.0, tl.float32)

                    if need_x_history and (s < seg_end):
                        p0 = gv * xv
                        p1 = gv * xm1
                        p2 = gv * xm2
                        p3 = gv * xm3
                        if NEED_DW:
                            dw0 += p0
                            dw1 += p1
                            dw2 += p2
                            dw3 += p3
                        if NEED_DDYN:
                            ddyn_base = ddyn_ptr + s * sddyn + head * 4
                            ddyn_ty = ddyn_ptr.dtype.element_ty
                            tl.store(ddyn_base + 0, tl.sum(p0, axis=0).to(ddyn_ty))
                            tl.store(ddyn_base + 1, tl.sum(p1, axis=0).to(ddyn_ty))
                            tl.store(ddyn_base + 2, tl.sum(p2, axis=0).to(ddyn_ty))
                            tl.store(ddyn_base + 3, tl.sum(p3, axis=0).to(ddyn_ty))
                        xm3 = xm2
                        xm2 = xm1
                        xm1 = xv

                    if NEED_DX:
                        dx_out = dxm3 + (ws3 + d3) * gv
                        if s >= seg_start + 3:
                            tl.store(
                                dx_ptr + (s - 3) * sdx + offs_c,
                                dx_out.to(dx_ptr.dtype.element_ty),
                                mask=mask_d,
                            )
                        dxm3 = dxm2 + (ws2 + d2) * gv
                        dxm2 = dxm1 + (ws1 + d1) * gv
                        dxm1 = (ws0_plus_1 + d0) * gv

                    s += 1

            seg_start = seg_end
            if seg_start < t1:
                if HAS_CU_SEQLENS and (seq_idx + 1 < num_seqs_i32):
                    seq_idx += 1
                    bos = tl.load(cu_ptr + seq_idx.to(tl.int64)).to(tl.int64)
                    eos = tl.load(cu_ptr + (seq_idx + 1).to(tl.int64)).to(tl.int64)
                else:
                    seg_start = t1

    if NEED_DW:
        p_base = i_t * 4 * C64 + offs_c
        tl.store(dw_part_ptr + p_base + 0 * C64, dw0, mask=mask_d)
        tl.store(dw_part_ptr + p_base + 1 * C64, dw1, mask=mask_d)
        tl.store(dw_part_ptr + p_base + 2 * C64, dw2, mask=mask_d)
        tl.store(dw_part_ptr + p_base + 3 * C64, dw3, mask=mask_d)


# ============================================================================
# Launch Helpers & CPU Analytical Backward Oracles
# ============================================================================


def _choose_bwd_num_t(num_tokens: int, num_c_blocks: int, device: torch.device) -> int:
    num_sms = sm_count(device)
    max_nt = max(1, (num_tokens + 63) // 64)
    target = max(1, (num_sms * 4 + num_c_blocks - 1) // max(num_c_blocks, 1))
    return min(max_nt, target, num_sms * 2)


def _static_sconv_bwd_cpu(
    dy: torch.Tensor,
    x: torch.Tensor,
    weight_2d: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
    *,
    need_dx: bool,
    need_dw: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Exact CPU analytical backward for static `k=4` ShortConv."""
    num_tokens, channels = int(x.shape[0]), int(x.shape[1])
    acc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    scale = torch.tensor(INKLING2_STATIC_SCONV_SCALE, dtype=acc_dtype, device=x.device)
    g = dy.to(acc_dtype) * scale
    x_acc = x.to(acc_dtype) if x.dtype == torch.float64 else x.to(torch.bfloat16).to(acc_dtype)
    w_acc = (
        weight_2d.to(acc_dtype)
        if weight_2d.dtype == torch.float64
        else weight_2d.to(torch.bfloat16).to(acc_dtype)
    )

    if cu_seqlens is None:
        bounds = [(0, num_tokens)]
    else:
        cu_list = cu_seqlens.tolist()
        bounds = list(zip(cu_list[:-1], cu_list[1:]))

    dx_acc = torch.zeros((num_tokens, channels), dtype=acc_dtype, device=x.device) if need_dx else None
    dw_acc = (
        torch.zeros((channels, INKLING2_SCONV_KERNEL_SIZE), dtype=acc_dtype, device=x.device)
        if need_dw
        else None
    )

    for s0, s1 in bounds:
        if s1 <= s0:
            continue
        seg_len = s1 - s0
        g_seg = g[s0:s1]
        x_seg = x_acc[s0:s1]
        if need_dw:
            assert dw_acc is not None
            for k in range(INKLING2_SCONV_KERNEL_SIZE):
                lag = INKLING2_SCONV_KERNEL_SIZE - 1 - k
                if lag == 0:
                    dw_acc[:, k] += (g_seg * x_seg).sum(dim=0)
                elif lag < seg_len:
                    dw_acc[:, k] += (g_seg[lag:] * x_seg[:-lag]).sum(dim=0)
        if need_dx:
            assert dx_acc is not None
            dx_seg = g_seg * (w_acc[:, 3].unsqueeze(0) + 1.0)
            for lag, k in ((1, 2), (2, 1), (3, 0)):
                if lag < seg_len:
                    dx_seg[:-lag] = dx_seg[:-lag] + g_seg[lag:] * w_acc[:, k].unsqueeze(0)
            dx_acc[s0:s1] = dx_seg

    dx = dx_acc.to(x.dtype) if dx_acc is not None else None
    dw = dw_acc.to(weight_2d.dtype) if dw_acc is not None else None
    return dx, dw


def _dynamic_sconv_bwd_cpu(
    dy: torch.Tensor,
    x: torch.Tensor,
    static_weight: torch.Tensor,
    dyn_2d: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
    *,
    head_dim: int,
    need_dx: bool,
    need_dw: bool,
    need_ddyn: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Exact CPU analytical backward for dynamic `k=4` ShortConv."""
    num_tokens, channels = int(x.shape[0]), int(x.shape[1])
    num_heads = channels // head_dim
    acc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    scale = torch.tensor(INKLING2_DYNAMIC_SCONV_SCALE, dtype=acc_dtype, device=x.device)
    g = dy.to(acc_dtype) * scale
    x_acc = x.to(acc_dtype) if x.dtype == torch.float64 else x.to(torch.bfloat16).to(acc_dtype)
    ws_acc = (
        static_weight.to(acc_dtype)
        if static_weight.dtype == torch.float64
        else static_weight.to(torch.bfloat16).to(acc_dtype)
    )
    dyn_acc = (
        dyn_2d.to(acc_dtype)
        if dyn_2d.dtype == torch.float64
        else dyn_2d.to(torch.bfloat16).to(acc_dtype)
    ).view(num_tokens, num_heads, INKLING2_SCONV_KERNEL_SIZE)

    if cu_seqlens is None:
        bounds = [(0, num_tokens)]
    else:
        cu_list = cu_seqlens.tolist()
        bounds = list(zip(cu_list[:-1], cu_list[1:]))

    dx_acc = torch.zeros((num_tokens, channels), dtype=acc_dtype, device=x.device) if need_dx else None
    dw_acc = (
        torch.zeros((INKLING2_SCONV_KERNEL_SIZE, channels), dtype=acc_dtype, device=x.device)
        if need_dw
        else None
    )
    ddyn_acc = (
        torch.zeros(
            (num_tokens, num_heads, INKLING2_SCONV_KERNEL_SIZE),
            dtype=acc_dtype,
            device=x.device,
        )
        if need_ddyn
        else None
    )

    for s0, s1 in bounds:
        if s1 <= s0:
            continue
        seg_len = s1 - s0
        g_seg = g[s0:s1]
        x_seg = x_acc[s0:s1]
        d_seg = dyn_acc[s0:s1]  # [L, H, 4]
        if need_dw or need_ddyn:
            for lag in range(INKLING2_SCONV_KERNEL_SIZE):
                if lag == 0:
                    prod = g_seg * x_seg
                    if need_dw:
                        assert dw_acc is not None
                        dw_acc[0] += prod.sum(dim=0)
                    if need_ddyn:
                        assert ddyn_acc is not None
                        ddyn_acc[s0:s1, :, 0] = prod.view(seg_len, num_heads, head_dim).sum(dim=-1)
                elif lag < seg_len:
                    prod = g_seg[lag:] * x_seg[:-lag]
                    if need_dw:
                        assert dw_acc is not None
                        dw_acc[lag] += prod.sum(dim=0)
                    if need_ddyn:
                        assert ddyn_acc is not None
                        ddyn_acc[s0 + lag : s1, :, lag] = prod.view(
                            seg_len - lag, num_heads, head_dim
                        ).sum(dim=-1)
        if need_dx:
            assert dx_acc is not None
            d0_exp = (
                d_seg[:, :, 0].unsqueeze(-1).expand(seg_len, num_heads, head_dim).reshape(seg_len, channels)
            )
            dx_seg = g_seg * (ws_acc[0].unsqueeze(0) + d0_exp + 1.0)
            for lag in (1, 2, 3):
                if lag < seg_len:
                    dl_exp = (
                        d_seg[lag:, :, lag]
                        .unsqueeze(-1)
                        .expand(seg_len - lag, num_heads, head_dim)
                        .reshape(seg_len - lag, channels)
                    )
                    dx_seg[:-lag] = dx_seg[:-lag] + g_seg[lag:] * (ws_acc[lag].unsqueeze(0) + dl_exp)
            dx_acc[s0:s1] = dx_seg

    dx = dx_acc.to(x.dtype) if dx_acc is not None else None
    dw = dw_acc.to(static_weight.dtype) if dw_acc is not None else None
    ddyn = (
        ddyn_acc.reshape(num_tokens, num_heads * INKLING2_SCONV_KERNEL_SIZE).to(dyn_2d.dtype)
        if ddyn_acc is not None
        else None
    )
    return dx, dw, ddyn


# ============================================================================
# SM100 CuTe DSL 128-Bit Register-Sliding-Window Varlen ShortConv Kernels
# ============================================================================

_SCONV_CUTE_LOCK = threading.Lock()
_SCONV_CUTE_FWD_BLOCK_C: int = 256  # 1 warp (32 threads) x 8 BF16 elems/thread (512B/row = 4 cache lines, 128b v4, 0 _syncwarp)
_SCONV_CUTE_BWD_BLOCK_C: int = 256  # 1 warp (32 threads) x 8 BF16 elems/thread (128b v4, bf16x2 dx, 0 w_smem, 0 _syncwarp)
_SCONV_CUTE_DYN_FWD_BLOCK_H: int = 2  # 1 warp (32 threads) = 2 heads x 8 ch/thread (512B/row, 128b v4, 0 w_smem)
_SCONV_CUTE_DYN_BWD_BLOCK_H: int = 2  # 1 warp (32 threads) = 2 heads x 8 ch/thread (512B/row, 128b v4, 4x-unrolled, exact 8 blks/SM 1-wave)
_SCONV_STAGE2_WARPS: int = 16


def _sconv_cute_cache() -> dict[tuple[Any, ...], Any]:
    cache = getattr(_sconv_cute_cache, "_store", None)
    if cache is None:
        cache = {}
        _sconv_cute_cache._store = cache
    return cache


def _sconv_cute_cls_holder() -> list[tuple[type, type, type, type] | None]:
    holder = getattr(_sconv_cute_cls_holder, "_holder", None)
    if holder is None:
        holder = [None]
        _sconv_cute_cls_holder._holder = holder
    return holder


def _sconv_cute_source_files() -> tuple[Path, Path, Path]:
    common_dir = Path(__file__).resolve().parent.parent / "common"
    return (
        Path(__file__).resolve(),
        common_dir / "cute_ptx_math.py",
        common_dir / "cute_ptx_mem.py",
    )


def _sconv_anchor_view(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.as_strided((1,), (1,), tensor.storage_offset())


def _is_sm100_cute_static_sconv_fwd_eligible(
    x_in: torch.Tensor,
    w_in: torch.Tensor,
    cu: torch.Tensor | None,
    add_in: torch.Tensor | None,
    res_in: torch.Tensor | None,
    out: torch.Tensor,
) -> bool:
    channels = int(x_in.shape[1])
    if channels < 8 or (channels & 7) != 0:
        return False
    if x_in.dtype is not torch.bfloat16 or out.dtype is not torch.bfloat16:
        return False
    if w_in.dtype not in (torch.bfloat16, torch.float32) or not w_in.is_contiguous():
        return False
    if (w_in.data_ptr() & 15) != 0:
        return False
    if x_in.stride(1) != 1 or (x_in.stride(0) & 7) != 0 or (x_in.data_ptr() & 15) != 0:
        return False
    if out.stride(1) != 1 or (out.stride(0) & 7) != 0 or (out.data_ptr() & 15) != 0:
        return False
    if cu is not None and (cu.dtype is not torch.int32 or not cu.is_contiguous()):
        return False
    if add_in is not None:
        if (
            add_in.dtype is not torch.bfloat16
            or add_in.stride(1) != 1
            or (add_in.stride(0) & 7) != 0
            or (add_in.data_ptr() & 15) != 0
        ):
            return False
    if res_in is not None:
        if (
            res_in.dtype is not torch.bfloat16
            or res_in.stride(1) != 1
            or (res_in.stride(0) & 7) != 0
            or (res_in.data_ptr() & 15) != 0
        ):
            return False
    return True


def _is_sm100_cute_static_sconv_bwd_eligible(
    dy_in: torch.Tensor,
    x_in: torch.Tensor,
    w_in: torch.Tensor,
    cu: torch.Tensor | None,
    dx: torch.Tensor | None,
) -> bool:
    channels = int(x_in.shape[1])
    if channels < 8 or (channels & 7) != 0:
        return False
    if x_in.dtype is not torch.bfloat16 or dy_in.dtype is not torch.bfloat16:
        return False
    if w_in.dtype not in (torch.bfloat16, torch.float32) or not w_in.is_contiguous():
        return False
    if (w_in.data_ptr() & 15) != 0:
        return False
    if x_in.stride(1) != 1 or (x_in.stride(0) & 7) != 0 or (x_in.data_ptr() & 15) != 0:
        return False
    if dy_in.stride(1) != 1 or (dy_in.stride(0) & 7) != 0 or (dy_in.data_ptr() & 15) != 0:
        return False
    if dx is not None and (
        dx.dtype is not torch.bfloat16
        or dx.stride(1) != 1
        or (dx.stride(0) & 7) != 0
        or (dx.data_ptr() & 15) != 0
    ):
        return False
    if cu is not None and (cu.dtype is not torch.int32 or not cu.is_contiguous()):
        return False
    return True


def _is_sm100_cute_dynamic_sconv_fwd_eligible(
    x_in: torch.Tensor,
    ws_in: torch.Tensor,
    dyn_in: torch.Tensor,
    cu: torch.Tensor | None,
    out: torch.Tensor,
    head_dim: int,
) -> bool:
    if head_dim != INKLING2_SCONV_HEAD_DIM:
        return False
    channels = int(x_in.shape[1])
    if channels < head_dim or (channels % head_dim) != 0:
        return False
    if ((channels // head_dim) & 1) != 0:
        return False
    if (
        x_in.dtype is not torch.bfloat16
        or out.dtype is not torch.bfloat16
        or dyn_in.dtype is not torch.bfloat16
    ):
        return False
    if ws_in.dtype not in (torch.bfloat16, torch.float32) or not ws_in.is_contiguous():
        return False
    if (ws_in.data_ptr() & 15) != 0:
        return False
    if x_in.stride(1) != 1 or (x_in.stride(0) & 7) != 0 or (x_in.data_ptr() & 15) != 0:
        return False
    if out.stride(1) != 1 or (out.stride(0) & 7) != 0 or (out.data_ptr() & 15) != 0:
        return False
    if dyn_in.stride(1) != 1 or (dyn_in.stride(0) & 7) != 0 or (dyn_in.data_ptr() & 15) != 0:
        return False
    if cu is not None and (cu.dtype is not torch.int32 or not cu.is_contiguous()):
        return False
    return True


def _is_sm100_cute_dynamic_sconv_bwd_eligible(
    dy_in: torch.Tensor,
    x_in: torch.Tensor,
    ws_in: torch.Tensor,
    dyn_in: torch.Tensor,
    cu: torch.Tensor | None,
    dx: torch.Tensor | None,
    ddyn: torch.Tensor | None,
    head_dim: int,
) -> bool:
    if head_dim != INKLING2_SCONV_HEAD_DIM:
        return False
    channels = int(x_in.shape[1])
    if channels < head_dim or (channels % head_dim) != 0:
        return False
    if ((channels // head_dim) & 1) != 0:
        return False
    if (
        x_in.dtype is not torch.bfloat16
        or dy_in.dtype is not torch.bfloat16
        or dyn_in.dtype is not torch.bfloat16
    ):
        return False
    if ws_in.dtype not in (torch.bfloat16, torch.float32) or not ws_in.is_contiguous():
        return False
    if (ws_in.data_ptr() & 15) != 0:
        return False
    if x_in.stride(1) != 1 or (x_in.stride(0) & 7) != 0 or (x_in.data_ptr() & 15) != 0:
        return False
    if dy_in.stride(1) != 1 or (dy_in.stride(0) & 7) != 0 or (dy_in.data_ptr() & 15) != 0:
        return False
    if dyn_in.stride(1) != 1 or (dyn_in.stride(0) & 7) != 0 or (dyn_in.data_ptr() & 15) != 0:
        return False
    if dx is not None and (
        dx.dtype is not torch.bfloat16
        or dx.stride(1) != 1
        or (dx.stride(0) & 7) != 0
        or (dx.data_ptr() & 15) != 0
    ):
        return False
    if ddyn is not None and (
        ddyn.dtype is not torch.bfloat16
        or ddyn.stride(1) != 1
        or (ddyn.stride(0) & 3) != 0
        or (ddyn.data_ptr() & 7) != 0
    ):
        return False
    if cu is not None and (cu.dtype is not torch.int32 or not cu.is_contiguous()):
        return False
    return True


def _build_sconv_cute_classes() -> tuple[type, type, type, type]:
    """Construct SM100 CuTe DSL varlen Static & Dynamic ShortConv Fwd/Bwd classes lazily."""
    import cutlass
    import cutlass.cute as cute
    from cutlass._mlir.dialects import llvm
    from cutlass.cutlass_dsl import dsl_user_op
    from cutlass.cute.typing import Float32, Int32, Int64, Uint32

    from ..common.cute_ptx_math import (
        _add_rn,
        _bf16x2_add_rn,
        _bf16x2_bcast_hi as _sconv_bf16x2_bcast_hi,
        _bf16x2_bcast_lo as _sconv_bf16x2_bcast_lo,
        _bf16x2_fma_rn as _sconv_bf16x2_fma_rn,
        _bitcast_f32_to_i32,
        _fma_rn,
        _mul_rn,
        _pack_bf16x2,
        _shfl_bfly_f32,
        _syncwarp,
        _unpack_bf16x2,
    )
    from ..common.cute_ptx_mem import (
        cp_async_cg_256,
        cp_async_commit,
        cp_async_wait_group,
        ld_global_f32,
        ld_global_s32,
        ld_global_v4_f32,
        ld_global_v4_u32,
        ld_shared_f32,
        ld_shared_u32,
        ld_shared_v4_u32,
        st_global_cs_v2_u32,
        st_global_cs_v4_u32,
        st_global_u16,
        st_global_u32,
        st_global_v4_f32,
        st_shared_f32,
    )

    @cute.jit
    def _bsearch_seq_bounds(cu_base, num_seqs, t0):
        lo = Int32(0)
        hi = num_seqs
        while lo + Int32(1) < hi:
            mid = (lo + hi) >> Int32(1)
            v = Int64(ld_global_s32(cu_base + Int64(mid) * Int64(4)))
            if v <= t0:
                lo = mid
            else:
                hi = mid
        bos = Int64(ld_global_s32(cu_base + Int64(lo) * Int64(4)))
        eos = Int64(ld_global_s32(cu_base + Int64(lo + Int32(1)) * Int64(4)))
        return lo, bos, eos

    def _unpack8(u0, u1, u2, u3):
        x0, x1 = _unpack_bf16x2(u0)
        x2, x3 = _unpack_bf16x2(u1)
        x4, x5 = _unpack_bf16x2(u2)
        x6, x7 = _unpack_bf16x2(u3)
        return x0, x1, x2, x3, x4, x5, x6, x7

    def _pack8(x0, x1, x2, x3, x4, x5, x6, x7):
        return (
            _pack_bf16x2(x0, x1),
            _pack_bf16x2(x2, x3),
            _pack_bf16x2(x4, x5),
            _pack_bf16x2(x6, x7),
        )

    def _half_warp_sum_f32(val):
        """Independent 16-lane butterfly sum for lanes 0..15 and lanes 16..31."""
        v = val + _shfl_bfly_f32(val, Int32(8))
        v = v + _shfl_bfly_f32(v, Int32(4))
        v = v + _shfl_bfly_f32(v, Int32(2))
        v = v + _shfl_bfly_f32(v, Int32(1))
        return v

    def _load_static_w_8ch_bf16x2(w_base, col64, w_is_fp32):
        """Load `[col..col+7, 0..3]` static weights rounded to BF16 -> 16 packed BF16x2 Uint32 regs."""
        w0_l, w1_l, w2_l, w3_l = [], [], [], []
        for p in range(4):
            if cutlass.const_expr(w_is_fp32):
                base = w_base + (col64 + Int64(p * 2)) * Int64(16)
                a0, b0, c0, d0 = ld_global_v4_f32(base + Int64(0))
                a1, b1, c1, d1 = ld_global_v4_f32(base + Int64(16))
            else:
                base = w_base + (col64 + Int64(p * 2)) * Int64(8)
                r0, r1, r2, r3 = ld_global_v4_u32(base)
                a0, b0 = _unpack_bf16x2(r0)
                c0, d0 = _unpack_bf16x2(r1)
                a1, b1 = _unpack_bf16x2(r2)
                c1, d1 = _unpack_bf16x2(r3)
            w0_l.append(_pack_bf16x2(a0, a1))
            w1_l.append(_pack_bf16x2(b0, b1))
            w2_l.append(_pack_bf16x2(c0, c1))
            w3_l.append(_pack_bf16x2(d0, d1))
        return (*w0_l, *w1_l, *w2_l, *w3_l)

    def _load_dyn_ws_8ch_bf16x2(ws_base, c64, col64, w_is_fp32):
        """Load `[0..3, col..col+7]` dynamic static_weight rounded to BF16 -> 16 packed BF16x2 Uint32 regs."""
        res = []
        for lag in range(4):
            elem_off = Int64(lag) * c64 + col64
            if cutlass.const_expr(w_is_fp32):
                f0, f1, f2, f3 = ld_global_v4_f32(ws_base + elem_off * Int64(4))
                f4, f5, f6, f7 = ld_global_v4_f32(ws_base + (elem_off + Int64(4)) * Int64(4))
                res.extend(_pack8(f0, f1, f2, f3, f4, f5, f6, f7))
            else:
                u0, u1, u2, u3 = ld_global_v4_u32(ws_base + elem_off * Int64(2))
                res.extend((u0, u1, u2, u3))
        return tuple(res)

    def _load_static_w_8ch_f32(w_base, col64, w_is_fp32):
        packed = _load_static_w_8ch_bf16x2(w_base, col64, w_is_fp32)
        t0 = _unpack8(packed[0], packed[1], packed[2], packed[3])
        t1 = _unpack8(packed[4], packed[5], packed[6], packed[7])
        t2 = _unpack8(packed[8], packed[9], packed[10], packed[11])
        t3 = _unpack8(packed[12], packed[13], packed[14], packed[15])
        return (*t0, *t1, *t2, *t3)

    def _load_dyn_ws_8ch_f32(ws_base, c64, col64, w_is_fp32):
        packed = _load_dyn_ws_8ch_bf16x2(ws_base, c64, col64, w_is_fp32)
        t0 = _unpack8(packed[0], packed[1], packed[2], packed[3])
        t1 = _unpack8(packed[4], packed[5], packed[6], packed[7])
        t2 = _unpack8(packed[8], packed[9], packed[10], packed[11])
        t3 = _unpack8(packed[12], packed[13], packed[14], packed[15])
        return (*t0, *t1, *t2, *t3)

    def _fuse_add_res_pair(y_u, add_u, res_u, has_res):
        ya, yb = _unpack_bf16x2(y_u)
        aa, ab = _unpack_bf16x2(add_u)
        if cutlass.const_expr(has_res):
            ra, rb = _unpack_bf16x2(res_u)
            aa = _add_rn(ra, aa)
            ab = _add_rn(rb, ab)
        return _pack_bf16x2(_add_rn(aa, ya), _add_rn(ab, yb))

    def _static_fwd_compute_8(a, b, c, d, w0, w1, w2, w3, scale):
        zf = Float32(0.0)
        ac0 = _fma_rn(d[0], w3[0], _fma_rn(c[0], w2[0], _fma_rn(b[0], w1[0], _fma_rn(a[0], w0[0], zf))))
        ac1 = _fma_rn(d[1], w3[1], _fma_rn(c[1], w2[1], _fma_rn(b[1], w1[1], _fma_rn(a[1], w0[1], zf))))
        ac2 = _fma_rn(d[2], w3[2], _fma_rn(c[2], w2[2], _fma_rn(b[2], w1[2], _fma_rn(a[2], w0[2], zf))))
        ac3 = _fma_rn(d[3], w3[3], _fma_rn(c[3], w2[3], _fma_rn(b[3], w1[3], _fma_rn(a[3], w0[3], zf))))
        ac4 = _fma_rn(d[4], w3[4], _fma_rn(c[4], w2[4], _fma_rn(b[4], w1[4], _fma_rn(a[4], w0[4], zf))))
        ac5 = _fma_rn(d[5], w3[5], _fma_rn(c[5], w2[5], _fma_rn(b[5], w1[5], _fma_rn(a[5], w0[5], zf))))
        ac6 = _fma_rn(d[6], w3[6], _fma_rn(c[6], w2[6], _fma_rn(b[6], w1[6], _fma_rn(a[6], w0[6], zf))))
        ac7 = _fma_rn(d[7], w3[7], _fma_rn(c[7], w2[7], _fma_rn(b[7], w1[7], _fma_rn(a[7], w0[7], zf))))
        return _pack8(
            _mul_rn(_add_rn(ac0, d[0]), scale), _mul_rn(_add_rn(ac1, d[1]), scale),
            _mul_rn(_add_rn(ac2, d[2]), scale), _mul_rn(_add_rn(ac3, d[3]), scale),
            _mul_rn(_add_rn(ac4, d[4]), scale), _mul_rn(_add_rn(ac5, d[5]), scale),
            _mul_rn(_add_rn(ac6, d[6]), scale), _mul_rn(_add_rn(ac7, d[7]), scale),
        )

    def _dyn_fwd_compute_8(d, c, b, a, ws0, ws1, ws2, ws3, d0, d1, d2, d3, scale):
        ac0 = _fma_rn(a[0], _add_rn(ws3[0], d3), _fma_rn(b[0], _add_rn(ws2[0], d2), _fma_rn(c[0], _add_rn(ws1[0], d1), _mul_rn(d[0], _add_rn(ws0[0], d0)))))
        ac1 = _fma_rn(a[1], _add_rn(ws3[1], d3), _fma_rn(b[1], _add_rn(ws2[1], d2), _fma_rn(c[1], _add_rn(ws1[1], d1), _mul_rn(d[1], _add_rn(ws0[1], d0)))))
        ac2 = _fma_rn(a[2], _add_rn(ws3[2], d3), _fma_rn(b[2], _add_rn(ws2[2], d2), _fma_rn(c[2], _add_rn(ws1[2], d1), _mul_rn(d[2], _add_rn(ws0[2], d0)))))
        ac3 = _fma_rn(a[3], _add_rn(ws3[3], d3), _fma_rn(b[3], _add_rn(ws2[3], d2), _fma_rn(c[3], _add_rn(ws1[3], d1), _mul_rn(d[3], _add_rn(ws0[3], d0)))))
        ac4 = _fma_rn(a[4], _add_rn(ws3[4], d3), _fma_rn(b[4], _add_rn(ws2[4], d2), _fma_rn(c[4], _add_rn(ws1[4], d1), _mul_rn(d[4], _add_rn(ws0[4], d0)))))
        ac5 = _fma_rn(a[5], _add_rn(ws3[5], d3), _fma_rn(b[5], _add_rn(ws2[5], d2), _fma_rn(c[5], _add_rn(ws1[5], d1), _mul_rn(d[5], _add_rn(ws0[5], d0)))))
        ac6 = _fma_rn(a[6], _add_rn(ws3[6], d3), _fma_rn(b[6], _add_rn(ws2[6], d2), _fma_rn(c[6], _add_rn(ws1[6], d1), _mul_rn(d[6], _add_rn(ws0[6], d0)))))
        ac7 = _fma_rn(a[7], _add_rn(ws3[7], d3), _fma_rn(b[7], _add_rn(ws2[7], d2), _fma_rn(c[7], _add_rn(ws1[7], d1), _mul_rn(d[7], _add_rn(ws0[7], d0)))))
        return _pack8(
            _mul_rn(_add_rn(ac0, d[0]), scale), _mul_rn(_add_rn(ac1, d[1]), scale),
            _mul_rn(_add_rn(ac2, d[2]), scale), _mul_rn(_add_rn(ac3, d[3]), scale),
            _mul_rn(_add_rn(ac4, d[4]), scale), _mul_rn(_add_rn(ac5, d[5]), scale),
            _mul_rn(_add_rn(ac6, d[6]), scale), _mul_rn(_add_rn(ac7, d[7]), scale),
        )

    def _dw_acc8(dw, gv, x):
        return (
            dw[0] + gv[0] * x[0], dw[1] + gv[1] * x[1], dw[2] + gv[2] * x[2], dw[3] + gv[3] * x[3],
            dw[4] + gv[4] * x[4], dw[5] + gv[5] * x[5], dw[6] + gv[6] * x[6], dw[7] + gv[7] * x[7],
        )

    def _dyn_tap_acc8(dw, gv, x, need_dw, need_ddyn):
        p0 = gv[0] * x[0]; p1 = gv[1] * x[1]; p2 = gv[2] * x[2]; p3 = gv[3] * x[3]
        p4 = gv[4] * x[4]; p5 = gv[5] * x[5]; p6 = gv[6] * x[6]; p7 = gv[7] * x[7]
        if cutlass.const_expr(need_dw):
            dw = (
                dw[0] + p0, dw[1] + p1, dw[2] + p2, dw[3] + p3,
                dw[4] + p4, dw[5] + p5, dw[6] + p6, dw[7] + p7,
            )
        r = Float32(0.0)
        if cutlass.const_expr(need_ddyn):
            r = _half_warp_sum_f32(((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7)))
        return dw, r

    def _static_dx_step4(dx_emit, dx_b, dx_a, w0, w1, w2, w3, gb, dx_s_ptr, do_store):
        if do_store:
            st_global_cs_v4_u32(
                dx_s_ptr,
                _sconv_bf16x2_fma_rn(w0[0], gb[0], dx_emit[0]),
                _sconv_bf16x2_fma_rn(w0[1], gb[1], dx_emit[1]),
                _sconv_bf16x2_fma_rn(w0[2], gb[2], dx_emit[2]),
                _sconv_bf16x2_fma_rn(w0[3], gb[3], dx_emit[3]),
            )
        nb = (
            _sconv_bf16x2_fma_rn(w1[0], gb[0], dx_b[0]),
            _sconv_bf16x2_fma_rn(w1[1], gb[1], dx_b[1]),
            _sconv_bf16x2_fma_rn(w1[2], gb[2], dx_b[2]),
            _sconv_bf16x2_fma_rn(w1[3], gb[3], dx_b[3]),
        )
        na = (
            _sconv_bf16x2_fma_rn(w2[0], gb[0], dx_a[0]),
            _sconv_bf16x2_fma_rn(w2[1], gb[1], dx_a[1]),
            _sconv_bf16x2_fma_rn(w2[2], gb[2], dx_a[2]),
            _sconv_bf16x2_fma_rn(w2[3], gb[3], dx_a[3]),
        )
        ne = (
            _sconv_bf16x2_fma_rn(w3[0], gb[0], gb[0]),
            _sconv_bf16x2_fma_rn(w3[1], gb[1], gb[1]),
            _sconv_bf16x2_fma_rn(w3[2], gb[2], gb[2]),
            _sconv_bf16x2_fma_rn(w3[3], gb[3], gb[3]),
        )
        return nb, na, ne

    def _dyn_dx_step4(dx_emit, dx_b, dx_a, ws0, ws1, ws2, ws3, d0_b2, d1_b2, d2_b2, d3_b2, gb, dx_s_ptr, do_store):
        if do_store:
            st_global_cs_v4_u32(
                dx_s_ptr,
                _sconv_bf16x2_fma_rn(_bf16x2_add_rn(ws3[0], d3_b2), gb[0], dx_emit[0]),
                _sconv_bf16x2_fma_rn(_bf16x2_add_rn(ws3[1], d3_b2), gb[1], dx_emit[1]),
                _sconv_bf16x2_fma_rn(_bf16x2_add_rn(ws3[2], d3_b2), gb[2], dx_emit[2]),
                _sconv_bf16x2_fma_rn(_bf16x2_add_rn(ws3[3], d3_b2), gb[3], dx_emit[3]),
            )
        nb = (
            _sconv_bf16x2_fma_rn(_bf16x2_add_rn(ws2[0], d2_b2), gb[0], dx_b[0]),
            _sconv_bf16x2_fma_rn(_bf16x2_add_rn(ws2[1], d2_b2), gb[1], dx_b[1]),
            _sconv_bf16x2_fma_rn(_bf16x2_add_rn(ws2[2], d2_b2), gb[2], dx_b[2]),
            _sconv_bf16x2_fma_rn(_bf16x2_add_rn(ws2[3], d2_b2), gb[3], dx_b[3]),
        )
        na = (
            _sconv_bf16x2_fma_rn(_bf16x2_add_rn(ws1[0], d1_b2), gb[0], dx_a[0]),
            _sconv_bf16x2_fma_rn(_bf16x2_add_rn(ws1[1], d1_b2), gb[1], dx_a[1]),
            _sconv_bf16x2_fma_rn(_bf16x2_add_rn(ws1[2], d1_b2), gb[2], dx_a[2]),
            _sconv_bf16x2_fma_rn(_bf16x2_add_rn(ws1[3], d1_b2), gb[3], dx_a[3]),
        )
        ne = (
            _sconv_bf16x2_fma_rn(_bf16x2_add_rn(ws0[0], d0_b2), gb[0], gb[0]),
            _sconv_bf16x2_fma_rn(_bf16x2_add_rn(ws0[1], d0_b2), gb[1], gb[1]),
            _sconv_bf16x2_fma_rn(_bf16x2_add_rn(ws0[2], d0_b2), gb[2], gb[2]),
            _sconv_bf16x2_fma_rn(_bf16x2_add_rn(ws0[3], d0_b2), gb[3], gb[3]),
        )
        return nb, na, ne

    class _Sm100SconvBwdStage2Base:
        """PDL-overlapped deterministic Stage 2 FP32 partial -> dW reducer (4x tap-parallel, 4x unrolled)."""

        @cute.kernel
        def stage2_kernel(self, dw_part_base, dw_base, c64, nt_eff):
            tid = Int32(cute.arch.thread_idx()[0])
            bidx = Int32(cute.arch.block_idx()[0])
            tap = Int32(cute.arch.block_idx()[1])
            wid = tid >> Int32(5)
            lane = tid & Int32(31)
            col = bidx * Int32(32) + lane
            col64 = Int64(col)
            in_bounds = col64 < c64

            smem_ptr = cute.arch.alloc_smem(cutlass.Uint8, _SCONV_STAGE2_WARPS * 32 * 4, alignment=16)
            s_base = Uint32(smem_ptr.toint())

            cute.arch.griddepcontrol_wait()

            acc = Float32(0.0)
            if in_bounds:
                stride_k_bytes = c64 * Int64(16)
                base_tap = dw_part_base + (Int64(tap) * c64 + col64) * Int64(4)
                k = wid
                step1 = Int32(_SCONV_STAGE2_WARPS)
                step2 = Int32(_SCONV_STAGE2_WARPS * 2)
                step3 = Int32(_SCONV_STAGE2_WARPS * 3)
                step4 = Int32(_SCONV_STAGE2_WARPS * 4)
                while k + step3 < nt_eff:
                    v0 = ld_global_f32(base_tap + Int64(k) * stride_k_bytes)
                    v1 = ld_global_f32(base_tap + Int64(k + step1) * stride_k_bytes)
                    v2 = ld_global_f32(base_tap + Int64(k + step2) * stride_k_bytes)
                    v3 = ld_global_f32(base_tap + Int64(k + step3) * stride_k_bytes)
                    acc = acc + (v0 + v1) + (v2 + v3)
                    k = k + step4
                while k < nt_eff:
                    acc = acc + ld_global_f32(base_tap + Int64(k) * stride_k_bytes)
                    k = k + step1

            st_shared_f32(s_base + Uint32((wid * Int32(32) + lane) * Int32(4)), acc)
            cute.arch.barrier()

            if wid == Int32(0) and in_bounds:
                tot = Float32(0.0)
                for w_i in cutlass.range_constexpr(_SCONV_STAGE2_WARPS):
                    tot = tot + ld_shared_f32(s_base + Uint32((w_i * 32 + lane) * 4))

                if cutlass.const_expr(self.transposed_dw):
                    out_elem = Int64(tap) * c64 + col64
                else:
                    out_elem = col64 * Int64(4) + Int64(tap)

                if cutlass.const_expr(self.dw_is_fp32):
                    st_global_u32(dw_base + out_elem * Int64(4), Uint32(_bitcast_f32_to_i32(tot)))
                else:
                    p = _pack_bf16x2(tot, Float32(0.0))
                    st_global_u16(dw_base + out_elem * Int64(2), p & Uint32(0xFFFF))

    class _Sm100StaticSconvFwd:
        def __init__(self, has_cu: bool, has_addend: bool, has_res: bool, w_is_fp32: bool):
            self.has_cu = bool(has_cu)
            self.has_addend = bool(has_addend)
            self.has_res = bool(has_res and has_addend)
            self.w_is_fp32 = bool(w_is_fp32)

        @cute.jit
        def __call__(
            self,
            mAnchor,
            x_base,
            w_base,
            cu_base,
            out_base,
            add_base,
            res_base,
            t_len,
            c_len,
            chunk_t,
            num_seqs,
            sx_bytes,
            so_bytes,
            sa_bytes,
            sr_bytes,
            scale,
            grid_t,
            grid_c,
            stream,
        ):
            _ = mAnchor
            self.kernel(
                x_base,
                w_base,
                cu_base,
                out_base,
                add_base,
                res_base,
                t_len,
                c_len,
                chunk_t,
                num_seqs,
                sx_bytes,
                so_bytes,
                sa_bytes,
                sr_bytes,
                scale,
            ).launch(
                grid=(grid_c, grid_t, 1),
                block=(_SCONV_CUTE_FWD_BLOCK_C // 8, 1, 1),
                stream=stream,
            )

        @cute.kernel
        def kernel(
            self,
            x_base,
            w_base,
            cu_base,
            out_base,
            add_base,
            res_base,
            t_len,
            c_len,
            chunk_t,
            num_seqs,
            sx_bytes,
            so_bytes,
            sa_bytes,
            sr_bytes,
            scale,
        ):
            stages = 4 if self.has_addend else 8
            n_streams = 1 + (1 if self.has_addend else 0) + (1 if self.has_res else 0)
            stage_bytes = _SCONV_CUTE_FWD_BLOCK_C * 2  # 512 B/stage (4 cache lines, 128b per thread)
            smem_ptr = cute.arch.alloc_smem(
                cutlass.Uint8, stages * n_streams * stage_bytes, alignment=128
            )
            x_smem = Uint32(smem_ptr.toint())
            a_smem = x_smem + Uint32(stages * stage_bytes)
            r_smem = a_smem + Uint32(stages * stage_bytes)

            i_c = Int64(cute.arch.block_idx()[0])
            i_t = Int64(cute.arch.block_idx()[1])
            tid = Int32(cute.arch.thread_idx()[0])
            t_off_u32 = Uint32(tid * Int32(16))

            col64 = i_c * Int64(_SCONV_CUTE_FWD_BLOCK_C) + Int64(tid) * Int64(8)
            in_c = col64 < c_len
            t0 = i_t * Int64(chunk_t)
            if in_c and t0 < t_len:
                t1 = t0 + Int64(chunk_t)
                if t1 > t_len:
                    t1 = t_len

                zf = Float32(0.0)
                z0 = Uint32(0)
                w_all = _load_static_w_8ch_f32(w_base, col64, self.w_is_fp32)
                w0 = w_all[0:8]
                w1 = w_all[8:16]
                w2 = w_all[16:24]
                w3 = w_all[24:32]

                col_bytes = col64 * Int64(2)
                x_col_base = x_base + col_bytes
                o_col_base = out_base + col_bytes
                a_col_base = add_base + col_bytes
                r_col_base = res_base + col_bytes

                seq_idx = Int32(0)
                bos = Int64(0)
                eos = t_len
                if cutlass.const_expr(self.has_cu):
                    seq_idx, bos, eos = _bsearch_seq_bounds(cu_base, num_seqs, t0)

                seg_start = t0
                while seg_start < t1:
                    seg_end = eos if eos < t1 else t1
                    if seg_end > seg_start:
                        for k in cutlass.range_constexpr(stages - 1):
                            tp_k = seg_start + Int64(k)
                            if tp_k < seg_end:
                                s_off = Uint32(k * stage_bytes) + t_off_u32
                                cp_async_cg_256(x_smem + s_off, x_col_base + tp_k * sx_bytes)
                                if cutlass.const_expr(self.has_addend):
                                    cp_async_cg_256(a_smem + s_off, a_col_base + tp_k * sa_bytes)
                                if cutlass.const_expr(self.has_res):
                                    cp_async_cg_256(r_smem + s_off, r_col_base + tp_k * sr_bytes)
                            cp_async_commit()

                        m3 = (zf, zf, zf, zf, zf, zf, zf, zf)
                        m2 = (zf, zf, zf, zf, zf, zf, zf, zf)
                        m1 = (zf, zf, zf, zf, zf, zf, zf, zf)
                        if seg_start - Int64(3) >= bos:
                            h0, h1, h2, h3 = ld_global_v4_u32(x_col_base + (seg_start - Int64(3)) * sx_bytes)
                            m3 = _unpack8(h0, h1, h2, h3)
                        if seg_start - Int64(2) >= bos:
                            h0, h1, h2, h3 = ld_global_v4_u32(x_col_base + (seg_start - Int64(2)) * sx_bytes)
                            m2 = _unpack8(h0, h1, h2, h3)
                        if seg_start - Int64(1) >= bos:
                            h0, h1, h2, h3 = ld_global_v4_u32(x_col_base + (seg_start - Int64(1)) * sx_bytes)
                            m1 = _unpack8(h0, h1, h2, h3)

                        t = seg_start
                        tp = seg_start + Int64(stages - 1)
                        x_p_ptr = x_col_base + tp * sx_bytes
                        a_p_ptr = a_col_base + tp * sa_bytes
                        r_p_ptr = r_col_base + tp * sr_bytes
                        o_t_ptr = o_col_base + t * so_bytes
                        slot = Int32(0)
                        p_slot = Int32(stages - 1)

                        # 4x unrolled zero-MOV sliding window (reg=124 -> 16 blks/SM!).
                        while t + Int64(3) < seg_end:
                            m0 = (zf, zf, zf, zf, zf, zf, zf, zf)
                            for u in cutlass.range_constexpr(4):
                                tp_u = tp + Int64(u)
                                if tp_u < seg_end:
                                    p_u = (p_slot + Int32(u)) & Int32(stages - 1)
                                    p_off = Uint32(p_u * Int32(stage_bytes)) + t_off_u32
                                    cp_async_cg_256(x_smem + p_off, x_p_ptr)
                                    if cutlass.const_expr(self.has_addend):
                                        cp_async_cg_256(a_smem + p_off, a_p_ptr)
                                    if cutlass.const_expr(self.has_res):
                                        cp_async_cg_256(r_smem + p_off, r_p_ptr)
                                cp_async_commit()
                                cp_async_wait_group(stages - 1)

                                c_u = (slot + Int32(u)) & Int32(stages - 1)
                                c_off = Uint32(c_u * Int32(stage_bytes)) + t_off_u32
                                xu0, xu1, xu2, xu3 = ld_shared_v4_u32(x_smem + c_off)
                                xv = _unpack8(xu0, xu1, xu2, xu3)
                                if cutlass.const_expr(u == 0):
                                    m0 = xv
                                    y0, y1, y2, y3 = _static_fwd_compute_8(m3, m2, m1, m0, w0, w1, w2, w3, scale)
                                elif cutlass.const_expr(u == 1):
                                    m3 = xv
                                    y0, y1, y2, y3 = _static_fwd_compute_8(m2, m1, m0, m3, w0, w1, w2, w3, scale)
                                elif cutlass.const_expr(u == 2):
                                    m2 = xv
                                    y0, y1, y2, y3 = _static_fwd_compute_8(m1, m0, m3, m2, w0, w1, w2, w3, scale)
                                else:
                                    m1 = xv
                                    y0, y1, y2, y3 = _static_fwd_compute_8(m0, m3, m2, m1, w0, w1, w2, w3, scale)

                                if cutlass.const_expr(self.has_addend):
                                    a0, a1, a2, a3 = ld_shared_v4_u32(a_smem + c_off)
                                    r0, r1, r2, r3 = z0, z0, z0, z0
                                    if cutlass.const_expr(self.has_res):
                                        r0, r1, r2, r3 = ld_shared_v4_u32(r_smem + c_off)
                                    y0 = _fuse_add_res_pair(y0, a0, r0, self.has_res)
                                    y1 = _fuse_add_res_pair(y1, a1, r1, self.has_res)
                                    y2 = _fuse_add_res_pair(y2, a2, r2, self.has_res)
                                    y3 = _fuse_add_res_pair(y3, a3, r3, self.has_res)

                                st_global_cs_v4_u32(o_t_ptr, y0, y1, y2, y3)
                                x_p_ptr = x_p_ptr + sx_bytes
                                if cutlass.const_expr(self.has_addend):
                                    a_p_ptr = a_p_ptr + sa_bytes
                                if cutlass.const_expr(self.has_res):
                                    r_p_ptr = r_p_ptr + sr_bytes
                                o_t_ptr = o_t_ptr + so_bytes

                            slot = (slot + Int32(4)) & Int32(stages - 1)
                            p_slot = (p_slot + Int32(4)) & Int32(stages - 1)
                            tp = tp + Int64(4)
                            t = t + Int64(4)

                        # Scalar tail for final 0..3 tokens
                        while t < seg_end:
                            if tp < seg_end:
                                p_off = Uint32(p_slot * Int32(stage_bytes)) + t_off_u32
                                cp_async_cg_256(x_smem + p_off, x_p_ptr)
                                if cutlass.const_expr(self.has_addend):
                                    cp_async_cg_256(a_smem + p_off, a_p_ptr)
                                if cutlass.const_expr(self.has_res):
                                    cp_async_cg_256(r_smem + p_off, r_p_ptr)
                            cp_async_commit()
                            cp_async_wait_group(stages - 1)

                            c_off = Uint32(slot * Int32(stage_bytes)) + t_off_u32
                            xu0, xu1, xu2, xu3 = ld_shared_v4_u32(x_smem + c_off)
                            xv = _unpack8(xu0, xu1, xu2, xu3)
                            y0, y1, y2, y3 = _static_fwd_compute_8(m3, m2, m1, xv, w0, w1, w2, w3, scale)
                            if cutlass.const_expr(self.has_addend):
                                a0, a1, a2, a3 = ld_shared_v4_u32(a_smem + c_off)
                                r0, r1, r2, r3 = z0, z0, z0, z0
                                if cutlass.const_expr(self.has_res):
                                    r0, r1, r2, r3 = ld_shared_v4_u32(r_smem + c_off)
                                y0 = _fuse_add_res_pair(y0, a0, r0, self.has_res)
                                y1 = _fuse_add_res_pair(y1, a1, r1, self.has_res)
                                y2 = _fuse_add_res_pair(y2, a2, r2, self.has_res)
                                y3 = _fuse_add_res_pair(y3, a3, r3, self.has_res)

                            st_global_cs_v4_u32(o_t_ptr, y0, y1, y2, y3)
                            m3 = m2; m2 = m1; m1 = xv
                            slot = (slot + Int32(1)) & Int32(stages - 1)
                            p_slot = (p_slot + Int32(1)) & Int32(stages - 1)
                            x_p_ptr = x_p_ptr + sx_bytes
                            if cutlass.const_expr(self.has_addend):
                                a_p_ptr = a_p_ptr + sa_bytes
                            if cutlass.const_expr(self.has_res):
                                r_p_ptr = r_p_ptr + sr_bytes
                            o_t_ptr = o_t_ptr + so_bytes
                            tp = tp + Int64(1)
                            t = t + Int64(1)
                        cp_async_wait_group(0)

                    seg_start = seg_end
                    if seg_start < t1:
                        if cutlass.const_expr(self.has_cu):
                            if seq_idx + Int32(1) < num_seqs:
                                seq_idx = seq_idx + Int32(1)
                                bos = Int64(ld_global_s32(cu_base + Int64(seq_idx) * Int64(4)))
                                eos = Int64(ld_global_s32(cu_base + Int64(seq_idx + Int32(1)) * Int64(4)))
                            else:
                                seg_start = t1
                        else:
                            seg_start = t1

    class _Sm100StaticSconvBwd(_Sm100SconvBwdStage2Base):
        def __init__(
            self,
            has_cu: bool,
            w_is_fp32: bool,
            need_dx: bool,
            need_dw: bool,
            dw_is_fp32: bool,
        ):
            self.has_cu = bool(has_cu)
            self.w_is_fp32 = bool(w_is_fp32)
            self.need_dx = bool(need_dx)
            self.need_dw = bool(need_dw)
            self.dw_is_fp32 = bool(dw_is_fp32)
            self.transposed_dw = False

        @cute.jit
        def __call__(
            self,
            mAnchor,
            x_base,
            dy_base,
            w_base,
            cu_base,
            dx_base,
            dw_part_base,
            dw_base,
            t_len,
            c_len,
            chunk_t,
            num_seqs,
            sx_bytes,
            sdy_bytes,
            sdx_bytes,
            scale,
            grid_c,
            nt_eff,
            s2_grid_c,
            stream,
        ):
            _ = mAnchor
            self.stage1_kernel(
                x_base,
                dy_base,
                w_base,
                cu_base,
                dx_base,
                dw_part_base,
                t_len,
                c_len,
                chunk_t,
                num_seqs,
                sx_bytes,
                sdy_bytes,
                sdx_bytes,
                scale,
            ).launch(
                grid=(grid_c, nt_eff, 1),
                block=(_SCONV_CUTE_BWD_BLOCK_C // 8, 1, 1),
                stream=stream,
            )
            if cutlass.const_expr(self.need_dw):
                self.stage2_kernel(
                    dw_part_base,
                    dw_base,
                    c_len,
                    nt_eff,
                ).launch(
                    grid=(s2_grid_c, 4, 1),
                    block=(_SCONV_STAGE2_WARPS * 32, 1, 1),
                    stream=stream,
                    use_pdl=True,
                )

        @cute.kernel
        def stage1_kernel(
            self,
            x_base,
            dy_base,
            w_base,
            cu_base,
            dx_base,
            dw_part_base,
            t_len,
            c_len,
            chunk_t,
            num_seqs,
            sx_bytes,
            sdy_bytes,
            sdx_bytes,
            scale,
        ):
            stages = 8
            stage_bytes = _SCONV_CUTE_BWD_BLOCK_C * 2  # 512 B/stage (4 cache lines, 128b per thread)
            n_streams = 1 + (1 if self.need_dw else 0)
            smem_ptr = cute.arch.alloc_smem(
                cutlass.Uint8, stages * n_streams * stage_bytes, alignment=128
            )
            dy_smem = Uint32(smem_ptr.toint())
            x_smem = dy_smem + Uint32(stages * stage_bytes)

            i_c = Int64(cute.arch.block_idx()[0])
            i_t = Int64(cute.arch.block_idx()[1])
            tid = Int32(cute.arch.thread_idx()[0])
            t_off_u32 = Uint32(tid * Int32(16))

            col64 = i_c * Int64(_SCONV_CUTE_BWD_BLOCK_C) + Int64(tid) * Int64(8)
            in_c = col64 < c_len
            t0 = i_t * Int64(chunk_t)
            cute.arch.griddepcontrol_wait()

            zf = Float32(0.0)
            z0 = Uint32(0)
            dw0 = (zf, zf, zf, zf, zf, zf, zf, zf)
            dw1 = (zf, zf, zf, zf, zf, zf, zf, zf)
            dw2 = (zf, zf, zf, zf, zf, zf, zf, zf)
            dw3 = (zf, zf, zf, zf, zf, zf, zf, zf)

            if in_c and t0 < t_len:
                t1 = t0 + Int64(chunk_t)
                if t1 > t_len:
                    t1 = t_len

                w0 = (z0, z0, z0, z0); w1 = (z0, z0, z0, z0); w2 = (z0, z0, z0, z0); w3 = (z0, z0, z0, z0)
                if cutlass.const_expr(self.need_dx):
                    wp = _load_static_w_8ch_bf16x2(w_base, col64, self.w_is_fp32)
                    w0 = wp[0:4]; w1 = wp[4:8]; w2 = wp[8:12]; w3 = wp[12:16]

                col_bytes = col64 * Int64(2)
                x_col_base = x_base + col_bytes
                dy_col_base = dy_base + col_bytes
                dx_col_base = dx_base + col_bytes

                seq_idx = Int32(0)
                bos = Int64(0)
                eos = t_len
                if cutlass.const_expr(self.has_cu):
                    seq_idx, bos, eos = _bsearch_seq_bounds(cu_base, num_seqs, t0)

                seg_start = t0
                while seg_start < t1:
                    seg_end = eos if eos < t1 else t1
                    if seg_end > seg_start:
                        loop_end = (seg_end + Int64(3)) if cutlass.const_expr(self.need_dx) else seg_end
                        dy_lim = eos if eos < loop_end else loop_end
                        for k in cutlass.range_constexpr(stages - 1):
                            tp_k = seg_start + Int64(k)
                            s_off = Uint32(k * stage_bytes) + t_off_u32
                            if tp_k < dy_lim:
                                cp_async_cg_256(dy_smem + s_off, dy_col_base + tp_k * sdy_bytes)
                            if cutlass.const_expr(self.need_dw):
                                if tp_k < seg_end:
                                    cp_async_cg_256(x_smem + s_off, x_col_base + tp_k * sx_bytes)
                            cp_async_commit()

                        m3 = (zf, zf, zf, zf, zf, zf, zf, zf)
                        m2 = (zf, zf, zf, zf, zf, zf, zf, zf)
                        m1 = (zf, zf, zf, zf, zf, zf, zf, zf)
                        if cutlass.const_expr(self.need_dw):
                            if seg_start - Int64(3) >= bos:
                                h0, h1, h2, h3 = ld_global_v4_u32(x_col_base + (seg_start - Int64(3)) * sx_bytes)
                                m3 = _unpack8(h0, h1, h2, h3)
                            if seg_start - Int64(2) >= bos:
                                h0, h1, h2, h3 = ld_global_v4_u32(x_col_base + (seg_start - Int64(2)) * sx_bytes)
                                m2 = _unpack8(h0, h1, h2, h3)
                            if seg_start - Int64(1) >= bos:
                                h0, h1, h2, h3 = ld_global_v4_u32(x_col_base + (seg_start - Int64(1)) * sx_bytes)
                                m1 = _unpack8(h0, h1, h2, h3)

                        dx3 = (z0, z0, z0, z0)
                        dx2 = (z0, z0, z0, z0)
                        dx1 = (z0, z0, z0, z0)

                        s = seg_start
                        sp = seg_start + Int64(stages - 1)
                        dy_p_ptr = dy_col_base + sp * sdy_bytes
                        x_p_ptr = x_col_base + sp * sx_bytes
                        dx_s_ptr = dx_col_base + (seg_start - Int64(3)) * sdx_bytes
                        slot = Int32(0)
                        p_slot = Int32(stages - 1)

                        # Prologue: first 3 tokens (fills dx3, dx2, dx1 pipeline)
                        pro_end = seg_start + Int64(3) if cutlass.const_expr(self.need_dx) else seg_start
                        if pro_end > loop_end:
                            pro_end = loop_end
                        while s < pro_end:
                            p_off = Uint32(p_slot * Int32(stage_bytes)) + t_off_u32
                            if sp < dy_lim:
                                cp_async_cg_256(dy_smem + p_off, dy_p_ptr)
                            if cutlass.const_expr(self.need_dw):
                                if sp < seg_end:
                                    cp_async_cg_256(x_smem + p_off, x_p_ptr)
                            cp_async_commit()
                            cp_async_wait_group(stages - 1)

                            c0_off = Uint32(slot * Int32(stage_bytes)) + t_off_u32
                            gv = (zf, zf, zf, zf, zf, zf, zf, zf)
                            gb = (z0, z0, z0, z0)
                            if s < eos:
                                gu0, gu1, gu2, gu3 = ld_shared_v4_u32(dy_smem + c0_off)
                                ga = _unpack8(gu0, gu1, gu2, gu3)
                                gv = (ga[0] * scale, ga[1] * scale, ga[2] * scale, ga[3] * scale,
                                      ga[4] * scale, ga[5] * scale, ga[6] * scale, ga[7] * scale)
                                if cutlass.const_expr(self.need_dx):
                                    gb = _pack8(*gv)
                            if cutlass.const_expr(self.need_dw):
                                if s < seg_end:
                                    xu0, xu1, xu2, xu3 = ld_shared_v4_u32(x_smem + c0_off)
                                    xv = _unpack8(xu0, xu1, xu2, xu3)
                                    dw0 = _dw_acc8(dw0, gv, m3); dw1 = _dw_acc8(dw1, gv, m2)
                                    dw2 = _dw_acc8(dw2, gv, m1); dw3 = _dw_acc8(dw3, gv, xv)
                                    m3 = m2; m2 = m1; m1 = xv
                            if cutlass.const_expr(self.need_dx):
                                dx3, dx2, dx1 = _static_dx_step4(dx3, dx2, dx1, w0, w1, w2, w3, gb, dx_s_ptr, False)

                            slot = (slot + Int32(1)) & Int32(7)
                            p_slot = (p_slot + Int32(1)) & Int32(7)
                            dy_p_ptr = dy_p_ptr + sdy_bytes
                            if cutlass.const_expr(self.need_dw):
                                x_p_ptr = x_p_ptr + sx_bytes
                            if cutlass.const_expr(self.need_dx):
                                dx_s_ptr = dx_s_ptr + sdx_bytes
                            sp = sp + Int64(1)
                            s = s + Int64(1)

                        # Hot 4x-unrolled interior (proven 70% HBM3e on D=4608, 60% on D=1024!).
                        while s + Int64(3) < seg_end:
                            m0 = (zf, zf, zf, zf, zf, zf, zf, zf)
                            for u in cutlass.range_constexpr(4):
                                sp_u = sp + Int64(u)
                                p_u = (p_slot + Int32(u)) & Int32(7)
                                p_off = Uint32(p_u * Int32(stage_bytes)) + t_off_u32
                                if sp_u < dy_lim:
                                    cp_async_cg_256(dy_smem + p_off, dy_p_ptr)
                                if cutlass.const_expr(self.need_dw):
                                    if sp_u < seg_end:
                                        cp_async_cg_256(x_smem + p_off, x_p_ptr)
                                cp_async_commit()
                                cp_async_wait_group(stages - 1)

                                c_u = (slot + Int32(u)) & Int32(7)
                                c0_off = Uint32(c_u * Int32(stage_bytes)) + t_off_u32
                                gu0, gu1, gu2, gu3 = ld_shared_v4_u32(dy_smem + c0_off)
                                ga = _unpack8(gu0, gu1, gu2, gu3)
                                gv = (ga[0] * scale, ga[1] * scale, ga[2] * scale, ga[3] * scale,
                                      ga[4] * scale, ga[5] * scale, ga[6] * scale, ga[7] * scale)
                                if cutlass.const_expr(self.need_dw):
                                    xu0, xu1, xu2, xu3 = ld_shared_v4_u32(x_smem + c0_off)
                                    xv = _unpack8(xu0, xu1, xu2, xu3)
                                    if cutlass.const_expr(u == 0):
                                        m0 = xv
                                        dw0 = _dw_acc8(dw0, gv, m3); dw1 = _dw_acc8(dw1, gv, m2)
                                        dw2 = _dw_acc8(dw2, gv, m1); dw3 = _dw_acc8(dw3, gv, m0)
                                    elif cutlass.const_expr(u == 1):
                                        m3 = xv
                                        dw0 = _dw_acc8(dw0, gv, m2); dw1 = _dw_acc8(dw1, gv, m1)
                                        dw2 = _dw_acc8(dw2, gv, m0); dw3 = _dw_acc8(dw3, gv, m3)
                                    elif cutlass.const_expr(u == 2):
                                        m2 = xv
                                        dw0 = _dw_acc8(dw0, gv, m1); dw1 = _dw_acc8(dw1, gv, m0)
                                        dw2 = _dw_acc8(dw2, gv, m3); dw3 = _dw_acc8(dw3, gv, m2)
                                    else:
                                        m1 = xv
                                        dw0 = _dw_acc8(dw0, gv, m0); dw1 = _dw_acc8(dw1, gv, m3)
                                        dw2 = _dw_acc8(dw2, gv, m2); dw3 = _dw_acc8(dw3, gv, m1)
                                if cutlass.const_expr(self.need_dx):
                                    gb = _pack8(*gv)
                                    if cutlass.const_expr(u == 0 or u == 3):
                                        dx2, dx1, dx3 = _static_dx_step4(dx3, dx2, dx1, w0, w1, w2, w3, gb, dx_s_ptr, True)
                                    elif cutlass.const_expr(u == 1):
                                        dx1, dx3, dx2 = _static_dx_step4(dx2, dx1, dx3, w0, w1, w2, w3, gb, dx_s_ptr, True)
                                    else:
                                        dx3, dx2, dx1 = _static_dx_step4(dx1, dx3, dx2, w0, w1, w2, w3, gb, dx_s_ptr, True)
                                dy_p_ptr = dy_p_ptr + sdy_bytes
                                if cutlass.const_expr(self.need_dw):
                                    x_p_ptr = x_p_ptr + sx_bytes
                                if cutlass.const_expr(self.need_dx):
                                    dx_s_ptr = dx_s_ptr + sdx_bytes
                            if cutlass.const_expr(self.need_dx):
                                dx3, dx2, dx1 = dx2, dx1, dx3
                            slot = (slot + Int32(4)) & Int32(7)
                            p_slot = (p_slot + Int32(4)) & Int32(7)
                            sp = sp + Int64(4)
                            s = s + Int64(4)

                        # Tail loop (remaining <= 6 tokens including 3 dx lookahead)
                        while s < loop_end:
                            p_off = Uint32(p_slot * Int32(stage_bytes)) + t_off_u32
                            if sp < dy_lim:
                                cp_async_cg_256(dy_smem + p_off, dy_p_ptr)
                            if cutlass.const_expr(self.need_dw):
                                if sp < seg_end:
                                    cp_async_cg_256(x_smem + p_off, x_p_ptr)
                            cp_async_commit()
                            cp_async_wait_group(stages - 1)

                            c0_off = Uint32(slot * Int32(stage_bytes)) + t_off_u32
                            gv = (zf, zf, zf, zf, zf, zf, zf, zf)
                            gb = (z0, z0, z0, z0)
                            if s < eos:
                                gu0, gu1, gu2, gu3 = ld_shared_v4_u32(dy_smem + c0_off)
                                ga = _unpack8(gu0, gu1, gu2, gu3)
                                gv = (ga[0] * scale, ga[1] * scale, ga[2] * scale, ga[3] * scale,
                                      ga[4] * scale, ga[5] * scale, ga[6] * scale, ga[7] * scale)
                                if cutlass.const_expr(self.need_dx):
                                    gb = _pack8(*gv)

                            if cutlass.const_expr(self.need_dw):
                                if s < seg_end:
                                    xu0, xu1, xu2, xu3 = ld_shared_v4_u32(x_smem + c0_off)
                                    xv = _unpack8(xu0, xu1, xu2, xu3)
                                    dw0 = _dw_acc8(dw0, gv, m3); dw1 = _dw_acc8(dw1, gv, m2)
                                    dw2 = _dw_acc8(dw2, gv, m1); dw3 = _dw_acc8(dw3, gv, xv)
                                    m3 = m2; m2 = m1; m1 = xv

                            if cutlass.const_expr(self.need_dx):
                                if s >= seg_start + Int64(3):
                                    st_global_cs_v4_u32(
                                        dx_s_ptr,
                                        _sconv_bf16x2_fma_rn(w0[0], gb[0], dx3[0]),
                                        _sconv_bf16x2_fma_rn(w0[1], gb[1], dx3[1]),
                                        _sconv_bf16x2_fma_rn(w0[2], gb[2], dx3[2]),
                                        _sconv_bf16x2_fma_rn(w0[3], gb[3], dx3[3]),
                                    )
                                dx3, dx2, dx1 = _static_dx_step4(dx3, dx2, dx1, w0, w1, w2, w3, gb, dx_s_ptr, False)

                            slot = (slot + Int32(1)) & Int32(7)
                            p_slot = (p_slot + Int32(1)) & Int32(7)
                            dy_p_ptr = dy_p_ptr + sdy_bytes
                            if cutlass.const_expr(self.need_dw):
                                x_p_ptr = x_p_ptr + sx_bytes
                            if cutlass.const_expr(self.need_dx):
                                dx_s_ptr = dx_s_ptr + sdx_bytes
                            sp = sp + Int64(1)
                            s = s + Int64(1)
                        cp_async_wait_group(0)

                    seg_start = seg_end
                    if seg_start < t1:
                        if cutlass.const_expr(self.has_cu):
                            if seq_idx + Int32(1) < num_seqs:
                                seq_idx = seq_idx + Int32(1)
                                bos = Int64(ld_global_s32(cu_base + Int64(seq_idx) * Int64(4)))
                                eos = Int64(ld_global_s32(cu_base + Int64(seq_idx + Int32(1)) * Int64(4)))
                            else:
                                seg_start = t1
                        else:
                            seg_start = t1

            if cutlass.const_expr(self.need_dw):
                if in_c:
                    p_base = dw_part_base + (i_t * Int64(4) * c_len + col64) * Int64(4)
                    c_bytes = c_len * Int64(4)
                    st_global_v4_f32(p_base + Int64(0) * c_bytes, dw0[0], dw0[1], dw0[2], dw0[3])
                    st_global_v4_f32(p_base + Int64(0) * c_bytes + Int64(16), dw0[4], dw0[5], dw0[6], dw0[7])
                    st_global_v4_f32(p_base + Int64(1) * c_bytes, dw1[0], dw1[1], dw1[2], dw1[3])
                    st_global_v4_f32(p_base + Int64(1) * c_bytes + Int64(16), dw1[4], dw1[5], dw1[6], dw1[7])
                    st_global_v4_f32(p_base + Int64(2) * c_bytes, dw2[0], dw2[1], dw2[2], dw2[3])
                    st_global_v4_f32(p_base + Int64(2) * c_bytes + Int64(16), dw2[4], dw2[5], dw2[6], dw2[7])
                    st_global_v4_f32(p_base + Int64(3) * c_bytes, dw3[0], dw3[1], dw3[2], dw3[3])
                    st_global_v4_f32(p_base + Int64(3) * c_bytes + Int64(16), dw3[4], dw3[5], dw3[6], dw3[7])
                cute.arch.griddepcontrol_launch_dependents()

    class _Sm100DynamicSconvFwd:
        def __init__(self, has_cu: bool, w_is_fp32: bool):
            self.has_cu = bool(has_cu)
            self.w_is_fp32 = bool(w_is_fp32)

        @cute.jit
        def __call__(
            self,
            mAnchor,
            x_base,
            ws_base,
            dyn_base,
            cu_base,
            out_base,
            t_len,
            c_len,
            num_heads,
            chunk_t,
            num_seqs,
            sx_bytes,
            so_bytes,
            sdyn_bytes,
            scale,
            grid_t,
            grid_h,
            stream,
        ):
            _ = mAnchor
            self.kernel(
                x_base,
                ws_base,
                dyn_base,
                cu_base,
                out_base,
                t_len,
                c_len,
                num_heads,
                chunk_t,
                num_seqs,
                sx_bytes,
                so_bytes,
                sdyn_bytes,
                scale,
            ).launch(
                grid=(grid_h, grid_t, 1),
                block=(32, 1, 1),
                stream=stream,
            )

        @cute.kernel
        def kernel(
            self,
            x_base,
            ws_base,
            dyn_base,
            cu_base,
            out_base,
            t_len,
            c_len,
            num_heads,
            chunk_t,
            num_seqs,
            sx_bytes,
            so_bytes,
            sdyn_bytes,
            scale,
        ):
            stages = 8
            stage_bytes = _SCONV_CUTE_DYN_FWD_BLOCK_H * INKLING2_SCONV_HEAD_DIM * 2  # 512 B/stage (2 heads = 1 warp)
            smem_ptr = cute.arch.alloc_smem(cutlass.Uint8, stages * stage_bytes + 256, alignment=128)
            x_smem = Uint32(smem_ptr.toint())
            dyn_smem = x_smem + Uint32(stages * stage_bytes)

            i_h = Int64(cute.arch.block_idx()[0])
            i_t = Int64(cute.arch.block_idx()[1])
            tid = Int32(cute.arch.thread_idx()[0])
            sub_h = tid >> Int32(4)
            t_off_u32 = Uint32(tid * Int32(16))

            head0 = i_h * Int64(2)
            dyn_pair_base = dyn_base + i_h * Int64(16)
            dyn_sub_off = Uint32(sub_h * Int32(8))
            t0 = i_t * Int64(chunk_t)
            if head0 < Int64(num_heads) and t0 < t_len:
                t1 = t0 + Int64(chunk_t)
                if t1 > t_len:
                    t1 = t_len

                col64 = i_h * Int64(_SCONV_CUTE_DYN_FWD_BLOCK_H * INKLING2_SCONV_HEAD_DIM) + Int64(tid * Int32(8))
                ws_all = _load_dyn_ws_8ch_f32(ws_base, c_len, col64, self.w_is_fp32)
                ws0 = ws_all[0:8]; ws1 = ws_all[8:16]; ws2 = ws_all[16:24]; ws3 = ws_all[24:32]

                col_bytes = col64 * Int64(2)
                x_col_base = x_base + col_bytes
                o_col_base = out_base + col_bytes

                seq_idx = Int32(0)
                bos = Int64(0)
                eos = t_len
                if cutlass.const_expr(self.has_cu):
                    seq_idx, bos, eos = _bsearch_seq_bounds(cu_base, num_seqs, t0)

                zf = Float32(0.0)
                seg_start = t0
                while seg_start < t1:
                    seg_end = eos if eos < t1 else t1
                    if seg_end > seg_start:
                        for k in cutlass.range_constexpr(stages - 1):
                            tp_k = seg_start + Int64(k)
                            if tp_k < seg_end:
                                cp_async_cg_256(
                                    x_smem + Uint32(k * stage_bytes) + t_off_u32,
                                    x_col_base + tp_k * sx_bytes,
                                )
                                if tid == Int32(0):
                                    cp_async_cg_256(
                                        dyn_smem + Uint32(k * 16),
                                        dyn_pair_base + tp_k * sdyn_bytes,
                                    )
                            cp_async_commit()

                        m3 = (zf, zf, zf, zf, zf, zf, zf, zf)
                        m2 = (zf, zf, zf, zf, zf, zf, zf, zf)
                        m1 = (zf, zf, zf, zf, zf, zf, zf, zf)
                        if seg_start - Int64(3) >= bos:
                            h0, h1, h2, h3 = ld_global_v4_u32(x_col_base + (seg_start - Int64(3)) * sx_bytes)
                            m3 = _unpack8(h0, h1, h2, h3)
                        if seg_start - Int64(2) >= bos:
                            h0, h1, h2, h3 = ld_global_v4_u32(x_col_base + (seg_start - Int64(2)) * sx_bytes)
                            m2 = _unpack8(h0, h1, h2, h3)
                        if seg_start - Int64(1) >= bos:
                            h0, h1, h2, h3 = ld_global_v4_u32(x_col_base + (seg_start - Int64(1)) * sx_bytes)
                            m1 = _unpack8(h0, h1, h2, h3)

                        t = seg_start
                        tp = seg_start + Int64(stages - 1)
                        x_p_ptr = x_col_base + tp * sx_bytes
                        d_p_ptr = dyn_pair_base + tp * sdyn_bytes
                        o_t_ptr = o_col_base + t * so_bytes
                        slot = Int32(0)
                        p_slot = Int32(stages - 1)
                        d_slot = Int32(0)
                        dp_slot = Int32(stages - 1)

                        while t + Int64(3) < seg_end:
                            m0 = (zf, zf, zf, zf, zf, zf, zf, zf)
                            for u in cutlass.range_constexpr(4):
                                tp_u = tp + Int64(u)
                                if tp_u < seg_end:
                                    p_u = (p_slot + Int32(u)) & Int32(7)
                                    cp_async_cg_256(
                                        x_smem + Uint32(p_u * Int32(stage_bytes)) + t_off_u32,
                                        x_p_ptr,
                                    )
                                    if tid == Int32(0):
                                        dp_u = (dp_slot + Int32(u)) & Int32(15)
                                        cp_async_cg_256(
                                            dyn_smem + Uint32(dp_u * Int32(16)),
                                            d_p_ptr,
                                        )
                                cp_async_commit()
                                cp_async_wait_group(stages - 1)
                                _syncwarp()

                                d_u = (d_slot + Int32(u)) & Int32(15)
                                d_addr = dyn_smem + Uint32(d_u * Int32(16)) + dyn_sub_off
                                d0, d1 = _unpack_bf16x2(ld_shared_u32(d_addr))
                                d2, d3 = _unpack_bf16x2(ld_shared_u32(d_addr + Uint32(4)))

                                c_u = (slot + Int32(u)) & Int32(7)
                                xu0, xu1, xu2, xu3 = ld_shared_v4_u32(x_smem + Uint32(c_u * Int32(stage_bytes)) + t_off_u32)
                                xv = _unpack8(xu0, xu1, xu2, xu3)
                                if cutlass.const_expr(u == 0):
                                    m0 = xv
                                    y0, y1, y2, y3 = _dyn_fwd_compute_8(m0, m1, m2, m3, ws0, ws1, ws2, ws3, d0, d1, d2, d3, scale)
                                elif cutlass.const_expr(u == 1):
                                    m3 = xv
                                    y0, y1, y2, y3 = _dyn_fwd_compute_8(m3, m0, m1, m2, ws0, ws1, ws2, ws3, d0, d1, d2, d3, scale)
                                elif cutlass.const_expr(u == 2):
                                    m2 = xv
                                    y0, y1, y2, y3 = _dyn_fwd_compute_8(m2, m3, m0, m1, ws0, ws1, ws2, ws3, d0, d1, d2, d3, scale)
                                else:
                                    m1 = xv
                                    y0, y1, y2, y3 = _dyn_fwd_compute_8(m1, m2, m3, m0, ws0, ws1, ws2, ws3, d0, d1, d2, d3, scale)
                                st_global_cs_v4_u32(o_t_ptr, y0, y1, y2, y3)
                                x_p_ptr = x_p_ptr + sx_bytes
                                d_p_ptr = d_p_ptr + sdyn_bytes
                                o_t_ptr = o_t_ptr + so_bytes

                            slot = (slot + Int32(4)) & Int32(7)
                            p_slot = (p_slot + Int32(4)) & Int32(7)
                            d_slot = (d_slot + Int32(4)) & Int32(15)
                            dp_slot = (dp_slot + Int32(4)) & Int32(15)
                            tp = tp + Int64(4)
                            t = t + Int64(4)

                        while t < seg_end:
                            if tp < seg_end:
                                cp_async_cg_256(
                                    x_smem + Uint32(p_slot * Int32(stage_bytes)) + t_off_u32,
                                    x_p_ptr,
                                )
                                if tid == Int32(0):
                                    cp_async_cg_256(
                                        dyn_smem + Uint32(dp_slot * Int32(16)),
                                        d_p_ptr,
                                    )
                            cp_async_commit()
                            cp_async_wait_group(stages - 1)
                            _syncwarp()

                            d_addr = dyn_smem + Uint32(d_slot * Int32(16)) + dyn_sub_off
                            d0, d1 = _unpack_bf16x2(ld_shared_u32(d_addr))
                            d2, d3 = _unpack_bf16x2(ld_shared_u32(d_addr + Uint32(4)))

                            xu0, xu1, xu2, xu3 = ld_shared_v4_u32(x_smem + Uint32(slot * Int32(stage_bytes)) + t_off_u32)
                            xv = _unpack8(xu0, xu1, xu2, xu3)
                            y0, y1, y2, y3 = _dyn_fwd_compute_8(xv, m1, m2, m3, ws0, ws1, ws2, ws3, d0, d1, d2, d3, scale)
                            st_global_cs_v4_u32(o_t_ptr, y0, y1, y2, y3)

                            m3 = m2; m2 = m1; m1 = xv
                            slot = (slot + Int32(1)) & Int32(7)
                            p_slot = (p_slot + Int32(1)) & Int32(7)
                            d_slot = (d_slot + Int32(1)) & Int32(15)
                            dp_slot = (dp_slot + Int32(1)) & Int32(15)
                            x_p_ptr = x_p_ptr + sx_bytes
                            d_p_ptr = d_p_ptr + sdyn_bytes
                            o_t_ptr = o_t_ptr + so_bytes
                            tp = tp + Int64(1)
                            t = t + Int64(1)
                        cp_async_wait_group(0)
                        _syncwarp()

                    seg_start = seg_end
                    if seg_start < t1:
                        if cutlass.const_expr(self.has_cu):
                            if seq_idx + Int32(1) < num_seqs:
                                seq_idx = seq_idx + Int32(1)
                                bos = Int64(ld_global_s32(cu_base + Int64(seq_idx) * Int64(4)))
                                eos = Int64(ld_global_s32(cu_base + Int64(seq_idx + Int32(1)) * Int64(4)))
                            else:
                                seg_start = t1
                        else:
                            seg_start = t1

    class _Sm100DynamicSconvBwd(_Sm100SconvBwdStage2Base):
        def __init__(
            self,
            has_cu: bool,
            w_is_fp32: bool,
            need_dx: bool,
            need_dw: bool,
            need_ddyn: bool,
            dw_is_fp32: bool,
        ):
            self.has_cu = bool(has_cu)
            self.w_is_fp32 = bool(w_is_fp32)
            self.need_dx = bool(need_dx)
            self.need_dw = bool(need_dw)
            self.need_ddyn = bool(need_ddyn)
            self.dw_is_fp32 = bool(dw_is_fp32)
            self.transposed_dw = True

        @cute.jit
        def __call__(
            self,
            mAnchor,
            x_base,
            dy_base,
            ws_base,
            dyn_base,
            cu_base,
            dx_base,
            dw_part_base,
            dw_base,
            ddyn_base,
            t_len,
            c_len,
            num_heads,
            chunk_t,
            num_seqs,
            sx_bytes,
            sdy_bytes,
            sdx_bytes,
            sdyn_bytes,
            sddyn_bytes,
            scale,
            grid_h,
            nt_eff,
            s2_grid_c,
            stream,
        ):
            _ = mAnchor
            self.stage1_kernel(
                x_base,
                dy_base,
                ws_base,
                dyn_base,
                cu_base,
                dx_base,
                dw_part_base,
                ddyn_base,
                t_len,
                c_len,
                num_heads,
                chunk_t,
                num_seqs,
                sx_bytes,
                sdy_bytes,
                sdx_bytes,
                sdyn_bytes,
                sddyn_bytes,
                scale,
            ).launch(
                grid=(grid_h, nt_eff, 1),
                block=(32, 1, 1),
                stream=stream,
            )
            if cutlass.const_expr(self.need_dw):
                self.stage2_kernel(
                    dw_part_base,
                    dw_base,
                    c_len,
                    nt_eff,
                ).launch(
                    grid=(s2_grid_c, 4, 1),
                    block=(_SCONV_STAGE2_WARPS * 32, 1, 1),
                    stream=stream,
                    use_pdl=True,
                )

        @cute.kernel
        def stage1_kernel(
            self,
            x_base,
            dy_base,
            ws_base,
            dyn_base,
            cu_base,
            dx_base,
            dw_part_base,
            ddyn_base,
            t_len,
            c_len,
            num_heads,
            chunk_t,
            num_seqs,
            sx_bytes,
            sdy_bytes,
            sdx_bytes,
            sdyn_bytes,
            sddyn_bytes,
            scale,
        ):
            # 1 warp (32 thr) = 2 heads x 8 ch/thread (512 B/row = 100% 128-bit v4, 2.5x fewer SHFLs).
            # 4x-unrolled register rotation (x unpacked ONCE/tok) + ws in regs -> exact 8 blks/SM 1-wave!
            need_x_hist = self.need_dw or self.need_ddyn
            stages = 8
            stage_bytes = _SCONV_CUTE_DYN_BWD_BLOCK_H * INKLING2_SCONV_HEAD_DIM * 2  # 512 B/stage
            n_streams = 1 + (1 if need_x_hist else 0)
            dyn_bytes = (stages * 16) if self.need_dx else 0  # 128 B
            smem_ptr = cute.arch.alloc_smem(
                cutlass.Uint8, stages * n_streams * stage_bytes + dyn_bytes, alignment=128
            )
            dy_smem = Uint32(smem_ptr.toint())
            x_smem = dy_smem + Uint32(stages * stage_bytes)
            dyn_smem = dy_smem + Uint32(stages * n_streams * stage_bytes)

            i_h = Int64(cute.arch.block_idx()[0])
            i_t = Int64(cute.arch.block_idx()[1])
            tid = Int32(cute.arch.thread_idx()[0])
            cute.arch.griddepcontrol_wait()
            sub_h = tid >> Int32(4)
            lane16 = tid & Int32(15)
            t_off_u32 = Uint32(tid * Int32(16))

            head0 = i_h * Int64(2)
            dyn_pair_base = dyn_base + i_h * Int64(16)
            dyn_sub_off = Uint32(sub_h * Int32(8))
            t0 = i_t * Int64(chunk_t)

            if head0 < Int64(num_heads):
                col64 = i_h * Int64(_SCONV_CUTE_DYN_BWD_BLOCK_H * INKLING2_SCONV_HEAD_DIM) + Int64(tid * Int32(8))
                zf = Float32(0.0)
                z0 = Uint32(0)
                dw0 = (zf, zf, zf, zf, zf, zf, zf, zf)
                dw1 = (zf, zf, zf, zf, zf, zf, zf, zf)
                dw2 = (zf, zf, zf, zf, zf, zf, zf, zf)
                dw3 = (zf, zf, zf, zf, zf, zf, zf, zf)

                if t0 < t_len:
                    t1 = t0 + Int64(chunk_t)
                    if t1 > t_len:
                        t1 = t_len

                    ws0 = (z0, z0, z0, z0)
                    ws1 = (z0, z0, z0, z0)
                    ws2 = (z0, z0, z0, z0)
                    ws3 = (z0, z0, z0, z0)
                    if cutlass.const_expr(self.need_dx):
                        wsp = _load_dyn_ws_8ch_bf16x2(ws_base, c_len, col64, self.w_is_fp32)
                        ws0 = (wsp[0], wsp[1], wsp[2], wsp[3])
                        ws1 = (wsp[4], wsp[5], wsp[6], wsp[7])
                        ws2 = (wsp[8], wsp[9], wsp[10], wsp[11])
                        ws3 = (wsp[12], wsp[13], wsp[14], wsp[15])

                    col_bytes = col64 * Int64(2)
                    x_col_base = x_base + col_bytes
                    dy_col_base = dy_base + col_bytes
                    dx_col_base = dx_base + col_bytes
                    ddyn_h_base = ddyn_base + (head0 + Int64(sub_h)) * Int64(8)

                    seq_idx = Int32(0)
                    bos = Int64(0)
                    eos = t_len
                    if cutlass.const_expr(self.has_cu):
                        seq_idx, bos, eos = _bsearch_seq_bounds(cu_base, num_seqs, t0)

                    seg_start = t0
                    while seg_start < t1:
                        seg_end = eos if eos < t1 else t1
                        if seg_end > seg_start:
                            loop_end = (seg_end + Int64(3)) if cutlass.const_expr(self.need_dx) else seg_end
                            dy_lim = eos if eos < loop_end else loop_end
                            for k in cutlass.range_constexpr(stages - 1):
                                tp_k = seg_start + Int64(k)
                                if tp_k < dy_lim:
                                    cp_async_cg_256(
                                        dy_smem + Uint32(k * stage_bytes) + t_off_u32,
                                        dy_col_base + tp_k * sdy_bytes,
                                    )
                                    if cutlass.const_expr(self.need_dx):
                                        if tid == Int32(0):
                                            cp_async_cg_256(
                                                dyn_smem + Uint32(k * 16),
                                                dyn_pair_base + tp_k * sdyn_bytes,
                                            )
                                if cutlass.const_expr(need_x_hist):
                                    if tp_k < seg_end:
                                        cp_async_cg_256(
                                            x_smem + Uint32(k * stage_bytes) + t_off_u32,
                                            x_col_base + tp_k * sx_bytes,
                                        )
                                cp_async_commit()

                            m3 = (zf, zf, zf, zf, zf, zf, zf, zf)
                            m2 = (zf, zf, zf, zf, zf, zf, zf, zf)
                            m1 = (zf, zf, zf, zf, zf, zf, zf, zf)
                            if cutlass.const_expr(need_x_hist):
                                if seg_start - Int64(3) >= bos:
                                    m3 = _unpack8(*ld_global_v4_u32(x_col_base + (seg_start - Int64(3)) * sx_bytes))
                                if seg_start - Int64(2) >= bos:
                                    m2 = _unpack8(*ld_global_v4_u32(x_col_base + (seg_start - Int64(2)) * sx_bytes))
                                if seg_start - Int64(1) >= bos:
                                    m1 = _unpack8(*ld_global_v4_u32(x_col_base + (seg_start - Int64(1)) * sx_bytes))

                            dx3 = (z0, z0, z0, z0)
                            dx2 = (z0, z0, z0, z0)
                            dx1 = (z0, z0, z0, z0)

                            s = seg_start
                            sp = seg_start + Int64(stages - 1)
                            slot = Int32(0)
                            p_slot = Int32(stages - 1)

                            # Prologue (3 tokens)
                            pro_end = seg_start + Int64(3) if cutlass.const_expr(self.need_dx) else seg_start
                            if pro_end > loop_end:
                                pro_end = loop_end
                            while s < pro_end:
                                p_off = Uint32(p_slot * Int32(stage_bytes)) + t_off_u32
                                if sp < dy_lim:
                                    cp_async_cg_256(dy_smem + p_off, dy_col_base + sp * sdy_bytes)
                                    if cutlass.const_expr(self.need_dx):
                                        if tid == Int32(0):
                                            cp_async_cg_256(dyn_smem + Uint32(p_slot * Int32(16)), dyn_pair_base + sp * sdyn_bytes)
                                if cutlass.const_expr(need_x_hist):
                                    if sp < seg_end:
                                        cp_async_cg_256(x_smem + p_off, x_col_base + sp * sx_bytes)
                                cp_async_commit()
                                cp_async_wait_group(stages - 1)
                                if cutlass.const_expr(self.need_dx):
                                    _syncwarp()

                                c0_off = Uint32(slot * Int32(stage_bytes)) + t_off_u32
                                gv = (zf, zf, zf, zf, zf, zf, zf, zf)
                                gb = (z0, z0, z0, z0)
                                d0_b2, d1_b2, d2_b2, d3_b2 = z0, z0, z0, z0
                                if s < eos:
                                    ga = _unpack8(*ld_shared_v4_u32(dy_smem + c0_off))
                                    gv = (ga[0] * scale, ga[1] * scale, ga[2] * scale, ga[3] * scale,
                                          ga[4] * scale, ga[5] * scale, ga[6] * scale, ga[7] * scale)
                                    if cutlass.const_expr(self.need_dx):
                                        gb = _pack8(*gv)
                                        d_addr = dyn_smem + Uint32(slot * Int32(16)) + dyn_sub_off
                                        d01 = ld_shared_u32(d_addr)
                                        d23 = ld_shared_u32(d_addr + Uint32(4))
                                        d0_b2 = _sconv_bf16x2_bcast_lo(d01)
                                        d1_b2 = _sconv_bf16x2_bcast_hi(d01)
                                        d2_b2 = _sconv_bf16x2_bcast_lo(d23)
                                        d3_b2 = _sconv_bf16x2_bcast_hi(d23)
                                if cutlass.const_expr(need_x_hist):
                                    if s < seg_end:
                                        xv = _unpack8(*ld_shared_v4_u32(x_smem + c0_off))
                                        dw0, r0 = _dyn_tap_acc8(dw0, gv, xv, self.need_dw, self.need_ddyn)
                                        dw1, r1 = _dyn_tap_acc8(dw1, gv, m1, self.need_dw, self.need_ddyn)
                                        dw2, r2 = _dyn_tap_acc8(dw2, gv, m2, self.need_dw, self.need_ddyn)
                                        dw3, r3 = _dyn_tap_acc8(dw3, gv, m3, self.need_dw, self.need_ddyn)
                                        if cutlass.const_expr(self.need_ddyn):
                                            if lane16 == Int32(0):
                                                st_global_cs_v2_u32(ddyn_h_base + s * sddyn_bytes, _pack_bf16x2(r0, r1), _pack_bf16x2(r2, r3))
                                        m3 = m2; m2 = m1; m1 = xv
                                if cutlass.const_expr(self.need_dx):
                                    dx3, dx2, dx1 = _dyn_dx_step4(dx3, dx2, dx1, ws0, ws1, ws2, ws3, d0_b2, d1_b2, d2_b2, d3_b2, gb, dx_col_base, False)
                                slot = (slot + Int32(1)) & Int32(7)
                                p_slot = (p_slot + Int32(1)) & Int32(7)
                                sp = sp + Int64(1)
                                s = s + Int64(1)

                            # Hot 4x-unrolled interior (x unpacked ONCE/tok, ws in regs -> exact 8 blks/SM 1-wave!)
                            while s + Int64(3) < seg_end:
                                m0 = (zf, zf, zf, zf, zf, zf, zf, zf)
                                for u in cutlass.range_constexpr(4):
                                    sp_u = sp + Int64(u)
                                    s_u = s + Int64(u)
                                    p_u = (p_slot + Int32(u)) & Int32(7)
                                    p_off = Uint32(p_u * Int32(stage_bytes)) + t_off_u32
                                    if sp_u < dy_lim:
                                        cp_async_cg_256(dy_smem + p_off, dy_col_base + sp_u * sdy_bytes)
                                        if cutlass.const_expr(self.need_dx):
                                            if tid == Int32(0):
                                                cp_async_cg_256(dyn_smem + Uint32(p_u * Int32(16)), dyn_pair_base + sp_u * sdyn_bytes)
                                    if cutlass.const_expr(need_x_hist):
                                        if sp_u < seg_end:
                                            cp_async_cg_256(x_smem + p_off, x_col_base + sp_u * sx_bytes)
                                    cp_async_commit()
                                    cp_async_wait_group(stages - 1)
                                    if cutlass.const_expr(self.need_dx):
                                        _syncwarp()

                                    c_u = (slot + Int32(u)) & Int32(7)
                                    c0_off = Uint32(c_u * Int32(stage_bytes)) + t_off_u32
                                    ga = _unpack8(*ld_shared_v4_u32(dy_smem + c0_off))
                                    gv = (ga[0] * scale, ga[1] * scale, ga[2] * scale, ga[3] * scale,
                                          ga[4] * scale, ga[5] * scale, ga[6] * scale, ga[7] * scale)
                                    if cutlass.const_expr(need_x_hist):
                                        xv = _unpack8(*ld_shared_v4_u32(x_smem + c0_off))
                                        if cutlass.const_expr(u == 0):
                                            m0 = xv
                                            dw0, r0 = _dyn_tap_acc8(dw0, gv, m0, self.need_dw, self.need_ddyn)
                                            dw1, r1 = _dyn_tap_acc8(dw1, gv, m1, self.need_dw, self.need_ddyn)
                                            dw2, r2 = _dyn_tap_acc8(dw2, gv, m2, self.need_dw, self.need_ddyn)
                                            dw3, r3 = _dyn_tap_acc8(dw3, gv, m3, self.need_dw, self.need_ddyn)
                                        elif cutlass.const_expr(u == 1):
                                            m3 = xv
                                            dw0, r0 = _dyn_tap_acc8(dw0, gv, m3, self.need_dw, self.need_ddyn)
                                            dw1, r1 = _dyn_tap_acc8(dw1, gv, m0, self.need_dw, self.need_ddyn)
                                            dw2, r2 = _dyn_tap_acc8(dw2, gv, m1, self.need_dw, self.need_ddyn)
                                            dw3, r3 = _dyn_tap_acc8(dw3, gv, m2, self.need_dw, self.need_ddyn)
                                        elif cutlass.const_expr(u == 2):
                                            m2 = xv
                                            dw0, r0 = _dyn_tap_acc8(dw0, gv, m2, self.need_dw, self.need_ddyn)
                                            dw1, r1 = _dyn_tap_acc8(dw1, gv, m3, self.need_dw, self.need_ddyn)
                                            dw2, r2 = _dyn_tap_acc8(dw2, gv, m0, self.need_dw, self.need_ddyn)
                                            dw3, r3 = _dyn_tap_acc8(dw3, gv, m1, self.need_dw, self.need_ddyn)
                                        else:
                                            m1 = xv
                                            dw0, r0 = _dyn_tap_acc8(dw0, gv, m1, self.need_dw, self.need_ddyn)
                                            dw1, r1 = _dyn_tap_acc8(dw1, gv, m2, self.need_dw, self.need_ddyn)
                                            dw2, r2 = _dyn_tap_acc8(dw2, gv, m3, self.need_dw, self.need_ddyn)
                                            dw3, r3 = _dyn_tap_acc8(dw3, gv, m0, self.need_dw, self.need_ddyn)
                                        if cutlass.const_expr(self.need_ddyn):
                                            if lane16 == Int32(0):
                                                st_global_cs_v2_u32(ddyn_h_base + s_u * sddyn_bytes, _pack_bf16x2(r0, r1), _pack_bf16x2(r2, r3))
                                    if cutlass.const_expr(self.need_dx):
                                        gb = _pack8(*gv)
                                        d_addr = dyn_smem + Uint32(c_u * Int32(16)) + dyn_sub_off
                                        d01 = ld_shared_u32(d_addr)
                                        d23 = ld_shared_u32(d_addr + Uint32(4))
                                        d0_b2 = _sconv_bf16x2_bcast_lo(d01)
                                        d1_b2 = _sconv_bf16x2_bcast_hi(d01)
                                        d2_b2 = _sconv_bf16x2_bcast_lo(d23)
                                        d3_b2 = _sconv_bf16x2_bcast_hi(d23)
                                        dx_p = dx_col_base + (s_u - Int64(3)) * sdx_bytes
                                        if cutlass.const_expr(u == 0 or u == 3):
                                            dx2, dx1, dx3 = _dyn_dx_step4(dx3, dx2, dx1, ws0, ws1, ws2, ws3, d0_b2, d1_b2, d2_b2, d3_b2, gb, dx_p, True)
                                        elif cutlass.const_expr(u == 1):
                                            dx1, dx3, dx2 = _dyn_dx_step4(dx2, dx1, dx3, ws0, ws1, ws2, ws3, d0_b2, d1_b2, d2_b2, d3_b2, gb, dx_p, True)
                                        else:
                                            dx3, dx2, dx1 = _dyn_dx_step4(dx1, dx3, dx2, ws0, ws1, ws2, ws3, d0_b2, d1_b2, d2_b2, d3_b2, gb, dx_p, True)
                                if cutlass.const_expr(self.need_dx):
                                    dx3, dx2, dx1 = dx2, dx1, dx3
                                slot = (slot + Int32(4)) & Int32(7)
                                p_slot = (p_slot + Int32(4)) & Int32(7)
                                sp = sp + Int64(4)
                                s = s + Int64(4)

                            # Tail loop (remaining <= 6 tokens)
                            while s < loop_end:
                                p_off = Uint32(p_slot * Int32(stage_bytes)) + t_off_u32
                                if sp < dy_lim:
                                    cp_async_cg_256(dy_smem + p_off, dy_col_base + sp * sdy_bytes)
                                    if cutlass.const_expr(self.need_dx):
                                        if tid == Int32(0):
                                            cp_async_cg_256(dyn_smem + Uint32(p_slot * Int32(16)), dyn_pair_base + sp * sdyn_bytes)
                                if cutlass.const_expr(need_x_hist):
                                    if sp < seg_end:
                                        cp_async_cg_256(x_smem + p_off, x_col_base + sp * sx_bytes)
                                cp_async_commit()
                                cp_async_wait_group(stages - 1)
                                if cutlass.const_expr(self.need_dx):
                                    _syncwarp()

                                c0_off = Uint32(slot * Int32(stage_bytes)) + t_off_u32
                                gv = (zf, zf, zf, zf, zf, zf, zf, zf)
                                gb = (z0, z0, z0, z0)
                                d0_b2, d1_b2, d2_b2, d3_b2 = z0, z0, z0, z0
                                if s < eos:
                                    ga = _unpack8(*ld_shared_v4_u32(dy_smem + c0_off))
                                    gv = (ga[0] * scale, ga[1] * scale, ga[2] * scale, ga[3] * scale,
                                          ga[4] * scale, ga[5] * scale, ga[6] * scale, ga[7] * scale)
                                    if cutlass.const_expr(self.need_dx):
                                        gb = _pack8(*gv)
                                        d_addr = dyn_smem + Uint32(slot * Int32(16)) + dyn_sub_off
                                        d01 = ld_shared_u32(d_addr)
                                        d23 = ld_shared_u32(d_addr + Uint32(4))
                                        d0_b2 = _sconv_bf16x2_bcast_lo(d01)
                                        d1_b2 = _sconv_bf16x2_bcast_hi(d01)
                                        d2_b2 = _sconv_bf16x2_bcast_lo(d23)
                                        d3_b2 = _sconv_bf16x2_bcast_hi(d23)
                                if cutlass.const_expr(need_x_hist):
                                    if s < seg_end:
                                        xv = _unpack8(*ld_shared_v4_u32(x_smem + c0_off))
                                        dw0, r0 = _dyn_tap_acc8(dw0, gv, xv, self.need_dw, self.need_ddyn)
                                        dw1, r1 = _dyn_tap_acc8(dw1, gv, m1, self.need_dw, self.need_ddyn)
                                        dw2, r2 = _dyn_tap_acc8(dw2, gv, m2, self.need_dw, self.need_ddyn)
                                        dw3, r3 = _dyn_tap_acc8(dw3, gv, m3, self.need_dw, self.need_ddyn)
                                        if cutlass.const_expr(self.need_ddyn):
                                            if lane16 == Int32(0):
                                                st_global_cs_v2_u32(ddyn_h_base + s * sddyn_bytes, _pack_bf16x2(r0, r1), _pack_bf16x2(r2, r3))
                                        m3 = m2; m2 = m1; m1 = xv
                                if cutlass.const_expr(self.need_dx):
                                    if s >= seg_start + Int64(3):
                                        st_global_cs_v4_u32(
                                            dx_col_base + (s - Int64(3)) * sdx_bytes,
                                            _sconv_bf16x2_fma_rn(_bf16x2_add_rn(ws3[0], d3_b2), gb[0], dx3[0]),
                                            _sconv_bf16x2_fma_rn(_bf16x2_add_rn(ws3[1], d3_b2), gb[1], dx3[1]),
                                            _sconv_bf16x2_fma_rn(_bf16x2_add_rn(ws3[2], d3_b2), gb[2], dx3[2]),
                                            _sconv_bf16x2_fma_rn(_bf16x2_add_rn(ws3[3], d3_b2), gb[3], dx3[3]),
                                        )
                                    dx3, dx2, dx1 = _dyn_dx_step4(dx3, dx2, dx1, ws0, ws1, ws2, ws3, d0_b2, d1_b2, d2_b2, d3_b2, gb, dx_col_base, False)
                                slot = (slot + Int32(1)) & Int32(7)
                                p_slot = (p_slot + Int32(1)) & Int32(7)
                                sp = sp + Int64(1)
                                s = s + Int64(1)
                            cp_async_wait_group(0)
                            if cutlass.const_expr(self.need_dx):
                                _syncwarp()

                        seg_start = seg_end
                        if seg_start < t1:
                            if cutlass.const_expr(self.has_cu):
                                if seq_idx + Int32(1) < num_seqs:
                                    seq_idx = seq_idx + Int32(1)
                                    bos = Int64(ld_global_s32(cu_base + Int64(seq_idx) * Int64(4)))
                                    eos = Int64(ld_global_s32(cu_base + Int64(seq_idx + Int32(1)) * Int64(4)))
                                else:
                                    seg_start = t1
                            else:
                                seg_start = t1

                if cutlass.const_expr(self.need_dw):
                    p_base = dw_part_base + (i_t * Int64(4) * c_len + col64) * Int64(4)
                    c_bytes = c_len * Int64(4)
                    st_global_v4_f32(p_base + Int64(0) * c_bytes, dw0[0], dw0[1], dw0[2], dw0[3])
                    st_global_v4_f32(p_base + Int64(0) * c_bytes + Int64(16), dw0[4], dw0[5], dw0[6], dw0[7])
                    st_global_v4_f32(p_base + Int64(1) * c_bytes, dw1[0], dw1[1], dw1[2], dw1[3])
                    st_global_v4_f32(p_base + Int64(1) * c_bytes + Int64(16), dw1[4], dw1[5], dw1[6], dw1[7])
                    st_global_v4_f32(p_base + Int64(2) * c_bytes, dw2[0], dw2[1], dw2[2], dw2[3])
                    st_global_v4_f32(p_base + Int64(2) * c_bytes + Int64(16), dw2[4], dw2[5], dw2[6], dw2[7])
                    st_global_v4_f32(p_base + Int64(3) * c_bytes, dw3[0], dw3[1], dw3[2], dw3[3])
                    st_global_v4_f32(p_base + Int64(3) * c_bytes + Int64(16), dw3[4], dw3[5], dw3[6], dw3[7])
            if cutlass.const_expr(self.need_dw):
                cute.arch.griddepcontrol_launch_dependents()

    return (
        _Sm100StaticSconvFwd,
        _Sm100StaticSconvBwd,
        _Sm100DynamicSconvFwd,
        _Sm100DynamicSconvBwd,
    )


def _get_sconv_cute_runner(kind: str, key_flags: tuple[Any, ...]) -> Any:
    full_key = (kind, *key_flags)
    cache = _sconv_cute_cache()
    runner = cache.get(full_key)
    if runner is not None:
        return runner
    with _SCONV_CUTE_LOCK:
        runner = cache.get(full_key)
        if runner is not None:
            return runner

        def _build() -> Any:
            import cutlass
            import cutlass.cute as cute

            holder = _sconv_cute_cls_holder()
            if holder[0] is None:
                holder[0] = _build_sconv_cute_classes()
            cls_sfwd, cls_sbwd, cls_dfwd, cls_dbwd = holder[0]
            mAnchor = cute.runtime.make_fake_tensor(
                cutlass.BFloat16, (1,), stride=(1,), assumed_align=16
            )
            i64 = cutlass.Int64(0)
            i32 = cutlass.Int32(1)
            f32 = cutlass.Float32(1.0)
            st = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)

            if kind == "static_fwd":
                has_cu, has_addend, has_res, w_is_fp32 = key_flags
                return cute.compile(
                    cls_sfwd(has_cu, has_addend, has_res, w_is_fp32),
                    mAnchor,
                    i64, i64, i64, i64, i64, i64,
                    i64, i64, i32, i32,
                    i64, i64, i64, i64,
                    f32, i32, i32, st,
                    options="--enable-tvm-ffi",
                )
            if kind == "static_bwd":
                has_cu, w_is_fp32, need_dx, need_dw, dw_is_fp32 = key_flags
                return cute.compile(
                    cls_sbwd(has_cu, w_is_fp32, need_dx, need_dw, dw_is_fp32),
                    mAnchor,
                    i64, i64, i64, i64, i64, i64, i64,
                    i64, i64, i32, i32,
                    i64, i64, i64,
                    f32, i32, i32, i32, st,
                    options="--enable-tvm-ffi",
                )
            if kind == "dynamic_fwd":
                has_cu, w_is_fp32 = key_flags
                return cute.compile(
                    cls_dfwd(has_cu, w_is_fp32),
                    mAnchor,
                    i64, i64, i64, i64, i64,
                    i64, i64, i32, i32, i32,
                    i64, i64, i64,
                    f32, i32, i32, st,
                    options="--enable-tvm-ffi",
                )
            assert kind == "dynamic_bwd"
            has_cu, w_is_fp32, need_dx, need_dw, need_ddyn, dw_is_fp32 = key_flags
            return cute.compile(
                cls_dbwd(has_cu, w_is_fp32, need_dx, need_dw, need_ddyn, dw_is_fp32),
                mAnchor,
                i64, i64, i64, i64, i64, i64, i64, i64, i64,
                i64, i64, i32, i32, i32,
                i64, i64, i64, i64, i64,
                f32, i32, i32, i32, st,
                options="--enable-tvm-ffi",
            )

        runner = load_or_compile_cute_aot(
            key_parts=("sm100_inkling2_sconv_v16", *full_key),
            source_files=_sconv_cute_source_files(),
            compile_options="--enable-tvm-ffi",
            cuda_arch="sm_100a",
            enable_tvm_ffi=True,
            build_fn=_build,
        )
        cache[full_key] = runner
        return runner


def _choose_cute_sconv_fwd_chunk_t(
    num_tokens: int, num_c_blocks: int, device: torch.device, *, ctas_per_sm: int = 28
) -> int:
    num_sms = sm_count(device)
    target_t_blocks = max(1, (num_sms * ctas_per_sm) // max(num_c_blocks, 1))
    raw = max(1, (num_tokens + target_t_blocks - 1) // target_t_blocks)
    if num_tokens <= 256:
        return min(num_tokens, max(1, raw))
    return max(64, min(1024, raw))


def _choose_cute_sconv_bwd_num_t(
    num_tokens: int, num_c_blocks: int, channels: int, device: torch.device, *, ctas_per_sm: int = 12
) -> int:
    num_sms = sm_count(device)
    min_chunk = 128 if num_tokens >= 1024 else 64
    max_nt = max(1, (num_tokens + min_chunk - 1) // min_chunk)
    wave_target = max(1, (num_sms * ctas_per_sm) // max(num_c_blocks, 1))
    cap_by_mem = max(1, (12 * 1024 * 1024) // max(16 * channels, 1))
    return max(1, min(max_nt, wave_target, cap_by_mem))


def _launch_static_sconv_varlen_fwd(
    x: torch.Tensor,
    weight_2d: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
    addend: torch.Tensor | None,
    residual: torch.Tensor | None,
) -> torch.Tensor:
    num_tokens, channels = int(x.shape[0]), int(x.shape[1])
    if num_tokens == 0:
        return x.new_empty((0, channels), dtype=torch.bfloat16)
    if not x.is_cuda:
        return inkling2_static_sconv_reference(
            x, weight_2d, cu_seqlens=cu_seqlens, addend=addend, residual=residual
        )

    cu, num_seqs = _validate_cu_seqlens(cu_seqlens)
    x_in = x if x.stride(1) == 1 else x.contiguous()
    w_in = weight_2d if weight_2d.is_contiguous() else weight_2d.contiguous()
    add_in = (
        (addend if addend.stride(1) == 1 else addend.contiguous()) if addend is not None else x_in
    )
    res_in = (
        (residual if residual.stride(1) == 1 else residual.contiguous())
        if residual is not None
        else x_in
    )
    out = torch.empty((num_tokens, channels), device=x.device, dtype=torch.bfloat16)

    if is_sm100(x.device) and _is_sm100_cute_static_sconv_fwd_eligible(
        x_in,
        w_in,
        cu,
        add_in if addend is not None else None,
        res_in if residual is not None else None,
        out,
    ):
        grid_c = (channels + _SCONV_CUTE_FWD_BLOCK_C - 1) // _SCONV_CUTE_FWD_BLOCK_C
        ctas_per_sm = 12
        chunk_t = _choose_cute_sconv_fwd_chunk_t(num_tokens, grid_c, x.device, ctas_per_sm=ctas_per_sm)
        grid_t = (num_tokens + chunk_t - 1) // chunk_t
        runner = _get_sconv_cute_runner(
            "static_fwd",
            (cu is not None, addend is not None, residual is not None, w_in.dtype is torch.float32),
        )
        with torch.cuda.device(x.device):
            runner(
                _sconv_anchor_view(out),
                int(x_in.data_ptr()),
                int(w_in.data_ptr()),
                int(cu.data_ptr()) if cu is not None else 0,
                int(out.data_ptr()),
                int(add_in.data_ptr()) if addend is not None else 0,
                int(res_in.data_ptr()) if residual is not None else 0,
                int(num_tokens),
                int(channels),
                int(chunk_t),
                int(num_seqs),
                int(x_in.stride(0) * 2),
                int(out.stride(0) * 2),
                int(add_in.stride(0) * 2) if addend is not None else 0,
                int(res_in.stride(0) * 2) if residual is not None else 0,
                float(INKLING2_STATIC_SCONV_SCALE),
                int(grid_t),
                int(grid_c),
            )
        return out

    if num_tokens <= 8:
        block_t, block_c = 1, max(16, min(triton.next_power_of_2(channels), 1024))
    elif num_tokens <= 256:
        block_t, block_c = 2, max(16, min(triton.next_power_of_2(channels), 512))
    else:
        block_t, block_c = 8, max(16, min(triton.next_power_of_2(channels), 256))

    stride_align8 = (
        (channels % 8 == 0)
        and (x_in.stride(0) % 8 == 0)
        and (out.stride(0) % 8 == 0)
        and (res_in.stride(0) % 8 == 0)
        and (add_in.stride(0) % 8 == 0)
    )
    grid = (triton.cdiv(num_tokens, block_t), triton.cdiv(channels, block_c))
    with torch.cuda.device(x.device):
        _inkling2_sconv_varlen_fwd_kernel[grid](
            x_in,
            w_in,
            x_in,  # unused dyn placeholder
            cu if cu is not None else x_in,
            out,
            res_in,
            add_in,
            num_tokens,
            channels,
            num_seqs,
            x_in.stride(0),
            out.stride(0),
            res_in.stride(0),
            add_in.stride(0),
            0,
            w_in.stride(0),
            w_in.stride(1),
            INKLING2_STATIC_SCONV_SCALE,
            W=INKLING2_SCONV_KERNEL_SIZE,
            HEAD_DIM=1,
            DYNAMIC=False,
            HAS_CU_SEQLENS=cu is not None,
            HAS_RES=residual is not None,
            HAS_ADDEND=addend is not None,
            BT=block_t,
            BLOCK_C=block_c,
            STRIDE_ALIGN8=stride_align8,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return out


def _launch_static_sconv_varlen_bwd(
    dy: torch.Tensor,
    x: torch.Tensor,
    weight_2d: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
    *,
    need_dx: bool,
    need_dw: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    num_tokens, channels = int(x.shape[0]), int(x.shape[1])
    if num_tokens == 0:
        return (
            x.new_empty((0, channels)) if need_dx else None,
            torch.zeros_like(weight_2d) if need_dw else None,
        )
    if not x.is_cuda:
        return _static_sconv_bwd_cpu(
            dy, x, weight_2d, cu_seqlens, need_dx=need_dx, need_dw=need_dw
        )

    cu, num_seqs = _validate_cu_seqlens(cu_seqlens)
    x_in = x if x.stride(1) == 1 else x.contiguous()
    dy_in = dy if dy.stride(1) == 1 else dy.contiguous()
    w_in = weight_2d if weight_2d.is_contiguous() else weight_2d.contiguous()

    dx_opt = torch.empty((num_tokens, channels), device=x.device, dtype=x.dtype) if need_dx else None
    dw = (
        torch.empty(
            (channels, INKLING2_SCONV_KERNEL_SIZE), device=weight_2d.device, dtype=weight_2d.dtype
        )
        if need_dw
        else None
    )

    if (
        is_sm100(x.device)
        and (need_dx or need_dw)
        and _is_sm100_cute_static_sconv_bwd_eligible(dy_in, x_in, w_in, cu, dx_opt)
    ):
        grid_c = (channels + _SCONV_CUTE_BWD_BLOCK_C - 1) // _SCONV_CUTE_BWD_BLOCK_C
        nt = _choose_cute_sconv_bwd_num_t(num_tokens, grid_c, channels, x.device, ctas_per_sm=12)
        chunk_t = (num_tokens + nt - 1) // nt
        nt_eff = (num_tokens + chunk_t - 1) // chunk_t
        dw_part = (
            torch.empty(
                (nt_eff, INKLING2_SCONV_KERNEL_SIZE, channels),
                device=x.device,
                dtype=torch.float32,
            )
            if need_dw
            else None
        )
        s2_grid_c = (channels + 31) // 32
        anchor = dx_opt if dx_opt is not None else x_in
        runner = _get_sconv_cute_runner(
            "static_bwd",
            (
                cu is not None,
                w_in.dtype is torch.float32,
                need_dx,
                need_dw,
                weight_2d.dtype is torch.float32,
            ),
        )
        with torch.cuda.device(x.device):
            runner(
                _sconv_anchor_view(anchor),
                int(x_in.data_ptr()),
                int(dy_in.data_ptr()),
                int(w_in.data_ptr()),
                int(cu.data_ptr()) if cu is not None else 0,
                int(dx_opt.data_ptr()) if dx_opt is not None else 0,
                int(dw_part.data_ptr()) if dw_part is not None else 0,
                int(dw.data_ptr()) if dw is not None else 0,
                int(num_tokens),
                int(channels),
                int(chunk_t),
                int(num_seqs),
                int(x_in.stride(0) * 2),
                int(dy_in.stride(0) * 2),
                int(dx_opt.stride(0) * 2) if dx_opt is not None else 0,
                float(INKLING2_STATIC_SCONV_SCALE),
                int(grid_c),
                int(nt_eff),
                int(s2_grid_c),
            )
        return dx_opt, dw

    bc = max(16, min(triton.next_power_of_2(channels), 256))
    num_c = triton.cdiv(channels, bc)
    nt = _choose_bwd_num_t(num_tokens, num_c, x.device)
    chunk_t = (num_tokens + nt - 1) // nt
    nt_eff = (num_tokens + chunk_t - 1) // chunk_t

    dx = dx_opt if dx_opt is not None else x_in
    dw_part = (
        torch.empty((nt_eff, INKLING2_SCONV_KERNEL_SIZE, channels), device=x.device, dtype=torch.float32)
        if need_dw
        else x_in
    )

    stride_align8 = (
        (channels % 8 == 0)
        and (x_in.stride(0) % 8 == 0)
        and (dy_in.stride(0) % 8 == 0)
        and (dx.stride(0) % 8 == 0)
    )
    with torch.cuda.device(x.device):
        _inkling2_static_sconv_bwd_stage1_kernel[(num_c, nt_eff)](
            x_in,
            dy_in,
            w_in,
            cu if cu is not None else x_in,
            dx,
            dw_part,
            num_tokens,
            channels,
            chunk_t,
            num_seqs,
            x_in.stride(0),
            dy_in.stride(0),
            dx.stride(0),
            w_in.stride(0),
            w_in.stride(1),
            INKLING2_STATIC_SCONV_SCALE,
            HAS_CU_SEQLENS=cu is not None,
            NEED_DX=need_dx,
            NEED_DW=need_dw,
            BC=bc,
            STRIDE_ALIGN8=stride_align8,
            num_warps=4,
        )
        if need_dw:
            assert dw is not None
            _inkling2_sconv_bwd_stage2_kernel[(num_c,)](
                dw_part,
                dw,
                channels,
                nt_eff,
                TRANSPOSED_OUT=False,
                BC=bc,
                num_warps=4,
            )
    return dx_opt, dw


def _launch_dynamic_sconv_varlen_fwd(
    x: torch.Tensor,
    static_weight: torch.Tensor,
    dyn_2d: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
    *,
    head_dim: int,
) -> torch.Tensor:
    num_tokens, channels = int(x.shape[0]), int(x.shape[1])
    if num_tokens == 0:
        return x.new_empty((0, channels), dtype=torch.bfloat16)
    if not x.is_cuda:
        return inkling2_dynamic_sconv_reference(
            x, static_weight, dyn_2d, cu_seqlens=cu_seqlens, head_dim=head_dim
        )

    cu, num_seqs = _validate_cu_seqlens(cu_seqlens)
    x_in = x if x.stride(1) == 1 else x.contiguous()
    ws_in = static_weight if static_weight.is_contiguous() else static_weight.contiguous()
    dyn_in = dyn_2d if dyn_2d.stride(1) == 1 else dyn_2d.contiguous()
    out = torch.empty((num_tokens, channels), device=x.device, dtype=torch.bfloat16)

    if is_sm100(x.device) and _is_sm100_cute_dynamic_sconv_fwd_eligible(
        x_in, ws_in, dyn_in, cu, out, head_dim
    ):
        num_heads = channels // head_dim
        grid_h = (num_heads + _SCONV_CUTE_DYN_FWD_BLOCK_H - 1) // _SCONV_CUTE_DYN_FWD_BLOCK_H
        chunk_t = _choose_cute_sconv_fwd_chunk_t(num_tokens, grid_h, x.device, ctas_per_sm=16)
        grid_t = (num_tokens + chunk_t - 1) // chunk_t
        runner = _get_sconv_cute_runner(
            "dynamic_fwd",
            (cu is not None, ws_in.dtype is torch.float32),
        )
        with torch.cuda.device(x.device):
            runner(
                _sconv_anchor_view(out),
                int(x_in.data_ptr()),
                int(ws_in.data_ptr()),
                int(dyn_in.data_ptr()),
                int(cu.data_ptr()) if cu is not None else 0,
                int(out.data_ptr()),
                int(num_tokens),
                int(channels),
                int(num_heads),
                int(chunk_t),
                int(num_seqs),
                int(x_in.stride(0) * 2),
                int(out.stride(0) * 2),
                int(dyn_in.stride(0) * 2),
                float(INKLING2_DYNAMIC_SCONV_SCALE),
                int(grid_t),
                int(grid_h),
            )
        return out

    if num_tokens <= 8:
        block_t, block_c = 1, max(16, min(triton.next_power_of_2(channels), 1024))
    elif num_tokens <= 256:
        block_t, block_c = 2, max(16, min(triton.next_power_of_2(channels), 512))
    else:
        block_t, block_c = 8, max(16, min(triton.next_power_of_2(channels), 256))

    stride_align8 = (
        (channels % 8 == 0)
        and (x_in.stride(0) % 8 == 0)
        and (out.stride(0) % 8 == 0)
    )
    grid = (triton.cdiv(num_tokens, block_t), triton.cdiv(channels, block_c))
    with torch.cuda.device(x.device):
        _inkling2_sconv_varlen_fwd_kernel[grid](
            x_in,
            ws_in,
            dyn_in,
            cu if cu is not None else x_in,
            out,
            x_in,  # unused res placeholder
            x_in,  # unused addend placeholder
            num_tokens,
            channels,
            num_seqs,
            x_in.stride(0),
            out.stride(0),
            0,
            0,
            dyn_in.stride(0),
            ws_in.stride(0),
            ws_in.stride(1),
            INKLING2_DYNAMIC_SCONV_SCALE,
            W=INKLING2_SCONV_KERNEL_SIZE,
            HEAD_DIM=head_dim,
            DYNAMIC=True,
            HAS_CU_SEQLENS=cu is not None,
            HAS_RES=False,
            HAS_ADDEND=False,
            BT=block_t,
            BLOCK_C=block_c,
            STRIDE_ALIGN8=stride_align8,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return out


def _launch_dynamic_sconv_varlen_bwd(
    dy: torch.Tensor,
    x: torch.Tensor,
    static_weight: torch.Tensor,
    dyn_2d: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
    *,
    head_dim: int,
    need_dx: bool,
    need_dw: bool,
    need_ddyn: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    num_tokens, channels = int(x.shape[0]), int(x.shape[1])
    num_heads = channels // head_dim
    if num_tokens == 0:
        return (
            x.new_empty((0, channels)) if need_dx else None,
            torch.zeros_like(static_weight) if need_dw else None,
            dyn_2d.new_empty((0, num_heads * INKLING2_SCONV_KERNEL_SIZE)) if need_ddyn else None,
        )
    if not x.is_cuda:
        return _dynamic_sconv_bwd_cpu(
            dy,
            x,
            static_weight,
            dyn_2d,
            cu_seqlens,
            head_dim=head_dim,
            need_dx=need_dx,
            need_dw=need_dw,
            need_ddyn=need_ddyn,
        )

    if head_dim > 256:
        raise ValueError(f"dynamic sconv SM100 backward supports head_dim <= 256, got {head_dim}")

    cu, num_seqs = _validate_cu_seqlens(cu_seqlens)
    x_in = x if x.stride(1) == 1 else x.contiguous()
    dy_in = dy if dy.stride(1) == 1 else dy.contiguous()
    ws_in = static_weight if static_weight.is_contiguous() else static_weight.contiguous()
    dyn_in = dyn_2d if dyn_2d.stride(1) == 1 else dyn_2d.contiguous()

    dx_opt = torch.empty((num_tokens, channels), device=x.device, dtype=x.dtype) if need_dx else None
    ddyn_opt = (
        torch.empty(
            (num_tokens, num_heads * INKLING2_SCONV_KERNEL_SIZE),
            device=dyn_2d.device,
            dtype=dyn_2d.dtype,
        )
        if need_ddyn
        else None
    )
    dw = (
        torch.empty(
            (INKLING2_SCONV_KERNEL_SIZE, channels),
            device=static_weight.device,
            dtype=static_weight.dtype,
        )
        if need_dw
        else None
    )

    if (
        is_sm100(x.device)
        and (need_dx or need_dw or need_ddyn)
        and _is_sm100_cute_dynamic_sconv_bwd_eligible(
            dy_in, x_in, ws_in, dyn_in, cu, dx_opt, ddyn_opt, head_dim
        )
    ):
        grid_h = (num_heads + _SCONV_CUTE_DYN_BWD_BLOCK_H - 1) // _SCONV_CUTE_DYN_BWD_BLOCK_H
        nt = _choose_cute_sconv_bwd_num_t(num_tokens, grid_h, channels, x.device, ctas_per_sm=8)
        chunk_t = (num_tokens + nt - 1) // nt
        nt_eff = (num_tokens + chunk_t - 1) // chunk_t
        dw_part = (
            torch.empty(
                (nt_eff, INKLING2_SCONV_KERNEL_SIZE, channels),
                device=x.device,
                dtype=torch.float32,
            )
            if need_dw
            else None
        )
        s2_grid_c = (channels + 31) // 32
        anchor = dx_opt if dx_opt is not None else x_in
        runner = _get_sconv_cute_runner(
            "dynamic_bwd",
            (
                cu is not None,
                ws_in.dtype is torch.float32,
                need_dx,
                need_dw,
                need_ddyn,
                static_weight.dtype is torch.float32,
            ),
        )
        with torch.cuda.device(x.device):
            runner(
                _sconv_anchor_view(anchor),
                int(x_in.data_ptr()),
                int(dy_in.data_ptr()),
                int(ws_in.data_ptr()),
                int(dyn_in.data_ptr()),
                int(cu.data_ptr()) if cu is not None else 0,
                int(dx_opt.data_ptr()) if dx_opt is not None else 0,
                int(dw_part.data_ptr()) if dw_part is not None else 0,
                int(dw.data_ptr()) if dw is not None else 0,
                int(ddyn_opt.data_ptr()) if ddyn_opt is not None else 0,
                int(num_tokens),
                int(channels),
                int(num_heads),
                int(chunk_t),
                int(num_seqs),
                int(x_in.stride(0) * 2),
                int(dy_in.stride(0) * 2),
                int(dx_opt.stride(0) * 2) if dx_opt is not None else 0,
                int(dyn_in.stride(0) * 2),
                int(ddyn_opt.stride(0) * 2) if ddyn_opt is not None else 0,
                float(INKLING2_DYNAMIC_SCONV_SCALE),
                int(grid_h),
                int(nt_eff),
                int(s2_grid_c),
            )
        return dx_opt, dw, ddyn_opt

    block_d = max(16, triton.next_power_of_2(head_dim))
    nt = _choose_bwd_num_t(num_tokens, num_heads, x.device)
    chunk_t = (num_tokens + nt - 1) // nt
    nt_eff = (num_tokens + chunk_t - 1) // chunk_t

    dx = dx_opt if dx_opt is not None else x_in
    dw_part = (
        torch.empty((nt_eff, INKLING2_SCONV_KERNEL_SIZE, channels), device=x.device, dtype=torch.float32)
        if need_dw
        else x_in
    )
    ddyn = ddyn_opt if ddyn_opt is not None else dyn_in

    with torch.cuda.device(x.device):
        _inkling2_dynamic_sconv_bwd_stage1_kernel[(num_heads, nt_eff)](
            x_in,
            dy_in,
            ws_in,
            dyn_in,
            cu if cu is not None else x_in,
            dx,
            dw_part,
            ddyn,
            num_tokens,
            channels,
            chunk_t,
            num_seqs,
            x_in.stride(0),
            dy_in.stride(0),
            dx.stride(0),
            dyn_in.stride(0),
            ddyn.stride(0),
            ws_in.stride(0),
            ws_in.stride(1),
            INKLING2_DYNAMIC_SCONV_SCALE,
            HEAD_DIM=head_dim,
            BLOCK_D=block_d,
            HAS_CU_SEQLENS=cu is not None,
            NEED_DX=need_dx,
            NEED_DW=need_dw,
            NEED_DDYN=need_ddyn,
            num_warps=4,
        )
        if need_dw:
            assert dw is not None
            bc = max(16, min(triton.next_power_of_2(channels), 256))
            _inkling2_sconv_bwd_stage2_kernel[(triton.cdiv(channels, bc),)](
                dw_part,
                dw,
                channels,
                nt_eff,
                TRANSPOSED_OUT=True,
                BC=bc,
                num_warps=4,
            )
    return dx_opt, dw, ddyn_opt


# ============================================================================
# Autograd Functions & Public Entrypoints
# ============================================================================


class _Inkling2StaticSconvVarlenFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        x: torch.Tensor,
        weight: torch.Tensor,
        addend: torch.Tensor | None,
        residual: torch.Tensor | None,
        cu_seqlens: torch.Tensor | None,
    ) -> torch.Tensor:
        w2d, was_3d = _normalize_static_weight(weight)
        ctx.was_3d = was_3d
        ctx.has_cu = cu_seqlens is not None
        ctx.has_addend = addend is not None
        ctx.has_residual = residual is not None
        ctx.addend_dtype = addend.dtype if addend is not None else None
        ctx.residual_dtype = residual.dtype if residual is not None else None
        saved: list[torch.Tensor] = [x, w2d]
        if cu_seqlens is not None:
            saved.append(cu_seqlens)
        ctx.save_for_backward(*saved)
        return _launch_static_sconv_varlen_fwd(x, w2d, cu_seqlens, addend, residual)

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx,
        grad_output: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, None]:
        saved = ctx.saved_tensors
        x, w2d = saved[0], saved[1]
        cu_seqlens = saved[2] if ctx.has_cu else None
        need_dx = bool(ctx.needs_input_grad[0])
        need_dw = bool(ctx.needs_input_grad[1])
        need_dadd = bool(ctx.needs_input_grad[2]) and ctx.has_addend
        need_dres = bool(ctx.needs_input_grad[3]) and ctx.has_residual

        dx, dw = _launch_static_sconv_varlen_bwd(
            grad_output, x, w2d, cu_seqlens, need_dx=need_dx, need_dw=need_dw
        )
        if dw is not None and ctx.was_3d:
            dw = dw.unsqueeze(1)
        d_addend = grad_output.to(ctx.addend_dtype) if need_dadd else None
        d_residual = grad_output.to(ctx.residual_dtype) if need_dres else None
        return dx, dw, d_addend, d_residual, None


class _Inkling2DynamicSconvVarlenFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        x: torch.Tensor,
        static_weight: torch.Tensor,
        dyn: torch.Tensor,
        cu_seqlens: torch.Tensor | None,
        head_dim: int,
    ) -> torch.Tensor:
        num_tokens, channels = int(x.shape[0]), int(x.shape[1])
        if head_dim <= 0 or (channels % head_dim) != 0:
            raise ValueError(f"channels ({channels}) must be divisible by head_dim ({head_dim})")
        dyn_2d, orig_dyn_shape = _normalize_dyn_taps(dyn, num_tokens, channels // head_dim)
        ctx.head_dim = head_dim
        ctx.orig_dyn_shape = orig_dyn_shape
        ctx.has_cu = cu_seqlens is not None
        saved: list[torch.Tensor] = [x, static_weight, dyn_2d]
        if cu_seqlens is not None:
            saved.append(cu_seqlens)
        ctx.save_for_backward(*saved)
        return _launch_dynamic_sconv_varlen_fwd(
            x, static_weight, dyn_2d, cu_seqlens, head_dim=head_dim
        )

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx,
        grad_output: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, None, None]:
        saved = ctx.saved_tensors
        x, static_weight, dyn_2d = saved[0], saved[1], saved[2]
        cu_seqlens = saved[3] if ctx.has_cu else None
        need_dx = bool(ctx.needs_input_grad[0])
        need_dw = bool(ctx.needs_input_grad[1])
        need_ddyn = bool(ctx.needs_input_grad[2])

        dx, dw, ddyn = _launch_dynamic_sconv_varlen_bwd(
            grad_output,
            x,
            static_weight,
            dyn_2d,
            cu_seqlens,
            head_dim=ctx.head_dim,
            need_dx=need_dx,
            need_dw=need_dw,
            need_ddyn=need_ddyn,
        )
        if ddyn is not None:
            ddyn = ddyn.view(ctx.orig_dyn_shape)
        return dx, dw, ddyn, None, None


def inkling2_static_sconv_varlen(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    cu_seqlens: torch.Tensor | None = None,
    addend: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
) -> torch.Tensor:
    """0-ULP static `k=4` ShortConv over packed varlen sequences (with autograd backward).

    Supports arbitrary `+1` sequence lengths, `int64` row offsets through 320K+,
    zero host sync, and optional fused `(residual + addend) + y_bf16` update.
    """
    if x.ndim != 2:
        raise ValueError(f"x must be 2D [T, C], got {tuple(x.shape)}")
    if residual is not None and addend is None:
        raise ValueError("residual requires addend to be provided")
    w2d, _ = _normalize_static_weight(weight)
    if int(w2d.shape[0]) != int(x.shape[1]):
        raise ValueError(f"weight channels ({w2d.shape[0]}) != x channels ({x.shape[1]})")
    for name, tensor in (("addend", addend), ("residual", residual)):
        if tensor is not None and tuple(tensor.shape) != tuple(x.shape):
            raise ValueError(f"{name} shape {tuple(tensor.shape)} != x shape {tuple(x.shape)}")

    needs_grad = torch.is_grad_enabled() and (
        x.requires_grad
        or weight.requires_grad
        or (addend is not None and addend.requires_grad)
        or (residual is not None and residual.requires_grad)
    )
    if needs_grad:
        return _Inkling2StaticSconvVarlenFn.apply(x, weight, addend, residual, cu_seqlens)
    return _launch_static_sconv_varlen_fwd(x, w2d, cu_seqlens, addend, residual)


def inkling2_dynamic_sconv_varlen(
    x: torch.Tensor,
    static_weight: torch.Tensor,
    dyn: torch.Tensor,
    *,
    cu_seqlens: torch.Tensor | None = None,
    head_dim: int = INKLING2_SCONV_HEAD_DIM,
) -> torch.Tensor:
    """0-ULP dynamic `k=4` ShortConv over packed varlen sequences (with autograd backward)."""
    if x.ndim != 2:
        raise ValueError(f"x must be 2D [T, C], got {tuple(x.shape)}")
    num_tokens, channels = int(x.shape[0]), int(x.shape[1])
    if head_dim <= 0 or (channels % head_dim) != 0:
        raise ValueError(f"channels ({channels}) must be divisible by head_dim ({head_dim})")
    if static_weight.ndim != 2 or tuple(static_weight.shape) != (
        INKLING2_SCONV_KERNEL_SIZE,
        channels,
    ):
        raise ValueError(
            f"static_weight must have shape {(INKLING2_SCONV_KERNEL_SIZE, channels)}, "
            f"got {tuple(static_weight.shape)}"
        )
    dyn_2d, _ = _normalize_dyn_taps(dyn, num_tokens, channels // head_dim)

    needs_grad = torch.is_grad_enabled() and (
        x.requires_grad or static_weight.requires_grad or dyn.requires_grad
    )
    if needs_grad:
        return _Inkling2DynamicSconvVarlenFn.apply(x, static_weight, dyn, cu_seqlens, head_dim)
    return _launch_dynamic_sconv_varlen_fwd(
        x, static_weight, dyn_2d, cu_seqlens, head_dim=head_dim
    )


def inkling2_dynamic_sconv_with_proj(
    x: torch.Tensor,
    dynamic_input: torch.Tensor,
    static_weight: torch.Tensor,
    weight_proj: torch.Tensor,
    *,
    cu_seqlens: torch.Tensor | None = None,
    head_dim: int = INKLING2_SCONV_HEAD_DIM,
) -> torch.Tensor:
    """End-to-end 0-ULP dynamic `k=4` ShortConv (`dyn = bf16_linear_fixed(x_in, weight_proj)` + conv)."""
    dyn = inkling2_dynamic_tap_proj(dynamic_input, weight_proj)
    return inkling2_dynamic_sconv_varlen(
        x, static_weight, dyn, cu_seqlens=cu_seqlens, head_dim=head_dim
    )


def _launch_sconv_paged_cache_write(
    x_in: torch.Tensor,
    cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    *,
    num_tokens: int,
    channels: int,
    num_heads: int,
    stream_offset: int,
    stream_width: int,
    block_t: int,
    block_c: int,
    grid: tuple[int, int],
) -> None:
    """Launch Pass 1 coalesced cache commit on the active CUDA stream."""
    with torch.cuda.device(x_in.device):
        _inkling2_sconv_cache_write_kernel[grid](
            x_in,
            cache,
            slot_mapping,
            num_tokens,
            channels,
            x_in.stride(0),
            cache.stride(0),
            cache.stride(1),
            cache.stride(2),
            cache.shape[2],
            OFF=stream_offset,
            WS=stream_width,
            H=num_heads,
            BT=block_t,
            BLOCK_C=block_c,
            num_blocks=int(cache.shape[0]),
            num_warps=4,
        )


def inkling2_static_sconv_paged(
    x: torch.Tensor,
    weight: torch.Tensor,
    cache: torch.Tensor,
    positions: torch.Tensor,
    block_table: torch.Tensor,
    seq_idx: torch.Tensor,
    slot_mapping: torch.Tensor,
    query_start: torch.Tensor,
    stream_offset: int,
    stream_width: int,
    *,
    addend: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """0-ULP static `k=4` ShortConv over vLLM paged `InklingConvState` cache.

    CUDA-Graph safe (`slot_mapping < 0` padding tokens skip cache writes), zero
    host sync, and `int64` offsets throughout. `residual` may alias `out`.
    """
    if x.ndim != 2 or cache.ndim != 4:
        raise ValueError(f"expected x [T, C] and cache [B, H, N, D], got {x.shape} and {cache.shape}")
    if residual is not None and addend is None:
        raise ValueError("residual requires addend to be provided")
    w2d, _ = _normalize_static_weight(weight)
    num_tokens, channels = int(x.shape[0]), int(x.shape[1])
    num_heads = int(cache.shape[1])
    if channels != num_heads * stream_width:
        raise ValueError(
            f"channels ({channels}) != num_heads ({num_heads}) * stream_width ({stream_width})"
        )
    if int(w2d.shape[0]) != channels:
        raise ValueError(f"weight channels ({w2d.shape[0]}) != x channels ({channels})")
    if cache.stride(3) != 1:
        raise ValueError("cache last dimension must be contiguous (stride(3) == 1)")
    if out is None:
        out = torch.empty((num_tokens, channels), dtype=cache.dtype, device=x.device)
    if out.data_ptr() == x.data_ptr() and num_tokens > 0:
        raise ValueError("out must not alias x in sconv")
    if num_tokens == 0:
        return out
    if not x.is_cuda:
        return inkling2_sconv_paged_reference(
            x,
            w2d,
            cache,
            positions,
            block_table,
            seq_idx,
            slot_mapping,
            query_start,
            stream_offset,
            stream_width,
            addend=addend,
            residual=residual,
            out=out,
        )

    x_in = x if x.stride(1) == 1 else x.contiguous()
    w_in = w2d if w2d.is_contiguous() else w2d.contiguous()
    if out.stride(1) != 1:
        raise ValueError("out last dimension must be contiguous (stride(1) == 1)")
    add_in = (
        (addend if addend.stride(1) == 1 else addend.contiguous()) if addend is not None else x_in
    )
    res_in = (
        (residual if residual.stride(1) == 1 else residual.contiguous())
        if residual is not None
        else x_in
    )
    prefill = num_tokens > 256
    if num_tokens <= 8:
        block_t, block_c = 1, max(16, min(triton.next_power_of_2(channels), 1024))
    elif prefill:
        block_t, block_c = 4, max(16, min(triton.next_power_of_2(channels), 256))
    else:
        block_t, block_c = 2, max(16, min(triton.next_power_of_2(channels), 512))

    grid = (triton.cdiv(num_tokens, block_t), triton.cdiv(channels, block_c))
    with torch.cuda.device(x.device):
        _launch_sconv_paged_cache_write(
            x_in,
            cache,
            slot_mapping,
            num_tokens=num_tokens,
            channels=channels,
            num_heads=num_heads,
            stream_offset=stream_offset,
            stream_width=stream_width,
            block_t=block_t,
            block_c=block_c,
            grid=grid,
        )
        _inkling2_sconv_paged_fwd_kernel[grid](
            x_in,
            cache,
            w_in,
            x_in,  # unused dyn placeholder
            out,
            res_in,
            add_in,
            positions,
            seq_idx,
            slot_mapping,
            block_table,
            query_start,
            num_tokens,
            channels,
            x_in.stride(0),
            out.stride(0),
            res_in.stride(0),
            add_in.stride(0),
            0,
            cache.stride(0),
            cache.stride(1),
            cache.stride(2),
            w_in.stride(0),
            w_in.stride(1),
            block_table.stride(0),
            block_table.shape[1],
            cache.shape[2],
            INKLING2_STATIC_SCONV_SCALE,
            W=INKLING2_SCONV_KERNEL_SIZE,
            OFF=stream_offset,
            WS=stream_width,
            H=num_heads,
            HEAD_DIM=1,
            DYNAMIC=False,
            HAS_RES=residual is not None,
            HAS_ADDEND=addend is not None,
            BT=block_t,
            BLOCK_C=block_c,
            SKIP_IDLE_CACHE=prefill,
            num_reqs=int(block_table.shape[0]),
            num_blocks=int(cache.shape[0]),
            num_warps=4,
            enable_fp_fusion=False,
        )
    return out


def inkling2_dynamic_sconv_paged(
    x: torch.Tensor,
    static_weight: torch.Tensor,
    dyn: torch.Tensor,
    cache: torch.Tensor,
    positions: torch.Tensor,
    block_table: torch.Tensor,
    seq_idx: torch.Tensor,
    slot_mapping: torch.Tensor,
    query_start: torch.Tensor,
    stream_offset: int,
    stream_width: int,
    *,
    head_dim: int = INKLING2_SCONV_HEAD_DIM,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """0-ULP dynamic `k=4` ShortConv over vLLM paged `InklingConvState` cache.

    Bit-identical (`0-ULP`) to `inkling2_dynamic_sconv_varlen` across prefill,
    chunked prefill, and single-token decode. CUDA-Graph safe, zero host sync,
    `int64` offsets throughout.
    """
    if x.ndim != 2 or cache.ndim != 4:
        raise ValueError(f"expected x [T, C] and cache [B, H, N, D], got {x.shape} and {cache.shape}")
    num_tokens, channels = int(x.shape[0]), int(x.shape[1])
    num_heads = int(cache.shape[1])
    if channels != num_heads * stream_width:
        raise ValueError(
            f"channels ({channels}) != num_heads ({num_heads}) * stream_width ({stream_width})"
        )
    if head_dim <= 0 or (channels % head_dim) != 0:
        raise ValueError(f"channels ({channels}) must be divisible by head_dim ({head_dim})")
    if static_weight.ndim != 2 or tuple(static_weight.shape) != (
        INKLING2_SCONV_KERNEL_SIZE,
        channels,
    ):
        raise ValueError(
            f"static_weight must have shape {(INKLING2_SCONV_KERNEL_SIZE, channels)}, "
            f"got {tuple(static_weight.shape)}"
        )
    if cache.stride(3) != 1:
        raise ValueError("cache last dimension must be contiguous (stride(3) == 1)")
    dyn_2d, _ = _normalize_dyn_taps(dyn, num_tokens, channels // head_dim)

    if out is None:
        out = torch.empty((num_tokens, channels), dtype=cache.dtype, device=x.device)
    if out.data_ptr() == x.data_ptr() and num_tokens > 0:
        raise ValueError("out must not alias x in sconv")
    if num_tokens == 0:
        return out
    if not x.is_cuda:
        return inkling2_sconv_paged_reference(
            x,
            static_weight,
            cache,
            positions,
            block_table,
            seq_idx,
            slot_mapping,
            query_start,
            stream_offset,
            stream_width,
            dyn=dyn_2d,
            head_dim=head_dim,
            out=out,
        )

    x_in = x if x.stride(1) == 1 else x.contiguous()
    ws_in = static_weight if static_weight.is_contiguous() else static_weight.contiguous()
    if out.stride(1) != 1:
        raise ValueError("out last dimension must be contiguous (stride(1) == 1)")

    prefill = num_tokens > 256
    if num_tokens <= 8:
        block_t, block_c = 1, max(16, min(triton.next_power_of_2(channels), 1024))
    elif prefill:
        block_t, block_c = 4, max(16, min(triton.next_power_of_2(channels), 256))
    else:
        block_t, block_c = 2, max(16, min(triton.next_power_of_2(channels), 512))

    grid = (triton.cdiv(num_tokens, block_t), triton.cdiv(channels, block_c))
    with torch.cuda.device(x.device):
        _launch_sconv_paged_cache_write(
            x_in,
            cache,
            slot_mapping,
            num_tokens=num_tokens,
            channels=channels,
            num_heads=num_heads,
            stream_offset=stream_offset,
            stream_width=stream_width,
            block_t=block_t,
            block_c=block_c,
            grid=grid,
        )
        _inkling2_sconv_paged_fwd_kernel[grid](
            x_in,
            cache,
            ws_in,
            dyn_2d,
            out,
            x_in,  # unused res placeholder
            x_in,  # unused addend placeholder
            positions,
            seq_idx,
            slot_mapping,
            block_table,
            query_start,
            num_tokens,
            channels,
            x_in.stride(0),
            out.stride(0),
            0,
            0,
            dyn_2d.stride(0),
            cache.stride(0),
            cache.stride(1),
            cache.stride(2),
            ws_in.stride(0),
            ws_in.stride(1),
            block_table.stride(0),
            block_table.shape[1],
            cache.shape[2],
            INKLING2_DYNAMIC_SCONV_SCALE,
            W=INKLING2_SCONV_KERNEL_SIZE,
            OFF=stream_offset,
            WS=stream_width,
            H=num_heads,
            HEAD_DIM=head_dim,
            DYNAMIC=True,
            HAS_RES=False,
            HAS_ADDEND=False,
            BT=block_t,
            BLOCK_C=block_c,
            SKIP_IDLE_CACHE=prefill,
            num_reqs=int(block_table.shape[0]),
            num_blocks=int(cache.shape[0]),
            num_warps=4,
            enable_fp_fusion=False,
        )
    return out


@triton.jit(do_not_specialize=["num_reqs", "num_actual_tokens", "num_padded_tokens"])
def _inkling2_fill_sconv_seq_metadata_kernel(
    QueryStartLoc_ptr,
    SeqIdx_ptr,
    QueryStart_ptr,
    num_reqs,
    num_actual_tokens,
    num_padded_tokens,
    BLOCK: tl.constexpr,
) -> None:
    """Populate per-token `seq_idx` and `query_start` via device-side binary search (0 host sync).

    Grid: `(cdiv(num_padded_tokens, BLOCK),)` (1D `gridDim.x`, safe beyond 320K tokens).
    Uses `tl.int64` token indexing throughout and searches `[0, max(num_reqs - 1, 0)]`.
    """
    idx = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    num_padded_i64 = num_padded_tokens + tl.zeros((), dtype=tl.int64)
    num_actual_i64 = num_actual_tokens + tl.zeros((), dtype=tl.int64)
    mask = idx < num_padded_i64
    valid = idx < num_actual_i64

    max_req = tl.maximum(num_reqs - 1, 0)
    lo = tl.zeros([BLOCK], dtype=tl.int32)
    hi = tl.full([BLOCK], max_req, dtype=tl.int32)
    for _ in range(20):
        mid = (lo + hi + 1) >> 1
        mid_safe = tl.minimum(mid, max_req)
        start_val = tl.load(QueryStartLoc_ptr + mid_safe.to(tl.int64), mask=valid, other=0)
        go_right = start_val.to(tl.int64) <= idx
        lo = tl.where(go_right, mid_safe, lo)
        hi = tl.where(go_right, hi, mid_safe - 1)
    req_id = tl.where(valid, lo, 0)
    q_start = tl.load(QueryStartLoc_ptr + req_id.to(tl.int64), mask=valid, other=0)
    tl.store(SeqIdx_ptr + idx, req_id.to(SeqIdx_ptr.dtype.element_ty), mask=mask)
    tl.store(
        QueryStart_ptr + idx,
        tl.where(valid, q_start, 0).to(QueryStart_ptr.dtype.element_ty),
        mask=mask,
    )


def fill_sconv_seq_metadata_inkling2(
    query_start_loc: torch.Tensor,
    num_reqs: int,
    num_actual_tokens: int,
    seq_idx_buf: torch.Tensor,
    query_start_buf: torch.Tensor,
    num_padded_tokens: int,
) -> None:
    """Populate per-token `seq_idx` and `query_start` buffers without host sync.

    Used by vLLM Inkling-2 paged ShortConv metadata building (CUDA-Graph safe).
    Tokens `[0, num_actual_tokens)` receive their owning request index `r in [0, num_reqs)`
    and request start offset `query_start_loc[r]`; padded tail tokens
    `[num_actual_tokens, num_padded_tokens)` are zeroed.
    """
    n_pad = int(num_padded_tokens)
    if n_pad <= 0:
        return
    n_reqs = int(num_reqs)
    n_act = int(num_actual_tokens)
    if query_start_loc.is_cuda:
        qsl_c = query_start_loc if query_start_loc.is_contiguous() else query_start_loc.contiguous()
        if seq_idx_buf.stride(0) != 1 or query_start_buf.stride(0) != 1:
            raise ValueError("seq_idx_buf and query_start_buf must be contiguous 1D buffers")
        block = 256
        grid = (triton.cdiv(n_pad, block),)
        with torch.cuda.device(qsl_c.device):
            _inkling2_fill_sconv_seq_metadata_kernel[grid](
                qsl_c,
                seq_idx_buf,
                query_start_buf,
                n_reqs,
                n_act,
                n_pad,
                BLOCK=block,
                num_warps=4,
            )
        return

    # Pure CPU fallback (CPU unit tests only; CUDA always runs the Triton kernel above).
    seq_idx_buf[:n_pad].zero_()
    query_start_buf[:n_pad].zero_()
    if n_reqs <= 0 or n_act <= 0:
        return
    qsl = query_start_loc[: n_reqs + 1].to(torch.int64)
    eff_act = min(n_act, n_pad)
    for r in range(n_reqs):
        s = int(qsl[r].item())
        e = min(int(qsl[r + 1].item()), eff_act)
        if e > s:
            seq_idx_buf[s:e].fill_(r)
            query_start_buf[s:e].fill_(s)


__all__ = [
    "ATTN_STREAM",
    "INKLING2_DYNAMIC_SCONV_SCALE",
    "INKLING2_SCONV_HEAD_DIM",
    "INKLING2_SCONV_HIDDEN_SIZE",
    "INKLING2_SCONV_KERNEL_SIZE",
    "INKLING2_STATIC_SCONV_SCALE",
    "K_STREAM",
    "MLP_STREAM",
    "V_STREAM",
    "fill_sconv_seq_metadata_inkling2",
    "inkling2_dynamic_sconv_paged",
    "inkling2_dynamic_sconv_reference",
    "inkling2_dynamic_sconv_varlen",
    "inkling2_dynamic_sconv_with_proj",
    "inkling2_dynamic_tap_proj",
    "inkling2_sconv_paged_reference",
    "inkling2_static_sconv_paged",
    "inkling2_static_sconv_reference",
    "inkling2_static_sconv_varlen",
]
