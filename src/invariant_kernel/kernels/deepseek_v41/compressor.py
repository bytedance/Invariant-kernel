# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""0-ULP Softmax-Gated KV Compressor and KV/Indexer Rounding for DeepSeek-V4.1-Flash.

Implements bitwise-identical (``P == D == F``, ``diff_bits == 0``) KV compression
and storage rounding for ``deepseek-ai/DeepSeek-V4.1-Flash-1214``:

1. **Exact ``0-ULP`` Storage Rounding (``kv_round``) with STE Backward**:
   - :func:`round_window_kv_fp8`: ``1x32`` blockwise FP8 (E4M3FN) with ``UE8M0``
     scales and ``1e-4`` amax floor (matches ``inference/kernel.py::act_quant``
     and VeOmni ``kv_round/standard``).
   - :func:`round_compress_kv_fp4`: ``1x16`` blockwise FP4 (E2M1FN, ties-to-even,
     signbit-preserving ``-0.0``) with ``E4M3FN`` scales, ``6 * 2^-9`` amax floor,
     exact IEEE ``div_rn``, and ``448.0`` ratio clamp (matches
     ``inference/kernel.py::fp4_act_quant(..., 16, scale_dtype=float8_e4m3fn)``
     and VeOmni ``kv_round/fp4``).
   - :func:`round_index_act_fp4`: ``1x32`` blockwise FP4 (E2M1FN, ties-to-even,
     signbit-preserving ``-0.0``) with ``UE8M0`` scales, ``6 * 2^-126`` amax floor,
     and exponent clamp ``<= 254`` (matches ``inference/kernel.py::fp4_act_quant``
     and VeOmni ``kv_round/fp4``).
   - All three accept ``enable_kv_round: bool = True`` (no-op when ``False``) and
     attach an allocation-free Straight-Through Estimator (STE) backward.

2. **Softmax-Gated KV Compressor (``kv_source_layers = (2, 8, 14, 20)``)**:
   - ``ratio == 2`` (layers 2, 8, 14): batch-invariant fixed-``CHUNK_K=640`` FP32
     ``wkv(x)`` and ``wgate(x)`` projections (``5120 -> 512``), fused packed-sequence
     FP32 softmax-gated pooling ``sum_r (kv_r * softmax(score_r))`` -> BF16 cast ->
     ``RMSNorm(512, eps=1e-20)`` (using shared SM100 ``kernels/common/rms_norm.py``).
   - ``ratio == 1`` (layer 20): batch-invariant ``wkv(x)`` (BF16) -> ``RMSNorm(512, eps=1e-20)``.
   - Streaming chunked prefill (:func:`dsv41_compressor_chunked_prefill_step`) and
     zero-host-sync CUDA-Graph-safe decode (:func:`dsv41_compressor_decode_step`)
     carrying ``(kv_state, score_state)`` partial-group buffers, bitwise ``0-ULP``
     identical to full packed training forward (:func:`dsv41_compressor_forward`).
   - Exact autograd backward through RMSNorm, softmax-gated pooling across packed
     sequences (zeroing trailing incomplete-group remainders), and linear projections.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
import triton
import triton.language as tl

from ..common.arch import is_sm100
from ..common.dummy_buf import get_dummy_out_buf
from ..common.linear.fp32_splitk import (
    fp32_serial_linear_kernel,
    fp32_splitk_fold_splits_kernel,
    fp32_splitk_linear_kernel,
)
from ..common.rms_norm import (
    SM100_RMS_NORM_WIDTHS,
    sm100_rms_norm_backward,
    sm100_rms_norm_forward,
    uniform_rms_norm_row_stride,
)
from ..common.triton_ptx_math import tl_mul_rn

try:
    from ..common.linear.sm100_core import (
        LEAN_SPECS as _SM100_LEAN_SPECS,
        QUACK_SPECS as _SM100_QUACK_SPECS,
        run_sm100_f32_into as _run_sm100_f32_into,
    )

    _HAS_SM100_LINEAR = True
except Exception:
    _SM100_LEAN_SPECS = {}
    _SM100_QUACK_SPECS = {}
    _run_sm100_f32_into = None
    _HAS_SM100_LINEAR = False


# Frozen DeepSeek-V4.1-Flash-1214 compressor & kv_round architecture constants.
DSV41_HIDDEN_SIZE: int = 5120
DSV41_HEAD_DIM: int = 512
DSV41_NORM_EPS: float = 1e-20
DSV41_KV_SOURCE_LAYERS: tuple[int, ...] = (2, 8, 14, 20)
DSV41_COMPRESS_RATIOS: tuple[int, ...] = (0, 0) + (2,) * 18 + (1,) * 20

# Frozen kv_round quantization parameters matching inference/kernel.py & VeOmni.
DSV41_WINDOW_KV_FP8_BLOCK: int = 32
DSV41_COMPRESS_KV_FP4_BLOCK: int = 16
DSV41_INDEX_ACT_FP4_BLOCK: int = 32
DSV41_FP8_MAX: float = 448.0
DSV41_FP8_AMAX_FLOOR: float = 1e-4
DSV41_FP4_MAX: float = 6.0
DSV41_FP4_E4M3_AMAX_FLOOR: float = 6.0 * (2.0**-9)
DSV41_FP4_UE8M0_AMAX_FLOOR: float = 6.0 * (2.0**-126)

# Frozen K-chunk size for fixed-order FP32 compressor linear reduction (5120 = 8 * 640).
DSV41_COMPRESSOR_CHUNK_K: int = 640


def _is_power_of_two(val: int) -> bool:
    return val > 0 and (val & (val - 1)) == 0


def _next_pow2(val: int) -> int:
    return 1 << (max(1, int(val)) - 1).bit_length()


# ============================================================================
# 1. Exact 0-ULP kv_round Kernels (FP8 1x32 UE8M0, FP4 1x16 E4M3, FP4 1x32 UE8M0)
# ============================================================================


@triton.jit(do_not_specialize=["n_rows"])
def _dsv41_round_fp8_ue8m0_kernel(
    x_ptr,
    y_ptr,
    n_rows,
    n_cols,
    x_row_stride,
    y_row_stride,
    BLOCK_SIZE: tl.constexpr,
    TILE_COLS: tl.constexpr,
    N_GRPS: tl.constexpr,
    BLOCK_R: tl.constexpr,
) -> None:
    """Coalesced 0-ULP 1xBLOCK_SIZE FP8 E4M3 + UE8M0 round-trip (floor 1e-4)."""
    pid_r = tl.program_id(0).to(tl.int64)
    pid_c = tl.program_id(1).to(tl.int64)

    n_rows_i64 = n_rows + tl.zeros((), dtype=tl.int64)
    n_cols_i64 = n_cols + tl.zeros((), dtype=tl.int64)
    x_rs = x_row_stride + tl.zeros((), dtype=tl.int64)
    y_rs = y_row_stride + tl.zeros((), dtype=tl.int64)

    rows = pid_r * BLOCK_R + tl.arange(0, BLOCK_R).to(tl.int64)
    cols = pid_c * TILE_COLS + tl.arange(0, TILE_COLS).to(tl.int64)
    r_mask = rows < n_rows_i64
    c_mask = cols < n_cols_i64
    mask2d = r_mask[:, None] & c_mask[None, :]

    x = tl.load(x_ptr + rows[:, None] * x_rs + cols[None, :], mask=mask2d, other=0.0).to(
        tl.float32
    )
    x_3d = tl.reshape(x, (BLOCK_R, N_GRPS, BLOCK_SIZE))
    amax = tl.maximum(tl.max(tl.abs(x_3d), axis=2), 1.0e-4)

    scaled = tl_mul_rn(amax, 1.0 / 448.0)
    bits = scaled.to(tl.int32, bitcast=True)
    exp_byte = tl.minimum(
        ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(tl.int32),
        254,
    )
    scale = (exp_byte << 23).to(tl.float32, bitcast=True)
    # Exact power-of-2 UE8M0 reciprocal (exp_byte in [1, 254]): mul by 2^-e is 0-ULP identical to div_rn.
    inv_bits = tl.where(exp_byte < 254, (254 - exp_byte) << 23, 0x00400000)
    inv_scale_3d = inv_bits.to(tl.float32, bitcast=True)[:, :, None]
    scale_3d = scale[:, :, None]

    q = tl.minimum(tl.maximum(tl_mul_rn(x_3d, inv_scale_3d), -448.0), 448.0)
    q = q.to(tl.float8e4nv).to(tl.float32)
    y_3d = tl_mul_rn(q, scale_3d)
    y = tl.reshape(y_3d, (BLOCK_R, TILE_COLS)).to(y_ptr.dtype.element_ty)

    tl.store(y_ptr + rows[:, None] * y_rs + cols[None, :], y, mask=mask2d)


@triton.jit(do_not_specialize=["n_rows"])
def _dsv41_round_fp4_kernel(
    x_ptr,
    y_ptr,
    n_rows,
    n_cols,
    x_row_stride,
    y_row_stride,
    BLOCK_SIZE: tl.constexpr,
    TILE_COLS: tl.constexpr,
    N_GRPS: tl.constexpr,
    BLOCK_R: tl.constexpr,
    USE_E4M3_SCALE: tl.constexpr,
) -> None:
    """Coalesced 0-ULP 1xBLOCK_SIZE FP4 E2M1 round-trip with E4M3 or UE8M0 scales.

    Unified SSOT kernel covering both:
    - ``USE_E4M3_SCALE=True, BLOCK_SIZE=16`` (compressed KV: floor ``6 * 2^-9``,
      exact ``tl.div_rn(..., 6.0)``, ratio clamped ``<= 448.0`` before E4M3 cast).
    - ``USE_E4M3_SCALE=False, BLOCK_SIZE=32`` (indexer Q/K: floor ``6 * 2^-126``,
      UE8M0 power-of-two scale clamped ``exp_byte <= 254``).

    E2M1 rounding uses ties-to-even (``0.25->0, 0.75->1, 1.25->1, 1.75->2,
    2.5->2, 3.5->4, 5.0->4``) and preserves the ``-0.0`` sign bit via bitcast.
    """
    pid_r = tl.program_id(0).to(tl.int64)
    pid_c = tl.program_id(1).to(tl.int64)

    n_rows_i64 = n_rows + tl.zeros((), dtype=tl.int64)
    n_cols_i64 = n_cols + tl.zeros((), dtype=tl.int64)
    x_rs = x_row_stride + tl.zeros((), dtype=tl.int64)
    y_rs = y_row_stride + tl.zeros((), dtype=tl.int64)

    rows = pid_r * BLOCK_R + tl.arange(0, BLOCK_R).to(tl.int64)
    cols = pid_c * TILE_COLS + tl.arange(0, TILE_COLS).to(tl.int64)
    r_mask = rows < n_rows_i64
    c_mask = cols < n_cols_i64
    mask2d = r_mask[:, None] & c_mask[None, :]

    x = tl.load(x_ptr + rows[:, None] * x_rs + cols[None, :], mask=mask2d, other=0.0).to(
        tl.float32
    )
    x_3d = tl.reshape(x, (BLOCK_R, N_GRPS, BLOCK_SIZE))
    amax = tl.max(tl.abs(x_3d), axis=2)

    if USE_E4M3_SCALE:
        scale = tl.div_rn(tl.maximum(amax, 6.0 * (2.0**-9)), 6.0)
        scale = tl.minimum(scale, 448.0)
        scale = scale.to(tl.float8e4nv).to(tl.float32)
        scale_3d = scale[:, :, None]
        v = tl.minimum(tl.maximum(tl.div_rn(x_3d, scale_3d), -6.0), 6.0)
    else:
        scaled = tl_mul_rn(tl.maximum(amax, 6.0 * (2.0**-126)), 1.0 / 6.0)
        bits = scaled.to(tl.int32, bitcast=True)
        exp_byte = tl.minimum(
            ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(tl.int32),
            254,
        )
        scale = (exp_byte << 23).to(tl.float32, bitcast=True)
        inv_bits = tl.where(exp_byte < 254, (254 - exp_byte) << 23, 0x00400000)
        inv_scale_3d = inv_bits.to(tl.float32, bitcast=True)[:, :, None]
        scale_3d = scale[:, :, None]
        v = tl.minimum(tl.maximum(tl_mul_rn(x_3d, inv_scale_3d), -6.0), 6.0)
    a = tl.abs(v)
    nearest = tl.where(
        a <= 0.25,
        0.0,
        tl.where(
            a < 0.75,
            0.5,
            tl.where(
                a <= 1.25,
                1.0,
                tl.where(
                    a < 1.75,
                    1.5,
                    tl.where(
                        a <= 2.5,
                        2.0,
                        tl.where(a < 3.5, 3.0, tl.where(a <= 5.0, 4.0, 6.0)),
                    ),
                ),
            ),
        ),
    )
    negative = v.to(tl.int32, bitcast=True) < 0
    rounded = tl.where(negative, -nearest, nearest)
    y_3d = tl_mul_rn(rounded, scale_3d)
    y = tl.reshape(y_3d, (BLOCK_R, TILE_COLS)).to(y_ptr.dtype.element_ty)

    tl.store(y_ptr + rows[:, None] * y_rs + cols[None, :], y, mask=mask2d)


def _round_fp8_ue8m0_torch(x: torch.Tensor, block_size: int) -> torch.Tensor:
    """Exact pure-PyTorch FP8 1xblock_size UE8M0 round-trip (CPU / fallback)."""
    orig_dtype = x.dtype
    last = int(x.shape[-1])
    rows = x.reshape(-1, last).to(torch.float32)
    blocks = rows.reshape(rows.shape[0], last // block_size, block_size)
    amax = blocks.abs().amax(dim=-1, keepdim=True).clamp_min(DSV41_FP8_AMAX_FLOOR)
    scaled = (amax * (1.0 / DSV41_FP8_MAX)).contiguous()
    bits = scaled.view(torch.int32)
    exp_byte = (((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(torch.int32)).clamp(max=254)
    scale = (exp_byte << 23).view(torch.float32)
    q = (blocks / scale).clamp(-DSV41_FP8_MAX, DSV41_FP8_MAX).to(torch.float8_e4m3fn).to(torch.float32)
    return (q * scale).reshape(x.shape).to(orig_dtype)


def _round_fp4_torch(x: torch.Tensor, block_size: int, *, use_e4m3_scale: bool) -> torch.Tensor:
    """Exact pure-PyTorch FP4 E2M1 round-trip with E4M3 or UE8M0 scales (CPU / fallback)."""
    orig_dtype = x.dtype
    last = int(x.shape[-1])
    rows = x.reshape(-1, last).to(torch.float32)
    blocks = rows.reshape(rows.shape[0], last // block_size, block_size)
    amax = blocks.abs().amax(dim=-1, keepdim=True)
    if use_e4m3_scale:
        ratio = (amax.clamp_min(DSV41_FP4_E4M3_AMAX_FLOOR) / DSV41_FP4_MAX).clamp(
            max=DSV41_FP8_MAX
        )
        scale = ratio.to(torch.float8_e4m3fn).to(torch.float32)
    else:
        scaled = (amax.clamp_min(DSV41_FP4_UE8M0_AMAX_FLOOR) * (1.0 / DSV41_FP4_MAX)).contiguous()
        bits = scaled.view(torch.int32)
        exp_byte = (((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(torch.int32)).clamp(
            max=254
        )
        scale = (exp_byte << 23).view(torch.float32)
    v = (blocks / scale).clamp(-DSV41_FP4_MAX, DSV41_FP4_MAX)
    a = v.abs()
    nearest = torch.where(
        a <= 0.25,
        0.0,
        torch.where(
            a < 0.75,
            0.5,
            torch.where(
                a <= 1.25,
                1.0,
                torch.where(
                    a < 1.75,
                    1.5,
                    torch.where(
                        a <= 2.5,
                        2.0,
                        torch.where(a < 3.5, 3.0, torch.where(a <= 5.0, 4.0, 6.0)),
                    ),
                ),
            ),
        ),
    )
    rounded = torch.where(torch.signbit(v), -nearest, nearest)
    return (rounded * scale).reshape(x.shape).to(orig_dtype)


def _launch_round_fp8_ue8m0(x: torch.Tensor, block_size: int) -> torch.Tensor:
    if x.ndim == 0:
        raise ValueError("round_window_kv_fp8 requires at least 1D tensor")
    last = int(x.shape[-1])
    if block_size <= 0 or (last % block_size) != 0:
        raise ValueError(
            f"round_window_kv_fp8 requires last dim ({last}) divisible by block_size ({block_size})"
        )
    if x.numel() == 0:
        return x.clone()
    if (
        not x.is_cuda
        or x.dtype not in (torch.bfloat16, torch.float16, torch.float32)
        or not _is_power_of_two(block_size)
    ):
        return _round_fp8_ue8m0_torch(x, block_size)

    n_rows = int(x.numel()) // last
    row_stride = uniform_rms_norm_row_stride(x, last)
    if row_stride is None:
        z = x.contiguous()
        x_rs = last
    else:
        z = x
        x_rs = int(row_stride)

    y = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    tile_cols = min(512, max(block_size, _next_pow2(last)))
    n_grps = tile_cols // block_size
    if n_rows <= 16:
        block_r = 1
    elif tile_cols >= 512:
        block_r = 4
    elif tile_cols >= 128:
        block_r = 8
    else:
        block_r = 16
    grid = (triton.cdiv(n_rows, block_r), triton.cdiv(last, tile_cols))
    n_warps = 8 if (block_r * tile_cols >= 2048) else 4
    with torch.cuda.device(x.device):
        _dsv41_round_fp8_ue8m0_kernel[grid](
            z,
            y,
            n_rows,
            last,
            x_rs,
            last,
            BLOCK_SIZE=block_size,
            TILE_COLS=tile_cols,
            N_GRPS=n_grps,
            BLOCK_R=block_r,
            num_warps=n_warps,
            enable_fp_fusion=False,
        )
    return y


def _launch_round_fp4(
    x: torch.Tensor,
    block_size: int,
    *,
    use_e4m3_scale: bool,
    op_name: str,
) -> torch.Tensor:
    if x.ndim == 0:
        raise ValueError(f"{op_name} requires at least 1D tensor")
    last = int(x.shape[-1])
    if block_size <= 0 or (last % block_size) != 0:
        raise ValueError(
            f"{op_name} requires last dim ({last}) divisible by block_size ({block_size})"
        )
    if x.numel() == 0:
        return x.clone()
    if (
        not x.is_cuda
        or x.dtype not in (torch.bfloat16, torch.float16, torch.float32)
        or not _is_power_of_two(block_size)
    ):
        return _round_fp4_torch(x, block_size, use_e4m3_scale=use_e4m3_scale)

    n_rows = int(x.numel()) // last
    row_stride = uniform_rms_norm_row_stride(x, last)
    if row_stride is None:
        z = x.contiguous()
        x_rs = last
    else:
        z = x
        x_rs = int(row_stride)

    y = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    tile_cols = min(512, max(block_size, _next_pow2(last)))
    n_grps = tile_cols // block_size
    if n_rows <= 16:
        block_r = 1
    elif tile_cols >= 512:
        block_r = 4
    elif tile_cols >= 128:
        block_r = 8
    else:
        block_r = 16
    grid = (triton.cdiv(n_rows, block_r), triton.cdiv(last, tile_cols))
    n_warps = 8 if (block_r * tile_cols >= 2048) else 4
    with torch.cuda.device(x.device):
        _dsv41_round_fp4_kernel[grid](
            z,
            y,
            n_rows,
            last,
            x_rs,
            last,
            BLOCK_SIZE=block_size,
            TILE_COLS=tile_cols,
            N_GRPS=n_grps,
            BLOCK_R=block_r,
            USE_E4M3_SCALE=use_e4m3_scale,
            num_warps=n_warps,
            enable_fp_fusion=False,
        )
    return y


class _RoundWindowKvFp8Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, block_size: int) -> torch.Tensor:
        del ctx
        return _launch_round_fp8_ue8m0(x, block_size)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        del ctx
        return grad_output, None


class _RoundFp4Fn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        block_size: int,
        use_e4m3_scale: bool,
        op_name: str,
    ) -> torch.Tensor:
        del ctx
        return _launch_round_fp4(x, block_size, use_e4m3_scale=use_e4m3_scale, op_name=op_name)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor, None, None, None]:
        del ctx
        return grad_output, None, None, None


def round_window_kv_fp8(
    x: torch.Tensor,
    *,
    enable_kv_round: bool = True,
    block_size: int = DSV41_WINDOW_KV_FP8_BLOCK,
) -> torch.Tensor:
    """0-ULP ``1x32`` FP8 (E4M3FN) + ``UE8M0`` (floor ``1e-4``) round-trip with STE backward.

    Returns ``x`` unchanged when ``enable_kv_round=False``.
    """
    if not enable_kv_round:
        return x
    if torch.is_grad_enabled() and x.requires_grad:
        return _RoundWindowKvFp8Fn.apply(x, int(block_size))
    return _launch_round_fp8_ue8m0(x, int(block_size))


def round_compress_kv_fp4(
    x: torch.Tensor,
    *,
    enable_kv_round: bool = True,
    block_size: int = DSV41_COMPRESS_KV_FP4_BLOCK,
) -> torch.Tensor:
    """0-ULP ``1x16`` FP4 (E2M1) + ``E4M3`` (floor ``6 * 2^-9``) round-trip with STE backward.

    Returns ``x`` unchanged when ``enable_kv_round=False``.
    """
    if not enable_kv_round:
        return x
    if torch.is_grad_enabled() and x.requires_grad:
        return _RoundFp4Fn.apply(x, int(block_size), True, "round_compress_kv_fp4")
    return _launch_round_fp4(
        x, int(block_size), use_e4m3_scale=True, op_name="round_compress_kv_fp4"
    )


def round_index_act_fp4(
    x: torch.Tensor,
    *,
    enable_kv_round: bool = True,
    block_size: int = DSV41_INDEX_ACT_FP4_BLOCK,
) -> torch.Tensor:
    """0-ULP ``1x32`` FP4 (E2M1) + ``UE8M0`` (floor ``6 * 2^-126``) round-trip with STE backward.

    Returns ``x`` unchanged when ``enable_kv_round=False``.
    """
    if not enable_kv_round:
        return x
    if torch.is_grad_enabled() and x.requires_grad:
        return _RoundFp4Fn.apply(x, int(block_size), False, "round_index_act_fp4")
    return _launch_round_fp4(
        x, int(block_size), use_e4m3_scale=False, op_name="round_index_act_fp4"
    )


# ============================================================================
# 2. 0-ULP Fixed-K FP32 / BF16 Compressor Linear (5120 -> 512)
# ============================================================================


@triton.jit(do_not_specialize=["n_rows"])
def _dsv41_split_bf16x3_kernel(
    w0_ptr,
    w1_ptr,
    out_ptr,
    n_rows,
    k_cols,
    s_w0_n,
    s_w1_n,
    DUAL: tl.constexpr,
    BLOCK_ELEMS: tl.constexpr,
) -> None:
    """Lossless FP32 -> 3xBF16 weight split ``[N, K] -> [3*N, K]`` (or dual ``[6*N, K]``)."""
    pid = tl.program_id(0).to(tl.int64)
    n_i64 = n_rows + tl.zeros((), dtype=tl.int64)
    k_i64 = k_cols + tl.zeros((), dtype=tl.int64)
    nk = n_i64 * k_i64
    sw0 = s_w0_n + tl.zeros((), dtype=tl.int64)
    sw1 = s_w1_n + tl.zeros((), dtype=tl.int64)

    offs = pid * BLOCK_ELEMS + tl.arange(0, BLOCK_ELEMS).to(tl.int64)
    mask = offs < nk
    row = offs // k_i64
    col = offs - row * k_i64

    w0 = tl.load(w0_ptr + row * sw0 + col, mask=mask, other=0.0).to(tl.float32)
    w0_hi = w0.to(tl.bfloat16)
    r0_1 = w0 - w0_hi.to(tl.float32)
    w0_mid = r0_1.to(tl.bfloat16)
    r0_2 = r0_1 - w0_mid.to(tl.float32)
    w0_lo = r0_2.to(tl.bfloat16)
    tl.store(out_ptr + offs, w0_hi, mask=mask)
    tl.store(out_ptr + nk + offs, w0_mid, mask=mask)
    tl.store(out_ptr + 2 * nk + offs, w0_lo, mask=mask)

    if DUAL:
        w1 = tl.load(w1_ptr + row * sw1 + col, mask=mask, other=0.0).to(tl.float32)
        w1_hi = w1.to(tl.bfloat16)
        r1_1 = w1 - w1_hi.to(tl.float32)
        w1_mid = r1_1.to(tl.bfloat16)
        r1_2 = r1_1 - w1_mid.to(tl.float32)
        w1_lo = r1_2.to(tl.bfloat16)
        tl.store(out_ptr + 3 * nk + offs, w1_hi, mask=mask)
        tl.store(out_ptr + 4 * nk + offs, w1_mid, mask=mask)
        tl.store(out_ptr + 5 * nk + offs, w1_lo, mask=mask)


@triton.jit(do_not_specialize=["m_rows"])
def _dsv41_fold_bf16x3_kernel(
    src_ptr,
    out0_ptr,
    out1_ptr,
    m_rows,
    n_cols,
    DUAL: tl.constexpr,
    BLOCK_N: tl.constexpr,
) -> None:
    """Exact fixed-order FP32 fold ``((y_hi + y_mid) + y_lo)`` for SM100 tcgen05 bf16x3."""
    row = tl.program_id(0).to(tl.int64)
    m_i64 = m_rows + tl.zeros((), dtype=tl.int64)
    if row >= m_i64:
        return
    n_i64 = n_cols + tl.zeros((), dtype=tl.int64)
    nb = tl.program_id(1).to(tl.int64)
    col = nb * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
    mask = col < n_i64

    stride_src = (6 * n_i64) if DUAL else (3 * n_i64)
    base_src = row * stride_src
    y0_hi = tl.load(src_ptr + base_src + col, mask=mask, other=0.0)
    y0_mid = tl.load(src_ptr + base_src + n_i64 + col, mask=mask, other=0.0)
    y0_lo = tl.load(src_ptr + base_src + 2 * n_i64 + col, mask=mask, other=0.0)
    y0 = (y0_hi + y0_mid) + y0_lo
    tl.store(out0_ptr + row * n_i64 + col, y0.to(out0_ptr.dtype.element_ty), mask=mask)

    if DUAL:
        y1_hi = tl.load(src_ptr + base_src + 3 * n_i64 + col, mask=mask, other=0.0)
        y1_mid = tl.load(src_ptr + base_src + 4 * n_i64 + col, mask=mask, other=0.0)
        y1_lo = tl.load(src_ptr + base_src + 5 * n_i64 + col, mask=mask, other=0.0)
        y1 = (y1_hi + y1_mid) + y1_lo
        tl.store(out1_ptr + row * n_i64 + col, y1.to(out1_ptr.dtype.element_ty), mask=mask)


def _can_use_sm100_tcgen05_linear(
    device: torch.device,
    x_dtype: torch.dtype,
    w_dtype: torch.dtype,
    n: int,
    k: int,
) -> bool:
    return (
        _HAS_SM100_LINEAR
        and _run_sm100_f32_into is not None
        and device.type == "cuda"
        and is_sm100(device)
        and x_dtype is torch.bfloat16
        and w_dtype in (torch.bfloat16, torch.float32)
        and k >= 64
        and (k % 64) == 0
        and n >= 64
        and (n % 64) == 0
    )


def _select_sm100_f32_spec(m: int, n_eff: int) -> tuple[Any, tuple[Any, ...]]:
    """Select tile spec strictly by (M, N_eff); all share tile_k=64 single-K-chain 0-ULP."""
    if m > 1536 and (n_eff % 256) == 0 and "Q_256x256_k64_c21_np_s5e2" in _SM100_QUACK_SPECS:
        return (
            _SM100_QUACK_SPECS["Q_256x256_k64_c21_np_s5e2"],
            ("dsv41_comp_sm100_f32_v1", "Q_256x256_k64_c21_np_s5e2"),
        )
    if m > 192 and (n_eff % 128) == 0 and "LT_128x128_k64_c21_e64_es2_t8_xLwF" in _SM100_LEAN_SPECS:
        return (
            _SM100_LEAN_SPECS["LT_128x128_k64_c21_e64_es2_t8_xLwF"],
            ("dsv41_comp_sm100_f32_v1", "LT_128x128_k64_c21_e64_es2_t8_xLwF"),
        )
    return (
        _SM100_LEAN_SPECS["L_64x64_k64_c11_occ2_s6"],
        ("dsv41_comp_sm100_f32_v1", "L_64x64_k64_c11_occ2_s6"),
    )


def _dsv41_compressor_dual_linear(
    x_2d: torch.Tensor,
    wkv: torch.Tensor,
    wgate: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """0-ULP dual ``(x @ wkv.T, x @ wgate.T)`` in FP32, fused into 1 SM100 tcgen05 GEMM."""
    m, k = int(x_2d.shape[0]), int(x_2d.shape[1])
    n = int(wkv.shape[0])
    if (
        m > 0
        and n > 0
        and int(wgate.shape[0]) == n
        and int(wgate.shape[1]) == k
        and wkv.dtype is wgate.dtype
        and _can_use_sm100_tcgen05_linear(x_2d.device, x_2d.dtype, wkv.dtype, n, k)
    ):
        x_c = x_2d if x_2d.is_contiguous() else x_2d.contiguous()
        w0_c = wkv if wkv.is_contiguous() else wkv.contiguous()
        w1_c = wgate if wgate.is_contiguous() else wgate.contiguous()
        assert _run_sm100_f32_into is not None
        if wkv.dtype is torch.bfloat16:
            w_cat = torch.cat([w0_c, w1_c], dim=0)
            out_cat = torch.empty((m, 2 * n), device=x_c.device, dtype=torch.float32)
            spec, aot_key = _select_sm100_f32_spec(m, 2 * n)
            _run_sm100_f32_into(x_c, w_cat, out_cat, spec=spec, aot_key_parts=aot_key)
            return out_cat[:, :n].contiguous(), out_cat[:, n:].contiguous()

        # FP32 weights -> single-launch lossless [6*N, K] bf16x3 split + 1 tcgen05 GEMM + 1 fold!
        w_stacked = torch.empty((6 * n, k), device=x_c.device, dtype=torch.bfloat16)
        block_elems = 1024
        with torch.cuda.device(x_c.device):
            _dsv41_split_bf16x3_kernel[(triton.cdiv(n * k, block_elems),)](
                w0_c,
                w1_c,
                w_stacked,
                n,
                k,
                w0_c.stride(0),
                w1_c.stride(0),
                DUAL=True,
                BLOCK_ELEMS=block_elems,
                num_warps=4,
            )
            out_stacked = torch.empty((m, 6 * n), device=x_c.device, dtype=torch.float32)
            spec, aot_key = _select_sm100_f32_spec(m, 6 * n)
            _run_sm100_f32_into(x_c, w_stacked, out_stacked, spec=spec, aot_key_parts=aot_key)
            kv_out = torch.empty((m, n), device=x_c.device, dtype=torch.float32)
            sc_out = torch.empty((m, n), device=x_c.device, dtype=torch.float32)
            block_n = min(512, max(64, _next_pow2(n)))
            _dsv41_fold_bf16x3_kernel[(m, triton.cdiv(n, block_n))](
                out_stacked,
                kv_out,
                sc_out,
                m,
                n,
                DUAL=True,
                BLOCK_N=block_n,
                num_warps=4,
                enable_fp_fusion=False,
            )
        return kv_out, sc_out

    return (
        dsv41_compressor_linear(x_2d, wkv, out_dtype=torch.float32),
        dsv41_compressor_linear(x_2d, wgate, out_dtype=torch.float32),
    )


def dsv41_compressor_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """0-ULP batch-invariant compressor linear ``x @ weight.T``.

    On SM100 (B200) for aligned ``K % 64 == 0, N % 64 == 0`` BF16 inputs, dispatches
    single-K-chain ``tcgen05`` BF16->FP32 GEMM (with lossless ``bf16x3`` decomposition
    for FP32 weights), guaranteeing exact ``0-ULP`` parity across ``M=1..512K`` and
    between ``BF16 x BF16`` and ``BF16 x FP32`` (when weights are BF16-valued).
    Falls back cleanly to exact fixed-``CHUNK_K=640`` Triton off-SM100, for unaligned
    shapes, or for ``FP32 x FP32``.
    """
    if x.ndim < 2 or weight.ndim != 2:
        raise ValueError(
            f"dsv41_compressor_linear requires x.ndim >= 2 and 2D weight, got "
            f"x={tuple(x.shape)} weight={tuple(weight.shape)}"
        )
    orig_shape = x.shape
    k = int(x.shape[-1])
    n, w_k = int(weight.shape[0]), int(weight.shape[1])
    if k != w_k:
        raise ValueError(f"dsv41_compressor_linear K mismatch: x={k}, weight={w_k}")
    if x.device != weight.device:
        raise ValueError("x and weight must reside on the same device")
    if x.dtype not in (torch.bfloat16, torch.float32) or weight.dtype not in (
        torch.bfloat16,
        torch.float32,
    ):
        raise ValueError(
            f"dsv41_compressor_linear requires BF16 or FP32 inputs, got {x.dtype} and {weight.dtype}"
        )
    if out_dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(f"out_dtype must be bfloat16 or float32, got {out_dtype}")

    x_2d = x.reshape(-1, k)
    m = int(x_2d.shape[0])
    out_shape = (*orig_shape[:-1], n)
    if m == 0 or n == 0:
        return torch.empty(out_shape, device=x.device, dtype=out_dtype)
    if k == 0:
        return torch.zeros(out_shape, device=x.device, dtype=out_dtype)

    if not x.is_cuda:
        # CPU exact chunked reference matching fixed CHUNK_K reduction order
        x_f = x_2d.to(torch.float32)
        w_f = weight.to(torch.float32)
        chunk_k = DSV41_COMPRESSOR_CHUNK_K
        acc = torch.zeros((m, n), dtype=torch.float32, device=x.device)
        for k0 in range(0, k, chunk_k):
            k1 = min(k, k0 + chunk_k)
            acc = acc + torch.matmul(x_f[:, k0:k1], w_f[:, k0:k1].transpose(0, 1))
        return acc.to(out_dtype).reshape(out_shape)

    if _can_use_sm100_tcgen05_linear(x_2d.device, x_2d.dtype, weight.dtype, n, k):
        assert _run_sm100_f32_into is not None
        x_c = x_2d if x_2d.is_contiguous() else x_2d.contiguous()
        w_c = weight if weight.is_contiguous() else weight.contiguous()
        if w_c.dtype is torch.bfloat16:
            out_f32 = torch.empty((m, n), device=x_c.device, dtype=torch.float32)
            spec, aot_key = _select_sm100_f32_spec(m, n)
            _run_sm100_f32_into(x_c, w_c, out_f32, spec=spec, aot_key_parts=aot_key)
            res = out_f32 if out_dtype is torch.float32 else out_f32.to(out_dtype)
            return res.reshape(out_shape)

        # FP32 weight -> lossless [3*N, K] bf16x3 + single SM100 tcgen05 GEMM + exact FP32 fold
        w_stacked = torch.empty((3 * n, k), device=x_c.device, dtype=torch.bfloat16)
        block_elems = 1024
        with torch.cuda.device(x_c.device):
            _dsv41_split_bf16x3_kernel[(triton.cdiv(n * k, block_elems),)](
                w_c,
                w_c,
                w_stacked,
                n,
                k,
                w_c.stride(0),
                w_c.stride(0),
                DUAL=False,
                BLOCK_ELEMS=block_elems,
                num_warps=4,
            )
            out_stacked = torch.empty((m, 3 * n), device=x_c.device, dtype=torch.float32)
            spec, aot_key = _select_sm100_f32_spec(m, 3 * n)
            _run_sm100_f32_into(x_c, w_stacked, out_stacked, spec=spec, aot_key_parts=aot_key)
            out_res = torch.empty((m, n), device=x_c.device, dtype=out_dtype)
            dummy_out = get_dummy_out_buf(x_c.device, out_dtype)
            block_n = min(512, max(64, _next_pow2(n)))
            _dsv41_fold_bf16x3_kernel[(m, triton.cdiv(n, block_n))](
                out_stacked,
                out_res,
                dummy_out,
                m,
                n,
                DUAL=False,
                BLOCK_N=block_n,
                num_warps=4,
                enable_fp_fusion=False,
            )
        return out_res.reshape(out_shape)

    x_buf = x_2d if x_2d.stride(1) == 1 else x_2d.contiguous()
    w_buf = weight if weight.stride(1) == 1 else weight.contiguous()
    if x_buf.dtype is torch.bfloat16 and w_buf.dtype is torch.bfloat16:
        gemm_mode = 0
    elif x_buf.dtype is torch.bfloat16 and w_buf.dtype is torch.float32:
        gemm_mode = 1
    else:
        gemm_mode = 2
        if x_buf.dtype is not torch.float32:
            x_buf = x_buf.to(torch.float32)
        if w_buf.dtype is not torch.float32:
            w_buf = w_buf.to(torch.float32)

    chunk_k = DSV41_COMPRESSOR_CHUNK_K
    num_splits = triton.cdiv(k, chunk_k)
    out = torch.empty((m, n), device=x_buf.device, dtype=out_dtype)

    with torch.cuda.device(x_buf.device):
        bk = 32 if gemm_mode == 2 else 64
        if num_splits > 1 and m <= 384:
            bm = 64 if gemm_mode == 2 else (16 if m <= 64 else 32)
            bn = 32 if gemm_mode == 2 else min(32, max(16, _next_pow2(n)))
            stages = 3 if (gemm_mode == 2 or m > 64) else 4
            partial = torch.empty((num_splits, m, n), device=x_buf.device, dtype=torch.float32)
            fp32_splitk_linear_kernel[(triton.cdiv(m, bm), triton.cdiv(n, bn), num_splits)](
                x_buf,
                w_buf,
                partial,
                m,
                x_buf.stride(0),
                x_buf.stride(1),
                w_buf.stride(0),
                w_buf.stride(1),
                N=n,
                K=k,
                BM=bm,
                BN=bn,
                BK=bk,
                CHUNK_K=chunk_k,
                GEMM_MODE=gemm_mode,
                num_warps=4,
                num_stages=stages,
                enable_fp_fusion=False,
            )
            block_elems = 256
            fp32_splitk_fold_splits_kernel[(triton.cdiv(m * n, block_elems),)](
                partial,
                out,
                m,
                N=n,
                NUM_SPLITS=num_splits,
                BLOCK_ELEMS=block_elems,
                num_warps=4,
                num_stages=1,
                enable_fp_fusion=False,
            )
        else:
            bm = 64
            bn = 32 if (gemm_mode == 2 and m <= 1536) else 64
            fp32_serial_linear_kernel[(triton.cdiv(m, bm), triton.cdiv(n, bn))](
                x_buf,
                w_buf,
                out,
                m,
                x_buf.stride(0),
                x_buf.stride(1),
                w_buf.stride(0),
                w_buf.stride(1),
                N=n,
                K=k,
                BM=bm,
                BN=bn,
                BK=bk,
                CHUNK_K=chunk_k,
                NUM_SPLITS=num_splits,
                GEMM_MODE=gemm_mode,
                num_warps=4,
                num_stages=3,
                enable_fp_fusion=False,
            )
    return out.reshape(out_shape)


# ============================================================================
# 3. Fused Softmax-Gated KV Pooling (Packed Sequences + Streaming + Backward)
# ============================================================================


@triton.jit
def _pool_pair_fp32(kv0, kv1, s0, s1):
    """Exact 0-ULP FP32 ratio=2 softmax pooling shared by train, prefill, and decode."""
    m = tl.maximum(s0, s1)
    e0 = tl.exp(s0 - m)
    e1 = tl.exp(s1 - m)
    denom = e0 + e1
    p0 = tl.div_rn(e0, denom)
    p1 = tl.div_rn(e1, denom)
    return tl_mul_rn(kv0, p0) + tl_mul_rn(kv1, p1)


@triton.jit(do_not_specialize=["num_groups", "total_tokens"])
def _dsv41_pool_softmax_fwd_kernel(
    kv_ptr,
    score_ptr,
    group_starts_ptr,
    out_ptr,
    num_groups,
    total_tokens,
    d_dim,
    s_kv_t,
    s_sc_t,
    s_out_g,
    RATIO: tl.constexpr,
    BLOCK_D: tl.constexpr,
) -> None:
    """Fused 0-ULP packed-sequence softmax-gated pooling ``[T, D] -> [G, D]``."""
    g = tl.program_id(0).to(tl.int64)
    g_n = num_groups + tl.zeros((), dtype=tl.int64)
    if g >= g_n:
        return
    tot_i64 = total_tokens + tl.zeros((), dtype=tl.int64)
    d_i64 = d_dim + tl.zeros((), dtype=tl.int64)
    skt = s_kv_t + tl.zeros((), dtype=tl.int64)
    sst = s_sc_t + tl.zeros((), dtype=tl.int64)
    sog = s_out_g + tl.zeros((), dtype=tl.int64)

    t0 = tl.load(group_starts_ptr + g).to(tl.int64)
    in_bounds = (t0 >= 0) & (t0 + (RATIO - 1) < tot_i64)
    tl.device_assert(in_bounds, "dsv41_pool_softmax_fwd: group_token_starts out of bounds")
    max_t0 = tl.maximum(tot_i64 - RATIO, 0)
    safe_t0 = tl.minimum(tl.maximum(t0, 0), max_t0)

    d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
    d_mask = (d_offs < d_i64) & in_bounds

    if RATIO == 2:
        kv0 = tl.load(kv_ptr + safe_t0 * skt + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        kv1 = tl.load(kv_ptr + (safe_t0 + 1) * skt + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        s0 = tl.load(score_ptr + safe_t0 * sst + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        s1 = tl.load(score_ptr + (safe_t0 + 1) * sst + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        pooled = _pool_pair_fp32(kv0, kv1, s0, s1)
    else:
        m = tl.full((BLOCK_D,), float("-inf"), dtype=tl.float32)
        for k in tl.static_range(RATIO):
            sk = tl.load(score_ptr + (safe_t0 + k) * sst + d_offs, mask=d_mask, other=0.0).to(
                tl.float32
            )
            m = tl.maximum(m, sk)
        denom = tl.zeros((BLOCK_D,), dtype=tl.float32)
        for k in tl.static_range(RATIO):
            sk = tl.load(score_ptr + (safe_t0 + k) * sst + d_offs, mask=d_mask, other=0.0).to(
                tl.float32
            )
            denom = denom + tl.exp(sk - m)
        pooled = tl.zeros((BLOCK_D,), dtype=tl.float32)
        for k in tl.static_range(RATIO):
            kvk = tl.load(kv_ptr + (safe_t0 + k) * skt + d_offs, mask=d_mask, other=0.0).to(
                tl.float32
            )
            sk = tl.load(score_ptr + (safe_t0 + k) * sst + d_offs, mask=d_mask, other=0.0).to(
                tl.float32
            )
            pk = tl.div_rn(tl.exp(sk - m), denom)
            pooled = pooled + tl_mul_rn(kvk, pk)

    tl.store(
        out_ptr + g * sog + d_offs,
        pooled.to(out_ptr.dtype.element_ty),
        mask=d_offs < d_i64,
    )


@triton.jit(do_not_specialize=["num_groups", "total_tokens"])
def _dsv41_pool_softmax_bwd_kernel(
    kv_ptr,
    score_ptr,
    group_starts_ptr,
    grad_out_ptr,
    d_kv_ptr,
    d_score_ptr,
    num_groups,
    total_tokens,
    d_dim,
    s_kv_t,
    s_sc_t,
    s_gy_g,
    s_dkv_t,
    s_dsc_t,
    RATIO: tl.constexpr,
    BLOCK_D: tl.constexpr,
    NEED_DKV: tl.constexpr,
    NEED_DSCORE: tl.constexpr,
) -> None:
    """Exact atomic-free backward for packed-sequence softmax-gated pooling."""
    g = tl.program_id(0).to(tl.int64)
    g_n = num_groups + tl.zeros((), dtype=tl.int64)
    if g >= g_n:
        return
    tot_i64 = total_tokens + tl.zeros((), dtype=tl.int64)
    d_i64 = d_dim + tl.zeros((), dtype=tl.int64)
    skt = s_kv_t + tl.zeros((), dtype=tl.int64)
    sst = s_sc_t + tl.zeros((), dtype=tl.int64)
    sgy = s_gy_g + tl.zeros((), dtype=tl.int64)
    sdkt = s_dkv_t + tl.zeros((), dtype=tl.int64)
    sdst = s_dsc_t + tl.zeros((), dtype=tl.int64)

    t0 = tl.load(group_starts_ptr + g).to(tl.int64)
    in_bounds = (t0 >= 0) & (t0 + (RATIO - 1) < tot_i64)
    tl.device_assert(in_bounds, "dsv41_pool_softmax_bwd: group_token_starts out of bounds")
    max_t0 = tl.maximum(tot_i64 - RATIO, 0)
    safe_t0 = tl.minimum(tl.maximum(t0, 0), max_t0)

    d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
    d_mask = (d_offs < d_i64) & in_bounds
    gy = tl.load(grad_out_ptr + g * sgy + d_offs, mask=d_mask, other=0.0).to(tl.float32)

    if RATIO == 2:
        kv0 = tl.load(kv_ptr + safe_t0 * skt + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        kv1 = tl.load(kv_ptr + (safe_t0 + 1) * skt + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        s0 = tl.load(score_ptr + safe_t0 * sst + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        s1 = tl.load(score_ptr + (safe_t0 + 1) * sst + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        m = tl.maximum(s0, s1)
        e0 = tl.exp(s0 - m)
        e1 = tl.exp(s1 - m)
        denom = e0 + e1
        p0 = tl.div_rn(e0, denom)
        p1 = tl.div_rn(e1, denom)
        y = tl_mul_rn(kv0, p0) + tl_mul_rn(kv1, p1)
        if NEED_DKV:
            tl.store(
                d_kv_ptr + safe_t0 * sdkt + d_offs,
                (gy * p0).to(d_kv_ptr.dtype.element_ty),
                mask=d_mask,
            )
            tl.store(
                d_kv_ptr + (safe_t0 + 1) * sdkt + d_offs,
                (gy * p1).to(d_kv_ptr.dtype.element_ty),
                mask=d_mask,
            )
        if NEED_DSCORE:
            tl.store(
                d_score_ptr + safe_t0 * sdst + d_offs,
                (p0 * gy * (kv0 - y)).to(d_score_ptr.dtype.element_ty),
                mask=d_mask,
            )
            tl.store(
                d_score_ptr + (safe_t0 + 1) * sdst + d_offs,
                (p1 * gy * (kv1 - y)).to(d_score_ptr.dtype.element_ty),
                mask=d_mask,
            )
    else:
        m = tl.full((BLOCK_D,), float("-inf"), dtype=tl.float32)
        for k in tl.static_range(RATIO):
            sk = tl.load(score_ptr + (safe_t0 + k) * sst + d_offs, mask=d_mask, other=0.0).to(
                tl.float32
            )
            m = tl.maximum(m, sk)
        denom = tl.zeros((BLOCK_D,), dtype=tl.float32)
        for k in tl.static_range(RATIO):
            sk = tl.load(score_ptr + (safe_t0 + k) * sst + d_offs, mask=d_mask, other=0.0).to(
                tl.float32
            )
            denom = denom + tl.exp(sk - m)
        y = tl.zeros((BLOCK_D,), dtype=tl.float32)
        for k in tl.static_range(RATIO):
            kvk = tl.load(kv_ptr + (safe_t0 + k) * skt + d_offs, mask=d_mask, other=0.0).to(
                tl.float32
            )
            sk = tl.load(score_ptr + (safe_t0 + k) * sst + d_offs, mask=d_mask, other=0.0).to(
                tl.float32
            )
            pk = tl.div_rn(tl.exp(sk - m), denom)
            y = y + tl_mul_rn(kvk, pk)
        for k in tl.static_range(RATIO):
            kvk = tl.load(kv_ptr + (safe_t0 + k) * skt + d_offs, mask=d_mask, other=0.0).to(
                tl.float32
            )
            sk = tl.load(score_ptr + (safe_t0 + k) * sst + d_offs, mask=d_mask, other=0.0).to(
                tl.float32
            )
            pk = tl.div_rn(tl.exp(sk - m), denom)
            if NEED_DKV:
                tl.store(
                    d_kv_ptr + (safe_t0 + k) * sdkt + d_offs,
                    (gy * pk).to(d_kv_ptr.dtype.element_ty),
                    mask=d_mask,
                )
            if NEED_DSCORE:
                tl.store(
                    d_score_ptr + (safe_t0 + k) * sdst + d_offs,
                    (pk * gy * (kvk - y)).to(d_score_ptr.dtype.element_ty),
                    mask=d_mask,
                )


@triton.jit(do_not_specialize=["batch_size", "max_batch"])
def _dsv41_decode_pool_state_kernel(
    kv_ptr,
    score_ptr,
    kv_state_ptr,
    score_state_ptr,
    start_pos_ptr,
    slot_ids_ptr,
    out_ptr,
    emit_mask_ptr,
    batch_size,
    max_batch,
    d_dim,
    s_kv_b,
    s_sc_b,
    s_st_b,
    s_st_r,
    s_out_b,
    HAS_SLOT_IDS: tl.constexpr,
    RATIO: tl.constexpr,
    BLOCK_D: tl.constexpr,
) -> None:
    """Zero-host-sync CUDA-Graph-safe decode step for partial-group state + softmax pool."""
    b = tl.program_id(0).to(tl.int64)
    bsz_i64 = batch_size + tl.zeros((), dtype=tl.int64)
    if b >= bsz_i64:
        return
    max_b_i64 = max_batch + tl.zeros((), dtype=tl.int64)
    d_i64 = d_dim + tl.zeros((), dtype=tl.int64)
    s_kb = s_kv_b + tl.zeros((), dtype=tl.int64)
    s_sb = s_sc_b + tl.zeros((), dtype=tl.int64)
    s_stb = s_st_b + tl.zeros((), dtype=tl.int64)
    s_str = s_st_r + tl.zeros((), dtype=tl.int64)
    s_ob = s_out_b + tl.zeros((), dtype=tl.int64)

    d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
    d_mask = d_offs < d_i64

    if HAS_SLOT_IDS:
        slot_id = tl.load(slot_ids_ptr + b).to(tl.int64)
    else:
        slot_id = b

    if slot_id < 0:
        tl.store(out_ptr + b * s_ob + d_offs, tl.zeros((BLOCK_D,), dtype=tl.float32).to(out_ptr.dtype.element_ty), mask=d_mask)
        tl.store(emit_mask_ptr + b, 0)
        return

    slot_ok = (slot_id >= 0) & (slot_id < max_b_i64)
    tl.device_assert(slot_ok, "dsv41_decode_pool_state: state_slot_id out of bounds")
    safe_slot = tl.minimum(tl.maximum(slot_id, 0), tl.maximum(max_b_i64 - 1, 0))

    pos = tl.load(start_pos_ptr + b).to(tl.int64)
    tl.device_assert(pos >= 0, "dsv41_decode_pool_state: negative start_position")
    grp_slot = pos % RATIO

    kv_cur = tl.load(kv_ptr + b * s_kb + d_offs, mask=d_mask, other=0.0).to(tl.float32)
    sc_cur = tl.load(score_ptr + b * s_sb + d_offs, mask=d_mask, other=0.0).to(tl.float32)

    st_base = safe_slot * s_stb
    # Write current token into its group slot (matches reference Compressor.kv_state/score_state).
    tl.store(kv_state_ptr + st_base + grp_slot * s_str + d_offs, kv_cur, mask=d_mask & slot_ok)
    tl.store(score_state_ptr + st_base + grp_slot * s_str + d_offs, sc_cur, mask=d_mask & slot_ok)

    if grp_slot == (RATIO - 1):
        if RATIO == 2:
            kv0 = tl.load(kv_state_ptr + st_base + d_offs, mask=d_mask & slot_ok, other=0.0).to(
                tl.float32
            )
            s0 = tl.load(score_state_ptr + st_base + d_offs, mask=d_mask & slot_ok, other=0.0).to(
                tl.float32
            )
            pooled = _pool_pair_fp32(kv0, kv_cur, s0, sc_cur)
        else:
            m = sc_cur
            for k in tl.static_range(RATIO - 1):
                sk = tl.load(
                    score_state_ptr + st_base + k * s_str + d_offs,
                    mask=d_mask & slot_ok,
                    other=0.0,
                ).to(tl.float32)
                m = tl.maximum(m, sk)
            denom = tl.zeros((BLOCK_D,), dtype=tl.float32)
            for k in tl.static_range(RATIO - 1):
                sk = tl.load(
                    score_state_ptr + st_base + k * s_str + d_offs,
                    mask=d_mask & slot_ok,
                    other=0.0,
                ).to(tl.float32)
                denom = denom + tl.exp(sk - m)
            denom = denom + tl.exp(sc_cur - m)
            pooled = tl.zeros((BLOCK_D,), dtype=tl.float32)
            for k in tl.static_range(RATIO - 1):
                kvk = tl.load(
                    kv_state_ptr + st_base + k * s_str + d_offs,
                    mask=d_mask & slot_ok,
                    other=0.0,
                ).to(tl.float32)
                sk = tl.load(
                    score_state_ptr + st_base + k * s_str + d_offs,
                    mask=d_mask & slot_ok,
                    other=0.0,
                ).to(tl.float32)
                pooled = pooled + tl_mul_rn(kvk, tl.div_rn(tl.exp(sk - m), denom))
            pooled = pooled + tl_mul_rn(kv_cur, tl.div_rn(tl.exp(sc_cur - m), denom))
        tl.store(
            out_ptr + b * s_ob + d_offs,
            pooled.to(out_ptr.dtype.element_ty),
            mask=d_mask,
        )
        tl.store(emit_mask_ptr + b, 1)
    else:
        tl.store(
            out_ptr + b * s_ob + d_offs,
            tl.zeros((BLOCK_D,), dtype=tl.float32).to(out_ptr.dtype.element_ty),
            mask=d_mask,
        )
        tl.store(emit_mask_ptr + b, 0)


@triton.jit(do_not_specialize=["num_groups", "total_tokens", "max_batch"])
def _dsv41_chunked_pool_emit_kernel(
    kv_ptr,
    score_ptr,
    kv_state_ptr,
    score_state_ptr,
    grp_req_slot_ptr,
    grp_q_start_ptr,
    grp_prev_rem_ptr,
    grp_local_idx_ptr,
    out_ptr,
    num_groups,
    total_tokens,
    max_batch,
    d_dim,
    s_kv_t,
    s_sc_t,
    s_st_b,
    s_st_r,
    s_out_g,
    RATIO: tl.constexpr,
    BLOCK_D: tl.constexpr,
) -> None:
    """Pass 1 (pure read of state + chunk tokens): emit all completed groups for chunked prefill."""
    g = tl.program_id(0).to(tl.int64)
    g_n = num_groups + tl.zeros((), dtype=tl.int64)
    if g >= g_n:
        return
    tot_i64 = total_tokens + tl.zeros((), dtype=tl.int64)
    max_b_i64 = max_batch + tl.zeros((), dtype=tl.int64)
    d_i64 = d_dim + tl.zeros((), dtype=tl.int64)
    skt = s_kv_t + tl.zeros((), dtype=tl.int64)
    sst = s_sc_t + tl.zeros((), dtype=tl.int64)
    sstb = s_st_b + tl.zeros((), dtype=tl.int64)
    sstr = s_st_r + tl.zeros((), dtype=tl.int64)
    sog = s_out_g + tl.zeros((), dtype=tl.int64)

    slot_id = tl.load(grp_req_slot_ptr + g).to(tl.int64)
    q_start = tl.load(grp_q_start_ptr + g).to(tl.int64)
    prev_rem = tl.load(grp_prev_rem_ptr + g).to(tl.int64)
    g_local = tl.load(grp_local_idx_ptr + g).to(tl.int64)

    slot_ok = (slot_id >= 0) & (slot_id < max_b_i64)
    tl.device_assert(slot_ok, "dsv41_chunked_pool_emit: state slot out of bounds")
    safe_slot = tl.minimum(tl.maximum(slot_id, 0), tl.maximum(max_b_i64 - 1, 0))
    max_tok = tl.maximum(tot_i64 - 1, 0)

    d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
    d_mask = (d_offs < d_i64) & slot_ok

    if RATIO == 2:
        idx0 = g_local * 2
        idx1 = idx0 + 1
        from_st0 = idx0 < prev_rem
        t0 = q_start + idx0 - prev_rem
        t1 = q_start + idx1 - prev_rem
        tl.device_assert(from_st0 | ((t0 >= 0) & (t0 < tot_i64)), "dsv41_chunked_pool_emit: t0 OOB")
        tl.device_assert((t1 >= 0) & (t1 < tot_i64), "dsv41_chunked_pool_emit: t1 OOB")
        safe_t0 = tl.minimum(tl.maximum(t0, 0), max_tok)
        safe_t1 = tl.minimum(tl.maximum(t1, 0), max_tok)
        st_idx0 = tl.minimum(tl.maximum(idx0, 0), RATIO - 1)
        kv0 = tl.where(
            from_st0,
            tl.load(kv_state_ptr + safe_slot * sstb + st_idx0 * sstr + d_offs, mask=d_mask, other=0.0).to(tl.float32),
            tl.load(kv_ptr + safe_t0 * skt + d_offs, mask=d_mask, other=0.0).to(tl.float32),
        )
        s0 = tl.where(
            from_st0,
            tl.load(score_state_ptr + safe_slot * sstb + st_idx0 * sstr + d_offs, mask=d_mask, other=0.0).to(tl.float32),
            tl.load(score_ptr + safe_t0 * sst + d_offs, mask=d_mask, other=0.0).to(tl.float32),
        )
        kv1 = tl.load(kv_ptr + safe_t1 * skt + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        s1 = tl.load(score_ptr + safe_t1 * sst + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        pooled = _pool_pair_fp32(kv0, kv1, s0, s1)
    else:
        m = tl.full((BLOCK_D,), float("-inf"), dtype=tl.float32)
        for k in tl.static_range(RATIO):
            idx_k = g_local * RATIO + k
            from_st = idx_k < prev_rem
            tk = q_start + idx_k - prev_rem
            tl.device_assert(from_st | ((tk >= 0) & (tk < tot_i64)), "dsv41_chunked_pool_emit: tk OOB")
            safe_tk = tl.minimum(tl.maximum(tk, 0), max_tok)
            st_k = tl.minimum(tl.maximum(idx_k, 0), RATIO - 1)
            sk = tl.where(
                from_st,
                tl.load(score_state_ptr + safe_slot * sstb + st_k * sstr + d_offs, mask=d_mask, other=0.0).to(tl.float32),
                tl.load(score_ptr + safe_tk * sst + d_offs, mask=d_mask, other=0.0).to(tl.float32),
            )
            m = tl.maximum(m, sk)
        denom = tl.zeros((BLOCK_D,), dtype=tl.float32)
        for k in tl.static_range(RATIO):
            idx_k = g_local * RATIO + k
            from_st = idx_k < prev_rem
            tk = q_start + idx_k - prev_rem
            safe_tk = tl.minimum(tl.maximum(tk, 0), max_tok)
            st_k = tl.minimum(tl.maximum(idx_k, 0), RATIO - 1)
            sk = tl.where(
                from_st,
                tl.load(score_state_ptr + safe_slot * sstb + st_k * sstr + d_offs, mask=d_mask, other=0.0).to(tl.float32),
                tl.load(score_ptr + safe_tk * sst + d_offs, mask=d_mask, other=0.0).to(tl.float32),
            )
            denom = denom + tl.exp(sk - m)
        pooled = tl.zeros((BLOCK_D,), dtype=tl.float32)
        for k in tl.static_range(RATIO):
            idx_k = g_local * RATIO + k
            from_st = idx_k < prev_rem
            tk = q_start + idx_k - prev_rem
            safe_tk = tl.minimum(tl.maximum(tk, 0), max_tok)
            st_k = tl.minimum(tl.maximum(idx_k, 0), RATIO - 1)
            kvk = tl.where(
                from_st,
                tl.load(kv_state_ptr + safe_slot * sstb + st_k * sstr + d_offs, mask=d_mask, other=0.0).to(tl.float32),
                tl.load(kv_ptr + safe_tk * skt + d_offs, mask=d_mask, other=0.0).to(tl.float32),
            )
            sk = tl.where(
                from_st,
                tl.load(score_state_ptr + safe_slot * sstb + st_k * sstr + d_offs, mask=d_mask, other=0.0).to(tl.float32),
                tl.load(score_ptr + safe_tk * sst + d_offs, mask=d_mask, other=0.0).to(tl.float32),
            )
            pooled = pooled + tl_mul_rn(kvk, tl.div_rn(tl.exp(sk - m), denom))

    tl.store(
        out_ptr + g * sog + d_offs,
        pooled.to(out_ptr.dtype.element_ty),
        mask=d_offs < d_i64,
    )


@triton.jit(do_not_specialize=["batch_size", "total_tokens", "max_batch"])
def _dsv41_chunked_state_write_kernel(
    kv_ptr,
    score_ptr,
    kv_state_ptr,
    score_state_ptr,
    cu_q_ptr,
    start_pos_ptr,
    slot_ids_ptr,
    batch_size,
    total_tokens,
    max_batch,
    d_dim,
    s_kv_t,
    s_sc_t,
    s_st_b,
    s_st_r,
    HAS_SLOT_IDS: tl.constexpr,
    RATIO: tl.constexpr,
    BLOCK_D: tl.constexpr,
) -> None:
    """Pass 2 (separate launch after Pass 1): write trailing partial-group remainders to state."""
    b = tl.program_id(0).to(tl.int64)
    bsz_i64 = batch_size + tl.zeros((), dtype=tl.int64)
    if b >= bsz_i64:
        return
    tot_i64 = total_tokens + tl.zeros((), dtype=tl.int64)
    max_b_i64 = max_batch + tl.zeros((), dtype=tl.int64)
    d_i64 = d_dim + tl.zeros((), dtype=tl.int64)
    skt = s_kv_t + tl.zeros((), dtype=tl.int64)
    sst = s_sc_t + tl.zeros((), dtype=tl.int64)
    sstb = s_st_b + tl.zeros((), dtype=tl.int64)
    sstr = s_st_r + tl.zeros((), dtype=tl.int64)

    slot_id = tl.load(slot_ids_ptr + b).to(tl.int64) if HAS_SLOT_IDS else b
    if slot_id < 0:
        return
    slot_ok = (slot_id >= 0) & (slot_id < max_b_i64)
    tl.device_assert(slot_ok, "dsv41_chunked_state_write: state slot out of bounds")
    safe_slot = tl.minimum(tl.maximum(slot_id, 0), tl.maximum(max_b_i64 - 1, 0))

    q_s = tl.load(cu_q_ptr + b).to(tl.int64)
    q_e = tl.load(cu_q_ptr + b + 1).to(tl.int64)
    chunk_len = q_e - q_s
    if chunk_len <= 0:
        return
    pos0 = tl.load(start_pos_ptr + b).to(tl.int64)
    prev_rem = pos0 % RATIO
    total = prev_rem + chunk_len
    n_emit = total // RATIO
    new_rem = total - n_emit * RATIO
    max_tok = tl.maximum(tot_i64 - 1, 0)

    d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
    d_mask = (d_offs < d_i64) & slot_ok

    for r_i in tl.static_range(RATIO - 1):
        if r_i < new_rem:
            src_idx = n_emit * RATIO + r_i
            if src_idx >= prev_rem:
                tok = q_s + src_idx - prev_rem
                tok_ok = (tok >= 0) & (tok < tot_i64)
                tl.device_assert(tok_ok, "dsv41_chunked_state_write: token index out of bounds")
                safe_tok = tl.minimum(tl.maximum(tok, 0), max_tok)
                kv_v = tl.load(kv_ptr + safe_tok * skt + d_offs, mask=d_mask & tok_ok, other=0.0).to(
                    tl.float32
                )
                sc_v = tl.load(
                    score_ptr + safe_tok * sst + d_offs, mask=d_mask & tok_ok, other=0.0
                ).to(tl.float32)
                tl.store(
                    kv_state_ptr + safe_slot * sstb + r_i * sstr + d_offs,
                    kv_v,
                    mask=d_mask & tok_ok,
                )
                tl.store(
                    score_state_ptr + safe_slot * sstb + r_i * sstr + d_offs,
                    sc_v,
                    mask=d_mask & tok_ok,
                )


def _pool_softmax_torch_fwd(
    kv_tok: torch.Tensor,
    score_tok: torch.Tensor,
    group_token_starts: torch.Tensor,
    ratio: int,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    g_count = int(group_token_starts.shape[0])
    d_dim = int(kv_tok.shape[1])
    if g_count == 0:
        return torch.empty((0, d_dim), device=kv_tok.device, dtype=out_dtype)
    offsets = torch.arange(ratio, device=kv_tok.device, dtype=torch.int64)
    idx = group_token_starts.to(torch.int64)[:, None] + offsets[None, :]
    kv_g = kv_tok.to(torch.float32)[idx]  # [G, ratio, D]
    sc_g = score_tok.to(torch.float32)[idx]  # [G, ratio, D]
    m = sc_g.amax(dim=1, keepdim=True)
    e = torch.exp(sc_g - m)
    p = e / e.sum(dim=1, keepdim=True)
    pooled = (kv_g * p).sum(dim=1)
    return pooled.to(out_dtype)


def _pool_softmax_torch_bwd(
    kv_tok: torch.Tensor,
    score_tok: torch.Tensor,
    group_token_starts: torch.Tensor,
    grad_out: torch.Tensor,
    ratio: int,
    need_dkv: bool,
    need_dscore: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    total_tokens, d_dim = int(kv_tok.shape[0]), int(kv_tok.shape[1])
    g_count = int(group_token_starts.shape[0])
    d_kv = torch.zeros((total_tokens, d_dim), device=kv_tok.device, dtype=torch.float32) if need_dkv else None
    d_sc = (
        torch.zeros((total_tokens, d_dim), device=score_tok.device, dtype=torch.float32)
        if need_dscore
        else None
    )
    if g_count == 0:
        return d_kv, d_sc
    offsets = torch.arange(ratio, device=kv_tok.device, dtype=torch.int64)
    idx = group_token_starts.to(torch.int64)[:, None] + offsets[None, :]
    kv_g = kv_tok.to(torch.float32)[idx]
    sc_g = score_tok.to(torch.float32)[idx]
    m = sc_g.amax(dim=1, keepdim=True)
    e = torch.exp(sc_g - m)
    p = e / e.sum(dim=1, keepdim=True)
    y = (kv_g * p).sum(dim=1, keepdim=True)
    gy = grad_out.reshape(g_count, d_dim).to(torch.float32)[:, None, :]
    flat_idx = idx.reshape(-1)
    if d_kv is not None:
        d_kv.index_copy_(0, flat_idx, (gy * p).reshape(-1, d_dim))
    if d_sc is not None:
        d_sc.index_copy_(0, flat_idx, (p * gy * (kv_g - y)).reshape(-1, d_dim))
    return d_kv, d_sc


class _Dsv41PoolSoftmaxFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        kv_tok: torch.Tensor,
        score_tok: torch.Tensor,
        group_token_starts: torch.Tensor,
        ratio: int,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        g_count = int(group_token_starts.shape[0])
        total_tokens, d_dim = int(kv_tok.shape[0]), int(kv_tok.shape[1])
        ctx.ratio = int(ratio)
        ctx.save_for_backward(kv_tok, score_tok, group_token_starts)

        if g_count == 0:
            return torch.empty((0, d_dim), device=kv_tok.device, dtype=out_dtype)
        if not kv_tok.is_cuda:
            return _pool_softmax_torch_fwd(kv_tok, score_tok, group_token_starts, ratio, out_dtype)

        kv_c = kv_tok if kv_tok.stride(1) == 1 else kv_tok.contiguous()
        sc_c = score_tok if score_tok.stride(1) == 1 else score_tok.contiguous()
        gs_c = group_token_starts.contiguous()
        out = torch.empty((g_count, d_dim), device=kv_tok.device, dtype=out_dtype)
        block_d = max(16, _next_pow2(d_dim))
        with torch.cuda.device(kv_tok.device):
            _dsv41_pool_softmax_fwd_kernel[(g_count,)](
                kv_c,
                sc_c,
                gs_c,
                out,
                g_count,
                total_tokens,
                d_dim,
                kv_c.stride(0),
                sc_c.stride(0),
                out.stride(0),
                RATIO=int(ratio),
                BLOCK_D=block_d,
                num_warps=4,
                enable_fp_fusion=False,
            )
        return out

    @staticmethod
    def backward(
        ctx: Any,
        grad_output: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, None, None, None]:
        need_dkv = bool(ctx.needs_input_grad[0])
        need_dsc = bool(ctx.needs_input_grad[1])
        if not (need_dkv or need_dsc):
            return None, None, None, None, None

        kv_tok, score_tok, group_token_starts = ctx.saved_tensors
        ratio = int(ctx.ratio)
        g_count = int(group_token_starts.shape[0])
        total_tokens, d_dim = int(kv_tok.shape[0]), int(kv_tok.shape[1])

        if not kv_tok.is_cuda:
            d_kv, d_sc = _pool_softmax_torch_bwd(
                kv_tok, score_tok, group_token_starts, grad_output, ratio, need_dkv, need_dsc
            )
            if d_kv is not None and d_kv.dtype != kv_tok.dtype:
                d_kv = d_kv.to(kv_tok.dtype)
            if d_sc is not None and d_sc.dtype != score_tok.dtype:
                d_sc = d_sc.to(score_tok.dtype)
            return d_kv, d_sc, None, None, None

        d_kv = (
            torch.zeros((total_tokens, d_dim), device=kv_tok.device, dtype=torch.float32)
            if need_dkv
            else None
        )
        d_sc = (
            torch.zeros((total_tokens, d_dim), device=score_tok.device, dtype=torch.float32)
            if need_dsc
            else None
        )
        if g_count > 0:
            kv_c = kv_tok if kv_tok.stride(1) == 1 else kv_tok.contiguous()
            sc_c = score_tok if score_tok.stride(1) == 1 else score_tok.contiguous()
            gs_c = group_token_starts.contiguous()
            gy_c = grad_output.reshape(g_count, d_dim)
            if gy_c.stride(1) != 1:
                gy_c = gy_c.contiguous()
            dkv_arg = d_kv if d_kv is not None else get_dummy_out_buf(kv_tok.device, torch.float32)
            dsc_arg = d_sc if d_sc is not None else get_dummy_out_buf(kv_tok.device, torch.float32)
            block_d = max(16, _next_pow2(d_dim))
            with torch.cuda.device(kv_tok.device):
                _dsv41_pool_softmax_bwd_kernel[(g_count,)](
                    kv_c,
                    sc_c,
                    gs_c,
                    gy_c,
                    dkv_arg,
                    dsc_arg,
                    g_count,
                    total_tokens,
                    d_dim,
                    kv_c.stride(0),
                    sc_c.stride(0),
                    gy_c.stride(0),
                    d_kv.stride(0) if d_kv is not None else 0,
                    d_sc.stride(0) if d_sc is not None else 0,
                    RATIO=ratio,
                    BLOCK_D=block_d,
                    NEED_DKV=need_dkv,
                    NEED_DSCORE=need_dsc,
                    num_warps=4,
                    enable_fp_fusion=False,
                )
        if d_kv is not None and d_kv.dtype != kv_tok.dtype:
            d_kv = d_kv.to(kv_tok.dtype)
        if d_sc is not None and d_sc.dtype != score_tok.dtype:
            d_sc = d_sc.to(score_tok.dtype)
        return d_kv, d_sc, None, None, None


def dsv41_compressor_pool_softmax(
    kv_tok: torch.Tensor,
    score_tok: torch.Tensor,
    group_token_starts: torch.Tensor,
    *,
    ratio: int = 2,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """0-ULP packed-sequence FP32 softmax-gated pooling with exact autograd backward.

    Args:
        kv_tok: ``[T, D]`` FP32 (or BF16) pre-pooled KV projection outputs.
        score_tok: ``[T, D]`` FP32 (or BF16) pre-pooled gate scores.
        group_token_starts: 1D ``[G]`` int32/int64 index of the first token of each
            complete ``ratio``-token group (respecting packed sequence boundaries).
        ratio: Compression ratio (``2`` for DeepSeek-V4.1 layers 2, 8, 14).
        out_dtype: Output dtype (default ``torch.bfloat16`` before RMSNorm).
    """
    if kv_tok.ndim != 2 or score_tok.ndim != 2 or kv_tok.shape != score_tok.shape:
        raise ValueError(
            f"kv_tok and score_tok must be matching 2D [T, D], got {tuple(kv_tok.shape)} and {tuple(score_tok.shape)}"
        )
    if group_token_starts.ndim != 1 or group_token_starts.device != kv_tok.device:
        raise ValueError("group_token_starts must be 1D on kv_tok.device")
    if int(ratio) < 2:
        raise ValueError(f"dsv41_compressor_pool_softmax requires ratio >= 2, got {ratio}")
    return _Dsv41PoolSoftmaxFn.apply(kv_tok, score_tok, group_token_starts, int(ratio), out_dtype)


# ============================================================================
# 4. Compressor RMSNorm Wrapper (SM100 Shared Core + Exact Autograd)
# ============================================================================


class _Dsv41CompressorRmsNormFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        ctx.eps = float(eps)
        ctx.save_for_backward(x, weight)
        width = int(x.shape[-1])
        if (
            x.is_cuda
            and is_sm100(x.device)
            and x.dtype is torch.bfloat16
            and width in SM100_RMS_NORM_WIDTHS
        ):
            return sm100_rms_norm_forward(
                x,
                weight,
                eps=float(eps),
                zero_centered=False,
                use_rsqrt=True,
                use_gemma_sum=True,
            )
        xf = x.to(torch.float32)
        var = xf.square().mean(dim=-1, keepdim=True)
        out = (xf * torch.rsqrt(var + float(eps)) * weight.to(torch.float32)).to(x.dtype)
        return out

    @staticmethod
    def backward(
        ctx: Any,
        grad_output: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, None]:
        x, weight = ctx.saved_tensors
        need_dx = bool(ctx.needs_input_grad[0])
        need_dw = bool(ctx.needs_input_grad[1])
        if not (need_dx or need_dw):
            return None, None, None
        width = int(x.shape[-1])
        grad_reshaped = grad_output.reshape(x.shape)
        if (
            x.is_cuda
            and is_sm100(x.device)
            and x.dtype is torch.bfloat16
            and grad_reshaped.dtype is torch.bfloat16
            and width in SM100_RMS_NORM_WIDTHS
        ):
            dx, dw = sm100_rms_norm_backward(
                x,
                grad_reshaped,
                weight,
                float(ctx.eps),
                needs_input_grad=need_dx,
                needs_weight_grad=need_dw,
                zero_centered=False,
            )
            return dx, dw, None

        xf = x.reshape(-1, width).to(torch.float32)
        gf = grad_reshaped.reshape(-1, width).to(torch.float32)
        wf = weight.to(torch.float32)
        r = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + float(ctx.eps))
        dx = None
        if need_dx:
            u = gf * wf[None, :]
            proj = (u * xf).mean(dim=-1, keepdim=True)
            dx = (r * (u - xf * (r * r) * proj)).to(x.dtype).reshape(x.shape)
        dw = None
        if need_dw:
            dw = (gf * (xf * r)).sum(dim=0).to(weight.dtype)
        return dx, dw, None


def dsv41_compressor_rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = DSV41_NORM_EPS,
) -> torch.Tensor:
    """0-ULP RMSNorm for DeepSeek-V4.1 compressor (``D=512, eps=1e-20``) with autograd."""
    if torch.is_grad_enabled() and (x.requires_grad or weight.requires_grad):
        return _Dsv41CompressorRmsNormFn.apply(x, weight, float(eps))
    width = int(x.shape[-1])
    if (
        x.is_cuda
        and is_sm100(x.device)
        and x.dtype is torch.bfloat16
        and width in SM100_RMS_NORM_WIDTHS
    ):
        return sm100_rms_norm_forward(
            x,
            weight,
            eps=float(eps),
            zero_centered=False,
            use_rsqrt=True,
            use_gemma_sum=True,
        )
    xf = x.to(torch.float32)
    var = xf.square().mean(dim=-1, keepdim=True)
    return (xf * torch.rsqrt(var + float(eps)) * weight.to(torch.float32)).to(x.dtype)


# ============================================================================
# 5. Packed-Sequence Plan Builder & End-to-End Compressor Entrypoints
# ============================================================================


class _Dsv41CompressorLinearFn(torch.autograd.Function):
    """Autograd bridge for 0-ULP fixed-K compressor linear (exact FP32/BF16 backward)."""

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        weight: torch.Tensor,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        ctx.save_for_backward(x, weight)
        return dsv41_compressor_linear(x, weight, out_dtype=out_dtype)

    @staticmethod
    def backward(
        ctx: Any,
        grad_output: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, None]:
        need_dx = bool(ctx.needs_input_grad[0])
        need_dw = bool(ctx.needs_input_grad[1])
        if not (need_dx or need_dw):
            return None, None, None
        x, weight = ctx.saved_tensors
        k = int(x.shape[-1])
        n = int(weight.shape[0])
        x_2d = x.reshape(-1, k)
        g_2d = grad_output.reshape(-1, n)
        dx = None
        if need_dx:
            if g_2d.dtype is torch.float32 or weight.dtype is torch.float32:
                dx = torch.matmul(g_2d.to(torch.float32), weight.to(torch.float32)).to(x.dtype)
            else:
                dx = torch.matmul(g_2d, weight.to(g_2d.dtype)).to(x.dtype)
            dx = dx.reshape(x.shape)
        dw = None
        if need_dw:
            if g_2d.dtype is torch.float32 or weight.dtype is torch.float32:
                dw = torch.matmul(
                    g_2d.to(torch.float32).transpose(0, 1), x_2d.to(torch.float32)
                ).to(weight.dtype)
            else:
                dw = torch.matmul(g_2d.transpose(0, 1), x_2d.to(g_2d.dtype)).to(weight.dtype)
        return dx, dw, None


class _Dsv41CompressorDualLinearFn(torch.autograd.Function):
    """Autograd bridge for fused 0-ULP dual ``(wkv, wgate)`` compressor linear."""

    @staticmethod
    def forward(
        ctx: Any,
        x_2d: torch.Tensor,
        wkv: torch.Tensor,
        wgate: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ctx.save_for_backward(x_2d, wkv, wgate)
        return _dsv41_compressor_dual_linear(x_2d, wkv, wgate)

    @staticmethod
    def backward(
        ctx: Any,
        grad_kv: torch.Tensor,
        grad_sc: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        need_dx = bool(ctx.needs_input_grad[0])
        need_dw0 = bool(ctx.needs_input_grad[1])
        need_dw1 = bool(ctx.needs_input_grad[2])
        if not (need_dx or need_dw0 or need_dw1):
            return None, None, None
        x_2d, wkv, wgate = ctx.saved_tensors
        n = int(wkv.shape[0])
        g0 = grad_kv.reshape(-1, n).to(torch.float32)
        g1 = grad_sc.reshape(-1, n).to(torch.float32)
        dx = None
        if need_dx:
            dx = (
                torch.matmul(g0, wkv.to(torch.float32)) + torch.matmul(g1, wgate.to(torch.float32))
            ).to(x_2d.dtype)
        dw0 = (
            torch.matmul(g0.transpose(0, 1), x_2d.to(torch.float32)).to(wkv.dtype)
            if need_dw0
            else None
        )
        dw1 = (
            torch.matmul(g1.transpose(0, 1), x_2d.to(torch.float32)).to(wgate.dtype)
            if need_dw1
            else None
        )
        return dx, dw0, dw1


def _compressor_dual_linear_autograd(
    x_2d: torch.Tensor,
    wkv: torch.Tensor,
    wgate: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if torch.is_grad_enabled() and (x_2d.requires_grad or wkv.requires_grad or wgate.requires_grad):
        return _Dsv41CompressorDualLinearFn.apply(x_2d, wkv, wgate)
    return _dsv41_compressor_dual_linear(x_2d, wkv, wgate)


def _compressor_linear_autograd(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    if torch.is_grad_enabled() and (x.requires_grad or weight.requires_grad):
        return _Dsv41CompressorLinearFn.apply(x, weight, out_dtype)
    return dsv41_compressor_linear(x, weight, out_dtype=out_dtype)


def dsv41_build_compressor_group_starts(
    total_tokens: int,
    *,
    ratio: int = 2,
    device: torch.device | str,
    cu_seqlens: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
    window_indices: torch.Tensor | None = None,
    packed_lengths: Sequence[int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build packed-sequence ``(group_token_starts [G], doc_compressed_cu_seqlens [D+1])``.

    Respects packed sequence boundaries from ``window_indices``, ``packed_lengths``,
    ``cu_seqlens``, or ``position_ids`` (where ``pos == 0`` starts a new document),
    dropping trailing incomplete ``len % ratio`` tokens inside every document
    identically to VeOmni ``build_compression_plans``.

    When ``packed_lengths`` (CPU sequence of segment lengths) is provided, builds
    ``(group_token_starts, cu_groups)`` directly on CPU with zero GPU->CPU ``.item()``
    synchronization and transfers the compact int32 tensors to ``device`` (exact
    0-ULP bitwise identity with the GPU ``cu_seqlens`` path).
    """
    if ratio < 1:
        raise ValueError(f"ratio must be >= 1, got {ratio}")
    if window_indices is not None:
        if window_indices.ndim != 2 or int(window_indices.shape[1]) != ratio:
            raise ValueError(
                f"window_indices must have shape [G, {ratio}], got {tuple(window_indices.shape)}"
            )
        starts = window_indices[:, 0].to(device=device, dtype=torch.int32).contiguous()
        cu_out = torch.tensor([0, int(starts.shape[0])], device=device, dtype=torch.int32)
        return starts, cu_out

    if packed_lengths is not None:
        r_int = int(ratio)
        cu_g: list[int] = [0]
        starts_list: list[int] = []
        offset = 0
        for raw_len in packed_lengths:
            seg_len = int(raw_len)
            if seg_len < 0:
                raise ValueError(f"packed_lengths entries must be non-negative, got {seg_len}")
            n_g = seg_len // r_int
            if n_g > 0:
                starts_list.extend(range(offset, offset + n_g * r_int, r_int))
            cu_g.append(cu_g[-1] + n_g)
            offset += seg_len
        if offset != int(total_tokens):
            raise ValueError(
                f"sum(packed_lengths) ({offset}) != total_tokens ({int(total_tokens)})"
            )
        target_dev = torch.device(device)
        starts_t = torch.tensor(starts_list, dtype=torch.int32, device=target_dev)
        cu_out_t = torch.tensor(cu_g, dtype=torch.int32, device=target_dev)
        return starts_t, cu_out_t

    if cu_seqlens is None and position_ids is None:
        n_groups = int(total_tokens) // int(ratio)
        starts = torch.arange(0, n_groups * ratio, ratio, device=device, dtype=torch.int32)
        cu_out = torch.tensor([0, n_groups], device=device, dtype=torch.int32)
        return starts, cu_out

    if cu_seqlens is not None:
        if cu_seqlens.ndim != 1 or int(cu_seqlens.shape[0]) < 2:
            raise ValueError(f"cu_seqlens must be 1D with length >= 2, got {tuple(cu_seqlens.shape)}")
        cu = cu_seqlens.to(device=device, dtype=torch.int64)
        slice_begins = cu[:-1]
        slice_lengths = (cu[1:] - cu[:-1]).clamp_min(0)
    else:
        assert position_ids is not None
        pos_1d = position_ids.reshape(-1)
        if int(pos_1d.shape[0]) != int(total_tokens):
            raise ValueError(
                f"position_ids length ({int(pos_1d.shape[0])}) != total_tokens ({total_tokens})"
            )
        if total_tokens == 0:
            return (
                torch.empty((0,), device=device, dtype=torch.int32),
                torch.zeros((1,), device=device, dtype=torch.int32),
            )
        starts_pos = (pos_1d == 0).nonzero(as_tuple=True)[0].to(  # host-sync-ok: varlen packed plan sizing outside CUDA Graph
            device=device, dtype=torch.int64
        )
        if int(starts_pos.numel()) == 0 or int(starts_pos[0].item()) != 0:  # host-sync-ok: varlen packed plan validation outside CUDA Graph
            raise ValueError("position_ids must begin a packed sequence at position 0")
        ends_pos = torch.cat(
            [starts_pos[1:], torch.tensor([int(total_tokens)], device=device, dtype=torch.int64)]
        )
        slice_begins = starts_pos
        slice_lengths = (ends_pos - starts_pos).clamp_min(0)

    group_counts = slice_lengths // int(ratio)
    cu_groups = torch.zeros((int(group_counts.shape[0]) + 1,), device=device, dtype=torch.int64)
    torch.cumsum(group_counts, dim=0, out=cu_groups[1:])
    total_groups = int(cu_groups[-1].item())  # host-sync-ok: dynamic output group count allocation outside CUDA Graph
    if total_groups == 0:
        return torch.empty((0,), device=device, dtype=torch.int32), cu_groups.to(torch.int32)

    group_slice_begins = torch.repeat_interleave(
        slice_begins, group_counts, output_size=total_groups
    )
    group_comp_offsets = torch.repeat_interleave(
        cu_groups[:-1], group_counts, output_size=total_groups
    )
    group_local = torch.arange(total_groups, device=device, dtype=torch.int64) - group_comp_offsets
    token_starts = (group_slice_begins + group_local * int(ratio)).to(torch.int32)
    return token_starts, cu_groups.to(torch.int32)


def dsv41_compressor_forward(
    x: torch.Tensor,
    wkv_weight: torch.Tensor,
    wgate_weight: torch.Tensor | None,
    norm_weight: torch.Tensor,
    *,
    ratio: int = 2,
    eps: float = DSV41_NORM_EPS,
    cu_seqlens: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
    window_indices: torch.Tensor | None = None,
    group_token_starts: torch.Tensor | None = None,
) -> torch.Tensor:
    """0-ULP DeepSeek-V4.1 KV Compressor forward (with full autograd backward).

    Supports:
    - ``ratio == 1`` (Layer 20): ``RMSNorm(wkv(x), eps=1e-20)`` in BF16 (``wgate_weight``
      is unused and may be ``None``).
    - ``ratio >= 2`` (Layers 2, 8, 14 with ``ratio=2``): FP32 ``wkv(x)`` and FP32
      ``wgate(x)``, packed-sequence FP32 softmax-gated pooling -> BF16 cast ->
      ``RMSNorm(512, eps=1e-20)``.

    Accepts 2D ``[T, D_in]`` (packed varlen) or 3D ``[B, S, D_in]`` (uniform batch).
    For 3D input with ``cu_seqlens is None`` and ``position_ids is None`` and
    ``window_indices is None`` and ``group_token_starts is None``, returns
    ``[B, S // ratio, D_out]``; for 2D packed input, returns ``[G_total, D_out]``.
    """
    if ratio < 1:
        raise ValueError(f"ratio must be >= 1, got {ratio}")
    if x.ndim not in (2, 3):
        raise ValueError(f"x must be 2D [T, D] or 3D [B, S, D], got {tuple(x.shape)}")
    is_3d = x.ndim == 3
    d_out = int(wkv_weight.shape[0])

    if ratio == 1:
        if window_indices is not None:
            idx0 = window_indices[:, 0].to(device=x.device, dtype=torch.int64)
            x_sel = x[:, idx0] if is_3d else x[idx0]
            kv = _compressor_linear_autograd(x_sel, wkv_weight, out_dtype=x.dtype)
            return dsv41_compressor_rms_norm(kv, norm_weight, eps=float(eps))
        if group_token_starts is not None and not is_3d:
            x_sel = x[group_token_starts.to(device=x.device, dtype=torch.int64)]
            kv = _compressor_linear_autograd(x_sel, wkv_weight, out_dtype=x.dtype)
            return dsv41_compressor_rms_norm(kv, norm_weight, eps=float(eps))
        kv = _compressor_linear_autograd(x, wkv_weight, out_dtype=x.dtype)
        return dsv41_compressor_rms_norm(kv, norm_weight, eps=float(eps))

    if wgate_weight is None:
        raise ValueError(f"wgate_weight is required when ratio={ratio} > 1")

    if is_3d:
        bsz, seqlen, d_in = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
        if (
            cu_seqlens is None
            and position_ids is None
            and window_indices is None
            and group_token_starts is None
        ):
            g_per_b = seqlen // ratio
            if g_per_b == 0:
                return torch.empty((bsz, 0, d_out), device=x.device, dtype=x.dtype)
            x_flat = x.reshape(bsz * seqlen, d_in)
            kv_tok, sc_tok = _compressor_dual_linear_autograd(x_flat, wkv_weight, wgate_weight)
            b_offs = torch.arange(bsz, device=x.device, dtype=torch.int32)[:, None] * seqlen
            g_offs = torch.arange(0, g_per_b * ratio, ratio, device=x.device, dtype=torch.int32)[
                None, :
            ]
            starts_flat = (b_offs + g_offs).reshape(-1)
            pooled = dsv41_compressor_pool_softmax(
                kv_tok, sc_tok, starts_flat, ratio=ratio, out_dtype=x.dtype
            )
            normed = dsv41_compressor_rms_norm(pooled, norm_weight, eps=float(eps))
            return normed.view(bsz, g_per_b, d_out)

        # Packed 3D row (VeOmni [B, S, D] with shared position layout / window_indices)
        if group_token_starts is None:
            starts_1b, _ = dsv41_build_compressor_group_starts(
                seqlen,
                ratio=ratio,
                device=x.device,
                cu_seqlens=cu_seqlens,
                position_ids=position_ids,
                window_indices=window_indices,
            )
        else:
            starts_1b = group_token_starts.to(device=x.device, dtype=torch.int32)
        g_per_b = int(starts_1b.shape[0])
        if g_per_b == 0:
            return torch.empty((bsz, 0, d_out), device=x.device, dtype=x.dtype)
        x_flat = x.reshape(bsz * seqlen, d_in)
        kv_tok, sc_tok = _compressor_dual_linear_autograd(x_flat, wkv_weight, wgate_weight)
        b_offs = torch.arange(bsz, device=x.device, dtype=torch.int32)[:, None] * seqlen
        starts_flat = (b_offs + starts_1b[None, :]).reshape(-1)
        pooled = dsv41_compressor_pool_softmax(
            kv_tok, sc_tok, starts_flat, ratio=ratio, out_dtype=x.dtype
        )
        normed = dsv41_compressor_rms_norm(pooled, norm_weight, eps=float(eps))
        return normed.view(bsz, g_per_b, d_out)

    # 2D packed varlen [T, D_in]
    total_tokens = int(x.shape[0])
    if group_token_starts is None:
        starts, _ = dsv41_build_compressor_group_starts(
            total_tokens,
            ratio=ratio,
            device=x.device,
            cu_seqlens=cu_seqlens,
            position_ids=position_ids,
            window_indices=window_indices,
        )
    else:
        starts = group_token_starts.to(device=x.device, dtype=torch.int32)
    if int(starts.shape[0]) == 0:
        return torch.empty((0, d_out), device=x.device, dtype=x.dtype)
    kv_tok, sc_tok = _compressor_dual_linear_autograd(x, wkv_weight, wgate_weight)
    pooled = dsv41_compressor_pool_softmax(kv_tok, sc_tok, starts, ratio=ratio, out_dtype=x.dtype)
    return dsv41_compressor_rms_norm(pooled, norm_weight, eps=float(eps))


def dsv41_compressor_decode_step(
    x: torch.Tensor,
    wkv_weight: torch.Tensor,
    wgate_weight: torch.Tensor | None,
    norm_weight: torch.Tensor,
    kv_state: torch.Tensor | None,
    score_state: torch.Tensor | None,
    start_positions: torch.Tensor,
    *,
    state_slot_ids: torch.Tensor | None = None,
    ratio: int = 2,
    eps: float = DSV41_NORM_EPS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-host-sync CUDA-Graph-safe single-token decode compressor step.

    Updates ``kv_state`` and ``score_state`` in-place for each request slot
    (skipping negative ``state_slot_ids`` for CUDA Graph padding). Every emitting
    row (``(start_positions + 1) % ratio == 0``) is bitwise ``0-ULP`` identical to
    full packed training forward :func:`dsv41_compressor_forward`.

    Args:
        x: ``[B, D_in]`` (or ``[B, 1, D_in]``) BF16/FP32 decode hidden states.
        wkv_weight: ``[D_out, D_in]``.
        wgate_weight: ``[D_out, D_in]`` (required when ``ratio > 1``).
        norm_weight: ``[D_out]``.
        kv_state: ``[max_batch, ratio, D_out]`` FP32 partial-group KV buffer.
        score_state: ``[max_batch, ratio, D_out]`` FP32 partial-group gate buffer.
        start_positions: ``[B]`` int32/int64 current token position per request.
        state_slot_ids: Optional ``[B]`` int32/int64 row index into state buffers
            (defaults to ``0..B-1``; ``< 0`` marks padded/inactive requests).
        ratio: Compression ratio (``1`` or ``>= 2``).
        eps: RMSNorm epsilon (``1e-20``).

    Returns:
        ``(latent_out [B, D_out], emit_mask [B] bool)`` with zero host syncs.
    """
    if ratio < 1:
        raise ValueError(f"ratio must be >= 1, got {ratio}")
    if x.ndim == 3 and int(x.shape[1]) == 1:
        x_2d = x[:, 0, :]
    elif x.ndim == 2:
        x_2d = x
    else:
        raise ValueError(f"decode x must be [B, D] or [B, 1, D], got {tuple(x.shape)}")

    bsz = int(x_2d.shape[0])
    d_out = int(wkv_weight.shape[0])
    if start_positions.ndim != 1 or int(start_positions.shape[0]) != bsz:
        raise ValueError(
            f"start_positions must have shape ({bsz},), got {tuple(start_positions.shape)}"
        )
    if state_slot_ids is not None and (
        state_slot_ids.ndim != 1 or int(state_slot_ids.shape[0]) != bsz
    ):
        raise ValueError(
            f"state_slot_ids must have shape ({bsz},), got {tuple(state_slot_ids.shape)}"
        )

    if bsz == 0:
        return (
            torch.empty((0, d_out), device=x.device, dtype=x.dtype),
            torch.empty((0,), device=x.device, dtype=torch.bool),
        )

    if ratio == 1:
        kv = dsv41_compressor_linear(x_2d, wkv_weight, out_dtype=x.dtype)
        latent = dsv41_compressor_rms_norm(kv, norm_weight, eps=float(eps))
        if state_slot_ids is None:
            emit_mask = torch.ones((bsz,), device=x.device, dtype=torch.bool)
        else:
            emit_mask = state_slot_ids >= 0
            latent = torch.where(emit_mask[:, None], latent, torch.zeros_like(latent))
        return latent, emit_mask

    if wgate_weight is None or kv_state is None or score_state is None:
        raise ValueError(f"wgate_weight, kv_state, and score_state are required for ratio={ratio}")
    if kv_state.ndim != 3 or score_state.ndim != 3 or kv_state.shape != score_state.shape:
        raise ValueError(
            f"kv_state and score_state must match [max_batch, {ratio}, {d_out}], "
            f"got {tuple(kv_state.shape)} and {tuple(score_state.shape)}"
        )
    if int(kv_state.shape[1]) < ratio or int(kv_state.shape[2]) != d_out:
        raise ValueError(
            f"kv_state shape {tuple(kv_state.shape)} incompatible with ratio={ratio}, d_out={d_out}"
        )
    if kv_state.dtype is not torch.float32 or score_state.dtype is not torch.float32:
        raise ValueError("kv_state and score_state must be float32")

    kv_tok, sc_tok = _dsv41_compressor_dual_linear(x_2d, wkv_weight, wgate_weight)

    if not x.is_cuda:  # host-sync-ok: CPU-only decode fallback
        pooled = torch.zeros((bsz, d_out), device=x.device, dtype=x.dtype)
        emit_mask = torch.zeros((bsz,), device=x.device, dtype=torch.bool)
        for b in range(bsz):
            sid = int(state_slot_ids[b].item()) if state_slot_ids is not None else b
            if sid < 0:
                continue
            pos = int(start_positions[b].item())
            grp_slot = pos % ratio
            kv_state[sid, grp_slot] = kv_tok[b]
            score_state[sid, grp_slot] = sc_tok[b]
            if grp_slot == ratio - 1:
                ks = kv_state[sid, :ratio]
                ss = score_state[sid, :ratio]
                m = ss.amax(dim=0, keepdim=True)
                e = torch.exp(ss - m)
                p = e / e.sum(dim=0, keepdim=True)
                pooled[b] = (ks * p).sum(dim=0).to(x.dtype)
                emit_mask[b] = True
        latent = dsv41_compressor_rms_norm(pooled, norm_weight, eps=float(eps))
        return latent, emit_mask

    pooled = torch.empty((bsz, d_out), device=x.device, dtype=x.dtype)
    emit_u8 = torch.empty((bsz,), device=x.device, dtype=torch.uint8)
    pos_c = start_positions.contiguous()
    has_slots = state_slot_ids is not None
    slot_arg = state_slot_ids.contiguous() if has_slots else pos_c
    block_d = max(16, _next_pow2(d_out))
    with torch.cuda.device(x.device):
        _dsv41_decode_pool_state_kernel[(bsz,)](
            kv_tok,
            sc_tok,
            kv_state,
            score_state,
            pos_c,
            slot_arg,
            pooled,
            emit_u8,
            bsz,
            int(kv_state.shape[0]),
            d_out,
            kv_tok.stride(0),
            sc_tok.stride(0),
            kv_state.stride(0),
            kv_state.stride(1),
            pooled.stride(0),
            HAS_SLOT_IDS=has_slots,
            RATIO=int(ratio),
            BLOCK_D=block_d,
            num_warps=4,
            enable_fp_fusion=False,
        )
    latent = dsv41_compressor_rms_norm(pooled, norm_weight, eps=float(eps))
    return latent, emit_u8.to(torch.bool)


def dsv41_compressor_chunked_prefill_step(
    x: torch.Tensor,
    wkv_weight: torch.Tensor,
    wgate_weight: torch.Tensor | None,
    norm_weight: torch.Tensor,
    kv_state: torch.Tensor | None,
    score_state: torch.Tensor | None,
    start_positions: torch.Tensor,
    *,
    cu_seqlens_q: torch.Tensor | None = None,
    state_slot_ids: torch.Tensor | None = None,
    ratio: int = 2,
    eps: float = DSV41_NORM_EPS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """0-ULP streaming chunked-prefill compressor step over arbitrary chunk boundaries.

    Supports multi-request variable-length chunks ``cu_seqlens_q [B + 1]`` (or single
    request when ``cu_seqlens_q is None`` and ``start_positions.numel() == 1``). Uses
    two separate stream-ordered passes (Pass 1 pure read + pool emit; Pass 2 state
    remainder write) so cross-CTA RAW/WAR races on ``kv_state``/``score_state`` are
    impossible. Every emitted compressed latent is bitwise ``0-ULP`` identical to full
    unchunked :func:`dsv41_compressor_forward`.

    Returns:
        ``(latent_out [G_emit, D_out], cu_seqlens_out [B + 1] int32)``.
    """
    if ratio < 1:
        raise ValueError(f"ratio must be >= 1, got {ratio}")
    if x.ndim != 2:
        raise ValueError(f"chunked prefill x must be 2D [T, D_in], got {tuple(x.shape)}")
    total_tokens = int(x.shape[0])
    d_out = int(wkv_weight.shape[0])
    bsz = int(start_positions.shape[0])
    if start_positions.ndim != 1:
        raise ValueError(f"start_positions must be 1D [B], got {tuple(start_positions.shape)}")

    if cu_seqlens_q is None:
        if bsz == 1:
            cu_q = torch.tensor([0, total_tokens], device=x.device, dtype=torch.int32)
        elif bsz == total_tokens:
            cu_q = torch.arange(0, bsz + 1, device=x.device, dtype=torch.int32)
        else:
            raise ValueError(
                f"Ambiguous chunked prefill boundaries for T={total_tokens}, B={bsz}; pass cu_seqlens_q"
            )
    else:
        if cu_seqlens_q.ndim != 1 or int(cu_seqlens_q.shape[0]) != bsz + 1:
            raise ValueError(
                f"cu_seqlens_q must have length {bsz + 1}, got {tuple(cu_seqlens_q.shape)}"
            )
        cu_q = cu_seqlens_q.to(device=x.device, dtype=torch.int32).contiguous()

    if ratio == 1:
        kv = dsv41_compressor_linear(x, wkv_weight, out_dtype=x.dtype)
        latent = dsv41_compressor_rms_norm(kv, norm_weight, eps=float(eps))
        return latent, cu_q

    if wgate_weight is None or kv_state is None or score_state is None:
        raise ValueError(f"wgate_weight, kv_state, and score_state are required for ratio={ratio}")
    if kv_state.ndim != 3 or score_state.ndim != 3 or kv_state.shape != score_state.shape:
        raise ValueError("kv_state and score_state must match [max_batch, ratio, D_out]")

    if bsz == 0 or total_tokens == 0:
        return (
            torch.empty((0, d_out), device=x.device, dtype=x.dtype),
            torch.zeros((bsz + 1,), device=x.device, dtype=torch.int32),
        )

    pos_i64 = start_positions.to(device=x.device, dtype=torch.int64)
    cu_i64 = cu_q.to(torch.int64)
    lens = (cu_i64[1:] - cu_i64[:-1]).clamp_min(0)
    prev_rems = pos_i64 % int(ratio)
    slots_i64 = (
        state_slot_ids.to(device=x.device, dtype=torch.int64)
        if state_slot_ids is not None
        else torch.arange(bsz, device=x.device, dtype=torch.int64)
    )
    active_req = slots_i64 >= 0
    emit_counts = torch.where(active_req, (prev_rems + lens) // int(ratio), torch.zeros_like(lens))
    cu_out = torch.zeros((bsz + 1,), device=x.device, dtype=torch.int64)
    torch.cumsum(emit_counts, dim=0, out=cu_out[1:])
    total_emit = int(cu_out[-1].item())  # host-sync-ok: variable-length chunked prefill emit count outside CUDA Graph

    kv_tok, sc_tok = _dsv41_compressor_dual_linear(x, wkv_weight, wgate_weight)

    if not x.is_cuda:  # host-sync-ok: CPU-only chunked prefill fallback
        pooled_chunks: list[torch.Tensor] = []
        for b in range(bsz):
            sid = int(slots_i64[b].item())
            if sid < 0:
                continue
            qs = int(cu_i64[b].item())
            qe = int(cu_i64[b + 1].item())
            clen = qe - qs
            if clen <= 0:
                continue
            prem = int(prev_rems[b].item())
            comb_kv = torch.cat([kv_state[sid, :prem], kv_tok[qs:qe]], dim=0)
            comb_sc = torch.cat([score_state[sid, :prem], sc_tok[qs:qe]], dim=0)
            n_em = comb_kv.shape[0] // ratio
            n_rem = comb_kv.shape[0] - n_em * ratio
            if n_em > 0:
                kg = comb_kv[: n_em * ratio].view(n_em, ratio, d_out)
                sg = comb_sc[: n_em * ratio].view(n_em, ratio, d_out)
                m = sg.amax(dim=1, keepdim=True)
                e = torch.exp(sg - m)
                p = e / e.sum(dim=1, keepdim=True)
                pooled_chunks.append((kg * p).sum(dim=1).to(x.dtype))
            if n_rem > 0:
                kv_state[sid, :n_rem] = comb_kv[n_em * ratio :]
                score_state[sid, :n_rem] = comb_sc[n_em * ratio :]
        if total_emit == 0:
            return torch.empty((0, d_out), device=x.device, dtype=x.dtype), cu_out.to(torch.int32)
        pooled = torch.cat(pooled_chunks, dim=0)
        return dsv41_compressor_rms_norm(pooled, norm_weight, eps=float(eps)), cu_out.to(torch.int32)

    block_d = max(16, _next_pow2(d_out))
    pooled = torch.empty((total_emit, d_out), device=x.device, dtype=x.dtype)
    with torch.cuda.device(x.device):
        # Pass 1: pure reads of prior state + current chunk tokens -> pooled_bf16
        if total_emit > 0:
            grp_slot = torch.repeat_interleave(slots_i64, emit_counts, output_size=total_emit).to(
                torch.int32
            )
            grp_q_start = torch.repeat_interleave(
                cu_i64[:-1], emit_counts, output_size=total_emit
            ).to(torch.int32)
            grp_prev_rem = torch.repeat_interleave(
                prev_rems, emit_counts, output_size=total_emit
            ).to(torch.int32)
            grp_base = torch.repeat_interleave(cu_out[:-1], emit_counts, output_size=total_emit)
            grp_local = (
                torch.arange(total_emit, device=x.device, dtype=torch.int64) - grp_base
            ).to(torch.int32)
            _dsv41_chunked_pool_emit_kernel[(total_emit,)](
                kv_tok,
                sc_tok,
                kv_state,
                score_state,
                grp_slot,
                grp_q_start,
                grp_prev_rem,
                grp_local,
                pooled,
                total_emit,
                total_tokens,
                int(kv_state.shape[0]),
                d_out,
                kv_tok.stride(0),
                sc_tok.stride(0),
                kv_state.stride(0),
                kv_state.stride(1),
                pooled.stride(0),
                RATIO=int(ratio),
                BLOCK_D=block_d,
                num_warps=4,
                enable_fp_fusion=False,
            )

        # Pass 2: write trailing partial-group remainders into kv_state/score_state
        pos_c = start_positions.contiguous()
        has_slots = state_slot_ids is not None
        slot_arg = state_slot_ids.contiguous() if has_slots else pos_c
        _dsv41_chunked_state_write_kernel[(bsz,)](
            kv_tok,
            sc_tok,
            kv_state,
            score_state,
            cu_q,
            pos_c,
            slot_arg,
            bsz,
            total_tokens,
            int(kv_state.shape[0]),
            d_out,
            kv_tok.stride(0),
            sc_tok.stride(0),
            kv_state.stride(0),
            kv_state.stride(1),
            HAS_SLOT_IDS=has_slots,
            RATIO=int(ratio),
            BLOCK_D=block_d,
            num_warps=4,
            enable_fp_fusion=False,
        )

    if total_emit == 0:
        return pooled, cu_out.to(torch.int32)
    latent = dsv41_compressor_rms_norm(pooled, norm_weight, eps=float(eps))
    return latent, cu_out.to(torch.int32)


# ---------------------------------------------------------------------------
# Zero-Host-Sync Paged Compressed Slot Mapping (vLLM Rollout Helper)
# ---------------------------------------------------------------------------

_DSV41_PAD_SLOT_ID: int = -1


@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "num_reqs",
        "bt_rows",
        "cmp_block_size",
    ]
)
def _dsv41_compressed_slot_mapping_kernel(
    out_slot_ptr,
    raw_slot_ptr,
    query_start_loc_ptr,
    positions_ptr,
    block_table_ptr,
    bt_rows,
    bt_cols,
    bt_stride,
    cmp_block_size,
    num_tokens,
    num_reqs,
    RATIO: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    """Compute compressed KV/indexer slot mapping (``-1`` for non-emitting, pad, or NULL block 0)."""
    tok = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    n_tok = num_tokens + tl.zeros((), dtype=tl.int64)
    n_req = num_reqs + tl.zeros((), dtype=tl.int64)
    bt_r = bt_rows + tl.zeros((), dtype=tl.int64)
    bt_c = bt_cols + tl.zeros((), dtype=tl.int64)
    in_bounds = tok < n_tok

    raw_slot = tl.load(raw_slot_ptr + tok, mask=in_bounds, other=-1).to(tl.int64)
    pos = tl.load(positions_ptr + tok, mask=in_bounds, other=-1).to(tl.int64)
    emit = in_bounds & (raw_slot >= 0) & (pos >= 0) & (((pos + 1) % RATIO) == 0)

    # Upper-bound binary search in query_start_loc[1 : num_reqs + 1].
    lo = tl.zeros((BLOCK,), dtype=tl.int64)
    hi = tl.full((BLOCK,), num_reqs, dtype=tl.int64)
    for _ in range(16):
        active = lo < hi
        mid = (lo + hi) // 2
        end = tl.load(query_start_loc_ptr + mid + 1, mask=active & (mid < n_req), other=n_tok).to(
            tl.int64
        )
        right = tok >= end
        lo = tl.where(active & right, mid + 1, lo)
        hi = tl.where(active & ~right, mid, hi)
    req = tl.minimum(lo, tl.maximum(n_req - 1, 0))
    req_ok = in_bounds & (n_req > 0)
    tl.device_assert(
        (~req_ok) | ((req >= 0) & (req < n_req)),
        "compressed_slot_mapping: req index out of bounds",
    )
    req_end = tl.load(query_start_loc_ptr + req + 1, mask=req_ok, other=0).to(tl.int64)
    emit = emit & (tok < req_end)

    cmp_pos = pos // RATIO
    cmp_bs = cmp_block_size + tl.zeros((), dtype=tl.int64)
    blk_idx = cmp_pos // cmp_bs
    blk_off = cmp_pos % cmp_bs
    tl.device_assert(
        (~emit) | ((req >= 0) & (req < bt_r) & (blk_idx >= 0) & (blk_idx < bt_c)),
        "compressed_slot_mapping: block_table index out of bounds",
    )
    phys_blk = tl.load(
        block_table_ptr + req * (bt_stride + tl.zeros((), dtype=tl.int64)) + blk_idx,
        mask=emit,
        other=-1,
    ).to(tl.int64)
    # Block 0 is vLLM's reserved NULL_BLOCK_ID; never write compressed KV/K into block 0.
    slot = tl.where(emit & (phys_blk > 0), phys_blk * cmp_bs + blk_off, -1)
    tl.store(out_slot_ptr + tok, slot, mask=in_bounds)


def dsv41_build_compressed_slot_mapping(
    raw_slot_mapping: torch.Tensor,
    query_start_loc: torch.Tensor,
    positions: torch.Tensor,
    block_table: torch.Tensor,
    cmp_block_size: int,
    compress_ratio: int,
    num_reqs: int,
) -> torch.Tensor:
    """Compute per-token compressed KV or indexer paged slot mapping (CUDA-Graph safe)."""
    num_tokens = int(positions.shape[0])
    if num_tokens == 0 or num_reqs == 0:
        return torch.full(
            (num_tokens,), _DSV41_PAD_SLOT_ID, dtype=torch.int64, device=positions.device
        )
    if positions.is_cuda:
        out = torch.empty((num_tokens,), dtype=torch.int64, device=positions.device)
        grid = (triton.cdiv(num_tokens, 256),)
        _dsv41_compressed_slot_mapping_kernel[grid](
            out,
            raw_slot_mapping,
            query_start_loc,
            positions,
            block_table,
            int(block_table.shape[0]),
            int(block_table.shape[1]),
            int(block_table.stride(0)),
            int(cmp_block_size),
            num_tokens,
            int(num_reqs),
            RATIO=int(compress_ratio),
            BLOCK=256,
        )
        return out

    # CPU reference path
    out = torch.full(
        (num_tokens,), _DSV41_PAD_SLOT_ID, dtype=torch.int64, device=positions.device
    )
    qsl = query_start_loc.tolist()  # host-sync-ok: CPU-only fallback
    for r in range(min(int(num_reqs), len(qsl) - 1)):
        s, e = int(qsl[r]), min(int(qsl[r + 1]), num_tokens)  # host-sync-ok: CPU-only fallback
        for t in range(s, e):
            p = int(positions[t].item())  # host-sync-ok: CPU-only fallback
            if (
                int(raw_slot_mapping[t].item()) < 0  # host-sync-ok: CPU-only fallback
                or p < 0
                or ((p + 1) % int(compress_ratio)) != 0
            ):
                continue
            cmp_pos = p // int(compress_ratio)
            blk_idx = cmp_pos // int(cmp_block_size)
            blk_off = cmp_pos % int(cmp_block_size)
            phys = int(block_table[r, blk_idx].item())  # host-sync-ok: CPU-only fallback
            if phys > 0:
                out[t] = phys * int(cmp_block_size) + blk_off
    return out


__all__ = [
    "DSV41_COMPRESSOR_CHUNK_K",
    "DSV41_COMPRESS_KV_FP4_BLOCK",
    "DSV41_COMPRESS_RATIOS",
    "DSV41_FP4_E4M3_AMAX_FLOOR",
    "DSV41_FP4_MAX",
    "DSV41_FP4_UE8M0_AMAX_FLOOR",
    "DSV41_FP8_AMAX_FLOOR",
    "DSV41_FP8_MAX",
    "DSV41_HEAD_DIM",
    "DSV41_HIDDEN_SIZE",
    "DSV41_INDEX_ACT_FP4_BLOCK",
    "DSV41_KV_SOURCE_LAYERS",
    "DSV41_NORM_EPS",
    "DSV41_WINDOW_KV_FP8_BLOCK",
    "dsv41_build_compressed_slot_mapping",
    "dsv41_build_compressor_group_starts",
    "dsv41_compressor_chunked_prefill_step",
    "dsv41_compressor_decode_step",
    "dsv41_compressor_forward",
    "dsv41_compressor_linear",
    "dsv41_compressor_pool_softmax",
    "dsv41_compressor_rms_norm",
    "round_compress_kv_fp4",
    "round_index_act_fp4",
    "round_window_kv_fp8",
]
