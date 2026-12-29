# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Shared SM100 pure-FP8 dense backward kernels (dgrad, wgrad, SwiGLU MLP, and weight helpers).

Implements:
- Zero-transpose SM100 FP8 dgrad via ``deep_gemm.fp8_gemm_nn`` with native ``c=`` accumulation
  (BF16 & FP32) and direct NN-layout 128x128 weight quantization or scale repacking (no weight
  matrix transpose needed).
- High-throughput SM100 FP8 wgrad via fused 128x1 column-wise quantization + bank-conflict-free
  SMEM transpose (``fp8_quantize_col_128x1_transposed_packed``) followed by
  ``deep_gemm.fp8_gemm_nt(..., recipe=(1, 1, 128))``, plus non-transposed
  ``fp8_quantize_col_128x1_packed`` for ``fp8_gemm_tn``.
- Single-read dual row+col_t quantizer (``fp8_quantize_row_and_col_t_packed``) reading
  ``grad_out`` once when both ``dx`` and ``dw`` are needed.
- Single-pass fused ``dSwiGLU + 5-output FP8 quantizer`` powering
  ``sm100_fp8_swiglu_mlp_backward`` with shared ``x`` col-quant and in-place ``c=`` ``dx``
  accumulation.
- Reusable 2D/3D weight helpers ``fp8_quantize_weight_128x128_transposed`` and
  ``fp8_transpose_weight_128x128`` (zero-dequant byte-exact uint8 tiled transpose).
"""

from __future__ import annotations

import contextlib
import math
from pathlib import Path
import sys
import threading
from typing import Any

import torch
import triton
import triton.language as tl

from ..arch import is_sm100
from ..cute_aot_cache import load_or_compile_cute_aot
from ..dummy_buf import get_dummy_out_buf
from .quant import (
    FP8_BLOCK_SIZE,
    FP8_BWD_SCALE_FLOOR,
    FP8_MAX,
    _ceil_ue8m0_triton,
    _fp8_quantize_act_1x128_packed_sm100_fast,
    _get_sm100_act_quant_packed_runner,
    _load_fp8_deep_gemm,
    ceil_to_ue8m0_tensor,
    fp8_quantize_act_1x128,
    prepare_fp8_weight_for_deepgemm,
    unpack_fp8_weight_ue8m0_scales,
)

# PDL overlap threshold (verified 0-ULP wins through 275G MACs on B200/GB300).
_FP8_BWD_PDL_MAX_MACS: int = 280_000_000_000

# Calibrated minimum M and MACs where pure-FP8 backward beats BF16 torch.mm on SM100
# (empirically calibrated across K/N aspect ratios; overridable via force_fp8=True).
_FP8_DGRAD_MIN_M: int = 512
_FP8_WGRAD_MIN_M: int = 512
_FP8_SWIGLU_BWD_MIN_M: int = 512
_FP8_BWD_MIN_MACS: int = 64_000_000_000

_CACHED_DG_MOD: Any = None
_CACHED_DG_MOD_NAME: str = ""
_CACHED_DG_BWD_OPS: tuple[Any, Any, Any, Any, Any] | None = None
_SM100_DEVICE_OK: dict[int, bool] = {}

_CUTE_COMPILE_LOCK = threading.Lock()
_CUTE_BWD_CLASSES: tuple[type, ...] | None = None
_COL_QUANT_T_RUNNER: Any = None
_COL_QUANT_NT_RUNNER: Any = None
_DUAL_ROW_COL_T_RUNNER: Any = None
_WEIGHT_QUANT_NN_RUNNERS: dict[bool, Any] = {}
_WEIGHT_QUANT_T_RUNNERS: dict[bool, Any] = {}
_WEIGHT_TRANSPOSE_RUNNER: Any = None
_FUSED_DSWIGLU_QUANT_RUNNER: Any = None


def _is_sm100_cached(dev: torch.device) -> bool:
    idx = dev.index
    if idx is None:
        return is_sm100(dev)
    ok = _SM100_DEVICE_OK.get(idx)
    if ok is None:
        ok = is_sm100(dev)
        _SM100_DEVICE_OK[idx] = ok
    return ok


def _align_up(value: int, align: int) -> int:
    return ((value + align - 1) // align) * align


def _get_fp8_bwd_deepgemm_ops() -> tuple[Any, Any, Any, Any, Any]:
    """Return cached ``(fp8_gemm_nt, fp8_gemm_nn, fp8_gemm_tn, get_pdl, set_pdl)``."""
    global _CACHED_DG_MOD, _CACHED_DG_MOD_NAME, _CACHED_DG_BWD_OPS
    mod = _CACHED_DG_MOD
    if (
        mod is not None
        and _CACHED_DG_MOD_NAME
        and sys.modules.get(_CACHED_DG_MOD_NAME) is mod
        and _CACHED_DG_BWD_OPS is not None
    ):
        return _CACHED_DG_BWD_OPS
    mod = _load_fp8_deep_gemm()
    mod_name = getattr(mod, "__name__", "") or "deep_gemm"
    ops = (
        mod.fp8_gemm_nt,
        mod.fp8_gemm_nn,
        mod.fp8_gemm_tn,
        getattr(mod, "get_pdl", None),
        getattr(mod, "set_pdl", None),
    )
    _CACHED_DG_MOD = mod
    _CACHED_DG_MOD_NAME = mod_name
    _CACHED_DG_BWD_OPS = ops
    return ops


def _call_dg_gemm_with_pdl(
    gemm_fn: Any,
    get_pdl: Any,
    set_pdl: Any,
    a: tuple[torch.Tensor, torch.Tensor],
    b: tuple[torch.Tensor, torch.Tensor],
    d: torch.Tensor,
    *,
    c: torch.Tensor | None = None,
    recipe: tuple[int, int, int] | None = None,
    compiled_dims: str | None = None,
    enable_pdl: bool = False,
) -> None:
    kwargs: dict[str, Any] = {}
    if c is not None:
        kwargs["c"] = c
    if recipe is not None:
        kwargs["recipe"] = recipe
    if compiled_dims is not None:
        kwargs["compiled_dims"] = compiled_dims
    if get_pdl is not None and set_pdl is not None:
        prev_pdl = bool(get_pdl())
        if prev_pdl != enable_pdl:
            set_pdl(enable_pdl)
            try:
                gemm_fn(a, b, d, **kwargs)
            finally:
                set_pdl(prev_pdl)
            return
    gemm_fn(a, b, d, **kwargs)


# ---------------------------------------------------------------------------
# Triton fallback & lightweight scale-repack kernels (all int64-indexed)
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["M", "C", "M_PAD", "stride_xm", "stride_xc", "stride_q0", "stride_s_outer"])
def _fp8_col_quant_128x1_triton_kernel(
    X_ptr,
    Q_ptr,
    S_ptr,
    M,
    C,
    M_PAD,
    stride_xm,
    stride_xc,
    stride_q0,
    stride_s_outer,
    BLOCK_C: tl.constexpr,
    TRANSPOSE: tl.constexpr,
    USE_UE8M0: tl.constexpr,
):
    """128x1 column-wise FP8 E4M3 quantization with optional transpose and packed UE8M0 scales."""
    pid = tl.program_id(0).to(tl.int64)
    m_i64 = M + tl.zeros((), dtype=tl.int64)
    c_i64 = C + tl.zeros((), dtype=tl.int64)
    c_blocks = tl.cdiv(c_i64, BLOCK_C)
    pid_m = pid // c_blocks
    pid_c = pid % c_blocks
    s_xm = stride_xm + tl.zeros((), dtype=tl.int64)
    s_xc = stride_xc + tl.zeros((), dtype=tl.int64)
    s_q0 = stride_q0 + tl.zeros((), dtype=tl.int64)
    s_so = stride_s_outer + tl.zeros((), dtype=tl.int64)

    m_offs = pid_m * 128 + tl.arange(0, 128).to(tl.int64)
    c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
    m_mask = m_offs < m_i64
    c_mask = c_offs < c_i64

    vals = tl.load(
        X_ptr + m_offs[:, None] * s_xm + c_offs[None, :] * s_xc,
        mask=m_mask[:, None] & c_mask[None, :],
        other=0.0,
    ).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(vals), axis=0), 1e-12)
    scale = amax / 448.0
    if USE_UE8M0:
        scale = _ceil_ue8m0_triton(scale)
    q = tl.clamp(vals / scale[None, :], -448.0, 448.0).to(Q_ptr.dtype.element_ty)

    if TRANSPOSE:
        tl.store(Q_ptr + c_offs[:, None] * s_q0 + m_offs[None, :], tl.trans(q), mask=c_mask[:, None])
    else:
        tl.store(Q_ptr + m_offs[:, None] * s_q0 + c_offs[None, :], q, mask=c_mask[None, :])

    if USE_UE8M0:
        exp_byte = ((scale.to(tl.int32, bitcast=True) >> 23) & 0xFF).to(tl.uint8)
        m_pack = pid_m >> 2
        sub = pid_m & 3
        m_blocks = (M_PAD + tl.zeros((), dtype=tl.int64)) >> 7
        s_byte_ptr = S_ptr.to(tl.pointer_type(tl.uint8)) + (m_pack * s_so + c_offs) * 4
        tl.store(s_byte_ptr + sub, exp_byte, mask=c_mask)
        if pid_m + 1 == m_blocks:
            zero_u8 = tl.zeros([BLOCK_C], dtype=tl.uint8)
            if sub < 3:
                tl.store(s_byte_ptr + 3, zero_u8, mask=c_mask)
            if sub < 2:
                tl.store(s_byte_ptr + 2, zero_u8, mask=c_mask)
            if sub < 1:
                tl.store(s_byte_ptr + 1, zero_u8, mask=c_mask)
    else:
        tl.store(S_ptr + pid_m * s_so + c_offs, scale, mask=c_mask)


@triton.jit(
    do_not_specialize=[
        "N",
        "K",
        "stride_wb",
        "stride_wn",
        "stride_wk",
        "stride_qtb",
        "stride_qtk",
        "stride_qtn",
        "stride_stb",
        "stride_stk",
        "stride_stn",
    ]
)
def _fp8_weight_quant_128x128_transposed_triton_kernel(
    W_ptr,
    QT_ptr,
    ST_ptr,
    N,
    K,
    stride_wb,
    stride_wn,
    stride_wk,
    stride_qtb,
    stride_qtk,
    stride_qtn,
    stride_stb,
    stride_stk,
    stride_stn,
    ROUND_BF16: tl.constexpr,
    USE_UE8M0: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Quantize [B, N, K] weights in 128x128 tiles and store transposed [B, K, N] + [B, K//128, N//128]."""
    pid_nk = tl.program_id(0).to(tl.int64)
    pid_b = tl.program_id(1).to(tl.int64)
    n_i64 = N + tl.zeros((), dtype=tl.int64)
    k_i64 = K + tl.zeros((), dtype=tl.int64)
    num_n_tiles = tl.cdiv(n_i64, BLOCK)
    tile_n = pid_nk % num_n_tiles
    tile_k = pid_nk // num_n_tiles

    n_offs = tile_n * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    k_offs = tile_k * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mask = (n_offs[:, None] < n_i64) & (k_offs[None, :] < k_i64)

    w_base = W_ptr + pid_b * (stride_wb + tl.zeros((), dtype=tl.int64))
    vals = tl.load(
        w_base
        + n_offs[:, None] * (stride_wn + tl.zeros((), dtype=tl.int64))
        + k_offs[None, :] * (stride_wk + tl.zeros((), dtype=tl.int64)),
        mask=mask,
        other=0.0,
    )
    if ROUND_BF16:
        vals = vals.to(tl.bfloat16)
    vals_f32 = vals.to(tl.float32)

    amax = tl.maximum(tl.max(tl.abs(vals_f32)), 1e-12)
    scale = amax / 448.0
    if USE_UE8M0:
        scale = _ceil_ue8m0_triton(scale)
    q_vals = tl.clamp(vals_f32 / scale, -448.0, 448.0).to(QT_ptr.dtype.element_ty)

    qt_base = QT_ptr + pid_b * (stride_qtb + tl.zeros((), dtype=tl.int64))
    tl.store(
        qt_base
        + k_offs[:, None] * (stride_qtk + tl.zeros((), dtype=tl.int64))
        + n_offs[None, :] * (stride_qtn + tl.zeros((), dtype=tl.int64)),
        tl.trans(q_vals),
        mask=tl.trans(mask),
    )
    st_ptr = (
        ST_ptr
        + pid_b * (stride_stb + tl.zeros((), dtype=tl.int64))
        + tile_k * (stride_stk + tl.zeros((), dtype=tl.int64))
        + tile_n * (stride_stn + tl.zeros((), dtype=tl.int64))
    )
    tl.store(st_ptr, scale)


@triton.jit(do_not_specialize=["N", "K", "stride_qb", "stride_qn", "stride_qtb", "stride_qtk"])
def _fp8_weight_transpose_128x128_triton_kernel(
    Q_ptr,
    QT_ptr,
    N,
    K,
    stride_qb,
    stride_qn,
    stride_qtb,
    stride_qtk,
    BLOCK: tl.constexpr,
):
    """Byte-exact uint8 tiled transpose [B, N, K] -> [B, K, N] without dequantization."""
    pid_nk = tl.program_id(0).to(tl.int64)
    pid_b = tl.program_id(1).to(tl.int64)
    n_i64 = N + tl.zeros((), dtype=tl.int64)
    k_i64 = K + tl.zeros((), dtype=tl.int64)
    num_n_tiles = tl.cdiv(n_i64, BLOCK)
    tile_n = pid_nk % num_n_tiles
    tile_k = pid_nk // num_n_tiles

    n_offs = tile_n * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    k_offs = tile_k * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mask = (n_offs[:, None] < n_i64) & (k_offs[None, :] < k_i64)

    q_base = Q_ptr + pid_b * (stride_qb + tl.zeros((), dtype=tl.int64))
    qt_base = QT_ptr + pid_b * (stride_qtb + tl.zeros((), dtype=tl.int64))
    vals = tl.load(
        q_base + n_offs[:, None] * (stride_qn + tl.zeros((), dtype=tl.int64)) + k_offs[None, :],
        mask=mask,
        other=0,
    )
    tl.store(
        qt_base + k_offs[:, None] * (stride_qtk + tl.zeros((), dtype=tl.int64)) + n_offs[None, :],
        tl.trans(vals),
        mask=tl.trans(mask),
    )


@triton.jit(
    do_not_specialize=[
        "N",
        "K",
        "N_TILES",
        "K_TILES",
        "stride_in_b",
        "stride_in_n",
        "stride_in_k",
        "stride_out_b",
        "stride_out_n",
    ]
)
def _fp8_repack_weight_scale_to_n_packed_kernel(
    S_in_ptr,
    S_out_ptr,
    N,
    K,
    N_TILES,
    K_TILES,
    stride_in_b,
    stride_in_n,
    stride_in_k,
    stride_out_b,
    stride_out_n,
    INPUT_IS_PACKED_I32: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Repack [B, N_TILES, K_TILES] FP32 or [B, N, ceil(K/512)] INT32 scales -> [B, ceil(N/512), K] INT32.

    The output layout has stride (stride_out_b, stride_out_n, 1) which simultaneously satisfies:
    - ``fp8_gemm_nn`` when viewed as ``[ceil(N/512), K]`` stride ``(aligned_k, 1)``
    - ``fp8_gemm_nt`` (transposed weight) when transposed to ``[K, ceil(N/512)]`` stride ``(1, aligned_k)``!
    """
    pid_k = tl.program_id(0).to(tl.int64)
    pid_np = tl.program_id(1).to(tl.int64)
    pid_b = tl.program_id(2).to(tl.int64)

    k_i64 = K + tl.zeros((), dtype=tl.int64)
    n_tiles_i64 = N_TILES + tl.zeros((), dtype=tl.int64)
    k_offs = pid_k * BLOCK_K + tl.arange(0, BLOCK_K).to(tl.int64)
    k_mask = k_offs < k_i64
    k_blk = k_offs >> 7

    in_b = pid_b * (stride_in_b + tl.zeros((), dtype=tl.int64))
    in_sn = stride_in_n + tl.zeros((), dtype=tl.int64)
    in_sk = stride_in_k + tl.zeros((), dtype=tl.int64)

    packed = tl.zeros([BLOCK_K], dtype=tl.int32)
    for sub in tl.static_range(4):
        n_blk = pid_np * 4 + sub
        if n_blk < n_tiles_i64:
            if INPUT_IS_PACKED_I32:
                k_pack = k_blk >> 2
                k_sub = (k_blk & 3).to(tl.int32)
                n_row = n_blk * 128
                word = tl.load(
                    S_in_ptr + in_b + n_row * in_sn + k_pack * in_sk,
                    mask=k_mask,
                    other=0,
                )
                exp_b = (word >> (k_sub * 8)) & 0xFF
            else:
                sf_val = tl.load(
                    S_in_ptr + in_b + n_blk * in_sn + k_blk * in_sk,
                    mask=k_mask,
                    other=1.0,
                ).to(tl.float32)
                sf_po2 = _ceil_ue8m0_triton(tl.maximum(sf_val, tl.full([], 1e-30, dtype=tl.float32)))
                exp_b = (sf_po2.to(tl.int32, bitcast=True) >> 23) & 0xFF
            packed = packed | (exp_b << (sub * 8))

    out_ptr = (
        S_out_ptr
        + pid_b * (stride_out_b + tl.zeros((), dtype=tl.int64))
        + pid_np * (stride_out_n + tl.zeros((), dtype=tl.int64))
        + k_offs
    )
    tl.store(out_ptr, packed, mask=k_mask)


# ---------------------------------------------------------------------------
# SM100 CuTe DSL AOT-compiled kernels
# ---------------------------------------------------------------------------


def _build_sm100_cute_bwd_classes() -> tuple[type, ...]:
    """Lazily construct SM100 CuTe DSL FP8 backward quantization & transpose classes."""
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.typing import Float32, Int32, Int64, Uint32

    from ..cute_ptx_math import (
        bf16x16_max_bf16x2 as _bf16x16_max_bf16x2,
        bf16x2_abs_max4 as _bf16x2_abs_max4,
        bf16x2_abs_max_acc as _bf16x2_abs_max_acc,
        bf16x2_max2 as _bf16x2_max2,
        bf16x2_to_max_f32 as _bf16x2_to_max_f32,
        dswiglu_bf16x2_step as _dswiglu_bf16x2_step,
        fp8_quant16_bf16_qwarp_ue8m0 as _fp8_quant16_bf16_qwarp_ue8m0,
        fp8_ue8m0_from_amax_f32 as _fp8_ue8m0_from_amax_f32,
        quant4_bf16x2_col_scales as _quant4_bf16x2_col_scales,
        quant8_bf16x2_with_inv_scale as _quant8_bf16x2_with_inv_scale,
        round8_f32_to_bf16x2_and_amax_bf16x2 as _round8_f32_to_bf16x2_and_amax,
        shfl_bfly_u32 as _shfl_bfly_u32,
        transpose_4x4_u8 as _transpose_4x4_u8,
        unpack_bf16x2 as _unpack_bf16x2,
        warp_redux_max_f32 as _warp_redux_max_f32,
    )
    from ..cute_ptx_mem import (
        ld_global_v4_f32 as _ld_global_v4_f32,
        ld_global_v4_u32 as _ld_global_v4_u32,
        ld_shared_f32 as _ld_shared_f32,
        ld_shared_u32 as _ld_shared_u32,
        ld_shared_v4_f32 as _ld_shared_v4_f32,
        ld_shared_v4_u32 as _ld_shared_v4_u32,
        st_global_cs_v2_u32 as _st_global_cs_v2_u32,
        st_global_cs_v4_u32 as _st_global_cs_v4_u32,
        st_global_u8 as _st_global_u8,
        st_global_v4_u32 as _st_global_v4_u32,
        st_shared_f32 as _st_shared_f32,
        st_shared_u32 as _st_shared_u32,
        st_shared_v4_u32 as _st_shared_v4_u32,
    )

    @cute.jit
    def _reduce_128col_16w_and_store_scales(
        mx0, mx1, mx2, mx3, mx4, mx5, mx6, mx7,
        s_wm_base, s_inv_dst, mST_base, st_stride_m,
        warp_id, lane_id, qw, sl, pid_m, m_blocks, c_base,
    ):
        for sh in cutlass.range_constexpr(2):
            off = Int32(8 if sh == 0 else 16)
            mx0 = _bf16x2_max2(mx0, _shfl_bfly_u32(mx0, off))
            mx1 = _bf16x2_max2(mx1, _shfl_bfly_u32(mx1, off))
            mx2 = _bf16x2_max2(mx2, _shfl_bfly_u32(mx2, off))
            mx3 = _bf16x2_max2(mx3, _shfl_bfly_u32(mx3, off))
            mx4 = _bf16x2_max2(mx4, _shfl_bfly_u32(mx4, off))
            mx5 = _bf16x2_max2(mx5, _shfl_bfly_u32(mx5, off))
            mx6 = _bf16x2_max2(mx6, _shfl_bfly_u32(mx6, off))
            mx7 = _bf16x2_max2(mx7, _shfl_bfly_u32(mx7, off))

        if qw == 0:
            wm = s_wm_base + Uint32(((warp_id << 6) + (sl << 3)) << 2)
            _st_shared_v4_u32(wm, mx0, mx1, mx2, mx3)
            _st_shared_v4_u32(wm + Uint32(16), mx4, mx5, mx6, mx7)
        cute.arch.barrier()

        if warp_id < 2:
            pair_idx = (warp_id << 5) + lane_id
            col_mx = _ld_shared_u32(s_wm_base + Uint32(pair_idx << 2))
            for w in cutlass.range_constexpr(1, 16):
                col_mx = _bf16x2_max2(
                    col_mx, _ld_shared_u32(s_wm_base + Uint32(((w << 6) + pair_idx) << 2))
                )
            f_lo, f_hi = _unpack_bf16x2(col_mx)
            inv_lo, exp_lo = _fp8_ue8m0_from_amax_f32(f_lo, amax_floor=FP8_BWD_SCALE_FLOOR)
            inv_hi, exp_hi = _fp8_ue8m0_from_amax_f32(f_hi, amax_floor=FP8_BWD_SCALE_FLOOR)
            _st_shared_f32(s_inv_dst + Uint32((pair_idx << 1) << 2), inv_lo)
            _st_shared_f32(s_inv_dst + Uint32(((pair_idx << 1) + 1) << 2), inv_hi)

            pm64 = Int64(pid_m)
            m_pack = pm64 >> 2
            sub = pm64 & Int64(3)
            st_pack_base = mST_base + m_pack * Int64(st_stride_m) * Int64(4)
            gc0 = c_base + Int64(pair_idx << 1)
            sb0 = st_pack_base + gc0 * Int64(4)
            sb1 = sb0 + Int64(4)
            _st_global_u8(sb0 + sub, exp_lo)
            _st_global_u8(sb1 + sub, exp_hi)
            if (pm64 + Int64(1)) == m_blocks:
                if sub < Int64(3):
                    _st_global_u8(sb0 + Int64(3), Uint32(0))
                    _st_global_u8(sb1 + Int64(3), Uint32(0))
                if sub < Int64(2):
                    _st_global_u8(sb0 + Int64(2), Uint32(0))
                    _st_global_u8(sb1 + Int64(2), Uint32(0))
                if sub < Int64(1):
                    _st_global_u8(sb0 + Int64(1), Uint32(0))
                    _st_global_u8(sb1 + Int64(1), Uint32(0))
        cute.arch.barrier()

    @cute.jit
    def _emit_col_t_128x128_16w_from_smem(
        s_bf16_src, s_qt_scratch, s_inv_src, mQT_base,
        tidx, warp_id, qw, sl, c_base, m_base, mp64,
    ):
        """512-thread Pass 2: quantize [128_m, 128_c] BF16 SMEM -> transposed FP8 [C, M_pad]."""
        r_blk = tidx >> 4   # 0..31 -> 4 M-rows
        c_oct = tidx & 15   # 0..15 -> 8 cols

        inv0, inv1, inv2, inv3 = _ld_shared_v4_f32(s_inv_src + Uint32((c_oct << 3) << 2))
        inv4, inv5, inv6, inv7 = _ld_shared_v4_f32(s_inv_src + Uint32(((c_oct << 3) + 4) << 2))

        r0_local = r_blk << 2
        p0 = s_bf16_src + Uint32((((r0_local + 0) << 6) + (c_oct << 2)) << 2)
        p1 = s_bf16_src + Uint32((((r0_local + 1) << 6) + (c_oct << 2)) << 2)
        p2 = s_bf16_src + Uint32((((r0_local + 2) << 6) + (c_oct << 2)) << 2)
        p3 = s_bf16_src + Uint32((((r0_local + 3) << 6) + (c_oct << 2)) << 2)

        a0, a1, a2, a3 = _ld_shared_v4_u32(p0)
        b0, b1, b2, b3 = _ld_shared_v4_u32(p1)
        d0, d1, d2, d3 = _ld_shared_v4_u32(p2)
        e0, e1, e2, e3 = _ld_shared_v4_u32(p3)

        t0, t1, t2, t3 = _transpose_4x4_u8(
            _quant4_bf16x2_col_scales(a0, a1, inv0, inv1, inv2, inv3),
            _quant4_bf16x2_col_scales(b0, b1, inv0, inv1, inv2, inv3),
            _quant4_bf16x2_col_scales(d0, d1, inv0, inv1, inv2, inv3),
            _quant4_bf16x2_col_scales(e0, e1, inv0, inv1, inv2, inv3),
        )
        t4, t5, t6, t7 = _transpose_4x4_u8(
            _quant4_bf16x2_col_scales(a2, a3, inv4, inv5, inv6, inv7),
            _quant4_bf16x2_col_scales(b2, b3, inv4, inv5, inv6, inv7),
            _quant4_bf16x2_col_scales(d2, d3, inv4, inv5, inv6, inv7),
            _quant4_bf16x2_col_scales(e2, e3, inv4, inv5, inv6, inv7),
        )
        cute.arch.barrier()

        swiz_w = (c_oct >> 2) << 1
        r_swiz = r_blk ^ swiz_w
        c0 = c_oct << 3
        _st_shared_u32(s_qt_scratch + Uint32(((c0 + 0) * 33 + r_swiz) << 2), t0)
        _st_shared_u32(s_qt_scratch + Uint32(((c0 + 1) * 33 + r_swiz) << 2), t1)
        _st_shared_u32(s_qt_scratch + Uint32(((c0 + 2) * 33 + r_swiz) << 2), t2)
        _st_shared_u32(s_qt_scratch + Uint32(((c0 + 3) * 33 + r_swiz) << 2), t3)
        _st_shared_u32(s_qt_scratch + Uint32(((c0 + 4) * 33 + r_swiz) << 2), t4)
        _st_shared_u32(s_qt_scratch + Uint32(((c0 + 5) * 33 + r_swiz) << 2), t5)
        _st_shared_u32(s_qt_scratch + Uint32(((c0 + 6) * 33 + r_swiz) << 2), t6)
        _st_shared_u32(s_qt_scratch + Uint32(((c0 + 7) * 33 + r_swiz) << 2), t7)
        cute.arch.barrier()

        qt_row_off = mQT_base + m_base + Int64(sl << 4)
        for p in cutlass.range_constexpr(2):
            c_loc = (warp_id << 3) + (p << 2) + qw
            swiz_r = (c_loc >> 5) << 1
            r0_s = (sl << 2) ^ swiz_r
            r2_s = ((sl << 2) + 2) ^ swiz_r
            base_c = s_qt_scratch + Uint32((c_loc * 33) << 2)
            v0 = _ld_shared_u32(base_c + Uint32(r0_s << 2))
            v1 = _ld_shared_u32(base_c + Uint32((r0_s + 1) << 2))
            v2 = _ld_shared_u32(base_c + Uint32(r2_s << 2))
            v3 = _ld_shared_u32(base_c + Uint32((r2_s + 1) << 2))
            _st_global_cs_v4_u32(qt_row_off + (c_base + Int64(c_loc)) * mp64, v0, v1, v2, v3)
        cute.arch.barrier()

    class _Sm100Fp8ColQuant128x1TransposedPacked:
        """SM100 128x1 col-wise BF16->FP8 quant + bank-free SMEM transpose (~6.3 TB/s)."""

        def __init__(self):
            self.u32_ty = cutlass.Uint32
            self.f32_ty = cutlass.Float32

        @cute.jit
        def __call__(self, mX, mQT, mST, stream):
            m = cute.size(mX, mode=[0])
            c = cute.size(mX, mode=[1])
            m_pad = cute.size(mQT, mode=[1])
            st_stride_m = mST.stride[1]
            m_blocks = m_pad >> 7
            c_blocks = cute.ceil_div(c, 64)

            @cute.struct
            class SharedStorage:
                s_qt: cute.struct.Align[cute.struct.MemRange[self.u32_ty, 64 * 33], 128]
                s_inv: cute.struct.Align[cute.struct.MemRange[self.f32_ty, 64], 16]

            self.shared_storage = SharedStorage
            self.kernel(mX, mQT, mST, m, c, m_pad, st_stride_m).launch(
                grid=(c_blocks, m_blocks, 1),
                block=(256, 1, 1),
                stream=stream,
                use_pdl=True,
            )

        @cute.kernel
        def kernel(self, mX, mQT, mST, m, c, m_pad, st_stride_m):
            tidx, _, _ = cute.arch.thread_idx()
            pid_c, pid_m, _ = cute.arch.block_idx()
            warp_id = tidx >> 5
            lane_id = tidx & 31
            qw = lane_id >> 3
            sl = lane_id & 7

            smem = cutlass.utils.SmemAllocator()
            storage = smem.allocate(self.shared_storage)
            s_qt_base = Uint32(storage.s_qt.data_ptr().toint())
            s_inv_base = Uint32(storage.s_inv.data_ptr().toint())

            cute.arch.griddepcontrol_wait()

            m64 = Int64(m)
            c64 = Int64(c)
            mp64 = Int64(m_pad)
            m_blocks = mp64 >> 7
            c_base = Int64(pid_c) << 6
            m_base = Int64(pid_m) << 7
            col_off = c_base + Int64(sl << 3)
            c_valid = col_off < c64

            r_blk = (warp_id << 2) + qw
            r0 = m_base + Int64(r_blk << 2)
            x_base = mX.iterator.toint()
            row_bytes = c64 << 1

            a0 = Uint32(0); a1 = Uint32(0); a2 = Uint32(0); a3 = Uint32(0)
            b0 = Uint32(0); b1 = Uint32(0); b2 = Uint32(0); b3 = Uint32(0)
            d0 = Uint32(0); d1 = Uint32(0); d2 = Uint32(0); d3 = Uint32(0)
            e0 = Uint32(0); e1 = Uint32(0); e2 = Uint32(0); e3 = Uint32(0)

            if c_valid:
                x_col_base = x_base + (col_off << 1)
                if r0 < m64:
                    a0, a1, a2, a3 = _ld_global_v4_u32(x_col_base + r0 * row_bytes)
                if (r0 + Int64(1)) < m64:
                    b0, b1, b2, b3 = _ld_global_v4_u32(x_col_base + (r0 + Int64(1)) * row_bytes)
                if (r0 + Int64(2)) < m64:
                    d0, d1, d2, d3 = _ld_global_v4_u32(x_col_base + (r0 + Int64(2)) * row_bytes)
                if (r0 + Int64(3)) < m64:
                    e0, e1, e2, e3 = _ld_global_v4_u32(x_col_base + (r0 + Int64(3)) * row_bytes)

            mx0 = _bf16x2_abs_max4(a0, b0, d0, e0)
            mx1 = _bf16x2_abs_max4(a1, b1, d1, e1)
            mx2 = _bf16x2_abs_max4(a2, b2, d2, e2)
            mx3 = _bf16x2_abs_max4(a3, b3, d3, e3)

            for sh in cutlass.range_constexpr(2):
                off = Int32(8 if sh == 0 else 16)
                mx0 = _bf16x2_max2(mx0, _shfl_bfly_u32(mx0, off))
                mx1 = _bf16x2_max2(mx1, _shfl_bfly_u32(mx1, off))
                mx2 = _bf16x2_max2(mx2, _shfl_bfly_u32(mx2, off))
                mx3 = _bf16x2_max2(mx3, _shfl_bfly_u32(mx3, off))

            if qw == 0:
                wm_base = s_qt_base + Uint32(((warp_id << 5) + (sl << 2)) << 2)
                _st_shared_v4_u32(wm_base, mx0, mx1, mx2, mx3)
            cute.arch.barrier()

            if warp_id == 0:
                col_mx = _ld_shared_u32(s_qt_base + Uint32(lane_id << 2))
                for w in cutlass.range_constexpr(1, 8):
                    col_mx = _bf16x2_max2(
                        col_mx, _ld_shared_u32(s_qt_base + Uint32(((w << 5) + lane_id) << 2))
                    )
                f_lo, f_hi = _unpack_bf16x2(col_mx)
                inv_lo, exp_lo = _fp8_ue8m0_from_amax_f32(f_lo, amax_floor=FP8_BWD_SCALE_FLOOR)
                inv_hi, exp_hi = _fp8_ue8m0_from_amax_f32(f_hi, amax_floor=FP8_BWD_SCALE_FLOOR)
                _st_shared_f32(s_inv_base + Uint32((lane_id << 1) << 2), inv_lo)
                _st_shared_f32(s_inv_base + Uint32(((lane_id << 1) + 1) << 2), inv_hi)

                pm64 = Int64(pid_m)
                m_pack = pm64 >> 2
                sub = pm64 & Int64(3)
                st_pack_base = mST.iterator.toint() + m_pack * Int64(st_stride_m) * Int64(4)
                gc0 = c_base + Int64(lane_id << 1)
                gc1 = gc0 + Int64(1)
                if gc0 < c64:
                    sb0 = st_pack_base + gc0 * Int64(4)
                    _st_global_u8(sb0 + sub, exp_lo)
                    if (pm64 + Int64(1)) == m_blocks:
                        if sub < Int64(3):
                            _st_global_u8(sb0 + Int64(3), Uint32(0))
                        if sub < Int64(2):
                            _st_global_u8(sb0 + Int64(2), Uint32(0))
                        if sub < Int64(1):
                            _st_global_u8(sb0 + Int64(1), Uint32(0))
                if gc1 < c64:
                    sb1 = st_pack_base + gc1 * Int64(4)
                    _st_global_u8(sb1 + sub, exp_hi)
                    if (pm64 + Int64(1)) == m_blocks:
                        if sub < Int64(3):
                            _st_global_u8(sb1 + Int64(3), Uint32(0))
                        if sub < Int64(2):
                            _st_global_u8(sb1 + Int64(2), Uint32(0))
                        if sub < Int64(1):
                            _st_global_u8(sb1 + Int64(1), Uint32(0))
            cute.arch.barrier()

            inv0, inv1, inv2, inv3 = _ld_shared_v4_f32(s_inv_base + Uint32((sl << 3) << 2))
            inv4, inv5, inv6, inv7 = _ld_shared_v4_f32(s_inv_base + Uint32(((sl << 3) + 4) << 2))

            t0, t1, t2, t3 = _transpose_4x4_u8(
                _quant4_bf16x2_col_scales(a0, a1, inv0, inv1, inv2, inv3),
                _quant4_bf16x2_col_scales(b0, b1, inv0, inv1, inv2, inv3),
                _quant4_bf16x2_col_scales(d0, d1, inv0, inv1, inv2, inv3),
                _quant4_bf16x2_col_scales(e0, e1, inv0, inv1, inv2, inv3),
            )
            t4, t5, t6, t7 = _transpose_4x4_u8(
                _quant4_bf16x2_col_scales(a2, a3, inv4, inv5, inv6, inv7),
                _quant4_bf16x2_col_scales(b2, b3, inv4, inv5, inv6, inv7),
                _quant4_bf16x2_col_scales(d2, d3, inv4, inv5, inv6, inv7),
                _quant4_bf16x2_col_scales(e2, e3, inv4, inv5, inv6, inv7),
            )

            r_swiz = r_blk ^ (sl & 4)
            c_loc0 = sl << 3
            _st_shared_u32(s_qt_base + Uint32(((c_loc0 + 0) * 33 + r_swiz) << 2), t0)
            _st_shared_u32(s_qt_base + Uint32(((c_loc0 + 1) * 33 + r_swiz) << 2), t1)
            _st_shared_u32(s_qt_base + Uint32(((c_loc0 + 2) * 33 + r_swiz) << 2), t2)
            _st_shared_u32(s_qt_base + Uint32(((c_loc0 + 3) * 33 + r_swiz) << 2), t3)
            _st_shared_u32(s_qt_base + Uint32(((c_loc0 + 4) * 33 + r_swiz) << 2), t4)
            _st_shared_u32(s_qt_base + Uint32(((c_loc0 + 5) * 33 + r_swiz) << 2), t5)
            _st_shared_u32(s_qt_base + Uint32(((c_loc0 + 6) * 33 + r_swiz) << 2), t6)
            _st_shared_u32(s_qt_base + Uint32(((c_loc0 + 7) * 33 + r_swiz) << 2), t7)
            cute.arch.barrier()

            qt_base = mQT.iterator.toint() + m_base + Int64(sl << 4)
            for p in cutlass.range_constexpr(2):
                c_loc = (warp_id << 3) + (p << 2) + qw
                g_col = c_base + Int64(c_loc)
                if g_col < c64:
                    swiz = (c_loc >> 3) & 4
                    r_base_s = (sl << 2) ^ swiz
                    row_smem = s_qt_base + Uint32((c_loc * 33 + r_base_s) << 2)
                    v0 = _ld_shared_u32(row_smem)
                    v1 = _ld_shared_u32(row_smem + Uint32(4))
                    v2 = _ld_shared_u32(row_smem + Uint32(8))
                    v3 = _ld_shared_u32(row_smem + Uint32(12))
                    _st_global_cs_v4_u32(qt_base + g_col * mp64, v0, v1, v2, v3)

            cute.arch.griddepcontrol_launch_dependents()

    class _Sm100Fp8ColQuant128x1Packed:
        """SM100 128x1 non-transposed col-wise BF16->FP8 quantizer emitting TN packed UE8M0 scales."""

        def __init__(self):
            self.u32_ty = cutlass.Uint32
            self.f32_ty = cutlass.Float32

        @cute.jit
        def __call__(self, mX, mQ, mS, stream):
            m = cute.size(mX, mode=[0])
            c = cute.size(mX, mode=[1])
            m_pad = cute.size(mQ, mode=[0])
            s_stride_m = mS.stride[0]
            m_blocks = m_pad >> 7
            c_blocks = cute.ceil_div(c, 64)

            @cute.struct
            class SharedStorage:
                s_wm: cute.struct.Align[cute.struct.MemRange[self.u32_ty, 8 * 32], 16]
                s_inv: cute.struct.Align[cute.struct.MemRange[self.f32_ty, 64], 16]

            self.shared_storage = SharedStorage
            self.kernel(mX, mQ, mS, m, c, m_pad, s_stride_m).launch(
                grid=(m_blocks, c_blocks, 1),
                block=(256, 1, 1),
                stream=stream,
                use_pdl=True,
            )

        @cute.kernel
        def kernel(self, mX, mQ, mS, m, c, m_pad, s_stride_m):
            tidx, _, _ = cute.arch.thread_idx()
            pid_m, pid_c, _ = cute.arch.block_idx()
            warp_id = tidx >> 5
            lane_id = tidx & 31
            qw = lane_id >> 3
            sl = lane_id & 7

            smem = cutlass.utils.SmemAllocator()
            storage = smem.allocate(self.shared_storage)
            s_wm_base = Uint32(storage.s_wm.data_ptr().toint())
            s_inv_base = Uint32(storage.s_inv.data_ptr().toint())

            cute.arch.griddepcontrol_wait()

            m64 = Int64(m)
            c64 = Int64(c)
            mp64 = Int64(m_pad)
            m_blocks = mp64 >> 7
            c_base = Int64(pid_c) << 6
            m_base = Int64(pid_m) << 7
            col_off = c_base + Int64(sl << 3)
            c_valid = col_off < c64

            r_blk = (warp_id << 2) + qw
            r0 = m_base + Int64(r_blk << 2)
            row_bytes = c64 << 1

            a0 = Uint32(0); a1 = Uint32(0); a2 = Uint32(0); a3 = Uint32(0)
            b0 = Uint32(0); b1 = Uint32(0); b2 = Uint32(0); b3 = Uint32(0)
            d0 = Uint32(0); d1 = Uint32(0); d2 = Uint32(0); d3 = Uint32(0)
            e0 = Uint32(0); e1 = Uint32(0); e2 = Uint32(0); e3 = Uint32(0)

            if c_valid:
                x_col_base = mX.iterator.toint() + (col_off << 1)
                if r0 < m64:
                    a0, a1, a2, a3 = _ld_global_v4_u32(x_col_base + r0 * row_bytes)
                if (r0 + Int64(1)) < m64:
                    b0, b1, b2, b3 = _ld_global_v4_u32(x_col_base + (r0 + Int64(1)) * row_bytes)
                if (r0 + Int64(2)) < m64:
                    d0, d1, d2, d3 = _ld_global_v4_u32(x_col_base + (r0 + Int64(2)) * row_bytes)
                if (r0 + Int64(3)) < m64:
                    e0, e1, e2, e3 = _ld_global_v4_u32(x_col_base + (r0 + Int64(3)) * row_bytes)

            mx0 = _bf16x2_abs_max4(a0, b0, d0, e0)
            mx1 = _bf16x2_abs_max4(a1, b1, d1, e1)
            mx2 = _bf16x2_abs_max4(a2, b2, d2, e2)
            mx3 = _bf16x2_abs_max4(a3, b3, d3, e3)

            for sh in cutlass.range_constexpr(2):
                off = Int32(8 if sh == 0 else 16)
                mx0 = _bf16x2_max2(mx0, _shfl_bfly_u32(mx0, off))
                mx1 = _bf16x2_max2(mx1, _shfl_bfly_u32(mx1, off))
                mx2 = _bf16x2_max2(mx2, _shfl_bfly_u32(mx2, off))
                mx3 = _bf16x2_max2(mx3, _shfl_bfly_u32(mx3, off))

            if qw == 0:
                wm_base = s_wm_base + Uint32(((warp_id << 5) + (sl << 2)) << 2)
                _st_shared_v4_u32(wm_base, mx0, mx1, mx2, mx3)
            cute.arch.barrier()

            if warp_id == 0:
                col_mx = _ld_shared_u32(s_wm_base + Uint32(lane_id << 2))
                for w in cutlass.range_constexpr(1, 8):
                    col_mx = _bf16x2_max2(
                        col_mx, _ld_shared_u32(s_wm_base + Uint32(((w << 5) + lane_id) << 2))
                    )
                f_lo, f_hi = _unpack_bf16x2(col_mx)
                inv_lo, exp_lo = _fp8_ue8m0_from_amax_f32(f_lo, amax_floor=FP8_BWD_SCALE_FLOOR)
                inv_hi, exp_hi = _fp8_ue8m0_from_amax_f32(f_hi, amax_floor=FP8_BWD_SCALE_FLOOR)
                _st_shared_f32(s_inv_base + Uint32((lane_id << 1) << 2), inv_lo)
                _st_shared_f32(s_inv_base + Uint32(((lane_id << 1) + 1) << 2), inv_hi)

                pm64 = Int64(pid_m)
                m_pack = pm64 >> 2
                sub = pm64 & Int64(3)
                s_pack_base = mS.iterator.toint() + m_pack * Int64(s_stride_m) * Int64(4)
                gc0 = c_base + Int64(lane_id << 1)
                gc1 = gc0 + Int64(1)
                if gc0 < c64:
                    sb0 = s_pack_base + gc0 * Int64(4)
                    _st_global_u8(sb0 + sub, exp_lo)
                    if (pm64 + Int64(1)) == m_blocks:
                        if sub < Int64(3):
                            _st_global_u8(sb0 + Int64(3), Uint32(0))
                        if sub < Int64(2):
                            _st_global_u8(sb0 + Int64(2), Uint32(0))
                        if sub < Int64(1):
                            _st_global_u8(sb0 + Int64(1), Uint32(0))
                if gc1 < c64:
                    sb1 = s_pack_base + gc1 * Int64(4)
                    _st_global_u8(sb1 + sub, exp_hi)
                    if (pm64 + Int64(1)) == m_blocks:
                        if sub < Int64(3):
                            _st_global_u8(sb1 + Int64(3), Uint32(0))
                        if sub < Int64(2):
                            _st_global_u8(sb1 + Int64(2), Uint32(0))
                        if sub < Int64(1):
                            _st_global_u8(sb1 + Int64(1), Uint32(0))
            cute.arch.barrier()

            if c_valid:
                inv0, inv1, inv2, inv3 = _ld_shared_v4_f32(s_inv_base + Uint32((sl << 3) << 2))
                inv4, inv5, inv6, inv7 = _ld_shared_v4_f32(s_inv_base + Uint32(((sl << 3) + 4) << 2))
                q_col_base = mQ.iterator.toint() + col_off
                _st_global_cs_v2_u32(
                    q_col_base + r0 * c64,
                    _quant4_bf16x2_col_scales(a0, a1, inv0, inv1, inv2, inv3),
                    _quant4_bf16x2_col_scales(a2, a3, inv4, inv5, inv6, inv7),
                )
                _st_global_cs_v2_u32(
                    q_col_base + (r0 + Int64(1)) * c64,
                    _quant4_bf16x2_col_scales(b0, b1, inv0, inv1, inv2, inv3),
                    _quant4_bf16x2_col_scales(b2, b3, inv4, inv5, inv6, inv7),
                )
                _st_global_cs_v2_u32(
                    q_col_base + (r0 + Int64(2)) * c64,
                    _quant4_bf16x2_col_scales(d0, d1, inv0, inv1, inv2, inv3),
                    _quant4_bf16x2_col_scales(d2, d3, inv4, inv5, inv6, inv7),
                )
                _st_global_cs_v2_u32(
                    q_col_base + (r0 + Int64(3)) * c64,
                    _quant4_bf16x2_col_scales(e0, e1, inv0, inv1, inv2, inv3),
                    _quant4_bf16x2_col_scales(e2, e3, inv4, inv5, inv6, inv7),
                )

            cute.arch.griddepcontrol_launch_dependents()

    class _Sm100Fp8DualRowColTQuant:
        """Register-buffered single-read 128x128 dual quantizer emitting BOTH 1x128 row & 128x1 col_t."""

        def __init__(self):
            self.u32_ty = cutlass.Uint32
            self.f32_ty = cutlass.Float32

        @cute.jit
        def __call__(self, mX, mQR, mSR, mQT, mST, stream):
            m = cute.size(mX, mode=[0])
            c = cute.size(mX, mode=[1])
            m_pad = cute.size(mQT, mode=[1])
            sr_stride_c = mSR.stride[1]
            st_stride_m = mST.stride[1]
            m_blocks = m_pad >> 7
            c_blocks = c >> 7

            @cute.struct
            class SharedStorage:
                s_qt: cute.struct.Align[cute.struct.MemRange[self.u32_ty, 128 * 33], 128]
                s_inv: cute.struct.Align[cute.struct.MemRange[self.f32_ty, 128], 16]

            self.shared_storage = SharedStorage
            self.kernel(mX, mQR, mSR, mQT, mST, m, c, m_pad, sr_stride_c, st_stride_m).launch(
                grid=(c_blocks, m_blocks, 1),
                block=(256, 1, 1),
                stream=stream,
                use_pdl=True,
            )

        @cute.kernel
        def kernel(self, mX, mQR, mSR, mQT, mST, m, c, m_pad, sr_stride_c, st_stride_m):
            tidx, _, _ = cute.arch.thread_idx()
            pid_c, pid_m, _ = cute.arch.block_idx()
            warp_id = tidx >> 5
            lane_id = tidx & 31
            qw = lane_id >> 3
            sl = lane_id & 7

            smem = cutlass.utils.SmemAllocator()
            storage = smem.allocate(self.shared_storage)
            s_qt_base = Uint32(storage.s_qt.data_ptr().toint())
            s_inv_base = Uint32(storage.s_inv.data_ptr().toint())

            cute.arch.griddepcontrol_wait()

            m64 = Int64(m)
            c64 = Int64(c)
            mp64 = Int64(m_pad)
            m_blocks = mp64 >> 7
            c_blocks = c64 >> 7
            c_base = Int64(pid_c) << 7
            m_base = Int64(pid_m) << 7
            pc64 = Int64(pid_c)
            c_pack = pc64 >> 2
            c_sub = pc64 & Int64(3)

            r_blk = (warp_id << 2) + qw
            r0 = m_base + Int64(r_blk << 2)
            x_col_base = mX.iterator.toint() + ((c_base + Int64(sl << 4)) << 1)
            qr_col_base = mQR.iterator.toint() + c_base + Int64(sl << 4)
            sr_pack_base = mSR.iterator.toint() + c_pack * Int64(sr_stride_c) * Int64(4)
            row_bytes = c64 << 1

            a0 = Uint32(0); a1 = Uint32(0); a2 = Uint32(0); a3 = Uint32(0)
            a4 = Uint32(0); a5 = Uint32(0); a6 = Uint32(0); a7 = Uint32(0)
            b0 = Uint32(0); b1 = Uint32(0); b2 = Uint32(0); b3 = Uint32(0)
            b4 = Uint32(0); b5 = Uint32(0); b6 = Uint32(0); b7 = Uint32(0)
            d0 = Uint32(0); d1 = Uint32(0); d2 = Uint32(0); d3 = Uint32(0)
            d4 = Uint32(0); d5 = Uint32(0); d6 = Uint32(0); d7 = Uint32(0)
            e0 = Uint32(0); e1 = Uint32(0); e2 = Uint32(0); e3 = Uint32(0)
            e4 = Uint32(0); e5 = Uint32(0); e6 = Uint32(0); e7 = Uint32(0)

            if r0 < m64:
                p = x_col_base + r0 * row_bytes
                a0, a1, a2, a3 = _ld_global_v4_u32(p)
                a4, a5, a6, a7 = _ld_global_v4_u32(p + Int64(16))
            if (r0 + Int64(1)) < m64:
                p = x_col_base + (r0 + Int64(1)) * row_bytes
                b0, b1, b2, b3 = _ld_global_v4_u32(p)
                b4, b5, b6, b7 = _ld_global_v4_u32(p + Int64(16))
            if (r0 + Int64(2)) < m64:
                p = x_col_base + (r0 + Int64(2)) * row_bytes
                d0, d1, d2, d3 = _ld_global_v4_u32(p)
                d4, d5, d6, d7 = _ld_global_v4_u32(p + Int64(16))
            if (r0 + Int64(3)) < m64:
                p = x_col_base + (r0 + Int64(3)) * row_bytes
                e0, e1, e2, e3 = _ld_global_v4_u32(p)
                e4, e5, e6, e7 = _ld_global_v4_u32(p + Int64(16))

            for ri, (u0, u1, u2, u3, u4, u5, u6, u7) in (
                (0, (a0, a1, a2, a3, a4, a5, a6, a7)),
                (1, (b0, b1, b2, b3, b4, b5, b6, b7)),
                (2, (d0, d1, d2, d3, d4, d5, d6, d7)),
                (3, (e0, e1, e2, e3, e4, e5, e6, e7)),
            ):
                g_row = r0 + Int64(ri)
                q0, q1, q2, q3, e_row = _fp8_quant16_bf16_qwarp_ue8m0(
                    u0, u1, u2, u3, u4, u5, u6, u7, amax_floor=FP8_BWD_SCALE_FLOOR
                )
                if g_row < m64:
                    _st_global_cs_v4_u32(qr_col_base + g_row * c64, q0, q1, q2, q3)
                    if sl == 0:
                        sr_b = sr_pack_base + g_row * Int64(4)
                        _st_global_u8(sr_b + c_sub, e_row)
                        if (pc64 + Int64(1)) == c_blocks:
                            if c_sub < Int64(3):
                                _st_global_u8(sr_b + Int64(3), Uint32(0))
                            if c_sub < Int64(2):
                                _st_global_u8(sr_b + Int64(2), Uint32(0))
                            if c_sub < Int64(1):
                                _st_global_u8(sr_b + Int64(1), Uint32(0))

            mx0 = _bf16x2_abs_max4(a0, b0, d0, e0)
            mx1 = _bf16x2_abs_max4(a1, b1, d1, e1)
            mx2 = _bf16x2_abs_max4(a2, b2, d2, e2)
            mx3 = _bf16x2_abs_max4(a3, b3, d3, e3)
            mx4 = _bf16x2_abs_max4(a4, b4, d4, e4)
            mx5 = _bf16x2_abs_max4(a5, b5, d5, e5)
            mx6 = _bf16x2_abs_max4(a6, b6, d6, e6)
            mx7 = _bf16x2_abs_max4(a7, b7, d7, e7)

            for sh in cutlass.range_constexpr(2):
                off = Int32(8 if sh == 0 else 16)
                mx0 = _bf16x2_max2(mx0, _shfl_bfly_u32(mx0, off))
                mx1 = _bf16x2_max2(mx1, _shfl_bfly_u32(mx1, off))
                mx2 = _bf16x2_max2(mx2, _shfl_bfly_u32(mx2, off))
                mx3 = _bf16x2_max2(mx3, _shfl_bfly_u32(mx3, off))
                mx4 = _bf16x2_max2(mx4, _shfl_bfly_u32(mx4, off))
                mx5 = _bf16x2_max2(mx5, _shfl_bfly_u32(mx5, off))
                mx6 = _bf16x2_max2(mx6, _shfl_bfly_u32(mx6, off))
                mx7 = _bf16x2_max2(mx7, _shfl_bfly_u32(mx7, off))

            if qw == 0:
                wm = s_qt_base + Uint32(((warp_id << 6) + (sl << 3)) << 2)
                _st_shared_v4_u32(wm, mx0, mx1, mx2, mx3)
                _st_shared_v4_u32(wm + Uint32(16), mx4, mx5, mx6, mx7)
            cute.arch.barrier()

            if warp_id < 2:
                pair_idx = (warp_id << 5) + lane_id
                col_mx = _ld_shared_u32(s_qt_base + Uint32(pair_idx << 2))
                for w in cutlass.range_constexpr(1, 8):
                    col_mx = _bf16x2_max2(
                        col_mx, _ld_shared_u32(s_qt_base + Uint32(((w << 6) + pair_idx) << 2))
                    )
                f_lo, f_hi = _unpack_bf16x2(col_mx)
                inv_lo, exp_lo = _fp8_ue8m0_from_amax_f32(f_lo, amax_floor=FP8_BWD_SCALE_FLOOR)
                inv_hi, exp_hi = _fp8_ue8m0_from_amax_f32(f_hi, amax_floor=FP8_BWD_SCALE_FLOOR)
                _st_shared_f32(s_inv_base + Uint32((pair_idx << 1) << 2), inv_lo)
                _st_shared_f32(s_inv_base + Uint32(((pair_idx << 1) + 1) << 2), inv_hi)

                pm64 = Int64(pid_m)
                m_pack = pm64 >> 2
                sub = pm64 & Int64(3)
                st_pack_base = mST.iterator.toint() + m_pack * Int64(st_stride_m) * Int64(4)
                gc0 = c_base + Int64(pair_idx << 1)
                sb0 = st_pack_base + gc0 * Int64(4)
                sb1 = sb0 + Int64(4)
                _st_global_u8(sb0 + sub, exp_lo)
                _st_global_u8(sb1 + sub, exp_hi)
                if (pm64 + Int64(1)) == m_blocks:
                    if sub < Int64(3):
                        _st_global_u8(sb0 + Int64(3), Uint32(0))
                        _st_global_u8(sb1 + Int64(3), Uint32(0))
                    if sub < Int64(2):
                        _st_global_u8(sb0 + Int64(2), Uint32(0))
                        _st_global_u8(sb1 + Int64(2), Uint32(0))
                    if sub < Int64(1):
                        _st_global_u8(sb0 + Int64(1), Uint32(0))
                        _st_global_u8(sb1 + Int64(1), Uint32(0))
            cute.arch.barrier()

            inv0, inv1, inv2, inv3 = _ld_shared_v4_f32(s_inv_base + Uint32((sl << 4) << 2))
            inv4, inv5, inv6, inv7 = _ld_shared_v4_f32(s_inv_base + Uint32(((sl << 4) + 4) << 2))
            inv8, inv9, inv10, inv11 = _ld_shared_v4_f32(s_inv_base + Uint32(((sl << 4) + 8) << 2))
            inv12, inv13, inv14, inv15 = _ld_shared_v4_f32(s_inv_base + Uint32(((sl << 4) + 12) << 2))

            t0, t1, t2, t3 = _transpose_4x4_u8(
                _quant4_bf16x2_col_scales(a0, a1, inv0, inv1, inv2, inv3),
                _quant4_bf16x2_col_scales(b0, b1, inv0, inv1, inv2, inv3),
                _quant4_bf16x2_col_scales(d0, d1, inv0, inv1, inv2, inv3),
                _quant4_bf16x2_col_scales(e0, e1, inv0, inv1, inv2, inv3),
            )
            t4, t5, t6, t7 = _transpose_4x4_u8(
                _quant4_bf16x2_col_scales(a2, a3, inv4, inv5, inv6, inv7),
                _quant4_bf16x2_col_scales(b2, b3, inv4, inv5, inv6, inv7),
                _quant4_bf16x2_col_scales(d2, d3, inv4, inv5, inv6, inv7),
                _quant4_bf16x2_col_scales(e2, e3, inv4, inv5, inv6, inv7),
            )
            t8, t9, t10, t11 = _transpose_4x4_u8(
                _quant4_bf16x2_col_scales(a4, a5, inv8, inv9, inv10, inv11),
                _quant4_bf16x2_col_scales(b4, b5, inv8, inv9, inv10, inv11),
                _quant4_bf16x2_col_scales(d4, d5, inv8, inv9, inv10, inv11),
                _quant4_bf16x2_col_scales(e4, e5, inv8, inv9, inv10, inv11),
            )
            t12, t13, t14, t15 = _transpose_4x4_u8(
                _quant4_bf16x2_col_scales(a6, a7, inv12, inv13, inv14, inv15),
                _quant4_bf16x2_col_scales(b6, b7, inv12, inv13, inv14, inv15),
                _quant4_bf16x2_col_scales(d6, d7, inv12, inv13, inv14, inv15),
                _quant4_bf16x2_col_scales(e6, e7, inv12, inv13, inv14, inv15),
            )

            r_swiz = r_blk ^ ((sl >> 1) << 2)
            c0 = sl << 4
            _st_shared_u32(s_qt_base + Uint32(((c0 + 0) * 33 + r_swiz) << 2), t0)
            _st_shared_u32(s_qt_base + Uint32(((c0 + 1) * 33 + r_swiz) << 2), t1)
            _st_shared_u32(s_qt_base + Uint32(((c0 + 2) * 33 + r_swiz) << 2), t2)
            _st_shared_u32(s_qt_base + Uint32(((c0 + 3) * 33 + r_swiz) << 2), t3)
            _st_shared_u32(s_qt_base + Uint32(((c0 + 4) * 33 + r_swiz) << 2), t4)
            _st_shared_u32(s_qt_base + Uint32(((c0 + 5) * 33 + r_swiz) << 2), t5)
            _st_shared_u32(s_qt_base + Uint32(((c0 + 6) * 33 + r_swiz) << 2), t6)
            _st_shared_u32(s_qt_base + Uint32(((c0 + 7) * 33 + r_swiz) << 2), t7)
            _st_shared_u32(s_qt_base + Uint32(((c0 + 8) * 33 + r_swiz) << 2), t8)
            _st_shared_u32(s_qt_base + Uint32(((c0 + 9) * 33 + r_swiz) << 2), t9)
            _st_shared_u32(s_qt_base + Uint32(((c0 + 10) * 33 + r_swiz) << 2), t10)
            _st_shared_u32(s_qt_base + Uint32(((c0 + 11) * 33 + r_swiz) << 2), t11)
            _st_shared_u32(s_qt_base + Uint32(((c0 + 12) * 33 + r_swiz) << 2), t12)
            _st_shared_u32(s_qt_base + Uint32(((c0 + 13) * 33 + r_swiz) << 2), t13)
            _st_shared_u32(s_qt_base + Uint32(((c0 + 14) * 33 + r_swiz) << 2), t14)
            _st_shared_u32(s_qt_base + Uint32(((c0 + 15) * 33 + r_swiz) << 2), t15)
            cute.arch.barrier()

            qt_row_off = mQT.iterator.toint() + m_base + Int64(sl << 4)
            for p in cutlass.range_constexpr(4):
                c_loc = (warp_id << 4) + (p << 2) + qw
                swiz = (c_loc >> 5) << 2
                r_base_s = (sl << 2) ^ swiz
                row_smem = s_qt_base + Uint32((c_loc * 33 + r_base_s) << 2)
                v0 = _ld_shared_u32(row_smem)
                v1 = _ld_shared_u32(row_smem + Uint32(4))
                v2 = _ld_shared_u32(row_smem + Uint32(8))
                v3 = _ld_shared_u32(row_smem + Uint32(12))
                _st_global_cs_v4_u32(qt_row_off + (c_base + Int64(c_loc)) * mp64, v0, v1, v2, v3)

            cute.arch.griddepcontrol_launch_dependents()

    class _Sm100Fp8WeightQuant128x128NN:
        """Zero-transpose 128x128 weight quantizer emitting NN packed UE8M0 scales [B, ceil(N/512), K]."""

        def __init__(self, in_f32: bool):
            self.in_f32 = in_f32
            self.f32_ty = cutlass.Float32

        @cute.jit
        def __call__(self, mW, mQ, mSnn, stream):
            b = cute.size(mW, mode=[0])
            n = cute.size(mW, mode=[1])
            k = cute.size(mW, mode=[2])
            s_stride_b = mSnn.stride[0]
            s_stride_n = mSnn.stride[1]
            n_tiles = n >> 7
            k_tiles = cute.ceil_div(k, 128)

            @cute.struct
            class SharedStorage:
                warp_max: cute.struct.Align[cute.struct.MemRange[self.f32_ty, 16], 16]

            self.shared_storage = SharedStorage
            self.kernel(mW, mQ, mSnn, n, k, s_stride_b, s_stride_n).launch(
                grid=(k_tiles, n_tiles, b),
                block=(512, 1, 1),
                stream=stream,
                use_pdl=True,
            )

        @cute.kernel
        def kernel(self, mW, mQ, mSnn, n, k, s_stride_b, s_stride_n):
            tidx, _, _ = cute.arch.thread_idx()
            tile_k, tile_n, bid_b = cute.arch.block_idx()
            warp_id = tidx >> 5
            lane_id = tidx & 31
            local_r = tidx >> 3
            col_c = tidx & 7

            smem = cutlass.utils.SmemAllocator()
            storage = smem.allocate(self.shared_storage)
            smem_u32 = Uint32(storage.warp_max.data_ptr().toint())

            cute.arch.griddepcontrol_wait()

            b64 = Int64(bid_b)
            n64 = Int64(n)
            k64 = Int64(k)
            n_tiles = n64 >> 7
            n_base = Int64(tile_n) << 7
            k_base = Int64(tile_k) << 7
            col_off = k_base + Int64(col_c << 4)
            col_ok = col_off < k64

            elem_shift = 2 if self.in_f32 else 1
            w_batch_base = mW.iterator.toint() + b64 * (n64 * (k64 << elem_shift))
            q_batch_base = mQ.iterator.toint() + b64 * (n64 * k64)

            max_bf16x2 = Uint32(0)
            r0 = n_base + Int64(local_r)
            r1 = r0 + Int64(64)

            u0 = Uint32(0); u1 = Uint32(0); u2 = Uint32(0); u3 = Uint32(0)
            u4 = Uint32(0); u5 = Uint32(0); u6 = Uint32(0); u7 = Uint32(0)
            v0 = Uint32(0); v1 = Uint32(0); v2 = Uint32(0); v3 = Uint32(0)
            v4 = Uint32(0); v5 = Uint32(0); v6 = Uint32(0); v7 = Uint32(0)

            if cutlass.const_expr(self.in_f32):
                if col_ok:
                    w_addr0 = w_batch_base + (r0 * k64 + col_off) * Int64(4)
                    f0, f1, f2, f3 = _ld_global_v4_f32(w_addr0)
                    f4, f5, f6, f7 = _ld_global_v4_f32(w_addr0 + Int64(16))
                    u0, u1, u2, u3, max_bf16x2 = _round8_f32_to_bf16x2_and_amax(
                        f0, f1, f2, f3, f4, f5, f6, f7, max_bf16x2
                    )
                    f0, f1, f2, f3 = _ld_global_v4_f32(w_addr0 + Int64(32))
                    f4, f5, f6, f7 = _ld_global_v4_f32(w_addr0 + Int64(48))
                    u4, u5, u6, u7, max_bf16x2 = _round8_f32_to_bf16x2_and_amax(
                        f0, f1, f2, f3, f4, f5, f6, f7, max_bf16x2
                    )
                    w_addr1 = w_batch_base + (r1 * k64 + col_off) * Int64(4)
                    f0, f1, f2, f3 = _ld_global_v4_f32(w_addr1)
                    f4, f5, f6, f7 = _ld_global_v4_f32(w_addr1 + Int64(16))
                    v0, v1, v2, v3, max_bf16x2 = _round8_f32_to_bf16x2_and_amax(
                        f0, f1, f2, f3, f4, f5, f6, f7, max_bf16x2
                    )
                    f0, f1, f2, f3 = _ld_global_v4_f32(w_addr1 + Int64(32))
                    f4, f5, f6, f7 = _ld_global_v4_f32(w_addr1 + Int64(48))
                    v4, v5, v6, v7, max_bf16x2 = _round8_f32_to_bf16x2_and_amax(
                        f0, f1, f2, f3, f4, f5, f6, f7, max_bf16x2
                    )
            else:
                if col_ok:
                    w_addr0 = w_batch_base + (r0 * k64 + col_off) * Int64(2)
                    u0, u1, u2, u3 = _ld_global_v4_u32(w_addr0)
                    u4, u5, u6, u7 = _ld_global_v4_u32(w_addr0 + Int64(16))
                    w_addr1 = w_batch_base + (r1 * k64 + col_off) * Int64(2)
                    v0, v1, v2, v3 = _ld_global_v4_u32(w_addr1)
                    v4, v5, v6, v7 = _ld_global_v4_u32(w_addr1 + Int64(16))
                max_bf16x2 = _bf16x16_max_bf16x2(u0, u1, u2, u3, u4, u5, u6, u7, max_bf16x2)
                max_bf16x2 = _bf16x16_max_bf16x2(v0, v1, v2, v3, v4, v5, v6, v7, max_bf16x2)

            local_max = _bf16x2_to_max_f32(max_bf16x2)
            w_max = _warp_redux_max_f32(local_max)
            if lane_id == 0:
                _st_shared_f32(smem_u32 + Uint32(warp_id << 2), w_max)
            cute.arch.barrier()

            if warp_id == 0:
                wm_val = Float32(0.0)
                if lane_id < 16:
                    wm_val = _ld_shared_f32(smem_u32 + Uint32(lane_id << 2))
                blk_max = _warp_redux_max_f32(wm_val)
                inv_sc_w0, exp_byte_w0 = _fp8_ue8m0_from_amax_f32(
                    blk_max, amax_floor=FP8_BWD_SCALE_FLOOR
                )
                if lane_id == 0:
                    _st_shared_f32(smem_u32, inv_sc_w0)
                    _st_shared_u32(smem_u32 + Uint32(4), exp_byte_w0)
            cute.arch.barrier()

            inv_sc = _ld_shared_f32(smem_u32)
            exp_byte = _ld_shared_u32(smem_u32 + Uint32(4))

            if col_ok:
                q0, q1 = _quant8_bf16x2_with_inv_scale(u0, u1, u2, u3, inv_sc)
                q2, q3 = _quant8_bf16x2_with_inv_scale(u4, u5, u6, u7, inv_sc)
                q_addr0 = q_batch_base + r0 * k64 + col_off
                if cutlass.const_expr(self.in_f32):
                    _st_global_v4_u32(q_addr0, q0, q1, q2, q3)
                else:
                    _st_global_cs_v4_u32(q_addr0, q0, q1, q2, q3)
                q0, q1 = _quant8_bf16x2_with_inv_scale(v0, v1, v2, v3, inv_sc)
                q2, q3 = _quant8_bf16x2_with_inv_scale(v4, v5, v6, v7, inv_sc)
                q_addr1 = q_batch_base + r1 * k64 + col_off
                if cutlass.const_expr(self.in_f32):
                    _st_global_v4_u32(q_addr1, q0, q1, q2, q3)
                else:
                    _st_global_cs_v4_u32(q_addr1, q0, q1, q2, q3)

            if tidx < 128:
                g_col = k_base + Int64(tidx)
                if g_col < k64:
                    tn64 = Int64(tile_n)
                    n_pack = tn64 >> 2
                    sub = tn64 & Int64(3)
                    s_word_byte = (
                        mSnn.iterator.toint()
                        + (b64 * Int64(s_stride_b) + n_pack * Int64(s_stride_n) + g_col) * Int64(4)
                    )
                    _st_global_u8(s_word_byte + sub, exp_byte)
                    if (tn64 + Int64(1)) == n_tiles:
                        if sub < Int64(3):
                            _st_global_u8(s_word_byte + Int64(3), Uint32(0))
                        if sub < Int64(2):
                            _st_global_u8(s_word_byte + Int64(2), Uint32(0))
                        if sub < Int64(1):
                            _st_global_u8(s_word_byte + Int64(1), Uint32(0))
            cute.arch.griddepcontrol_launch_dependents()

    class _Sm100Fp8WeightQuant128x128Transposed:
        """Single-pass 128x128 weight quant + bank-free SMEM transpose -> [B, K, N] + packed UE8M0."""

        def __init__(self, in_f32: bool):
            self.in_f32 = in_f32
            self.u32_ty = cutlass.Uint32
            self.f32_ty = cutlass.Float32

        @cute.jit
        def __call__(self, mW, mQT, mST, stream):
            b = cute.size(mW, mode=[0])
            n = cute.size(mW, mode=[1])
            k = cute.size(mW, mode=[2])
            s_stride_b = mST.stride[0]
            s_stride_n = mST.stride[2]
            n_tiles = n >> 7
            k_tiles = cute.ceil_div(k, 128)

            @cute.struct
            class SharedStorage:
                s_qt: cute.struct.Align[cute.struct.MemRange[self.u32_ty, 128 * 33], 128]
                warp_max: cute.struct.Align[cute.struct.MemRange[self.f32_ty, 8], 16]

            self.shared_storage = SharedStorage
            self.kernel(mW, mQT, mST, n, k, s_stride_b, s_stride_n).launch(
                grid=(k_tiles, n_tiles, b),
                block=(256, 1, 1),
                stream=stream,
                use_pdl=True,
            )

        @cute.kernel
        def kernel(self, mW, mQT, mST, n, k, s_stride_b, s_stride_n):
            tidx, _, _ = cute.arch.thread_idx()
            tile_k, tile_n, bid_b = cute.arch.block_idx()
            warp_id = tidx >> 5
            lane_id = tidx & 31
            qw = lane_id >> 3
            sl = lane_id & 7

            smem = cutlass.utils.SmemAllocator()
            storage = smem.allocate(self.shared_storage)
            s_qt_base = Uint32(storage.s_qt.data_ptr().toint())
            wm_u32 = Uint32(storage.warp_max.data_ptr().toint())

            cute.arch.griddepcontrol_wait()

            b64 = Int64(bid_b)
            n64 = Int64(n)
            k64 = Int64(k)
            n_tiles = n64 >> 7
            n_base = Int64(tile_n) << 7
            k_base = Int64(tile_k) << 7
            k_off = k_base + Int64(sl << 4)
            k_ok = k_off < k64

            elem_shift = 2 if self.in_f32 else 1
            w_batch_base = mW.iterator.toint() + b64 * (n64 * (k64 << elem_shift))
            qt_batch_base = mQT.iterator.toint() + b64 * (n64 * k64)

            r_blk = (warp_id << 2) + qw
            r0 = n_base + Int64(r_blk << 2)

            max_bf16x2 = Uint32(0)
            a0 = Uint32(0); a1 = Uint32(0); a2 = Uint32(0); a3 = Uint32(0)
            a4 = Uint32(0); a5 = Uint32(0); a6 = Uint32(0); a7 = Uint32(0)
            b0 = Uint32(0); b1 = Uint32(0); b2 = Uint32(0); b3 = Uint32(0)
            b4 = Uint32(0); b5 = Uint32(0); b6 = Uint32(0); b7 = Uint32(0)
            d0 = Uint32(0); d1 = Uint32(0); d2 = Uint32(0); d3 = Uint32(0)
            d4 = Uint32(0); d5 = Uint32(0); d6 = Uint32(0); d7 = Uint32(0)
            e0 = Uint32(0); e1 = Uint32(0); e2 = Uint32(0); e3 = Uint32(0)
            e4 = Uint32(0); e5 = Uint32(0); e6 = Uint32(0); e7 = Uint32(0)

            if cutlass.const_expr(self.in_f32):
                if k_ok:
                    p = w_batch_base + (r0 * k64 + k_off) * Int64(4)
                    f0, f1, f2, f3 = _ld_global_v4_f32(p)
                    f4, f5, f6, f7 = _ld_global_v4_f32(p + Int64(16))
                    a0, a1, a2, a3, max_bf16x2 = _round8_f32_to_bf16x2_and_amax(f0, f1, f2, f3, f4, f5, f6, f7, max_bf16x2)
                    f0, f1, f2, f3 = _ld_global_v4_f32(p + Int64(32))
                    f4, f5, f6, f7 = _ld_global_v4_f32(p + Int64(48))
                    a4, a5, a6, a7, max_bf16x2 = _round8_f32_to_bf16x2_and_amax(f0, f1, f2, f3, f4, f5, f6, f7, max_bf16x2)

                    p = w_batch_base + ((r0 + Int64(1)) * k64 + k_off) * Int64(4)
                    f0, f1, f2, f3 = _ld_global_v4_f32(p)
                    f4, f5, f6, f7 = _ld_global_v4_f32(p + Int64(16))
                    b0, b1, b2, b3, max_bf16x2 = _round8_f32_to_bf16x2_and_amax(f0, f1, f2, f3, f4, f5, f6, f7, max_bf16x2)
                    f0, f1, f2, f3 = _ld_global_v4_f32(p + Int64(32))
                    f4, f5, f6, f7 = _ld_global_v4_f32(p + Int64(48))
                    b4, b5, b6, b7, max_bf16x2 = _round8_f32_to_bf16x2_and_amax(f0, f1, f2, f3, f4, f5, f6, f7, max_bf16x2)

                    p = w_batch_base + ((r0 + Int64(2)) * k64 + k_off) * Int64(4)
                    f0, f1, f2, f3 = _ld_global_v4_f32(p)
                    f4, f5, f6, f7 = _ld_global_v4_f32(p + Int64(16))
                    d0, d1, d2, d3, max_bf16x2 = _round8_f32_to_bf16x2_and_amax(f0, f1, f2, f3, f4, f5, f6, f7, max_bf16x2)
                    f0, f1, f2, f3 = _ld_global_v4_f32(p + Int64(32))
                    f4, f5, f6, f7 = _ld_global_v4_f32(p + Int64(48))
                    d4, d5, d6, d7, max_bf16x2 = _round8_f32_to_bf16x2_and_amax(f0, f1, f2, f3, f4, f5, f6, f7, max_bf16x2)

                    p = w_batch_base + ((r0 + Int64(3)) * k64 + k_off) * Int64(4)
                    f0, f1, f2, f3 = _ld_global_v4_f32(p)
                    f4, f5, f6, f7 = _ld_global_v4_f32(p + Int64(16))
                    e0, e1, e2, e3, max_bf16x2 = _round8_f32_to_bf16x2_and_amax(f0, f1, f2, f3, f4, f5, f6, f7, max_bf16x2)
                    f0, f1, f2, f3 = _ld_global_v4_f32(p + Int64(32))
                    f4, f5, f6, f7 = _ld_global_v4_f32(p + Int64(48))
                    e4, e5, e6, e7, max_bf16x2 = _round8_f32_to_bf16x2_and_amax(f0, f1, f2, f3, f4, f5, f6, f7, max_bf16x2)
            else:
                if k_ok:
                    p = w_batch_base + (r0 * k64 + k_off) * Int64(2)
                    a0, a1, a2, a3 = _ld_global_v4_u32(p)
                    a4, a5, a6, a7 = _ld_global_v4_u32(p + Int64(16))
                    p = w_batch_base + ((r0 + Int64(1)) * k64 + k_off) * Int64(2)
                    b0, b1, b2, b3 = _ld_global_v4_u32(p)
                    b4, b5, b6, b7 = _ld_global_v4_u32(p + Int64(16))
                    p = w_batch_base + ((r0 + Int64(2)) * k64 + k_off) * Int64(2)
                    d0, d1, d2, d3 = _ld_global_v4_u32(p)
                    d4, d5, d6, d7 = _ld_global_v4_u32(p + Int64(16))
                    p = w_batch_base + ((r0 + Int64(3)) * k64 + k_off) * Int64(2)
                    e0, e1, e2, e3 = _ld_global_v4_u32(p)
                    e4, e5, e6, e7 = _ld_global_v4_u32(p + Int64(16))
                max_bf16x2 = _bf16x16_max_bf16x2(a0, a1, a2, a3, a4, a5, a6, a7, max_bf16x2)
                max_bf16x2 = _bf16x16_max_bf16x2(b0, b1, b2, b3, b4, b5, b6, b7, max_bf16x2)
                max_bf16x2 = _bf16x16_max_bf16x2(d0, d1, d2, d3, d4, d5, d6, d7, max_bf16x2)
                max_bf16x2 = _bf16x16_max_bf16x2(e0, e1, e2, e3, e4, e5, e6, e7, max_bf16x2)

            local_max = _bf16x2_to_max_f32(max_bf16x2)
            w_max = _warp_redux_max_f32(local_max)
            if lane_id == 0:
                _st_shared_f32(wm_u32 + Uint32(warp_id << 2), w_max)
            cute.arch.barrier()

            if warp_id == 0:
                wm_val = Float32(0.0)
                if lane_id < 8:
                    wm_val = _ld_shared_f32(wm_u32 + Uint32(lane_id << 2))
                blk_max = _warp_redux_max_f32(wm_val)
                inv_sc_w0, exp_byte_w0 = _fp8_ue8m0_from_amax_f32(
                    blk_max, amax_floor=FP8_BWD_SCALE_FLOOR
                )
                if lane_id == 0:
                    _st_shared_f32(wm_u32, inv_sc_w0)
                    _st_shared_u32(wm_u32 + Uint32(4), exp_byte_w0)
            cute.arch.barrier()

            inv_sc = _ld_shared_f32(wm_u32)
            exp_byte = _ld_shared_u32(wm_u32 + Uint32(4))

            qa0, qa1 = _quant8_bf16x2_with_inv_scale(a0, a1, a2, a3, inv_sc)
            qa2, qa3 = _quant8_bf16x2_with_inv_scale(a4, a5, a6, a7, inv_sc)
            qb0, qb1 = _quant8_bf16x2_with_inv_scale(b0, b1, b2, b3, inv_sc)
            qb2, qb3 = _quant8_bf16x2_with_inv_scale(b4, b5, b6, b7, inv_sc)
            qd0, qd1 = _quant8_bf16x2_with_inv_scale(d0, d1, d2, d3, inv_sc)
            qd2, qd3 = _quant8_bf16x2_with_inv_scale(d4, d5, d6, d7, inv_sc)
            qe0, qe1 = _quant8_bf16x2_with_inv_scale(e0, e1, e2, e3, inv_sc)
            qe2, qe3 = _quant8_bf16x2_with_inv_scale(e4, e5, e6, e7, inv_sc)

            t0, t1, t2, t3 = _transpose_4x4_u8(qa0, qb0, qd0, qe0)
            t4, t5, t6, t7 = _transpose_4x4_u8(qa1, qb1, qd1, qe1)
            t8, t9, t10, t11 = _transpose_4x4_u8(qa2, qb2, qd2, qe2)
            t12, t13, t14, t15 = _transpose_4x4_u8(qa3, qb3, qd3, qe3)

            r_swiz = r_blk ^ ((sl >> 1) << 2)
            c0 = sl << 4
            _st_shared_u32(s_qt_base + Uint32(((c0 + 0) * 33 + r_swiz) << 2), t0)
            _st_shared_u32(s_qt_base + Uint32(((c0 + 1) * 33 + r_swiz) << 2), t1)
            _st_shared_u32(s_qt_base + Uint32(((c0 + 2) * 33 + r_swiz) << 2), t2)
            _st_shared_u32(s_qt_base + Uint32(((c0 + 3) * 33 + r_swiz) << 2), t3)
            _st_shared_u32(s_qt_base + Uint32(((c0 + 4) * 33 + r_swiz) << 2), t4)
            _st_shared_u32(s_qt_base + Uint32(((c0 + 5) * 33 + r_swiz) << 2), t5)
            _st_shared_u32(s_qt_base + Uint32(((c0 + 6) * 33 + r_swiz) << 2), t6)
            _st_shared_u32(s_qt_base + Uint32(((c0 + 7) * 33 + r_swiz) << 2), t7)
            _st_shared_u32(s_qt_base + Uint32(((c0 + 8) * 33 + r_swiz) << 2), t8)
            _st_shared_u32(s_qt_base + Uint32(((c0 + 9) * 33 + r_swiz) << 2), t9)
            _st_shared_u32(s_qt_base + Uint32(((c0 + 10) * 33 + r_swiz) << 2), t10)
            _st_shared_u32(s_qt_base + Uint32(((c0 + 11) * 33 + r_swiz) << 2), t11)
            _st_shared_u32(s_qt_base + Uint32(((c0 + 12) * 33 + r_swiz) << 2), t12)
            _st_shared_u32(s_qt_base + Uint32(((c0 + 13) * 33 + r_swiz) << 2), t13)
            _st_shared_u32(s_qt_base + Uint32(((c0 + 14) * 33 + r_swiz) << 2), t14)
            _st_shared_u32(s_qt_base + Uint32(((c0 + 15) * 33 + r_swiz) << 2), t15)
            cute.arch.barrier()

            n_out_off = n_base + Int64(sl << 4)
            for p in cutlass.range_constexpr(4):
                c_loc = (warp_id << 4) + (p << 2) + qw
                g_k = k_base + Int64(c_loc)
                if g_k < k64:
                    swiz = (c_loc >> 5) << 2
                    r_base_s = (sl << 2) ^ swiz
                    row_smem = s_qt_base + Uint32((c_loc * 33 + r_base_s) << 2)
                    v0 = _ld_shared_u32(row_smem)
                    v1 = _ld_shared_u32(row_smem + Uint32(4))
                    v2 = _ld_shared_u32(row_smem + Uint32(8))
                    v3 = _ld_shared_u32(row_smem + Uint32(12))
                    _st_global_cs_v4_u32(qt_batch_base + g_k * n64 + n_out_off, v0, v1, v2, v3)

            if tidx < 128:
                g_k = k_base + Int64(tidx)
                if g_k < k64:
                    tn64 = Int64(tile_n)
                    n_pack = tn64 >> 2
                    sub = tn64 & Int64(3)
                    s_word_byte = (
                        mST.iterator.toint()
                        + (b64 * Int64(s_stride_b) + n_pack * Int64(s_stride_n) + g_k) * Int64(4)
                    )
                    _st_global_u8(s_word_byte + sub, exp_byte)
                    if (tn64 + Int64(1)) == n_tiles:
                        if sub < Int64(3):
                            _st_global_u8(s_word_byte + Int64(3), Uint32(0))
                        if sub < Int64(2):
                            _st_global_u8(s_word_byte + Int64(2), Uint32(0))
                        if sub < Int64(1):
                            _st_global_u8(s_word_byte + Int64(1), Uint32(0))
            cute.arch.griddepcontrol_launch_dependents()

    class _Sm100Fp8WeightTranspose128x128:
        """Zero-dequant byte-exact uint8 tiled transpose [B, N, K] -> [B, K, N] via 4x4 prmt.b32."""

        def __init__(self):
            self.u32_ty = cutlass.Uint32

        @cute.jit
        def __call__(self, mQ, mQT, stream):
            b = cute.size(mQ, mode=[0])
            n = cute.size(mQ, mode=[1])
            k = cute.size(mQ, mode=[2])
            n_tiles = cute.ceil_div(n, 128)
            k_tiles = cute.ceil_div(k, 128)

            @cute.struct
            class SharedStorage:
                s_qt: cute.struct.Align[cute.struct.MemRange[self.u32_ty, 128 * 33], 128]

            self.shared_storage = SharedStorage
            self.kernel(mQ, mQT, n, k).launch(
                grid=(k_tiles, n_tiles, b),
                block=(256, 1, 1),
                stream=stream,
                use_pdl=True,
            )

        @cute.kernel
        def kernel(self, mQ, mQT, n, k):
            tidx, _, _ = cute.arch.thread_idx()
            tile_k, tile_n, bid_b = cute.arch.block_idx()
            warp_id = tidx >> 5
            lane_id = tidx & 31
            qw = lane_id >> 3
            sl = lane_id & 7

            smem = cutlass.utils.SmemAllocator()
            storage = smem.allocate(self.shared_storage)
            s_qt_base = Uint32(storage.s_qt.data_ptr().toint())

            cute.arch.griddepcontrol_wait()

            b64 = Int64(bid_b)
            n64 = Int64(n)
            k64 = Int64(k)
            n_base = Int64(tile_n) << 7
            k_base = Int64(tile_k) << 7
            q_batch = mQ.iterator.toint() + b64 * (n64 * k64)
            qt_batch = mQT.iterator.toint() + b64 * (n64 * k64)

            r_blk = (warp_id << 2) + qw
            r0 = n_base + Int64(r_blk << 2)
            k_off = k_base + Int64(sl << 4)
            k_ok = k_off < k64

            a0 = Uint32(0); a1 = Uint32(0); a2 = Uint32(0); a3 = Uint32(0)
            b0 = Uint32(0); b1 = Uint32(0); b2 = Uint32(0); b3 = Uint32(0)
            d0 = Uint32(0); d1 = Uint32(0); d2 = Uint32(0); d3 = Uint32(0)
            e0 = Uint32(0); e1 = Uint32(0); e2 = Uint32(0); e3 = Uint32(0)
            if k_ok:
                if r0 < n64:
                    a0, a1, a2, a3 = _ld_global_v4_u32(q_batch + r0 * k64 + k_off)
                if (r0 + Int64(1)) < n64:
                    b0, b1, b2, b3 = _ld_global_v4_u32(q_batch + (r0 + Int64(1)) * k64 + k_off)
                if (r0 + Int64(2)) < n64:
                    d0, d1, d2, d3 = _ld_global_v4_u32(q_batch + (r0 + Int64(2)) * k64 + k_off)
                if (r0 + Int64(3)) < n64:
                    e0, e1, e2, e3 = _ld_global_v4_u32(q_batch + (r0 + Int64(3)) * k64 + k_off)

            t0, t1, t2, t3 = _transpose_4x4_u8(a0, b0, d0, e0)
            t4, t5, t6, t7 = _transpose_4x4_u8(a1, b1, d1, e1)
            t8, t9, t10, t11 = _transpose_4x4_u8(a2, b2, d2, e2)
            t12, t13, t14, t15 = _transpose_4x4_u8(a3, b3, d3, e3)

            r_swiz = r_blk ^ ((sl >> 1) << 2)
            c0 = sl << 4
            _st_shared_u32(s_qt_base + Uint32(((c0 + 0) * 33 + r_swiz) << 2), t0)
            _st_shared_u32(s_qt_base + Uint32(((c0 + 1) * 33 + r_swiz) << 2), t1)
            _st_shared_u32(s_qt_base + Uint32(((c0 + 2) * 33 + r_swiz) << 2), t2)
            _st_shared_u32(s_qt_base + Uint32(((c0 + 3) * 33 + r_swiz) << 2), t3)
            _st_shared_u32(s_qt_base + Uint32(((c0 + 4) * 33 + r_swiz) << 2), t4)
            _st_shared_u32(s_qt_base + Uint32(((c0 + 5) * 33 + r_swiz) << 2), t5)
            _st_shared_u32(s_qt_base + Uint32(((c0 + 6) * 33 + r_swiz) << 2), t6)
            _st_shared_u32(s_qt_base + Uint32(((c0 + 7) * 33 + r_swiz) << 2), t7)
            _st_shared_u32(s_qt_base + Uint32(((c0 + 8) * 33 + r_swiz) << 2), t8)
            _st_shared_u32(s_qt_base + Uint32(((c0 + 9) * 33 + r_swiz) << 2), t9)
            _st_shared_u32(s_qt_base + Uint32(((c0 + 10) * 33 + r_swiz) << 2), t10)
            _st_shared_u32(s_qt_base + Uint32(((c0 + 11) * 33 + r_swiz) << 2), t11)
            _st_shared_u32(s_qt_base + Uint32(((c0 + 12) * 33 + r_swiz) << 2), t12)
            _st_shared_u32(s_qt_base + Uint32(((c0 + 13) * 33 + r_swiz) << 2), t13)
            _st_shared_u32(s_qt_base + Uint32(((c0 + 14) * 33 + r_swiz) << 2), t14)
            _st_shared_u32(s_qt_base + Uint32(((c0 + 15) * 33 + r_swiz) << 2), t15)
            cute.arch.barrier()

            n_out_off = n_base + Int64(sl << 4)
            if n_out_off < n64:
                for p in cutlass.range_constexpr(4):
                    c_loc = (warp_id << 4) + (p << 2) + qw
                    g_k = k_base + Int64(c_loc)
                    if g_k < k64:
                        swiz = (c_loc >> 5) << 2
                        r_base_s = (sl << 2) ^ swiz
                        row_smem = s_qt_base + Uint32((c_loc * 33 + r_base_s) << 2)
                        v0 = _ld_shared_u32(row_smem)
                        v1 = _ld_shared_u32(row_smem + Uint32(4))
                        v2 = _ld_shared_u32(row_smem + Uint32(8))
                        v3 = _ld_shared_u32(row_smem + Uint32(12))
                        _st_global_cs_v4_u32(qt_batch + g_k * n64 + n_out_off, v0, v1, v2, v3)
            cute.arch.griddepcontrol_launch_dependents()

    class _Sm100Fp8FusedDSwiGLUQuant:
        """512-thread single-pass dSwiGLU + up to 5 FP8 outputs (dg/du row, dg/du/act col_t)."""

        def __init__(self):
            self.u32_ty = cutlass.Uint32
            self.f32_ty = cutlass.Float32

        @cute.jit
        def __call__(
            self,
            mGate,
            mUp,
            mDAct,
            mDgR,
            mDgSR,
            mDuR,
            mDuSR,
            mDgT,
            mDgST,
            mDuT,
            mDuST,
            mActT,
            mActST,
            m_pad,
            sr_stride_c,
            st_stride_m,
            need_mask,
            stream,
        ):
            m = cute.size(mGate, mode=[0])
            c = cute.size(mGate, mode=[1])
            m_blocks = m_pad >> Int32(7)
            c_blocks = c >> 7

            @cute.struct
            class SharedStorage:
                s_dg: cute.struct.Align[cute.struct.MemRange[self.u32_ty, 128 * 64], 128]
                s_du: cute.struct.Align[cute.struct.MemRange[self.u32_ty, 128 * 64], 128]
                s_act: cute.struct.Align[cute.struct.MemRange[self.u32_ty, 128 * 64], 128]
                s_wm: cute.struct.Align[cute.struct.MemRange[self.u32_ty, 16 * 64], 16]
                s_inv_dg: cute.struct.Align[cute.struct.MemRange[self.f32_ty, 128], 16]
                s_inv_du: cute.struct.Align[cute.struct.MemRange[self.f32_ty, 128], 16]
                s_inv_act: cute.struct.Align[cute.struct.MemRange[self.f32_ty, 128], 16]

            self.shared_storage = SharedStorage
            self.kernel(
                mGate,
                mUp,
                mDAct,
                mDgR,
                mDgSR,
                mDuR,
                mDuSR,
                mDgT,
                mDgST,
                mDuT,
                mDuST,
                mActT,
                mActST,
                m,
                c,
                m_pad,
                sr_stride_c,
                st_stride_m,
                need_mask,
            ).launch(
                grid=(m_blocks, c_blocks, 1),
                block=(512, 1, 1),
                stream=stream,
                use_pdl=True,
            )

        @cute.kernel
        def kernel(
            self,
            mGate,
            mUp,
            mDAct,
            mDgR,
            mDgSR,
            mDuR,
            mDuSR,
            mDgT,
            mDgST,
            mDuT,
            mDuST,
            mActT,
            mActST,
            m,
            c,
            m_pad,
            sr_stride_c,
            st_stride_m,
            need_mask,
        ):
            tidx, _, _ = cute.arch.thread_idx()
            pid_m, pid_c, _ = cute.arch.block_idx()
            warp_id = tidx >> 5
            lane_id = tidx & 31
            qw = lane_id >> 3
            sl = lane_id & 7

            smem = cutlass.utils.SmemAllocator()
            storage = smem.allocate(self.shared_storage)
            s_dg_base = Uint32(storage.s_dg.data_ptr().toint())
            s_du_base = Uint32(storage.s_du.data_ptr().toint())
            s_act_base = Uint32(storage.s_act.data_ptr().toint())
            s_wm_base = Uint32(storage.s_wm.data_ptr().toint())
            s_inv_dg = Uint32(storage.s_inv_dg.data_ptr().toint())
            s_inv_du = Uint32(storage.s_inv_du.data_ptr().toint())
            s_inv_act = Uint32(storage.s_inv_act.data_ptr().toint())

            cute.arch.griddepcontrol_wait()

            need_row = (need_mask & Int32(1)) != Int32(0)
            need_dg_t = (need_mask & Int32(2)) != Int32(0)
            need_du_t = (need_mask & Int32(4)) != Int32(0)
            need_act_t = (need_mask & Int32(8)) != Int32(0)

            m64 = Int64(m)
            c64 = Int64(c)
            mp64 = Int64(m_pad)
            m_blocks = mp64 >> 7
            c_blocks = c64 >> 7
            c_base = Int64(pid_c) << 7
            m_base = Int64(pid_m) << 7
            pc64 = Int64(pid_c)
            c_pack = pc64 >> 2
            c_sub = pc64 & Int64(3)

            r_pair = (warp_id << 2) + qw
            r0_local = r_pair << 1
            in_col_off = (c_base + Int64(sl << 4)) << 1
            g_col_base = mGate.iterator.toint() + in_col_off
            u_col_base = mUp.iterator.toint() + in_col_off
            da_col_base = mDAct.iterator.toint() + in_col_off
            row_bytes = c64 << 1

            dgr_col_base = mDgR.iterator.toint() + c_base + Int64(sl << 4)
            dur_col_base = mDuR.iterator.toint() + c_base + Int64(sl << 4)
            dgsr_pack_base = mDgSR.iterator.toint() + c_pack * Int64(sr_stride_c) * Int64(4)
            dusr_pack_base = mDuSR.iterator.toint() + c_pack * Int64(sr_stride_c) * Int64(4)

            mg0 = Uint32(0); mg1 = Uint32(0); mg2 = Uint32(0); mg3 = Uint32(0)
            mg4 = Uint32(0); mg5 = Uint32(0); mg6 = Uint32(0); mg7 = Uint32(0)
            mu0 = Uint32(0); mu1 = Uint32(0); mu2 = Uint32(0); mu3 = Uint32(0)
            mu4 = Uint32(0); mu5 = Uint32(0); mu6 = Uint32(0); mu7 = Uint32(0)
            ma0 = Uint32(0); ma1 = Uint32(0); ma2 = Uint32(0); ma3 = Uint32(0)
            ma4 = Uint32(0); ma5 = Uint32(0); ma6 = Uint32(0); ma7 = Uint32(0)

            for ri in cutlass.range_constexpr(2):
                r_loc = r0_local + ri
                g_row = m_base + Int64(r_loc)
                dg0 = Uint32(0); dg1 = Uint32(0); dg2 = Uint32(0); dg3 = Uint32(0)
                dg4 = Uint32(0); dg5 = Uint32(0); dg6 = Uint32(0); dg7 = Uint32(0)
                du0 = Uint32(0); du1 = Uint32(0); du2 = Uint32(0); du3 = Uint32(0)
                du4 = Uint32(0); du5 = Uint32(0); du6 = Uint32(0); du7 = Uint32(0)
                ac0 = Uint32(0); ac1 = Uint32(0); ac2 = Uint32(0); ac3 = Uint32(0)
                ac4 = Uint32(0); ac5 = Uint32(0); ac6 = Uint32(0); ac7 = Uint32(0)

                if g_row < m64:
                    off = g_row * row_bytes
                    # Process lower 8 BF16 then upper 8 BF16 to keep live registers minimal.
                    g0, g1, g2, g3 = _ld_global_v4_u32(g_col_base + off)
                    u0, u1, u2, u3 = _ld_global_v4_u32(u_col_base + off)
                    d0, d1, d2, d3 = _ld_global_v4_u32(da_col_base + off)
                    dg0, du0, ac0 = _dswiglu_bf16x2_step(g0, u0, d0)
                    dg1, du1, ac1 = _dswiglu_bf16x2_step(g1, u1, d1)
                    dg2, du2, ac2 = _dswiglu_bf16x2_step(g2, u2, d2)
                    dg3, du3, ac3 = _dswiglu_bf16x2_step(g3, u3, d3)

                    g4, g5, g6, g7 = _ld_global_v4_u32(g_col_base + off + Int64(16))
                    u4, u5, u6, u7 = _ld_global_v4_u32(u_col_base + off + Int64(16))
                    d4, d5, d6, d7 = _ld_global_v4_u32(da_col_base + off + Int64(16))
                    dg4, du4, ac4 = _dswiglu_bf16x2_step(g4, u4, d4)
                    dg5, du5, ac5 = _dswiglu_bf16x2_step(g5, u5, d5)
                    dg6, du6, ac6 = _dswiglu_bf16x2_step(g6, u6, d6)
                    dg7, du7, ac7 = _dswiglu_bf16x2_step(g7, u7, d7)

                sm_off = Uint32(((r_loc << 6) + (sl << 3)) << 2)
                if need_act_t:
                    _st_shared_v4_u32(s_act_base + sm_off, ac0, ac1, ac2, ac3)
                    _st_shared_v4_u32(s_act_base + sm_off + Uint32(16), ac4, ac5, ac6, ac7)
                    ma0 = _bf16x2_abs_max_acc(ac0, ma0); ma1 = _bf16x2_abs_max_acc(ac1, ma1)
                    ma2 = _bf16x2_abs_max_acc(ac2, ma2); ma3 = _bf16x2_abs_max_acc(ac3, ma3)
                    ma4 = _bf16x2_abs_max_acc(ac4, ma4); ma5 = _bf16x2_abs_max_acc(ac5, ma5)
                    ma6 = _bf16x2_abs_max_acc(ac6, ma6); ma7 = _bf16x2_abs_max_acc(ac7, ma7)
                if need_dg_t:
                    _st_shared_v4_u32(s_dg_base + sm_off, dg0, dg1, dg2, dg3)
                    _st_shared_v4_u32(s_dg_base + sm_off + Uint32(16), dg4, dg5, dg6, dg7)
                    mg0 = _bf16x2_abs_max_acc(dg0, mg0); mg1 = _bf16x2_abs_max_acc(dg1, mg1)
                    mg2 = _bf16x2_abs_max_acc(dg2, mg2); mg3 = _bf16x2_abs_max_acc(dg3, mg3)
                    mg4 = _bf16x2_abs_max_acc(dg4, mg4); mg5 = _bf16x2_abs_max_acc(dg5, mg5)
                    mg6 = _bf16x2_abs_max_acc(dg6, mg6); mg7 = _bf16x2_abs_max_acc(dg7, mg7)
                if need_du_t:
                    _st_shared_v4_u32(s_du_base + sm_off, du0, du1, du2, du3)
                    _st_shared_v4_u32(s_du_base + sm_off + Uint32(16), du4, du5, du6, du7)
                    mu0 = _bf16x2_abs_max_acc(du0, mu0); mu1 = _bf16x2_abs_max_acc(du1, mu1)
                    mu2 = _bf16x2_abs_max_acc(du2, mu2); mu3 = _bf16x2_abs_max_acc(du3, mu3)
                    mu4 = _bf16x2_abs_max_acc(du4, mu4); mu5 = _bf16x2_abs_max_acc(du5, mu5)
                    mu6 = _bf16x2_abs_max_acc(du6, mu6); mu7 = _bf16x2_abs_max_acc(du7, mu7)

                if need_row:
                    qg0, qg1, qg2, qg3, eg_row = _fp8_quant16_bf16_qwarp_ue8m0(
                        dg0, dg1, dg2, dg3, dg4, dg5, dg6, dg7, amax_floor=FP8_BWD_SCALE_FLOOR
                    )
                    qu0, qu1, qu2, qu3, eu_row = _fp8_quant16_bf16_qwarp_ue8m0(
                        du0, du1, du2, du3, du4, du5, du6, du7, amax_floor=FP8_BWD_SCALE_FLOOR
                    )
                    if g_row < m64:
                        _st_global_cs_v4_u32(dgr_col_base + g_row * c64, qg0, qg1, qg2, qg3)
                        _st_global_cs_v4_u32(dur_col_base + g_row * c64, qu0, qu1, qu2, qu3)
                        if sl == 0:
                            srg = dgsr_pack_base + g_row * Int64(4)
                            sru = dusr_pack_base + g_row * Int64(4)
                            _st_global_u8(srg + c_sub, eg_row)
                            _st_global_u8(sru + c_sub, eu_row)
                            if (pc64 + Int64(1)) == c_blocks:
                                if c_sub < Int64(3):
                                    _st_global_u8(srg + Int64(3), Uint32(0))
                                    _st_global_u8(sru + Int64(3), Uint32(0))
                                if c_sub < Int64(2):
                                    _st_global_u8(srg + Int64(2), Uint32(0))
                                    _st_global_u8(sru + Int64(2), Uint32(0))
                                if c_sub < Int64(1):
                                    _st_global_u8(srg + Int64(1), Uint32(0))
                                    _st_global_u8(sru + Int64(1), Uint32(0))

            if need_dg_t:
                _reduce_128col_16w_and_store_scales(
                    mg0, mg1, mg2, mg3, mg4, mg5, mg6, mg7,
                    s_wm_base, s_inv_dg, mDgST.iterator.toint(), st_stride_m,
                    warp_id, lane_id, qw, sl, pid_m, m_blocks, c_base,
                )
            if need_du_t:
                _reduce_128col_16w_and_store_scales(
                    mu0, mu1, mu2, mu3, mu4, mu5, mu6, mu7,
                    s_wm_base, s_inv_du, mDuST.iterator.toint(), st_stride_m,
                    warp_id, lane_id, qw, sl, pid_m, m_blocks, c_base,
                )
            if need_act_t:
                _reduce_128col_16w_and_store_scales(
                    ma0, ma1, ma2, ma3, ma4, ma5, ma6, ma7,
                    s_wm_base, s_inv_act, mActST.iterator.toint(), st_stride_m,
                    warp_id, lane_id, qw, sl, pid_m, m_blocks, c_base,
                )

            if need_dg_t:
                _emit_col_t_128x128_16w_from_smem(
                    s_dg_base, s_dg_base, s_inv_dg, mDgT.iterator.toint(),
                    tidx, warp_id, qw, sl, c_base, m_base, mp64,
                )
            if need_du_t:
                _emit_col_t_128x128_16w_from_smem(
                    s_du_base, s_dg_base, s_inv_du, mDuT.iterator.toint(),
                    tidx, warp_id, qw, sl, c_base, m_base, mp64,
                )
            if need_act_t:
                _emit_col_t_128x128_16w_from_smem(
                    s_act_base, s_dg_base, s_inv_act, mActT.iterator.toint(),
                    tidx, warp_id, qw, sl, c_base, m_base, mp64,
                )
            cute.arch.griddepcontrol_launch_dependents()

    return (
        _Sm100Fp8ColQuant128x1TransposedPacked,
        _Sm100Fp8ColQuant128x1Packed,
        _Sm100Fp8DualRowColTQuant,
        _Sm100Fp8WeightQuant128x128NN,
        _Sm100Fp8WeightQuant128x128Transposed,
        _Sm100Fp8WeightTranspose128x128,
        _Sm100Fp8FusedDSwiGLUQuant,
    )


def _get_cute_bwd_classes() -> tuple[type, ...]:
    global _CUTE_BWD_CLASSES
    classes = _CUTE_BWD_CLASSES
    if classes is None:
        classes = _build_sm100_cute_bwd_classes()
        _CUTE_BWD_CLASSES = classes
    return classes


def _aot_source_files() -> tuple[Path, ...]:
    common_dir = Path(__file__).resolve().parents[1]
    return (
        Path(__file__),
        common_dir / "cute_ptx_mem.py",
        common_dir / "cute_ptx_math.py",
    )


def _get_col_quant_t_runner() -> Any:
    global _COL_QUANT_T_RUNNER
    if _COL_QUANT_T_RUNNER is not None:
        return _COL_QUANT_T_RUNNER
    with _CUTE_COMPILE_LOCK:
        if _COL_QUANT_T_RUNNER is not None:
            return _COL_QUANT_T_RUNNER

        def _build() -> Any:
            import cutlass
            import cutlass.cute as cute

            cls = _get_cute_bwd_classes()[0]
            m_sym = cute.sym_int()
            c_sym = cute.sym_int(divisibility=8)
            mp_sym = cute.sym_int(divisibility=128)
            sc_sym = cute.sym_int()
            ss_sym = cute.sym_int64(divisibility=4)
            mX = cute.runtime.make_fake_tensor(
                cutlass.BFloat16, (m_sym, c_sym), stride=(c_sym, 1), assumed_align=16
            )
            mQT = cute.runtime.make_fake_tensor(
                cutlass.Float8E4M3FN, (c_sym, mp_sym), stride=(mp_sym, 1), assumed_align=16
            )
            mST = cute.runtime.make_fake_tensor(
                cutlass.Int32, (c_sym, sc_sym), stride=(1, ss_sym), assumed_align=16
            )
            stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
            return cute.compile(cls(), mX, mQT, mST, stream, options="--enable-tvm-ffi")

        _COL_QUANT_T_RUNNER = load_or_compile_cute_aot(
            key_parts=("sm100_fp8_col_quant_128x1_t_packed_v3",),
            source_files=_aot_source_files(),
            compile_options="--enable-tvm-ffi",
            enable_tvm_ffi=True,
            build_fn=_build,
        )
        return _COL_QUANT_T_RUNNER


def _get_col_quant_nt_runner() -> Any:
    global _COL_QUANT_NT_RUNNER
    if _COL_QUANT_NT_RUNNER is not None:
        return _COL_QUANT_NT_RUNNER
    with _CUTE_COMPILE_LOCK:
        if _COL_QUANT_NT_RUNNER is not None:
            return _COL_QUANT_NT_RUNNER

        def _build() -> Any:
            import cutlass
            import cutlass.cute as cute

            cls = _get_cute_bwd_classes()[1]
            m_sym = cute.sym_int()
            c_sym = cute.sym_int(divisibility=8)
            mp_sym = cute.sym_int(divisibility=128)
            sr_sym = cute.sym_int()
            ss_sym = cute.sym_int64(divisibility=4)
            mX = cute.runtime.make_fake_tensor(
                cutlass.BFloat16, (m_sym, c_sym), stride=(c_sym, 1), assumed_align=16
            )
            mQ = cute.runtime.make_fake_tensor(
                cutlass.Float8E4M3FN, (mp_sym, c_sym), stride=(c_sym, 1), assumed_align=16
            )
            mS = cute.runtime.make_fake_tensor(
                cutlass.Int32, (sr_sym, c_sym), stride=(ss_sym, 1), assumed_align=16
            )
            stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
            return cute.compile(cls(), mX, mQ, mS, stream, options="--enable-tvm-ffi")

        _COL_QUANT_NT_RUNNER = load_or_compile_cute_aot(
            key_parts=("sm100_fp8_col_quant_128x1_nt_packed_v2",),
            source_files=_aot_source_files(),
            compile_options="--enable-tvm-ffi",
            enable_tvm_ffi=True,
            build_fn=_build,
        )
        return _COL_QUANT_NT_RUNNER


def _get_dual_row_col_t_runner() -> Any:
    global _DUAL_ROW_COL_T_RUNNER
    if _DUAL_ROW_COL_T_RUNNER is not None:
        return _DUAL_ROW_COL_T_RUNNER
    with _CUTE_COMPILE_LOCK:
        if _DUAL_ROW_COL_T_RUNNER is not None:
            return _DUAL_ROW_COL_T_RUNNER

        def _build() -> Any:
            import cutlass
            import cutlass.cute as cute

            cls = _get_cute_bwd_classes()[2]
            m_sym = cute.sym_int()
            c_sym = cute.sym_int(divisibility=128)
            mp_sym = cute.sym_int(divisibility=128)
            scr_sym = cute.sym_int()
            sct_sym = cute.sym_int()
            ssr_sym = cute.sym_int64(divisibility=4)
            sst_sym = cute.sym_int64(divisibility=4)
            mX = cute.runtime.make_fake_tensor(
                cutlass.BFloat16, (m_sym, c_sym), stride=(c_sym, 1), assumed_align=16
            )
            mQR = cute.runtime.make_fake_tensor(
                cutlass.Float8E4M3FN, (m_sym, c_sym), stride=(c_sym, 1), assumed_align=16
            )
            mSR = cute.runtime.make_fake_tensor(
                cutlass.Int32, (m_sym, scr_sym), stride=(1, ssr_sym), assumed_align=16
            )
            mQT = cute.runtime.make_fake_tensor(
                cutlass.Float8E4M3FN, (c_sym, mp_sym), stride=(mp_sym, 1), assumed_align=16
            )
            mST = cute.runtime.make_fake_tensor(
                cutlass.Int32, (c_sym, sct_sym), stride=(1, sst_sym), assumed_align=16
            )
            stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
            return cute.compile(cls(), mX, mQR, mSR, mQT, mST, stream, options="--enable-tvm-ffi")

        _DUAL_ROW_COL_T_RUNNER = load_or_compile_cute_aot(
            key_parts=("sm100_fp8_dual_row_col_t_packed_v3",),
            source_files=_aot_source_files(),
            compile_options="--enable-tvm-ffi",
            enable_tvm_ffi=True,
            build_fn=_build,
        )
        return _DUAL_ROW_COL_T_RUNNER


def _get_weight_quant_nn_runner(in_f32: bool) -> Any:
    key = bool(in_f32)
    runner = _WEIGHT_QUANT_NN_RUNNERS.get(key)
    if runner is not None:
        return runner
    with _CUTE_COMPILE_LOCK:
        runner = _WEIGHT_QUANT_NN_RUNNERS.get(key)
        if runner is not None:
            return runner

        def _build() -> Any:
            import cutlass
            import cutlass.cute as cute

            cls = _get_cute_bwd_classes()[3]
            b_sym = cute.sym_int()
            n_sym = cute.sym_int(divisibility=128)
            k_sym = cute.sym_int(divisibility=16)
            np_sym = cute.sym_int()
            wb_sym = cute.sym_int64(divisibility=16)
            sb_sym = cute.sym_int64(divisibility=4)
            sn_sym = cute.sym_int64(divisibility=4)
            w_ty = cutlass.Float32 if key else cutlass.BFloat16
            mW = cute.runtime.make_fake_tensor(
                w_ty, (b_sym, n_sym, k_sym), stride=(wb_sym, k_sym, 1), assumed_align=16
            )
            mQ = cute.runtime.make_fake_tensor(
                cutlass.Float8E4M3FN, (b_sym, n_sym, k_sym), stride=(wb_sym, k_sym, 1), assumed_align=16
            )
            mSnn = cute.runtime.make_fake_tensor(
                cutlass.Int32, (b_sym, np_sym, k_sym), stride=(sb_sym, sn_sym, 1), assumed_align=16
            )
            stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
            return cute.compile(cls(in_f32=key), mW, mQ, mSnn, stream, options="--enable-tvm-ffi")

        runner = load_or_compile_cute_aot(
            key_parts=("sm100_fp8_weight_quant_128x128_nn_v1", key),
            source_files=_aot_source_files(),
            compile_options="--enable-tvm-ffi",
            enable_tvm_ffi=True,
            build_fn=_build,
        )
        _WEIGHT_QUANT_NN_RUNNERS[key] = runner
        return runner


def _get_weight_quant_t_runner(in_f32: bool) -> Any:
    key = bool(in_f32)
    runner = _WEIGHT_QUANT_T_RUNNERS.get(key)
    if runner is not None:
        return runner
    with _CUTE_COMPILE_LOCK:
        runner = _WEIGHT_QUANT_T_RUNNERS.get(key)
        if runner is not None:
            return runner

        def _build() -> Any:
            import cutlass
            import cutlass.cute as cute

            cls = _get_cute_bwd_classes()[4]
            b_sym = cute.sym_int()
            n_sym = cute.sym_int(divisibility=128)
            k_sym = cute.sym_int(divisibility=16)
            np_sym = cute.sym_int()
            wb_sym = cute.sym_int64(divisibility=16)
            sb_sym = cute.sym_int64(divisibility=4)
            sn_sym = cute.sym_int64(divisibility=4)
            w_ty = cutlass.Float32 if key else cutlass.BFloat16
            mW = cute.runtime.make_fake_tensor(
                w_ty, (b_sym, n_sym, k_sym), stride=(wb_sym, k_sym, 1), assumed_align=16
            )
            mQT = cute.runtime.make_fake_tensor(
                cutlass.Float8E4M3FN, (b_sym, k_sym, n_sym), stride=(wb_sym, n_sym, 1), assumed_align=16
            )
            mST = cute.runtime.make_fake_tensor(
                cutlass.Int32, (b_sym, k_sym, np_sym), stride=(sb_sym, 1, sn_sym), assumed_align=16
            )
            stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
            return cute.compile(cls(in_f32=key), mW, mQT, mST, stream, options="--enable-tvm-ffi")

        runner = load_or_compile_cute_aot(
            key_parts=("sm100_fp8_weight_quant_128x128_transposed_v1", key),
            source_files=_aot_source_files(),
            compile_options="--enable-tvm-ffi",
            enable_tvm_ffi=True,
            build_fn=_build,
        )
        _WEIGHT_QUANT_T_RUNNERS[key] = runner
        return runner


def _get_weight_transpose_runner() -> Any:
    global _WEIGHT_TRANSPOSE_RUNNER
    if _WEIGHT_TRANSPOSE_RUNNER is not None:
        return _WEIGHT_TRANSPOSE_RUNNER
    with _CUTE_COMPILE_LOCK:
        if _WEIGHT_TRANSPOSE_RUNNER is not None:
            return _WEIGHT_TRANSPOSE_RUNNER

        def _build() -> Any:
            import cutlass
            import cutlass.cute as cute

            cls = _get_cute_bwd_classes()[5]
            b_sym = cute.sym_int()
            n_sym = cute.sym_int(divisibility=16)
            k_sym = cute.sym_int(divisibility=16)
            wb_sym = cute.sym_int64(divisibility=16)
            mQ = cute.runtime.make_fake_tensor(
                cutlass.Float8E4M3FN, (b_sym, n_sym, k_sym), stride=(wb_sym, k_sym, 1), assumed_align=16
            )
            mQT = cute.runtime.make_fake_tensor(
                cutlass.Float8E4M3FN, (b_sym, k_sym, n_sym), stride=(wb_sym, n_sym, 1), assumed_align=16
            )
            stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
            return cute.compile(cls(), mQ, mQT, stream, options="--enable-tvm-ffi")

        _WEIGHT_TRANSPOSE_RUNNER = load_or_compile_cute_aot(
            key_parts=("sm100_fp8_weight_transpose_128x128_v1",),
            source_files=_aot_source_files(),
            compile_options="--enable-tvm-ffi",
            enable_tvm_ffi=True,
            build_fn=_build,
        )
        return _WEIGHT_TRANSPOSE_RUNNER


def _get_fused_dswiglu_quant_runner() -> Any:
    global _FUSED_DSWIGLU_QUANT_RUNNER
    if _FUSED_DSWIGLU_QUANT_RUNNER is not None:
        return _FUSED_DSWIGLU_QUANT_RUNNER
    with _CUTE_COMPILE_LOCK:
        if _FUSED_DSWIGLU_QUANT_RUNNER is not None:
            return _FUSED_DSWIGLU_QUANT_RUNNER

        def _build() -> Any:
            import cutlass
            import cutlass.cute as cute
            from cutlass.cute.typing import Int32

            cls = _get_cute_bwd_classes()[6]
            m_sym = cute.sym_int()
            c_sym = cute.sym_int(divisibility=128)
            mX = cute.runtime.make_fake_tensor(
                cutlass.BFloat16, (m_sym, c_sym), stride=(c_sym, 1), assumed_align=16
            )
            out_syms = [cute.sym_int64() for _ in range(10)]
            mDgR = cute.runtime.make_fake_tensor(
                cutlass.Float8E4M3FN, (out_syms[0],), stride=(1,), assumed_align=16
            )
            mDgSR = cute.runtime.make_fake_tensor(
                cutlass.Int32, (out_syms[1],), stride=(1,), assumed_align=16
            )
            mDuR = cute.runtime.make_fake_tensor(
                cutlass.Float8E4M3FN, (out_syms[2],), stride=(1,), assumed_align=16
            )
            mDuSR = cute.runtime.make_fake_tensor(
                cutlass.Int32, (out_syms[3],), stride=(1,), assumed_align=16
            )
            mDgT = cute.runtime.make_fake_tensor(
                cutlass.Float8E4M3FN, (out_syms[4],), stride=(1,), assumed_align=16
            )
            mDgST = cute.runtime.make_fake_tensor(
                cutlass.Int32, (out_syms[5],), stride=(1,), assumed_align=16
            )
            mDuT = cute.runtime.make_fake_tensor(
                cutlass.Float8E4M3FN, (out_syms[6],), stride=(1,), assumed_align=16
            )
            mDuST = cute.runtime.make_fake_tensor(
                cutlass.Int32, (out_syms[7],), stride=(1,), assumed_align=16
            )
            mActT = cute.runtime.make_fake_tensor(
                cutlass.Float8E4M3FN, (out_syms[8],), stride=(1,), assumed_align=16
            )
            mActST = cute.runtime.make_fake_tensor(
                cutlass.Int32, (out_syms[9],), stride=(1,), assumed_align=16
            )
            stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
            return cute.compile(
                cls(),
                mX,
                mX,
                mX,
                mDgR,
                mDgSR,
                mDuR,
                mDuSR,
                mDgT,
                mDgST,
                mDuT,
                mDuST,
                mActT,
                mActST,
                Int32(0),
                Int32(0),
                Int32(0),
                Int32(15),
                stream,
                options="--enable-tvm-ffi",
            )

        _FUSED_DSWIGLU_QUANT_RUNNER = load_or_compile_cute_aot(
            key_parts=("sm100_fp8_fused_dswiglu_quant_512_v3",),
            source_files=_aot_source_files(),
            compile_options="--enable-tvm-ffi",
            enable_tvm_ffi=True,
            build_fn=_build,
        )
        return _FUSED_DSWIGLU_QUANT_RUNNER


def sm100_fp8_backward_cute_prepare(
    device: torch.device | int | None = None,
) -> dict[str, Any]:
    """Precompile and AOT-cache all SM100 CuTe FP8 backward quantizers and transpose kernels."""
    if device is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    elif isinstance(device, int):
        dev = torch.device("cuda", device)
    else:
        dev = device
    if not _is_sm100_cached(dev):
        raise RuntimeError(f"sm100_fp8_backward_cute_prepare requires SM100 CUDA device, got {dev}")
    with torch.cuda.device(dev):
        torch.cuda.current_stream(dev)
        _get_sm100_act_quant_packed_runner(amax_floor=FP8_BWD_SCALE_FLOOR)
        _get_col_quant_t_runner()
        _get_col_quant_nt_runner()
        _get_dual_row_col_t_runner()
        _get_weight_quant_nn_runner(False)
        _get_weight_quant_nn_runner(True)
        _get_weight_quant_t_runner(False)
        _get_weight_quant_t_runner(True)
        _get_weight_transpose_runner()
        _get_fused_dswiglu_quant_runner()
    return {
        "device": str(dev),
        "kernels": (
            "act_quant_1x128_packed_bwd",
            "col_quant_128x1_t",
            "col_quant_128x1_nt",
            "dual_row_col_t",
            "weight_quant_128x128_nn_bf16",
            "weight_quant_128x128_nn_f32",
            "weight_quant_128x128_t_bf16",
            "weight_quant_128x128_t_f32",
            "weight_transpose_128x128",
            "fused_dswiglu_quant",
        ),
    }


# ---------------------------------------------------------------------------
# Public reusable quantization, transpose, and scale-repack helpers
# ---------------------------------------------------------------------------


def fp8_weight_scale_to_nn(
    w_scale: torch.Tensor,
    *,
    n: int,
    k: int,
) -> torch.Tensor:
    """Repack 2D/3D FP8 weight scales into DeepGEMM ``fp8_gemm_nn`` layout ``[..., ceil(N/512), K]`` INT32."""
    is_2d = w_scale.ndim == 2
    if w_scale.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D weight scale, got {tuple(w_scale.shape)}")
    s_3d = w_scale.unsqueeze(0) if is_2d else w_scale
    b = int(s_3d.shape[0])
    n_tiles = math.ceil(n / FP8_BLOCK_SIZE)
    k_tiles = math.ceil(k / FP8_BLOCK_SIZE)
    n_pack = math.ceil(n_tiles / 4)
    aligned_k = (k + 3) & ~3
    dev = s_3d.device

    if s_3d.is_cuda:
        dev_idx = dev.index
        need_dev_ctx = dev_idx is not None and torch.cuda.current_device() != dev_idx
        out = torch.empty_strided(
            (b, n_pack, k), (n_pack * aligned_k, aligned_k, 1), dtype=torch.int32, device=dev
        )
        if b > 0 and n_pack > 0 and k > 0:
            is_packed = s_3d.dtype is torch.int32
            block_k = 128
            grid = (triton.cdiv(k, block_k), n_pack, b)
            with torch.cuda.device(dev) if need_dev_ctx else contextlib.nullcontext():
                _fp8_repack_weight_scale_to_n_packed_kernel[grid](
                    s_3d,
                    out,
                    n,
                    k,
                    n_tiles,
                    k_tiles,
                    s_3d.stride(0),
                    s_3d.stride(1),
                    s_3d.stride(2),
                    out.stride(0),
                    out.stride(1),
                    INPUT_IS_PACKED_I32=is_packed,
                    BLOCK_K=block_k,
                    num_warps=4,
                )
        return out.squeeze(0) if is_2d else out

    # CPU reference fallback
    s_fp32 = unpack_fp8_weight_ue8m0_scales(s_3d, n=n, k=k)
    s_po2 = ceil_to_ue8m0_tensor(s_fp32.clamp(min=1e-38))
    exp = (s_po2.view(torch.int32) >> 23) & 0xFF  # [b, n_tiles, k_tiles]
    exp_k = exp.repeat_interleave(FP8_BLOCK_SIZE, dim=2)[:, :, :k]  # [b, n_tiles, k]
    pad_n = n_pack * 4 - n_tiles
    if pad_n:
        exp_k = torch.nn.functional.pad(exp_k, (0, 0, 0, pad_n), value=0)
    exp4 = exp_k.view(b, n_pack, 4, k)
    packed = (
        exp4[:, :, 0, :]
        | (exp4[:, :, 1, :] << 8)
        | (exp4[:, :, 2, :] << 16)
        | (exp4[:, :, 3, :] << 24)
    ).to(torch.int32)
    out = torch.empty_strided(
        (b, n_pack, k), (n_pack * aligned_k, aligned_k, 1), dtype=torch.int32, device=dev
    )
    out.copy_(packed)
    return out.squeeze(0) if is_2d else out


def fp8_quantize_weight_128x128_nn(
    weight: torch.Tensor,
    *,
    use_ue8m0: bool = True,
    round_bf16: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize 2D ``[N, K]`` or 3D ``[E, N, K]`` weight without transpose for ``fp8_gemm_nn``."""
    if weight.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D weight, got {tuple(weight.shape)}")
    if weight.dtype == torch.float8_e4m3fn:
        raise TypeError("fp8_quantize_weight_128x128_nn expects unquantized BF16/FP32/FP16 weights")
    if not use_ue8m0:
        raise ValueError("fp8_quantize_weight_128x128_nn requires use_ue8m0=True for SM100 DeepGEMM")
    is_2d = weight.ndim == 2
    w_3d = weight.unsqueeze(0) if is_2d else weight
    b, n, k = int(w_3d.shape[0]), int(w_3d.shape[1]), int(w_3d.shape[2])
    n_tiles = math.ceil(n / FP8_BLOCK_SIZE)
    n_pack = math.ceil(n_tiles / 4)
    aligned_k = (k + 3) & ~3
    dev = weight.device

    if b == 0 or n == 0 or k == 0:
        q = torch.empty((b, n, k), dtype=torch.float8_e4m3fn, device=dev)
        s = torch.empty_strided(
            (b, n_pack, k), (n_pack * max(aligned_k, 4), max(aligned_k, 4), 1), dtype=torch.int32, device=dev
        )
        return (q.squeeze(0), s.squeeze(0)) if is_2d else (q, s)

    w_contig = w_3d if w_3d.is_contiguous() else w_3d.contiguous()
    if (
        w_contig.is_cuda
        and (n & 127) == 0
        and (k & 15) == 0
        and (w_contig.dtype is torch.bfloat16 or (w_contig.dtype is torch.float32 and round_bf16))
        and (w_contig.data_ptr() & 15) == 0
        and _is_sm100_cached(dev)
    ):
        in_f32 = w_contig.dtype is torch.float32
        q = torch.empty((b, n, k), dtype=torch.float8_e4m3fn, device=dev)
        s_nn = torch.empty_strided(
            (b, n_pack, k), (n_pack * aligned_k, aligned_k, 1), dtype=torch.int32, device=dev
        )
        dev_idx = dev.index
        need_dev_ctx = dev_idx is not None and torch.cuda.current_device() != dev_idx
        runner = _get_weight_quant_nn_runner(in_f32)
        with torch.cuda.device(dev) if need_dev_ctx else contextlib.nullcontext():
            runner(w_contig, q, s_nn)
        return (q.squeeze(0), s_nn.squeeze(0)) if is_2d else (q, s_nn)

    # Generic fallback via standard 128x128 weight quant + NN scale repack
    from .quant import fp8_quantize_weight_128x128

    q, s_fp32 = fp8_quantize_weight_128x128(
        weight,
        use_ue8m0=True,
        round_bf16=round_bf16,
        transform_for_deepgemm=False,
        amax_floor=FP8_BWD_SCALE_FLOOR,
    )
    s_nn = fp8_weight_scale_to_nn(s_fp32, n=n, k=k)
    return q, s_nn


def fp8_quantize_weight_128x128_transposed(
    weight: torch.Tensor,
    *,
    use_ue8m0: bool = True,
    round_bf16: bool = True,
    transform_for_deepgemm: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize 2D ``[N, K]`` or 3D ``[E, N, K]`` weight into transposed 128x128 FP8 ``[..., K, N]``."""
    if weight.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D weight, got {tuple(weight.shape)}")
    if weight.dtype == torch.float8_e4m3fn:
        raise TypeError("fp8_quantize_weight_128x128_transposed expects unquantized weights")
    is_2d = weight.ndim == 2
    w_3d = weight.unsqueeze(0) if is_2d else weight
    b, n, k = int(w_3d.shape[0]), int(w_3d.shape[1]), int(w_3d.shape[2])
    n_tiles = math.ceil(n / FP8_BLOCK_SIZE)
    k_tiles = math.ceil(k / FP8_BLOCK_SIZE)
    dev = weight.device

    if b == 0 or n == 0 or k == 0:
        qt = torch.empty((b, k, n), dtype=torch.float8_e4m3fn, device=dev)
        if transform_for_deepgemm and use_ue8m0 and weight.is_cuda:
            n_pack = math.ceil(n_tiles / 4)
            ak = max((k + 3) & ~3, 4)
            st = torch.empty_strided((b, k, n_pack), (ak * n_pack, 1, ak), dtype=torch.int32, device=dev)
        else:
            st = torch.empty((b, k_tiles, n_tiles), dtype=torch.float32, device=dev)
        return (qt.squeeze(0), st.squeeze(0)) if is_2d else (qt, st)

    if w_3d.is_cuda:
        w_contig = w_3d if w_3d.is_contiguous() else w_3d.contiguous()
        dev_idx = dev.index
        need_dev_ctx = dev_idx is not None and torch.cuda.current_device() != dev_idx

        if (
            use_ue8m0
            and transform_for_deepgemm
            and (n & 127) == 0
            and (k & 15) == 0
            and n_tiles <= 65535
            and b <= 65535
            and (w_contig.dtype is torch.bfloat16 or (w_contig.dtype is torch.float32 and round_bf16))
            and (w_contig.data_ptr() & 15) == 0
            and _is_sm100_cached(dev)
        ):
            in_f32 = w_contig.dtype is torch.float32
            n_pack = (n + 511) >> 9
            aligned_k = (k + 3) & ~3
            qt = torch.empty((b, k, n), dtype=torch.float8_e4m3fn, device=dev)
            st = torch.empty_strided(
                (b, k, n_pack), (aligned_k * n_pack, 1, aligned_k), dtype=torch.int32, device=dev
            )
            runner = _get_weight_quant_t_runner(in_f32)
            with torch.cuda.device(dev) if need_dev_ctx else contextlib.nullcontext():
                runner(w_contig, qt, st)
            return (qt.squeeze(0), st.squeeze(0)) if is_2d else (qt, st)

        qt = torch.empty((b, k, n), dtype=torch.float8_e4m3fn, device=dev)
        st = torch.empty((b, k_tiles, n_tiles), dtype=torch.float32, device=dev)
        with torch.cuda.device(dev) if need_dev_ctx else contextlib.nullcontext():
            _fp8_weight_quant_128x128_transposed_triton_kernel[(n_tiles * k_tiles, b)](
                w_contig,
                qt,
                st,
                n,
                k,
                w_contig.stride(0),
                w_contig.stride(1),
                w_contig.stride(2),
                qt.stride(0),
                qt.stride(1),
                qt.stride(2),
                st.stride(0),
                st.stride(1),
                st.stride(2),
                ROUND_BF16=round_bf16 and w_contig.dtype != torch.bfloat16,
                USE_UE8M0=use_ue8m0,
                BLOCK=FP8_BLOCK_SIZE,
                num_warps=4,
            )
        if is_2d:
            qt = qt.squeeze(0)
            st = st.squeeze(0)
        if transform_for_deepgemm:
            return prepare_fp8_weight_for_deepgemm(qt, st, use_ue8m0=use_ue8m0)
        return qt, st

    # CPU reference fallback
    w_work = w_3d.to(torch.bfloat16) if (round_bf16 and w_3d.dtype != torch.bfloat16) else w_3d
    w_f32 = w_work.to(torch.float32)
    pad_n = n_tiles * FP8_BLOCK_SIZE - n
    pad_k = k_tiles * FP8_BLOCK_SIZE - k
    if pad_n or pad_k:
        w_f32 = torch.nn.functional.pad(w_f32, (0, pad_k, 0, pad_n))
    tiled = w_f32.view(b, n_tiles, FP8_BLOCK_SIZE, k_tiles, FP8_BLOCK_SIZE)
    amax = tiled.abs().amax(dim=(2, 4)).clamp(min=FP8_BWD_SCALE_FLOOR)
    s = amax / FP8_MAX
    if use_ue8m0:
        s = ceil_to_ue8m0_tensor(s)
    q_tiled = (tiled / s[:, :, None, :, None]).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    q = q_tiled.view(b, n_tiles * FP8_BLOCK_SIZE, k_tiles * FP8_BLOCK_SIZE)[:, :n, :k]
    qt = q.transpose(1, 2).contiguous()
    st = s.transpose(1, 2).contiguous()
    return (qt.squeeze(0), st.squeeze(0)) if is_2d else (qt, st)


def fp8_transpose_weight_128x128(
    w_q: torch.Tensor,
    w_scale: torch.Tensor,
    *,
    transform_for_deepgemm: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-dequant byte-exact tiled transpose for 2D ``[N, K]`` or 3D ``[E, N, K]`` FP8 weights."""
    if w_q.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D FP8 weight, got {tuple(w_q.shape)}")
    if w_q.dtype is not torch.float8_e4m3fn:
        raise TypeError(f"Expected float8_e4m3fn weight, got {w_q.dtype}")
    is_2d = w_q.ndim == 2
    q_3d = w_q.unsqueeze(0) if is_2d else w_q
    q_contig = q_3d if q_3d.is_contiguous() else q_3d.contiguous()
    b, n, k = int(q_contig.shape[0]), int(q_contig.shape[1]), int(q_contig.shape[2])
    dev = q_contig.device

    if b == 0 or n == 0 or k == 0:
        qt = torch.empty((b, k, n), dtype=torch.float8_e4m3fn, device=dev)
        if transform_for_deepgemm and q_contig.is_cuda:
            n_pack = math.ceil(math.ceil(n / FP8_BLOCK_SIZE) / 4)
            ak = max((k + 3) & ~3, 4)
            st = torch.empty_strided((b, k, n_pack), (ak * n_pack, 1, ak), dtype=torch.int32, device=dev)
        else:
            st = torch.empty(
                (b, math.ceil(k / FP8_BLOCK_SIZE), math.ceil(n / FP8_BLOCK_SIZE)),
                dtype=torch.float32,
                device=dev,
            )
        return (qt.squeeze(0), st.squeeze(0)) if is_2d else (qt, st)

    if q_contig.is_cuda:
        dev_idx = dev.index
        need_dev_ctx = dev_idx is not None and torch.cuda.current_device() != dev_idx
        qt = torch.empty((b, k, n), dtype=torch.float8_e4m3fn, device=dev)
        if (
            (n & 15) == 0
            and (k & 15) == 0
            and (q_contig.data_ptr() & 15) == 0
            and (qt.data_ptr() & 15) == 0
            and _is_sm100_cached(dev)
        ):
            runner = _get_weight_transpose_runner()
            with torch.cuda.device(dev) if need_dev_ctx else contextlib.nullcontext():
                runner(q_contig, qt)
        else:
            n_tiles = math.ceil(n / FP8_BLOCK_SIZE)
            k_tiles = math.ceil(k / FP8_BLOCK_SIZE)
            with torch.cuda.device(dev) if need_dev_ctx else contextlib.nullcontext():
                _fp8_weight_transpose_128x128_triton_kernel[(n_tiles * k_tiles, b)](
                    q_contig.view(torch.uint8),
                    qt.view(torch.uint8),
                    n,
                    k,
                    q_contig.stride(0),
                    q_contig.stride(1),
                    qt.stride(0),
                    qt.stride(1),
                    BLOCK=FP8_BLOCK_SIZE,
                    num_warps=4,
                )
        if transform_for_deepgemm:
            # Reuse NN repack kernel: [b, n_pack, k] stride (n_pack*ak, ak, 1) -> .transpose(-2, -1)
            # gives [b, k, n_pack] stride (n_pack*ak, 1, ak) = exact DeepGEMM NT packed layout!
            s_in = w_scale.unsqueeze(0) if (is_2d and w_scale.ndim == 2) else w_scale
            s_nn = fp8_weight_scale_to_nn(s_in, n=n, k=k)
            st = s_nn.transpose(1, 2)
        else:
            s_in = w_scale.unsqueeze(0) if (is_2d and w_scale.ndim == 2) else w_scale
            s_fp32 = unpack_fp8_weight_ue8m0_scales(s_in, n=n, k=k)
            st = s_fp32.transpose(1, 2).contiguous()
        return (qt.squeeze(0), st.squeeze(0)) if is_2d else (qt, st)

    # CPU reference fallback
    qt = q_contig.transpose(1, 2).contiguous()
    s_in = w_scale.unsqueeze(0) if (is_2d and w_scale.ndim == 2) else w_scale
    s_fp32 = unpack_fp8_weight_ue8m0_scales(s_in, n=n, k=k)
    st = s_fp32.transpose(1, 2).contiguous()
    return (qt.squeeze(0), st.squeeze(0)) if is_2d else (qt, st)


def fp8_quantize_col_128x1_packed(
    x: torch.Tensor,
    *,
    use_ue8m0: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize ``[M, C]`` along dim 0 (128x1) into non-transposed ``([M_pad, C], [ceil(M_pad/512), C])``.

    Zero-pads rows ``[M, M_pad)`` inside the kernel with zero extra BF16 buffer.
    Scale layout ``[ceil(M_pad/512), C]`` stride ``(align_up(C, 4), 1)`` is directly accepted by
    ``deep_gemm.fp8_gemm_tn(..., recipe=(1, 1, 128))``.
    """
    if x.ndim != 2:
        raise ValueError(f"fp8_quantize_col_128x1_packed expects 2D tensor, got {tuple(x.shape)}")
    m, c = int(x.shape[0]), int(x.shape[1])
    m_pad = _align_up(m, FP8_BLOCK_SIZE)
    m_blocks = m_pad // FP8_BLOCK_SIZE
    s_rows = math.ceil(m_blocks / 4) if use_ue8m0 else m_blocks
    aligned_c = max((c + 3) & ~3, 4)
    s_dtype = torch.int32 if use_ue8m0 else torch.float32
    dev = x.device
    if m == 0 or c == 0:
        return (
            torch.empty((0, c), dtype=torch.float8_e4m3fn, device=dev),
            torch.empty_strided((0, c), (aligned_c, 1), dtype=s_dtype, device=dev),
        )

    if x.is_cuda:
        dev_idx = dev.index
        need_dev_ctx = dev_idx is not None and torch.cuda.current_device() != dev_idx
        x_contig = x if x.is_contiguous() else x.contiguous()
        q = torch.empty((m_pad, c), dtype=torch.float8_e4m3fn, device=dev)
        s = torch.empty_strided((s_rows, c), (aligned_c, 1), dtype=s_dtype, device=dev)

        if (
            use_ue8m0
            and x_contig.dtype is torch.bfloat16
            and (c & 7) == 0
            and ((c + 63) >> 6) <= 65535
            and (x_contig.data_ptr() & 15) == 0
            and _is_sm100_cached(dev)
        ):
            runner = _get_col_quant_nt_runner()
            with torch.cuda.device(dev) if need_dev_ctx else contextlib.nullcontext():
                runner(x_contig, q, s)
            return q, s

        block_c = 64 if c >= 64 else 32
        c_blocks = triton.cdiv(c, block_c)
        with torch.cuda.device(dev) if need_dev_ctx else contextlib.nullcontext():
            _fp8_col_quant_128x1_triton_kernel[(m_blocks * c_blocks,)](
                x_contig,
                q,
                s,
                m,
                c,
                m_pad,
                x_contig.stride(0),
                x_contig.stride(1),
                q.stride(0),
                s.stride(0),
                BLOCK_C=block_c,
                TRANSPOSE=False,
                USE_UE8M0=use_ue8m0,
                num_warps=4,
            )
        return q, s

    # CPU reference fallback
    x_f32 = x.to(torch.float32)
    if m_pad != m:
        x_f32 = torch.nn.functional.pad(x_f32, (0, 0, 0, m_pad - m))
    xb = x_f32.view(m_blocks, FP8_BLOCK_SIZE, c)
    amax = xb.abs().amax(dim=1).clamp(min=FP8_BWD_SCALE_FLOOR)
    scale = amax / FP8_MAX
    if use_ue8m0:
        scale = ceil_to_ue8m0_tensor(scale)
    q = (xb / scale[:, None, :]).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).view(m_pad, c).contiguous()
    if use_ue8m0:
        exp = (scale.view(torch.int32) >> 23) & 0xFF
        pad_b = s_rows * 4 - m_blocks
        if pad_b:
            exp = torch.nn.functional.pad(exp, (0, 0, 0, pad_b), value=0)
        exp4 = exp.view(s_rows, 4, c)
        packed = (
            exp4[:, 0, :]
            | (exp4[:, 1, :] << 8)
            | (exp4[:, 2, :] << 16)
            | (exp4[:, 3, :] << 24)
        ).to(torch.int32)
        s_out = torch.empty_strided((s_rows, c), (aligned_c, 1), dtype=torch.int32, device=dev)
        s_out.copy_(packed)
        return q, s_out
    return q, scale.contiguous()


def fp8_quantize_col_128x1_transposed_packed(
    x: torch.Tensor,
    *,
    use_ue8m0: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused 128x1 col-wise quant + transpose ``[M, C] -> ([C, M_pad], [C, ceil(M_pad/512)])``.

    Zero-pads rows ``[M, M_pad)`` inside the kernel with zero extra BF16 buffer.
    Returns MN-major packed UE8M0 scales ``stride=(1, align_up(C, 4))`` directly ready for
    ``deep_gemm.fp8_gemm_nt(..., recipe=(1, 1, 128))``.
    """
    if x.ndim != 2:
        raise ValueError(
            f"fp8_quantize_col_128x1_transposed_packed expects 2D tensor, got {tuple(x.shape)}"
        )
    m, c = int(x.shape[0]), int(x.shape[1])
    m_pad = _align_up(m, FP8_BLOCK_SIZE)
    m_blocks = m_pad // FP8_BLOCK_SIZE
    s_cols = math.ceil(m_blocks / 4) if use_ue8m0 else m_blocks
    aligned_c = max((c + 3) & ~3, 4)
    s_dtype = torch.int32 if use_ue8m0 else torch.float32
    dev = x.device
    if m == 0 or c == 0:
        return (
            torch.empty((c, 0), dtype=torch.float8_e4m3fn, device=dev),
            torch.empty_strided((c, 0), (1, aligned_c), dtype=s_dtype, device=dev),
        )

    if x.is_cuda:
        dev_idx = dev.index
        need_dev_ctx = dev_idx is not None and torch.cuda.current_device() != dev_idx
        x_contig = x if x.is_contiguous() else x.contiguous()
        qt = torch.empty((c, m_pad), dtype=torch.float8_e4m3fn, device=dev)
        st = torch.empty_strided((c, s_cols), (1, aligned_c), dtype=s_dtype, device=dev)

        if (
            use_ue8m0
            and x_contig.dtype is torch.bfloat16
            and (c & 7) == 0
            and ((c + 63) >> 6) <= 65535
            and (x_contig.data_ptr() & 15) == 0
            and _is_sm100_cached(dev)
        ):
            runner = _get_col_quant_t_runner()
            with torch.cuda.device(dev) if need_dev_ctx else contextlib.nullcontext():
                runner(x_contig, qt, st)
            return qt, st

        block_c = 32
        c_blocks = triton.cdiv(c, block_c)
        with torch.cuda.device(dev) if need_dev_ctx else contextlib.nullcontext():
            _fp8_col_quant_128x1_triton_kernel[(m_blocks * c_blocks,)](
                x_contig,
                qt,
                st,
                m,
                c,
                m_pad,
                x_contig.stride(0),
                x_contig.stride(1),
                qt.stride(0),
                st.stride(1),
                BLOCK_C=block_c,
                TRANSPOSE=True,
                USE_UE8M0=use_ue8m0,
                num_warps=4,
            )
        return qt, st

    # CPU reference fallback
    q, s = fp8_quantize_col_128x1_packed(x, use_ue8m0=use_ue8m0)
    qt = q.t().contiguous()
    st = torch.empty_strided((c, s_cols), (1, aligned_c), dtype=s_dtype, device=dev)
    st.copy_(s.t())
    return qt, st


def fp8_quantize_row_and_col_t_packed(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-read dual quantizer emitting ``(q_row, s_row, q_col_t, s_col_t)`` for ``x [M, C]``."""
    if x.ndim != 2:
        raise ValueError(f"fp8_quantize_row_and_col_t_packed expects 2D tensor, got {tuple(x.shape)}")
    m, c = int(x.shape[0]), int(x.shape[1])
    if m == 0 or c == 0:
        q_r, s_r = fp8_quantize_act_1x128(
            x, use_ue8m0=True, pack_ue8m0=True, amax_floor=FP8_BWD_SCALE_FLOOR
        )
        q_t, s_t = fp8_quantize_col_128x1_transposed_packed(x, use_ue8m0=True)
        return q_r, s_r, q_t, s_t

    dev = x.device
    x_contig = x if x.is_contiguous() else x.contiguous()
    m_pad = _align_up(m, FP8_BLOCK_SIZE)
    m_blocks = m_pad // FP8_BLOCK_SIZE
    if (
        x_contig.is_cuda
        and x_contig.dtype is torch.bfloat16
        and (c & 127) == 0
        and (c >> 7) <= 65535
        and (x_contig.data_ptr() & 15) == 0
        and _is_sm100_cached(dev)
    ):
        scr = (c + 511) >> 9
        sct = (m_pad + 511) >> 9
        aligned_m = (m + 3) & ~3
        aligned_c = (c + 3) & ~3
        qr = torch.empty((m, c), dtype=torch.float8_e4m3fn, device=dev)
        sr = torch.empty_strided((m, scr), (1, aligned_m), dtype=torch.int32, device=dev)
        qt = torch.empty((c, m_pad), dtype=torch.float8_e4m3fn, device=dev)
        st = torch.empty_strided((c, sct), (1, aligned_c), dtype=torch.int32, device=dev)
        dev_idx = dev.index
        need_dev_ctx = dev_idx is not None and torch.cuda.current_device() != dev_idx
        runner = _get_dual_row_col_t_runner()
        with torch.cuda.device(dev) if need_dev_ctx else contextlib.nullcontext():
            runner(x_contig, qr, sr, qt, st)
        return qr, sr, qt, st

    q_r, s_r = fp8_quantize_act_1x128(
        x_contig, use_ue8m0=True, pack_ue8m0=True, amax_floor=FP8_BWD_SCALE_FLOOR
    )
    q_t, s_t = fp8_quantize_col_128x1_transposed_packed(x_contig, use_ue8m0=True)
    return q_r, s_r, q_t, s_t


# ---------------------------------------------------------------------------
# Weight carrier resolution & eligibility helpers
# ---------------------------------------------------------------------------


def _resolve_weight_shape_and_dtype(weight: Any) -> tuple[int, int, torch.dtype]:
    if isinstance(weight, tuple) and len(weight) == 2:
        w_q = weight[0]
        return int(w_q.shape[0]), int(w_q.shape[1]), torch.bfloat16
    if hasattr(weight, "qdata"):
        w_q = weight.qdata
        w_dt = getattr(weight, "dtype", torch.bfloat16)
        if not isinstance(w_dt, torch.dtype) or w_dt is torch.float8_e4m3fn:
            w_dt = torch.bfloat16
        return int(w_q.shape[0]), int(w_q.shape[1]), w_dt
    return int(weight.shape[0]), int(weight.shape[1]), weight.dtype


def _resolve_fp8_weight_for_nn(weight: Any) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(w_q [N, K], w_s_nn [ceil(N/512), K])`` for zero-transpose ``fp8_gemm_nn``."""
    if isinstance(weight, tuple) and len(weight) == 2:
        w_q, w_s = weight
        w_q_c = w_q if w_q.is_contiguous() else w_q.contiguous()
        n, k = int(w_q_c.shape[0]), int(w_q_c.shape[1])
        n_pack = math.ceil(math.ceil(n / FP8_BLOCK_SIZE) / 4)
        aligned_k = (k + 3) & ~3
        if w_s.dtype is torch.int32 and tuple(w_s.shape) == (n_pack, k) and w_s.stride() == (aligned_k, 1):
            return w_q_c, w_s
        return w_q_c, fp8_weight_scale_to_nn(w_s, n=n, k=k)
    if hasattr(weight, "qdata"):
        w_q = weight.qdata
        w_q_c = w_q if w_q.is_contiguous() else w_q.contiguous()
        n, k = int(w_q_c.shape[0]), int(w_q_c.shape[1])
        # Prefer already-materialized packed int32 scales (.scale_packed / .scale_req) before
        # .scale so Glm5Fp8Weight's lazy FP32 .scale property is never triggered on GPU.
        w_s = getattr(weight, "scale_packed", None)
        if w_s is None:
            w_s = getattr(weight, "scale_req", None)
        if w_s is None:
            w_s = getattr(weight, "scale", None)
        if w_s is None:
            raise ValueError("FP8 weight carrier must provide .scale_packed, .scale_req, or .scale")
        return w_q_c, fp8_weight_scale_to_nn(w_s, n=n, k=k)
    if not isinstance(weight, torch.Tensor):
        raise TypeError(f"Unsupported weight type for FP8 backward: {type(weight)!r}")
    return fp8_quantize_weight_128x128_nn(weight, use_ue8m0=True, round_bf16=True)


def _resolve_bf16_weight(weight: Any) -> torch.Tensor:
    if isinstance(weight, tuple) and len(weight) == 2:
        from .quant import dequant_fp8_weight_blocks

        return dequant_fp8_weight_blocks(weight[0], weight[1], dtype=torch.bfloat16)
    if hasattr(weight, "qdata"):
        dequant_fn = getattr(weight, "dequantize", None)
        if callable(dequant_fn):
            out = dequant_fn()
            return out if out.dtype is torch.bfloat16 else out.to(torch.bfloat16)
        from .quant import dequant_fp8_weight_blocks

        w_s = getattr(weight, "scale_packed", None)
        if w_s is None:
            w_s = getattr(weight, "scale_req", None)
        if w_s is None:
            w_s = getattr(weight, "scale", None)
        return dequant_fp8_weight_blocks(weight.qdata, w_s, dtype=torch.bfloat16)
    return weight if weight.dtype is torch.bfloat16 else weight.to(torch.bfloat16)


def sm100_fp8_dgrad_eligible(n: int, k: int) -> bool:
    """Return True when ``dX [M, K] = dY [M, N] @ W [N, K]`` satisfies SM100 FP8 NN bounds."""
    return n > 0 and k >= 64 and (n & 127) == 0 and (k & 63) == 0


def sm100_fp8_wgrad_eligible(n: int, k: int) -> bool:
    """Return True when ``dW [N, K] = dY^T [N, M] @ X [M, K]`` satisfies SM100 FP8 NT bounds."""
    return n >= 64 and k >= 64 and (n & 63) == 0 and (k & 63) == 0


# ---------------------------------------------------------------------------
# Reusable Dense FP8 Backward Operators (dgrad, wgrad, linear, SwiGLU MLP)
# ---------------------------------------------------------------------------


def sm100_fp8_dgrad(
    grad_out: torch.Tensor,
    weight: Any,
    *,
    dx_accum: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
    prequant_dy: tuple[torch.Tensor, torch.Tensor] | None = None,
    force_fp8: bool = False,
) -> torch.Tensor:
    """Compute ``dX [M, K] = dY [M, N] @ W [N, K]`` (or in-place ``dx_accum += dY @ W``) in FP8.

    Uses zero-transpose ``deep_gemm.fp8_gemm_nn`` with native ``c=`` accumulation in BF16/FP32.
    Falls back cleanly to BF16 ``torch.mm``/``torch.addmm`` when shapes are ineligible or when
    ``M <= _FP8_DGRAD_MIN_M`` (unless ``force_fp8=True``).
    """
    if grad_out.ndim != 2:
        raise ValueError(f"sm100_fp8_dgrad expects 2D grad_out, got {tuple(grad_out.shape)}")
    m, n = int(grad_out.shape[0]), int(grad_out.shape[1])
    w_n, k, _ = _resolve_weight_shape_and_dtype(weight)
    if w_n != n:
        raise ValueError(f"dgrad inner dim mismatch: grad_out has N={n}, weight has N={w_n}")
    target_dtype = dx_accum.dtype if dx_accum is not None else (out_dtype or grad_out.dtype)
    dev = grad_out.device

    if m == 0:
        if dx_accum is not None:
            return dx_accum
        return torch.empty((0, k), dtype=target_dtype, device=dev)

    use_fp8 = (
        grad_out.is_cuda
        and _is_sm100_cached(dev)
        and sm100_fp8_dgrad_eligible(n, k)
        and (
            force_fp8
            or prequant_dy is not None
            or (m > _FP8_DGRAD_MIN_M and (m * n * k) >= _FP8_BWD_MIN_MACS)
        )
    )
    if not use_fp8:
        g_bf16 = (
            grad_out
            if (grad_out.dtype is torch.bfloat16 and grad_out.is_contiguous())
            else grad_out.to(torch.bfloat16).contiguous()
        )
        w_bf16 = _resolve_bf16_weight(weight)
        if dx_accum is not None:
            if dx_accum.dtype is torch.bfloat16 and dx_accum.is_contiguous():
                torch.addmm(dx_accum, g_bf16, w_bf16, out=dx_accum)
                return dx_accum
            dx_accum.add_(torch.mm(g_bf16, w_bf16).to(dx_accum.dtype))
            return dx_accum
        dx = torch.mm(g_bf16, w_bf16)
        return dx if dx.dtype is target_dtype else dx.to(target_dtype)

    dev_idx = dev.index
    need_dev_ctx = dev_idx is not None and torch.cuda.current_device() != dev_idx
    with torch.cuda.device(dev) if need_dev_ctx else contextlib.nullcontext():
        if prequant_dy is not None:
            dy_q, dy_s = prequant_dy
        else:
            g_bf16 = (
                grad_out
                if (grad_out.dtype is torch.bfloat16 and grad_out.is_contiguous())
                else grad_out.to(torch.bfloat16).contiguous()
            )
            dy_q, dy_s = _fp8_quantize_act_1x128_packed_sm100_fast(
                g_bf16, amax_floor=FP8_BWD_SCALE_FLOOR
            )
        w_q, w_s_nn = _resolve_fp8_weight_for_nn(weight)

        _, fp8_gemm_nn, _, get_pdl, set_pdl = _get_fp8_bwd_deepgemm_ops()
        enable_pdl = (m * n * k) <= _FP8_BWD_PDL_MAX_MACS

        if dx_accum is not None:
            if dx_accum.dtype in (torch.bfloat16, torch.float32) and dx_accum.is_contiguous():
                _call_dg_gemm_with_pdl(
                    fp8_gemm_nn,
                    get_pdl,
                    set_pdl,
                    (dy_q, dy_s),
                    (w_q, w_s_nn),
                    dx_accum,
                    c=dx_accum,
                    enable_pdl=enable_pdl,
                )
                return dx_accum
            tmp = torch.empty((m, k), dtype=torch.bfloat16, device=dev)
            _call_dg_gemm_with_pdl(
                fp8_gemm_nn, get_pdl, set_pdl, (dy_q, dy_s), (w_q, w_s_nn), tmp, enable_pdl=enable_pdl
            )
            dx_accum.add_(tmp.to(dx_accum.dtype))
            return dx_accum

        gemm_dtype = target_dtype if target_dtype in (torch.bfloat16, torch.float32) else torch.bfloat16
        dx = torch.empty((m, k), dtype=gemm_dtype, device=dev)
        _call_dg_gemm_with_pdl(
            fp8_gemm_nn, get_pdl, set_pdl, (dy_q, dy_s), (w_q, w_s_nn), dx, enable_pdl=enable_pdl
        )
        return dx if dx.dtype is target_dtype else dx.to(target_dtype)


def sm100_fp8_wgrad(
    grad_out: torch.Tensor,
    x: torch.Tensor,
    *,
    dw_accum: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
    prequant_dy_t: tuple[torch.Tensor, torch.Tensor] | None = None,
    prequant_x_t: tuple[torch.Tensor, torch.Tensor] | None = None,
    force_fp8: bool = False,
) -> torch.Tensor:
    """Compute ``dW [N, K] = dY^T [N, M] @ X [M, K]`` (or in-place ``dw_accum += dY^T @ X``) in FP8.

    Uses fused 128x1 col-quant + bank-free SMEM transpose + ``deep_gemm.fp8_gemm_nt(..., recipe=(1, 1, 128))``,
    writing BF16 or FP32 directly in the GEMM epilogue with native ``c=`` accumulation.
    """
    if grad_out.ndim != 2 or x.ndim != 2:
        raise ValueError(
            f"sm100_fp8_wgrad expects 2D tensors, got grad_out={tuple(grad_out.shape)} x={tuple(x.shape)}"
        )
    m, n = int(grad_out.shape[0]), int(grad_out.shape[1])
    m_x, k = int(x.shape[0]), int(x.shape[1])
    if m != m_x:
        raise ValueError(f"wgrad batch mismatch: grad_out has M={m}, x has M={m_x}")
    target_dtype = dw_accum.dtype if dw_accum is not None else (out_dtype or x.dtype)
    dev = grad_out.device

    if m == 0:
        if dw_accum is not None:
            return dw_accum
        return torch.zeros((n, k), dtype=target_dtype, device=dev)

    use_fp8 = (
        grad_out.is_cuda
        and _is_sm100_cached(dev)
        and sm100_fp8_wgrad_eligible(n, k)
        and (
            force_fp8
            or (prequant_dy_t is not None and prequant_x_t is not None)
            or (m > _FP8_WGRAD_MIN_M and (m * n * k) >= _FP8_BWD_MIN_MACS)
        )
    )
    if not use_fp8:
        g_bf16 = (
            grad_out
            if (grad_out.dtype is torch.bfloat16 and grad_out.is_contiguous())
            else grad_out.to(torch.bfloat16).contiguous()
        )
        x_bf16 = (
            x
            if (x.dtype is torch.bfloat16 and x.is_contiguous())
            else x.to(torch.bfloat16).contiguous()
        )
        if dw_accum is not None:
            if dw_accum.dtype is torch.bfloat16 and dw_accum.is_contiguous():
                torch.addmm(dw_accum, g_bf16.t(), x_bf16, out=dw_accum)
                return dw_accum
            dw_accum.add_(torch.mm(g_bf16.t(), x_bf16).to(dw_accum.dtype))
            return dw_accum
        dw = torch.mm(g_bf16.t(), x_bf16)
        return dw if dw.dtype is target_dtype else dw.to(target_dtype)

    dev_idx = dev.index
    need_dev_ctx = dev_idx is not None and torch.cuda.current_device() != dev_idx
    with torch.cuda.device(dev) if need_dev_ctx else contextlib.nullcontext():
        if prequant_dy_t is not None:
            dy_t_q, dy_t_s = prequant_dy_t
        else:
            g_in = grad_out if grad_out.is_contiguous() else grad_out.contiguous()
            dy_t_q, dy_t_s = fp8_quantize_col_128x1_transposed_packed(g_in, use_ue8m0=True)
        if prequant_x_t is not None:
            x_t_q, x_t_s = prequant_x_t
        else:
            x_in = x if x.is_contiguous() else x.contiguous()
            x_t_q, x_t_s = fp8_quantize_col_128x1_transposed_packed(x_in, use_ue8m0=True)

        fp8_gemm_nt, _, _, get_pdl, set_pdl = _get_fp8_bwd_deepgemm_ops()
        m_pad = int(dy_t_q.shape[1])
        enable_pdl = (n * k * m_pad) <= _FP8_BWD_PDL_MAX_MACS

        # Wgrad calls fp8_gemm_nt on (N, M_pad) x (K, M_pad) -> (N, K) where
        # M_gemm=N and N_gemm=K are fixed model weight dims and K_gemm=M_pad is
        # the dynamic packed token count. Pass compiled_dims="mn" so DeepGEMM
        # compiles SHAPE_K=0 dynamically instead of JIT-compiling 3 cubins (~7.5s)
        # for every new 128-aligned sequence length mid-training.
        if dw_accum is not None:
            if dw_accum.dtype in (torch.bfloat16, torch.float32) and dw_accum.is_contiguous():
                _call_dg_gemm_with_pdl(
                    fp8_gemm_nt,
                    get_pdl,
                    set_pdl,
                    (dy_t_q, dy_t_s),
                    (x_t_q, x_t_s),
                    dw_accum,
                    c=dw_accum,
                    recipe=(1, 1, FP8_BLOCK_SIZE),
                    compiled_dims="mn",
                    enable_pdl=enable_pdl,
                )
                return dw_accum
            tmp = torch.empty((n, k), dtype=torch.bfloat16, device=dev)
            _call_dg_gemm_with_pdl(
                fp8_gemm_nt,
                get_pdl,
                set_pdl,
                (dy_t_q, dy_t_s),
                (x_t_q, x_t_s),
                tmp,
                recipe=(1, 1, FP8_BLOCK_SIZE),
                compiled_dims="mn",
                enable_pdl=enable_pdl,
            )
            dw_accum.add_(tmp.to(dw_accum.dtype))
            return dw_accum

        gemm_dtype = target_dtype if target_dtype in (torch.bfloat16, torch.float32) else torch.bfloat16
        dw = torch.empty((n, k), dtype=gemm_dtype, device=dev)
        _call_dg_gemm_with_pdl(
            fp8_gemm_nt,
            get_pdl,
            set_pdl,
            (dy_t_q, dy_t_s),
            (x_t_q, x_t_s),
            dw,
            recipe=(1, 1, FP8_BLOCK_SIZE),
            compiled_dims="mn",
            enable_pdl=enable_pdl,
        )
        return dw if dw.dtype is target_dtype else dw.to(target_dtype)


def sm100_fp8_linear_backward(
    grad_out: torch.Tensor,
    x: torch.Tensor,
    weight: Any,
    *,
    need_x: bool = True,
    need_w: bool = True,
    dx_accum: torch.Tensor | None = None,
    dw_accum: torch.Tensor | None = None,
    x_dtype: torch.dtype | None = None,
    w_dtype: torch.dtype | None = None,
    prequant_x_t: tuple[torch.Tensor, torch.Tensor] | None = None,
    force_fp8: bool = False,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Compute dense linear backward ``(dx, dw)`` in pure SM100 FP8 (single-read dual ``grad_out`` quant).

    Supports 2D and N-D ``grad_out``/``x``, BF16/FP32 tensors, ``Glm5Fp8Weight``/``FP8ExpertWeight``
    duck-typed carriers, and in-place ``dx_accum``/``dw_accum`` accumulation via DeepGEMM ``c=``.
    """
    if not (need_x or need_w):
        return dx_accum, dw_accum

    orig_x_shape = x.shape
    is_2d = x.ndim == 2
    n_dim = int(grad_out.shape[-1])
    k_dim = int(orig_x_shape[-1])
    g_2d = grad_out if (grad_out.ndim == 2 and grad_out.is_contiguous()) else grad_out.reshape(-1, n_dim).contiguous()
    x_2d = x if (is_2d and x.is_contiguous()) else x.reshape(-1, k_dim).contiguous()
    m = int(g_2d.shape[0])
    w_n, w_k, resolved_w_dtype = _resolve_weight_shape_and_dtype(weight)
    if w_n != n_dim or w_k != k_dim:
        raise ValueError(
            f"sm100_fp8_linear_backward shape mismatch: grad_out={tuple(g_2d.shape)}, "
            f"x={tuple(x_2d.shape)}, weight={(w_n, w_k)}"
        )

    target_x_dtype = x_dtype or x.dtype
    target_w_dtype = w_dtype or resolved_w_dtype
    dx_acc_2d = (
        None
        if dx_accum is None
        else (dx_accum if dx_accum.ndim == 2 else dx_accum.reshape(m, k_dim))
    )

    if m == 0:
        dx_out = (
            dx_accum
            if dx_accum is not None
            else (torch.empty(orig_x_shape, dtype=target_x_dtype, device=x.device) if need_x else None)
        )
        dw_out = (
            dw_accum
            if dw_accum is not None
            else (torch.zeros((n_dim, k_dim), dtype=target_w_dtype, device=x.device) if need_w else None)
        )
        return dx_out, dw_out

    # Single-read dual quant of grad_out cuts quant time by 13-18.5% on mid-sized shapes
    # (M*N <= 8192*12288) while large shapes (e.g. 32Kx24K) keep the separate path to avoid
    # holding M*N bytes of dy_t across dgrad.
    dx_2d: torch.Tensor | None = dx_acc_2d
    dw: torch.Tensor | None = dw_accum
    pre_dy: tuple[torch.Tensor, torch.Tensor] | None = None
    pre_dy_t: tuple[torch.Tensor, torch.Tensor] | None = None
    if (
        need_x
        and need_w
        and g_2d.is_cuda
        and g_2d.dtype is torch.bfloat16
        and _is_sm100_cached(g_2d.device)
        and (m * n_dim) <= (8192 * 12288)
        and (n_dim & 127) == 0
        and (n_dim >> 7) <= 65535
        and (g_2d.data_ptr() & 15) == 0
        and sm100_fp8_dgrad_eligible(n_dim, k_dim)
        and sm100_fp8_wgrad_eligible(n_dim, k_dim)
    ):
        dy_r, dy_sr, dy_t, dy_st = fp8_quantize_row_and_col_t_packed(g_2d)
        pre_dy = (dy_r, dy_sr)
        pre_dy_t = (dy_t, dy_st)
        del dy_r, dy_sr, dy_t, dy_st
    if need_x:
        dx_2d = sm100_fp8_dgrad(
            g_2d,
            weight,
            dx_accum=dx_acc_2d,
            out_dtype=target_x_dtype,
            prequant_dy=pre_dy,
            force_fp8=force_fp8,
        )
        pre_dy = None
    if need_w:
        dw = sm100_fp8_wgrad(
            g_2d,
            x_2d,
            dw_accum=dw_accum,
            out_dtype=target_w_dtype,
            prequant_dy_t=pre_dy_t,
            prequant_x_t=prequant_x_t,
            force_fp8=force_fp8,
        )
        pre_dy_t = None

    if dx_2d is None:
        return None, dw
    dx_final = dx_accum if dx_accum is not None else (dx_2d if is_2d else dx_2d.view(orig_x_shape))
    return dx_final, dw


def sm100_fp8_swiglu_mlp_backward(
    grad_out: torch.Tensor,
    x: torch.Tensor,
    gate: torch.Tensor,
    up: torch.Tensor,
    act: torch.Tensor | None,
    gate_w: Any,
    up_w: Any,
    down_w: Any,
    *,
    needs: tuple[bool, bool, bool, bool] = (True, True, True, True),
    x_dtype: torch.dtype | None = None,
    wg_dtype: torch.dtype | None = None,
    wu_dtype: torch.dtype | None = None,
    wd_dtype: torch.dtype | None = None,
    dx_accum: torch.Tensor | None = None,
    force_fp8: bool = False,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Fused SM100 pure-FP8 SwiGLU MLP backward (for dense MLPs & MoE shared experts).

    Pipeline:
    1. Single-read dual quantization of ``grad_out`` (``1x128`` row + ``128x1`` col_t) when needed.
    2. Zero-transpose FP8 ``d_act = grad_out @ W_down`` via ``fp8_gemm_nn``.
    3. Single-pass CuTe ``_Sm100Fp8FusedDSwiGLUQuant`` reading ``(gate, up, d_act)`` ONCE and
       emitting FP8 ``dg_row, du_row, dg_col_t, du_col_t, act_col_t`` directly (never materializing
       BF16 ``dgate``/``dup`` and never reading ``act`` from HBM when ``d_act`` runs).
    4. FP8 ``dw_down = grad_out^T @ act`` via ``fp8_gemm_nt(..., recipe=(1, 1, 128))``.
    5. Shared single ``x`` col-quant+transpose -> FP8 ``dw_gate`` and ``dw_up``.
    6. Zero-transpose FP8 ``dx = dgate @ W_gate + dup @ W_up`` using native in-place ``c=``!
    """
    need_x, need_wg, need_wu, need_wd = (bool(needs[0]), bool(needs[1]), bool(needs[2]), bool(needs[3]))
    if not (need_x or need_wg or need_wu or need_wd):
        return dx_accum, None, None, None

    h_dim = int(x.shape[-1])
    i_dim = int(gate.shape[-1])
    g_bf16 = (
        grad_out
        if (grad_out.ndim == 2 and grad_out.dtype is torch.bfloat16 and grad_out.is_contiguous())
        else grad_out.reshape(-1, h_dim).to(torch.bfloat16).contiguous()
    )
    x_bf16 = (
        x
        if (x.ndim == 2 and x.dtype is torch.bfloat16 and x.is_contiguous())
        else x.reshape(-1, h_dim).to(torch.bfloat16).contiguous()
    )
    gate_bf16 = (
        gate
        if (gate.ndim == 2 and gate.dtype is torch.bfloat16 and gate.is_contiguous())
        else gate.reshape(-1, i_dim).to(torch.bfloat16).contiguous()
    )
    up_bf16 = (
        up
        if (up.ndim == 2 and up.dtype is torch.bfloat16 and up.is_contiguous())
        else up.reshape(-1, i_dim).to(torch.bfloat16).contiguous()
    )

    m = int(x_bf16.shape[0])
    _, _, wg_dt_res = _resolve_weight_shape_and_dtype(gate_w)
    _, _, wu_dt_res = _resolve_weight_shape_and_dtype(up_w)
    _, _, wd_dt_res = _resolve_weight_shape_and_dtype(down_w)
    target_x_dt = x_dtype or x.dtype
    target_wg_dt = wg_dtype or wg_dt_res
    target_wu_dt = wu_dtype or wu_dt_res
    target_wd_dt = wd_dtype or wd_dt_res
    dev = x_bf16.device

    if m == 0:
        dx_empty = (
            dx_accum
            if dx_accum is not None
            else (torch.empty_like(x_bf16, dtype=target_x_dt) if need_x else None)
        )
        dw_g = torch.zeros((i_dim, h_dim), dtype=target_wg_dt, device=dev) if need_wg else None
        dw_u = torch.zeros((i_dim, h_dim), dtype=target_wu_dt, device=dev) if need_wu else None
        dw_d = torch.zeros((h_dim, i_dim), dtype=target_wd_dt, device=dev) if need_wd else None
        return dx_empty, dw_g, dw_u, dw_d

    use_fp8 = (
        x_bf16.is_cuda
        and _is_sm100_cached(dev)
        and (h_dim & 127) == 0
        and (i_dim & 127) == 0
        and h_dim >= 128
        and i_dim >= 128
        and (force_fp8 or (m > _FP8_SWIGLU_BWD_MIN_M and (m * h_dim * i_dim) >= _FP8_BWD_MIN_MACS))
    )

    if not use_fp8:
        # Clean BF16 STE fallback matching _glm5_swiglu_mlp_bwd_core for tiny M / non-SM100 / CPU.
        from ..moe.shared_expert_vjp import _shared_silu_mul_bwd_kernel

        dw_down: torch.Tensor | None = None
        if need_wd:
            if act is None:
                act_bf16 = (torch.nn.functional.silu(gate_bf16.float()) * up_bf16.float()).to(torch.bfloat16)
            else:
                act_bf16 = (
                    act
                    if (act.ndim == 2 and act.dtype is torch.bfloat16 and act.is_contiguous())
                    else act.reshape(-1, i_dim).to(torch.bfloat16).contiguous()
                )
            dw_down = torch.mm(g_bf16.t(), act_bf16)
            if target_wd_dt is not torch.bfloat16:
                dw_down = dw_down.to(target_wd_dt)

        dx: torch.Tensor | None = dx_accum
        dw_gate: torch.Tensor | None = None
        dw_up: torch.Tensor | None = None
        if need_x or need_wg or need_wu:
            wd_b = _resolve_bf16_weight(down_w)
            d_act = torch.mm(g_bf16, wd_b)
            if g_bf16.is_cuda:
                dgate = torch.empty_like(gate_bf16)
                dup = torch.empty_like(up_bf16)
                n_elems = int(gate_bf16.numel())
                dev_idx = dev.index
                need_dev_ctx = dev_idx is not None and torch.cuda.current_device() != dev_idx
                with torch.cuda.device(dev) if need_dev_ctx else contextlib.nullcontext():
                    _shared_silu_mul_bwd_kernel[(triton.cdiv(n_elems, 2048),)](
                        gate_bf16, up_bf16, d_act, dgate, dup, n_elems, BLOCK=2048, num_warps=8
                    )
            else:
                gf = gate_bf16.float()
                uf = up_bf16.float()
                daf = d_act.float()
                sig = torch.sigmoid(gf)
                dgate = (daf * uf * sig * (1.0 + gf * (1.0 - sig))).to(torch.bfloat16)
                dup = (daf * gf * sig).to(torch.bfloat16)
            del d_act

            if need_wg:
                dw_gate = torch.mm(dgate.t(), x_bf16)
                if target_wg_dt is not torch.bfloat16:
                    dw_gate = dw_gate.to(target_wg_dt)
            if need_wu:
                dw_up = torch.mm(dup.t(), x_bf16)
                if target_wu_dt is not torch.bfloat16:
                    dw_up = dw_up.to(target_wu_dt)
            if need_x:
                wg_b = _resolve_bf16_weight(gate_w)
                wu_b = _resolve_bf16_weight(up_w)
                if dx_accum is not None:
                    if dx_accum.dtype is torch.bfloat16 and dx_accum.is_contiguous():
                        torch.addmm(dx_accum, dgate, wg_b, out=dx_accum)
                        torch.addmm(dx_accum, dup, wu_b, out=dx_accum)
                    else:
                        dx_accum.add_(torch.mm(dgate, wg_b).to(dx_accum.dtype))
                        dx_accum.add_(torch.mm(dup, wu_b).to(dx_accum.dtype))
                    dx = dx_accum
                else:
                    dx = torch.mm(dgate, wg_b)
                    torch.addmm(dx, dup, wu_b, out=dx)
                    if target_x_dt is not torch.bfloat16:
                        dx = dx.to(target_x_dt)
            del dgate, dup
        return dx, dw_gate, dw_up, dw_down

    # Fast pure-FP8 SM100 path
    dev_idx = dev.index
    need_dev_ctx = dev_idx is not None and torch.cuda.current_device() != dev_idx
    with torch.cuda.device(dev) if need_dev_ctx else contextlib.nullcontext():
        need_upper = need_x or need_wg or need_wu

        # Special fast case: only need_wd (skip d_act and dSwiGLU completely!).
        if not need_upper:
            if act is None:
                act_bf16 = (torch.nn.functional.silu(gate_bf16.float()) * up_bf16.float()).to(
                    torch.bfloat16
                )
            else:
                act_bf16 = (
                    act
                    if (act.ndim == 2 and act.dtype is torch.bfloat16 and act.is_contiguous())
                    else act.reshape(-1, i_dim).to(torch.bfloat16).contiguous()
                )
            dw_down = sm100_fp8_wgrad(
                g_bf16, act_bf16, out_dtype=target_wd_dt, force_fp8=True
            )
            return dx_accum, None, None, dw_down

        # 1. d_act [M, I] = grad_out @ W_down (zero-transpose FP8 NN).
        # Quantize grad_out separately (row for d_act, then col_t right before dw_down) so
        # dy_col_t does not occupy HBM across d_act + dSwiGLU while running at 7.0/6.3 TB/s.
        d_act = sm100_fp8_dgrad(
            g_bf16,
            down_w,
            out_dtype=torch.bfloat16,
            force_fp8=True,
        )

        # 3. Single-pass fused dSwiGLU + up to 5 FP8 quant outputs!
        m_pad = _align_up(m, FP8_BLOCK_SIZE)
        m_blocks = m_pad // FP8_BLOCK_SIZE
        scr_i = (i_dim + 511) >> 9
        sct_m = (m_pad + 511) >> 9
        aligned_m = (m + 3) & ~3
        aligned_i = (i_dim + 3) & ~3

        # Allocate only needed FP8 buffers; use lightweight non-written placeholders for skipped outputs.
        can_fused_cute = (
            (i_dim >> 7) <= 65535
            and (gate_bf16.data_ptr() & 15) == 0
            and (up_bf16.data_ptr() & 15) == 0
            and (d_act.data_ptr() & 15) == 0
        )

        dg_row_q: torch.Tensor | None = None
        dg_row_s: torch.Tensor | None = None
        du_row_q: torch.Tensor | None = None
        du_row_s: torch.Tensor | None = None
        dg_col_t_q: torch.Tensor | None = None
        dg_col_t_s: torch.Tensor | None = None
        du_col_t_q: torch.Tensor | None = None
        du_col_t_s: torch.Tensor | None = None
        act_col_t_q: torch.Tensor | None = None
        act_col_t_s: torch.Tensor | None = None

        if can_fused_cute:
            need_mask = (
                (1 if need_x else 0)
                | (2 if need_wg else 0)
                | (4 if need_wu else 0)
                | (8 if need_wd else 0)
            )
            dg_row_s_buf: torch.Tensor | None = None
            du_row_s_buf: torch.Tensor | None = None
            dg_col_t_s_buf: torch.Tensor | None = None
            du_col_t_s_buf: torch.Tensor | None = None
            act_col_t_s_buf: torch.Tensor | None = None
            if need_x:
                dg_row_q = torch.empty((m, i_dim), dtype=torch.float8_e4m3fn, device=dev)
                dg_row_s_buf = torch.empty((scr_i, aligned_m), dtype=torch.int32, device=dev)
                dg_row_s = dg_row_s_buf[:, :m].transpose(0, 1)
                du_row_q = torch.empty((m, i_dim), dtype=torch.float8_e4m3fn, device=dev)
                du_row_s_buf = torch.empty((scr_i, aligned_m), dtype=torch.int32, device=dev)
                du_row_s = du_row_s_buf[:, :m].transpose(0, 1)
            if need_wg:
                dg_col_t_q = torch.empty((i_dim, m_pad), dtype=torch.float8_e4m3fn, device=dev)
                dg_col_t_s_buf = torch.empty((sct_m, aligned_i), dtype=torch.int32, device=dev)
                dg_col_t_s = dg_col_t_s_buf[:, :i_dim].transpose(0, 1)
            if need_wu:
                du_col_t_q = torch.empty((i_dim, m_pad), dtype=torch.float8_e4m3fn, device=dev)
                du_col_t_s_buf = torch.empty((sct_m, aligned_i), dtype=torch.int32, device=dev)
                du_col_t_s = du_col_t_s_buf[:, :i_dim].transpose(0, 1)
            if need_wd:
                act_col_t_q = torch.empty((i_dim, m_pad), dtype=torch.float8_e4m3fn, device=dev)
                act_col_t_s_buf = torch.empty((sct_m, aligned_i), dtype=torch.int32, device=dev)
                act_col_t_s = act_col_t_s_buf[:, :i_dim].transpose(0, 1)

            # Use 1-element scratch buffers for disabled output slots instead of aliasing inputs.
            dummy_q = get_dummy_out_buf(dev, torch.float8_e4m3fn)
            dummy_s = get_dummy_out_buf(dev, torch.int32)

            runner = _get_fused_dswiglu_quant_runner()
            runner(
                gate_bf16,
                up_bf16,
                d_act,
                dg_row_q.view(-1) if dg_row_q is not None else dummy_q,
                dg_row_s_buf.view(-1) if dg_row_s_buf is not None else dummy_s,
                du_row_q.view(-1) if du_row_q is not None else dummy_q,
                du_row_s_buf.view(-1) if du_row_s_buf is not None else dummy_s,
                dg_col_t_q.view(-1) if dg_col_t_q is not None else dummy_q,
                dg_col_t_s_buf.view(-1) if dg_col_t_s_buf is not None else dummy_s,
                du_col_t_q.view(-1) if du_col_t_q is not None else dummy_q,
                du_col_t_s_buf.view(-1) if du_col_t_s_buf is not None else dummy_s,
                act_col_t_q.view(-1) if act_col_t_q is not None else dummy_q,
                act_col_t_s_buf.view(-1) if act_col_t_s_buf is not None else dummy_s,
                m_pad,
                aligned_m,
                aligned_i,
                need_mask,
            )
            del (
                d_act,
                dg_row_s_buf,
                du_row_s_buf,
                dg_col_t_s_buf,
                du_col_t_s_buf,
                act_col_t_s_buf,
            )
        else:
            from ..moe.shared_expert_vjp import _shared_silu_mul_bwd_kernel

            dgate = torch.empty_like(gate_bf16)
            dup = torch.empty_like(up_bf16)
            n_elems = int(gate_bf16.numel())
            _shared_silu_mul_bwd_kernel[(triton.cdiv(n_elems, 2048),)](
                gate_bf16, up_bf16, d_act, dgate, dup, n_elems, BLOCK=2048, num_warps=8
            )
            del d_act
            if need_x and need_wg:
                dg_row_q, dg_row_s, dg_col_t_q, dg_col_t_s = fp8_quantize_row_and_col_t_packed(dgate)
            elif need_x:
                dg_row_q, dg_row_s = _fp8_quantize_act_1x128_packed_sm100_fast(
                    dgate, amax_floor=FP8_BWD_SCALE_FLOOR
                )
            elif need_wg:
                dg_col_t_q, dg_col_t_s = fp8_quantize_col_128x1_transposed_packed(dgate)
            del dgate
            if need_x and need_wu:
                du_row_q, du_row_s, du_col_t_q, du_col_t_s = fp8_quantize_row_and_col_t_packed(dup)
            elif need_x:
                du_row_q, du_row_s = _fp8_quantize_act_1x128_packed_sm100_fast(
                    dup, amax_floor=FP8_BWD_SCALE_FLOOR
                )
            elif need_wu:
                du_col_t_q, du_col_t_s = fp8_quantize_col_128x1_transposed_packed(dup)
            del dup
            if need_wd:
                act_bf16 = (
                    (torch.nn.functional.silu(gate_bf16.float()) * up_bf16.float()).to(torch.bfloat16)
                    if act is None
                    else (
                        act
                        if (act.ndim == 2 and act.dtype is torch.bfloat16 and act.is_contiguous())
                        else act.reshape(-1, i_dim).to(torch.bfloat16).contiguous()
                    )
                )
                act_col_t_q, act_col_t_s = fp8_quantize_col_128x1_transposed_packed(act_bf16)
                del act_bf16

        # 4. dw_down = grad_out^T @ act (quantize grad_out col_t right here and release immediately!).
        dw_down = None
        if need_wd:
            assert act_col_t_q is not None and act_col_t_s is not None
            dw_down = sm100_fp8_wgrad(
                g_bf16,
                gate_bf16,  # shape/device reference only; prequant act_col_t is used directly
                out_dtype=target_wd_dt,
                prequant_x_t=(act_col_t_q, act_col_t_s),
                force_fp8=True,
            )
            del act_col_t_q, act_col_t_s

        # 5. dw_gate & dw_up sharing ONE col-quantized x_col_t!
        dw_gate = None
        dw_up = None
        if need_wg or need_wu:
            x_col_t_q, x_col_t_s = fp8_quantize_col_128x1_transposed_packed(x_bf16, use_ue8m0=True)
            if need_wg:
                assert dg_col_t_q is not None and dg_col_t_s is not None
                dw_gate = sm100_fp8_wgrad(
                    gate_bf16,
                    x_bf16,
                    out_dtype=target_wg_dt,
                    prequant_dy_t=(dg_col_t_q, dg_col_t_s),
                    prequant_x_t=(x_col_t_q, x_col_t_s),
                    force_fp8=True,
                )
                del dg_col_t_q, dg_col_t_s
            if need_wu:
                assert du_col_t_q is not None and du_col_t_s is not None
                dw_up = sm100_fp8_wgrad(
                    up_bf16,
                    x_bf16,
                    out_dtype=target_wu_dt,
                    prequant_dy_t=(du_col_t_q, du_col_t_s),
                    prequant_x_t=(x_col_t_q, x_col_t_s),
                    force_fp8=True,
                )
                del du_col_t_q, du_col_t_s
            del x_col_t_q, x_col_t_s

        # 6. dx = dgate @ W_gate + dup @ W_up using zero-transpose NN + native in-place c= accumulation!
        dx = dx_accum
        if need_x:
            assert dg_row_q is not None and dg_row_s is not None
            assert du_row_q is not None and du_row_s is not None
            dx = sm100_fp8_dgrad(
                gate_bf16,
                gate_w,
                dx_accum=dx_accum,
                out_dtype=target_x_dt,
                prequant_dy=(dg_row_q, dg_row_s),
                force_fp8=True,
            )
            del dg_row_q, dg_row_s
            dx = sm100_fp8_dgrad(
                up_bf16,
                up_w,
                dx_accum=dx,
                out_dtype=target_x_dt,
                prequant_dy=(du_row_q, du_row_s),
                force_fp8=True,
            )
            del du_row_q, du_row_s

        return dx, dw_gate, dw_up, dw_down


__all__ = [
    "fp8_quantize_col_128x1_packed",
    "fp8_quantize_col_128x1_transposed_packed",
    "fp8_quantize_row_and_col_t_packed",
    "fp8_quantize_weight_128x128_nn",
    "fp8_quantize_weight_128x128_transposed",
    "fp8_transpose_weight_128x128",
    "fp8_weight_scale_to_nn",
    "sm100_fp8_backward_cute_prepare",
    "sm100_fp8_dgrad",
    "sm100_fp8_dgrad_eligible",
    "sm100_fp8_linear_backward",
    "sm100_fp8_swiglu_mlp_backward",
    "sm100_fp8_wgrad",
    "sm100_fp8_wgrad_eligible",
]
