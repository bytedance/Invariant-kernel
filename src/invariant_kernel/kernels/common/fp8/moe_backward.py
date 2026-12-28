# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Zero-host-sync SM100 FP8 W8A8 routed SwiGLU MoE backward pass.

Implements the full 5-GEMM SM100 DeepGEMM FP8 grouped backward pipeline for both
deduplicated EP streaming (``sm100_fp8_moe_backward_dedup``) and EP=1 local/state
autograd (``sm100_fp8_swiglu_moe_backward_from_state``, ``sm100_fp8_swiglu_moe_backward``):

- Zero host synchronization (no ``.item()`` / ``.tolist()`` / ``.cpu()`` calls):
  128-aligned ``psum`` and compacted K-grouped packed INT32 UE8M0 metadata are
  derived on-GPU directly from unpadded ``cu[E + 1]``.
- Emits packed INT32 UE8M0 scales directly for both ``m_grouped`` (``1x128``) and
  ``k_grouped`` (``128x1``, compacted per group in 4x128=512-row words), bypassing
  DeepGEMM's 128-group FP32 scale-packing kernel so arbitrary ``E_local`` (including
  ``E=256/512``) executes in a single zero-sync launch.
- Single-pass fused ``dSwiGLU`` + deterministic ``dscore`` + dual FP8 quantization
  (``dfc1`` 1x128 row-wise, ``dfc1`` 128x1 col-wise, ``postact`` 128x1 col-wise),
  eliminating BF16 ``dfc1`` and ``postact`` materialization.
- Supports BF16/FP32 weights, ``FP8ExpertWeight`` / ``Glm5Fp8Weight`` wrappers,
  ``(qdata, scale)`` tuples (via byte-exact tiled FP8 transpose), and BF16 / packed
  P2P FP8 / tuple FP8 activations with strict HBM lifetime and overlap discipline.
"""

from __future__ import annotations

import contextlib
import math
from pathlib import Path
import threading
from typing import Any, Callable

import torch
import triton
import triton.language as tl

from ..arch import is_sm100
from ..cute_aot_cache import load_or_compile_cute_aot
from ..degradation import record_degradation
from ..dummy_buf import get_dummy_out_buf
from ..triton_ptx_math import tl_tanh_approx
from ..moe.sm100_swiglu_backward import (
    _bitmatrix_moe_sort,
    _gather_droute_kernel,
)
from .backward import (
    _get_weight_quant_t_runner,
    _get_weight_transpose_runner,
    fp8_quantize_weight_128x128_transposed,
    fp8_transpose_weight_128x128,
)
from .quant import (
    FP8_BLOCK_SIZE,
    _align_up,
    _ceil_ue8m0_triton,
    _load_fp8_deep_gemm,
    fp8_quantize_weight_128x128,
    is_fp8_weight_carrier as _is_fp8_weight_carrier,
)

_DG_BWD_API_CACHE: list[Any] = [None]
_CUTE_BWD_LOCK = threading.Lock()
_CUTE_BWD_CLASSES: tuple[Any, ...] | None = None
_CUTE_ROW_QUANT_RUNNERS: dict[int, Any] = {}
_CUTE_COL_QUANT_RUNNERS: dict[int, Any] = {}
_CUTE_DSWIGLU_RUNNERS: dict[tuple[bool, float, float], Any] = {}


def _get_dg_bwd_api() -> tuple[Any, ...]:
    cached = _DG_BWD_API_CACHE[0]
    if cached is not None:
        return cached
    dg = _load_fp8_deep_gemm()
    api = (
        dg.m_grouped_fp8_gemm_nt_contiguous,
        dg.k_grouped_fp8_gemm_tn_contiguous,
        dg.get_mk_alignment_for_contiguous_layout,
        dg.set_mk_alignment_for_contiguous_layout,
        dg.get_pdl,
        dg.set_pdl,
        dg.get_num_sms,
        dg.set_num_sms,
    )
    _DG_BWD_API_CACHE[0] = api
    return api


def _infer_weight_shape_and_device(w: Any) -> tuple[tuple[int, int, int], torch.device]:
    if _is_fp8_weight_carrier(w):
        q = w.qdata
        return (int(q.shape[0]), int(q.shape[1]), int(q.shape[2])), q.device
    if isinstance(w, tuple) and len(w) == 2:
        q = w[0]
        return (int(q.shape[0]), int(q.shape[1]), int(q.shape[2])), q.device
    if isinstance(w, torch.Tensor):
        return (int(w.shape[0]), int(w.shape[1]), int(w.shape[2])), w.device
    raise TypeError(f"Unsupported expert weight type {type(w)!r}")


# ---------------------------------------------------------------------------
# GPU-only zero-host-sync 128-aligned layout & K-grouped SF metadata kernels
# ---------------------------------------------------------------------------


@triton.jit
def _cu_to_padded_meta_kernel(
    cu_ptr,
    meta_ptr,
    NUM_EXPERTS: tl.constexpr,
    E_POW2: tl.constexpr,
):
    """Derive 128-aligned padded starts/ends and compacted K-grouped SF starts/ends from ``cu``.

    Packed ``meta`` layout (``int32``, length ``5 * E + 2``):
      - ``[0*E : 1*E]``: ``padded_starts[e]`` (multiples of 128)
      - ``[1*E : 2*E]``: ``padded_ends[e]``   (inclusive cumsum of ``align128(c_e)``, = ``psum``)
      - ``[2*E : 3*E]``: ``expert_ends[e]``   (``padded_starts[e] + c_e``)
      - ``[3*E : 4*E]``: ``sf_packed_starts[e]``
      - ``[4*E : 5*E]``: ``sf_packed_ends[e]`` (inclusive cumsum of ``ceil(align128(c_e) / 512)``)
      - ``[5*E + 0]``:   ``total_blocks``     (``padded_ends[E - 1] >> 7``)
      - ``[5*E + 1]``:   ``total_sf_packed``  (``sf_packed_ends[E - 1]``)
    """
    e = tl.arange(0, E_POW2).to(tl.int64)
    mask = e < NUM_EXPERTS
    c0 = tl.load(cu_ptr + e, mask=mask, other=0).to(tl.int64)
    c1 = tl.load(cu_ptr + e + 1, mask=mask, other=0).to(tl.int64)
    cnt = tl.where(mask, tl.maximum(c1 - c0, 0), 0)

    n_blk = (cnt + 127) >> 7
    p_cnt = n_blk << 7
    p_ends = tl.cumsum(p_cnt, axis=0)
    p_starts = p_ends - p_cnt
    e_ends = p_starts + cnt

    sf_cnt = (n_blk + 3) >> 2
    sf_ends = tl.cumsum(sf_cnt, axis=0)
    sf_starts = sf_ends - sf_cnt

    e64 = NUM_EXPERTS + tl.zeros((), dtype=tl.int64)
    tl.store(meta_ptr + e, p_starts.to(tl.int32), mask=mask)
    tl.store(meta_ptr + e64 + e, p_ends.to(tl.int32), mask=mask)
    tl.store(meta_ptr + (2 * e64) + e, e_ends.to(tl.int32), mask=mask)
    tl.store(meta_ptr + (3 * e64) + e, sf_starts.to(tl.int32), mask=mask)
    tl.store(meta_ptr + (4 * e64) + e, sf_ends.to(tl.int32), mask=mask)

    last_mask = e == (NUM_EXPERTS - 1)
    total_blks = tl.sum(tl.where(last_mask, p_ends >> 7, 0), axis=0)
    total_sf = tl.sum(tl.where(last_mask, sf_ends, 0), axis=0)
    tl.store(meta_ptr + (5 * e64), total_blks.to(tl.int32))
    tl.store(meta_ptr + (5 * e64) + 1, total_sf.to(tl.int32))


@triton.jit
def _build_block_meta_and_slot_to_pad_kernel(
    cu_ptr,
    meta_ptr,
    block_meta_ptr,
    slot_to_pad_ptr,
    num_blocks_cap,
    NUM_EXPERTS: tl.constexpr,
    LOG2_E: tl.constexpr,
    WRITE_SLOT_TO_PAD: tl.constexpr,
):
    """Map each 128-row padded block ``b`` -> ``(slot_start, valid_count)`` and fill ``slot_to_pad``."""
    b = tl.program_id(0).to(tl.int64)
    if b >= num_blocks_cap:
        return
    e64 = NUM_EXPERTS + tl.zeros((), dtype=tl.int64)
    total_blocks = tl.load(meta_ptr + (5 * e64)).to(tl.int64)
    if b >= total_blocks:
        tl.store(block_meta_ptr + b * 2, 0)
        tl.store(block_meta_ptr + b * 2 + 1, 0)
        return

    row_start = b << 7
    p_ends_base = meta_ptr + e64
    lo = tl.zeros((), dtype=tl.int64)
    hi = e64
    for _ in tl.static_range(LOG2_E):
        mid = (lo + hi) >> 1
        val = tl.load(p_ends_base + mid).to(tl.int64)
        go_left = val > row_start
        hi = tl.where(go_left, mid, hi)
        lo = tl.where(go_left, lo, mid + 1)
    e = lo

    p_start = tl.load(meta_ptr + e).to(tl.int64)
    c0 = tl.load(cu_ptr + e).to(tl.int64)
    c1 = tl.load(cu_ptr + e + 1).to(tl.int64)
    c_e = c1 - c0
    local_off = row_start - p_start
    slot_start = c0 + local_off
    valid_count = tl.minimum(c_e - local_off, 128)
    valid_count = tl.maximum(valid_count, 0)

    tl.store(block_meta_ptr + b * 2, slot_start.to(tl.int32))
    tl.store(block_meta_ptr + b * 2 + 1, valid_count.to(tl.int32))

    if WRITE_SLOT_TO_PAD:
        r = tl.arange(0, 128).to(tl.int64)
        mask = r < valid_count
        tl.store(slot_to_pad_ptr + slot_start + r, (row_start + r).to(tl.int32), mask=mask)


@triton.jit
def _build_sf_group_meta_kernel(
    cu_ptr,
    meta_ptr,
    sf_group_meta_ptr,
    sf_cap,
    NUM_EXPERTS: tl.constexpr,
    LOG2_E: tl.constexpr,
):
    """Map each packed K-grouped SF row ``p`` (up to 512 rows) -> ``(padded_row_base, slot_base, valid_rows)``."""
    p = tl.program_id(0).to(tl.int64)
    if p >= sf_cap:
        return
    e64 = NUM_EXPERTS + tl.zeros((), dtype=tl.int64)
    total_sf = tl.load(meta_ptr + (5 * e64) + 1).to(tl.int64)
    if p >= total_sf:
        tl.store(sf_group_meta_ptr + p * 3 + 0, 0)
        tl.store(sf_group_meta_ptr + p * 3 + 1, 0)
        tl.store(sf_group_meta_ptr + p * 3 + 2, 0)
        return

    sf_ends_base = meta_ptr + (4 * e64)
    lo = tl.zeros((), dtype=tl.int64)
    hi = e64
    for _ in tl.static_range(LOG2_E):
        mid = (lo + hi) >> 1
        val = tl.load(sf_ends_base + mid).to(tl.int64)
        go_left = val > p
        hi = tl.where(go_left, mid, hi)
        lo = tl.where(go_left, lo, mid + 1)
    e = lo

    p_start = tl.load(meta_ptr + e).to(tl.int64)
    sf_start = tl.load(meta_ptr + (3 * e64) + e).to(tl.int64)
    c0 = tl.load(cu_ptr + e).to(tl.int64)
    c1 = tl.load(cu_ptr + e + 1).to(tl.int64)
    c_e = c1 - c0
    row_off_in_e = (p - sf_start) << 9  # * 512
    padded_row_base = p_start + row_off_in_e
    slot_base = c0 + row_off_in_e
    valid_rows = tl.minimum(c_e - row_off_in_e, 512)
    valid_rows = tl.maximum(valid_rows, 0)

    tl.store(sf_group_meta_ptr + p * 3 + 0, padded_row_base.to(tl.int32))
    tl.store(sf_group_meta_ptr + p * 3 + 1, slot_base.to(tl.int32))
    tl.store(sf_group_meta_ptr + p * 3 + 2, valid_rows.to(tl.int32))


# ---------------------------------------------------------------------------
# Weight quantize / transpose / scale-pack helpers (128x128 UE8M0)
# ---------------------------------------------------------------------------


@triton.jit
def _pack_weight_scale_ue8m0_fp32_kernel(
    S_in_ptr,
    S_out_ptr,
    N_OUT: tl.constexpr,
    K_OUT: tl.constexpr,
    IN_STRIDE_B,
    IN_STRIDE_0,
    IN_STRIDE_1,
):
    """Pack FP32 128x128 block scales ``[E, N//128, K//128]`` -> DeepGEMM MN-major INT32 UE8M0."""
    tile_n = tl.program_id(0).to(tl.int64)
    kp = tl.program_id(1).to(tl.int64)
    e = tl.program_id(2).to(tl.int64)

    k_tiles: tl.constexpr = K_OUT // 128
    k_packed: tl.constexpr = (k_tiles + 3) // 4
    n_out64 = N_OUT + tl.zeros((), dtype=tl.int64)
    sb = n_out64 * k_packed

    packed = tl.zeros((), dtype=tl.int32)
    for sub in tl.static_range(4):
        tk = kp * 4 + sub
        if tk < k_tiles:
            sf = tl.load(S_in_ptr + e * IN_STRIDE_B + tile_n * IN_STRIDE_0 + tk * IN_STRIDE_1).to(tl.float32)
            sf_u = _ceil_ue8m0_triton(tl.maximum(sf, tl.full((), 1e-38, dtype=tl.float32)))
            exp = (sf_u.to(tl.int32, bitcast=True) >> 23) & 0xFF
            packed = packed | ((exp & 0xFF) << (sub * 8))

    rows = tile_n * 128 + tl.arange(0, 128).to(tl.int64)
    tl.store(S_out_ptr + e * sb + kp * n_out64 + rows, packed)


def _pack_weight_scale_ue8m0_fp32(
    s_in: torch.Tensor,
    e: int,
    n_out: int,
    k_out: int,
) -> torch.Tensor:
    k_packed = (k_out + 511) >> 9
    s_out = torch.empty_strided(
        (e, n_out, k_packed),
        (n_out * k_packed, 1, n_out),
        dtype=torch.int32,
        device=s_in.device,
    )
    _pack_weight_scale_ue8m0_fp32_kernel[(n_out // 128, k_packed, e)](
        s_in,
        s_out,
        N_OUT=n_out,
        K_OUT=k_out,
        IN_STRIDE_B=s_in.stride(0),
        IN_STRIDE_0=s_in.stride(1),
        IN_STRIDE_1=s_in.stride(2),
        num_warps=2,
    )
    return s_out


def _prepare_weight_normal(w: Any, *, use_ue8m0: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(w_q [E, N, K] fp8, w_s [E, N, ceil(K/512)] int32 MN-major)`` for normal orientation."""
    if _is_fp8_weight_carrier(w):
        q = w.qdata if w.qdata.is_contiguous() else w.qdata.contiguous()
        e, n, k = map(int, q.shape)
        s_packed = getattr(w, "scale_packed", None)
        if s_packed is None:
            s_packed = getattr(w, "scale_req", None)
        if s_packed is not None and s_packed.dtype is torch.int32:
            return q, s_packed
        scale = getattr(w, "scale", None)
        if scale is None:
            scale = getattr(w, "scale_fp32", None)
        assert scale is not None
        if scale.dtype is torch.int32:
            return q, scale
        return q, _pack_weight_scale_ue8m0_fp32(scale, e, n, k)

    if isinstance(w, tuple) and len(w) == 2:
        q_in, scale = w
        q = q_in if q_in.is_contiguous() else q_in.contiguous()
        e, n, k = map(int, q.shape)
        if scale.dtype is torch.int32:
            return q, scale
        return q, _pack_weight_scale_ue8m0_fp32(scale, e, n, k)

    if isinstance(w, torch.Tensor):
        return fp8_quantize_weight_128x128(
            w, use_ue8m0=use_ue8m0, round_bf16=True, transform_for_deepgemm=True
        )
    raise TypeError(f"Unsupported expert weight type {type(w)!r}")


def _prepare_weight_transposed(w: Any, *, use_ue8m0: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(wt_q [E, K, N] fp8, wt_s [E, K, ceil(N/512)] int32 MN-major)`` for transposed orientation."""
    if _is_fp8_weight_carrier(w) or (isinstance(w, tuple) and len(w) == 2):
        if _is_fp8_weight_carrier(w):
            q_in = w.qdata
            # Prefer pre-packed INT32 UE8M0 scales first so Glm5Fp8Weight never triggers lazy FP32 unpack.
            scale = getattr(w, "scale_packed", None)
            if scale is None:
                scale = getattr(w, "scale_req", None)
            if scale is None:
                scale = getattr(w, "scale", None)
            if scale is None:
                scale = getattr(w, "scale_fp32", None)
        else:
            q_in, scale = w
        assert scale is not None
        return fp8_transpose_weight_128x128(q_in, scale, transform_for_deepgemm=True)

    if isinstance(w, torch.Tensor):
        return fp8_quantize_weight_128x128_transposed(
            w, use_ue8m0=use_ue8m0, round_bf16=True, transform_for_deepgemm=True
        )
    raise TypeError(f"Unsupported expert weight type {type(w)!r}")


# ---------------------------------------------------------------------------
# Row-wise gather + 1x128 packed UE8M0 quantization (for fc1 & d_act)
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["T_pad_cap", "max_src_rows"])
def _gather_row_quant_packed_ue8m0_kernel(
    Src_ptr,
    Src_s_ptr,
    Rows_ptr,
    BlockMeta_ptr,
    Out_q_ptr,
    Out_s_ptr,
    T_pad_cap,
    SRC_ROW_STRIDE,
    SRC_S_STRIDE_M,
    SRC_S_STRIDE_K,
    H: tl.constexpr,
    BM: tl.constexpr,
    SRC_MODE: tl.constexpr,  # 0=BF16 [M,H], 1=packed_fp8 uint8 [M, row_bytes_fp8], 2=tuple_fp8 (q, s)
    max_src_rows=-1,
):
    """Gather unique tokens into 128-aligned padded rows with 1x128 packed INT32 UE8M0 scales."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_k4 = tl.program_id(1).to(tl.int64)

    strips_per_blk: tl.constexpr = 128 // BM
    blk = pid_m // strips_per_blk
    sub_m = (pid_m % strips_per_blk) * BM

    slot_start = tl.load(BlockMeta_ptr + blk * 2 + 0).to(tl.int64)
    valid_count = tl.load(BlockMeta_ptr + blk * 2 + 1).to(tl.int64)
    if valid_count == 0:
        return

    h64 = H + tl.zeros((), dtype=tl.int64)
    t_pad64 = T_pad_cap + tl.zeros((), dtype=tl.int64)
    eff_src = tl.where(
        max_src_rows >= 0,
        max_src_rows + tl.zeros((), dtype=tl.int64),
        (1 << 62) + tl.zeros((), dtype=tl.int64),
    )
    r_local = sub_m + tl.arange(0, BM).to(tl.int64)
    pad_rows = blk * 128 + r_local
    row_valid = r_local < valid_count

    if sub_m >= valid_count:
        # Write finite unit scale on active-block tail rows to avoid uninitialized 0xFF UE8M0.
        tl.store(Out_s_ptr + pid_k4 * t_pad64 + pad_rows, 0x7F7F7F7F)
        return

    raw_src = tl.load(Rows_ptr + slot_start + r_local, mask=row_valid, other=-1).to(tl.int64)
    src_in_bounds = (raw_src >= 0) & (raw_src < eff_src)
    tl.device_assert(
        src_in_bounds | (raw_src == -1),
        "fp8_moe_bwd_gather_row_quant: src row index out of bounds",
        mask=row_valid,
    )
    valid_src = row_valid & src_in_bounds
    src_idx = tl.where(valid_src, raw_src, 0)
    src_row_s64 = SRC_ROW_STRIDE + tl.zeros((), dtype=tl.int64)

    if SRC_MODE == 0:
        packed = tl.zeros([BM], dtype=tl.int32)
        for sub in tl.static_range(4):
            k_blk = pid_k4 * 4 + sub
            if k_blk * 128 < H:
                cols = k_blk * 128 + tl.arange(0, 128).to(tl.int64)
                x = tl.load(
                    Src_ptr + src_idx[:, None] * src_row_s64 + cols[None, :],
                    mask=valid_src[:, None],
                    other=0.0,
                ).to(tl.float32)
                amax = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-12)
                scale = _ceil_ue8m0_triton(amax / 448.0)
                q = tl.clamp(x / scale[:, None], -448.0, 448.0).to(tl.float8e4nv)
                tl.store(Out_q_ptr + pad_rows[:, None] * h64 + cols[None, :], q)
                exp_byte = (scale.to(tl.int32, bitcast=True) >> 23) & 0xFF
                packed = packed | (exp_byte << (sub * 8))
        tl.store(Out_s_ptr + pid_k4 * t_pad64 + pad_rows, tl.where(row_valid, packed, 0x7F7F7F7F))
    else:
        # Fast pre-quantized gather (zero quantization math): copy 512 FP8 bytes + 1 INT32 scale word.
        for sub in tl.static_range(4):
            k_blk = pid_k4 * 4 + sub
            if k_blk * 128 < H:
                cols = k_blk * 128 + tl.arange(0, 128).to(tl.int64)
                q_u8 = tl.load(
                    Src_ptr + src_idx[:, None] * src_row_s64 + cols[None, :],
                    mask=valid_src[:, None],
                    other=0,
                )
                tl.store(Out_q_ptr + pad_rows[:, None] * h64 + cols[None, :], q_u8)
        if SRC_MODE == 1:
            # Scale words live at byte offset H + pid_k4 * 4 inside each packed uint8 row.
            s_byte_off = h64 + pid_k4 * 4
            b0 = tl.load(Src_ptr + src_idx * src_row_s64 + s_byte_off + 0, mask=valid_src, other=0x7F).to(tl.int32)
            b1 = tl.load(Src_ptr + src_idx * src_row_s64 + s_byte_off + 1, mask=valid_src, other=0x7F).to(tl.int32)
            b2 = tl.load(Src_ptr + src_idx * src_row_s64 + s_byte_off + 2, mask=valid_src, other=0x7F).to(tl.int32)
            b3 = tl.load(Src_ptr + src_idx * src_row_s64 + s_byte_off + 3, mask=valid_src, other=0x7F).to(tl.int32)
            packed = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
        else:
            sm64 = SRC_S_STRIDE_M + tl.zeros((), dtype=tl.int64)
            sk64 = SRC_S_STRIDE_K + tl.zeros((), dtype=tl.int64)
            packed = tl.load(
                Src_s_ptr + src_idx * sm64 + pid_k4 * sk64,
                mask=valid_src,
                other=0x7F7F7F7F,
            )
        tl.store(Out_s_ptr + pid_k4 * t_pad64 + pad_rows, tl.where(row_valid, packed, 0x7F7F7F7F))


def _gather_row_quant(
    src_info: tuple[int, torch.Tensor, torch.Tensor | None, int],
    rows: torch.Tensor,
    block_meta: torch.Tensor,
    t_pad_cap: int,
    hidden: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    src_mode, src_t, src_s, src_row_stride = src_info
    dev = src_t.device
    s_cols = (hidden + 511) >> 9
    out_q = torch.empty((t_pad_cap, hidden), dtype=torch.float8_e4m3fn, device=dev)
    out_s = torch.empty_strided((t_pad_cap, s_cols), (1, t_pad_cap), dtype=torch.int32, device=dev)
    if t_pad_cap == 0:
        return out_q, out_s

    num_blocks_cap = t_pad_cap >> 7
    if (
        src_mode in (0, 1)
        and (hidden & 127) == 0
        and (src_t.data_ptr() & 15) == 0
        and ((src_row_stride * src_t.element_size()) & 15) == 0
        and is_sm100(dev)
    ):
        runner = _get_cute_row_quant_runner(src_mode)
        runner(
            src_t.view(-1),
            rows.view(-1),
            block_meta.view(-1),
            out_q.view(-1),
            out_s.t().reshape(-1),
            num_blocks_cap,
            t_pad_cap,
            hidden,
            src_row_stride * src_t.element_size(),
        )
        return out_q, out_s

    bm = 8
    grid = (num_blocks_cap * (128 // bm), s_cols)
    q_dst_arg = out_q if src_mode == 0 else out_q.view(torch.uint8)
    src_arg = src_t if src_mode == 0 else (src_t if src_mode == 1 else src_t.view(torch.uint8))
    s_arg = src_s if src_s is not None else out_s
    s_sm = src_s.stride(0) if src_s is not None else 0
    s_sk = src_s.stride(1) if src_s is not None else 0
    _gather_row_quant_packed_ue8m0_kernel[grid](
        src_arg,
        s_arg,
        rows,
        block_meta,
        q_dst_arg,
        out_s,
        t_pad_cap,
        src_row_stride,
        s_sm,
        s_sk,
        H=hidden,
        BM=bm,
        SRC_MODE=src_mode,
        max_src_rows=int(src_t.shape[0]),
        num_warps=4,
    )
    return out_q, out_s


# ---------------------------------------------------------------------------
# Column-wise gather + 128x1 K-grouped packed INT32 UE8M0 quantization
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["max_src_rows"])
def _gather_col_quant_kgrouped_kernel(
    Src_ptr,
    Src_s_ptr,
    Rows_ptr,
    SfGroupMeta_ptr,
    Out_q_ptr,
    Out_s_ptr,
    SRC_ROW_STRIDE,
    SRC_S_STRIDE_M,
    SRC_S_STRIDE_K,
    H: tl.constexpr,
    BN: tl.constexpr,
    SRC_MODE: tl.constexpr,  # 0=BF16, 1=packed_fp8 uint8, 2=tuple_fp8 (q_fp8, s_i32)
    max_src_rows=-1,
):
    """Gather unique tokens into 128x1 column-quantized FP8 + compacted K-grouped packed INT32 UE8M0 scales."""
    p = tl.program_id(0).to(tl.int64)
    cb = tl.program_id(1).to(tl.int64)

    padded_row_base = tl.load(SfGroupMeta_ptr + p * 3 + 0).to(tl.int64)
    slot_base = tl.load(SfGroupMeta_ptr + p * 3 + 1).to(tl.int64)
    valid_rows = tl.load(SfGroupMeta_ptr + p * 3 + 2).to(tl.int64)
    if valid_rows == 0:
        return

    h64 = H + tl.zeros((), dtype=tl.int64)
    eff_src = tl.where(
        max_src_rows >= 0,
        max_src_rows + tl.zeros((), dtype=tl.int64),
        (1 << 62) + tl.zeros((), dtype=tl.int64),
    )
    cols = cb * BN + tl.arange(0, BN).to(tl.int64)
    r_offs = tl.arange(0, 128).to(tl.int64)
    src_row_s64 = SRC_ROW_STRIDE + tl.zeros((), dtype=tl.int64)

    # All BN columns (BN <= 128, power of 2) reside inside a single 128-wide row-quant block.
    k_blk = (cb * BN) >> 7
    k_pack = k_blk >> 2
    k_sub = k_blk & 3

    packed_sf = tl.zeros([BN], dtype=tl.int32)
    for sub in range(4):
        sub_off = sub * 128
        if sub_off < valid_rows:
            sub_valid = tl.minimum(valid_rows - sub_off, 128)
            r_mask = r_offs < sub_valid
            raw_src = tl.load(Rows_ptr + slot_base + sub_off + r_offs, mask=r_mask, other=-1).to(tl.int64)
            src_in_bounds = (raw_src >= 0) & (raw_src < eff_src)
            tl.device_assert(
                src_in_bounds | (raw_src == -1),
                "fp8_moe_bwd_gather_col_quant: src row index out of bounds",
                mask=r_mask,
            )
            valid_src = r_mask & src_in_bounds
            src_idx = tl.where(valid_src, raw_src, 0)

            if SRC_MODE == 0:
                x = tl.load(
                    Src_ptr + src_idx[:, None] * src_row_s64 + cols[None, :],
                    mask=valid_src[:, None],
                    other=0.0,
                ).to(tl.float32)
            elif SRC_MODE == 1:
                q_u8 = tl.load(
                    Src_ptr + src_idx[:, None] * src_row_s64 + cols[None, :],
                    mask=valid_src[:, None],
                    other=0,
                )
                q_f32 = q_u8.to(tl.float8e4nv, bitcast=True).to(tl.float32)
                exp_b = tl.load(
                    Src_ptr + src_idx * src_row_s64 + h64 + k_pack * 4 + k_sub,
                    mask=valid_src,
                    other=0x7F,
                ).to(tl.int32)
                s_f32 = (exp_b << 23).to(tl.float32, bitcast=True)
                x = tl.where(valid_src[:, None], q_f32 * s_f32[:, None], 0.0)
            else:
                q_f32 = tl.load(
                    Src_ptr + src_idx[:, None] * src_row_s64 + cols[None, :],
                    mask=valid_src[:, None],
                    other=0.0,
                ).to(tl.float32)
                sm64 = SRC_S_STRIDE_M + tl.zeros((), dtype=tl.int64)
                sk64 = SRC_S_STRIDE_K + tl.zeros((), dtype=tl.int64)
                word = tl.load(
                    Src_s_ptr + src_idx * sm64 + k_pack * sk64,
                    mask=valid_src,
                    other=0x7F7F7F7F,
                )
                exp_b = ((word >> (k_sub.to(tl.int32) * 8)) & 0xFF).to(tl.int32)
                s_f32 = (exp_b << 23).to(tl.float32, bitcast=True)
                x = tl.where(valid_src[:, None], q_f32 * s_f32[:, None], 0.0)

            amax = tl.maximum(tl.max(tl.abs(x), axis=0), 1e-12)
            scale = _ceil_ue8m0_triton(amax / 448.0)
            q_out = tl.clamp(x / scale[None, :], -448.0, 448.0).to(tl.float8e4nv)

            dst_rows = padded_row_base + sub_off + r_offs
            tl.store(Out_q_ptr + dst_rows[:, None] * h64 + cols[None, :], q_out)

            exp_byte = (scale.to(tl.int32, bitcast=True) >> 23) & 0xFF
            packed_sf = packed_sf | (exp_byte << (sub * 8))

    tl.store(Out_s_ptr + p * h64 + cols, packed_sf)


def _gather_col_quant(
    src_info: tuple[int, torch.Tensor, torch.Tensor | None, int],
    rows: torch.Tensor,
    sf_group_meta: torch.Tensor,
    t_pad_cap: int,
    sf_cap: int,
    hidden: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    src_mode, src_t, src_s, src_row_stride = src_info
    dev = src_t.device
    out_q = torch.empty((t_pad_cap, hidden), dtype=torch.float8_e4m3fn, device=dev)
    out_s = torch.empty((sf_cap, hidden), dtype=torch.int32, device=dev)
    if t_pad_cap == 0 or sf_cap == 0:
        return out_q, out_s

    if (
        src_mode in (0, 1)
        and (hidden & 127) == 0
        and (src_t.data_ptr() & 15) == 0
        and ((src_row_stride * src_t.element_size()) & 15) == 0
        and is_sm100(dev)
    ):
        runner = _get_cute_col_quant_runner(src_mode)
        runner(
            src_t.view(-1),
            rows.view(-1),
            sf_group_meta.view(-1),
            out_q.view(-1),
            out_s.view(-1),
            sf_cap,
            hidden,
            src_row_stride * src_t.element_size(),
        )
        return out_q, out_s

    bn = 64 if (hidden & 63) == 0 else 32
    s_arg = src_s if src_s is not None else out_s
    s_sm = src_s.stride(0) if src_s is not None else 0
    s_sk = src_s.stride(1) if src_s is not None else 0
    _gather_col_quant_kgrouped_kernel[(sf_cap, hidden // bn)](
        src_t,
        s_arg,
        rows,
        sf_group_meta,
        out_q,
        out_s,
        src_row_stride,
        s_sm,
        s_sk,
        H=hidden,
        BN=bn,
        SRC_MODE=src_mode,
        max_src_rows=int(src_t.shape[0]),
        num_warps=8 if bn == 64 else 4,
    )
    return out_q, out_s


# ---------------------------------------------------------------------------
# Single-pass fused dSwiGLU + dual FP8 quant + deterministic dscore
# ---------------------------------------------------------------------------


@triton.jit
def _situ_act_grad(
    gate,
    up,
    GATE_SOFTCAP: tl.constexpr,
    UP_SOFTCAP: tl.constexpr,
):
    """Compute ``(sig, fg, u_cap, sech2_g, sech2_u)`` for SwiGLU/SiTU backward."""
    sig = tl.sigmoid(gate)
    if GATE_SOFTCAP > 0.0:
        tg = tl_tanh_approx(gate * (1.0 / GATE_SOFTCAP))
        g_cap = GATE_SOFTCAP * tg
        sech2_g = 1.0 - tg * tg
    else:
        g_cap = gate
        sech2_g = 1.0
    if UP_SOFTCAP > 0.0:
        tu = tl_tanh_approx(up * (1.0 / UP_SOFTCAP))
        u_cap = UP_SOFTCAP * tu
        sech2_u = 1.0 - tu * tu
    else:
        u_cap = up
        sech2_u = 1.0
    fg = g_cap * sig
    return sig, fg, u_cap, sech2_g, sech2_u


@triton.jit(do_not_specialize=["T_pad_cap", "N_slot_buf"])
def _dswiglu_dual_quant_kgrouped_kernel(
    Fc1_ptr,
    DAct_ptr,
    Scores_ptr,
    SfGroupMeta_ptr,
    Dfc1RowQ_ptr,
    Dfc1RowS_u8_ptr,
    Dfc1ColQ_ptr,
    Dfc1ColS_ptr,
    PostactColQ_ptr,
    PostactColS_ptr,
    DScorePart_ptr,
    T_pad_cap,
    N_slot_buf,
    I: tl.constexpr,
    FC1_IS_COMPACT: tl.constexpr,
    NEED_DFC1_ROW: tl.constexpr,
    NEED_DFC1_COL: tl.constexpr,
    NEED_POSTACT_COL: tl.constexpr,
    NEED_DSCORE: tl.constexpr,
    BM_STRIP: tl.constexpr,
    GATE_SOFTCAP: tl.constexpr = 0.0,
    UP_SOFTCAP: tl.constexpr = 0.0,
    SWIGLU_LIMIT: tl.constexpr = 0.0,
):
    """Fused dSwiGLU/dSiTU reading ``(fc1, d_act, sorted_scores)`` once from HBM into dual FP8 + ``dscore``."""
    p = tl.program_id(0).to(tl.int64)
    c_blk = tl.program_id(1).to(tl.int64)

    padded_row_base = tl.load(SfGroupMeta_ptr + p * 3 + 0).to(tl.int64)
    slot_base = tl.load(SfGroupMeta_ptr + p * 3 + 1).to(tl.int64)
    valid_rows = tl.load(SfGroupMeta_ptr + p * 3 + 2).to(tl.int64)
    if valid_rows == 0:
        return

    i64 = I + tl.zeros((), dtype=tl.int64)
    two_i64 = 2 * i64
    t_pad64 = T_pad_cap + tl.zeros((), dtype=tl.int64)
    n_slot64 = N_slot_buf + tl.zeros((), dtype=tl.int64)

    c_offs = c_blk * 128 + tl.arange(0, 128).to(tl.int64)
    # Row-scale byte addressing into MN-major INT32 [T_pad_cap, ceil(2I/512)] viewed as uint8:
    # element (row, k_pack, sub_byte) sits at byte ((k_pack * T_pad_cap + row) * 4 + sub_byte).
    g_kp = c_blk >> 2
    g_sb = c_blk & 3
    u_blk = c_blk + (I // 128)
    u_kp = u_blk >> 2
    u_sb = u_blk & 3

    packed_sf_dg = tl.zeros([128], dtype=tl.int32)
    packed_sf_du = tl.zeros([128], dtype=tl.int32)
    packed_sf_pa = tl.zeros([128], dtype=tl.int32)

    n_strips: tl.constexpr = 128 // BM_STRIP
    r_strip = tl.arange(0, BM_STRIP).to(tl.int64)

    for sub in tl.static_range(4):
        sub_off = sub * 128
        if sub_off < valid_rows:
            sub_valid = tl.minimum(valid_rows - sub_off, 128)
            col_max_dg = tl.full([128], 1e-12, dtype=tl.float32)
            col_max_du = tl.full([128], 1e-12, dtype=tl.float32)
            col_max_pa = tl.full([128], 1e-12, dtype=tl.float32)

            # Strip Pass 1: HBM load (populates L1/L2) -> dscore + dfc1_row + col amaxes.
            for st in tl.static_range(n_strips):
                r_in_sub = st * BM_STRIP + r_strip
                r_mask = r_in_sub < sub_valid
                pad_r = padded_row_base + sub_off + r_in_sub
                slot_r = slot_base + sub_off + r_in_sub
                fc1_r = slot_r if FC1_IS_COMPACT else pad_r

                if FC1_IS_COMPACT:
                    gate = tl.load(
                        Fc1_ptr + fc1_r[:, None] * two_i64 + (2 * c_offs[None, :]),
                        mask=r_mask[:, None],
                        other=0.0,
                    ).to(tl.float32)
                    up = tl.load(
                        Fc1_ptr + fc1_r[:, None] * two_i64 + (2 * c_offs[None, :] + 1),
                        mask=r_mask[:, None],
                        other=0.0,
                    ).to(tl.float32)
                else:
                    gate = tl.load(
                        Fc1_ptr + fc1_r[:, None] * two_i64 + c_offs[None, :],
                        mask=r_mask[:, None],
                        other=0.0,
                    ).to(tl.float32)
                    up = tl.load(
                        Fc1_ptr + fc1_r[:, None] * two_i64 + (i64 + c_offs[None, :]),
                        mask=r_mask[:, None],
                        other=0.0,
                    ).to(tl.float32)
                da = tl.load(DAct_ptr + pad_r[:, None] * i64 + c_offs[None, :], mask=r_mask[:, None], other=0.0).to(tl.float32)
                sc = tl.load(Scores_ptr + slot_r, mask=r_mask, other=0.0).to(tl.float32)

                if SWIGLU_LIMIT > 0.0:
                    g_in = gate <= SWIGLU_LIMIT
                    u_in = (up >= -SWIGLU_LIMIT) & (up <= SWIGLU_LIMIT)
                    g_eff = tl.minimum(gate, SWIGLU_LIMIT)
                    u_cap = tl.clamp(up, -SWIGLU_LIMIT, SWIGLU_LIMIT)
                    sig = tl.sigmoid(g_eff)
                    fg = g_eff * sig
                    sech2_g = 1.0
                    sech2_u = 1.0
                else:
                    sig, fg, u_cap, sech2_g, sech2_u = _situ_act_grad(
                        gate, up, GATE_SOFTCAP, UP_SOFTCAP
                    )
                out = fg * u_cap

                if NEED_DSCORE:
                    ds_part = tl.sum(out * da, axis=1)
                    tl.store(DScorePart_ptr + c_blk * n_slot64 + slot_r, ds_part, mask=r_mask)

                if NEED_DFC1_ROW or NEED_DFC1_COL:
                    dout_s = da * sc[:, None]
                    if SWIGLU_LIMIT > 0.0:
                        dgate = tl.where(
                            g_in,
                            (dout_s * u_cap) * (sig * (1.0 + g_eff * (1.0 - sig))),
                            0.0,
                        )
                        dup = tl.where(u_in, dout_s * fg, 0.0)
                    elif GATE_SOFTCAP > 0.0:
                        dgate = (dout_s * u_cap) * (sech2_g * sig + fg * (1.0 - sig))
                        dup = (dout_s * fg) * sech2_u if UP_SOFTCAP > 0.0 else (dout_s * fg)
                    else:
                        dgate = (dout_s * u_cap) * (sig * (1.0 + gate * (1.0 - sig)))
                        dup = (dout_s * fg) * sech2_u if UP_SOFTCAP > 0.0 else (dout_s * fg)
                    dgate = tl.where(r_mask[:, None], dgate, 0.0)
                    dup = tl.where(r_mask[:, None], dup, 0.0)

                    if NEED_DFC1_ROW:
                        rm_g = tl.maximum(tl.max(tl.abs(dgate), axis=1), 1e-12)
                        rs_g = _ceil_ue8m0_triton(rm_g / 448.0)
                        qg = tl.clamp(dgate / rs_g[:, None], -448.0, 448.0).to(tl.float8e4nv)
                        tl.store(Dfc1RowQ_ptr + pad_r[:, None] * two_i64 + c_offs[None, :], qg)
                        eg_u8 = ((rs_g.to(tl.int32, bitcast=True) >> 23) & 0xFF).to(tl.uint8)
                        tl.store(Dfc1RowS_u8_ptr + (g_kp * t_pad64 + pad_r) * 4 + g_sb, eg_u8)

                        rm_u = tl.maximum(tl.max(tl.abs(dup), axis=1), 1e-12)
                        rs_u = _ceil_ue8m0_triton(rm_u / 448.0)
                        qu = tl.clamp(dup / rs_u[:, None], -448.0, 448.0).to(tl.float8e4nv)
                        tl.store(Dfc1RowQ_ptr + pad_r[:, None] * two_i64 + (i64 + c_offs[None, :]), qu)
                        eu_u8 = ((rs_u.to(tl.int32, bitcast=True) >> 23) & 0xFF).to(tl.uint8)
                        tl.store(Dfc1RowS_u8_ptr + (u_kp * t_pad64 + pad_r) * 4 + u_sb, eu_u8)

                    if NEED_DFC1_COL:
                        col_max_dg = tl.maximum(col_max_dg, tl.max(tl.abs(dgate), axis=0))
                        col_max_du = tl.maximum(col_max_du, tl.max(tl.abs(dup), axis=0))

                if NEED_POSTACT_COL:
                    pa = tl.where(r_mask[:, None], out * sc[:, None], 0.0)
                    col_max_pa = tl.maximum(col_max_pa, tl.max(tl.abs(pa), axis=0))

            # Strip Pass 2 (L1/L2-warm 96 KiB tile): emit 128x1 col-quantized FP8 + pack UE8M0 scales.
            if NEED_DFC1_COL or NEED_POSTACT_COL:
                sc_dg = _ceil_ue8m0_triton(col_max_dg / 448.0)
                sc_du = _ceil_ue8m0_triton(col_max_du / 448.0)
                sc_pa = _ceil_ue8m0_triton(col_max_pa / 448.0)

                for st in tl.static_range(n_strips):
                    r_in_sub = st * BM_STRIP + r_strip
                    r_mask = r_in_sub < sub_valid
                    pad_r = padded_row_base + sub_off + r_in_sub
                    slot_r = slot_base + sub_off + r_in_sub
                    fc1_r = slot_r if FC1_IS_COMPACT else pad_r

                    if FC1_IS_COMPACT:
                        gate = tl.load(
                            Fc1_ptr + fc1_r[:, None] * two_i64 + (2 * c_offs[None, :]),
                            mask=r_mask[:, None],
                            other=0.0,
                        ).to(tl.float32)
                        up = tl.load(
                            Fc1_ptr + fc1_r[:, None] * two_i64 + (2 * c_offs[None, :] + 1),
                            mask=r_mask[:, None],
                            other=0.0,
                        ).to(tl.float32)
                    else:
                        gate = tl.load(
                            Fc1_ptr + fc1_r[:, None] * two_i64 + c_offs[None, :],
                            mask=r_mask[:, None],
                            other=0.0,
                        ).to(tl.float32)
                        up = tl.load(
                            Fc1_ptr + fc1_r[:, None] * two_i64 + (i64 + c_offs[None, :]),
                            mask=r_mask[:, None],
                            other=0.0,
                        ).to(tl.float32)
                    sc = tl.load(Scores_ptr + slot_r, mask=r_mask, other=0.0).to(tl.float32)

                    if SWIGLU_LIMIT > 0.0:
                        g_in = gate <= SWIGLU_LIMIT
                        u_in = (up >= -SWIGLU_LIMIT) & (up <= SWIGLU_LIMIT)
                        g_eff = tl.minimum(gate, SWIGLU_LIMIT)
                        u_cap = tl.clamp(up, -SWIGLU_LIMIT, SWIGLU_LIMIT)
                        sig = tl.sigmoid(g_eff)
                        fg = g_eff * sig
                        sech2_g = 1.0
                        sech2_u = 1.0
                    else:
                        sig, fg, u_cap, sech2_g, sech2_u = _situ_act_grad(
                            gate, up, GATE_SOFTCAP, UP_SOFTCAP
                        )

                    if NEED_DFC1_COL:
                        da = tl.load(DAct_ptr + pad_r[:, None] * i64 + c_offs[None, :], mask=r_mask[:, None], other=0.0).to(tl.float32)
                        dout_s = da * sc[:, None]
                        if SWIGLU_LIMIT > 0.0:
                            dgate_raw = tl.where(
                                g_in,
                                (dout_s * u_cap) * (sig * (1.0 + g_eff * (1.0 - sig))),
                                0.0,
                            )
                            dup_raw = tl.where(u_in, dout_s * fg, 0.0)
                        elif GATE_SOFTCAP > 0.0:
                            dgate_raw = (dout_s * u_cap) * (sech2_g * sig + fg * (1.0 - sig))
                            dup_raw = (dout_s * fg) * sech2_u if UP_SOFTCAP > 0.0 else (dout_s * fg)
                        else:
                            dgate_raw = (dout_s * u_cap) * (sig * (1.0 + gate * (1.0 - sig)))
                            dup_raw = (dout_s * fg) * sech2_u if UP_SOFTCAP > 0.0 else (dout_s * fg)
                        dgate = tl.where(r_mask[:, None], dgate_raw, 0.0)
                        dup = tl.where(r_mask[:, None], dup_raw, 0.0)
                        qg_c = tl.clamp(dgate / sc_dg[None, :], -448.0, 448.0).to(tl.float8e4nv)
                        qu_c = tl.clamp(dup / sc_du[None, :], -448.0, 448.0).to(tl.float8e4nv)
                        tl.store(Dfc1ColQ_ptr + pad_r[:, None] * two_i64 + c_offs[None, :], qg_c)
                        tl.store(Dfc1ColQ_ptr + pad_r[:, None] * two_i64 + (i64 + c_offs[None, :]), qu_c)

                    if NEED_POSTACT_COL:
                        pa = tl.where(r_mask[:, None], (fg * u_cap) * sc[:, None], 0.0)
                        qp_c = tl.clamp(pa / sc_pa[None, :], -448.0, 448.0).to(tl.float8e4nv)
                        tl.store(PostactColQ_ptr + pad_r[:, None] * i64 + c_offs[None, :], qp_c)

                if NEED_DFC1_COL:
                    eg_c = (sc_dg.to(tl.int32, bitcast=True) >> 23) & 0xFF
                    eu_c = (sc_du.to(tl.int32, bitcast=True) >> 23) & 0xFF
                    packed_sf_dg = packed_sf_dg | (eg_c << (sub * 8))
                    packed_sf_du = packed_sf_du | (eu_c << (sub * 8))
                if NEED_POSTACT_COL:
                    ep_c = (sc_pa.to(tl.int32, bitcast=True) >> 23) & 0xFF
                    packed_sf_pa = packed_sf_pa | (ep_c << (sub * 8))

    if NEED_DFC1_COL:
        tl.store(Dfc1ColS_ptr + p * two_i64 + c_offs, packed_sf_dg)
        tl.store(Dfc1ColS_ptr + p * two_i64 + (i64 + c_offs), packed_sf_du)
    if NEED_POSTACT_COL:
        tl.store(PostactColS_ptr + p * i64 + c_offs, packed_sf_pa)


@triton.jit(do_not_specialize=["N_slot_buf"])
def _reduce_dscore_partials_kernel(
    Part_ptr,
    Cu_ptr,
    Out_ptr,
    N_slot_buf,
    NUM_EXPERTS: tl.constexpr,
    N_CHUNKS: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    """Deterministically sum ``[N_CHUNKS, N_slot_buf]`` partial ``dscore`` values into ``[N_slot_buf]``."""
    pid = tl.program_id(0).to(tl.int64)
    n_slot64 = N_slot_buf + tl.zeros((), dtype=tl.int64)
    actual_slots = tl.load(Cu_ptr + NUM_EXPERTS).to(tl.int64)
    slots = pid * BLOCK_S + tl.arange(0, BLOCK_S).to(tl.int64)
    in_buf = slots < n_slot64
    valid = slots < actual_slots

    acc = tl.zeros([BLOCK_S], dtype=tl.float32)
    for k in tl.static_range(N_CHUNKS):
        v = tl.load(Part_ptr + k * n_slot64 + slots, mask=valid, other=0.0)
        acc += v
    tl.store(Out_ptr + slots, tl.where(valid, acc, 0.0), mask=in_buf)


# ---------------------------------------------------------------------------
# Padded dx combine / dedup-reduce kernels
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["max_slot_rows", "max_pad_rows"])
def _ep_reduce_dedup_dx_padded_kernel(
    sorted_dx_ptr,
    inverse_ptr,
    slot_to_pad_ptr,
    tok_bounds_ptr,
    recv_totals_ptr,
    dx_uniq_ptr,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    UNMASKED_H: tl.constexpr,
    max_slot_rows=-1,
    max_pad_rows=-1,
):
    """Reduce padded ``sorted_dx [T_pad, H]`` -> unique token ``dx_uniq [n_recv_tok_buf, H]``."""
    u = tl.program_id(0).to(tl.int64)
    n_recv_tok = tl.load(recv_totals_ptr + 0).to(tl.int64)
    if u >= n_recv_tok:
        return
    s_start = tl.load(tok_bounds_ptr + u * 2 + 0).to(tl.int64)
    s_end = tl.load(tok_bounds_ptr + u * 2 + 1).to(tl.int64)
    h64 = H + tl.zeros((), dtype=tl.int64)
    eff_slot = tl.where(
        max_slot_rows >= 0,
        max_slot_rows + tl.zeros((), dtype=tl.int64),
        (1 << 62) + tl.zeros((), dtype=tl.int64),
    )
    eff_pad = tl.where(
        max_pad_rows >= 0,
        max_pad_rows + tl.zeros((), dtype=tl.int64),
        (1 << 62) + tl.zeros((), dtype=tl.int64),
    )

    for h_tile in range(triton.cdiv(H, BLOCK_H)):
        col = (h_tile * BLOCK_H + tl.arange(0, BLOCK_H)).to(tl.int64)
        mask = col < h64
        acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for s in range(s_start, s_end):
            inv_row = tl.load(inverse_ptr + s).to(tl.int64)
            inv_valid = (inv_row >= 0) & (inv_row < eff_slot)
            tl.device_assert(
                inv_valid | (inv_row == -1),
                "fp8_moe_bwd_ep_reduce_dedup_dx_padded: inverse index out of bounds",
            )
            if inv_valid:
                pad_row = tl.load(slot_to_pad_ptr + inv_row).to(tl.int64)
                pad_valid = (pad_row >= 0) & (pad_row < eff_pad)
                tl.device_assert(
                    pad_valid,
                    "fp8_moe_bwd_ep_reduce_dedup_dx_padded: slot_to_pad index out of bounds",
                )
                if pad_valid:
                    if UNMASKED_H:
                        v = tl.load(sorted_dx_ptr + pad_row * h64 + col).to(tl.float32)
                    else:
                        v = tl.load(sorted_dx_ptr + pad_row * h64 + col, mask=mask, other=0.0).to(tl.float32)
                    acc += v
        acc = tl.where(acc == 0, 0.0, acc)
        if UNMASKED_H:
            tl.store(dx_uniq_ptr + u * h64 + col, acc.to(dx_uniq_ptr.dtype.element_ty))
        else:
            tl.store(dx_uniq_ptr + u * h64 + col, acc.to(dx_uniq_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["max_slot_rows", "max_pad_rows"])
def _ep1_combine_dx_padded_kernel(
    sorted_dx_ptr,
    inverse_ptr,
    slot_to_pad_ptr,
    dx_out_ptr,
    H: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_H: tl.constexpr,
    UNMASKED_H: tl.constexpr,
    max_slot_rows=-1,
    max_pad_rows=-1,
):
    """Combine padded ``sorted_dx [T_pad, H]`` -> ``dx [M, H]`` across ``TOP_K`` routes (EP=1)."""
    tok = tl.program_id(0).to(tl.int64)
    base = tok * TOP_K
    h64 = H + tl.zeros((), dtype=tl.int64)
    eff_slot = tl.where(
        max_slot_rows >= 0,
        max_slot_rows + tl.zeros((), dtype=tl.int64),
        (1 << 62) + tl.zeros((), dtype=tl.int64),
    )
    eff_pad = tl.where(
        max_pad_rows >= 0,
        max_pad_rows + tl.zeros((), dtype=tl.int64),
        (1 << 62) + tl.zeros((), dtype=tl.int64),
    )

    for h_tile in range(triton.cdiv(H, BLOCK_H)):
        col = (h_tile * BLOCK_H + tl.arange(0, BLOCK_H)).to(tl.int64)
        mask = col < h64
        acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for k in tl.static_range(TOP_K):
            inv_row = tl.load(inverse_ptr + base + k).to(tl.int64)
            inv_valid = (inv_row >= 0) & (inv_row < eff_slot)
            tl.device_assert(
                inv_valid | (inv_row == -1),
                "fp8_moe_bwd_ep1_combine_dx_padded: inverse index out of bounds",
            )
            if inv_valid:
                pad_row = tl.load(slot_to_pad_ptr + inv_row).to(tl.int64)
                pad_valid = (pad_row >= 0) & (pad_row < eff_pad)
                tl.device_assert(
                    pad_valid,
                    "fp8_moe_bwd_ep1_combine_dx_padded: slot_to_pad index out of bounds",
                )
                if pad_valid:
                    if UNMASKED_H:
                        v = tl.load(sorted_dx_ptr + pad_row * h64 + col).to(tl.float32)
                    else:
                        v = tl.load(sorted_dx_ptr + pad_row * h64 + col, mask=mask, other=0.0).to(tl.float32)
                    acc += v
        acc = tl.where(acc == 0, 0.0, acc)
        if UNMASKED_H:
            tl.store(dx_out_ptr + tok * h64 + col, acc.to(dx_out_ptr.dtype.element_ty))
        else:
            tl.store(dx_out_ptr + tok * h64 + col, acc.to(dx_out_ptr.dtype.element_ty), mask=mask)


# ---------------------------------------------------------------------------
# SM100 CuTe DSL TVM-FFI AOT kernels (zero spills, 128-bit vectorized, PDL)
# ---------------------------------------------------------------------------


def _build_cute_bwd_classes() -> tuple[Any, ...]:
    """Lazily construct SM100 CuTe DSL FP8 MoE backward helper kernel classes."""
    global _CUTE_BWD_CLASSES
    if _CUTE_BWD_CLASSES is not None:
        return _CUTE_BWD_CLASSES

    import cutlass
    import cutlass.cute as cute
    from cutlass import Float32, Float8E4M3FN, Int32, Int64, Uint8, Uint32, const_expr
    from cutlass._mlir import ir as mlir_ir
    from cutlass._mlir.dialects import arith, vector
    from cutlass.cutlass_dsl import dsl_user_op

    from ..cute_ptx_math import (
        UE8M0_AMAX_FLOOR_BWD,
        bf16x16_max_bf16x2,
        bitcast_f32_to_i32,
        bitcast_i32_to_f32,
        cvt_f32x4_to_e4m3x4,
        ex2_ftz,
        fp8_pack_qwarp_exps,
        fp8_quant16_bf16_qwarp_ue8m0,
        fp8_ue8m0_from_amax_f32,
        max_f32,
        min_f32,
        pack_bf16x2,
        quant8_bf16_halfwarp_ue8m0_fast,
        rcp_approx_noftz_f32,
        shfl_bfly_f32,
        shfl_bfly_u32,
        unpack_bf16x2,
    )
    from ..cute_ptx_mem import (
        cp_async_cg_256,
        cp_async_commit,
        cp_async_wait_group,
        ld_global_f32,
        ld_global_s32,
        ld_global_u32,
        ld_global_v4_u32,
        ld_shared_f32,
        ld_shared_s32,
        ld_shared_u32,
        ld_shared_v4_f32,
        ld_shared_v4_u32,
        st_global_cs_u32,
        st_global_cs_v2_u32,
        st_global_cs_v4_u32,
        st_global_u32,
        st_global_u8,
        st_shared_f32,
        st_shared_s32,
        st_shared_v4_u32,
    )

    class _Sm100GatherRowQuantCute:
        """SM100 1x128 gather + packed INT32 UE8M0 quantizer (8 warps/CTA, 1 warp/row)."""

        def __init__(self, src_mode: int):
            self.src_mode = int(src_mode)  # 0=BF16, 1=packed_fp8_u8

        @cute.jit
        def __call__(
            self,
            mSrc,
            mRows,
            mBlockMeta,
            mOutQ,
            mOutS,
            num_blocks_cap,
            t_pad_cap,
            hidden,
            src_row_bytes,
            stream,
        ):
            s_cols = (hidden + Int32(511)) >> Int32(9)
            grid_x = num_blocks_cap << Int32(4)  # 16 strips of 8 rows per 128-row block
            self.kernel(
                mSrc,
                mRows,
                mBlockMeta,
                mOutQ,
                mOutS,
                t_pad_cap,
                hidden,
                s_cols,
                src_row_bytes,
            ).launch(
                grid=(grid_x, 1, 1),
                block=(256, 1, 1),
                stream=stream,
                use_pdl=True,
            )

        @cute.kernel
        def kernel(
            self,
            mSrc,
            mRows,
            mBlockMeta,
            mOutQ,
            mOutS,
            t_pad_cap,
            hidden,
            s_cols,
            src_row_bytes,
        ):
            tidx, _, _ = cute.arch.thread_idx()
            bidx, _, _ = cute.arch.block_idx()
            warp_id = tidx >> Int32(5)
            lane_id = tidx & Int32(31)
            qw = lane_id >> Int32(3)
            sl = lane_id & Int32(7)

            blk = Int64(bidx >> Int32(4))
            sub_m = (bidx & Int32(15)) << Int32(3)

            cute.arch.griddepcontrol_wait()

            meta_base = mBlockMeta.iterator.toint()
            slot_start = ld_global_s32(meta_base + blk * Int64(8))
            valid_count = ld_global_s32(meta_base + blk * Int64(8) + Int64(4))
            if valid_count > Int32(0):
                r_local = sub_m + warp_id
                pad_row = (blk << Int64(7)) + Int64(r_local)
                t_pad64 = Int64(t_pad_cap)
                s_base = mOutS.iterator.toint()
                if r_local >= valid_count:
                    if lane_id == Int32(0):
                        pk4_i = Int32(0)
                        while pk4_i < s_cols:
                            st_global_cs_u32(
                                s_base + (Int64(pk4_i) * t_pad64 + pad_row) * Int64(4),
                                Uint32(0x7F7F7F7F),
                            )
                            pk4_i = pk4_i + Int32(1)
                else:
                    src_idx = ld_global_s32(
                        mRows.iterator.toint() + Int64(slot_start + r_local) * Int64(4)
                    )
                    if src_idx < Int32(0):
                        src_idx = Int32(0)
                    h64 = Int64(hidden)
                    k_blocks = h64 >> Int64(7)
                    src_row_ptr = mSrc.iterator.toint() + Int64(src_idx) * Int64(src_row_bytes)
                    dst_row_ptr = mOutQ.iterator.toint() + pad_row * h64

                    pk4_i = Int32(0)
                    while pk4_i < s_cols:
                        pk4 = Int64(pk4_i)
                        k_blk = (pk4 << Int64(2)) + Int64(qw)
                        s_addr = s_base + (pk4 * t_pad64 + pad_row) * Int64(4)
                        if const_expr(self.src_mode == 0):
                            u0 = Uint32(0)
                            u1 = Uint32(0)
                            u2 = Uint32(0)
                            u3 = Uint32(0)
                            u4 = Uint32(0)
                            u5 = Uint32(0)
                            u6 = Uint32(0)
                            u7 = Uint32(0)
                            if k_blk < k_blocks:
                                x_addr = src_row_ptr + (k_blk << Int64(8)) + Int64(sl << Int32(5))
                                u0, u1, u2, u3 = ld_global_v4_u32(x_addr)
                                u4, u5, u6, u7 = ld_global_v4_u32(x_addr + Int64(16))

                            q0, q1, q2, q3, e_raw = fp8_quant16_bf16_qwarp_ue8m0(
                                u0, u1, u2, u3, u4, u5, u6, u7, amax_floor=UE8M0_AMAX_FLOOR_BWD
                            )
                            e_valid = Uint32(0)
                            if k_blk < k_blocks:
                                q_addr = dst_row_ptr + (k_blk << Int64(7)) + Int64(sl << Int32(4))
                                st_global_cs_v4_u32(q_addr, q0, q1, q2, q3)
                                e_valid = e_raw
                            packed = fp8_pack_qwarp_exps(e_valid)
                            if lane_id == Int32(0):
                                st_global_cs_u32(s_addr, packed)
                        else:
                            if k_blk < k_blocks:
                                x_addr = src_row_ptr + (k_blk << Int64(7)) + Int64(sl << Int32(4))
                                q0, q1, q2, q3 = ld_global_v4_u32(x_addr)
                                q_addr = dst_row_ptr + (k_blk << Int64(7)) + Int64(sl << Int32(4))
                                st_global_cs_v4_u32(q_addr, q0, q1, q2, q3)
                            if lane_id == Int32(0):
                                word = ld_global_u32(src_row_ptr + h64 + (pk4 << Int64(2)))
                                st_global_cs_u32(s_addr, word)
                        pk4_i = pk4_i + Int32(1)
            cute.arch.griddepcontrol_launch_dependents()

    @dsl_user_op
    def _dequant_u32_vec4_e4m3(word_u32, rsc_f32, *, loc=None, ip=None):
        """Hardware SM100 vectorized E4M3x4 -> FP32x4 (cvt.rn.f16x2.e4m3x2) * rsc -> 2 BF16x2."""
        w_ir = Uint32(word_u32).ir_value(loc=loc, ip=ip)
        v1_i32 = mlir_ir.VectorType.get([1], mlir_ir.IntegerType.get_signless(32))
        v4_i8 = mlir_ir.VectorType.get([4], mlir_ir.IntegerType.get_signless(8))
        v4_f8 = mlir_ir.VectorType.get([4], Float8E4M3FN.mlir_type)
        v4_f32 = mlir_ir.VectorType.get([4], Float32.mlir_type)
        v1 = vector.broadcast(v1_i32, w_ir, loc=loc, ip=ip)
        vb = vector.bitcast(v4_i8, v1, loc=loc, ip=ip)
        vf8 = arith.bitcast(v4_f8, vb, loc=loc, ip=ip)
        vf32 = arith.extf(v4_f32, vf8, loc=loc, ip=ip)
        vrsc = vector.broadcast(v4_f32, Float32(rsc_f32).ir_value(loc=loc, ip=ip), loc=loc, ip=ip)
        vsc = arith.mulf(vf32, vrsc, loc=loc, ip=ip)
        f0 = Float32(vector.extract(vsc, [], [0], loc=loc, ip=ip))
        f1 = Float32(vector.extract(vsc, [], [1], loc=loc, ip=ip))
        f2 = Float32(vector.extract(vsc, [], [2], loc=loc, ip=ip))
        f3 = Float32(vector.extract(vsc, [], [3], loc=loc, ip=ip))
        return pack_bf16x2(f0, f1, loc=loc, ip=ip), pack_bf16x2(f2, f3, loc=loc, ip=ip)

    @cute.jit
    def _dswiglu_quad_batched(
        gw0,
        gw1,
        gw2,
        gw3,
        uw0,
        uw1,
        uw2,
        uw3,
        dw0,
        dw1,
        dw2,
        dw3,
        sc,
        neg_log2_e,
        one_f,
        fc1_is_compact: cutlass.Constexpr[bool],
        gate_softcap: cutlass.Constexpr[float] = 0.0,
        up_softcap: cutlass.Constexpr[float] = 0.0,
        swiglu_limit: cutlass.Constexpr[float] = 0.0,
    ):
        """Batched 8-elem dSwiGLU / dSiTU: back-to-back SFU ops for ILP, supporting split & compact fc1."""
        if const_expr(fc1_is_compact):
            g0, u0 = unpack_bf16x2(gw0)
            g1, u1 = unpack_bf16x2(gw1)
            g2, u2 = unpack_bf16x2(gw2)
            g3, u3 = unpack_bf16x2(gw3)
            g4, u4 = unpack_bf16x2(uw0)
            g5, u5 = unpack_bf16x2(uw1)
            g6, u6 = unpack_bf16x2(uw2)
            g7, u7 = unpack_bf16x2(uw3)
        else:
            g0, g1 = unpack_bf16x2(gw0)
            g2, g3 = unpack_bf16x2(gw1)
            g4, g5 = unpack_bf16x2(gw2)
            g6, g7 = unpack_bf16x2(gw3)
            u0, u1 = unpack_bf16x2(uw0)
            u2, u3 = unpack_bf16x2(uw1)
            u4, u5 = unpack_bf16x2(uw2)
            u6, u7 = unpack_bf16x2(uw3)

        if const_expr(swiglu_limit > 0.0):
            lim_f = Float32(swiglu_limit)
            neg_lim_f = Float32(-swiglu_limit)
            zero_f = Float32(0.0)
            gc0 = min_f32(g0, lim_f)
            gc1 = min_f32(g1, lim_f)
            gc2 = min_f32(g2, lim_f)
            gc3 = min_f32(g3, lim_f)
            gc4 = min_f32(g4, lim_f)
            gc5 = min_f32(g5, lim_f)
            gc6 = min_f32(g6, lim_f)
            gc7 = min_f32(g7, lim_f)
            uc0 = max_f32(min_f32(u0, lim_f), neg_lim_f)
            uc1 = max_f32(min_f32(u1, lim_f), neg_lim_f)
            uc2 = max_f32(min_f32(u2, lim_f), neg_lim_f)
            uc3 = max_f32(min_f32(u3, lim_f), neg_lim_f)
            uc4 = max_f32(min_f32(u4, lim_f), neg_lim_f)
            uc5 = max_f32(min_f32(u5, lim_f), neg_lim_f)
            uc6 = max_f32(min_f32(u6, lim_f), neg_lim_f)
            uc7 = max_f32(min_f32(u7, lim_f), neg_lim_f)

            e0 = ex2_ftz(gc0 * neg_log2_e)
            e1 = ex2_ftz(gc1 * neg_log2_e)
            e2 = ex2_ftz(gc2 * neg_log2_e)
            e3 = ex2_ftz(gc3 * neg_log2_e)
            e4 = ex2_ftz(gc4 * neg_log2_e)
            e5 = ex2_ftz(gc5 * neg_log2_e)
            e6 = ex2_ftz(gc6 * neg_log2_e)
            e7 = ex2_ftz(gc7 * neg_log2_e)

            s0 = rcp_approx_noftz_f32(one_f + e0)
            s1 = rcp_approx_noftz_f32(one_f + e1)
            s2 = rcp_approx_noftz_f32(one_f + e2)
            s3 = rcp_approx_noftz_f32(one_f + e3)
            s4 = rcp_approx_noftz_f32(one_f + e4)
            s5 = rcp_approx_noftz_f32(one_f + e5)
            s6 = rcp_approx_noftz_f32(one_f + e6)
            s7 = rcp_approx_noftz_f32(one_f + e7)

            d0, d1 = unpack_bf16x2(dw0)
            sl0, sl1 = gc0 * s0, gc1 * s1
            o0, o1 = sl0 * uc0, sl1 * uc1
            ds0 = o0 * d0 + o1 * d1
            pa0 = pack_bf16x2(o0 * sc, o1 * sc)
            dos0, dos1 = d0 * sc, d1 * sc
            du0_v = dos0 * sl0
            if (u0 > lim_f) or (u0 < neg_lim_f):
                du0_v = zero_f
            du1_v = dos1 * sl1
            if (u1 > lim_f) or (u1 < neg_lim_f):
                du1_v = zero_f
            du0 = pack_bf16x2(du0_v, du1_v)
            dg0_v = (dos0 * uc0) * (s0 * (gc0 * (one_f - s0) + one_f))
            if g0 > lim_f:
                dg0_v = zero_f
            dg1_v = (dos1 * uc1) * (s1 * (gc1 * (one_f - s1) + one_f))
            if g1 > lim_f:
                dg1_v = zero_f
            dg0 = pack_bf16x2(dg0_v, dg1_v)

            d2, d3 = unpack_bf16x2(dw1)
            sl2, sl3 = gc2 * s2, gc3 * s3
            o2, o3 = sl2 * uc2, sl3 * uc3
            ds1 = o2 * d2 + o3 * d3
            pa1 = pack_bf16x2(o2 * sc, o3 * sc)
            dos2, dos3 = d2 * sc, d3 * sc
            du2_v = dos2 * sl2
            if (u2 > lim_f) or (u2 < neg_lim_f):
                du2_v = zero_f
            du3_v = dos3 * sl3
            if (u3 > lim_f) or (u3 < neg_lim_f):
                du3_v = zero_f
            du1 = pack_bf16x2(du2_v, du3_v)
            dg2_v = (dos2 * uc2) * (s2 * (gc2 * (one_f - s2) + one_f))
            if g2 > lim_f:
                dg2_v = zero_f
            dg3_v = (dos3 * uc3) * (s3 * (gc3 * (one_f - s3) + one_f))
            if g3 > lim_f:
                dg3_v = zero_f
            dg1 = pack_bf16x2(dg2_v, dg3_v)

            d4, d5 = unpack_bf16x2(dw2)
            sl4, sl5 = gc4 * s4, gc5 * s5
            o4, o5 = sl4 * uc4, sl5 * uc5
            ds2 = o4 * d4 + o5 * d5
            pa2 = pack_bf16x2(o4 * sc, o5 * sc)
            dos4, dos5 = d4 * sc, d5 * sc
            du4_v = dos4 * sl4
            if (u4 > lim_f) or (u4 < neg_lim_f):
                du4_v = zero_f
            du5_v = dos5 * sl5
            if (u5 > lim_f) or (u5 < neg_lim_f):
                du5_v = zero_f
            du2 = pack_bf16x2(du4_v, du5_v)
            dg4_v = (dos4 * uc4) * (s4 * (gc4 * (one_f - s4) + one_f))
            if g4 > lim_f:
                dg4_v = zero_f
            dg5_v = (dos5 * uc5) * (s5 * (gc5 * (one_f - s5) + one_f))
            if g5 > lim_f:
                dg5_v = zero_f
            dg2 = pack_bf16x2(dg4_v, dg5_v)

            d6, d7 = unpack_bf16x2(dw3)
            sl6, sl7 = gc6 * s6, gc7 * s7
            o6, o7 = sl6 * uc6, sl7 * uc7
            ds3 = o6 * d6 + o7 * d7
            pa3 = pack_bf16x2(o6 * sc, o7 * sc)
            dos6, dos7 = d6 * sc, d7 * sc
            du6_v = dos6 * sl6
            if (u6 > lim_f) or (u6 < neg_lim_f):
                du6_v = zero_f
            du7_v = dos7 * sl7
            if (u7 > lim_f) or (u7 < neg_lim_f):
                du7_v = zero_f
            du3 = pack_bf16x2(du6_v, du7_v)
            dg6_v = (dos6 * uc6) * (s6 * (gc6 * (one_f - s6) + one_f))
            if g6 > lim_f:
                dg6_v = zero_f
            dg7_v = (dos7 * uc7) * (s7 * (gc7 * (one_f - s7) + one_f))
            if g7 > lim_f:
                dg7_v = zero_f
            dg3 = pack_bf16x2(dg6_v, dg7_v)

            ds = (ds0 + ds1) + (ds2 + ds3)
            return ds, pa0, pa1, pa2, pa3, du0, du1, du2, du3, dg0, dg1, dg2, dg3

        e0 = ex2_ftz(g0 * neg_log2_e)
        e1 = ex2_ftz(g1 * neg_log2_e)
        e2 = ex2_ftz(g2 * neg_log2_e)
        e3 = ex2_ftz(g3 * neg_log2_e)
        e4 = ex2_ftz(g4 * neg_log2_e)
        e5 = ex2_ftz(g5 * neg_log2_e)
        e6 = ex2_ftz(g6 * neg_log2_e)
        e7 = ex2_ftz(g7 * neg_log2_e)

        s0 = rcp_approx_noftz_f32(one_f + e0)
        s1 = rcp_approx_noftz_f32(one_f + e1)
        s2 = rcp_approx_noftz_f32(one_f + e2)
        s3 = rcp_approx_noftz_f32(one_f + e3)
        s4 = rcp_approx_noftz_f32(one_f + e4)
        s5 = rcp_approx_noftz_f32(one_f + e5)
        s6 = rcp_approx_noftz_f32(one_f + e6)
        s7 = rcp_approx_noftz_f32(one_f + e7)

        if const_expr(gate_softcap > 0.0 or up_softcap > 0.0):
            if const_expr(gate_softcap > 0.0):
                inv_gc = Float32(1.0 / gate_softcap)
                gc_f = Float32(gate_softcap)
                tg0 = cute.math.tanh(g0 * inv_gc, fastmath=True)
                tg1 = cute.math.tanh(g1 * inv_gc, fastmath=True)
                tg2 = cute.math.tanh(g2 * inv_gc, fastmath=True)
                tg3 = cute.math.tanh(g3 * inv_gc, fastmath=True)
                tg4 = cute.math.tanh(g4 * inv_gc, fastmath=True)
                tg5 = cute.math.tanh(g5 * inv_gc, fastmath=True)
                tg6 = cute.math.tanh(g6 * inv_gc, fastmath=True)
                tg7 = cute.math.tanh(g7 * inv_gc, fastmath=True)
                gc0, gc1, gc2, gc3 = gc_f * tg0, gc_f * tg1, gc_f * tg2, gc_f * tg3
                gc4, gc5, gc6, gc7 = gc_f * tg4, gc_f * tg5, gc_f * tg6, gc_f * tg7
                sg0, sg1, sg2, sg3 = one_f - tg0 * tg0, one_f - tg1 * tg1, one_f - tg2 * tg2, one_f - tg3 * tg3
                sg4, sg5, sg6, sg7 = one_f - tg4 * tg4, one_f - tg5 * tg5, one_f - tg6 * tg6, one_f - tg7 * tg7
            else:
                gc0, gc1, gc2, gc3, gc4, gc5, gc6, gc7 = g0, g1, g2, g3, g4, g5, g6, g7
                sg0 = sg1 = sg2 = sg3 = sg4 = sg5 = sg6 = sg7 = one_f

            if const_expr(up_softcap > 0.0):
                inv_uc = Float32(1.0 / up_softcap)
                uc_f = Float32(up_softcap)
                tu0 = cute.math.tanh(u0 * inv_uc, fastmath=True)
                tu1 = cute.math.tanh(u1 * inv_uc, fastmath=True)
                tu2 = cute.math.tanh(u2 * inv_uc, fastmath=True)
                tu3 = cute.math.tanh(u3 * inv_uc, fastmath=True)
                tu4 = cute.math.tanh(u4 * inv_uc, fastmath=True)
                tu5 = cute.math.tanh(u5 * inv_uc, fastmath=True)
                tu6 = cute.math.tanh(u6 * inv_uc, fastmath=True)
                tu7 = cute.math.tanh(u7 * inv_uc, fastmath=True)
                uc0, uc1, uc2, uc3 = uc_f * tu0, uc_f * tu1, uc_f * tu2, uc_f * tu3
                uc4, uc5, uc6, uc7 = uc_f * tu4, uc_f * tu5, uc_f * tu6, uc_f * tu7
                su0, su1, su2, su3 = one_f - tu0 * tu0, one_f - tu1 * tu1, one_f - tu2 * tu2, one_f - tu3 * tu3
                su4, su5, su6, su7 = one_f - tu4 * tu4, one_f - tu5 * tu5, one_f - tu6 * tu6, one_f - tu7 * tu7
            else:
                uc0, uc1, uc2, uc3, uc4, uc5, uc6, uc7 = u0, u1, u2, u3, u4, u5, u6, u7
                su0 = su1 = su2 = su3 = su4 = su5 = su6 = su7 = one_f

            d0, d1 = unpack_bf16x2(dw0)
            fg0, fg1 = gc0 * s0, gc1 * s1
            o0, o1 = fg0 * uc0, fg1 * uc1
            ds0 = o0 * d0 + o1 * d1
            pa0 = pack_bf16x2(o0 * sc, o1 * sc)
            dos0, dos1 = d0 * sc, d1 * sc
            du0 = pack_bf16x2((dos0 * fg0) * su0, (dos1 * fg1) * su1)
            dg0 = pack_bf16x2(
                (dos0 * uc0) * (sg0 * s0 + fg0 * (one_f - s0)),
                (dos1 * uc1) * (sg1 * s1 + fg1 * (one_f - s1)),
            )

            d2, d3 = unpack_bf16x2(dw1)
            fg2, fg3 = gc2 * s2, gc3 * s3
            o2, o3 = fg2 * uc2, fg3 * uc3
            ds1 = o2 * d2 + o3 * d3
            pa1 = pack_bf16x2(o2 * sc, o3 * sc)
            dos2, dos3 = d2 * sc, d3 * sc
            du1 = pack_bf16x2((dos2 * fg2) * su2, (dos3 * fg3) * su3)
            dg1 = pack_bf16x2(
                (dos2 * uc2) * (sg2 * s2 + fg2 * (one_f - s2)),
                (dos3 * uc3) * (sg3 * s3 + fg3 * (one_f - s3)),
            )

            d4, d5 = unpack_bf16x2(dw2)
            fg4, fg5 = gc4 * s4, gc5 * s5
            o4, o5 = fg4 * uc4, fg5 * uc5
            ds2 = o4 * d4 + o5 * d5
            pa2 = pack_bf16x2(o4 * sc, o5 * sc)
            dos4, dos5 = d4 * sc, d5 * sc
            du2 = pack_bf16x2((dos4 * fg4) * su4, (dos5 * fg5) * su5)
            dg2 = pack_bf16x2(
                (dos4 * uc4) * (sg4 * s4 + fg4 * (one_f - s4)),
                (dos5 * uc5) * (sg5 * s5 + fg5 * (one_f - s5)),
            )

            d6, d7 = unpack_bf16x2(dw3)
            fg6, fg7 = gc6 * s6, gc7 * s7
            o6, o7 = fg6 * uc6, fg7 * uc7
            ds3 = o6 * d6 + o7 * d7
            pa3 = pack_bf16x2(o6 * sc, o7 * sc)
            dos6, dos7 = d6 * sc, d7 * sc
            du3 = pack_bf16x2((dos6 * fg6) * su6, (dos7 * fg7) * su7)
            dg3 = pack_bf16x2(
                (dos6 * uc6) * (sg6 * s6 + fg6 * (one_f - s6)),
                (dos7 * uc7) * (sg7 * s7 + fg7 * (one_f - s7)),
            )

            ds = (ds0 + ds1) + (ds2 + ds3)
            return ds, pa0, pa1, pa2, pa3, du0, du1, du2, du3, dg0, dg1, dg2, dg3

        d0, d1 = unpack_bf16x2(dw0)
        sl0 = g0 * s0
        sl1 = g1 * s1
        o0 = sl0 * u0
        o1 = sl1 * u1
        ds0 = o0 * d0 + o1 * d1
        pa0 = pack_bf16x2(o0 * sc, o1 * sc)
        dos0 = d0 * sc
        dos1 = d1 * sc
        du0 = pack_bf16x2(dos0 * sl0, dos1 * sl1)
        dg0 = pack_bf16x2(
            (dos0 * u0) * (s0 * (g0 * (one_f - s0) + one_f)),
            (dos1 * u1) * (s1 * (g1 * (one_f - s1) + one_f)),
        )

        d2, d3 = unpack_bf16x2(dw1)
        sl2 = g2 * s2
        sl3 = g3 * s3
        o2 = sl2 * u2
        o3 = sl3 * u3
        ds1 = o2 * d2 + o3 * d3
        pa1 = pack_bf16x2(o2 * sc, o3 * sc)
        dos2 = d2 * sc
        dos3 = d3 * sc
        du1 = pack_bf16x2(dos2 * sl2, dos3 * sl3)
        dg1 = pack_bf16x2(
            (dos2 * u2) * (s2 * (g2 * (one_f - s2) + one_f)),
            (dos3 * u3) * (s3 * (g3 * (one_f - s3) + one_f)),
        )

        d4, d5 = unpack_bf16x2(dw2)
        sl4 = g4 * s4
        sl5 = g5 * s5
        o4 = sl4 * u4
        o5 = sl5 * u5
        ds2 = o4 * d4 + o5 * d5
        pa2 = pack_bf16x2(o4 * sc, o5 * sc)
        dos4 = d4 * sc
        dos5 = d5 * sc
        du2 = pack_bf16x2(dos4 * sl4, dos5 * sl5)
        dg2 = pack_bf16x2(
            (dos4 * u4) * (s4 * (g4 * (one_f - s4) + one_f)),
            (dos5 * u5) * (s5 * (g5 * (one_f - s5) + one_f)),
        )

        d6, d7 = unpack_bf16x2(dw3)
        sl6 = g6 * s6
        sl7 = g7 * s7
        o6 = sl6 * u6
        o7 = sl7 * u7
        ds3 = o6 * d6 + o7 * d7
        pa3 = pack_bf16x2(o6 * sc, o7 * sc)
        dos6 = d6 * sc
        dos7 = d7 * sc
        du3 = pack_bf16x2(dos6 * sl6, dos7 * sl7)
        dg3 = pack_bf16x2(
            (dos6 * u6) * (s6 * (g6 * (one_f - s6) + one_f)),
            (dos7 * u7) * (s7 * (g7 * (one_f - s7) + one_f)),
        )

        ds = (ds0 + ds1) + (ds2 + ds3)
        return ds, pa0, pa1, pa2, pa3, du0, du1, du2, du3, dg0, dg1, dg2, dg3

    class _Sm100GatherColQuantCute:
        """SM100 128x1 K-grouped gather + packed INT32 UE8M0 quantizer (256t, BN=128, 34.5-35.0 KiB SMEM).

        Physical schedule: 6 CTAs/SM on B200 (228 KiB SMEM):
        - Preloads all <= 512 source token indices once across all 256 threads.
        - Uses ``cp.async.cg.L2::256B`` directly into XOR-swizzled SMEM (``src_mode=0`` BF16) or
          in-place into the upper half of ``s_x`` overlapped with per-sub ``s_rsc`` loads and decoded
          via SM100 hardware ``cvt.rn.f16x2.e4m3x2`` (``src_mode=1`` packed P2P FP8).
        - Bank-conflict-free intra-warp ``bf16x16_max_bf16x2`` + ``shfl.bfly`` reduction (zero
          ``s_pmax`` SMEM, eliminating 4 CTA barriers per tile).
        - 128-bit ``ld.shared.v4.f32`` inverse-scale loads + 64-bit streaming ``.cs`` FP8 stores.
        """

        def __init__(self, src_mode: int):
            self.src_mode = int(src_mode)

        @cute.jit
        def __call__(
            self,
            mSrc,
            mRows,
            mSfMeta,
            mOutQ,
            mOutS,
            sf_cap,
            hidden,
            src_row_bytes,
            stream,
        ):
            grid_y = hidden >> Int32(7)  # BN = 128
            self.kernel(mSrc, mRows, mSfMeta, mOutQ, mOutS, hidden, src_row_bytes).launch(
                grid=(sf_cap, grid_y, 1),
                block=(256, 1, 1),
                stream=stream,
                use_pdl=True,
            )

        @cute.kernel
        def kernel(self, mSrc, mRows, mSfMeta, mOutQ, mOutS, hidden, src_row_bytes):
            tidx, _, _ = cute.arch.thread_idx()
            p_idx, cb_idx, _ = cute.arch.block_idx()

            # SMEM (35.0 KiB mode=1 / 34.5 KiB mode=0 -> 6 CTAs/SM on B200):
            # s_x[128, 64 u32] (32768B; upper half aliases 16 KiB raw FP8 staging in mode=1)
            # + s_src[512 s32] (2048B) + s_rsc[128 f32] (512B, mode=1 only) + s_inv[128 f32] (512B).
            smem_bytes = (32768 + 2048 + 512 + 512) if const_expr(self.src_mode == 1) else (32768 + 2048 + 512)
            smem_ptr = cute.arch.alloc_smem(Uint8, smem_bytes, alignment=128)
            s_x_base = Uint32(smem_ptr.toint())
            s_raw_base = s_x_base + Uint32(16384)
            s_src_base = s_x_base + Uint32(32768)
            if const_expr(self.src_mode == 1):
                s_rsc_base = s_src_base + Uint32(2048)
                s_inv_base = s_rsc_base + Uint32(512)
            else:
                s_rsc_base = s_src_base
                s_inv_base = s_src_base + Uint32(2048)

            cute.arch.griddepcontrol_wait()

            p64 = Int64(p_idx)
            meta_base = mSfMeta.iterator.toint() + p64 * Int64(12)
            padded_row_base = ld_global_s32(meta_base)
            slot_base = ld_global_s32(meta_base + Int64(4))
            valid_rows = ld_global_s32(meta_base + Int64(8))

            if valid_rows > Int32(0):
                h64 = Int64(hidden)
                c_base = Int64(cb_idx) << Int64(7)
                src_base = mSrc.iterator.toint()
                rows_base = mRows.iterator.toint()
                outq_base = mOutQ.iterator.toint()
                outs_base = mOutS.iterator.toint()
                row_b64 = Int64(src_row_bytes)
                k_pack64 = Int64(cb_idx >> Int32(2))
                k_shift = Uint32((cb_idx & Int32(3)) << Int32(3))

                qw = tidx >> Int32(3)   # 0..31 quarter-warps
                ql = tidx & Int32(7)    # 0..7  (16 FP8 bytes/lane)
                hw = tidx >> Int32(4)   # 0..15 half-warps
                hl = tidx & Int32(15)   # 0..15 (8 elems/lane)
                warp_id = tidx >> Int32(5)
                lane_id = tidx & Int32(31)

                # 0. Preload ALL <= 512 source token indices once across all 256 threads.
                tok_a = Int32(-1)
                tok_b = Int32(-1)
                if tidx < valid_rows:
                    tok_a = ld_global_s32(rows_base + Int64(slot_base + tidx) * Int64(4))
                if (tidx + Int32(256)) < valid_rows:
                    tok_b = ld_global_s32(rows_base + Int64(slot_base + tidx + Int32(256)) * Int64(4))
                st_shared_s32(s_src_base + Uint32(tidx << Int32(2)), tok_a)
                st_shared_s32(s_src_base + Uint32((tidx + Int32(256)) << Int32(2)), tok_b)
                cute.arch.barrier()

                packed_sf0 = Uint32(0)
                packed_sf1 = Uint32(0)

                sub = Int32(0)
                while sub < Int32(4):
                    sub_off = sub << Int32(7)
                    if sub_off < valid_rows:
                        # 1. Stage 128x128 tile into XOR-swizzled BF16x2 SMEM via cp.async.cg.L2::256B.
                        if const_expr(self.src_mode == 0):
                            st_0 = Int32(0)
                            while st_0 < Int32(8):
                                r = hw + (st_0 << Int32(4))
                                swz = (r >> Int32(5)) << Int32(5)
                                sm_addr = s_x_base + Uint32((r << Int32(8)) + ((hl << Int32(4)) ^ swz))
                                tok = ld_shared_s32(s_src_base + Uint32((sub_off + r) << Int32(2)))
                                if tok >= Int32(0):
                                    x_addr = (
                                        src_base
                                        + Int64(tok) * row_b64
                                        + (c_base + Int64(hl << Int32(3))) * Int64(2)
                                    )
                                    cp_async_cg_256(sm_addr, x_addr)
                                else:
                                    st_shared_v4_u32(sm_addr, Uint32(0), Uint32(0), Uint32(0), Uint32(0))
                                st_0 = st_0 + Int32(1)
                            cp_async_commit()
                            cp_async_wait_group(0)
                            cute.arch.barrier()
                        else:
                            # Stage 16 KiB raw FP8 into upper half of s_x, overlapped with 128 row scales.
                            st_c = Int32(0)
                            while st_c < Int32(4):
                                r = qw + (st_c << Int32(5))
                                sm_raw = s_raw_base + Uint32((r << Int32(7)) + (ql << Int32(4)))
                                tok = ld_shared_s32(s_src_base + Uint32((sub_off + r) << Int32(2)))
                                if tok >= Int32(0):
                                    cp_async_cg_256(
                                        sm_raw, src_base + Int64(tok) * row_b64 + c_base + Int64(ql << Int32(4))
                                    )
                                else:
                                    st_shared_v4_u32(sm_raw, Uint32(0), Uint32(0), Uint32(0), Uint32(0))
                                st_c = st_c + Int32(1)
                            cp_async_commit()
                            if tidx < Int32(128):
                                t_s = ld_shared_s32(s_src_base + Uint32((sub_off + tidx) << Int32(2)))
                                sc_s = Float32(0.0)
                                if t_s >= Int32(0):
                                    w_sc = Uint32(
                                        ld_global_u32(
                                            src_base + Int64(t_s) * row_b64 + h64 + (k_pack64 << Int64(2))
                                        )
                                    )
                                    sc_s = bitcast_i32_to_f32(Int32(((w_sc >> k_shift) & Uint32(0xFF)) << Uint32(23)))
                                st_shared_f32(s_rsc_base + Uint32(tidx << Int32(2)), sc_s)
                            cp_async_wait_group(0)
                            cute.arch.barrier()

                            # Decode rows 0..63 into s_x[0:16K] (strictly disjoint from s_raw at s_x[16K:32K]).
                            st_a = Int32(0)
                            while st_a < Int32(4):
                                r = hw + (st_a << Int32(4))
                                raw_off = Uint32((r << Int32(7)) + (hl << Int32(3)))
                                lo = ld_shared_u32(s_raw_base + raw_off)
                                hi = ld_shared_u32(s_raw_base + raw_off + Uint32(4))
                                rsc = ld_shared_f32(s_rsc_base + Uint32(r << Int32(2)))
                                u0, u1 = _dequant_u32_vec4_e4m3(lo, rsc)
                                u2, u3 = _dequant_u32_vec4_e4m3(hi, rsc)
                                swz = (r >> Int32(5)) << Int32(5)
                                st_shared_v4_u32(
                                    s_x_base + Uint32((r << Int32(8)) + ((hl << Int32(4)) ^ swz)), u0, u1, u2, u3
                                )
                                st_a = st_a + Int32(1)

                            # Drain raw bytes for rows 64..127 into registers before overwriting s_x[16K:32K].
                            r0 = hw + Int32(64)
                            r1 = hw + Int32(80)
                            r2 = hw + Int32(96)
                            r3 = hw + Int32(112)
                            lo0 = ld_shared_u32(s_raw_base + Uint32((r0 << Int32(7)) + (hl << Int32(3))))
                            hi0 = ld_shared_u32(s_raw_base + Uint32((r0 << Int32(7)) + (hl << Int32(3)) + Int32(4)))
                            lo1 = ld_shared_u32(s_raw_base + Uint32((r1 << Int32(7)) + (hl << Int32(3))))
                            hi1 = ld_shared_u32(s_raw_base + Uint32((r1 << Int32(7)) + (hl << Int32(3)) + Int32(4)))
                            lo2 = ld_shared_u32(s_raw_base + Uint32((r2 << Int32(7)) + (hl << Int32(3))))
                            hi2 = ld_shared_u32(s_raw_base + Uint32((r2 << Int32(7)) + (hl << Int32(3)) + Int32(4)))
                            lo3 = ld_shared_u32(s_raw_base + Uint32((r3 << Int32(7)) + (hl << Int32(3))))
                            hi3 = ld_shared_u32(s_raw_base + Uint32((r3 << Int32(7)) + (hl << Int32(3)) + Int32(4)))
                            cute.arch.barrier()

                            rsc0 = ld_shared_f32(s_rsc_base + Uint32(r0 << Int32(2)))
                            u0, u1 = _dequant_u32_vec4_e4m3(lo0, rsc0)
                            u2, u3 = _dequant_u32_vec4_e4m3(hi0, rsc0)
                            st_shared_v4_u32(
                                s_x_base + Uint32((r0 << Int32(8)) + ((hl << Int32(4)) ^ Int32(64))), u0, u1, u2, u3
                            )
                            rsc1 = ld_shared_f32(s_rsc_base + Uint32(r1 << Int32(2)))
                            u0, u1 = _dequant_u32_vec4_e4m3(lo1, rsc1)
                            u2, u3 = _dequant_u32_vec4_e4m3(hi1, rsc1)
                            st_shared_v4_u32(
                                s_x_base + Uint32((r1 << Int32(8)) + ((hl << Int32(4)) ^ Int32(64))), u0, u1, u2, u3
                            )
                            rsc2 = ld_shared_f32(s_rsc_base + Uint32(r2 << Int32(2)))
                            u0, u1 = _dequant_u32_vec4_e4m3(lo2, rsc2)
                            u2, u3 = _dequant_u32_vec4_e4m3(hi2, rsc2)
                            st_shared_v4_u32(
                                s_x_base + Uint32((r2 << Int32(8)) + ((hl << Int32(4)) ^ Int32(96))), u0, u1, u2, u3
                            )
                            rsc3 = ld_shared_f32(s_rsc_base + Uint32(r3 << Int32(2)))
                            u0, u1 = _dequant_u32_vec4_e4m3(lo3, rsc3)
                            u2, u3 = _dequant_u32_vec4_e4m3(hi3, rsc3)
                            st_shared_v4_u32(
                                s_x_base + Uint32((r3 << Int32(8)) + ((hl << Int32(4)) ^ Int32(96))), u0, u1, u2, u3
                            )
                            cute.arch.barrier()

                        # 2. Bank-conflict-free intra-warp reduction (4 row-groups per col in same warp, 0 s_pmax).
                        col_u32 = (warp_id << Int32(3)) + (lane_id & Int32(7))
                        row_grp = lane_id >> Int32(3)
                        col_b = Uint32((col_u32 << Int32(2)) ^ (row_grp << Int32(5)))
                        r_start = row_grp << Int32(5)
                        r_end = r_start + Int32(32)
                        cur_m = Uint32(0)
                        r_i = r_start
                        while r_i < r_end:
                            w0 = ld_shared_u32(s_x_base + Uint32(r_i << Int32(8)) + col_b)
                            w1 = ld_shared_u32(s_x_base + Uint32((r_i + Int32(1)) << Int32(8)) + col_b)
                            w2 = ld_shared_u32(s_x_base + Uint32((r_i + Int32(2)) << Int32(8)) + col_b)
                            w3 = ld_shared_u32(s_x_base + Uint32((r_i + Int32(3)) << Int32(8)) + col_b)
                            w4 = ld_shared_u32(s_x_base + Uint32((r_i + Int32(4)) << Int32(8)) + col_b)
                            w5 = ld_shared_u32(s_x_base + Uint32((r_i + Int32(5)) << Int32(8)) + col_b)
                            w6 = ld_shared_u32(s_x_base + Uint32((r_i + Int32(6)) << Int32(8)) + col_b)
                            w7 = ld_shared_u32(s_x_base + Uint32((r_i + Int32(7)) << Int32(8)) + col_b)
                            cur_m = bf16x16_max_bf16x2(w0, w1, w2, w3, w4, w5, w6, w7, cur_m)
                            r_i = r_i + Int32(8)
                        m_sh1 = shfl_bfly_u32(cur_m, Int32(16))
                        m_sh2 = shfl_bfly_u32(cur_m, Int32(8))
                        m_sh3 = shfl_bfly_u32(m_sh1, Int32(8))
                        if row_grp == Int32(0):
                            m_all = bf16x16_max_bf16x2(
                                cur_m, m_sh1, m_sh2, m_sh3, cur_m, m_sh1, m_sh2, m_sh3, Uint32(0)
                            )
                            mx0, mx1 = unpack_bf16x2(m_all)
                            inv0, exp0 = fp8_ue8m0_from_amax_f32(mx0, amax_floor=UE8M0_AMAX_FLOOR_BWD)
                            inv1, exp1 = fp8_ue8m0_from_amax_f32(mx1, amax_floor=UE8M0_AMAX_FLOOR_BWD)
                            st_shared_f32(s_inv_base + Uint32(col_u32 << Int32(3)), inv0)
                            st_shared_f32(s_inv_base + Uint32((col_u32 << Int32(3)) + Int32(4)), inv1)
                            sub_sh = Uint32(sub << Int32(3))
                            packed_sf0 = packed_sf0 | (exp0 << sub_sh)
                            packed_sf1 = packed_sf1 | (exp1 << sub_sh)
                        cute.arch.barrier()

                        # 3. Quantize 128x128 from SMEM -> 64-bit streaming FP8 stores.
                        inv_off = Uint32(hl << Int32(5))
                        i0, i1, i2, i3 = ld_shared_v4_f32(s_inv_base + inv_off)
                        i4, i5, i6, i7 = ld_shared_v4_f32(s_inv_base + inv_off + Uint32(16))

                        st_q = Int32(0)
                        while st_q < Int32(8):
                            r = hw + (st_q << Int32(4))
                            swz = (r >> Int32(5)) << Int32(5)
                            s0, s1, s2, s3 = ld_shared_v4_u32(
                                s_x_base + Uint32((r << Int32(8)) + ((hl << Int32(4)) ^ swz))
                            )
                            f0, f1 = unpack_bf16x2(s0)
                            f2, f3 = unpack_bf16x2(s1)
                            f4, f5 = unpack_bf16x2(s2)
                            f6, f7 = unpack_bf16x2(s3)
                            q0 = cvt_f32x4_to_e4m3x4(f0 * i0, f1 * i1, f2 * i2, f3 * i3)
                            q1 = cvt_f32x4_to_e4m3x4(f4 * i4, f5 * i5, f6 * i6, f7 * i7)
                            dst_row = Int64(padded_row_base + sub_off + r)
                            q_addr = outq_base + dst_row * h64 + c_base + Int64(hl << Int32(3))
                            st_global_cs_v2_u32(q_addr, q0, q1)
                            st_q = st_q + Int32(1)
                        cute.arch.barrier()
                    sub = sub + Int32(1)

                # 4. Coalesced store of packed INT32 K-grouped UE8M0 scales.
                if (lane_id >> Int32(3)) == Int32(0):
                    col_u32 = (warp_id << Int32(3)) + (lane_id & Int32(7))
                    sf_addr = outs_base + (p64 * h64 + c_base + Int64(col_u32 << Int32(1))) * Int64(4)
                    st_global_cs_u32(sf_addr, packed_sf0)
                    st_global_cs_u32(sf_addr + Int64(4), packed_sf1)

            cute.arch.griddepcontrol_launch_dependents()

    class _Sm100DswigluDualQuantCute:
        """SM100 single-pass fused dSwiGLU + dscore + dual (1x128 row & 128x1 col) FP8 quant.

        Physical schedule: 256 threads (8 warps = 16 half-warps), 98.0 KiB SMEM (2 CTAs/SM on
        B200's 228 KiB SMEM):
        - Pipelined 8-group ``cp.async.cg.L2::256B`` stages ``(gate, up, d_act)`` directly into
          ``(s_dg, s_du, s_pa)`` in-place (zero extra staging SMEM, overlapping HBM reads of steps
          ``s+1..7`` with SFU compute + row-quant stores of step ``s``).
        - Batched 8-element SFU ``ex2_ftz`` + ``rcp_approx`` ILP, 128-bit ``ld.shared.v4.f32``
          inverse-scale loads, 64-bit streaming ``.cs`` FP8 stores, PDL-overlapped.
        """

        def __init__(
            self,
            fc1_is_compact: bool,
            gate_softcap: float = 0.0,
            up_softcap: float = 0.0,
            swiglu_limit: float = 0.0,
        ):
            self.fc1_is_compact = bool(fc1_is_compact)
            self.gate_softcap = float(gate_softcap)
            self.up_softcap = float(up_softcap)
            self.swiglu_limit = float(swiglu_limit)

        @cute.jit
        def __call__(
            self,
            mFc1,
            mDAct,
            mScores,
            mSfMeta,
            mDfc1RowQ,
            mDfc1RowS,
            mDfc1ColQ,
            mDfc1ColS,
            mPaColQ,
            mPaColS,
            mDScorePart,
            sf_cap,
            t_pad_cap,
            n_slot_buf,
            inter,
            stream,
        ):
            n_chunks = inter >> Int32(7)
            self.kernel(
                mFc1,
                mDAct,
                mScores,
                mSfMeta,
                mDfc1RowQ,
                mDfc1RowS,
                mDfc1ColQ,
                mDfc1ColS,
                mPaColQ,
                mPaColS,
                mDScorePart,
                t_pad_cap,
                n_slot_buf,
                inter,
            ).launch(
                grid=(sf_cap, n_chunks, 1),
                block=(256, 1, 1),
                stream=stream,
                use_pdl=True,
            )

        @cute.kernel
        def kernel(
            self,
            mFc1,
            mDAct,
            mScores,
            mSfMeta,
            mDfc1RowQ,
            mDfc1RowS,
            mDfc1ColQ,
            mDfc1ColS,
            mPaColQ,
            mPaColS,
            mDScorePart,
            t_pad_cap,
            n_slot_buf,
            inter,
        ):
            tidx, _, _ = cute.arch.thread_idx()
            p_idx, c_blk, _ = cute.arch.block_idx()
            hw = tidx >> Int32(4)   # 0..15 half-warp id
            sl = tidx & Int32(15)   # 0..15 lane within half-warp (8 elems/lane -> 128 cols)

            # SMEM (98.0 KiB -> 2 CTAs/SM on B200):
            # s_dg[128, 64 u32] + s_du[128, 64 u32] + s_pa[128, 64 u32] + s_inv[3, 128 f32] + s_sc_sub[128 f32]
            smem_ptr = cute.arch.alloc_smem(Uint8, 32768 * 3 + 1536 + 512, alignment=128)
            s_dg_base = Uint32(smem_ptr.toint())
            s_du_base = s_dg_base + Uint32(32768)
            s_pa_base = s_du_base + Uint32(32768)
            s_inv_dg = s_pa_base + Uint32(32768)
            s_inv_du = s_inv_dg + Uint32(512)
            s_inv_pa = s_inv_du + Uint32(512)
            s_sc_sub = s_inv_pa + Uint32(512)

            cute.arch.griddepcontrol_wait()

            p64 = Int64(p_idx)
            meta_base = mSfMeta.iterator.toint() + p64 * Int64(12)
            padded_row_base = ld_global_s32(meta_base)
            slot_base = ld_global_s32(meta_base + Int64(4))
            valid_rows = ld_global_s32(meta_base + Int64(8))

            if valid_rows > Int32(0):
                i64 = Int64(inter)
                two_i64 = i64 << Int64(1)
                t_pad64 = Int64(t_pad_cap)
                n_slot64 = Int64(n_slot_buf)
                c_base = Int64(c_blk) << Int64(7)
                c_lane = c_base + Int64(sl << Int32(3))

                g_kp = Int64(c_blk >> Int32(2))
                g_sb = Int64(c_blk & Int32(3))
                u_blk = c_blk + (inter >> Int32(7))
                u_kp = Int64(u_blk >> Int32(2))
                u_sb = Int64(u_blk & Int32(3))

                fc1_base = mFc1.iterator.toint()
                dact_base = mDAct.iterator.toint()
                scores_base = mScores.iterator.toint()
                rq_base = mDfc1RowQ.iterator.toint()
                rs_base = mDfc1RowS.iterator.toint()
                cq_base = mDfc1ColQ.iterator.toint()
                cs_base = mDfc1ColS.iterator.toint()
                pq_base = mPaColQ.iterator.toint()
                ps_base = mPaColS.iterator.toint()
                dsp_base = mDScorePart.iterator.toint() + Int64(c_blk) * n_slot64 * Int64(4)

                neg_log2_e = Float32(-1.4426950408889634)
                one_f = Float32(1.0)

                packed_sf0 = Uint32(0)
                packed_sf1 = Uint32(0)

                sub = Int32(0)
                while sub < Int32(4):
                    sub_off = sub << Int32(7)
                    if sub_off < valid_rows:
                        sub_valid = valid_rows - sub_off
                        if sub_valid > Int32(128):
                            sub_valid = Int32(128)

                        # 0. Preload 128 scores + launch 8 pipelined cp.async.cg.L2::256B groups in-place.
                        if tidx < Int32(128):
                            sc_v = Float32(0.0)
                            if tidx < sub_valid:
                                sc_v = ld_global_f32(scores_base + Int64(slot_base + sub_off + tidx) * Int64(4))
                            st_shared_f32(s_sc_sub + Uint32(tidx << Int32(2)), sc_v)

                        st_l = Int32(0)
                        while st_l < Int32(8):
                            r = hw + (st_l << Int32(4))
                            if r < sub_valid:
                                pr = Int64(padded_row_base + sub_off + r)
                                so = Uint32((r << Int32(8)) + (sl << Int32(4)))
                                cp_async_cg_256(s_pa_base + so, dact_base + (pr * i64 + c_lane) * Int64(2))
                                if const_expr(self.fc1_is_compact):
                                    sr = Int64(slot_base + sub_off + r)
                                    gu_addr = fc1_base + (sr * two_i64 + (c_lane << Int64(1))) * Int64(2)
                                    cp_async_cg_256(s_dg_base + so, gu_addr)
                                    cp_async_cg_256(s_du_base + so, gu_addr + Int64(16))
                                else:
                                    cp_async_cg_256(s_dg_base + so, fc1_base + (pr * two_i64 + c_lane) * Int64(2))
                                    cp_async_cg_256(
                                        s_du_base + so, fc1_base + (pr * two_i64 + i64 + c_lane) * Int64(2)
                                    )
                            cp_async_commit()
                            st_l = st_l + Int32(1)
                        cute.arch.barrier()

                        # 1. Pipelined in-place dSwiGLU -> emit dscore_part & dfc1_row -> overwrite SMEM.
                        step = Int32(0)
                        while step < Int32(8):
                            if step == Int32(0):
                                cp_async_wait_group(7)
                            if step == Int32(1):
                                cp_async_wait_group(6)
                            if step == Int32(2):
                                cp_async_wait_group(5)
                            if step == Int32(3):
                                cp_async_wait_group(4)
                            if step == Int32(4):
                                cp_async_wait_group(3)
                            if step == Int32(5):
                                cp_async_wait_group(2)
                            if step == Int32(6):
                                cp_async_wait_group(1)
                            if step == Int32(7):
                                cp_async_wait_group(0)

                            r = hw + (step << Int32(4))
                            pad_r = Int64(padded_row_base + sub_off + r)
                            slot_r = Int64(slot_base + sub_off + r)
                            sm_off = Uint32((r << Int32(8)) + (sl << Int32(4)))

                            dg_u0 = Uint32(0)
                            dg_u1 = Uint32(0)
                            dg_u2 = Uint32(0)
                            dg_u3 = Uint32(0)
                            du_u0 = Uint32(0)
                            du_u1 = Uint32(0)
                            du_u2 = Uint32(0)
                            du_u3 = Uint32(0)
                            pa_u0 = Uint32(0)
                            pa_u1 = Uint32(0)
                            pa_u2 = Uint32(0)
                            pa_u3 = Uint32(0)
                            ds_val = Float32(0.0)

                            if r < sub_valid:
                                dw0, dw1, dw2, dw3 = ld_shared_v4_u32(s_pa_base + sm_off)
                                gw0, gw1, gw2, gw3 = ld_shared_v4_u32(s_dg_base + sm_off)
                                uw0, uw1, uw2, uw3 = ld_shared_v4_u32(s_du_base + sm_off)
                                sc = ld_shared_f32(s_sc_sub + Uint32(r << Int32(2)))
                                (
                                    ds_val,
                                    pa_u0,
                                    pa_u1,
                                    pa_u2,
                                    pa_u3,
                                    du_u0,
                                    du_u1,
                                    du_u2,
                                    du_u3,
                                    dg_u0,
                                    dg_u1,
                                    dg_u2,
                                    dg_u3,
                                ) = _dswiglu_quad_batched(
                                    gw0,
                                    gw1,
                                    gw2,
                                    gw3,
                                    uw0,
                                    uw1,
                                    uw2,
                                    uw3,
                                    dw0,
                                    dw1,
                                    dw2,
                                    dw3,
                                    sc,
                                    neg_log2_e,
                                    one_f,
                                    self.fc1_is_compact,
                                    self.gate_softcap,
                                    self.up_softcap,
                                    self.swiglu_limit,
                                )

                            # Overwrite SMEM in-place with BF16x2 outputs before half-warp row-quant.
                            st_shared_v4_u32(s_pa_base + sm_off, pa_u0, pa_u1, pa_u2, pa_u3)
                            st_shared_v4_u32(s_dg_base + sm_off, dg_u0, dg_u1, dg_u2, dg_u3)
                            st_shared_v4_u32(s_du_base + sm_off, du_u0, du_u1, du_u2, du_u3)

                            # Warp-uniform half-warp butterfly reduction for dscore_part.
                            ds_val = ds_val + shfl_bfly_f32(ds_val, Int32(8))
                            ds_val = ds_val + shfl_bfly_f32(ds_val, Int32(4))
                            ds_val = ds_val + shfl_bfly_f32(ds_val, Int32(2))
                            ds_val = ds_val + shfl_bfly_f32(ds_val, Int32(1))
                            if r < sub_valid:
                                if sl == Int32(0):
                                    st_global_u32(dsp_base + slot_r * Int64(4), bitcast_f32_to_i32(ds_val))

                            # Row-wise 1x128 FP8 quant for dfc1_row (uniform across all 16 lanes of half-warp).
                            qg0, qg1, eg_b = quant8_bf16_halfwarp_ue8m0_fast(
                                dg_u0, dg_u1, dg_u2, dg_u3, amax_floor=UE8M0_AMAX_FLOOR_BWD
                            )
                            qu0, qu1, eu_b = quant8_bf16_halfwarp_ue8m0_fast(
                                du_u0, du_u1, du_u2, du_u3, amax_floor=UE8M0_AMAX_FLOOR_BWD
                            )
                            st_global_cs_v2_u32(rq_base + pad_r * two_i64 + c_lane, qg0, qg1)
                            st_global_cs_v2_u32(rq_base + pad_r * two_i64 + i64 + c_lane, qu0, qu1)
                            if sl == Int32(0):
                                st_global_u8(rs_base + (g_kp * t_pad64 + pad_r) * Int64(4) + g_sb, eg_b)
                                st_global_u8(rs_base + (u_kp * t_pad64 + pad_r) * Int64(4) + u_sb, eu_b)

                            step = step + Int32(1)

                        cute.arch.barrier()

                        # 2. 192 threads reduce all 3x128 columns in parallel via BF16x2 SIMD (16x8 unrolled).
                        if tidx < Int32(192):
                            which = tidx >> Int32(6)   # 0=dg, 1=du, 2=pa
                            col_u32 = tidx & Int32(63)
                            src_sm = s_dg_base
                            inv_sm = s_inv_dg
                            if which == Int32(1):
                                src_sm = s_du_base
                                inv_sm = s_inv_du
                            if which == Int32(2):
                                src_sm = s_pa_base
                                inv_sm = s_inv_pa
                            col_b = Uint32(col_u32 << Int32(2))
                            cur_m = Uint32(0)
                            r_i = Int32(0)
                            while r_i < Int32(128):
                                w0 = ld_shared_u32(src_sm + Uint32(r_i << Int32(8)) + col_b)
                                w1 = ld_shared_u32(src_sm + Uint32((r_i + Int32(1)) << Int32(8)) + col_b)
                                w2 = ld_shared_u32(src_sm + Uint32((r_i + Int32(2)) << Int32(8)) + col_b)
                                w3 = ld_shared_u32(src_sm + Uint32((r_i + Int32(3)) << Int32(8)) + col_b)
                                w4 = ld_shared_u32(src_sm + Uint32((r_i + Int32(4)) << Int32(8)) + col_b)
                                w5 = ld_shared_u32(src_sm + Uint32((r_i + Int32(5)) << Int32(8)) + col_b)
                                w6 = ld_shared_u32(src_sm + Uint32((r_i + Int32(6)) << Int32(8)) + col_b)
                                w7 = ld_shared_u32(src_sm + Uint32((r_i + Int32(7)) << Int32(8)) + col_b)
                                cur_m = bf16x16_max_bf16x2(w0, w1, w2, w3, w4, w5, w6, w7, cur_m)
                                r_i = r_i + Int32(8)
                            mx0, mx1 = unpack_bf16x2(cur_m)
                            inv0, exp0 = fp8_ue8m0_from_amax_f32(mx0, amax_floor=UE8M0_AMAX_FLOOR_BWD)
                            inv1, exp1 = fp8_ue8m0_from_amax_f32(mx1, amax_floor=UE8M0_AMAX_FLOOR_BWD)
                            st_shared_f32(inv_sm + Uint32(col_u32 << Int32(3)), inv0)
                            st_shared_f32(inv_sm + Uint32((col_u32 << Int32(3)) + Int32(4)), inv1)
                            sub_sh = Uint32(sub << Int32(3))
                            packed_sf0 = packed_sf0 | (exp0 << sub_sh)
                            packed_sf1 = packed_sf1 | (exp1 << sub_sh)

                        cute.arch.barrier()

                        # 3. Quantize dfc1_col (gate, up) and postact_col sequentially (only 8 inv_sc regs live).
                        inv_off = Uint32(sl << Int32(5))

                        # 3a. dfc1_col gate
                        i0, i1, i2, i3 = ld_shared_v4_f32(s_inv_dg + inv_off)
                        i4, i5, i6, i7 = ld_shared_v4_f32(s_inv_dg + inv_off + Uint32(16))
                        step = Int32(0)
                        while step < Int32(8):
                            r = hw + (step << Int32(4))
                            pad_r = Int64(padded_row_base + sub_off + r)
                            sm_off = Uint32((r << Int32(8)) + (sl << Int32(4)))
                            w0, w1, w2, w3 = ld_shared_v4_u32(s_dg_base + sm_off)
                            f0, f1 = unpack_bf16x2(w0)
                            f2, f3 = unpack_bf16x2(w1)
                            f4, f5 = unpack_bf16x2(w2)
                            f6, f7 = unpack_bf16x2(w3)
                            st_global_cs_v2_u32(
                                cq_base + pad_r * two_i64 + c_lane,
                                cvt_f32x4_to_e4m3x4(f0 * i0, f1 * i1, f2 * i2, f3 * i3),
                                cvt_f32x4_to_e4m3x4(f4 * i4, f5 * i5, f6 * i6, f7 * i7),
                            )
                            step = step + Int32(1)

                        # 3b. dfc1_col up
                        i0, i1, i2, i3 = ld_shared_v4_f32(s_inv_du + inv_off)
                        i4, i5, i6, i7 = ld_shared_v4_f32(s_inv_du + inv_off + Uint32(16))
                        step = Int32(0)
                        while step < Int32(8):
                            r = hw + (step << Int32(4))
                            pad_r = Int64(padded_row_base + sub_off + r)
                            sm_off = Uint32((r << Int32(8)) + (sl << Int32(4)))
                            w0, w1, w2, w3 = ld_shared_v4_u32(s_du_base + sm_off)
                            f0, f1 = unpack_bf16x2(w0)
                            f2, f3 = unpack_bf16x2(w1)
                            f4, f5 = unpack_bf16x2(w2)
                            f6, f7 = unpack_bf16x2(w3)
                            st_global_cs_v2_u32(
                                cq_base + pad_r * two_i64 + i64 + c_lane,
                                cvt_f32x4_to_e4m3x4(f0 * i0, f1 * i1, f2 * i2, f3 * i3),
                                cvt_f32x4_to_e4m3x4(f4 * i4, f5 * i5, f6 * i6, f7 * i7),
                            )
                            step = step + Int32(1)

                        # 3c. postact_col
                        i0, i1, i2, i3 = ld_shared_v4_f32(s_inv_pa + inv_off)
                        i4, i5, i6, i7 = ld_shared_v4_f32(s_inv_pa + inv_off + Uint32(16))
                        step = Int32(0)
                        while step < Int32(8):
                            r = hw + (step << Int32(4))
                            pad_r = Int64(padded_row_base + sub_off + r)
                            sm_off = Uint32((r << Int32(8)) + (sl << Int32(4)))
                            w0, w1, w2, w3 = ld_shared_v4_u32(s_pa_base + sm_off)
                            f0, f1 = unpack_bf16x2(w0)
                            f2, f3 = unpack_bf16x2(w1)
                            f4, f5 = unpack_bf16x2(w2)
                            f6, f7 = unpack_bf16x2(w3)
                            st_global_cs_v2_u32(
                                pq_base + pad_r * i64 + c_lane,
                                cvt_f32x4_to_e4m3x4(f0 * i0, f1 * i1, f2 * i2, f3 * i3),
                                cvt_f32x4_to_e4m3x4(f4 * i4, f5 * i5, f6 * i6, f7 * i7),
                            )
                            step = step + Int32(1)
                        cute.arch.barrier()
                    sub = sub + Int32(1)

                # 4. Write packed INT32 K-grouped UE8M0 scales.
                if tidx < Int32(192):
                    which = tidx >> Int32(6)
                    col_pair = Int64((tidx & Int32(63)) << Int32(1))
                    if which == Int32(0):
                        sf_addr = cs_base + (p64 * two_i64 + c_base + col_pair) * Int64(4)
                        st_global_cs_u32(sf_addr, packed_sf0)
                        st_global_cs_u32(sf_addr + Int64(4), packed_sf1)
                    elif which == Int32(1):
                        sf_addr = cs_base + (p64 * two_i64 + i64 + c_base + col_pair) * Int64(4)
                        st_global_cs_u32(sf_addr, packed_sf0)
                        st_global_cs_u32(sf_addr + Int64(4), packed_sf1)
                    else:
                        sf_addr = ps_base + (p64 * i64 + c_base + col_pair) * Int64(4)
                        st_global_cs_u32(sf_addr, packed_sf0)
                        st_global_cs_u32(sf_addr + Int64(4), packed_sf1)

            cute.arch.griddepcontrol_launch_dependents()

    _CUTE_BWD_CLASSES = (
        _Sm100GatherRowQuantCute,
        _Sm100GatherColQuantCute,
        _Sm100DswigluDualQuantCute,
    )
    return _CUTE_BWD_CLASSES


def _get_cute_row_quant_runner(src_mode: int) -> Any:
    runner = _CUTE_ROW_QUANT_RUNNERS.get(src_mode)
    if runner is not None:
        return runner
    with _CUTE_BWD_LOCK:
        runner = _CUTE_ROW_QUANT_RUNNERS.get(src_mode)
        if runner is not None:
            return runner

        def _build() -> Any:
            import cutlass
            import cutlass.cute as cute

            row_cls, _, _ = _build_cute_bwd_classes()
            s0, s1, s2, s3, s4 = [cute.sym_int64() for _ in range(5)]
            src_ty = cutlass.BFloat16 if src_mode == 0 else cutlass.Uint8
            mSrc = cute.runtime.make_fake_tensor(src_ty, (s0,), stride=(1,), assumed_align=16)
            mRows = cute.runtime.make_fake_tensor(cutlass.Int32, (s1,), stride=(1,), assumed_align=16)
            mBlockMeta = cute.runtime.make_fake_tensor(cutlass.Int32, (s2,), stride=(1,), assumed_align=16)
            mOutQ = cute.runtime.make_fake_tensor(cutlass.Float8E4M3FN, (s3,), stride=(1,), assumed_align=16)
            mOutS = cute.runtime.make_fake_tensor(cutlass.Int32, (s4,), stride=(1,), assumed_align=16)
            stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
            return cute.compile(
                row_cls(src_mode),
                mSrc,
                mRows,
                mBlockMeta,
                mOutQ,
                mOutS,
                cutlass.Int32(0),
                cutlass.Int32(0),
                cutlass.Int32(0),
                cutlass.Int32(0),
                stream,
                options="--enable-tvm-ffi",
            )

        common_dir = Path(__file__).resolve().parents[1]
        runner = load_or_compile_cute_aot(
            key_parts=("sm100_fp8_moe_bwd_gather_row_quant_v2", int(src_mode)),
            source_files=(Path(__file__), common_dir / "cute_ptx_mem.py", common_dir / "cute_ptx_math.py"),
            compile_options="--enable-tvm-ffi",
            cuda_arch="sm_100a",
            enable_tvm_ffi=True,
            build_fn=_build,
        )
        _CUTE_ROW_QUANT_RUNNERS[src_mode] = runner
        return runner


def _get_cute_col_quant_runner(src_mode: int) -> Any:
    runner = _CUTE_COL_QUANT_RUNNERS.get(src_mode)
    if runner is not None:
        return runner
    with _CUTE_BWD_LOCK:
        runner = _CUTE_COL_QUANT_RUNNERS.get(src_mode)
        if runner is not None:
            return runner

        def _build() -> Any:
            import cutlass
            import cutlass.cute as cute

            _, col_cls, _ = _build_cute_bwd_classes()
            s0, s1, s2, s3, s4 = [cute.sym_int64() for _ in range(5)]
            src_ty = cutlass.BFloat16 if src_mode == 0 else cutlass.Uint8
            mSrc = cute.runtime.make_fake_tensor(src_ty, (s0,), stride=(1,), assumed_align=16)
            mRows = cute.runtime.make_fake_tensor(cutlass.Int32, (s1,), stride=(1,), assumed_align=16)
            mSfMeta = cute.runtime.make_fake_tensor(cutlass.Int32, (s2,), stride=(1,), assumed_align=16)
            mOutQ = cute.runtime.make_fake_tensor(cutlass.Float8E4M3FN, (s3,), stride=(1,), assumed_align=16)
            mOutS = cute.runtime.make_fake_tensor(cutlass.Int32, (s4,), stride=(1,), assumed_align=16)
            stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
            return cute.compile(
                col_cls(src_mode),
                mSrc,
                mRows,
                mSfMeta,
                mOutQ,
                mOutS,
                cutlass.Int32(0),
                cutlass.Int32(0),
                cutlass.Int32(0),
                stream,
                options="--enable-tvm-ffi",
            )

        common_dir = Path(__file__).resolve().parents[1]
        runner = load_or_compile_cute_aot(
            key_parts=("sm100_fp8_moe_bwd_gather_col_quant_v7", int(src_mode)),
            source_files=(Path(__file__), common_dir / "cute_ptx_mem.py", common_dir / "cute_ptx_math.py"),
            compile_options="--enable-tvm-ffi",
            cuda_arch="sm_100a",
            enable_tvm_ffi=True,
            build_fn=_build,
        )
        _CUTE_COL_QUANT_RUNNERS[src_mode] = runner
        return runner


def _get_cute_dswiglu_runner(
    fc1_is_compact: bool,
    gate_softcap: float = 0.0,
    up_softcap: float = 0.0,
    swiglu_limit: float = 0.0,
) -> Any:
    gc = float(gate_softcap)
    uc = float(up_softcap)
    lim = float(swiglu_limit)
    key = (bool(fc1_is_compact), gc, uc, lim)
    runner = _CUTE_DSWIGLU_RUNNERS.get(key)
    if runner is not None:
        return runner
    with _CUTE_BWD_LOCK:
        runner = _CUTE_DSWIGLU_RUNNERS.get(key)
        if runner is not None:
            return runner

        def _build() -> Any:
            import cutlass
            import cutlass.cute as cute

            _, _, dsw_cls = _build_cute_bwd_classes()
            syms = [cute.sym_int64() for _ in range(11)]
            mFc1 = cute.runtime.make_fake_tensor(cutlass.BFloat16, (syms[0],), stride=(1,), assumed_align=16)
            mDAct = cute.runtime.make_fake_tensor(cutlass.BFloat16, (syms[1],), stride=(1,), assumed_align=16)
            mScores = cute.runtime.make_fake_tensor(cutlass.Float32, (syms[2],), stride=(1,), assumed_align=16)
            mSfMeta = cute.runtime.make_fake_tensor(cutlass.Int32, (syms[3],), stride=(1,), assumed_align=16)
            mDfc1RowQ = cute.runtime.make_fake_tensor(cutlass.Float8E4M3FN, (syms[4],), stride=(1,), assumed_align=16)
            mDfc1RowS = cute.runtime.make_fake_tensor(cutlass.Uint8, (syms[5],), stride=(1,), assumed_align=16)
            mDfc1ColQ = cute.runtime.make_fake_tensor(cutlass.Float8E4M3FN, (syms[6],), stride=(1,), assumed_align=16)
            mDfc1ColS = cute.runtime.make_fake_tensor(cutlass.Int32, (syms[7],), stride=(1,), assumed_align=16)
            mPaColQ = cute.runtime.make_fake_tensor(cutlass.Float8E4M3FN, (syms[8],), stride=(1,), assumed_align=16)
            mPaColS = cute.runtime.make_fake_tensor(cutlass.Int32, (syms[9],), stride=(1,), assumed_align=16)
            mDScorePart = cute.runtime.make_fake_tensor(cutlass.Float32, (syms[10],), stride=(1,), assumed_align=16)
            stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
            return cute.compile(
                dsw_cls(bool(fc1_is_compact), gc, uc, lim),
                mFc1,
                mDAct,
                mScores,
                mSfMeta,
                mDfc1RowQ,
                mDfc1RowS,
                mDfc1ColQ,
                mDfc1ColS,
                mPaColQ,
                mPaColS,
                mDScorePart,
                cutlass.Int32(0),
                cutlass.Int32(0),
                cutlass.Int32(0),
                cutlass.Int32(0),
                stream,
                options="--enable-tvm-ffi",
            )

        common_dir = Path(__file__).resolve().parents[1]
        use_situ = bool(gc > 0.0 or uc > 0.0)
        if use_situ:
            aot_key: tuple[Any, ...] = (
                "sm100_fp8_moe_bwd_dsitu_dual_quant_v2",
                bool(fc1_is_compact),
                f"{gc:.8g}",
                f"{uc:.8g}",
            )
        elif lim > 0.0:
            aot_key = (
                "sm100_fp8_moe_bwd_dswiglu_limit_dual_quant_v2",
                bool(fc1_is_compact),
                f"{lim:.8g}",
            )
        else:
            aot_key = ("sm100_fp8_moe_bwd_dswiglu_dual_quant_v7", bool(fc1_is_compact))
        runner = load_or_compile_cute_aot(
            key_parts=aot_key,
            source_files=(Path(__file__), common_dir / "cute_ptx_mem.py", common_dir / "cute_ptx_math.py"),
            compile_options="--enable-tvm-ffi",
            cuda_arch="sm_100a",
            enable_tvm_ffi=True,
            build_fn=_build,
        )
        _CUTE_DSWIGLU_RUNNERS[key] = runner
        return runner


# ---------------------------------------------------------------------------
# Internal layout + input normalization helpers
# ---------------------------------------------------------------------------


def _build_zero_sync_layout(
    cu: torch.Tensor,
    n_slot_buf: int,
    num_experts: int,
    *,
    need_slot_to_pad: bool,
    t_pad_cap_override: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, int, int]:
    """Build GPU-only 128-aligned layout and K-grouped SF metadata with ZERO host sync."""
    dev = cu.device
    max_active_experts = min(num_experts, max(n_slot_buf, 0))
    if t_pad_cap_override is not None:
        t_pad_cap = _align_up(max(0, int(t_pad_cap_override)), 128)
        num_blocks_cap = t_pad_cap >> 7
        eff_experts = min(max_active_experts, num_blocks_cap)
        sf_cap = ((num_blocks_cap + 3) >> 2) + eff_experts + (1 if num_blocks_cap > 0 else 0)
    else:
        t_pad_cap = _align_up(n_slot_buf + max_active_experts * 127, 128) if n_slot_buf > 0 else 0
        num_blocks_cap = t_pad_cap >> 7
        sf_cap = ((num_blocks_cap + 3) >> 2) + max_active_experts + (1 if num_blocks_cap > 0 else 0)

    meta = torch.empty((5 * num_experts + 2,), dtype=torch.int32, device=dev)
    e_pow2 = max(16, triton.next_power_of_2(num_experts))
    _cu_to_padded_meta_kernel[(1,)](
        cu,
        meta,
        NUM_EXPERTS=num_experts,
        E_POW2=e_pow2,
        num_warps=4 if e_pow2 <= 1024 else 8,
    )
    padded_ends = meta[num_experts : 2 * num_experts]
    expert_ends = meta[2 * num_experts : 3 * num_experts]

    log2_e = max(1, (num_experts - 1).bit_length() + 1)
    block_meta = torch.empty((num_blocks_cap, 2), dtype=torch.int32, device=dev)
    slot_to_pad = torch.empty((n_slot_buf,), dtype=torch.int32, device=dev) if need_slot_to_pad else None
    if num_blocks_cap > 0:
        _build_block_meta_and_slot_to_pad_kernel[(num_blocks_cap,)](
            cu,
            meta,
            block_meta,
            slot_to_pad if slot_to_pad is not None else block_meta,
            num_blocks_cap,
            NUM_EXPERTS=num_experts,
            LOG2_E=log2_e,
            WRITE_SLOT_TO_PAD=need_slot_to_pad,
            num_warps=4,
        )

    sf_group_meta = torch.empty((sf_cap, 3), dtype=torch.int32, device=dev)
    if sf_cap > 0:
        _build_sf_group_meta_kernel[(sf_cap,)](
            cu,
            meta,
            sf_group_meta,
            sf_cap,
            NUM_EXPERTS=num_experts,
            LOG2_E=log2_e,
            num_warps=1,
        )

    return padded_ends, expert_ends, block_meta, sf_group_meta, slot_to_pad, t_pad_cap, sf_cap


def _parse_act_source(
    src_obj: Any,
    fp8_tuple: tuple[torch.Tensor, torch.Tensor] | None,
    prequant_packed: bool,
    hidden: int,
) -> tuple[int, torch.Tensor, torch.Tensor | None, int]:
    """Normalize activation input into ``(mode, data_tensor, scale_tensor_or_None, row_stride)``."""
    if fp8_tuple is not None:
        q, s = fp8_tuple
        q_c = q if q.is_contiguous() else q.contiguous()
        return 2, q_c, s, int(q_c.stride(0))
    if isinstance(src_obj, tuple) and len(src_obj) == 2:
        q, s = src_obj
        q_c = q if q.is_contiguous() else q.contiguous()
        return 2, q_c, s, int(q_c.stride(0))
    assert isinstance(src_obj, torch.Tensor)
    if prequant_packed or src_obj.dtype is torch.uint8:
        t_c = src_obj if src_obj.is_contiguous() else src_obj.contiguous()
        return 1, t_c, None, int(t_c.stride(0))
    t_b = (
        src_obj
        if (src_obj.dtype is torch.bfloat16 and src_obj.is_contiguous())
        else src_obj.to(torch.bfloat16).contiguous()
    )
    if int(t_b.shape[1]) != hidden:
        raise ValueError(f"Expected activation hidden={hidden}, got {tuple(t_b.shape)}")
    return 0, t_b, None, int(t_b.stride(0))


def _run_dswiglu_step(
    fc1: torch.Tensor,
    d_act: torch.Tensor,
    sorted_scores: torch.Tensor,
    cu: torch.Tensor,
    sf_group_meta: torch.Tensor,
    t_pad_cap: int,
    sf_cap: int,
    n_slot_buf: int,
    num_experts: int,
    inter: int,
    *,
    fc1_is_compact: bool,
    need_dfc1_row: bool,
    need_dfc1_col: bool,
    need_postact_col: bool,
    need_dscore: bool,
    gate_softcap: float = 0.0,
    up_softcap: float = 0.0,
    swiglu_limit: float = 0.0,
) -> tuple[
    tuple[torch.Tensor, torch.Tensor] | None,
    tuple[torch.Tensor, torch.Tensor] | None,
    tuple[torch.Tensor, torch.Tensor] | None,
    torch.Tensor | None,
]:
    dev = d_act.device
    two_i = 2 * inter

    if need_dfc1_row:
        dfc1_row_q = torch.empty((t_pad_cap, two_i), dtype=torch.float8_e4m3fn, device=dev)
        s_cols_2i = (two_i + 511) >> 9
        # Zero-init only if trailing bytes in the last INT32 scale word are unused (2I % 512 != 0).
        if (two_i & 511) != 0:
            dfc1_row_s = torch.zeros((s_cols_2i, t_pad_cap), dtype=torch.int32, device=dev).transpose(0, 1)
        else:
            dfc1_row_s = torch.empty_strided((t_pad_cap, s_cols_2i), (1, t_pad_cap), dtype=torch.int32, device=dev)
        # Direct uint8 view over the exact MN-major storage without copy:
        dfc1_row_s_flat_u8 = torch.empty(0, dtype=torch.uint8, device=dev).set_(
            dfc1_row_s.untyped_storage(),
            dfc1_row_s.storage_offset() * 4,
            (s_cols_2i * t_pad_cap * 4,),
        )
    else:
        dfc1_row_q = None
        dfc1_row_s = None
        dfc1_row_s_flat_u8 = get_dummy_out_buf(dev, torch.uint8)

    if need_dfc1_col:
        dfc1_col_q = torch.empty((t_pad_cap, two_i), dtype=torch.float8_e4m3fn, device=dev)
        dfc1_col_s = torch.empty((sf_cap, two_i), dtype=torch.int32, device=dev)
    else:
        dfc1_col_q = None
        dfc1_col_s = None

    if need_postact_col:
        postact_col_q = torch.empty((t_pad_cap, inter), dtype=torch.float8_e4m3fn, device=dev)
        postact_col_s = torch.empty((sf_cap, inter), dtype=torch.int32, device=dev)
    else:
        postact_col_q = None
        postact_col_s = None

    n_chunks = inter // 128
    dscore_part = torch.empty((n_chunks, n_slot_buf), dtype=torch.float32, device=dev) if need_dscore else None

    if sf_cap > 0 and n_slot_buf > 0:
        if (
            need_dfc1_row
            and need_dfc1_col
            and need_postact_col
            and need_dscore
            and fc1.dtype is torch.bfloat16
            and d_act.dtype is torch.bfloat16
            and (inter & 127) == 0
            and (fc1.data_ptr() & 15) == 0
            and (d_act.data_ptr() & 15) == 0
            and is_sm100(dev)
        ):
            assert (
                dfc1_row_q is not None
                and dfc1_col_q is not None
                and dfc1_col_s is not None
                and postact_col_q is not None
                and postact_col_s is not None
                and dscore_part is not None
            )
            runner = _get_cute_dswiglu_runner(
                fc1_is_compact,
                gate_softcap=gate_softcap,
                up_softcap=up_softcap,
                swiglu_limit=swiglu_limit,
            )
            runner(
                fc1.view(-1),
                d_act.view(-1),
                sorted_scores.view(-1),
                sf_group_meta.view(-1),
                dfc1_row_q.view(-1),
                dfc1_row_s_flat_u8,
                dfc1_col_q.view(-1),
                dfc1_col_s.view(-1),
                postact_col_q.view(-1),
                postact_col_s.view(-1),
                dscore_part.view(-1),
                sf_cap,
                t_pad_cap,
                n_slot_buf,
                inter,
            )
        else:
            dummy_q = get_dummy_out_buf(dev, torch.float8_e4m3fn)
            dummy_i32 = get_dummy_out_buf(dev, torch.int32)
            dummy_f32 = get_dummy_out_buf(dev, torch.float32)
            _dswiglu_dual_quant_kgrouped_kernel[(sf_cap, n_chunks)](
                fc1,
                d_act,
                sorted_scores,
                sf_group_meta,
                dfc1_row_q if dfc1_row_q is not None else dummy_q,
                dfc1_row_s_flat_u8,
                dfc1_col_q if dfc1_col_q is not None else dummy_q,
                dfc1_col_s if dfc1_col_s is not None else dummy_i32,
                postact_col_q if postact_col_q is not None else dummy_q,
                postact_col_s if postact_col_s is not None else dummy_i32,
                dscore_part if dscore_part is not None else dummy_f32,
                t_pad_cap,
                n_slot_buf,
                I=inter,
                FC1_IS_COMPACT=fc1_is_compact,
                NEED_DFC1_ROW=need_dfc1_row,
                NEED_DFC1_COL=need_dfc1_col,
                NEED_POSTACT_COL=need_postact_col,
                NEED_DSCORE=need_dscore,
                BM_STRIP=16,
                GATE_SOFTCAP=float(gate_softcap),
                UP_SOFTCAP=float(up_softcap),
                SWIGLU_LIMIT=float(swiglu_limit),
                num_warps=4,
            )

    dscore_sorted = None
    if need_dscore:
        dscore_sorted = torch.empty((n_slot_buf,), dtype=torch.float32, device=dev)
        if n_slot_buf > 0:
            assert dscore_part is not None
            block_s = 256
            _reduce_dscore_partials_kernel[(triton.cdiv(n_slot_buf, block_s),)](
                dscore_part,
                cu,
                dscore_sorted,
                n_slot_buf,
                NUM_EXPERTS=num_experts,
                N_CHUNKS=n_chunks,
                BLOCK_S=block_s,
                num_warps=4,
            )
        del dscore_part

    return (
        (dfc1_row_q, dfc1_row_s) if (dfc1_row_q is not None and dfc1_row_s is not None) else None,
        (dfc1_col_q, dfc1_col_s) if (dfc1_col_q is not None and dfc1_col_s is not None) else None,
        (postact_col_q, postact_col_s) if (postact_col_q is not None and postact_col_s is not None) else None,
        dscore_sorted,
    )


@triton.jit
def _fast_zero_u64_kernel(Ptr, N_u64, BLOCK: tl.constexpr):
    """High-bandwidth 64-bit vectorized zeroing (~7 TB/s on B200 vs ~3 TB/s PyTorch FillFunctor)."""
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    n64 = N_u64 + tl.zeros((), dtype=tl.int64)
    tl.store(Ptr + offs, tl.zeros([BLOCK], dtype=tl.int64), mask=offs < n64)


def _fast_zero_tensor(t: torch.Tensor) -> None:
    """Zero a contiguous CUDA tensor at peak HBM bandwidth."""
    nbytes = t.numel() * t.element_size()
    if nbytes == 0:
        return
    if t.is_cuda and t.is_contiguous() and (nbytes & 7) == 0 and (t.data_ptr() & 7) == 0:
        n_u64 = nbytes >> 3
        block = 1024
        u64_view = torch.empty(0, dtype=torch.int64, device=t.device).set_(
            t.untyped_storage(), t.storage_offset() * t.element_size() // 8, (n_u64,)
        )
        _fast_zero_u64_kernel[(triton.cdiv(n_u64, block),)](u64_view, n_u64, BLOCK=block, num_warps=8)
        return
    t.zero_()


def _run_k_grouped_wgrad(
    qa: torch.Tensor,
    sa: torch.Tensor,
    qb: torch.Tensor,
    sb: torch.Tensor,
    psum_i32: torch.Tensor,
    shape: tuple[int, int, int],
    dtype: torch.dtype,
    acc: torch.Tensor | None,
    overwrite_acc: bool,
    dg_k_grouped: Any,
) -> torch.Tensor:
    dev = qa.device
    if acc is not None:
        if acc.is_contiguous():
            if overwrite_acc:
                _fast_zero_tensor(acc)
            dg_k_grouped(
                (qa, sa),
                (qb, sb),
                acc,
                None,
                psum_i32,
                c=acc,
                recipe=(1, 1, 128),
                compiled_dims="mn",
                use_psum_layout=True,
            )
            return acc
        tmp = torch.empty(shape, dtype=acc.dtype, device=dev)
        _fast_zero_tensor(tmp)
        dg_k_grouped(
            (qa, sa),
            (qb, sb),
            tmp,
            None,
            psum_i32,
            c=tmp,
            recipe=(1, 1, 128),
            compiled_dims="mn",
            use_psum_layout=True,
        )
        if overwrite_acc:
            acc.copy_(tmp)
        else:
            acc.add_(tmp)
        del tmp
        return acc

    out = torch.empty(shape, dtype=dtype, device=dev)
    _fast_zero_tensor(out)
    dg_k_grouped(
        (qa, sa),
        (qb, sb),
        out,
        None,
        psum_i32,
        c=out,
        recipe=(1, 1, 128),
        compiled_dims="mn",
        use_psum_layout=True,
    )
    return out


# ---------------------------------------------------------------------------
# Public Entry Point 1: Deduplicated EP Streaming FP8 MoE Backward
# ---------------------------------------------------------------------------


def _overlap_x_col_max_bytes(
    device: torch.device | None = None,
    *,
    total_memory_bytes: int | None = None,
) -> int:
    """Return deterministic, rank-invariant HBM byte budget for ``overlap_x_col_before_dy``.

    Allocates up to ``1/32`` (``3.125%``) of device total HBM (``~5.57 GiB`` on 178.35 GiB
    B200, ``~4.41 GiB`` on 141 GiB H200, ``~2.50 GiB`` on 80 GiB H100) for pre-quantized FP8
    ``x_col_pre`` overlapped ahead of ``dy_uniq`` arrival.
    """
    hbm_bytes = total_memory_bytes
    if hbm_bytes is None and device is not None and device.type == "cuda" and torch.cuda.is_available():
        hbm_bytes = int(torch.cuda.get_device_properties(device).total_memory)
    if hbm_bytes is None or int(hbm_bytes) <= 0:
        return 0
    return int(hbm_bytes) // 32


@torch.no_grad()
def sm100_fp8_moe_backward_dedup(
    x_uniq_box: list[Any],
    dy_uniq_box: list[Any],
    w13: Any,
    w2: Any,
    cu: torch.Tensor,
    rows: torch.Tensor,
    inverse: torch.Tensor,
    sorted_scores: torch.Tensor,
    tok_bounds: torch.Tensor,
    recv_totals: torch.Tensor,
    *,
    n_recv_tok_buf: int,
    n_recv_slot_buf: int,
    ep_size: int,
    top_k: int,
    needs: tuple[bool, bool, bool, bool],
    dw13_acc: torch.Tensor | None,
    dw2_acc: torch.Tensor | None,
    overwrite_acc: bool,
    dw13_dtype: torch.dtype,
    dw2_dtype: torch.dtype,
    wait_before_epi_ev: torch.cuda.Event | None = None,
    on_dscore_ready: Callable[[torch.Tensor], None] | None = None,
    on_dx_ready: Callable[[torch.Tensor], None] | None = None,
    hidden: int | None = None,
    x_uniq_prequant_packed: bool = False,
    dy_uniq_prequant_packed: bool = False,
    x_uniq_fp8: tuple[torch.Tensor, torch.Tensor] | None = None,
    dy_uniq_fp8: tuple[torch.Tensor, torch.Tensor] | None = None,
    overlap_dg_sms: int = 0,
    overlap_dg_dw13_sms: int = 0,
    dx_dtype: torch.dtype = torch.bfloat16,
    use_ue8m0: bool = True,
    precomputed_fc1_box: list[torch.Tensor | None] | None = None,
    t_pad_cap_override: int | None = None,
    wt_cache: list[Any] | None = None,
    overlap_dg_dact_sms: int = 0,
    overlap_x_col_before_dy: bool = False,
    gate_softcap: float = 0.0,
    up_softcap: float = 0.0,
    swiglu_limit: float = 0.0,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Zero-host-sync SM100 FP8 W8A8 MoE backward drop-in for ``_stream_local_moe_backward_dedup``."""
    lim = float(swiglu_limit)
    if not math.isfinite(lim) or lim < 0.0 or (lim > 0.0 and (float(gate_softcap) > 0.0 or float(up_softcap) > 0.0)):
        raise ValueError(
            f"sm100_fp8_moe_backward_dedup: invalid swiglu_limit={swiglu_limit!r} with softcaps "
            f"({gate_softcap}, {up_softcap})"
        )
    if not use_ue8m0:
        raise ValueError("SM100 FP8 MoE backward requires UE8M0 hardware scales (use_ue8m0=True)")
    w13_shape, dev = _infer_weight_shape_and_device(w13)
    w2_shape, _ = _infer_weight_shape_and_device(w2)
    if not is_sm100(dev):
        raise RuntimeError("sm100_fp8_moe_backward_dedup requires NVIDIA B200/SM100")

    local_experts, two_i, h_w13 = w13_shape
    inter = int(w2_shape[2])
    h_dim = int(hidden) if hidden is not None else h_w13
    if h_dim != h_w13 or w2_shape != (local_experts, h_dim, inter) or two_i != 2 * inter:
        raise ValueError(f"Incompatible shapes: H={h_dim}, w13={w13_shape}, w2={w2_shape}")
    if (h_dim % FP8_BLOCK_SIZE) != 0 or (inter % FP8_BLOCK_SIZE) != 0:
        raise ValueError(f"SM100 FP8 MoE backward requires H and I multiples of 128, got H={h_dim}, I={inter}")

    if not any(needs):
        x_uniq_box[0] = None
        dy_uniq_box[0] = None
        if precomputed_fc1_box is not None:
            precomputed_fc1_box[0] = None
        return None, dw13_acc, dw2_acc, None

    dev_idx = dev.index
    need_dev_ctx = dev_idx is not None and dev_idx != torch.cuda.current_device()
    dev_ctx = torch.cuda.device(dev) if need_dev_ctx else contextlib.nullcontext()

    with dev_ctx:
        # Handle zero-capacity or zero-active-row waves cleanly without touching DeepGEMM.
        zero_work = (n_recv_slot_buf == 0) or (
            t_pad_cap_override is not None and int(t_pad_cap_override) == 0
        )
        if zero_work:
            if wait_before_epi_ev is not None:
                torch.cuda.current_stream(dev).wait_event(wait_before_epi_ev)
            dscore_sorted = (
                torch.zeros((n_recv_slot_buf,), dtype=torch.float32, device=dev) if needs[3] else None
            )
            if dscore_sorted is not None and on_dscore_ready is not None:
                on_dscore_ready(dscore_sorted)
                dscore_sorted = None
            dw2_out = dw2_acc
            if needs[2]:
                if dw2_out is None:
                    dw2_out = torch.zeros((local_experts, h_dim, inter), dtype=dw2_dtype, device=dev)
                elif overwrite_acc:
                    dw2_out.zero_()
            dw13_out = dw13_acc
            if needs[1]:
                if dw13_out is None:
                    dw13_out = torch.zeros((local_experts, two_i, h_dim), dtype=dw13_dtype, device=dev)
                elif overwrite_acc:
                    dw13_out.zero_()
            dx_uniq = torch.zeros((n_recv_tok_buf, h_dim), dtype=dx_dtype, device=dev) if needs[0] else None
            if dx_uniq is not None and on_dx_ready is not None:
                on_dx_ready(dx_uniq)
                dx_uniq = None
            dy_uniq_box[0] = None
            x_uniq_box[0] = None
            if precomputed_fc1_box is not None:
                precomputed_fc1_box[0] = None
            return dx_uniq, dw13_out, dw2_out, dscore_sorted

        x_info = _parse_act_source(x_uniq_box[0], x_uniq_fp8, x_uniq_prequant_packed, h_dim)

        (
            dg_m_grouped,
            dg_k_grouped,
            dg_get_align,
            dg_set_align,
            dg_get_pdl,
            dg_set_pdl,
            dg_get_num_sms,
            dg_set_num_sms,
        ) = _get_dg_bwd_api()

        prev_align = dg_get_align()
        prev_pdl = dg_get_pdl()
        prev_sms = dg_get_num_sms()
        if prev_align != FP8_BLOCK_SIZE:
            dg_set_align(FP8_BLOCK_SIZE)
        if not prev_pdl:
            dg_set_pdl(True)

        try:
            # Step A: Zero-host-sync 128-aligned layout & K-grouped SF metadata.
            padded_ends, expert_ends, block_meta, sf_group_meta, slot_to_pad, t_pad_cap, sf_cap = (
                _build_zero_sync_layout(
                    cu,
                    n_recv_slot_buf,
                    local_experts,
                    need_slot_to_pad=needs[0],
                    t_pad_cap_override=t_pad_cap_override,
                )
            )
            eff_slots = min(n_recv_slot_buf, t_pad_cap) if t_pad_cap > 0 else n_recv_slot_buf
            exp_m = max(FP8_BLOCK_SIZE, eff_slots // max(local_experts, 1))

            # Step B: Reuse forward 128-aligned fc1 when provided (eliminates 3rd fc1 GEMM + x_row_quant!),
            # overlapping w2_t/w13_t transpose + optional Wave-0 x_col_quant directly behind P2P_dy[0]!
            pre_fc1 = precomputed_fc1_box[0] if precomputed_fc1_box is not None else None
            w2_t_pair: tuple[torch.Tensor, torch.Tensor] | None = (
                wt_cache[0] if (wt_cache is not None and wt_cache[0] is not None) else None
            )
            w13_t_pair: tuple[torch.Tensor, torch.Tensor] | None = (
                wt_cache[1] if (wt_cache is not None and wt_cache[1] is not None) else None
            )
            x_col_pre: tuple[torch.Tensor, torch.Tensor] | None = None
            if pre_fc1 is not None:
                if (
                    pre_fc1.dtype is not torch.bfloat16
                    or pre_fc1.ndim != 2
                    or int(pre_fc1.shape[1]) != two_i
                    or int(pre_fc1.shape[0]) < t_pad_cap
                    or not pre_fc1.is_contiguous()
                ):
                    raise ValueError(
                        f"Invalid precomputed_fc1 shape/dtype {tuple(pre_fc1.shape)} {pre_fc1.dtype} "
                        f"for t_pad_cap={t_pad_cap}, 2I={two_i}"
                    )
                fc1 = pre_fc1 if int(pre_fc1.shape[0]) == t_pad_cap else pre_fc1[:t_pad_cap]
                del pre_fc1
                # Hide weight transposes behind P2P_dy on comm_stream while waiting for dy_uniq!
                if w2_t_pair is None:
                    w2_t_pair = _prepare_weight_transposed(w2, use_ue8m0=True)
                    if wt_cache is not None:
                        wt_cache[0] = w2_t_pair
                if needs[0] and w13_t_pair is None:
                    w13_t_pair = _prepare_weight_transposed(w13, use_ue8m0=True)
                    if wt_cache is not None:
                        wt_cache[1] = w13_t_pair
                if not needs[1]:
                    x_uniq_box[0] = None
                    del x_info
                    x_info = None  # type: ignore[assignment]
                elif overlap_x_col_before_dy and wait_before_epi_ev is not None:
                    x_col_bytes = int(t_pad_cap) * int(h_dim)
                    x_col_cap_bytes = _overlap_x_col_max_bytes(dev)
                    if x_col_bytes <= x_col_cap_bytes:
                        x_col_pre = _gather_col_quant(
                            x_info, rows, sf_group_meta, t_pad_cap, sf_cap, h_dim
                        )
                        x_uniq_box[0] = None
                        del x_info
                        x_info = None  # type: ignore[assignment]
                    else:
                        record_degradation(
                            "fp8_moe_bwd",
                            "overlap_x_col_disabled",
                            (
                                f"FP8 MoE backward overlap_x_col_before_dy disabled by HBM cap: "
                                f"x_col_bytes={x_col_bytes / (1024 ** 3):.2f} GiB > "
                                f"cap={x_col_cap_bytes / (1024 ** 3):.2f} GiB "
                                f"(t_pad_cap={t_pad_cap}, H={h_dim}); deferring x_col_quant after dy_uniq."
                            ),
                            bucket=f"h{h_dim}",
                            severity="warning",
                            x_col_bytes=x_col_bytes,
                            x_col_cap_bytes=x_col_cap_bytes,
                            t_pad_cap=int(t_pad_cap),
                            hidden=int(h_dim),
                        )
            else:
                if overlap_dg_sms > 0 and overlap_dg_sms != prev_sms:
                    dg_set_num_sms(int(overlap_dg_sms))
                try:
                    w13_q, w13_s = _prepare_weight_normal(w13, use_ue8m0=True)
                    x_row_q, x_row_s = _gather_row_quant(x_info, rows, block_meta, t_pad_cap, h_dim)
                    fc1 = torch.empty((t_pad_cap, two_i), dtype=torch.bfloat16, device=dev)
                    dg_m_grouped(
                        (x_row_q, x_row_s),
                        (w13_q, w13_s),
                        fc1,
                        expert_ends,
                        compiled_dims="nk",
                        disable_ue8m0_cast=False,
                        use_psum_layout=True,
                        ensure_zero_padding=False,
                        expected_m_for_psum_layout=exp_m,
                    )
                    del x_row_q, x_row_s, w13_q, w13_s
                finally:
                    if overlap_dg_sms > 0 and dg_get_num_sms() != prev_sms:
                        dg_set_num_sms(prev_sms)

            # Wait for P2P_dy right before touching dy_uniq!
            if wait_before_epi_ev is not None:
                torch.cuda.current_stream(dev).wait_event(wait_before_epi_ev)

            dy_info = _parse_act_source(dy_uniq_box[0], dy_uniq_fp8, dy_uniq_prequant_packed, h_dim)

            # Step C: Gather+RowQuant dy_uniq -> d_act = dY @ W2 (via W2^T).
            if w2_t_pair is None:
                w2_t_pair = _prepare_weight_transposed(w2, use_ue8m0=True)
                if wt_cache is not None:
                    wt_cache[0] = w2_t_pair
            w2_tq, w2_ts = w2_t_pair
            dy_row_q, dy_row_s = _gather_row_quant(dy_info, rows, block_meta, t_pad_cap, h_dim)
            d_act = torch.empty((t_pad_cap, inter), dtype=torch.bfloat16, device=dev)
            if overlap_dg_dact_sms > 0 and overlap_dg_dact_sms != prev_sms:
                dg_set_num_sms(int(overlap_dg_dact_sms))
            try:
                dg_m_grouped(
                    (dy_row_q, dy_row_s),
                    (w2_tq, w2_ts),
                    d_act,
                    expert_ends,
                    compiled_dims="nk",
                    disable_ue8m0_cast=False,
                    use_psum_layout=True,
                    ensure_zero_padding=False,
                    expected_m_for_psum_layout=exp_m,
                )
            finally:
                if overlap_dg_dact_sms > 0 and dg_get_num_sms() != prev_sms:
                    dg_set_num_sms(prev_sms)
            del dy_row_q, dy_row_s, w2_tq, w2_ts
            if wt_cache is None:
                w2_t_pair = None

            # Step D: Single-pass fused dSwiGLU + dual FP8 quant + deterministic dscore.
            scores_f32 = (
                sorted_scores
                if (sorted_scores.dtype is torch.float32 and sorted_scores.is_contiguous())
                else sorted_scores.to(torch.float32).contiguous()
            )
            dfc1_row, dfc1_col, postact_col, dscore_sorted = _run_dswiglu_step(
                fc1,
                d_act,
                scores_f32,
                cu,
                sf_group_meta,
                t_pad_cap,
                sf_cap,
                n_recv_slot_buf,
                local_experts,
                inter,
                fc1_is_compact=False,
                need_dfc1_row=needs[0],
                need_dfc1_col=needs[1],
                need_postact_col=needs[2],
                need_dscore=needs[3],
                gate_softcap=gate_softcap,
                up_softcap=up_softcap,
                swiglu_limit=lim,
            )
            del fc1, d_act, scores_f32
            if precomputed_fc1_box is not None:
                precomputed_fc1_box[0] = None
            if dscore_sorted is not None and on_dscore_ready is not None:
                on_dscore_ready(dscore_sorted)
                dscore_sorted = None

            # Step E1: dw2 = dY^T @ postact_weighted via k_grouped (zero host sync).
            dw2_out = dw2_acc
            if needs[2]:
                assert postact_col is not None
                pa_q, pa_s = postact_col
                dy_col_q, dy_col_s = _gather_col_quant(
                    dy_info, rows, sf_group_meta, t_pad_cap, sf_cap, h_dim
                )
                dw2_out = _run_k_grouped_wgrad(
                    dy_col_q,
                    dy_col_s,
                    pa_q,
                    pa_s,
                    padded_ends,
                    (local_experts, h_dim, inter),
                    dw2_dtype,
                    dw2_acc,
                    overwrite_acc,
                    dg_k_grouped,
                )
                del dy_col_q, dy_col_s, pa_q, pa_s
                postact_col = None
            # Release dy_uniq immediately after dw2 before allocating dw13_out / sorted_dx.
            dy_uniq_box[0] = None
            del dy_info

            # Pre-allocate persistent dw13_out BEFORE transient sorted_dx (allocator hygiene).
            dw13_out = dw13_acc
            dw13_need_zero = False
            if needs[1]:
                if dw13_out is None:
                    dw13_out = torch.empty((local_experts, two_i, h_dim), dtype=dw13_dtype, device=dev)
                    _fast_zero_tensor(dw13_out)
                elif overwrite_acc:
                    dw13_need_zero = True

            # Step E2: dx = dfc1 @ W13 (via W13^T) -> fused padded dedup reduce -> on_dx_ready.
            dx_uniq = None
            if needs[0]:
                assert dfc1_row is not None and slot_to_pad is not None
                dfc1_rq, dfc1_rs = dfc1_row
                if w13_t_pair is None:
                    w13_t_pair = _prepare_weight_transposed(w13, use_ue8m0=True)
                    if wt_cache is not None:
                        wt_cache[1] = w13_t_pair
                w13_tq, w13_ts = w13_t_pair
                sorted_dx = torch.empty((t_pad_cap, h_dim), dtype=dx_dtype, device=dev)
                dg_m_grouped(
                    (dfc1_rq, dfc1_rs),
                    (w13_tq, w13_ts),
                    sorted_dx,
                    expert_ends,
                    compiled_dims="nk",
                    disable_ue8m0_cast=False,
                    use_psum_layout=True,
                    ensure_zero_padding=False,
                    expected_m_for_psum_layout=exp_m,
                )
                del dfc1_rq, dfc1_rs, w13_tq, w13_ts
                if wt_cache is None:
                    w13_t_pair = None
                dfc1_row = None

                dx_uniq = torch.empty((n_recv_tok_buf, h_dim), dtype=dx_dtype, device=dev)
                block_h = 512 if (h_dim % 512 == 0) else min(512, max(16, triton.next_power_of_2(h_dim)))
                _ep_reduce_dedup_dx_padded_kernel[(n_recv_tok_buf,)](
                    sorted_dx,
                    inverse,
                    slot_to_pad,
                    tok_bounds.view(-1),
                    recv_totals,
                    dx_uniq,
                    H=h_dim,
                    BLOCK_H=block_h,
                    UNMASKED_H=(h_dim % block_h == 0),
                    max_slot_rows=int(slot_to_pad.numel()),
                    max_pad_rows=int(sorted_dx.shape[0]),
                    num_warps=2 if (h_dim % 512 == 0) else 4,
                    enable_fp_fusion=False,
                )
                del sorted_dx, slot_to_pad
                if on_dx_ready is not None:
                    on_dx_ready(dx_uniq)
                    dx_uniq = None
            else:
                dfc1_row = None
                slot_to_pad = None

            # Step E3: dw13 = dfc1^T @ X via k_grouped (overlapped with P2P_dx_back!).
            if needs[1]:
                assert dfc1_col is not None and dw13_out is not None
                dfc1_cq, dfc1_cs = dfc1_col
                if x_col_pre is not None:
                    x_col_q, x_col_s = x_col_pre
                    x_col_pre = None
                else:
                    assert x_info is not None
                    x_col_q, x_col_s = _gather_col_quant(
                        x_info, rows, sf_group_meta, t_pad_cap, sf_cap, h_dim
                    )
                    x_uniq_box[0] = None
                    del x_info
                if overlap_dg_dw13_sms > 0 and overlap_dg_dw13_sms != prev_sms:
                    dg_set_num_sms(int(overlap_dg_dw13_sms))
                try:
                    dw13_out = _run_k_grouped_wgrad(
                        dfc1_cq,
                        dfc1_cs,
                        x_col_q,
                        x_col_s,
                        padded_ends,
                        (local_experts, two_i, h_dim),
                        dw13_dtype,
                        dw13_out,
                        dw13_need_zero,
                        dg_k_grouped,
                    )
                finally:
                    if overlap_dg_dw13_sms > 0 and dg_get_num_sms() != prev_sms:
                        dg_set_num_sms(prev_sms)
                del dfc1_cq, dfc1_cs, x_col_q, x_col_s
                dfc1_col = None
            else:
                x_uniq_box[0] = None
                if x_info is not None:
                    del x_info
        finally:
            if precomputed_fc1_box is not None:
                precomputed_fc1_box[0] = None
            if dg_get_num_sms() != prev_sms:
                dg_set_num_sms(prev_sms)
            if prev_align != FP8_BLOCK_SIZE:
                dg_set_align(prev_align)
            if not prev_pdl:
                dg_set_pdl(prev_pdl)

        return dx_uniq, dw13_out, dw2_out, dscore_sorted


# ---------------------------------------------------------------------------
# Public Entry Point 2 & 3: EP=1 FP8 MoE Backward (from state & standalone)
# ---------------------------------------------------------------------------


def _fp8_ep1_backward_from_sorted_state(
    x: torch.Tensor,
    w13: Any,
    w2: Any,
    grad_output: torch.Tensor,
    fc1_compact: torch.Tensor | None,
    cu: torch.Tensor,
    rows: torch.Tensor,
    inverse: torch.Tensor,
    sorted_scores: torch.Tensor,
    weights_shape: tuple[int, ...],
    weights_dtype: torch.dtype,
    hidden_shape: tuple[int, ...],
    needs: tuple[bool, bool, bool, bool],
    dw13_dtype: torch.dtype,
    dw2_dtype: torch.dtype,
    *,
    accumulators: tuple[torch.Tensor | None, torch.Tensor | None] = (None, None),
    overwrite_accumulators: bool = False,
    state_holder: list[Any] | None = None,
    use_ue8m0: bool = True,
    gate_softcap: float = 0.0,
    up_softcap: float = 0.0,
    swiglu_limit: float = 0.0,
) -> tuple[torch.Tensor | None, ...]:
    if not use_ue8m0:
        raise ValueError("SM100 FP8 MoE backward requires UE8M0 hardware scales (use_ue8m0=True)")
    lim = float(swiglu_limit)
    if not math.isfinite(lim) or lim < 0.0 or (lim > 0.0 and (float(gate_softcap) > 0.0 or float(up_softcap) > 0.0)):
        raise ValueError(
            f"SM100 FP8 MoE backward: invalid swiglu_limit={swiglu_limit!r} with softcaps "
            f"({gate_softcap}, {up_softcap})"
        )
    dev = x.device
    tokens, h_dim = int(x.shape[0]), int(x.shape[1])
    w13_shape, _ = _infer_weight_shape_and_device(w13)
    w2_shape, _ = _infer_weight_shape_and_device(w2)
    num_experts, two_i, h_w13 = w13_shape
    inter = int(w2_shape[2])
    top_k = int(weights_shape[-1])
    total_routes = tokens * top_k

    if h_dim != h_w13 or w2_shape != (num_experts, h_dim, inter) or two_i != 2 * inter:
        raise ValueError(f"Incompatible shapes: x={tuple(x.shape)}, w13={w13_shape}, w2={w2_shape}")
    if (h_dim % FP8_BLOCK_SIZE) != 0 or (inter % FP8_BLOCK_SIZE) != 0:
        raise ValueError(f"SM100 FP8 MoE backward requires H and I multiples of 128, got H={h_dim}, I={inter}")

    x_b = x if (x.dtype is torch.bfloat16 and x.is_contiguous()) else x.to(torch.bfloat16).contiguous()
    dy_flat = grad_output.reshape(tokens, h_dim)
    dy_b = (
        dy_flat
        if (dy_flat.dtype is torch.bfloat16 and dy_flat.is_contiguous())
        else dy_flat.to(torch.bfloat16).contiguous()
    )

    (
        dg_m_grouped,
        dg_k_grouped,
        dg_get_align,
        dg_set_align,
        dg_get_pdl,
        dg_set_pdl,
        _,
        _,
    ) = _get_dg_bwd_api()

    prev_align = dg_get_align()
    prev_pdl = dg_get_pdl()
    if prev_align != FP8_BLOCK_SIZE:
        dg_set_align(FP8_BLOCK_SIZE)
    if not prev_pdl:
        dg_set_pdl(True)

    gradients: list[torch.Tensor | None] = [None, None, None, None]
    try:
        padded_ends, expert_ends, block_meta, sf_group_meta, slot_to_pad, t_pad_cap, sf_cap = (
            _build_zero_sync_layout(cu, total_routes, num_experts, need_slot_to_pad=needs[0])
        )
        exp_m = max(FP8_BLOCK_SIZE, total_routes // max(num_experts, 1))
        x_info = (0, x_b, None, int(x_b.stride(0)))
        dy_info = (0, dy_b, None, int(dy_b.stride(0)))

        # Step B: Reuse forward compact fc1 when provided, otherwise compute padded fc1 in FP8.
        if fc1_compact is not None:
            fc1_buf = fc1_compact if fc1_compact.is_contiguous() else fc1_compact.contiguous()
            fc1_is_compact = True
        else:
            w13_q, w13_s = _prepare_weight_normal(w13, use_ue8m0=True)
            x_row_q, x_row_s = _gather_row_quant(x_info, rows, block_meta, t_pad_cap, h_dim)
            fc1_buf = torch.empty((t_pad_cap, two_i), dtype=torch.bfloat16, device=dev)
            dg_m_grouped(
                (x_row_q, x_row_s),
                (w13_q, w13_s),
                fc1_buf,
                expert_ends,
                compiled_dims="nk",
                disable_ue8m0_cast=False,
                use_psum_layout=True,
                ensure_zero_padding=False,
                expected_m_for_psum_layout=exp_m,
            )
            del x_row_q, x_row_s, w13_q, w13_s
            fc1_is_compact = False

        # Step C: d_act = dY @ W2 (via W2^T).
        w2_tq, w2_ts = _prepare_weight_transposed(w2, use_ue8m0=True)
        dy_row_q, dy_row_s = _gather_row_quant(dy_info, rows, block_meta, t_pad_cap, h_dim)
        d_act = torch.empty((t_pad_cap, inter), dtype=torch.bfloat16, device=dev)
        dg_m_grouped(
            (dy_row_q, dy_row_s),
            (w2_tq, w2_ts),
            d_act,
            expert_ends,
            compiled_dims="nk",
            disable_ue8m0_cast=False,
            use_psum_layout=True,
            ensure_zero_padding=False,
            expected_m_for_psum_layout=exp_m,
        )
        del dy_row_q, dy_row_s, w2_tq, w2_ts

        # Step D: Single-pass fused dSwiGLU + dual FP8 quant + deterministic dscore.
        scores_f32 = (
            sorted_scores
            if (sorted_scores.dtype is torch.float32 and sorted_scores.is_contiguous())
            else sorted_scores.to(torch.float32).contiguous()
        )
        dfc1_row, dfc1_col, postact_col, dscore_sorted = _run_dswiglu_step(
            fc1_buf,
            d_act,
            scores_f32,
            cu,
            sf_group_meta,
            t_pad_cap,
            sf_cap,
            total_routes,
            num_experts,
            inter,
            fc1_is_compact=fc1_is_compact,
            need_dfc1_row=needs[0],
            need_dfc1_col=needs[1],
            need_postact_col=needs[2],
            need_dscore=needs[3],
            gate_softcap=gate_softcap,
            up_softcap=up_softcap,
            swiglu_limit=lim,
        )
        del fc1_buf, d_act, scores_f32
        if state_holder is not None:
            state_holder[2] = None
            state_holder[4] = None
            state_holder[9] = None

        if needs[3]:
            assert dscore_sorted is not None
            route_grad = torch.empty(weights_shape, device=dev, dtype=weights_dtype)
            _gather_droute_kernel[(triton.cdiv(total_routes, 256),)](
                dscore_sorted, inverse, route_grad, total_routes, BLOCK=256
            )
            gradients[3] = route_grad
            del dscore_sorted

        # Step E1: dw2.
        if needs[2]:
            assert postact_col is not None
            pa_q, pa_s = postact_col
            dy_col_q, dy_col_s = _gather_col_quant(
                dy_info, rows, sf_group_meta, t_pad_cap, sf_cap, h_dim
            )
            dw2_res = _run_k_grouped_wgrad(
                dy_col_q,
                dy_col_s,
                pa_q,
                pa_s,
                padded_ends,
                (num_experts, h_dim, inter),
                dw2_dtype,
                accumulators[1],
                overwrite_accumulators,
                dg_k_grouped,
            )
            gradients[2] = None if accumulators[1] is not None else dw2_res
            del dy_col_q, dy_col_s, pa_q, pa_s
            postact_col = None
        del dy_info, dy_b

        # Pre-allocate dw13_out before transient sorted_dx.
        dw13_out = accumulators[0]
        dw13_need_zero = False
        if needs[1]:
            if dw13_out is None:
                dw13_out = torch.empty((num_experts, two_i, h_dim), dtype=dw13_dtype, device=dev)
                _fast_zero_tensor(dw13_out)
            elif overwrite_accumulators:
                dw13_need_zero = True

        # Step E2: dx.
        if needs[0]:
            assert dfc1_row is not None and slot_to_pad is not None
            dfc1_rq, dfc1_rs = dfc1_row
            w13_tq, w13_ts = _prepare_weight_transposed(w13, use_ue8m0=True)
            sorted_dx = torch.empty((t_pad_cap, h_dim), dtype=x_b.dtype, device=dev)
            dg_m_grouped(
                (dfc1_rq, dfc1_rs),
                (w13_tq, w13_ts),
                sorted_dx,
                expert_ends,
                compiled_dims="nk",
                disable_ue8m0_cast=False,
                use_psum_layout=True,
                ensure_zero_padding=False,
                expected_m_for_psum_layout=exp_m,
            )
            del dfc1_rq, dfc1_rs, w13_tq, w13_ts
            dfc1_row = None
            if state_holder is not None:
                state_holder[1] = None

            dx_flat = torch.empty((tokens, h_dim), dtype=x_b.dtype, device=dev)
            block_h = 512 if (h_dim % 512 == 0) else min(512, max(16, triton.next_power_of_2(h_dim)))
            _ep1_combine_dx_padded_kernel[(tokens,)](
                sorted_dx,
                inverse,
                slot_to_pad,
                dx_flat,
                H=h_dim,
                TOP_K=top_k,
                BLOCK_H=block_h,
                UNMASKED_H=(h_dim % block_h == 0),
                max_slot_rows=int(slot_to_pad.numel()),
                max_pad_rows=int(sorted_dx.shape[0]),
                num_warps=2 if (h_dim % 512 == 0) else 4,
                enable_fp_fusion=False,
            )
            gradients[0] = dx_flat.view(hidden_shape)
            del sorted_dx, slot_to_pad
        else:
            dfc1_row = None
            slot_to_pad = None
            if state_holder is not None:
                state_holder[1] = None

        if state_holder is not None:
            state_holder[7] = None
            state_holder[8] = None

        # Step E3: dw13.
        if needs[1]:
            assert dfc1_col is not None and dw13_out is not None
            dfc1_cq, dfc1_cs = dfc1_col
            x_col_q, x_col_s = _gather_col_quant(
                x_info, rows, sf_group_meta, t_pad_cap, sf_cap, h_dim
            )
            dw13_res = _run_k_grouped_wgrad(
                dfc1_cq,
                dfc1_cs,
                x_col_q,
                x_col_s,
                padded_ends,
                (num_experts, two_i, h_dim),
                dw13_dtype,
                dw13_out,
                dw13_need_zero,
                dg_k_grouped,
            )
            gradients[1] = None if accumulators[0] is not None else dw13_res
            del dfc1_cq, dfc1_cs, x_col_q, x_col_s
            dfc1_col = None

        if state_holder is not None:
            state_holder[0] = None
            state_holder[3] = None
            state_holder[5] = None
            state_holder[6] = None
    finally:
        if prev_align != FP8_BLOCK_SIZE:
            dg_set_align(prev_align)
        if not prev_pdl:
            dg_set_pdl(prev_pdl)

    return tuple(gradients)


@torch.no_grad()
def sm100_fp8_swiglu_moe_backward_from_state(
    state: list[Any],
    grad_output: torch.Tensor,
    needs: tuple[bool, bool, bool, bool] = (True, True, True, True),
    *,
    dw13_dtype: torch.dtype = torch.bfloat16,
    dw2_dtype: torch.dtype | None = None,
    droute_dtype: torch.dtype | None = None,
    release_state: bool = False,
    use_ue8m0: bool = True,
    gate_softcap: float = 0.0,
    up_softcap: float = 0.0,
    swiglu_limit: float = 0.0,
) -> tuple[torch.Tensor | None, ...]:
    """Run SM100 FP8 W8A8 MoE backward reusing ``sm100_fp8_swiglu_moe_forward_with_state`` state."""
    hidden = state[0]
    weights = state[3]
    target_dw2 = dw13_dtype if dw2_dtype is None else dw2_dtype
    target_droute = weights.dtype if droute_dtype is None else droute_dtype

    if not any(needs):
        if release_state and isinstance(state, list):
            for idx in range(len(state)):
                state[idx] = None
        return (None, None, None, None)

    if not hidden.is_cuda or not is_sm100(hidden.device):
        raise RuntimeError("sm100_fp8_swiglu_moe_backward_from_state requires SM100 CUDA tensors")
    if dw13_dtype not in (torch.bfloat16, torch.float32) or target_dw2 not in (torch.bfloat16, torch.float32):
        raise ValueError("SM100 FP8 MoE backward dw_dtype must be bfloat16 or float32")

    tokens = int(hidden.shape[0])
    weights_shape = tuple(weights.shape)
    hidden_shape = tuple(hidden.shape)
    if tokens == 0:
        w13_shape, w13_dev = _infer_weight_shape_and_device(state[1])
        w2_shape, w2_dev = _infer_weight_shape_and_device(state[2])
        if release_state and isinstance(state, list):
            for idx in range(len(state)):
                state[idx] = None
        return (
            torch.zeros_like(hidden) if needs[0] else None,
            torch.zeros(w13_shape, dtype=dw13_dtype, device=w13_dev) if needs[1] else None,
            torch.zeros(w2_shape, dtype=target_dw2, device=w2_dev) if needs[2] else None,
            torch.zeros(weights_shape, dtype=target_droute, device=hidden.device) if needs[3] else None,
        )

    x = hidden if (hidden.ndim == 2 and hidden.is_contiguous()) else hidden.reshape(tokens, -1).contiguous()
    holder = state if (release_state and isinstance(state, list)) else None
    with torch.cuda.device(x.device):
        return _fp8_ep1_backward_from_sorted_state(
            x,
            state[1],
            state[2],
            grad_output,
            state[4],
            state[5],
            state[6],
            state[8],
            state[9],
            weights_shape,
            target_droute,
            hidden_shape,
            needs,
            dw13_dtype,
            target_dw2,
            state_holder=holder,
            use_ue8m0=use_ue8m0,
            gate_softcap=gate_softcap,
            up_softcap=up_softcap,
            swiglu_limit=swiglu_limit,
        )


@torch.no_grad()
def sm100_fp8_swiglu_moe_backward(
    hidden: torch.Tensor,
    w13: Any,
    w2: Any,
    weights: torch.Tensor,
    grad_output: torch.Tensor,
    ids: torch.Tensor,
    needs: tuple[bool, bool, bool, bool] = (True, True, True, True),
    *,
    dw13_dtype: torch.dtype | None = None,
    dw2_dtype: torch.dtype | None = None,
    expert_offset: int = 0,
    use_ue8m0: bool = True,
    gate_softcap: float = 0.0,
    up_softcap: float = 0.0,
    swiglu_limit: float = 0.0,
) -> tuple[torch.Tensor | None, ...]:
    """Compute standalone SM100 FP8 W8A8 routed SwiGLU MoE gradients ``(dx, dw13, dw2, droute)``."""
    if not any(needs):
        return (None, None, None, None)
    if not hidden.is_cuda or not is_sm100(hidden.device):
        raise RuntimeError("sm100_fp8_swiglu_moe_backward requires SM100 CUDA tensors")

    w13_shape, w13_dev = _infer_weight_shape_and_device(w13)
    w2_shape, w2_dev = _infer_weight_shape_and_device(w2)
    default_w13_dt = (
        w13.dtype if (isinstance(w13, torch.Tensor) and not _is_fp8_weight_carrier(w13)) else torch.bfloat16
    )
    default_w2_dt = (
        w2.dtype if (isinstance(w2, torch.Tensor) and not _is_fp8_weight_carrier(w2)) else torch.bfloat16
    )
    target_dw13 = default_w13_dt if dw13_dtype is None else dw13_dtype
    target_dw2 = default_w2_dt if dw2_dtype is None else dw2_dtype

    x_full = hidden.reshape(-1, hidden.shape[-1])
    tokens = int(x_full.shape[0])
    if tokens == 0:
        return (
            torch.zeros_like(hidden) if needs[0] else None,
            torch.zeros(w13_shape, dtype=target_dw13, device=w13_dev) if needs[1] else None,
            torch.zeros(w2_shape, dtype=target_dw2, device=w2_dev) if needs[2] else None,
            torch.zeros_like(weights) if needs[3] else None,
        )

    x_c = x_full if x_full.is_contiguous() else x_full.contiguous()
    top_k = int(ids.shape[-1])
    ids_2d = ids.reshape(tokens, top_k).contiguous()
    weights_2d = weights.reshape(tokens, top_k).contiguous()
    num_experts = w13_shape[0]

    with torch.cuda.device(x_c.device):
        cu, rows, _, inverse, sorted_scores = _bitmatrix_moe_sort(
            ids_2d,
            weights_2d,
            num_experts,
            expert_offset=expert_offset,
            store_order=False,
            scores_fp32=True,
        )
        return _fp8_ep1_backward_from_sorted_state(
            x_c,
            w13,
            w2,
            grad_output,
            None,
            cu,
            rows,
            inverse,
            sorted_scores,
            tuple(weights.shape),
            weights.dtype,
            tuple(hidden.shape),
            needs,
            target_dw13,
            target_dw2,
            use_ue8m0=use_ue8m0,
            gate_softcap=gate_softcap,
            up_softcap=up_softcap,
            swiglu_limit=swiglu_limit,
        )


def sm100_fp8_moe_backward_cute_prepare(
    device: torch.device | int | None = None,
    *,
    situ_softcaps: tuple[tuple[float, float], ...] = (),
    swiglu_limits: tuple[float, ...] = (),
) -> None:
    """Precompile and cache all SM100 CuTe DSL AOT kernels used by FP8 MoE backward."""
    dev_ctx = (
        torch.cuda.device(torch.cuda.current_device() if device is None else device)
        if torch.cuda.is_available()
        else contextlib.nullcontext()
    )
    with dev_ctx:
        _get_weight_quant_t_runner(False)
        _get_weight_quant_t_runner(True)
        _get_weight_transpose_runner()
        for src_mode in (0, 1):
            _get_cute_row_quant_runner(src_mode)
            _get_cute_col_quant_runner(src_mode)
        for fc1_is_compact in (False, True):
            _get_cute_dswiglu_runner(fc1_is_compact)
            for gc, uc in situ_softcaps:
                _get_cute_dswiglu_runner(fc1_is_compact, gate_softcap=float(gc), up_softcap=float(uc))
            for lim in swiglu_limits:
                _get_cute_dswiglu_runner(fc1_is_compact, swiglu_limit=float(lim))


__all__ = [
    "sm100_fp8_moe_backward_cute_prepare",
    "sm100_fp8_moe_backward_dedup",
    "sm100_fp8_swiglu_moe_backward",
    "sm100_fp8_swiglu_moe_backward_from_state",
]
