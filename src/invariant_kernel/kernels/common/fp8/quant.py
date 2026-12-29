# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Batch-invariant 1x128 activation and 128x128 weight FP8 E4M3 quantization."""

from __future__ import annotations

import math
from pathlib import Path
import threading
from typing import Any

import torch
import triton
import triton.language as tl

from ..arch import is_sm100
from ..cute_aot_cache import load_or_compile_cute_aot
from ..degradation import record_degradation
from ..linear.deep_gemm_loader import make_deep_gemm_loader

FP8_BLOCK_SIZE: int = 128
FP8_MAX: float = 448.0
_SCALE_FLOOR: float = 1e-4
FP8_BWD_SCALE_FLOOR: float = 1e-12

# Verified 0-ULP FP8 W8A8 DeepGEMM builds:
# - B200 (SM100) remains strictly pinned to standalone DeepGEMM 2.6.1.
# - GB300 (SM103) additionally allows verified vendored/standalone 2.8.1.
_FP8_SM100_DEEP_GEMM_VERSION: str = "2.6.1"
_FP8_SM103_DEEP_GEMM_VERSIONS: tuple[str, ...] = ("2.6.1", "2.8.1")

_load_fp8_deep_gemm_sm100 = make_deep_gemm_loader(
    required_version=_FP8_SM100_DEEP_GEMM_VERSION,
    consumer_label="shared SM100 FP8 W8A8",
    allow_vllm_vendored=False,
    require_bf16_gemm_nt=False,
    track_sys_modules=True,
)
_load_fp8_deep_gemm_sm103 = make_deep_gemm_loader(
    required_version=_FP8_SM103_DEEP_GEMM_VERSIONS,
    consumer_label="shared SM103 FP8 W8A8",
    allow_vllm_vendored=True,
    require_bf16_gemm_nt=False,
    track_sys_modules=True,
)


def _load_fp8_deep_gemm() -> Any:
    from ..arch import is_sm103

    return _load_fp8_deep_gemm_sm103() if is_sm103() else _load_fp8_deep_gemm_sm100()


def _clear_fp8_deep_gemm_cache() -> None:
    _load_fp8_deep_gemm_sm100.cache_clear()
    _load_fp8_deep_gemm_sm103.cache_clear()


_load_fp8_deep_gemm.cache_clear = _clear_fp8_deep_gemm_cache  # type: ignore[attr-defined]

_CUTE_COMPILE_LOCK = threading.Lock()
_ACT_QUANT_RUNNERS: dict[tuple[Any, ...], Any] = {}
_WEIGHT_QUANT_F32_RUNNER: Any = None
_WEIGHT_QUANT_BF16_RUNNER: Any = None
_WEIGHT_QUANT_BF16_256_RUNNER: Any = None
_CUTE_QUANT_CLASSES: tuple[type, type] | None = None

_FP8_SCRATCH_MIN_BYTES: int = 128 << 20   # 128 MiB floor for CPU / small GPUs
_FP8_SCRATCH_MAX_CAP_BYTES: int = 2 << 30  # 2.0 GiB cap (~1.1% B200 HBM; covers 327,680 * 6144 = 1.875 GiB & 262,144 * 8192 = 2.0 GiB)
_FP8_SCRATCH_HBM_DIVISOR: int = 80         # 1.25% of device HBM (rank-invariant)
_FP8_SCRATCH_LIMIT_BY_DEV: dict[int, tuple[Any, int]] = {}
_REGISTERED_FP8_SCRATCH_POOLS: list[dict[Any, Any]] = []
_GET_RAW_STREAM = torch._C._cuda_getCurrentRawStream
_IS_CAPTURING = torch.cuda.is_current_stream_capturing
_AS_STRIDED = torch.as_strided


def effective_fp8_scratch_max_bytes(
    device: torch.device | int | None = None,
    *,
    total_memory_bytes: int | None = None,
) -> int:
    """Derive per-stream FP8 scratch byte ceiling from device HBM via ``arch`` (rank-invariant).

    Scales at ``total_hbm // 80`` (1.25% of HBM), clamped to ``[128 MiB, 2.0 GiB]``:
    - SM100 B200 (~178–180 GiB): ``2.0 GiB`` (covers ``327,680 * 6144 = 1.875 GiB`` and
      ``262,144 * 8192 = 2.0 GiB`` without per-step allocation churn).
    - H200 (141 GiB): ``~1.76 GiB``.
    - H100 (80 GiB): ``1.0 GiB``.
    - CPU / unavailable CUDA: ``128 MiB`` floor (or ``2.0 GiB`` when ``arch.is_sm100(device)``
      is True without readable device properties).
    """
    hbm = total_memory_bytes
    dev_idx: int | None = None
    props_fn = torch.cuda.get_device_properties
    if hbm is None:
        if isinstance(device, int):
            dev_idx = device
        elif isinstance(device, torch.device):
            if device.type != "cuda":
                return _FP8_SCRATCH_MIN_BYTES
            dev_idx = device.index
        if not torch.cuda.is_available():
            return _FP8_SCRATCH_MAX_CAP_BYTES if is_sm100(device) else _FP8_SCRATCH_MIN_BYTES
        if dev_idx is None:
            dev_idx = int(torch.cuda.current_device())
        cached = _FP8_SCRATCH_LIMIT_BY_DEV.get(dev_idx)
        if cached is not None and cached[0] is props_fn:
            return cached[1]
        try:
            hbm = int(props_fn(dev_idx).total_memory)
        except Exception:
            hbm = 0
    if int(hbm) <= 0:
        limit = _FP8_SCRATCH_MAX_CAP_BYTES if is_sm100(device) else _FP8_SCRATCH_MIN_BYTES
    else:
        limit = min(
            _FP8_SCRATCH_MAX_CAP_BYTES,
            max(_FP8_SCRATCH_MIN_BYTES, int(hbm) // _FP8_SCRATCH_HBM_DIVISOR),
        )
    if total_memory_bytes is None and dev_idx is not None and torch.cuda.is_available():
        _FP8_SCRATCH_LIMIT_BY_DEV[dev_idx] = (props_fn, limit)
    return limit


def _align_up(value: int, align: int) -> int:
    return ((value + align - 1) // align) * align


@triton.jit
def _ceil_ue8m0_triton(x):
    """Round strictly-positive FP32 scales up to exact IEEE754 powers of two."""
    s_int = x.to(tl.int32, bitcast=True)
    exp = (s_int + 0x007FFFFF) & 0x7F800000
    return exp.to(tl.float32, bitcast=True)


def ceil_to_ue8m0_tensor(scale: torch.Tensor) -> torch.Tensor:
    """Round a positive FP32 scale tensor up to power-of-two (UE8M0) values."""
    scale_f32 = scale.to(torch.float32)
    exp = (scale_f32.view(torch.int32) + 0x007FFFFF) & 0x7F800000
    return exp.view(torch.float32)


# ``stride_sk`` is the outer row-dim MN-major scale stride ``aligned_m = ((M + 3) // 4) * 4``,
# multiplied only by scalar ``pid_k``; inner ``K`` / ``stride_xm`` / ``stride_qm`` / ``stride_sm``
# stay specialized to preserve LDG.128/STG.128 vectorization.
@triton.jit(do_not_specialize=["M", "stride_sk"])
def _fp8_quant_act_1x128_kernel(
    X_ptr,
    Q_ptr,
    S_ptr,
    M,
    K,
    stride_xm,
    stride_qm,
    stride_sm,
    stride_sk,
    BLOCK_K: tl.constexpr,
    USE_UE8M0: tl.constexpr,
    AMAX_FLOOR: tl.constexpr = 1e-4,
):
    """Row- and block-independent 1x128 FP8 E4M3 quantization with MN-major TMA scale output."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_k = tl.program_id(1).to(tl.int64)
    if pid_m >= M:
        return

    k_offs = pid_k * BLOCK_K + tl.arange(0, BLOCK_K).to(tl.int64)
    mask = k_offs < K
    vals = tl.load(X_ptr + pid_m * stride_xm + k_offs, mask=mask, other=0.0).to(tl.float32)

    amax = tl.max(tl.abs(vals), axis=0)
    amax = tl.maximum(amax, AMAX_FLOOR)
    scale = amax / 448.0
    if USE_UE8M0:
        scale = _ceil_ue8m0_triton(scale)

    q_vals = tl.clamp(vals / scale, -448.0, 448.0).to(Q_ptr.dtype.element_ty)
    tl.store(Q_ptr + pid_m * stride_qm + k_offs, q_vals, mask=mask)
    tl.store(S_ptr + pid_m * stride_sm + pid_k * stride_sk, scale)


# ``stride_sk`` is the outer row-dim MN-major scale stride ``aligned_m = ((M + 3) // 4) * 4``,
# multiplied only by scalar ``pid_k4``; inner ``K`` / ``stride_xm`` / ``stride_qm`` / ``stride_sm``
# stay specialized to preserve LDG.128/STG.128 vectorization.
@triton.jit(do_not_specialize=["M", "stride_sk"])
def _fp8_quant_act_1x128_packed_ue8m0_kernel(
    X_ptr,
    Q_ptr,
    S_ptr,
    M,
    K,
    stride_xm,
    stride_qm,
    stride_sm,
    stride_sk,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    AMAX_FLOOR: tl.constexpr = 1e-4,
):
    """Coalesced multi-row, row-independent 1x128 FP8 quant emitting packed INT32 UE8M0 scales."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_k4 = tl.program_id(1).to(tl.int64)
    row_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
    row_mask = row_offs < M

    packed = tl.zeros([BLOCK_M], dtype=tl.int32)
    for sub in tl.static_range(4):
        k_blk = pid_k4 * 4 + sub
        if k_blk * BLOCK_K < K:
            k_offs = k_blk * BLOCK_K + tl.arange(0, BLOCK_K).to(tl.int64)
            mask = row_mask[:, None] & (k_offs[None, :] < K)
            ptrs_x = X_ptr + row_offs[:, None] * stride_xm + k_offs[None, :]
            vals = tl.load(ptrs_x, mask=mask, other=0.0).to(tl.float32)
            amax = tl.maximum(tl.max(tl.abs(vals), axis=1), AMAX_FLOOR)
            scale = _ceil_ue8m0_triton(amax / 448.0)
            q_vals = tl.clamp(vals / scale[:, None], -448.0, 448.0).to(
                Q_ptr.dtype.element_ty
            )
            ptrs_q = Q_ptr + row_offs[:, None] * stride_qm + k_offs[None, :]
            tl.store(ptrs_q, q_vals, mask=mask)
            exp_byte = (scale.to(tl.int32, bitcast=True) >> 23) & 0xFF
            packed = packed | (exp_byte << (sub * 8))

    tl.store(S_ptr + row_offs * stride_sm + pid_k4 * stride_sk, packed, mask=row_mask)


@triton.jit
def _fp8_quant_weight_128x128_kernel(
    W_ptr,
    Q_ptr,
    S_ptr,
    N,
    K,
    stride_wb,
    stride_wn,
    stride_wk,
    stride_qb,
    stride_qn,
    stride_qk,
    stride_sb,
    stride_sn,
    stride_sk,
    ROUND_BF16: tl.constexpr,
    USE_UE8M0: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    AMAX_FLOOR: tl.constexpr = 1e-4,
):
    """Quantize [B, N, K] weights in 128x128 blocks to FP8 E4M3."""
    pid_nk = tl.program_id(0).to(tl.int64)
    pid_b = tl.program_id(1).to(tl.int64)

    num_n_tiles = tl.cdiv(N, BLOCK_N)
    tile_n = pid_nk % num_n_tiles
    tile_k = pid_nk // num_n_tiles

    n_offs = tile_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
    k_offs = tile_k * BLOCK_K + tl.arange(0, BLOCK_K).to(tl.int64)
    mask = (n_offs[:, None] < N) & (k_offs[None, :] < K)

    w_ptrs = W_ptr + pid_b * stride_wb + n_offs[:, None] * stride_wn + k_offs[None, :] * stride_wk
    vals = tl.load(w_ptrs, mask=mask, other=0.0)
    if ROUND_BF16:
        vals = vals.to(tl.bfloat16)
    vals_f32 = vals.to(tl.float32)

    amax = tl.max(tl.abs(vals_f32))
    amax = tl.maximum(amax, AMAX_FLOOR)
    scale = amax / 448.0
    if USE_UE8M0:
        scale = _ceil_ue8m0_triton(scale)

    q_vals = tl.clamp(vals_f32 / scale, -448.0, 448.0).to(Q_ptr.dtype.element_ty)
    q_ptrs = Q_ptr + pid_b * stride_qb + n_offs[:, None] * stride_qn + k_offs[None, :] * stride_qk
    tl.store(q_ptrs, q_vals, mask=mask)
    tl.store(S_ptr + pid_b * stride_sb + tile_n * stride_sn + tile_k * stride_sk, scale)


def _build_sm100_cute_quant_classes() -> tuple[type, type]:
    """Lazily construct SM100 CuTe DSL FP8 activation and weight quantizer classes."""
    import cutlass
    import cutlass.cute as cute

    from ..cute_ptx_mem import (
        ld_global_v4_f32 as _ld_global_v4_f32,
        ld_global_v4_u32 as _ld_global_v4_u32,
        ld_global_v4_u64_u32x8 as _fp8_ld_global_v4_u64_u32x8,
        ld_shared_f32 as _ld_shared_f32,
        ld_shared_u32 as _ld_shared_u32,
        st_global_cs_u32 as _st_global_cs_u32,
        st_global_cs_v4_u32 as _st_global_cs_v4_u32,
        st_global_u32 as _st_global_u32,
        st_global_u8 as _st_global_u8,
        st_global_v4_u32 as _st_global_v4_u32,
        st_shared_f32 as _st_shared_f32,
        st_shared_u32 as _st_shared_u32,
    )
    from ..cute_ptx_math import (
        bf16x16_max_bf16x2 as _bf16x16_max_bf16x2,
        bf16x2_to_max_f32 as _bf16x2_to_max_f32,
        fp8_pack_qwarp_exps as _fp8_pack_qwarp_exps,
        fp8_quant16_bf16_qwarp_ue8m0 as _fp8_quant16_bf16_qwarp_ue8m0,
        fp8_ue8m0_from_amax_f32 as _fp8_ue8m0_from_amax_f32,
        quant8_bf16x2_with_inv_scale as _quant8_bf16x2_with_inv_scale,
        round8_f32_to_bf16x2_and_amax_bf16x2 as _round8_f32_to_bf16x2_and_amax,
        warp_redux_max_f32 as _warp_redux_max_f32,
    )

    class _Sm100Fp8ActQuantPackedUe8m0:
        """SM100 1x128 BF16->FP8 E4M3 quantizer emitting packed INT32 UE8M0 MN-major TMA scales.

        Physical schedule: 8 warps/CTA (256 threads) by default (configurable for small-M L2
        reuse), 1 warp/row/k4-group with 4 quarter-warps (8 lanes x 16 BF16 elems/lane) processing
        all 4 x 128 blocks of a packed INT32 scale word in a single pass, 128-bit coalesced loads
        and streaming (or L2-cached) 128-bit FP8 stores, 3-step butterfly reduction, 3-instruction
        exact UE8M0 scale, ``Int64`` row addressing for 320K+ tokens, and SM100 PDL overlap.
        """

        def __init__(
            self,
            warps_per_cta: int = 8,
            cs_store: bool = True,
            early_pdl: bool = False,
            amax_floor: float = _SCALE_FLOOR,
        ):
            self.warps_per_cta = warps_per_cta
            self.cs_store = cs_store
            self.early_pdl = early_pdl
            self.amax_floor = float(amax_floor)
            self.threads = warps_per_cta * 32

        @cute.jit
        def __call__(self, mX, mQ, mS, stream):
            m = cute.size(mX, mode=[0])
            k = cute.size(mX, mode=[1])
            s_cols = cute.size(mS, mode=[1])
            s_stride_k = mS.stride[1]
            grid_m = cute.ceil_div(m, self.warps_per_cta)
            self.kernel(mX, mQ, mS, m, k, s_stride_k).launch(
                grid=(grid_m, s_cols, 1),
                block=(self.threads, 1, 1),
                stream=stream,
                use_pdl=True,
            )

        @cute.kernel
        def kernel(self, mX, mQ, mS, m, k, s_stride_k):
            tidx, _, _ = cute.arch.thread_idx()
            pid_m, pid_k4, _ = cute.arch.block_idx()
            warp_id = tidx >> 5
            lane_id = tidx & 31
            qw = lane_id >> 3  # 0..3 -> 4 x 1x128 blocks in parallel within 1 warp
            sl = lane_id & 7   # 0..7 -> 16 BF16 (32B) -> 16 FP8 (16B) per lane

            row = cutlass.Int64(pid_m) * cutlass.Int64(self.warps_per_cta) + cutlass.Int64(warp_id)
            m64 = cutlass.Int64(m)
            cute.arch.griddepcontrol_wait()
            if cutlass.const_expr(self.early_pdl):
                cute.arch.griddepcontrol_launch_dependents()
            if row < m64:
                k64 = cutlass.Int64(k)
                k_blocks = k64 >> 7
                pk4 = cutlass.Int64(pid_k4)
                k_blk = (pk4 << 2) + cutlass.Int64(qw)

                u0 = cutlass.Uint32(0)
                u1 = cutlass.Uint32(0)
                u2 = cutlass.Uint32(0)
                u3 = cutlass.Uint32(0)
                u4 = cutlass.Uint32(0)
                u5 = cutlass.Uint32(0)
                u6 = cutlass.Uint32(0)
                u7 = cutlass.Uint32(0)
                if k_blk < k_blocks:
                    x_addr = (
                        mX.iterator.toint()
                        + row * (k64 << 1)
                        + (k_blk << 8)
                        + cutlass.Int64(sl << 5)
                    )
                    u0, u1, u2, u3 = _ld_global_v4_u32(x_addr)
                    u4, u5, u6, u7 = _ld_global_v4_u32(x_addr + cutlass.Int64(16))

                q0, q1, q2, q3, e_raw = _fp8_quant16_bf16_qwarp_ue8m0(
                    u0, u1, u2, u3, u4, u5, u6, u7, amax_floor=self.amax_floor
                )
                e_valid = cutlass.Uint32(0)
                if k_blk < k_blocks:
                    q_addr = (
                        mQ.iterator.toint()
                        + row * k64
                        + (k_blk << 7)
                        + cutlass.Int64(sl << 4)
                    )
                    if cutlass.const_expr(self.cs_store):
                        _st_global_cs_v4_u32(q_addr, q0, q1, q2, q3)
                    else:
                        _st_global_v4_u32(q_addr, q0, q1, q2, q3)
                    e_valid = e_raw

                packed = _fp8_pack_qwarp_exps(e_valid)
                if lane_id == 0:
                    s_addr = (
                        mS.iterator.toint()
                        + (pk4 * cutlass.Int64(s_stride_k) + row) * cutlass.Int64(4)
                    )
                    if cutlass.const_expr(self.cs_store):
                        _st_global_cs_u32(s_addr, packed)
                    else:
                        _st_global_u32(s_addr, packed)
            if cutlass.const_expr(not self.early_pdl):
                cute.arch.griddepcontrol_launch_dependents()

    class _Sm100Fp8WeightQuant128x128PackedUe8m0:
        """SM100 fused 128x128 weight quantizer emitting DeepGEMM packed INT32 UE8M0 scales.

        Physical schedule: 512 threads (16 warps)/CTA owning one ``(b, n_tile, k_tile)`` 128x128
        tile in registers (16 u32 BF16x2 regs/thread, zero GMEM double-read). BF16 weights issue
        both row-halves back-to-back before abs-max (128-bit or 256-bit loads) to hide HBM latency,
        reduce 16 warp maxes via single-warp ``redux.sync.max.f32`` + 3-instruction exact UE8M0,
        and emit 128-bit streaming ``.cs`` FP8 stores.
        """

        def __init__(self, in_f32: bool, use_256ld: bool = False):
            self.in_f32 = in_f32
            self.use_256ld = use_256ld and (not in_f32)
            self.smem_dtype = cutlass.Float32

        @cute.jit
        def __call__(self, mW, mQ, mS, stream):
            b = cute.size(mW, mode=[0])
            n = cute.size(mW, mode=[1])
            k = cute.size(mW, mode=[2])
            s_stride_b = mS.stride[0]
            s_stride_k = mS.stride[2]
            n_tiles = cute.ceil_div(n, 128)
            k_tiles = k >> 7

            @cute.struct
            class SharedStorage:
                warp_max: cute.struct.Align[cute.struct.MemRange[self.smem_dtype, 16], 16]

            self.shared_storage = SharedStorage
            self.kernel(mW, mQ, mS, n, k, s_stride_b, s_stride_k).launch(
                grid=(k_tiles, n_tiles, b),
                block=(512, 1, 1),
                stream=stream,
                use_pdl=True,
            )

        @cute.kernel
        def kernel(self, mW, mQ, mS, n, k, s_stride_b, s_stride_k):
            tidx, _, _ = cute.arch.thread_idx()
            tile_k, tile_n, bid_b = cute.arch.block_idx()
            warp_id = tidx >> 5
            lane_id = tidx & 31
            local_r = tidx >> 3  # 0..63 (2 rows/thread -> 128 rows/CTA)
            col_c = tidx & 7     # 0..7 (16 elems/thread -> 128 cols/CTA, 128-bit FP8 stores)

            smem = cutlass.utils.SmemAllocator()
            storage = smem.allocate(self.shared_storage)
            smem_u32 = cutlass.Uint32(storage.warp_max.data_ptr().toint())

            cute.arch.griddepcontrol_wait()

            b64 = cutlass.Int64(bid_b)
            n64 = cutlass.Int64(n)
            k64 = cutlass.Int64(k)
            k_tiles = k64 >> 7
            n_base = cutlass.Int64(tile_n) << 7
            k_base = cutlass.Int64(tile_k) << 7

            elem_shift = 2 if self.in_f32 else 1
            w_batch_base = mW.iterator.toint() + b64 * (n64 * (k64 << elem_shift))
            q_batch_base = mQ.iterator.toint() + b64 * (n64 * k64)

            max_bf16x2 = cutlass.Uint32(0)
            r0 = n_base + cutlass.Int64(local_r)
            r1 = r0 + cutlass.Int64(64)

            u0 = cutlass.Uint32(0)
            u1 = cutlass.Uint32(0)
            u2 = cutlass.Uint32(0)
            u3 = cutlass.Uint32(0)
            u4 = cutlass.Uint32(0)
            u5 = cutlass.Uint32(0)
            u6 = cutlass.Uint32(0)
            u7 = cutlass.Uint32(0)
            v0 = cutlass.Uint32(0)
            v1 = cutlass.Uint32(0)
            v2 = cutlass.Uint32(0)
            v3 = cutlass.Uint32(0)
            v4 = cutlass.Uint32(0)
            v5 = cutlass.Uint32(0)
            v6 = cutlass.Uint32(0)
            v7 = cutlass.Uint32(0)

            if cutlass.const_expr(self.in_f32):
                if r0 < n64:
                    w_addr0 = (
                        w_batch_base
                        + (r0 * k64 + k_base + cutlass.Int64(col_c << 4)) * cutlass.Int64(4)
                    )
                    f0, f1, f2, f3 = _ld_global_v4_f32(w_addr0)
                    f4, f5, f6, f7 = _ld_global_v4_f32(w_addr0 + cutlass.Int64(16))
                    u0, u1, u2, u3, max_bf16x2 = _round8_f32_to_bf16x2_and_amax(
                        f0, f1, f2, f3, f4, f5, f6, f7, max_bf16x2
                    )
                    f0, f1, f2, f3 = _ld_global_v4_f32(w_addr0 + cutlass.Int64(32))
                    f4, f5, f6, f7 = _ld_global_v4_f32(w_addr0 + cutlass.Int64(48))
                    u4, u5, u6, u7, max_bf16x2 = _round8_f32_to_bf16x2_and_amax(
                        f0, f1, f2, f3, f4, f5, f6, f7, max_bf16x2
                    )
                if r1 < n64:
                    w_addr1 = (
                        w_batch_base
                        + (r1 * k64 + k_base + cutlass.Int64(col_c << 4)) * cutlass.Int64(4)
                    )
                    f0, f1, f2, f3 = _ld_global_v4_f32(w_addr1)
                    f4, f5, f6, f7 = _ld_global_v4_f32(w_addr1 + cutlass.Int64(16))
                    v0, v1, v2, v3, max_bf16x2 = _round8_f32_to_bf16x2_and_amax(
                        f0, f1, f2, f3, f4, f5, f6, f7, max_bf16x2
                    )
                    f0, f1, f2, f3 = _ld_global_v4_f32(w_addr1 + cutlass.Int64(32))
                    f4, f5, f6, f7 = _ld_global_v4_f32(w_addr1 + cutlass.Int64(48))
                    v4, v5, v6, v7, max_bf16x2 = _round8_f32_to_bf16x2_and_amax(
                        f0, f1, f2, f3, f4, f5, f6, f7, max_bf16x2
                    )
            else:
                # Dual-preload both row halves before abs/max to overlap HBM fetches.
                if r0 < n64:
                    w_addr0 = (
                        w_batch_base
                        + (r0 * k64 + k_base + cutlass.Int64(col_c << 4)) * cutlass.Int64(2)
                    )
                    if cutlass.const_expr(self.use_256ld):
                        u0, u1, u2, u3, u4, u5, u6, u7 = _fp8_ld_global_v4_u64_u32x8(w_addr0)
                    else:
                        u0, u1, u2, u3 = _ld_global_v4_u32(w_addr0)
                        u4, u5, u6, u7 = _ld_global_v4_u32(w_addr0 + cutlass.Int64(16))
                if r1 < n64:
                    w_addr1 = (
                        w_batch_base
                        + (r1 * k64 + k_base + cutlass.Int64(col_c << 4)) * cutlass.Int64(2)
                    )
                    if cutlass.const_expr(self.use_256ld):
                        v0, v1, v2, v3, v4, v5, v6, v7 = _fp8_ld_global_v4_u64_u32x8(w_addr1)
                    else:
                        v0, v1, v2, v3 = _ld_global_v4_u32(w_addr1)
                        v4, v5, v6, v7 = _ld_global_v4_u32(w_addr1 + cutlass.Int64(16))
                max_bf16x2 = _bf16x16_max_bf16x2(u0, u1, u2, u3, u4, u5, u6, u7, max_bf16x2)
                max_bf16x2 = _bf16x16_max_bf16x2(v0, v1, v2, v3, v4, v5, v6, v7, max_bf16x2)

            local_max = _bf16x2_to_max_f32(max_bf16x2)
            w_max = _warp_redux_max_f32(local_max)
            if lane_id == 0:
                _st_shared_f32(smem_u32 + cutlass.Uint32(warp_id << 2), w_max)
            cute.arch.barrier()

            # Single-warp hardware redux.sync.max.f32 across all 16 warp maxes -> 3-insn UE8M0.
            if warp_id == 0:
                wm_val = cutlass.Float32(0.0)
                if lane_id < 16:
                    wm_val = _ld_shared_f32(smem_u32 + cutlass.Uint32(lane_id << 2))
                blk_max = _warp_redux_max_f32(wm_val)
                inv_sc_w0, exp_byte_w0 = _fp8_ue8m0_from_amax_f32(blk_max)
                if lane_id == 0:
                    _st_shared_f32(smem_u32, inv_sc_w0)
                    _st_shared_u32(smem_u32 + cutlass.Uint32(4), exp_byte_w0)
            cute.arch.barrier()

            inv_sc = _ld_shared_f32(smem_u32)
            exp_byte = _ld_shared_u32(smem_u32 + cutlass.Uint32(4))

            if r0 < n64:
                q0, q1 = _quant8_bf16x2_with_inv_scale(u0, u1, u2, u3, inv_sc)
                q2, q3 = _quant8_bf16x2_with_inv_scale(u4, u5, u6, u7, inv_sc)
                q_addr0 = q_batch_base + r0 * k64 + k_base + cutlass.Int64(col_c << 4)
                if cutlass.const_expr(self.in_f32):
                    _st_global_v4_u32(q_addr0, q0, q1, q2, q3)
                else:
                    _st_global_cs_v4_u32(q_addr0, q0, q1, q2, q3)
            if r1 < n64:
                q0, q1 = _quant8_bf16x2_with_inv_scale(v0, v1, v2, v3, inv_sc)
                q2, q3 = _quant8_bf16x2_with_inv_scale(v4, v5, v6, v7, inv_sc)
                q_addr1 = q_batch_base + r1 * k64 + k_base + cutlass.Int64(col_c << 4)
                if cutlass.const_expr(self.in_f32):
                    _st_global_v4_u32(q_addr1, q0, q1, q2, q3)
                else:
                    _st_global_cs_v4_u32(q_addr1, q0, q1, q2, q3)

            if tidx < 128:
                g_row = n_base + cutlass.Int64(tidx)
                if g_row < n64:
                    tk64 = cutlass.Int64(tile_k)
                    k_pack = tk64 >> 2
                    sub = tk64 & cutlass.Int64(3)
                    s_word_byte = (
                        mS.iterator.toint()
                        + (
                            b64 * cutlass.Int64(s_stride_b)
                            + k_pack * cutlass.Int64(s_stride_k)
                            + g_row
                        )
                        * cutlass.Int64(4)
                    )
                    _st_global_u8(s_word_byte + sub, exp_byte)
                    if (tk64 + cutlass.Int64(1)) == k_tiles:
                        if sub < cutlass.Int64(3):
                            _st_global_u8(s_word_byte + cutlass.Int64(3), cutlass.Uint32(0))
                        if sub < cutlass.Int64(2):
                            _st_global_u8(s_word_byte + cutlass.Int64(2), cutlass.Uint32(0))
                        if sub < cutlass.Int64(1):
                            _st_global_u8(s_word_byte + cutlass.Int64(1), cutlass.Uint32(0))

            cute.arch.griddepcontrol_launch_dependents()

    return _Sm100Fp8ActQuantPackedUe8m0, _Sm100Fp8WeightQuant128x128PackedUe8m0


def _get_cute_quant_classes() -> tuple[type, type]:
    global _CUTE_QUANT_CLASSES
    classes = _CUTE_QUANT_CLASSES
    if classes is None:
        classes = _build_sm100_cute_quant_classes()
        _CUTE_QUANT_CLASSES = classes
    return classes


def register_fp8_scratch_pool(pool: dict[Any, Any]) -> dict[Any, Any]:
    """Register a per-stream FP8 scratch pool so offload/sleep hooks can clear cached buffers."""
    _REGISTERED_FP8_SCRATCH_POOLS.append(pool)
    return pool


def clear_fp8_stream_scratch() -> None:
    """Release all cached per-stream FP8 scratch allocations."""
    for pool in _REGISTERED_FP8_SCRATCH_POOLS:
        pool.clear()


def alloc_fp8_stream_scratch(
    pool: dict[
        tuple[int, int], tuple[torch.Tensor, torch.Tensor, int, int, torch.Tensor, torch.Tensor]
    ],
    rows: int,
    k: int,
    q_elems: int,
    s_elems: int,
    s_shape: tuple[int, ...],
    s_stride: tuple[int, ...],
    dev: torch.device,
    dev_idx: int,
    *,
    max_bytes: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Allocate or reuse flat per-stream scratch for FP8 data + scale tensors (non-capturing)."""
    limit = (
        effective_fp8_scratch_max_bytes(dev)
        if max_bytes is None
        else int(max_bytes)
    )
    is_capturing = _IS_CAPTURING()
    if q_elems <= limit and not is_capturing:
        stream_ptr = _GET_RAW_STREAM(dev_idx)
        key = (dev_idx, stream_ptr)
        entry = pool.get(key)
        if entry is not None:
            q_flat, s_flat, last_rows, last_k, q_view, s_view = entry
            if last_rows == rows and last_k == k:
                return q_view, s_view
            if q_flat.numel() >= q_elems and s_flat.numel() >= s_elems:
                q_view = _AS_STRIDED(q_flat, (rows, k), (k, 1))
                s_view = _AS_STRIDED(s_flat, s_shape, s_stride)
                pool[key] = (q_flat, s_flat, rows, k, q_view, s_view)
                return q_view, s_view
            cap_q = max(q_elems, q_flat.numel())
            cap_s = max(s_elems, s_flat.numel())
        else:
            cap_q = q_elems
            cap_s = s_elems
        q_flat = torch.empty((cap_q,), dtype=torch.float8_e4m3fn, device=dev)
        s_flat = torch.empty((cap_s,), dtype=torch.int32, device=dev)
        q_view = _AS_STRIDED(q_flat, (rows, k), (k, 1))
        s_view = _AS_STRIDED(s_flat, s_shape, s_stride)
        pool[key] = (q_flat, s_flat, rows, k, q_view, s_view)
        return q_view, s_view
    if q_elems > limit and not is_capturing:
        record_degradation(
            "fp8_quant",
            "stream_scratch_exceeds_budget",
            f"FP8 stream scratch bypassed: requested {q_elems} bytes > HBM budget {limit} bytes "
            f"(rows={rows}, k={k}).",
            bucket=f"k{k}",
            severity="warning",
            rows=rows,
            k=k,
            q_bytes=q_elems,
            budget_bytes=limit,
        )
    return (
        torch.empty((rows, k), dtype=torch.float8_e4m3fn, device=dev),
        torch.empty_strided(s_shape, s_stride, dtype=torch.int32, device=dev),
    )


def compile_sm100_act_quant_aot_runner(
    *,
    key_parts: tuple[Any, ...],
    source_files: tuple[Path, ...],
    build_op_fn: Any,
    blocked_sf: bool = False,
    device: torch.device | int | None = None,
) -> Any:
    """Compile or load an AOT CuTe SM100 1x128 activation quantizer runner."""
    dev_obj: torch.device | int = (
        torch.cuda.current_device() if device is None else device
    )

    def _build() -> Any:
        import cutlass
        import cutlass.cute as cute

        op = build_op_fn()
        m_sym = cute.sym_int()
        k_sym = cute.sym_int(divisibility=128)
        mX = cute.runtime.make_fake_tensor(
            cutlass.BFloat16, (m_sym, k_sym), stride=(k_sym, 1), assumed_align=16
        )
        mQ = cute.runtime.make_fake_tensor(
            cutlass.Float8E4M3FN, (m_sym, k_sym), stride=(k_sym, 1), assumed_align=16
        )
        if blocked_sf:
            rms, rks = cute.sym_int(), cute.sym_int()
            mS = cute.runtime.make_fake_tensor(
                cutlass.Int32, (rms, rks, 128), stride=(rks * 128, 128, 1), assumed_align=16
            )
        else:
            scols_sym = cute.sym_int()
            sstride_sym = cute.sym_int64(divisibility=4)
            mS = cute.runtime.make_fake_tensor(
                cutlass.Int32, (m_sym, scols_sym), stride=(1, sstride_sym), assumed_align=16
            )
        stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
        return cute.compile(op, mX, mQ, mS, stream, options="--enable-tvm-ffi")

    with torch.cuda.device(dev_obj):
        return load_or_compile_cute_aot(
            key_parts=key_parts,
            source_files=source_files,
            compile_options="--enable-tvm-ffi",
            enable_tvm_ffi=True,
            build_fn=_build,
        )


def _get_sm100_act_quant_packed_runner(
    warps_per_cta: int = 8,
    cs_store: bool = True,
    early_pdl: bool = False,
    *,
    amax_floor: float = _SCALE_FLOOR,
) -> Any:
    floor_f = float(amax_floor)
    is_default_floor = floor_f == _SCALE_FLOOR
    key: tuple[Any, ...] = (
        (int(warps_per_cta), bool(cs_store), bool(early_pdl))
        if is_default_floor
        else (int(warps_per_cta), bool(cs_store), bool(early_pdl), floor_f)
    )
    runner = _ACT_QUANT_RUNNERS.get(key)
    if runner is not None:
        return runner
    with _CUTE_COMPILE_LOCK:
        runner = _ACT_QUANT_RUNNERS.get(key)
        if runner is not None:
            return runner
        common_dir = Path(__file__).resolve().parents[1]
        if is_default_floor:
            key_parts: tuple[Any, ...] = (
                ("sm100_fp8_act_quant_1x128_packed_small_m_v4", key[0], key[1], key[2])
                if key[2]
                else ("sm100_fp8_act_quant_1x128_packed_ue8m0_v3", key[0], key[1])
            )
        else:
            key_parts = (
                "sm100_fp8_act_quant_1x128_packed_ue8m0_v4",
                key[0],
                key[1],
                key[2],
                f"{floor_f:.6e}",
            )
        runner = compile_sm100_act_quant_aot_runner(
            key_parts=key_parts,
            source_files=(Path(__file__), common_dir / "cute_ptx_mem.py", common_dir / "cute_ptx_math.py"),
            build_op_fn=lambda: _get_cute_quant_classes()[0](
                key[0], cs_store=key[1], early_pdl=key[2], amax_floor=floor_f
            ),
        )
        _ACT_QUANT_RUNNERS[key] = runner
        return runner


def _get_sm100_weight_quant_runner(in_f32: bool, *, use_256ld: bool = False) -> Any:
    global _WEIGHT_QUANT_F32_RUNNER, _WEIGHT_QUANT_BF16_RUNNER, _WEIGHT_QUANT_BF16_256_RUNNER
    use_256 = bool(use_256ld) and (not in_f32)
    if in_f32:
        runner = _WEIGHT_QUANT_F32_RUNNER
    elif use_256:
        runner = _WEIGHT_QUANT_BF16_256_RUNNER
    else:
        runner = _WEIGHT_QUANT_BF16_RUNNER
    if runner is not None:
        return runner
    with _CUTE_COMPILE_LOCK:
        if in_f32:
            runner = _WEIGHT_QUANT_F32_RUNNER
        elif use_256:
            runner = _WEIGHT_QUANT_BF16_256_RUNNER
        else:
            runner = _WEIGHT_QUANT_BF16_RUNNER
        if runner is not None:
            return runner

        def _build() -> Any:
            import cutlass
            import cutlass.cute as cute

            _, weight_cls = _get_cute_quant_classes()
            b_sym = cute.sym_int()
            n_sym = cute.sym_int()
            k_sym = cute.sym_int(divisibility=128)
            kp_sym = cute.sym_int()
            wb_sym = cute.sym_int64(divisibility=128)
            sb_sym = cute.sym_int64(divisibility=4)
            sk_sym = cute.sym_int64(divisibility=4)
            w_ty = cutlass.Float32 if in_f32 else cutlass.BFloat16
            mW = cute.runtime.make_fake_tensor(
                w_ty,
                (b_sym, n_sym, k_sym),
                stride=(wb_sym, k_sym, 1),
                assumed_align=32 if use_256 else 16,
            )
            mQ = cute.runtime.make_fake_tensor(
                cutlass.Float8E4M3FN,
                (b_sym, n_sym, k_sym),
                stride=(wb_sym, k_sym, 1),
                assumed_align=16,
            )
            mS = cute.runtime.make_fake_tensor(
                cutlass.Int32,
                (b_sym, n_sym, kp_sym),
                stride=(sb_sym, 1, sk_sym),
                assumed_align=16,
            )
            stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
            return cute.compile(
                weight_cls(in_f32=in_f32, use_256ld=use_256),
                mW,
                mQ,
                mS,
                stream,
                options="--enable-tvm-ffi",
            )

        common_dir = Path(__file__).resolve().parents[1]
        runner = load_or_compile_cute_aot(
            key_parts=("sm100_fp8_weight_quant_128x128_packed_ue8m0_v3", bool(in_f32), use_256),
            source_files=(Path(__file__), common_dir / "cute_ptx_mem.py", common_dir / "cute_ptx_math.py"),
            compile_options="--enable-tvm-ffi",
            enable_tvm_ffi=True,
            build_fn=_build,
        )
        if in_f32:
            _WEIGHT_QUANT_F32_RUNNER = runner
        elif use_256:
            _WEIGHT_QUANT_BF16_256_RUNNER = runner
        else:
            _WEIGHT_QUANT_BF16_RUNNER = runner
        return runner


def _alloc_tma_mn_major_scale(
    m: int,
    k_cols: int,
    device: torch.device,
    *,
    dtype: torch.dtype = torch.float32,
    fill_value: float | int | None = None,
    initialize: bool = True,
) -> torch.Tensor:
    """Allocate TMA-aligned MN-major scale storage of logical shape ``[M, k_cols]``."""
    aligned_m = ((max(m, 1) + 3) >> 2) << 2
    if not initialize:
        return torch.empty_strided((m, k_cols), (1, aligned_m), dtype=dtype, device=device)
    if fill_value is None:
        fill_value = 0x7F7F7F7F if dtype == torch.int32 else 1.0
    buf = torch.full((k_cols, aligned_m), fill_value, dtype=dtype, device=device)
    return buf[:, :m].transpose(0, 1)


def _fp8_quantize_act_1x128_packed_sm100_fast(
    x: torch.Tensor,
    *,
    amax_floor: float = _SCALE_FLOOR,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Hot-path SM100 1x128 packed-UE8M0 activation quantizer (caller verified device & m > 0)."""
    x_contig = x if x.is_contiguous() else x.contiguous()
    m, k = x_contig.shape
    s_cols = (k + 511) >> 9
    aligned_m = (m + 3) & ~3
    dev = x_contig.device
    floor_f = float(amax_floor)
    q = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=dev)
    s = torch.empty_strided((m, s_cols), (1, aligned_m), dtype=torch.int32, device=dev)
    if (
        x_contig.dtype is torch.bfloat16
        and (k & 127) == 0
        and s_cols <= 65535
        and (x_contig.data_ptr() & 15) == 0
    ):
        runner_key: tuple[Any, ...] = (8, True, False) if floor_f == _SCALE_FLOOR else (8, True, False, floor_f)
        runner = _ACT_QUANT_RUNNERS.get(runner_key)
        if runner is None:
            runner = _get_sm100_act_quant_packed_runner(amax_floor=floor_f)
        runner(x_contig, q, s)
        return q, s

    block_m = 1 if m <= 16 else (4 if m <= 256 else 8)
    _fp8_quant_act_1x128_packed_ue8m0_kernel[(triton.cdiv(m, block_m), s_cols)](
        x_contig,
        q,
        s,
        m,
        k,
        x_contig.stride(0),
        q.stride(0),
        s.stride(0),
        s.stride(1),
        BLOCK_M=block_m,
        BLOCK_K=FP8_BLOCK_SIZE,
        AMAX_FLOOR=floor_f,
        num_warps=4,
        num_stages=2,
    )
    return q, s


def fp8_quantize_act_1x128(
    x: torch.Tensor,
    *,
    use_ue8m0: bool = True,
    pack_ue8m0: bool = False,
    amax_floor: float = _SCALE_FLOOR,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize ``[M, K]`` activations per ``1x128`` block with MN-major TMA scales.

    Each ``(m, k_block)`` tile computes its scale independently of every other
    row and batch size, preserving strict 0-ULP batch/position invariance.
    """
    if x.ndim != 2:
        raise ValueError(f"fp8_quantize_act_1x128 expected 2D tensor, got {tuple(x.shape)}")
    if pack_ue8m0 and not use_ue8m0:
        raise ValueError("pack_ue8m0=True requires use_ue8m0=True")
    m, k = x.shape
    k_blocks = (k + FP8_BLOCK_SIZE - 1) >> 7
    s_cols = (k_blocks + 3) >> 2 if pack_ue8m0 else k_blocks
    s_dtype = torch.int32 if pack_ue8m0 else torch.float32
    dev = x.device
    floor_f = float(amax_floor)
    if m == 0:
        return (
            torch.empty((0, k), dtype=torch.float8_e4m3fn, device=dev),
            torch.empty((0, s_cols), dtype=s_dtype, device=dev),
        )

    if x.is_cuda:
        dev_idx = dev.index
        need_dev_ctx = dev_idx is not None and torch.cuda.current_device() != dev_idx
        if pack_ue8m0 and k > 0 and (k & 127) == 0 and x.dtype is torch.bfloat16 and is_sm100(dev):
            if need_dev_ctx:
                with torch.cuda.device(dev):
                    return _fp8_quantize_act_1x128_packed_sm100_fast(x, amax_floor=floor_f)
            return _fp8_quantize_act_1x128_packed_sm100_fast(x, amax_floor=floor_f)

        x_contig = x if x.is_contiguous() else x.contiguous()
        q = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=dev)
        aligned_m = (m + 3) & ~3
        s = torch.empty_strided((m, s_cols), (1, aligned_m), dtype=s_dtype, device=dev)

        def _launch_triton() -> None:
            if pack_ue8m0:
                block_m = 1 if m <= 16 else (4 if m <= 256 else 8)
                _fp8_quant_act_1x128_packed_ue8m0_kernel[(triton.cdiv(m, block_m), s_cols)](
                    x_contig,
                    q,
                    s,
                    m,
                    k,
                    x_contig.stride(0),
                    q.stride(0),
                    s.stride(0),
                    s.stride(1),
                    BLOCK_M=block_m,
                    BLOCK_K=FP8_BLOCK_SIZE,
                    AMAX_FLOOR=floor_f,
                    num_warps=4,
                    num_stages=2,
                )
            else:
                _fp8_quant_act_1x128_kernel[(m, k_blocks)](
                    x_contig,
                    q,
                    s,
                    m,
                    k,
                    x_contig.stride(0),
                    q.stride(0),
                    s.stride(0),
                    s.stride(1),
                    BLOCK_K=FP8_BLOCK_SIZE,
                    USE_UE8M0=use_ue8m0,
                    AMAX_FLOOR=floor_f,
                    num_warps=4,
                )

        if need_dev_ctx:
            with torch.cuda.device(dev):
                _launch_triton()
        else:
            _launch_triton()
        return q, s

    # CPU reference fallback for contract/shape testing without CUDA.
    x_contig = x if x.is_contiguous() else x.contiguous()
    padded_k = k_blocks * FP8_BLOCK_SIZE
    x_f32 = x_contig.to(torch.float32)
    if padded_k != k:
        x_f32 = torch.nn.functional.pad(x_f32, (0, padded_k - k))
    blocks = x_f32.view(m, k_blocks, FP8_BLOCK_SIZE)
    amax = blocks.abs().amax(dim=-1).clamp(min=floor_f)
    scale = amax / FP8_MAX
    if use_ue8m0:
        scale = ceil_to_ue8m0_tensor(scale)
    q_blocks = (blocks / scale.unsqueeze(-1)).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    q = q_blocks.view(m, padded_k)[:, :k].contiguous()
    if pack_ue8m0:
        exp = (scale.view(torch.int32) >> 23) & 0xFF
        pad_cols = s_cols * 4 - k_blocks
        if pad_cols:
            exp = torch.nn.functional.pad(exp, (0, pad_cols), value=0)
        exp4 = exp.view(m, s_cols, 4)
        packed = (
            exp4[..., 0]
            | (exp4[..., 1] << 8)
            | (exp4[..., 2] << 16)
            | (exp4[..., 3] << 24)
        ).to(torch.int32)
        return q, packed
    return q, scale


def prepare_fp8_weight_for_deepgemm(
    w_fp8: torch.Tensor,
    w_scale: torch.Tensor,
    *,
    use_ue8m0: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Ensure FP8 weight is contiguous and transform scales into DeepGEMM layout."""
    w_q = w_fp8 if w_fp8.is_contiguous() else w_fp8.contiguous()
    if w_q.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D FP8 weight, got {tuple(w_q.shape)}")
    mn = w_q.shape[-2]
    k = w_q.shape[-1]
    if k % FP8_BLOCK_SIZE != 0:
        raise ValueError(
            f"FP8 W8A8 weight inner dimension K must be a multiple of 128, got K={k}"
        )
    if not w_q.is_cuda:
        return w_q, w_scale
    deep_gemm = _load_fp8_deep_gemm()
    num_groups = w_q.shape[0] if w_q.ndim == 3 else None
    scale_req = deep_gemm.transform_sf_into_required_layout(
        w_scale if w_scale.is_contiguous() else w_scale.contiguous(),
        mn=mn,
        k=k,
        recipe=(1, FP8_BLOCK_SIZE, FP8_BLOCK_SIZE),
        num_groups=num_groups,
        is_sfa=False,
        disable_ue8m0_cast=not use_ue8m0,
    )
    return w_q, scale_req


def fp8_quantize_weight_128x128(
    weight: torch.Tensor,
    *,
    use_ue8m0: bool = True,
    round_bf16: bool = True,
    transform_for_deepgemm: bool = True,
    amax_floor: float = _SCALE_FLOOR,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2D ``[N, K]`` or 3D ``[E, N, K]`` weight into 128x128 FP8 E4M3."""
    if weight.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D weight, got {tuple(weight.shape)}")
    is_2d = weight.ndim == 2
    w_3d = weight.unsqueeze(0) if is_2d else weight
    b, n, k = w_3d.shape
    n_tiles = math.ceil(n / FP8_BLOCK_SIZE)
    k_tiles = math.ceil(k / FP8_BLOCK_SIZE)
    floor_f = float(amax_floor)

    if w_3d.dtype == torch.float8_e4m3fn:
        raise TypeError("fp8_quantize_weight_128x128 expects unquantized FP32/BF16/FP16 weights")

    if w_3d.is_cuda:
        dev = weight.device
        dev_idx = dev.index
        need_dev_ctx = dev_idx is not None and torch.cuda.current_device() != dev_idx
        w_contig = w_3d if w_3d.is_contiguous() else w_3d.contiguous()

        # Fused SM100 CuTe AOT path: quantize + emit DeepGEMM packed INT32 UE8M0 in one kernel.
        if (
            floor_f == _SCALE_FLOOR
            and use_ue8m0
            and transform_for_deepgemm
            and b > 0
            and n > 0
            and k > 0
            and (k & 127) == 0
            and n_tiles <= 65535
            and b <= 65535
            and (w_contig.dtype is torch.bfloat16 or (w_contig.dtype is torch.float32 and round_bf16))
            and (w_contig.data_ptr() & 15) == 0
            and is_sm100(dev)
        ):
            in_f32 = w_contig.dtype is torch.float32
            k_packed = (k + 511) >> 9
            aligned_n = (n + 3) & ~3
            q = torch.empty((b, n, k), dtype=torch.float8_e4m3fn, device=dev)
            s_req = torch.empty_strided(
                (b, n, k_packed),
                (aligned_n * k_packed, 1, aligned_n),
                dtype=torch.int32,
                device=dev,
            )
            use_256 = (not in_f32) and b > 1 and (w_contig.data_ptr() & 31) == 0
            if in_f32:
                runner = _WEIGHT_QUANT_F32_RUNNER
            elif use_256:
                runner = _WEIGHT_QUANT_BF16_256_RUNNER
            else:
                runner = _WEIGHT_QUANT_BF16_RUNNER
            if runner is None:
                runner = _get_sm100_weight_quant_runner(in_f32, use_256ld=use_256)
            if need_dev_ctx:
                with torch.cuda.device(dev):
                    runner(w_contig, q, s_req)
            else:
                runner(w_contig, q, s_req)
            if is_2d:
                return q.squeeze(0), s_req.squeeze(0)
            return q, s_req

        q = torch.empty((b, n, k), dtype=torch.float8_e4m3fn, device=dev)
        s = torch.empty((b, n_tiles, k_tiles), dtype=torch.float32, device=dev)
        grid = (n_tiles * k_tiles, b)

        def _launch_w_triton() -> None:
            _fp8_quant_weight_128x128_kernel[grid](
                w_contig,
                q,
                s,
                n,
                k,
                w_contig.stride(0),
                w_contig.stride(1),
                w_contig.stride(2),
                q.stride(0),
                q.stride(1),
                q.stride(2),
                s.stride(0),
                s.stride(1),
                s.stride(2),
                ROUND_BF16=round_bf16 and w_contig.dtype != torch.bfloat16,
                USE_UE8M0=use_ue8m0,
                BLOCK_N=FP8_BLOCK_SIZE,
                BLOCK_K=FP8_BLOCK_SIZE,
                AMAX_FLOOR=floor_f,
                num_warps=4,
            )

        if need_dev_ctx:
            with torch.cuda.device(dev):
                _launch_w_triton()
        else:
            _launch_w_triton()
    else:
        w_work = w_3d.to(torch.bfloat16) if (round_bf16 and w_3d.dtype != torch.bfloat16) else w_3d
        w_f32 = w_work.to(torch.float32)
        pad_n = n_tiles * FP8_BLOCK_SIZE - n
        pad_k = k_tiles * FP8_BLOCK_SIZE - k
        if pad_n or pad_k:
            w_f32 = torch.nn.functional.pad(w_f32, (0, pad_k, 0, pad_n))
        tiled = w_f32.view(b, n_tiles, FP8_BLOCK_SIZE, k_tiles, FP8_BLOCK_SIZE)
        amax = tiled.abs().amax(dim=(2, 4)).clamp(min=floor_f)
        s = amax / FP8_MAX
        if use_ue8m0:
            s = ceil_to_ue8m0_tensor(s)
        q_tiled = (tiled / s[:, :, None, :, None]).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
        q = q_tiled.view(b, n_tiles * FP8_BLOCK_SIZE, k_tiles * FP8_BLOCK_SIZE)[:, :n, :k].contiguous()

    if is_2d:
        q = q.squeeze(0)
        s = s.squeeze(0)
    if transform_for_deepgemm and weight.is_cuda:
        return prepare_fp8_weight_for_deepgemm(q, s, use_ue8m0=use_ue8m0)
    return q, s


def unpack_fp8_weight_ue8m0_scales(
    packed_scale: torch.Tensor,
    *,
    n: int,
    k: int,
) -> torch.Tensor:
    """Unpack DeepGEMM packed INT32 UE8M0 weight scales ``[..., N, ceil(K/512)]`` to FP32 ``[..., ceil(N/128), ceil(K/128)]``."""
    n_tiles = math.ceil(n / FP8_BLOCK_SIZE)
    k_tiles = math.ceil(k / FP8_BLOCK_SIZE)
    if packed_scale.dtype is not torch.int32:
        expected_tail = (n_tiles, k_tiles)
        if tuple(packed_scale.shape[-2:]) != expected_tail:
            raise ValueError(
                f"Unexpected FP32 weight scale shape {tuple(packed_scale.shape)} for (N={n}, K={k})"
            )
        return packed_scale.to(torch.float32).contiguous()

    k_packed = math.ceil(k_tiles / 4)
    if packed_scale.ndim not in (2, 3) or tuple(packed_scale.shape[-2:]) != (n, k_packed):
        raise ValueError(
            f"Unexpected packed INT32 UE8M0 scale shape {tuple(packed_scale.shape)} "
            f"for (N={n}, K={k}) (expected trailing {(n, k_packed)})"
        )
    tile_words = packed_scale[..., ::FP8_BLOCK_SIZE, :]
    shifts = torch.tensor((0, 8, 16, 24), dtype=torch.int32, device=tile_words.device)
    exp_bytes = ((tile_words.unsqueeze(-1) >> shifts) & 0xFF).reshape(
        *tile_words.shape[:-1], k_packed * 4
    )[..., :k_tiles]
    return (exp_bytes << 23).to(torch.int32).view(torch.float32).contiguous()


def dequant_fp8_weight_blocks(
    qdata: torch.Tensor,
    scale: torch.Tensor,
    *,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize 2D ``[N, K]`` or 3D ``[E, N, K]`` 128x128 block-wise FP8 weights back to BF16/FP32."""
    if qdata.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D FP8 weight, got {tuple(qdata.shape)}")
    is_2d = qdata.ndim == 2
    q_3d = qdata.unsqueeze(0) if is_2d else qdata
    e, n, k = q_3d.shape
    bs = FP8_BLOCK_SIZE
    pad_n = _align_up(n, bs) - n
    pad_k = _align_up(k, bs) - k
    q_f32 = q_3d.to(torch.float32)
    if pad_n or pad_k:
        q_f32 = torch.nn.functional.pad(q_f32, (0, pad_k, 0, pad_n))
    n_tiles = q_f32.shape[1] // bs
    k_tiles = q_f32.shape[2] // bs
    s_in = scale.unsqueeze(0) if (is_2d and scale.ndim == 2) else scale
    if s_in.dtype is torch.int32:
        s_3d = unpack_fp8_weight_ue8m0_scales(s_in, n=n, k=k)
    else:
        s_3d = s_in.to(torch.float32)
    if s_3d.shape != (e, n_tiles, k_tiles):
        raise ValueError(
            f"Unexpected FP8 scale shape {tuple(s_3d.shape)} for weight {tuple(qdata.shape)}"
        )
    out = q_f32.view(e, n_tiles, bs, k_tiles, bs) * s_3d[:, :, None, :, None]
    result = out.view(e, n_tiles * bs, k_tiles * bs)[:, :n, :k].to(dtype).contiguous()
    return result.squeeze(0) if is_2d else result


def is_fp8_weight_carrier(weight: Any) -> bool:
    """Return True for FP8 weight wrappers (``FP8ExpertWeight`` / ``Glm5Fp8Weight``)."""
    return hasattr(weight, "qdata") and (
        hasattr(weight, "scale_packed")
        or hasattr(weight, "scale_req")
        or hasattr(weight, "scale")
        or hasattr(weight, "scale_fp32")
    )


def extract_fp8_weight_for_deepgemm(
    weight: Any,
    *,
    use_ue8m0: bool = True,
    allow_tuple: bool = False,
    weight_label: str = "FP8",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return DeepGEMM-ready ``(qdata, scale_packed)`` from a wrapper, optional tuple, or BF16/FP32 weight."""
    if hasattr(weight, "to_local") and not is_fp8_weight_carrier(weight):
        weight = weight.to_local()
    if is_fp8_weight_carrier(weight):
        qdata = weight.qdata
        if qdata.dtype is torch.uint8:
            qdata = qdata.view(torch.float8_e4m3fn)
        if not qdata.is_contiguous():
            qdata = qdata.contiguous()
        scale_packed = getattr(weight, "scale_packed", None)
        if scale_packed is None:
            scale_packed = getattr(weight, "scale_req", None)
        if scale_packed is not None and scale_packed.dtype is torch.int32:
            if not use_ue8m0:
                raise ValueError(
                    f"Packed INT32 UE8M0 scale on {type(weight).__name__} requires use_ue8m0=True"
                )
            return qdata, scale_packed
        scale_t = getattr(weight, "scale", None)
        if scale_t is None:
            scale_t = getattr(weight, "scale_fp32", None)
        if scale_t is None:
            raise ValueError(f"FP8 weight carrier {type(weight)!r} missing usable scale tensor")
        if scale_t.dtype is torch.int32:
            if not use_ue8m0:
                raise ValueError(
                    f"Packed INT32 UE8M0 scale on {type(weight).__name__} requires use_ue8m0=True"
                )
            return qdata, scale_t
        return prepare_fp8_weight_for_deepgemm(qdata, scale_t, use_ue8m0=use_ue8m0)
    if allow_tuple and isinstance(weight, tuple) and len(weight) == 2:
        q_in, s_in = weight
        if q_in.dtype is torch.uint8:
            q_in = q_in.view(torch.float8_e4m3fn)
        qdata = q_in if q_in.is_contiguous() else q_in.contiguous()
        if s_in.dtype is torch.int32:
            if not use_ue8m0:
                raise ValueError("Packed INT32 UE8M0 scale tuple requires use_ue8m0=True")
            return qdata, s_in
        return prepare_fp8_weight_for_deepgemm(qdata, s_in, use_ue8m0=use_ue8m0)
    if isinstance(weight, torch.Tensor):
        return fp8_quantize_weight_128x128(
            weight,
            use_ue8m0=use_ue8m0,
            round_bf16=True,
            transform_for_deepgemm=True,
        )
    raise TypeError(f"Unsupported {weight_label} weight type {type(weight)!r}")


_RMSNORM_QUANT_RUNNERS: dict[tuple[Any, ...], Any] = {}


def _build_sm100_rmsnorm_fp8_op(
    n_warps: int,
    hidden: int,
    eps: float,
    *,
    w_in_smem: bool,
) -> Any:
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.typing import Uint32 as U32

    from ..cute_ptx_math import (
        _fma_rn,
        _pack_bf16x2,
        _unpack_bf16x2,
        _warp_sum_f32,
        fp8_pack_qwarp_exps,
        fp8_quant16_bf16_qwarp_ue8m0,
        rsqrt_approx_ftz_f32,
    )
    from ..cute_ptx_mem import (
        _ld_v4,
        ld_global_v4_f32,
        st_global_cs_u32,
        st_global_cs_v4_u32,
    )

    @cute.jit
    def _ld_cs(addr_i64):
        return _ld_v4(
            cutlass.Int64(addr_i64).ir_value(),
            "ld.global.cs.v4.u32 {$0,$1,$2,$3}, [$4];",
            U32,
        )

    threads = n_warps * 32
    inv_h = float(1.0 / hidden)
    eps_f = float(eps)
    smem_bytes = max(256, n_warps * 8 + 64 + (hidden * 4 if w_in_smem else 0))

    class _Sm100RmsNormFp8Fused:
        @cute.jit
        def __call__(self, mX, mW, mQ, mS, grid_m, stream):
            m = cute.size(mX, mode=[0])
            s_stride_k = mS.stride[1]
            self.kernel(mX, mW, mQ, mS, m, s_stride_k, grid_m).launch(
                grid=(grid_m, 1, 1),
                block=(threads, 1, 1),
                smem=smem_bytes,
                stream=stream,
            )

        @cute.kernel
        def kernel(self, mX, mW, mQ, mS, m, s_stride_k, grid_m):
            tidx, _, _ = cute.arch.thread_idx()
            bid, _, _ = cute.arch.block_idx()
            warp_id = tidx >> 5
            lane_id = tidx & 31
            h64 = cutlass.Int64(hidden)
            m64 = cutlass.Int64(m)
            step = cutlass.Int64(grid_m)
            col_elem = cutlass.Int64(tidx << 4)
            x_base = mX.iterator.toint() + col_elem * cutlass.Int64(2)
            q_base = mQ.iterator.toint() + col_elem
            s_base = mS.iterator.toint() + cutlass.Int64(warp_id) * cutlass.Int64(s_stride_k) * cutlass.Int64(4)
            w_addr = mW.iterator.toint() + col_elem * cutlass.Int64(4)

            smem = cutlass.memory.SmemAllocator()
            s_sum = smem.allocate_tensor(cutlass.Float32, cute.make_layout((2, n_warps)), byte_alignment=16)

            if cutlass.const_expr(w_in_smem):
                # Keep FP32 W in SMEM (0 extra regs -> 5 CTAs/SM at H>=5120).
                s_w = smem.allocate_tensor(cutlass.Float32, cute.make_layout((threads, 16)), byte_alignment=16)
                wt0, wt1, wt2, wt3 = ld_global_v4_f32(w_addr)
                s_w[tidx, 0] = wt0; s_w[tidx, 1] = wt1; s_w[tidx, 2] = wt2; s_w[tidx, 3] = wt3
                wt4, wt5, wt6, wt7 = ld_global_v4_f32(w_addr + cutlass.Int64(16))
                s_w[tidx, 4] = wt4; s_w[tidx, 5] = wt5; s_w[tidx, 6] = wt6; s_w[tidx, 7] = wt7
                wt8, wt9, wt10, wt11 = ld_global_v4_f32(w_addr + cutlass.Int64(32))
                s_w[tidx, 8] = wt8; s_w[tidx, 9] = wt9; s_w[tidx, 10] = wt10; s_w[tidx, 11] = wt11
                wt12, wt13, wt14, wt15 = ld_global_v4_f32(w_addr + cutlass.Int64(48))
                s_w[tidx, 12] = wt12; s_w[tidx, 13] = wt13; s_w[tidx, 14] = wt14; s_w[tidx, 15] = wt15
                row = cutlass.Int64(bid)
                if row < m64:
                    xa = x_base + row * (h64 << 1)
                    u0, u1, u2, u3 = _ld_cs(xa)
                    u4, u5, u6, u7 = _ld_cs(xa + cutlass.Int64(16))
                    st = cutlass.Int32(0)
                    while row < m64:
                        f0, f1 = _unpack_bf16x2(u0); f2, f3 = _unpack_bf16x2(u1)
                        f4, f5 = _unpack_bf16x2(u2); f6, f7 = _unpack_bf16x2(u3)
                        f8, f9 = _unpack_bf16x2(u4); f10, f11 = _unpack_bf16x2(u5)
                        f12, f13 = _unpack_bf16x2(u6); f14, f15 = _unpack_bf16x2(u7)
                        ss = _fma_rn(f0, f0, f1 * f1)
                        ss = _fma_rn(f2, f2, ss); ss = _fma_rn(f3, f3, ss)
                        ss = _fma_rn(f4, f4, ss); ss = _fma_rn(f5, f5, ss)
                        ss = _fma_rn(f6, f6, ss); ss = _fma_rn(f7, f7, ss)
                        ss = _fma_rn(f8, f8, ss); ss = _fma_rn(f9, f9, ss)
                        ss = _fma_rn(f10, f10, ss); ss = _fma_rn(f11, f11, ss)
                        ss = _fma_rn(f12, f12, ss); ss = _fma_rn(f13, f13, ss)
                        ss = _fma_rn(f14, f14, ss); ss = _fma_rn(f15, f15, ss)
                        ws = _warp_sum_f32(ss)
                        if lane_id == 0:
                            s_sum[st, warp_id] = ws
                        cute.arch.barrier()
                        total = cutlass.Float32(0.0)
                        for j in cutlass.range_constexpr(n_warps):
                            total = total + s_sum[st, j]
                        inv = rsqrt_approx_ftz_f32(total * cutlass.Float32(inv_h) + cutlass.Float32(eps_f))
                        g0, g1 = _unpack_bf16x2(u0); g2, g3 = _unpack_bf16x2(u1)
                        g4, g5 = _unpack_bf16x2(u2); g6, g7 = _unpack_bf16x2(u3)
                        g8, g9 = _unpack_bf16x2(u4); g10, g11 = _unpack_bf16x2(u5)
                        g12, g13 = _unpack_bf16x2(u6); g14, g15 = _unpack_bf16x2(u7)
                        nxt = row + step
                        if nxt < m64:
                            xn = x_base + nxt * (h64 << 1)
                            u0, u1, u2, u3 = _ld_cs(xn)
                            u4, u5, u6, u7 = _ld_cs(xn + cutlass.Int64(16))
                        y0 = _pack_bf16x2(g0 * inv * s_w[tidx, 0], g1 * inv * s_w[tidx, 1])
                        y1 = _pack_bf16x2(g2 * inv * s_w[tidx, 2], g3 * inv * s_w[tidx, 3])
                        y2 = _pack_bf16x2(g4 * inv * s_w[tidx, 4], g5 * inv * s_w[tidx, 5])
                        y3 = _pack_bf16x2(g6 * inv * s_w[tidx, 6], g7 * inv * s_w[tidx, 7])
                        y4 = _pack_bf16x2(g8 * inv * s_w[tidx, 8], g9 * inv * s_w[tidx, 9])
                        y5 = _pack_bf16x2(g10 * inv * s_w[tidx, 10], g11 * inv * s_w[tidx, 11])
                        y6 = _pack_bf16x2(g12 * inv * s_w[tidx, 12], g13 * inv * s_w[tidx, 13])
                        y7 = _pack_bf16x2(g14 * inv * s_w[tidx, 14], g15 * inv * s_w[tidx, 15])
                        q0, q1, q2, q3, e_raw = fp8_quant16_bf16_qwarp_ue8m0(
                            y0, y1, y2, y3, y4, y5, y6, y7, amax_floor=_SCALE_FLOOR
                        )
                        st_global_cs_v4_u32(q_base + row * h64, q0, q1, q2, q3)
                        packed = fp8_pack_qwarp_exps(e_raw)
                        if lane_id == 0:
                            st_global_cs_u32(s_base + row * cutlass.Int64(4), packed)
                        row = nxt
                        st = st ^ cutlass.Int32(1)
            else:
                w0, w1, w2, w3 = ld_global_v4_f32(w_addr)
                w4, w5, w6, w7 = ld_global_v4_f32(w_addr + cutlass.Int64(16))
                w8, w9, w10, w11 = ld_global_v4_f32(w_addr + cutlass.Int64(32))
                w12, w13, w14, w15 = ld_global_v4_f32(w_addr + cutlass.Int64(48))
                row_i = cutlass.Int32(bid)
                m_i = cutlass.Int32(m)
                step_i = cutlass.Int32(grid_m)
                if row_i < m_i:
                    xa = x_base + cutlass.Int64(row_i) * (h64 << 1)
                    u0, u1, u2, u3 = _ld_cs(xa)
                    u4, u5, u6, u7 = _ld_cs(xa + cutlass.Int64(16))
                    st = cutlass.Int32(0)
                    while row_i < m_i:
                        f0, f1 = _unpack_bf16x2(u0); f2, f3 = _unpack_bf16x2(u1)
                        f4, f5 = _unpack_bf16x2(u2); f6, f7 = _unpack_bf16x2(u3)
                        f8, f9 = _unpack_bf16x2(u4); f10, f11 = _unpack_bf16x2(u5)
                        f12, f13 = _unpack_bf16x2(u6); f14, f15 = _unpack_bf16x2(u7)
                        ss = (f0*f0 + f1*f1 + f2*f2 + f3*f3 + f4*f4 + f5*f5 + f6*f6 + f7*f7
                              + f8*f8 + f9*f9 + f10*f10 + f11*f11 + f12*f12 + f13*f13 + f14*f14 + f15*f15)
                        ws = _warp_sum_f32(ss)
                        if lane_id == 0:
                            s_sum[st, warp_id] = ws
                        cute.arch.barrier()
                        nxt_i = row_i + step_i
                        if cutlass.const_expr(hidden == 4608):
                            # Re-unpack after barrier drops 8 live regs across sync -> <=56 regs (4 CTAs/SM) without m_spec.
                            g0, g1 = _unpack_bf16x2(u0); g2, g3 = _unpack_bf16x2(u1)
                            g4, g5 = _unpack_bf16x2(u2); g6, g7 = _unpack_bf16x2(u3)
                            g8, g9 = _unpack_bf16x2(u4); g10, g11 = _unpack_bf16x2(u5)
                            g12, g13 = _unpack_bf16x2(u6); g14, g15 = _unpack_bf16x2(u7)
                            if nxt_i < m_i:
                                xn = x_base + cutlass.Int64(nxt_i) * (h64 << 1)
                                u0, u1, u2, u3 = _ld_cs(xn)
                                u4, u5, u6, u7 = _ld_cs(xn + cutlass.Int64(16))
                            total = cutlass.Float32(0.0)
                            for j in cutlass.range_constexpr(n_warps):
                                total = total + s_sum[st, j]
                            inv = rsqrt_approx_ftz_f32(total * cutlass.Float32(inv_h) + cutlass.Float32(eps_f))
                            y0 = _pack_bf16x2(g0 * inv * w0, g1 * inv * w1)
                            y1 = _pack_bf16x2(g2 * inv * w2, g3 * inv * w3)
                            y2 = _pack_bf16x2(g4 * inv * w4, g5 * inv * w5)
                            y3 = _pack_bf16x2(g6 * inv * w6, g7 * inv * w7)
                            y4 = _pack_bf16x2(g8 * inv * w8, g9 * inv * w9)
                            y5 = _pack_bf16x2(g10 * inv * w10, g11 * inv * w11)
                            y6 = _pack_bf16x2(g12 * inv * w12, g13 * inv * w13)
                            y7 = _pack_bf16x2(g14 * inv * w14, g15 * inv * w15)
                        else:
                            if nxt_i < m_i:
                                xn = x_base + cutlass.Int64(nxt_i) * (h64 << 1)
                                u0, u1, u2, u3 = _ld_cs(xn)
                                u4, u5, u6, u7 = _ld_cs(xn + cutlass.Int64(16))
                            total = cutlass.Float32(0.0)
                            for j in cutlass.range_constexpr(n_warps):
                                total = total + s_sum[st, j]
                            inv = rsqrt_approx_ftz_f32(total * cutlass.Float32(inv_h) + cutlass.Float32(eps_f))
                            y0 = _pack_bf16x2(f0 * inv * w0, f1 * inv * w1)
                            y1 = _pack_bf16x2(f2 * inv * w2, f3 * inv * w3)
                            y2 = _pack_bf16x2(f4 * inv * w4, f5 * inv * w5)
                            y3 = _pack_bf16x2(f6 * inv * w6, f7 * inv * w7)
                            y4 = _pack_bf16x2(f8 * inv * w8, f9 * inv * w9)
                            y5 = _pack_bf16x2(f10 * inv * w10, f11 * inv * w11)
                            y6 = _pack_bf16x2(f12 * inv * w12, f13 * inv * w13)
                            y7 = _pack_bf16x2(f14 * inv * w14, f15 * inv * w15)
                        q0, q1, q2, q3, e_raw = fp8_quant16_bf16_qwarp_ue8m0(
                            y0, y1, y2, y3, y4, y5, y6, y7, amax_floor=_SCALE_FLOOR
                        )
                        st_global_cs_v4_u32(q_base + cutlass.Int64(row_i) * h64, q0, q1, q2, q3)
                        packed = fp8_pack_qwarp_exps(e_raw)
                        if lane_id == 0:
                            st_global_cs_u32(s_base + cutlass.Int64(row_i) * cutlass.Int64(4), packed)
                        row_i = nxt_i
                        st = st ^ cutlass.Int32(1)

    return _Sm100RmsNormFp8Fused()


def _get_sm100_rmsnorm_fp8_runner(hidden: int, eps: float, device: torch.device, m: int | None = None) -> Any:
    del m
    # Keep FP32 W in SMEM only for H>=5120 (5 CTAs/SM at 40 regs); H=4608 stays reg-resident
    # with unpack-after-barrier + Int32 row/step to avoid the dynamic m_spec=None spill cliff.
    w_in_smem = hidden >= 5120
    m_spec = None
    opt_opts = "--enable-tvm-ffi" if hidden == 4608 else "--enable-tvm-ffi --opt-level 3"
    key = (int(hidden), float(eps), bool(w_in_smem), m_spec)
    runner = _RMSNORM_QUANT_RUNNERS.get(key)
    if runner is not None:
        return runner
    with _CUTE_COMPILE_LOCK:
        runner = _RMSNORM_QUANT_RUNNERS.get(key)
        if runner is not None:
            return runner
        common_dir = Path(__file__).resolve().parents[1]

        def _build() -> Any:
            import cutlass
            import cutlass.cute as cute

            op = _build_sm100_rmsnorm_fp8_op(hidden // 512, hidden, eps, w_in_smem=w_in_smem)
            m_sym = cute.sym_int() if m_spec is None else m_spec
            sstride_sym = cute.sym_int64(divisibility=4) if m_spec is None else ((m_spec + 3) & ~3)
            mX = cute.runtime.make_fake_tensor(cutlass.BFloat16, (m_sym, hidden), stride=(hidden, 1), assumed_align=16)
            mW = cute.runtime.make_fake_tensor(cutlass.Float32, (hidden,), stride=(1,), assumed_align=16)
            mQ = cute.runtime.make_fake_tensor(cutlass.Float8E4M3FN, (m_sym, hidden), stride=(hidden, 1), assumed_align=16)
            mS = cute.runtime.make_fake_tensor(cutlass.Int32, (m_sym, hidden // 512), stride=(1, sstride_sym), assumed_align=16)
            stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
            return cute.compile(op, mX, mW, mQ, mS, cutlass.Int32(1), stream, options=opt_opts)

        with torch.cuda.device(device):
            runner = load_or_compile_cute_aot(
                key_parts=("sm100_rmsnorm_fp8_1x128_v4", hidden, f"{float(eps):.6e}", int(w_in_smem), -1 if m_spec is None else m_spec),
                source_files=(Path(__file__), common_dir / "cute_ptx_mem.py", common_dir / "cute_ptx_math.py"),
                compile_options=opt_opts,
                enable_tvm_ffi=True,
                build_fn=_build,
            )
        _RMSNORM_QUANT_RUNNERS[key] = runner
        return runner


def sm100_rmsnorm_fp8_quantize_1x128_packed(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused 0-ULP SM100 persistent CuTe RMSNorm + 1x128 packed-UE8M0 FP8 quantization."""
    x_c = x if x.is_contiguous() else x.contiguous()
    w_c = weight if (weight.dtype is torch.float32 and weight.is_contiguous()) else weight.to(torch.float32).contiguous()
    m, h = x_c.shape
    dev = x_c.device
    if (
        m > 0
        and x_c.is_cuda
        and x_c.dtype is torch.bfloat16
        and is_sm100(dev)
        and (h % 512) == 0
        and 512 <= h <= 8192
        and (x_c.data_ptr() & 15) == 0
        and (w_c.data_ptr() & 15) == 0
    ):
        from ..arch import sm_count

        s_cols = h >> 9
        aligned_m = (m + 3) & ~3
        q = torch.empty((m, h), dtype=torch.float8_e4m3fn, device=dev)
        s = torch.empty_strided((m, s_cols), (1, aligned_m), dtype=torch.int32, device=dev)
        grid_mult = 4 if h >= 4096 else 6
        grid_m = min(int(m), int(sm_count(dev)) * grid_mult)
        runner = _get_sm100_rmsnorm_fp8_runner(h, float(eps), dev, m=int(m))
        runner(x_c, w_c, q, s, grid_m)
        return q, s

    from ..rms_norm import sm100_rms_norm_forward

    return _fp8_quantize_act_1x128_packed_sm100_fast(sm100_rms_norm_forward(x_c, w_c, eps))


__all__ = [
    "FP8_BLOCK_SIZE",
    "FP8_BWD_SCALE_FLOOR",
    "FP8_MAX",
    "ceil_to_ue8m0_tensor",
    "clear_fp8_stream_scratch",
    "dequant_fp8_weight_blocks",
    "effective_fp8_scratch_max_bytes",
    "extract_fp8_weight_for_deepgemm",
    "fp8_quantize_act_1x128",
    "fp8_quantize_weight_128x128",
    "is_fp8_weight_carrier",
    "prepare_fp8_weight_for_deepgemm",
    "sm100_rmsnorm_fp8_quantize_1x128_packed",
    "unpack_fp8_weight_ue8m0_scales",
]
