# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""0-ULP BF16/FP32 Absorbed Sparse MLA kernels for GLM-5 / GLM-5.3 on SM100.

Implements bitwise-identical (``P == D == F``, ``diff_bits == 0``) Absorbed
Sparse Multi-Head Latent Attention (MLA) forward, paged KV-cache writer,
0-ULP batched absorption/projection GEMMs, and autograd backward across:

* Paged BF16 latent KV-cache writes (:func:`glm5_mla_write_kv_cache`);
* 0-ULP batched query absorption (:func:`glm5_mla_absorb_q`) and value
  output projection (:func:`glm5_mla_project_v`) with exact autograd backward;
* Contiguous / packed varlen forward (:func:`glm5_sparse_mla_forward_contiguous`);
* Paged decode & chunked paged prefill (:func:`glm5_sparse_mla_forward_paged`);
* Autograd training wrapper (:func:`glm5_sparse_mla_autograd`) combining the
  exact 0-ULP contiguous forward with the native SM100 CuTe ``tcgen05``
  FP8 E4M3 sparse backward (and Triton fallback for non-SM100 / ``H > 64``).

Frozen 0-ULP arithmetic contract (identical for every query token and head
across contiguous ``P``/``F``, paged decode ``D``, chunked paged prefill,
virtual-split vs explicit split-KV, batch size ``B=1`` vs ``B=N``, shuffled
page blocks, ``+1`` lengths, and ``-1`` sentinels):

1. Partition ``[0, K_top)`` into fixed ``R_SPARSE = 512``-slot regions
   ``r = 0, 1, ..., ceil(K_top / 512) - 1`` (``8`` sub-tiles of ``64`` slots).
2. On SM100 (B200) for all ``H <= 64``, execute the 5-warpgroup (``640``-thread)
   CuTe DSL ``tcgen05.mma.ws`` (``CtaGroup.ONE``) + 4-warp NoPE / 2-warp RoPE
   TMA ``gather4`` kernel wired through :func:`load_or_compile_cute_aot` for
   **both** contiguous and paged paths so ``P == D == F`` (``diff_bits == 0``):
   * Load ``Q`` (512 NoPE + 64 RoPE) into TMEM concurrently with region-0
     active-subtile scanning, then stream 3-stage NoPE + 1-stage RoPE TMA
     ``gather4`` tiles into ``tcgen05.mma.ws`` (``TS 64x128`` QK accumulating
     RoPE followed by NoPE in fixed ``K = 16`` BF16 slices, overlapped across
     region boundaries with ``SS 64x256`` transposed FP32 ``PV`` using
     zero-copy ``sVt == sK_nope``).
   * Scale valid logits by ``sm_scale * log2(e)`` (``mul.rn.f32``), mask
     invalid / ``-1`` slots to ``-inf``, and run per-region online softmax
     using packed ``FADD2``/``FFMA2``, hardware ``ex2.approx.ftz.f32``,
     deterministic lazy rescaling (``_LAZY_RESCALE_LOG2 = 6.0``), deferred
     region-end cross-warp sum reduction, and single ``cvt.rn.bf16x2.f32``
     cast of ``P``: ``acc = acc * alpha + (P_bf16 @ V)``.
   * Dual-Correction warpgroups (``D[0..255]`` and ``D[256..511]``) normalize
     each non-empty region to ``(o_r = acc_r * rcp.rn(l_r), lse_r = m_r +
     __nv_log2f(l_r))`` and fold regions in strict ascending order
     ``r = 0, 1, ...`` in register-resident FP32 (zero L2 scratch in
     virtual-split, followed by coalesced SMEM-staged BF16 epilogue; exact
     identical FP32 fold in the vectorized split-KV merge kernel).
   * Normalize ``O_tot * rcp.rn(L_tot)`` (``0`` if all ``-1``) with a single
     ``cvt.rn.bf16x2.f32`` cast to BF16 and natural-log FP32
     ``lse = (M_tot + __nv_log2f(L_tot)) * ln(2)`` (``-inf`` if all ``-1``).
3. Non-SM100 GPUs or ``H > 64`` fall back to the Triton ``R_SPARSE = 512``
   implementation with the matching region-partitioned contract.

Acyclic boundary: imports strictly from ``invariant_kernel.kernels.common``
(never ``integrations/`` or other model kernels), uses zero non-I/O env knobs,
performs zero host synchronizations on all forward paths, uses ``int64`` row
and slot addressing, and is 100% CUDA Graph capture/replay safe.
"""

from __future__ import annotations

from pathlib import Path
import threading
from typing import Any

import torch
import triton
import triton.language as tl

from ..common.arch import is_sm100, is_sm103, sm_count
from ..common.checkpoint_frame import detect_checkpoint_phase
from ..common.cute_aot_cache import load_or_compile_cute_aot
from ._common import make_compiled_cache, triton_upper_bound_cu_seqlens

try:
    import cutlass
    import cutlass.cute as cute
    from cutlass import BFloat16, Boolean, Float32, Float8E4M3FN, Int32, Int64, Uint32
    from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05
    import cutlass.pipeline as pipeline
    from cutlass.utils import LayoutEnum
    import cutlass.utils.blackwell_helpers as sm100_utils
    from quack import copy_utils

    from ..common import cute_ptx_math as _ptx_math
    from ..common import cute_ptx_mem as _ptx_mem
    from ..common.cute_ptx_math import (
        _abs_f32,
        _add_rn,
        _bf16x16_max_bf16x2,
        _bf16x2_to_max_f32,
        _bitcast_f32_to_i32,
        _cvt_f32x4_to_e4m3x4,
        _ex2_ftz,
        _max_f32,
        _mul_rn,
        _nv_log2f,
        _pack_bf16x2,
        _quant8_bf16x2_with_inv_scale,
        _rcp_rn,
        _shfl_bfly_f32,
        _shfl_bfly_u32,
        _sub_rn,
        _unpack_bf16x2,
        _warp_redux_max_f32,
        tcgen05_mma_ws_ss as _mma_ws_ss,
        tcgen05_mma_ws_ts as _mma_ws_ts,
    )
    from ..common.cute_ptx_mem import (
        cp_async_ca_16,
        cp_async_commit,
        cp_async_wait_group,
        ld_global_cs_v4_u32,
        ld_global_f32,
        ld_global_s32,
        ld_global_v4_f32,
        ld_global_v4_u32,
        ld_shared_v4_f32,
        ld_shared_v4_u32,
        st_global_cs_v2_u32,
        st_global_cs_v4_f32,
        st_global_cs_v4_u32,
        st_global_u32,
        st_shared_u32,
        st_shared_v4_f32,
        st_shared_v4_u32 as _st_shared_v4_u32,
    )

    from . import _l2_ptx as _l2_ptx_mod
    from ._l2_ptx import (
        cp_async_cg_ef_16 as _cp_async_cg_ef_16,
        ld_global_nc_s32 as _ld_global_nc_s32,
        tma_gather4_evict_last as _tma_gather4_evict_last,
    )

    _HAS_SM100_CUTE = True
    _AOT_SOURCES: tuple[Path, ...] = (
        Path(__file__).resolve(),
        Path(_ptx_math.__file__).resolve(),
        Path(_ptx_mem.__file__).resolve(),
        Path(_l2_ptx_mod.__file__).resolve(),
    )
except Exception:  # pragma: no cover - CPU / non-CuTe environments
    _HAS_SM100_CUTE = False
    _AOT_SOURCES = (Path(__file__).resolve(),)

try:
    if not _HAS_SM100_CUTE:
        raise ImportError("SM100 CuTe unavailable")
    from cutlass import const_expr
    from quack import layout_utils
    from quack.compile_utils import make_fake_stream, make_fake_tensor as _quack_fake_tensor
    from quack.cute_dsl_utils import get_max_active_clusters
    from quack.gemm_default_epi import GemmDefaultEpiMixin, GemmDefaultSm100
    from quack.pipeline import PipelineTmaUmma, PipelineUmmaAsync
    from quack.tile_scheduler import (
        PersistenceMode,
        RasterOrderOption,
        TileScheduler,
        TileSchedulerOptions,
        WorkTileInfo,
        cluster_idx_from_block_idx,
    )

    _HAS_SM100_BATCHED_PROJ_CUTE = True
except Exception:  # pragma: no cover - CPU / minimal CuTe environments
    _HAS_SM100_BATCHED_PROJ_CUTE = False

# Official GLM-5.3 (`zai-org/GLM-5.3-BF16`) Absorbed Sparse MLA constants.
GLM5_MLA_NUM_HEADS: int = 64
GLM5_MLA_KV_LORA_RANK: int = 512
GLM5_MLA_QK_ROPE_HEAD_DIM: int = 64
GLM5_MLA_QK_NOPE_HEAD_DIM: int = 192
GLM5_MLA_V_HEAD_DIM: int = 256
GLM5_MLA_REGION_SIZE: int = 512
GLM5_MLA_DEFAULT_TOPK: int = 2048

_ABSORBED_QK_DIM: int = GLM5_MLA_KV_LORA_RANK + GLM5_MLA_QK_ROPE_HEAD_DIM
_TILE_N: int = 64
_LOG2E: float = 1.4426950408889634
_LN2_FLOAT: float = 0.6931471805599453
_LAZY_RESCALE_LOG2: float = 6.0
_LN2 = tl.constexpr(0.6931471805599453)
# Explicit split-KV L2-resident cap (64 MiB fits inside B200's 126 MiB L2).
_SPLIT_KV_MAX_WORKSPACE_BYTES: int = 64 * 1024 * 1024
_CUTE_COMPILE_OPTS: str = "--opt-level 3 --enable-tvm-ffi"
_EVICT_FIRST: int = 0x12F0000000000000


def _compiled_cache() -> tuple[threading.Lock, dict[tuple[Any, ...], Any]]:
    """Isolated cache holder preceding @cute.jit to prevent module-global ref cycles."""
    holder = getattr(_compiled_cache, "_state", None)
    if holder is None:
        holder = make_compiled_cache()
        _compiled_cache._state = holder  # type: ignore[attr-defined]
    return holder


# ============================================================================
# 1. Paged BF16 Latent KV-Cache Writer (`glm5_mla_write_kv_cache`)
# ============================================================================


@triton.jit(do_not_specialize=["total_tokens", "block_size"])
def _glm5_mla_write_kv_cache_kernel(
    c_kv_ptr,
    k_pe_ptr,
    kv_cache_ptr,
    slot_mapping_ptr,
    total_tokens,
    block_size,
    stride_ckv_t,
    stride_ckv_d,
    stride_kpe_t,
    stride_kpe_d,
    stride_c_blk,
    stride_c_tok,
    stride_c_d,
    stride_sm,
    D_NOPE: tl.constexpr,
    D_ROPE: tl.constexpr,
    BLOCK_NOPE: tl.constexpr,
    BLOCK_ROPE: tl.constexpr,
) -> None:
    """Write BF16 c_kv [T, 512] and k_pe [T, 64] into paged kv_cache [num_blocks, block_size, 576]."""
    row = tl.program_id(0).to(tl.int64)
    tokens_i64 = total_tokens + tl.zeros((), dtype=tl.int64)
    if row >= tokens_i64:
        return

    s_sm = stride_sm + tl.zeros((), dtype=tl.int64)
    slot = tl.load(slot_mapping_ptr + row * s_sm).to(tl.int64)
    if slot < 0:
        return

    bs_i64 = block_size + tl.zeros((), dtype=tl.int64)
    blk_idx = slot // bs_i64
    blk_off = slot - blk_idx * bs_i64

    s_ckv_t = stride_ckv_t + tl.zeros((), dtype=tl.int64)
    s_ckv_d = stride_ckv_d + tl.zeros((), dtype=tl.int64)
    s_kpe_t = stride_kpe_t + tl.zeros((), dtype=tl.int64)
    s_kpe_d = stride_kpe_d + tl.zeros((), dtype=tl.int64)
    s_c_blk = stride_c_blk + tl.zeros((), dtype=tl.int64)
    s_c_tok = stride_c_tok + tl.zeros((), dtype=tl.int64)
    s_c_d = stride_c_d + tl.zeros((), dtype=tl.int64)

    cache_row_ptr = kv_cache_ptr + blk_idx * s_c_blk + blk_off * s_c_tok

    d_nope = tl.arange(0, BLOCK_NOPE).to(tl.int64)
    nope_mask = d_nope < D_NOPE
    c_vals = tl.load(c_kv_ptr + row * s_ckv_t + d_nope * s_ckv_d, mask=nope_mask, other=0.0)
    tl.store(cache_row_ptr + d_nope * s_c_d, c_vals, mask=nope_mask)

    d_rope = tl.arange(0, BLOCK_ROPE).to(tl.int64)
    rope_mask = d_rope < D_ROPE
    k_vals = tl.load(k_pe_ptr + row * s_kpe_t + d_rope * s_kpe_d, mask=rope_mask, other=0.0)
    tl.store(cache_row_ptr + (D_NOPE + d_rope) * s_c_d, k_vals, mask=rope_mask)


def glm5_mla_write_kv_cache(
    c_kv: torch.Tensor,
    k_pe: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> None:
    """Write BF16 ``c_kv [T, 512]`` and ``k_pe [T, 64]`` into paged ``kv_cache``.

    Supports ``kv_cache`` shaped ``[num_blocks, block_size, 576]`` (or
    ``[num_blocks, block_size, 1, 576]``) and ``k_pe`` shaped ``[T, 64]`` (or
    ``[T, 1, 64]``). Negative entries in ``slot_mapping`` are safely skipped.
    Uses ``int64`` addressing, zero host synchronization, and is CUDA Graph safe.
    """
    if not c_kv.is_cuda or not k_pe.is_cuda or not kv_cache.is_cuda or not slot_mapping.is_cuda:
        raise ValueError("glm5_mla_write_kv_cache requires CUDA tensors")
    if not (c_kv.device == k_pe.device == kv_cache.device == slot_mapping.device):
        raise ValueError("all tensors passed to glm5_mla_write_kv_cache must share the same device")
    if c_kv.ndim != 2:
        raise ValueError(f"c_kv must be 2D [T, D_nope], got {tuple(c_kv.shape)}")
    if k_pe.ndim == 3 and k_pe.shape[1] == 1:
        k_pe_2d = k_pe.squeeze(1)
    elif k_pe.ndim == 2:
        k_pe_2d = k_pe
    else:
        raise ValueError(f"k_pe must be 2D [T, D_rope] or [T, 1, D_rope], got {tuple(k_pe.shape)}")

    if kv_cache.ndim == 4 and kv_cache.shape[2] == 1:
        cache_3d = kv_cache.squeeze(2)
    elif kv_cache.ndim == 3:
        cache_3d = kv_cache
    else:
        raise ValueError(
            f"kv_cache must be 3D [num_blocks, block_size, D] or 4D [..., 1, D], got {tuple(kv_cache.shape)}"
        )

    total_tokens, d_nope = int(c_kv.shape[0]), int(c_kv.shape[1])
    d_rope = int(k_pe_2d.shape[1])
    if int(k_pe_2d.shape[0]) != total_tokens:
        raise ValueError(f"c_kv T={total_tokens} != k_pe T={k_pe_2d.shape[0]}")
    if slot_mapping.ndim != 1 or int(slot_mapping.shape[0]) != total_tokens:
        raise ValueError(f"slot_mapping must have shape [{total_tokens}], got {tuple(slot_mapping.shape)}")
    if slot_mapping.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"slot_mapping must be int32 or int64, got {slot_mapping.dtype}")
    if int(cache_3d.shape[2]) != d_nope + d_rope:
        raise ValueError(
            f"kv_cache last dim {cache_3d.shape[2]} != d_nope + d_rope ({d_nope + d_rope})"
        )
    if c_kv.dtype != cache_3d.dtype or k_pe_2d.dtype != cache_3d.dtype:
        raise ValueError(
            f"dtype mismatch: c_kv={c_kv.dtype}, k_pe={k_pe_2d.dtype}, kv_cache={cache_3d.dtype}"
        )

    if total_tokens == 0:
        return None

    block_size = int(cache_3d.shape[1])
    if block_size <= 0:
        raise ValueError(f"kv_cache block_size must be positive, got {block_size}")

    block_nope = max(16, triton.next_power_of_2(d_nope))
    block_rope = max(16, triton.next_power_of_2(d_rope))
    with torch.cuda.device(c_kv.device):
        _glm5_mla_write_kv_cache_kernel[(total_tokens,)](
            c_kv,
            k_pe_2d,
            cache_3d,
            slot_mapping,
            total_tokens,
            block_size,
            c_kv.stride(0),
            c_kv.stride(1),
            k_pe_2d.stride(0),
            k_pe_2d.stride(1),
            cache_3d.stride(0),
            cache_3d.stride(1),
            cache_3d.stride(2),
            slot_mapping.stride(0),
            D_NOPE=d_nope,
            D_ROPE=d_rope,
            BLOCK_NOPE=block_nope,
            BLOCK_ROPE=block_rope,
            num_warps=4,
            num_stages=1,
        )
    return None


# ============================================================================
# 2. 0-ULP Batched MLA Absorption & Output Projection (`absorb_q`, `project_v`)
# ============================================================================


@triton.jit(do_not_specialize=["T"])
def _glm5_batched_proj_fwd_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    T,
    stride_xt,
    stride_xh,
    stride_xk,
    stride_wh,
    stride_wk,
    stride_wn,
    stride_yt,
    stride_yh,
    stride_yn,
    D_IN: tl.constexpr,
    D_OUT: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
) -> None:
    """0-ULP batched BF16 GEMM [T, H, D_IN] x [H, D_IN, D_OUT] -> [T, H, D_OUT].

    Loads ``W[h, k:k+BK, n:n+BN]`` and ``X[t:t+BM, h, k:k+BK]`` in coalesced
    row-major order and executes ``tl.dot(W^T, X^T)`` with ``BN >= 64`` and
    frozen ``BK = 64`` so SM100 always runs the identical ``tcgen05`` ``K = 16``
    sequential FP32 accumulation chain regardless of ``BM`` (``T = 1`` vs ``T = 513+``).
    """
    pid_m = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1).to(tl.int64)
    h = tl.program_id(2).to(tl.int64)

    t_i64 = T + tl.zeros((), dtype=tl.int64)
    s_xt = stride_xt + tl.zeros((), dtype=tl.int64)
    s_xh = stride_xh + tl.zeros((), dtype=tl.int64)
    s_xk = stride_xk + tl.zeros((), dtype=tl.int64)
    s_wh = stride_wh + tl.zeros((), dtype=tl.int64)
    s_wk = stride_wk + tl.zeros((), dtype=tl.int64)
    s_wn = stride_wn + tl.zeros((), dtype=tl.int64)
    s_yt = stride_yt + tl.zeros((), dtype=tl.int64)
    s_yh = stride_yh + tl.zeros((), dtype=tl.int64)
    s_yn = stride_yn + tl.zeros((), dtype=tl.int64)

    ot = pid_m * BM + tl.arange(0, BM).to(tl.int64)
    on = pid_n * BN + tl.arange(0, BN).to(tl.int64)
    ok = tl.arange(0, BK).to(tl.int64)
    t_mask = ot < t_i64
    n_mask = on < D_OUT

    w_base = w_ptr + h * s_wh
    x_base = x_ptr + h * s_xh
    acc = tl.zeros((BN, BM), dtype=tl.float32)

    for k0 in range(0, D_IN, BK):
        k = k0 + ok
        k_mask = k < D_IN
        w_kn = tl.load(
            w_base + k[:, None] * s_wk + on[None, :] * s_wn,
            mask=k_mask[:, None] & n_mask[None, :],
            other=0.0,
        )
        x_tk = tl.load(
            x_base + ot[:, None] * s_xt + k[None, :] * s_xk,
            mask=t_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        acc = tl.dot(tl.trans(w_kn), tl.trans(x_tk), acc=acc, out_dtype=tl.float32)

    out_tile = tl.trans(acc).to(y_ptr.dtype.element_ty)
    tl.store(
        y_ptr + ot[:, None] * s_yt + h * s_yh + on[None, :] * s_yn,
        out_tile,
        mask=t_mask[:, None] & n_mask[None, :],
    )


def _validate_batched_proj_inputs(
    x: torch.Tensor,
    w: torch.Tensor,
    *,
    fn_name: str,
) -> tuple[int, int, int, int]:
    if not x.is_cuda or not w.is_cuda:
        raise ValueError(f"{fn_name} requires CUDA tensors")
    if x.device != w.device:
        raise ValueError(f"{fn_name} inputs must be on the same CUDA device")
    if x.ndim != 3 or w.ndim != 3:
        raise ValueError(
            f"{fn_name} requires 3D inputs [T, H, K] and [H, K, N], got {tuple(x.shape)} and {tuple(w.shape)}"
        )
    if x.dtype != torch.bfloat16 or w.dtype != torch.bfloat16:
        raise ValueError(f"{fn_name} requires BF16 inputs, got {x.dtype} and {w.dtype}")
    t_dim, h_dim, k_dim = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
    if int(w.shape[0]) != h_dim or int(w.shape[1]) != k_dim:
        raise ValueError(
            f"{fn_name} shape mismatch: x={tuple(x.shape)} vs w={tuple(w.shape)}"
        )
    n_dim = int(w.shape[2])
    return t_dim, h_dim, k_dim, n_dim


_BATCHED_PROJ_AOT_OPTS: str = "--enable-tvm-ffi"
# (tile_m, tile_n, tile_k, cluster_m, cluster_n, w_k_major)
_BATCHED_PROJ_QUACK_SPECS: dict[str, tuple[int, int, int, int, int, bool]] = {
    "q128_c11": (128, 256, 64, 1, 1, False),
    "q256_c21": (256, 256, 64, 2, 1, False),
    "q256_c22": (256, 256, 64, 2, 2, False),
    "dx256x192_c21_k128": (256, 192, 128, 2, 1, True),
}
_BATCHED_PROJ_LEAN_BNS: tuple[int, ...] = (8, 16, 32, 64)


if _HAS_SM100_BATCHED_PROJ_CUTE:

    class _Glm5BatchedProjHeadFirstScheduler(TileScheduler):
        """Head-first (L-fastest) CLC persistent scheduler for ``[T, H, D]`` batched GEMMs.

        Places the head dimension ``L`` along ``grid.x`` (varying fastest) and the
        ``(M, N)`` tile index along ``grid.z`` so concurrent clusters stream contiguous
        ``[T_tile, 0..H-1, D]`` HBM slabs without 32/64 KiB power-of-two stride camping
        while keeping the full ``12-16 MiB`` weight tensor L2-resident across ``T`` waves.
        """

        @staticmethod
        def get_grid_shape(params, max_active_clusters, *, loc=None, ip=None):
            if const_expr(params.persistence_mode in [PersistenceMode.NONE, PersistenceMode.CLC]):
                return (
                    params.cluster_shape_mnk[0] * params.problem_shape_ncluster_mnl[2],
                    params.cluster_shape_mnk[1],
                    params.cluster_shape_mnk[2] * cute.size(params.problem_shape_ncluster_mnl[:2]),
                )
            return TileScheduler.get_grid_shape(params, max_active_clusters, loc=loc, ip=ip)

        @staticmethod
        @cute.jit
        def _cluster_idx_to_work_idx_batch(params, cluster_idx, *, loc=None, ip=None):
            if const_expr(params.persistence_mode in [PersistenceMode.NONE, PersistenceMode.CLC]):
                return Int32(cluster_idx[2]), Int32(cluster_idx[0])
            return Int32(cluster_idx[2]), None

        @cute.jit
        def _delinearize_work_idx(
            self,
            work_idx: Int32,
            bidz=None,
            is_valid=None,
            *,
            block_zero_only: bool = False,
            loc=None,
            ip=None,
        ) -> WorkTileInfo:
            params = self.params
            if const_expr(is_valid is None):
                if const_expr(params.persistence_mode == PersistenceMode.NONE):
                    is_valid = self.num_tiles_executed == 0
                elif const_expr(params.persistence_mode == PersistenceMode.CLC):
                    is_valid = work_idx < cute.size(params.problem_shape_ncluster_mnl[:2])
                else:
                    is_valid = work_idx < cute.size(params.problem_shape_ncluster_mnl)
            pid_m, pid_n, batch_idx = Int32(0), Int32(0), Int32(0)
            if is_valid:
                if const_expr(
                    params.persistence_mode in [PersistenceMode.NONE, PersistenceMode.CLC]
                ):
                    cluster_id_in_problem = work_idx
                    bidz_ = (
                        bidz
                        if const_expr(bidz is not None)
                        else cluster_idx_from_block_idx(params.cluster_shape_mnk, loc=loc, ip=ip)[
                            0
                        ]
                    )
                else:
                    l_dim = params.problem_shape_ncluster_mnl[2]
                    cluster_id_in_problem = work_idx // l_dim
                    bidz_ = work_idx - cluster_id_in_problem * l_dim
                cid_m, cid_n = self._swizzle_cta(cluster_id_in_problem, loc=loc, ip=ip)
                pid_m, pid_n = self._cluster_id_to_cta_id(
                    cid_m, cid_n, block_zero_only=block_zero_only, loc=loc, ip=ip
                )
                batch_idx = bidz_
            return WorkTileInfo((pid_m, pid_n, None, batch_idx), is_valid)

    class _Glm5BatchedProjQuackSm100(GemmDefaultSm100):
        """Zero-copy 3D batched SM100 ``tcgen05`` GEMM over raw ``(T, H, K)`` & ``(H, K, N)``."""

        def get_scheduler_class(self, varlen_m: bool = False):
            if not varlen_m:
                return _Glm5BatchedProjHeadFirstScheduler
            return super().get_scheduler_class(varlen_m=varlen_m)

        def rotate_batch_last(self, mA, mB, mD, mC, epilogue_args, append_batch_if_2d=False):
            mA = layout_utils.select(mA, [0, 2, 1])
            mB = layout_utils.select(mB, [2, 1, 0])
            if const_expr(mD is not None):
                mD = layout_utils.select(mD, [0, 2, 1])
            return mA, mB, mD, mC, epilogue_args

    class _Glm5BatchedProjLeanSm100:
        """4-warp swapped-AB SM100 ``tcgen05`` batched GEMM for decode & small ``T``.

        Computes ``W^T @ X^T -> Y^T`` directly over raw ``(T, H, K)``, ``(H, K, N)``,
        ``(T, H, N)`` with ``CtaGroup.ONE``, ``MMA_M = 64`` along ``N``, narrow
        ``MMA_N in {8, 16, 32, 64}`` along ``T``, ``BK = 64``, PDL, and sequential
        ``UMMA_K = 16`` FP32 accumulation (0-ULP identical to QuACK & Triton).
        """

        def __init__(self, tile_n: int, *, tile_k: int = 64, occupancy: int = 2) -> None:
            self.mma_tiler = (64, tile_n, tile_k)
            self.cluster_shape_mnk = (1, 1, 1)
            self.occupancy = occupancy
            self.early_pdl_tail = 1
            self.num_warps = 4
            self.threads_per_cta = 128
            self.mma_warp_id = 0
            self.ab_load_warp_id = 1
            self.allocator_warp_id = 2
            self.acc_dtype = Float32
            self.cta_group = tcgen05.CtaGroup.ONE
            self.use_pdl = True

        def _setup(self, mA, mB, mD) -> None:
            self.a_dtype = mA.element_type
            self.b_dtype = mB.element_type
            self.d_dtype = mD.element_type
            self.a_layout = LayoutEnum.from_tensor(mA)
            self.b_layout = LayoutEnum.from_tensor(mB)
            self.d_layout = LayoutEnum.from_tensor(mD)
            self.tiled_mma = sm100_utils.make_trivial_tiled_mma(
                self.a_dtype,
                self.b_dtype,
                self.a_layout.mma_major_mode(),
                self.b_layout.mma_major_mode(),
                self.acc_dtype,
                self.cta_group,
                (self.mma_tiler[0], self.mma_tiler[1]),
            )
            self.cta_tile_shape_mnk = self.mma_tiler
            self.cluster_layout_vmnk = cute.tiled_divide(
                cute.make_layout(self.cluster_shape_mnk),
                (self.tiled_mma.thr_id.shape,),
            )
            self.epi_tile = sm100_utils.compute_epilogue_tile_shape(
                self.cta_tile_shape_mnk,
                False,
                self.d_layout,
                self.d_dtype,
            )
            a_one = sm100_utils.make_smem_layout_a(
                self.tiled_mma, self.mma_tiler, self.a_dtype, 1
            )
            b_one = sm100_utils.make_smem_layout_b(
                self.tiled_mma, self.mma_tiler, self.b_dtype, 1
            )
            ab_bytes = cute.size_in_bytes(self.a_dtype, a_one) + cute.size_in_bytes(
                self.b_dtype, b_one
            )
            smem_cap = cutlass.utils.get_smem_capacity_in_bytes("sm_100")
            self.ab_stage = max(1, (smem_cap // self.occupancy - 1024) // ab_bytes)
            self.a_smem_layout_staged = sm100_utils.make_smem_layout_a(
                self.tiled_mma, self.mma_tiler, self.a_dtype, self.ab_stage
            )
            self.b_smem_layout_staged = sm100_utils.make_smem_layout_b(
                self.tiled_mma, self.mma_tiler, self.b_dtype, self.ab_stage
            )
            acc_shape = self.tiled_mma.partition_shape_C(self.mma_tiler[:2])
            tCtAcc_fake = self.tiled_mma.make_fragment_C(cute.append(acc_shape, 1))
            self.num_tmem_alloc_cols = cutlass.utils.get_num_tmem_alloc_cols(tCtAcc_fake)

        @cute.jit
        def __call__(self, mX_in, mW_in, mY_in, stream):
            mA = layout_utils.select(mW_in, [2, 1, 0])  # (N, K, H)
            mB = layout_utils.select(mX_in, [0, 2, 1])  # (T, K, H)
            mD = layout_utils.select(mY_in, [2, 0, 1])  # (N, T, H)
            self._setup(mA, mB, mD)

            a_smem_layout = cute.select(self.a_smem_layout_staged, mode=[0, 1, 2])
            b_smem_layout = cute.select(self.b_smem_layout_staged, mode=[0, 1, 2])
            g2s_op = cpasync.CopyBulkTensorTileG2SOp(self.cta_group)
            tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
                g2s_op,
                mA,
                a_smem_layout,
                self.mma_tiler,
                self.tiled_mma,
                self.cluster_layout_vmnk.shape,
            )
            tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
                g2s_op,
                mB,
                b_smem_layout,
                self.mma_tiler,
                self.tiled_mma,
                self.cluster_layout_vmnk.shape,
            )
            self.num_tma_load_bytes = cute.size_in_bytes(
                self.a_dtype, a_smem_layout
            ) + cute.size_in_bytes(self.b_dtype, b_smem_layout)

            @cute.struct
            class SharedStorage:
                sA: cute.struct.Align[
                    cute.struct.MemRange[
                        self.a_dtype, cute.cosize(self.a_smem_layout_staged.outer)
                    ],
                    1024,
                ]
                sB: cute.struct.Align[
                    cute.struct.MemRange[
                        self.b_dtype, cute.cosize(self.b_smem_layout_staged.outer)
                    ],
                    1024,
                ]

            self.shared_storage = SharedStorage

            grid_m = cute.ceil_div(cute.size(mD, mode=[0]), self.cta_tile_shape_mnk[0])
            grid_n = cute.ceil_div(cute.size(mD, mode=[1]), self.cta_tile_shape_mnk[1])
            grid_l = cute.size(mD, mode=[2])

            launch_kw: dict[str, Any] = {
                "grid": (grid_m, grid_n, grid_l),
                "block": (self.threads_per_cta, 1, 1),
                "stream": stream,
                "use_pdl": self.use_pdl,
            }
            if const_expr(self.occupancy > 1):
                launch_kw["min_blocks_per_mp"] = self.occupancy

            self.kernel(
                self.tiled_mma,
                tma_atom_a,
                tma_tensor_a,
                tma_atom_b,
                tma_tensor_b,
                mD,
                self.cluster_layout_vmnk,
                self.a_smem_layout_staged,
                self.b_smem_layout_staged,
                self.epi_tile,
            ).launch(**launch_kw)

        @cute.kernel
        def kernel(
            self,
            tiled_mma,
            tma_atom_a,
            mA_mkl,
            tma_atom_b,
            mB_nkl,
            mD_mnl,
            cluster_layout_vmnk,
            a_smem_layout,
            b_smem_layout,
            epi_tile,
        ):
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            if warp_idx == self.ab_load_warp_id:
                cpasync.prefetch_descriptor(tma_atom_a)
                cpasync.prefetch_descriptor(tma_atom_b)

            bidx, bidy, bidz = cute.arch.block_idx()
            tidx, _, _ = cute.arch.thread_idx()

            smem = cutlass.utils.SmemAllocator()
            storage = smem.allocate(self.shared_storage)

            ab_pipeline = PipelineTmaUmma.create(
                num_stages=self.ab_stage,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                tx_count=self.num_tma_load_bytes,
                cta_layout_vmnk=cluster_layout_vmnk,
                defer_sync=True,
            )
            acc_pipeline = PipelineUmmaAsync.create(
                num_stages=1,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 4),
                cta_layout_vmnk=cluster_layout_vmnk,
                defer_sync=True,
                elect_one_release=True,
                syncwarp_before_release=False,
            )
            tmem_alloc_barrier = pipeline.NamedBarrier(barrier_id=1, num_threads=96)
            tmem_free_barrier = pipeline.NamedBarrier(barrier_id=2, num_threads=128)
            tmem = cutlass.utils.TmemAllocator(
                barrier_for_retrieve=tmem_alloc_barrier,
                allocator_warp_id=self.allocator_warp_id,
                is_two_cta=False,
            )
            cute.arch.mbarrier_init_fence()
            tmem.allocate(self.num_tmem_alloc_cols)
            cute.arch.barrier()

            sA = storage.sA.get_tensor(a_smem_layout.outer, swizzle=a_smem_layout.inner)
            sB = storage.sB.get_tensor(b_smem_layout.outer, swizzle=b_smem_layout.inner)
            thr_mma = tiled_mma.get_slice(0)

            mA_mk = mA_mkl[None, None, bidz]
            mB_nk = mB_nkl[None, None, bidz]
            mD_mn = mD_mnl[None, None, bidz]
            k_tile_cnt = cute.ceil_div(cute.size(mA_mk, mode=[1]), self.cta_tile_shape_mnk[2])

            if warp_idx == self.ab_load_warp_id:
                if const_expr(self.use_pdl):
                    cute.arch.griddepcontrol_wait()
                gA_mk = cute.local_tile(
                    mA_mk, cute.select(self.mma_tiler, [0, 2]), (bidx, None)
                )
                gB_nk = cute.local_tile(
                    mB_nk, cute.select(self.mma_tiler, [1, 2]), (bidy, None)
                )
                tCgA = thr_mma.partition_A(gA_mk)
                tCgB = thr_mma.partition_B(gB_nk)
                copy_A = copy_utils.tma_get_block_copy_fn(
                    tma_atom_a, src_tensor=tCgA, dst_tensor=sA
                )
                copy_B = copy_utils.tma_get_block_copy_fn(
                    tma_atom_b, src_tensor=tCgB, dst_tensor=sB
                )
                ab_producer_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Producer, self.ab_stage
                )
                peek_empty = Boolean(True)
                if 0 < k_tile_cnt:
                    peek_empty = ab_pipeline.producer_try_acquire(ab_producer_state)
                pdl_trigger = k_tile_cnt - self.early_pdl_tail
                if pdl_trigger < 0:
                    pdl_trigger = 0
                for k_tile in cutlass.range(k_tile_cnt, unroll=1):
                    ab_pipeline.producer_acquire(ab_producer_state, peek_empty)
                    tma_bar_ptr = ab_pipeline.producer_get_barrier(ab_producer_state)
                    smem_idx = ab_producer_state.index
                    copy_A(k_tile, smem_idx, tma_bar_ptr=tma_bar_ptr)
                    copy_B(k_tile, smem_idx, tma_bar_ptr=tma_bar_ptr)
                    ab_pipeline.producer_commit(ab_producer_state)
                    if const_expr(self.use_pdl and self.early_pdl_tail > 0):
                        if k_tile == pdl_trigger:
                            cute.arch.griddepcontrol_launch_dependents()
                    ab_producer_state.advance()
                    peek_empty = Boolean(True)
                    if k_tile + 1 < k_tile_cnt:
                        peek_empty = ab_pipeline.producer_try_acquire(ab_producer_state)

            if warp_idx != self.ab_load_warp_id:
                tmem.wait_for_alloc()

            acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
            tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, 1))

            if warp_idx == self.mma_warp_id:
                acc_tmem_ptr_mma = tmem.retrieve_ptr(self.acc_dtype)
                tCtAcc_base_mma = cute.make_tensor(acc_tmem_ptr_mma, tCtAcc_fake.layout)
                tCrA = tiled_mma.make_fragment_A(sA)
                tCrB = tiled_mma.make_fragment_B(sB)
                acc = tCtAcc_base_mma[None, None, None, 0]
                ab_consumer_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, self.ab_stage
                )
                acc_producer_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Producer, 1
                )
                peek_full = Boolean(True)
                if 0 < k_tile_cnt:
                    peek_full = ab_pipeline.consumer_try_wait(ab_consumer_state)
                acc_pipeline.producer_acquire(acc_producer_state)
                tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                num_k_blocks = cute.size(tCrA, mode=[2])
                for k_tile in cutlass.range(k_tile_cnt, unroll=1):
                    ab_pipeline.consumer_wait(ab_consumer_state, peek_full)
                    for k_blk_idx in cutlass.range(num_k_blocks, unroll_full=True):
                        k_coord = (None, None, k_blk_idx, ab_consumer_state.index)
                        cute.gemm(tiled_mma, acc, tCrA[k_coord], tCrB[k_coord], acc)
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                    ab_pipeline.consumer_release(ab_consumer_state)
                    ab_consumer_state.advance()
                    peek_full = Boolean(True)
                    if k_tile + 1 < k_tile_cnt:
                        peek_full = ab_pipeline.consumer_try_wait(ab_consumer_state)
                acc_pipeline.producer_commit(acc_producer_state)

            acc_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, 1
            )
            acc_pipeline.consumer_wait(acc_consumer_state)
            acc_tmem_ptr_epi = tmem.retrieve_ptr(self.acc_dtype)
            tCtAcc_base = cute.make_tensor(acc_tmem_ptr_epi, tCtAcc_fake.layout)
            copy_atom_t2r = sm100_utils.get_tmem_load_op(
                self.cta_tile_shape_mnk,
                self.d_layout,
                self.d_dtype,
                self.acc_dtype,
                epi_tile,
                False,
            )
            tAcc_epi = cute.flat_divide(tCtAcc_base[((None, None), 0, 0, None)], epi_tile)
            tiled_copy_t2r = tcgen05.make_tmem_copy(
                copy_atom_t2r, tAcc_epi[(None, None, 0, 0, 0)]
            )
            thr_copy_t2r = tiled_copy_t2r.get_slice(tidx)
            tTR_tAcc = thr_copy_t2r.partition_S(tAcc_epi)
            cAcc_epi = cute.flat_divide(
                cute.make_identity_tensor(self.cta_tile_shape_mnk[:2]), epi_tile
            )
            tTR_cAcc = thr_copy_t2r.partition_D(cAcc_epi)
            tTR_rAcc = cute.make_rmem_tensor(
                tTR_cAcc[None, None, None, 0, 0].shape, self.acc_dtype
            )
            tTR_rD = cute.make_rmem_tensor(tTR_rAcc.shape, self.d_dtype)
            gD_mn = cute.local_tile(mD_mn, self.cta_tile_shape_mnk[:2], (bidx, bidy))
            gD_epi = cute.flat_divide(gD_mn, epi_tile)
            tTR_gD = thr_copy_t2r.partition_D(gD_epi)
            m_limit = cute.size(mD_mn, mode=[0]) - bidx * self.cta_tile_shape_mnk[0]
            n_limit = cute.size(mD_mn, mode=[1]) - bidy * self.cta_tile_shape_mnk[1]
            full_tile = (m_limit >= self.cta_tile_shape_mnk[0]) and (
                n_limit >= self.cta_tile_shape_mnk[1]
            )
            copy_atom_r2g = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), self.d_dtype)
            for epi_m in cutlass.range_constexpr(cute.size(tTR_tAcc, mode=[3])):
                for epi_n in cutlass.range_constexpr(cute.size(tTR_tAcc, mode=[4])):
                    cute.copy(
                        tiled_copy_t2r,
                        tTR_tAcc[None, None, None, epi_m, epi_n, 0],
                        tTR_rAcc,
                    )
                    tTR_rD.store(tTR_rAcc.load().to(self.d_dtype))
                    tTR_gD_sub = tTR_gD[None, None, None, epi_m, epi_n]
                    if full_tile:
                        cute.copy(copy_atom_r2g, tTR_rD, tTR_gD_sub)
                    else:
                        tTR_cAcc_sub = tTR_cAcc[None, None, None, epi_m, epi_n]
                        c_first = tTR_cAcc_sub[0]
                        c_last = tTR_cAcc_sub[cute.size(tTR_rD) - 1]
                        if (c_last[0] < m_limit) and (c_last[1] < n_limit):
                            cute.copy(copy_atom_r2g, tTR_rD, tTR_gD_sub)
                        elif (c_first[0] < m_limit) and (c_first[1] < n_limit):
                            for idx in cutlass.range(cute.size(tTR_rD), unroll_full=True):
                                coord = tTR_cAcc_sub[idx]
                                if (coord[0] < m_limit) and (coord[1] < n_limit):
                                    tTR_gD_sub[idx] = tTR_rD[idx]
            cute.arch.fence_view_async_tmem_load()
            acc_pipeline.consumer_release(acc_consumer_state)

            tmem.relinquish_alloc_permit()
            tmem_free_barrier.arrive_and_wait()
            acc_tmem_ptr_free = tmem.retrieve_ptr(self.acc_dtype)
            tmem.free(acc_tmem_ptr_free)

    _BATCHED_PROJ_QUACK_EPI_STATIC = GemmDefaultEpiMixin.EpilogueArguments(
        alpha=None,
        beta=None,
        mRowVecBroadcast=None,
        mColVecBroadcast=None,
        add_to_output=None,
        rounding_mode=None,
        sr_seed=None,
    )
else:  # pragma: no cover - CPU / minimal CuTe environments
    _BATCHED_PROJ_QUACK_EPI_STATIC = None


def _get_batched_proj_lean_cute_kernel(tile_n: int) -> Any:
    """Load or AOT-compile the SM100 4-warp swapped-AB Lean batched projection kernel."""
    occ = 2 if tile_n <= 32 else 1
    key = ("glm5_batched_proj_lean_sm100_v1", int(tile_n), 64, occ)
    lock, cache = _compiled_cache()
    cached = cache.get(key)
    if cached is not None:
        return cached
    with lock:
        cached = cache.get(key)
        if cached is not None:
            return cached

        def _build() -> Any:
            bf16 = cutlass.BFloat16
            t_sym, h_sym, k_sym, n_sym = (
                cute.sym_int(),
                cute.sym_int(),
                cute.sym_int(),
                cute.sym_int(),
            )
            mX = _quack_fake_tensor(bf16, (t_sym, h_sym, k_sym), divisibility=8, leading_dim=2)
            mW = _quack_fake_tensor(bf16, (h_sym, k_sym, n_sym), divisibility=8, leading_dim=2)
            mY = _quack_fake_tensor(bf16, (t_sym, h_sym, n_sym), divisibility=8, leading_dim=2)
            return cute.compile(
                _Glm5BatchedProjLeanSm100(tile_n=int(tile_n), tile_k=64, occupancy=occ),
                mX,
                mW,
                mY,
                make_fake_stream(),
                options=_BATCHED_PROJ_AOT_OPTS,
            )

        fn = load_or_compile_cute_aot(
            key_parts=key,
            source_files=(Path(__file__).resolve(),),
            compile_options=_BATCHED_PROJ_AOT_OPTS,
            enable_tvm_ffi=True,
            build_fn=_build,
        )
        cache[key] = fn
        return fn


def _get_batched_proj_quack_cute_kernel(spec_key: str) -> Any:
    """Load or AOT-compile a Head-First CLC persistent SM100 QuACK batched GEMM."""
    tile_m, tile_n, tile_k, cluster_m, cluster_n, w_k_major = _BATCHED_PROJ_QUACK_SPECS[spec_key]
    key = ("glm5_batched_proj_quack_hf_sm100_v1", spec_key)
    lock, cache = _compiled_cache()
    cached = cache.get(key)
    if cached is not None:
        return cached
    with lock:
        cached = cache.get(key)
        if cached is not None:
            return cached

        def _build() -> Any:
            bf16 = cutlass.BFloat16
            t_sym, h_sym, k_sym, n_sym = (
                cute.sym_int(),
                cute.sym_int(),
                cute.sym_int(),
                cute.sym_int(),
            )
            mX = _quack_fake_tensor(bf16, (t_sym, h_sym, k_sym), divisibility=8, leading_dim=2)
            mW = _quack_fake_tensor(
                bf16,
                (h_sym, k_sym, n_sym),
                divisibility=8,
                leading_dim=1 if w_k_major else 2,
            )
            mY = _quack_fake_tensor(bf16, (t_sym, h_sym, n_sym), divisibility=8, leading_dim=2)
            gemm_obj = _Glm5BatchedProjQuackSm100(
                Float32,
                Float32,
                (tile_m, tile_n, tile_k),
                (cluster_m, cluster_n, 1),
                use_clc_persistence=True,
                use_pdl=True,
            )
            gemm_obj.is_persistent = True
            sched_compile = TileSchedulerOptions(
                max_active_clusters=Int32(1),
                raster_order=RasterOrderOption.AlongN,
                max_swizzle_size=Int32(1),
            )
            return cute.compile(
                gemm_obj,
                mX,
                mW,
                mY,
                None,
                _BATCHED_PROJ_QUACK_EPI_STATIC,
                sched_compile,
                None,
                make_fake_stream(),
                None,
                None,
                options=_BATCHED_PROJ_AOT_OPTS,
            )

        fn = load_or_compile_cute_aot(
            key_parts=key,
            source_files=(Path(__file__).resolve(),),
            compile_options=_BATCHED_PROJ_AOT_OPTS,
            enable_tvm_ffi=True,
            build_fn=_build,
        )
        cache[key] = fn
        return fn


def _get_batched_proj_quack_sched_runtime(device: torch.device, cluster_size: int) -> Any:
    """Return cached per-device runtime ``TileSchedulerOptions`` (zero hot-path driver queries)."""
    dev_idx = 0 if device.index is None else int(device.index)
    key = ("glm5_batched_proj_quack_sched_rt", dev_idx, int(cluster_size))
    lock, cache = _compiled_cache()
    cached = cache.get(key)
    if cached is not None:
        return cached
    with lock:
        cached = cache.get(key)
        if cached is not None:
            return cached
        with torch.cuda.device(device):
            max_active = int(get_max_active_clusters(int(cluster_size)))
        sched_rt = TileSchedulerOptions(
            max_active_clusters=Int32(max_active),
            raster_order=None,
            max_swizzle_size=Int32(1),
        )
        cache[key] = sched_rt
        return sched_rt


def _is_tma_aligned_3d(t: torch.Tensor, *, leading_dim: int) -> bool:
    if (t.data_ptr() & 15) != 0:
        return False
    if t.stride(leading_dim) != 1:
        return False
    for d in range(3):
        if d != leading_dim and (t.stride(d) & 7) != 0:
            return False
    return True


def _select_sm100_batched_proj_fwd_route(
    t_dim: int,
    h_dim: int,
    n_dim: int,
    n_sms: int,
) -> tuple[str, int | str] | None:
    """Select the optimal 0-ULP SM100 CuTe route from runtime geometry and hardware SM count."""
    n_tiles_64 = (n_dim + 63) // 64
    occ2_cap = 2 * n_sms
    if t_dim <= 8 and h_dim * n_tiles_64 <= occ2_cap:
        return ("lean", 8)
    if t_dim <= 16 and h_dim * n_tiles_64 <= occ2_cap:
        return ("lean", 16)
    if t_dim <= 32 and h_dim * n_tiles_64 <= occ2_cap:
        return ("lean", 32)
    if t_dim <= 64:
        if h_dim * n_tiles_64 * ((t_dim + 31) // 32) <= n_sms:
            return ("lean", 32)
        if h_dim * n_tiles_64 <= n_sms:
            return ("lean", 64)
    elif t_dim <= 128 and h_dim * n_tiles_64 * ((t_dim + 63) // 64) <= n_sms:
        return ("lean", 64)
    elif t_dim <= 256 and n_dim <= 256 and h_dim * n_tiles_64 * ((t_dim + 63) // 64) <= n_sms:
        return ("lean", 64)

    if (t_dim <= 256 and n_dim > 256) or (t_dim <= 128 and n_dim <= 256) or (
        t_dim <= 512 and h_dim <= 16
    ):
        spec_key = "q128_c11"
    elif n_dim >= 384:
        spec_key = "q256_c22"
    else:
        spec_key = "q256_c21"

    tile_m, tile_n, _, cluster_m, cluster_n, _ = _BATCHED_PROJ_QUACK_SPECS[spec_key]
    m_clusters = (t_dim + tile_m - 1) // tile_m
    n_clusters = ((n_dim + tile_n - 1) // tile_n + cluster_n - 1) // cluster_n
    if m_clusters * n_clusters > 65535 or h_dim * cluster_m > 65535:
        return None
    return ("quack", spec_key)


def _launch_batched_proj_fwd(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    t_dim, h_dim, k_dim, n_dim = int(x.shape[0]), int(x.shape[1]), int(x.shape[2]), int(w.shape[2])
    out = torch.empty((t_dim, h_dim, n_dim), device=x.device, dtype=torch.bfloat16)
    if t_dim == 0 or h_dim == 0 or n_dim == 0:
        return out
    if k_dim == 0:
        out.zero_()
        return out

    # SM100 CuTe tcgen05 fast path (0-ULP identical to Triton sequential UMMA_K=16).
    if (
        _HAS_SM100_BATCHED_PROJ_CUTE
        and is_sm100(x.device)
        and (k_dim & 7) == 0
        and (n_dim & 7) == 0
        and w.stride(2) == 1
    ):
        route = _select_sm100_batched_proj_fwd_route(t_dim, h_dim, n_dim, sm_count(x.device))
        if route is not None:
            x_buf = x if _is_tma_aligned_3d(x, leading_dim=2) else x.contiguous().clone()
            w_buf = w if _is_tma_aligned_3d(w, leading_dim=2) else w.contiguous().clone()
            kind, spec = route
            with torch.cuda.device(x_buf.device):
                if kind == "lean":
                    fn = _get_batched_proj_lean_cute_kernel(int(spec))
                    fn(x_buf, w_buf, out)
                else:
                    spec_key = str(spec)
                    _, _, _, cluster_m, cluster_n, _ = _BATCHED_PROJ_QUACK_SPECS[spec_key]
                    fn = _get_batched_proj_quack_cute_kernel(spec_key)
                    sched_rt = _get_batched_proj_quack_sched_runtime(
                        x_buf.device, cluster_m * cluster_n
                    )
                    fn(
                        x_buf,
                        w_buf,
                        out,
                        None,
                        _BATCHED_PROJ_QUACK_EPI_STATIC,
                        sched_rt,
                        None,
                        None,
                        None,
                    )
            return out

    x_buf = x if x.stride(2) == 1 else x.contiguous()
    w_buf = w if (w.stride(2) == 1 or w.stride(1) == 1) else w.contiguous()

    # Fixed BK=64 and BN >= 64 keep SM100 tcgen05 K=16 accumulation order 0-ULP
    # bit-identical across every (T, BM, BN) bucket.
    bk = 64
    if t_dim <= 16:
        bm, bn, stages = 16, 64, 2
    elif t_dim <= 64:
        bm, bn, stages = 32, 64, 2
    else:
        bm = 64
        bn = 128 if n_dim >= 128 else 64
        stages = 3

    grid = (triton.cdiv(t_dim, bm), triton.cdiv(n_dim, bn), h_dim)
    with torch.cuda.device(x_buf.device):
        _glm5_batched_proj_fwd_kernel[grid](
            x_buf,
            w_buf,
            out,
            t_dim,
            x_buf.stride(0),
            x_buf.stride(1),
            x_buf.stride(2),
            w_buf.stride(0),
            w_buf.stride(1),
            w_buf.stride(2),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            D_IN=k_dim,
            D_OUT=n_dim,
            BM=bm,
            BN=bn,
            BK=bk,
            num_warps=4,
            num_stages=stages,
            enable_fp_fusion=False,
        )
    return out


class _Glm5BatchedProjFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        x: torch.Tensor,
        w: torch.Tensor,
    ) -> torch.Tensor:
        out = _launch_batched_proj_fwd(x, w)
        ctx.save_for_backward(x, w)
        return out

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx,
        grad_output: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        need_dx, need_dw = ctx.needs_input_grad
        if not (need_dx or need_dw):
            return None, None
        x, w = ctx.saved_tensors
        if grad_output.is_cuda:
            torch.cuda.set_device(grad_output.device)

        t_dim, h_dim, k_dim = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
        n_dim = int(w.shape[2])
        if t_dim == 0 or h_dim == 0 or k_dim == 0 or n_dim == 0:
            dx = torch.zeros_like(x) if need_dx else None
            dw = torch.zeros_like(w) if need_dw else None
            return dx, dw

        dy = grad_output if grad_output.dtype == w.dtype else grad_output.to(w.dtype)
        dy_c = dy if dy.is_contiguous() else dy.contiguous()

        dx: torch.Tensor | None = None
        dw: torch.Tensor | None = None
        if need_dx:
            dx = torch.empty((t_dim, h_dim, k_dim), device=dy_c.device, dtype=dy_c.dtype)
            # SM100 Head-First CuTe 256x192 K=128 beats cuBLAS strided BMM by ~10% on
            # absorb_q dx ([T, H, 512] @ [H, 512, 192]) with zero intermediate transpose.
            use_cute_dx = (
                _HAS_SM100_BATCHED_PROJ_CUTE
                and dy_c.dtype == torch.bfloat16
                and is_sm100(dy_c.device)
                and t_dim >= 1024
                and k_dim <= 192
                and n_dim >= 256
                and (k_dim & 7) == 0
                and (n_dim & 7) == 0
                and _is_tma_aligned_3d(dy_c, leading_dim=2)
                and _is_tma_aligned_3d(w, leading_dim=2)
                and ((t_dim + 255) // 256) * ((k_dim + 191) // 192) <= 65535
                and h_dim * 2 <= 65535
            )
            if use_cute_dx:
                fn = _get_batched_proj_quack_cute_kernel("dx256x192_c21_k128")
                sched_rt = _get_batched_proj_quack_sched_runtime(dy_c.device, 2)
                fn(
                    dy_c,
                    w.transpose(1, 2),
                    dx,
                    None,
                    _BATCHED_PROJ_QUACK_EPI_STATIC,
                    sched_rt,
                    None,
                    None,
                    None,
                )
            else:
                # Zero-copy strided BMM directly into contiguous [T, H, K] output.
                w_c = w if (w.stride(2) == 1 or w.stride(1) == 1) else w.contiguous()
                torch.bmm(dy_c.transpose(0, 1), w_c.transpose(1, 2), out=dx.transpose(0, 1))
            if dx.dtype != x.dtype:
                dx = dx.to(x.dtype)
        if need_dw:
            x_c = x if x.is_contiguous() else x.contiguous()
            if x_c.dtype != dy_c.dtype:
                x_c = x_c.to(dy_c.dtype)
            dw = torch.bmm(x_c.permute(1, 2, 0), dy_c.transpose(0, 1))
            if dw.dtype != w.dtype:
                dw = dw.to(w.dtype)
        return dx, dw


def glm5_mla_absorb_q(q_nope: torch.Tensor, w_uk: torch.Tensor) -> torch.Tensor:
    """0-ULP batched query absorption ``[T, H, 192] x [H, 192, 512] -> [T, H, 512]``.

    BF16 in/out with fixed-K FP32 accumulation order independent of ``T``
    (``diff_bits == 0`` across ``T=1`` vs ``T=513+``), plus exact autograd
    backward for both ``q_nope`` and ``w_uk``.
    """
    _validate_batched_proj_inputs(q_nope, w_uk, fn_name="glm5_mla_absorb_q")
    if torch.is_grad_enabled() and (q_nope.requires_grad or w_uk.requires_grad):
        return _Glm5BatchedProjFn.apply(q_nope, w_uk)
    return _launch_batched_proj_fwd(q_nope, w_uk)


def glm5_mla_project_v(attn_out: torch.Tensor, w_uv: torch.Tensor) -> torch.Tensor:
    """0-ULP batched value output projection ``[T, H, 512] x [H, 512, 256] -> [T, H, 256]``.

    BF16 in/out with fixed-K FP32 accumulation order independent of ``T``
    (``diff_bits == 0`` across ``T=1`` vs ``T=513+``), plus exact autograd
    backward for both ``attn_out`` and ``w_uv``.
    """
    _validate_batched_proj_inputs(attn_out, w_uv, fn_name="glm5_mla_project_v")
    if torch.is_grad_enabled() and (attn_out.requires_grad or w_uv.requires_grad):
        return _Glm5BatchedProjFn.apply(attn_out, w_uv)
    return _launch_batched_proj_fwd(attn_out, w_uv)


# ============================================================================
# 3. GPU Metadata Prep Kernels (Zero Host Sync, CUDA Graph Safe)
# ============================================================================


@triton.jit(do_not_specialize=["t_q", "t_kv", "num_docs"])
def _prepare_varlen_doc_meta_kernel(
    cu_q_ptr,
    cu_k_ptr,
    doc_k_start_out,
    doc_k_len_out,
    t_q,
    t_kv,
    num_docs,
    BLOCK_N: tl.constexpr,
) -> None:
    """Binary-search cu_seqlens_q on GPU to map each query token to (doc_k_start, doc_k_len)."""
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
    t_q_i64 = t_q + tl.zeros((), dtype=tl.int64)
    t_kv_i64 = t_kv + tl.zeros((), dtype=tl.int64)
    mask = offs < t_q_i64
    row_i32 = offs.to(tl.int32)

    total_valid_q = tl.load(cu_q_ptr + num_docs).to(tl.int32)
    in_bounds = mask & (row_i32 < total_valid_q)

    lo = triton_upper_bound_cu_seqlens(cu_q_ptr, row_i32, num_docs, in_bounds, BLOCK_N)

    doc_id = lo.to(tl.int64)
    k_s = tl.load(cu_k_ptr + doc_id, mask=in_bounds, other=0).to(tl.int64)
    k_e = tl.load(cu_k_ptr + doc_id + 1, mask=in_bounds, other=0).to(tl.int64)
    k_s = tl.minimum(tl.maximum(k_s, 0), t_kv_i64)
    k_e = tl.minimum(tl.maximum(k_e, k_s), t_kv_i64)
    k_len = tl.where(in_bounds, k_e - k_s, 0)
    k_start = tl.where(in_bounds, k_s, 0)

    tl.store(doc_k_start_out + offs, k_start.to(tl.int32), mask=mask)
    tl.store(doc_k_len_out + offs, k_len.to(tl.int32), mask=mask)


@triton.jit(do_not_specialize=["t_q", "batch_size", "max_kv"])
def _prepare_paged_req_meta_kernel(
    query_start_loc_ptr,
    seq_lens_ptr,
    req_id_out,
    seq_len_out,
    t_q,
    batch_size,
    max_kv,
    BLOCK_N: tl.constexpr,
) -> None:
    """Binary-search query_start_loc on GPU to map each query token to (req_id, seq_len)."""
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
    t_q_i64 = t_q + tl.zeros((), dtype=tl.int64)
    max_kv_i64 = max_kv + tl.zeros((), dtype=tl.int64)
    mask = offs < t_q_i64
    row_i32 = offs.to(tl.int32)

    total_valid_q = tl.load(query_start_loc_ptr + batch_size).to(tl.int32)
    in_bounds = mask & (row_i32 < total_valid_q)

    lo = triton_upper_bound_cu_seqlens(
        query_start_loc_ptr, row_i32, batch_size, in_bounds, BLOCK_N
    )

    safe_req = tl.minimum(tl.maximum(lo.to(tl.int64), 0), batch_size - 1)
    slen = tl.load(seq_lens_ptr + safe_req, mask=in_bounds, other=0).to(tl.int64)
    slen = tl.where(in_bounds, tl.minimum(tl.maximum(slen, 0), max_kv_i64), 0)
    req_val = tl.where(in_bounds, lo, -1)

    tl.store(req_id_out + offs, req_val.to(tl.int32), mask=mask)
    tl.store(seq_len_out + offs, slen.to(tl.int32), mask=mask)


@triton.jit(do_not_specialize=["t_q", "t_kv", "k_top"])
def _resolve_global_topk_kernel(
    topk_ptr,
    doc_k_start_ptr,
    doc_k_len_ptr,
    global_topk_out,
    t_q,
    t_kv,
    k_top,
    stride_tk_t,
    stride_tk_k,
    HAS_VARLEN: tl.constexpr,
    BLOCK_K: tl.constexpr,
) -> None:
    """Convert in-doc topk_indices [T_q, K_top] to validated global KV indices (-1 if invalid)."""
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1).to(tl.int64)
    t_q_i64 = t_q + tl.zeros((), dtype=tl.int64)
    t_kv_i64 = t_kv + tl.zeros((), dtype=tl.int64)
    k_top_i64 = k_top + tl.zeros((), dtype=tl.int64)
    if row >= t_q_i64:
        return

    cols = tile * BLOCK_K + tl.arange(0, BLOCK_K).to(tl.int64)
    col_mask = cols < k_top_i64

    s_tkt = stride_tk_t + tl.zeros((), dtype=tl.int64)
    s_tkk = stride_tk_k + tl.zeros((), dtype=tl.int64)
    raw = tl.load(topk_ptr + row * s_tkt + cols * s_tkk, mask=col_mask, other=-1).to(tl.int64)

    if HAS_VARLEN:
        k_start = tl.load(doc_k_start_ptr + row).to(tl.int64)
        k_len = tl.load(doc_k_len_ptr + row).to(tl.int64)
    else:
        k_start = tl.zeros((), dtype=tl.int64)
        k_len = t_kv_i64

    g_idx = k_start + raw
    valid = col_mask & (raw >= 0) & (raw < k_len) & (g_idx >= 0) & (g_idx < t_kv_i64)
    out_val = tl.where(valid, g_idx, -1).to(tl.int32)
    tl.store(global_topk_out + row * k_top_i64 + cols, out_val, mask=col_mask)


# ============================================================================
# 4. 0-ULP Absorbed Sparse MLA Forward (Contiguous P/F == Paged D/P)
# ============================================================================


@triton.jit
def _sparse_mla_compute_region(
    q0,
    q1,
    qr,
    kv_ptr,
    topk_ptr,
    block_table_ptr,
    t_i64,
    t_kv_i64,
    k_top_i64,
    region_idx,
    doc_k_start,
    doc_k_len,
    req_i64,
    req_valid,
    bs_i64,
    max_blocks_i64,
    scale_log2,
    s_kv_t,
    s_kv_d,
    s_c_blk,
    s_c_tok,
    s_c_d,
    s_tk_t,
    s_tk_k,
    s_bt_b,
    s_bt_k,
    BLOCK_H: tl.constexpr,
    IS_PAGED: tl.constexpr,
):
    """Execute one frozen R_SPARSE=512 (8 x 64) sparse MLA region.

    Uses zero-spill non-transposed ``2 x 256`` tiling (``Q[BLOCK_H, 256] @ K^T``
    and ``acc = acc * alpha + P_bf16 @ V``). Returns normalized FP32 partial
    ``(o0, o1, lse_r_log2)`` with ``o0, o1`` shaped ``[BLOCK_H, 256]`` and
    ``lse_r_log2`` shaped ``[BLOCK_H]`` (``-inf`` if all 512 slots are invalid).
    """
    neg_inf = -float("inf")
    acc0 = tl.zeros((BLOCK_H, 256), dtype=tl.float32)
    acc1 = tl.zeros((BLOCK_H, 256), dtype=tl.float32)
    m_r = tl.full((BLOCK_H,), neg_inf, dtype=tl.float32)
    l_r = tl.zeros((BLOCK_H,), dtype=tl.float32)

    d256 = tl.arange(0, 256).to(tl.int64)
    d64 = tl.arange(0, 64).to(tl.int64)
    tile_offs = tl.arange(0, 64).to(tl.int64)
    region_base = (region_idx + tl.zeros((), dtype=tl.int64)) * 512

    for sub in range(8):
        slots = region_base + sub * 64 + tile_offs
        slot_in = slots < k_top_i64
        raw_idx = tl.load(
            topk_ptr + t_i64 * s_tk_t + slots * s_tk_k,
            mask=slot_in,
            other=-1,
        ).to(tl.int64)

        if IS_PAGED:
            valid = slot_in & req_valid & (raw_idx >= 0) & (raw_idx < doc_k_len)
            lb = tl.where(valid, raw_idx // bs_i64, 0)
            off = tl.where(valid, raw_idx - lb * bs_i64, 0)
            valid = valid & (lb < max_blocks_i64)
            pb = tl.load(
                block_table_ptr + req_i64 * s_bt_b + lb * s_bt_k,
                mask=valid,
                other=-1,
            ).to(tl.int64)
            valid = valid & (pb >= 0)
            kv_row_off = tl.where(valid, pb * s_c_blk + off * s_c_tok, 0)
            stride_d = s_c_d
        else:
            valid = slot_in & (raw_idx >= 0) & (raw_idx < doc_k_len)
            g_idx = doc_k_start + raw_idx
            valid = valid & (g_idx >= 0) & (g_idx < t_kv_i64)
            kv_row_off = tl.where(valid, g_idx * s_kv_t, 0)
            stride_d = s_kv_d

        any_valid = tl.sum(valid.to(tl.int32), axis=0) > 0
        if any_valid:
            row_ptrs = kv_ptr + kv_row_off[:, None]
            k0 = tl.load(row_ptrs + d256[None, :] * stride_d, mask=valid[:, None], other=0.0)
            k1 = tl.load(row_ptrs + (256 + d256[None, :]) * stride_d, mask=valid[:, None], other=0.0)
            kr = tl.load(row_ptrs + (512 + d64[None, :]) * stride_d, mask=valid[:, None], other=0.0)

            # Fixed sequential K=16 accumulation: NoPE [0..511] then RoPE [512..575]
            s = tl.dot(q0, tl.trans(k0), out_dtype=tl.float32)
            s = tl.dot(q1, tl.trans(k1), acc=s, out_dtype=tl.float32)
            s = tl.dot(qr, tl.trans(kr), acc=s, out_dtype=tl.float32)

            s_log2 = tl.where(valid[None, :], s * scale_log2, neg_inf)
            tile_max = tl.max(s_log2, axis=1)
            m_new = tl.maximum(m_r, tile_max)
            has_prev = m_r > neg_inf
            diff_m = tl.where(has_prev, m_r - m_new, neg_inf)
            alpha = tl.where(has_prev, tl.math.exp2(diff_m), 0.0)

            p_f32 = tl.where(valid[None, :], tl.math.exp2(s_log2 - m_new[:, None]), 0.0)
            # Fixed 8x8 reduction tree (independent of num_warps)
            p_8x8 = tl.reshape(p_f32, (BLOCK_H, 8, 8))
            row_sum = tl.sum(tl.sum(p_8x8, axis=2), axis=1)
            l_r = l_r * alpha + row_sum
            m_r = m_new

            p_bf16 = p_f32.to(tl.bfloat16)
            acc0 = acc0 * alpha[:, None] + tl.dot(p_bf16, k0, out_dtype=tl.float32)
            acc1 = acc1 * alpha[:, None] + tl.dot(p_bf16, k1, out_dtype=tl.float32)

    has_r = l_r > 0.0
    safe_l = tl.where(has_r, l_r, 1.0)
    inv_l = tl.where(has_r, tl.div_rn(1.0, safe_l), 0.0)
    o0 = acc0 * inv_l[:, None]
    o1 = acc1 * inv_l[:, None]
    lse_r = tl.where(has_r, m_r + tl.math.log2(safe_l), neg_inf)
    return o0, o1, lse_r


@triton.jit
def _load_q_tiles_nt(
    q_nope_ptr,
    q_pe_ptr,
    t_i64,
    h_offs,
    h_mask,
    s_qn_t,
    s_qn_h,
    s_qn_d,
    s_qp_t,
    s_qp_h,
    s_qp_d,
):
    """Load coalesced Q tiles [BLOCK_H, 256] x 2 (NoPE) and [BLOCK_H, 64] (RoPE)."""
    d256 = tl.arange(0, 256).to(tl.int64)
    d64 = tl.arange(0, 64).to(tl.int64)
    qn_base = q_nope_ptr + t_i64 * s_qn_t + h_offs[:, None] * s_qn_h
    q0 = tl.load(qn_base + d256[None, :] * s_qn_d, mask=h_mask[:, None], other=0.0)
    q1 = tl.load(qn_base + (256 + d256[None, :]) * s_qn_d, mask=h_mask[:, None], other=0.0)
    qp_base = q_pe_ptr + t_i64 * s_qp_t + h_offs[:, None] * s_qp_h
    qr = tl.load(qp_base + d64[None, :] * s_qp_d, mask=h_mask[:, None], other=0.0)
    return q0, q1, qr


@triton.jit
def _resolve_query_doc_meta(
    t_i64,
    t_kv_i64,
    doc_k_start_ptr,
    doc_k_len_ptr,
    seq_lens_ptr,
    req_id_ptr,
    max_kv_i64,
    IS_PAGED: tl.constexpr,
    HAS_VARLEN: tl.constexpr,
    PAGED_MODE: tl.constexpr,  # 0: req=t (T==B), 1: req=0 (B==1), 2: precomputed req_id/seq_len
):
    """Resolve (doc_k_start, doc_k_len, req_i64, req_valid) for token t_i64."""
    if IS_PAGED:
        if PAGED_MODE == 0:
            req_i64 = t_i64
            req_valid = True
            slen = tl.load(seq_lens_ptr + req_i64).to(tl.int64)
            doc_k_len = tl.minimum(tl.maximum(slen, 0), max_kv_i64)
        elif PAGED_MODE == 1:
            req_i64 = tl.zeros((), dtype=tl.int64)
            req_valid = True
            slen = tl.load(seq_lens_ptr).to(tl.int64)
            doc_k_len = tl.minimum(tl.maximum(slen, 0), max_kv_i64)
        else:
            req_i64 = tl.load(req_id_ptr + t_i64).to(tl.int64)
            req_valid = req_i64 >= 0
            doc_k_len = tl.load(doc_k_len_ptr + t_i64).to(tl.int64)
        doc_k_start = tl.zeros((), dtype=tl.int64)
    else:
        req_i64 = tl.zeros((), dtype=tl.int64)
        req_valid = True
        if HAS_VARLEN:
            doc_k_start = tl.load(doc_k_start_ptr + t_i64).to(tl.int64)
            doc_k_len = tl.load(doc_k_len_ptr + t_i64).to(tl.int64)
        else:
            doc_k_start = tl.zeros((), dtype=tl.int64)
            doc_k_len = t_kv_i64
    return doc_k_start, doc_k_len, req_i64, req_valid


@triton.jit(
    do_not_specialize=[
        "t_q",
        "t_kv",
        "k_top",
        "num_regions",
        "block_size",
        "max_blocks",
        "scale_log2",
    ]
)
def _glm5_sparse_mla_virtual_kernel(
    q_nope_ptr,
    q_pe_ptr,
    kv_ptr,
    topk_ptr,
    doc_k_start_ptr,
    doc_k_len_ptr,
    block_table_ptr,
    seq_lens_ptr,
    req_id_ptr,
    out_ptr,
    lse_ptr,
    t_q,
    t_kv,
    k_top,
    num_regions,
    block_size,
    max_blocks,
    scale_log2,
    stride_qn_t,
    stride_qn_h,
    stride_qn_d,
    stride_qp_t,
    stride_qp_h,
    stride_qp_d,
    stride_kv_t,
    stride_kv_d,
    stride_c_blk,
    stride_c_tok,
    stride_c_d,
    stride_tk_t,
    stride_tk_k,
    stride_bt_b,
    stride_bt_k,
    stride_o_t,
    stride_o_h,
    stride_o_d,
    stride_lse_t,
    stride_lse_h,
    H_Q: tl.constexpr,
    BLOCK_H: tl.constexpr,
    IS_PAGED: tl.constexpr,
    HAS_VARLEN: tl.constexpr,
    PAGED_MODE: tl.constexpr,
    RETURN_LSE: tl.constexpr,
) -> None:
    """Single-launch zero-workspace Virtual-Split Absorbed Sparse MLA forward."""
    t_i64 = tl.program_id(0).to(tl.int64)
    hg = tl.program_id(1).to(tl.int64)
    t_q_i64 = t_q + tl.zeros((), dtype=tl.int64)
    if t_i64 >= t_q_i64:
        return

    t_kv_i64 = t_kv + tl.zeros((), dtype=tl.int64)
    k_top_i64 = k_top + tl.zeros((), dtype=tl.int64)
    bs_i64 = block_size + tl.zeros((), dtype=tl.int64)
    max_blocks_i64 = max_blocks + tl.zeros((), dtype=tl.int64)
    max_kv_i64 = max_blocks_i64 * bs_i64

    s_qn_t = stride_qn_t + tl.zeros((), dtype=tl.int64)
    s_qn_h = stride_qn_h + tl.zeros((), dtype=tl.int64)
    s_qn_d = stride_qn_d + tl.zeros((), dtype=tl.int64)
    s_qp_t = stride_qp_t + tl.zeros((), dtype=tl.int64)
    s_qp_h = stride_qp_h + tl.zeros((), dtype=tl.int64)
    s_qp_d = stride_qp_d + tl.zeros((), dtype=tl.int64)
    s_kv_t = stride_kv_t + tl.zeros((), dtype=tl.int64)
    s_kv_d = stride_kv_d + tl.zeros((), dtype=tl.int64)
    s_c_blk = stride_c_blk + tl.zeros((), dtype=tl.int64)
    s_c_tok = stride_c_tok + tl.zeros((), dtype=tl.int64)
    s_c_d = stride_c_d + tl.zeros((), dtype=tl.int64)
    s_tk_t = stride_tk_t + tl.zeros((), dtype=tl.int64)
    s_tk_k = stride_tk_k + tl.zeros((), dtype=tl.int64)
    s_bt_b = stride_bt_b + tl.zeros((), dtype=tl.int64)
    s_bt_k = stride_bt_k + tl.zeros((), dtype=tl.int64)
    s_o_t = stride_o_t + tl.zeros((), dtype=tl.int64)
    s_o_h = stride_o_h + tl.zeros((), dtype=tl.int64)
    s_o_d = stride_o_d + tl.zeros((), dtype=tl.int64)
    s_lse_t = stride_lse_t + tl.zeros((), dtype=tl.int64)
    s_lse_h = stride_lse_h + tl.zeros((), dtype=tl.int64)

    h_offs = hg * BLOCK_H + tl.arange(0, BLOCK_H).to(tl.int64)
    h_mask = h_offs < H_Q

    q0, q1, qr = _load_q_tiles_nt(
        q_nope_ptr,
        q_pe_ptr,
        t_i64,
        h_offs,
        h_mask,
        s_qn_t,
        s_qn_h,
        s_qn_d,
        s_qp_t,
        s_qp_h,
        s_qp_d,
    )
    doc_k_start, doc_k_len, req_i64, req_valid = _resolve_query_doc_meta(
        t_i64,
        t_kv_i64,
        doc_k_start_ptr,
        doc_k_len_ptr,
        seq_lens_ptr,
        req_id_ptr,
        max_kv_i64,
        IS_PAGED=IS_PAGED,
        HAS_VARLEN=HAS_VARLEN,
        PAGED_MODE=PAGED_MODE,
    )

    neg_inf = -float("inf")
    tot0 = tl.zeros((BLOCK_H, 256), dtype=tl.float32)
    tot1 = tl.zeros((BLOCK_H, 256), dtype=tl.float32)
    m_tot = tl.full((BLOCK_H,), neg_inf, dtype=tl.float32)
    l_tot = tl.zeros((BLOCK_H,), dtype=tl.float32)

    for r in range(num_regions):
        o0, o1, lse_r = _sparse_mla_compute_region(
            q0,
            q1,
            qr,
            kv_ptr,
            topk_ptr,
            block_table_ptr,
            t_i64,
            t_kv_i64,
            k_top_i64,
            r,
            doc_k_start,
            doc_k_len,
            req_i64,
            req_valid,
            bs_i64,
            max_blocks_i64,
            scale_log2,
            s_kv_t,
            s_kv_d,
            s_c_blk,
            s_c_tok,
            s_c_d,
            s_tk_t,
            s_tk_k,
            s_bt_b,
            s_bt_k,
            BLOCK_H=BLOCK_H,
            IS_PAGED=IS_PAGED,
        )
        has_r = lse_r > neg_inf
        m_new = tl.where(has_r, tl.maximum(m_tot, lse_r), m_tot)
        has_old = m_tot > neg_inf
        diff_old = tl.where(has_r & has_old, m_tot - m_new, neg_inf)
        w_old = tl.where(has_r & has_old, tl.math.exp2(diff_old), 0.0)
        diff_new = tl.where(has_r, lse_r - m_new, neg_inf)
        w_new = tl.where(has_r, tl.math.exp2(diff_new), 0.0)

        tot0 = tl.where(has_r[:, None], tot0 * w_old[:, None] + o0 * w_new[:, None], tot0)
        tot1 = tl.where(has_r[:, None], tot1 * w_old[:, None] + o1 * w_new[:, None], tot1)
        l_tot = tl.where(has_r, l_tot * w_old + w_new, l_tot)
        m_tot = m_new

    has_tot = l_tot > 0.0
    safe_ltot = tl.where(has_tot, l_tot, 1.0)
    inv_tot = tl.where(has_tot, tl.div_rn(1.0, safe_ltot), 0.0)

    d256 = tl.arange(0, 256).to(tl.int64)
    o_base = out_ptr + t_i64 * s_o_t + h_offs[:, None] * s_o_h
    tl.store(
        o_base + d256[None, :] * s_o_d,
        (tot0 * inv_tot[:, None]).to(tl.bfloat16),
        mask=h_mask[:, None],
    )
    tl.store(
        o_base + (256 + d256[None, :]) * s_o_d,
        (tot1 * inv_tot[:, None]).to(tl.bfloat16),
        mask=h_mask[:, None],
    )

    if RETURN_LSE:
        lse_nat = tl.where(has_tot, (m_tot + tl.math.log2(safe_ltot)) * _LN2, neg_inf)
        tl.store(lse_ptr + t_i64 * s_lse_t + h_offs * s_lse_h, lse_nat, mask=h_mask)


@triton.jit(
    do_not_specialize=[
        "t_q",
        "t_kv",
        "k_top",
        "block_size",
        "max_blocks",
        "scale_log2",
    ]
)
def _glm5_sparse_mla_split_prod_kernel(
    q_nope_ptr,
    q_pe_ptr,
    kv_ptr,
    topk_ptr,
    doc_k_start_ptr,
    doc_k_len_ptr,
    block_table_ptr,
    seq_lens_ptr,
    req_id_ptr,
    part_o_ptr,
    part_lse_ptr,
    t_q,
    t_kv,
    k_top,
    block_size,
    max_blocks,
    scale_log2,
    stride_qn_t,
    stride_qn_h,
    stride_qn_d,
    stride_qp_t,
    stride_qp_h,
    stride_qp_d,
    stride_kv_t,
    stride_kv_d,
    stride_c_blk,
    stride_c_tok,
    stride_c_d,
    stride_tk_t,
    stride_tk_k,
    stride_bt_b,
    stride_bt_k,
    stride_po_r,
    stride_po_t,
    stride_po_h,
    stride_pl_r,
    stride_pl_t,
    H_Q: tl.constexpr,
    BLOCK_H: tl.constexpr,
    IS_PAGED: tl.constexpr,
    HAS_VARLEN: tl.constexpr,
    PAGED_MODE: tl.constexpr,
) -> None:
    """Explicit Split-KV producer: computes one R_SPARSE=512 region partial (0-ULP vs virtual)."""
    t_i64 = tl.program_id(0).to(tl.int64)
    r_i64 = tl.program_id(1).to(tl.int64)
    hg = tl.program_id(2).to(tl.int64)
    t_q_i64 = t_q + tl.zeros((), dtype=tl.int64)
    if t_i64 >= t_q_i64:
        return

    t_kv_i64 = t_kv + tl.zeros((), dtype=tl.int64)
    k_top_i64 = k_top + tl.zeros((), dtype=tl.int64)
    bs_i64 = block_size + tl.zeros((), dtype=tl.int64)
    max_blocks_i64 = max_blocks + tl.zeros((), dtype=tl.int64)
    max_kv_i64 = max_blocks_i64 * bs_i64

    s_qn_t = stride_qn_t + tl.zeros((), dtype=tl.int64)
    s_qn_h = stride_qn_h + tl.zeros((), dtype=tl.int64)
    s_qn_d = stride_qn_d + tl.zeros((), dtype=tl.int64)
    s_qp_t = stride_qp_t + tl.zeros((), dtype=tl.int64)
    s_qp_h = stride_qp_h + tl.zeros((), dtype=tl.int64)
    s_qp_d = stride_qp_d + tl.zeros((), dtype=tl.int64)
    s_kv_t = stride_kv_t + tl.zeros((), dtype=tl.int64)
    s_kv_d = stride_kv_d + tl.zeros((), dtype=tl.int64)
    s_c_blk = stride_c_blk + tl.zeros((), dtype=tl.int64)
    s_c_tok = stride_c_tok + tl.zeros((), dtype=tl.int64)
    s_c_d = stride_c_d + tl.zeros((), dtype=tl.int64)
    s_tk_t = stride_tk_t + tl.zeros((), dtype=tl.int64)
    s_tk_k = stride_tk_k + tl.zeros((), dtype=tl.int64)
    s_bt_b = stride_bt_b + tl.zeros((), dtype=tl.int64)
    s_bt_k = stride_bt_k + tl.zeros((), dtype=tl.int64)
    s_po_r = stride_po_r + tl.zeros((), dtype=tl.int64)
    s_po_t = stride_po_t + tl.zeros((), dtype=tl.int64)
    s_po_h = stride_po_h + tl.zeros((), dtype=tl.int64)
    s_pl_r = stride_pl_r + tl.zeros((), dtype=tl.int64)
    s_pl_t = stride_pl_t + tl.zeros((), dtype=tl.int64)

    h_offs = hg * BLOCK_H + tl.arange(0, BLOCK_H).to(tl.int64)
    h_mask = h_offs < H_Q

    q0, q1, qr = _load_q_tiles_nt(
        q_nope_ptr,
        q_pe_ptr,
        t_i64,
        h_offs,
        h_mask,
        s_qn_t,
        s_qn_h,
        s_qn_d,
        s_qp_t,
        s_qp_h,
        s_qp_d,
    )
    doc_k_start, doc_k_len, req_i64, req_valid = _resolve_query_doc_meta(
        t_i64,
        t_kv_i64,
        doc_k_start_ptr,
        doc_k_len_ptr,
        seq_lens_ptr,
        req_id_ptr,
        max_kv_i64,
        IS_PAGED=IS_PAGED,
        HAS_VARLEN=HAS_VARLEN,
        PAGED_MODE=PAGED_MODE,
    )

    o0, o1, lse_r = _sparse_mla_compute_region(
        q0,
        q1,
        qr,
        kv_ptr,
        topk_ptr,
        block_table_ptr,
        t_i64,
        t_kv_i64,
        k_top_i64,
        r_i64,
        doc_k_start,
        doc_k_len,
        req_i64,
        req_valid,
        bs_i64,
        max_blocks_i64,
        scale_log2,
        s_kv_t,
        s_kv_d,
        s_c_blk,
        s_c_tok,
        s_c_d,
        s_tk_t,
        s_tk_k,
        s_bt_b,
        s_bt_k,
        BLOCK_H=BLOCK_H,
        IS_PAGED=IS_PAGED,
    )

    d256 = tl.arange(0, 256).to(tl.int64)
    po_base = part_o_ptr + r_i64 * s_po_r + t_i64 * s_po_t + h_offs[:, None] * s_po_h
    tl.store(po_base + d256[None, :], o0, mask=h_mask[:, None])
    tl.store(po_base + (256 + d256[None, :]), o1, mask=h_mask[:, None])
    tl.store(part_lse_ptr + r_i64 * s_pl_r + t_i64 * s_pl_t + h_offs, lse_r, mask=h_mask)


@triton.jit(do_not_specialize=["t_q", "num_regions"])
def _glm5_sparse_mla_split_merge_kernel(
    part_o_ptr,
    part_lse_ptr,
    out_ptr,
    lse_ptr,
    t_q,
    num_regions,
    stride_po_r,
    stride_po_t,
    stride_po_h,
    stride_pl_r,
    stride_pl_t,
    stride_o_t,
    stride_o_h,
    stride_o_d,
    stride_lse_t,
    stride_lse_h,
    H_Q: tl.constexpr,
    RETURN_LSE: tl.constexpr,
) -> None:
    """Fold explicit Split-KV region partials in strict ascending order r = 0..num_regions-1."""
    t_i64 = tl.program_id(0).to(tl.int64)
    h_i64 = tl.program_id(1).to(tl.int64)
    t_q_i64 = t_q + tl.zeros((), dtype=tl.int64)
    if t_i64 >= t_q_i64 or h_i64 >= H_Q:
        return

    s_po_r = stride_po_r + tl.zeros((), dtype=tl.int64)
    s_po_t = stride_po_t + tl.zeros((), dtype=tl.int64)
    s_po_h = stride_po_h + tl.zeros((), dtype=tl.int64)
    s_pl_r = stride_pl_r + tl.zeros((), dtype=tl.int64)
    s_pl_t = stride_pl_t + tl.zeros((), dtype=tl.int64)
    s_o_t = stride_o_t + tl.zeros((), dtype=tl.int64)
    s_o_h = stride_o_h + tl.zeros((), dtype=tl.int64)
    s_o_d = stride_o_d + tl.zeros((), dtype=tl.int64)
    s_lse_t = stride_lse_t + tl.zeros((), dtype=tl.int64)
    s_lse_h = stride_lse_h + tl.zeros((), dtype=tl.int64)

    d512 = tl.arange(0, 512).to(tl.int64)
    neg_inf = -float("inf")
    tot = tl.zeros((512,), dtype=tl.float32)
    m_tot = neg_inf
    l_tot = 0.0

    for r in range(num_regions):
        r_i64 = r + tl.zeros((), dtype=tl.int64)
        lse_r = tl.load(part_lse_ptr + r_i64 * s_pl_r + t_i64 * s_pl_t + h_i64)
        if lse_r > neg_inf:
            o_r = tl.load(part_o_ptr + r_i64 * s_po_r + t_i64 * s_po_t + h_i64 * s_po_h + d512)
            m_new = tl.maximum(m_tot, lse_r)
            has_old = m_tot > neg_inf
            diff_old = tl.where(has_old, m_tot - m_new, neg_inf)
            w_old = tl.where(has_old, tl.math.exp2(diff_old), 0.0)
            w_new = tl.math.exp2(lse_r - m_new)
            tot = tot * w_old + o_r * w_new
            l_tot = l_tot * w_old + w_new
            m_tot = m_new

    has_tot = l_tot > 0.0
    safe_ltot = tl.where(has_tot, l_tot, 1.0)
    inv_tot = tl.where(has_tot, tl.div_rn(1.0, safe_ltot), 0.0)
    out_val = (tot * inv_tot).to(tl.bfloat16)
    tl.store(out_ptr + t_i64 * s_o_t + h_i64 * s_o_h + d512 * s_o_d, out_val)

    if RETURN_LSE:
        lse_nat = tl.where(has_tot, (m_tot + tl.math.log2(safe_ltot)) * _LN2, neg_inf)
        tl.store(lse_ptr + t_i64 * s_lse_t + h_i64 * s_lse_h, lse_nat)


def _select_block_h(num_heads: int) -> int:
    """Frozen head-tile width depending ONLY on model head count H (never on T/B/P/D/F)."""
    return 32 if num_heads >= 32 else 16


def _should_use_split_kv(
    t_q: int,
    num_heads: int,
    num_regions: int,
    device: torch.device | None = None,
) -> bool:
    if num_regions <= 1 or t_q <= 0:
        return False
    n_sm = max(1, sm_count(device))
    # H <= 32 (e.g. TP8 H=8) wins up to 2 waves of split CTAs; H > 32 wins for 1 wave.
    max_waves = 2 if num_heads <= 32 else 1
    if t_q * num_regions > max_waves * n_sm:
        return False
    workspace_bytes = num_regions * t_q * num_heads * GLM5_MLA_KV_LORA_RANK * 4
    return workspace_bytes <= _SPLIT_KV_MAX_WORKSPACE_BYTES


def _validate_sparse_mla_q_and_topk(
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    topk_indices: torch.Tensor,
    *,
    fn_name: str,
) -> tuple[int, int, int, torch.Tensor]:
    if not q_nope.is_cuda or not q_pe.is_cuda or not topk_indices.is_cuda:
        raise ValueError(f"{fn_name} requires CUDA tensors")
    if not (q_nope.device == q_pe.device == topk_indices.device):
        raise ValueError(f"{fn_name} inputs must share the same CUDA device")
    if q_nope.ndim != 3 or q_pe.ndim != 3:
        raise ValueError(
            f"{fn_name} requires 3D q_nope [T, H, 512] and q_pe [T, H, 64], "
            f"got {tuple(q_nope.shape)} and {tuple(q_pe.shape)}"
        )
    if q_nope.dtype != torch.bfloat16 or q_pe.dtype != torch.bfloat16:
        raise ValueError(f"{fn_name} requires BF16 queries, got {q_nope.dtype} and {q_pe.dtype}")
    t_q, num_heads, d_nope = int(q_nope.shape[0]), int(q_nope.shape[1]), int(q_nope.shape[2])
    if int(q_pe.shape[0]) != t_q or int(q_pe.shape[1]) != num_heads:
        raise ValueError(f"q_nope/q_pe shape mismatch: {tuple(q_nope.shape)} vs {tuple(q_pe.shape)}")
    d_rope = int(q_pe.shape[2])
    if d_nope != GLM5_MLA_KV_LORA_RANK or d_rope != GLM5_MLA_QK_ROPE_HEAD_DIM:
        raise ValueError(
            f"{fn_name} requires D_nope={GLM5_MLA_KV_LORA_RANK} and D_rope={GLM5_MLA_QK_ROPE_HEAD_DIM}, "
            f"got ({d_nope}, {d_rope})"
        )
    if topk_indices.ndim != 2 or int(topk_indices.shape[0]) != t_q:
        raise ValueError(
            f"topk_indices must have shape [{t_q}, K_top], got {tuple(topk_indices.shape)}"
        )
    if topk_indices.dtype == torch.int32:
        tk_i32 = topk_indices
    elif topk_indices.dtype == torch.uint16:
        from .indexer import glm5_unpack_topk_indices_int32

        tk_i32 = glm5_unpack_topk_indices_int32(topk_indices)
    elif topk_indices.dtype == torch.int64:
        tk_i32 = topk_indices.to(torch.int32)
    else:
        raise ValueError(
            f"topk_indices must be int32, uint16, or int64, got {topk_indices.dtype}"
        )
    return t_q, num_heads, int(tk_i32.shape[1]), tk_i32


# ============================================================================
# 4b. SM100 CuTe DSL tcgen05 Absorbed Sparse MLA Forward (0-ULP P == D == F)
# ============================================================================

if _HAS_SM100_CUTE:

    class _Glm5SparseMlaMergeSm100:
        """128-bit vectorized Split-KV region merge (128 threads/CTA, 4 dims/thr, 0-ULP)."""

        def __init__(self) -> None:
            self.threads_per_cta = 128

        @cute.jit
        def __call__(
            self,
            mPartO: cute.Tensor,    # [num_regions * T_q, 64, 512] fp32 contiguous
            mPartLse: cute.Tensor,  # [num_regions, T_q, H] fp32 contiguous
            mOut: cute.Tensor,      # [T_q, H, 512] bf16 contiguous
            mLse: cute.Tensor,      # [T_q, H] fp32
            t_q: Int32,
            num_heads: Int32,
            num_regions: Int32,
            return_lse: Int32,
            out_stride_t: Int64,
            out_stride_h: Int64,
            lse_stride_t: Int64,
            lse_stride_h: Int64,
            stream: Any,
        ) -> None:
            self.kernel(
                mPartO,
                mPartLse,
                mOut,
                mLse,
                t_q,
                num_heads,
                num_regions,
                return_lse,
                out_stride_t,
                out_stride_h,
                lse_stride_t,
                lse_stride_h,
            ).launch(
                grid=(t_q, num_heads, 1),
                block=(self.threads_per_cta, 1, 1),
                stream=stream,
            )

        @cute.kernel
        def kernel(
            self,
            mPartO: cute.Tensor,
            mPartLse: cute.Tensor,
            mOut: cute.Tensor,
            mLse: cute.Tensor,
            t_q: Int32,
            num_heads: Int32,
            num_regions: Int32,
            return_lse: Int32,
            out_stride_t: Int64,
            out_stride_h: Int64,
            lse_stride_t: Int64,
            lse_stride_h: Int64,
        ) -> None:
            tok, h, _ = cute.arch.block_idx()
            tidx, _, _ = cute.arch.thread_idx()
            if tok < t_q and h < num_heads:
                tok64 = Int64(tok)
                h64 = Int64(h)
                t_q64 = Int64(t_q)
                nh64 = Int64(num_heads)

                po_base = Int64(mPartO.iterator.toint()) + h64 * Int64(2048) + Int64(tidx) * Int64(16)
                pl_base = Int64(mPartLse.iterator.toint()) + (tok64 * nh64 + h64) * Int64(4)
                out_ptr = (
                    Int64(mOut.iterator.toint())
                    + (tok64 * out_stride_t + h64 * out_stride_h) * Int64(2)
                    + Int64(tidx) * Int64(8)
                )

                neg_inf = Float32(-float("inf"))
                zero_f = Float32(0.0)
                one_f = Float32(1.0)
                ln2_f = Float32(_LN2_FLOAT)

                t0 = zero_f
                t1 = zero_f
                t2 = zero_f
                t3 = zero_f
                m_tot = neg_inf
                l_tot = zero_f
                has_any = Int32(0)

                for r in cutlass.range(num_regions, unroll=1):
                    r64 = Int64(r)
                    lr = ld_global_f32(pl_base + r64 * t_q64 * nh64 * Int64(4))
                    if lr > neg_inf:
                        slot64 = r64 * t_q64 + tok64
                        o0, o1, o2, o3 = ld_global_v4_f32(
                            po_base + slot64 * nh64 * Int64(2048)
                        )
                        if has_any == Int32(0):
                            t0 = o0
                            t1 = o1
                            t2 = o2
                            t3 = o3
                            m_tot = lr
                            l_tot = one_f
                            has_any = Int32(1)
                        else:
                            mn = _max_f32(m_tot, lr)
                            wo = _ex2_ftz(_sub_rn(m_tot, mn))
                            wn = _ex2_ftz(_sub_rn(lr, mn))
                            t0 = _add_rn(_mul_rn(t0, wo), _mul_rn(o0, wn))
                            t1 = _add_rn(_mul_rn(t1, wo), _mul_rn(o1, wn))
                            t2 = _add_rn(_mul_rn(t2, wo), _mul_rn(o2, wn))
                            t3 = _add_rn(_mul_rn(t3, wo), _mul_rn(o3, wn))
                            l_tot = _add_rn(_mul_rn(l_tot, wo), wn)
                            m_tot = mn

                inv_tot = _rcp_rn(l_tot) if l_tot > zero_f else zero_f
                if l_tot > zero_f:
                    t0 = _mul_rn(t0, inv_tot)
                    t1 = _mul_rn(t1, inv_tot)
                    t2 = _mul_rn(t2, inv_tot)
                    t3 = _mul_rn(t3, inv_tot)
                else:
                    t0 = zero_f
                    t1 = zero_f
                    t2 = zero_f
                    t3 = zero_f

                st_global_cs_v2_u32(out_ptr, _pack_bf16x2(t0, t1), _pack_bf16x2(t2, t3))
                if return_lse != Int32(0) and tidx == Int32(0):
                    lv = _mul_rn(_add_rn(m_tot, _nv_log2f(l_tot)), ln2_f) if l_tot > zero_f else neg_inf
                    lse_addr = Int64(mLse.iterator.toint()) + (tok64 * lse_stride_t + h64 * lse_stride_h) * Int64(4)
                    st_global_u32(lse_addr, Uint32(_bitcast_f32_to_i32(lv)))

    def _pack_idesc_bf16(
        m_dim: int,
        n_dim: int,
        *,
        a_major_mn: bool = False,
        b_major_mn: bool = False,
    ) -> int:
        d = (1 << 4) | (1 << 7) | (1 << 10)
        if a_major_mn:
            d |= 1 << 15
        if b_major_mn:
            d |= 1 << 16
        d |= (n_dim >> 3) << 17
        d |= (m_dim >> 4) << 24
        return d

    @cute.jit
    def _make_smem_desc_lo_hi(
        smem_ptr_u32: Uint32,
        lbo_bytes: cutlass.Constexpr[int],
        sbo_bytes: cutlass.Constexpr[int],
        swizzle_mode: cutlass.Constexpr[int],
    ):
        lo = ((Int32(smem_ptr_u32) >> Int32(4)) & Int32(0x3FFF)) | Int32(((lbo_bytes >> 4) & 0x3FFF) << 16)
        hi = Int32(((sbo_bytes >> 4) & 0x3FFF) | (1 << 14) | (swizzle_mode << 29))
        return lo, hi

    class _Glm5SparseMlaSm100:
        """5-WG (640T) SM100 tcgen05.mma.ws + 4w-NoPE/2w-RoPE TMA gather4 + Dual-Correction Sparse MLA."""

        def __init__(self, *, is_paged: bool, split_kv: bool, half_heads: bool = False) -> None:
            self.is_paged = bool(is_paged)
            self.split_kv = bool(split_kv)
            self.half_heads = bool(half_heads)
            self.dtype = cutlass.BFloat16
            self.acc_dtype = Float32
            self.threads_per_cta = 640
            self.kv_stages = 3
            self.kr_stages = 2 if self.half_heads else 1
            self.reg_stages = 2
            self.num_tmem_cols = 512
            # 80 + 160 + 160 + 40 + 40 = 480 WG-units = 61,440 regs (exact 640 * 96 pool).
            self.regs_wg0 = 80
            self.regs_wg1 = 160
            self.regs_wg2 = 160
            self.regs_wg3 = 40
            self.regs_wg4 = 40

        @cute.jit
        def __call__(
            self,
            mQn: cute.Tensor,          # [T_q, H, 512] bf16
            mQp: cute.Tensor,          # [T_q, H, 64] bf16
            mKV2D: cute.Tensor,        # [total_kv_rows, 576] bf16
            mTopK: cute.Tensor,        # [T_q, K_top] int32
            mDocKStart: cute.Tensor,   # [T_q] int32
            mDocKLen: cute.Tensor,     # [T_q] int32
            mBlockTable: cute.Tensor,  # [B, max_blocks] int32
            mSeqLens: cute.Tensor,     # [B] int32
            mReqId: cute.Tensor,       # [T_q] int32
            mOut: cute.Tensor,         # [T_q, H, 512] bf16
            mLse: cute.Tensor,         # [T_q, H] fp32
            mPartO: cute.Tensor,       # split_kv: [num_regions*T_q, H, 512] fp32; virtual: unused dummy
            mPartLse: cute.Tensor,     # [num_regions, T_q, H] fp32
            t_q: Int32,
            t_kv: Int32,
            num_heads: Int32,
            k_top: Int32,
            num_regions: Int32,
            block_size: Int32,
            block_shift: Int32,
            block_stride_tokens: Int32,
            max_blocks: Int32,
            has_varlen: Int32,
            paged_mode: Int32,
            return_lse: Int32,
            scale_log2: Float32,
            qn_stride_t: Int64,
            qn_stride_h: Int64,
            qp_stride_t: Int64,
            qp_stride_h: Int64,
            out_stride_t: Int64,
            out_stride_h: Int64,
            lse_stride_t: Int64,
            lse_stride_h: Int64,
            grid_x: Int32,
            grid_y: Int32,
            stream: Any,
        ) -> None:
            tma_op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
            sw128_atom = tcgen05.make_smem_layout_atom(tcgen05.SmemLayoutAtomKind.K_SW128, self.dtype)
            sw64_atom = tcgen05.make_smem_layout_atom(tcgen05.SmemLayoutAtomKind.K_SW64, self.dtype)
            tma_kv128, _ = cpasync.make_tiled_tma_atom(
                tma_op,
                mKV2D,
                cute.make_composed_layout(sw128_atom.inner, 0, cute.make_layout((1, 64), stride=(64, 1))),
                (1, 64),
            )
            tma_kv64, _ = cpasync.make_tiled_tma_atom(
                tma_op,
                mKV2D,
                cute.make_composed_layout(sw64_atom.inner, 0, cute.make_layout((1, 32), stride=(32, 1))),
                (1, 32),
            )
            q_nope_s2t_layout = cute.make_composed_layout(
                sw128_atom.inner, 0, cute.make_layout((128, (64, 4)), stride=(64, (1, 128 * 64)))
            )
            q_rope_s2t_layout = cute.make_composed_layout(
                sw64_atom.inner, 0, cute.make_layout((128, 32), stride=(32, 1))
            )
            mma_o32 = sm100_utils.make_trivial_tiled_mma(
                self.dtype,
                self.dtype,
                OperandMajorMode.MN,
                OperandMajorMode.K,
                self.acc_dtype,
                tcgen05.CtaGroup.ONE,
                (128, 32),
            )
            mma_o8 = sm100_utils.make_trivial_tiled_mma(
                self.dtype,
                self.dtype,
                OperandMajorMode.MN,
                OperandMajorMode.K,
                self.acc_dtype,
                tcgen05.CtaGroup.ONE,
                (128, 8),
            )

            @cute.struct
            class SharedStorage:
                sK_nope: cute.struct.Align[cute.struct.MemRange[self.dtype, self.kv_stages * 64 * 512], 1024]
                sK_rope: cute.struct.Align[cute.struct.MemRange[self.dtype, self.kr_stages * 64 * 64], 1024]
                sP: cute.struct.Align[cute.struct.MemRange[self.dtype, 64 * 64], 1024]
                sS_exch: cute.struct.Align[
                    cute.struct.MemRange[Float32, (2 if self.half_heads else 4) * 32 * 32], 1024
                ]
                mb_q_s2t_done: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 1], 8]
                mb_qr_s2t_done: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 1], 8]
                mb_kr_full: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, self.kr_stages], 8]
                mb_kr_empty: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, self.kr_stages], 8]
                mb_rm_full: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, self.reg_stages], 8]
                mb_rm_empty: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, self.reg_stages], 8]
                mb_kv_lo_full: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, self.kv_stages], 8]
                mb_kv_lo_empty: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, self.kv_stages], 8]
                mb_kv_hi_full: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, self.kv_stages], 8]
                mb_kv_hi_empty: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, self.kv_stages], 8]
                mb_s_full: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 1], 8]
                mb_s_empty: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 1], 8]
                mb_p_full: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 1], 8]
                mb_p_empty: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 1], 8]
                mb_alpha_full: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 1], 8]
                mb_alpha_empty: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 1], 8]
                mb_o_pv_lo_full: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 1], 8]
                mb_o_pv_hi_full: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 1], 8]
                mb_o_lo_ready: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 1], 8]
                mb_o_hi_ready: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 1], 8]
                mb_lse_full: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 1], 8]
                mb_lse_empty: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 1], 8]
                sRegNAct: cute.struct.Align[cute.struct.MemRange[Int32, self.reg_stages], 4]
                sRegSubs: cute.struct.Align[cute.struct.MemRange[cutlass.Int16, self.reg_stages * 8], 4]
                sRegVLo: cute.struct.Align[cute.struct.MemRange[Uint32, self.reg_stages * 8], 4]
                sRegVHi: cute.struct.Align[cute.struct.MemRange[Uint32, self.reg_stages * 8], 4]
                sMaxExch: cute.struct.Align[cute.struct.MemRange[Float32, 128], 16]
                sSumExch: cute.struct.Align[cute.struct.MemRange[Float32, 64], 16]
                sAlpha: cute.struct.Align[cute.struct.MemRange[Float32, 64], 16]
                sNeedRescale: cute.struct.Align[cute.struct.MemRange[Int32, 2], 4]
                sInvL: cute.struct.Align[cute.struct.MemRange[Float32, 64], 16]
                sLseR: cute.struct.Align[cute.struct.MemRange[Float32, 64], 16]
                tmem_holding_buf: cute.struct.Align[cute.struct.MemRange[Int32, 1], 4]

            assert SharedStorage.size_in_bytes() <= 226 * 1024, (
                f"SMEM overflow: {SharedStorage.size_in_bytes()} bytes"
            )
            self.ss = SharedStorage
            self.kernel(
                mma_o32,
                mma_o8,
                tma_kv128,
                tma_kv64,
                q_nope_s2t_layout,
                q_rope_s2t_layout,
                mQn,
                mQp,
                mKV2D,
                mTopK,
                mDocKStart,
                mDocKLen,
                mBlockTable,
                mSeqLens,
                mReqId,
                mOut,
                mLse,
                mPartO,
                mPartLse,
                t_q,
                t_kv,
                num_heads,
                k_top,
                num_regions,
                block_size,
                block_shift,
                block_stride_tokens,
                max_blocks,
                has_varlen,
                paged_mode,
                return_lse,
                scale_log2,
                qn_stride_t,
                qn_stride_h,
                qp_stride_t,
                qp_stride_h,
                out_stride_t,
                out_stride_h,
                lse_stride_t,
                lse_stride_h,
            ).launch(
                grid=(grid_x, grid_y, 1),
                block=(self.threads_per_cta, 1, 1),
                stream=stream,
                min_blocks_per_mp=1,
            )

        @cute.jit
        def _resolve_slot_kv_row(
            self,
            tok64: Int64,
            slot: Int32,
            k_top: Int32,
            t_kv: Int32,
            doc_k_start: Int32,
            doc_k_len: Int32,
            req_id: Int32,
            block_size: Int32,
            block_shift: Int32,
            block_stride_tokens: Int32,
            max_blocks: Int32,
            mTopK: cute.Tensor,
            mBlockTable: cute.Tensor,
        ) -> Int32:
            kv_row = Int32(-1)
            if slot < k_top:
                raw = mTopK[tok64, Int64(slot)]
                if cutlass.const_expr(self.is_paged):
                    if req_id >= Int32(0) and raw >= Int32(0) and raw < doc_k_len:
                        lb = Int32(0)
                        off = Int32(0)
                        if block_shift >= Int32(0):
                            lb = raw >> block_shift
                            off = raw & (block_size - Int32(1))
                        else:
                            lb = raw // block_size
                            off = raw - lb * block_size
                        if lb < max_blocks:
                            pb = mBlockTable[Int64(req_id), Int64(lb)]
                            if pb >= Int32(0):
                                cand = pb * block_stride_tokens + off
                                if cand >= Int32(0) and cand < t_kv:
                                    kv_row = cand
                else:
                    if raw >= Int32(0) and raw < doc_k_len:
                        g_idx = doc_k_start + raw
                        if g_idx >= Int32(0) and g_idx < t_kv:
                            kv_row = g_idx
            return kv_row

        @cute.jit
        def _issue_qk_ws(
            self,
            tS_addr: Int32,
            tQ_addr: Int32,
            sKn_u32: Uint32,
            sKr_u32: Uint32,
            idesc_qk: Int32,
            mb_kr_full: Any,
            mb_kr_empty: Any,
            mb_kv_lo_full: Any,
            mb_kv_hi_full: Any,
            kr_seq: Int32,
            kv_st: Int32,
            kv_ph: Int32,
        ) -> None:
            if cutlass.const_expr(self.kr_stages == 2):
                kr_st = (kr_seq + Int32(1)) & Int32(1)
                kr_ph = (kr_seq >> Int32(1)) & Int32(1)
                cute.arch.mbarrier_wait(mb_kr_full + kr_st, kr_ph)
                kr_stage_b = Uint32(kr_st * Int32(8192))
                with cute.arch.elect_one():
                    for kb in cutlass.range_constexpr(2):
                        b_lo, b_hi = _make_smem_desc_lo_hi(
                            sKr_u32 + kr_stage_b + Uint32(kb * 32), 16, 512, 4
                        )
                        acc_f = Int32(0) if cutlass.const_expr(kb == 0) else Int32(1)
                        _mma_ws_ts(tS_addr, tQ_addr + Int32(128 + kb * 8), b_lo, b_hi, idesc_qk, acc_f)
                    tcgen05.commit(mb_kr_empty + kr_st)
            else:
                cute.arch.mbarrier_wait(mb_kr_full, kr_seq & Int32(1))
                with cute.arch.elect_one():
                    for kb in cutlass.range_constexpr(2):
                        b_lo, b_hi = _make_smem_desc_lo_hi(sKr_u32 + Uint32(kb * 32), 16, 512, 4)
                        acc_f = Int32(0) if cutlass.const_expr(kb == 0) else Int32(1)
                        _mma_ws_ts(tS_addr, tQ_addr + Int32(128 + kb * 8), b_lo, b_hi, idesc_qk, acc_f)
                    tcgen05.commit(mb_kr_empty)

            stage_b = Uint32(kv_st * Int32(65536))
            cute.arch.mbarrier_wait(mb_kv_lo_full + kv_st, kv_ph)
            with cute.arch.elect_one():
                for c in cutlass.range_constexpr(2):
                    for kb in cutlass.range_constexpr(4):
                        b_lo, b_hi = _make_smem_desc_lo_hi(
                            sKn_u32 + stage_b + Uint32(c * 16384 + kb * 32), 16, 1024, 2
                        )
                        _mma_ws_ts(tS_addr, tQ_addr + Int32((c * 4 + kb) * 8), b_lo, b_hi, idesc_qk, Int32(1))

            cute.arch.mbarrier_wait(mb_kv_hi_full + kv_st, kv_ph)
            with cute.arch.elect_one():
                for c in cutlass.range_constexpr(2, 4):
                    for kb in cutlass.range_constexpr(4):
                        b_lo, b_hi = _make_smem_desc_lo_hi(
                            sKn_u32 + stage_b + Uint32(c * 16384 + kb * 32), 16, 1024, 2
                        )
                        _mma_ws_ts(tS_addr, tQ_addr + Int32((c * 4 + kb) * 8), b_lo, b_hi, idesc_qk, Int32(1))

        @cute.jit
        def _issue_pv_ws(
            self,
            tO_lo_addr: Int32,
            tO_hi_addr: Int32,
            sP_u32: Uint32,
            sKn_u32: Uint32,
            idesc_pv: Int32,
            mb_p_full: Any,
            mb_p_empty: Any,
            mb_o_lo_ready: Any,
            mb_o_hi_ready: Any,
            mb_o_pv_lo_full: Any,
            mb_o_pv_hi_full: Any,
            mb_kv_lo_empty: Any,
            mb_kv_hi_empty: Any,
            p_seq: Int32,
            o_ready_seq: Int32,
            pv_st: Int32,
            is_first: Int32,
        ) -> None:
            cute.arch.mbarrier_wait(mb_p_full, p_seq & Int32(1))
            pv_stage_b = Uint32(pv_st * Int32(65536))
            if o_ready_seq > Int32(0):
                cute.arch.mbarrier_wait(mb_o_lo_ready, (o_ready_seq - Int32(1)) & Int32(1))
            with cute.arch.elect_one():
                for kb in cutlass.range_constexpr(4):
                    a_lo, a_hi = _make_smem_desc_lo_hi(sP_u32 + Uint32(kb * 32), 16, 1024, 2)
                    b0_lo, b0_hi = _make_smem_desc_lo_hi(
                        sKn_u32 + pv_stage_b + Uint32(kb * 2048), 8192, 1024, 2
                    )
                    acc_f = Int32(0) if (is_first != Int32(0) and cutlass.const_expr(kb == 0)) else Int32(1)
                    _mma_ws_ss(tO_lo_addr, a_lo, a_hi, b0_lo, b0_hi, idesc_pv, acc_f)
                tcgen05.commit(mb_kv_lo_empty + pv_st)
                tcgen05.commit(mb_o_pv_lo_full)

            if o_ready_seq > Int32(0):
                cute.arch.mbarrier_wait(mb_o_hi_ready, (o_ready_seq - Int32(1)) & Int32(1))
            with cute.arch.elect_one():
                for kb in cutlass.range_constexpr(4):
                    a_lo, a_hi = _make_smem_desc_lo_hi(sP_u32 + Uint32(kb * 32), 16, 1024, 2)
                    b1_lo, b1_hi = _make_smem_desc_lo_hi(
                        sKn_u32 + pv_stage_b + Uint32(32768 + kb * 2048), 8192, 1024, 2
                    )
                    acc_f = Int32(0) if (is_first != Int32(0) and cutlass.const_expr(kb == 0)) else Int32(1)
                    _mma_ws_ss(tO_hi_addr, a_lo, a_hi, b1_lo, b1_hi, idesc_pv, acc_f)
                tcgen05.commit(mb_kv_hi_empty + pv_st)
                tcgen05.commit(mb_p_empty)
                tcgen05.commit(mb_o_pv_hi_full)

        @cute.jit
        def _run_correction_wg(
            self,
            tmem: Any,
            mma_o8: Any,
            mOut: cute.Tensor,
            mLse: cute.Tensor,
            mPartO: cute.Tensor,
            mPartLse: cute.Tensor,
            sK_nope_u32: Uint32,
            sRegNAct: Any,
            sAlpha: Any,
            sNeedRescale: Any,
            sInvL: Any,
            sLseR: Any,
            mb_rm_full: Any,
            mb_rm_empty: Any,
            mb_alpha_full: Any,
            mb_alpha_empty: Any,
            mb_o_pv_full: Any,
            mb_o_ready: Any,
            mb_lse_full: Any,
            mb_lse_empty: Any,
            tok: Int32,
            t_q: Int32,
            num_heads: Int32,
            r_start: Int32,
            r_end: Int32,
            return_lse: Int32,
            out_stride_t: Int64,
            out_stride_h: Int64,
            lse_stride_t: Int64,
            lse_stride_h: Int64,
            local_tidx: Int32,
            local_warp: Int32,
            lane_idx: Int32,
            is_hi_d: cutlass.Constexpr[bool],
        ) -> None:
            tmem.wait_for_alloc()
            tmem_base = tmem.retrieve_ptr(self.acc_dtype)
            tmem_o_off = 128 if cutlass.const_expr(is_hi_d) else 0

            tO8_fake = mma_o8.make_fragment_C(mma_o8.partition_shape_C((128, 8)))
            tO_ref = cute.make_tensor(tmem_base + tmem_o_off, tO8_fake.layout)[((None, None), 0, 0)]
            copy_ld = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x8), Float32)
            copy_st = cute.make_copy_atom(tcgen05.St32x32bOp(tcgen05.Repetition.x8), Float32)
            tiled_ld = tcgen05.make_tmem_copy(copy_ld, tO_ref)
            tiled_st = tcgen05.make_tmem_copy(copy_st, tO_ref)
            thr_ld = tiled_ld.get_slice(local_tidx)
            thr_st = tiled_st.get_slice(local_tidx)
            cO8_shape = thr_ld.partition_D(cute.make_identity_tensor((128, 8))).shape
            rO = cute.make_rmem_tensor(cO8_shape, Float32)

            head_half = local_warp & Int32(1)
            d_sub = (local_warp >> Int32(1)) & Int32(1)
            h = head_half * Int32(32) + lane_idx
            d_base = (Int32(256) if cutlass.const_expr(is_hi_d) else Int32(0)) + d_sub * Int32(128)
            tok64 = Int64(tok)

            neg_inf = Float32(-float("inf"))
            zero_f = Float32(0.0)
            one_f = Float32(1.0)

            if cutlass.const_expr(not self.split_kv):
                rTot = cute.make_rmem_tensor((128,), Float32)
                for c in cutlass.range_constexpr(16):
                    for j in cutlass.range_constexpr(8):
                        rTot[c * 8 + j] = zero_f
            m_tot = neg_inf
            l_tot = zero_f
            has_any_reg = Int32(0)

            rm_seq = Int32(0)
            alpha_seq = Int32(0)
            o_pv_seq = Int32(0)
            lse_seq = Int32(0)

            for r in cutlass.range(r_start, r_end, unroll=1):
                rm_st = rm_seq & Int32(1)
                rm_ph = (rm_seq >> Int32(1)) & Int32(1)
                cute.arch.mbarrier_wait(mb_rm_full + rm_st, rm_ph)
                n_act = sRegNAct[rm_st]
                if n_act > Int32(0):
                    for step in cutlass.range(Int32(1), n_act, unroll=1):
                        cute.arch.mbarrier_wait(mb_alpha_full, alpha_seq & Int32(1))
                        need_r = sNeedRescale[head_half] != Int32(0)
                        a_val = sAlpha[h]
                        cute.arch.mbarrier_arrive(mb_alpha_empty)
                        alpha_seq = alpha_seq + Int32(1)

                        cute.arch.mbarrier_wait(mb_o_pv_full, o_pv_seq & Int32(1))
                        if need_r:
                            for c in cutlass.range_constexpr(16):
                                tOc = cute.make_tensor(tmem_base + tmem_o_off + c * 8, tO8_fake.layout)[
                                    ((None, None), 0, 0)
                                ]
                                cute.copy(tiled_ld, thr_ld.partition_S(tOc), rO)
                                cute.arch.fence_view_async_tmem_load()
                                for j in cutlass.range_constexpr(8):
                                    rO[j] = _mul_rn(rO[j], a_val)
                                cute.copy(tiled_st, rO, thr_st.partition_D(tOc))
                            cute.arch.fence_view_async_tmem_store()
                        cute.arch.mbarrier_arrive(mb_o_ready)
                        o_pv_seq = o_pv_seq + Int32(1)

                    cute.arch.mbarrier_wait(mb_o_pv_full, o_pv_seq & Int32(1))
                    cute.arch.mbarrier_wait(mb_lse_full, lse_seq & Int32(1))
                    inv_l = sInvL[h]
                    lr = sLseR[h]
                    cute.arch.mbarrier_arrive(mb_lse_empty)
                    lse_seq = lse_seq + Int32(1)

                    if cutlass.const_expr(self.split_kv):
                        h_valid = h < num_heads
                        slot64 = Int64(r) * Int64(t_q) + tok64
                        po_ptr = (
                            Int64(mPartO.iterator.toint())
                            + slot64 * Int64(num_heads) * Int64(2048)
                            + (Int64(h) * Int64(512) + Int64(d_base)) * Int64(4)
                        )
                        for c in cutlass.range_constexpr(16):
                            tOc = cute.make_tensor(tmem_base + tmem_o_off + c * 8, tO8_fake.layout)[
                                ((None, None), 0, 0)
                            ]
                            cute.copy(tiled_ld, thr_ld.partition_S(tOc), rO)
                            cute.arch.fence_view_async_tmem_load()
                            if h_valid:
                                for v in cutlass.range_constexpr(2):
                                    st_global_cs_v4_f32(
                                        po_ptr + Int64((c * 8 + v * 4) * 4),
                                        _mul_rn(rO[v * 4 + 0], inv_l),
                                        _mul_rn(rO[v * 4 + 1], inv_l),
                                        _mul_rn(rO[v * 4 + 2], inv_l),
                                        _mul_rn(rO[v * 4 + 3], inv_l),
                                    )
                        if cutlass.const_expr(not is_hi_d):
                            if d_sub == Int32(0) and h_valid:
                                pl_addr = (
                                    Int64(mPartLse.iterator.toint())
                                    + (slot64 * Int64(num_heads) + Int64(h)) * Int64(4)
                                )
                                st_global_u32(pl_addr, Uint32(_bitcast_f32_to_i32(lr)))
                        cute.arch.mbarrier_arrive(mb_o_ready)
                    else:
                        if has_any_reg == Int32(0):
                            m_tot = lr
                            l_tot = one_f if lr > neg_inf else zero_f
                            for c in cutlass.range_constexpr(16):
                                tOc = cute.make_tensor(tmem_base + tmem_o_off + c * 8, tO8_fake.layout)[
                                    ((None, None), 0, 0)
                                ]
                                cute.copy(tiled_ld, thr_ld.partition_S(tOc), rO)
                                cute.arch.fence_view_async_tmem_load()
                                for j in cutlass.range_constexpr(8):
                                    rTot[c * 8 + j] = _mul_rn(rO[j], inv_l)
                            cute.arch.mbarrier_arrive(mb_o_ready)
                            has_any_reg = Int32(1)
                        else:
                            mn = _max_f32(m_tot, lr)
                            wo = _ex2_ftz(_sub_rn(m_tot, mn)) if m_tot > neg_inf else zero_f
                            wn = _ex2_ftz(_sub_rn(lr, mn)) if lr > neg_inf else zero_f
                            l_tot = _add_rn(_mul_rn(l_tot, wo), wn)
                            m_tot = mn
                            for c in cutlass.range_constexpr(16):
                                tOc = cute.make_tensor(tmem_base + tmem_o_off + c * 8, tO8_fake.layout)[
                                    ((None, None), 0, 0)
                                ]
                                cute.copy(tiled_ld, thr_ld.partition_S(tOc), rO)
                                cute.arch.fence_view_async_tmem_load()
                                for j in cutlass.range_constexpr(8):
                                    ov = _mul_rn(rO[j], inv_l)
                                    rTot[c * 8 + j] = _add_rn(_mul_rn(rTot[c * 8 + j], wo), _mul_rn(ov, wn))
                            cute.arch.mbarrier_arrive(mb_o_ready)
                    o_pv_seq = o_pv_seq + Int32(1)
                else:
                    if cutlass.const_expr(self.split_kv and not is_hi_d):
                        if d_sub == Int32(0) and h < num_heads:
                            slot64 = Int64(r) * Int64(t_q) + tok64
                            pl_addr = (
                                Int64(mPartLse.iterator.toint())
                                + (slot64 * Int64(num_heads) + Int64(h)) * Int64(4)
                            )
                            st_global_u32(pl_addr, Uint32(_bitcast_f32_to_i32(neg_inf)))

                cute.arch.mbarrier_arrive(mb_rm_empty + rm_st)
                rm_seq = rm_seq + Int32(1)

            if cutlass.const_expr(not self.split_kv):
                out_tok_d_ptr = Int64(mOut.iterator.toint()) + (tok64 * out_stride_t + Int64(d_base)) * Int64(2)
                out_st_h_b = out_stride_h * Int64(2)
                lse_ptr = Int64(mLse.iterator.toint()) + (tok64 * lse_stride_t + Int64(h) * lse_stride_h) * Int64(4)
                # Coalesced 256B/head epilogue staged via disjoint 8 KiB/warp slabs of sK_nope[0]
                # (slabs 0..3 for WG1 after PV_lo done, slabs 4..7 for WG2 after PV_hi done).
                s_epil_warp = sK_nope_u32 + Uint32(
                    ((Int32(4) if cutlass.const_expr(is_hi_d) else Int32(0)) + local_warp) * Int32(8192)
                )
                r_pair = lane_idx >> Int32(4)
                v_col = lane_idx & Int32(15)
                h_valid = h < num_heads
                ln2_f = Float32(_LN2_FLOAT)

                if has_any_reg != Int32(0):
                    has_tot = l_tot > zero_f
                    inv_tot = _rcp_rn(l_tot) if has_tot else zero_f
                    s_row_base = s_epil_warp + Uint32(lane_idx * Int32(256))
                    sw_lane = lane_idx & Int32(7)
                    if has_tot:
                        for v in cutlass.range_constexpr(16):
                            b = v * 8
                            p0 = _pack_bf16x2(_mul_rn(rTot[b + 0], inv_tot), _mul_rn(rTot[b + 1], inv_tot))
                            p1 = _pack_bf16x2(_mul_rn(rTot[b + 2], inv_tot), _mul_rn(rTot[b + 3], inv_tot))
                            p2 = _pack_bf16x2(_mul_rn(rTot[b + 4], inv_tot), _mul_rn(rTot[b + 5], inv_tot))
                            p3 = _pack_bf16x2(_mul_rn(rTot[b + 6], inv_tot), _mul_rn(rTot[b + 7], inv_tot))
                            sw_b = Uint32((Int32(v) ^ sw_lane) * Int32(16))
                            _st_shared_v4_u32(s_row_base + sw_b, p0, p1, p2, p3)
                    else:
                        u0 = Uint32(0)
                        for v in cutlass.range_constexpr(16):
                            sw_b = Uint32((Int32(v) ^ sw_lane) * Int32(16))
                            _st_shared_v4_u32(s_row_base + sw_b, u0, u0, u0, u0)
                    cute.arch.sync_warp()
                    for it in cutlass.range_constexpr(16):
                        lh = Int32(it * 2) + r_pair
                        gh = head_half * Int32(32) + lh
                        if gh < num_heads:
                            sw_v = (v_col ^ (lh & Int32(7))) * Int32(16)
                            f0, f1, f2, f3 = ld_shared_v4_f32(s_epil_warp + Uint32(lh * Int32(256) + sw_v))
                            st_global_cs_v4_f32(
                                out_tok_d_ptr + Int64(gh) * out_st_h_b + Int64(v_col * Int32(16)),
                                f0,
                                f1,
                                f2,
                                f3,
                            )
                    if cutlass.const_expr(not is_hi_d):
                        if d_sub == Int32(0) and return_lse != Int32(0) and h_valid:
                            lv = _mul_rn(_add_rn(m_tot, _nv_log2f(l_tot)), ln2_f) if has_tot else neg_inf
                            st_global_u32(lse_ptr, Uint32(_bitcast_f32_to_i32(lv)))
                else:
                    u0 = Uint32(0)
                    for it in cutlass.range_constexpr(16):
                        lh = Int32(it * 2) + r_pair
                        gh = head_half * Int32(32) + lh
                        if gh < num_heads:
                            st_global_cs_v4_u32(
                                out_tok_d_ptr + Int64(gh) * out_st_h_b + Int64(v_col * Int32(16)),
                                u0,
                                u0,
                                u0,
                                u0,
                            )
                    if cutlass.const_expr(not is_hi_d):
                        if d_sub == Int32(0) and return_lse != Int32(0) and h_valid:
                            st_global_u32(lse_ptr, Uint32(_bitcast_f32_to_i32(neg_inf)))

        @cute.kernel
        def kernel(
            self,
            mma_o32: Any,
            mma_o8: Any,
            tma_kv128: Any,
            tma_kv64: Any,
            q_nope_s2t_layout: Any,
            q_rope_s2t_layout: Any,
            mQn: cute.Tensor,
            mQp: cute.Tensor,
            mKV2D: cute.Tensor,
            mTopK: cute.Tensor,
            mDocKStart: cute.Tensor,
            mDocKLen: cute.Tensor,
            mBlockTable: cute.Tensor,
            mSeqLens: cute.Tensor,
            mReqId: cute.Tensor,
            mOut: cute.Tensor,
            mLse: cute.Tensor,
            mPartO: cute.Tensor,
            mPartLse: cute.Tensor,
            t_q: Int32,
            t_kv: Int32,
            num_heads: Int32,
            k_top: Int32,
            num_regions: Int32,
            block_size: Int32,
            block_shift: Int32,
            block_stride_tokens: Int32,
            max_blocks: Int32,
            has_varlen: Int32,
            paged_mode: Int32,
            return_lse: Int32,
            scale_log2: Float32,
            qn_stride_t: Int64,
            qn_stride_h: Int64,
            qp_stride_t: Int64,
            qp_stride_h: Int64,
            out_stride_t: Int64,
            out_stride_h: Int64,
            lse_stride_t: Int64,
            lse_stride_h: Int64,
        ) -> None:
            bidx, bidy, _ = cute.arch.block_idx()
            tidx, _, _ = cute.arch.thread_idx()
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            lane_idx = tidx & Int32(31)

            if warp_idx == Int32(12):
                cpasync.prefetch_descriptor(tma_kv128)
                cpasync.prefetch_descriptor(tma_kv64)

            smem = cutlass.utils.SmemAllocator()
            st = smem.allocate(self.ss)

            sK_nope_flat = st.sK_nope.get_tensor(
                cute.make_layout((16, 8, 256, self.kv_stages), stride=(256, 4096, 1, 64 * 512))
            )
            sK_rope_flat = st.sK_rope.get_tensor(
                cute.make_layout((16, 2, 128, self.kr_stages), stride=(128, 2048, 1, 64 * 64))
            )
            sK_nope_u32 = Uint32(st.sK_nope.data_ptr().toint())
            sK_rope_u32 = Uint32(st.sK_rope.data_ptr().toint())
            sP_u32 = Uint32(st.sP.data_ptr().toint())
            sS_exch_u32 = Uint32(st.sS_exch.data_ptr().toint())

            sRegNAct = st.sRegNAct.get_tensor(cute.make_layout((self.reg_stages,)))
            sRegSubs = st.sRegSubs.get_tensor(cute.make_layout((self.reg_stages, 8), stride=(8, 1)))
            sRegVLo = st.sRegVLo.get_tensor(cute.make_layout((self.reg_stages, 8), stride=(8, 1)))
            sRegVHi = st.sRegVHi.get_tensor(cute.make_layout((self.reg_stages, 8), stride=(8, 1)))
            sMaxExch = st.sMaxExch.get_tensor(cute.make_layout((2, 64), stride=(64, 1)))
            sSumExch = st.sSumExch.get_tensor(cute.make_layout((64,)))
            sAlpha = st.sAlpha.get_tensor(cute.make_layout((64,)))
            sNeedRescale = st.sNeedRescale.get_tensor(cute.make_layout((2,)))
            sInvL = st.sInvL.get_tensor(cute.make_layout((64,)))
            sLseR = st.sLseR.get_tensor(cute.make_layout((64,)))

            mb_q_s2t_done = st.mb_q_s2t_done.data_ptr()
            mb_qr_s2t_done = st.mb_qr_s2t_done.data_ptr()
            mb_kr_full = st.mb_kr_full.data_ptr()
            mb_kr_empty = st.mb_kr_empty.data_ptr()
            mb_rm_full = st.mb_rm_full.data_ptr()
            mb_rm_empty = st.mb_rm_empty.data_ptr()
            mb_kv_lo_full = st.mb_kv_lo_full.data_ptr()
            mb_kv_lo_empty = st.mb_kv_lo_empty.data_ptr()
            mb_kv_hi_full = st.mb_kv_hi_full.data_ptr()
            mb_kv_hi_empty = st.mb_kv_hi_empty.data_ptr()
            mb_s_full = st.mb_s_full.data_ptr()
            mb_s_empty = st.mb_s_empty.data_ptr()
            mb_p_full = st.mb_p_full.data_ptr()
            mb_p_empty = st.mb_p_empty.data_ptr()
            mb_alpha_full = st.mb_alpha_full.data_ptr()
            mb_alpha_empty = st.mb_alpha_empty.data_ptr()
            mb_o_pv_lo_full = st.mb_o_pv_lo_full.data_ptr()
            mb_o_pv_hi_full = st.mb_o_pv_hi_full.data_ptr()
            mb_o_lo_ready = st.mb_o_lo_ready.data_ptr()
            mb_o_hi_ready = st.mb_o_hi_ready.data_ptr()
            mb_lse_full = st.mb_lse_full.data_ptr()
            mb_lse_empty = st.mb_lse_empty.data_ptr()

            tok = bidx if cutlass.const_expr(self.split_kv) else (t_q - Int32(1) - bidx)
            r_start = bidy if cutlass.const_expr(self.split_kv) else Int32(0)
            r_end = (bidy + Int32(1)) if cutlass.const_expr(self.split_kv) else num_regions
            tok64 = Int64(tok)

            active_wg_thr = 64 if cutlass.const_expr(self.half_heads) else 128
            rm_empty_cnt = 199 if cutlass.const_expr(self.half_heads) else 391
            if tidx == Int32(0):
                cute.arch.mbarrier_init(mb_q_s2t_done, 1)
                cute.arch.mbarrier_init(mb_qr_s2t_done, 1)
                for s in cutlass.range_constexpr(self.kr_stages):
                    cute.arch.mbarrier_init(mb_kr_full + s, 2)
                    cute.arch.mbarrier_init(mb_kr_empty + s, 1)
                for s in cutlass.range_constexpr(self.reg_stages):
                    cute.arch.mbarrier_init(mb_rm_full + s, 1)
                    cute.arch.mbarrier_init(mb_rm_empty + s, rm_empty_cnt)
                for s in cutlass.range_constexpr(self.kv_stages):
                    cute.arch.mbarrier_init(mb_kv_lo_full + s, 4)
                    cute.arch.mbarrier_init(mb_kv_lo_empty + s, 1)
                    cute.arch.mbarrier_init(mb_kv_hi_full + s, 4)
                    cute.arch.mbarrier_init(mb_kv_hi_empty + s, 1)
                cute.arch.mbarrier_init(mb_s_full, 1)
                cute.arch.mbarrier_init(mb_s_empty, active_wg_thr)
                cute.arch.mbarrier_init(mb_p_full, active_wg_thr)
                cute.arch.mbarrier_init(mb_p_empty, 1)
                cute.arch.mbarrier_init(mb_alpha_full, active_wg_thr)
                cute.arch.mbarrier_init(mb_alpha_empty, active_wg_thr * 2)
                cute.arch.mbarrier_init(mb_o_pv_lo_full, 1)
                cute.arch.mbarrier_init(mb_o_pv_hi_full, 1)
                cute.arch.mbarrier_init(mb_o_lo_ready, active_wg_thr)
                cute.arch.mbarrier_init(mb_o_hi_ready, active_wg_thr)
                cute.arch.mbarrier_init(mb_lse_full, active_wg_thr)
                cute.arch.mbarrier_init(mb_lse_empty, active_wg_thr * 2)

            tmem_alloc_bar = pipeline.NamedBarrier(
                barrier_id=1, num_threads=224 if cutlass.const_expr(self.half_heads) else 416
            )
            wg0_bar = pipeline.NamedBarrier(barrier_id=2, num_threads=active_wg_thr)
            tmem_free_bar = pipeline.NamedBarrier(barrier_id=4, num_threads=self.threads_per_cta)

            tmem = cutlass.utils.TmemAllocator(
                barrier_for_retrieve=tmem_alloc_bar,
                allocator_warp_id=0,
                is_two_cta=False,
            )

            doc_k_start = Int32(0)
            doc_k_len = t_kv
            req_id = Int32(0)
            if warp_idx >= Int32(12):
                if cutlass.const_expr(self.is_paged):
                    max_kv = max_blocks * block_size
                    if paged_mode == Int32(0):
                        req_id = tok
                        sl = mSeqLens[tok64]
                        doc_k_len = sl if sl < max_kv else max_kv
                        if doc_k_len < Int32(0):
                            doc_k_len = Int32(0)
                    elif paged_mode == Int32(1):
                        req_id = Int32(0)
                        sl = mSeqLens[Int64(0)]
                        doc_k_len = sl if sl < max_kv else max_kv
                        if doc_k_len < Int32(0):
                            doc_k_len = Int32(0)
                    else:
                        req_id = mReqId[tok64]
                        doc_k_len = mDocKLen[tok64]
                else:
                    if has_varlen != Int32(0):
                        doc_k_start = mDocKStart[tok64]
                        doc_k_len = mDocKLen[tok64]

            # 512 threads load Q into sK_nope[0]/sK_rope while W17 concurrently scans region r_start.
            if tidx < Int32(512):
                qh = tidx >> Int32(3)
                qv8 = tidx & Int32(7)
                qsw128_b = (qv8 ^ (qh & Int32(7))) * Int32(16)
                qs_row_off = Uint32(qh * Int32(128) + qsw128_b)
                qslab_r = qv8 >> Int32(2)
                qv4 = qv8 & Int32(3)
                qsw64_b = (qv4 ^ ((qh >> Int32(1)) & Int32(3))) * Int32(16)
                qsr_off = Uint32(qslab_r * Int32(4096) + qh * Int32(64) + qsw64_b)
                z0 = Float32(0.0)
                if qh < num_heads:
                    g_qn = (
                        Int64(mQn.iterator.toint())
                        + (tok64 * qn_stride_t + Int64(qh) * qn_stride_h) * Int64(2)
                        + Int64(qv8 * Int32(16))
                    )
                    for blk in cutlass.range_constexpr(8):
                        v0, v1, v2, v3 = ld_global_v4_f32(g_qn + Int64(blk * 128))
                        st_shared_v4_f32(sK_nope_u32 + qs_row_off + Uint32(blk * 8192), v0, v1, v2, v3)
                    g_qp = (
                        Int64(mQp.iterator.toint())
                        + (tok64 * qp_stride_t + Int64(qh) * qp_stride_h) * Int64(2)
                        + Int64(qslab_r * Int32(64) + qv4 * Int32(16))
                    )
                    r0, r1, r2, r3 = ld_global_v4_f32(g_qp)
                    st_shared_v4_f32(sK_rope_u32 + qsr_off, r0, r1, r2, r3)
                else:
                    for blk in cutlass.range_constexpr(8):
                        st_shared_v4_f32(sK_nope_u32 + qs_row_off + Uint32(blk * 8192), z0, z0, z0, z0)
                    st_shared_v4_f32(sK_rope_u32 + qsr_off, z0, z0, z0, z0)
            elif warp_idx == Int32(17):
                if r_start < r_end:
                    r0_base = r_start * Int32(512)
                    n_act0 = Int32(0)
                    for sub in cutlass.range_constexpr(8):
                        s_b = r0_base + Int32(sub * 64)
                        klo = self._resolve_slot_kv_row(
                            tok64,
                            s_b + lane_idx,
                            k_top,
                            t_kv,
                            doc_k_start,
                            doc_k_len,
                            req_id,
                            block_size,
                            block_shift,
                            block_stride_tokens,
                            max_blocks,
                            mTopK,
                            mBlockTable,
                        )
                        khi = self._resolve_slot_kv_row(
                            tok64,
                            s_b + Int32(32) + lane_idx,
                            k_top,
                            t_kv,
                            doc_k_start,
                            doc_k_len,
                            req_id,
                            block_size,
                            block_shift,
                            block_stride_tokens,
                            max_blocks,
                            mTopK,
                            mBlockTable,
                        )
                        vl = Uint32(cute.arch.vote_ballot_sync(klo >= Int32(0)))
                        vh = Uint32(cute.arch.vote_ballot_sync(khi >= Int32(0)))
                        if (vl | vh) != Uint32(0):
                            if lane_idx == Int32(0):
                                sRegSubs[0, n_act0] = cutlass.Int16(sub)
                                sRegVLo[0, n_act0] = vl
                                sRegVHi[0, n_act0] = vh
                            n_act0 = n_act0 + Int32(1)
                    if lane_idx == Int32(0):
                        sRegNAct[0] = n_act0

            cute.arch.fence_proxy("async.shared", space="cta")
            cute.arch.mbarrier_init_fence()
            cute.arch.barrier()
            if warp_idx == Int32(17) and lane_idx == Int32(0) and r_start < r_end:
                cute.arch.mbarrier_arrive(mb_rm_full + Int32(0))
            tmem.allocate(self.num_tmem_cols)

            # ================================================================
            # WG0 (warps 0..3): Packed FADD2/FFMA2 Softmax
            # ================================================================
            if warp_idx < Int32(4):
                if cutlass.const_expr(not self.split_kv):
                    cute.arch.setmaxregister_decrease(self.regs_wg0)
                head_half = warp_idx & Int32(1)
                if (not cutlass.const_expr(self.half_heads)) or head_half == Int32(0):
                    tmem.wait_for_alloc()
                    tmem_base = tmem.retrieve_ptr(self.acc_dtype)
                    tS32_fake = mma_o32.make_fragment_C(mma_o32.partition_shape_C((128, 32)))
                    tS8_fake = mma_o8.make_fragment_C(mma_o8.partition_shape_C((128, 8)))
                    tS_lo32 = cute.make_tensor(tmem_base + 400, tS32_fake.layout)[((None, None), 0, 0)]
                    tS_hi32 = cute.make_tensor(tmem_base + 432, tS32_fake.layout)[((None, None), 0, 0)]
                    tS_lo8_ref = cute.make_tensor(tmem_base + 400, tS8_fake.layout)[((None, None), 0, 0)]

                    copy_s32 = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x32), Float32)
                    copy_s8 = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x8), Float32)
                    tiled_s32 = tcgen05.make_tmem_copy(copy_s32, tS_lo32)
                    tiled_s8 = tcgen05.make_tmem_copy(copy_s8, tS_lo8_ref)
                    thr_s32 = tiled_s32.get_slice(tidx)
                    thr_s8 = tiled_s8.get_slice(tidx)

                    rS = cute.make_rmem_tensor(thr_s32.partition_D(cute.make_identity_tensor((128, 32))).shape, Float32)
                    rTmp = cute.make_rmem_tensor(thr_s8.partition_D(cute.make_identity_tensor((128, 8))).shape, Float32)
                    pk = cute.make_rmem_tensor((16,), Uint32)

                    is_hi_half = (warp_idx >> Int32(1)) & Int32(1)
                    h = head_half * Int32(32) + lane_idx
                    wr_slot_off = Uint32((head_half * Int32(2) + is_hi_half) * Int32(4096) + lane_idx * Int32(128))
                    rd_slot_off = Uint32(
                        (head_half * Int32(2) + (Int32(1) - is_hi_half)) * Int32(4096) + lane_idx * Int32(128)
                    )
                    sw_xor = lane_idx & Int32(7)
                    h_row_b = h * Int32(128)
                    h_sw = h & Int32(7)

                    neg_inf = Float32(-float("inf"))
                    zero_f = Float32(0.0)
                    one_f = Float32(1.0)
                    lazy_thresh = Float32(_LAZY_RESCALE_LOG2)
                    rm_seq = Int32(0)
                    s_seq = Int32(0)
                    p_seq = Int32(0)
                    alpha_seq = Int32(0)
                    lse_seq = Int32(0)

                    for r in cutlass.range(r_start, r_end, unroll=1):
                        rm_st = rm_seq & Int32(1)
                        rm_ph = (rm_seq >> Int32(1)) & Int32(1)
                        cute.arch.mbarrier_wait(mb_rm_full + rm_st, rm_ph)
                        n_act = sRegNAct[rm_st]
                        if n_act > Int32(0):
                            m_cur = neg_inf
                            l_half = zero_f
                            for step in cutlass.range(n_act, unroll=1):
                                v_mask = sRegVLo[rm_st, step] if is_hi_half == Int32(0) else sRegVHi[rm_st, step]
                                cute.arch.mbarrier_wait(mb_s_full, s_seq & Int32(1))
                                if is_hi_half == Int32(0):
                                    cute.copy(tiled_s32, thr_s32.partition_S(tS_lo32), rS)
                                    for c8 in cutlass.range_constexpr(4):
                                        tSh = cute.make_tensor(tmem_base + 432 + c8 * 8, tS8_fake.layout)[
                                            ((None, None), 0, 0)
                                        ]
                                        cute.copy(tiled_s8, thr_s8.partition_S(tSh), rTmp)
                                        for v in cutlass.range_constexpr(2):
                                            sw_b = Uint32((Int32(c8 * 2 + v) ^ sw_xor) * Int32(16))
                                            st_shared_v4_f32(
                                                sS_exch_u32 + wr_slot_off + sw_b,
                                                rTmp[v * 4 + 0],
                                                rTmp[v * 4 + 1],
                                                rTmp[v * 4 + 2],
                                                rTmp[v * 4 + 3],
                                            )
                                else:
                                    for c8 in cutlass.range_constexpr(4):
                                        tSl = cute.make_tensor(tmem_base + 400 + c8 * 8, tS8_fake.layout)[
                                            ((None, None), 0, 0)
                                        ]
                                        cute.copy(tiled_s8, thr_s8.partition_S(tSl), rTmp)
                                        for v in cutlass.range_constexpr(2):
                                            sw_b = Uint32((Int32(c8 * 2 + v) ^ sw_xor) * Int32(16))
                                            st_shared_v4_f32(
                                                sS_exch_u32 + wr_slot_off + sw_b,
                                                rTmp[v * 4 + 0],
                                                rTmp[v * 4 + 1],
                                                rTmp[v * 4 + 2],
                                                rTmp[v * 4 + 3],
                                            )
                                    cute.copy(tiled_s32, thr_s32.partition_S(tS_hi32), rS)
                                cute.arch.fence_view_async_tmem_load()
                                cute.arch.mbarrier_arrive(mb_s_empty)
                                s_seq = s_seq + Int32(1)
                                wg0_bar.arrive_and_wait()

                                lmax_unscaled = neg_inf
                                if v_mask == Uint32(0xFFFFFFFF):
                                    for v in cutlass.range_constexpr(8):
                                        sw_b = Uint32((Int32(v) ^ sw_xor) * Int32(16))
                                        p0, p1, p2, p3 = ld_shared_v4_f32(sS_exch_u32 + rd_slot_off + sw_b)
                                        b = v * 4
                                        s0, s1 = cute.arch.add_packed_f32x2((rS[b + 0], rS[b + 1]), (p0, p1))
                                        s2, s3 = cute.arch.add_packed_f32x2((rS[b + 2], rS[b + 3]), (p2, p3))
                                        rS[b + 0] = s0
                                        rS[b + 1] = s1
                                        rS[b + 2] = s2
                                        rS[b + 3] = s3
                                        lmax_unscaled = _max_f32(
                                            lmax_unscaled, _max_f32(_max_f32(s0, s1), _max_f32(s2, s3))
                                        )
                                else:
                                    for v in cutlass.range_constexpr(8):
                                        sw_b = Uint32((Int32(v) ^ sw_xor) * Int32(16))
                                        p0, p1, p2, p3 = ld_shared_v4_f32(sS_exch_u32 + rd_slot_off + sw_b)
                                        b = v * 4
                                        s0, s1 = cute.arch.add_packed_f32x2((rS[b + 0], rS[b + 1]), (p0, p1))
                                        s2, s3 = cute.arch.add_packed_f32x2((rS[b + 2], rS[b + 3]), (p2, p3))
                                        s0 = s0 if ((v_mask >> Uint32(b + 0)) & Uint32(1)) != Uint32(0) else neg_inf
                                        s1 = s1 if ((v_mask >> Uint32(b + 1)) & Uint32(1)) != Uint32(0) else neg_inf
                                        s2 = s2 if ((v_mask >> Uint32(b + 2)) & Uint32(1)) != Uint32(0) else neg_inf
                                        s3 = s3 if ((v_mask >> Uint32(b + 3)) & Uint32(1)) != Uint32(0) else neg_inf
                                        rS[b + 0] = s0
                                        rS[b + 1] = s1
                                        rS[b + 2] = s2
                                        rS[b + 3] = s3
                                        lmax_unscaled = _max_f32(
                                            lmax_unscaled, _max_f32(_max_f32(s0, s1), _max_f32(s2, s3))
                                        )

                                lmax = _mul_rn(lmax_unscaled, scale_log2) if lmax_unscaled > neg_inf else neg_inf
                                sMaxExch[is_hi_half, h] = lmax
                                wg0_bar.arrive_and_wait()
                                tmax = _max_f32(sMaxExch[0, h], sMaxExch[1, h])

                                m_new = m_cur
                                a_val = one_f
                                if step == Int32(0):
                                    m_new = tmax
                                    a_val = zero_f
                                else:
                                    do_rescale = (m_cur == neg_inf) or (_sub_rn(tmax, m_cur) > lazy_thresh)
                                    if do_rescale and tmax > m_cur:
                                        m_new = tmax
                                        a_val = _ex2_ftz(_sub_rn(m_cur, m_new))

                                if step > Int32(0):
                                    if alpha_seq > Int32(0):
                                        cute.arch.mbarrier_wait(mb_alpha_empty, (alpha_seq - Int32(1)) & Int32(1))
                                    if is_hi_half == Int32(0):
                                        sAlpha[h] = a_val
                                        any_r = cute.arch.vote_any_sync(a_val != one_f)
                                        if lane_idx == Int32(0):
                                            sNeedRescale[head_half] = Int32(1) if any_r else Int32(0)
                                    cute.arch.mbarrier_arrive(mb_alpha_full)
                                    alpha_seq = alpha_seq + Int32(1)

                                neg_m = -m_new
                                sum_pair = (zero_f, zero_f)
                                if v_mask == Uint32(0xFFFFFFFF):
                                    for i in cutlass.range_constexpr(16):
                                        e0, e1 = cute.arch.fma_packed_f32x2(
                                            (rS[i * 2 + 0], rS[i * 2 + 1]),
                                            (scale_log2, scale_log2),
                                            (neg_m, neg_m),
                                        )
                                        p0 = _ex2_ftz(e0)
                                        p1 = _ex2_ftz(e1)
                                        pk[i] = _pack_bf16x2(p0, p1)
                                        sum_pair = cute.arch.add_packed_f32x2(sum_pair, (p0, p1))
                                else:
                                    for i in cutlass.range_constexpr(16):
                                        e0, e1 = cute.arch.fma_packed_f32x2(
                                            (rS[i * 2 + 0], rS[i * 2 + 1]),
                                            (scale_log2, scale_log2),
                                            (neg_m, neg_m),
                                        )
                                        p0 = (
                                            _ex2_ftz(e0)
                                            if ((v_mask >> Uint32(i * 2 + 0)) & Uint32(1)) != Uint32(0)
                                            else zero_f
                                        )
                                        p1 = (
                                            _ex2_ftz(e1)
                                            if ((v_mask >> Uint32(i * 2 + 1)) & Uint32(1)) != Uint32(0)
                                            else zero_f
                                        )
                                        pk[i] = _pack_bf16x2(p0, p1)
                                        sum_pair = cute.arch.add_packed_f32x2(sum_pair, (p0, p1))

                                lsum = _add_rn(sum_pair[0], sum_pair[1])
                                l_half = lsum if step == Int32(0) else _add_rn(_mul_rn(l_half, a_val), lsum)
                                m_cur = m_new

                                if p_seq > Int32(0):
                                    cute.arch.mbarrier_wait(mb_p_empty, (p_seq - Int32(1)) & Int32(1))
                                for v in cutlass.range_constexpr(4):
                                    vec_col = is_hi_half * Int32(4) + Int32(v)
                                    sw_b = (vec_col ^ h_sw) * Int32(16)
                                    _st_shared_v4_u32(
                                        sP_u32 + Uint32(h_row_b + sw_b),
                                        pk[v * 4 + 0],
                                        pk[v * 4 + 1],
                                        pk[v * 4 + 2],
                                        pk[v * 4 + 3],
                                    )
                                cute.arch.fence_proxy("async.shared", space="cta")
                                cute.arch.mbarrier_arrive(mb_p_full)
                                p_seq = p_seq + Int32(1)

                            if is_hi_half != Int32(0):
                                sSumExch[h] = l_half
                            wg0_bar.arrive_and_wait()
                            if lse_seq > Int32(0):
                                cute.arch.mbarrier_wait(mb_lse_empty, (lse_seq - Int32(1)) & Int32(1))
                            if is_hi_half == Int32(0):
                                l_tot_r = _add_rn(l_half, sSumExch[h])
                                sInvL[h] = _rcp_rn(l_tot_r) if l_tot_r > zero_f else zero_f
                                sLseR[h] = _add_rn(m_cur, _nv_log2f(l_tot_r)) if l_tot_r > zero_f else neg_inf
                            cute.arch.mbarrier_arrive(mb_lse_full)
                            lse_seq = lse_seq + Int32(1)

                        cute.arch.mbarrier_arrive(mb_rm_empty + rm_st)
                        rm_seq = rm_seq + Int32(1)

                    tmem.relinquish_alloc_permit()
                tmem_free_bar.arrive_and_wait()
                if (not cutlass.const_expr(self.half_heads)) or head_half == Int32(0):
                    tmem.free(tmem.retrieve_ptr(self.acc_dtype))

            # ================================================================
            # WG1 (warps 4..7): Correction-Lo (D[0..255])
            # ================================================================
            elif warp_idx < Int32(8):
                if cutlass.const_expr(not self.split_kv):
                    cute.arch.setmaxregister_increase(self.regs_wg1)
                if (not cutlass.const_expr(self.half_heads)) or ((warp_idx & Int32(1)) == Int32(0)):
                    self._run_correction_wg(
                        tmem,
                        mma_o8,
                        mOut,
                        mLse,
                        mPartO,
                        mPartLse,
                        sK_nope_u32,
                        sRegNAct,
                        sAlpha,
                        sNeedRescale,
                        sInvL,
                        sLseR,
                        mb_rm_full,
                        mb_rm_empty,
                        mb_alpha_full,
                        mb_alpha_empty,
                        mb_o_pv_lo_full,
                        mb_o_lo_ready,
                        mb_lse_full,
                        mb_lse_empty,
                        tok,
                        t_q,
                        num_heads,
                        r_start,
                        r_end,
                        return_lse,
                        out_stride_t,
                        out_stride_h,
                        lse_stride_t,
                        lse_stride_h,
                        tidx - Int32(128),
                        warp_idx - Int32(4),
                        lane_idx,
                        False,
                    )
                tmem_free_bar.arrive_and_wait()

            # ================================================================
            # WG2 (warps 8..11): Correction-Hi (D[256..511])
            # ================================================================
            elif warp_idx < Int32(12):
                if cutlass.const_expr(not self.split_kv):
                    cute.arch.setmaxregister_increase(self.regs_wg2)
                if (not cutlass.const_expr(self.half_heads)) or ((warp_idx & Int32(1)) == Int32(0)):
                    self._run_correction_wg(
                        tmem,
                        mma_o8,
                        mOut,
                        mLse,
                        mPartO,
                        mPartLse,
                        sK_nope_u32,
                        sRegNAct,
                        sAlpha,
                        sNeedRescale,
                        sInvL,
                        sLseR,
                        mb_rm_full,
                        mb_rm_empty,
                        mb_alpha_full,
                        mb_alpha_empty,
                        mb_o_pv_hi_full,
                        mb_o_hi_ready,
                        mb_lse_full,
                        mb_lse_empty,
                        tok,
                        t_q,
                        num_heads,
                        r_start,
                        r_end,
                        return_lse,
                        out_stride_t,
                        out_stride_h,
                        lse_stride_t,
                        lse_stride_h,
                        tidx - Int32(256),
                        warp_idx - Int32(8),
                        lane_idx,
                        True,
                    )
                tmem_free_bar.arrive_and_wait()

            # ================================================================
            # WG3 (warps 12..15): 4 Dedicated K_nope TMA gather4 Warps
            # ================================================================
            elif warp_idx < Int32(16):
                if cutlass.const_expr(not self.split_kv):
                    cute.arch.setmaxregister_decrease(self.regs_wg3)
                desc128 = copy_utils.get_tma_desc_addr(tma_kv128)
                lw = warp_idx - Int32(12)
                g_start = lw * Int32(4)
                row_off = lw * Int32(16)

                rm_seq = Int32(0)
                kv_seq = Int32(0)
                kv_st = Int32(1)
                kv_ph = Int32(0)

                for r in cutlass.range(r_start, r_end, unroll=1):
                    r_base = r * Int32(512)
                    rm_st = rm_seq & Int32(1)
                    rm_ph = (rm_seq >> Int32(1)) & Int32(1)
                    cute.arch.mbarrier_wait(mb_rm_full + rm_st, rm_ph)
                    n_act = sRegNAct[rm_st]

                    for step in cutlass.range(n_act, unroll=1):
                        sub = Int32(sRegSubs[rm_st, step])
                        slot_b = r_base + sub * Int32(64) + row_off
                        my_row = Int32(-1)
                        if lane_idx < Int32(16):
                            my_row = self._resolve_slot_kv_row(
                                tok64,
                                slot_b + lane_idx,
                                k_top,
                                t_kv,
                                doc_k_start,
                                doc_k_len,
                                req_id,
                                block_size,
                                block_shift,
                                block_stride_tokens,
                                max_blocks,
                                mTopK,
                                mBlockTable,
                            )
                        if kv_seq == Int32(2):
                            cute.arch.mbarrier_wait(mb_q_s2t_done, Int32(0))
                        elif kv_seq >= Int32(3):
                            cute.arch.mbarrier_wait(mb_kv_lo_empty + kv_st, kv_ph ^ Int32(1))
                        mb_lo = mb_kv_lo_full + kv_st
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive_and_expect_tx(mb_lo, (64 * 256 * 2) // 4)
                        for gl in cutlass.range_constexpr(4):
                            r0 = cute.arch.shuffle_sync(my_row, gl * 4 + 0)
                            r1 = cute.arch.shuffle_sync(my_row, gl * 4 + 1)
                            r2 = cute.arch.shuffle_sync(my_row, gl * 4 + 2)
                            r3 = cute.arch.shuffle_sync(my_row, gl * 4 + 3)
                            g4 = g_start + Int32(gl)
                            with cute.arch.elect_one():
                                rows4 = [r0, r1, r2, r3]
                                for k_sub in cutlass.range_constexpr(4):
                                    copy_utils.tma_gather4_load(
                                        desc128,
                                        sK_nope_flat[g4, k_sub, None, kv_st].iterator,
                                        mb_lo,
                                        Int32(k_sub * 64),
                                        rows4,
                                    )

                        if kv_seq >= Int32(3):
                            cute.arch.mbarrier_wait(mb_kv_hi_empty + kv_st, kv_ph ^ Int32(1))
                        mb_hi = mb_kv_hi_full + kv_st
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive_and_expect_tx(mb_hi, (64 * 256 * 2) // 4)
                        for gl in cutlass.range_constexpr(4):
                            r0 = cute.arch.shuffle_sync(my_row, gl * 4 + 0)
                            r1 = cute.arch.shuffle_sync(my_row, gl * 4 + 1)
                            r2 = cute.arch.shuffle_sync(my_row, gl * 4 + 2)
                            r3 = cute.arch.shuffle_sync(my_row, gl * 4 + 3)
                            g4 = g_start + Int32(gl)
                            with cute.arch.elect_one():
                                rows4 = [r0, r1, r2, r3]
                                for k_sub in cutlass.range_constexpr(4, 8):
                                    copy_utils.tma_gather4_load(
                                        desc128,
                                        sK_nope_flat[g4, k_sub, None, kv_st].iterator,
                                        mb_hi,
                                        Int32(k_sub * 64),
                                        rows4,
                                    )

                        kv_seq = kv_seq + Int32(1)
                        if kv_st == Int32(0):
                            kv_st = Int32(1)
                            kv_ph = kv_ph ^ Int32(1)
                        elif kv_st == Int32(1):
                            kv_st = Int32(2)
                        else:
                            kv_st = Int32(0)

                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive(mb_rm_empty + rm_st)
                    rm_seq = rm_seq + Int32(1)

                tmem_free_bar.arrive_and_wait()

            # ================================================================
            # WG4 (warps 16..19): W16 MMA, W17 Scanner, W18..19 2-Warp RoPE TMA
            # ================================================================
            else:
                if cutlass.const_expr(not self.split_kv):
                    cute.arch.setmaxregister_decrease(self.regs_wg4)

                if warp_idx == Int32(16):
                    tmem.wait_for_alloc()
                    tmem_base = tmem.retrieve_ptr(self.acc_dtype)
                    sQr_t = st.sK_rope.get_tensor(q_rope_s2t_layout.outer, swizzle=q_rope_s2t_layout.inner)
                    tQr = cute.make_tensor(
                        cute.recast_ptr(tmem_base + 384, dtype=self.dtype),
                        cute.make_layout((128, 32), stride=(131072, 1)),
                    )
                    cp_atom = cute.make_copy_atom(tcgen05.Cp128x256bOp(tcgen05.CtaGroup.ONE), self.dtype)
                    for k16 in cutlass.range_constexpr(2):
                        s_tile = cute.filter_zeros(cute.local_tile(sQr_t, (128, 16), (0, k16)))
                        t_tile = cute.filter_zeros(cute.local_tile(tQr, (128, 16), (0, k16)))
                        s2t = tcgen05.make_s2t_copy(cp_atom, t_tile)
                        sl = s2t.get_slice(0)
                        cute.copy(
                            s2t,
                            tcgen05.get_s2t_smem_desc_tensor(s2t, sl.partition_S(s_tile)),
                            sl.partition_D(t_tile),
                        )
                    with cute.arch.elect_one():
                        if cutlass.const_expr(self.kr_stages == 2):
                            tcgen05.commit(mb_qr_s2t_done)
                        else:
                            tcgen05.commit(mb_kr_empty)

                    sQn_t = st.sK_nope.get_tensor(q_nope_s2t_layout.outer, swizzle=q_nope_s2t_layout.inner)
                    tQn = cute.make_tensor(
                        cute.recast_ptr(tmem_base + 256, dtype=self.dtype),
                        cute.make_layout((128, 256), stride=(131072, 1)),
                    )
                    for k16 in cutlass.range_constexpr(16):
                        s_tile = cute.filter_zeros(cute.local_tile(sQn_t, (128, 16), (0, k16)))
                        t_tile = cute.filter_zeros(cute.local_tile(tQn, (128, 16), (0, k16)))
                        s2t = tcgen05.make_s2t_copy(cp_atom, t_tile)
                        sl = s2t.get_slice(0)
                        cute.copy(
                            s2t,
                            tcgen05.get_s2t_smem_desc_tensor(s2t, sl.partition_S(s_tile)),
                            sl.partition_D(t_tile),
                        )
                    with cute.arch.elect_one():
                        tcgen05.commit(mb_q_s2t_done)

                    tS_addr = Int32((tmem_base + 400).toint())
                    tQ_addr = Int32((tmem_base + 256).toint())
                    tO_lo_addr = Int32((tmem_base + 0).toint())
                    tO_hi_addr = Int32((tmem_base + 128).toint())
                    idesc_qk = Int32(_pack_idesc_bf16(64, 128, a_major_mn=False, b_major_mn=False))
                    idesc_pv = Int32(_pack_idesc_bf16(64, 256, a_major_mn=False, b_major_mn=True))

                    rm_seq = Int32(0)
                    kr_seq = Int32(0)
                    kv_st = Int32(1)
                    kv_ph = Int32(0)
                    pv_st = Int32(1)
                    s_seq = Int32(0)
                    p_seq = Int32(0)
                    o_ready_seq = Int32(0)
                    has_pending_pv = Int32(0)
                    pending_is_first = Int32(0)

                    for r in cutlass.range(r_start, r_end, unroll=1):
                        rm_st = rm_seq & Int32(1)
                        rm_ph = (rm_seq >> Int32(1)) & Int32(1)
                        cute.arch.mbarrier_wait(mb_rm_full + rm_st, rm_ph)
                        n_act = sRegNAct[rm_st]

                        for step in cutlass.range(n_act, unroll=1):
                            if s_seq > Int32(0):
                                cute.arch.mbarrier_wait(mb_s_empty, (s_seq - Int32(1)) & Int32(1))
                            self._issue_qk_ws(
                                tS_addr,
                                tQ_addr,
                                sK_nope_u32,
                                sK_rope_u32,
                                idesc_qk,
                                mb_kr_full,
                                mb_kr_empty,
                                mb_kv_lo_full,
                                mb_kv_hi_full,
                                kr_seq,
                                kv_st,
                                kv_ph,
                            )
                            with cute.arch.elect_one():
                                tcgen05.commit(mb_s_full)
                            s_seq = s_seq + Int32(1)
                            kr_seq = kr_seq + Int32(1)
                            if kv_st == Int32(0):
                                kv_st = Int32(1)
                                kv_ph = kv_ph ^ Int32(1)
                            elif kv_st == Int32(1):
                                kv_st = Int32(2)
                            else:
                                kv_st = Int32(0)

                            if has_pending_pv != Int32(0):
                                self._issue_pv_ws(
                                    tO_lo_addr,
                                    tO_hi_addr,
                                    sP_u32,
                                    sK_nope_u32,
                                    idesc_pv,
                                    mb_p_full,
                                    mb_p_empty,
                                    mb_o_lo_ready,
                                    mb_o_hi_ready,
                                    mb_o_pv_lo_full,
                                    mb_o_pv_hi_full,
                                    mb_kv_lo_empty,
                                    mb_kv_hi_empty,
                                    p_seq,
                                    o_ready_seq,
                                    pv_st,
                                    pending_is_first,
                                )
                                o_ready_seq = o_ready_seq + Int32(1)
                                p_seq = p_seq + Int32(1)
                                if pv_st == Int32(0):
                                    pv_st = Int32(1)
                                elif pv_st == Int32(1):
                                    pv_st = Int32(2)
                                else:
                                    pv_st = Int32(0)

                            has_pending_pv = Int32(1)
                            pending_is_first = Int32(1) if step == Int32(0) else Int32(0)

                        if n_act == Int32(0) and has_pending_pv != Int32(0):
                            self._issue_pv_ws(
                                tO_lo_addr,
                                tO_hi_addr,
                                sP_u32,
                                sK_nope_u32,
                                idesc_pv,
                                mb_p_full,
                                mb_p_empty,
                                mb_o_lo_ready,
                                mb_o_hi_ready,
                                mb_o_pv_lo_full,
                                mb_o_pv_hi_full,
                                mb_kv_lo_empty,
                                mb_kv_hi_empty,
                                p_seq,
                                o_ready_seq,
                                pv_st,
                                pending_is_first,
                            )
                            o_ready_seq = o_ready_seq + Int32(1)
                            p_seq = p_seq + Int32(1)
                            if pv_st == Int32(0):
                                pv_st = Int32(1)
                            elif pv_st == Int32(1):
                                pv_st = Int32(2)
                            else:
                                pv_st = Int32(0)
                            has_pending_pv = Int32(0)

                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive(mb_rm_empty + rm_st)
                        rm_seq = rm_seq + Int32(1)

                    if has_pending_pv != Int32(0):
                        self._issue_pv_ws(
                            tO_lo_addr,
                            tO_hi_addr,
                            sP_u32,
                            sK_nope_u32,
                            idesc_pv,
                            mb_p_full,
                            mb_p_empty,
                            mb_o_lo_ready,
                            mb_o_hi_ready,
                            mb_o_pv_lo_full,
                            mb_o_pv_hi_full,
                            mb_kv_lo_empty,
                            mb_kv_hi_empty,
                            p_seq,
                            o_ready_seq,
                            pv_st,
                            pending_is_first,
                        )

                elif warp_idx == Int32(17):
                    rm_seq = Int32(1)
                    for r in cutlass.range(r_start + Int32(1), r_end, unroll=1):
                        r_base = r * Int32(512)
                        rm_st = rm_seq & Int32(1)
                        if rm_seq >= Int32(2):
                            cute.arch.mbarrier_wait(
                                mb_rm_empty + rm_st,
                                ((rm_seq >> Int32(1)) ^ Int32(1)) & Int32(1),
                            )
                        n_act = Int32(0)
                        for sub in cutlass.range_constexpr(8):
                            s_b = r_base + Int32(sub * 64)
                            klo = self._resolve_slot_kv_row(
                                tok64,
                                s_b + lane_idx,
                                k_top,
                                t_kv,
                                doc_k_start,
                                doc_k_len,
                                req_id,
                                block_size,
                                block_shift,
                                block_stride_tokens,
                                max_blocks,
                                mTopK,
                                mBlockTable,
                            )
                            khi = self._resolve_slot_kv_row(
                                tok64,
                                s_b + Int32(32) + lane_idx,
                                k_top,
                                t_kv,
                                doc_k_start,
                                doc_k_len,
                                req_id,
                                block_size,
                                block_shift,
                                block_stride_tokens,
                                max_blocks,
                                mTopK,
                                mBlockTable,
                            )
                            vl = Uint32(cute.arch.vote_ballot_sync(klo >= Int32(0)))
                            vh = Uint32(cute.arch.vote_ballot_sync(khi >= Int32(0)))
                            if (vl | vh) != Uint32(0):
                                if lane_idx == Int32(0):
                                    sRegSubs[rm_st, n_act] = cutlass.Int16(sub)
                                    sRegVLo[rm_st, n_act] = vl
                                    sRegVHi[rm_st, n_act] = vh
                                n_act = n_act + Int32(1)
                        if lane_idx == Int32(0):
                            sRegNAct[rm_st] = n_act
                            cute.arch.mbarrier_arrive(mb_rm_full + rm_st)
                        rm_seq = rm_seq + Int32(1)

                else:
                    is_w19 = warp_idx == Int32(19)
                    desc64 = copy_utils.get_tma_desc_addr(tma_kv64)
                    half_r = Int32(32) if is_w19 else Int32(0)
                    g_off = Int32(8) if is_w19 else Int32(0)
                    rm_seq = Int32(0)
                    kr_seq = Int32(0)

                    for r in cutlass.range(r_start, r_end, unroll=1):
                        r_base = r * Int32(512)
                        rm_st = rm_seq & Int32(1)
                        rm_ph = (rm_seq >> Int32(1)) & Int32(1)
                        cute.arch.mbarrier_wait(mb_rm_full + rm_st, rm_ph)
                        n_act = sRegNAct[rm_st]
                        for step in cutlass.range(n_act, unroll=1):
                            sub = Int32(sRegSubs[rm_st, step])
                            kr_my = self._resolve_slot_kv_row(
                                tok64,
                                r_base + sub * Int32(64) + half_r + lane_idx,
                                k_top,
                                t_kv,
                                doc_k_start,
                                doc_k_len,
                                req_id,
                                block_size,
                                block_shift,
                                block_stride_tokens,
                                max_blocks,
                                mTopK,
                                mBlockTable,
                            )
                            if cutlass.const_expr(self.kr_stages == 2):
                                kr_st = (kr_seq + Int32(1)) & Int32(1)
                                if kr_seq == Int32(1):
                                    cute.arch.mbarrier_wait(mb_qr_s2t_done, Int32(0))
                                elif kr_seq >= Int32(2):
                                    cute.arch.mbarrier_wait(
                                        mb_kr_empty + kr_st,
                                        ((kr_seq >> Int32(1)) ^ Int32(1)) & Int32(1),
                                    )
                                mb_kr_f = mb_kr_full + kr_st
                            else:
                                kr_st = Int32(0)
                                cute.arch.mbarrier_wait(mb_kr_empty, kr_seq & Int32(1))
                                mb_kr_f = mb_kr_full
                            with cute.arch.elect_one():
                                cute.arch.mbarrier_arrive_and_expect_tx(mb_kr_f, (64 * 64 * 2) // 2)
                            for gl in cutlass.range_constexpr(8):
                                r0 = cute.arch.shuffle_sync(kr_my, gl * 4 + 0)
                                r1 = cute.arch.shuffle_sync(kr_my, gl * 4 + 1)
                                r2 = cute.arch.shuffle_sync(kr_my, gl * 4 + 2)
                                r3 = cute.arch.shuffle_sync(kr_my, gl * 4 + 3)
                                g4 = g_off + Int32(gl)
                                with cute.arch.elect_one():
                                    rows4 = [r0, r1, r2, r3]
                                    copy_utils.tma_gather4_load(
                                        desc64,
                                        sK_rope_flat[g4, 0, None, kr_st].iterator,
                                        mb_kr_f,
                                        Int32(512),
                                        rows4,
                                    )
                                    copy_utils.tma_gather4_load(
                                        desc64,
                                        sK_rope_flat[g4, 1, None, kr_st].iterator,
                                        mb_kr_f,
                                        Int32(544),
                                        rows4,
                                    )
                            kr_seq = kr_seq + Int32(1)
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive(mb_rm_empty + rm_st)
                        rm_seq = rm_seq + Int32(1)

                tmem_free_bar.arrive_and_wait()

    class _Glm5SparseMlaBwdSm100:
        """Native SM100 CuTe ``tcgen05`` FP8 E4M3 sparse MLA backward kernel (``1 <= H <= 64``).

        4 warpgroups (512 threads, 1 CTA/SM, <= 226 KiB SMEM, 512 TMEM cols) using
        FP8 E4M3 ``MmaF8F6F4Op`` (``UMMA_K = 32``) across all five backward MMAs:

        * 16-warp (512-thread, 4 heads/warp) parallel prologue quantizing ``Q_nope``,
          ``Q_pe``, and ``dO`` in-SMEM to E4M3 with per-head FP32 scales while fusing
          ``D = sum(O * dO)`` before warpgroup register reallocation ``(192, 112, 96)``.
        * WG0 (warps 0..3, 192 regs): fused ``S + dP`` TMEM read, softmax/``dS`` with
          all-valid bitmask fastpath, per-tile scalar ``s_dkv`` and lazy online ``tDQ``
          rescaling, E4M3 quantization of ``P``, ``dS_dk``, ``dS_dq``, and zero-spill
          ``dQ_nope`` / ``dQ_pe`` epilogue.
        * WG1 + WG2 (warps 4..11, 112 regs): pre-scaled ``mul_packed_f32x2`` +
          128-bit ``red.relaxed.gpu.global.add.v4.f32`` (``dKV0..3``) and 64-bit
          ``red.v2.f32`` (``dKV4``) into permuted FP32 accumulator (un-permuted and
          cast to BF16 by :func:`_convert_unpermute_dkv_kernel`).
        * WG3 (warp 12 = MMA, warps 14..15 = TMA ``gather4``, 96 regs): 2-tile
          lookahead ``S(t+1) + dP(t+1)`` with fused ``mb_sdp`` and ``mb_dkv014``
          barriers, hardware ``MN-MN`` ``dKV`` MMAs eliminating WG0 transpose, 64-bit
          ``Int64`` row addressing, and in-kernel varlen doc binary search.
        """

        def __init__(self) -> None:
            self.dtype = Float8E4M3FN
            self.acc_dtype = Float32
            self.threads_per_cta = 512
            self.regs_wg0 = 192
            self.regs_wg12 = 112
            self.regs_wg3 = 96

        @cute.jit
        def _gemm_2k_zero(self, mma_z, mma_a, thr, tAcc, sA, sB) -> None:
            tCrA = mma_a.make_fragment_A(thr.partition_A(sA))
            tCrB = mma_a.make_fragment_B(thr.partition_B(sB))
            cute.gemm(mma_z, tAcc, tCrA[None, None, 0], tCrB[None, None, 0], tAcc)
            cute.gemm(mma_a, tAcc, tCrA[None, None, 1], tCrB[None, None, 1], tAcc)

        @cute.jit
        def _gemm_2k_acc(self, mma_a, thr, tAcc, sA, sB) -> None:
            tCrA = mma_a.make_fragment_A(thr.partition_A(sA))
            tCrB = mma_a.make_fragment_B(thr.partition_B(sB))
            cute.gemm(mma_a, tAcc, tCrA[None, None, 0], tCrB[None, None, 0], tAcc)
            cute.gemm(mma_a, tAcc, tCrA[None, None, 1], tCrB[None, None, 1], tAcc)

        @cute.jit
        def _gemm_2k_cond(self, mma_z, mma_a, thr, tAcc, sA, sB, is_first: Boolean) -> None:
            tCrA = mma_a.make_fragment_A(thr.partition_A(sA))
            tCrB = mma_a.make_fragment_B(thr.partition_B(sB))
            if is_first:
                cute.gemm(mma_z, tAcc, tCrA[None, None, 0], tCrB[None, None, 0], tAcc)
            else:
                cute.gemm(mma_a, tAcc, tCrA[None, None, 0], tCrB[None, None, 0], tAcc)
            cute.gemm(mma_a, tAcc, tCrA[None, None, 1], tCrB[None, None, 1], tAcc)

        @cute.jit
        def _gemm_16k_zero(self, mma_z, mma_a, thr, tAcc, sA, sB) -> None:
            tCrA = mma_a.make_fragment_A(thr.partition_A(sA))
            tCrB = mma_a.make_fragment_B(thr.partition_B(sB))
            cute.gemm(mma_z, tAcc, tCrA[None, None, 0], tCrB[None, None, 0], tAcc)
            for kb in cutlass.range(1, 16, unroll=2):
                cute.gemm(mma_a, tAcc, tCrA[None, None, kb], tCrB[None, None, kb], tAcc)

        @cute.jit
        def _gemm_16k_acc(self, mma_a, thr, tAcc, sA, sB) -> None:
            tCrA = mma_a.make_fragment_A(thr.partition_A(sA))
            tCrB = mma_a.make_fragment_B(thr.partition_B(sB))
            for kb in cutlass.range(0, 16, unroll=2):
                cute.gemm(mma_a, tAcc, tCrA[None, None, kb], tCrB[None, None, kb], tAcc)

        @cute.jit
        def __call__(
            self,
            mQn: cute.Tensor,
            mQp: cute.Tensor,
            mKV8: cute.Tensor,
            mSk: cute.Tensor,
            mO: cute.Tensor,
            mdO: cute.Tensor,
            mLse: cute.Tensor,
            mTopK: cute.Tensor,
            mCuQ: cute.Tensor,
            mCuK: cute.Tensor,
            mdQn: cute.Tensor,
            mdQp: cute.Tensor,
            mDKVAcc: cute.Tensor,
            t_q: Int32,
            t_kv: Int32,
            num_heads: Int32,
            k_top: Int32,
            num_docs: Int32,
            has_varlen: Int32,
            grad_mask: Int32,
            sm_scale: Float32,
            scale_log2: Float32,
            qn_stride_t: Int64, qn_stride_h: Int64,
            qp_stride_t: Int64, qp_stride_h: Int64,
            o_stride_t: Int64, o_stride_h: Int64,
            do_stride_t: Int64, do_stride_h: Int64,
            lse_stride_t: Int64, lse_stride_h: Int64,
            topk_stride_t: Int64,
            dqn_stride_t: Int64, dqn_stride_h: Int64,
            dqp_stride_t: Int64, dqp_stride_h: Int64,
            stream: Any,
        ) -> None:
            tma_op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
            sw128 = tcgen05.make_smem_layout_atom(tcgen05.SmemLayoutAtomKind.K_SW128, self.dtype).inner
            sw64 = tcgen05.make_smem_layout_atom(tcgen05.SmemLayoutAtomKind.K_SW64, self.dtype).inner

            tma_kv128, _ = cpasync.make_tiled_tma_atom(
                tma_op, mKV8, cute.make_composed_layout(sw128, 0, cute.make_layout((1, 128), stride=(128, 1))), (1, 128)
            )
            tma_kv64, _ = cpasync.make_tiled_tma_atom(
                tma_op, mKV8, cute.make_composed_layout(sw64, 0, cute.make_layout((1, 64), stride=(64, 1))), (1, 64)
            )

            mma64_kk_z = sm100_utils.make_trivial_tiled_mma(
                self.dtype, self.dtype, OperandMajorMode.K, OperandMajorMode.K, self.acc_dtype, tcgen05.CtaGroup.ONE, (64, 64)
            )
            mma64_kk_a = sm100_utils.make_trivial_tiled_mma(
                self.dtype, self.dtype, OperandMajorMode.K, OperandMajorMode.K, self.acc_dtype, tcgen05.CtaGroup.ONE, (64, 64)
            )
            mma64_kk_z.set(tcgen05.Field.ACCUMULATE, False)
            mma64_kk_a.set(tcgen05.Field.ACCUMULATE, True)

            mma128_mk_z = sm100_utils.make_trivial_tiled_mma(
                self.dtype, self.dtype, OperandMajorMode.MN, OperandMajorMode.K, self.acc_dtype, tcgen05.CtaGroup.ONE, (128, 64)
            )
            mma128_mk_a = sm100_utils.make_trivial_tiled_mma(
                self.dtype, self.dtype, OperandMajorMode.MN, OperandMajorMode.K, self.acc_dtype, tcgen05.CtaGroup.ONE, (128, 64)
            )
            mma128_mk_z.set(tcgen05.Field.ACCUMULATE, False)
            mma128_mk_a.set(tcgen05.Field.ACCUMULATE, True)

            mma64_mk_z = sm100_utils.make_trivial_tiled_mma(
                self.dtype, self.dtype, OperandMajorMode.MN, OperandMajorMode.K, self.acc_dtype, tcgen05.CtaGroup.ONE, (64, 64)
            )
            mma64_mk_a = sm100_utils.make_trivial_tiled_mma(
                self.dtype, self.dtype, OperandMajorMode.MN, OperandMajorMode.K, self.acc_dtype, tcgen05.CtaGroup.ONE, (64, 64)
            )
            mma64_mk_z.set(tcgen05.Field.ACCUMULATE, False)
            mma64_mk_a.set(tcgen05.Field.ACCUMULATE, True)

            mma128_mm_z = sm100_utils.make_trivial_tiled_mma(
                self.dtype, self.dtype, OperandMajorMode.MN, OperandMajorMode.MN, self.acc_dtype, tcgen05.CtaGroup.ONE, (128, 64)
            )
            mma128_mm_a = sm100_utils.make_trivial_tiled_mma(
                self.dtype, self.dtype, OperandMajorMode.MN, OperandMajorMode.MN, self.acc_dtype, tcgen05.CtaGroup.ONE, (128, 64)
            )
            mma128_mm_z.set(tcgen05.Field.ACCUMULATE, False)
            mma128_mm_a.set(tcgen05.Field.ACCUMULATE, True)

            mma64_mm_z = sm100_utils.make_trivial_tiled_mma(
                self.dtype, self.dtype, OperandMajorMode.MN, OperandMajorMode.MN, self.acc_dtype, tcgen05.CtaGroup.ONE, (64, 64)
            )
            mma64_mm_a = sm100_utils.make_trivial_tiled_mma(
                self.dtype, self.dtype, OperandMajorMode.MN, OperandMajorMode.MN, self.acc_dtype, tcgen05.CtaGroup.ONE, (64, 64)
            )
            mma64_mm_z.set(tcgen05.Field.ACCUMULATE, False)
            mma64_mm_a.set(tcgen05.Field.ACCUMULATE, True)

            mma_ld16 = sm100_utils.make_trivial_tiled_mma(
                self.dtype, self.dtype, OperandMajorMode.MN, OperandMajorMode.K, self.acc_dtype, tcgen05.CtaGroup.ONE, (128, 16)
            )
            mma_ld8 = sm100_utils.make_trivial_tiled_mma(
                self.dtype, self.dtype, OperandMajorMode.MN, OperandMajorMode.K, self.acc_dtype, tcgen05.CtaGroup.ONE, (128, 8)
            )
            mma_ld64x8 = sm100_utils.make_trivial_tiled_mma(
                self.dtype, self.dtype, OperandMajorMode.MN, OperandMajorMode.K, self.acc_dtype, tcgen05.CtaGroup.ONE, (64, 8)
            )

            @cute.struct
            class SharedStorage:
                sQ_nope: cute.struct.Align[cute.struct.MemRange[self.dtype, 4 * 64 * 128], 1024]
                sQ_pe: cute.struct.Align[cute.struct.MemRange[self.dtype, 64 * 64], 1024]
                sdO: cute.struct.Align[cute.struct.MemRange[self.dtype, 4 * 64 * 128], 1024]
                sKV_nope: cute.struct.Align[cute.struct.MemRange[self.dtype, 3 * 4 * 64 * 128], 1024]
                sKV_pe: cute.struct.Align[cute.struct.MemRange[self.dtype, 3 * 64 * 64], 1024]
                sP: cute.struct.Align[cute.struct.MemRange[self.dtype, 2 * 64 * 64], 1024]
                sdS_dk: cute.struct.Align[cute.struct.MemRange[self.dtype, 2 * 64 * 64], 1024]
                sdS_dq: cute.struct.Align[cute.struct.MemRange[self.dtype, 2 * 64 * 64], 1024]
                mb_kv_full: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 3], 8]
                mb_kv_empty: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 3], 8]
                mb_topk_full: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 3], 8]
                mb_topk_empty: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 3], 8]
                mb_sdp_full: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 1], 8]
                mb_sdp_empty: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 1], 8]
                mb_p_ds_full: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 2], 8]
                mb_p_ds_empty: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 2], 8]
                mb_dkv014_full: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 1], 8]
                mb_dkv014_empty: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 1], 8]
                mb_dkv23_full: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 1], 8]
                mb_dkv23_empty: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 1], 8]
                mb_dq_step_done: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 1], 8]
                mb_dq_done: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 1], 8]
                sTopk: cute.struct.Align[cute.struct.MemRange[Int32, 3 * 64], 16]
                sKScale: cute.struct.Align[cute.struct.MemRange[Float32, 3 * 64], 16]
                sDkvScale: cute.struct.Align[cute.struct.MemRange[Float32, 2], 16]
                sWarpDkvMax: cute.struct.Align[cute.struct.MemRange[Float32, 4], 16]
                sValidMask: cute.struct.Align[cute.struct.MemRange[Uint32, 3 * 2], 16]
                sTileValid: cute.struct.Align[cute.struct.MemRange[Int32, 3], 4]
                sWarpAny: cute.struct.Align[cute.struct.MemRange[Int32, 2], 4]
                sDocMeta: cute.struct.Align[cute.struct.MemRange[Int32, 2], 4]
                sNegDeltaSm: cute.struct.Align[cute.struct.MemRange[Float32, 64], 16]
                sNegLseLog2: cute.struct.Align[cute.struct.MemRange[Float32, 64], 16]
                sQScale: cute.struct.Align[cute.struct.MemRange[Float32, 64], 16]
                sQScaleLog2: cute.struct.Align[cute.struct.MemRange[Float32, 64], 16]
                sDoScale: cute.struct.Align[cute.struct.MemRange[Float32, 64], 16]
                sDoScaleSm: cute.struct.Align[cute.struct.MemRange[Float32, 64], 16]
                sDqScale: cute.struct.Align[cute.struct.MemRange[Float32, 64], 16]
                sDqAlpha: cute.struct.Align[cute.struct.MemRange[Float32, 64], 16]
                sDqNeedRescale: cute.struct.Align[cute.struct.MemRange[Int32, 4], 4]
                tmem_holding_buf: cute.struct.Align[cute.struct.MemRange[Int32, 1], 4]

            assert SharedStorage.size_in_bytes() <= 226 * 1024, f"SMEM overflow: {SharedStorage.size_in_bytes()}"
            self.ss = SharedStorage

            self.kernel(
                mma64_kk_z, mma64_kk_a, mma128_mk_z, mma128_mk_a, mma64_mk_z, mma64_mk_a,
                mma128_mm_z, mma128_mm_a, mma64_mm_z, mma64_mm_a,
                mma_ld16, mma_ld8, mma_ld64x8,
                sw128, sw64, tma_kv128, tma_kv64,
                mQn, mQp, mKV8, mSk, mO, mdO, mLse, mTopK, mCuQ, mCuK, mdQn, mdQp, mDKVAcc,
                t_q, t_kv, num_heads, k_top, num_docs, has_varlen, grad_mask, sm_scale, scale_log2,
                qn_stride_t, qn_stride_h, qp_stride_t, qp_stride_h, o_stride_t, o_stride_h,
                do_stride_t, do_stride_h, lse_stride_t, lse_stride_h, topk_stride_t,
                dqn_stride_t, dqn_stride_h, dqp_stride_t, dqp_stride_h,
            ).launch(grid=(t_q, 1, 1), block=(self.threads_per_cta, 1, 1), stream=stream, min_blocks_per_mp=1)

        @cute.kernel
        def kernel(
            self,
            mma64_kk_z, mma64_kk_a, mma128_mk_z, mma128_mk_a, mma64_mk_z, mma64_mk_a,
            mma128_mm_z, mma128_mm_a, mma64_mm_z, mma64_mm_a,
            mma_ld16, mma_ld8, mma_ld64x8,
            sw128, sw64, tma_kv128, tma_kv64,
            mQn, mQp, mKV8, mSk, mO, mdO, mLse, mTopK, mCuQ, mCuK, mdQn, mdQp, mDKVAcc,
            t_q: Int32, t_kv: Int32, num_heads: Int32, k_top: Int32, num_docs: Int32,
            has_varlen: Int32, grad_mask: Int32, sm_scale: Float32, scale_log2: Float32,
            qn_stride_t: Int64, qn_stride_h: Int64, qp_stride_t: Int64, qp_stride_h: Int64,
            o_stride_t: Int64, o_stride_h: Int64, do_stride_t: Int64, do_stride_h: Int64,
            lse_stride_t: Int64, lse_stride_h: Int64, topk_stride_t: Int64,
            dqn_stride_t: Int64, dqn_stride_h: Int64, dqp_stride_t: Int64, dqp_stride_h: Int64,
        ) -> None:
            bidx, _, _ = cute.arch.block_idx()
            tidx, _, _ = cute.arch.thread_idx()
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            lane_idx = tidx & Int32(31)
            tok = bidx
            tok64 = Int64(tok)

            if warp_idx == Int32(14):
                cpasync.prefetch_descriptor(tma_kv128)
                cpasync.prefetch_descriptor(tma_kv64)

            smem = cutlass.utils.SmemAllocator()
            st = smem.allocate(self.ss)

            sQ_nope_ptr = st.sQ_nope.data_ptr()
            sQ_pe_ptr = st.sQ_pe.data_ptr()
            sdO_ptr = st.sdO.data_ptr()
            sKV_nope_ptr = st.sKV_nope.data_ptr()
            sKV_pe_ptr = st.sKV_pe.data_ptr()
            sP_ptr = st.sP.data_ptr()
            sdS_dk_ptr = st.sdS_dk.data_ptr()
            sdS_dq_ptr = st.sdS_dq.data_ptr()

            sQn_u32 = Uint32(sQ_nope_ptr.toint())
            sQp_u32 = Uint32(sQ_pe_ptr.toint())
            sdO_u32 = Uint32(sdO_ptr.toint())
            sKV_nope_u32 = Uint32(sKV_nope_ptr.toint())
            sP_u32 = Uint32(sP_ptr.toint())
            sdS_dk_u32 = Uint32(sdS_dk_ptr.toint())
            sdS_dq_u32 = Uint32(sdS_dq_ptr.toint())

            sTopk = st.sTopk.get_tensor(cute.make_layout((3, 64), stride=(64, 1)))
            sKScale = st.sKScale.get_tensor(cute.make_layout((3, 64), stride=(64, 1)))
            sDkvScale = st.sDkvScale.get_tensor(cute.make_layout((2,)))
            sWarpDkvMax = st.sWarpDkvMax.get_tensor(cute.make_layout((4,)))
            sValidMask = st.sValidMask.get_tensor(cute.make_layout((3, 2), stride=(2, 1)))
            sTileValid = st.sTileValid.get_tensor(cute.make_layout((3,)))
            sWarpAny = st.sWarpAny.get_tensor(cute.make_layout((2,)))
            sDocMeta = st.sDocMeta.get_tensor(cute.make_layout((2,)))
            sNegDeltaSm = st.sNegDeltaSm.get_tensor(cute.make_layout((64,)))
            sNegLseLog2 = st.sNegLseLog2.get_tensor(cute.make_layout((64,)))
            sQScale = st.sQScale.get_tensor(cute.make_layout((64,)))
            sQScaleLog2 = st.sQScaleLog2.get_tensor(cute.make_layout((64,)))
            sDoScale = st.sDoScale.get_tensor(cute.make_layout((64,)))
            sDoScaleSm = st.sDoScaleSm.get_tensor(cute.make_layout((64,)))
            sDqScale = st.sDqScale.get_tensor(cute.make_layout((64,)))
            sDqAlpha = st.sDqAlpha.get_tensor(cute.make_layout((64,)))
            sDqNeedRescale = st.sDqNeedRescale.get_tensor(cute.make_layout((4,)))

            mb_kv_full = st.mb_kv_full.data_ptr()
            mb_kv_empty = st.mb_kv_empty.data_ptr()
            mb_topk_full = st.mb_topk_full.data_ptr()
            mb_topk_empty = st.mb_topk_empty.data_ptr()
            mb_sdp_full = st.mb_sdp_full.data_ptr()
            mb_sdp_empty = st.mb_sdp_empty.data_ptr()
            mb_p_ds_full = st.mb_p_ds_full.data_ptr()
            mb_p_ds_empty = st.mb_p_ds_empty.data_ptr()
            mb_dkv014_full = st.mb_dkv014_full.data_ptr()
            mb_dkv014_empty = st.mb_dkv014_empty.data_ptr()
            mb_dkv23_full = st.mb_dkv23_full.data_ptr()
            mb_dkv23_empty = st.mb_dkv23_empty.data_ptr()
            mb_dq_step_done = st.mb_dq_step_done.data_ptr()
            mb_dq_done = st.mb_dq_done.data_ptr()

            tmem_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=416)
            wg0_bar = pipeline.NamedBarrier(barrier_id=2, num_threads=128)
            tma_bar = pipeline.NamedBarrier(barrier_id=3, num_threads=64)
            tmem_free_bar = pipeline.NamedBarrier(barrier_id=4, num_threads=512)

            tmem = cutlass.utils.TmemAllocator(
                st.tmem_holding_buf.data_ptr(),
                barrier_for_retrieve=tmem_bar,
                allocator_warp_id=12,
            )
            tmem.allocate(512)

            if tidx == Int32(0):
                for s_i in cutlass.range_constexpr(3):
                    cute.arch.mbarrier_init(mb_kv_full + s_i, 2)
                    cute.arch.mbarrier_init(mb_kv_empty + s_i, 1)
                    cute.arch.mbarrier_init(mb_topk_full + s_i, 2)
                    cute.arch.mbarrier_init(mb_topk_empty + s_i, 13)
                for s_i in cutlass.range_constexpr(2):
                    cute.arch.mbarrier_init(mb_p_ds_full + s_i, 4)
                    cute.arch.mbarrier_init(mb_p_ds_empty + s_i, 1)
                cute.arch.mbarrier_init(mb_sdp_full, 1)
                cute.arch.mbarrier_init(mb_sdp_empty, 4)
                cute.arch.mbarrier_init(mb_dkv014_full, 1)
                cute.arch.mbarrier_init(mb_dkv014_empty, 8)
                cute.arch.mbarrier_init(mb_dkv23_full, 1)
                cute.arch.mbarrier_init(mb_dkv23_empty, 8)
                cute.arch.mbarrier_init(mb_dq_step_done, 1)
                cute.arch.mbarrier_init(mb_dq_done, 1)

                if has_varlen != Int32(0):
                    total_valid_q = mCuQ[num_docs]
                    if tok < total_valid_q:
                        lo = Int32(0)
                        hi = num_docs - Int32(1)
                        while lo < hi:
                            mid = (lo + hi + Int32(1)) >> Int32(1)
                            if mCuQ[mid] <= tok:
                                lo = mid
                            else:
                                hi = mid - Int32(1)
                        dk_s = mCuK[lo]
                        dk_e = mCuK[lo + Int32(1)]
                        if dk_s < Int32(0):
                            dk_s = Int32(0)
                        if dk_e > t_kv:
                            dk_e = t_kv
                        dk_l = dk_e - dk_s
                        if dk_l < Int32(0):
                            dk_l = Int32(0)
                        sDocMeta[0] = dk_s
                        sDocMeta[1] = dk_l
                    else:
                        sDocMeta[0] = Int32(0)
                        sDocMeta[1] = Int32(0)
                else:
                    sDocMeta[0] = Int32(0)
                    sDocMeta[1] = t_kv

            cute.arch.mbarrier_init_fence()

            # ====================================================================
            # ALL 16 WARPS (512 threads, ONLY 4 heads/warp!) PARALLEL PROLOGUE!
            # Issue Q + Qp + dO + O ALL TOGETHER per head (cuts serial HBM stalls 4x!)
            # ====================================================================
            qn_tok_base = Int64(mQn.iterator.toint()) + tok64 * qn_stride_t * Int64(2)
            qp_tok_base = Int64(mQp.iterator.toint()) + tok64 * qp_stride_t * Int64(2)
            o_tok_base = Int64(mO.iterator.toint()) + tok64 * o_stride_t * Int64(2)
            do_tok_base = Int64(mdO.iterator.toint()) + tok64 * do_stride_t * Int64(2)
            lse_tok_base = Int64(mLse.iterator.toint()) + tok64 * lse_stride_t * Int64(4)

            z0 = Uint32(0)
            slab_q = lane_idx >> Int32(3)
            col16 = lane_idx & Int32(7)
            inv_448 = Float32(1.0 / 448.0)
            min_amax = Float32(1e-12)
            ld_v4 = ld_global_cs_v4_u32

            for r in cutlass.range_constexpr(4):
                h = warp_idx + Int32(r * 16)
                h64 = Int64(h)
                sw_h = (col16 ^ (h & Int32(7))) * Int32(16)

                if h < num_heads:
                    qn_h_ptr = qn_tok_base + h64 * qn_stride_h * Int64(2) + Int64(lane_idx) * Int64(32)
                    do_h_ptr = do_tok_base + h64 * do_stride_h * Int64(2) + Int64(lane_idx) * Int64(32)
                    o_h_ptr = o_tok_base + h64 * o_stride_h * Int64(2) + Int64(lane_idx) * Int64(32)

                    # Fire ALL 6x16B HBM loads for this head in ONE unblocked burst!
                    q0, q1, q2, q3 = ld_v4(qn_h_ptr)
                    q4, q5, q6, q7 = ld_v4(qn_h_ptr + Int64(16))
                    d0, d1, d2, d3 = ld_v4(do_h_ptr)
                    d4, d5, d6, d7 = ld_v4(do_h_ptr + Int64(16))
                    o0, o1, o2, o3 = ld_v4(o_h_ptr)
                    o4, o5, o6, o7 = ld_v4(o_h_ptr + Int64(16))
                    p0, p1, p2, p3 = z0, z0, z0, z0
                    p4, p5, p6, p7 = z0, z0, z0, z0
                    if lane_idx < Int32(4):
                        qp_h_ptr = qp_tok_base + h64 * qp_stride_h * Int64(2) + Int64(lane_idx) * Int64(32)
                        p0, p1, p2, p3 = ld_v4(qp_h_ptr)
                        p4, p5, p6, p7 = ld_v4(qp_h_ptr + Int64(16))
                    lse_val = ld_global_f32(lse_tok_base + h64 * lse_stride_h * Int64(4)) if lane_idx == Int32(0) else Float32(0.0)

                    mq_bf = _bf16x16_max_bf16x2(q0, q1, q2, q3, q4, q5, q6, q7, z0)
                    if lane_idx < Int32(4):
                        mq_bf = _bf16x16_max_bf16x2(p0, p1, p2, p3, p4, p5, p6, p7, mq_bf)
                    amax_q = _max_f32(_warp_redux_max_f32(_bf16x2_to_max_f32(mq_bf)), min_amax)
                    sq = amax_q * inv_448
                    inv_sq = _rcp_rn(sq)

                    qe0, qe1 = _quant8_bf16x2_with_inv_scale(q0, q1, q2, q3, inv_sq)
                    qe2, qe3 = _quant8_bf16x2_with_inv_scale(q4, q5, q6, q7, inv_sq)
                    _st_shared_v4_u32(sQn_u32 + Uint32(slab_q * Int32(8192) + h * Int32(128) + sw_h), qe0, qe1, qe2, qe3)
                    if lane_idx < Int32(4):
                        pe0, pe1 = _quant8_bf16x2_with_inv_scale(p0, p1, p2, p3, inv_sq)
                        pe2, pe3 = _quant8_bf16x2_with_inv_scale(p4, p5, p6, p7, inv_sq)
                        sw_p = (lane_idx ^ ((h >> Int32(1)) & Int32(3))) * Int32(16)
                        _st_shared_v4_u32(sQp_u32 + Uint32(h * Int32(64) + sw_p), pe0, pe1, pe2, pe3)

                    mdo_bf = _bf16x16_max_bf16x2(d0, d1, d2, d3, d4, d5, d6, d7, z0)
                    amax_do = _max_f32(_warp_redux_max_f32(_bf16x2_to_max_f32(mdo_bf)), min_amax)
                    sdo = amax_do * inv_448
                    inv_sdo = _rcp_rn(sdo)

                    de0, de1 = _quant8_bf16x2_with_inv_scale(d0, d1, d2, d3, inv_sdo)
                    de2, de3 = _quant8_bf16x2_with_inv_scale(d4, d5, d6, d7, inv_sdo)
                    _st_shared_v4_u32(sdO_u32 + Uint32(slab_q * Int32(8192) + h * Int32(128) + sw_h), de0, de1, de2, de3)

                    acc_d = Float32(0.0)
                    for du, ou in (
                        (d0, o0), (d1, o1), (d2, o2), (d3, o3),
                        (d4, o4), (d5, o5), (d6, o6), (d7, o7),
                    ):
                        df0, df1 = _unpack_bf16x2(du)
                        of0, of1 = _unpack_bf16x2(ou)
                        acc_d = acc_d + df0 * of0 + df1 * of1

                    acc_d = acc_d + _shfl_bfly_f32(acc_d, Int32(16))
                    acc_d = acc_d + _shfl_bfly_f32(acc_d, Int32(8))
                    acc_d = acc_d + _shfl_bfly_f32(acc_d, Int32(4))
                    acc_d = acc_d + _shfl_bfly_f32(acc_d, Int32(2))
                    acc_d = acc_d + _shfl_bfly_f32(acc_d, Int32(1))

                    if lane_idx == Int32(0):
                        sNegDeltaSm[h] = -(acc_d * sm_scale)
                        sNegLseLog2[h] = -(lse_val * Float32(_LOG2E)) if lse_val > Float32(-1e30) else Float32(-1e30)
                        sQScale[h] = sq
                        sQScaleLog2[h] = sq * scale_log2
                        sDoScale[h] = sdo
                        sDoScaleSm[h] = sdo * sm_scale
                else:
                    _st_shared_v4_u32(sQn_u32 + Uint32(slab_q * Int32(8192) + h * Int32(128) + sw_h), z0, z0, z0, z0)
                    _st_shared_v4_u32(sdO_u32 + Uint32(slab_q * Int32(8192) + h * Int32(128) + sw_h), z0, z0, z0, z0)
                    if lane_idx < Int32(4):
                        sw_p = (lane_idx ^ ((h >> Int32(1)) & Int32(3))) * Int32(16)
                        _st_shared_v4_u32(sQp_u32 + Uint32(h * Int32(64) + sw_p), z0, z0, z0, z0)
                    if lane_idx == Int32(0):
                        sNegDeltaSm[h] = Float32(0.0)
                        sNegLseLog2[h] = Float32(-1e30)
                        sQScale[h] = Float32(1.0)
                        sQScaleLog2[h] = Float32(0.0)
                        sDoScale[h] = Float32(1.0)
                        sDoScaleSm[h] = Float32(0.0)

            cute.arch.fence_proxy("async.shared", space="cta")
            cute.arch.barrier()

            # ====================================================================
            # WG0 (warps 0..3): Softmax/dS/Quant + Lazy Rescale + dQ Epilogue
            # ====================================================================
            if warp_idx < Int32(4):
                if cutlass.const_expr(self.regs_wg0 > 128):
                    cute.arch.setmaxregister_increase(self.regs_wg0)
                elif cutlass.const_expr(self.regs_wg0 < 128):
                    cute.arch.setmaxregister_decrease(self.regs_wg0)
                tmem.wait_for_alloc()
                tmem_base = tmem.retrieve_ptr(self.acc_dtype)

                acc64_l = mma64_kk_a.make_fragment_C(mma64_kk_a.partition_shape_C((64, 64))).layout
                tStS = cute.make_tensor(tmem_base + 320, acc64_l)[((None, None), 0, 0)]
                tdPtdP = cute.make_tensor(tmem_base + 320 + (16 << 16), acc64_l)[((None, None), 0, 0)]

                tmem_ld_s = cute.make_copy_atom(tcgen05.copy.Ld16x256bOp(tcgen05.copy.Repetition(8)), Float32)
                tiled_t2r_S = tcgen05.make_tmem_copy(tmem_ld_s, tStS)
                tiled_t2r_dP = tcgen05.make_tmem_copy(tmem_ld_s, tdPtdP)
                thr_t2r_S = tiled_t2r_S.get_slice(tidx)
                thr_t2r_dP = tiled_t2r_dP.get_slice(tidx)

                tTR_tS = thr_t2r_S.partition_S(tStS)
                tTR_tdP = thr_t2r_dP.partition_S(tdPtdP)
                cS_shape = thr_t2r_S.partition_D(cute.make_identity_tensor((64, 64))).shape
                tTR_rS = cute.make_rmem_tensor(cS_shape, Float32)
                tTR_rdP = cute.make_rmem_tensor(cS_shape, Float32)

                acc_layout8 = mma_ld8.make_fragment_C(mma_ld8.partition_shape_C((128, 8))).layout
                tRef8 = cute.make_tensor(tmem_base, acc_layout8)[((None, None), 0, 0)]
                tiled_ld8 = tcgen05.make_tmem_copy(
                    cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x8), Float32), tRef8
                )
                tiled_st8 = tcgen05.make_tmem_copy(
                    cute.make_copy_atom(tcgen05.St32x32bOp(tcgen05.Repetition.x8), Float32), tRef8
                )
                thr_ld8 = tiled_ld8.get_slice(tidx)
                thr_st8 = tiled_st8.get_slice(tidx)

                acc_layout64x8 = mma_ld64x8.make_fragment_C(mma_ld64x8.partition_shape_C((64, 8))).layout
                tRef64x8 = cute.make_tensor(tmem_base + 256, acc_layout64x8)[((None, None), 0, 0)]
                tiled_ld64x8 = tcgen05.make_tmem_copy(
                    cute.make_copy_atom(tcgen05.copy.Ld16x256bOp(tcgen05.copy.Repetition(1)), Float32), tRef64x8
                )
                tiled_st64x8 = tcgen05.make_tmem_copy(
                    cute.make_copy_atom(tcgen05.copy.St16x256bOp(tcgen05.copy.Repetition(1)), Float32), tRef64x8
                )
                thr_ld64x8 = tiled_ld64x8.get_slice(tidx)
                thr_st64x8 = tiled_st64x8.get_slice(tidx)
                tTR_c64x8 = thr_ld64x8.partition_D(cute.make_identity_tensor((64, 8)))

                acc_layout16 = mma_ld16.make_fragment_C(mma_ld16.partition_shape_C((128, 16))).layout
                tRef16 = cute.make_tensor(tmem_base, acc_layout16)[((None, None), 0, 0)]
                tiled_ld16 = tcgen05.make_tmem_copy(
                    cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x16), Float32), tRef16
                )
                thr_ld16 = tiled_ld16.get_slice(tidx)

                acc64_dq_l = mma64_mk_a.make_fragment_C(mma64_mk_a.partition_shape_C((64, 64))).layout
                tDQ4 = cute.make_tensor(tmem_base + 256, acc64_dq_l)[((None, None), 0, 0)]
                tiled_ld_dq4 = tcgen05.make_tmem_copy(tmem_ld_s, tDQ4)
                thr_ld_dq4 = tiled_ld_dq4.get_slice(tidx)
                tTR_cDQ4 = thr_ld_dq4.partition_D(cute.make_identity_tensor((64, 64)))

                r_lane = lane_idx >> Int32(2)
                g_lane = lane_idx & Int32(3)
                h0 = warp_idx * Int32(16) + r_lane
                h1 = h0 + Int32(8)
                is_odd_g = (g_lane & Int32(1)) != Int32(0)
                g_pair = g_lane >> Int32(1)
                h_wr = h1 if is_odd_g else h0
                h_sw = (h_wr >> Int32(1)) & Int32(3)
                h_wr_base = h_wr * Int32(64)

                sq_log2_h0 = sQScaleLog2[h0]
                sq_log2_h1 = sQScaleLog2[h1]
                neg_lse_h0 = sNegLseLog2[h0]
                neg_lse_h1 = sNegLseLog2[h1]
                sdo_h0 = sDoScale[h0]
                sdo_h1 = sDoScale[h1]
                sdo_sm_h0 = sDoScaleSm[h0]
                sdo_sm_h1 = sDoScaleSm[h1]
                sq_h0 = sQScale[h0]
                sq_h1 = sQScale[h1]
                neg_d_sm_h0 = sNegDeltaSm[h0]
                neg_d_sm_h1 = sNegDeltaSm[h1]

                zero_f = Float32(0.0)
                one_f = Float32(1.0)
                inv_64 = Float32(1.0 / 64.0)
                min_sc = Float32(1e-20)
                dq_sc_h0 = zero_f
                dq_sc_h1 = zero_f

                step = Int32(0)
                st3 = Int32(0)
                ph3 = Int32(0)
                has_any_tile = Int32(0)
                done = Int32(0)
                while done == Int32(0):
                    cute.arch.mbarrier_wait(mb_topk_full + st3, ph3)
                    if sTileValid[st3] == Int32(0):
                        cute.arch.sync_warp()
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive(mb_topk_empty + st3)
                        done = Int32(1)
                    else:
                        has_any_tile = Int32(1)
                        v_lo = sValidMask[st3, 0]
                        v_hi = sValidMask[st3, 1]

                        # 1. FUSED load of tS + tdP -> single release of mb_sdp_empty so MMA launches S(t+1)+dP(t+1)!
                        cute.arch.mbarrier_wait(mb_sdp_full, step & Int32(1))
                        cute.copy(tiled_t2r_S, tTR_tS, tTR_rS)
                        cute.copy(tiled_t2r_dP, tTR_tdP, tTR_rdP)
                        cute.arch.fence_view_async_tmem_load()
                        cute.arch.sync_warp()
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive(mb_sdp_empty)

                        m_dq_h0 = zero_f
                        m_dq_h1 = zero_f
                        m_dkv = zero_f
                        if (v_lo & v_hi) == Uint32(0xFFFFFFFF):
                            for kb in cutlass.range_constexpr(8):
                                kv_e = Int32(kb * 8) + g_lane * Int32(2)
                                sk0 = sKScale[st3, kv_e]
                                sk1 = sKScale[st3, kv_e + Int32(1)]
                                b = kb * 4
                                e0, e1 = cute.arch.fma_packed_f32x2(
                                    (tTR_rS[b + 0], tTR_rS[b + 1]),
                                    (sq_log2_h0 * sk0, sq_log2_h0 * sk1),
                                    (neg_lse_h0, neg_lse_h0),
                                )
                                e2, e3 = cute.arch.fma_packed_f32x2(
                                    (tTR_rS[b + 2], tTR_rS[b + 3]),
                                    (sq_log2_h1 * sk0, sq_log2_h1 * sk1),
                                    (neg_lse_h1, neg_lse_h1),
                                )
                                p0 = _ex2_ftz(e0)
                                p1 = _ex2_ftz(e1)
                                p2 = _ex2_ftz(e2)
                                p3 = _ex2_ftz(e3)
                                tTR_rS[b + 0] = p0
                                tTR_rS[b + 1] = p1
                                tTR_rS[b + 2] = p2
                                tTR_rS[b + 3] = p3

                                dp0, dp1 = cute.arch.fma_packed_f32x2(
                                    (tTR_rdP[b + 0], tTR_rdP[b + 1]),
                                    (sdo_sm_h0 * sk0, sdo_sm_h0 * sk1),
                                    (neg_d_sm_h0, neg_d_sm_h0),
                                )
                                dp2, dp3 = cute.arch.fma_packed_f32x2(
                                    (tTR_rdP[b + 2], tTR_rdP[b + 3]),
                                    (sdo_sm_h1 * sk0, sdo_sm_h1 * sk1),
                                    (neg_d_sm_h1, neg_d_sm_h1),
                                )
                                ds0 = dp0 * p0
                                ds1 = dp1 * p1
                                ds2 = dp2 * p2
                                ds3 = dp3 * p3
                                tTR_rdP[b + 0] = ds0
                                tTR_rdP[b + 1] = ds1
                                tTR_rdP[b + 2] = ds2
                                tTR_rdP[b + 3] = ds3

                                m_dq_h0 = _max_f32(m_dq_h0, _max_f32(_abs_f32(ds0 * sk0), _abs_f32(ds1 * sk1)))
                                m_dq_h1 = _max_f32(m_dq_h1, _max_f32(_abs_f32(ds2 * sk0), _abs_f32(ds3 * sk1)))
                                m_p_loc = _max_f32(
                                    _max_f32(p0, p1) * sdo_h0,
                                    _max_f32(p2, p3) * sdo_h1,
                                )
                                m_ds_loc = _max_f32(
                                    _max_f32(_abs_f32(ds0), _abs_f32(ds1)) * sq_h0,
                                    _max_f32(_abs_f32(ds2), _abs_f32(ds3)) * sq_h1,
                                )
                                m_dkv = _max_f32(m_dkv, _max_f32(m_p_loc, m_ds_loc))
                        else:
                            for kb in cutlass.range_constexpr(8):
                                kv_e = Int32(kb * 8) + g_lane * Int32(2)
                                sk0 = sKScale[st3, kv_e]
                                sk1 = sKScale[st3, kv_e + Int32(1)]
                                b = kb * 4
                                vm = v_lo if kv_e < Int32(32) else v_hi
                                bit0 = kv_e & Int32(31)
                                ok0 = ((vm >> Uint32(bit0)) & Uint32(1)) != Uint32(0)
                                ok1 = ((vm >> Uint32(bit0 + Int32(1))) & Uint32(1)) != Uint32(0)
                                e0, e1 = cute.arch.fma_packed_f32x2(
                                    (tTR_rS[b + 0], tTR_rS[b + 1]),
                                    (sq_log2_h0 * sk0, sq_log2_h0 * sk1),
                                    (neg_lse_h0, neg_lse_h0),
                                )
                                e2, e3 = cute.arch.fma_packed_f32x2(
                                    (tTR_rS[b + 2], tTR_rS[b + 3]),
                                    (sq_log2_h1 * sk0, sq_log2_h1 * sk1),
                                    (neg_lse_h1, neg_lse_h1),
                                )
                                p0 = _ex2_ftz(e0) if ok0 else zero_f
                                p1 = _ex2_ftz(e1) if ok1 else zero_f
                                p2 = _ex2_ftz(e2) if ok0 else zero_f
                                p3 = _ex2_ftz(e3) if ok1 else zero_f
                                tTR_rS[b + 0] = p0
                                tTR_rS[b + 1] = p1
                                tTR_rS[b + 2] = p2
                                tTR_rS[b + 3] = p3

                                dp0, dp1 = cute.arch.fma_packed_f32x2(
                                    (tTR_rdP[b + 0], tTR_rdP[b + 1]),
                                    (sdo_sm_h0 * sk0, sdo_sm_h0 * sk1),
                                    (neg_d_sm_h0, neg_d_sm_h0),
                                )
                                dp2, dp3 = cute.arch.fma_packed_f32x2(
                                    (tTR_rdP[b + 2], tTR_rdP[b + 3]),
                                    (sdo_sm_h1 * sk0, sdo_sm_h1 * sk1),
                                    (neg_d_sm_h1, neg_d_sm_h1),
                                )
                                ds0 = dp0 * p0
                                ds1 = dp1 * p1
                                ds2 = dp2 * p2
                                ds3 = dp3 * p3
                                tTR_rdP[b + 0] = ds0
                                tTR_rdP[b + 1] = ds1
                                tTR_rdP[b + 2] = ds2
                                tTR_rdP[b + 3] = ds3

                                m_dq_h0 = _max_f32(m_dq_h0, _max_f32(_abs_f32(ds0 * sk0), _abs_f32(ds1 * sk1)))
                                m_dq_h1 = _max_f32(m_dq_h1, _max_f32(_abs_f32(ds2 * sk0), _abs_f32(ds3 * sk1)))
                                m_p_loc = _max_f32(
                                    _max_f32(p0, p1) * sdo_h0,
                                    _max_f32(p2, p3) * sdo_h1,
                                )
                                m_ds_loc = _max_f32(
                                    _max_f32(_abs_f32(ds0), _abs_f32(ds1)) * sq_h0,
                                    _max_f32(_abs_f32(ds2), _abs_f32(ds3)) * sq_h1,
                                )
                                m_dkv = _max_f32(m_dkv, _max_f32(m_p_loc, m_ds_loc))

                        w_dkv = _warp_redux_max_f32(m_dkv)
                        if lane_idx == Int32(0):
                            sWarpDkvMax[warp_idx] = w_dkv

                        m_dq_h0 = _max_f32(m_dq_h0, _shfl_bfly_f32(m_dq_h0, Int32(1)))
                        m_dq_h0 = _max_f32(m_dq_h0, _shfl_bfly_f32(m_dq_h0, Int32(2)))
                        m_dq_h1 = _max_f32(m_dq_h1, _shfl_bfly_f32(m_dq_h1, Int32(1)))
                        m_dq_h1 = _max_f32(m_dq_h1, _shfl_bfly_f32(m_dq_h1, Int32(2)))

                        grow0 = (dq_sc_h0 > zero_f) and (m_dq_h0 > Float32(448.0) * dq_sc_h0)
                        grow1 = (dq_sc_h1 > zero_f) and (m_dq_h1 > Float32(448.0) * dq_sc_h1)
                        if dq_sc_h0 == zero_f and m_dq_h0 > zero_f:
                            dq_sc_h0 = _max_f32(m_dq_h0 * inv_64, min_sc)
                        if dq_sc_h1 == zero_f and m_dq_h1 > zero_f:
                            dq_sc_h1 = _max_f32(m_dq_h1 * inv_64, min_sc)

                        a0 = one_f
                        a1 = one_f
                        if grow0:
                            new_sc0 = _max_f32(m_dq_h0 * inv_64, min_sc)
                            a0 = dq_sc_h0 * _rcp_rn(new_sc0)
                            dq_sc_h0 = new_sc0
                        if grow1:
                            new_sc1 = _max_f32(m_dq_h1 * inv_64, min_sc)
                            a1 = dq_sc_h1 * _rcp_rn(new_sc1)
                            dq_sc_h1 = new_sc1

                        if g_lane == Int32(0):
                            sDqAlpha[h0] = a0
                            sDqAlpha[h1] = a1
                        any_w = cute.arch.vote_any_sync(grow0 or grow1)
                        if lane_idx == Int32(0):
                            sDqNeedRescale[warp_idx] = Int32(1) if any_w else Int32(0)

                        st_p = step & Int32(1)
                        if step >= Int32(2):
                            cute.arch.mbarrier_wait(mb_p_ds_empty + st_p, ((step >> Int32(1)) ^ Int32(1)) & Int32(1))
                        if step > Int32(0):
                            cute.arch.mbarrier_wait(mb_dq_step_done, (step - Int32(1)) & Int32(1))

                        wg0_bar.arrive_and_wait()

                        any_cta_grow = (sDqNeedRescale[0] | sDqNeedRescale[1] | sDqNeedRescale[2] | sDqNeedRescale[3]) != Int32(0)
                        if any_cta_grow:
                            if (grad_mask & Int32(1)) != Int32(0):
                                rA8 = cute.make_rmem_tensor(thr_ld8.partition_D(cute.make_identity_tensor((128, 8))).shape, Float32)
                                for s_blk in cutlass.range_constexpr(4):
                                    for g_blk in cutlass.range_constexpr(8):
                                        tDQs = cute.make_tensor(tmem_base + s_blk * 64 + g_blk * 8, acc_layout8)[((None, None), 0, 0)]
                                        cute.copy(tiled_ld8, thr_ld8.partition_S(tDQs), rA8)
                                        cute.arch.fence_view_async_tmem_load()
                                        for hk in cutlass.range_constexpr(8):
                                            rA8[hk] = rA8[hk] * sDqAlpha[Int32(g_blk * 8 + hk)]
                                        cute.copy(tiled_st8, rA8, thr_st8.partition_D(tDQs))
                                cute.arch.fence_view_async_tmem_store()
                            if (grad_mask & Int32(2)) != Int32(0):
                                rTmp64 = cute.make_rmem_tensor(tTR_c64x8.shape, Float32)
                                for g_blk in cutlass.range_constexpr(8):
                                    tDQ4s = cute.make_tensor(tmem_base + 256 + g_blk * 8, acc_layout64x8)[((None, None), 0, 0)]
                                    cute.copy(tiled_ld64x8, thr_ld64x8.partition_S(tDQ4s), rTmp64)
                                    cute.arch.fence_view_async_tmem_load()
                                    for ii in cutlass.range_constexpr(cute.size(rTmp64)):
                                        hi_4 = Int32(g_blk * 8) + cute.get(tTR_c64x8[ii], mode=[1])
                                        rTmp64[ii] = rTmp64[ii] * sDqAlpha[hi_4]
                                    cute.copy(tiled_st64x8, rTmp64, thr_st64x8.partition_D(tDQ4s))
                                cute.arch.fence_view_async_tmem_store()

                        m_tile = _max_f32(
                            _max_f32(sWarpDkvMax[0], sWarpDkvMax[1]),
                            _max_f32(sWarpDkvMax[2], sWarpDkvMax[3]),
                        )
                        sc_dkv = _max_f32(m_tile * inv_448, min_sc)
                        if tidx == Int32(0):
                            sDkvScale[st_p] = sc_dkv
                        inv_dkv = _rcp_rn(sc_dkv)

                        p_sc0 = sdo_h0 * inv_dkv
                        p_sc1 = sdo_h1 * inv_dkv
                        dk_sc0 = sq_h0 * inv_dkv
                        dk_sc1 = sq_h1 * inv_dkv
                        inv_dq_h0 = _rcp_rn(dq_sc_h0) if dq_sc_h0 > zero_f else zero_f
                        inv_dq_h1 = _rcp_rn(dq_sc_h1) if dq_sc_h1 > zero_f else zero_f

                        p_stage_u32 = sP_u32 + Uint32(st_p * Int32(4096))
                        dk_stage_u32 = sdS_dk_u32 + Uint32(st_p * Int32(4096))
                        dq_stage_u32 = sdS_dq_u32 + Uint32(st_p * Int32(4096))

                        for kb in cutlass.range_constexpr(8):
                            b = kb * 4
                            kv_e = Int32(kb * 8) + g_lane * Int32(2)
                            sk0 = sKScale[st3, kv_e]
                            sk1 = sKScale[st3, kv_e + Int32(1)]
                            col_dq = Int32(kb * 8) + g_pair * Int32(4)
                            off_sw = Uint32(h_wr_base + (((col_dq >> Int32(4)) ^ h_sw) << Int32(4)) + (col_dq & Int32(15)))

                            up = _cvt_f32x4_to_e4m3x4(
                                tTR_rS[b + 0] * p_sc0, tTR_rS[b + 1] * p_sc0,
                                tTR_rS[b + 2] * p_sc1, tTR_rS[b + 3] * p_sc1,
                            )
                            pp = _shfl_bfly_u32(up, Int32(1))
                            out_p = ((pp >> Uint32(16)) | (up & Uint32(0xFFFF0000))) if is_odd_g else ((up & Uint32(0xFFFF)) | ((pp & Uint32(0xFFFF)) << Uint32(16)))
                            st_shared_u32(p_stage_u32 + off_sw, out_p)

                            udk = _cvt_f32x4_to_e4m3x4(
                                tTR_rdP[b + 0] * dk_sc0, tTR_rdP[b + 1] * dk_sc0,
                                tTR_rdP[b + 2] * dk_sc1, tTR_rdP[b + 3] * dk_sc1,
                            )
                            pdk = _shfl_bfly_u32(udk, Int32(1))
                            out_dk = ((pdk >> Uint32(16)) | (udk & Uint32(0xFFFF0000))) if is_odd_g else ((udk & Uint32(0xFFFF)) | ((pdk & Uint32(0xFFFF)) << Uint32(16)))
                            st_shared_u32(dk_stage_u32 + off_sw, out_dk)

                            udq = _cvt_f32x4_to_e4m3x4(
                                tTR_rdP[b + 0] * (sk0 * inv_dq_h0), tTR_rdP[b + 1] * (sk1 * inv_dq_h0),
                                tTR_rdP[b + 2] * (sk0 * inv_dq_h1), tTR_rdP[b + 3] * (sk1 * inv_dq_h1),
                            )
                            pdq = _shfl_bfly_u32(udq, Int32(1))
                            out_dq = ((pdq >> Uint32(16)) | (udq & Uint32(0xFFFF0000))) if is_odd_g else ((udq & Uint32(0xFFFF)) | ((pdq & Uint32(0xFFFF)) << Uint32(16)))
                            st_shared_u32(dq_stage_u32 + off_sw, out_dq)

                        cute.arch.fence_proxy("async.shared", space="cta")
                        cute.arch.sync_warp()
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive(mb_topk_empty + st3)
                            cute.arch.mbarrier_arrive(mb_p_ds_full + st_p)

                        step = step + Int32(1)
                        st3 = st3 + Int32(1)
                        if st3 == Int32(3):
                            st3 = Int32(0)
                            ph3 = ph3 ^ Int32(1)

                if g_lane == Int32(0):
                    sDqScale[h0] = dq_sc_h0
                    sDqScale[h1] = dq_sc_h1
                wg0_bar.arrive_and_wait()

                # ---- Zero-Spill dQ Epilogue ----
                cute.arch.mbarrier_wait(mb_dq_done, Int32(0))
                dqn_tok_base = Int64(mdQn.iterator.toint()) + tok64 * dqn_stride_t * Int64(2)
                dqp_tok_base = Int64(mdQp.iterator.toint()) + tok64 * dqp_stride_t * Int64(2)
                sEpi_u32 = sKV_nope_u32
                need_dqn = (grad_mask & Int32(1)) != Int32(0)
                need_dqp = (grad_mask & Int32(2)) != Int32(0)

                if has_any_tile == Int32(0):
                    if need_dqn:
                        c_v4_n = tidx & Int32(15)
                        h_b_n = tidx >> Int32(4)
                        for s in cutlass.range_constexpr(4):
                            for ih in cutlass.range_constexpr(8):
                                hh = ih * Int32(8) + h_b_n
                                if hh < num_heads:
                                    st_global_cs_v4_u32(
                                        dqn_tok_base + Int64(hh) * dqn_stride_h * Int64(2) + Int64(s * 128 + c_v4_n * 8) * Int64(2),
                                        z0, z0, z0, z0,
                                    )
                    if need_dqp:
                        c_v4_p = tidx & Int32(7)
                        h_b_p = tidx >> Int32(3)
                        for ih in cutlass.range_constexpr(4):
                            hh = ih * Int32(16) + h_b_p
                            if hh < num_heads:
                                st_global_cs_v4_u32(
                                    dqp_tok_base + Int64(hh) * dqp_stride_h * Int64(2) + Int64(c_v4_p * 8) * Int64(2),
                                    z0, z0, z0, z0,
                                )
                else:
                    if need_dqn:
                        rA16 = cute.make_rmem_tensor(thr_ld16.partition_D(cute.make_identity_tensor((128, 16))).shape, Float32)
                        is_odd = (tidx & Int32(1)) != Int32(0)
                        d_pair = tidx >> Int32(1)
                        c_v4_n = tidx & Int32(15)
                        h_b_n = tidx >> Int32(4)
                        for s in cutlass.range_constexpr(4):
                            for g in cutlass.range_constexpr(4):
                                tDQs = cute.make_tensor(tmem_base + s * 64 + g * 16, acc_layout16)[((None, None), 0, 0)]
                                cute.copy(tiled_ld16, thr_ld16.partition_S(tDQs), rA16)
                                cute.arch.fence_view_async_tmem_load()
                                for hk in cutlass.range_constexpr(8):
                                    sc_e = sDqScale[Int32(g * 16 + hk * 2)]
                                    sc_o = sDqScale[Int32(g * 16 + hk * 2 + 1)]
                                    v_e = rA16[hk * 2] * sc_e
                                    v_o = rA16[hk * 2 + 1] * sc_o
                                    p_e = _shfl_bfly_f32(v_e, Int32(1))
                                    p_o = _shfl_bfly_f32(v_o, Int32(1))
                                    lo_v = p_o if is_odd else v_e
                                    hi_v = v_o if is_odd else p_e
                                    h_wr_e = Int32(g * 16 + hk * 2) + (tidx & Int32(1))
                                    st_shared_u32(
                                        sEpi_u32 + Uint32(h_wr_e * Int32(272) + d_pair * Int32(4)),
                                        _pack_bf16x2(lo_v, hi_v),
                                    )
                            wg0_bar.arrive_and_wait()
                            for ih in cutlass.range_constexpr(8):
                                hh = ih * Int32(8) + h_b_n
                                if hh < num_heads:
                                    u0, u1, u2, u3 = ld_shared_v4_u32(
                                        sEpi_u32 + Uint32(hh * Int32(272) + c_v4_n * Int32(16))
                                    )
                                    st_global_cs_v4_u32(
                                        dqn_tok_base + Int64(hh) * dqn_stride_h * Int64(2) + Int64(s * 128 + c_v4_n * 8) * Int64(2),
                                        u0, u1, u2, u3,
                                    )
                            wg0_bar.arrive_and_wait()

                    if need_dqp:
                        cute.copy(tiled_ld_dq4, thr_ld_dq4.partition_S(tDQ4), tTR_rS)
                        cute.arch.fence_view_async_tmem_load()
                        sEpi_dq4 = cute.make_tensor(
                            cute.recast_ptr(sKV_nope_ptr, dtype=BFloat16),
                            cute.make_layout((64, 72), stride=(72, 1)),
                        )
                        for i in cutlass.range_constexpr(cute.size(tTR_rS)):
                            d_i = cute.get(tTR_cDQ4[i], mode=[0])
                            h_i = cute.get(tTR_cDQ4[i], mode=[1])
                            sEpi_dq4[h_i, d_i] = BFloat16(tTR_rS[i] * sDqScale[h_i])
                        wg0_bar.arrive_and_wait()
                        c_v4_p = tidx & Int32(7)
                        h_b_p = tidx >> Int32(3)
                        for ih in cutlass.range_constexpr(4):
                            hh = ih * Int32(16) + h_b_p
                            if hh < num_heads:
                                u0, u1, u2, u3 = ld_shared_v4_u32(
                                    sEpi_u32 + Uint32(hh * Int32(144) + c_v4_p * Int32(16))
                                )
                                st_global_cs_v4_u32(
                                    dqp_tok_base + Int64(hh) * dqp_stride_h * Int64(2) + Int64(c_v4_p * 8) * Int64(2),
                                    u0, u1, u2, u3,
                                )

                tmem_free_bar.arrive_and_wait()

            # ====================================================================
            # WG1 + WG2 (warps 4..11): Pre-scaled packed f32x2 + fused dKV014 + red.v4.f32
            # ====================================================================
            elif warp_idx < Int32(12):
                if cutlass.const_expr(self.regs_wg12 > 128):
                    cute.arch.setmaxregister_increase(self.regs_wg12)
                elif cutlass.const_expr(self.regs_wg12 < 128):
                    cute.arch.setmaxregister_decrease(self.regs_wg12)
                tmem.wait_for_alloc()
                tmem_base = tmem.retrieve_ptr(self.acc_dtype)

                tidx_red = tidx - Int32(128)
                dp_idx = tidx_red & Int32(127)
                wg_red = tidx_red >> Int32(7)

                acc128_l = mma128_mm_a.make_fragment_C(mma128_mm_a.partition_shape_C((128, 64))).layout
                acc64_l = mma64_mm_a.make_fragment_C(mma64_mm_a.partition_shape_C((64, 64))).layout
                tDKV_A = cute.make_tensor(tmem_base + 384, acc128_l)[((None, None), 0, 0)]
                tDKV_B = cute.make_tensor(tmem_base + 448, acc128_l)[((None, None), 0, 0)]
                tDKV_4 = cute.make_tensor(tmem_base + 256 + (16 << 16), acc64_l)[((None, None), 0, 0)]

                ld_dkv_atom = cute.make_copy_atom(tcgen05.copy.Ld16x256bOp(tcgen05.copy.Repetition(4)), Float32)
                tiled_t2r_128 = tcgen05.make_tmem_copy(ld_dkv_atom, tDKV_A)
                thr_t2r_128 = tiled_t2r_128.get_slice(dp_idx)
                tTR_c128_full = thr_t2r_128.partition_D(cute.make_identity_tensor((128, 64)))
                tTR_tA_full = thr_t2r_128.partition_S(tDKV_A)
                tTR_tB_full = thr_t2r_128.partition_S(tDKV_B)

                tiled_t2r_64 = tcgen05.make_tmem_copy(ld_dkv_atom, tDKV_4)
                thr_t2r_64 = tiled_t2r_64.get_slice(dp_idx)
                tTR_c64_full = thr_t2r_64.partition_D(cute.make_identity_tensor((64, 64)))
                tTR_t4_full = thr_t2r_64.partition_S(tDKV_4)

                def _split2(t: cute.Tensor, wg_i: Int32) -> cute.Tensor:
                    p = cute.composition(
                        t, cute.make_layout((t.shape[0], t.shape[1], (cute.size(t, mode=[2]) // 2, 2)))
                    )
                    return p[None, None, (None, wg_i)]

                tTR_c128 = _split2(tTR_c128_full, wg_red)
                tTR_tA = _split2(tTR_tA_full, wg_red)
                tTR_tB = _split2(tTR_tB_full, wg_red)
                tTR_t4 = _split2(tTR_t4_full, wg_red)

                r0 = cute.make_rmem_tensor(tTR_c128.shape, Float32)
                r1 = cute.make_rmem_tensor(tTR_c128.shape, Float32)
                r4 = cute.make_rmem_tensor(_split2(tTR_c64_full, wg_red).shape, Float32)
                rTopk = cute.make_rmem_tensor((8,), Int32)

                dkv_base_ptr = mDKVAcc.iterator
                lane_off4 = Int64((dp_idx >> Int32(2)) * Int32(4))
                lane_off2 = Int64((dp_idx >> Int32(2)) * Int32(2))
                need_dkv = (grad_mask & Int32(4)) != Int32(0)

                step = Int32(0)
                st3 = Int32(0)
                ph3 = Int32(0)
                done = Int32(0)
                while done == Int32(0):
                    cute.arch.mbarrier_wait(mb_topk_full + st3, ph3)
                    if sTileValid[st3] == Int32(0):
                        cute.arch.sync_warp()
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive(mb_topk_empty + st3)
                        done = Int32(1)
                    else:
                        if need_dkv:
                            for i in cutlass.range_constexpr(8):
                                cb = i * 2 - (i & 1)
                                kv_loc = cute.get(tTR_c128[cb], mode=[1])
                                rTopk[i] = sTopk[st3, kv_loc]
                        cute.arch.sync_warp()
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive(mb_topk_empty + st3)

                        st_p = step & Int32(1)
                        # FUSED wait for dKV01 + dKV4!
                        cute.arch.mbarrier_wait(mb_dkv014_full, st_p)
                        sc = sDkvScale[st_p]
                        if need_dkv:
                            cute.copy(tiled_t2r_128, tTR_tA, r0)
                            cute.copy(tiled_t2r_128, tTR_tB, r1)
                            cute.copy(tiled_t2r_64, tTR_t4, r4)
                            cute.arch.fence_view_async_tmem_load()
                        cute.arch.sync_warp()
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive(mb_dkv014_empty)

                        if need_dkv:
                            # Pre-scale all registers in packed f32x2 BEFORE back-to-back REDG burst!
                            sc2 = (sc, sc)
                            for k2 in cutlass.range_constexpr(16):
                                r0[k2 * 2], r0[k2 * 2 + 1] = cute.arch.mul_packed_f32x2((r0[k2 * 2], r0[k2 * 2 + 1]), sc2)
                                r1[k2 * 2], r1[k2 * 2 + 1] = cute.arch.mul_packed_f32x2((r1[k2 * 2], r1[k2 * 2 + 1]), sc2)
                            for k2 in cutlass.range_constexpr(8):
                                r4[k2 * 2], r4[k2 * 2 + 1] = cute.arch.mul_packed_f32x2((r4[k2 * 2], r4[k2 * 2 + 1]), sc2)
                            for i in cutlass.range_constexpr(8):
                                kv_row = rTopk[i]
                                if kv_row >= Int32(0):
                                    cb = i * 2 - (i & 1)
                                    f0 = cute.make_rmem_tensor((4,), Float32)
                                    f0[0], f0[1], f0[2], f0[3] = r0[cb], r0[cb + 2], r0[cb + 16], r0[cb + 18]
                                    f1 = cute.make_rmem_tensor((4,), Float32)
                                    f1[0], f1[1], f1[2], f1[3] = r1[cb], r1[cb + 2], r1[cb + 16], r1[cb + 18]
                                    f4 = cute.make_rmem_tensor((2,), Float32)
                                    f4[0], f4[1] = r4[cb], r4[cb + 2]
                                    row_ptr = dkv_base_ptr + Int64(kv_row) * Int64(576)
                                    cute.arch.red(row_ptr + lane_off4, f0.load(), op="add", dtype=Float32, sem="relaxed", scope="gpu")
                                    cute.arch.red(row_ptr + Int64(128) + lane_off4, f1.load(), op="add", dtype=Float32, sem="relaxed", scope="gpu")
                                    cute.arch.red(row_ptr + Int64(512) + lane_off2, f4.load(), op="add", dtype=Float32, sem="relaxed", scope="gpu")

                        cute.arch.mbarrier_wait(mb_dkv23_full, st_p)
                        if need_dkv:
                            cute.copy(tiled_t2r_128, tTR_tA, r0)
                            cute.copy(tiled_t2r_128, tTR_tB, r1)
                            cute.arch.fence_view_async_tmem_load()
                        cute.arch.sync_warp()
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive(mb_dkv23_empty)

                        if need_dkv:
                            sc2 = (sc, sc)
                            for k2 in cutlass.range_constexpr(16):
                                r0[k2 * 2], r0[k2 * 2 + 1] = cute.arch.mul_packed_f32x2((r0[k2 * 2], r0[k2 * 2 + 1]), sc2)
                                r1[k2 * 2], r1[k2 * 2 + 1] = cute.arch.mul_packed_f32x2((r1[k2 * 2], r1[k2 * 2 + 1]), sc2)
                            for i in cutlass.range_constexpr(8):
                                kv_row = rTopk[i]
                                if kv_row >= Int32(0):
                                    cb = i * 2 - (i & 1)
                                    f2 = cute.make_rmem_tensor((4,), Float32)
                                    f2[0], f2[1], f2[2], f2[3] = r0[cb], r0[cb + 2], r0[cb + 16], r0[cb + 18]
                                    f3 = cute.make_rmem_tensor((4,), Float32)
                                    f3[0], f3[1], f3[2], f3[3] = r1[cb], r1[cb + 2], r1[cb + 16], r1[cb + 18]
                                    row_ptr = dkv_base_ptr + Int64(kv_row) * Int64(576)
                                    cute.arch.red(row_ptr + Int64(256) + lane_off4, f2.load(), op="add", dtype=Float32, sem="relaxed", scope="gpu")
                                    cute.arch.red(row_ptr + Int64(384) + lane_off4, f3.load(), op="add", dtype=Float32, sem="relaxed", scope="gpu")

                        step = step + Int32(1)
                        st3 = st3 + Int32(1)
                        if st3 == Int32(3):
                            st3 = Int32(0)
                            ph3 = ph3 ^ Int32(1)

                tmem_free_bar.arrive_and_wait()

            # ====================================================================
            # WG3 (warps 12..15): Warp 12 MMA (Fused Barriers) + Warps 14..15 TMA
            # ====================================================================
            else:
                if cutlass.const_expr(self.regs_wg3 > 128):
                    cute.arch.setmaxregister_increase(self.regs_wg3)
                elif cutlass.const_expr(self.regs_wg3 < 128):
                    cute.arch.setmaxregister_decrease(self.regs_wg3)

                if warp_idx == Int32(12):
                    tmem.wait_for_alloc()
                    tmem_base = tmem.retrieve_ptr(self.acc_dtype)

                    acc64_kk_l = mma64_kk_a.make_fragment_C(mma64_kk_a.partition_shape_C((64, 64))).layout
                    acc128_mk_l = mma128_mk_a.make_fragment_C(mma128_mk_a.partition_shape_C((128, 64))).layout
                    acc64_mk_l = mma64_mk_a.make_fragment_C(mma64_mk_a.partition_shape_C((64, 64))).layout
                    acc128_mm_l = mma128_mm_a.make_fragment_C(mma128_mm_a.partition_shape_C((128, 64))).layout
                    acc64_mm_l = mma64_mm_a.make_fragment_C(mma64_mm_a.partition_shape_C((64, 64))).layout

                    tDQ0 = cute.make_tensor(tmem_base + 0, acc128_mk_l)
                    tDQ1 = cute.make_tensor(tmem_base + 64, acc128_mk_l)
                    tDQ2 = cute.make_tensor(tmem_base + 128, acc128_mk_l)
                    tDQ3 = cute.make_tensor(tmem_base + 192, acc128_mk_l)
                    tDQ4 = cute.make_tensor(tmem_base + 256, acc64_mk_l)
                    tDKV4 = cute.make_tensor(tmem_base + 256 + (16 << 16), acc64_mm_l)
                    tS = cute.make_tensor(tmem_base + 320, acc64_kk_l)
                    tdP = cute.make_tensor(tmem_base + 320 + (16 << 16), acc64_kk_l)
                    tDKV_A = cute.make_tensor(tmem_base + 384, acc128_mm_l)
                    tDKV_B = cute.make_tensor(tmem_base + 448, acc128_mm_l)

                    thr64_kk = mma64_kk_a.get_slice(0)
                    thr128_mk = mma128_mk_a.get_slice(0)
                    thr64_mk = mma64_mk_a.get_slice(0)
                    thr128_mm = mma128_mm_a.get_slice(0)
                    thr64_mm = mma64_mm_a.get_slice(0)

                    l_64x512_k = cute.make_layout((64, (128, 4)), stride=(128, (1, 8192)))
                    l_64x64_k = cute.make_layout((64, 64), stride=(64, 1))
                    l_64x64_mn = cute.make_layout((64, 64), stride=(1, 64))
                    l_128x64_mn = cute.make_layout((128, 64), stride=(1, 128))

                    sQn_k = cute.make_tensor(cute.recast_ptr(sQ_nope_ptr, sw128, dtype=Float8E4M3FN), l_64x512_k)
                    sQp_k = cute.make_tensor(cute.recast_ptr(sQ_pe_ptr, sw64, dtype=Float8E4M3FN), l_64x64_k)
                    sQp_mn = cute.make_tensor(cute.recast_ptr(sQ_pe_ptr, sw64, dtype=Float8E4M3FN), l_64x64_mn)
                    sdO_k = cute.make_tensor(cute.recast_ptr(sdO_ptr, sw128, dtype=Float8E4M3FN), l_64x512_k)

                    need_dkv = (grad_mask & Int32(4)) != Int32(0)
                    need_dqn = (grad_mask & Int32(1)) != Int32(0)
                    need_dqp = (grad_mask & Int32(2)) != Int32(0)

                    # Pre-issue S(0) + dP(0) -> ONE mb_sdp_full commit!
                    cute.arch.mbarrier_wait(mb_topk_full + Int32(0), Int32(0))
                    has_next = sTileValid[0] != Int32(0)
                    cute.arch.sync_warp()
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive(mb_topk_empty + Int32(0))

                    if has_next:
                        cute.arch.mbarrier_wait(mb_kv_full + Int32(0), Int32(0))
                        self._gemm_2k_zero(
                            mma64_kk_z, mma64_kk_a, thr64_kk, tS, sQp_k,
                            cute.make_tensor(cute.recast_ptr(sKV_pe_ptr, sw64, dtype=Float8E4M3FN), l_64x64_k),
                        )
                        self._gemm_16k_acc(
                            mma64_kk_a, thr64_kk, tS, sQn_k,
                            cute.make_tensor(cute.recast_ptr(sKV_nope_ptr, sw128, dtype=Float8E4M3FN), l_64x512_k),
                        )
                        self._gemm_16k_zero(
                            mma64_kk_z, mma64_kk_a, thr64_kk, tdP, sdO_k,
                            cute.make_tensor(cute.recast_ptr(sKV_nope_ptr, sw128, dtype=Float8E4M3FN), l_64x512_k),
                        )
                        with cute.arch.elect_one():
                            tcgen05.commit(mb_sdp_full)

                    cur_step = Int32(0)
                    cur_st3 = Int32(0)
                    pref_st3 = Int32(1)
                    pref_ph3 = Int32(0)

                    while has_next:
                        # 1. Finish dKV23(cur_step - 1) while WG0(cur_step) is running!
                        if cur_step > Int32(0):
                            prev_p = (cur_step - Int32(1)) & Int32(1)
                            cute.arch.mbarrier_wait(mb_dkv014_empty, prev_p)
                            if need_dkv:
                                sP_prev = cute.make_tensor(cute.recast_ptr(sP_ptr + prev_p * 4096, sw64, dtype=Float8E4M3FN), l_64x64_mn)
                                sdS_dk_prev = cute.make_tensor(cute.recast_ptr(sdS_dk_ptr + prev_p * 4096, sw64, dtype=Float8E4M3FN), l_64x64_mn)
                                self._gemm_2k_zero(
                                    mma128_mm_z, mma128_mm_a, thr128_mm, tDKV_A,
                                    cute.make_tensor(cute.recast_ptr(sdO_ptr + 2 * 8192, sw128, dtype=Float8E4M3FN), l_128x64_mn),
                                    sP_prev,
                                )
                                self._gemm_2k_acc(
                                    mma128_mm_a, thr128_mm, tDKV_A,
                                    cute.make_tensor(cute.recast_ptr(sQ_nope_ptr + 2 * 8192, sw128, dtype=Float8E4M3FN), l_128x64_mn),
                                    sdS_dk_prev,
                                )
                                self._gemm_2k_zero(
                                    mma128_mm_z, mma128_mm_a, thr128_mm, tDKV_B,
                                    cute.make_tensor(cute.recast_ptr(sdO_ptr + 3 * 8192, sw128, dtype=Float8E4M3FN), l_128x64_mn),
                                    sP_prev,
                                )
                                self._gemm_2k_acc(
                                    mma128_mm_a, thr128_mm, tDKV_B,
                                    cute.make_tensor(cute.recast_ptr(sQ_nope_ptr + 3 * 8192, sw128, dtype=Float8E4M3FN), l_128x64_mn),
                                    sdS_dk_prev,
                                )
                            with cute.arch.elect_one():
                                tcgen05.commit(mb_p_ds_empty + prev_p)
                                tcgen05.commit(mb_dkv23_full)

                        # 2. LOOKAHEAD: Issue S(cur_step+1) + dP(cur_step+1) -> ONE mb_sdp_full!
                        cute.arch.mbarrier_wait(mb_topk_full + pref_st3, pref_ph3)
                        next_valid = sTileValid[pref_st3] != Int32(0)
                        cute.arch.sync_warp()
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive(mb_topk_empty + pref_st3)

                        if next_valid:
                            cute.arch.mbarrier_wait(mb_kv_full + pref_st3, pref_ph3)
                            kvn_nxt = sKV_nope_ptr + pref_st3 * 32768
                            kvp_nxt = sKV_pe_ptr + pref_st3 * 4096

                            cute.arch.mbarrier_wait(mb_sdp_empty, cur_step & Int32(1))
                            self._gemm_2k_zero(
                                mma64_kk_z, mma64_kk_a, thr64_kk, tS, sQp_k,
                                cute.make_tensor(cute.recast_ptr(kvp_nxt, sw64, dtype=Float8E4M3FN), l_64x64_k),
                            )
                            self._gemm_16k_acc(
                                mma64_kk_a, thr64_kk, tS, sQn_k,
                                cute.make_tensor(cute.recast_ptr(kvn_nxt, sw128, dtype=Float8E4M3FN), l_64x512_k),
                            )
                            self._gemm_16k_zero(
                                mma64_kk_z, mma64_kk_a, thr64_kk, tdP, sdO_k,
                                cute.make_tensor(cute.recast_ptr(kvn_nxt, sw128, dtype=Float8E4M3FN), l_64x512_k),
                            )
                            with cute.arch.elect_one():
                                tcgen05.commit(mb_sdp_full)

                            pref_st3 = pref_st3 + Int32(1)
                            if pref_st3 == Int32(3):
                                pref_st3 = Int32(0)
                                pref_ph3 = pref_ph3 ^ Int32(1)

                        # 3. Consume WG0(cur_step) -> dQ(cur_step) + fused dKV014(cur_step)!
                        st_p = cur_step & Int32(1)
                        cute.arch.mbarrier_wait(mb_p_ds_full + st_p, (cur_step >> Int32(1)) & Int32(1))
                        kvn_cur = sKV_nope_ptr + cur_st3 * 32768
                        kvp_cur = sKV_pe_ptr + cur_st3 * 4096
                        is_first_dq = cur_step == Int32(0)

                        if need_dqn or need_dqp:
                            sdS_dq_cur = cute.make_tensor(cute.recast_ptr(sdS_dq_ptr + st_p * 4096, sw64, dtype=Float8E4M3FN), l_64x64_k)
                            if need_dqp:
                                self._gemm_2k_cond(
                                    mma64_mk_z, mma64_mk_a, thr64_mk, tDQ4,
                                    cute.make_tensor(cute.recast_ptr(kvp_cur, sw64, dtype=Float8E4M3FN), l_64x64_mn),
                                    sdS_dq_cur, is_first_dq,
                                )
                            if need_dqn:
                                self._gemm_2k_cond(
                                    mma128_mk_z, mma128_mk_a, thr128_mk, tDQ0,
                                    cute.make_tensor(cute.recast_ptr(kvn_cur + 0 * 8192, sw128, dtype=Float8E4M3FN), l_128x64_mn),
                                    sdS_dq_cur, is_first_dq,
                                )
                                self._gemm_2k_cond(
                                    mma128_mk_z, mma128_mk_a, thr128_mk, tDQ1,
                                    cute.make_tensor(cute.recast_ptr(kvn_cur + 1 * 8192, sw128, dtype=Float8E4M3FN), l_128x64_mn),
                                    sdS_dq_cur, is_first_dq,
                                )
                                self._gemm_2k_cond(
                                    mma128_mk_z, mma128_mk_a, thr128_mk, tDQ2,
                                    cute.make_tensor(cute.recast_ptr(kvn_cur + 2 * 8192, sw128, dtype=Float8E4M3FN), l_128x64_mn),
                                    sdS_dq_cur, is_first_dq,
                                )
                                self._gemm_2k_cond(
                                    mma128_mk_z, mma128_mk_a, thr128_mk, tDQ3,
                                    cute.make_tensor(cute.recast_ptr(kvn_cur + 3 * 8192, sw128, dtype=Float8E4M3FN), l_128x64_mn),
                                    sdS_dq_cur, is_first_dq,
                                )
                        with cute.arch.elect_one():
                            tcgen05.commit(mb_kv_empty + cur_st3)
                            tcgen05.commit(mb_dq_step_done)

                        if cur_step > Int32(0):
                            cute.arch.mbarrier_wait(mb_dkv23_empty, (cur_step - Int32(1)) & Int32(1))
                        if need_dkv:
                            sP_cur = cute.make_tensor(cute.recast_ptr(sP_ptr + st_p * 4096, sw64, dtype=Float8E4M3FN), l_64x64_mn)
                            sdS_dk_cur = cute.make_tensor(cute.recast_ptr(sdS_dk_ptr + st_p * 4096, sw64, dtype=Float8E4M3FN), l_64x64_mn)
                            self._gemm_2k_zero(
                                mma128_mm_z, mma128_mm_a, thr128_mm, tDKV_A,
                                cute.make_tensor(cute.recast_ptr(sdO_ptr + 0 * 8192, sw128, dtype=Float8E4M3FN), l_128x64_mn),
                                sP_cur,
                            )
                            self._gemm_2k_acc(
                                mma128_mm_a, thr128_mm, tDKV_A,
                                cute.make_tensor(cute.recast_ptr(sQ_nope_ptr + 0 * 8192, sw128, dtype=Float8E4M3FN), l_128x64_mn),
                                sdS_dk_cur,
                            )
                            self._gemm_2k_zero(
                                mma128_mm_z, mma128_mm_a, thr128_mm, tDKV_B,
                                cute.make_tensor(cute.recast_ptr(sdO_ptr + 1 * 8192, sw128, dtype=Float8E4M3FN), l_128x64_mn),
                                sP_cur,
                            )
                            self._gemm_2k_acc(
                                mma128_mm_a, thr128_mm, tDKV_B,
                                cute.make_tensor(cute.recast_ptr(sQ_nope_ptr + 1 * 8192, sw128, dtype=Float8E4M3FN), l_128x64_mn),
                                sdS_dk_cur,
                            )
                            self._gemm_2k_zero(mma64_mm_z, mma64_mm_a, thr64_mm, tDKV4, sQp_mn, sdS_dk_cur)
                        with cute.arch.elect_one():
                            tcgen05.commit(mb_dkv014_full)

                        has_next = next_valid
                        cur_step = cur_step + Int32(1)
                        cur_st3 = cur_st3 + Int32(1)
                        if cur_st3 == Int32(3):
                            cur_st3 = Int32(0)

                    if cur_step > Int32(0):
                        last_p = (cur_step - Int32(1)) & Int32(1)
                        cute.arch.mbarrier_wait(mb_dkv014_empty, last_p)
                        if need_dkv:
                            sP_last = cute.make_tensor(cute.recast_ptr(sP_ptr + last_p * 4096, sw64, dtype=Float8E4M3FN), l_64x64_mn)
                            sdS_dk_last = cute.make_tensor(cute.recast_ptr(sdS_dk_ptr + last_p * 4096, sw64, dtype=Float8E4M3FN), l_64x64_mn)
                            self._gemm_2k_zero(
                                mma128_mm_z, mma128_mm_a, thr128_mm, tDKV_A,
                                cute.make_tensor(cute.recast_ptr(sdO_ptr + 2 * 8192, sw128, dtype=Float8E4M3FN), l_128x64_mn),
                                sP_last,
                            )
                            self._gemm_2k_acc(
                                mma128_mm_a, thr128_mm, tDKV_A,
                                cute.make_tensor(cute.recast_ptr(sQ_nope_ptr + 2 * 8192, sw128, dtype=Float8E4M3FN), l_128x64_mn),
                                sdS_dk_last,
                            )
                            self._gemm_2k_zero(
                                mma128_mm_z, mma128_mm_a, thr128_mm, tDKV_B,
                                cute.make_tensor(cute.recast_ptr(sdO_ptr + 3 * 8192, sw128, dtype=Float8E4M3FN), l_128x64_mn),
                                sP_last,
                            )
                            self._gemm_2k_acc(
                                mma128_mm_a, thr128_mm, tDKV_B,
                                cute.make_tensor(cute.recast_ptr(sQ_nope_ptr + 3 * 8192, sw128, dtype=Float8E4M3FN), l_128x64_mn),
                                sdS_dk_last,
                            )
                        with cute.arch.elect_one():
                            tcgen05.commit(mb_dkv23_full)

                    with cute.arch.elect_one():
                        tcgen05.commit(mb_dq_done)
                    tmem.relinquish_alloc_permit()
                    tmem_free_bar.arrive_and_wait()
                    tmem.free(tmem.retrieve_ptr(self.acc_dtype))

                elif warp_idx >= Int32(14):
                    desc128 = copy_utils.get_tma_desc_addr(tma_kv128)
                    desc64 = copy_utils.get_tma_desc_addr(tma_kv64)
                    lw = warp_idx - Int32(14)
                    g_start = lw * Int32(8)
                    row_off = lw * Int32(32)
                    topk_tok_base = Int64(mTopK.iterator.toint()) + tok64 * topk_stride_t * Int64(4)
                    sk_base = Int64(mSk.iterator.toint())
                    doc_k_start = sDocMeta[0]
                    doc_k_len = sDocMeta[1]
                    num_tiles = (k_top + Int32(63)) >> Int32(6)

                    step = Int32(0)
                    st3 = Int32(0)
                    ph3 = Int32(0)
                    for t in cutlass.range(num_tiles, unroll=1):
                        my_row = Int32(-1)
                        slot = t * Int32(64) + row_off + lane_idx
                        if slot < k_top:
                            raw = ld_global_s32(topk_tok_base + Int64(slot) * Int64(4))
                            if raw >= Int32(0) and raw < doc_k_len:
                                g_idx = doc_k_start + raw
                                if g_idx >= Int32(0) and g_idx < t_kv:
                                    my_row = g_idx
                        ballot = cute.arch.vote_ballot_sync(my_row >= Int32(0))
                        if lane_idx == Int32(0):
                            sWarpAny[lw] = Int32(1) if ballot != Uint32(0) else Int32(0)
                        tma_bar.arrive_and_wait()
                        tile_active = (sWarpAny[0] | sWarpAny[1]) != Int32(0)

                        if tile_active:
                            my_sk = ld_global_f32(sk_base + Int64(my_row) * Int64(4)) if my_row >= Int32(0) else Float32(0.0)
                            if step >= Int32(3):
                                cute.arch.mbarrier_wait(mb_topk_empty + st3, ph3 ^ Int32(1))
                            sTopk[st3, row_off + lane_idx] = my_row
                            sKScale[st3, row_off + lane_idx] = my_sk
                            if lane_idx == Int32(0):
                                sValidMask[st3, lw] = ballot
                                if lw == Int32(0):
                                    sTileValid[st3] = Int32(1)
                            cute.arch.sync_warp()
                            with cute.arch.elect_one():
                                cute.arch.mbarrier_arrive(mb_topk_full + st3)

                            if step >= Int32(3):
                                cute.arch.mbarrier_wait(mb_kv_empty + st3, ph3 ^ Int32(1))
                            with cute.arch.elect_one():
                                cute.arch.mbarrier_arrive_and_expect_tx(mb_kv_full + st3, (64 * 576) // 2)
                            kvn_stage = sKV_nope_ptr + st3 * 32768
                            kvp_stage = sKV_pe_ptr + st3 * 4096
                            for gl in cutlass.range_constexpr(8):
                                r0 = cute.arch.shuffle_sync(my_row, gl * 4 + 0)
                                r1 = cute.arch.shuffle_sync(my_row, gl * 4 + 1)
                                r2 = cute.arch.shuffle_sync(my_row, gl * 4 + 2)
                                r3 = cute.arch.shuffle_sync(my_row, gl * 4 + 3)
                                g4 = g_start + Int32(gl)
                                with cute.arch.elect_one():
                                    rows4 = [r0, r1, r2, r3]
                                    copy_utils.tma_gather4_load(desc64, kvp_stage + g4 * 256, mb_kv_full + st3, Int32(512), rows4)
                                    for k_sub in cutlass.range_constexpr(4):
                                        copy_utils.tma_gather4_load(
                                            desc128,
                                            kvn_stage + k_sub * 8192 + g4 * 512,
                                            mb_kv_full + st3,
                                            Int32(k_sub * 128),
                                            rows4,
                                        )
                            step = step + Int32(1)
                            st3 = st3 + Int32(1)
                            if st3 == Int32(3):
                                st3 = Int32(0)
                                ph3 = ph3 ^ Int32(1)

                    if step >= Int32(3):
                        cute.arch.mbarrier_wait(mb_topk_empty + st3, ph3 ^ Int32(1))
                    if lw == Int32(0) and lane_idx == Int32(0):
                        sTileValid[st3] = Int32(0)
                    cute.arch.sync_warp()
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive(mb_topk_full + st3)
                    tmem_free_bar.arrive_and_wait()
                else:
                    tmem_free_bar.arrive_and_wait()

    class _Glm5SparseMlaFp8RecompSm100:
        """4-WG (512T) BN=64 SM100 tcgen05 Pure-FP8 Sparse MLA Forward (grad-ckpt recompute only).

        Used exclusively during ``torch.utils.checkpoint`` Pass-2 recomputation inside
        :class:`_Glm5SparseMlaAutogradFn` (Pass-1 forward stays 100% 0-ULP BF16).
        Halves KV TMA gather4 traffic (``576 * 1B`` FP8 E4M3) and uses FP8 ``tcgen05``
        tensor cores while handing the already-quantized ``(kv_fp8, kv_scale)`` to
        :class:`_Glm5SparseMlaBwdSm100`:

        * Prologue preloads ``sTopK[2048]`` (coalesced ``v4`` when 16B-aligned), quantizes ``Q``
          per-head across all 16 warps, and compacts active non-empty ``BN=64`` tiles.
        * WG0 (warps 0..3): Branchless ``FFMA2`` invalid-key masking (``sKMask = 0.0 / -1e32``),
          ``pmax``-free dynamic E4M3 ``P`` scaling driven by ``tile_sk_max``, zero-spill
          register footprint (``REG:128, STACK:0, LOCAL:0``), plus slabs ``0..1`` of O epilogue.
        * WG1 (warps 4..7): Event-driven lazy TMEM ``O`` rescale (sleeps on ``>99%`` of tiles)
          plus slabs ``2..3`` of parallel 2-WG O epilogue.
        * WG2 (warps 8..11): 4-warp TMA ``gather4`` streaming into 4-stage ``sKV`` (``144 KiB``).
        * WG3 (warps 12..15): Warp 12 MMA (``64x64`` QK + ``4x 128x64`` zero-copy PV);
          Warps 13..14 async ``mSk`` / ``sKMask`` / ``tile_sk_max`` prefetcher (off TMA path).
        """

        def __init__(self) -> None:
            self.dtype = Float8E4M3FN
            self.acc_dtype = Float32
            self.threads_per_cta = 512
            self.kv_stages = 4

        @cute.jit
        def _gemm_2k_zero(self, mma_z: Any, mma_a: Any, thr: Any, tAcc: Any, sA: Any, sB: Any) -> None:
            tCrA = mma_a.make_fragment_A(thr.partition_A(sA))
            tCrB = mma_a.make_fragment_B(thr.partition_B(sB))
            cute.gemm(mma_z, tAcc, tCrA[None, None, 0], tCrB[None, None, 0], tAcc)
            cute.gemm(mma_a, tAcc, tCrA[None, None, 1], tCrB[None, None, 1], tAcc)

        @cute.jit
        def _gemm_2k_acc(self, mma_a: Any, thr: Any, tAcc: Any, sA: Any, sB: Any) -> None:
            tCrA = mma_a.make_fragment_A(thr.partition_A(sA))
            tCrB = mma_a.make_fragment_B(thr.partition_B(sB))
            cute.gemm(mma_a, tAcc, tCrA[None, None, 0], tCrB[None, None, 0], tAcc)
            cute.gemm(mma_a, tAcc, tCrA[None, None, 1], tCrB[None, None, 1], tAcc)

        @cute.jit
        def _gemm_16k_acc(self, mma_a: Any, thr: Any, tAcc: Any, sA: Any, sB: Any) -> None:
            tCrA = mma_a.make_fragment_A(thr.partition_A(sA))
            tCrB = mma_a.make_fragment_B(thr.partition_B(sB))
            for kb in cutlass.range(0, 16, unroll=2):
                cute.gemm(mma_a, tAcc, tCrA[None, None, kb], tCrB[None, None, kb], tAcc)

        @cute.jit
        def __call__(
            self,
            mQn: cute.Tensor,
            mQp: cute.Tensor,
            mKV8: cute.Tensor,
            mSk: cute.Tensor,
            mTopK: cute.Tensor,
            mCuQ: cute.Tensor,
            mCuK: cute.Tensor,
            mOut: cute.Tensor,
            mLse: cute.Tensor,
            t_q: Int32,
            t_kv: Int32,
            num_heads: Int32,
            k_top: Int32,
            num_docs: Int32,
            has_varlen: Int32,
            return_lse: Int32,
            scale_log2: Float32,
            qn_stride_t: Int64,
            qn_stride_h: Int64,
            qp_stride_t: Int64,
            qp_stride_h: Int64,
            topk_stride_t: Int64,
            out_stride_t: Int64,
            out_stride_h: Int64,
            lse_stride_t: Int64,
            lse_stride_h: Int64,
            stream: Any,
        ) -> None:
            tma_op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
            sw128 = tcgen05.make_smem_layout_atom(tcgen05.SmemLayoutAtomKind.K_SW128, self.dtype).inner
            sw64 = tcgen05.make_smem_layout_atom(tcgen05.SmemLayoutAtomKind.K_SW64, self.dtype).inner
            tma_kv128, _ = cpasync.make_tiled_tma_atom(
                tma_op,
                mKV8,
                cute.make_composed_layout(sw128, 0, cute.make_layout((1, 128), stride=(128, 1))),
                (1, 128),
            )
            tma_kv64, _ = cpasync.make_tiled_tma_atom(
                tma_op,
                mKV8,
                cute.make_composed_layout(sw64, 0, cute.make_layout((1, 64), stride=(64, 1))),
                (1, 64),
            )
            mma64_kk_z = sm100_utils.make_trivial_tiled_mma(
                self.dtype, self.dtype, OperandMajorMode.K, OperandMajorMode.K, self.acc_dtype, tcgen05.CtaGroup.ONE, (64, 64)
            )
            mma64_kk_a = sm100_utils.make_trivial_tiled_mma(
                self.dtype, self.dtype, OperandMajorMode.K, OperandMajorMode.K, self.acc_dtype, tcgen05.CtaGroup.ONE, (64, 64)
            )
            mma64_kk_z.set(tcgen05.Field.ACCUMULATE, False)
            mma64_kk_a.set(tcgen05.Field.ACCUMULATE, True)
            mma128_mk_z = sm100_utils.make_trivial_tiled_mma(
                self.dtype, self.dtype, OperandMajorMode.MN, OperandMajorMode.K, self.acc_dtype, tcgen05.CtaGroup.ONE, (128, 64)
            )
            mma128_mk_a = sm100_utils.make_trivial_tiled_mma(
                self.dtype, self.dtype, OperandMajorMode.MN, OperandMajorMode.K, self.acc_dtype, tcgen05.CtaGroup.ONE, (128, 64)
            )
            mma128_mk_z.set(tcgen05.Field.ACCUMULATE, False)
            mma128_mk_a.set(tcgen05.Field.ACCUMULATE, True)
            mma_ld16 = sm100_utils.make_trivial_tiled_mma(
                self.dtype, self.dtype, OperandMajorMode.MN, OperandMajorMode.K, self.acc_dtype, tcgen05.CtaGroup.ONE, (128, 16)
            )

            @cute.struct
            class SharedStorage:
                sQ_nope: cute.struct.Align[cute.struct.MemRange[self.dtype, 4 * 64 * 128], 1024]
                sQ_pe: cute.struct.Align[cute.struct.MemRange[self.dtype, 64 * 64], 1024]
                sKV_nope: cute.struct.Align[cute.struct.MemRange[self.dtype, self.kv_stages * 4 * 64 * 128], 1024]
                sKV_pe: cute.struct.Align[cute.struct.MemRange[self.dtype, self.kv_stages * 64 * 64], 1024]
                sP: cute.struct.Align[cute.struct.MemRange[self.dtype, 2 * 64 * 64], 1024]
                sTopK: cute.struct.Align[cute.struct.MemRange[Int32, 2048], 128]
                mb_meta_full: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, self.kv_stages], 8]
                mb_meta_empty: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, self.kv_stages], 8]
                mb_kv_full: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, self.kv_stages], 8]
                mb_kv_empty: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, self.kv_stages], 8]
                mb_s_full: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 2], 8]
                mb_s_empty: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 2], 8]
                mb_p_full: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 2], 8]
                mb_p_empty: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 2], 8]
                mb_pv_done: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 1], 8]
                mb_r_wake: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 1], 8]
                mb_r_done: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 1], 8]
                sKScale: cute.struct.Align[cute.struct.MemRange[Float32, self.kv_stages * 64], 16]
                sKMask: cute.struct.Align[cute.struct.MemRange[Float32, self.kv_stages * 64], 16]
                sTileSkMax: cute.struct.Align[cute.struct.MemRange[Float32, self.kv_stages * 2], 16]
                sActiveTiles: cute.struct.Align[cute.struct.MemRange[Int32, 32], 16]
                sTileHasValid: cute.struct.Align[cute.struct.MemRange[Int32, 32], 16]
                sDocMeta: cute.struct.Align[cute.struct.MemRange[Int32, 4], 16]
                sQScaleLog2: cute.struct.Align[cute.struct.MemRange[Float32, 64], 16]
                sAlpha: cute.struct.Align[cute.struct.MemRange[Float32, 64], 16]
                sNeedRescale: cute.struct.Align[cute.struct.MemRange[Int32, 4], 16]
                sRescaleCmd: cute.struct.Align[cute.struct.MemRange[Int32, 4], 16]
                sRescaleStepFlag: cute.struct.Align[cute.struct.MemRange[Int32, 2], 16]
                sFinalScale: cute.struct.Align[cute.struct.MemRange[Float32, 64], 16]
                tmem_holding_buf: cute.struct.Align[cute.struct.MemRange[Int32, 1], 4]

            assert SharedStorage.size_in_bytes() <= 226 * 1024, (
                f"SMEM overflow: {SharedStorage.size_in_bytes()}"
            )
            self.ss = SharedStorage
            self.kernel(
                mma64_kk_z,
                mma64_kk_a,
                mma128_mk_z,
                mma128_mk_a,
                mma_ld16,
                sw128,
                sw64,
                tma_kv128,
                tma_kv64,
                mQn,
                mQp,
                mKV8,
                mSk,
                mTopK,
                mCuQ,
                mCuK,
                mOut,
                mLse,
                t_q,
                t_kv,
                num_heads,
                k_top,
                num_docs,
                has_varlen,
                return_lse,
                scale_log2,
                qn_stride_t,
                qn_stride_h,
                qp_stride_t,
                qp_stride_h,
                topk_stride_t,
                out_stride_t,
                out_stride_h,
                lse_stride_t,
                lse_stride_h,
            ).launch(
                grid=(t_q, 1, 1),
                block=(self.threads_per_cta, 1, 1),
                stream=stream,
                min_blocks_per_mp=1,
            )

        @cute.kernel
        def kernel(
            self,
            mma64_kk_z: Any,
            mma64_kk_a: Any,
            mma128_mk_z: Any,
            mma128_mk_a: Any,
            mma_ld16: Any,
            sw128: Any,
            sw64: Any,
            tma_kv128: Any,
            tma_kv64: Any,
            mQn: cute.Tensor,
            mQp: cute.Tensor,
            mKV8: cute.Tensor,
            mSk: cute.Tensor,
            mTopK: cute.Tensor,
            mCuQ: cute.Tensor,
            mCuK: cute.Tensor,
            mOut: cute.Tensor,
            mLse: cute.Tensor,
            t_q: Int32,
            t_kv: Int32,
            num_heads: Int32,
            k_top: Int32,
            num_docs: Int32,
            has_varlen: Int32,
            return_lse: Int32,
            scale_log2: Float32,
            qn_stride_t: Int64,
            qn_stride_h: Int64,
            qp_stride_t: Int64,
            qp_stride_h: Int64,
            topk_stride_t: Int64,
            out_stride_t: Int64,
            out_stride_h: Int64,
            lse_stride_t: Int64,
            lse_stride_h: Int64,
        ) -> None:
            bidx, _, _ = cute.arch.block_idx()
            tidx, _, _ = cute.arch.thread_idx()
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            lane_idx = tidx & Int32(31)
            tok = (t_q - Int32(1)) - bidx
            tok64 = Int64(tok)

            if warp_idx == Int32(8):
                cpasync.prefetch_descriptor(tma_kv128)
                cpasync.prefetch_descriptor(tma_kv64)

            smem = cutlass.utils.SmemAllocator()
            st = smem.allocate(self.ss)
            sQ_nope_ptr = st.sQ_nope.data_ptr()
            sQ_pe_ptr = st.sQ_pe.data_ptr()
            sKV_nope_ptr = st.sKV_nope.data_ptr()
            sKV_pe_ptr = st.sKV_pe.data_ptr()
            sP_ptr = st.sP.data_ptr()
            sQn_u32 = Uint32(sQ_nope_ptr.toint())
            sQp_u32 = Uint32(sQ_pe_ptr.toint())
            sKV_nope_u32 = Uint32(sKV_nope_ptr.toint())
            sP_u32 = Uint32(sP_ptr.toint())
            sTopK = st.sTopK.get_tensor(cute.make_layout((2048,)))
            sTopK_u32 = Uint32(st.sTopK.data_ptr().toint())
            sKScale = st.sKScale.get_tensor(cute.make_layout((self.kv_stages, 64), stride=(64, 1)))
            sKMask = st.sKMask.get_tensor(cute.make_layout((self.kv_stages, 64), stride=(64, 1)))
            sTileSkMax = st.sTileSkMax.get_tensor(cute.make_layout((self.kv_stages, 2), stride=(2, 1)))
            sActiveTiles = st.sActiveTiles.get_tensor(cute.make_layout((32,)))
            sTileHasValid = st.sTileHasValid.get_tensor(cute.make_layout((32,)))
            sDocMeta = st.sDocMeta.get_tensor(cute.make_layout((4,)))
            sQScaleLog2 = st.sQScaleLog2.get_tensor(cute.make_layout((64,)))
            sAlpha = st.sAlpha.get_tensor(cute.make_layout((64,)))
            sNeedRescale = st.sNeedRescale.get_tensor(cute.make_layout((4,)))
            sRescaleCmd = st.sRescaleCmd.get_tensor(cute.make_layout((4,)))
            sRescaleStepFlag = st.sRescaleStepFlag.get_tensor(cute.make_layout((2,)))
            sFinalScale = st.sFinalScale.get_tensor(cute.make_layout((64,)))

            mb_meta_full = st.mb_meta_full.data_ptr()
            mb_meta_empty = st.mb_meta_empty.data_ptr()
            mb_kv_full = st.mb_kv_full.data_ptr()
            mb_kv_empty = st.mb_kv_empty.data_ptr()
            mb_s_full = st.mb_s_full.data_ptr()
            mb_s_empty = st.mb_s_empty.data_ptr()
            mb_p_full = st.mb_p_full.data_ptr()
            mb_p_empty = st.mb_p_empty.data_ptr()
            mb_pv_done = st.mb_pv_done.data_ptr()
            mb_r_wake = st.mb_r_wake.data_ptr()
            mb_r_done = st.mb_r_done.data_ptr()

            tmem_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=288)
            wg0_bar = pipeline.NamedBarrier(barrier_id=2, num_threads=128)
            wg1_bar = pipeline.NamedBarrier(barrier_id=3, num_threads=128)
            tmem_free_bar = pipeline.NamedBarrier(barrier_id=4, num_threads=512)
            tmem = cutlass.utils.TmemAllocator(
                st.tmem_holding_buf.data_ptr(), barrier_for_retrieve=tmem_bar, allocator_warp_id=12
            )
            tmem.allocate(512)

            if tidx == Int32(0):
                for s_i in cutlass.range_constexpr(self.kv_stages):
                    cute.arch.mbarrier_init(mb_meta_full + s_i, 2)
                    cute.arch.mbarrier_init(mb_meta_empty + s_i, 4)
                    cute.arch.mbarrier_init(mb_kv_full + s_i, 4)
                    cute.arch.mbarrier_init(mb_kv_empty + s_i, 1)
                for s_i in cutlass.range_constexpr(2):
                    cute.arch.mbarrier_init(mb_s_full + s_i, 1)
                    cute.arch.mbarrier_init(mb_s_empty + s_i, 4)
                    cute.arch.mbarrier_init(mb_p_full + s_i, 4)
                    cute.arch.mbarrier_init(mb_p_empty + s_i, 1)
                cute.arch.mbarrier_init(mb_pv_done, 1)
                cute.arch.mbarrier_init(mb_r_wake, 4)
                cute.arch.mbarrier_init(mb_r_done, 4)
                if has_varlen != Int32(0):
                    if num_docs > Int32(0):
                        total_valid_q = mCuQ[num_docs]
                        if tok < total_valid_q:
                            lo = Int32(0)
                            hi = num_docs - Int32(1)
                            while lo < hi:
                                mid = (lo + hi + Int32(1)) >> Int32(1)
                                if mCuQ[mid] <= tok:
                                    lo = mid
                                else:
                                    hi = mid - Int32(1)
                            dk_s = mCuK[lo]
                            dk_e = mCuK[lo + Int32(1)]
                            if dk_s < Int32(0):
                                dk_s = Int32(0)
                            if dk_e > t_kv:
                                dk_e = t_kv
                            dk_l = dk_e - dk_s
                            if dk_l < Int32(0):
                                dk_l = Int32(0)
                            sDocMeta[0] = dk_s
                            sDocMeta[1] = dk_l
                        else:
                            sDocMeta[0] = Int32(0)
                            sDocMeta[1] = Int32(0)
                    else:
                        sDocMeta[0] = Int32(0)
                        sDocMeta[1] = Int32(0)
                else:
                    sDocMeta[0] = Int32(0)
                    sDocMeta[1] = t_kv

            # Preload <=2048 topk indices into sTopK (v4 when 16B-aligned, scalar otherwise for +1 k_top)
            topk_tok_base = Int64(mTopK.iterator.toint()) + tok64 * topk_stride_t * Int64(4)
            idx4 = tidx * Int32(4)
            if ((topk_tok_base & Int64(15)) == Int64(0)) and (idx4 + Int32(3) < k_top):
                v0, v1, v2, v3 = ld_global_cs_v4_u32(topk_tok_base + Int64(idx4) * Int64(4))
                _st_shared_v4_u32(sTopK_u32 + Uint32(idx4 * Int32(4)), v0, v1, v2, v3)
            else:
                for kr in cutlass.range_constexpr(4):
                    sr = idx4 + Int32(kr)
                    sTopK[sr] = (
                        ld_global_s32(topk_tok_base + Int64(sr) * Int64(4))
                        if sr < k_top
                        else Int32(-1)
                    )

            # All 16 warps quantize Q in parallel (4 heads/warp)
            z0 = Uint32(0)
            qn_tok_base = Int64(mQn.iterator.toint()) + tok64 * qn_stride_t * Int64(2)
            qp_tok_base = Int64(mQp.iterator.toint()) + tok64 * qp_stride_t * Int64(2)
            slab_q = lane_idx >> Int32(3)
            col16 = lane_idx & Int32(7)
            inv_448 = Float32(1.0 / 448.0)
            min_amax = Float32(1e-12)
            for r in cutlass.range_constexpr(4):
                h = warp_idx + Int32(r * 16)
                h64 = Int64(h)
                sw_h = (col16 ^ (h & Int32(7))) * Int32(16)
                if h < num_heads:
                    qn_h_ptr = qn_tok_base + h64 * qn_stride_h * Int64(2) + Int64(lane_idx) * Int64(32)
                    q0, q1, q2, q3 = ld_global_cs_v4_u32(qn_h_ptr)
                    q4, q5, q6, q7 = ld_global_cs_v4_u32(qn_h_ptr + Int64(16))
                    p0, p1, p2, p3 = z0, z0, z0, z0
                    p4, p5, p6, p7 = z0, z0, z0, z0
                    if lane_idx < Int32(4):
                        qp_h_ptr = qp_tok_base + h64 * qp_stride_h * Int64(2) + Int64(lane_idx) * Int64(32)
                        p0, p1, p2, p3 = ld_global_cs_v4_u32(qp_h_ptr)
                        p4, p5, p6, p7 = ld_global_cs_v4_u32(qp_h_ptr + Int64(16))
                    mq_bf = _bf16x16_max_bf16x2(q0, q1, q2, q3, q4, q5, q6, q7, z0)
                    if lane_idx < Int32(4):
                        mq_bf = _bf16x16_max_bf16x2(p0, p1, p2, p3, p4, p5, p6, p7, mq_bf)
                    amax_q = _max_f32(_warp_redux_max_f32(_bf16x2_to_max_f32(mq_bf)), min_amax)
                    sq = amax_q * inv_448
                    inv_sq = _rcp_rn(sq)
                    qe0, qe1 = _quant8_bf16x2_with_inv_scale(q0, q1, q2, q3, inv_sq)
                    qe2, qe3 = _quant8_bf16x2_with_inv_scale(q4, q5, q6, q7, inv_sq)
                    _st_shared_v4_u32(
                        sQn_u32 + Uint32(slab_q * Int32(8192) + h * Int32(128) + sw_h),
                        qe0,
                        qe1,
                        qe2,
                        qe3,
                    )
                    if lane_idx < Int32(4):
                        pe0, pe1 = _quant8_bf16x2_with_inv_scale(p0, p1, p2, p3, inv_sq)
                        pe2, pe3 = _quant8_bf16x2_with_inv_scale(p4, p5, p6, p7, inv_sq)
                        sw_p = (lane_idx ^ ((h >> Int32(1)) & Int32(3))) * Int32(16)
                        _st_shared_v4_u32(sQp_u32 + Uint32(h * Int32(64) + sw_p), pe0, pe1, pe2, pe3)
                    if lane_idx == Int32(0):
                        sQScaleLog2[h] = sq * scale_log2
                else:
                    _st_shared_v4_u32(
                        sQn_u32 + Uint32(slab_q * Int32(8192) + h * Int32(128) + sw_h),
                        z0,
                        z0,
                        z0,
                        z0,
                    )
                    if lane_idx < Int32(4):
                        sw_p = (lane_idx ^ ((h >> Int32(1)) & Int32(3))) * Int32(16)
                        _st_shared_v4_u32(sQp_u32 + Uint32(h * Int32(64) + sw_p), z0, z0, z0, z0)
                    if lane_idx == Int32(0):
                        sQScaleLog2[h] = Float32(0.0)

            cute.arch.mbarrier_init_fence()
            cute.arch.fence_proxy("async.shared", space="cta")
            cute.arch.barrier()

            doc_k_start = sDocMeta[0]
            doc_k_len = sDocMeta[1]
            num_tiles = (k_top + Int32(63)) >> Int32(6)
            for rep in cutlass.range_constexpr(2):
                t_id = warp_idx + Int32(rep * 16)
                if t_id < Int32(32):
                    s0 = t_id * Int32(64) + lane_idx
                    s1 = s0 + Int32(32)
                    r0 = sTopK[s0]
                    r1 = sTopK[s1]
                    g0 = Int32(-1)
                    g1 = Int32(-1)
                    if s0 < k_top and r0 >= Int32(0) and r0 < doc_k_len:
                        cand0 = doc_k_start + r0
                        if cand0 >= Int32(0) and cand0 < t_kv:
                            g0 = cand0
                    if s1 < k_top and r1 >= Int32(0) and r1 < doc_k_len:
                        cand1 = doc_k_start + r1
                        if cand1 >= Int32(0) and cand1 < t_kv:
                            g1 = cand1
                    sTopK[s0] = g0
                    sTopK[s1] = g1
                    any_t = cute.arch.vote_any_sync((g0 >= Int32(0)) or (g1 >= Int32(0)))
                    if lane_idx == Int32(0):
                        sTileHasValid[t_id] = Int32(1) if any_t else Int32(0)
            cute.arch.barrier()

            if warp_idx == Int32(0):
                has_t = sTileHasValid[lane_idx] if lane_idx < num_tiles else Int32(0)
                bm_act = Uint32(cute.arch.vote_ballot_sync(has_t != Int32(0)))
                if lane_idx == Int32(0):
                    n_act = Int32(0)
                    for ti in cutlass.range_constexpr(32):
                        if ((bm_act >> Uint32(ti)) & Uint32(1)) != Uint32(0):
                            sActiveTiles[n_act] = Int32(ti)
                            n_act = n_act + Int32(1)
                    sDocMeta[2] = n_act
            cute.arch.barrier()
            n_active = sDocMeta[2]

            # WG0 (warps 0..3): Branchless, pmax-free Softmax + Epilogue slabs 0..1
            if warp_idx < Int32(4):
                tmem.wait_for_alloc()
                tmem_base = tmem.retrieve_ptr(self.acc_dtype)
                acc64_l = mma64_kk_a.make_fragment_C(mma64_kk_a.partition_shape_C((64, 64))).layout
                tS0 = cute.make_tensor(tmem_base + 256, acc64_l)[((None, None), 0, 0)]
                tS1 = cute.make_tensor(tmem_base + 320, acc64_l)[((None, None), 0, 0)]
                tiled_t2r_S = tcgen05.make_tmem_copy(
                    cute.make_copy_atom(tcgen05.copy.Ld16x256bOp(tcgen05.copy.Repetition(8)), Float32),
                    tS0,
                )
                thr_t2r_S = tiled_t2r_S.get_slice(tidx)
                tTR_tS0 = thr_t2r_S.partition_S(tS0)
                tTR_tS1 = thr_t2r_S.partition_S(tS1)
                rS = cute.make_rmem_tensor(
                    thr_t2r_S.partition_D(cute.make_identity_tensor((64, 64))).shape, Float32
                )

                r_lane = lane_idx >> Int32(2)
                g_lane = lane_idx & Int32(3)
                h0 = warp_idx * Int32(16) + r_lane
                h1 = h0 + Int32(8)
                is_odd_g = (g_lane & Int32(1)) != Int32(0)
                g_pair = g_lane >> Int32(1)
                h_wr = h1 if is_odd_g else h0
                h_sw = (h_wr >> Int32(1)) & Int32(3)
                h_wr_base = h_wr * Int32(64)
                sq_log2_h0 = sQScaleLog2[h0]
                sq_log2_h1 = sQScaleLog2[h1]
                sq0_2 = (sq_log2_h0, sq_log2_h0)
                sq1_2 = (sq_log2_h1, sq_log2_h1)
                neg_inf = Float32(-float("inf"))
                zero_f = Float32(0.0)
                one_f = Float32(1.0)
                lazy_thresh = Float32(_LAZY_RESCALE_LOG2)
                inv_h = Float32(1.0 / 6.0)
                min_sc = Float32(1e-20)
                m_h0 = neg_inf
                m_h1 = neg_inf
                l_h0 = zero_f
                l_h1 = zero_f
                osc_h0 = one_f
                osc_h1 = one_f
                inv_osc0 = one_f
                inv_osc1 = one_f
                r_seq = Int32(0)

                for step in cutlass.range(n_active, unroll=1):
                    st4 = step & Int32(3)
                    ph4 = (step >> Int32(2)) & Int32(1)
                    st2 = step & Int32(1)
                    ph2 = (step >> Int32(1)) & Int32(1)

                    cute.arch.mbarrier_wait(mb_meta_full + st4, ph4)
                    tile_sk_max = _max_f32(sTileSkMax[st4, 0], sTileSkMax[st4, 1])
                    cute.arch.mbarrier_wait(mb_s_full + st2, ph2)
                    if st2 == Int32(0):
                        cute.copy(tiled_t2r_S, tTR_tS0, rS)
                    else:
                        cute.copy(tiled_t2r_S, tTR_tS1, rS)
                    cute.arch.fence_view_async_tmem_load()
                    cute.arch.sync_warp()
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive(mb_s_empty + st2)

                    umax0 = neg_inf
                    umax1 = neg_inf
                    for kb in cutlass.range_constexpr(8):
                        kv_e = Int32(kb * 8) + g_lane * Int32(2)
                        sk0 = sKScale[st4, kv_e]
                        sk1 = sKScale[st4, kv_e + Int32(1)]
                        bm0 = sKMask[st4, kv_e]
                        bm1 = sKMask[st4, kv_e + Int32(1)]
                        b = kb * 4
                        u0, u1 = cute.arch.fma_packed_f32x2((rS[b + 0], rS[b + 1]), (sk0, sk1), (bm0, bm1))
                        u2, u3 = cute.arch.fma_packed_f32x2((rS[b + 2], rS[b + 3]), (sk0, sk1), (bm0, bm1))
                        rS[b + 0] = u0
                        rS[b + 1] = u1
                        rS[b + 2] = u2
                        rS[b + 3] = u3
                        umax0 = _max_f32(umax0, _max_f32(u0, u1))
                        umax1 = _max_f32(umax1, _max_f32(u2, u3))

                    umax0 = _max_f32(umax0, _shfl_bfly_f32(umax0, Int32(1)))
                    umax0 = _max_f32(umax0, _shfl_bfly_f32(umax0, Int32(2)))
                    umax1 = _max_f32(umax1, _shfl_bfly_f32(umax1, Int32(1)))
                    umax1 = _max_f32(umax1, _shfl_bfly_f32(umax1, Int32(2)))
                    tmax0 = umax0 * sq_log2_h0
                    tmax1 = umax1 * sq_log2_h1

                    m_new0 = m_h0
                    a_sm0 = one_f
                    if step == Int32(0):
                        m_new0 = tmax0
                        a_sm0 = zero_f
                    elif tmax0 > m_h0 and (tmax0 - m_h0) > lazy_thresh:
                        m_new0 = tmax0
                        a_sm0 = _ex2_ftz(m_h0 - m_new0)
                    m_new1 = m_h1
                    a_sm1 = one_f
                    if step == Int32(0):
                        m_new1 = tmax1
                        a_sm1 = zero_f
                    elif tmax1 > m_h1 and (tmax1 - m_h1) > lazy_thresh:
                        m_new1 = tmax1
                        a_sm1 = _ex2_ftz(m_h1 - m_new1)

                    if step == Int32(0):
                        osc_h0 = _max_f32(tile_sk_max * inv_h, min_sc)
                        osc_h1 = osc_h0
                        inv_osc0 = _rcp_rn(osc_h0)
                        inv_osc1 = inv_osc0
                        if tidx == Int32(0):
                            sRescaleStepFlag[st2] = Int32(0)
                    else:
                        need_r0 = (a_sm0 < one_f) or (tile_sk_max > Float32(6.5) * osc_h0)
                        need_r1 = (a_sm1 < one_f) or (tile_sk_max > Float32(6.5) * osc_h1)
                        any_w = cute.arch.vote_any_sync(need_r0 or need_r1)
                        if lane_idx == Int32(0):
                            sNeedRescale[warp_idx] = Int32(1) if any_w else Int32(0)
                        wg0_bar.arrive_and_wait()
                        any_cta_r = (
                            sNeedRescale[0] | sNeedRescale[1] | sNeedRescale[2] | sNeedRescale[3]
                        ) != Int32(0)
                        if any_cta_r:
                            if r_seq > Int32(0):
                                cute.arch.mbarrier_wait(mb_r_done, (r_seq - Int32(1)) & Int32(1))
                            a_o0 = one_f
                            a_o1 = one_f
                            if need_r0:
                                base_sc0 = osc_h0 * a_sm0
                                new_sc0 = _max_f32(_max_f32(tile_sk_max * inv_h, base_sc0), min_sc)
                                a_o0 = base_sc0 * _rcp_rn(new_sc0)
                                osc_h0 = new_sc0
                                inv_osc0 = _rcp_rn(osc_h0)
                            if need_r1:
                                base_sc1 = osc_h1 * a_sm1
                                new_sc1 = _max_f32(_max_f32(tile_sk_max * inv_h, base_sc1), min_sc)
                                a_o1 = base_sc1 * _rcp_rn(new_sc1)
                                osc_h1 = new_sc1
                                inv_osc1 = _rcp_rn(osc_h1)
                            if g_lane == Int32(0):
                                sAlpha[h0] = a_o0
                                sAlpha[h1] = a_o1
                            if tidx == Int32(0):
                                sRescaleCmd[0] = Int32(1)
                                sRescaleCmd[1] = (step - Int32(1)) & Int32(1)
                                sRescaleStepFlag[st2] = Int32(1)
                            wg0_bar.arrive_and_wait()
                            with cute.arch.elect_one():
                                cute.arch.mbarrier_arrive(mb_r_wake)
                            r_seq = r_seq + Int32(1)
                        else:
                            if tidx == Int32(0):
                                sRescaleStepFlag[st2] = Int32(0)

                    nm0_2 = (-m_new0, -m_new0)
                    nm1_2 = (-m_new1, -m_new1)
                    inv0_2 = (inv_osc0, inv_osc0)
                    inv1_2 = (inv_osc1, inv_osc1)
                    lsum0_p = (zero_f, zero_f)
                    lsum1_p = (zero_f, zero_f)
                    for kb in cutlass.range_constexpr(8):
                        kv_e = Int32(kb * 8) + g_lane * Int32(2)
                        sk0 = sKScale[st4, kv_e]
                        sk1 = sKScale[st4, kv_e + Int32(1)]
                        b = kb * 4
                        e0, e1 = cute.arch.fma_packed_f32x2((rS[b + 0], rS[b + 1]), sq0_2, nm0_2)
                        e2, e3 = cute.arch.fma_packed_f32x2((rS[b + 2], rS[b + 3]), sq1_2, nm1_2)
                        pf0 = _ex2_ftz(e0)
                        pf1 = _ex2_ftz(e1)
                        pf2 = _ex2_ftz(e2)
                        pf3 = _ex2_ftz(e3)
                        lsum0_p = cute.arch.add_packed_f32x2(lsum0_p, (pf0, pf1))
                        lsum1_p = cute.arch.add_packed_f32x2(lsum1_p, (pf2, pf3))
                        sk0_q, sk1_q = cute.arch.mul_packed_f32x2((sk0, sk1), inv0_2)
                        sk2_q, sk3_q = cute.arch.mul_packed_f32x2((sk0, sk1), inv1_2)
                        ps0, ps1 = cute.arch.mul_packed_f32x2((pf0, pf1), (sk0_q, sk1_q))
                        ps2, ps3 = cute.arch.mul_packed_f32x2((pf2, pf3), (sk2_q, sk3_q))
                        rS[b + 0] = ps0
                        rS[b + 1] = ps1
                        rS[b + 2] = ps2
                        rS[b + 3] = ps3

                    cute.arch.sync_warp()
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive(mb_meta_empty + st4)

                    lsum0 = lsum0_p[0] + lsum0_p[1]
                    lsum1 = lsum1_p[0] + lsum1_p[1]
                    lsum0 = lsum0 + _shfl_bfly_f32(lsum0, Int32(1))
                    lsum0 = lsum0 + _shfl_bfly_f32(lsum0, Int32(2))
                    lsum1 = lsum1 + _shfl_bfly_f32(lsum1, Int32(1))
                    lsum1 = lsum1 + _shfl_bfly_f32(lsum1, Int32(2))
                    l_h0 = lsum0 if step == Int32(0) else (l_h0 * a_sm0 + lsum0)
                    l_h1 = lsum1 if step == Int32(0) else (l_h1 * a_sm1 + lsum1)
                    m_h0 = m_new0
                    m_h1 = m_new1

                    if step >= Int32(2):
                        cute.arch.mbarrier_wait(mb_p_empty + st2, ph2 ^ Int32(1))
                    p_stage_u32 = sP_u32 + Uint32(st2 * Int32(4096))
                    for kb in cutlass.range_constexpr(8):
                        b = kb * 4
                        col_p = Int32(kb * 8) + g_pair * Int32(4)
                        off_sw = Uint32(
                            h_wr_base + (((col_p >> Int32(4)) ^ h_sw) << Int32(4)) + (col_p & Int32(15))
                        )
                        up = _cvt_f32x4_to_e4m3x4(rS[b + 0], rS[b + 1], rS[b + 2], rS[b + 3])
                        pp = _shfl_bfly_u32(up, Int32(1))
                        out_p = (
                            ((pp >> Uint32(16)) | (up & Uint32(0xFFFF0000)))
                            if is_odd_g
                            else ((up & Uint32(0xFFFF)) | ((pp & Uint32(0xFFFF)) << Uint32(16)))
                        )
                        st_shared_u32(p_stage_u32 + off_sw, out_p)
                    cute.arch.fence_proxy("async.shared", space="cta")
                    cute.arch.sync_warp()
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive(mb_p_full + st2)

                if r_seq > Int32(0):
                    cute.arch.mbarrier_wait(mb_r_done, (r_seq - Int32(1)) & Int32(1))
                ln2_f = Float32(_LN2_FLOAT)
                if g_lane == Int32(0):
                    has0 = (n_active > Int32(0)) and (l_h0 > zero_f)
                    has1 = (n_active > Int32(0)) and (l_h1 > zero_f)
                    sFinalScale[h0] = (osc_h0 * _rcp_rn(l_h0)) if has0 else zero_f
                    sFinalScale[h1] = (osc_h1 * _rcp_rn(l_h1)) if has1 else zero_f
                    if return_lse != Int32(0):
                        lse_tok_base = Int64(mLse.iterator.toint()) + tok64 * lse_stride_t * Int64(4)
                        if h0 < num_heads:
                            lv0 = ((m_h0 + _nv_log2f(l_h0)) * ln2_f) if has0 else neg_inf
                            st_global_u32(
                                lse_tok_base + Int64(h0) * lse_stride_h * Int64(4),
                                Uint32(_bitcast_f32_to_i32(lv0)),
                            )
                        if h1 < num_heads:
                            lv1 = ((m_h1 + _nv_log2f(l_h1)) * ln2_f) if has1 else neg_inf
                            st_global_u32(
                                lse_tok_base + Int64(h1) * lse_stride_h * Int64(4),
                                Uint32(_bitcast_f32_to_i32(lv1)),
                            )
                if tidx == Int32(0):
                    sRescaleCmd[0] = Int32(0)
                wg0_bar.arrive_and_wait()
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive(mb_r_wake)

                if n_active > Int32(0):
                    cute.arch.mbarrier_wait(mb_pv_done, (n_active - Int32(1)) & Int32(1))
                out_tok_base = Int64(mOut.iterator.toint()) + tok64 * out_stride_t * Int64(2)
                sEpi_u32 = sKV_nope_u32
                c_v4_n = tidx & Int32(15)
                h_b_n = tidx >> Int32(4)
                if n_active == Int32(0):
                    for s in cutlass.range_constexpr(2):
                        for ih in cutlass.range_constexpr(8):
                            hh = ih * Int32(8) + h_b_n
                            if hh < num_heads:
                                st_global_cs_v4_u32(
                                    out_tok_base
                                    + Int64(hh) * out_stride_h * Int64(2)
                                    + Int64(s * 128 + c_v4_n * 8) * Int64(2),
                                    z0,
                                    z0,
                                    z0,
                                    z0,
                                )
                else:
                    acc_layout16 = mma_ld16.make_fragment_C(mma_ld16.partition_shape_C((128, 16))).layout
                    tRef16 = cute.make_tensor(tmem_base, acc_layout16)[((None, None), 0, 0)]
                    tiled_ld16 = tcgen05.make_tmem_copy(
                        cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x16), Float32), tRef16
                    )
                    thr_ld16 = tiled_ld16.get_slice(tidx)
                    rA16 = cute.make_rmem_tensor(
                        thr_ld16.partition_D(cute.make_identity_tensor((128, 16))).shape, Float32
                    )
                    is_odd = (tidx & Int32(1)) != Int32(0)
                    d_pair = tidx >> Int32(1)
                    for s in cutlass.range_constexpr(2):
                        for g in cutlass.range_constexpr(4):
                            tOs = cute.make_tensor(tmem_base + s * 64 + g * 16, acc_layout16)[
                                ((None, None), 0, 0)
                            ]
                            cute.copy(tiled_ld16, thr_ld16.partition_S(tOs), rA16)
                            cute.arch.fence_view_async_tmem_load()
                            for hk in cutlass.range_constexpr(8):
                                sc_e = sFinalScale[Int32(g * 16 + hk * 2)]
                                sc_o = sFinalScale[Int32(g * 16 + hk * 2 + 1)]
                                v_e = rA16[hk * 2] * sc_e
                                v_o = rA16[hk * 2 + 1] * sc_o
                                p_e = _shfl_bfly_f32(v_e, Int32(1))
                                p_o = _shfl_bfly_f32(v_o, Int32(1))
                                lo_v = p_o if is_odd else v_e
                                hi_v = v_o if is_odd else p_e
                                st_shared_u32(
                                    sEpi_u32
                                    + Uint32(
                                        (Int32(g * 16 + hk * 2) + (tidx & Int32(1))) * Int32(272)
                                        + d_pair * Int32(4)
                                    ),
                                    _pack_bf16x2(lo_v, hi_v),
                                )
                        wg0_bar.arrive_and_wait()
                        for ih in cutlass.range_constexpr(8):
                            hh = ih * Int32(8) + h_b_n
                            if hh < num_heads:
                                u0, u1, u2, u3 = ld_shared_v4_u32(
                                    sEpi_u32 + Uint32(hh * Int32(272) + c_v4_n * Int32(16))
                                )
                                st_global_cs_v4_u32(
                                    out_tok_base
                                    + Int64(hh) * out_stride_h * Int64(2)
                                    + Int64(s * 128 + c_v4_n * 8) * Int64(2),
                                    u0,
                                    u1,
                                    u2,
                                    u3,
                                )
                        wg0_bar.arrive_and_wait()
                tmem_free_bar.arrive_and_wait()

            # WG1 (warps 4..7): Event-driven rare lazy rescale + Epilogue slabs 2..3
            elif warp_idx < Int32(8):
                tmem.wait_for_alloc()
                tmem_base = tmem.retrieve_ptr(self.acc_dtype)
                ltid = tidx - Int32(128)
                acc_layout16 = mma_ld16.make_fragment_C(mma_ld16.partition_shape_C((128, 16))).layout
                tRef16 = cute.make_tensor(tmem_base, acc_layout16)[((None, None), 0, 0)]
                tiled_ld16 = tcgen05.make_tmem_copy(
                    cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x16), Float32), tRef16
                )
                tiled_st16 = tcgen05.make_tmem_copy(
                    cute.make_copy_atom(tcgen05.St32x32bOp(tcgen05.Repetition.x16), Float32), tRef16
                )
                thr_ld16 = tiled_ld16.get_slice(ltid)
                thr_st16 = tiled_st16.get_slice(ltid)
                rA16 = cute.make_rmem_tensor(
                    thr_ld16.partition_D(cute.make_identity_tensor((128, 16))).shape, Float32
                )

                r_seq = Int32(0)
                r_done = Int32(0)
                while r_done == Int32(0):
                    cute.arch.mbarrier_wait(mb_r_wake, r_seq & Int32(1))
                    if sRescaleCmd[0] == Int32(0):
                        r_done = Int32(1)
                    else:
                        pv_ph = sRescaleCmd[1]
                        cute.arch.mbarrier_wait(mb_pv_done, pv_ph)
                        for s_blk in cutlass.range_constexpr(4):
                            for g_blk in cutlass.range_constexpr(4):
                                tOs = cute.make_tensor(
                                    tmem_base + s_blk * 64 + g_blk * 16, acc_layout16
                                )[((None, None), 0, 0)]
                                cute.copy(tiled_ld16, thr_ld16.partition_S(tOs), rA16)
                                cute.arch.fence_view_async_tmem_load()
                                for hk in cutlass.range_constexpr(16):
                                    rA16[hk] = rA16[hk] * sAlpha[Int32(g_blk * 16 + hk)]
                                cute.copy(tiled_st16, rA16, thr_st16.partition_D(tOs))
                        cute.arch.fence_view_async_tmem_store()
                        cute.arch.sync_warp()
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive(mb_r_done)
                        r_seq = r_seq + Int32(1)

                if n_active > Int32(0):
                    cute.arch.mbarrier_wait(mb_pv_done, (n_active - Int32(1)) & Int32(1))
                out_tok_base = Int64(mOut.iterator.toint()) + tok64 * out_stride_t * Int64(2)
                sEpi_u32 = sKV_nope_u32 + Uint32(64 * 272)
                c_v4_n = ltid & Int32(15)
                h_b_n = ltid >> Int32(4)
                if n_active == Int32(0):
                    for s in cutlass.range_constexpr(2, 4):
                        for ih in cutlass.range_constexpr(8):
                            hh = ih * Int32(8) + h_b_n
                            if hh < num_heads:
                                st_global_cs_v4_u32(
                                    out_tok_base
                                    + Int64(hh) * out_stride_h * Int64(2)
                                    + Int64(s * 128 + c_v4_n * 8) * Int64(2),
                                    z0,
                                    z0,
                                    z0,
                                    z0,
                                )
                else:
                    is_odd = (ltid & Int32(1)) != Int32(0)
                    d_pair = ltid >> Int32(1)
                    for s in cutlass.range_constexpr(2, 4):
                        for g in cutlass.range_constexpr(4):
                            tOs = cute.make_tensor(tmem_base + s * 64 + g * 16, acc_layout16)[
                                ((None, None), 0, 0)
                            ]
                            cute.copy(tiled_ld16, thr_ld16.partition_S(tOs), rA16)
                            cute.arch.fence_view_async_tmem_load()
                            for hk in cutlass.range_constexpr(8):
                                sc_e = sFinalScale[Int32(g * 16 + hk * 2)]
                                sc_o = sFinalScale[Int32(g * 16 + hk * 2 + 1)]
                                v_e = rA16[hk * 2] * sc_e
                                v_o = rA16[hk * 2 + 1] * sc_o
                                p_e = _shfl_bfly_f32(v_e, Int32(1))
                                p_o = _shfl_bfly_f32(v_o, Int32(1))
                                lo_v = p_o if is_odd else v_e
                                hi_v = v_o if is_odd else p_e
                                st_shared_u32(
                                    sEpi_u32
                                    + Uint32(
                                        (Int32(g * 16 + hk * 2) + (ltid & Int32(1))) * Int32(272)
                                        + d_pair * Int32(4)
                                    ),
                                    _pack_bf16x2(lo_v, hi_v),
                                )
                        wg1_bar.arrive_and_wait()
                        for ih in cutlass.range_constexpr(8):
                            hh = ih * Int32(8) + h_b_n
                            if hh < num_heads:
                                u0, u1, u2, u3 = ld_shared_v4_u32(
                                    sEpi_u32 + Uint32(hh * Int32(272) + c_v4_n * Int32(16))
                                )
                                st_global_cs_v4_u32(
                                    out_tok_base
                                    + Int64(hh) * out_stride_h * Int64(2)
                                    + Int64(s * 128 + c_v4_n * 8) * Int64(2),
                                    u0,
                                    u1,
                                    u2,
                                    u3,
                                )
                        wg1_bar.arrive_and_wait()
                tmem_free_bar.arrive_and_wait()

            # WG2 (warps 8..11): Pure 4-warp TMA gather4 (zero per-tile barriers)
            elif warp_idx < Int32(12):
                desc128 = copy_utils.get_tma_desc_addr(tma_kv128)
                desc64 = copy_utils.get_tma_desc_addr(tma_kv64)
                lw = warp_idx - Int32(8)
                g_start = lw * Int32(4)
                row_off = lw * Int32(16)
                for step in cutlass.range(n_active, unroll=1):
                    st4 = step & Int32(3)
                    ph4 = (step >> Int32(2)) & Int32(1)
                    if step >= Int32(4):
                        cute.arch.mbarrier_wait(mb_kv_empty + st4, ph4 ^ Int32(1))
                    t_id = sActiveTiles[step]
                    my_row = (
                        sTopK[t_id * Int32(64) + row_off + lane_idx]
                        if lane_idx < Int32(16)
                        else Int32(-1)
                    )
                    cute.arch.sync_warp()
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(mb_kv_full + st4, (64 * 576) // 4)
                    kvn_stage = sKV_nope_ptr + st4 * 32768
                    kvp_stage = sKV_pe_ptr + st4 * 4096
                    for gl in cutlass.range_constexpr(4):
                        r0 = cute.arch.shuffle_sync(my_row, gl * 4 + 0)
                        r1 = cute.arch.shuffle_sync(my_row, gl * 4 + 1)
                        r2 = cute.arch.shuffle_sync(my_row, gl * 4 + 2)
                        r3 = cute.arch.shuffle_sync(my_row, gl * 4 + 3)
                        g4 = g_start + Int32(gl)
                        with cute.arch.elect_one():
                            rows4 = [r0, r1, r2, r3]
                            copy_utils.tma_gather4_load(
                                desc64, kvp_stage + g4 * 256, mb_kv_full + st4, Int32(512), rows4
                            )
                            for k_sub in cutlass.range_constexpr(4):
                                copy_utils.tma_gather4_load(
                                    desc128,
                                    kvn_stage + k_sub * 8192 + g4 * 512,
                                    mb_kv_full + st4,
                                    Int32(k_sub * 128),
                                    rows4,
                                )
                tmem_free_bar.arrive_and_wait()

            # WG3 (warps 12..15): Warp 12 MMA; Warps 13..14 async mSk/sKMask/tile_sk_max loader
            else:
                if warp_idx == Int32(12):
                    tmem.wait_for_alloc()
                    tmem_base = tmem.retrieve_ptr(self.acc_dtype)
                    acc64_l = mma64_kk_a.make_fragment_C(mma64_kk_a.partition_shape_C((64, 64))).layout
                    acc128_l = mma128_mk_a.make_fragment_C(
                        mma128_mk_a.partition_shape_C((128, 64))
                    ).layout
                    tO0 = cute.make_tensor(tmem_base + 0, acc128_l)
                    tO1 = cute.make_tensor(tmem_base + 64, acc128_l)
                    tO2 = cute.make_tensor(tmem_base + 128, acc128_l)
                    tO3 = cute.make_tensor(tmem_base + 192, acc128_l)
                    tS0 = cute.make_tensor(tmem_base + 256, acc64_l)
                    tS1 = cute.make_tensor(tmem_base + 320, acc64_l)
                    thr_qk = mma64_kk_a.get_slice(0)
                    thr_pv = mma128_mk_a.get_slice(0)
                    l_64x512_k = cute.make_layout((64, (128, 4)), stride=(128, (1, 8192)))
                    l_64x64_k = cute.make_layout((64, 64), stride=(64, 1))
                    l_128x64_mn = cute.make_layout((128, 64), stride=(1, 128))
                    sQn_k = cute.make_tensor(
                        cute.recast_ptr(sQ_nope_ptr, sw128, dtype=Float8E4M3FN), l_64x512_k
                    )
                    sQp_k = cute.make_tensor(
                        cute.recast_ptr(sQ_pe_ptr, sw64, dtype=Float8E4M3FN), l_64x64_k
                    )

                    if n_active > Int32(0):
                        cute.arch.mbarrier_wait(mb_kv_full + Int32(0), Int32(0))
                        self._gemm_2k_zero(
                            mma64_kk_z,
                            mma64_kk_a,
                            thr_qk,
                            tS0,
                            sQp_k,
                            cute.make_tensor(
                                cute.recast_ptr(sKV_pe_ptr, sw64, dtype=Float8E4M3FN), l_64x64_k
                            ),
                        )
                        self._gemm_16k_acc(
                            mma64_kk_a,
                            thr_qk,
                            tS0,
                            sQn_k,
                            cute.make_tensor(
                                cute.recast_ptr(sKV_nope_ptr, sw128, dtype=Float8E4M3FN), l_64x512_k
                            ),
                        )
                        with cute.arch.elect_one():
                            tcgen05.commit(mb_s_full + Int32(0))

                        r_mma_seq = Int32(0)
                        for cur_step in cutlass.range(n_active, unroll=1):
                            nxt_step = cur_step + Int32(1)
                            cur_st4 = cur_step & Int32(3)
                            cur_st2 = cur_step & Int32(1)
                            cur_ph2 = (cur_step >> Int32(1)) & Int32(1)
                            nxt_st4 = nxt_step & Int32(3)
                            nxt_ph4 = (nxt_step >> Int32(2)) & Int32(1)
                            nxt_st2 = nxt_step & Int32(1)
                            nxt_ph2 = (nxt_step >> Int32(1)) & Int32(1)
                            if nxt_step < n_active:
                                cute.arch.mbarrier_wait(mb_kv_full + nxt_st4, nxt_ph4)
                                if nxt_step >= Int32(2):
                                    cute.arch.mbarrier_wait(mb_s_empty + nxt_st2, nxt_ph2 ^ Int32(1))
                                kvn_nxt = sKV_nope_ptr + nxt_st4 * 32768
                                kvp_nxt = sKV_pe_ptr + nxt_st4 * 4096
                                if nxt_st2 == Int32(0):
                                    self._gemm_2k_zero(
                                        mma64_kk_z,
                                        mma64_kk_a,
                                        thr_qk,
                                        tS0,
                                        sQp_k,
                                        cute.make_tensor(
                                            cute.recast_ptr(kvp_nxt, sw64, dtype=Float8E4M3FN),
                                            l_64x64_k,
                                        ),
                                    )
                                    self._gemm_16k_acc(
                                        mma64_kk_a,
                                        thr_qk,
                                        tS0,
                                        sQn_k,
                                        cute.make_tensor(
                                            cute.recast_ptr(kvn_nxt, sw128, dtype=Float8E4M3FN),
                                            l_64x512_k,
                                        ),
                                    )
                                else:
                                    self._gemm_2k_zero(
                                        mma64_kk_z,
                                        mma64_kk_a,
                                        thr_qk,
                                        tS1,
                                        sQp_k,
                                        cute.make_tensor(
                                            cute.recast_ptr(kvp_nxt, sw64, dtype=Float8E4M3FN),
                                            l_64x64_k,
                                        ),
                                    )
                                    self._gemm_16k_acc(
                                        mma64_kk_a,
                                        thr_qk,
                                        tS1,
                                        sQn_k,
                                        cute.make_tensor(
                                            cute.recast_ptr(kvn_nxt, sw128, dtype=Float8E4M3FN),
                                            l_64x512_k,
                                        ),
                                    )
                                with cute.arch.elect_one():
                                    tcgen05.commit(mb_s_full + nxt_st2)

                            cute.arch.mbarrier_wait(mb_p_full + cur_st2, cur_ph2)
                            if sRescaleStepFlag[cur_st2] != Int32(0):
                                cute.arch.mbarrier_wait(mb_r_done, r_mma_seq & Int32(1))
                                r_mma_seq = r_mma_seq + Int32(1)
                            kvn_cur = sKV_nope_ptr + cur_st4 * 32768
                            sP_cur = cute.make_tensor(
                                cute.recast_ptr(sP_ptr + cur_st2 * 4096, sw64, dtype=Float8E4M3FN),
                                l_64x64_k,
                            )
                            if cur_step == Int32(0):
                                self._gemm_2k_zero(
                                    mma128_mk_z,
                                    mma128_mk_a,
                                    thr_pv,
                                    tO0,
                                    cute.make_tensor(
                                        cute.recast_ptr(kvn_cur + 0 * 8192, sw128, dtype=Float8E4M3FN),
                                        l_128x64_mn,
                                    ),
                                    sP_cur,
                                )
                                self._gemm_2k_zero(
                                    mma128_mk_z,
                                    mma128_mk_a,
                                    thr_pv,
                                    tO1,
                                    cute.make_tensor(
                                        cute.recast_ptr(kvn_cur + 1 * 8192, sw128, dtype=Float8E4M3FN),
                                        l_128x64_mn,
                                    ),
                                    sP_cur,
                                )
                                self._gemm_2k_zero(
                                    mma128_mk_z,
                                    mma128_mk_a,
                                    thr_pv,
                                    tO2,
                                    cute.make_tensor(
                                        cute.recast_ptr(kvn_cur + 2 * 8192, sw128, dtype=Float8E4M3FN),
                                        l_128x64_mn,
                                    ),
                                    sP_cur,
                                )
                                self._gemm_2k_zero(
                                    mma128_mk_z,
                                    mma128_mk_a,
                                    thr_pv,
                                    tO3,
                                    cute.make_tensor(
                                        cute.recast_ptr(kvn_cur + 3 * 8192, sw128, dtype=Float8E4M3FN),
                                        l_128x64_mn,
                                    ),
                                    sP_cur,
                                )
                            else:
                                self._gemm_2k_acc(
                                    mma128_mk_a,
                                    thr_pv,
                                    tO0,
                                    cute.make_tensor(
                                        cute.recast_ptr(kvn_cur + 0 * 8192, sw128, dtype=Float8E4M3FN),
                                        l_128x64_mn,
                                    ),
                                    sP_cur,
                                )
                                self._gemm_2k_acc(
                                    mma128_mk_a,
                                    thr_pv,
                                    tO1,
                                    cute.make_tensor(
                                        cute.recast_ptr(kvn_cur + 1 * 8192, sw128, dtype=Float8E4M3FN),
                                        l_128x64_mn,
                                    ),
                                    sP_cur,
                                )
                                self._gemm_2k_acc(
                                    mma128_mk_a,
                                    thr_pv,
                                    tO2,
                                    cute.make_tensor(
                                        cute.recast_ptr(kvn_cur + 2 * 8192, sw128, dtype=Float8E4M3FN),
                                        l_128x64_mn,
                                    ),
                                    sP_cur,
                                )
                                self._gemm_2k_acc(
                                    mma128_mk_a,
                                    thr_pv,
                                    tO3,
                                    cute.make_tensor(
                                        cute.recast_ptr(kvn_cur + 3 * 8192, sw128, dtype=Float8E4M3FN),
                                        l_128x64_mn,
                                    ),
                                    sP_cur,
                                )
                            with cute.arch.elect_one():
                                tcgen05.commit(mb_kv_empty + cur_st4)
                                tcgen05.commit(mb_p_empty + cur_st2)
                                tcgen05.commit(mb_pv_done)
                    tmem.relinquish_alloc_permit()
                    tmem_free_bar.arrive_and_wait()
                    tmem.free(tmem.retrieve_ptr(self.acc_dtype))
                elif warp_idx < Int32(15):
                    sk_lw = warp_idx - Int32(13)
                    sk_base = Int64(mSk.iterator.toint())
                    neg_mask = Float32(-1e32)
                    zero_f = Float32(0.0)
                    for step in cutlass.range(n_active, unroll=1):
                        st4 = step & Int32(3)
                        ph4 = (step >> Int32(2)) & Int32(1)
                        if step >= Int32(4):
                            cute.arch.mbarrier_wait(mb_meta_empty + st4, ph4 ^ Int32(1))
                        t_id = sActiveTiles[step]
                        my_row = sTopK[t_id * Int32(64) + sk_lw * Int32(32) + lane_idx]
                        ok = my_row >= Int32(0)
                        sk_v = ld_global_f32(sk_base + Int64(my_row) * Int64(4)) if ok else zero_f
                        sKScale[st4, sk_lw * Int32(32) + lane_idx] = sk_v
                        sKMask[st4, sk_lw * Int32(32) + lane_idx] = zero_f if ok else neg_mask
                        wmax = _warp_redux_max_f32(sk_v)
                        if lane_idx == Int32(0):
                            sTileSkMax[st4, sk_lw] = wmax
                        cute.arch.sync_warp()
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive(mb_meta_full + st4)
                    tmem_free_bar.arrive_and_wait()
                else:
                    tmem_free_bar.arrive_and_wait()

if _HAS_SM100_CUTE:
    class _Glm5SparseMlaContigPersistSm100:
        def __init__(
            self,
            regs: tuple[int, int, int, int, int] = (104, 152, 152, 32, 40),
            wg0_rep: int = 8,
            ksub_outer: bool = False,
            tk_nc: bool = False,
            kv_evict_last: bool = False,
        ) -> None:
            self.regs_wg0, self.regs_wg1, self.regs_wg2, self.regs_wg3, self.regs_wg4 = regs
            self.wg0_rep = int(wg0_rep)
            self.ksub_outer = bool(ksub_outer)
            self.tk_nc = bool(tk_nc)
            self.kv_evict_last = bool(kv_evict_last)
            self.dtype = cutlass.BFloat16
            self.acc_dtype = Float32
            self.threads_per_cta = 640
            self.kv_stages = 3
            self.kr_stages = 1
            self.reg_stages = 2
            self.num_tmem_cols = 512

        @cute.jit
        def __call__(
            self, mQn2D: cute.Tensor, mQp: cute.Tensor, mKV2D: cute.Tensor, mTopK: cute.Tensor,
            mOut: cute.Tensor, mLse: cute.Tensor,
            t_q: Int32, t_kv: Int32, num_heads: Int32, k_top: Int32, num_regions: Int32,
            return_lse: Int32, scale_log2: Float32,
            qp_st_t: Int64, qp_st_h: Int64, out_st_t: Int64, out_st_h: Int64, lse_st_t: Int64, lse_st_h: Int64,
            grid_x: Int32, stream: Any,
        ) -> None:
            tma_op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
            sw128 = tcgen05.make_smem_layout_atom(tcgen05.SmemLayoutAtomKind.K_SW128, self.dtype)
            sw64 = tcgen05.make_smem_layout_atom(tcgen05.SmemLayoutAtomKind.K_SW64, self.dtype)
            tma_kv128, _ = cpasync.make_tiled_tma_atom(
                tma_op, mKV2D, cute.make_composed_layout(sw128.inner, 0, cute.make_layout((1, 64), stride=(64, 1))), (1, 64))
            tma_kv64, _ = cpasync.make_tiled_tma_atom(
                tma_op, mKV2D, cute.make_composed_layout(sw64.inner, 0, cute.make_layout((1, 32), stride=(32, 1))), (1, 32))
            q_tma_smem_layout = cute.make_composed_layout(sw128.inner, 0, cute.make_layout((64, 64), stride=(64, 1)))
            tma_q128, gQ_tma = cpasync.make_tiled_tma_atom(tma_op, mQn2D, q_tma_smem_layout, (64, 64))
            q_nope_s2t = cute.make_composed_layout(sw128.inner, 0, cute.make_layout((128, (64, 4)), stride=(64, (1, 128 * 64))))
            q_rope_s2t = cute.make_composed_layout(sw64.inner, 0, cute.make_layout((128, 32), stride=(32, 1)))
            mma_o32 = sm100_utils.make_trivial_tiled_mma(
                self.dtype, self.dtype, OperandMajorMode.MN, OperandMajorMode.K, self.acc_dtype, tcgen05.CtaGroup.ONE, (128, 32))
            mma_o8 = sm100_utils.make_trivial_tiled_mma(
                self.dtype, self.dtype, OperandMajorMode.MN, OperandMajorMode.K, self.acc_dtype, tcgen05.CtaGroup.ONE, (128, 8))
            mma_ow = sm100_utils.make_trivial_tiled_mma(
                self.dtype, self.dtype, OperandMajorMode.MN, OperandMajorMode.K, self.acc_dtype, tcgen05.CtaGroup.ONE, (128, self.wg0_rep))

            @cute.struct
            class SS:
                sK_nope: cute.struct.Align[cute.struct.MemRange[self.dtype, self.kv_stages * 64 * 512], 1024]
                sK_rope: cute.struct.Align[cute.struct.MemRange[self.dtype, self.kr_stages * 64 * 64], 1024]
                sP: cute.struct.Align[cute.struct.MemRange[self.dtype, 64 * 64], 1024]
                sS_exch: cute.struct.Align[cute.struct.MemRange[Float32, 4 * 32 * 32], 1024]
                mb_q_nope_ready: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 2], 8]
                mb_q_rope_ready: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 2], 8]
                mb_q_s2t_done: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 2], 8]
                mb_o_wb_done: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 2], 8]
                mb_kr_full: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 1], 8]
                mb_kr_empty: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 1], 8]
                mb_rm_full: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, self.reg_stages], 8]
                mb_rm_empty: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, self.reg_stages], 8]
                mb_kv_lo_full: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, self.kv_stages], 8]
                mb_kv_lo_empty: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, self.kv_stages], 8]
                mb_kv_hi_full: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, self.kv_stages], 8]
                mb_kv_hi_empty: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, self.kv_stages], 8]
                mb_s_full: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 1], 8]
                mb_s_empty: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 1], 8]
                mb_p_full: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 1], 8]
                mb_p_empty: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 1], 8]
                mb_alpha_full: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 1], 8]
                mb_alpha_empty: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 1], 8]
                mb_o_pv_lo_full: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 1], 8]
                mb_o_pv_hi_full: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 1], 8]
                mb_o_lo_ready: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 1], 8]
                mb_o_hi_ready: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 1], 8]
                mb_lse_full: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 1], 8]
                mb_lse_empty: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 1], 8]
                sRegNAct: cute.struct.Align[cute.struct.MemRange[Int32, self.reg_stages], 4]
                sRegSubs: cute.struct.Align[cute.struct.MemRange[cutlass.Int16, self.reg_stages * 8], 4]
                sRegVLo: cute.struct.Align[cute.struct.MemRange[Uint32, self.reg_stages * 8], 4]
                sRegVHi: cute.struct.Align[cute.struct.MemRange[Uint32, self.reg_stages * 8], 4]
                sMaxExch: cute.struct.Align[cute.struct.MemRange[Float32, 128], 16]
                sSumExch: cute.struct.Align[cute.struct.MemRange[Float32, 64], 16]
                sAlpha: cute.struct.Align[cute.struct.MemRange[Float32, 64], 16]
                sNeedRescale: cute.struct.Align[cute.struct.MemRange[Int32, 2], 4]
                sInvL: cute.struct.Align[cute.struct.MemRange[Float32, 64], 16]
                sLseR: cute.struct.Align[cute.struct.MemRange[Float32, 64], 16]
                tmem_holding_buf: cute.struct.Align[cute.struct.MemRange[Int32, 1], 4]

            assert SS.size_in_bytes() <= 226 * 1024
            self.ss = SS
            self.kernel(
                mma_o32, mma_o8, mma_ow, tma_kv128, tma_kv64, tma_q128, gQ_tma, q_tma_smem_layout, q_nope_s2t, q_rope_s2t,
                mQp, mKV2D, mTopK, mOut, mLse,
                t_q, t_kv, num_heads, k_top, num_regions, return_lse, scale_log2,
                qp_st_t, qp_st_h, out_st_t, out_st_h, lse_st_t, lse_st_h,
            ).launch(grid=(grid_x, 1, 1), block=(self.threads_per_cta, 1, 1), stream=stream, min_blocks_per_mp=1)

        @cute.jit
        def _corr_wg(
            self, tmem: Any, mma_o8: Any, mOut: cute.Tensor, mLse: cute.Tensor,
            sK_nope_u32: Uint32, sRegNAct: Any, sAlpha: Any, sNeedRescale: Any, sInvL: Any, sLseR: Any,
            mb_rm_full: Any, mb_rm_empty: Any, mb_alpha_full: Any, mb_alpha_empty: Any,
            mb_o_pv_full: Any, mb_o_ready: Any, mb_lse_full: Any, mb_lse_empty: Any,
            mb_o_wb_done: Any,
            t_q: Int32, num_heads: Int32, num_regions: Int32, return_lse: Int32,
            out_st_t: Int64, out_st_h: Int64, lse_st_t: Int64, lse_st_h: Int64,
            bidx: Int32, gdim: Int32, local_tidx: Int32, local_warp: Int32, lane_idx: Int32,
            is_hi_d: cutlass.Constexpr[bool],
        ) -> None:
            tmem.wait_for_alloc()
            tmem_base = tmem.retrieve_ptr(self.acc_dtype)
            tmem_o_off = 128 if cutlass.const_expr(is_hi_d) else 0
            tO8_fake = mma_o8.make_fragment_C(mma_o8.partition_shape_C((128, 8)))
            tO_ref = cute.make_tensor(tmem_base + tmem_o_off, tO8_fake.layout)[((None, None), 0, 0)]
            tiled_ld = tcgen05.make_tmem_copy(cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x8), Float32), tO_ref)
            tiled_st = tcgen05.make_tmem_copy(cute.make_copy_atom(tcgen05.St32x32bOp(tcgen05.Repetition.x8), Float32), tO_ref)
            thr_ld = tiled_ld.get_slice(local_tidx); thr_st = tiled_st.get_slice(local_tidx)
            rO = cute.make_rmem_tensor(thr_ld.partition_D(cute.make_identity_tensor((128, 8))).shape, Float32)

            neg_inf = Float32(-float("inf")); zero_f = Float32(0.0); one_f = Float32(1.0)
            hh = local_warp & Int32(1); h_loop = hh * Int32(32) + lane_idx
            rTot = cute.make_rmem_tensor((128,), Float32)

            rm_seq = Int32(0); alpha_seq = Int32(0); o_pv_seq = Int32(0); lse_seq = Int32(0)
            global_tile = Int32(0)
            q_cnt = Int32(0); q_idx = bidx
            while q_idx < t_q:
                for i in cutlass.range_constexpr(128):
                    rTot[i] = zero_f
                m_tot = neg_inf; l_tot = zero_f; has_any = Int32(0)
                for r in cutlass.range(num_regions, unroll=1):
                    rm_st = rm_seq & Int32(1)
                    cute.arch.mbarrier_wait(mb_rm_full + rm_st, (rm_seq >> Int32(1)) & Int32(1))
                    n_act = sRegNAct[rm_st]
                    if n_act > Int32(0):
                        for step in cutlass.range(Int32(1), n_act, unroll=1):
                            cute.arch.mbarrier_wait(mb_alpha_full, alpha_seq & Int32(1))
                            need_r = sNeedRescale[hh] != Int32(0)
                            a_val = sAlpha[h_loop]
                            cute.arch.mbarrier_arrive(mb_alpha_empty)
                            alpha_seq = alpha_seq + Int32(1)
                            cute.arch.mbarrier_wait(mb_o_pv_full, o_pv_seq & Int32(1))
                            if need_r:
                                for c in cutlass.range_constexpr(16):
                                    tOc = cute.make_tensor(tmem_base + tmem_o_off + c * 8, tO8_fake.layout)[((None, None), 0, 0)]
                                    cute.copy(tiled_ld, thr_ld.partition_S(tOc), rO)
                                    cute.arch.fence_view_async_tmem_load()
                                    for j in cutlass.range_constexpr(8): rO[j] = _mul_rn(rO[j], a_val)
                                    cute.copy(tiled_st, rO, thr_st.partition_D(tOc))
                                cute.arch.fence_view_async_tmem_store()
                            cute.arch.mbarrier_arrive(mb_o_ready)
                            o_pv_seq = o_pv_seq + Int32(1)
                        cute.arch.mbarrier_wait(mb_o_pv_full, o_pv_seq & Int32(1))
                        cute.arch.mbarrier_wait(mb_lse_full, lse_seq & Int32(1))
                        inv_l = sInvL[h_loop]; lr = sLseR[h_loop]
                        cute.arch.mbarrier_arrive(mb_lse_empty)
                        lse_seq = lse_seq + Int32(1)
                        if has_any == Int32(0):
                            m_tot = lr; l_tot = one_f if lr > neg_inf else zero_f
                            for c in cutlass.range_constexpr(16):
                                tOc = cute.make_tensor(tmem_base + tmem_o_off + c * 8, tO8_fake.layout)[((None, None), 0, 0)]
                                cute.copy(tiled_ld, thr_ld.partition_S(tOc), rO)
                                cute.arch.fence_view_async_tmem_load()
                                for j in cutlass.range_constexpr(8): rTot[c * 8 + j] = _mul_rn(rO[j], inv_l)
                            cute.arch.mbarrier_arrive(mb_o_ready)
                            has_any = Int32(1)
                        else:
                            mn = _max_f32(m_tot, lr)
                            wo = _ex2_ftz(_sub_rn(m_tot, mn)) if m_tot > neg_inf else zero_f
                            wn = _ex2_ftz(_sub_rn(lr, mn)) if lr > neg_inf else zero_f
                            l_tot = _add_rn(_mul_rn(l_tot, wo), wn); m_tot = mn
                            for c in cutlass.range_constexpr(16):
                                tOc = cute.make_tensor(tmem_base + tmem_o_off + c * 8, tO8_fake.layout)[((None, None), 0, 0)]
                                cute.copy(tiled_ld, thr_ld.partition_S(tOc), rO)
                                cute.arch.fence_view_async_tmem_load()
                                for j in cutlass.range_constexpr(8):
                                    ov = _mul_rn(rO[j], inv_l)
                                    rTot[c * 8 + j] = _add_rn(_mul_rn(rTot[c * 8 + j], wo), _mul_rn(ov, wn))
                            cute.arch.mbarrier_arrive(mb_o_ready)
                        o_pv_seq = o_pv_seq + Int32(1)
                        global_tile = global_tile + n_act
                    cute.arch.mbarrier_arrive(mb_rm_empty + rm_st)
                    rm_seq = rm_seq + Int32(1)

                # Epilogue stages O into sK_nope[(global_tile + 2) % 3] == o_stage (disjoint from next Q's q_stage = (global_tile + 1) % 3!)
                o_stage = (global_tile + Int32(2)) % Int32(3)
                d_sub = (local_warp >> Int32(1)) & Int32(1)
                d_base = (Int32(256) if cutlass.const_expr(is_hi_d) else Int32(0)) + d_sub * Int32(128)
                tok64 = Int64(t_q - Int32(1) - q_idx)
                out_tok_d_ptr = Int64(mOut.iterator.toint()) + (tok64 * out_st_t + Int64(d_base)) * Int64(2)
                out_st_h_b = out_st_h * Int64(2)
                s_epil_warp = sK_nope_u32 + Uint32(o_stage * Int32(65536) + ((Int32(4) if cutlass.const_expr(is_hi_d) else Int32(0)) + local_warp) * Int32(8192))
                r_pair = lane_idx >> Int32(4); v_col = lane_idx & Int32(15)
                if has_any != Int32(0):
                    has_tot = l_tot > zero_f
                    inv_tot = _rcp_rn(l_tot) if has_tot else zero_f
                    s_row_base = s_epil_warp + Uint32(lane_idx * Int32(256)); sw_lane = lane_idx & Int32(7)
                    if has_tot:
                        for v in cutlass.range_constexpr(16):
                            b = v * 8
                            _st_shared_v4_u32(s_row_base + Uint32((Int32(v) ^ sw_lane) * Int32(16)),
                                _pack_bf16x2(_mul_rn(rTot[b+0], inv_tot), _mul_rn(rTot[b+1], inv_tot)),
                                _pack_bf16x2(_mul_rn(rTot[b+2], inv_tot), _mul_rn(rTot[b+3], inv_tot)),
                                _pack_bf16x2(_mul_rn(rTot[b+4], inv_tot), _mul_rn(rTot[b+5], inv_tot)),
                                _pack_bf16x2(_mul_rn(rTot[b+6], inv_tot), _mul_rn(rTot[b+7], inv_tot)))
                    else:
                        u0 = Uint32(0)
                        for v in cutlass.range_constexpr(16):
                            _st_shared_v4_u32(s_row_base + Uint32((Int32(v) ^ sw_lane) * Int32(16)), u0, u0, u0, u0)
                    cute.arch.sync_warp()
                    for it in cutlass.range_constexpr(16):
                        lh = Int32(it * 2) + r_pair; gh = hh * Int32(32) + lh
                        if gh < num_heads:
                            f0, f1, f2, f3 = ld_shared_v4_f32(s_epil_warp + Uint32(lh * Int32(256) + (v_col ^ (lh & Int32(7))) * Int32(16)))
                            st_global_cs_v4_f32(out_tok_d_ptr + Int64(gh) * out_st_h_b + Int64(v_col * Int32(16)), f0, f1, f2, f3)
                    if cutlass.const_expr(not is_hi_d):
                        if d_sub == Int32(0) and return_lse != Int32(0) and h_loop < num_heads:
                            lv = _mul_rn(_add_rn(m_tot, _nv_log2f(l_tot)), Float32(_LN2_FLOAT)) if has_tot else neg_inf
                            st_global_u32(Int64(mLse.iterator.toint()) + (tok64 * lse_st_t + Int64(h_loop) * lse_st_h) * Int64(4), Uint32(_bitcast_f32_to_i32(lv)))
                else:
                    u0 = Uint32(0)
                    for it in cutlass.range_constexpr(16):
                        lh = Int32(it * 2) + r_pair; gh = hh * Int32(32) + lh
                        if gh < num_heads:
                            st_global_cs_v4_u32(out_tok_d_ptr + Int64(gh) * out_st_h_b + Int64(v_col * Int32(16)), u0, u0, u0, u0)
                    if cutlass.const_expr(not is_hi_d):
                        if d_sub == Int32(0) and return_lse != Int32(0) and h_loop < num_heads:
                            st_global_u32(Int64(mLse.iterator.toint()) + (tok64 * lse_st_t + Int64(h_loop) * lse_st_h) * Int64(4), Uint32(_bitcast_f32_to_i32(neg_inf)))

                cute.arch.mbarrier_arrive(mb_o_wb_done + (q_cnt & Int32(1)))
                q_cnt = q_cnt + Int32(1); q_idx = q_idx + gdim

        @cute.kernel
        def kernel(
            self, mma_o32: Any, mma_o8: Any, mma_ow: Any, tma_kv128: Any, tma_kv64: Any,
            tma_q128: Any, gQ_tma: cute.Tensor, q_tma_smem_layout: Any, q_nope_s2t: Any, q_rope_s2t: Any,
            mQp: cute.Tensor, mKV2D: cute.Tensor, mTopK: cute.Tensor, mOut: cute.Tensor, mLse: cute.Tensor,
            t_q: Int32, t_kv: Int32, num_heads: Int32, k_top: Int32, num_regions: Int32, return_lse: Int32, scale_log2: Float32,
            qp_st_t: Int64, qp_st_h: Int64, out_st_t: Int64, out_st_h: Int64, lse_st_t: Int64, lse_st_h: Int64,
        ):
            bidx, _, _ = cute.arch.block_idx(); gdim, _, _ = cute.arch.grid_dim()
            tidx, _, _ = cute.arch.thread_idx()
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            lane_idx = tidx & Int32(31)

            if warp_idx == Int32(12):
                cpasync.prefetch_descriptor(tma_kv128); cpasync.prefetch_descriptor(tma_kv64)
            if warp_idx == Int32(16):
                cpasync.prefetch_descriptor(tma_q128)

            smem = cutlass.utils.SmemAllocator(); st = smem.allocate(self.ss)
            sK_nope_flat = st.sK_nope.get_tensor(cute.make_layout((16, 8, 256, self.kv_stages), stride=(256, 4096, 1, 64 * 512)))
            sK_rope_flat = st.sK_rope.get_tensor(cute.make_layout((16, 2, 128, 1), stride=(128, 2048, 1, 64 * 64)))
            sK_nope_u32 = Uint32(st.sK_nope.data_ptr().toint()); sK_rope_u32 = Uint32(st.sK_rope.data_ptr().toint())
            sP_u32 = Uint32(st.sP.data_ptr().toint()); sS_exch_u32 = Uint32(st.sS_exch.data_ptr().toint())
            sRegNAct = st.sRegNAct.get_tensor(cute.make_layout((self.reg_stages,)))
            sRegSubs = st.sRegSubs.get_tensor(cute.make_layout((self.reg_stages, 8), stride=(8, 1)))
            sRegVLo = st.sRegVLo.get_tensor(cute.make_layout((self.reg_stages, 8), stride=(8, 1)))
            sRegVHi = st.sRegVHi.get_tensor(cute.make_layout((self.reg_stages, 8), stride=(8, 1)))
            sMaxExch = st.sMaxExch.get_tensor(cute.make_layout((2, 64), stride=(64, 1)))
            sSumExch = st.sSumExch.get_tensor(cute.make_layout((64,)))
            sAlpha = st.sAlpha.get_tensor(cute.make_layout((64,)))
            sNeedRescale = st.sNeedRescale.get_tensor(cute.make_layout((2,)))
            sInvL = st.sInvL.get_tensor(cute.make_layout((64,)))
            sLseR = st.sLseR.get_tensor(cute.make_layout((64,)))
            mb_q_nope_ready = st.mb_q_nope_ready.data_ptr(); mb_q_rope_ready = st.mb_q_rope_ready.data_ptr()
            mb_q_s2t_done = st.mb_q_s2t_done.data_ptr(); mb_o_wb_done = st.mb_o_wb_done.data_ptr()
            mb_kr_full = st.mb_kr_full.data_ptr(); mb_kr_empty = st.mb_kr_empty.data_ptr()
            mb_rm_full = st.mb_rm_full.data_ptr(); mb_rm_empty = st.mb_rm_empty.data_ptr()
            mb_kv_lo_full = st.mb_kv_lo_full.data_ptr(); mb_kv_lo_empty = st.mb_kv_lo_empty.data_ptr()
            mb_kv_hi_full = st.mb_kv_hi_full.data_ptr(); mb_kv_hi_empty = st.mb_kv_hi_empty.data_ptr()
            mb_s_full = st.mb_s_full.data_ptr(); mb_s_empty = st.mb_s_empty.data_ptr()
            mb_p_full = st.mb_p_full.data_ptr(); mb_p_empty = st.mb_p_empty.data_ptr()
            mb_alpha_full = st.mb_alpha_full.data_ptr(); mb_alpha_empty = st.mb_alpha_empty.data_ptr()
            mb_o_pv_lo_full = st.mb_o_pv_lo_full.data_ptr(); mb_o_pv_hi_full = st.mb_o_pv_hi_full.data_ptr()
            mb_o_lo_ready = st.mb_o_lo_ready.data_ptr(); mb_o_hi_ready = st.mb_o_hi_ready.data_ptr()
            mb_lse_full = st.mb_lse_full.data_ptr(); mb_lse_empty = st.mb_lse_empty.data_ptr()

            if tidx == Int32(0):
                for s in cutlass.range_constexpr(2):
                    cute.arch.mbarrier_init(mb_q_nope_ready + s, 1)
                    cute.arch.mbarrier_init(mb_q_rope_ready + s, 64)
                    cute.arch.mbarrier_init(mb_q_s2t_done + s, 1)
                    cute.arch.mbarrier_init(mb_o_wb_done + s, 256)
                cute.arch.mbarrier_init(mb_kr_full, 2); cute.arch.mbarrier_init(mb_kr_empty, 1)
                for s in cutlass.range_constexpr(self.reg_stages):
                    cute.arch.mbarrier_init(mb_rm_full + s, 1); cute.arch.mbarrier_init(mb_rm_empty + s, 391)
                for s in cutlass.range_constexpr(self.kv_stages):
                    cute.arch.mbarrier_init(mb_kv_lo_full + s, 4); cute.arch.mbarrier_init(mb_kv_lo_empty + s, 1)
                    cute.arch.mbarrier_init(mb_kv_hi_full + s, 4); cute.arch.mbarrier_init(mb_kv_hi_empty + s, 1)
                cute.arch.mbarrier_init(mb_s_full, 1); cute.arch.mbarrier_init(mb_s_empty, 128)
                cute.arch.mbarrier_init(mb_p_full, 128); cute.arch.mbarrier_init(mb_p_empty, 1)
                cute.arch.mbarrier_init(mb_alpha_full, 128); cute.arch.mbarrier_init(mb_alpha_empty, 256)
                cute.arch.mbarrier_init(mb_o_pv_lo_full, 1); cute.arch.mbarrier_init(mb_o_pv_hi_full, 1)
                cute.arch.mbarrier_init(mb_o_lo_ready, 128); cute.arch.mbarrier_init(mb_o_hi_ready, 128)
                cute.arch.mbarrier_init(mb_lse_full, 128); cute.arch.mbarrier_init(mb_lse_empty, 256)

            tmem_alloc_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=416)
            wg0_bar = pipeline.NamedBarrier(barrier_id=2, num_threads=128)
            tmem_free_bar = pipeline.NamedBarrier(barrier_id=4, num_threads=self.threads_per_cta)
            tmem = cutlass.utils.TmemAllocator(barrier_for_retrieve=tmem_alloc_bar, allocator_warp_id=0, is_two_cta=False)
            cute.arch.mbarrier_init_fence()
            cute.arch.barrier()
            tmem.allocate(self.num_tmem_cols)

            # WG0 (warps 0..3): Softmax with pk4 (-12 regs)
            if warp_idx < Int32(4):
                if cutlass.const_expr(self.regs_wg0 < 96): cute.arch.setmaxregister_decrease(self.regs_wg0)
                if cutlass.const_expr(self.regs_wg0 > 96): cute.arch.setmaxregister_increase(self.regs_wg0)
                head_half = warp_idx & Int32(1); is_hi_half = (warp_idx >> Int32(1)) & Int32(1)
                tmem.wait_for_alloc()
                tmem_base = tmem.retrieve_ptr(self.acc_dtype)
                tS32_fake = mma_o32.make_fragment_C(mma_o32.partition_shape_C((128, 32)))
                tSw_fake = mma_ow.make_fragment_C(mma_ow.partition_shape_C((128, self.wg0_rep)))
                tS_lo32 = cute.make_tensor(tmem_base + 400, tS32_fake.layout)[((None, None), 0, 0)]
                tS_hi32 = cute.make_tensor(tmem_base + 432, tS32_fake.layout)[((None, None), 0, 0)]
                tS_lw_ref = cute.make_tensor(tmem_base + 400, tSw_fake.layout)[((None, None), 0, 0)]
                rep_w = tcgen05.Repetition.x8 if cutlass.const_expr(self.wg0_rep == 8) else tcgen05.Repetition.x16
                tiled_s32 = tcgen05.make_tmem_copy(cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x32), Float32), tS_lo32)
                tiled_sw = tcgen05.make_tmem_copy(cute.make_copy_atom(tcgen05.Ld32x32bOp(rep_w), Float32), tS_lw_ref)
                thr_s32 = tiled_s32.get_slice(tidx); thr_sw = tiled_sw.get_slice(tidx)
                rS = cute.make_rmem_tensor(thr_s32.partition_D(cute.make_identity_tensor((128, 32))).shape, Float32)
                rTmp = cute.make_rmem_tensor(thr_sw.partition_D(cute.make_identity_tensor((128, self.wg0_rep))).shape, Float32)

                h = head_half * Int32(32) + lane_idx; sw_xor = lane_idx & Int32(7)
                neg_inf = Float32(-float("inf")); zero_f = Float32(0.0); one_f = Float32(1.0)
                rm_seq = Int32(0); s_seq = Int32(0); p_seq = Int32(0); alpha_seq = Int32(0); lse_seq = Int32(0)
                n_cw = 32 // self.wg0_rep
                n_vw = self.wg0_rep // 4

                q_idx = bidx
                while q_idx < t_q:
                    for r in cutlass.range(num_regions, unroll=1):
                        rm_st = rm_seq & Int32(1)
                        cute.arch.mbarrier_wait(mb_rm_full + rm_st, (rm_seq >> Int32(1)) & Int32(1))
                        n_act = sRegNAct[rm_st]
                        if n_act > Int32(0):
                            m_cur = neg_inf; l_half = zero_f
                            for step in cutlass.range(n_act, unroll=1):
                                v_mask = sRegVLo[rm_st, step] if is_hi_half == Int32(0) else sRegVHi[rm_st, step]
                                cute.arch.mbarrier_wait(mb_s_full, s_seq & Int32(1))
                                wr_off = Uint32((head_half * Int32(2) + is_hi_half) * Int32(4096) + lane_idx * Int32(128))
                                if is_hi_half == Int32(0):
                                    cute.copy(tiled_s32, thr_s32.partition_S(tS_lo32), rS)
                                    for cw in cutlass.range_constexpr(n_cw):
                                        tSh = cute.make_tensor(tmem_base + 432 + cw * self.wg0_rep, tSw_fake.layout)[((None, None), 0, 0)]
                                        cute.copy(tiled_sw, thr_sw.partition_S(tSh), rTmp)
                                        for v in cutlass.range_constexpr(n_vw):
                                            st_shared_v4_f32(sS_exch_u32 + wr_off + Uint32((Int32(cw*n_vw+v) ^ sw_xor) * Int32(16)), rTmp[v*4+0], rTmp[v*4+1], rTmp[v*4+2], rTmp[v*4+3])
                                else:
                                    for cw in cutlass.range_constexpr(n_cw):
                                        tSl = cute.make_tensor(tmem_base + 400 + cw * self.wg0_rep, tSw_fake.layout)[((None, None), 0, 0)]
                                        cute.copy(tiled_sw, thr_sw.partition_S(tSl), rTmp)
                                        for v in cutlass.range_constexpr(n_vw):
                                            st_shared_v4_f32(sS_exch_u32 + wr_off + Uint32((Int32(cw*n_vw+v) ^ sw_xor) * Int32(16)), rTmp[v*4+0], rTmp[v*4+1], rTmp[v*4+2], rTmp[v*4+3])
                                    cute.copy(tiled_s32, thr_s32.partition_S(tS_hi32), rS)
                                cute.arch.fence_view_async_tmem_load()
                                cute.arch.mbarrier_arrive(mb_s_empty); s_seq = s_seq + Int32(1)
                                wg0_bar.arrive_and_wait()
                                rd_off = Uint32((head_half * Int32(2) + (Int32(1) - is_hi_half)) * Int32(4096) + lane_idx * Int32(128))
                                lmax_unscaled = neg_inf
                                if v_mask == Uint32(0xFFFFFFFF):
                                    for v in cutlass.range_constexpr(8):
                                        p0, p1, p2, p3 = ld_shared_v4_f32(sS_exch_u32 + rd_off + Uint32((Int32(v) ^ sw_xor) * Int32(16)))
                                        s0, s1 = cute.arch.add_packed_f32x2((rS[v*4+0], rS[v*4+1]), (p0, p1))
                                        s2, s3 = cute.arch.add_packed_f32x2((rS[v*4+2], rS[v*4+3]), (p2, p3))
                                        rS[v*4+0] = s0; rS[v*4+1] = s1; rS[v*4+2] = s2; rS[v*4+3] = s3
                                        lmax_unscaled = _max_f32(lmax_unscaled, _max_f32(_max_f32(s0, s1), _max_f32(s2, s3)))
                                else:
                                    for v in cutlass.range_constexpr(8):
                                        p0, p1, p2, p3 = ld_shared_v4_f32(sS_exch_u32 + rd_off + Uint32((Int32(v) ^ sw_xor) * Int32(16)))
                                        s0, s1 = cute.arch.add_packed_f32x2((rS[v*4+0], rS[v*4+1]), (p0, p1))
                                        s2, s3 = cute.arch.add_packed_f32x2((rS[v*4+2], rS[v*4+3]), (p2, p3))
                                        s0 = s0 if ((v_mask >> Uint32(v*4+0)) & Uint32(1)) != Uint32(0) else neg_inf
                                        s1 = s1 if ((v_mask >> Uint32(v*4+1)) & Uint32(1)) != Uint32(0) else neg_inf
                                        s2 = s2 if ((v_mask >> Uint32(v*4+2)) & Uint32(1)) != Uint32(0) else neg_inf
                                        s3 = s3 if ((v_mask >> Uint32(v*4+3)) & Uint32(1)) != Uint32(0) else neg_inf
                                        rS[v*4+0] = s0; rS[v*4+1] = s1; rS[v*4+2] = s2; rS[v*4+3] = s3
                                        lmax_unscaled = _max_f32(lmax_unscaled, _max_f32(_max_f32(s0, s1), _max_f32(s2, s3)))
                                sMaxExch[is_hi_half, h] = _mul_rn(lmax_unscaled, scale_log2) if lmax_unscaled > neg_inf else neg_inf
                                wg0_bar.arrive_and_wait()
                                tmax = _max_f32(sMaxExch[0, h], sMaxExch[1, h])
                                m_new = m_cur; a_val = one_f
                                if step == Int32(0): m_new = tmax; a_val = zero_f
                                else:
                                    if ((m_cur == neg_inf) or (_sub_rn(tmax, m_cur) > Float32(_LAZY_RESCALE_LOG2))) and (tmax > m_cur):
                                        m_new = tmax; a_val = _ex2_ftz(_sub_rn(m_cur, m_new))
                                if step > Int32(0):
                                    if alpha_seq > Int32(0): cute.arch.mbarrier_wait(mb_alpha_empty, (alpha_seq - Int32(1)) & Int32(1))
                                    if is_hi_half == Int32(0):
                                        sAlpha[h] = a_val; any_r = cute.arch.vote_any_sync(a_val != one_f)
                                        if lane_idx == Int32(0): sNeedRescale[head_half] = Int32(1) if any_r else Int32(0)
                                    cute.arch.mbarrier_arrive(mb_alpha_full); alpha_seq = alpha_seq + Int32(1)
                                if p_seq > Int32(0): cute.arch.mbarrier_wait(mb_p_empty, (p_seq - Int32(1)) & Int32(1))
                                neg_m = -m_new; sum_pair = (zero_f, zero_f); h_row_b = h * Int32(128); h_sw = h & Int32(7)
                                if v_mask == Uint32(0xFFFFFFFF):
                                    for v in cutlass.range_constexpr(4):
                                        b = v * 8
                                        e0, e1 = cute.arch.fma_packed_f32x2((rS[b+0], rS[b+1]), (scale_log2, scale_log2), (neg_m, neg_m))
                                        e2, e3 = cute.arch.fma_packed_f32x2((rS[b+2], rS[b+3]), (scale_log2, scale_log2), (neg_m, neg_m))
                                        e4, e5 = cute.arch.fma_packed_f32x2((rS[b+4], rS[b+5]), (scale_log2, scale_log2), (neg_m, neg_m))
                                        e6, e7 = cute.arch.fma_packed_f32x2((rS[b+6], rS[b+7]), (scale_log2, scale_log2), (neg_m, neg_m))
                                        p0 = _ex2_ftz(e0); p1 = _ex2_ftz(e1); p2 = _ex2_ftz(e2); p3 = _ex2_ftz(e3)
                                        p4 = _ex2_ftz(e4); p5 = _ex2_ftz(e5); p6 = _ex2_ftz(e6); p7 = _ex2_ftz(e7)
                                        sum_pair = cute.arch.add_packed_f32x2(sum_pair, (p0, p1))
                                        sum_pair = cute.arch.add_packed_f32x2(sum_pair, (p2, p3))
                                        sum_pair = cute.arch.add_packed_f32x2(sum_pair, (p4, p5))
                                        sum_pair = cute.arch.add_packed_f32x2(sum_pair, (p6, p7))
                                        _st_shared_v4_u32(sP_u32 + Uint32(h_row_b + ((is_hi_half * Int32(4) + Int32(v)) ^ h_sw) * Int32(16)),
                                            _pack_bf16x2(p0, p1), _pack_bf16x2(p2, p3), _pack_bf16x2(p4, p5), _pack_bf16x2(p6, p7))
                                else:
                                    for v in cutlass.range_constexpr(4):
                                        b = v * 8
                                        e0, e1 = cute.arch.fma_packed_f32x2((rS[b+0], rS[b+1]), (scale_log2, scale_log2), (neg_m, neg_m))
                                        e2, e3 = cute.arch.fma_packed_f32x2((rS[b+2], rS[b+3]), (scale_log2, scale_log2), (neg_m, neg_m))
                                        e4, e5 = cute.arch.fma_packed_f32x2((rS[b+4], rS[b+5]), (scale_log2, scale_log2), (neg_m, neg_m))
                                        e6, e7 = cute.arch.fma_packed_f32x2((rS[b+6], rS[b+7]), (scale_log2, scale_log2), (neg_m, neg_m))
                                        p0 = _ex2_ftz(e0) if ((v_mask >> Uint32(b+0)) & Uint32(1)) != Uint32(0) else zero_f
                                        p1 = _ex2_ftz(e1) if ((v_mask >> Uint32(b+1)) & Uint32(1)) != Uint32(0) else zero_f
                                        p2 = _ex2_ftz(e2) if ((v_mask >> Uint32(b+2)) & Uint32(1)) != Uint32(0) else zero_f
                                        p3 = _ex2_ftz(e3) if ((v_mask >> Uint32(b+3)) & Uint32(1)) != Uint32(0) else zero_f
                                        p4 = _ex2_ftz(e4) if ((v_mask >> Uint32(b+4)) & Uint32(1)) != Uint32(0) else zero_f
                                        p5 = _ex2_ftz(e5) if ((v_mask >> Uint32(b+5)) & Uint32(1)) != Uint32(0) else zero_f
                                        p6 = _ex2_ftz(e6) if ((v_mask >> Uint32(b+6)) & Uint32(1)) != Uint32(0) else zero_f
                                        p7 = _ex2_ftz(e7) if ((v_mask >> Uint32(b+7)) & Uint32(1)) != Uint32(0) else zero_f
                                        sum_pair = cute.arch.add_packed_f32x2(sum_pair, (p0, p1))
                                        sum_pair = cute.arch.add_packed_f32x2(sum_pair, (p2, p3))
                                        sum_pair = cute.arch.add_packed_f32x2(sum_pair, (p4, p5))
                                        sum_pair = cute.arch.add_packed_f32x2(sum_pair, (p6, p7))
                                        _st_shared_v4_u32(sP_u32 + Uint32(h_row_b + ((is_hi_half * Int32(4) + Int32(v)) ^ h_sw) * Int32(16)),
                                            _pack_bf16x2(p0, p1), _pack_bf16x2(p2, p3), _pack_bf16x2(p4, p5), _pack_bf16x2(p6, p7))
                                lsum = _add_rn(sum_pair[0], sum_pair[1])
                                l_half = lsum if step == Int32(0) else _add_rn(_mul_rn(l_half, a_val), lsum)
                                m_cur = m_new
                                cute.arch.fence_proxy("async.shared", space="cta")
                                cute.arch.mbarrier_arrive(mb_p_full); p_seq = p_seq + Int32(1)
                            if is_hi_half != Int32(0): sSumExch[h] = l_half
                            wg0_bar.arrive_and_wait()
                            if lse_seq > Int32(0): cute.arch.mbarrier_wait(mb_lse_empty, (lse_seq - Int32(1)) & Int32(1))
                            if is_hi_half == Int32(0):
                                l_tot_r = _add_rn(l_half, sSumExch[h])
                                sInvL[h] = _rcp_rn(l_tot_r) if l_tot_r > zero_f else zero_f
                                sLseR[h] = _add_rn(m_cur, _nv_log2f(l_tot_r)) if l_tot_r > zero_f else neg_inf
                            cute.arch.mbarrier_arrive(mb_lse_full); lse_seq = lse_seq + Int32(1)
                        cute.arch.mbarrier_arrive(mb_rm_empty + rm_st); rm_seq = rm_seq + Int32(1)
                    q_idx = q_idx + gdim
                tmem.relinquish_alloc_permit()
                tmem_free_bar.arrive_and_wait()
                tmem.free(tmem.retrieve_ptr(self.acc_dtype))

            elif warp_idx < Int32(8):
                cute.arch.setmaxregister_increase(self.regs_wg1)
                self._corr_wg(tmem, mma_o8, mOut, mLse, sK_nope_u32, sRegNAct, sAlpha, sNeedRescale, sInvL, sLseR,
                              mb_rm_full, mb_rm_empty, mb_alpha_full, mb_alpha_empty, mb_o_pv_lo_full, mb_o_lo_ready, mb_lse_full, mb_lse_empty,
                              mb_o_wb_done, t_q, num_heads, num_regions, return_lse, out_st_t, out_st_h, lse_st_t, lse_st_h,
                              bidx, gdim, tidx - Int32(128), warp_idx - Int32(4), lane_idx, False)
                tmem_free_bar.arrive_and_wait()

            elif warp_idx < Int32(12):
                cute.arch.setmaxregister_increase(self.regs_wg2)
                self._corr_wg(tmem, mma_o8, mOut, mLse, sK_nope_u32, sRegNAct, sAlpha, sNeedRescale, sInvL, sLseR,
                              mb_rm_full, mb_rm_empty, mb_alpha_full, mb_alpha_empty, mb_o_pv_hi_full, mb_o_hi_ready, mb_lse_full, mb_lse_empty,
                              mb_o_wb_done, t_q, num_heads, num_regions, return_lse, out_st_t, out_st_h, lse_st_t, lse_st_h,
                              bidx, gdim, tidx - Int32(256), warp_idx - Int32(8), lane_idx, True)
                tmem_free_bar.arrive_and_wait()

            elif warp_idx < Int32(16):
                cute.arch.setmaxregister_decrease(self.regs_wg3)
                desc128 = copy_utils.get_tma_desc_addr(tma_kv128)
                lw = warp_idx - Int32(12); g_start = lw * Int32(4); row_off = lw * Int32(16)
                rm_seq = Int32(0); global_tile = Int32(0)
                q_cnt = Int32(0); q_idx = bidx
                while q_idx < t_q:
                    tok64 = Int64(t_q - Int32(1) - q_idx)
                    q_slot = q_cnt & Int32(1); q_slot_ph = (q_cnt >> Int32(1)) & Int32(1)
                    q_stage = Int32(2) if q_cnt == Int32(0) else ((global_tile + Int32(1)) % Int32(3))
                    o_stage = (global_tile + Int32(2)) % Int32(3)
                    o_slot = (q_cnt + Int32(1)) & Int32(1); o_slot_ph = ((q_cnt - Int32(1)) >> Int32(1)) & Int32(1)
                    q_pend = Int32(1); o_pend = Int32(1) if q_cnt > Int32(0) else Int32(0)

                    for r in cutlass.range(num_regions, unroll=1):
                        r_base = r * Int32(512); rm_st = rm_seq & Int32(1)
                        cute.arch.mbarrier_wait(mb_rm_full + rm_st, (rm_seq >> Int32(1)) & Int32(1))
                        n_act = sRegNAct[rm_st]
                        for step in cutlass.range(n_act, unroll=1):
                            kv_st = global_tile % Int32(3)
                            kv_ph = (global_tile // Int32(3)) & Int32(1)
                            slot_b = r_base + Int32(sRegSubs[rm_st, step]) * Int32(64) + row_off
                            my_row = Int32(-1)
                            if lane_idx < Int32(16):
                                sl = slot_b + lane_idx
                                if sl < k_top:
                                    if cutlass.const_expr(self.tk_nc):
                                        raw = _ld_global_nc_s32(Int64(mTopK.iterator.toint()) + (tok64 * Int64(k_top) + Int64(sl)) * Int64(4))
                                    else:
                                        raw = mTopK[tok64, Int64(sl)]
                                    if raw >= Int32(0) and raw < t_kv: my_row = raw
                            if global_tile >= Int32(3):
                                cute.arch.mbarrier_wait(mb_kv_lo_empty + kv_st, kv_ph ^ Int32(1))
                            if q_pend != Int32(0) and kv_st == q_stage:
                                cute.arch.mbarrier_wait(mb_q_s2t_done + q_slot, q_slot_ph); q_pend = Int32(0)
                            if o_pend != Int32(0) and kv_st == o_stage:
                                cute.arch.mbarrier_wait(mb_o_wb_done + o_slot, o_slot_ph); o_pend = Int32(0)
                            mb_lo = mb_kv_lo_full + kv_st
                            with cute.arch.elect_one(): cute.arch.mbarrier_arrive_and_expect_tx(mb_lo, (64 * 256 * 2) // 4)
                            if cutlass.const_expr(self.ksub_outer):
                                for k_sub in cutlass.range_constexpr(4):
                                    for gl in cutlass.range_constexpr(4):
                                        rows4 = [cute.arch.shuffle_sync(my_row, gl*4+j) for j in range(4)]
                                        g4 = g_start + Int32(gl)
                                        with cute.arch.elect_one():
                                            if cutlass.const_expr(self.kv_evict_last):
                                                _tma_gather4_evict_last(desc128, sK_nope_flat[g4, k_sub, None, kv_st].iterator, mb_lo, Int32(k_sub * 64), rows4)
                                            else:
                                                copy_utils.tma_gather4_load(desc128, sK_nope_flat[g4, k_sub, None, kv_st].iterator, mb_lo, Int32(k_sub * 64), rows4)
                            else:
                                for gl in cutlass.range_constexpr(4):
                                    rows4 = [cute.arch.shuffle_sync(my_row, gl*4+j) for j in range(4)]
                                    g4 = g_start + Int32(gl)
                                    with cute.arch.elect_one():
                                        for k_sub in cutlass.range_constexpr(4):
                                            if cutlass.const_expr(self.kv_evict_last):
                                                _tma_gather4_evict_last(desc128, sK_nope_flat[g4, k_sub, None, kv_st].iterator, mb_lo, Int32(k_sub * 64), rows4)
                                            else:
                                                copy_utils.tma_gather4_load(desc128, sK_nope_flat[g4, k_sub, None, kv_st].iterator, mb_lo, Int32(k_sub * 64), rows4)
                            if global_tile >= Int32(3):
                                cute.arch.mbarrier_wait(mb_kv_hi_empty + kv_st, kv_ph ^ Int32(1))
                            mb_hi = mb_kv_hi_full + kv_st
                            with cute.arch.elect_one(): cute.arch.mbarrier_arrive_and_expect_tx(mb_hi, (64 * 256 * 2) // 4)
                            if cutlass.const_expr(self.ksub_outer):
                                for k_sub in cutlass.range_constexpr(4, 8):
                                    for gl in cutlass.range_constexpr(4):
                                        rows4 = [cute.arch.shuffle_sync(my_row, gl*4+j) for j in range(4)]
                                        g4 = g_start + Int32(gl)
                                        with cute.arch.elect_one():
                                            if cutlass.const_expr(self.kv_evict_last):
                                                _tma_gather4_evict_last(desc128, sK_nope_flat[g4, k_sub, None, kv_st].iterator, mb_hi, Int32(k_sub * 64), rows4)
                                            else:
                                                copy_utils.tma_gather4_load(desc128, sK_nope_flat[g4, k_sub, None, kv_st].iterator, mb_hi, Int32(k_sub * 64), rows4)
                            else:
                                for gl in cutlass.range_constexpr(4):
                                    rows4 = [cute.arch.shuffle_sync(my_row, gl*4+j) for j in range(4)]
                                    g4 = g_start + Int32(gl)
                                    with cute.arch.elect_one():
                                        for k_sub in cutlass.range_constexpr(4, 8):
                                            if cutlass.const_expr(self.kv_evict_last):
                                                _tma_gather4_evict_last(desc128, sK_nope_flat[g4, k_sub, None, kv_st].iterator, mb_hi, Int32(k_sub * 64), rows4)
                                            else:
                                                copy_utils.tma_gather4_load(desc128, sK_nope_flat[g4, k_sub, None, kv_st].iterator, mb_hi, Int32(k_sub * 64), rows4)
                            global_tile = global_tile + Int32(1)
                        with cute.arch.elect_one(): cute.arch.mbarrier_arrive(mb_rm_empty + rm_st)
                        rm_seq = rm_seq + Int32(1)
                    if q_pend != Int32(0): cute.arch.mbarrier_wait(mb_q_s2t_done + q_slot, q_slot_ph)
                    if o_pend != Int32(0): cute.arch.mbarrier_wait(mb_o_wb_done + o_slot, o_slot_ph)
                    q_cnt = q_cnt + Int32(1); q_idx = q_idx + gdim
                tmem_free_bar.arrive_and_wait()

            else:
                cute.arch.setmaxregister_decrease(self.regs_wg4)
                if warp_idx == Int32(16):
                    tmem.wait_for_alloc()
                    tmem_base = tmem.retrieve_ptr(self.acc_dtype)
                    sQr_t = st.sK_rope.get_tensor(q_rope_s2t.outer, swizzle=q_rope_s2t.inner)
                    tQr = cute.make_tensor(cute.recast_ptr(tmem_base + 384, dtype=self.dtype), cute.make_layout((128, 32), stride=(131072, 1)))
                    tQn = cute.make_tensor(cute.recast_ptr(tmem_base + 256, dtype=self.dtype), cute.make_layout((128, 256), stride=(131072, 1)))
                    cp_atom = cute.make_copy_atom(tcgen05.Cp128x256bOp(tcgen05.CtaGroup.ONE), self.dtype)
                    tS_addr = Int32((tmem_base + 400).toint()); tQ_addr = Int32((tmem_base + 256).toint())
                    tO_lo_addr = Int32((tmem_base + 0).toint()); tO_hi_addr = Int32((tmem_base + 128).toint())
                    idesc_qk = Int32(_pack_idesc_bf16(64, 128, a_major_mn=False, b_major_mn=False))
                    idesc_pv = Int32(_pack_idesc_bf16(64, 256, a_major_mn=False, b_major_mn=True))

                    rm_seq = Int32(0); global_tile = Int32(0); pv_tile = Int32(0); kr_seq = Int32(0)
                    s_seq = Int32(0); p_seq = Int32(0); o_ready_seq = Int32(0)
                    q_cnt = Int32(0); q_idx = bidx
                    while q_idx < t_q:
                        tok = t_q - Int32(1) - q_idx
                        q_slot = q_cnt & Int32(1); q_slot_ph = (q_cnt >> Int32(1)) & Int32(1)
                        q_stage = Int32(2) if q_cnt == Int32(0) else ((global_tile + Int32(1)) % Int32(3))
                        if q_cnt > Int32(0):
                            prev_slot = (q_cnt - Int32(1)) & Int32(1)
                            prev_ph = ((q_cnt - Int32(1)) >> Int32(1)) & Int32(1)
                            cute.arch.mbarrier_wait(mb_q_s2t_done + prev_slot, prev_ph)
                        if q_cnt >= Int32(2):
                            cute.arch.mbarrier_wait(mb_o_wb_done + q_slot, q_slot_ph ^ Int32(1))
                        if global_tile >= Int32(2):
                            prev_pv_ph = ((global_tile - Int32(2)) // Int32(3)) & Int32(1)
                            cute.arch.mbarrier_wait(mb_kv_lo_empty + q_stage, prev_pv_ph)
                            cute.arch.mbarrier_wait(mb_kv_hi_empty + q_stage, prev_pv_ph)
                        # Issue 64 KiB bulk TMA_Q into q_stage (zero regs, overlaps O_prev epilogue!)
                        mb_qn = mb_q_nope_ready + q_slot
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive_and_expect_tx(mb_qn, 64 * 512 * 2)
                        sQn_base = st.sK_nope.data_ptr() + q_stage * Int32(64 * 512)
                        for blk in cutlass.range_constexpr(8):
                            s_blk = cute.make_tensor(cute.recast_ptr(sQn_base + blk * 4096, q_tma_smem_layout.inner), q_tma_smem_layout.outer)
                            g_blk = cute.local_tile(gQ_tma, (64, 64), (tok, blk))
                            tQs, tQg = cpasync.tma_partition(tma_q128, 0, cute.make_layout(1),
                                cute.group_modes(s_blk, 0, cute.rank(s_blk)), cute.group_modes(g_blk, 0, cute.rank(g_blk)))
                            cute.copy(tma_q128, tQg, tQs, tma_bar_ptr=mb_qn, cache_policy=Int64(_EVICT_FIRST))

                        cute.arch.mbarrier_wait(mb_q_rope_ready + q_slot, q_slot_ph)
                        for k16 in cutlass.range_constexpr(2):
                            s_tile = cute.filter_zeros(cute.local_tile(sQr_t, (128, 16), (0, k16)))
                            t_tile = cute.filter_zeros(cute.local_tile(tQr, (128, 16), (0, k16)))
                            s2t = tcgen05.make_s2t_copy(cp_atom, t_tile); sl = s2t.get_slice(0)
                            cute.copy(s2t, tcgen05.get_s2t_smem_desc_tensor(s2t, sl.partition_S(s_tile)), sl.partition_D(t_tile))
                        with cute.arch.elect_one(): tcgen05.commit(mb_kr_empty)

                        cute.arch.mbarrier_wait(mb_qn, q_slot_ph)
                        sQn_sw = cute.make_tensor(cute.recast_ptr(sQn_base, q_nope_s2t.inner), q_nope_s2t.outer)
                        for k16 in cutlass.range_constexpr(16):
                            s_tile = cute.filter_zeros(cute.local_tile(sQn_sw, (128, 16), (0, k16)))
                            t_tile = cute.filter_zeros(cute.local_tile(tQn, (128, 16), (0, k16)))
                            s2t = tcgen05.make_s2t_copy(cp_atom, t_tile); sl = s2t.get_slice(0)
                            cute.copy(s2t, tcgen05.get_s2t_smem_desc_tensor(s2t, sl.partition_S(s_tile)), sl.partition_D(t_tile))
                        with cute.arch.elect_one(): tcgen05.commit(mb_q_s2t_done + q_slot)

                        pend = Int32(0); pend_first = Int32(0)
                        for r in cutlass.range(num_regions, unroll=1):
                            rm_st = rm_seq & Int32(1)
                            cute.arch.mbarrier_wait(mb_rm_full + rm_st, (rm_seq >> Int32(1)) & Int32(1))
                            n_act = sRegNAct[rm_st]
                            for step in cutlass.range(n_act, unroll=1):
                                kv_st = global_tile % Int32(3)
                                kv_ph = (global_tile // Int32(3)) & Int32(1)
                                if s_seq > Int32(0): cute.arch.mbarrier_wait(mb_s_empty, (s_seq - Int32(1)) & Int32(1))
                                cute.arch.mbarrier_wait(mb_kr_full, kr_seq & Int32(1))
                                with cute.arch.elect_one():
                                    for kb in cutlass.range_constexpr(2):
                                        b_lo, b_hi = _make_smem_desc_lo_hi(sK_rope_u32 + Uint32(kb * 32), 16, 512, 4)
                                        _mma_ws_ts(tS_addr, tQ_addr + Int32(128 + kb * 8), b_lo, b_hi, idesc_qk, Int32(0 if kb == 0 else 1))
                                    tcgen05.commit(mb_kr_empty)
                                stage_b = Uint32(kv_st * Int32(65536))
                                cute.arch.mbarrier_wait(mb_kv_lo_full + kv_st, kv_ph)
                                with cute.arch.elect_one():
                                    for c in cutlass.range_constexpr(2):
                                        for kb in cutlass.range_constexpr(4):
                                            b_lo, b_hi = _make_smem_desc_lo_hi(sK_nope_u32 + stage_b + Uint32(c*16384 + kb*32), 16, 1024, 2)
                                            _mma_ws_ts(tS_addr, tQ_addr + Int32((c*4 + kb)*8), b_lo, b_hi, idesc_qk, Int32(1))
                                cute.arch.mbarrier_wait(mb_kv_hi_full + kv_st, kv_ph)
                                with cute.arch.elect_one():
                                    for c in cutlass.range_constexpr(2, 4):
                                        for kb in cutlass.range_constexpr(4):
                                            b_lo, b_hi = _make_smem_desc_lo_hi(sK_nope_u32 + stage_b + Uint32(c*16384 + kb*32), 16, 1024, 2)
                                            _mma_ws_ts(tS_addr, tQ_addr + Int32((c*4 + kb)*8), b_lo, b_hi, idesc_qk, Int32(1))
                                    tcgen05.commit(mb_s_full)
                                s_seq = s_seq + Int32(1); kr_seq = kr_seq + Int32(1); global_tile = global_tile + Int32(1)
                                if pend != Int32(0):
                                    pv_st = pv_tile % Int32(3)
                                    cute.arch.mbarrier_wait(mb_p_full, p_seq & Int32(1))
                                    pv_b = Uint32(pv_st * Int32(65536))
                                    if o_ready_seq > Int32(0): cute.arch.mbarrier_wait(mb_o_lo_ready, (o_ready_seq - Int32(1)) & Int32(1))
                                    with cute.arch.elect_one():
                                        for kb in cutlass.range_constexpr(4):
                                            a_lo, a_hi = _make_smem_desc_lo_hi(sP_u32 + Uint32(kb*32), 16, 1024, 2)
                                            b0_lo, b0_hi = _make_smem_desc_lo_hi(sK_nope_u32 + pv_b + Uint32(kb*2048), 8192, 1024, 2)
                                            _mma_ws_ss(tO_lo_addr, a_lo, a_hi, b0_lo, b0_hi, idesc_pv, Int32(0) if (pend_first != Int32(0) and cutlass.const_expr(kb == 0)) else Int32(1))
                                        tcgen05.commit(mb_kv_lo_empty + pv_st); tcgen05.commit(mb_o_pv_lo_full)
                                    if o_ready_seq > Int32(0): cute.arch.mbarrier_wait(mb_o_hi_ready, (o_ready_seq - Int32(1)) & Int32(1))
                                    with cute.arch.elect_one():
                                        for kb in cutlass.range_constexpr(4):
                                            a_lo, a_hi = _make_smem_desc_lo_hi(sP_u32 + Uint32(kb*32), 16, 1024, 2)
                                            b1_lo, b1_hi = _make_smem_desc_lo_hi(sK_nope_u32 + pv_b + Uint32(32768 + kb*2048), 8192, 1024, 2)
                                            _mma_ws_ss(tO_hi_addr, a_lo, a_hi, b1_lo, b1_hi, idesc_pv, Int32(0) if (pend_first != Int32(0) and cutlass.const_expr(kb == 0)) else Int32(1))
                                        tcgen05.commit(mb_kv_hi_empty + pv_st); tcgen05.commit(mb_p_empty); tcgen05.commit(mb_o_pv_hi_full)
                                    o_ready_seq = o_ready_seq + Int32(1); p_seq = p_seq + Int32(1); pv_tile = pv_tile + Int32(1)
                                pend = Int32(1); pend_first = Int32(1) if step == Int32(0) else Int32(0)
                            if n_act == Int32(0) and pend != Int32(0):
                                pv_st = pv_tile % Int32(3)
                                cute.arch.mbarrier_wait(mb_p_full, p_seq & Int32(1))
                                pv_b = Uint32(pv_st * Int32(65536))
                                if o_ready_seq > Int32(0): cute.arch.mbarrier_wait(mb_o_lo_ready, (o_ready_seq - Int32(1)) & Int32(1))
                                with cute.arch.elect_one():
                                    for kb in cutlass.range_constexpr(4):
                                        a_lo, a_hi = _make_smem_desc_lo_hi(sP_u32 + Uint32(kb*32), 16, 1024, 2)
                                        b0_lo, b0_hi = _make_smem_desc_lo_hi(sK_nope_u32 + pv_b + Uint32(kb*2048), 8192, 1024, 2)
                                        _mma_ws_ss(tO_lo_addr, a_lo, a_hi, b0_lo, b0_hi, idesc_pv, Int32(0) if (pend_first != Int32(0) and cutlass.const_expr(kb == 0)) else Int32(1))
                                    tcgen05.commit(mb_kv_lo_empty + pv_st); tcgen05.commit(mb_o_pv_lo_full)
                                if o_ready_seq > Int32(0): cute.arch.mbarrier_wait(mb_o_hi_ready, (o_ready_seq - Int32(1)) & Int32(1))
                                with cute.arch.elect_one():
                                    for kb in cutlass.range_constexpr(4):
                                        a_lo, a_hi = _make_smem_desc_lo_hi(sP_u32 + Uint32(kb*32), 16, 1024, 2)
                                        b1_lo, b1_hi = _make_smem_desc_lo_hi(sK_nope_u32 + pv_b + Uint32(32768 + kb*2048), 8192, 1024, 2)
                                        _mma_ws_ss(tO_hi_addr, a_lo, a_hi, b1_lo, b1_hi, idesc_pv, Int32(0) if (pend_first != Int32(0) and cutlass.const_expr(kb == 0)) else Int32(1))
                                    tcgen05.commit(mb_kv_hi_empty + pv_st); tcgen05.commit(mb_p_empty); tcgen05.commit(mb_o_pv_hi_full)
                                o_ready_seq = o_ready_seq + Int32(1); p_seq = p_seq + Int32(1); pv_tile = pv_tile + Int32(1); pend = Int32(0)
                            with cute.arch.elect_one(): cute.arch.mbarrier_arrive(mb_rm_empty + rm_st)
                            rm_seq = rm_seq + Int32(1)
                        if pend != Int32(0):
                            pv_st = pv_tile % Int32(3)
                            cute.arch.mbarrier_wait(mb_p_full, p_seq & Int32(1))
                            pv_b = Uint32(pv_st * Int32(65536))
                            if o_ready_seq > Int32(0): cute.arch.mbarrier_wait(mb_o_lo_ready, (o_ready_seq - Int32(1)) & Int32(1))
                            with cute.arch.elect_one():
                                for kb in cutlass.range_constexpr(4):
                                    a_lo, a_hi = _make_smem_desc_lo_hi(sP_u32 + Uint32(kb*32), 16, 1024, 2)
                                    b0_lo, b0_hi = _make_smem_desc_lo_hi(sK_nope_u32 + pv_b + Uint32(kb*2048), 8192, 1024, 2)
                                    _mma_ws_ss(tO_lo_addr, a_lo, a_hi, b0_lo, b0_hi, idesc_pv, Int32(0) if (pend_first != Int32(0) and cutlass.const_expr(kb == 0)) else Int32(1))
                                tcgen05.commit(mb_kv_lo_empty + pv_st); tcgen05.commit(mb_o_pv_lo_full)
                            if o_ready_seq > Int32(0): cute.arch.mbarrier_wait(mb_o_hi_ready, (o_ready_seq - Int32(1)) & Int32(1))
                            with cute.arch.elect_one():
                                for kb in cutlass.range_constexpr(4):
                                    a_lo, a_hi = _make_smem_desc_lo_hi(sP_u32 + Uint32(kb*32), 16, 1024, 2)
                                    b1_lo, b1_hi = _make_smem_desc_lo_hi(sK_nope_u32 + pv_b + Uint32(32768 + kb*2048), 8192, 1024, 2)
                                    _mma_ws_ss(tO_hi_addr, a_lo, a_hi, b1_lo, b1_hi, idesc_pv, Int32(0) if (pend_first != Int32(0) and cutlass.const_expr(kb == 0)) else Int32(1))
                                tcgen05.commit(mb_kv_hi_empty + pv_st); tcgen05.commit(mb_p_empty); tcgen05.commit(mb_o_pv_hi_full)
                            o_ready_seq = o_ready_seq + Int32(1); p_seq = p_seq + Int32(1); pv_tile = pv_tile + Int32(1)
                        q_cnt = q_cnt + Int32(1); q_idx = q_idx + gdim

                elif warp_idx == Int32(17):
                    rm_seq = Int32(0); q_idx = bidx
                    while q_idx < t_q:
                        tok64 = Int64(t_q - Int32(1) - q_idx)
                        for r in cutlass.range(num_regions, unroll=1):
                            r_base = r * Int32(512); rm_st = rm_seq & Int32(1)
                            if rm_seq >= Int32(2):
                                cute.arch.mbarrier_wait(mb_rm_empty + rm_st, ((rm_seq >> Int32(1)) ^ Int32(1)) & Int32(1))
                            n_act = Int32(0)
                            for sub in cutlass.range_constexpr(8):
                                s_b = r_base + Int32(sub * 64)
                                klo = Int32(-1); sl0 = s_b + lane_idx
                                if sl0 < k_top:
                                    if cutlass.const_expr(self.tk_nc):
                                        raw0 = _ld_global_nc_s32(Int64(mTopK.iterator.toint()) + (tok64 * Int64(k_top) + Int64(sl0)) * Int64(4))
                                    else:
                                        raw0 = mTopK[tok64, Int64(sl0)]
                                    if raw0 >= Int32(0) and raw0 < t_kv: klo = raw0
                                khi = Int32(-1); sl1 = s_b + Int32(32) + lane_idx
                                if sl1 < k_top:
                                    if cutlass.const_expr(self.tk_nc):
                                        raw1 = _ld_global_nc_s32(Int64(mTopK.iterator.toint()) + (tok64 * Int64(k_top) + Int64(sl1)) * Int64(4))
                                    else:
                                        raw1 = mTopK[tok64, Int64(sl1)]
                                    if raw1 >= Int32(0) and raw1 < t_kv: khi = raw1
                                vl = Uint32(cute.arch.vote_ballot_sync(klo >= Int32(0)))
                                vh = Uint32(cute.arch.vote_ballot_sync(khi >= Int32(0)))
                                if (vl | vh) != Uint32(0):
                                    if lane_idx == Int32(0): sRegSubs[rm_st, n_act] = cutlass.Int16(sub); sRegVLo[rm_st, n_act] = vl; sRegVHi[rm_st, n_act] = vh
                                    n_act = n_act + Int32(1)
                            if lane_idx == Int32(0): sRegNAct[rm_st] = n_act; cute.arch.mbarrier_arrive(mb_rm_full + rm_st)
                            rm_seq = rm_seq + Int32(1)
                        q_idx = q_idx + gdim
                else:
                    is_w19 = warp_idx == Int32(19); desc64 = copy_utils.get_tma_desc_addr(tma_kv64)
                    half_r = Int32(32) if is_w19 else Int32(0); g_off = Int32(8) if is_w19 else Int32(0)
                    rm_seq = Int32(0); kr_seq = Int32(0); q_cnt = Int32(0); q_idx = bidx
                    q_ltidx = (Int32(32) if is_w19 else Int32(0)) + lane_idx
                    qv8 = q_ltidx & Int32(7); qslab_r = qv8 >> Int32(2); qv4 = qv8 & Int32(3)
                    while q_idx < t_q:
                        tok64 = Int64(t_q - Int32(1) - q_idx); q_slot = q_cnt & Int32(1)
                        if q_cnt > Int32(0):
                            cute.arch.mbarrier_wait(mb_kr_empty, kr_seq & Int32(1))
                            kr_seq = kr_seq + Int32(1)
                        # 64 threads load 64x64 Q_rope (8 KiB) via _cp_async_cg_ef_16 into sK_rope (8x each)!
                        z0 = Float32(0.0)
                        for hp in cutlass.range_constexpr(8):
                            qh = (q_ltidx >> Int32(3)) + Int32(hp * 8)
                            qsr_off = Uint32(qslab_r * Int32(4096) + qh * Int32(64) + (qv4 ^ ((qh >> Int32(1)) & Int32(3))) * Int32(16))
                            if qh < num_heads:
                                g_qp = Int64(mQp.iterator.toint()) + (tok64 * qp_st_t + Int64(qh) * qp_st_h) * Int64(2) + Int64(qslab_r * Int32(64) + qv4 * Int32(16))
                                _cp_async_cg_ef_16(sK_rope_u32 + qsr_off, g_qp)
                            else:
                                st_shared_v4_f32(sK_rope_u32 + qsr_off, z0, z0, z0, z0)
                        cp_async_commit(); cp_async_wait_group(0)
                        cute.arch.fence_proxy("async.shared", space="cta")
                        cute.arch.mbarrier_arrive(mb_q_rope_ready + q_slot)

                        for r in cutlass.range(num_regions, unroll=1):
                            r_base = r * Int32(512); rm_st = rm_seq & Int32(1)
                            cute.arch.mbarrier_wait(mb_rm_full + rm_st, (rm_seq >> Int32(1)) & Int32(1))
                            n_act = sRegNAct[rm_st]
                            for step in cutlass.range(n_act, unroll=1):
                                sl = r_base + Int32(sRegSubs[rm_st, step]) * Int32(64) + half_r + lane_idx
                                kr_my = Int32(-1)
                                if sl < k_top:
                                    if cutlass.const_expr(self.tk_nc):
                                        raw = _ld_global_nc_s32(Int64(mTopK.iterator.toint()) + (tok64 * Int64(k_top) + Int64(sl)) * Int64(4))
                                    else:
                                        raw = mTopK[tok64, Int64(sl)]
                                    if raw >= Int32(0) and raw < t_kv: kr_my = raw
                                cute.arch.mbarrier_wait(mb_kr_empty, kr_seq & Int32(1))
                                with cute.arch.elect_one(): cute.arch.mbarrier_arrive_and_expect_tx(mb_kr_full, (64 * 64 * 2) // 2)
                                for gl in cutlass.range_constexpr(8):
                                    rows4 = [cute.arch.shuffle_sync(kr_my, gl*4+j) for j in range(4)]
                                    g4 = g_off + Int32(gl)
                                    with cute.arch.elect_one():
                                        if cutlass.const_expr(self.kv_evict_last):
                                            _tma_gather4_evict_last(desc64, sK_rope_flat[g4, 0, None, 0].iterator, mb_kr_full, Int32(512), rows4)
                                            _tma_gather4_evict_last(desc64, sK_rope_flat[g4, 1, None, 0].iterator, mb_kr_full, Int32(544), rows4)
                                        else:
                                            copy_utils.tma_gather4_load(desc64, sK_rope_flat[g4, 0, None, 0].iterator, mb_kr_full, Int32(512), rows4)
                                            copy_utils.tma_gather4_load(desc64, sK_rope_flat[g4, 1, None, 0].iterator, mb_kr_full, Int32(544), rows4)
                                kr_seq = kr_seq + Int32(1)
                            with cute.arch.elect_one(): cute.arch.mbarrier_arrive(mb_rm_empty + rm_st)
                            rm_seq = rm_seq + Int32(1)
                        q_cnt = q_cnt + Int32(1); q_idx = q_idx + gdim
                tmem_free_bar.arrive_and_wait()




def _get_sparse_mla_persist_cute_kernel(
    regs: tuple[int, int, int, int, int],
    wg0_rep: int,
    opt_level: int,
    ksub_outer: bool = False,
    tk_nc: bool = False,
    kv_evict_last: bool = False,
) -> Any:
    opt_str = f"--opt-level {int(opt_level)} --enable-tvm-ffi"
    key = (
        "glm5_sparse_mla_persist_sm100_v3",
        tuple(int(x) for x in regs),
        int(wg0_rep),
        int(opt_level),
        bool(ksub_outer),
        bool(tk_nc),
        bool(kv_evict_last),
    )
    lock, cache = _compiled_cache()
    cached = cache.get(key)
    if cached is not None:
        return cached
    with lock:
        cached = cache.get(key)
        if cached is not None:
            return cached

        def _build() -> Any:
            fq2 = cute.runtime.make_fake_tensor(
                cutlass.BFloat16,
                (cute.sym_int64(), GLM5_MLA_KV_LORA_RANK),
                (GLM5_MLA_KV_LORA_RANK, 1),
                assumed_align=16,
            )
            f3d = lambda dt: cute.runtime.make_fake_tensor(
                dt,
                (cute.sym_int64(), cute.sym_int64(), cute.sym_int64()),
                (cute.sym_int64(), cute.sym_int64(), 1),
                assumed_align=16,
            )
            fkv = cute.runtime.make_fake_tensor(
                cutlass.BFloat16,
                (cute.sym_int64(), _ABSORBED_QK_DIM),
                (cute.sym_int64(), 1),
                assumed_align=16,
            )
            ftk = cute.runtime.make_fake_tensor(
                Int32,
                (cute.sym_int64(), cute.sym_int64()),
                (cute.sym_int64(), 1),
                assumed_align=4,
            )
            fls = cute.runtime.make_fake_tensor(
                Float32,
                (cute.sym_int64(), cute.sym_int64()),
                (cute.sym_int64(), 1),
                assumed_align=4,
            )
            stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
            return cute.compile(
                _Glm5SparseMlaContigPersistSm100(
                    regs=regs,
                    wg0_rep=wg0_rep,
                    ksub_outer=ksub_outer,
                    tk_nc=tk_nc,
                    kv_evict_last=kv_evict_last,
                ),
                fq2,
                f3d(cutlass.BFloat16),
                fkv,
                ftk,
                f3d(cutlass.BFloat16),
                fls,
                Int32(0),
                Int32(0),
                Int32(GLM5_MLA_NUM_HEADS),
                Int32(64),
                Int32(1),
                Int32(0),
                Float32(0.0),
                Int64(0),
                Int64(GLM5_MLA_QK_ROPE_HEAD_DIM),
                Int64(0),
                Int64(GLM5_MLA_KV_LORA_RANK),
                Int64(0),
                Int64(1),
                Int32(1),
                stream,
                options=opt_str,
            )

        fn = load_or_compile_cute_aot(
            key_parts=key,
            source_files=_AOT_SOURCES,
            compile_options=opt_str,
            enable_tvm_ffi=True,
            build_fn=_build,
        )
        cache[key] = fn
        return fn




def _get_sparse_mla_cute_kernel(
    is_paged: bool, split_kv: bool, half_heads: bool = False
) -> Any:
    key = ("glm5_sparse_mla_sm100_v6", bool(is_paged), bool(split_kv), bool(half_heads))
    lock, cache = _compiled_cache()
    cached = cache.get(key)
    if cached is not None:
        return cached
    with lock:
        cached = cache.get(key)
        if cached is not None:
            return cached

        def _build() -> Any:
            s_bf16_3d = lambda: cute.runtime.make_fake_tensor(
                cutlass.BFloat16,
                (cute.sym_int64(), cute.sym_int64(), cute.sym_int64()),
                (cute.sym_int64(), cute.sym_int64(), 1),
                assumed_align=16,
            )
            fake_kv = cute.runtime.make_fake_tensor(
                cutlass.BFloat16,
                (cute.sym_int64(), _ABSORBED_QK_DIM),
                (cute.sym_int64(), 1),
                assumed_align=16,
            )
            s_i32_2d = lambda: cute.runtime.make_fake_tensor(
                Int32,
                (cute.sym_int64(), cute.sym_int64()),
                (cute.sym_int64(), 1),
                assumed_align=4,
            )
            s_i32_1d = lambda: cute.runtime.make_fake_tensor(
                Int32,
                (cute.sym_int64(),),
                (1,),
                assumed_align=4,
            )
            s_f32_2d = lambda: cute.runtime.make_fake_tensor(
                Float32,
                (cute.sym_int64(), cute.sym_int64()),
                (cute.sym_int64(), 1),
                assumed_align=4,
            )
            s_f32_3d = lambda: cute.runtime.make_fake_tensor(
                Float32,
                (cute.sym_int64(), cute.sym_int64(), cute.sym_int64()),
                (cute.sym_int64(), cute.sym_int64(), 1),
                assumed_align=4,
            )
            stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
            return cute.compile(
                _Glm5SparseMlaSm100(
                    is_paged=is_paged, split_kv=split_kv, half_heads=half_heads
                ),
                s_bf16_3d(),
                s_bf16_3d(),
                fake_kv,
                s_i32_2d(),
                s_i32_1d(),
                s_i32_1d(),
                s_i32_2d(),
                s_i32_1d(),
                s_i32_1d(),
                s_bf16_3d(),
                s_f32_2d(),
                s_f32_3d(),
                s_f32_3d(),
                Int32(0),
                Int32(0),
                Int32(64),
                Int32(64),
                Int32(1),
                Int32(16),
                Int32(4),
                Int32(16),
                Int32(1),
                Int32(0),
                Int32(0),
                Int32(1),
                Float32(0.0),
                Int64(0),
                Int64(512),
                Int64(0),
                Int64(64),
                Int64(0),
                Int64(512),
                Int64(0),
                Int64(1),
                Int32(1),
                Int32(1),
                stream,
                options=_CUTE_COMPILE_OPTS,
            )

        fn = load_or_compile_cute_aot(
            key_parts=key,
            source_files=_AOT_SOURCES,
            compile_options=_CUTE_COMPILE_OPTS,
            enable_tvm_ffi=True,
            build_fn=_build,
        )
        cache[key] = fn
        return fn


def _get_sparse_mla_merge_cute_kernel() -> Any:
    key = ("glm5_sparse_mla_merge_sm100_v5",)
    lock, cache = _compiled_cache()
    cached = cache.get(key)
    if cached is not None:
        return cached
    with lock:
        cached = cache.get(key)
        if cached is not None:
            return cached

        def _build() -> Any:
            fake_part_o = cute.runtime.make_fake_tensor(
                Float32,
                (cute.sym_int64(), cute.sym_int64(), cute.sym_int64()),
                (cute.sym_int64(), cute.sym_int64(), 1),
                assumed_align=16,
            )
            fake_part_lse = cute.runtime.make_fake_tensor(
                Float32,
                (cute.sym_int64(), cute.sym_int64(), cute.sym_int64()),
                (cute.sym_int64(), cute.sym_int64(), 1),
                assumed_align=4,
            )
            fake_out = cute.runtime.make_fake_tensor(
                cutlass.BFloat16,
                (cute.sym_int64(), cute.sym_int64(), cute.sym_int64()),
                (cute.sym_int64(), cute.sym_int64(), 1),
                assumed_align=16,
            )
            fake_lse = cute.runtime.make_fake_tensor(
                Float32,
                (cute.sym_int64(), cute.sym_int64()),
                (cute.sym_int64(), 1),
                assumed_align=4,
            )
            stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
            return cute.compile(
                _Glm5SparseMlaMergeSm100(),
                fake_part_o,
                fake_part_lse,
                fake_out,
                fake_lse,
                Int32(0),
                Int32(64),
                Int32(1),
                Int32(1),
                Int64(0),
                Int64(512),
                Int64(0),
                Int64(1),
                stream,
                options=_CUTE_COMPILE_OPTS,
            )

        fn = load_or_compile_cute_aot(
            key_parts=key,
            source_files=_AOT_SOURCES,
            compile_options=_CUTE_COMPILE_OPTS,
            enable_tvm_ffi=True,
            build_fn=_build,
        )
        cache[key] = fn
        return fn


def _get_sparse_mla_bwd_cute_kernel() -> Any:
    key = ("glm5_sparse_mla_bwd_fp8_sm100_v1",)
    lock, cache = _compiled_cache()
    cached = cache.get(key)
    if cached is not None:
        return cached
    with lock:
        cached = cache.get(key)
        if cached is not None:
            return cached

        def _build() -> Any:
            s_bf16_3d = lambda: cute.runtime.make_fake_tensor(
                cutlass.BFloat16,
                (cute.sym_int64(), cute.sym_int64(), cute.sym_int64()),
                (cute.sym_int64(), cute.sym_int64(), 1),
                assumed_align=16,
            )
            fake_kv8 = cute.runtime.make_fake_tensor(
                Float8E4M3FN,
                (cute.sym_int64(), _ABSORBED_QK_DIM),
                (cute.sym_int64(), 1),
                assumed_align=16,
            )
            fake_f32_1d = cute.runtime.make_fake_tensor(
                Float32,
                (cute.sym_int64(),),
                (1,),
                assumed_align=4,
            )
            fake_f32_2d = cute.runtime.make_fake_tensor(
                Float32,
                (cute.sym_int64(), cute.sym_int64()),
                (cute.sym_int64(), 1),
                assumed_align=4,
            )
            fake_i32_2d = cute.runtime.make_fake_tensor(
                Int32,
                (cute.sym_int64(), cute.sym_int64()),
                (cute.sym_int64(), 1),
                assumed_align=4,
            )
            fake_i32_1d = lambda: cute.runtime.make_fake_tensor(
                Int32,
                (cute.sym_int64(),),
                (1,),
                assumed_align=4,
            )
            fake_dkv_acc = cute.runtime.make_fake_tensor(
                Float32,
                (cute.sym_int64(), _ABSORBED_QK_DIM),
                (cute.sym_int64(), 1),
                assumed_align=16,
            )
            stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
            return cute.compile(
                _Glm5SparseMlaBwdSm100(),
                s_bf16_3d(),
                s_bf16_3d(),
                fake_kv8,
                fake_f32_1d,
                s_bf16_3d(),
                s_bf16_3d(),
                fake_f32_2d,
                fake_i32_2d,
                fake_i32_1d(),
                fake_i32_1d(),
                s_bf16_3d(),
                s_bf16_3d(),
                fake_dkv_acc,
                Int32(1),
                Int32(1),
                Int32(64),
                Int32(64),
                Int32(1),
                Int32(0),
                Int32(7),
                Float32(0.0),
                Float32(0.0),
                Int64(0),
                Int64(512),
                Int64(0),
                Int64(64),
                Int64(0),
                Int64(512),
                Int64(0),
                Int64(512),
                Int64(0),
                Int64(1),
                Int64(0),
                Int64(0),
                Int64(512),
                Int64(0),
                Int64(64),
                stream,
                options=_CUTE_COMPILE_OPTS,
            )

        fn = load_or_compile_cute_aot(
            key_parts=key,
            source_files=_AOT_SOURCES,
            compile_options=_CUTE_COMPILE_OPTS,
            enable_tvm_ffi=True,
            build_fn=_build,
        )
        cache[key] = fn
        return fn


def _get_sparse_mla_fp8_recomp_cute_kernel() -> Any:
    """Return cached/AOT SM100 Pure-FP8 recompute-only Sparse MLA Forward kernel (0-arg AOT getter)."""
    key = ("glm5_sparse_mla_fp8_recomp_sm100_v1",)
    lock, cache = _compiled_cache()
    cached = cache.get(key)
    if cached is not None:
        return cached
    with lock:
        cached = cache.get(key)
        if cached is not None:
            return cached

        def _build() -> Any:
            s_bf16_3d = lambda: cute.runtime.make_fake_tensor(
                cutlass.BFloat16,
                (cute.sym_int64(), cute.sym_int64(), cute.sym_int64()),
                (cute.sym_int64(), cute.sym_int64(), 1),
                assumed_align=16,
            )
            fake_kv8 = cute.runtime.make_fake_tensor(
                Float8E4M3FN,
                (cute.sym_int64(), _ABSORBED_QK_DIM),
                (cute.sym_int64(), 1),
                assumed_align=16,
            )
            fake_f32_1d = cute.runtime.make_fake_tensor(
                Float32,
                (cute.sym_int64(),),
                (1,),
                assumed_align=4,
            )
            fake_f32_2d = cute.runtime.make_fake_tensor(
                Float32,
                (cute.sym_int64(), cute.sym_int64()),
                (cute.sym_int64(), 1),
                assumed_align=4,
            )
            fake_i32_2d = cute.runtime.make_fake_tensor(
                Int32,
                (cute.sym_int64(), cute.sym_int64()),
                (cute.sym_int64(), 1),
                assumed_align=4,
            )
            fake_i32_1d = lambda: cute.runtime.make_fake_tensor(
                Int32,
                (cute.sym_int64(),),
                (1,),
                assumed_align=4,
            )
            stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
            return cute.compile(
                _Glm5SparseMlaFp8RecompSm100(),
                s_bf16_3d(),
                s_bf16_3d(),
                fake_kv8,
                fake_f32_1d,
                fake_i32_2d,
                fake_i32_1d(),
                fake_i32_1d(),
                s_bf16_3d(),
                fake_f32_2d,
                Int32(1),
                Int32(1),
                Int32(64),
                Int32(64),
                Int32(1),
                Int32(0),
                Int32(1),
                Float32(0.0),
                Int64(0),
                Int64(512),
                Int64(0),
                Int64(64),
                Int64(0),
                Int64(0),
                Int64(512),
                Int64(0),
                Int64(1),
                stream,
                options=_CUTE_COMPILE_OPTS,
            )

        fn = load_or_compile_cute_aot(
            key_parts=key,
            source_files=_AOT_SOURCES,
            compile_options=_CUTE_COMPILE_OPTS,
            enable_tvm_ffi=True,
            build_fn=_build,
        )
        cache[key] = fn
        return fn


def _get_sm100_dummy_tensors(
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return read-only placeholder tensors for unused metadata args (CUDA Graph safe)."""
    key = ("_dummies", int(device.index if device.index is not None else torch.cuda.current_device()))
    lock, cache = _compiled_cache()
    cached = cache.get(key)
    if cached is not None:
        return cached
    if torch.cuda.is_current_stream_capturing():
        return (
            torch.empty((1,), device=device, dtype=torch.int32),
            torch.empty((1, 1), device=device, dtype=torch.int32),
            torch.empty((1, 1), device=device, dtype=torch.float32),
            torch.empty((1, 1, 1), device=device, dtype=torch.float32),
        )
    with lock:
        cached = cache.get(key)
        if cached is not None:
            return cached
        val = (
            torch.empty((1,), device=device, dtype=torch.int32),
            torch.empty((1, 1), device=device, dtype=torch.int32),
            torch.empty((1, 1), device=device, dtype=torch.float32),
            torch.empty((1, 1, 1), device=device, dtype=torch.float32),
        )
        cache[key] = val
        return val


def _get_fp8_recomp_placeholders(
    device: torch.device,
    t_kv: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return 5-byte broadcast placeholders matching ``(kv_fp8, kv_scale)`` checkpoint metadata."""
    if device.type != "cuda":
        d_fp8 = torch.empty((1,), device=device, dtype=torch.float8_e4m3fn)
        d_f32 = torch.empty((1,), device=device, dtype=torch.float32)
        return d_fp8.expand(t_kv, _ABSORBED_QK_DIM), d_f32.expand(t_kv)
    dev_idx = int(device.index if device.index is not None else torch.cuda.current_device())
    key = ("_fp8_recomp_placeholders", dev_idx)
    lock, cache = _compiled_cache()
    cached = cache.get(key)
    if cached is None:
        if torch.cuda.is_current_stream_capturing():
            d_fp8 = torch.empty((1,), device=device, dtype=torch.float8_e4m3fn)
            d_f32 = torch.empty((1,), device=device, dtype=torch.float32)
            return d_fp8.expand(t_kv, _ABSORBED_QK_DIM), d_f32.expand(t_kv)
        with lock:
            cached = cache.get(key)
            if cached is None:
                cached = (
                    torch.empty((1,), device=device, dtype=torch.float8_e4m3fn),
                    torch.empty((1,), device=device, dtype=torch.float32),
                )
                cache[key] = cached
    d_fp8, d_f32 = cached
    return d_fp8.expand(t_kv, _ABSORBED_QK_DIM), d_f32.expand(t_kv)


def _get_topk_i32_recomp_placeholder(
    device: torch.device,
    t_q: int,
    k_top: int,
) -> torch.Tensor:
    """Return a 4-byte broadcast placeholder matching unpacked ``[T_q, K_top]`` int32 metadata."""
    if device.type != "cuda":
        return torch.empty((1,), device=device, dtype=torch.int32).expand(t_q, k_top)
    dev_idx = int(device.index if device.index is not None else torch.cuda.current_device())
    key = ("_topk_i32_recomp_placeholder", dev_idx)
    lock, cache = _compiled_cache()
    cached = cache.get(key)
    if cached is None:
        if torch.cuda.is_current_stream_capturing():
            return torch.empty((1,), device=device, dtype=torch.int32).expand(t_q, k_top)
        with lock:
            cached = cache.get(key)
            if cached is None:
                cached = torch.empty((1,), device=device, dtype=torch.int32)
                cache[key] = cached
    return cached.expand(t_q, k_top)


def _launch_sparse_mla_cute_sm100(
    *,
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    kv_tensor: torch.Tensor,
    topk_i32: torch.Tensor,
    sm_scale: float,
    t_q: int,
    t_kv: int,
    num_heads: int,
    k_top: int,
    is_paged: bool,
    has_varlen: bool,
    paged_mode: int,
    doc_k_start: torch.Tensor,
    doc_k_len: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    req_id: torch.Tensor,
    block_size: int,
    max_blocks: int,
    return_lse: bool,
    out: torch.Tensor,
    lse: torch.Tensor | None,
) -> None:
    device = q_nope.device
    dummy_i1, dummy_i2, dummy_f2, dummy_f3 = _get_sm100_dummy_tensors(device)

    qn_buf = (
        q_nope
        if (
            q_nope.stride(2) == 1
            and q_nope.data_ptr() % 16 == 0
            and q_nope.stride(1) % 8 == 0
            and q_nope.stride(0) % 8 == 0
        )
        else q_nope.clone(memory_format=torch.contiguous_format)
    )
    qp_buf = (
        q_pe
        if (
            q_pe.stride(2) == 1
            and q_pe.data_ptr() % 16 == 0
            and q_pe.stride(1) % 8 == 0
            and q_pe.stride(0) % 8 == 0
        )
        else q_pe.clone(memory_format=torch.contiguous_format)
    )
    tk_buf = topk_i32 if topk_i32.stride(1) == 1 else topk_i32.contiguous()

    if is_paged:
        if (
            kv_tensor.stride(2) == 1
            and kv_tensor.stride(1) == _ABSORBED_QK_DIM
            and (kv_tensor.stride(0) % _ABSORBED_QK_DIM == 0)
            and kv_tensor.data_ptr() % 16 == 0
        ):
            block_stride_tokens = int(kv_tensor.stride(0)) // _ABSORBED_QK_DIM
            num_blocks = int(kv_tensor.shape[0])
            if block_stride_tokens == block_size:
                kv_2d = kv_tensor.view(num_blocks * block_size, _ABSORBED_QK_DIM)
            else:
                kv_2d = torch.as_strided(
                    kv_tensor,
                    (num_blocks * block_stride_tokens, _ABSORBED_QK_DIM),
                    (_ABSORBED_QK_DIM, 1),
                )
            t_kv_rows = num_blocks * block_stride_tokens
        else:
            cache_c = kv_tensor.clone(memory_format=torch.contiguous_format)
            block_stride_tokens = block_size
            t_kv_rows = int(cache_c.shape[0]) * block_size
            kv_2d = cache_c.view(t_kv_rows, _ABSORBED_QK_DIM)
        bt_buf = block_table if block_table.stride(1) == 1 else block_table.contiguous()
        sl_buf = seq_lens if (seq_lens.numel() > 0 and seq_lens.stride(0) == 1) else dummy_i1
        req_buf = req_id if (paged_mode == 2 and req_id.numel() > 0 and req_id.stride(0) == 1) else dummy_i1
        dkl_buf = doc_k_len if (paged_mode == 2 and doc_k_len.numel() > 0 and doc_k_len.stride(0) == 1) else dummy_i1
        dks_buf = dummy_i1
    else:
        kv_2d = (
            kv_tensor
            if (
                kv_tensor.stride(1) == 1
                and kv_tensor.data_ptr() % 16 == 0
                and kv_tensor.stride(0) % 8 == 0
            )
            else kv_tensor.clone(memory_format=torch.contiguous_format)
        )
        block_stride_tokens = 1
        t_kv_rows = t_kv
        bt_buf = dummy_i2
        sl_buf = dummy_i1
        req_buf = dummy_i1
        dks_buf = doc_k_start if (has_varlen and doc_k_start.numel() > 0 and doc_k_start.stride(0) == 1) else dummy_i1
        dkl_buf = doc_k_len if (has_varlen and doc_k_len.numel() > 0 and doc_k_len.stride(0) == 1) else dummy_i1

    lse_buf = lse if lse is not None else dummy_f2
    lse_st_t = int(lse.stride(0)) if lse is not None else 0
    lse_st_h = int(lse.stride(1)) if lse is not None else 1

    num_regions = triton.cdiv(k_top, GLM5_MLA_REGION_SIZE)
    scale_log2 = float(sm_scale) * _LOG2E
    use_split_kv = _should_use_split_kv(t_q, num_heads, num_regions, device)
    use_half_heads = num_heads <= 32
    block_shift = (
        block_size.bit_length() - 1
        if (block_size > 0 and (block_size & (block_size - 1)) == 0)
        else -1
    )

    with torch.cuda.device(device):
        if use_split_kv:
            grid_x = t_q
            grid_y = num_regions
            part_o = torch.empty(
                (num_regions * t_q, num_heads, GLM5_MLA_KV_LORA_RANK),
                device=device,
                dtype=torch.float32,
            )
            part_lse = torch.empty(
                (num_regions, t_q, num_heads),
                device=device,
                dtype=torch.float32,
            )
            fn = _get_sparse_mla_cute_kernel(is_paged, True, half_heads=use_half_heads)
            fn(
                qn_buf,
                qp_buf,
                kv_2d,
                tk_buf,
                dks_buf,
                dkl_buf,
                bt_buf,
                sl_buf,
                req_buf,
                out,
                lse_buf,
                part_o,
                part_lse,
                int(t_q),
                int(t_kv_rows),
                int(num_heads),
                int(k_top),
                int(num_regions),
                int(block_size),
                int(block_shift),
                int(block_stride_tokens),
                int(max_blocks),
                1 if has_varlen else 0,
                int(paged_mode),
                1 if return_lse else 0,
                scale_log2,
                int(qn_buf.stride(0)),
                int(qn_buf.stride(1)),
                int(qp_buf.stride(0)),
                int(qp_buf.stride(1)),
                int(out.stride(0)),
                int(out.stride(1)),
                lse_st_t,
                lse_st_h,
                int(grid_x),
                int(grid_y),
            )
            mfn = _get_sparse_mla_merge_cute_kernel()
            mfn(
                part_o,
                part_lse,
                out,
                lse_buf,
                int(t_q),
                int(num_heads),
                int(num_regions),
                1 if return_lse else 0,
                int(out.stride(0)),
                int(out.stride(1)),
                lse_st_t,
                lse_st_h,
            )
        else:
            n_sm = sm_count(device)
            can_persist_contig = (
                (not is_paged)
                and (not has_varlen)
                and (not use_half_heads)
                and num_heads == GLM5_MLA_NUM_HEADS
                and n_sm > 0
                and t_q >= n_sm
                and qn_buf.stride(2) == 1
                and qn_buf.stride(1) == GLM5_MLA_KV_LORA_RANK
                and qn_buf.stride(0) == GLM5_MLA_NUM_HEADS * GLM5_MLA_KV_LORA_RANK
            )
            if can_persist_contig:
                # SM103 (ptxas 13.5): opt-level=1 gives 0/0 spills; ksub_outer + tk_nc + KV EVICT_LAST clear +2.05%.
                # SM100 (ptxas 13.0): keep opt-level=3 without tk_nc/kvel (both regress/spill under ptxas 13.0).
                if is_sm103(device):
                    p_regs, p_wrep, p_opt, p_ksub_outer, p_tk_nc, p_kv_el = (96, 152, 152, 32, 48), 16, 1, True, True, True
                else:
                    p_regs, p_wrep, p_opt, p_ksub_outer, p_tk_nc, p_kv_el = (104, 152, 152, 32, 40), 8, 3, False, False, False
                pfn = _get_sparse_mla_persist_cute_kernel(
                    p_regs, p_wrep, p_opt, ksub_outer=p_ksub_outer, tk_nc=p_tk_nc, kv_evict_last=p_kv_el
                )
                pfn(
                    qn_buf.view(t_q * num_heads, GLM5_MLA_KV_LORA_RANK),
                    qp_buf,
                    kv_2d,
                    tk_buf,
                    out,
                    lse_buf,
                    int(t_q),
                    int(t_kv_rows),
                    int(num_heads),
                    int(k_top),
                    int(num_regions),
                    1 if return_lse else 0,
                    scale_log2,
                    int(qp_buf.stride(0)),
                    int(qp_buf.stride(1)),
                    int(out.stride(0)),
                    int(out.stride(1)),
                    lse_st_t,
                    lse_st_h,
                    int(min(t_q, n_sm)),
                )
                return
            grid_x = t_q
            grid_y = 1
            fn = _get_sparse_mla_cute_kernel(is_paged, False, half_heads=use_half_heads)
            fn(
                qn_buf,
                qp_buf,
                kv_2d,
                tk_buf,
                dks_buf,
                dkl_buf,
                bt_buf,
                sl_buf,
                req_buf,
                out,
                lse_buf,
                dummy_f3,
                dummy_f3,
                int(t_q),
                int(t_kv_rows),
                int(num_heads),
                int(k_top),
                int(num_regions),
                int(block_size),
                int(block_shift),
                int(block_stride_tokens),
                int(max_blocks),
                1 if has_varlen else 0,
                int(paged_mode),
                1 if return_lse else 0,
                scale_log2,
                int(qn_buf.stride(0)),
                int(qn_buf.stride(1)),
                int(qp_buf.stride(0)),
                int(qp_buf.stride(1)),
                int(out.stride(0)),
                int(out.stride(1)),
                lse_st_t,
                lse_st_h,
                int(grid_x),
                int(grid_y),
            )


def _launch_sparse_mla_core(
    *,
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    kv_tensor: torch.Tensor,
    topk_i32: torch.Tensor,
    sm_scale: float,
    t_q: int,
    t_kv: int,
    num_heads: int,
    k_top: int,
    is_paged: bool,
    has_varlen: bool,
    paged_mode: int,
    doc_k_start: torch.Tensor,
    doc_k_len: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    req_id: torch.Tensor,
    block_size: int,
    max_blocks: int,
    return_lse: bool,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    device = q_nope.device
    out = torch.empty((t_q, num_heads, GLM5_MLA_KV_LORA_RANK), device=device, dtype=torch.bfloat16)
    lse = torch.empty((t_q, num_heads), device=device, dtype=torch.float32) if return_lse else None

    if t_q == 0 or num_heads == 0:
        return (out, lse) if return_lse else out
    if k_top == 0 or t_kv == 0 or (is_paged and (max_blocks == 0 or int(block_table.shape[0]) == 0)):
        out.zero_()
        if lse is not None:
            lse.fill_(float("-inf"))
        return (out, lse) if return_lse else out

    if _HAS_SM100_CUTE and is_sm100(device) and num_heads <= GLM5_MLA_NUM_HEADS:
        _launch_sparse_mla_cute_sm100(
            q_nope=q_nope,
            q_pe=q_pe,
            kv_tensor=kv_tensor,
            topk_i32=topk_i32,
            sm_scale=sm_scale,
            t_q=t_q,
            t_kv=t_kv,
            num_heads=num_heads,
            k_top=k_top,
            is_paged=is_paged,
            has_varlen=has_varlen,
            paged_mode=paged_mode,
            doc_k_start=doc_k_start,
            doc_k_len=doc_k_len,
            block_table=block_table,
            seq_lens=seq_lens,
            req_id=req_id,
            block_size=block_size,
            max_blocks=max_blocks,
            return_lse=return_lse,
            out=out,
            lse=lse,
        )
        if return_lse:
            assert lse is not None
            return out, lse
        return out

    qn_buf = q_nope if q_nope.stride(2) == 1 else q_nope.contiguous()
    qp_buf = q_pe if q_pe.stride(2) == 1 else q_pe.contiguous()
    tk_buf = topk_i32 if topk_i32.stride(1) == 1 else topk_i32.contiguous()

    if is_paged:
        kv_buf = kv_tensor if kv_tensor.stride(2) == 1 else kv_tensor.contiguous()
        s_kv_t, s_kv_d = 0, 1
        s_c_blk, s_c_tok, s_c_d = kv_buf.stride(0), kv_buf.stride(1), kv_buf.stride(2)
        s_bt_b, s_bt_k = block_table.stride(0), block_table.stride(1)
    else:
        kv_buf = kv_tensor if kv_tensor.stride(1) == 1 else kv_tensor.contiguous()
        s_kv_t, s_kv_d = kv_buf.stride(0), kv_buf.stride(1)
        s_c_blk, s_c_tok, s_c_d = 0, 0, 1
        s_bt_b, s_bt_k = 0, 1

    lse_buf = lse if lse is not None else out
    s_lse_t = lse.stride(0) if lse is not None else 0
    s_lse_h = lse.stride(1) if lse is not None else 1

    num_regions = triton.cdiv(k_top, GLM5_MLA_REGION_SIZE)
    block_h = _select_block_h(num_heads)
    num_hg = triton.cdiv(num_heads, block_h)
    scale_log2 = float(sm_scale) * _LOG2E
    use_split_kv = _should_use_split_kv(t_q, num_heads, num_regions, device)

    with torch.cuda.device(device):
        if use_split_kv:
            part_o = torch.empty(
                (num_regions, t_q, num_heads, GLM5_MLA_KV_LORA_RANK),
                device=device,
                dtype=torch.float32,
            )
            part_lse = torch.empty(
                (num_regions, t_q, num_heads),
                device=device,
                dtype=torch.float32,
            )
            _glm5_sparse_mla_split_prod_kernel[(t_q, num_regions, num_hg)](
                qn_buf,
                qp_buf,
                kv_buf,
                tk_buf,
                doc_k_start,
                doc_k_len,
                block_table,
                seq_lens,
                req_id,
                part_o,
                part_lse,
                t_q,
                t_kv,
                k_top,
                block_size,
                max_blocks,
                scale_log2,
                qn_buf.stride(0),
                qn_buf.stride(1),
                qn_buf.stride(2),
                qp_buf.stride(0),
                qp_buf.stride(1),
                qp_buf.stride(2),
                s_kv_t,
                s_kv_d,
                s_c_blk,
                s_c_tok,
                s_c_d,
                tk_buf.stride(0),
                tk_buf.stride(1),
                s_bt_b,
                s_bt_k,
                part_o.stride(0),
                part_o.stride(1),
                part_o.stride(2),
                part_lse.stride(0),
                part_lse.stride(1),
                H_Q=num_heads,
                BLOCK_H=block_h,
                IS_PAGED=is_paged,
                HAS_VARLEN=has_varlen,
                PAGED_MODE=paged_mode,
                num_warps=8,
                num_stages=1,
                enable_fp_fusion=False,
            )
            _glm5_sparse_mla_split_merge_kernel[(t_q, num_heads)](
                part_o,
                part_lse,
                out,
                lse_buf,
                t_q,
                num_regions,
                part_o.stride(0),
                part_o.stride(1),
                part_o.stride(2),
                part_lse.stride(0),
                part_lse.stride(1),
                out.stride(0),
                out.stride(1),
                out.stride(2),
                s_lse_t,
                s_lse_h,
                H_Q=num_heads,
                RETURN_LSE=return_lse,
                num_warps=4,
                num_stages=1,
                enable_fp_fusion=False,
            )
        else:
            _glm5_sparse_mla_virtual_kernel[(t_q, num_hg)](
                qn_buf,
                qp_buf,
                kv_buf,
                tk_buf,
                doc_k_start,
                doc_k_len,
                block_table,
                seq_lens,
                req_id,
                out,
                lse_buf,
                t_q,
                t_kv,
                k_top,
                num_regions,
                block_size,
                max_blocks,
                scale_log2,
                qn_buf.stride(0),
                qn_buf.stride(1),
                qn_buf.stride(2),
                qp_buf.stride(0),
                qp_buf.stride(1),
                qp_buf.stride(2),
                s_kv_t,
                s_kv_d,
                s_c_blk,
                s_c_tok,
                s_c_d,
                tk_buf.stride(0),
                tk_buf.stride(1),
                s_bt_b,
                s_bt_k,
                out.stride(0),
                out.stride(1),
                out.stride(2),
                s_lse_t,
                s_lse_h,
                H_Q=num_heads,
                BLOCK_H=block_h,
                IS_PAGED=is_paged,
                HAS_VARLEN=has_varlen,
                PAGED_MODE=paged_mode,
                RETURN_LSE=return_lse,
                num_warps=8,
                num_stages=1,
                enable_fp_fusion=False,
            )

    if return_lse:
        assert lse is not None
        return out, lse
    return out


def _build_varlen_doc_meta(
    t_q: int,
    t_kv: int,
    cu_seqlens_q: torch.Tensor | None,
    cu_seqlens_k: torch.Tensor | None,
    device: torch.device,
) -> tuple[bool, torch.Tensor, torch.Tensor]:
    if cu_seqlens_q is None and cu_seqlens_k is None:
        dummy = torch.empty((0,), device=device, dtype=torch.int32)
        return False, dummy, dummy

    if cu_seqlens_q is None:
        raise ValueError("cu_seqlens_q must be provided whenever cu_seqlens_k is provided")
    cu_q = cu_seqlens_q.to(device=device, dtype=torch.int32).contiguous()
    cu_k = cu_q if cu_seqlens_k is None else cu_seqlens_k.to(device=device, dtype=torch.int32).contiguous()
    if cu_q.ndim != 1 or cu_k.ndim != 1 or cu_q.shape[0] != cu_k.shape[0] or cu_q.shape[0] < 2:
        raise ValueError(
            f"cu_seqlens_q and cu_seqlens_k must be 1D tensors of matching length >= 2, "
            f"got {tuple(cu_q.shape)} and {tuple(cu_k.shape)}"
        )
    num_docs = int(cu_q.shape[0]) - 1
    doc_k_start = torch.empty((t_q,), device=device, dtype=torch.int32)
    doc_k_len = torch.empty((t_q,), device=device, dtype=torch.int32)
    if t_q > 0:
        block_n = 128
        with torch.cuda.device(device):
            _prepare_varlen_doc_meta_kernel[(triton.cdiv(t_q, block_n),)](
                cu_q,
                cu_k,
                doc_k_start,
                doc_k_len,
                t_q,
                t_kv,
                num_docs,
                BLOCK_N=block_n,
                num_warps=4,
                num_stages=1,
            )
    return True, doc_k_start, doc_k_len


def glm5_sparse_mla_forward_contiguous(
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    kv_latent: torch.Tensor,
    topk_indices: torch.Tensor,
    sm_scale: float,
    cu_seqlens_q: torch.Tensor | None = None,
    cu_seqlens_k: torch.Tensor | None = None,
    *,
    return_lse: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """0-ULP contiguous / packed varlen Absorbed Sparse MLA forward (``P`` & ``F``).

    Args:
        q_nope: ``[T, H, 512]`` BF16 absorbed NoPE queries.
        q_pe: ``[T, H, 64]`` BF16 RoPE queries.
        kv_latent: ``[T_kv, 576]`` (or ``[T_kv, 1, 576]``) BF16 latent KV (``[c_kv, k_pe]``).
        topk_indices: ``[T, K_top]`` int32 in-doc key indices or ``-1`` sentinels.
        sm_scale: Softmax scale factor (float).
        cu_seqlens_q: Optional ``[num_docs + 1]`` int32 packed query boundaries.
        cu_seqlens_k: Optional ``[num_docs + 1]`` int32 packed KV boundaries.
        return_lse: If True, returns ``(out, lse)`` where ``lse`` is natural-log FP32 ``[T, H]``.
    """
    t_q, num_heads, k_top, tk_i32 = _validate_sparse_mla_q_and_topk(
        q_nope, q_pe, topk_indices, fn_name="glm5_sparse_mla_forward_contiguous"
    )
    if not kv_latent.is_cuda or kv_latent.device != q_nope.device:
        raise ValueError("kv_latent must be a CUDA tensor on the same device as queries")
    if kv_latent.dtype != torch.bfloat16:
        raise ValueError(f"kv_latent must be BF16, got {kv_latent.dtype}")
    if kv_latent.ndim == 3 and kv_latent.shape[1] == 1:
        kv_2d = kv_latent.squeeze(1)
    elif kv_latent.ndim == 2:
        kv_2d = kv_latent
    else:
        raise ValueError(f"kv_latent must be [T_kv, 576] or [T_kv, 1, 576], got {tuple(kv_latent.shape)}")
    if int(kv_2d.shape[1]) != _ABSORBED_QK_DIM:
        raise ValueError(f"kv_latent last dim must be {_ABSORBED_QK_DIM}, got {kv_2d.shape[1]}")
    t_kv = int(kv_2d.shape[0])

    has_varlen, doc_k_start, doc_k_len = _build_varlen_doc_meta(
        t_q, t_kv, cu_seqlens_q, cu_seqlens_k, q_nope.device
    )
    dummy = doc_k_start
    return _launch_sparse_mla_core(
        q_nope=q_nope,
        q_pe=q_pe,
        kv_tensor=kv_2d,
        topk_i32=tk_i32,
        sm_scale=sm_scale,
        t_q=t_q,
        t_kv=t_kv,
        num_heads=num_heads,
        k_top=k_top,
        is_paged=False,
        has_varlen=has_varlen,
        paged_mode=0,
        doc_k_start=doc_k_start,
        doc_k_len=doc_k_len,
        block_table=dummy,
        seq_lens=dummy,
        req_id=dummy,
        block_size=1,
        max_blocks=1,
        return_lse=return_lse,
    )


def glm5_sparse_mla_forward_paged(
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    topk_indices: torch.Tensor,
    sm_scale: float,
    query_start_loc: torch.Tensor | None = None,
    *,
    return_lse: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """0-ULP paged decode & chunked prefill Absorbed Sparse MLA forward (``D`` & paged ``P``).

    Bitwise identical (``diff_bits == 0``) to :func:`glm5_sparse_mla_forward_contiguous`
    across ``B=1`` vs ``B=N``, chunked splits, shuffled page blocks, ``+1`` lengths,
    and ``-1`` sentinels. Zero host sync and 100% CUDA Graph capture/replay safe.
    """
    t_q, num_heads, k_top, tk_i32 = _validate_sparse_mla_q_and_topk(
        q_nope, q_pe, topk_indices, fn_name="glm5_sparse_mla_forward_paged"
    )
    device = q_nope.device
    if not kv_cache.is_cuda or not block_table.is_cuda or not seq_lens.is_cuda:
        raise ValueError("glm5_sparse_mla_forward_paged requires CUDA tensors")
    if not (kv_cache.device == block_table.device == seq_lens.device == device):
        raise ValueError("all inputs to glm5_sparse_mla_forward_paged must share the same CUDA device")
    if kv_cache.dtype != torch.bfloat16:
        raise ValueError(f"kv_cache must be BF16, got {kv_cache.dtype}")
    if kv_cache.ndim == 4 and kv_cache.shape[2] == 1:
        cache_3d = kv_cache.squeeze(2)
    elif kv_cache.ndim == 3:
        cache_3d = kv_cache
    else:
        raise ValueError(
            f"kv_cache must be [num_blocks, block_size, 576] or [..., 1, 576], got {tuple(kv_cache.shape)}"
        )
    if int(cache_3d.shape[2]) != _ABSORBED_QK_DIM:
        raise ValueError(f"kv_cache last dim must be {_ABSORBED_QK_DIM}, got {cache_3d.shape[2]}")

    if block_table.ndim != 2:
        raise ValueError(f"block_table must be 2D [B, max_blocks], got {tuple(block_table.shape)}")
    if seq_lens.ndim != 1:
        raise ValueError(f"seq_lens must be 1D [B], got {tuple(seq_lens.shape)}")
    batch_size = int(seq_lens.shape[0])
    if int(block_table.shape[0]) != batch_size:
        raise ValueError(
            f"block_table batch {block_table.shape[0]} != seq_lens batch {batch_size}"
        )
    block_size = int(cache_3d.shape[1])
    max_blocks = int(block_table.shape[1])
    if block_size <= 0:
        raise ValueError(f"kv_cache block_size must be positive, got {block_size}")

    bt_i32 = block_table if block_table.dtype == torch.int32 else block_table.to(torch.int32)
    sl_i32 = seq_lens if seq_lens.dtype == torch.int32 else seq_lens.to(torch.int32)
    if sl_i32.stride(0) != 1:
        sl_i32 = sl_i32.contiguous()

    dummy = sl_i32
    if query_start_loc is not None:
        if not query_start_loc.is_cuda or query_start_loc.device != device:
            raise ValueError("query_start_loc must be on the same CUDA device")
        qsl_i32 = (
            query_start_loc
            if query_start_loc.dtype == torch.int32 and query_start_loc.is_contiguous()
            else query_start_loc.to(torch.int32).contiguous()
        )
        if qsl_i32.ndim != 1 or int(qsl_i32.shape[0]) != batch_size + 1:
            raise ValueError(
                f"query_start_loc must have shape [{batch_size + 1}], got {tuple(qsl_i32.shape)}"
            )
        req_id = torch.empty((t_q,), device=device, dtype=torch.int32)
        doc_k_len = torch.empty((t_q,), device=device, dtype=torch.int32)
        if t_q > 0 and batch_size > 0:
            block_n = 128
            with torch.cuda.device(device):
                _prepare_paged_req_meta_kernel[(triton.cdiv(t_q, block_n),)](
                    qsl_i32,
                    sl_i32,
                    req_id,
                    doc_k_len,
                    t_q,
                    batch_size,
                    max_blocks * block_size,
                    BLOCK_N=block_n,
                    num_warps=4,
                    num_stages=1,
                )
        elif t_q > 0:
            req_id.fill_(-1)
            doc_k_len.zero_()
        paged_mode = 2
    elif t_q == batch_size:
        paged_mode = 0
        req_id = dummy
        doc_k_len = dummy
    elif batch_size == 1:
        paged_mode = 1
        req_id = dummy
        doc_k_len = dummy
    else:
        raise ValueError(
            f"query_start_loc is required when B={batch_size} > 1 and T={t_q} != B"
        )

    return _launch_sparse_mla_core(
        q_nope=q_nope,
        q_pe=q_pe,
        kv_tensor=cache_3d,
        topk_i32=tk_i32,
        sm_scale=sm_scale,
        t_q=t_q,
        t_kv=int(cache_3d.shape[0]) * block_size,
        num_heads=num_heads,
        k_top=k_top,
        is_paged=True,
        has_varlen=False,
        paged_mode=paged_mode,
        doc_k_start=dummy,
        doc_k_len=doc_k_len,
        block_table=bt_i32,
        seq_lens=sl_i32,
        req_id=req_id,
        block_size=block_size,
        max_blocks=max_blocks,
        return_lse=return_lse,
    )


# ============================================================================
# 5. Sparse MLA Autograd Backward (SM100 cuDNN DSA Primary + Triton Fallback)
# ============================================================================


@triton.jit(do_not_specialize=["t_q", "t_kv", "k_top", "sm_scale"])
def _glm5_sparse_mla_bwd_dq_dkv_kernel(
    q_nope_ptr,
    q_pe_ptr,
    kv_ptr,
    out_ptr,
    do_ptr,
    lse_ptr,
    global_topk_ptr,
    dq_nope_ptr,
    dq_pe_ptr,
    dkv_acc_ptr,
    t_q,
    t_kv,
    k_top,
    sm_scale,
    stride_qn_t,
    stride_qn_h,
    stride_qn_d,
    stride_qp_t,
    stride_qp_h,
    stride_qp_d,
    stride_kv_t,
    stride_kv_d,
    stride_o_t,
    stride_o_h,
    stride_o_d,
    stride_do_t,
    stride_do_h,
    stride_do_d,
    stride_lse_t,
    stride_lse_h,
    stride_tk_t,
    stride_dqn_t,
    stride_dqn_h,
    stride_dqn_d,
    stride_dqp_t,
    stride_dqp_h,
    stride_dqp_d,
    stride_dkv_t,
    H_Q: tl.constexpr,
    BLOCK_H: tl.constexpr,
    NEED_DQ_NOPE: tl.constexpr,
    NEED_DQ_PE: tl.constexpr,
    NEED_DKV: tl.constexpr,
) -> None:
    """Memory-bounded Triton sparse MLA backward computing (dq_nope, dq_pe, dkv_acc)."""
    t_i64 = tl.program_id(0).to(tl.int64)
    hg = tl.program_id(1).to(tl.int64)
    t_q_i64 = t_q + tl.zeros((), dtype=tl.int64)
    if t_i64 >= t_q_i64:
        return

    t_kv_i64 = t_kv + tl.zeros((), dtype=tl.int64)
    k_top_i64 = k_top + tl.zeros((), dtype=tl.int64)

    s_qn_t = stride_qn_t + tl.zeros((), dtype=tl.int64)
    s_qn_h = stride_qn_h + tl.zeros((), dtype=tl.int64)
    s_qn_d = stride_qn_d + tl.zeros((), dtype=tl.int64)
    s_qp_t = stride_qp_t + tl.zeros((), dtype=tl.int64)
    s_qp_h = stride_qp_h + tl.zeros((), dtype=tl.int64)
    s_qp_d = stride_qp_d + tl.zeros((), dtype=tl.int64)
    s_kv_t = stride_kv_t + tl.zeros((), dtype=tl.int64)
    s_kv_d = stride_kv_d + tl.zeros((), dtype=tl.int64)
    s_o_t = stride_o_t + tl.zeros((), dtype=tl.int64)
    s_o_h = stride_o_h + tl.zeros((), dtype=tl.int64)
    s_o_d = stride_o_d + tl.zeros((), dtype=tl.int64)
    s_do_t = stride_do_t + tl.zeros((), dtype=tl.int64)
    s_do_h = stride_do_h + tl.zeros((), dtype=tl.int64)
    s_do_d = stride_do_d + tl.zeros((), dtype=tl.int64)
    s_lse_t = stride_lse_t + tl.zeros((), dtype=tl.int64)
    s_lse_h = stride_lse_h + tl.zeros((), dtype=tl.int64)
    s_tk_t = stride_tk_t + tl.zeros((), dtype=tl.int64)
    s_dqn_t = stride_dqn_t + tl.zeros((), dtype=tl.int64)
    s_dqn_h = stride_dqn_h + tl.zeros((), dtype=tl.int64)
    s_dqn_d = stride_dqn_d + tl.zeros((), dtype=tl.int64)
    s_dqp_t = stride_dqp_t + tl.zeros((), dtype=tl.int64)
    s_dqp_h = stride_dqp_h + tl.zeros((), dtype=tl.int64)
    s_dqp_d = stride_dqp_d + tl.zeros((), dtype=tl.int64)
    s_dkv_t = stride_dkv_t + tl.zeros((), dtype=tl.int64)

    h_offs = hg * BLOCK_H + tl.arange(0, BLOCK_H).to(tl.int64)
    h_mask = h_offs < H_Q
    d128 = tl.arange(0, 128).to(tl.int64)
    d64 = tl.arange(0, 64).to(tl.int64)
    tile_offs = tl.arange(0, 64).to(tl.int64)

    qn_base = q_nope_ptr + t_i64 * s_qn_t + h_offs[None, :] * s_qn_h
    q_n0 = tl.load(qn_base + d128[:, None] * s_qn_d, mask=h_mask[None, :], other=0.0)
    q_n1 = tl.load(qn_base + (128 + d128[:, None]) * s_qn_d, mask=h_mask[None, :], other=0.0)
    q_n2 = tl.load(qn_base + (256 + d128[:, None]) * s_qn_d, mask=h_mask[None, :], other=0.0)
    q_n3 = tl.load(qn_base + (384 + d128[:, None]) * s_qn_d, mask=h_mask[None, :], other=0.0)
    qp_base = q_pe_ptr + t_i64 * s_qp_t + h_offs[None, :] * s_qp_h
    q_r = tl.load(qp_base + d64[:, None] * s_qp_d, mask=h_mask[None, :], other=0.0)

    do_base = do_ptr + t_i64 * s_do_t + h_offs[None, :] * s_do_h
    do0 = tl.load(do_base + d128[:, None] * s_do_d, mask=h_mask[None, :], other=0.0)
    do1 = tl.load(do_base + (128 + d128[:, None]) * s_do_d, mask=h_mask[None, :], other=0.0)
    do2 = tl.load(do_base + (256 + d128[:, None]) * s_do_d, mask=h_mask[None, :], other=0.0)
    do3 = tl.load(do_base + (384 + d128[:, None]) * s_do_d, mask=h_mask[None, :], other=0.0)

    o_base = out_ptr + t_i64 * s_o_t + h_offs[None, :] * s_o_h
    o0 = tl.load(o_base + d128[:, None] * s_o_d, mask=h_mask[None, :], other=0.0).to(tl.float32)
    o1 = tl.load(o_base + (128 + d128[:, None]) * s_o_d, mask=h_mask[None, :], other=0.0).to(tl.float32)
    o2 = tl.load(o_base + (256 + d128[:, None]) * s_o_d, mask=h_mask[None, :], other=0.0).to(tl.float32)
    o3 = tl.load(o_base + (384 + d128[:, None]) * s_o_d, mask=h_mask[None, :], other=0.0).to(tl.float32)

    delta = tl.sum(o0 * do0.to(tl.float32), axis=0)
    delta = delta + tl.sum(o1 * do1.to(tl.float32), axis=0)
    delta = delta + tl.sum(o2 * do2.to(tl.float32), axis=0)
    delta = delta + tl.sum(o3 * do3.to(tl.float32), axis=0)

    neg_inf = -float("inf")
    lse = tl.load(lse_ptr + t_i64 * s_lse_t + h_offs * s_lse_h, mask=h_mask, other=neg_inf)
    has_lse = h_mask & (lse > neg_inf)
    safe_lse = tl.where(has_lse, lse, 0.0)

    dq_n0 = tl.zeros((128, BLOCK_H), dtype=tl.float32)
    dq_n1 = tl.zeros((128, BLOCK_H), dtype=tl.float32)
    dq_n2 = tl.zeros((128, BLOCK_H), dtype=tl.float32)
    dq_n3 = tl.zeros((128, BLOCK_H), dtype=tl.float32)
    dq_r = tl.zeros((64, BLOCK_H), dtype=tl.float32)

    num_tiles = tl.cdiv(k_top_i64, 64)
    for tile_i in range(num_tiles):
        slots = (tile_i + tl.zeros((), dtype=tl.int64)) * 64 + tile_offs
        slot_in = slots < k_top_i64
        g_idx = tl.load(
            global_topk_ptr + t_i64 * s_tk_t + slots,
            mask=slot_in,
            other=-1,
        ).to(tl.int64)
        valid = slot_in & (g_idx >= 0) & (g_idx < t_kv_i64)
        any_valid = tl.sum(valid.to(tl.int32), axis=0) > 0
        if any_valid:
            safe_g = tl.where(valid, g_idx, 0)
            row_ptrs = kv_ptr + safe_g[:, None] * s_kv_t
            k0 = tl.load(row_ptrs + d128[None, :] * s_kv_d, mask=valid[:, None], other=0.0)
            k1 = tl.load(row_ptrs + (128 + d128[None, :]) * s_kv_d, mask=valid[:, None], other=0.0)
            k2 = tl.load(row_ptrs + (256 + d128[None, :]) * s_kv_d, mask=valid[:, None], other=0.0)
            k3 = tl.load(row_ptrs + (384 + d128[None, :]) * s_kv_d, mask=valid[:, None], other=0.0)
            kr = tl.load(row_ptrs + (512 + d64[None, :]) * s_kv_d, mask=valid[:, None], other=0.0)

            s_t = tl.dot(k0, q_n0, out_dtype=tl.float32)
            s_t = tl.dot(k1, q_n1, acc=s_t, out_dtype=tl.float32)
            s_t = tl.dot(k2, q_n2, acc=s_t, out_dtype=tl.float32)
            s_t = tl.dot(k3, q_n3, acc=s_t, out_dtype=tl.float32)
            s_t = tl.dot(kr, q_r, acc=s_t, out_dtype=tl.float32)

            vh_mask = valid[:, None] & has_lse[None, :]
            p_arg = tl.where(vh_mask, s_t * sm_scale - safe_lse[None, :], neg_inf)
            p_t = tl.where(vh_mask, tl.exp(p_arg), 0.0)

            dp_t = tl.dot(k0, do0, out_dtype=tl.float32)
            dp_t = tl.dot(k1, do1, acc=dp_t, out_dtype=tl.float32)
            dp_t = tl.dot(k2, do2, acc=dp_t, out_dtype=tl.float32)
            dp_t = tl.dot(k3, do3, acc=dp_t, out_dtype=tl.float32)

            ds_t = tl.where(vh_mask, p_t * (dp_t - delta[None, :]) * sm_scale, 0.0)
            ds_bf = ds_t.to(tl.bfloat16)

            if NEED_DQ_NOPE:
                dq_n0 = tl.dot(tl.trans(k0), ds_bf, acc=dq_n0, out_dtype=tl.float32)
                dq_n1 = tl.dot(tl.trans(k1), ds_bf, acc=dq_n1, out_dtype=tl.float32)
                dq_n2 = tl.dot(tl.trans(k2), ds_bf, acc=dq_n2, out_dtype=tl.float32)
                dq_n3 = tl.dot(tl.trans(k3), ds_bf, acc=dq_n3, out_dtype=tl.float32)
            if NEED_DQ_PE:
                dq_r = tl.dot(tl.trans(kr), ds_bf, acc=dq_r, out_dtype=tl.float32)

            if NEED_DKV:
                p_bf = p_t.to(tl.bfloat16)
                dkv_base = dkv_acc_ptr + safe_g[:, None] * s_dkv_t

                dkv0 = tl.dot(ds_bf, tl.trans(q_n0), out_dtype=tl.float32)
                dkv0 = tl.dot(p_bf, tl.trans(do0), acc=dkv0, out_dtype=tl.float32)
                tl.atomic_add(dkv_base + d128[None, :], dkv0, mask=valid[:, None])

                dkv1 = tl.dot(ds_bf, tl.trans(q_n1), out_dtype=tl.float32)
                dkv1 = tl.dot(p_bf, tl.trans(do1), acc=dkv1, out_dtype=tl.float32)
                tl.atomic_add(dkv_base + (128 + d128[None, :]), dkv1, mask=valid[:, None])

                dkv2 = tl.dot(ds_bf, tl.trans(q_n2), out_dtype=tl.float32)
                dkv2 = tl.dot(p_bf, tl.trans(do2), acc=dkv2, out_dtype=tl.float32)
                tl.atomic_add(dkv_base + (256 + d128[None, :]), dkv2, mask=valid[:, None])

                dkv3 = tl.dot(ds_bf, tl.trans(q_n3), out_dtype=tl.float32)
                dkv3 = tl.dot(p_bf, tl.trans(do3), acc=dkv3, out_dtype=tl.float32)
                tl.atomic_add(dkv_base + (384 + d128[None, :]), dkv3, mask=valid[:, None])

                dkvr = tl.dot(ds_bf, tl.trans(q_r), out_dtype=tl.float32)
                tl.atomic_add(dkv_base + (512 + d64[None, :]), dkvr, mask=valid[:, None])

    if NEED_DQ_NOPE:
        dqn_base = dq_nope_ptr + t_i64 * s_dqn_t + h_offs[:, None] * s_dqn_h
        tl.store(dqn_base + d128[None, :] * s_dqn_d, tl.trans(dq_n0).to(tl.bfloat16), mask=h_mask[:, None])
        tl.store(
            dqn_base + (128 + d128[None, :]) * s_dqn_d,
            tl.trans(dq_n1).to(tl.bfloat16),
            mask=h_mask[:, None],
        )
        tl.store(
            dqn_base + (256 + d128[None, :]) * s_dqn_d,
            tl.trans(dq_n2).to(tl.bfloat16),
            mask=h_mask[:, None],
        )
        tl.store(
            dqn_base + (384 + d128[None, :]) * s_dqn_d,
            tl.trans(dq_n3).to(tl.bfloat16),
            mask=h_mask[:, None],
        )
    if NEED_DQ_PE:
        dqp_base = dq_pe_ptr + t_i64 * s_dqp_t + h_offs[:, None] * s_dqp_h
        tl.store(dqp_base + d64[None, :] * s_dqp_d, tl.trans(dq_r).to(tl.bfloat16), mask=h_mask[:, None])


def _resolve_global_topk(
    topk_i32: torch.Tensor,
    t_kv: int,
    cu_seqlens_q: torch.Tensor | None,
    cu_seqlens_k: torch.Tensor | None,
) -> torch.Tensor:
    t_q, k_top = int(topk_i32.shape[0]), int(topk_i32.shape[1])
    device = topk_i32.device
    global_topk = torch.empty((t_q, k_top), device=device, dtype=torch.int32)
    if t_q == 0 or k_top == 0:
        return global_topk
    has_varlen, doc_k_start, doc_k_len = _build_varlen_doc_meta(
        t_q, t_kv, cu_seqlens_q, cu_seqlens_k, device
    )
    tk_buf = topk_i32 if topk_i32.stride(1) == 1 else topk_i32.contiguous()
    block_k = 256
    with torch.cuda.device(device):
        _resolve_global_topk_kernel[(t_q, triton.cdiv(k_top, block_k))](
            tk_buf,
            doc_k_start,
            doc_k_len,
            global_topk,
            t_q,
            t_kv,
            k_top,
            tk_buf.stride(0),
            tk_buf.stride(1),
            HAS_VARLEN=has_varlen,
            BLOCK_K=block_k,
            num_warps=4,
            num_stages=1,
        )
    return global_topk


@triton.jit(do_not_specialize=["t_kv", "kv_stride_t"])
def _quantize_kv_latent_fp8_kernel(
    kv_ptr,
    kv_fp8_ptr,
    sk_ptr,
    t_kv,
    kv_stride_t,
    ROWS_PER_CTA: tl.constexpr,
) -> None:
    """Quantize latent KV ``[T_kv, 576]`` per-token to FP8 E4M3 + FP32 scale.

    Uses 64-bit row addressing and reads arbitrary ``stride(0)`` while emitting
    a contiguous 16-byte-aligned ``[T_kv, 576]`` FP8 buffer for TMA ``gather4``.
    """
    pid = tl.program_id(0).to(tl.int64)
    r0 = pid * ROWS_PER_CTA
    t_kv_i64 = t_kv + tl.zeros((), dtype=tl.int64)
    kv_stride_i64 = kv_stride_t + tl.zeros((), dtype=tl.int64)
    c512 = tl.arange(0, 512)
    c64 = tl.arange(0, 64)
    inv_448 = 1.0 / 448.0
    for dr in tl.static_range(ROWS_PER_CTA):
        row = r0 + dr
        if row < t_kv_i64:
            in_base = kv_ptr + row * kv_stride_i64
            out_base = kv_fp8_ptr + row * 576
            x_n = tl.load(in_base + c512).to(tl.float32)
            x_p = tl.load(in_base + 512 + c64).to(tl.float32)
            amax_n = tl.max(tl.abs(x_n), axis=0)
            amax_p = tl.max(tl.abs(x_p), axis=0)
            amax = tl.maximum(tl.maximum(amax_n, amax_p), 1e-12)
            sc = amax * inv_448
            inv_sc = 1.0 / sc
            tl.store(sk_ptr + row, sc)
            q_n = tl.clamp(x_n * inv_sc, -448.0, 448.0).to(tl.float8e4nv)
            q_p = tl.clamp(x_p * inv_sc, -448.0, 448.0).to(tl.float8e4nv)
            tl.store(out_base + c512, q_n)
            tl.store(out_base + 512 + c64, q_p)


@triton.jit(do_not_specialize=["t_kv"])
def _convert_unpermute_dkv_kernel(
    acc_ptr,
    out_ptr,
    t_kv,
    ROWS_PER_CTA: tl.constexpr,
) -> None:
    """Un-permute vectorized SM100 dKV FP32 accumulator and cast to BF16.

    Reverses the ``Ld16x256bOp`` lane-grouped layout written by
    :class:`_Glm5SparseMlaBwdSm100`: 16 chunks of ``[8, 4] -> [4, 8]`` across
    the 512 NoPE columns and 4 chunks of ``[8, 2] -> [2, 8]`` across the 64
    RoPE columns, using 64-bit row offsets.
    """
    pid = tl.program_id(0).to(tl.int64)
    r0 = pid * ROWS_PER_CTA
    t_kv_i64 = t_kv + tl.zeros((), dtype=tl.int64)
    for dr in tl.static_range(ROWS_PER_CTA):
        row = r0 + dr
        if row < t_kv_i64:
            base_in = acc_ptr + row * 576
            base_out = out_ptr + row * 576
            c_n = tl.arange(0, 512)
            g_n = c_n >> 5
            rem_n = c_n & 31
            k_n = rem_n >> 3
            r_n = rem_n & 7
            src_n = (g_n << 5) + (r_n << 2) + k_n
            v_n = tl.load(base_in + src_n).to(tl.bfloat16)
            tl.store(base_out + c_n, v_n)
            c_p = tl.arange(0, 64)
            g_p = c_p >> 4
            rem_p = c_p & 15
            k_p = rem_p >> 3
            r_p = rem_p & 7
            src_p = 512 + (g_p << 4) + (r_p << 1) + k_p
            v_p = tl.load(base_in + src_p).to(tl.bfloat16)
            tl.store(base_out + 512 + c_p, v_p)


def _detect_checkpoint_recompute_mode() -> int:
    """Detect PyTorch activation-checkpointing phase without environment switches.

    Returns:
        0: normal forward (not inside ``torch.utils.checkpoint``).
        1: non-reentrant checkpoint Pass 1 (``_checkpoint_hook``; stays 100% 0-ULP BF16).
        2: checkpoint recomputation Pass 2 (``_recomputation_hook`` or reentrant backward).
    """
    return detect_checkpoint_phase(include_reentrant_graph_task=True)


def _try_cute_sparse_mla_fp8_recomp_forward(
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    kv_latent: torch.Tensor,
    topk_indices: torch.Tensor,
    sm_scale: float,
    cu_seqlens_q: torch.Tensor | None,
    cu_seqlens_k: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Run recompute-only SM100 Pure-FP8 Sparse MLA Forward and return ``(out, lse, kv_fp8, kv_scale)``."""
    t_q, num_heads, k_top, tk_i32 = _validate_sparse_mla_q_and_topk(
        q_nope, q_pe, topk_indices, fn_name="glm5_sparse_mla_autograd"
    )
    if not kv_latent.is_cuda or kv_latent.device != q_nope.device:
        raise ValueError("kv_latent must be a CUDA tensor on the same device as queries")
    if kv_latent.dtype != torch.bfloat16:
        raise ValueError(f"kv_latent must be BF16, got {kv_latent.dtype}")
    if kv_latent.ndim == 3 and kv_latent.shape[1] == 1:
        kv_2d = kv_latent.squeeze(1)
    elif kv_latent.ndim == 2:
        kv_2d = kv_latent
    else:
        raise ValueError(
            f"kv_latent must be [T_kv, 576] or [T_kv, 1, 576], got {tuple(kv_latent.shape)}"
        )
    if int(kv_2d.shape[1]) != _ABSORBED_QK_DIM:
        raise ValueError(f"kv_latent last dim must be {_ABSORBED_QK_DIM}, got {kv_2d.shape[1]}")
    t_kv = int(kv_2d.shape[0])
    device = q_nope.device

    if (
        not _HAS_SM100_CUTE
        or not is_sm100(device)
        or num_heads <= 0
        or num_heads > GLM5_MLA_NUM_HEADS
        or t_q <= 0
        or t_kv <= 0
        or k_top <= 0
        or k_top > 2048
    ):
        return None

    def _align_bf16_3d(t: torch.Tensor) -> torch.Tensor:
        if (
            t.stride(2) == 1
            and t.data_ptr() % 16 == 0
            and t.stride(1) % 8 == 0
            and t.stride(0) % 8 == 0
        ):
            return t
        return t.clone(memory_format=torch.contiguous_format)

    qn_buf = _align_bf16_3d(q_nope)
    qp_buf = _align_bf16_3d(q_pe)
    kv_buf = kv_2d if kv_2d.stride(1) == 1 else kv_2d.clone(memory_format=torch.contiguous_format)
    tk_buf = tk_i32 if tk_i32.stride(1) == 1 else tk_i32.contiguous()

    dummy_i1, _, _, _ = _get_sm100_dummy_tensors(device)
    if cu_seqlens_q is not None or cu_seqlens_k is not None:
        if cu_seqlens_q is None:
            raise ValueError("cu_seqlens_q must be provided whenever cu_seqlens_k is provided")
        cu_q_buf = cu_seqlens_q.to(device=device, dtype=torch.int32).contiguous()
        cu_k_buf = (
            cu_q_buf
            if cu_seqlens_k is None
            else cu_seqlens_k.to(device=device, dtype=torch.int32).contiguous()
        )
        if (
            cu_q_buf.ndim != 1
            or cu_k_buf.ndim != 1
            or cu_q_buf.shape[0] != cu_k_buf.shape[0]
            or cu_q_buf.shape[0] < 2
        ):
            raise ValueError(
                f"cu_seqlens_q and cu_seqlens_k must be 1D tensors of matching length >= 2, "
                f"got {tuple(cu_q_buf.shape)} and {tuple(cu_k_buf.shape)}"
            )
        has_varlen = 1
        num_docs = int(cu_q_buf.shape[0]) - 1
    else:
        has_varlen = 0
        num_docs = 1
        cu_q_buf = dummy_i1
        cu_k_buf = dummy_i1

    out = torch.empty((t_q, num_heads, GLM5_MLA_KV_LORA_RANK), device=device, dtype=torch.bfloat16)
    lse = torch.empty((t_q, num_heads), device=device, dtype=torch.float32)
    kv_fp8 = torch.empty((t_kv, _ABSORBED_QK_DIM), device=device, dtype=torch.float8_e4m3fn)
    kv_scale = torch.empty((t_kv,), device=device, dtype=torch.float32)
    scale_log2 = float(sm_scale) * _LOG2E

    with torch.cuda.device(device):
        q_rows_per_cta = 4
        _quantize_kv_latent_fp8_kernel[(triton.cdiv(t_kv, q_rows_per_cta),)](
            kv_buf,
            kv_fp8,
            kv_scale,
            t_kv,
            int(kv_buf.stride(0)),
            ROWS_PER_CTA=q_rows_per_cta,
            num_warps=4,
        )
        fn = _get_sparse_mla_fp8_recomp_cute_kernel()
        fn(
            qn_buf,
            qp_buf,
            kv_fp8,
            kv_scale,
            tk_buf,
            cu_q_buf,
            cu_k_buf,
            out,
            lse,
            int(t_q),
            int(t_kv),
            int(num_heads),
            int(k_top),
            int(num_docs),
            int(has_varlen),
            1,
            float(scale_log2),
            int(qn_buf.stride(0)),
            int(qn_buf.stride(1)),
            int(qp_buf.stride(0)),
            int(qp_buf.stride(1)),
            int(tk_buf.stride(0)),
            int(out.stride(0)),
            int(out.stride(1)),
            int(lse.stride(0)),
            int(lse.stride(1)),
        )
    return out, lse, kv_fp8, kv_scale


def _try_cute_sparse_mla_backward(
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    kv_2d: torch.Tensor,
    out: torch.Tensor,
    grad_out: torch.Tensor,
    lse: torch.Tensor,
    topk_i32: torch.Tensor,
    cu_seqlens_q: torch.Tensor | None,
    cu_seqlens_k: torch.Tensor | None,
    sm_scale: float,
    *,
    need_dq_nope: bool,
    need_dq_pe: bool,
    need_dkv: bool,
    prequant_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None] | None:
    """Run native SM100 CuTe ``tcgen05`` sparse MLA backward when eligible."""
    device = q_nope.device
    t_q, num_heads, _ = q_nope.shape
    t_kv = int(kv_2d.shape[0])
    k_top = int(topk_i32.shape[1])
    if (
        not _HAS_SM100_CUTE
        or not is_sm100(device)
        or num_heads <= 0
        or num_heads > GLM5_MLA_NUM_HEADS
        or t_q <= 0
        or t_kv <= 0
        or k_top <= 0
        or q_nope.dtype != torch.bfloat16
        or q_pe.dtype != torch.bfloat16
        or kv_2d.dtype != torch.bfloat16
        or out.dtype != torch.bfloat16
        or lse.dtype != torch.float32
    ):
        return None

    def _align_bf16_3d(t: torch.Tensor) -> torch.Tensor:
        if (
            t.stride(2) == 1
            and t.data_ptr() % 16 == 0
            and t.stride(1) % 8 == 0
            and t.stride(0) % 8 == 0
        ):
            return t
        return t.clone(memory_format=torch.contiguous_format)

    qn_buf = _align_bf16_3d(q_nope)
    qp_buf = _align_bf16_3d(q_pe)
    o_buf = _align_bf16_3d(out)
    do_bf16 = grad_out if grad_out.dtype == torch.bfloat16 else grad_out.to(torch.bfloat16)
    do_buf = _align_bf16_3d(do_bf16)
    kv_buf = kv_2d if kv_2d.stride(1) == 1 else kv_2d.clone(memory_format=torch.contiguous_format)
    lse_buf = lse if lse.stride(1) == 1 else lse.contiguous()
    tk_buf = topk_i32 if topk_i32.stride(1) == 1 else topk_i32.contiguous()

    dummy_i1, _, _, _ = _get_sm100_dummy_tensors(device)
    if cu_seqlens_q is not None:
        cu_q_buf = cu_seqlens_q.to(device=device, dtype=torch.int32).contiguous()
        cu_k_buf = (
            cu_q_buf
            if cu_seqlens_k is None
            else cu_seqlens_k.to(device=device, dtype=torch.int32).contiguous()
        )
        if (
            cu_q_buf.ndim != 1
            or cu_k_buf.ndim != 1
            or cu_q_buf.shape[0] != cu_k_buf.shape[0]
            or cu_q_buf.shape[0] < 2
        ):
            raise ValueError(
                f"cu_seqlens_q and cu_seqlens_k must be 1D tensors of matching length >= 2, "
                f"got {tuple(cu_q_buf.shape)} and {tuple(cu_k_buf.shape)}"
            )
        has_varlen = 1
        num_docs = int(cu_q_buf.shape[0]) - 1
    else:
        has_varlen = 0
        num_docs = 1
        cu_q_buf = dummy_i1
        cu_k_buf = dummy_i1

    dq_nope = torch.empty_like(qn_buf, memory_format=torch.contiguous_format) if need_dq_nope else None
    dq_pe = torch.empty_like(qp_buf, memory_format=torch.contiguous_format) if need_dq_pe else None
    dqn_arg = dq_nope if dq_nope is not None else qn_buf
    dqp_arg = dq_pe if dq_pe is not None else qp_buf

    if need_dkv:
        dkv_acc = torch.zeros((t_kv, _ABSORBED_QK_DIM), device=device, dtype=torch.float32)
    else:
        dkv_acc = torch.empty((1, _ABSORBED_QK_DIM), device=device, dtype=torch.float32)

    use_prequant = (
        prequant_kv is not None
        and prequant_kv[0].is_cuda
        and prequant_kv[1].is_cuda
        and prequant_kv[0].device == device
        and prequant_kv[1].device == device
        and prequant_kv[0].dtype == torch.float8_e4m3fn
        and prequant_kv[1].dtype == torch.float32
        and prequant_kv[0].shape == (t_kv, _ABSORBED_QK_DIM)
        and prequant_kv[1].shape == (t_kv,)
        and prequant_kv[0].is_contiguous()
        and prequant_kv[1].is_contiguous()
    )
    if use_prequant:
        assert prequant_kv is not None
        kv_fp8, kv_scale = prequant_kv
    else:
        kv_fp8 = torch.empty((t_kv, _ABSORBED_QK_DIM), device=device, dtype=torch.float8_e4m3fn)
        kv_scale = torch.empty((t_kv,), device=device, dtype=torch.float32)

    grad_mask = (1 if need_dq_nope else 0) | (2 if need_dq_pe else 0) | (4 if need_dkv else 0)
    scale_log2 = float(sm_scale) * _LOG2E

    with torch.cuda.device(device):
        if not use_prequant:
            q_rows_per_cta = 4
            _quantize_kv_latent_fp8_kernel[(triton.cdiv(t_kv, q_rows_per_cta),)](
                kv_buf,
                kv_fp8,
                kv_scale,
                t_kv,
                int(kv_buf.stride(0)),
                ROWS_PER_CTA=q_rows_per_cta,
                num_warps=4,
            )
        fn = _get_sparse_mla_bwd_cute_kernel()
        fn(
            qn_buf,
            qp_buf,
            kv_fp8,
            kv_scale,
            o_buf,
            do_buf,
            lse_buf,
            tk_buf,
            cu_q_buf,
            cu_k_buf,
            dqn_arg,
            dqp_arg,
            dkv_acc,
            int(t_q),
            int(t_kv),
            int(num_heads),
            int(k_top),
            int(num_docs),
            int(has_varlen),
            int(grad_mask),
            float(sm_scale),
            float(scale_log2),
            int(qn_buf.stride(0)),
            int(qn_buf.stride(1)),
            int(qp_buf.stride(0)),
            int(qp_buf.stride(1)),
            int(o_buf.stride(0)),
            int(o_buf.stride(1)),
            int(do_buf.stride(0)),
            int(do_buf.stride(1)),
            int(lse_buf.stride(0)),
            int(lse_buf.stride(1)),
            int(tk_buf.stride(0)),
            int(dqn_arg.stride(0)),
            int(dqn_arg.stride(1)),
            int(dqp_arg.stride(0)),
            int(dqp_arg.stride(1)),
        )

        dkv_out: torch.Tensor | None = None
        if need_dkv:
            dkv_out = torch.empty((t_kv, _ABSORBED_QK_DIM), device=device, dtype=torch.bfloat16)
            rows_per_cta = 4
            _convert_unpermute_dkv_kernel[(triton.cdiv(t_kv, rows_per_cta),)](
                dkv_acc,
                dkv_out,
                t_kv,
                ROWS_PER_CTA=rows_per_cta,
                num_warps=4,
            )

    return dq_nope, dq_pe, dkv_out


def _triton_sparse_mla_backward(
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    kv_2d: torch.Tensor,
    out: torch.Tensor,
    grad_out: torch.Tensor,
    lse: torch.Tensor,
    global_topk: torch.Tensor,
    sm_scale: float,
    *,
    need_dq_nope: bool,
    need_dq_pe: bool,
    need_dkv: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    t_q, num_heads, _ = q_nope.shape
    t_kv = int(kv_2d.shape[0])
    k_top = int(global_topk.shape[1])
    device = q_nope.device

    dq_nope = torch.empty_like(q_nope) if need_dq_nope else None
    dq_pe = torch.empty_like(q_pe) if need_dq_pe else None
    dkv_acc = (
        torch.zeros((t_kv, _ABSORBED_QK_DIM), device=device, dtype=torch.float32)
        if need_dkv
        else None
    )

    if t_q == 0 or num_heads == 0 or k_top == 0 or t_kv == 0:
        if dq_nope is not None:
            dq_nope.zero_()
        if dq_pe is not None:
            dq_pe.zero_()
        dkv_out = dkv_acc.to(torch.bfloat16) if dkv_acc is not None else None
        return dq_nope, dq_pe, dkv_out

    qn_buf = q_nope if q_nope.stride(2) == 1 else q_nope.contiguous()
    qp_buf = q_pe if q_pe.stride(2) == 1 else q_pe.contiguous()
    kv_buf = kv_2d if kv_2d.stride(1) == 1 else kv_2d.contiguous()
    o_buf = out if out.stride(2) == 1 else out.contiguous()
    do_bf16 = grad_out if grad_out.dtype == torch.bfloat16 else grad_out.to(torch.bfloat16)
    do_buf = do_bf16 if do_bf16.stride(2) == 1 else do_bf16.contiguous()
    lse_buf = lse if lse.is_contiguous() else lse.contiguous()
    tk_buf = global_topk if global_topk.is_contiguous() else global_topk.contiguous()

    dqn_ptr = dq_nope if dq_nope is not None else qn_buf
    dqp_ptr = dq_pe if dq_pe is not None else qp_buf
    dkv_ptr = dkv_acc if dkv_acc is not None else lse_buf

    block_h = _select_block_h(num_heads)
    num_hg = triton.cdiv(num_heads, block_h)
    with torch.cuda.device(device):
        _glm5_sparse_mla_bwd_dq_dkv_kernel[(t_q, num_hg)](
            qn_buf,
            qp_buf,
            kv_buf,
            o_buf,
            do_buf,
            lse_buf,
            tk_buf,
            dqn_ptr,
            dqp_ptr,
            dkv_ptr,
            t_q,
            t_kv,
            k_top,
            float(sm_scale),
            qn_buf.stride(0),
            qn_buf.stride(1),
            qn_buf.stride(2),
            qp_buf.stride(0),
            qp_buf.stride(1),
            qp_buf.stride(2),
            kv_buf.stride(0),
            kv_buf.stride(1),
            o_buf.stride(0),
            o_buf.stride(1),
            o_buf.stride(2),
            do_buf.stride(0),
            do_buf.stride(1),
            do_buf.stride(2),
            lse_buf.stride(0),
            lse_buf.stride(1),
            tk_buf.stride(0),
            dqn_ptr.stride(0),
            dqn_ptr.stride(1),
            dqn_ptr.stride(2),
            dqp_ptr.stride(0),
            dqp_ptr.stride(1),
            dqp_ptr.stride(2),
            dkv_acc.stride(0) if dkv_acc is not None else 0,
            H_Q=num_heads,
            BLOCK_H=block_h,
            NEED_DQ_NOPE=need_dq_nope,
            NEED_DQ_PE=need_dq_pe,
            NEED_DKV=need_dkv,
            num_warps=8,
            num_stages=1,
        )

    dkv_out = dkv_acc.to(torch.bfloat16) if dkv_acc is not None else None
    return dq_nope, dq_pe, dkv_out


class _Glm5SparseMlaAutogradFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        q_nope: torch.Tensor,
        q_pe: torch.Tensor,
        kv_latent: torch.Tensor,
        topk_indices: torch.Tensor,
        sm_scale: float,
        cu_seqlens_q: torch.Tensor | None,
        cu_seqlens_k: torch.Tensor | None,
    ) -> torch.Tensor:
        recomp_mode = _detect_checkpoint_recompute_mode()
        need_any_grad = bool(
            ctx.needs_input_grad[0] or ctx.needs_input_grad[1] or ctx.needs_input_grad[2]
        )
        fp8_res: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        tk_i32_recomp: torch.Tensor | None = None
        if recomp_mode == 2 and need_any_grad:
            if topk_indices.dtype is torch.uint16:
                from .indexer import glm5_unpack_topk_indices_int32

                tk_i32_recomp = glm5_unpack_topk_indices_int32(topk_indices)
            elif topk_indices.dtype is torch.int32:
                tk_i32_recomp = topk_indices
            else:
                tk_i32_recomp = topk_indices.to(torch.int32)
            if tk_i32_recomp.stride(-1) != 1:
                tk_i32_recomp = tk_i32_recomp.contiguous()
            fp8_res = _try_cute_sparse_mla_fp8_recomp_forward(
                q_nope,
                q_pe,
                kv_latent,
                tk_i32_recomp,
                sm_scale,
                cu_seqlens_q,
                cu_seqlens_k,
            )

        if fp8_res is not None:
            out, lse, kv_fp8_save, kv_scale_save = fp8_res
            assert tk_i32_recomp is not None
            tk_i32_save = tk_i32_recomp
        else:
            out, lse = glm5_sparse_mla_forward_contiguous(
                q_nope,
                q_pe,
                kv_latent,
                topk_indices,
                sm_scale,
                cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_k=cu_seqlens_k,
                return_lse=True,
            )
            kv_fp8_save, kv_scale_save = _get_fp8_recomp_placeholders(
                q_nope.device, int(kv_latent.shape[0])
            )
            tk_i32_save = _get_topk_i32_recomp_placeholder(
                q_nope.device, int(topk_indices.shape[0]), int(topk_indices.shape[1])
            )

        # Pass 1 and Pass 2 save the exact same 11-tensor metadata schema (4B tk_i32 +
        # 1B/4B kv_fp8/kv_scale expanded placeholders in Pass 1 -> zero persistent
        # cross-layer HBM growth while satisfying torch.utils.checkpoint(use_reentrant=False)
        # metadata checks; real tk_i32/kv_fp8/kv_scale are reused directly in Pass-2 backward).
        ctx.save_for_backward(
            q_nope,
            q_pe,
            kv_latent,
            topk_indices,
            tk_i32_save,
            out,
            lse,
            cu_seqlens_q if cu_seqlens_q is not None else torch.empty(0, device=q_nope.device, dtype=torch.int32),
            cu_seqlens_k if cu_seqlens_k is not None else torch.empty(0, device=q_nope.device, dtype=torch.int32),
            kv_fp8_save,
            kv_scale_save,
        )
        ctx.sm_scale = float(sm_scale)
        ctx.has_cu_q = cu_seqlens_q is not None
        ctx.has_cu_k = cu_seqlens_k is not None
        ctx.kv_was_3d = kv_latent.ndim == 3
        return out

    @staticmethod
    def backward(
        ctx: Any,
        grad_out: torch.Tensor,
    ) -> tuple[torch.Tensor | None, ...]:
        need_dq_nope, need_dq_pe, need_dkv = (
            bool(ctx.needs_input_grad[0]),
            bool(ctx.needs_input_grad[1]),
            bool(ctx.needs_input_grad[2]),
        )
        if not (need_dq_nope or need_dq_pe or need_dkv):
            return (None,) * 7

        if grad_out.is_cuda:
            torch.cuda.set_device(grad_out.device)

        (
            q_nope,
            q_pe,
            kv_latent,
            topk_indices,
            tk_i32_saved,
            out,
            lse,
            cu_q_saved,
            cu_k_saved,
            kv_fp8_saved,
            kv_scale_saved,
        ) = ctx.saved_tensors
        cu_q = cu_q_saved if ctx.has_cu_q else None
        cu_k = cu_k_saved if ctx.has_cu_k else None
        kv_2d = kv_latent.squeeze(1) if ctx.kv_was_3d else kv_latent

        t_q, num_heads, k_top = int(q_nope.shape[0]), int(q_nope.shape[1]), int(topk_indices.shape[1])
        t_kv = int(kv_2d.shape[0])
        prequant_kv = (
            (kv_fp8_saved, kv_scale_saved)
            if (
                t_kv > 0
                and kv_fp8_saved.ndim == 2
                and kv_fp8_saved.shape[0] == t_kv
                and kv_fp8_saved.shape[1] == _ABSORBED_QK_DIM
                and kv_fp8_saved.stride(1) == 1
                and kv_fp8_saved.untyped_storage().nbytes() >= t_kv * _ABSORBED_QK_DIM
                and kv_scale_saved.ndim == 1
                and kv_scale_saved.shape[0] == t_kv
                and kv_scale_saved.untyped_storage().nbytes() >= t_kv * 4
            )
            else None
        )
        if t_q == 0 or num_heads == 0 or k_top == 0 or t_kv == 0:
            dq_nope = torch.zeros_like(q_nope) if need_dq_nope else None
            dq_pe = torch.zeros_like(q_pe) if need_dq_pe else None
            dkv = torch.zeros_like(kv_latent) if need_dkv else None
            return dq_nope, dq_pe, dkv, None, None, None, None

        if (
            prequant_kv is not None
            and tk_i32_saved.dtype is torch.int32
            and tk_i32_saved.ndim == 2
            and int(tk_i32_saved.shape[0]) == t_q
            and int(tk_i32_saved.shape[1]) == k_top
            and tk_i32_saved.stride(1) == 1
            and tk_i32_saved.untyped_storage().nbytes() >= t_q * k_top * 4
        ):
            tk_i32 = tk_i32_saved
        elif topk_indices.dtype is torch.int32:
            tk_i32 = topk_indices
        elif topk_indices.dtype is torch.uint16:
            from .indexer import glm5_unpack_topk_indices_int32

            tk_i32 = glm5_unpack_topk_indices_int32(topk_indices)
        else:
            tk_i32 = topk_indices.to(torch.int32)

        cute_res = _try_cute_sparse_mla_backward(
            q_nope,
            q_pe,
            kv_2d,
            out,
            grad_out,
            lse,
            tk_i32,
            cu_q,
            cu_k,
            ctx.sm_scale,
            need_dq_nope=need_dq_nope,
            need_dq_pe=need_dq_pe,
            need_dkv=need_dkv,
            prequant_kv=prequant_kv,
        )
        if cute_res is not None:
            dq_nope, dq_pe, dkv_2d = cute_res
        else:
            global_topk = _resolve_global_topk(tk_i32, t_kv, cu_q, cu_k)
            dq_nope, dq_pe, dkv_2d = _triton_sparse_mla_backward(
                q_nope,
                q_pe,
                kv_2d,
                out,
                grad_out,
                lse,
                global_topk,
                ctx.sm_scale,
                need_dq_nope=need_dq_nope,
                need_dq_pe=need_dq_pe,
                need_dkv=need_dkv,
            )

        dkv: torch.Tensor | None = None
        if dkv_2d is not None:
            dkv = dkv_2d.unsqueeze(1) if ctx.kv_was_3d else dkv_2d
        return dq_nope, dq_pe, dkv, None, None, None, None


def glm5_sparse_mla_autograd(
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    kv_latent: torch.Tensor,
    topk_indices: torch.Tensor,
    sm_scale: float,
    cu_seqlens_q: torch.Tensor | None = None,
    cu_seqlens_k: torch.Tensor | None = None,
) -> torch.Tensor:
    """Autograd-enabled Absorbed Sparse MLA using the exact 0-ULP contiguous forward.

    Forward delegates bit-for-bit to :func:`glm5_sparse_mla_forward_contiguous`
    (with ``return_lse=True``). Backward returns gradients ``(dq_nope, dq_pe,
    dkv_latent)`` via the native SM100 CuTe ``tcgen05`` FP8 E4M3 sparse backward
    (``1 <= H <= 64``, zero-copy ``Q_nope``/``Q_pe``/``dQ_nope``/``dQ_pe``,
    in-SMEM FP8 quantization of ``Q``/``dO``, fused ``sum(O*dO)``, and in-kernel
    varlen doc search) with a memory-bounded Triton sparse backward fallback
    for non-SM100 GPUs or ``H > 64``.
    """
    return _Glm5SparseMlaAutogradFn.apply(
        q_nope,
        q_pe,
        kv_latent,
        topk_indices,
        float(sm_scale),
        cu_seqlens_q,
        cu_seqlens_k,
    )


__all__ = [
    "GLM5_MLA_DEFAULT_TOPK",
    "GLM5_MLA_KV_LORA_RANK",
    "GLM5_MLA_NUM_HEADS",
    "GLM5_MLA_QK_NOPE_HEAD_DIM",
    "GLM5_MLA_QK_ROPE_HEAD_DIM",
    "GLM5_MLA_REGION_SIZE",
    "GLM5_MLA_V_HEAD_DIM",
    "glm5_mla_absorb_q",
    "glm5_mla_project_v",
    "glm5_mla_write_kv_cache",
    "glm5_sparse_mla_autograd",
    "glm5_sparse_mla_forward_contiguous",
    "glm5_sparse_mla_forward_paged",
]
