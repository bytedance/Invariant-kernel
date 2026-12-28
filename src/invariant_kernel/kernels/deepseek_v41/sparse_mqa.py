# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""0-ULP SM100 CSA2 Sparse MQA + Grouped ``wo_a`` kernels for DeepSeek-V4.1-Flash.

Implements bitwise-identical (``P == D == F``, ``TP=1 == TP=8``, ``B=1 == B=N``,
``diff_bits == 0``) CSA2 Sparse Multi-Query Attention (``H=64`` / ``H_local=8``,
``1`` KV head, ``D=512``, learnable per-head ``attn_sink``) and Grouped ``wo_a``
(``o_groups=8, o_lora_rank=1024``) forward/backward kernels:

* Left-aligned fixed-width ``W=128`` sliding-window index builder
  (:func:`dsv41_build_window_topk_idxs`) avoiding prefill/decode ``BK=64``
  tile shifts;
* Paged & ring-buffer KV-cache writers (:func:`dsv41_mqa_write_kv_cache`,
  :func:`dsv41_mqa_write_window_ring_cache`);
* Contiguous / batched / packed-varlen forward
  (:func:`dsv41_sparse_mqa_forward_contiguous`);
* Paged decode & chunked paged prefill forward
  (:func:`dsv41_sparse_mqa_forward_paged`) and zero-copy dual-pool
  window + compressed paged forward
  (:func:`dsv41_sparse_mqa_forward_paged_dual`);
* Autograd training wrapper (:func:`dsv41_sparse_mqa_autograd`) pairing the
  exact ``0-ULP`` BF16 SM100 CuTe ``tcgen05.mma.ws`` forward with the native
  SM100 CuTe ``tcgen05`` Pure-FP8 E4M3 sparse backward (computing ``dQ``,
  ``dKV``, and fused prologue ``d_attn_sink`` in one pass, with Triton BF16
  fallback for non-SM100 / ``H > 64``);
* ``0-ULP`` Grouped ``wo_a`` BF16 (:func:`dsv41_grouped_wo_a_bf16`) and
  ``1x128/128x128`` UE8M0 FP8 W8A8 (:func:`dsv41_grouped_wo_a_fp8`,
  :func:`dsv41_grouped_wo_a_fp8_forward`) projections matching ``TP=1 (G=8)``
  and ``TP=8 (G=1)`` bit-for-bit with exact autograd backward.

Frozen 0-ULP CSA2 Sparse MQA arithmetic contract:

1. Partition ``[0, K_sel)`` into fixed ``R_SPARSE = 128``-slot regions
   ``r = 0, 1, ..., ceil(K_sel / 128) - 1`` (``2`` sub-tiles of ``BK = 64``:
   ``1`` region for SWA ``K_sel = 128``; ``5`` balanced regions for CSA2
   ``K_sel = 640``; arbitrary ``+1`` lengths supported natively without padding).
2. On SM100 (B200) for all ``1 <= H <= 64``, execute the 5-warpgroup
   (``640``-thread) CuTe DSL ``tcgen05.mma.ws`` (``CtaGroup.ONE``) + 4-warp
   TMA ``gather4`` + double-buffered ``tS`` (TMEM) / ``sP`` (SMEM) +
   Dual-Correction kernel wired through :func:`load_or_compile_cute_aot` for
   contiguous, single-paged, and dual-paged paths.
3. Within each ``R_SPARSE = 128`` region, execute exact sequential ``K = 16``
   BF16->FP32 ``QK`` (even+odd 64-dim split summed via ``FADD2``), scale valid
   logits by ``sm_scale * log2(e)`` (``mul.rn.f32``), mask invalid / ``-1``
   slots to ``-inf``, run exact online softmax in FP32 (``ex2.approx.ftz.f32``),
   cast ``P`` once via ``cvt.rn.bf16x2.f32``, accumulate ``PV`` in FP32, and
   normalize each non-empty region to ``(o_r, lse_r_log2)``.
4. Fold regions in strict ascending order ``r = 0, 1, ...`` (in registers for
   virtual-split, or via the identical vectorized Split-KV merge kernel), then
   fold ``attn_sink[h]`` (pre-scaled natural-log logit) with overflow-safe
   ``m_final = max(m_tot, sink_log2)``:
   * Non-empty rows: ``w_o = exp2(m_tot - m_final)``,
     ``w_s = exp2(sink_log2 - m_final)``, ``denom = l_tot * w_o + w_s``,
     ``O = (tot * (w_o * rcp.rn(denom))).to(bf16)``,
     ``lse_log2 = m_final + __nv_log2f(denom)``.
   * All-``-1`` / empty rows: ``O = exact 0.0`` (no NaN), ``lse_log2 = sink_log2``.

Acyclic boundary: imports strictly from ``invariant_kernel.kernels.common``
and ``.spec`` (zero cross-model or ``integrations/`` imports, zero private ``_``
common attribute access, zero non-I/O env knobs, ``int64`` addressing through
``512K``, zero host syncs on forward paths, and 100% CUDA Graph safe).
"""

from __future__ import annotations

import contextlib
from pathlib import Path
import threading
from typing import Any

import torch
import triton
import triton.language as tl

from ..common.arch import is_sm100, sm_count
from ..common.cute_aot_cache import load_or_compile_cute_aot
from ..common.dummy_buf import get_dummy_out_buf
from ..common.fp8.backward import (
    fp8_quantize_weight_128x128_transposed,
    sm100_fp8_dgrad_eligible,
    sm100_fp8_wgrad_eligible,
)
from ..common.fp8.linear import (
    sm100_fp8_dgrad,
    sm100_fp8_linear_backward,
    sm100_fp8_linear_eligible,
    sm100_fp8_linear_forward,
)
from ..common.fp8.quant import (
    FP8_BWD_SCALE_FLOOR,
    extract_fp8_weight_for_deepgemm,
    fp8_quantize_weight_128x128,
)
from .router_rope import (
    dsv41_apply_trailing_rope,
    dsv41_can_mutate_grad_inplace,
    dsv41_interleaved_rope_forward,
)
from .spec import (
    DSV41_MQA_BLOCK_K,
    DSV41_MQA_DEFAULT_TOPK,
    DSV41_MQA_HEAD_DIM,
    DSV41_MQA_NUM_HEADS,
    DSV41_MQA_REGION_SIZE,
    DSV41_MQA_SLIDING_WINDOW,
    DSV41_MQA_SOFTMAX_SCALE,
    DSV41_O_GROUPS,
    DSV41_O_IN_FEATURES_PER_GROUP,
    DSV41_O_LORA_RANK,
)

try:
    import cutlass
    import cutlass.cute as cute
    from cutlass import BFloat16, Boolean, Float32, Float8E4M3FN, Int16, Int32, Int64, Uint8, Uint32, const_expr
    from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05
    import cutlass.pipeline as pipeline
    try:
        from cutlass.tensor_utils import LayoutEnum
    except ImportError:  # pragma: no cover - older CUTLASS DSL fallback
        from cutlass.utils import LayoutEnum
    import cutlass.utils.blackwell_helpers as sm100_utils
    from quack import copy_utils, layout_utils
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

    from ..common import cute_ptx_math as _ptx_math_mod
    from ..common import cute_ptx_mem as _ptx_mem_mod
    from ..common.cute_ptx_math import (
        UE8M0_AMAX_FLOOR_BWD,
        UE8M0_AMAX_FLOOR_FWD,
        abs_f32,
        add_rn,
        bf16x16_max_bf16x2,
        bf16x2_to_max_f32,
        bitcast_f32_to_i32,
        cvt_f32x4_to_e4m3x4,
        ex2_ftz,
        fp8_pack_qwarp_exps,
        fp8_quant16_bf16_qwarp_ue8m0,
        fp8_ue8m0_from_amax_f32,
        max_f32,
        mul_rn,
        nv_log2f,
        pack_bf16x2,
        quant8_bf16x2_with_inv_scale,
        rcp_rn,
        shfl_bfly_f32,
        shfl_bfly_u32,
        sub_rn,
        tcgen05_mma_ws_ss,
        tcgen05_mma_ws_ts,
        unpack_bf16x2,
        warp_redux_max_f32,
    )
    from ..common.cute_ptx_mem import (
        cp_async_cg_256,
        cp_async_commit,
        cp_async_wait_group,
        ld_global_cs_v4_u32,
        ld_global_f32,
        ld_global_s32,
        ld_global_v4_f32,
        ld_global_v4_u32,
        ld_shared_u32,
        ld_shared_v4_f32,
        ld_shared_v4_u32,
        st_global_cs_u32,
        st_global_cs_v2_u32,
        st_global_cs_v4_f32,
        st_global_cs_v4_u32,
        st_global_u32,
        st_shared_f32,
        st_shared_u32,
        st_shared_v4_f32,
        st_shared_v4_u32,
    )

    _HAS_SM100_CUTE = True
    _AOT_SOURCES: tuple[Path, ...] = (
        Path(__file__).resolve(),
        Path(_ptx_math_mod.__file__).resolve(),
        Path(_ptx_mem_mod.__file__).resolve(),
    )
except Exception:  # pragma: no cover - CPU / non-CuTe environments
    _HAS_SM100_CUTE = False
    _AOT_SOURCES = (Path(__file__).resolve(),)

_LOG2E: float = 1.4426950408889634
_LN2_FLOAT: float = 0.6931471805599453
_SPLIT_KV_MAX_WORKSPACE_BYTES: int = 64 * 1024 * 1024
_CUTE_COMPILE_OPTS: str = "--opt-level 3 --enable-tvm-ffi"
_GROUPED_WOA_AOT_OPTS: str = "--enable-tvm-ffi"
_GROUPED_WOA_LEAN_BNS: tuple[int, ...] = (8, 16, 32, 64)
# (tile_m, tile_n, tile_k, cluster_m, cluster_n)
_GROUPED_WOA_QUACK_SPECS: dict[str, tuple[int, int, int, int, int]] = {
    "q128_c11": (128, 256, 64, 1, 1),
    "q256_c21": (256, 256, 64, 2, 1),
    "q256_c22": (256, 256, 64, 2, 2),
}


def _compiled_cache() -> tuple[threading.Lock, dict[tuple[Any, ...], Any]]:
    """Isolated cache holder preceding @cute.jit to prevent module-global ref cycles."""
    holder = getattr(_compiled_cache, "_state", None)
    if holder is None:
        holder = (threading.Lock(), {})
        _compiled_cache._state = holder  # type: ignore[attr-defined]
    return holder


# ============================================================================
# 1. Left-Aligned Fixed-Width Window Index Builder & KV-Cache Writers
# ============================================================================


@triton.jit(do_not_specialize=["total_tokens", "window_size"])
def _dsv41_build_window_topk_kernel(
    pos_ptr,
    out_ptr,
    total_tokens,
    window_size,
    stride_pos,
    stride_out_t,
    stride_out_w,
    RING_MODE: tl.constexpr,
    DOC_LOCAL: tl.constexpr,
    BLOCK_W: tl.constexpr,
) -> None:
    """Emit fixed-width left-aligned sliding-window indices with trailing ``-1``."""
    tok = tl.program_id(0).to(tl.int64)
    tokens_i64 = total_tokens + tl.zeros((), dtype=tl.int64)
    if tok >= tokens_i64:
        return

    s_pos = stride_pos + tl.zeros((), dtype=tl.int64)
    s_ot = stride_out_t + tl.zeros((), dtype=tl.int64)
    s_ow = stride_out_w + tl.zeros((), dtype=tl.int64)
    win_i64 = window_size + tl.zeros((), dtype=tl.int64)

    pos = tl.load(pos_ptr + tok * s_pos).to(tl.int64)
    w_len = tl.minimum(pos + 1, win_i64)
    w_len = tl.maximum(w_len, 0)
    j = tl.arange(0, BLOCK_W).to(tl.int64)
    in_w = j < win_i64
    valid = j < w_len

    if RING_MODE:
        first_pos = pos - w_len + 1
        idx_val = (first_pos + j) % win_i64
    elif DOC_LOCAL:
        first_pos = pos - w_len + 1
        idx_val = first_pos + j
    else:
        first_tok = tok - w_len + 1
        idx_val = first_tok + j

    out_val = tl.where(valid, idx_val, -1).to(tl.int32)
    tl.store(out_ptr + tok * s_ot + j * s_ow, out_val, mask=in_w)


def dsv41_build_window_topk_idxs(
    position_ids: torch.Tensor,
    *,
    window_size: int = DSV41_MQA_SLIDING_WINDOW,
    ring_mode: bool = False,
    doc_local: bool = False,
) -> torch.Tensor:
    """Build left-aligned fixed-width ``W`` sliding-window indices with trailing ``-1``.

    Avoids prefill-vs-decode ``BK=64`` tile alignment drift by always placing
    the valid ascending window ``[max(seq_start, pos - W + 1) .. pos]`` in
    slots ``0 .. w_len - 1`` and ``-1`` in trailing slots ``w_len .. W - 1``.

    Args:
        position_ids: ``[B, S]`` or ``[T]`` int32/int64 token positions.
        window_size: Fixed window width (default ``128``).
        ring_mode: If True, returns ring-buffer slots ``(first_pos + j) % W``
            matching decode ``window_kv_cache[b, pos % W]``.
        doc_local: For 1D ``[T]`` non-ring inputs: if True, returns doc/request-local
            indices ``pos - w_len + 1 + j`` (for ``cu_seqlens`` varlen or non-ring
            paged decode / chunked prefill where ``pos >= tok``); if False, returns
            global packed indices ``tok - w_len + 1 + j``. Ignored for 2D ``[B, S]``
            inputs, which always emit per-batch local ``pos - w_len + 1 + j``.
    """
    if window_size <= 0:
        raise ValueError(f"window_size must be positive, got {window_size}")
    if position_ids.ndim not in (1, 2):
        raise ValueError(
            f"position_ids must be 1D [T] or 2D [B, S], got {tuple(position_ids.shape)}"
        )
    if position_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"position_ids must be int32 or int64, got {position_ids.dtype}")

    is_2d = position_ids.ndim == 2
    if is_2d:
        pos_i64 = position_ids.to(torch.int64)
        w_len = (pos_i64 + 1).clamp(min=0, max=window_size).unsqueeze(-1)
        j = torch.arange(window_size, device=position_ids.device, dtype=torch.int64).view(1, 1, -1)
        valid = j < w_len
        first_pos = pos_i64.unsqueeze(-1) - w_len + 1
        vals = (first_pos + j) % window_size if ring_mode else (first_pos + j)
        return torch.where(valid, vals, -1).to(torch.int32).contiguous()

    total_tokens = int(position_ids.shape[0])
    out = torch.empty((total_tokens, window_size), device=position_ids.device, dtype=torch.int32)
    if total_tokens == 0:
        return out

    if position_ids.is_cuda:
        pos_c = position_ids if position_ids.stride(0) == 1 else position_ids.contiguous()
        block_w = max(16, triton.next_power_of_2(window_size))
        with torch.cuda.device(position_ids.device):
            _dsv41_build_window_topk_kernel[(total_tokens,)](
                pos_c,
                out,
                total_tokens,
                window_size,
                pos_c.stride(0),
                out.stride(0),
                out.stride(1),
                RING_MODE=bool(ring_mode),
                DOC_LOCAL=bool(doc_local),
                BLOCK_W=block_w,
                num_warps=4,
                num_stages=1,
            )
        return out

    pos_i64 = position_ids.to(torch.int64)
    w_len = (pos_i64 + 1).clamp(min=0, max=window_size).unsqueeze(-1)
    j = torch.arange(window_size, dtype=torch.int64).view(1, -1)
    valid = j < w_len
    if ring_mode:
        first_pos = pos_i64.unsqueeze(-1) - w_len + 1
        vals = (first_pos + j) % window_size
    elif doc_local:
        first_pos = pos_i64.unsqueeze(-1) - w_len + 1
        vals = first_pos + j
    else:
        tok_idx = torch.arange(total_tokens, dtype=torch.int64).unsqueeze(-1)
        vals = tok_idx - w_len + 1 + j
    return torch.where(valid, vals, -1).to(torch.int32).contiguous()


@triton.jit(do_not_specialize=["total_tokens", "block_size", "num_blocks"])
def _dsv41_mqa_write_kv_cache_kernel(
    kv_ptr,
    kv_cache_ptr,
    slot_mapping_ptr,
    total_tokens,
    block_size,
    num_blocks,
    stride_kv_t,
    stride_kv_d,
    stride_c_blk,
    stride_c_tok,
    stride_c_d,
    stride_sm,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
) -> None:
    """Write BF16 ``kv [T, 512]`` into paged ``kv_cache [num_blocks, block_size, 512]``."""
    row = tl.program_id(0).to(tl.int64)
    tokens_i64 = total_tokens + tl.zeros((), dtype=tl.int64)
    if row >= tokens_i64:
        return

    s_sm = stride_sm + tl.zeros((), dtype=tl.int64)
    slot = tl.load(slot_mapping_ptr + row * s_sm).to(tl.int64)
    if slot < 0:
        return

    bs_i64 = block_size + tl.zeros((), dtype=tl.int64)
    nb_i64 = num_blocks + tl.zeros((), dtype=tl.int64)
    blk_idx = slot // bs_i64
    blk_off = slot - blk_idx * bs_i64
    tl.device_assert(blk_idx >= 0, "dsv41_mqa_write_kv_cache: negative block index")
    tl.device_assert(blk_idx < nb_i64, "dsv41_mqa_write_kv_cache: block index out of bounds")

    s_kv_t = stride_kv_t + tl.zeros((), dtype=tl.int64)
    s_kv_d = stride_kv_d + tl.zeros((), dtype=tl.int64)
    s_c_blk = stride_c_blk + tl.zeros((), dtype=tl.int64)
    s_c_tok = stride_c_tok + tl.zeros((), dtype=tl.int64)
    s_c_d = stride_c_d + tl.zeros((), dtype=tl.int64)

    d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
    d_mask = d_offs < D
    vals = tl.load(kv_ptr + row * s_kv_t + d_offs * s_kv_d, mask=d_mask, other=0.0)
    tl.store(
        kv_cache_ptr + blk_idx * s_c_blk + blk_off * s_c_tok + d_offs * s_c_d,
        vals,
        mask=d_mask,
    )


def dsv41_mqa_write_kv_cache(
    kv: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> None:
    """Write BF16 ``kv [T, 512]`` into paged ``kv_cache [num_blocks, block_size, 512]``.

    Supports ``kv`` shaped ``[T, 512]`` or ``[T, 1, 512]`` and ``kv_cache``
    shaped ``[num_blocks, block_size, 512]`` or ``[num_blocks, block_size, 1, 512]``.
    Negative slots in ``slot_mapping`` are skipped. Zero host sync and CUDA Graph safe.
    """
    if not kv.is_cuda or not kv_cache.is_cuda or not slot_mapping.is_cuda:
        raise ValueError("dsv41_mqa_write_kv_cache requires CUDA tensors")
    if not (kv.device == kv_cache.device == slot_mapping.device):
        raise ValueError("all tensors passed to dsv41_mqa_write_kv_cache must share the same device")

    if kv.ndim == 3 and kv.shape[1] == 1:
        kv_2d = kv.squeeze(1)
    elif kv.ndim == 2:
        kv_2d = kv
    else:
        raise ValueError(f"kv must be [T, D] or [T, 1, D], got {tuple(kv.shape)}")

    if kv_cache.ndim == 4 and kv_cache.shape[2] == 1:
        cache_3d = kv_cache.squeeze(2)
    elif kv_cache.ndim == 3:
        cache_3d = kv_cache
    else:
        raise ValueError(
            f"kv_cache must be [num_blocks, block_size, D] or [..., 1, D], got {tuple(kv_cache.shape)}"
        )

    total_tokens, head_dim = int(kv_2d.shape[0]), int(kv_2d.shape[1])
    if int(cache_3d.shape[2]) != head_dim:
        raise ValueError(f"kv_cache last dim {cache_3d.shape[2]} != kv dim {head_dim}")
    if kv_2d.dtype != cache_3d.dtype:
        raise ValueError(f"dtype mismatch: kv={kv_2d.dtype} vs kv_cache={cache_3d.dtype}")
    if slot_mapping.ndim != 1 or int(slot_mapping.shape[0]) != total_tokens:
        raise ValueError(
            f"slot_mapping must have shape [{total_tokens}], got {tuple(slot_mapping.shape)}"
        )
    if slot_mapping.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"slot_mapping must be int32 or int64, got {slot_mapping.dtype}")

    if total_tokens == 0:
        return None
    num_blocks = int(cache_3d.shape[0])
    block_size = int(cache_3d.shape[1])
    if num_blocks <= 0 or block_size <= 0:
        raise ValueError(
            f"kv_cache num_blocks ({num_blocks}) and block_size ({block_size}) must be positive"
        )

    block_d = max(16, triton.next_power_of_2(head_dim))
    with torch.cuda.device(kv_2d.device):
        _dsv41_mqa_write_kv_cache_kernel[(total_tokens,)](
            kv_2d,
            cache_3d,
            slot_mapping,
            total_tokens,
            block_size,
            num_blocks,
            kv_2d.stride(0),
            kv_2d.stride(1),
            cache_3d.stride(0),
            cache_3d.stride(1),
            cache_3d.stride(2),
            slot_mapping.stride(0),
            D=head_dim,
            BLOCK_D=block_d,
            num_warps=4,
            num_stages=1,
        )
    return None


@triton.jit(do_not_specialize=["total_tokens", "window_size", "max_batch"])
def _dsv41_mqa_write_ring_kernel(
    kv_ptr,
    ring_ptr,
    pos_ptr,
    req_ptr,
    total_tokens,
    window_size,
    max_batch,
    stride_kv_t,
    stride_kv_d,
    stride_r_b,
    stride_r_w,
    stride_r_d,
    stride_pos,
    stride_req,
    HAS_REQ: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
) -> None:
    """Write ``kv[tok]`` into ring buffer ``ring[req, pos % window_size]``."""
    row = tl.program_id(0).to(tl.int64)
    tokens_i64 = total_tokens + tl.zeros((), dtype=tl.int64)
    if row >= tokens_i64:
        return

    s_pos = stride_pos + tl.zeros((), dtype=tl.int64)
    pos = tl.load(pos_ptr + row * s_pos).to(tl.int64)
    if pos < 0:
        return

    if HAS_REQ:
        s_req = stride_req + tl.zeros((), dtype=tl.int64)
        req = tl.load(req_ptr + row * s_req).to(tl.int64)
    else:
        req = row
    if req < 0:
        return

    mb_i64 = max_batch + tl.zeros((), dtype=tl.int64)
    win_i64 = window_size + tl.zeros((), dtype=tl.int64)
    tl.device_assert(req >= 0, "dsv41_mqa_write_window_ring_cache: negative req_id")
    tl.device_assert(req < mb_i64, "dsv41_mqa_write_window_ring_cache: req_id out of bounds")
    slot = pos % win_i64

    s_kv_t = stride_kv_t + tl.zeros((), dtype=tl.int64)
    s_kv_d = stride_kv_d + tl.zeros((), dtype=tl.int64)
    s_r_b = stride_r_b + tl.zeros((), dtype=tl.int64)
    s_r_w = stride_r_w + tl.zeros((), dtype=tl.int64)
    s_r_d = stride_r_d + tl.zeros((), dtype=tl.int64)

    d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
    d_mask = d_offs < D
    vals = tl.load(kv_ptr + row * s_kv_t + d_offs * s_kv_d, mask=d_mask, other=0.0)
    tl.store(
        ring_ptr + req * s_r_b + slot * s_r_w + d_offs * s_r_d,
        vals,
        mask=d_mask,
    )


def dsv41_mqa_write_window_ring_cache(
    kv: torch.Tensor,
    window_cache: torch.Tensor,
    positions: torch.Tensor,
    req_ids: torch.Tensor | None = None,
) -> None:
    """Write ``kv [T, 512]`` (or ``[B, 1, 512]``) into ring cache ``[max_batch, W, 512]``."""
    if not kv.is_cuda or not window_cache.is_cuda or not positions.is_cuda:
        raise ValueError("dsv41_mqa_write_window_ring_cache requires CUDA tensors")
    if not (kv.device == window_cache.device == positions.device):
        raise ValueError("all tensors passed to dsv41_mqa_write_window_ring_cache must share device")
    if kv.ndim == 3 and kv.shape[1] == 1:
        kv_2d = kv.squeeze(1)
    elif kv.ndim == 2:
        kv_2d = kv
    else:
        raise ValueError(f"kv must be [T, D] or [B, 1, D], got {tuple(kv.shape)}")
    if window_cache.ndim != 3:
        raise ValueError(
            f"window_cache must be 3D [max_batch, W, D], got {tuple(window_cache.shape)}"
        )
    total_tokens, head_dim = int(kv_2d.shape[0]), int(kv_2d.shape[1])
    max_batch, win_size, cache_dim = (
        int(window_cache.shape[0]),
        int(window_cache.shape[1]),
        int(window_cache.shape[2]),
    )
    if cache_dim != head_dim:
        raise ValueError(f"window_cache dim {cache_dim} != kv dim {head_dim}")
    if kv_2d.dtype != window_cache.dtype:
        raise ValueError(f"dtype mismatch: kv={kv_2d.dtype} vs window_cache={window_cache.dtype}")
    if positions.ndim != 1 or int(positions.shape[0]) != total_tokens:
        raise ValueError(
            f"positions must have shape [{total_tokens}], got {tuple(positions.shape)}"
        )
    if req_ids is not None:
        if not req_ids.is_cuda or req_ids.device != kv_2d.device:
            raise ValueError("req_ids must be on the same CUDA device")
        if req_ids.ndim != 1 or int(req_ids.shape[0]) != total_tokens:
            raise ValueError(
                f"req_ids must have shape [{total_tokens}], got {tuple(req_ids.shape)}"
            )
    if total_tokens == 0:
        return None
    block_d = max(16, triton.next_power_of_2(head_dim))
    req_arg = req_ids if req_ids is not None else positions
    with torch.cuda.device(kv_2d.device):
        _dsv41_mqa_write_ring_kernel[(total_tokens,)](
            kv_2d,
            window_cache,
            positions,
            req_arg,
            total_tokens,
            win_size,
            max_batch,
            kv_2d.stride(0),
            kv_2d.stride(1),
            window_cache.stride(0),
            window_cache.stride(1),
            window_cache.stride(2),
            positions.stride(0),
            req_arg.stride(0),
            HAS_REQ=req_ids is not None,
            D=head_dim,
            BLOCK_D=block_d,
            num_warps=4,
            num_stages=1,
        )
    return None


# ============================================================================
# 2. GPU Metadata Prep Kernels (Zero Host Sync, CUDA Graph Safe)
# ============================================================================


@triton.jit
def _triton_upper_bound_cu_seqlens(
    cu_ptr,
    row_i32,
    num_docs,
    mask,
    BLOCK_N: tl.constexpr,
):
    """24-iter GPU binary search over ``cu_ptr[1..num_docs]`` -> doc_id with ``cu[doc+1] > row``."""
    lo = tl.zeros((BLOCK_N,), dtype=tl.int32)
    hi = tl.full((BLOCK_N,), num_docs - 1, dtype=tl.int32)
    for _ in range(24):
        active = lo < hi
        mid = (lo + hi) >> 1
        end_val = tl.load(cu_ptr + (mid + 1).to(tl.int64), mask=mask, other=0).to(tl.int32)
        go_right = active & (end_val <= row_i32)
        lo = tl.where(go_right, mid + 1, lo)
        hi = tl.where(active & (~go_right), mid, hi)
    return lo


@triton.jit(do_not_specialize=["t_q", "t_kv", "num_docs"])
def _prepare_varlen_doc_meta_kernel(
    cu_q_ptr,
    cu_k_ptr,
    doc_k_start_ptr,
    doc_k_len_ptr,
    t_q,
    t_kv,
    num_docs,
    BLOCK_N: tl.constexpr,
) -> None:
    """Resolve per-token ``(doc_k_start, doc_k_len)`` from ``cu_seqlens_q/k``."""
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
    t_q_i64 = t_q + tl.zeros((), dtype=tl.int64)
    mask = offs < t_q_i64

    total_valid = tl.load(cu_q_ptr + (num_docs + tl.zeros((), dtype=tl.int64))).to(tl.int64)
    in_doc = mask & (offs < total_valid)
    row_i32 = offs.to(tl.int32)
    lo = _triton_upper_bound_cu_seqlens(cu_q_ptr, row_i32, num_docs, in_doc, BLOCK_N=BLOCK_N)
    lo_i64 = lo.to(tl.int64)
    tl.device_assert(tl.where(in_doc, (lo_i64 >= 0) & (lo_i64 < num_docs), True), "doc_id OOB")
    k_start = tl.load(cu_k_ptr + lo_i64, mask=in_doc, other=0).to(tl.int64)
    k_end = tl.load(cu_k_ptr + (lo_i64 + 1), mask=in_doc, other=0).to(tl.int64)
    t_kv_i64 = t_kv + tl.zeros((), dtype=tl.int64)
    k_start = tl.minimum(tl.maximum(k_start, 0), t_kv_i64)
    k_end = tl.minimum(tl.maximum(k_end, k_start), t_kv_i64)
    k_len = k_end - k_start

    tl.store(doc_k_start_ptr + offs, tl.where(in_doc, k_start, 0).to(tl.int32), mask=mask)
    tl.store(doc_k_len_ptr + offs, tl.where(in_doc, k_len, 0).to(tl.int32), mask=mask)


@triton.jit(do_not_specialize=["t_q", "num_reqs", "max_kv_slots"])
def _prepare_paged_req_meta_kernel(
    qsl_ptr,
    seq_lens_ptr,
    req_id_ptr,
    doc_k_len_ptr,
    t_q,
    num_reqs,
    max_kv_slots,
    BLOCK_N: tl.constexpr,
) -> None:
    """Resolve per-token ``(req_id, seq_len)`` from ``query_start_loc`` and ``seq_lens``."""
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
    t_q_i64 = t_q + tl.zeros((), dtype=tl.int64)
    mask = offs < t_q_i64

    total_valid = tl.load(qsl_ptr + (num_reqs + tl.zeros((), dtype=tl.int64))).to(tl.int64)
    in_req = mask & (offs < total_valid)
    row_i32 = offs.to(tl.int32)
    lo = _triton_upper_bound_cu_seqlens(qsl_ptr, row_i32, num_reqs, in_req, BLOCK_N=BLOCK_N)
    lo_i64 = lo.to(tl.int64)
    tl.device_assert(tl.where(in_req, (lo_i64 >= 0) & (lo_i64 < num_reqs), True), "req_id OOB")
    slen = tl.load(seq_lens_ptr + lo_i64, mask=in_req, other=0).to(tl.int64)
    max_kv_i64 = max_kv_slots + tl.zeros((), dtype=tl.int64)
    slen = tl.minimum(tl.maximum(slen, 0), max_kv_i64)

    tl.store(req_id_ptr + offs, tl.where(in_req, lo, -1).to(tl.int32), mask=mask)
    tl.store(doc_k_len_ptr + offs, tl.where(in_req, slen, 0).to(tl.int32), mask=mask)


@triton.jit(do_not_specialize=["t_q", "t_kv", "k_top", "batch_s_q", "batch_s_kv"])
def _resolve_global_topk_kernel(
    topk_ptr,
    doc_k_start_ptr,
    doc_k_len_ptr,
    out_ptr,
    t_q,
    t_kv,
    k_top,
    batch_s_q,
    batch_s_kv,
    stride_tk_t,
    stride_tk_k,
    HAS_VARLEN: tl.constexpr,
    BLOCK_K: tl.constexpr,
) -> None:
    """Convert in-doc/batched top-k indices to global ``[0, t_kv)`` indices or ``-1``."""
    row = tl.program_id(0).to(tl.int64)
    kb = tl.program_id(1).to(tl.int64)
    t_q_i64 = t_q + tl.zeros((), dtype=tl.int64)
    if row >= t_q_i64:
        return

    t_kv_i64 = t_kv + tl.zeros((), dtype=tl.int64)
    k_top_i64 = k_top + tl.zeros((), dtype=tl.int64)
    s_tk_t = stride_tk_t + tl.zeros((), dtype=tl.int64)
    s_tk_k = stride_tk_k + tl.zeros((), dtype=tl.int64)

    if HAS_VARLEN:
        k_start = tl.load(doc_k_start_ptr + row).to(tl.int64)
        k_len = tl.load(doc_k_len_ptr + row).to(tl.int64)
    else:
        bsq_i64 = batch_s_q + tl.zeros((), dtype=tl.int64)
        bskv_i64 = batch_s_kv + tl.zeros((), dtype=tl.int64)
        if bsq_i64 > 0:
            k_start = (row // bsq_i64) * bskv_i64
            k_len = bskv_i64
        else:
            k_start = tl.zeros((), dtype=tl.int64)
            k_len = t_kv_i64

    offs = kb * BLOCK_K + tl.arange(0, BLOCK_K).to(tl.int64)
    mask = offs < k_top_i64
    raw = tl.load(topk_ptr + row * s_tk_t + offs * s_tk_k, mask=mask, other=-1).to(tl.int64)
    valid = mask & (raw >= 0) & (raw < k_len)
    g_idx = k_start + raw
    valid = valid & (g_idx >= 0) & (g_idx < t_kv_i64)
    safe_g = tl.where(valid, g_idx, 0)
    tl.device_assert(
        tl.where(valid, (safe_g >= 0) & (safe_g < t_kv_i64), True),
        "dsv41 resolve_global_topk g_idx OOB",
    )
    tl.store(out_ptr + row * k_top_i64 + offs, tl.where(valid, safe_g, -1).to(tl.int32), mask=mask)


# ============================================================================
# 3. Triton Non-SM100 / H>64 Fallback Sparse MQA Forward (Exact R_SPARSE=128)
# ============================================================================


@triton.jit
def _sparse_mqa_compute_region_triton(
    q0,
    q1,
    kv_ptr,
    topk_ptr,
    block_table_ptr,
    win_kv_ptr,
    win_block_table_ptr,
    t_i64,
    t_kv_i64,
    t_win_kv_i64,
    k_top_i64,
    region_idx,
    doc_k_start,
    doc_k_len,
    win_doc_k_len,
    req_i64,
    req_valid,
    bs_i64,
    max_blocks_i64,
    win_bs_i64,
    win_max_blocks_i64,
    win_k_slots_i64,
    win_idx_offset_i64,
    scale_log2,
    s_kv_t,
    s_kv_d,
    s_c_blk,
    s_c_tok,
    s_c_d,
    s_w_blk,
    s_w_tok,
    s_w_d,
    s_tk_t,
    s_tk_k,
    s_bt_b,
    s_bt_k,
    s_wbt_b,
    s_wbt_k,
    BLOCK_H: tl.constexpr,
    IS_PAGED: tl.constexpr,
    IS_DUAL: tl.constexpr,
):
    """Execute one frozen ``R_SPARSE = 128`` (``2 x BK=64``) CSA2 Sparse MQA region."""
    neg_inf = -float("inf")
    acc0 = tl.zeros((BLOCK_H, 256), dtype=tl.float32)
    acc1 = tl.zeros((BLOCK_H, 256), dtype=tl.float32)
    m_r = tl.full((BLOCK_H,), neg_inf, dtype=tl.float32)
    l_r = tl.zeros((BLOCK_H,), dtype=tl.float32)

    d256 = tl.arange(0, 256).to(tl.int64)
    tile_offs = tl.arange(0, 64).to(tl.int64)
    region_base = (region_idx + tl.zeros((), dtype=tl.int64)) * 128

    for sub in range(2):
        sub_base = region_base + sub * 64
        slots = sub_base + tile_offs
        slot_in = slots < k_top_i64
        raw_idx = tl.load(
            topk_ptr + t_i64 * s_tk_t + slots * s_tk_k,
            mask=slot_in,
            other=-1,
        ).to(tl.int64)

        use_win = IS_DUAL and (sub_base < win_k_slots_i64)
        if use_win:
            valid = slot_in & req_valid & (raw_idx >= 0) & (raw_idx < win_doc_k_len)
            lb = tl.where(valid, raw_idx // win_bs_i64, 0)
            off = tl.where(valid, raw_idx - lb * win_bs_i64, 0)
            valid = valid & (lb < win_max_blocks_i64)
            safe_req = tl.where(req_valid, req_i64, 0)
            safe_lb = tl.where(valid, lb, 0)
            tl.device_assert(
                tl.where(
                    valid,
                    (safe_req >= 0) & (safe_lb >= 0) & (safe_lb < win_max_blocks_i64),
                    True,
                ),
                "dsv41 sparse mqa win block_table idx OOB",
            )
            pb = tl.load(
                win_block_table_ptr + safe_req * s_wbt_b + safe_lb * s_wbt_k,
                mask=valid,
                other=-1,
            ).to(tl.int64)
            valid = valid & (pb >= 0) & ((pb * win_bs_i64 + off) < t_win_kv_i64)
            safe_wslot = tl.where(valid, pb * win_bs_i64 + off, 0)
            tl.device_assert(
                tl.where(
                    valid,
                    (pb >= 0)
                    & (off >= 0)
                    & (off < win_bs_i64)
                    & (safe_wslot >= 0)
                    & (safe_wslot < t_win_kv_i64),
                    True,
                ),
                "dsv41 sparse mqa win kv idx OOB",
            )
            kv_row_off = tl.where(valid, pb * s_w_blk + off * s_w_tok, 0)
            src_kv_ptr = win_kv_ptr
            stride_d = s_w_d
        elif IS_PAGED:
            adj_raw = raw_idx - win_idx_offset_i64 if IS_DUAL else raw_idx
            valid = slot_in & req_valid & (adj_raw >= 0) & (adj_raw < doc_k_len)
            lb = tl.where(valid, adj_raw // bs_i64, 0)
            off = tl.where(valid, adj_raw - lb * bs_i64, 0)
            valid = valid & (lb < max_blocks_i64)
            safe_req = tl.where(req_valid, req_i64, 0)
            safe_lb = tl.where(valid, lb, 0)
            tl.device_assert(
                tl.where(
                    valid,
                    (safe_req >= 0) & (safe_lb >= 0) & (safe_lb < max_blocks_i64),
                    True,
                ),
                "dsv41 sparse mqa paged block_table idx OOB",
            )
            pb = tl.load(
                block_table_ptr + safe_req * s_bt_b + safe_lb * s_bt_k,
                mask=valid,
                other=-1,
            ).to(tl.int64)
            valid = valid & (pb >= 0) & ((pb * bs_i64 + off) < t_kv_i64)
            safe_slot = tl.where(valid, pb * bs_i64 + off, 0)
            tl.device_assert(
                tl.where(
                    valid,
                    (pb >= 0)
                    & (off >= 0)
                    & (off < bs_i64)
                    & (safe_slot >= 0)
                    & (safe_slot < t_kv_i64),
                    True,
                ),
                "dsv41 sparse mqa paged kv idx OOB",
            )
            kv_row_off = tl.where(valid, pb * s_c_blk + off * s_c_tok, 0)
            src_kv_ptr = kv_ptr
            stride_d = s_c_d
        else:
            valid = slot_in & (raw_idx >= 0) & (raw_idx < doc_k_len)
            g_idx = doc_k_start + raw_idx
            valid = valid & (g_idx >= 0) & (g_idx < t_kv_i64)
            safe_g = tl.where(valid, g_idx, 0)
            tl.device_assert(
                tl.where(valid, (safe_g >= 0) & (safe_g < t_kv_i64), True),
                "dsv41 sparse mqa contiguous kv idx OOB",
            )
            kv_row_off = tl.where(valid, safe_g * s_kv_t, 0)
            src_kv_ptr = kv_ptr
            stride_d = s_kv_d

        any_valid = tl.sum(valid.to(tl.int32), axis=0) > 0
        if any_valid:
            row_ptrs = src_kv_ptr + kv_row_off[:, None]
            k0 = tl.load(row_ptrs + d256[None, :] * stride_d, mask=valid[:, None], other=0.0)
            k1 = tl.load(row_ptrs + (256 + d256[None, :]) * stride_d, mask=valid[:, None], other=0.0)

            s = tl.dot(q0, tl.trans(k0), out_dtype=tl.float32)
            s = tl.dot(q1, tl.trans(k1), acc=s, out_dtype=tl.float32)

            s_log2 = tl.where(valid[None, :], s * scale_log2, neg_inf)
            tile_max = tl.max(s_log2, axis=1)
            m_new = tl.maximum(m_r, tile_max)
            has_prev = m_r > neg_inf
            diff_m = tl.where(has_prev, m_r - m_new, neg_inf)
            alpha = tl.where(has_prev, tl.math.exp2(diff_m), 0.0)

            p_f32 = tl.where(valid[None, :], tl.math.exp2(s_log2 - m_new[:, None]), 0.0)
            # Fixed 8x8 reduction tree independent of num_warps.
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


@triton.jit(
    do_not_specialize=[
        "t_q",
        "t_kv",
        "t_win_kv",
        "k_top",
        "num_regions",
        "block_size",
        "max_blocks",
        "win_block_size",
        "win_max_blocks",
        "win_k_slots",
        "win_idx_offset",
        "batch_s_q",
        "batch_s_kv",
        "scale_log2",
    ]
)
def _dsv41_sparse_mqa_triton_virtual_kernel(
    q_ptr,
    kv_ptr,
    attn_sink_ptr,
    topk_ptr,
    doc_k_start_ptr,
    doc_k_len_ptr,
    block_table_ptr,
    seq_lens_ptr,
    req_id_ptr,
    win_kv_ptr,
    win_block_table_ptr,
    win_seq_lens_ptr,
    out_ptr,
    lse_ptr,
    t_q,
    t_kv,
    t_win_kv,
    k_top,
    num_regions,
    block_size,
    max_blocks,
    win_block_size,
    win_max_blocks,
    win_k_slots,
    win_idx_offset,
    batch_s_q,
    batch_s_kv,
    scale_log2,
    stride_q_t,
    stride_q_h,
    stride_q_d,
    stride_kv_t,
    stride_kv_d,
    stride_c_blk,
    stride_c_tok,
    stride_c_d,
    stride_w_blk,
    stride_w_tok,
    stride_w_d,
    stride_tk_t,
    stride_tk_k,
    stride_bt_b,
    stride_bt_k,
    stride_wbt_b,
    stride_wbt_k,
    stride_o_t,
    stride_o_h,
    stride_o_d,
    stride_lse_t,
    stride_lse_h,
    H_Q: tl.constexpr,
    BLOCK_H: tl.constexpr,
    IS_PAGED: tl.constexpr,
    IS_DUAL: tl.constexpr,
    HAS_VARLEN: tl.constexpr,
    PAGED_MODE: tl.constexpr,
    RETURN_LSE: tl.constexpr,
) -> None:
    """Non-SM100 / H>64 Triton CSA2 Sparse MQA forward with exact R=128 & sink fold."""
    t_i64 = tl.program_id(0).to(tl.int64)
    hg = tl.program_id(1).to(tl.int64)
    t_q_i64 = t_q + tl.zeros((), dtype=tl.int64)
    if t_i64 >= t_q_i64:
        return

    t_kv_i64 = t_kv + tl.zeros((), dtype=tl.int64)
    t_win_kv_i64 = t_win_kv + tl.zeros((), dtype=tl.int64)
    k_top_i64 = k_top + tl.zeros((), dtype=tl.int64)
    bs_i64 = block_size + tl.zeros((), dtype=tl.int64)
    max_blocks_i64 = max_blocks + tl.zeros((), dtype=tl.int64)
    max_kv_i64 = max_blocks_i64 * bs_i64
    win_bs_i64 = win_block_size + tl.zeros((), dtype=tl.int64)
    win_max_blocks_i64 = win_max_blocks + tl.zeros((), dtype=tl.int64)
    win_max_kv_i64 = win_max_blocks_i64 * win_bs_i64
    win_k_slots_i64 = win_k_slots + tl.zeros((), dtype=tl.int64)
    win_idx_offset_i64 = win_idx_offset + tl.zeros((), dtype=tl.int64)

    s_q_t = stride_q_t + tl.zeros((), dtype=tl.int64)
    s_q_h = stride_q_h + tl.zeros((), dtype=tl.int64)
    s_q_d = stride_q_d + tl.zeros((), dtype=tl.int64)
    s_kv_t = stride_kv_t + tl.zeros((), dtype=tl.int64)
    s_kv_d = stride_kv_d + tl.zeros((), dtype=tl.int64)
    s_c_blk = stride_c_blk + tl.zeros((), dtype=tl.int64)
    s_c_tok = stride_c_tok + tl.zeros((), dtype=tl.int64)
    s_c_d = stride_c_d + tl.zeros((), dtype=tl.int64)
    s_w_blk = stride_w_blk + tl.zeros((), dtype=tl.int64)
    s_w_tok = stride_w_tok + tl.zeros((), dtype=tl.int64)
    s_w_d = stride_w_d + tl.zeros((), dtype=tl.int64)
    s_tk_t = stride_tk_t + tl.zeros((), dtype=tl.int64)
    s_tk_k = stride_tk_k + tl.zeros((), dtype=tl.int64)
    s_bt_b = stride_bt_b + tl.zeros((), dtype=tl.int64)
    s_bt_k = stride_bt_k + tl.zeros((), dtype=tl.int64)
    s_wbt_b = stride_wbt_b + tl.zeros((), dtype=tl.int64)
    s_wbt_k = stride_wbt_k + tl.zeros((), dtype=tl.int64)
    s_o_t = stride_o_t + tl.zeros((), dtype=tl.int64)
    s_o_h = stride_o_h + tl.zeros((), dtype=tl.int64)
    s_o_d = stride_o_d + tl.zeros((), dtype=tl.int64)
    s_lse_t = stride_lse_t + tl.zeros((), dtype=tl.int64)
    s_lse_h = stride_lse_h + tl.zeros((), dtype=tl.int64)

    h_offs = hg * BLOCK_H + tl.arange(0, BLOCK_H).to(tl.int64)
    h_mask = h_offs < H_Q
    d256 = tl.arange(0, 256).to(tl.int64)

    q_base = q_ptr + t_i64 * s_q_t + h_offs[:, None] * s_q_h
    q0 = tl.load(q_base + d256[None, :] * s_q_d, mask=h_mask[:, None], other=0.0)
    q1 = tl.load(q_base + (256 + d256[None, :]) * s_q_d, mask=h_mask[:, None], other=0.0)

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
        if IS_DUAL:
            safe_req = tl.where(req_valid, req_i64, 0)
            tl.device_assert(safe_req >= 0, "dsv41 sparse mqa win_seq_lens req_id < 0")
            w_slen = tl.load(win_seq_lens_ptr + safe_req, mask=req_valid, other=0).to(tl.int64)
            win_doc_k_len = tl.minimum(tl.maximum(w_slen, 0), win_max_kv_i64)
        else:
            win_doc_k_len = tl.zeros((), dtype=tl.int64)
    else:
        req_i64 = tl.zeros((), dtype=tl.int64)
        req_valid = True
        win_doc_k_len = tl.zeros((), dtype=tl.int64)
        if HAS_VARLEN:
            doc_k_start = tl.load(doc_k_start_ptr + t_i64).to(tl.int64)
            doc_k_len = tl.load(doc_k_len_ptr + t_i64).to(tl.int64)
        else:
            bsq_i64 = batch_s_q + tl.zeros((), dtype=tl.int64)
            bskv_i64 = batch_s_kv + tl.zeros((), dtype=tl.int64)
            if bsq_i64 > 0:
                doc_k_start = (t_i64 // bsq_i64) * bskv_i64
                doc_k_len = bskv_i64
            else:
                doc_k_start = tl.zeros((), dtype=tl.int64)
                doc_k_len = t_kv_i64

    neg_inf = -float("inf")
    tot0 = tl.zeros((BLOCK_H, 256), dtype=tl.float32)
    tot1 = tl.zeros((BLOCK_H, 256), dtype=tl.float32)
    m_tot = tl.full((BLOCK_H,), neg_inf, dtype=tl.float32)
    l_tot = tl.zeros((BLOCK_H,), dtype=tl.float32)

    for r in range(num_regions):
        o0, o1, lse_r = _sparse_mqa_compute_region_triton(
            q0,
            q1,
            kv_ptr,
            topk_ptr,
            block_table_ptr,
            win_kv_ptr,
            win_block_table_ptr,
            t_i64,
            t_kv_i64,
            t_win_kv_i64,
            k_top_i64,
            r,
            doc_k_start,
            doc_k_len,
            win_doc_k_len,
            req_i64,
            req_valid,
            bs_i64,
            max_blocks_i64,
            win_bs_i64,
            win_max_blocks_i64,
            win_k_slots_i64,
            win_idx_offset_i64,
            scale_log2,
            s_kv_t,
            s_kv_d,
            s_c_blk,
            s_c_tok,
            s_c_d,
            s_w_blk,
            s_w_tok,
            s_w_d,
            s_tk_t,
            s_tk_k,
            s_bt_b,
            s_bt_k,
            s_wbt_b,
            s_wbt_k,
            BLOCK_H=BLOCK_H,
            IS_PAGED=IS_PAGED,
            IS_DUAL=IS_DUAL,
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

    # Overflow-safe attn_sink fold (exact 0.0 output & finite base-2 LSE on all -1 rows).
    sink_val = tl.load(attn_sink_ptr + h_offs, mask=h_mask, other=0.0).to(tl.float32)
    sink_log2 = sink_val * 1.4426950408889634
    has_tot = l_tot > 0.0
    m_final = tl.where(has_tot, tl.maximum(m_tot, sink_log2), sink_log2)
    w_o = tl.where(has_tot, tl.math.exp2(m_tot - m_final), 0.0)
    w_s = tl.where(has_tot, tl.math.exp2(sink_log2 - m_final), 1.0)
    denom = tl.where(has_tot, l_tot * w_o + w_s, 1.0)
    scale_o = tl.where(has_tot, w_o * tl.div_rn(1.0, denom), 0.0)

    o_base = out_ptr + t_i64 * s_o_t + h_offs[:, None] * s_o_h
    tl.store(
        o_base + d256[None, :] * s_o_d,
        (tot0 * scale_o[:, None]).to(tl.bfloat16),
        mask=h_mask[:, None],
    )
    tl.store(
        o_base + (256 + d256[None, :]) * s_o_d,
        (tot1 * scale_o[:, None]).to(tl.bfloat16),
        mask=h_mask[:, None],
    )
    if RETURN_LSE:
        lse_log2 = tl.where(has_tot, m_final + tl.math.log2(denom), sink_log2)
        tl.store(lse_ptr + t_i64 * s_lse_t + h_offs * s_lse_h, lse_log2, mask=h_mask)


# ============================================================================
# 4. SM100 CuTe DSL tcgen05 CSA2 Sparse MQA Forward (0-ULP P == D == F & TP1==TP8)
# ============================================================================


if _HAS_SM100_CUTE:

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
        lo = ((Int32(smem_ptr_u32) >> Int32(4)) & Int32(0x3FFF)) | Int32(
            ((lbo_bytes >> 4) & 0x3FFF) << 16
        )
        hi = Int32(((sbo_bytes >> 4) & 0x3FFF) | (1 << 14) | (swizzle_mode << 29))
        return lo, hi

    class _Dsv41SparseMqaMergeSm100:
        """128-bit vectorized Split-KV region + ``attn_sink`` merge (128T/CTA, 0-ULP)."""

        def __init__(self) -> None:
            self.threads_per_cta = 128

        @cute.jit
        def __call__(
            self,
            mPartO: cute.Tensor,     # [num_regions * T_q, H, 512] fp32 contiguous
            mPartLse: cute.Tensor,   # [num_regions, T_q, H] fp32 contiguous
            mAttnSink: cute.Tensor,  # [H] fp32 contiguous
            mOut: cute.Tensor,       # [T_q, H, 512] bf16
            mLse: cute.Tensor,       # [T_q, H] fp32 (base-2)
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
                mAttnSink,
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
            mAttnSink: cute.Tensor,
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
                log2e_f = Float32(_LOG2E)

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
                        o0, o1, o2, o3 = ld_global_v4_f32(po_base + slot64 * nh64 * Int64(2048))
                        if has_any == Int32(0):
                            t0 = o0
                            t1 = o1
                            t2 = o2
                            t3 = o3
                            m_tot = lr
                            l_tot = one_f
                            has_any = Int32(1)
                        else:
                            mn = max_f32(m_tot, lr)
                            wo = ex2_ftz(sub_rn(m_tot, mn))
                            wn = ex2_ftz(sub_rn(lr, mn))
                            t0 = add_rn(mul_rn(t0, wo), mul_rn(o0, wn))
                            t1 = add_rn(mul_rn(t1, wo), mul_rn(o1, wn))
                            t2 = add_rn(mul_rn(t2, wo), mul_rn(o2, wn))
                            t3 = add_rn(mul_rn(t3, wo), mul_rn(o3, wn))
                            l_tot = add_rn(mul_rn(l_tot, wo), wn)
                            m_tot = mn

                sink_val = ld_global_f32(Int64(mAttnSink.iterator.toint()) + h64 * Int64(4))
                sink_log2 = mul_rn(sink_val, log2e_f)
                lv = sink_log2

                if has_any != Int32(0) and l_tot > zero_f:
                    m_final = max_f32(m_tot, sink_log2)
                    w_o = ex2_ftz(sub_rn(m_tot, m_final))
                    w_s = ex2_ftz(sub_rn(sink_log2, m_final))
                    denom = add_rn(mul_rn(l_tot, w_o), w_s)
                    scale_o = mul_rn(w_o, rcp_rn(denom))
                    t0 = mul_rn(t0, scale_o)
                    t1 = mul_rn(t1, scale_o)
                    t2 = mul_rn(t2, scale_o)
                    t3 = mul_rn(t3, scale_o)
                    lv = add_rn(m_final, nv_log2f(denom))
                else:
                    t0 = zero_f
                    t1 = zero_f
                    t2 = zero_f
                    t3 = zero_f
                    lv = sink_log2

                st_global_cs_v2_u32(out_ptr, pack_bf16x2(t0, t1), pack_bf16x2(t2, t3))
                if return_lse != Int32(0) and tidx == Int32(0):
                    lse_addr = (
                        Int64(mLse.iterator.toint())
                        + (tok64 * lse_stride_t + h64 * lse_stride_h) * Int64(4)
                    )
                    st_global_u32(lse_addr, Uint32(bitcast_f32_to_i32(lv)))

    class _Dsv41SparseMqaSm100:
        """5-WG (640T) SM100 tcgen05.mma.ws + 4w TMA gather4 + 2x tS/sP CSA2 Sparse MQA.

        Supports ``kv_mode`` in ``{0: contiguous/batched/varlen, 1: single paged,
        2: dual-pool window+compressed paged}``, ``split_kv`` in ``{False, True}``,
        and ``half_heads`` in ``{False (H<=64), True (H<=32, e.g. TP=8 H=8)}``.
        Every mode executes the exact same floating-point DAG for every head ``h``
        so ``P == D == F``, ``TP=1 == TP=8``, and ``B=1 == B=N`` are bitwise ``0-ULP``.
        """

        def __init__(self, *, kv_mode: int, split_kv: bool, half_heads: bool = False) -> None:
            self.kv_mode = int(kv_mode)  # 0=contig, 1=paged, 2=dual_paged
            self.is_paged = self.kv_mode >= 1
            self.is_dual = self.kv_mode == 2
            self.split_kv = bool(split_kv)
            self.half_heads = bool(half_heads)
            self.dtype = cutlass.BFloat16
            self.acc_dtype = Float32
            self.threads_per_cta = 640
            self.kv_stages = 3
            self.reg_stages = 2
            self.s_stages = 2
            self.p_stages = 2
            self.num_tmem_cols = 512
            # 640T launch pivot = 96 regs/thr; 80+160+160+40+40 = 480 WG-units = 61,440 <= 65,536.
            self.regs_wg0 = 80
            self.regs_wg1 = 160
            self.regs_wg2 = 160
            self.regs_wg3 = 40
            self.regs_wg4 = 40

        @cute.jit
        def __call__(
            self,
            mQ: cute.Tensor,              # [T_q, H, 512] bf16
            mKV2D: cute.Tensor,           # [total_kv_rows, 512] bf16 (or compress KV in dual)
            mWinKV2D: cute.Tensor,        # [total_win_rows, 512] bf16 (dummy when kv_mode != 2)
            mAttnSink: cute.Tensor,       # [H] fp32
            mTopK: cute.Tensor,           # [T_q, K_sel] int32
            mDocKStart: cute.Tensor,      # [T_q] int32
            mDocKLen: cute.Tensor,        # [T_q] int32
            mBlockTable: cute.Tensor,     # [B, max_blocks] int32
            mSeqLens: cute.Tensor,        # [B] int32
            mReqId: cute.Tensor,          # [T_q] int32
            mWinBlockTable: cute.Tensor,  # [B, win_max_blocks] int32
            mWinSeqLens: cute.Tensor,     # [B] int32
            mOut: cute.Tensor,            # [T_q, H, 512] bf16
            mLse: cute.Tensor,            # [T_q, H] fp32 (base-2)
            mPartO: cute.Tensor,          # split_kv: [num_regions*T_q, H, 512] fp32
            mPartLse: cute.Tensor,        # split_kv: [num_regions, T_q, H] fp32
            t_q: Int32,
            t_kv: Int32,
            t_win_kv: Int32,
            num_heads: Int32,
            k_top: Int32,
            num_regions: Int32,
            block_size: Int32,
            block_shift: Int32,
            block_stride_tokens: Int32,
            max_blocks: Int32,
            win_block_size: Int32,
            win_block_shift: Int32,
            win_block_stride_tokens: Int32,
            win_max_blocks: Int32,
            win_k_slots: Int32,
            win_idx_offset: Int32,
            batch_s_q: Int32,
            batch_s_kv: Int32,
            has_varlen: Int32,
            paged_mode: Int32,
            return_lse: Int32,
            scale_log2: Float32,
            q_stride_t: Int64,
            q_stride_h: Int64,
            out_stride_t: Int64,
            out_stride_h: Int64,
            lse_stride_t: Int64,
            lse_stride_h: Int64,
            grid_x: Int32,
            grid_y: Int32,
            stream: Any,
        ) -> None:
            tma_op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
            sw128_atom = tcgen05.make_smem_layout_atom(
                tcgen05.SmemLayoutAtomKind.K_SW128, self.dtype
            )
            tma_kv128, _ = cpasync.make_tiled_tma_atom(
                tma_op,
                mKV2D,
                cute.make_composed_layout(
                    sw128_atom.inner, 0, cute.make_layout((1, 64), stride=(64, 1))
                ),
                (1, 64),
            )
            tma_win128, _ = cpasync.make_tiled_tma_atom(
                tma_op,
                mWinKV2D,
                cute.make_composed_layout(
                    sw128_atom.inner, 0, cute.make_layout((1, 64), stride=(64, 1))
                ),
                (1, 64),
            )
            q_s2t_layout = cute.make_composed_layout(
                sw128_atom.inner, 0, cute.make_layout((128, (64, 4)), stride=(64, (1, 128 * 64)))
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
                sK: cute.struct.Align[cute.struct.MemRange[self.dtype, self.kv_stages * 64 * 512], 1024]
                sP: cute.struct.Align[cute.struct.MemRange[self.dtype, self.p_stages * 64 * 64], 1024]
                sS_exch: cute.struct.Align[
                    cute.struct.MemRange[Float32, (2 if self.half_heads else 4) * 32 * 32], 1024
                ]
                mb_q_s2t_done: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 1], 8]
                mb_rm_full: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, self.reg_stages], 8]
                mb_rm_empty: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, self.reg_stages], 8]
                mb_kv_lo_full: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, self.kv_stages], 8]
                mb_kv_lo_empty: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, self.kv_stages], 8]
                mb_kv_hi_full: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, self.kv_stages], 8]
                mb_kv_hi_empty: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, self.kv_stages], 8]
                mb_s_full: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, self.s_stages], 8]
                mb_s_empty: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, self.s_stages], 8]
                mb_p_full: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, self.p_stages], 8]
                mb_p_empty: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, self.p_stages], 8]
                mb_alpha_full: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 1], 8]
                mb_alpha_empty: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 1], 8]
                mb_o_pv_lo_full: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 1], 8]
                mb_o_pv_hi_full: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 1], 8]
                mb_o_lo_ready: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 1], 8]
                mb_o_hi_ready: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 1], 8]
                mb_lse_full: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 1], 8]
                mb_lse_empty: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 1], 8]
                sRegNAct: cute.struct.Align[cute.struct.MemRange[Int32, self.reg_stages], 4]
                sRegSubs: cute.struct.Align[cute.struct.MemRange[Int16, self.reg_stages * 2], 4]
                sRegVLo: cute.struct.Align[cute.struct.MemRange[Uint32, self.reg_stages * 2], 4]
                sRegVHi: cute.struct.Align[cute.struct.MemRange[Uint32, self.reg_stages * 2], 4]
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
                tma_win128,
                q_s2t_layout,
                mQ,
                mKV2D,
                mWinKV2D,
                mAttnSink,
                mTopK,
                mDocKStart,
                mDocKLen,
                mBlockTable,
                mSeqLens,
                mReqId,
                mWinBlockTable,
                mWinSeqLens,
                mOut,
                mLse,
                mPartO,
                mPartLse,
                t_q,
                t_kv,
                t_win_kv,
                num_heads,
                k_top,
                num_regions,
                block_size,
                block_shift,
                block_stride_tokens,
                max_blocks,
                win_block_size,
                win_block_shift,
                win_block_stride_tokens,
                win_max_blocks,
                win_k_slots,
                win_idx_offset,
                batch_s_q,
                batch_s_kv,
                has_varlen,
                paged_mode,
                return_lse,
                scale_log2,
                q_stride_t,
                q_stride_h,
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
            t_win_kv: Int32,
            doc_k_start: Int32,
            doc_k_len: Int32,
            win_doc_k_len: Int32,
            req_id: Int32,
            block_size: Int32,
            block_shift: Int32,
            block_stride_tokens: Int32,
            max_blocks: Int32,
            win_block_size: Int32,
            win_block_shift: Int32,
            win_block_stride_tokens: Int32,
            win_max_blocks: Int32,
            win_k_slots: Int32,
            win_idx_offset: Int32,
            mTopK: cute.Tensor,
            mBlockTable: cute.Tensor,
            mWinBlockTable: cute.Tensor,
        ) -> Int32:
            kv_row = Int32(-1)
            if slot < k_top:
                raw = mTopK[tok64, Int64(slot)]
                if const_expr(self.is_dual):
                    if req_id >= Int32(0):
                        if slot < win_k_slots:
                            if raw >= Int32(0) and raw < win_doc_k_len:
                                lb = Int32(0)
                                off = Int32(0)
                                if win_block_shift >= Int32(0):
                                    lb = raw >> win_block_shift
                                    off = raw & (win_block_size - Int32(1))
                                else:
                                    lb = raw // win_block_size
                                    off = raw - lb * win_block_size
                                if lb < win_max_blocks:
                                    pb = mWinBlockTable[Int64(req_id), Int64(lb)]
                                    if pb >= Int32(0):
                                        cand = pb * win_block_stride_tokens + off
                                        if cand >= Int32(0) and cand < t_win_kv:
                                            kv_row = cand
                        else:
                            adj = raw - win_idx_offset
                            if adj >= Int32(0) and adj < doc_k_len:
                                lb = Int32(0)
                                off = Int32(0)
                                if block_shift >= Int32(0):
                                    lb = adj >> block_shift
                                    off = adj & (block_size - Int32(1))
                                else:
                                    lb = adj // block_size
                                    off = adj - lb * block_size
                                if lb < max_blocks:
                                    pb = mBlockTable[Int64(req_id), Int64(lb)]
                                    if pb >= Int32(0):
                                        cand = pb * block_stride_tokens + off
                                        if cand >= Int32(0) and cand < t_kv:
                                            kv_row = cand
                elif const_expr(self.is_paged):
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
            sK_u32: Uint32,
            idesc_qk: Int32,
            mb_kv_lo_full: Any,
            mb_kv_hi_full: Any,
            kv_st: Int32,
            kv_ph: Int32,
        ) -> None:
            stage_b = Uint32(kv_st * Int32(65536))
            cute.arch.mbarrier_wait(mb_kv_lo_full + kv_st, kv_ph)
            with cute.arch.elect_one():
                for c in cutlass.range_constexpr(2):
                    for kb in cutlass.range_constexpr(4):
                        b_lo, b_hi = _make_smem_desc_lo_hi(
                            sK_u32 + stage_b + Uint32(c * 16384 + kb * 32), 16, 1024, 2
                        )
                        acc_f = Int32(0) if const_expr(c == 0 and kb == 0) else Int32(1)
                        tcgen05_mma_ws_ts(
                            tS_addr,
                            tQ_addr + Int32((c * 4 + kb) * 8),
                            b_lo,
                            b_hi,
                            idesc_qk,
                            acc_f,
                        )

            cute.arch.mbarrier_wait(mb_kv_hi_full + kv_st, kv_ph)
            with cute.arch.elect_one():
                for c in cutlass.range_constexpr(2, 4):
                    for kb in cutlass.range_constexpr(4):
                        b_lo, b_hi = _make_smem_desc_lo_hi(
                            sK_u32 + stage_b + Uint32(c * 16384 + kb * 32), 16, 1024, 2
                        )
                        tcgen05_mma_ws_ts(
                            tS_addr,
                            tQ_addr + Int32((c * 4 + kb) * 8),
                            b_lo,
                            b_hi,
                            idesc_qk,
                            Int32(1),
                        )

        @cute.jit
        def _issue_pv_ws(
            self,
            tO_lo_addr: Int32,
            tO_hi_addr: Int32,
            sP_u32: Uint32,
            sK_u32: Uint32,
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
            p_st = p_seq & Int32(1)
            p_ph = (p_seq >> Int32(1)) & Int32(1)
            cute.arch.mbarrier_wait(mb_p_full + p_st, p_ph)
            sP_stage_u32 = sP_u32 + Uint32(p_st * Int32(8192))
            pv_stage_b = Uint32(pv_st * Int32(65536))
            if o_ready_seq > Int32(0):
                cute.arch.mbarrier_wait(mb_o_lo_ready, (o_ready_seq - Int32(1)) & Int32(1))
            with cute.arch.elect_one():
                for kb in cutlass.range_constexpr(4):
                    a_lo, a_hi = _make_smem_desc_lo_hi(sP_stage_u32 + Uint32(kb * 32), 16, 1024, 2)
                    b0_lo, b0_hi = _make_smem_desc_lo_hi(
                        sK_u32 + pv_stage_b + Uint32(kb * 2048), 8192, 1024, 2
                    )
                    acc_f = (
                        Int32(0) if (is_first != Int32(0) and const_expr(kb == 0)) else Int32(1)
                    )
                    tcgen05_mma_ws_ss(tO_lo_addr, a_lo, a_hi, b0_lo, b0_hi, idesc_pv, acc_f)
                tcgen05.commit(mb_kv_lo_empty + pv_st)
                tcgen05.commit(mb_o_pv_lo_full)

            if o_ready_seq > Int32(0):
                cute.arch.mbarrier_wait(mb_o_hi_ready, (o_ready_seq - Int32(1)) & Int32(1))
            with cute.arch.elect_one():
                for kb in cutlass.range_constexpr(4):
                    a_lo, a_hi = _make_smem_desc_lo_hi(sP_stage_u32 + Uint32(kb * 32), 16, 1024, 2)
                    b1_lo, b1_hi = _make_smem_desc_lo_hi(
                        sK_u32 + pv_stage_b + Uint32(32768 + kb * 2048), 8192, 1024, 2
                    )
                    acc_f = (
                        Int32(0) if (is_first != Int32(0) and const_expr(kb == 0)) else Int32(1)
                    )
                    tcgen05_mma_ws_ss(tO_hi_addr, a_lo, a_hi, b1_lo, b1_hi, idesc_pv, acc_f)
                tcgen05.commit(mb_kv_hi_empty + pv_st)
                tcgen05.commit(mb_p_empty + p_st)
                tcgen05.commit(mb_o_pv_hi_full)

        @cute.jit
        def _run_correction_wg(
            self,
            tmem: Any,
            mma_o8: Any,
            mAttnSink: cute.Tensor,
            mOut: cute.Tensor,
            mLse: cute.Tensor,
            mPartO: cute.Tensor,
            mPartLse: cute.Tensor,
            sK_u32: Uint32,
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
            tmem_o_off = 128 if const_expr(is_hi_d) else 0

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
            d_base = (Int32(256) if const_expr(is_hi_d) else Int32(0)) + d_sub * Int32(128)
            tok64 = Int64(tok)

            neg_inf = Float32(-float("inf"))
            zero_f = Float32(0.0)
            one_f = Float32(1.0)
            log2e_f = Float32(_LOG2E)

            if const_expr(not self.split_kv):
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
                                tOc = cute.make_tensor(
                                    tmem_base + tmem_o_off + c * 8, tO8_fake.layout
                                )[((None, None), 0, 0)]
                                cute.copy(tiled_ld, thr_ld.partition_S(tOc), rO)
                                cute.arch.fence_view_async_tmem_load()
                                for j in cutlass.range_constexpr(8):
                                    rO[j] = mul_rn(rO[j], a_val)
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

                    if const_expr(self.split_kv):
                        h_valid = h < num_heads
                        slot64 = Int64(r) * Int64(t_q) + tok64
                        po_ptr = (
                            Int64(mPartO.iterator.toint())
                            + slot64 * Int64(num_heads) * Int64(2048)
                            + (Int64(h) * Int64(512) + Int64(d_base)) * Int64(4)
                        )
                        for c in cutlass.range_constexpr(16):
                            tOc = cute.make_tensor(
                                tmem_base + tmem_o_off + c * 8, tO8_fake.layout
                            )[((None, None), 0, 0)]
                            cute.copy(tiled_ld, thr_ld.partition_S(tOc), rO)
                            cute.arch.fence_view_async_tmem_load()
                            if h_valid:
                                for v in cutlass.range_constexpr(2):
                                    st_global_cs_v4_f32(
                                        po_ptr + Int64((c * 8 + v * 4) * 4),
                                        mul_rn(rO[v * 4 + 0], inv_l),
                                        mul_rn(rO[v * 4 + 1], inv_l),
                                        mul_rn(rO[v * 4 + 2], inv_l),
                                        mul_rn(rO[v * 4 + 3], inv_l),
                                    )
                        if const_expr(not is_hi_d):
                            if d_sub == Int32(0) and h_valid:
                                pl_addr = (
                                    Int64(mPartLse.iterator.toint())
                                    + (slot64 * Int64(num_heads) + Int64(h)) * Int64(4)
                                )
                                st_global_u32(pl_addr, Uint32(bitcast_f32_to_i32(lr)))
                        cute.arch.mbarrier_arrive(mb_o_ready)
                    else:
                        if has_any_reg == Int32(0):
                            m_tot = lr
                            l_tot = one_f if lr > neg_inf else zero_f
                            for c in cutlass.range_constexpr(16):
                                tOc = cute.make_tensor(
                                    tmem_base + tmem_o_off + c * 8, tO8_fake.layout
                                )[((None, None), 0, 0)]
                                cute.copy(tiled_ld, thr_ld.partition_S(tOc), rO)
                                cute.arch.fence_view_async_tmem_load()
                                for j in cutlass.range_constexpr(8):
                                    rTot[c * 8 + j] = mul_rn(rO[j], inv_l)
                            cute.arch.mbarrier_arrive(mb_o_ready)
                            has_any_reg = Int32(1)
                        else:
                            mn = max_f32(m_tot, lr)
                            wo = ex2_ftz(sub_rn(m_tot, mn)) if m_tot > neg_inf else zero_f
                            wn = ex2_ftz(sub_rn(lr, mn)) if lr > neg_inf else zero_f
                            l_tot = add_rn(mul_rn(l_tot, wo), wn)
                            m_tot = mn
                            for c in cutlass.range_constexpr(16):
                                tOc = cute.make_tensor(
                                    tmem_base + tmem_o_off + c * 8, tO8_fake.layout
                                )[((None, None), 0, 0)]
                                cute.copy(tiled_ld, thr_ld.partition_S(tOc), rO)
                                cute.arch.fence_view_async_tmem_load()
                                for j in cutlass.range_constexpr(8):
                                    ov = mul_rn(rO[j], inv_l)
                                    rTot[c * 8 + j] = add_rn(
                                        mul_rn(rTot[c * 8 + j], wo), mul_rn(ov, wn)
                                    )
                            cute.arch.mbarrier_arrive(mb_o_ready)
                    o_pv_seq = o_pv_seq + Int32(1)
                else:
                    if const_expr(self.split_kv and not is_hi_d):
                        if d_sub == Int32(0) and h < num_heads:
                            slot64 = Int64(r) * Int64(t_q) + tok64
                            pl_addr = (
                                Int64(mPartLse.iterator.toint())
                                + (slot64 * Int64(num_heads) + Int64(h)) * Int64(4)
                            )
                            st_global_u32(pl_addr, Uint32(bitcast_f32_to_i32(neg_inf)))

                cute.arch.mbarrier_arrive(mb_rm_empty + rm_st)
                rm_seq = rm_seq + Int32(1)

            if const_expr(not self.split_kv):
                out_tok_d_ptr = (
                    Int64(mOut.iterator.toint()) + (tok64 * out_stride_t + Int64(d_base)) * Int64(2)
                )
                out_st_h_b = out_stride_h * Int64(2)
                lse_ptr = (
                    Int64(mLse.iterator.toint())
                    + (tok64 * lse_stride_t + Int64(h) * lse_stride_h) * Int64(4)
                )
                # Coalesced 256B/head epilogue staged via disjoint 8 KiB/warp slabs of sK[0]
                # (all PV/TMA work has completed prior to this point).
                s_epil_warp = sK_u32 + Uint32(
                    ((Int32(4) if const_expr(is_hi_d) else Int32(0)) + local_warp) * Int32(8192)
                )
                r_pair = lane_idx >> Int32(4)
                v_col = lane_idx & Int32(15)
                h_valid = h < num_heads
                sink_val = (
                    ld_global_f32(Int64(mAttnSink.iterator.toint()) + Int64(h) * Int64(4))
                    if h_valid
                    else zero_f
                )
                sink_log2 = mul_rn(sink_val, log2e_f)

                if has_any_reg != Int32(0) and l_tot > zero_f:
                    m_final = max_f32(m_tot, sink_log2)
                    w_o = ex2_ftz(sub_rn(m_tot, m_final))
                    w_s = ex2_ftz(sub_rn(sink_log2, m_final))
                    denom = add_rn(mul_rn(l_tot, w_o), w_s)
                    scale_o = mul_rn(w_o, rcp_rn(denom))
                    s_row_base = s_epil_warp + Uint32(lane_idx * Int32(256))
                    sw_lane = lane_idx & Int32(7)
                    for v in cutlass.range_constexpr(16):
                        b = v * 8
                        p0 = pack_bf16x2(mul_rn(rTot[b + 0], scale_o), mul_rn(rTot[b + 1], scale_o))
                        p1 = pack_bf16x2(mul_rn(rTot[b + 2], scale_o), mul_rn(rTot[b + 3], scale_o))
                        p2 = pack_bf16x2(mul_rn(rTot[b + 4], scale_o), mul_rn(rTot[b + 5], scale_o))
                        p3 = pack_bf16x2(mul_rn(rTot[b + 6], scale_o), mul_rn(rTot[b + 7], scale_o))
                        sw_b = Uint32((Int32(v) ^ sw_lane) * Int32(16))
                        st_shared_v4_u32(s_row_base + sw_b, p0, p1, p2, p3)
                    cute.arch.sync_warp()
                    for it in cutlass.range_constexpr(16):
                        lh = Int32(it * 2) + r_pair
                        gh = head_half * Int32(32) + lh
                        if gh < num_heads:
                            sw_v = (v_col ^ (lh & Int32(7))) * Int32(16)
                            f0, f1, f2, f3 = ld_shared_v4_f32(
                                s_epil_warp + Uint32(lh * Int32(256) + sw_v)
                            )
                            st_global_cs_v4_f32(
                                out_tok_d_ptr + Int64(gh) * out_st_h_b + Int64(v_col * Int32(16)),
                                f0,
                                f1,
                                f2,
                                f3,
                            )
                    if const_expr(not is_hi_d):
                        if d_sub == Int32(0) and return_lse != Int32(0) and h_valid:
                            lv = add_rn(m_final, nv_log2f(denom))
                            st_global_u32(lse_ptr, Uint32(bitcast_f32_to_i32(lv)))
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
                    if const_expr(not is_hi_d):
                        if d_sub == Int32(0) and return_lse != Int32(0) and h_valid:
                            st_global_u32(lse_ptr, Uint32(bitcast_f32_to_i32(sink_log2)))

        @cute.kernel
        def kernel(
            self,
            mma_o32: Any,
            mma_o8: Any,
            tma_kv128: Any,
            tma_win128: Any,
            q_s2t_layout: Any,
            mQ: cute.Tensor,
            mKV2D: cute.Tensor,
            mWinKV2D: cute.Tensor,
            mAttnSink: cute.Tensor,
            mTopK: cute.Tensor,
            mDocKStart: cute.Tensor,
            mDocKLen: cute.Tensor,
            mBlockTable: cute.Tensor,
            mSeqLens: cute.Tensor,
            mReqId: cute.Tensor,
            mWinBlockTable: cute.Tensor,
            mWinSeqLens: cute.Tensor,
            mOut: cute.Tensor,
            mLse: cute.Tensor,
            mPartO: cute.Tensor,
            mPartLse: cute.Tensor,
            t_q: Int32,
            t_kv: Int32,
            t_win_kv: Int32,
            num_heads: Int32,
            k_top: Int32,
            num_regions: Int32,
            block_size: Int32,
            block_shift: Int32,
            block_stride_tokens: Int32,
            max_blocks: Int32,
            win_block_size: Int32,
            win_block_shift: Int32,
            win_block_stride_tokens: Int32,
            win_max_blocks: Int32,
            win_k_slots: Int32,
            win_idx_offset: Int32,
            batch_s_q: Int32,
            batch_s_kv: Int32,
            has_varlen: Int32,
            paged_mode: Int32,
            return_lse: Int32,
            scale_log2: Float32,
            q_stride_t: Int64,
            q_stride_h: Int64,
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
                if const_expr(self.is_dual):
                    cpasync.prefetch_descriptor(tma_win128)

            smem = cutlass.utils.SmemAllocator()
            st = smem.allocate(self.ss)

            sK_flat = st.sK.get_tensor(
                cute.make_layout((16, 8, 256, self.kv_stages), stride=(256, 4096, 1, 64 * 512))
            )
            sK_u32 = Uint32(st.sK.data_ptr().toint())
            sP_u32 = Uint32(st.sP.data_ptr().toint())
            sS_exch_u32 = Uint32(st.sS_exch.data_ptr().toint())

            sRegNAct = st.sRegNAct.get_tensor(cute.make_layout((self.reg_stages,)))
            sRegSubs = st.sRegSubs.get_tensor(cute.make_layout((self.reg_stages, 2), stride=(2, 1)))
            sRegVLo = st.sRegVLo.get_tensor(cute.make_layout((self.reg_stages, 2), stride=(2, 1)))
            sRegVHi = st.sRegVHi.get_tensor(cute.make_layout((self.reg_stages, 2), stride=(2, 1)))
            sMaxExch = st.sMaxExch.get_tensor(cute.make_layout((2, 64), stride=(64, 1)))
            sSumExch = st.sSumExch.get_tensor(cute.make_layout((64,)))
            sAlpha = st.sAlpha.get_tensor(cute.make_layout((64,)))
            sNeedRescale = st.sNeedRescale.get_tensor(cute.make_layout((2,)))
            sInvL = st.sInvL.get_tensor(cute.make_layout((64,)))
            sLseR = st.sLseR.get_tensor(cute.make_layout((64,)))

            mb_q_s2t_done = st.mb_q_s2t_done.data_ptr()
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

            tok = bidx if const_expr(self.split_kv) else (t_q - Int32(1) - bidx)
            r_start = bidy if const_expr(self.split_kv) else Int32(0)
            r_end = (bidy + Int32(1)) if const_expr(self.split_kv) else num_regions
            tok64 = Int64(tok)

            active_wg_thr = 64 if const_expr(self.half_heads) else 128
            # Consumers of mb_rm_empty: WG0 + WG1 + WG2 active threads + 4 TMA warps + 1 MMA warp.
            rm_empty_cnt = 3 * active_wg_thr + 5
            if tidx == Int32(0):
                cute.arch.mbarrier_init(mb_q_s2t_done, 1)
                for s in cutlass.range_constexpr(self.reg_stages):
                    cute.arch.mbarrier_init(mb_rm_full + s, 1)
                    cute.arch.mbarrier_init(mb_rm_empty + s, rm_empty_cnt)
                for s in cutlass.range_constexpr(self.kv_stages):
                    cute.arch.mbarrier_init(mb_kv_lo_full + s, 4)
                    cute.arch.mbarrier_init(mb_kv_lo_empty + s, 1)
                    cute.arch.mbarrier_init(mb_kv_hi_full + s, 4)
                    cute.arch.mbarrier_init(mb_kv_hi_empty + s, 1)
                for s in cutlass.range_constexpr(self.s_stages):
                    cute.arch.mbarrier_init(mb_s_full + s, 1)
                    cute.arch.mbarrier_init(mb_s_empty + s, active_wg_thr)
                for s in cutlass.range_constexpr(self.p_stages):
                    cute.arch.mbarrier_init(mb_p_full + s, active_wg_thr)
                    cute.arch.mbarrier_init(mb_p_empty + s, 1)
                cute.arch.mbarrier_init(mb_alpha_full, active_wg_thr)
                cute.arch.mbarrier_init(mb_alpha_empty, active_wg_thr * 2)
                cute.arch.mbarrier_init(mb_o_pv_lo_full, 1)
                cute.arch.mbarrier_init(mb_o_pv_hi_full, 1)
                cute.arch.mbarrier_init(mb_o_lo_ready, active_wg_thr)
                cute.arch.mbarrier_init(mb_o_hi_ready, active_wg_thr)
                cute.arch.mbarrier_init(mb_lse_full, active_wg_thr)
                cute.arch.mbarrier_init(mb_lse_empty, active_wg_thr * 2)

            tmem_alloc_bar = pipeline.NamedBarrier(
                barrier_id=1, num_threads=224 if const_expr(self.half_heads) else 416
            )
            wg0_bar = pipeline.NamedBarrier(barrier_id=2, num_threads=active_wg_thr)
            tmem_free_bar = pipeline.NamedBarrier(barrier_id=4, num_threads=self.threads_per_cta)

            tmem = cutlass.utils.TmemAllocator(
                st.tmem_holding_buf.data_ptr(),
                barrier_for_retrieve=tmem_alloc_bar,
                allocator_warp_id=0,
                is_two_cta=False,
            )

            doc_k_start = Int32(0)
            doc_k_len = t_kv
            win_doc_k_len = t_win_kv
            req_id = Int32(0)
            if warp_idx >= Int32(12):
                if const_expr(self.is_paged):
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
                    if const_expr(self.is_dual):
                        max_wkv = win_max_blocks * win_block_size
                        if req_id >= Int32(0):
                            wsl = mWinSeqLens[Int64(req_id)]
                            win_doc_k_len = wsl if wsl < max_wkv else max_wkv
                            if win_doc_k_len < Int32(0):
                                win_doc_k_len = Int32(0)
                        else:
                            win_doc_k_len = Int32(0)
                else:
                    if has_varlen != Int32(0):
                        doc_k_start = mDocKStart[tok64]
                        doc_k_len = mDocKLen[tok64]
                    elif batch_s_q > Int32(0):
                        b_id = tok // batch_s_q
                        doc_k_start = b_id * batch_s_kv
                        doc_k_len = batch_s_kv

            # 512 threads load Q into sK[0] while W17 concurrently scans region r_start.
            if tidx < Int32(512):
                qh = tidx >> Int32(3)
                qv8 = tidx & Int32(7)
                qsw128_b = (qv8 ^ (qh & Int32(7))) * Int32(16)
                qs_row_off = Uint32(qh * Int32(128) + qsw128_b)
                z0 = Float32(0.0)
                if qh < num_heads:
                    g_q = (
                        Int64(mQ.iterator.toint())
                        + (tok64 * q_stride_t + Int64(qh) * q_stride_h) * Int64(2)
                        + Int64(qv8 * Int32(16))
                    )
                    for blk in cutlass.range_constexpr(8):
                        v0, v1, v2, v3 = ld_global_v4_f32(g_q + Int64(blk * 128))
                        st_shared_v4_f32(sK_u32 + qs_row_off + Uint32(blk * 8192), v0, v1, v2, v3)
                else:
                    for blk in cutlass.range_constexpr(8):
                        st_shared_v4_f32(sK_u32 + qs_row_off + Uint32(blk * 8192), z0, z0, z0, z0)
            elif warp_idx == Int32(17):
                if r_start < r_end:
                    r0_base = r_start * Int32(128)
                    n_act0 = Int32(0)
                    for sub in cutlass.range_constexpr(2):
                        s_b = r0_base + Int32(sub * 64)
                        klo = self._resolve_slot_kv_row(
                            tok64,
                            s_b + lane_idx,
                            k_top,
                            t_kv,
                            t_win_kv,
                            doc_k_start,
                            doc_k_len,
                            win_doc_k_len,
                            req_id,
                            block_size,
                            block_shift,
                            block_stride_tokens,
                            max_blocks,
                            win_block_size,
                            win_block_shift,
                            win_block_stride_tokens,
                            win_max_blocks,
                            win_k_slots,
                            win_idx_offset,
                            mTopK,
                            mBlockTable,
                            mWinBlockTable,
                        )
                        khi = self._resolve_slot_kv_row(
                            tok64,
                            s_b + Int32(32) + lane_idx,
                            k_top,
                            t_kv,
                            t_win_kv,
                            doc_k_start,
                            doc_k_len,
                            win_doc_k_len,
                            req_id,
                            block_size,
                            block_shift,
                            block_stride_tokens,
                            max_blocks,
                            win_block_size,
                            win_block_shift,
                            win_block_stride_tokens,
                            win_max_blocks,
                            win_k_slots,
                            win_idx_offset,
                            mTopK,
                            mBlockTable,
                            mWinBlockTable,
                        )
                        vl = Uint32(cute.arch.vote_ballot_sync(klo >= Int32(0)))
                        vh = Uint32(cute.arch.vote_ballot_sync(khi >= Int32(0)))
                        if (vl | vh) != Uint32(0):
                            if lane_idx == Int32(0):
                                sRegSubs[0, n_act0] = Int16(sub)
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
            # WG0 (warps 0..3): Packed FADD2/FFMA2 Exact Online Softmax
            # ================================================================
            if warp_idx < Int32(4):
                if const_expr(not self.split_kv):
                    cute.arch.setmaxregister_decrease(self.regs_wg0)
                head_half = warp_idx & Int32(1)
                if (not const_expr(self.half_heads)) or head_half == Int32(0):
                    tmem.wait_for_alloc()
                    tmem_base = tmem.retrieve_ptr(self.acc_dtype)
                    tS32_fake = mma_o32.make_fragment_C(mma_o32.partition_shape_C((128, 32)))
                    tS8_fake = mma_o8.make_fragment_C(mma_o8.partition_shape_C((128, 8)))
                    tS0_lo32 = cute.make_tensor(tmem_base + 384, tS32_fake.layout)[((None, None), 0, 0)]
                    tS0_hi32 = cute.make_tensor(tmem_base + 416, tS32_fake.layout)[((None, None), 0, 0)]
                    tS1_lo32 = cute.make_tensor(tmem_base + 448, tS32_fake.layout)[((None, None), 0, 0)]
                    tS1_hi32 = cute.make_tensor(tmem_base + 480, tS32_fake.layout)[((None, None), 0, 0)]
                    tS0_lo8_ref = cute.make_tensor(tmem_base + 384, tS8_fake.layout)[((None, None), 0, 0)]

                    copy_s32 = cute.make_copy_atom(
                        tcgen05.Ld32x32bOp(tcgen05.Repetition.x32), Float32
                    )
                    copy_s8 = cute.make_copy_atom(
                        tcgen05.Ld32x32bOp(tcgen05.Repetition.x8), Float32
                    )
                    tiled_s32 = tcgen05.make_tmem_copy(copy_s32, tS0_lo32)
                    tiled_s8 = tcgen05.make_tmem_copy(copy_s8, tS0_lo8_ref)
                    thr_s32 = tiled_s32.get_slice(tidx)
                    thr_s8 = tiled_s8.get_slice(tidx)

                    rS = cute.make_rmem_tensor(
                        thr_s32.partition_D(cute.make_identity_tensor((128, 32))).shape, Float32
                    )
                    rTmp = cute.make_rmem_tensor(
                        thr_s8.partition_D(cute.make_identity_tensor((128, 8))).shape, Float32
                    )
                    pk = cute.make_rmem_tensor((16,), Uint32)

                    is_hi_half = (warp_idx >> Int32(1)) & Int32(1)
                    h = head_half * Int32(32) + lane_idx
                    wr_slot_off = Uint32(
                        (head_half * Int32(2) + is_hi_half) * Int32(4096) + lane_idx * Int32(128)
                    )
                    rd_slot_off = Uint32(
                        (head_half * Int32(2) + (Int32(1) - is_hi_half)) * Int32(4096)
                        + lane_idx * Int32(128)
                    )
                    sw_xor = lane_idx & Int32(7)
                    h_row_b = h * Int32(128)
                    h_sw = h & Int32(7)

                    neg_inf = Float32(-float("inf"))
                    zero_f = Float32(0.0)
                    one_f = Float32(1.0)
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
                                v_mask = (
                                    sRegVLo[rm_st, step]
                                    if is_hi_half == Int32(0)
                                    else sRegVHi[rm_st, step]
                                )
                                s_st = s_seq & Int32(1)
                                s_ph = (s_seq >> Int32(1)) & Int32(1)
                                cute.arch.mbarrier_wait(mb_s_full + s_st, s_ph)
                                if s_st == Int32(0):
                                    if is_hi_half == Int32(0):
                                        cute.copy(tiled_s32, thr_s32.partition_S(tS0_lo32), rS)
                                        for c8 in cutlass.range_constexpr(4):
                                            tSh = cute.make_tensor(
                                                tmem_base + 416 + c8 * 8, tS8_fake.layout
                                            )[((None, None), 0, 0)]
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
                                            tSl = cute.make_tensor(
                                                tmem_base + 384 + c8 * 8, tS8_fake.layout
                                            )[((None, None), 0, 0)]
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
                                        cute.copy(tiled_s32, thr_s32.partition_S(tS0_hi32), rS)
                                else:
                                    if is_hi_half == Int32(0):
                                        cute.copy(tiled_s32, thr_s32.partition_S(tS1_lo32), rS)
                                        for c8 in cutlass.range_constexpr(4):
                                            tSh = cute.make_tensor(
                                                tmem_base + 480 + c8 * 8, tS8_fake.layout
                                            )[((None, None), 0, 0)]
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
                                            tSl = cute.make_tensor(
                                                tmem_base + 448 + c8 * 8, tS8_fake.layout
                                            )[((None, None), 0, 0)]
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
                                        cute.copy(tiled_s32, thr_s32.partition_S(tS1_hi32), rS)
                                cute.arch.fence_view_async_tmem_load()
                                cute.arch.mbarrier_arrive(mb_s_empty + s_st)
                                s_seq = s_seq + Int32(1)
                                wg0_bar.arrive_and_wait()

                                lmax_unscaled = neg_inf
                                if v_mask == Uint32(0xFFFFFFFF):
                                    for v in cutlass.range_constexpr(8):
                                        sw_b = Uint32((Int32(v) ^ sw_xor) * Int32(16))
                                        p0, p1, p2, p3 = ld_shared_v4_f32(
                                            sS_exch_u32 + rd_slot_off + sw_b
                                        )
                                        b = v * 4
                                        s0, s1 = cute.arch.add_packed_f32x2(
                                            (rS[b + 0], rS[b + 1]), (p0, p1)
                                        )
                                        s2, s3 = cute.arch.add_packed_f32x2(
                                            (rS[b + 2], rS[b + 3]), (p2, p3)
                                        )
                                        rS[b + 0] = s0
                                        rS[b + 1] = s1
                                        rS[b + 2] = s2
                                        rS[b + 3] = s3
                                        lmax_unscaled = max_f32(
                                            lmax_unscaled, max_f32(max_f32(s0, s1), max_f32(s2, s3))
                                        )
                                else:
                                    for v in cutlass.range_constexpr(8):
                                        sw_b = Uint32((Int32(v) ^ sw_xor) * Int32(16))
                                        p0, p1, p2, p3 = ld_shared_v4_f32(
                                            sS_exch_u32 + rd_slot_off + sw_b
                                        )
                                        b = v * 4
                                        s0, s1 = cute.arch.add_packed_f32x2(
                                            (rS[b + 0], rS[b + 1]), (p0, p1)
                                        )
                                        s2, s3 = cute.arch.add_packed_f32x2(
                                            (rS[b + 2], rS[b + 3]), (p2, p3)
                                        )
                                        s0 = (
                                            s0
                                            if ((v_mask >> Uint32(b + 0)) & Uint32(1)) != Uint32(0)
                                            else neg_inf
                                        )
                                        s1 = (
                                            s1
                                            if ((v_mask >> Uint32(b + 1)) & Uint32(1)) != Uint32(0)
                                            else neg_inf
                                        )
                                        s2 = (
                                            s2
                                            if ((v_mask >> Uint32(b + 2)) & Uint32(1)) != Uint32(0)
                                            else neg_inf
                                        )
                                        s3 = (
                                            s3
                                            if ((v_mask >> Uint32(b + 3)) & Uint32(1)) != Uint32(0)
                                            else neg_inf
                                        )
                                        rS[b + 0] = s0
                                        rS[b + 1] = s1
                                        rS[b + 2] = s2
                                        rS[b + 3] = s3
                                        lmax_unscaled = max_f32(
                                            lmax_unscaled, max_f32(max_f32(s0, s1), max_f32(s2, s3))
                                        )

                                lmax = (
                                    mul_rn(lmax_unscaled, scale_log2)
                                    if lmax_unscaled > neg_inf
                                    else neg_inf
                                )
                                sMaxExch[is_hi_half, h] = lmax
                                wg0_bar.arrive_and_wait()
                                tmax = max_f32(sMaxExch[0, h], sMaxExch[1, h])

                                m_new = m_cur
                                a_val = one_f
                                if step == Int32(0):
                                    m_new = tmax
                                    a_val = zero_f
                                else:
                                    if tmax > m_cur:
                                        m_new = tmax
                                        a_val = ex2_ftz(sub_rn(m_cur, m_new))

                                if step > Int32(0):
                                    if alpha_seq > Int32(0):
                                        cute.arch.mbarrier_wait(
                                            mb_alpha_empty, (alpha_seq - Int32(1)) & Int32(1)
                                        )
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
                                        p0 = ex2_ftz(e0)
                                        p1 = ex2_ftz(e1)
                                        pk[i] = pack_bf16x2(p0, p1)
                                        sum_pair = cute.arch.add_packed_f32x2(sum_pair, (p0, p1))
                                else:
                                    for i in cutlass.range_constexpr(16):
                                        e0, e1 = cute.arch.fma_packed_f32x2(
                                            (rS[i * 2 + 0], rS[i * 2 + 1]),
                                            (scale_log2, scale_log2),
                                            (neg_m, neg_m),
                                        )
                                        p0 = (
                                            ex2_ftz(e0)
                                            if ((v_mask >> Uint32(i * 2 + 0)) & Uint32(1))
                                            != Uint32(0)
                                            else zero_f
                                        )
                                        p1 = (
                                            ex2_ftz(e1)
                                            if ((v_mask >> Uint32(i * 2 + 1)) & Uint32(1))
                                            != Uint32(0)
                                            else zero_f
                                        )
                                        pk[i] = pack_bf16x2(p0, p1)
                                        sum_pair = cute.arch.add_packed_f32x2(sum_pair, (p0, p1))

                                lsum = add_rn(sum_pair[0], sum_pair[1])
                                l_half = (
                                    lsum
                                    if step == Int32(0)
                                    else add_rn(mul_rn(l_half, a_val), lsum)
                                )
                                m_cur = m_new

                                p_st = p_seq & Int32(1)
                                p_ph = (p_seq >> Int32(1)) & Int32(1)
                                if p_seq >= Int32(2):
                                    cute.arch.mbarrier_wait(mb_p_empty + p_st, p_ph ^ Int32(1))
                                sP_stage_u32 = sP_u32 + Uint32(p_st * Int32(8192))
                                for v in cutlass.range_constexpr(4):
                                    vec_col = is_hi_half * Int32(4) + Int32(v)
                                    sw_b = (vec_col ^ h_sw) * Int32(16)
                                    st_shared_v4_u32(
                                        sP_stage_u32 + Uint32(h_row_b + sw_b),
                                        pk[v * 4 + 0],
                                        pk[v * 4 + 1],
                                        pk[v * 4 + 2],
                                        pk[v * 4 + 3],
                                    )
                                cute.arch.fence_proxy("async.shared", space="cta")
                                cute.arch.mbarrier_arrive(mb_p_full + p_st)
                                p_seq = p_seq + Int32(1)

                            if is_hi_half != Int32(0):
                                sSumExch[h] = l_half
                            wg0_bar.arrive_and_wait()
                            if lse_seq > Int32(0):
                                cute.arch.mbarrier_wait(
                                    mb_lse_empty, (lse_seq - Int32(1)) & Int32(1)
                                )
                            if is_hi_half == Int32(0):
                                l_tot_r = add_rn(l_half, sSumExch[h])
                                sInvL[h] = rcp_rn(l_tot_r) if l_tot_r > zero_f else zero_f
                                sLseR[h] = (
                                    add_rn(m_cur, nv_log2f(l_tot_r)) if l_tot_r > zero_f else neg_inf
                                )
                            cute.arch.mbarrier_arrive(mb_lse_full)
                            lse_seq = lse_seq + Int32(1)

                        cute.arch.mbarrier_arrive(mb_rm_empty + rm_st)
                        rm_seq = rm_seq + Int32(1)

                    tmem.relinquish_alloc_permit()
                tmem_free_bar.arrive_and_wait()
                if (not const_expr(self.half_heads)) or head_half == Int32(0):
                    tmem.free(tmem.retrieve_ptr(self.acc_dtype))

            # ================================================================
            # WG1 (warps 4..7): Correction-Lo (D[0..255])
            # ================================================================
            elif warp_idx < Int32(8):
                if const_expr(not self.split_kv):
                    cute.arch.setmaxregister_increase(self.regs_wg1)
                if (not const_expr(self.half_heads)) or ((warp_idx & Int32(1)) == Int32(0)):
                    self._run_correction_wg(
                        tmem,
                        mma_o8,
                        mAttnSink,
                        mOut,
                        mLse,
                        mPartO,
                        mPartLse,
                        sK_u32,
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
                if const_expr(not self.split_kv):
                    cute.arch.setmaxregister_increase(self.regs_wg2)
                if (not const_expr(self.half_heads)) or ((warp_idx & Int32(1)) == Int32(0)):
                    self._run_correction_wg(
                        tmem,
                        mma_o8,
                        mAttnSink,
                        mOut,
                        mLse,
                        mPartO,
                        mPartLse,
                        sK_u32,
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
            # WG3 (warps 12..15): 4 Dedicated KV TMA gather4 Producer Warps
            # ================================================================
            elif warp_idx < Int32(16):
                if const_expr(not self.split_kv):
                    cute.arch.setmaxregister_decrease(self.regs_wg3)
                desc_kv = copy_utils.get_tma_desc_addr(tma_kv128)
                desc_win = copy_utils.get_tma_desc_addr(tma_win128)
                lw = warp_idx - Int32(12)
                g_start = lw * Int32(4)
                row_off = lw * Int32(16)

                rm_seq = Int32(0)
                kv_seq = Int32(0)
                kv_st = Int32(1)
                kv_ph = Int32(0)

                for r in cutlass.range(r_start, r_end, unroll=1):
                    r_base = r * Int32(128)
                    rm_st = rm_seq & Int32(1)
                    rm_ph = (rm_seq >> Int32(1)) & Int32(1)
                    cute.arch.mbarrier_wait(mb_rm_full + rm_st, rm_ph)
                    n_act = sRegNAct[rm_st]

                    for step in cutlass.range(n_act, unroll=1):
                        sub = Int32(sRegSubs[rm_st, step])
                        sub_base = r_base + sub * Int32(64)
                        slot_b = sub_base + row_off
                        my_row = Int32(-1)
                        if lane_idx < Int32(16):
                            my_row = self._resolve_slot_kv_row(
                                tok64,
                                slot_b + lane_idx,
                                k_top,
                                t_kv,
                                t_win_kv,
                                doc_k_start,
                                doc_k_len,
                                win_doc_k_len,
                                req_id,
                                block_size,
                                block_shift,
                                block_stride_tokens,
                                max_blocks,
                                win_block_size,
                                win_block_shift,
                                win_block_stride_tokens,
                                win_max_blocks,
                                win_k_slots,
                                win_idx_offset,
                                mTopK,
                                mBlockTable,
                                mWinBlockTable,
                            )
                        desc_cur = (
                            desc_win
                            if (const_expr(self.is_dual) and sub_base < win_k_slots)
                            else desc_kv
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
                                        desc_cur,
                                        sK_flat[g4, k_sub, None, kv_st].iterator,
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
                                        desc_cur,
                                        sK_flat[g4, k_sub, None, kv_st].iterator,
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
            # WG4 (warps 16..19): W16 MMA, W17 Region Scanner, W18..19 Idle
            # ================================================================
            else:
                if const_expr(not self.split_kv):
                    cute.arch.setmaxregister_decrease(self.regs_wg4)

                if warp_idx == Int32(16):
                    tmem.wait_for_alloc()
                    tmem_base = tmem.retrieve_ptr(self.acc_dtype)
                    sQ_t = st.sK.get_tensor(q_s2t_layout.outer, swizzle=q_s2t_layout.inner)
                    tQ = cute.make_tensor(
                        cute.recast_ptr(tmem_base + 256, dtype=self.dtype),
                        cute.make_layout((128, 256), stride=(131072, 1)),
                    )
                    cp_atom = cute.make_copy_atom(
                        tcgen05.Cp128x256bOp(tcgen05.CtaGroup.ONE), self.dtype
                    )
                    for k16 in cutlass.range_constexpr(16):
                        s_tile = cute.filter_zeros(cute.local_tile(sQ_t, (128, 16), (0, k16)))
                        t_tile = cute.filter_zeros(cute.local_tile(tQ, (128, 16), (0, k16)))
                        s2t = tcgen05.make_s2t_copy(cp_atom, t_tile)
                        sl = s2t.get_slice(0)
                        cute.copy(
                            s2t,
                            tcgen05.get_s2t_smem_desc_tensor(s2t, sl.partition_S(s_tile)),
                            sl.partition_D(t_tile),
                        )
                    with cute.arch.elect_one():
                        tcgen05.commit(mb_q_s2t_done)

                    tS0_addr = Int32((tmem_base + 384).toint())
                    tS1_addr = Int32((tmem_base + 448).toint())
                    tQ_addr = Int32((tmem_base + 256).toint())
                    tO_lo_addr = Int32((tmem_base + 0).toint())
                    tO_hi_addr = Int32((tmem_base + 128).toint())
                    idesc_qk = Int32(_pack_idesc_bf16(64, 128, a_major_mn=False, b_major_mn=False))
                    idesc_pv = Int32(_pack_idesc_bf16(64, 256, a_major_mn=False, b_major_mn=True))

                    rm_seq = Int32(0)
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
                            s_st = s_seq & Int32(1)
                            s_ph = (s_seq >> Int32(1)) & Int32(1)
                            if s_seq >= Int32(2):
                                cute.arch.mbarrier_wait(mb_s_empty + s_st, s_ph ^ Int32(1))
                            tS_cur = tS0_addr if s_st == Int32(0) else tS1_addr
                            self._issue_qk_ws(
                                tS_cur,
                                tQ_addr,
                                sK_u32,
                                idesc_qk,
                                mb_kv_lo_full,
                                mb_kv_hi_full,
                                kv_st,
                                kv_ph,
                            )
                            with cute.arch.elect_one():
                                tcgen05.commit(mb_s_full + s_st)
                            s_seq = s_seq + Int32(1)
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
                                    sK_u32,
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
                                sK_u32,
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
                            sK_u32,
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
                        r_base = r * Int32(128)
                        rm_st = rm_seq & Int32(1)
                        if rm_seq >= Int32(2):
                            cute.arch.mbarrier_wait(
                                mb_rm_empty + rm_st,
                                ((rm_seq >> Int32(1)) ^ Int32(1)) & Int32(1),
                            )
                        n_act = Int32(0)
                        for sub in cutlass.range_constexpr(2):
                            s_b = r_base + Int32(sub * 64)
                            klo = self._resolve_slot_kv_row(
                                tok64,
                                s_b + lane_idx,
                                k_top,
                                t_kv,
                                t_win_kv,
                                doc_k_start,
                                doc_k_len,
                                win_doc_k_len,
                                req_id,
                                block_size,
                                block_shift,
                                block_stride_tokens,
                                max_blocks,
                                win_block_size,
                                win_block_shift,
                                win_block_stride_tokens,
                                win_max_blocks,
                                win_k_slots,
                                win_idx_offset,
                                mTopK,
                                mBlockTable,
                                mWinBlockTable,
                            )
                            khi = self._resolve_slot_kv_row(
                                tok64,
                                s_b + Int32(32) + lane_idx,
                                k_top,
                                t_kv,
                                t_win_kv,
                                doc_k_start,
                                doc_k_len,
                                win_doc_k_len,
                                req_id,
                                block_size,
                                block_shift,
                                block_stride_tokens,
                                max_blocks,
                                win_block_size,
                                win_block_shift,
                                win_block_stride_tokens,
                                win_max_blocks,
                                win_k_slots,
                                win_idx_offset,
                                mTopK,
                                mBlockTable,
                                mWinBlockTable,
                            )
                            vl = Uint32(cute.arch.vote_ballot_sync(klo >= Int32(0)))
                            vh = Uint32(cute.arch.vote_ballot_sync(khi >= Int32(0)))
                            if (vl | vh) != Uint32(0):
                                if lane_idx == Int32(0):
                                    sRegSubs[rm_st, n_act] = Int16(sub)
                                    sRegVLo[rm_st, n_act] = vl
                                    sRegVHi[rm_st, n_act] = vh
                                n_act = n_act + Int32(1)
                        if lane_idx == Int32(0):
                            sRegNAct[rm_st] = n_act
                            cute.arch.mbarrier_arrive(mb_rm_full + rm_st)
                        rm_seq = rm_seq + Int32(1)

                tmem_free_bar.arrive_and_wait()


# ============================================================================
# 5. SM100 CuTe DSL Pure-FP8 E4M3 CSA2 Sparse MQA Backward (dQ, dKV, dAttnSink)
# ============================================================================


if _HAS_SM100_CUTE:

    class _Dsv41SparseMqaBwdSm100:
        """Native SM100 CuTe ``tcgen05`` Pure-FP8 E4M3 CSA2 Sparse MQA backward (``1 <= H <= 64``).

        4 warpgroups (512T, 1 CTA/SM, <= 192 KiB SMEM, 448/512 TMEM cols):
        * 16-warp parallel prologue quantizing ``Q`` and ``dO`` in-SMEM to FP8 E4M3
          while fusing ``Delta = sum(O * dO)`` AND accumulating ``d_attn_sink[h] =
          -Delta[h] * exp2(attn_sink[h] * log2(e) - lse_log2[h])``.
        * WG0 (warps 0..3, 192 regs): fused ``S + dP`` TMEM read, exact softmax/``dS``
          with all-valid bitmask fastpath, lazy online ``tDQ`` rescaling, E4M3
          quantization of ``P``, ``dS_dk``, ``dS_dq``, and zero-spill ``dQ`` epilogue.
        * WG1 + WG2 (warps 4..11, 112 regs): pre-scaled ``mul_packed_f32x2`` +
          128-bit ``red.relaxed.gpu.global.add.v4.f32`` into permuted FP32 ``dKV``.
        * WG3 (warp 12 = MMA, warps 14..15 = TMA ``gather4``, 96 regs): 2-tile
          lookahead ``S(t+1) + dP(t+1)``, symmetric 2-pass ``dKV`` MMAs (D[0..255]
          and D[256..511]), ``Int64`` addressing, and in-kernel varlen/batched doc
          resolution.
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
        def __call__(
            self,
            mQ: cute.Tensor,          # [T_q, H, 512] bf16
            mKV8: cute.Tensor,        # [T_kv, 512] fp8 e4m3
            mSk: cute.Tensor,         # [T_kv] fp32
            mO: cute.Tensor,          # [T_q, H, 512] bf16
            mdO: cute.Tensor,         # [T_q, H, 512] bf16
            mAttnSink: cute.Tensor,   # [H] fp32
            mLse: cute.Tensor,        # [T_q, H] fp32 (base-2)
            mTopK: cute.Tensor,       # [T_q, K_sel] int32
            mCuQ: cute.Tensor,        # [num_docs + 1] int32
            mCuK: cute.Tensor,        # [num_docs + 1] int32
            mdQ: cute.Tensor,         # [T_q, H, 512] bf16 (or dummy when !need_dq)
            mDKVAcc: cute.Tensor,     # [T_kv, 512] fp32 (or dummy when !need_dkv)
            mDAttnSink: cute.Tensor,  # [H] fp32 (or dummy when !need_dsink)
            t_q: Int32,
            t_kv: Int32,
            num_heads: Int32,
            k_top: Int32,
            num_docs: Int32,
            has_varlen: Int32,
            batch_s_q: Int32,
            batch_s_kv: Int32,
            grad_mask: Int32,         # bit 0: dQ, bit 1: dKV, bit 2: dAttnSink
            sm_scale: Float32,
            scale_log2: Float32,
            q_stride_t: Int64,
            q_stride_h: Int64,
            o_stride_t: Int64,
            o_stride_h: Int64,
            do_stride_t: Int64,
            do_stride_h: Int64,
            lse_stride_t: Int64,
            lse_stride_h: Int64,
            topk_stride_t: Int64,
            dq_stride_t: Int64,
            dq_stride_h: Int64,
            stream: Any,
        ) -> None:
            tma_op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
            sw128 = tcgen05.make_smem_layout_atom(
                tcgen05.SmemLayoutAtomKind.K_SW128, self.dtype
            ).inner
            sw64 = tcgen05.make_smem_layout_atom(
                tcgen05.SmemLayoutAtomKind.K_SW64, self.dtype
            ).inner

            tma_kv128, _ = cpasync.make_tiled_tma_atom(
                tma_op,
                mKV8,
                cute.make_composed_layout(sw128, 0, cute.make_layout((1, 128), stride=(128, 1))),
                (1, 128),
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

            mma128_mm_z = sm100_utils.make_trivial_tiled_mma(
                self.dtype, self.dtype, OperandMajorMode.MN, OperandMajorMode.MN, self.acc_dtype, tcgen05.CtaGroup.ONE, (128, 64)
            )
            mma128_mm_a = sm100_utils.make_trivial_tiled_mma(
                self.dtype, self.dtype, OperandMajorMode.MN, OperandMajorMode.MN, self.acc_dtype, tcgen05.CtaGroup.ONE, (128, 64)
            )
            mma128_mm_z.set(tcgen05.Field.ACCUMULATE, False)
            mma128_mm_a.set(tcgen05.Field.ACCUMULATE, True)

            mma_ld16 = sm100_utils.make_trivial_tiled_mma(
                self.dtype, self.dtype, OperandMajorMode.MN, OperandMajorMode.K, self.acc_dtype, tcgen05.CtaGroup.ONE, (128, 16)
            )
            mma_ld8 = sm100_utils.make_trivial_tiled_mma(
                self.dtype, self.dtype, OperandMajorMode.MN, OperandMajorMode.K, self.acc_dtype, tcgen05.CtaGroup.ONE, (128, 8)
            )

            @cute.struct
            class SharedStorage:
                sQ: cute.struct.Align[cute.struct.MemRange[self.dtype, 4 * 64 * 128], 1024]
                sdO: cute.struct.Align[cute.struct.MemRange[self.dtype, 4 * 64 * 128], 1024]
                sKV: cute.struct.Align[cute.struct.MemRange[self.dtype, 3 * 4 * 64 * 128], 1024]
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
                mb_dkv01_full: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 1], 8]
                mb_dkv01_empty: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 1], 8]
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

            assert SharedStorage.size_in_bytes() <= 226 * 1024, (
                f"SMEM overflow: {SharedStorage.size_in_bytes()}"
            )
            self.ss = SharedStorage

            self.kernel(
                mma64_kk_z,
                mma64_kk_a,
                mma128_mk_z,
                mma128_mk_a,
                mma128_mm_z,
                mma128_mm_a,
                mma_ld16,
                mma_ld8,
                sw128,
                sw64,
                tma_kv128,
                mQ,
                mKV8,
                mSk,
                mO,
                mdO,
                mAttnSink,
                mLse,
                mTopK,
                mCuQ,
                mCuK,
                mdQ,
                mDKVAcc,
                mDAttnSink,
                t_q,
                t_kv,
                num_heads,
                k_top,
                num_docs,
                has_varlen,
                batch_s_q,
                batch_s_kv,
                grad_mask,
                sm_scale,
                scale_log2,
                q_stride_t,
                q_stride_h,
                o_stride_t,
                o_stride_h,
                do_stride_t,
                do_stride_h,
                lse_stride_t,
                lse_stride_h,
                topk_stride_t,
                dq_stride_t,
                dq_stride_h,
            ).launch(
                grid=(t_q, 1, 1),
                block=(self.threads_per_cta, 1, 1),
                stream=stream,
                min_blocks_per_mp=1,
            )

        @cute.kernel
        def kernel(
            self,
            mma64_kk_z,
            mma64_kk_a,
            mma128_mk_z,
            mma128_mk_a,
            mma128_mm_z,
            mma128_mm_a,
            mma_ld16,
            mma_ld8,
            sw128,
            sw64,
            tma_kv128,
            mQ,
            mKV8,
            mSk,
            mO,
            mdO,
            mAttnSink,
            mLse,
            mTopK,
            mCuQ,
            mCuK,
            mdQ,
            mDKVAcc,
            mDAttnSink,
            t_q: Int32,
            t_kv: Int32,
            num_heads: Int32,
            k_top: Int32,
            num_docs: Int32,
            has_varlen: Int32,
            batch_s_q: Int32,
            batch_s_kv: Int32,
            grad_mask: Int32,
            sm_scale: Float32,
            scale_log2: Float32,
            q_stride_t: Int64,
            q_stride_h: Int64,
            o_stride_t: Int64,
            o_stride_h: Int64,
            do_stride_t: Int64,
            do_stride_h: Int64,
            lse_stride_t: Int64,
            lse_stride_h: Int64,
            topk_stride_t: Int64,
            dq_stride_t: Int64,
            dq_stride_h: Int64,
        ) -> None:
            bidx, _, _ = cute.arch.block_idx()
            tidx, _, _ = cute.arch.thread_idx()
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            lane_idx = tidx & Int32(31)
            tok = bidx
            tok64 = Int64(tok)

            if warp_idx == Int32(14):
                cpasync.prefetch_descriptor(tma_kv128)

            smem = cutlass.utils.SmemAllocator()
            st = smem.allocate(self.ss)

            sQ_ptr = st.sQ.data_ptr()
            sdO_ptr = st.sdO.data_ptr()
            sKV_ptr = st.sKV.data_ptr()
            sP_ptr = st.sP.data_ptr()
            sdS_dk_ptr = st.sdS_dk.data_ptr()
            sdS_dq_ptr = st.sdS_dq.data_ptr()

            sQ_u32 = Uint32(sQ_ptr.toint())
            sdO_u32 = Uint32(sdO_ptr.toint())
            sKV_u32 = Uint32(sKV_ptr.toint())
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
            mb_dkv01_full = st.mb_dkv01_full.data_ptr()
            mb_dkv01_empty = st.mb_dkv01_empty.data_ptr()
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
                is_two_cta=False,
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
                cute.arch.mbarrier_init(mb_dkv01_full, 1)
                cute.arch.mbarrier_init(mb_dkv01_empty, 8)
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
                elif batch_s_q > Int32(0):
                    b_id = tok // batch_s_q
                    sDocMeta[0] = b_id * batch_s_kv
                    sDocMeta[1] = batch_s_kv
                else:
                    sDocMeta[0] = Int32(0)
                    sDocMeta[1] = t_kv

            cute.arch.mbarrier_init_fence()

            # ====================================================================
            # 16-Warp Parallel Prologue: Q + dO FP8 Quant + Delta + Fused dAttnSink
            # ====================================================================
            q_tok_base = Int64(mQ.iterator.toint()) + tok64 * q_stride_t * Int64(2)
            o_tok_base = Int64(mO.iterator.toint()) + tok64 * o_stride_t * Int64(2)
            do_tok_base = Int64(mdO.iterator.toint()) + tok64 * do_stride_t * Int64(2)
            lse_tok_base = Int64(mLse.iterator.toint()) + tok64 * lse_stride_t * Int64(4)
            sink_base = Int64(mAttnSink.iterator.toint())
            dsink_ptr = mDAttnSink.iterator
            need_dsink = (grad_mask & Int32(4)) != Int32(0)

            z0 = Uint32(0)
            slab_q = lane_idx >> Int32(3)
            col16 = lane_idx & Int32(7)
            inv_448 = Float32(1.0 / 448.0)
            min_amax = Float32(1e-12)
            log2e_f = Float32(_LOG2E)
            ld_v4 = ld_global_cs_v4_u32

            for r in cutlass.range_constexpr(4):
                h = warp_idx + Int32(r * 16)
                h64 = Int64(h)
                sw_h = (col16 ^ (h & Int32(7))) * Int32(16)

                if h < num_heads:
                    q_h_ptr = q_tok_base + h64 * q_stride_h * Int64(2) + Int64(lane_idx) * Int64(32)
                    do_h_ptr = do_tok_base + h64 * do_stride_h * Int64(2) + Int64(lane_idx) * Int64(32)
                    o_h_ptr = o_tok_base + h64 * o_stride_h * Int64(2) + Int64(lane_idx) * Int64(32)

                    q0, q1, q2, q3 = ld_v4(q_h_ptr)
                    q4, q5, q6, q7 = ld_v4(q_h_ptr + Int64(16))
                    d0, d1, d2, d3 = ld_v4(do_h_ptr)
                    d4, d5, d6, d7 = ld_v4(do_h_ptr + Int64(16))
                    o0, o1, o2, o3 = ld_v4(o_h_ptr)
                    o4, o5, o6, o7 = ld_v4(o_h_ptr + Int64(16))
                    lse_val = (
                        ld_global_f32(lse_tok_base + h64 * lse_stride_h * Int64(4))
                        if lane_idx == Int32(0)
                        else Float32(0.0)
                    )

                    mq_bf = bf16x16_max_bf16x2(q0, q1, q2, q3, q4, q5, q6, q7, z0)
                    amax_q = max_f32(warp_redux_max_f32(bf16x2_to_max_f32(mq_bf)), min_amax)
                    sq = amax_q * inv_448
                    inv_sq = rcp_rn(sq)

                    qe0, qe1 = quant8_bf16x2_with_inv_scale(q0, q1, q2, q3, inv_sq)
                    qe2, qe3 = quant8_bf16x2_with_inv_scale(q4, q5, q6, q7, inv_sq)
                    st_shared_v4_u32(
                        sQ_u32 + Uint32(slab_q * Int32(8192) + h * Int32(128) + sw_h),
                        qe0,
                        qe1,
                        qe2,
                        qe3,
                    )

                    mdo_bf = bf16x16_max_bf16x2(d0, d1, d2, d3, d4, d5, d6, d7, z0)
                    amax_do = max_f32(warp_redux_max_f32(bf16x2_to_max_f32(mdo_bf)), min_amax)
                    sdo = amax_do * inv_448
                    inv_sdo = rcp_rn(sdo)

                    de0, de1 = quant8_bf16x2_with_inv_scale(d0, d1, d2, d3, inv_sdo)
                    de2, de3 = quant8_bf16x2_with_inv_scale(d4, d5, d6, d7, inv_sdo)
                    st_shared_v4_u32(
                        sdO_u32 + Uint32(slab_q * Int32(8192) + h * Int32(128) + sw_h),
                        de0,
                        de1,
                        de2,
                        de3,
                    )

                    acc_d = Float32(0.0)
                    for du, ou in (
                        (d0, o0), (d1, o1), (d2, o2), (d3, o3),
                        (d4, o4), (d5, o5), (d6, o6), (d7, o7),
                    ):
                        df0, df1 = unpack_bf16x2(du)
                        of0, of1 = unpack_bf16x2(ou)
                        acc_d = acc_d + df0 * of0 + df1 * of1

                    acc_d = acc_d + shfl_bfly_f32(acc_d, Int32(16))
                    acc_d = acc_d + shfl_bfly_f32(acc_d, Int32(8))
                    acc_d = acc_d + shfl_bfly_f32(acc_d, Int32(4))
                    acc_d = acc_d + shfl_bfly_f32(acc_d, Int32(2))
                    acc_d = acc_d + shfl_bfly_f32(acc_d, Int32(1))

                    if lane_idx == Int32(0):
                        sNegDeltaSm[h] = -(acc_d * sm_scale)
                        # LSE is already in base-2 units!
                        sNegLseLog2[h] = -lse_val if lse_val > Float32(-1e30) else Float32(-1e30)
                        sQScale[h] = sq
                        sQScaleLog2[h] = sq * scale_log2
                        sDoScale[h] = sdo
                        sDoScaleSm[h] = sdo * sm_scale
                        if need_dsink and lse_val > Float32(-1e30):
                            sink_v = ld_global_f32(sink_base + h64 * Int64(4))
                            p_sink = ex2_ftz(sub_rn(mul_rn(sink_v, log2e_f), lse_val))
                            dsink_v = -(acc_d * p_sink)
                            cute.arch.red(
                                dsink_ptr + h64,
                                dsink_v,
                                op="add",
                                dtype=Float32,
                                sem="relaxed",
                                scope="gpu",
                            )
                else:
                    st_shared_v4_u32(
                        sQ_u32 + Uint32(slab_q * Int32(8192) + h * Int32(128) + sw_h),
                        z0,
                        z0,
                        z0,
                        z0,
                    )
                    st_shared_v4_u32(
                        sdO_u32 + Uint32(slab_q * Int32(8192) + h * Int32(128) + sw_h),
                        z0,
                        z0,
                        z0,
                        z0,
                    )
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
                cute.arch.setmaxregister_increase(self.regs_wg0)
                tmem.wait_for_alloc()
                tmem_base = tmem.retrieve_ptr(self.acc_dtype)

                acc64_l = mma64_kk_a.make_fragment_C(mma64_kk_a.partition_shape_C((64, 64))).layout
                tStS = cute.make_tensor(tmem_base + 256, acc64_l)[((None, None), 0, 0)]
                tdPtdP = cute.make_tensor(tmem_base + 256 + (16 << 16), acc64_l)[((None, None), 0, 0)]

                tmem_ld_s = cute.make_copy_atom(
                    tcgen05.copy.Ld16x256bOp(tcgen05.copy.Repetition(8)), Float32
                )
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

                acc_layout16 = mma_ld16.make_fragment_C(mma_ld16.partition_shape_C((128, 16))).layout
                tRef16 = cute.make_tensor(tmem_base, acc_layout16)[((None, None), 0, 0)]
                tiled_ld16 = tcgen05.make_tmem_copy(
                    cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x16), Float32), tRef16
                )
                thr_ld16 = tiled_ld16.get_slice(tidx)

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
                                p0 = ex2_ftz(e0)
                                p1 = ex2_ftz(e1)
                                p2 = ex2_ftz(e2)
                                p3 = ex2_ftz(e3)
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

                                m_dq_h0 = max_f32(
                                    m_dq_h0, max_f32(abs_f32(ds0 * sk0), abs_f32(ds1 * sk1))
                                )
                                m_dq_h1 = max_f32(
                                    m_dq_h1, max_f32(abs_f32(ds2 * sk0), abs_f32(ds3 * sk1))
                                )
                                m_p_loc = max_f32(
                                    max_f32(p0, p1) * sdo_h0,
                                    max_f32(p2, p3) * sdo_h1,
                                )
                                m_ds_loc = max_f32(
                                    max_f32(abs_f32(ds0), abs_f32(ds1)) * sq_h0,
                                    max_f32(abs_f32(ds2), abs_f32(ds3)) * sq_h1,
                                )
                                m_dkv = max_f32(m_dkv, max_f32(m_p_loc, m_ds_loc))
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
                                p0 = ex2_ftz(e0) if ok0 else zero_f
                                p1 = ex2_ftz(e1) if ok1 else zero_f
                                p2 = ex2_ftz(e2) if ok0 else zero_f
                                p3 = ex2_ftz(e3) if ok1 else zero_f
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

                                m_dq_h0 = max_f32(
                                    m_dq_h0, max_f32(abs_f32(ds0 * sk0), abs_f32(ds1 * sk1))
                                )
                                m_dq_h1 = max_f32(
                                    m_dq_h1, max_f32(abs_f32(ds2 * sk0), abs_f32(ds3 * sk1))
                                )
                                m_p_loc = max_f32(
                                    max_f32(p0, p1) * sdo_h0,
                                    max_f32(p2, p3) * sdo_h1,
                                )
                                m_ds_loc = max_f32(
                                    max_f32(abs_f32(ds0), abs_f32(ds1)) * sq_h0,
                                    max_f32(abs_f32(ds2), abs_f32(ds3)) * sq_h1,
                                )
                                m_dkv = max_f32(m_dkv, max_f32(m_p_loc, m_ds_loc))

                        w_dkv = warp_redux_max_f32(m_dkv)
                        if lane_idx == Int32(0):
                            sWarpDkvMax[warp_idx] = w_dkv

                        m_dq_h0 = max_f32(m_dq_h0, shfl_bfly_f32(m_dq_h0, Int32(1)))
                        m_dq_h0 = max_f32(m_dq_h0, shfl_bfly_f32(m_dq_h0, Int32(2)))
                        m_dq_h1 = max_f32(m_dq_h1, shfl_bfly_f32(m_dq_h1, Int32(1)))
                        m_dq_h1 = max_f32(m_dq_h1, shfl_bfly_f32(m_dq_h1, Int32(2)))

                        grow0 = (dq_sc_h0 > zero_f) and (m_dq_h0 > Float32(448.0) * dq_sc_h0)
                        grow1 = (dq_sc_h1 > zero_f) and (m_dq_h1 > Float32(448.0) * dq_sc_h1)
                        if dq_sc_h0 == zero_f and m_dq_h0 > zero_f:
                            dq_sc_h0 = max_f32(m_dq_h0 * inv_64, min_sc)
                        if dq_sc_h1 == zero_f and m_dq_h1 > zero_f:
                            dq_sc_h1 = max_f32(m_dq_h1 * inv_64, min_sc)

                        a0 = one_f
                        a1 = one_f
                        if grow0:
                            new_sc0 = max_f32(m_dq_h0 * inv_64, min_sc)
                            a0 = dq_sc_h0 * rcp_rn(new_sc0)
                            dq_sc_h0 = new_sc0
                        if grow1:
                            new_sc1 = max_f32(m_dq_h1 * inv_64, min_sc)
                            a1 = dq_sc_h1 * rcp_rn(new_sc1)
                            dq_sc_h1 = new_sc1

                        if g_lane == Int32(0):
                            sDqAlpha[h0] = a0
                            sDqAlpha[h1] = a1
                        any_w = cute.arch.vote_any_sync(grow0 or grow1)
                        if lane_idx == Int32(0):
                            sDqNeedRescale[warp_idx] = Int32(1) if any_w else Int32(0)

                        wg0_bar.arrive_and_wait()
                        st_p = step & Int32(1)
                        dkv_max = max_f32(
                            max_f32(sWarpDkvMax[0], sWarpDkvMax[1]),
                            max_f32(sWarpDkvMax[2], sWarpDkvMax[3]),
                        )
                        dkv_sc = max_f32(dkv_max * inv_448, min_sc)
                        inv_dkv_sc = rcp_rn(dkv_sc)

                        if step > Int32(0):
                            need_any_r = (
                                sDqNeedRescale[0]
                                | sDqNeedRescale[1]
                                | sDqNeedRescale[2]
                                | sDqNeedRescale[3]
                            ) != Int32(0)
                            if need_any_r:
                                cute.arch.mbarrier_wait(
                                    mb_dq_step_done, (step - Int32(1)) & Int32(1)
                                )
                                rR8 = cute.make_rmem_tensor(
                                    thr_ld8.partition_D(cute.make_identity_tensor((128, 8))).shape,
                                    Float32,
                                )
                                for s_i in cutlass.range_constexpr(4):
                                    for c_i in cutlass.range_constexpr(8):
                                        tDQc = cute.make_tensor(
                                            tmem_base + s_i * 64 + c_i * 8, acc_layout8
                                        )[((None, None), 0, 0)]
                                        cute.copy(tiled_ld8, thr_ld8.partition_S(tDQc), rR8)
                                        cute.arch.fence_view_async_tmem_load()
                                        for j_i in cutlass.range_constexpr(8):
                                            rR8[j_i] = rR8[j_i] * sDqAlpha[Int32(c_i * 8 + j_i)]
                                        cute.copy(tiled_st8, rR8, thr_st8.partition_D(tDQc))
                                cute.arch.fence_view_async_tmem_store()
                                wg0_bar.arrive_and_wait()

                        if step >= Int32(2):
                            cute.arch.mbarrier_wait(
                                mb_p_ds_empty + st_p, ((step >> Int32(1)) ^ Int32(1)) & Int32(1)
                            )
                        if tidx == Int32(0):
                            sDkvScale[st_p] = dkv_sc

                        p_sc0 = sdo_h0 * inv_dkv_sc
                        p_sc1 = sdo_h1 * inv_dkv_sc
                        dk_sc0 = sq_h0 * inv_dkv_sc
                        dk_sc1 = sq_h1 * inv_dkv_sc
                        inv_dq_h0 = rcp_rn(dq_sc_h0) if dq_sc_h0 > zero_f else zero_f
                        inv_dq_h1 = rcp_rn(dq_sc_h1) if dq_sc_h1 > zero_f else zero_f

                        p_stage_u32 = sP_u32 + Uint32(st_p * Int32(4096))
                        dk_stage_u32 = sdS_dk_u32 + Uint32(st_p * Int32(4096))
                        dq_stage_u32 = sdS_dq_u32 + Uint32(st_p * Int32(4096))

                        for kb in cutlass.range_constexpr(8):
                            b = kb * 4
                            kv_e = Int32(kb * 8) + g_lane * Int32(2)
                            sk0 = sKScale[st3, kv_e]
                            sk1 = sKScale[st3, kv_e + Int32(1)]
                            col_dq = Int32(kb * 8) + g_pair * Int32(4)
                            off_sw = Uint32(
                                h_wr_base
                                + (((col_dq >> Int32(4)) ^ h_sw) << Int32(4))
                                + (col_dq & Int32(15))
                            )

                            up = cvt_f32x4_to_e4m3x4(
                                tTR_rS[b + 0] * p_sc0,
                                tTR_rS[b + 1] * p_sc0,
                                tTR_rS[b + 2] * p_sc1,
                                tTR_rS[b + 3] * p_sc1,
                            )
                            pp = shfl_bfly_u32(up, Int32(1))
                            out_p = (
                                ((pp >> Uint32(16)) | (up & Uint32(0xFFFF0000)))
                                if is_odd_g
                                else ((up & Uint32(0xFFFF)) | ((pp & Uint32(0xFFFF)) << Uint32(16)))
                            )
                            st_shared_u32(p_stage_u32 + off_sw, out_p)

                            udk = cvt_f32x4_to_e4m3x4(
                                tTR_rdP[b + 0] * dk_sc0,
                                tTR_rdP[b + 1] * dk_sc0,
                                tTR_rdP[b + 2] * dk_sc1,
                                tTR_rdP[b + 3] * dk_sc1,
                            )
                            pdk = shfl_bfly_u32(udk, Int32(1))
                            out_dk = (
                                ((pdk >> Uint32(16)) | (udk & Uint32(0xFFFF0000)))
                                if is_odd_g
                                else (
                                    (udk & Uint32(0xFFFF)) | ((pdk & Uint32(0xFFFF)) << Uint32(16))
                                )
                            )
                            st_shared_u32(dk_stage_u32 + off_sw, out_dk)

                            udq = cvt_f32x4_to_e4m3x4(
                                tTR_rdP[b + 0] * (sk0 * inv_dq_h0),
                                tTR_rdP[b + 1] * (sk1 * inv_dq_h0),
                                tTR_rdP[b + 2] * (sk0 * inv_dq_h1),
                                tTR_rdP[b + 3] * (sk1 * inv_dq_h1),
                            )
                            pdq = shfl_bfly_u32(udq, Int32(1))
                            out_dq = (
                                ((pdq >> Uint32(16)) | (udq & Uint32(0xFFFF0000)))
                                if is_odd_g
                                else (
                                    (udq & Uint32(0xFFFF)) | ((pdq & Uint32(0xFFFF)) << Uint32(16))
                                )
                            )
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

                # ---- Zero-Spill dQ Epilogue (D=512) ----
                cute.arch.mbarrier_wait(mb_dq_done, Int32(0))
                dq_tok_base = Int64(mdQ.iterator.toint()) + tok64 * dq_stride_t * Int64(2)
                sEpi_u32 = sKV_u32
                need_dq = (grad_mask & Int32(1)) != Int32(0)

                if need_dq:
                    c_v4_n = tidx & Int32(15)
                    h_b_n = tidx >> Int32(4)
                    if has_any_tile == Int32(0):
                        for s in cutlass.range_constexpr(4):
                            for ih in cutlass.range_constexpr(8):
                                hh = ih * Int32(8) + h_b_n
                                if hh < num_heads:
                                    st_global_cs_v4_u32(
                                        dq_tok_base
                                        + Int64(hh) * dq_stride_h * Int64(2)
                                        + Int64(s * 128 + c_v4_n * 8) * Int64(2),
                                        z0,
                                        z0,
                                        z0,
                                        z0,
                                    )
                    else:
                        rA16 = cute.make_rmem_tensor(
                            thr_ld16.partition_D(cute.make_identity_tensor((128, 16))).shape,
                            Float32,
                        )
                        is_odd = (tidx & Int32(1)) != Int32(0)
                        d_pair = tidx >> Int32(1)
                        for s in cutlass.range_constexpr(4):
                            for g in cutlass.range_constexpr(4):
                                tDQs = cute.make_tensor(
                                    tmem_base + s * 64 + g * 16, acc_layout16
                                )[((None, None), 0, 0)]
                                cute.copy(tiled_ld16, thr_ld16.partition_S(tDQs), rA16)
                                cute.arch.fence_view_async_tmem_load()
                                for hk in cutlass.range_constexpr(8):
                                    sc_e = sDqScale[Int32(g * 16 + hk * 2)]
                                    sc_o = sDqScale[Int32(g * 16 + hk * 2 + 1)]
                                    v_e = rA16[hk * 2] * sc_e
                                    v_o = rA16[hk * 2 + 1] * sc_o
                                    p_e = shfl_bfly_f32(v_e, Int32(1))
                                    p_o = shfl_bfly_f32(v_o, Int32(1))
                                    lo_v = p_o if is_odd else v_e
                                    hi_v = v_o if is_odd else p_e
                                    h_wr_e = Int32(g * 16 + hk * 2) + (tidx & Int32(1))
                                    st_shared_u32(
                                        sEpi_u32 + Uint32(h_wr_e * Int32(272) + d_pair * Int32(4)),
                                        pack_bf16x2(lo_v, hi_v),
                                    )
                            wg0_bar.arrive_and_wait()
                            for ih in cutlass.range_constexpr(8):
                                hh = ih * Int32(8) + h_b_n
                                if hh < num_heads:
                                    u0, u1, u2, u3 = ld_shared_v4_u32(
                                        sEpi_u32 + Uint32(hh * Int32(272) + c_v4_n * Int32(16))
                                    )
                                    st_global_cs_v4_u32(
                                        dq_tok_base
                                        + Int64(hh) * dq_stride_h * Int64(2)
                                        + Int64(s * 128 + c_v4_n * 8) * Int64(2),
                                        u0,
                                        u1,
                                        u2,
                                        u3,
                                    )
                            wg0_bar.arrive_and_wait()

                tmem_free_bar.arrive_and_wait()

            # ====================================================================
            # WG1 + WG2 (warps 4..11): Pre-scaled packed f32x2 + red.v4.f32 dKV
            # ====================================================================
            elif warp_idx < Int32(12):
                cute.arch.setmaxregister_decrease(self.regs_wg12)
                tmem.wait_for_alloc()
                tmem_base = tmem.retrieve_ptr(self.acc_dtype)

                tidx_red = tidx - Int32(128)
                dp_idx = tidx_red & Int32(127)
                wg_red = tidx_red >> Int32(7)

                acc128_l = mma128_mm_a.make_fragment_C(mma128_mm_a.partition_shape_C((128, 64))).layout
                tDKV_A = cute.make_tensor(tmem_base + 320, acc128_l)[((None, None), 0, 0)]
                tDKV_B = cute.make_tensor(tmem_base + 384, acc128_l)[((None, None), 0, 0)]

                ld_dkv_atom = cute.make_copy_atom(
                    tcgen05.copy.Ld16x256bOp(tcgen05.copy.Repetition(4)), Float32
                )
                tiled_t2r_128 = tcgen05.make_tmem_copy(ld_dkv_atom, tDKV_A)
                thr_t2r_128 = tiled_t2r_128.get_slice(dp_idx)
                tTR_c128_full = thr_t2r_128.partition_D(cute.make_identity_tensor((128, 64)))
                tTR_tA_full = thr_t2r_128.partition_S(tDKV_A)
                tTR_tB_full = thr_t2r_128.partition_S(tDKV_B)

                def _split2(t: cute.Tensor, wg_i: Int32) -> cute.Tensor:
                    p = cute.composition(
                        t, cute.make_layout((t.shape[0], t.shape[1], (cute.size(t, mode=[2]) // 2, 2)))
                    )
                    return p[None, None, (None, wg_i)]

                tTR_c128 = _split2(tTR_c128_full, wg_red)
                tTR_tA = _split2(tTR_tA_full, wg_red)
                tTR_tB = _split2(tTR_tB_full, wg_red)

                r0 = cute.make_rmem_tensor(tTR_c128.shape, Float32)
                r1 = cute.make_rmem_tensor(tTR_c128.shape, Float32)
                rTopk = cute.make_rmem_tensor((8,), Int32)

                dkv_base_ptr = mDKVAcc.iterator
                lane_off4 = Int64((dp_idx >> Int32(2)) * Int32(4))
                need_dkv = (grad_mask & Int32(2)) != Int32(0)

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
                        cute.arch.mbarrier_wait(mb_dkv01_full, st_p)
                        sc = sDkvScale[st_p]
                        if need_dkv:
                            cute.copy(tiled_t2r_128, tTR_tA, r0)
                            cute.copy(tiled_t2r_128, tTR_tB, r1)
                            cute.arch.fence_view_async_tmem_load()
                        cute.arch.sync_warp()
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive(mb_dkv01_empty)

                        if need_dkv:
                            sc2 = (sc, sc)
                            for k2 in cutlass.range_constexpr(16):
                                r0[k2 * 2], r0[k2 * 2 + 1] = cute.arch.mul_packed_f32x2(
                                    (r0[k2 * 2], r0[k2 * 2 + 1]), sc2
                                )
                                r1[k2 * 2], r1[k2 * 2 + 1] = cute.arch.mul_packed_f32x2(
                                    (r1[k2 * 2], r1[k2 * 2 + 1]), sc2
                                )
                            for i in cutlass.range_constexpr(8):
                                kv_row = rTopk[i]
                                if kv_row >= Int32(0):
                                    cb = i * 2 - (i & 1)
                                    f0 = cute.make_rmem_tensor((4,), Float32)
                                    f0[0], f0[1], f0[2], f0[3] = (
                                        r0[cb], r0[cb + 2], r0[cb + 16], r0[cb + 18]
                                    )
                                    f1 = cute.make_rmem_tensor((4,), Float32)
                                    f1[0], f1[1], f1[2], f1[3] = (
                                        r1[cb], r1[cb + 2], r1[cb + 16], r1[cb + 18]
                                    )
                                    row_ptr = dkv_base_ptr + Int64(kv_row) * Int64(512)
                                    cute.arch.red(
                                        row_ptr + lane_off4,
                                        f0.load(),
                                        op="add",
                                        dtype=Float32,
                                        sem="relaxed",
                                        scope="gpu",
                                    )
                                    cute.arch.red(
                                        row_ptr + Int64(128) + lane_off4,
                                        f1.load(),
                                        op="add",
                                        dtype=Float32,
                                        sem="relaxed",
                                        scope="gpu",
                                    )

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
                                r0[k2 * 2], r0[k2 * 2 + 1] = cute.arch.mul_packed_f32x2(
                                    (r0[k2 * 2], r0[k2 * 2 + 1]), sc2
                                )
                                r1[k2 * 2], r1[k2 * 2 + 1] = cute.arch.mul_packed_f32x2(
                                    (r1[k2 * 2], r1[k2 * 2 + 1]), sc2
                                )
                            for i in cutlass.range_constexpr(8):
                                kv_row = rTopk[i]
                                if kv_row >= Int32(0):
                                    cb = i * 2 - (i & 1)
                                    f2 = cute.make_rmem_tensor((4,), Float32)
                                    f2[0], f2[1], f2[2], f2[3] = (
                                        r0[cb], r0[cb + 2], r0[cb + 16], r0[cb + 18]
                                    )
                                    f3 = cute.make_rmem_tensor((4,), Float32)
                                    f3[0], f3[1], f3[2], f3[3] = (
                                        r1[cb], r1[cb + 2], r1[cb + 16], r1[cb + 18]
                                    )
                                    row_ptr = dkv_base_ptr + Int64(kv_row) * Int64(512)
                                    cute.arch.red(
                                        row_ptr + Int64(256) + lane_off4,
                                        f2.load(),
                                        op="add",
                                        dtype=Float32,
                                        sem="relaxed",
                                        scope="gpu",
                                    )
                                    cute.arch.red(
                                        row_ptr + Int64(384) + lane_off4,
                                        f3.load(),
                                        op="add",
                                        dtype=Float32,
                                        sem="relaxed",
                                        scope="gpu",
                                    )

                        step = step + Int32(1)
                        st3 = st3 + Int32(1)
                        if st3 == Int32(3):
                            st3 = Int32(0)
                            ph3 = ph3 ^ Int32(1)

                tmem_free_bar.arrive_and_wait()

            # ====================================================================
            # WG3 (warps 12..15): Warp 12 MMA + Warps 14..15 TMA gather4
            # ====================================================================
            else:
                cute.arch.setmaxregister_decrease(self.regs_wg3)

                if warp_idx == Int32(12):
                    tmem.wait_for_alloc()
                    tmem_base = tmem.retrieve_ptr(self.acc_dtype)

                    acc64_kk_l = mma64_kk_a.make_fragment_C(mma64_kk_a.partition_shape_C((64, 64))).layout
                    acc128_mk_l = mma128_mk_a.make_fragment_C(mma128_mk_a.partition_shape_C((128, 64))).layout
                    acc128_mm_l = mma128_mm_a.make_fragment_C(mma128_mm_a.partition_shape_C((128, 64))).layout

                    tDQ0 = cute.make_tensor(tmem_base + 0, acc128_mk_l)
                    tDQ1 = cute.make_tensor(tmem_base + 64, acc128_mk_l)
                    tDQ2 = cute.make_tensor(tmem_base + 128, acc128_mk_l)
                    tDQ3 = cute.make_tensor(tmem_base + 192, acc128_mk_l)
                    tS = cute.make_tensor(tmem_base + 256, acc64_kk_l)
                    tdP = cute.make_tensor(tmem_base + 256 + (16 << 16), acc64_kk_l)
                    tDKV_A = cute.make_tensor(tmem_base + 320, acc128_mm_l)
                    tDKV_B = cute.make_tensor(tmem_base + 384, acc128_mm_l)

                    thr64_kk = mma64_kk_a.get_slice(0)
                    thr128_mk = mma128_mk_a.get_slice(0)
                    thr128_mm = mma128_mm_a.get_slice(0)

                    l_64x512_k = cute.make_layout((64, (128, 4)), stride=(128, (1, 8192)))
                    l_64x64_k = cute.make_layout((64, 64), stride=(64, 1))
                    l_64x64_mn = cute.make_layout((64, 64), stride=(1, 64))
                    l_128x64_mn = cute.make_layout((128, 64), stride=(1, 128))

                    sQ_k = cute.make_tensor(cute.recast_ptr(sQ_ptr, sw128, dtype=Float8E4M3FN), l_64x512_k)
                    sdO_k = cute.make_tensor(cute.recast_ptr(sdO_ptr, sw128, dtype=Float8E4M3FN), l_64x512_k)

                    need_dq = (grad_mask & Int32(1)) != Int32(0)
                    need_dkv = (grad_mask & Int32(2)) != Int32(0)

                    cute.arch.mbarrier_wait(mb_topk_full + Int32(0), Int32(0))
                    has_next = sTileValid[0] != Int32(0)
                    cute.arch.sync_warp()
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive(mb_topk_empty + Int32(0))

                    if has_next:
                        cute.arch.mbarrier_wait(mb_kv_full + Int32(0), Int32(0))
                        sKV0_k = cute.make_tensor(
                            cute.recast_ptr(sKV_ptr, sw128, dtype=Float8E4M3FN), l_64x512_k
                        )
                        self._gemm_16k_zero(mma64_kk_z, mma64_kk_a, thr64_kk, tS, sQ_k, sKV0_k)
                        self._gemm_16k_zero(mma64_kk_z, mma64_kk_a, thr64_kk, tdP, sdO_k, sKV0_k)
                        with cute.arch.elect_one():
                            tcgen05.commit(mb_sdp_full)

                    cur_step = Int32(0)
                    cur_st3 = Int32(0)
                    pref_st3 = Int32(1)
                    pref_ph3 = Int32(0)

                    while has_next:
                        if cur_step > Int32(0):
                            prev_p = (cur_step - Int32(1)) & Int32(1)
                            cute.arch.mbarrier_wait(mb_dkv01_empty, prev_p)
                            if need_dkv:
                                sP_prev = cute.make_tensor(
                                    cute.recast_ptr(sP_ptr + prev_p * 4096, sw64, dtype=Float8E4M3FN),
                                    l_64x64_mn,
                                )
                                sdS_dk_prev = cute.make_tensor(
                                    cute.recast_ptr(sdS_dk_ptr + prev_p * 4096, sw64, dtype=Float8E4M3FN),
                                    l_64x64_mn,
                                )
                                self._gemm_2k_zero(
                                    mma128_mm_z, mma128_mm_a, thr128_mm, tDKV_A,
                                    cute.make_tensor(cute.recast_ptr(sdO_ptr + 2 * 8192, sw128, dtype=Float8E4M3FN), l_128x64_mn),
                                    sP_prev,
                                )
                                self._gemm_2k_acc(
                                    mma128_mm_a, thr128_mm, tDKV_A,
                                    cute.make_tensor(cute.recast_ptr(sQ_ptr + 2 * 8192, sw128, dtype=Float8E4M3FN), l_128x64_mn),
                                    sdS_dk_prev,
                                )
                                self._gemm_2k_zero(
                                    mma128_mm_z, mma128_mm_a, thr128_mm, tDKV_B,
                                    cute.make_tensor(cute.recast_ptr(sdO_ptr + 3 * 8192, sw128, dtype=Float8E4M3FN), l_128x64_mn),
                                    sP_prev,
                                )
                                self._gemm_2k_acc(
                                    mma128_mm_a, thr128_mm, tDKV_B,
                                    cute.make_tensor(cute.recast_ptr(sQ_ptr + 3 * 8192, sw128, dtype=Float8E4M3FN), l_128x64_mn),
                                    sdS_dk_prev,
                                )
                            with cute.arch.elect_one():
                                tcgen05.commit(mb_p_ds_empty + prev_p)
                                tcgen05.commit(mb_dkv23_full)

                        cute.arch.mbarrier_wait(mb_topk_full + pref_st3, pref_ph3)
                        next_valid = sTileValid[pref_st3] != Int32(0)
                        cute.arch.sync_warp()
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive(mb_topk_empty + pref_st3)

                        if next_valid:
                            cute.arch.mbarrier_wait(mb_kv_full + pref_st3, pref_ph3)
                            kv_nxt = sKV_ptr + pref_st3 * 32768
                            sKV_nxt_k = cute.make_tensor(
                                cute.recast_ptr(kv_nxt, sw128, dtype=Float8E4M3FN), l_64x512_k
                            )
                            cute.arch.mbarrier_wait(mb_sdp_empty, cur_step & Int32(1))
                            self._gemm_16k_zero(mma64_kk_z, mma64_kk_a, thr64_kk, tS, sQ_k, sKV_nxt_k)
                            self._gemm_16k_zero(mma64_kk_z, mma64_kk_a, thr64_kk, tdP, sdO_k, sKV_nxt_k)
                            with cute.arch.elect_one():
                                tcgen05.commit(mb_sdp_full)

                            pref_st3 = pref_st3 + Int32(1)
                            if pref_st3 == Int32(3):
                                pref_st3 = Int32(0)
                                pref_ph3 = pref_ph3 ^ Int32(1)

                        st_p = cur_step & Int32(1)
                        cute.arch.mbarrier_wait(
                            mb_p_ds_full + st_p, (cur_step >> Int32(1)) & Int32(1)
                        )
                        kv_cur = sKV_ptr + cur_st3 * 32768
                        is_first_dq = cur_step == Int32(0)

                        if need_dq:
                            sdS_dq_cur = cute.make_tensor(
                                cute.recast_ptr(sdS_dq_ptr + st_p * 4096, sw64, dtype=Float8E4M3FN),
                                l_64x64_k,
                            )
                            self._gemm_2k_cond(
                                mma128_mk_z, mma128_mk_a, thr128_mk, tDQ0,
                                cute.make_tensor(cute.recast_ptr(kv_cur + 0 * 8192, sw128, dtype=Float8E4M3FN), l_128x64_mn),
                                sdS_dq_cur, is_first_dq,
                            )
                            self._gemm_2k_cond(
                                mma128_mk_z, mma128_mk_a, thr128_mk, tDQ1,
                                cute.make_tensor(cute.recast_ptr(kv_cur + 1 * 8192, sw128, dtype=Float8E4M3FN), l_128x64_mn),
                                sdS_dq_cur, is_first_dq,
                            )
                            self._gemm_2k_cond(
                                mma128_mk_z, mma128_mk_a, thr128_mk, tDQ2,
                                cute.make_tensor(cute.recast_ptr(kv_cur + 2 * 8192, sw128, dtype=Float8E4M3FN), l_128x64_mn),
                                sdS_dq_cur, is_first_dq,
                            )
                            self._gemm_2k_cond(
                                mma128_mk_z, mma128_mk_a, thr128_mk, tDQ3,
                                cute.make_tensor(cute.recast_ptr(kv_cur + 3 * 8192, sw128, dtype=Float8E4M3FN), l_128x64_mn),
                                sdS_dq_cur, is_first_dq,
                            )
                        with cute.arch.elect_one():
                            tcgen05.commit(mb_kv_empty + cur_st3)
                            tcgen05.commit(mb_dq_step_done)

                        if cur_step > Int32(0):
                            cute.arch.mbarrier_wait(mb_dkv23_empty, (cur_step - Int32(1)) & Int32(1))
                        if need_dkv:
                            sP_cur = cute.make_tensor(
                                cute.recast_ptr(sP_ptr + st_p * 4096, sw64, dtype=Float8E4M3FN),
                                l_64x64_mn,
                            )
                            sdS_dk_cur = cute.make_tensor(
                                cute.recast_ptr(sdS_dk_ptr + st_p * 4096, sw64, dtype=Float8E4M3FN),
                                l_64x64_mn,
                            )
                            self._gemm_2k_zero(
                                mma128_mm_z, mma128_mm_a, thr128_mm, tDKV_A,
                                cute.make_tensor(cute.recast_ptr(sdO_ptr + 0 * 8192, sw128, dtype=Float8E4M3FN), l_128x64_mn),
                                sP_cur,
                            )
                            self._gemm_2k_acc(
                                mma128_mm_a, thr128_mm, tDKV_A,
                                cute.make_tensor(cute.recast_ptr(sQ_ptr + 0 * 8192, sw128, dtype=Float8E4M3FN), l_128x64_mn),
                                sdS_dk_cur,
                            )
                            self._gemm_2k_zero(
                                mma128_mm_z, mma128_mm_a, thr128_mm, tDKV_B,
                                cute.make_tensor(cute.recast_ptr(sdO_ptr + 1 * 8192, sw128, dtype=Float8E4M3FN), l_128x64_mn),
                                sP_cur,
                            )
                            self._gemm_2k_acc(
                                mma128_mm_a, thr128_mm, tDKV_B,
                                cute.make_tensor(cute.recast_ptr(sQ_ptr + 1 * 8192, sw128, dtype=Float8E4M3FN), l_128x64_mn),
                                sdS_dk_cur,
                            )
                        with cute.arch.elect_one():
                            tcgen05.commit(mb_dkv01_full)

                        has_next = next_valid
                        cur_step = cur_step + Int32(1)
                        cur_st3 = cur_st3 + Int32(1)
                        if cur_st3 == Int32(3):
                            cur_st3 = Int32(0)

                    if cur_step > Int32(0):
                        last_p = (cur_step - Int32(1)) & Int32(1)
                        cute.arch.mbarrier_wait(mb_dkv01_empty, last_p)
                        if need_dkv:
                            sP_last = cute.make_tensor(
                                cute.recast_ptr(sP_ptr + last_p * 4096, sw64, dtype=Float8E4M3FN),
                                l_64x64_mn,
                            )
                            sdS_dk_last = cute.make_tensor(
                                cute.recast_ptr(sdS_dk_ptr + last_p * 4096, sw64, dtype=Float8E4M3FN),
                                l_64x64_mn,
                            )
                            self._gemm_2k_zero(
                                mma128_mm_z, mma128_mm_a, thr128_mm, tDKV_A,
                                cute.make_tensor(cute.recast_ptr(sdO_ptr + 2 * 8192, sw128, dtype=Float8E4M3FN), l_128x64_mn),
                                sP_last,
                            )
                            self._gemm_2k_acc(
                                mma128_mm_a, thr128_mm, tDKV_A,
                                cute.make_tensor(cute.recast_ptr(sQ_ptr + 2 * 8192, sw128, dtype=Float8E4M3FN), l_128x64_mn),
                                sdS_dk_last,
                            )
                            self._gemm_2k_zero(
                                mma128_mm_z, mma128_mm_a, thr128_mm, tDKV_B,
                                cute.make_tensor(cute.recast_ptr(sdO_ptr + 3 * 8192, sw128, dtype=Float8E4M3FN), l_128x64_mn),
                                sP_last,
                            )
                            self._gemm_2k_acc(
                                mma128_mm_a, thr128_mm, tDKV_B,
                                cute.make_tensor(cute.recast_ptr(sQ_ptr + 3 * 8192, sw128, dtype=Float8E4M3FN), l_128x64_mn),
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
                            my_sk = (
                                ld_global_f32(sk_base + Int64(my_row) * Int64(4))
                                if my_row >= Int32(0)
                                else Float32(0.0)
                            )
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
                                cute.arch.mbarrier_arrive_and_expect_tx(
                                    mb_kv_full + st3, (64 * 512) // 2
                                )
                            kv_stage = sKV_ptr + st3 * 32768
                            for gl in cutlass.range_constexpr(8):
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
                                            kv_stage + k_sub * 8192 + g4 * 512,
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


# ============================================================================
# 6. AOT Compilation & Launch Dispatch for CSA2 Sparse MQA Forward & Backward
# ============================================================================


def _get_sparse_mqa_cute_kernel(kv_mode: int, split_kv: bool, half_heads: bool = False) -> Any:
    key = ("dsv41_sparse_mqa_sm100_v1", int(kv_mode), bool(split_kv), bool(half_heads))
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
            fake_kv = lambda: cute.runtime.make_fake_tensor(
                cutlass.BFloat16,
                (cute.sym_int64(), DSV41_MQA_HEAD_DIM),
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
            s_f32_1d = cute.runtime.make_fake_tensor(
                Float32,
                (cute.sym_int64(),),
                (1,),
                assumed_align=4,
            )
            s_f32_2d = cute.runtime.make_fake_tensor(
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
                _Dsv41SparseMqaSm100(
                    kv_mode=kv_mode, split_kv=split_kv, half_heads=half_heads
                ),
                s_bf16_3d(),
                fake_kv(),
                fake_kv(),
                s_f32_1d,
                s_i32_2d(),
                s_i32_1d(),
                s_i32_1d(),
                s_i32_2d(),
                s_i32_1d(),
                s_i32_1d(),
                s_i32_2d(),
                s_i32_1d(),
                s_bf16_3d(),
                s_f32_2d,
                s_f32_3d(),
                s_f32_3d(),
                Int32(0),
                Int32(0),
                Int32(0),
                Int32(64),
                Int32(64),
                Int32(1),
                Int32(16),
                Int32(4),
                Int32(16),
                Int32(1),
                Int32(128),
                Int32(7),
                Int32(128),
                Int32(1),
                Int32(128),
                Int32(0),
                Int32(0),
                Int32(0),
                Int32(0),
                Int32(0),
                Int32(1),
                Float32(0.0),
                Int64(0),
                Int64(512),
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
            cuda_arch="sm_100a",
            enable_tvm_ffi=True,
            build_fn=_build,
        )
        cache[key] = fn
        return fn


def _get_sparse_mqa_merge_cute_kernel() -> Any:
    key = ("dsv41_sparse_mqa_merge_sm100_v1",)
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
            fake_sink = cute.runtime.make_fake_tensor(
                Float32,
                (cute.sym_int64(),),
                (1,),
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
                _Dsv41SparseMqaMergeSm100(),
                fake_part_o,
                fake_part_lse,
                fake_sink,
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
            cuda_arch="sm_100a",
            enable_tvm_ffi=True,
            build_fn=_build,
        )
        cache[key] = fn
        return fn


def _get_sparse_mqa_bwd_cute_kernel() -> Any:
    key = ("dsv41_sparse_mqa_bwd_fp8_sm100_v1",)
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
                (cute.sym_int64(), DSV41_MQA_HEAD_DIM),
                (cute.sym_int64(), 1),
                assumed_align=16,
            )
            fake_f32_1d = lambda: cute.runtime.make_fake_tensor(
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
                (cute.sym_int64(), DSV41_MQA_HEAD_DIM),
                (cute.sym_int64(), 1),
                assumed_align=16,
            )
            stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
            return cute.compile(
                _Dsv41SparseMqaBwdSm100(),
                s_bf16_3d(),
                fake_kv8,
                fake_f32_1d(),
                s_bf16_3d(),
                s_bf16_3d(),
                fake_f32_1d(),
                fake_f32_2d,
                fake_i32_2d,
                fake_i32_1d(),
                fake_i32_1d(),
                s_bf16_3d(),
                fake_dkv_acc,
                fake_f32_1d(),
                Int32(1),
                Int32(1),
                Int32(64),
                Int32(64),
                Int32(1),
                Int32(0),
                Int32(0),
                Int32(0),
                Int32(7),
                Float32(0.0),
                Float32(0.0),
                Int64(0),
                Int64(512),
                Int64(0),
                Int64(512),
                Int64(0),
                Int64(512),
                Int64(0),
                Int64(1),
                Int64(0),
                Int64(0),
                Int64(512),
                stream,
                options=_CUTE_COMPILE_OPTS,
            )

        fn = load_or_compile_cute_aot(
            key_parts=key,
            source_files=_AOT_SOURCES,
            compile_options=_CUTE_COMPILE_OPTS,
            cuda_arch="sm_100a",
            enable_tvm_ffi=True,
            build_fn=_build,
        )
        cache[key] = fn
        return fn


def _get_sm100_dummy_tensors(
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return placeholder tensors for unused metadata/KV slots (CUDA Graph safe)."""
    dev_idx = int(device.index if device.index is not None else torch.cuda.current_device())
    key = ("_dsv41_dummies", dev_idx)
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
            torch.empty((1, DSV41_MQA_HEAD_DIM), device=device, dtype=torch.bfloat16),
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
            torch.empty((1, DSV41_MQA_HEAD_DIM), device=device, dtype=torch.bfloat16),
        )
        cache[key] = val
        return val


def _select_block_h(num_heads: int) -> int:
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
    max_waves = 2 if num_heads <= 32 else 1
    if t_q * num_regions > max_waves * n_sm:
        return False
    workspace_bytes = num_regions * t_q * num_heads * DSV41_MQA_HEAD_DIM * 4
    return workspace_bytes <= _SPLIT_KV_MAX_WORKSPACE_BYTES


def _flatten_paged_cache_2d(
    cache_3d: torch.Tensor,
    block_size: int,
) -> tuple[torch.Tensor, int, int]:
    """Return ``(kv_2d, block_stride_tokens, total_kv_rows)`` with 16B alignment."""
    if (
        cache_3d.stride(2) == 1
        and cache_3d.stride(1) == DSV41_MQA_HEAD_DIM
        and (cache_3d.stride(0) % DSV41_MQA_HEAD_DIM == 0)
        and (cache_3d.data_ptr() % 16 == 0)
    ):
        block_stride_tokens = int(cache_3d.stride(0)) // DSV41_MQA_HEAD_DIM
        num_blocks = int(cache_3d.shape[0])
        if block_stride_tokens == block_size:
            kv_2d = cache_3d.view(num_blocks * block_size, DSV41_MQA_HEAD_DIM)
        else:
            kv_2d = torch.as_strided(
                cache_3d,
                (num_blocks * block_stride_tokens, DSV41_MQA_HEAD_DIM),
                (DSV41_MQA_HEAD_DIM, 1),
            )
        return kv_2d, block_stride_tokens, num_blocks * block_stride_tokens
    cache_c = cache_3d.clone(memory_format=torch.contiguous_format)
    total_rows = int(cache_c.shape[0]) * block_size
    return cache_c.view(total_rows, DSV41_MQA_HEAD_DIM), block_size, total_rows


def _pow2_shift(value: int) -> int:
    return value.bit_length() - 1 if (value > 0 and (value & (value - 1)) == 0) else -1


def _validate_sparse_mqa_q_sink_topk(
    q: torch.Tensor,
    attn_sink: torch.Tensor,
    topk_idxs: torch.Tensor,
    *,
    fn_name: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int, int, tuple[int, ...], int]:
    """Validate and normalize ``q``, ``attn_sink``, ``topk_idxs`` (accepting 3D or 4D)."""
    if not q.is_cuda or not attn_sink.is_cuda or not topk_idxs.is_cuda:
        raise ValueError(f"{fn_name} requires CUDA tensors")
    if not (q.device == attn_sink.device == topk_idxs.device):
        raise ValueError(f"{fn_name} inputs must share the same CUDA device")
    if q.dtype != torch.bfloat16:
        raise ValueError(f"{fn_name} requires BF16 q, got {q.dtype}")
    if attn_sink.ndim != 1:
        raise ValueError(f"{fn_name} requires 1D attn_sink [H], got {tuple(attn_sink.shape)}")

    if q.ndim == 4:
        bsz, seqlen, num_heads, head_dim = (
            int(q.shape[0]),
            int(q.shape[1]),
            int(q.shape[2]),
            int(q.shape[3]),
        )
        if topk_idxs.ndim != 3 or tuple(topk_idxs.shape[:2]) != (bsz, seqlen):
            raise ValueError(
                f"{fn_name}: 4D q {tuple(q.shape)} requires 3D topk_idxs [{bsz}, {seqlen}, K], "
                f"got {tuple(topk_idxs.shape)}"
            )
        lead_shape = (bsz, seqlen)
        batch_s_q = seqlen if bsz > 1 else 0
        q_3d = q.reshape(bsz * seqlen, num_heads, head_dim)
        tk_2d = topk_idxs.reshape(bsz * seqlen, int(topk_idxs.shape[2]))
    elif q.ndim == 3:
        t_q, num_heads, head_dim = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
        if topk_idxs.ndim != 2 or int(topk_idxs.shape[0]) != t_q:
            raise ValueError(
                f"{fn_name}: 3D q {tuple(q.shape)} requires 2D topk_idxs [{t_q}, K], "
                f"got {tuple(topk_idxs.shape)}"
            )
        lead_shape = (t_q,)
        batch_s_q = 0
        q_3d = q
        tk_2d = topk_idxs
    else:
        raise ValueError(
            f"{fn_name} requires q shaped [B, S, H, 512] or [T, H, 512], got {tuple(q.shape)}"
        )

    if head_dim != DSV41_MQA_HEAD_DIM:
        raise ValueError(f"{fn_name} requires head_dim={DSV41_MQA_HEAD_DIM}, got {head_dim}")
    if int(attn_sink.shape[0]) != num_heads:
        raise ValueError(
            f"{fn_name} attn_sink shape {tuple(attn_sink.shape)} != num_heads={num_heads}"
        )

    sink_f32 = (
        attn_sink
        if (attn_sink.dtype == torch.float32 and attn_sink.is_contiguous())
        else attn_sink.to(torch.float32).contiguous()
    )
    if tk_2d.dtype == torch.int32:
        tk_i32 = tk_2d
    elif tk_2d.dtype == torch.int64:
        tk_i32 = tk_2d.to(torch.int32)
    else:
        raise ValueError(f"{fn_name} topk_idxs must be int32 or int64, got {tk_2d.dtype}")

    return (
        q_3d,
        sink_f32,
        tk_i32,
        int(q_3d.shape[0]),
        num_heads,
        int(tk_i32.shape[1]),
        lead_shape,
        batch_s_q,
    )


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


def _launch_sparse_mqa_core(
    *,
    q_3d: torch.Tensor,
    kv_tensor: torch.Tensor,
    win_kv_tensor: torch.Tensor | None,
    sink_f32: torch.Tensor,
    topk_i32: torch.Tensor,
    sm_scale: float,
    t_q: int,
    t_kv: int,
    t_win_kv: int,
    num_heads: int,
    k_top: int,
    kv_mode: int,
    has_varlen: bool,
    paged_mode: int,
    doc_k_start: torch.Tensor,
    doc_k_len: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    req_id: torch.Tensor,
    block_size: int,
    max_blocks: int,
    win_block_table: torch.Tensor,
    win_seq_lens: torch.Tensor,
    win_block_size: int,
    win_max_blocks: int,
    win_k_slots: int,
    win_idx_offset: int,
    batch_s_q: int,
    batch_s_kv: int,
    return_lse: bool,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    device = q_3d.device
    out = torch.empty((t_q, num_heads, DSV41_MQA_HEAD_DIM), device=device, dtype=torch.bfloat16)
    lse = torch.empty((t_q, num_heads), device=device, dtype=torch.float32) if return_lse else None

    if t_q == 0 or num_heads == 0:
        return (out, lse) if return_lse else out

    is_paged = kv_mode >= 1
    is_dual = kv_mode == 2
    empty_kv = (
        k_top == 0
        or (not is_dual and (t_kv == 0 or (is_paged and (max_blocks == 0 or int(block_table.shape[0]) == 0))))
        or (is_dual and t_kv == 0 and t_win_kv == 0)
    )
    if empty_kv:
        out.zero_()
        if lse is not None:
            lse.copy_((sink_f32 * _LOG2E).unsqueeze(0).expand(t_q, num_heads))
        return (out, lse) if return_lse else out

    scale_log2 = float(sm_scale) * _LOG2E
    num_regions = triton.cdiv(k_top, DSV41_MQA_REGION_SIZE)

    if _HAS_SM100_CUTE and is_sm100(device) and num_heads <= DSV41_MQA_NUM_HEADS:
        dummy_i1, dummy_i2, dummy_f2, dummy_f3, dummy_kv2d = _get_sm100_dummy_tensors(device)
        q_buf = (
            q_3d
            if (
                q_3d.stride(2) == 1
                and q_3d.data_ptr() % 16 == 0
                and q_3d.stride(1) % 8 == 0
                and q_3d.stride(0) % 8 == 0
            )
            else q_3d.clone(memory_format=torch.contiguous_format)
        )
        tk_buf = topk_i32 if topk_i32.stride(1) == 1 else topk_i32.contiguous()

        if is_paged:
            if t_kv > 0:
                kv_2d, block_stride_tokens, t_kv_rows = _flatten_paged_cache_2d(kv_tensor, block_size)
            else:
                kv_2d, block_stride_tokens, t_kv_rows = dummy_kv2d, block_size, 0
            bt_buf = block_table if (block_table.numel() > 0 and block_table.stride(1) == 1) else (
                block_table.contiguous() if block_table.numel() > 0 else dummy_i2
            )
            sl_buf = seq_lens if (seq_lens.numel() > 0 and seq_lens.stride(0) == 1) else dummy_i1
            req_buf = req_id if (paged_mode == 2 and req_id.numel() > 0 and req_id.stride(0) == 1) else dummy_i1
            dkl_buf = doc_k_len if (paged_mode == 2 and doc_k_len.numel() > 0 and doc_k_len.stride(0) == 1) else dummy_i1
            dks_buf = dummy_i1
            if is_dual and win_kv_tensor is not None and t_win_kv > 0:
                win_kv_2d, win_blk_stride_toks, t_win_rows = _flatten_paged_cache_2d(
                    win_kv_tensor, win_block_size
                )
                wbt_buf = (
                    win_block_table
                    if (win_block_table.numel() > 0 and win_block_table.stride(1) == 1)
                    else (win_block_table.contiguous() if win_block_table.numel() > 0 else dummy_i2)
                )
                wsl_buf = (
                    win_seq_lens
                    if (win_seq_lens.numel() > 0 and win_seq_lens.stride(0) == 1)
                    else dummy_i1
                )
            else:
                win_kv_2d, win_blk_stride_toks, t_win_rows = dummy_kv2d, 1, 0
                wbt_buf = dummy_i2
                wsl_buf = dummy_i1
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
            dks_buf = (
                doc_k_start
                if (has_varlen and doc_k_start.numel() > 0 and doc_k_start.stride(0) == 1)
                else dummy_i1
            )
            dkl_buf = (
                doc_k_len
                if (has_varlen and doc_k_len.numel() > 0 and doc_k_len.stride(0) == 1)
                else dummy_i1
            )
            win_kv_2d, win_blk_stride_toks, t_win_rows = dummy_kv2d, 1, 0
            wbt_buf = dummy_i2
            wsl_buf = dummy_i1

        lse_buf = lse if lse is not None else dummy_f2
        lse_st_t = int(lse.stride(0)) if lse is not None else 0
        lse_st_h = int(lse.stride(1)) if lse is not None else 1

        use_split_kv = _should_use_split_kv(t_q, num_heads, num_regions, device)
        use_half_heads = num_heads <= 32
        block_shift = _pow2_shift(block_size)
        win_block_shift = _pow2_shift(win_block_size)

        with torch.cuda.device(device):
            if use_split_kv:
                part_o = torch.empty(
                    (num_regions * t_q, num_heads, DSV41_MQA_HEAD_DIM),
                    device=device,
                    dtype=torch.float32,
                )
                part_lse = torch.empty(
                    (num_regions, t_q, num_heads),
                    device=device,
                    dtype=torch.float32,
                )
                fn = _get_sparse_mqa_cute_kernel(kv_mode, True, half_heads=use_half_heads)
                fn(
                    q_buf,
                    kv_2d,
                    win_kv_2d,
                    sink_f32,
                    tk_buf,
                    dks_buf,
                    dkl_buf,
                    bt_buf,
                    sl_buf,
                    req_buf,
                    wbt_buf,
                    wsl_buf,
                    out,
                    lse_buf,
                    part_o,
                    part_lse,
                    int(t_q),
                    int(t_kv_rows),
                    int(t_win_rows),
                    int(num_heads),
                    int(k_top),
                    int(num_regions),
                    int(block_size),
                    int(block_shift),
                    int(block_stride_tokens),
                    int(max_blocks),
                    int(win_block_size),
                    int(win_block_shift),
                    int(win_blk_stride_toks),
                    int(win_max_blocks),
                    int(win_k_slots),
                    int(win_idx_offset),
                    int(batch_s_q),
                    int(batch_s_kv),
                    1 if has_varlen else 0,
                    int(paged_mode),
                    1 if return_lse else 0,
                    scale_log2,
                    int(q_buf.stride(0)),
                    int(q_buf.stride(1)),
                    int(out.stride(0)),
                    int(out.stride(1)),
                    lse_st_t,
                    lse_st_h,
                    int(t_q),
                    int(num_regions),
                )
                mfn = _get_sparse_mqa_merge_cute_kernel()
                mfn(
                    part_o,
                    part_lse,
                    sink_f32,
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
                fn = _get_sparse_mqa_cute_kernel(kv_mode, False, half_heads=use_half_heads)
                fn(
                    q_buf,
                    kv_2d,
                    win_kv_2d,
                    sink_f32,
                    tk_buf,
                    dks_buf,
                    dkl_buf,
                    bt_buf,
                    sl_buf,
                    req_buf,
                    wbt_buf,
                    wsl_buf,
                    out,
                    lse_buf,
                    dummy_f3,
                    dummy_f3,
                    int(t_q),
                    int(t_kv_rows),
                    int(t_win_rows),
                    int(num_heads),
                    int(k_top),
                    int(num_regions),
                    int(block_size),
                    int(block_shift),
                    int(block_stride_tokens),
                    int(max_blocks),
                    int(win_block_size),
                    int(win_block_shift),
                    int(win_blk_stride_toks),
                    int(win_max_blocks),
                    int(win_k_slots),
                    int(win_idx_offset),
                    int(batch_s_q),
                    int(batch_s_kv),
                    1 if has_varlen else 0,
                    int(paged_mode),
                    1 if return_lse else 0,
                    scale_log2,
                    int(q_buf.stride(0)),
                    int(q_buf.stride(1)),
                    int(out.stride(0)),
                    int(out.stride(1)),
                    lse_st_t,
                    lse_st_h,
                    int(t_q),
                    1,
                )
        if return_lse:
            assert lse is not None
            return out, lse
        return out

    # Non-SM100 or H > 64 Triton fallback (matching R_SPARSE=128 + sink contract).
    q_buf = q_3d if q_3d.stride(2) == 1 else q_3d.contiguous()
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

    if is_dual and win_kv_tensor is not None:
        wkv_buf = win_kv_tensor if win_kv_tensor.stride(2) == 1 else win_kv_tensor.contiguous()
        s_w_blk, s_w_tok, s_w_d = wkv_buf.stride(0), wkv_buf.stride(1), wkv_buf.stride(2)
        s_wbt_b, s_wbt_k = win_block_table.stride(0), win_block_table.stride(1)
    else:
        wkv_buf = kv_buf
        s_w_blk, s_w_tok, s_w_d = 0, 0, 1
        s_wbt_b, s_wbt_k = 0, 1

    lse_buf = (
        lse if lse is not None else get_dummy_out_buf(device, torch.float32).view(1, 1)
    )
    s_lse_t = lse.stride(0) if lse is not None else 0
    s_lse_h = lse.stride(1) if lse is not None else 1
    block_h = _select_block_h(num_heads)
    num_hg = triton.cdiv(num_heads, block_h)

    with torch.cuda.device(device):
        _dsv41_sparse_mqa_triton_virtual_kernel[(t_q, num_hg)](
            q_buf,
            kv_buf,
            sink_f32,
            tk_buf,
            doc_k_start,
            doc_k_len,
            block_table,
            seq_lens,
            req_id,
            wkv_buf,
            win_block_table,
            win_seq_lens,
            out,
            lse_buf,
            t_q,
            t_kv,
            t_win_kv,
            k_top,
            num_regions,
            block_size,
            max_blocks,
            win_block_size,
            win_max_blocks,
            win_k_slots,
            win_idx_offset,
            batch_s_q,
            batch_s_kv,
            scale_log2,
            q_buf.stride(0),
            q_buf.stride(1),
            q_buf.stride(2),
            s_kv_t,
            s_kv_d,
            s_c_blk,
            s_c_tok,
            s_c_d,
            s_w_blk,
            s_w_tok,
            s_w_d,
            tk_buf.stride(0),
            tk_buf.stride(1),
            s_bt_b,
            s_bt_k,
            s_wbt_b,
            s_wbt_k,
            out.stride(0),
            out.stride(1),
            out.stride(2),
            s_lse_t,
            s_lse_h,
            H_Q=num_heads,
            BLOCK_H=block_h,
            IS_PAGED=is_paged,
            IS_DUAL=is_dual,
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


def dsv41_sparse_mqa_forward_contiguous(
    q: torch.Tensor,
    kv: torch.Tensor,
    attn_sink: torch.Tensor,
    topk_idxs: torch.Tensor,
    sm_scale: float | None = None,
    cu_seqlens_q: torch.Tensor | None = None,
    cu_seqlens_k: torch.Tensor | None = None,
    *,
    return_lse: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """0-ULP contiguous / batched / packed-varlen CSA2 Sparse MQA forward (``P`` & ``F``).

    Args:
        q: ``[B, S_q, H, 512]`` or varlen ``[T_q, H, 512]`` BF16 queries
            (``H=64`` at ``TP=1``, ``H_local=8`` at ``TP=8``).
        kv: ``[B, S_kv, 512]`` (matching 4D ``q``) or ``[T_kv, 512]`` /
            ``[T_kv, 1, 512]`` (matching 3D ``q``) BF16 single-head MQA KV.
        attn_sink: ``[H]`` FP32 pre-scaled per-head attention sink logit.
        topk_idxs: ``[B, S_q, K_sel]`` or ``[T_q, K_sel]`` int32 KV indices
            (``-1`` masked out; arbitrary ``+1`` widths supported natively).
        sm_scale: Softmax scale (defaults to ``512 ** -0.5``).
        cu_seqlens_q: Optional ``[num_docs + 1]`` int32 query boundaries (3D varlen).
        cu_seqlens_k: Optional ``[num_docs + 1]`` int32 KV boundaries (3D varlen).
        return_lse: If True, returns ``(out, lse)`` where ``lse`` is FP32 base-2
            log-sum-exp (sink included) shaped ``[B, S_q, H]`` or ``[T_q, H]``.
    """
    q_3d, sink_f32, tk_i32, t_q, num_heads, k_top, lead_shape, batch_s_q = (
        _validate_sparse_mqa_q_sink_topk(
            q, attn_sink, topk_idxs, fn_name="dsv41_sparse_mqa_forward_contiguous"
        )
    )
    if not kv.is_cuda or kv.device != q_3d.device:
        raise ValueError("kv must be a CUDA tensor on the same device as q")
    if kv.dtype != torch.bfloat16:
        raise ValueError(f"kv must be BF16, got {kv.dtype}")

    if len(lead_shape) == 2:
        bsz = lead_shape[0]
        if kv.ndim != 3 or int(kv.shape[0]) != bsz or int(kv.shape[2]) != DSV41_MQA_HEAD_DIM:
            raise ValueError(
                f"4D q {tuple(q.shape)} requires 3D kv [{bsz}, S_kv, {DSV41_MQA_HEAD_DIM}], "
                f"got {tuple(kv.shape)}"
            )
        if cu_seqlens_q is not None or cu_seqlens_k is not None:
            raise ValueError("cu_seqlens_q/k are only supported with 3D varlen inputs")
        s_kv = int(kv.shape[1])
        kv_2d = kv.reshape(bsz * s_kv, DSV41_MQA_HEAD_DIM)
        batch_s_kv = s_kv if bsz > 1 else 0
    else:
        if kv.ndim == 3 and kv.shape[1] == 1:
            kv_2d = kv.squeeze(1)
        elif kv.ndim == 2:
            kv_2d = kv
        else:
            raise ValueError(
                f"3D q requires kv shaped [T_kv, {DSV41_MQA_HEAD_DIM}] or [T_kv, 1, {DSV41_MQA_HEAD_DIM}], "
                f"got {tuple(kv.shape)}"
            )
        if int(kv_2d.shape[1]) != DSV41_MQA_HEAD_DIM:
            raise ValueError(f"kv last dim must be {DSV41_MQA_HEAD_DIM}, got {kv_2d.shape[1]}")
        batch_s_kv = 0

    t_kv = int(kv_2d.shape[0])
    scale = DSV41_MQA_SOFTMAX_SCALE if sm_scale is None else float(sm_scale)
    has_varlen, doc_k_start, doc_k_len = _build_varlen_doc_meta(
        t_q, t_kv, cu_seqlens_q, cu_seqlens_k, q_3d.device
    )
    dummy = doc_k_start
    res = _launch_sparse_mqa_core(
        q_3d=q_3d,
        kv_tensor=kv_2d,
        win_kv_tensor=None,
        sink_f32=sink_f32,
        topk_i32=tk_i32,
        sm_scale=scale,
        t_q=t_q,
        t_kv=t_kv,
        t_win_kv=0,
        num_heads=num_heads,
        k_top=k_top,
        kv_mode=0,
        has_varlen=has_varlen,
        paged_mode=0,
        doc_k_start=doc_k_start,
        doc_k_len=doc_k_len,
        block_table=dummy,
        seq_lens=dummy,
        req_id=dummy,
        block_size=1,
        max_blocks=1,
        win_block_table=dummy,
        win_seq_lens=dummy,
        win_block_size=1,
        win_max_blocks=1,
        win_k_slots=0,
        win_idx_offset=0,
        batch_s_q=batch_s_q,
        batch_s_kv=batch_s_kv,
        return_lse=return_lse,
    )
    if return_lse:
        out_3d, lse_2d = res  # type: ignore[misc]
        if len(lead_shape) == 2:
            return out_3d.view(*lead_shape, num_heads, DSV41_MQA_HEAD_DIM), lse_2d.view(*lead_shape, num_heads)
        return out_3d, lse_2d
    out_3d = res  # type: ignore[assignment]
    if len(lead_shape) == 2:
        return out_3d.view(*lead_shape, num_heads, DSV41_MQA_HEAD_DIM)
    return out_3d


def _prepare_paged_common(
    *,
    q_3d: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    query_start_loc: torch.Tensor | None,
    t_q: int,
    fn_name: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int, int, int, torch.Tensor, torch.Tensor]:
    device = q_3d.device
    if not kv_cache.is_cuda or not block_table.is_cuda or not seq_lens.is_cuda:
        raise ValueError(f"{fn_name} requires CUDA tensors")
    if not (kv_cache.device == block_table.device == seq_lens.device == device):
        raise ValueError(f"all inputs to {fn_name} must share the same CUDA device")
    if kv_cache.dtype != torch.bfloat16:
        raise ValueError(f"{fn_name} requires BF16 kv_cache, got {kv_cache.dtype}")
    if kv_cache.ndim == 4 and kv_cache.shape[2] == 1:
        cache_3d = kv_cache.squeeze(2)
    elif kv_cache.ndim == 3:
        cache_3d = kv_cache
    else:
        raise ValueError(
            f"{fn_name} kv_cache must be [num_blocks, block_size, {DSV41_MQA_HEAD_DIM}] "
            f"or [..., 1, {DSV41_MQA_HEAD_DIM}], got {tuple(kv_cache.shape)}"
        )
    if int(cache_3d.shape[2]) != DSV41_MQA_HEAD_DIM:
        raise ValueError(f"kv_cache last dim must be {DSV41_MQA_HEAD_DIM}, got {cache_3d.shape[2]}")
    if block_table.ndim != 2 or seq_lens.ndim != 1:
        raise ValueError(
            f"block_table must be 2D [B, max_blocks] and seq_lens 1D [B], "
            f"got {tuple(block_table.shape)} and {tuple(seq_lens.shape)}"
        )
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
            if (query_start_loc.dtype == torch.int32 and query_start_loc.is_contiguous())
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
    return cache_3d, bt_i32, sl_i32, batch_size, block_size, max_blocks, paged_mode, req_id, doc_k_len


def dsv41_sparse_mqa_forward_paged(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    attn_sink: torch.Tensor,
    topk_idxs: torch.Tensor,
    sm_scale: float | None = None,
    query_start_loc: torch.Tensor | None = None,
    *,
    return_lse: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """0-ULP paged decode & chunked prefill CSA2 Sparse MQA forward (``D`` & paged ``P``).

    Bitwise identical (``diff_bits == 0``) to :func:`dsv41_sparse_mqa_forward_contiguous`
    across ``TP=1 (H=64) == TP=8 (H_local=8)``, ``B=1 == B=N``, shuffled page blocks,
    ring-buffer layouts, ``+1`` lengths, and all-``-1`` rows. Zero host sync and
    100% CUDA Graph safe.
    """
    q_3d, sink_f32, tk_i32, t_q, num_heads, k_top, lead_shape, _ = _validate_sparse_mqa_q_sink_topk(
        q, attn_sink, topk_idxs, fn_name="dsv41_sparse_mqa_forward_paged"
    )
    cache_3d, bt_i32, sl_i32, _, block_size, max_blocks, paged_mode, req_id, doc_k_len = (
        _prepare_paged_common(
            q_3d=q_3d,
            kv_cache=kv_cache,
            block_table=block_table,
            seq_lens=seq_lens,
            query_start_loc=query_start_loc,
            t_q=t_q,
            fn_name="dsv41_sparse_mqa_forward_paged",
        )
    )
    scale = DSV41_MQA_SOFTMAX_SCALE if sm_scale is None else float(sm_scale)
    res = _launch_sparse_mqa_core(
        q_3d=q_3d,
        kv_tensor=cache_3d,
        win_kv_tensor=None,
        sink_f32=sink_f32,
        topk_i32=tk_i32,
        sm_scale=scale,
        t_q=t_q,
        t_kv=int(cache_3d.shape[0]) * block_size,
        t_win_kv=0,
        num_heads=num_heads,
        k_top=k_top,
        kv_mode=1,
        has_varlen=False,
        paged_mode=paged_mode,
        doc_k_start=sl_i32,
        doc_k_len=doc_k_len,
        block_table=bt_i32,
        seq_lens=sl_i32,
        req_id=req_id,
        block_size=block_size,
        max_blocks=max_blocks,
        win_block_table=bt_i32,
        win_seq_lens=sl_i32,
        win_block_size=1,
        win_max_blocks=1,
        win_k_slots=0,
        win_idx_offset=0,
        batch_s_q=0,
        batch_s_kv=0,
        return_lse=return_lse,
    )
    if return_lse:
        out_3d, lse_2d = res  # type: ignore[misc]
        if len(lead_shape) == 2:
            return out_3d.view(*lead_shape, num_heads, DSV41_MQA_HEAD_DIM), lse_2d.view(*lead_shape, num_heads)
        return out_3d, lse_2d
    out_3d = res  # type: ignore[assignment]
    if len(lead_shape) == 2:
        return out_3d.view(*lead_shape, num_heads, DSV41_MQA_HEAD_DIM)
    return out_3d


def dsv41_sparse_mqa_forward_paged_dual(
    q: torch.Tensor,
    window_kv_cache: torch.Tensor,
    window_block_table: torch.Tensor,
    window_seq_lens: torch.Tensor,
    compress_kv_cache: torch.Tensor,
    compress_block_table: torch.Tensor,
    compress_seq_lens: torch.Tensor,
    attn_sink: torch.Tensor,
    topk_idxs: torch.Tensor,
    *,
    win_k_slots: int = DSV41_MQA_SLIDING_WINDOW,
    win_idx_offset: int = 0,
    sm_scale: float | None = None,
    query_start_loc: torch.Tensor | None = None,
    return_lse: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Zero-copy dual-pool CSA2 Sparse MQA paged/ring decode forward (``0-ULP`` vs ``P``/``F``).

    Reads slots ``[0, win_k_slots)`` (multiple of ``BK=64``, default ``128``) from
    ``window_kv_cache`` (per-layer ring buffer ``[B, 128, 512]`` or paged cache)
    and slots ``[win_k_slots, K_sel)`` from ``compress_kv_cache`` (shared paged
    compressed KV cache), subtracting ``win_idx_offset`` from compressed indices.
    """
    if win_k_slots < 0 or (win_k_slots % DSV41_MQA_BLOCK_K) != 0:
        raise ValueError(
            f"win_k_slots must be a non-negative multiple of {DSV41_MQA_BLOCK_K}, got {win_k_slots}"
        )
    q_3d, sink_f32, tk_i32, t_q, num_heads, k_top, lead_shape, _ = _validate_sparse_mqa_q_sink_topk(
        q, attn_sink, topk_idxs, fn_name="dsv41_sparse_mqa_forward_paged_dual"
    )
    cmp_3d, cbt_i32, csl_i32, batch_size, cmp_bs, cmp_max_blk, paged_mode, req_id, doc_k_len = (
        _prepare_paged_common(
            q_3d=q_3d,
            kv_cache=compress_kv_cache,
            block_table=compress_block_table,
            seq_lens=compress_seq_lens,
            query_start_loc=query_start_loc,
            t_q=t_q,
            fn_name="dsv41_sparse_mqa_forward_paged_dual",
        )
    )
    device = q_3d.device
    if not window_kv_cache.is_cuda or not window_block_table.is_cuda or not window_seq_lens.is_cuda:
        raise ValueError("dsv41_sparse_mqa_forward_paged_dual requires CUDA window cache tensors")
    if not (window_kv_cache.device == window_block_table.device == window_seq_lens.device == device):
        raise ValueError("window cache tensors must share CUDA device with q")
    if window_kv_cache.dtype != torch.bfloat16:
        raise ValueError(f"window_kv_cache must be BF16, got {window_kv_cache.dtype}")
    if window_kv_cache.ndim == 4 and window_kv_cache.shape[2] == 1:
        win_3d = window_kv_cache.squeeze(2)
    elif window_kv_cache.ndim == 3:
        win_3d = window_kv_cache
    else:
        raise ValueError(
            f"window_kv_cache must be 3D [num_blocks, block_size, 512], got {tuple(window_kv_cache.shape)}"
        )
    if int(win_3d.shape[2]) != DSV41_MQA_HEAD_DIM:
        raise ValueError(
            f"window_kv_cache last dim must be {DSV41_MQA_HEAD_DIM}, got {win_3d.shape[2]}"
        )
    if (
        window_block_table.ndim != 2
        or window_seq_lens.ndim != 1
        or int(window_block_table.shape[0]) != batch_size
        or int(window_seq_lens.shape[0]) != batch_size
    ):
        raise ValueError("window_block_table / window_seq_lens batch mismatch")
    win_bs = int(win_3d.shape[1])
    win_max_blk = int(window_block_table.shape[1])
    if win_bs <= 0:
        raise ValueError(f"window_kv_cache block_size must be positive, got {win_bs}")
    wbt_i32 = (
        window_block_table
        if window_block_table.dtype == torch.int32
        else window_block_table.to(torch.int32)
    )
    wsl_i32 = (
        window_seq_lens if window_seq_lens.dtype == torch.int32 else window_seq_lens.to(torch.int32)
    )
    if wsl_i32.stride(0) != 1:
        wsl_i32 = wsl_i32.contiguous()

    scale = DSV41_MQA_SOFTMAX_SCALE if sm_scale is None else float(sm_scale)
    res = _launch_sparse_mqa_core(
        q_3d=q_3d,
        kv_tensor=cmp_3d,
        win_kv_tensor=win_3d,
        sink_f32=sink_f32,
        topk_i32=tk_i32,
        sm_scale=scale,
        t_q=t_q,
        t_kv=int(cmp_3d.shape[0]) * cmp_bs,
        t_win_kv=int(win_3d.shape[0]) * win_bs,
        num_heads=num_heads,
        k_top=k_top,
        kv_mode=2,
        has_varlen=False,
        paged_mode=paged_mode,
        doc_k_start=csl_i32,
        doc_k_len=doc_k_len,
        block_table=cbt_i32,
        seq_lens=csl_i32,
        req_id=req_id,
        block_size=cmp_bs,
        max_blocks=cmp_max_blk,
        win_block_table=wbt_i32,
        win_seq_lens=wsl_i32,
        win_block_size=win_bs,
        win_max_blocks=win_max_blk,
        win_k_slots=win_k_slots,
        win_idx_offset=win_idx_offset,
        batch_s_q=0,
        batch_s_kv=0,
        return_lse=return_lse,
    )
    if return_lse:
        out_3d, lse_2d = res  # type: ignore[misc]
        if len(lead_shape) == 2:
            return out_3d.view(*lead_shape, num_heads, DSV41_MQA_HEAD_DIM), lse_2d.view(*lead_shape, num_heads)
        return out_3d, lse_2d
    out_3d = res  # type: ignore[assignment]
    if len(lead_shape) == 2:
        return out_3d.view(*lead_shape, num_heads, DSV41_MQA_HEAD_DIM)
    return out_3d


# ============================================================================
# 7. Sparse MQA Backward Helpers & Autograd Wrapper
# ============================================================================


@triton.jit(do_not_specialize=["t_kv"])
def _quantize_kv_512_fp8_kernel(
    kv_ptr,
    kv_fp8_ptr,
    sk_ptr,
    t_kv,
    kv_stride_t,
    ROWS_PER_CTA: tl.constexpr,
) -> None:
    """Quantize MQA KV ``[T_kv, 512]`` per-token to FP8 E4M3 + FP32 scale (1e-12 floor)."""
    pid = tl.program_id(0).to(tl.int64)
    r0 = pid * ROWS_PER_CTA
    t_kv_i64 = t_kv + tl.zeros((), dtype=tl.int64)
    kv_stride_i64 = kv_stride_t + tl.zeros((), dtype=tl.int64)
    c512 = tl.arange(0, 512).to(tl.int64)
    inv_448 = 1.0 / 448.0
    for dr in tl.static_range(ROWS_PER_CTA):
        row = r0 + dr
        if row < t_kv_i64:
            x = tl.load(kv_ptr + row * kv_stride_i64 + c512).to(tl.float32)
            amax = tl.maximum(tl.max(tl.abs(x), axis=0), 1e-12)
            sc = amax * inv_448
            inv_sc = 1.0 / sc
            tl.store(sk_ptr + row, sc)
            q = tl.clamp(x * inv_sc, -448.0, 448.0).to(tl.float8e4nv)
            tl.store(kv_fp8_ptr + row * 512 + c512, q)


@triton.jit(do_not_specialize=["t_kv"])
def _convert_unpermute_dkv_512_kernel(
    acc_ptr,
    out_ptr,
    t_kv,
    ROWS_PER_CTA: tl.constexpr,
) -> None:
    """Un-permute vectorized SM100 dKV FP32 accumulator (``Ld16x256bOp`` layout) to BF16."""
    pid = tl.program_id(0).to(tl.int64)
    r0 = pid * ROWS_PER_CTA
    t_kv_i64 = t_kv + tl.zeros((), dtype=tl.int64)
    c = tl.arange(0, 512).to(tl.int64)
    g = c >> 5
    rem = c & 31
    k = rem >> 3
    r = rem & 7
    src = (g << 5) + (r << 2) + k
    for dr in tl.static_range(ROWS_PER_CTA):
        row = r0 + dr
        if row < t_kv_i64:
            v = tl.load(acc_ptr + row * 512 + src).to(tl.bfloat16)
            tl.store(out_ptr + row * 512 + c, v)


@triton.jit(do_not_specialize=["t_q", "t_kv", "k_top", "sm_scale"])
def _dsv41_sparse_mqa_bwd_triton_kernel(
    q_ptr,
    kv_ptr,
    o_ptr,
    do_ptr,
    attn_sink_ptr,
    lse_ptr,
    topk_ptr,
    dq_ptr,
    dkv_ptr,
    dsink_ptr,
    t_q,
    t_kv,
    k_top,
    sm_scale,
    s_q_t,
    s_q_h,
    s_q_d,
    s_kv_t,
    s_kv_d,
    s_o_t,
    s_o_h,
    s_o_d,
    s_do_t,
    s_do_h,
    s_do_d,
    s_lse_t,
    s_lse_h,
    s_tk_t,
    s_dq_t,
    s_dq_h,
    s_dq_d,
    s_dkv_t,
    H_Q: tl.constexpr,
    BLOCK_H: tl.constexpr,
    NEED_DQ: tl.constexpr,
    NEED_DKV: tl.constexpr,
    NEED_DSINK: tl.constexpr,
) -> None:
    """Memory-bounded BF16 Triton fallback backward for non-SM100 GPUs or ``H > 64``."""
    t_i64 = tl.program_id(0).to(tl.int64)
    hg = tl.program_id(1).to(tl.int64)
    t_q_i64 = t_q + tl.zeros((), dtype=tl.int64)
    if t_i64 >= t_q_i64:
        return

    t_kv_i64 = t_kv + tl.zeros((), dtype=tl.int64)
    k_top_i64 = k_top + tl.zeros((), dtype=tl.int64)
    sqt = s_q_t + tl.zeros((), dtype=tl.int64)
    sqh = s_q_h + tl.zeros((), dtype=tl.int64)
    sqd = s_q_d + tl.zeros((), dtype=tl.int64)
    skvt = s_kv_t + tl.zeros((), dtype=tl.int64)
    skvd = s_kv_d + tl.zeros((), dtype=tl.int64)
    sot = s_o_t + tl.zeros((), dtype=tl.int64)
    soh = s_o_h + tl.zeros((), dtype=tl.int64)
    sod = s_o_d + tl.zeros((), dtype=tl.int64)
    sdot = s_do_t + tl.zeros((), dtype=tl.int64)
    sdoh = s_do_h + tl.zeros((), dtype=tl.int64)
    sdod = s_do_d + tl.zeros((), dtype=tl.int64)
    slset = s_lse_t + tl.zeros((), dtype=tl.int64)
    slseh = s_lse_h + tl.zeros((), dtype=tl.int64)
    stkt = s_tk_t + tl.zeros((), dtype=tl.int64)
    sdqt = s_dq_t + tl.zeros((), dtype=tl.int64)
    sdqh = s_dq_h + tl.zeros((), dtype=tl.int64)
    sdqd = s_dq_d + tl.zeros((), dtype=tl.int64)
    sdkvt = s_dkv_t + tl.zeros((), dtype=tl.int64)

    h_offs = hg * BLOCK_H + tl.arange(0, BLOCK_H).to(tl.int64)
    h_mask = h_offs < H_Q
    d256 = tl.arange(0, 256).to(tl.int64)

    q_base = q_ptr + t_i64 * sqt + h_offs[:, None] * sqh
    q0 = tl.load(q_base + d256[None, :] * sqd, mask=h_mask[:, None], other=0.0)
    q1 = tl.load(q_base + (256 + d256[None, :]) * sqd, mask=h_mask[:, None], other=0.0)

    o_base = o_ptr + t_i64 * sot + h_offs[:, None] * soh
    o0 = tl.load(o_base + d256[None, :] * sod, mask=h_mask[:, None], other=0.0).to(tl.float32)
    o1 = tl.load(o_base + (256 + d256[None, :]) * sod, mask=h_mask[:, None], other=0.0).to(tl.float32)

    do_base = do_ptr + t_i64 * sdot + h_offs[:, None] * sdoh
    do0 = tl.load(do_base + d256[None, :] * sdod, mask=h_mask[:, None], other=0.0)
    do1 = tl.load(do_base + (256 + d256[None, :]) * sdod, mask=h_mask[:, None], other=0.0)

    delta = tl.sum(o0 * do0.to(tl.float32) + o1 * do1.to(tl.float32), axis=1)
    lse_log2 = tl.load(lse_ptr + t_i64 * slset + h_offs * slseh, mask=h_mask, other=-1e30).to(tl.float32)
    scale_log2 = sm_scale * 1.4426950408889634

    if NEED_DSINK:
        sink_v = tl.load(attn_sink_ptr + h_offs, mask=h_mask, other=0.0).to(tl.float32)
        p_sink = tl.where(lse_log2 > -1e30, tl.math.exp2(sink_v * 1.4426950408889634 - lse_log2), 0.0)
        tl.atomic_add(dsink_ptr + h_offs, -delta * p_sink, mask=h_mask)

    dq0 = tl.zeros((BLOCK_H, 256), dtype=tl.float32)
    dq1 = tl.zeros((BLOCK_H, 256), dtype=tl.float32)
    tile_offs = tl.arange(0, 64).to(tl.int64)
    num_tiles = tl.cdiv(k_top_i64, 64)

    for tile in range(num_tiles):
        slots = tile * 64 + tile_offs
        slot_in = slots < k_top_i64
        g_idx = tl.load(topk_ptr + t_i64 * stkt + slots, mask=slot_in, other=-1).to(tl.int64)
        valid = slot_in & (g_idx >= 0) & (g_idx < t_kv_i64)
        if tl.sum(valid.to(tl.int32), axis=0) > 0:
            safe_idx = tl.where(valid, g_idx, 0)
            tl.device_assert(safe_idx >= 0, "bwd triton kv idx < 0")
            tl.device_assert(safe_idx < t_kv_i64, "bwd triton kv idx >= t_kv")
            row_ptrs = kv_ptr + safe_idx[:, None] * skvt
            k0 = tl.load(row_ptrs + d256[None, :] * skvd, mask=valid[:, None], other=0.0)
            k1 = tl.load(row_ptrs + (256 + d256[None, :]) * skvd, mask=valid[:, None], other=0.0)

            s = tl.dot(q0, tl.trans(k0), out_dtype=tl.float32)
            s = tl.dot(q1, tl.trans(k1), acc=s, out_dtype=tl.float32)
            p = tl.where(
                valid[None, :] & (lse_log2[:, None] > -1e30),
                tl.math.exp2(s * scale_log2 - lse_log2[:, None]),
                0.0,
            )

            dp = tl.dot(do0, tl.trans(k0), out_dtype=tl.float32)
            dp = tl.dot(do1, tl.trans(k1), acc=dp, out_dtype=tl.float32)
            ds = p * (dp - delta[:, None]) * sm_scale

            if NEED_DQ:
                ds_bf = ds.to(tl.bfloat16)
                dq0 += tl.dot(ds_bf, k0, out_dtype=tl.float32)
                dq1 += tl.dot(ds_bf, k1, out_dtype=tl.float32)

            if NEED_DKV:
                p_bf = p.to(tl.bfloat16)
                ds_bf = ds.to(tl.bfloat16)
                dk0 = tl.dot(tl.trans(p_bf), do0, out_dtype=tl.float32) + tl.dot(
                    tl.trans(ds_bf), q0, out_dtype=tl.float32
                )
                dk1 = tl.dot(tl.trans(p_bf), do1, out_dtype=tl.float32) + tl.dot(
                    tl.trans(ds_bf), q1, out_dtype=tl.float32
                )
                dkv_ptrs = dkv_ptr + safe_idx[:, None] * sdkvt
                tl.atomic_add(dkv_ptrs + d256[None, :], dk0, mask=valid[:, None])
                tl.atomic_add(dkv_ptrs + (256 + d256[None, :]), dk1, mask=valid[:, None])

    if NEED_DQ:
        dq_base = dq_ptr + t_i64 * sdqt + h_offs[:, None] * sdqh
        tl.store(dq_base + d256[None, :] * sdqd, dq0.to(tl.bfloat16), mask=h_mask[:, None])
        tl.store(dq_base + (256 + d256[None, :]) * sdqd, dq1.to(tl.bfloat16), mask=h_mask[:, None])


def _resolve_global_topk(
    topk_i32: torch.Tensor,
    t_kv: int,
    cu_seqlens_q: torch.Tensor | None,
    cu_seqlens_k: torch.Tensor | None,
    batch_s_q: int,
    batch_s_kv: int,
) -> torch.Tensor:
    t_q, k_top = int(topk_i32.shape[0]), int(topk_i32.shape[1])
    device = topk_i32.device
    out = torch.empty((t_q, k_top), device=device, dtype=torch.int32)
    if t_q == 0 or k_top == 0:
        return out
    has_varlen, doc_k_start, doc_k_len = _build_varlen_doc_meta(
        t_q, t_kv, cu_seqlens_q, cu_seqlens_k, device
    )
    tk_buf = topk_i32 if topk_i32.stride(1) == 1 else topk_i32.contiguous()
    block_k = 128
    with torch.cuda.device(device):
        _resolve_global_topk_kernel[(t_q, triton.cdiv(k_top, block_k))](
            tk_buf,
            doc_k_start,
            doc_k_len,
            out,
            t_q,
            t_kv,
            k_top,
            batch_s_q,
            batch_s_kv,
            tk_buf.stride(0),
            tk_buf.stride(1),
            HAS_VARLEN=has_varlen,
            BLOCK_K=block_k,
            num_warps=4,
            num_stages=1,
        )
    return out


def _try_cute_sparse_mqa_backward(
    q_3d: torch.Tensor,
    kv_2d: torch.Tensor,
    sink_f32: torch.Tensor,
    out_3d: torch.Tensor,
    grad_out_3d: torch.Tensor,
    lse_2d: torch.Tensor,
    topk_i32: torch.Tensor,
    cu_seqlens_q: torch.Tensor | None,
    cu_seqlens_k: torch.Tensor | None,
    batch_s_q: int,
    batch_s_kv: int,
    sm_scale: float,
    *,
    need_dq: bool,
    need_dkv: bool,
    need_dsink: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None] | None:
    """Run native SM100 CuTe ``tcgen05`` Pure-FP8 E4M3 sparse MQA backward when eligible."""
    device = q_3d.device
    t_q, num_heads, _ = q_3d.shape
    t_kv = int(kv_2d.shape[0])
    k_top = int(topk_i32.shape[1])
    if (
        not _HAS_SM100_CUTE
        or not is_sm100(device)
        or num_heads <= 0
        or num_heads > DSV41_MQA_NUM_HEADS
        or t_q <= 0
        or t_kv <= 0
        or k_top <= 0
        or q_3d.dtype != torch.bfloat16
        or kv_2d.dtype != torch.bfloat16
        or out_3d.dtype != torch.bfloat16
        or lse_2d.dtype != torch.float32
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

    q_buf = _align_bf16_3d(q_3d)
    o_buf = _align_bf16_3d(out_3d)
    do_bf16 = grad_out_3d if grad_out_3d.dtype == torch.bfloat16 else grad_out_3d.to(torch.bfloat16)
    do_buf = _align_bf16_3d(do_bf16)
    kv_buf = kv_2d if kv_2d.stride(1) == 1 else kv_2d.clone(memory_format=torch.contiguous_format)
    lse_buf = lse_2d if lse_2d.stride(1) == 1 else lse_2d.contiguous()
    tk_buf = topk_i32 if topk_i32.stride(1) == 1 else topk_i32.contiguous()

    dummy_i1, _, _, _, _ = _get_sm100_dummy_tensors(device)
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

    # Isolate disabled writable output slots with cached 1-element dummy buffers (never alias inputs).
    dq_out = torch.empty_like(q_buf, memory_format=torch.contiguous_format) if need_dq else None
    dq_arg = (
        dq_out
        if dq_out is not None
        else get_dummy_out_buf(device, torch.bfloat16).view(1, 1, 1)
    )
    if need_dkv:
        dkv_acc = torch.zeros((t_kv, DSV41_MQA_HEAD_DIM), device=device, dtype=torch.float32)
    else:
        dkv_acc = torch.empty((1, DSV41_MQA_HEAD_DIM), device=device, dtype=torch.float32)
    dsink_out = torch.zeros((num_heads,), device=device, dtype=torch.float32) if need_dsink else None
    dsink_arg = (
        dsink_out if dsink_out is not None else get_dummy_out_buf(device, torch.float32)
    )

    kv_fp8 = torch.empty((t_kv, DSV41_MQA_HEAD_DIM), device=device, dtype=torch.float8_e4m3fn)
    kv_scale = torch.empty((t_kv,), device=device, dtype=torch.float32)

    grad_mask = (1 if need_dq else 0) | (2 if need_dkv else 0) | (4 if need_dsink else 0)
    scale_log2 = float(sm_scale) * _LOG2E

    with torch.cuda.device(device):
        q_rows_per_cta = 4
        _quantize_kv_512_fp8_kernel[(triton.cdiv(t_kv, q_rows_per_cta),)](
            kv_buf,
            kv_fp8,
            kv_scale,
            t_kv,
            int(kv_buf.stride(0)),
            ROWS_PER_CTA=q_rows_per_cta,
            num_warps=4,
        )
        fn = _get_sparse_mqa_bwd_cute_kernel()
        fn(
            q_buf,
            kv_fp8,
            kv_scale,
            o_buf,
            do_buf,
            sink_f32,
            lse_buf,
            tk_buf,
            cu_q_buf,
            cu_k_buf,
            dq_arg,
            dkv_acc,
            dsink_arg,
            int(t_q),
            int(t_kv),
            int(num_heads),
            int(k_top),
            int(num_docs),
            int(has_varlen),
            int(batch_s_q),
            int(batch_s_kv),
            int(grad_mask),
            float(sm_scale),
            float(scale_log2),
            int(q_buf.stride(0)),
            int(q_buf.stride(1)),
            int(o_buf.stride(0)),
            int(o_buf.stride(1)),
            int(do_buf.stride(0)),
            int(do_buf.stride(1)),
            int(lse_buf.stride(0)),
            int(lse_buf.stride(1)),
            int(tk_buf.stride(0)),
            int(dq_arg.stride(0)),
            int(dq_arg.stride(1)),
        )

        dkv_out: torch.Tensor | None = None
        if need_dkv:
            dkv_out = torch.empty((t_kv, DSV41_MQA_HEAD_DIM), device=device, dtype=torch.bfloat16)
            rows_per_cta = 4
            _convert_unpermute_dkv_512_kernel[(triton.cdiv(t_kv, rows_per_cta),)](
                dkv_acc,
                dkv_out,
                t_kv,
                ROWS_PER_CTA=rows_per_cta,
                num_warps=4,
            )

    return dq_out, dkv_out, dsink_out


def _triton_sparse_mqa_backward(
    q_3d: torch.Tensor,
    kv_2d: torch.Tensor,
    sink_f32: torch.Tensor,
    out_3d: torch.Tensor,
    grad_out_3d: torch.Tensor,
    lse_2d: torch.Tensor,
    global_topk: torch.Tensor,
    sm_scale: float,
    *,
    need_dq: bool,
    need_dkv: bool,
    need_dsink: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    t_q, num_heads, _ = q_3d.shape
    t_kv = int(kv_2d.shape[0])
    k_top = int(global_topk.shape[1])
    device = q_3d.device

    dq_out = torch.empty_like(q_3d) if need_dq else None
    dkv_acc = (
        torch.zeros((t_kv, DSV41_MQA_HEAD_DIM), device=device, dtype=torch.float32)
        if need_dkv
        else None
    )
    dsink_out = torch.zeros((num_heads,), device=device, dtype=torch.float32) if need_dsink else None

    if t_q == 0 or num_heads == 0 or k_top == 0 or t_kv == 0:
        if dq_out is not None:
            dq_out.zero_()
        dkv_out = dkv_acc.to(torch.bfloat16) if dkv_acc is not None else None
        return dq_out, dkv_out, dsink_out

    q_buf = q_3d if q_3d.stride(2) == 1 else q_3d.contiguous()
    kv_buf = kv_2d if kv_2d.stride(1) == 1 else kv_2d.contiguous()
    o_buf = out_3d if out_3d.stride(2) == 1 else out_3d.contiguous()
    do_bf16 = grad_out_3d if grad_out_3d.dtype == torch.bfloat16 else grad_out_3d.to(torch.bfloat16)
    do_buf = do_bf16 if do_bf16.stride(2) == 1 else do_bf16.contiguous()
    lse_buf = lse_2d if lse_2d.is_contiguous() else lse_2d.contiguous()
    tk_buf = global_topk if global_topk.is_contiguous() else global_topk.contiguous()

    # Cached writable 1-element dummy buffers (never alias read-only inputs).
    dq_ptr = (
        dq_out
        if dq_out is not None
        else get_dummy_out_buf(device, torch.bfloat16).view(1, 1, 1)
    )
    dkv_ptr = (
        dkv_acc
        if dkv_acc is not None
        else get_dummy_out_buf(device, torch.float32).view(1, 1)
    )
    dsink_ptr = (
        dsink_out if dsink_out is not None else get_dummy_out_buf(device, torch.float32)
    )

    block_h = _select_block_h(num_heads)
    num_hg = triton.cdiv(num_heads, block_h)
    with torch.cuda.device(device):
        _dsv41_sparse_mqa_bwd_triton_kernel[(t_q, num_hg)](
            q_buf,
            kv_buf,
            o_buf,
            do_buf,
            sink_f32,
            lse_buf,
            tk_buf,
            dq_ptr,
            dkv_ptr,
            dsink_ptr,
            t_q,
            t_kv,
            k_top,
            float(sm_scale),
            q_buf.stride(0),
            q_buf.stride(1),
            q_buf.stride(2),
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
            dq_ptr.stride(0),
            dq_ptr.stride(1),
            dq_ptr.stride(2),
            dkv_ptr.stride(0),
            H_Q=num_heads,
            BLOCK_H=block_h,
            NEED_DQ=need_dq,
            NEED_DKV=need_dkv,
            NEED_DSINK=need_dsink,
            num_warps=8,
            num_stages=1,
        )

    dkv_out = dkv_acc.to(torch.bfloat16) if dkv_acc is not None else None
    return dq_out, dkv_out, dsink_out


class _Dsv41SparseMqaAutogradFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        q: torch.Tensor,
        kv: torch.Tensor,
        attn_sink: torch.Tensor,
        topk_idxs: torch.Tensor,
        sm_scale: float,
        cu_seqlens_q: torch.Tensor | None,
        cu_seqlens_k: torch.Tensor | None,
        return_lse: bool,
        rope_positions: torch.Tensor | None,
        rope_cos_sin: torch.Tensor | None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        out, lse = dsv41_sparse_mqa_forward_contiguous(
            q,
            kv,
            attn_sink,
            topk_idxs,
            sm_scale=sm_scale,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            return_lse=True,
        )
        has_inv_rope = rope_positions is not None and rope_cos_sin is not None
        if has_inv_rope and out.numel() > 0:
            assert rope_positions is not None and rope_cos_sin is not None
            rotary_dim = int(rope_cos_sin.shape[1])
            out_3d = out.view(-1, int(out.shape[-2]), DSV41_MQA_HEAD_DIM)
            tail = out_3d[..., -rotary_dim:]
            dsv41_interleaved_rope_forward(
                tail, rope_positions, rope_cos_sin, inverse=True, out=tail
            )

        empty_i32 = torch.empty((0,), device=q.device, dtype=torch.int32)
        saved: tuple[torch.Tensor, ...] = (
            q,
            kv,
            attn_sink,
            topk_idxs,
            out,
            lse,
            cu_seqlens_q if cu_seqlens_q is not None else empty_i32,
            cu_seqlens_k if cu_seqlens_k is not None else empty_i32,
        )
        if has_inv_rope:
            assert rope_positions is not None and rope_cos_sin is not None
            saved = (*saved, rope_positions, rope_cos_sin)
        ctx.save_for_backward(*saved)
        ctx.sm_scale = float(sm_scale)
        ctx.has_cu_q = cu_seqlens_q is not None
        ctx.has_cu_k = cu_seqlens_k is not None
        ctx.return_lse = bool(return_lse)
        ctx.has_inv_rope = has_inv_rope
        if return_lse:
            ctx.mark_non_differentiable(lse)
            return out, lse
        return out

    @staticmethod
    def backward(
        ctx: Any,
        grad_output: torch.Tensor,
        grad_lse: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor | None, ...]:
        need_dq, need_dkv, need_dsink = (
            bool(ctx.needs_input_grad[0]),
            bool(ctx.needs_input_grad[1]),
            bool(ctx.needs_input_grad[2]),
        )
        if not (need_dq or need_dkv or need_dsink):
            return (None,) * 10

        if grad_output.is_cuda:
            torch.cuda.set_device(grad_output.device)

        can_mut_do = bool(ctx.has_inv_rope and dsv41_can_mutate_grad_inplace(grad_output))
        if ctx.has_inv_rope:
            (
                q,
                kv,
                attn_sink,
                topk_idxs,
                out,
                lse,
                cu_q_saved,
                cu_k_saved,
                rope_pos,
                rope_cs,
            ) = ctx.saved_tensors
        else:
            q, kv, attn_sink, topk_idxs, out, lse, cu_q_saved, cu_k_saved = ctx.saved_tensors
            rope_pos = None
            rope_cs = None
        cu_q = cu_q_saved if ctx.has_cu_q else None
        cu_k = cu_k_saved if ctx.has_cu_k else None

        q_3d, sink_f32, tk_i32, t_q, num_heads, k_top, lead_shape, batch_s_q = (
            _validate_sparse_mqa_q_sink_topk(
                q, attn_sink, topk_idxs, fn_name="dsv41_sparse_mqa_autograd.backward"
            )
        )
        out_3d = out.reshape(t_q, num_heads, DSV41_MQA_HEAD_DIM)
        do_3d = grad_output.reshape(t_q, num_heads, DSV41_MQA_HEAD_DIM)
        lse_2d = lse.reshape(t_q, num_heads)

        if len(lead_shape) == 2:
            bsz = lead_shape[0]
            s_kv = int(kv.shape[1])
            kv_2d = kv.reshape(bsz * s_kv, DSV41_MQA_HEAD_DIM)
            batch_s_kv = s_kv if bsz > 1 else 0
            kv_shape = kv.shape
        else:
            kv_2d = kv.squeeze(1) if (kv.ndim == 3 and kv.shape[1] == 1) else kv
            batch_s_kv = 0
            kv_shape = kv.shape

        t_kv = int(kv_2d.shape[0])
        if t_q == 0 or num_heads == 0 or k_top == 0 or t_kv == 0:
            dq = torch.zeros_like(q) if need_dq else None
            dkv = torch.zeros_like(kv) if need_dkv else None
            dsink = torch.zeros_like(attn_sink) if need_dsink else None
            return dq, dkv, dsink, None, None, None, None, None, None, None

        # Undo forward in-place trailing R_inv on (O, dO) via R_fwd before backward.
        # Only the trailing rotary_dim (64/512 = 1/8) slice is backed up and restored
        # on O inside try/finally (with _unsafe_preserve_version_counter on BOTH the
        # temporary R_fwd overwrite and the finally restore) so caller-retained `out`
        # and `out._version` stay bit-for-bit intact across retain_graph=True and
        # downstream saved-`out` consumers without allocating a full 2-4 GiB copy of O.
        o_tail_backup: torch.Tensor | None = None
        o_tail_view: torch.Tensor | None = None
        try:
            if ctx.has_inv_rope:
                assert rope_pos is not None and rope_cs is not None
                rotary_dim = int(rope_cs.shape[1])
                if (
                    can_mut_do
                    and grad_output.is_cuda
                    and 0 < rotary_dim < DSV41_MQA_HEAD_DIM
                    and grad_output.stride(-1) == 1
                ):
                    do_view = grad_output.view(t_q, num_heads, DSV41_MQA_HEAD_DIM)
                    do_tail = do_view[..., -rotary_dim:]
                    dsv41_interleaved_rope_forward(
                        do_tail, rope_pos, rope_cs, inverse=False, out=do_tail
                    )
                    do_3d = do_view
                else:
                    do_3d = dsv41_apply_trailing_rope(
                        do_3d, rope_pos, rope_cs, inverse=False, inplace=False
                    )

                if (
                    out_3d.is_cuda
                    and 0 < rotary_dim < DSV41_MQA_HEAD_DIM
                    and out_3d.stride(-1) == 1
                ):
                    o_tail_view = out_3d.detach()[..., -rotary_dim:]
                    o_tail_backup = o_tail_view.contiguous().clone()
                    with torch.autograd._unsafe_preserve_version_counter(out):
                        dsv41_interleaved_rope_forward(
                            o_tail_view, rope_pos, rope_cs, inverse=False, out=o_tail_view
                        )
                else:
                    out_3d = dsv41_apply_trailing_rope(
                        out_3d, rope_pos, rope_cs, inverse=False, inplace=False
                    )

            # Fast-path when only attn_sink requires gradient (no KV gather needed).
            if need_dsink and not (need_dq or need_dkv):
                delta = (out_3d.float() * do_3d.float()).sum(dim=-1)
                p_sink = torch.where(
                    lse_2d > -1e30,
                    torch.exp2(sink_f32.unsqueeze(0) * _LOG2E - lse_2d),
                    torch.zeros_like(lse_2d),
                )
                dsink_f32 = -(delta * p_sink).sum(dim=0)
                dsink = (
                    dsink_f32.to(attn_sink.dtype)
                    if attn_sink.dtype != torch.float32
                    else dsink_f32
                )
                return None, None, dsink, None, None, None, None, None, None, None

            cute_res = _try_cute_sparse_mqa_backward(
                q_3d,
                kv_2d,
                sink_f32,
                out_3d,
                do_3d,
                lse_2d,
                tk_i32,
                cu_q,
                cu_k,
                batch_s_q,
                batch_s_kv,
                ctx.sm_scale,
                need_dq=need_dq,
                need_dkv=need_dkv,
                need_dsink=need_dsink,
            )
            if cute_res is not None:
                dq_3d, dkv_2d, dsink_f32 = cute_res
            else:
                global_topk = _resolve_global_topk(
                    tk_i32, t_kv, cu_q, cu_k, batch_s_q, batch_s_kv
                )
                dq_3d, dkv_2d, dsink_f32 = _triton_sparse_mqa_backward(
                    q_3d,
                    kv_2d,
                    sink_f32,
                    out_3d,
                    do_3d,
                    lse_2d,
                    global_topk,
                    ctx.sm_scale,
                    need_dq=need_dq,
                    need_dkv=need_dkv,
                    need_dsink=need_dsink,
                )
        finally:
            if o_tail_backup is not None and o_tail_view is not None:
                with torch.autograd._unsafe_preserve_version_counter(out):
                    o_tail_view.copy_(o_tail_backup)
                del o_tail_backup

        dq = dq_3d.reshape(q.shape) if dq_3d is not None else None
        dkv = dkv_2d.reshape(kv_shape) if dkv_2d is not None else None
        dsink: torch.Tensor | None = None
        if dsink_f32 is not None:
            dsink = dsink_f32.to(attn_sink.dtype) if attn_sink.dtype != torch.float32 else dsink_f32
        return dq, dkv, dsink, None, None, None, None, None, None, None


def dsv41_sparse_mqa_autograd(
    q: torch.Tensor,
    kv: torch.Tensor,
    attn_sink: torch.Tensor,
    topk_idxs: torch.Tensor,
    sm_scale: float | None = None,
    cu_seqlens_q: torch.Tensor | None = None,
    cu_seqlens_k: torch.Tensor | None = None,
    *,
    return_lse: bool = False,
    apply_inv_rope_cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Autograd-enabled CSA2 Sparse MQA with ``0-ULP`` forward & SM100 CuTe backward.

    Forward delegates bit-for-bit to :func:`dsv41_sparse_mqa_forward_contiguous`.
    When ``apply_inv_rope_cos_sin=(positions, cos_sin_cache)`` is provided:
    - **Forward (`0-ULP`):** applies trailing conjugate RoPE (``inverse=True``) in-place on
      ``out[..., -rotary_dim:]``, matching unfused ``dsv41_apply_trailing_rope(..., inverse=True)``
      to exact ``0-ULP`` while eliminating the full-width NoPE copy allocation.
    - **Backward (approximate BF16 reconstruction, deterministic/batch-invariant):**
      temporarily reconstructs ``out``'s trailing ``rotary_dim`` (``64/512``) slice via
      ``R_fwd(R_inv(O))`` in BF16 inside ``try/finally`` with
      ``_unsafe_preserve_version_counter(out)`` so caller-visible ``out`` and ``out._version``
      remain bit-for-bit intact across ``retain_graph=True`` and downstream saved-``out``
      consumers. Because ``R_fwd(R_inv(O))`` incurs two BF16 roundings on the trailing
      ``rotary_dim`` slice, backward gradients have a ``~1 ULP`` trailing perturbation vs
      unfused backward (``cos > 0.9999``, NOT ``0-ULP`` identical to unfused backward),
      while remaining deterministic and batch-invariant across replays.
    Backward computes ``(dQ, dKV, d_attn_sink)`` via the native SM100 CuTe
    ``tcgen05`` Pure-FP8 E4M3 sparse backward (with fused prologue ``Delta`` and
    ``d_attn_sink``) and falls back to Triton BF16 on non-SM100 GPUs or ``H > 64``.
    """
    scale = DSV41_MQA_SOFTMAX_SCALE if sm_scale is None else float(sm_scale)
    rope_pos: torch.Tensor | None = None
    rope_cs: torch.Tensor | None = None
    if apply_inv_rope_cos_sin is not None:
        if (
            not isinstance(apply_inv_rope_cos_sin, tuple)
            or len(apply_inv_rope_cos_sin) != 2
        ):
            raise ValueError(
                "apply_inv_rope_cos_sin must be a 2-tuple (positions, cos_sin_cache)"
            )
        rope_pos, rope_cs = apply_inv_rope_cos_sin
        if rope_cs.ndim != 2:
            raise ValueError(
                f"apply_inv_rope_cos_sin cos_sin_cache must be 2D, got {tuple(rope_cs.shape)}"
            )
        rotary_dim = int(rope_cs.shape[1])
        if rotary_dim <= 0 or (rotary_dim & 1) != 0 or rotary_dim > DSV41_MQA_HEAD_DIM:
            raise ValueError(
                f"apply_inv_rope_cos_sin rotary_dim must be even in (0, {DSV41_MQA_HEAD_DIM}], got {rotary_dim}"
            )
    return _Dsv41SparseMqaAutogradFn.apply(
        q,
        kv,
        attn_sink,
        topk_idxs,
        scale,
        cu_seqlens_q,
        cu_seqlens_k,
        bool(return_lse),
        rope_pos,
        rope_cs,
    )


# ============================================================================
# 8. 0-ULP Grouped ``wo_a`` (o_groups=8, o_lora_rank=1024): BF16 & FP8 W8A8
# ============================================================================


@triton.jit(do_not_specialize=["T"])
def _dsv41_grouped_wo_a_bf16_triton_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    T,
    stride_xt,
    stride_xg,
    stride_xk,
    stride_wg,
    stride_wn,
    stride_wk,
    stride_yt,
    stride_yg,
    stride_yn,
    D_IN: tl.constexpr,
    D_OUT: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
) -> None:
    """0-ULP BF16 grouped linear ``[T, G, K] x [G, N, K]^T -> [T, G, N]`` (fixed K=16 order)."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1).to(tl.int64)
    g = tl.program_id(2).to(tl.int64)

    t_i64 = T + tl.zeros((), dtype=tl.int64)
    s_xt = stride_xt + tl.zeros((), dtype=tl.int64)
    s_xg = stride_xg + tl.zeros((), dtype=tl.int64)
    s_xk = stride_xk + tl.zeros((), dtype=tl.int64)
    s_wg = stride_wg + tl.zeros((), dtype=tl.int64)
    s_wn = stride_wn + tl.zeros((), dtype=tl.int64)
    s_wk = stride_wk + tl.zeros((), dtype=tl.int64)
    s_yt = stride_yt + tl.zeros((), dtype=tl.int64)
    s_yg = stride_yg + tl.zeros((), dtype=tl.int64)
    s_yn = stride_yn + tl.zeros((), dtype=tl.int64)

    ot = pid_m * BM + tl.arange(0, BM).to(tl.int64)
    on = pid_n * BN + tl.arange(0, BN).to(tl.int64)
    ok = tl.arange(0, BK).to(tl.int64)
    t_mask = ot < t_i64
    n_mask = on < D_OUT

    w_base = w_ptr + g * s_wg
    x_base = x_ptr + g * s_xg
    acc = tl.zeros((BN, BM), dtype=tl.float32)

    for k0 in range(0, D_IN, BK):
        k = k0 + ok
        k_mask = k < D_IN
        w_nk = tl.load(
            w_base + on[:, None] * s_wn + k[None, :] * s_wk,
            mask=n_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        x_tk = tl.load(
            x_base + ot[:, None] * s_xt + k[None, :] * s_xk,
            mask=t_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        acc = tl.dot(w_nk, tl.trans(x_tk), acc=acc, out_dtype=tl.float32)

    out_tile = tl.trans(acc).to(y_ptr.dtype.element_ty)
    tl.store(
        y_ptr + ot[:, None] * s_yt + g * s_yg + on[None, :] * s_yn,
        out_tile,
        mask=t_mask[:, None] & n_mask[None, :],
    )


if _HAS_SM100_CUTE:

    class _Dsv41GroupedWoAHeadFirstScheduler(TileScheduler):
        """Group-first (L-fastest) CLC persistent scheduler for ``[T, G, K] x [G, N, K]^T``."""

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
                        else cluster_idx_from_block_idx(params.cluster_shape_mnk, loc=loc, ip=ip)[0]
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

    class _Dsv41GroupedWoAQuackSm100(GemmDefaultSm100):
        """Zero-copy 3D batched SM100 ``tcgen05`` GEMM over ``X [T, G, K]`` & ``W [G, N, K]``."""

        def get_scheduler_class(self, varlen_m: bool = False):
            if not varlen_m:
                return _Dsv41GroupedWoAHeadFirstScheduler
            return super().get_scheduler_class(varlen_m=varlen_m)

        def rotate_batch_last(self, mA, mB, mD, mC, epilogue_args, append_batch_if_2d=False):
            mA = layout_utils.select(mA, [0, 2, 1])  # (T, K, G)
            mB = layout_utils.select(mB, [1, 2, 0])  # (N, K, G)
            if const_expr(mD is not None):
                mD = layout_utils.select(mD, [0, 2, 1])  # (T, N, G)
            return mA, mB, mD, mC, epilogue_args

    class _Dsv41GroupedWoALeanSm100:
        """4-warp swapped-AB SM100 ``tcgen05`` grouped GEMM for decode & small ``T`` (0-ULP)."""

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
            mA = layout_utils.select(mW_in, [1, 2, 0])  # (N, K, G) K-major
            mB = layout_utils.select(mX_in, [0, 2, 1])  # (T, K, G) K-major
            mD = layout_utils.select(mY_in, [2, 0, 1])  # (N, T, G)
            self._setup(mA, mB, mD)

            a_smem_layout = cute.select(self.a_smem_layout_staged, mode=[0, 1, 2])
            b_smem_layout = cute.select(self.b_smem_layout_staged, mode=[0, 1, 2])
            g2s_op = cpasync.CopyBulkTensorTileG2SOp(self.cta_group)
            tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
                g2s_op, mA, a_smem_layout, self.mma_tiler, self.tiled_mma, self.cluster_layout_vmnk.shape
            )
            tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
                g2s_op, mB, b_smem_layout, self.mma_tiler, self.tiled_mma, self.cluster_layout_vmnk.shape
            )
            self.num_tma_load_bytes = (
                cute.size_in_bytes(self.a_dtype, a_smem_layout)
                + cute.size_in_bytes(self.b_dtype, b_smem_layout)
            )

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
                copy_A = copy_utils.tma_get_block_copy_fn(tma_atom_a, src_tensor=tCgA, dst_tensor=sA)
                copy_B = copy_utils.tma_get_block_copy_fn(tma_atom_b, src_tensor=tCgB, dst_tensor=sB)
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
                acc_pipeline.producer_acquire(acc_producer_state)
                num_kblocks = cute.size(tCrA, mode=[2])
                tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                peek_full = Boolean(True)
                if 0 < k_tile_cnt:
                    peek_full = ab_pipeline.consumer_try_wait(ab_consumer_state)
                for k_tile in cutlass.range(k_tile_cnt, unroll=1):
                    ab_pipeline.consumer_wait(ab_consumer_state, peek_full)
                    smem_idx = ab_consumer_state.index
                    for kblock_idx in cutlass.range(num_kblocks, unroll_full=True):
                        cute.gemm(
                            tiled_mma,
                            acc,
                            tCrA[None, None, kblock_idx, smem_idx],
                            tCrB[None, None, kblock_idx, smem_idx],
                            acc,
                        )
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

    class _Dsv41GroupedWoAFp8TransposeQuantSm100:
        """Fused ``[T, G, K]`` BF16 -> ``[G * T_pad, K]`` FP8 + packed UE8M0 MN-major scales.

        Eliminates the ``O(T * G * K)`` transpose copy ahead of
        ``deep_gemm.m_grouped_fp8_gemm_nt_contiguous`` while executing the exact
        16-BF16 quarter-warp UE8M0 quantization DAG of ``fp8_quantize_act_1x128``
        (``0-ULP`` identical to ``G=1`` / ``TP=8`` across all ``T``).
        """

        def __init__(self, *, warps_per_cta: int = 8, amax_floor: float = 1e-4) -> None:
            self.warps_per_cta = int(warps_per_cta)
            self.threads = self.warps_per_cta * 32
            self.amax_floor = float(amax_floor)

        @cute.jit
        def __call__(
            self,
            mX: cute.Tensor,
            mQ: cute.Tensor,
            mS: cute.Tensor,
            t_dim: Int32,
            g_dim: Int32,
            t_pad: Int32,
            k_dim: Int32,
            x_st_t: Int64,
            x_st_g: Int64,
            s_stride_k: Int64,
            stream: Any,
        ) -> None:
            total_rows = g_dim * t_pad
            grid_m = cute.ceil_div(total_rows, self.warps_per_cta)
            s_cols = cute.size(mS, mode=[1])
            self.kernel(
                mX,
                mQ,
                mS,
                t_dim,
                g_dim,
                t_pad,
                k_dim,
                x_st_t,
                x_st_g,
                s_stride_k,
            ).launch(
                grid=(grid_m, s_cols, 1),
                block=(self.threads, 1, 1),
                stream=stream,
                use_pdl=True,
            )

        @cute.kernel
        def kernel(
            self,
            mX: cute.Tensor,
            mQ: cute.Tensor,
            mS: cute.Tensor,
            t_dim: Int32,
            g_dim: Int32,
            t_pad: Int32,
            k_dim: Int32,
            x_st_t: Int64,
            x_st_g: Int64,
            s_stride_k: Int64,
        ) -> None:
            tidx, _, _ = cute.arch.thread_idx()
            pid_m, pid_k4, _ = cute.arch.block_idx()
            warp_id = tidx >> Int32(5)
            lane_id = tidx & Int32(31)
            qw = lane_id >> Int32(3)
            sl = lane_id & Int32(7)

            out_row = Int64(pid_m) * Int64(self.warps_per_cta) + Int64(warp_id)
            t_pad64 = Int64(t_pad)
            total_rows = Int64(g_dim) * t_pad64
            cute.arch.griddepcontrol_wait()
            if out_row < total_rows:
                grp = out_row // t_pad64
                tok = out_row - grp * t_pad64
                k64 = Int64(k_dim)
                k_blocks = k64 >> Int64(7)
                pk4 = Int64(pid_k4)
                k_blk = (pk4 << Int64(2)) + Int64(qw)
                q_addr = (
                    Int64(mQ.iterator.toint())
                    + out_row * k64
                    + (k_blk << Int64(7))
                    + Int64(sl << Int32(4))
                )
                s_addr = (
                    Int64(mS.iterator.toint())
                    + (pk4 * s_stride_k + out_row) * Int64(4)
                )

                if tok < Int64(t_dim):
                    u0 = Uint32(0)
                    u1 = Uint32(0)
                    u2 = Uint32(0)
                    u3 = Uint32(0)
                    u4 = Uint32(0)
                    u5 = Uint32(0)
                    u6 = Uint32(0)
                    u7 = Uint32(0)
                    if k_blk < k_blocks:
                        x_addr = (
                            Int64(mX.iterator.toint())
                            + (tok * x_st_t + grp * x_st_g) * Int64(2)
                            + (k_blk << Int64(8))
                            + Int64(sl << Int32(5))
                        )
                        u0, u1, u2, u3 = ld_global_v4_u32(x_addr)
                        u4, u5, u6, u7 = ld_global_v4_u32(x_addr + Int64(16))
                    q0, q1, q2, q3, e_raw = fp8_quant16_bf16_qwarp_ue8m0(
                        u0, u1, u2, u3, u4, u5, u6, u7, amax_floor=self.amax_floor
                    )
                    e_valid = Uint32(0)
                    if k_blk < k_blocks:
                        st_global_cs_v4_u32(q_addr, q0, q1, q2, q3)
                        e_valid = e_raw
                    packed = fp8_pack_qwarp_exps(e_valid)
                    if lane_id == Int32(0):
                        st_global_cs_u32(s_addr, packed)
                else:
                    z0 = Uint32(0)
                    if k_blk < k_blocks:
                        st_global_cs_v4_u32(q_addr, z0, z0, z0, z0)
                    if lane_id == Int32(0):
                        st_global_cs_u32(s_addr, z0)
            cute.arch.griddepcontrol_launch_dependents()

    class _Dsv41GroupedWoAFp8ColQuantSm100:
        """Fused strided ``[T, G, C]`` BF16 -> ``[G * T_pad, C]`` 128x1 col-quant FP8 + K-grouped UE8M0 scales.

        Physical schedule (SM100/B200): 256 threads (8 warps = 16 half-warps),
        32.5 KiB SMEM (up to 6 CTAs/SM), grid ``(G * sf_per_group, C // 128, 1)``, PDL:
        - Reads strided ``[T, G, C]`` directly via 128-bit ``cp.async.cg.L2::256B``
          into XOR-swizzled ``s_x[128, 128]`` BF16 SMEM (zero-filling ``tok >= T``
          padding rows in-place, eliminating all ``_dsv41_strided_row_copy`` launches).
        - Runs bank-conflict-free intra-warp col-amax reduction matching
          ``_Sm100GatherColQuantCute`` (``amax_floor = UE8M0_AMAX_FLOOR_BWD = 1e-12``).
        - Emits contiguous ``mOutQ [G * T_pad, C]`` FP8 and compacted K-grouped
          ``mOutS [G * sf_per_group, C]`` packed INT32 UE8M0 scales directly ready
          for ``deep_gemm.k_grouped_fp8_gemm_tn_contiguous(..., use_psum_layout=True)``.
        """

        def __init__(self, *, amax_floor: float = UE8M0_AMAX_FLOOR_BWD) -> None:
            self.amax_floor = float(amax_floor)

        @cute.jit
        def __call__(
            self,
            mSrc: cute.Tensor,
            mOutQ: cute.Tensor,
            mOutS: cute.Tensor,
            t_dim: Int32,
            g_dim: Int32,
            t_pad: Int32,
            sf_per_group: Int32,
            c_dim: Int32,
            src_st_t: Int64,
            src_st_g: Int64,
            stream: Any,
        ) -> None:
            total_sf = g_dim * sf_per_group
            grid_y = c_dim >> Int32(7)
            self.kernel(
                mSrc,
                mOutQ,
                mOutS,
                t_dim,
                t_pad,
                sf_per_group,
                c_dim,
                src_st_t,
                src_st_g,
            ).launch(
                grid=(total_sf, grid_y, 1),
                block=(256, 1, 1),
                stream=stream,
                use_pdl=True,
            )

        @cute.kernel
        def kernel(
            self,
            mSrc: cute.Tensor,
            mOutQ: cute.Tensor,
            mOutS: cute.Tensor,
            t_dim: Int32,
            t_pad: Int32,
            sf_per_group: Int32,
            c_dim: Int32,
            src_st_t: Int64,
            src_st_g: Int64,
        ) -> None:
            tidx, _, _ = cute.arch.thread_idx()
            p_idx, cb_idx, _ = cute.arch.block_idx()

            # SMEM (32.5 KiB): s_x[128, 64 u32] (32768B) + s_inv[128 f32] (512B).
            smem_ptr = cute.arch.alloc_smem(Uint8, 32768 + 512, alignment=128)
            s_x_base = Uint32(smem_ptr.toint())
            s_inv_base = s_x_base + Uint32(32768)

            cute.arch.griddepcontrol_wait()

            grp = p_idx // sf_per_group
            p_in_g = p_idx - grp * sf_per_group
            tok_p_base = p_in_g << Int32(9)
            pad_row_base = Int64(grp) * Int64(t_pad) + Int64(tok_p_base)
            grp_off_elems = Int64(grp) * src_st_g
            c64 = Int64(c_dim)
            c_base = Int64(cb_idx) << Int64(7)
            src_base = Int64(mSrc.iterator.toint())
            outq_base = Int64(mOutQ.iterator.toint())
            outs_base = Int64(mOutS.iterator.toint())

            hw = tidx >> Int32(4)      # 0..15 half-warps
            hl = tidx & Int32(15)      # 0..15 (8 BF16 elems/lane)
            warp_id = tidx >> Int32(5)
            lane_id = tidx & Int32(31)

            packed_sf0 = Uint32(0)
            packed_sf1 = Uint32(0)

            sub = Int32(0)
            while sub < Int32(4):
                sub_off = sub << Int32(7)
                sub_tok = tok_p_base + sub_off
                if sub_tok < t_pad:
                    # 1. Stage 128x128 tile into XOR-swizzled SMEM via cp.async.cg.L2::256B.
                    st_0 = Int32(0)
                    while st_0 < Int32(8):
                        r = hw + (st_0 << Int32(4))
                        swz = (r >> Int32(5)) << Int32(5)
                        sm_addr = s_x_base + Uint32((r << Int32(8)) + ((hl << Int32(4)) ^ swz))
                        tok = sub_tok + r
                        if tok < t_dim:
                            x_addr = (
                                src_base
                                + (
                                    Int64(tok) * src_st_t
                                    + grp_off_elems
                                    + c_base
                                    + Int64(hl << Int32(3))
                                )
                                * Int64(2)
                            )
                            cp_async_cg_256(sm_addr, x_addr)
                        else:
                            st_shared_v4_u32(sm_addr, Uint32(0), Uint32(0), Uint32(0), Uint32(0))
                        st_0 = st_0 + Int32(1)
                    cp_async_commit()
                    cp_async_wait_group(0)
                    cute.arch.barrier()

                    # 2. Bank-conflict-free intra-warp 128x1 column amax reduction.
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
                        inv0, exp0 = fp8_ue8m0_from_amax_f32(mx0, amax_floor=self.amax_floor)
                        inv1, exp1 = fp8_ue8m0_from_amax_f32(mx1, amax_floor=self.amax_floor)
                        st_shared_f32(s_inv_base + Uint32(col_u32 << Int32(3)), inv0)
                        st_shared_f32(s_inv_base + Uint32((col_u32 << Int32(3)) + Int32(4)), inv1)
                        sub_sh = Uint32(sub << Int32(3))
                        packed_sf0 = packed_sf0 | (exp0 << sub_sh)
                        packed_sf1 = packed_sf1 | (exp1 << sub_sh)
                    cute.arch.barrier()

                    # 3. Quantize 128x128 tile from SMEM -> 64-bit streaming FP8 stores.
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
                        dst_row = pad_row_base + Int64(sub_off + r)
                        q_addr = outq_base + dst_row * c64 + c_base + Int64(hl << Int32(3))
                        st_global_cs_v2_u32(q_addr, q0, q1)
                        st_q = st_q + Int32(1)
                    cute.arch.barrier()
                sub = sub + Int32(1)

            # 4. Coalesced store of compacted K-grouped packed INT32 UE8M0 scales.
            if (lane_id >> Int32(3)) == Int32(0):
                col_u32 = (warp_id << Int32(3)) + (lane_id & Int32(7))
                sf_addr = (
                    outs_base
                    + (Int64(p_idx) * c64 + c_base + Int64(col_u32 << Int32(1))) * Int64(4)
                )
                st_global_cs_u32(sf_addr, packed_sf0)
                st_global_cs_u32(sf_addr + Int64(4), packed_sf1)

            cute.arch.griddepcontrol_launch_dependents()

    class _Dsv41GroupedWoAUntransposeSm100:
        """Vectorized 128-bit ``[G * T_pad, N]`` BF16 -> ``[T, G, N]`` BF16 copy (PDL)."""

        def __init__(self) -> None:
            self.threads = 128

        @cute.jit
        def __call__(
            self,
            mSrc: cute.Tensor,
            mDst: cute.Tensor,
            t_dim: Int32,
            g_dim: Int32,
            t_pad: Int32,
            n_dim: Int32,
            stream: Any,
        ) -> None:
            self.kernel(mSrc, mDst, t_dim, g_dim, t_pad, n_dim).launch(
                grid=(t_dim, g_dim, 1),
                block=(self.threads, 1, 1),
                stream=stream,
                use_pdl=True,
            )

        @cute.kernel
        def kernel(
            self,
            mSrc: cute.Tensor,
            mDst: cute.Tensor,
            t_dim: Int32,
            g_dim: Int32,
            t_pad: Int32,
            n_dim: Int32,
        ) -> None:
            tidx, _, _ = cute.arch.thread_idx()
            tok, grp, _ = cute.arch.block_idx()
            cute.arch.griddepcontrol_wait()
            if tok < t_dim and grp < g_dim:
                tok64 = Int64(tok)
                grp64 = Int64(grp)
                n64 = Int64(n_dim)
                src_row = grp64 * Int64(t_pad) + tok64
                dst_row = tok64 * Int64(g_dim) + grp64
                src_base = Int64(mSrc.iterator.toint()) + src_row * n64 * Int64(2)
                dst_base = Int64(mDst.iterator.toint()) + dst_row * n64 * Int64(2)
                col = Int32(tidx) * Int32(8)
                while col < n_dim:
                    off_b = Int64(col) * Int64(2)
                    v0, v1, v2, v3 = ld_global_cs_v4_u32(src_base + off_b)
                    st_global_cs_v4_u32(dst_base + off_b, v0, v1, v2, v3)
                    col = col + Int32(self.threads * 8)
            cute.arch.griddepcontrol_launch_dependents()

    _GROUPED_WOA_QUACK_EPI_STATIC = GemmDefaultEpiMixin.EpilogueArguments(
        alpha=None,
        beta=None,
        mRowVecBroadcast=None,
        mColVecBroadcast=None,
        add_to_output=None,
        rounding_mode=None,
        sr_seed=None,
    )


def _get_grouped_woa_lean_cute_kernel(tile_n: int) -> Any:
    occ = 2 if tile_n <= 32 else 1
    key = ("dsv41_grouped_woa_lean_sm100_v1", int(tile_n), 64, occ)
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
            t_sym, g_sym, k_sym, n_sym = (
                cute.sym_int(),
                cute.sym_int(),
                cute.sym_int(),
                cute.sym_int(),
            )
            mX = _quack_fake_tensor(bf16, (t_sym, g_sym, k_sym), divisibility=8, leading_dim=2)
            mW = _quack_fake_tensor(bf16, (g_sym, n_sym, k_sym), divisibility=8, leading_dim=2)
            mY = _quack_fake_tensor(bf16, (t_sym, g_sym, n_sym), divisibility=8, leading_dim=2)
            return cute.compile(
                _Dsv41GroupedWoALeanSm100(tile_n=int(tile_n), tile_k=64, occupancy=occ),
                mX,
                mW,
                mY,
                make_fake_stream(),
                options=_GROUPED_WOA_AOT_OPTS,
            )

        fn = load_or_compile_cute_aot(
            key_parts=key,
            source_files=(Path(__file__).resolve(),),
            compile_options=_GROUPED_WOA_AOT_OPTS,
            cuda_arch="sm_100a",
            enable_tvm_ffi=True,
            build_fn=_build,
        )
        cache[key] = fn
        return fn


def _get_grouped_woa_quack_cute_kernel(spec_key: str) -> Any:
    tile_m, tile_n, tile_k, cluster_m, cluster_n = _GROUPED_WOA_QUACK_SPECS[spec_key]
    key = ("dsv41_grouped_woa_quack_hf_sm100_v1", spec_key)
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
            t_sym, g_sym, k_sym, n_sym = (
                cute.sym_int(),
                cute.sym_int(),
                cute.sym_int(),
                cute.sym_int(),
            )
            mX = _quack_fake_tensor(bf16, (t_sym, g_sym, k_sym), divisibility=8, leading_dim=2)
            mW = _quack_fake_tensor(bf16, (g_sym, n_sym, k_sym), divisibility=8, leading_dim=2)
            mY = _quack_fake_tensor(bf16, (t_sym, g_sym, n_sym), divisibility=8, leading_dim=2)
            gemm_obj = _Dsv41GroupedWoAQuackSm100(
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
                _GROUPED_WOA_QUACK_EPI_STATIC,
                sched_compile,
                None,
                make_fake_stream(),
                None,
                None,
                options=_GROUPED_WOA_AOT_OPTS,
            )

        fn = load_or_compile_cute_aot(
            key_parts=key,
            source_files=(Path(__file__).resolve(),),
            compile_options=_GROUPED_WOA_AOT_OPTS,
            cuda_arch="sm_100a",
            enable_tvm_ffi=True,
            build_fn=_build,
        )
        cache[key] = fn
        return fn


def _get_grouped_woa_quack_sched_runtime(device: torch.device, cluster_size: int) -> Any:
    dev_idx = 0 if device.index is None else int(device.index)
    key = ("dsv41_grouped_woa_quack_sched_rt", dev_idx, int(cluster_size))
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


def _is_tma_aligned_3d(t: torch.Tensor, *, leading_dim: int = 2) -> bool:
    if (t.data_ptr() & 15) != 0 or t.stride(leading_dim) != 1:
        return False
    for d in range(3):
        if d != leading_dim and (t.stride(d) & 7) != 0:
            return False
    return True


def _normalize_grouped_woa_inputs(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    n_groups: int | None,
    fn_name: str,
    allow_fp8_weight: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, int, int, int, int, tuple[int, ...], bool]:
    if not x.is_cuda or not weight.is_cuda:
        raise ValueError(f"{fn_name} requires CUDA tensors")
    if x.device != weight.device:
        raise ValueError(f"{fn_name} inputs must share the same CUDA device")
    if x.dtype != torch.bfloat16:
        raise ValueError(f"{fn_name} requires BF16 x, got {x.dtype}")
    if x.ndim < 3:
        raise ValueError(f"{fn_name} requires x shaped [..., G, K], got {tuple(x.shape)}")
    lead_shape = tuple(int(s) for s in x.shape[:-2])
    g_dim = int(x.shape[-2])
    k_dim = int(x.shape[-1])
    if n_groups is not None and int(n_groups) != g_dim:
        raise ValueError(f"{fn_name}: n_groups={n_groups} != x.shape[-2]={g_dim}")

    allowed_w_dtypes = (torch.bfloat16, torch.float8_e4m3fn) if allow_fp8_weight else (torch.bfloat16,)
    if weight.dtype not in allowed_w_dtypes:
        raise ValueError(f"{fn_name} weight dtype {weight.dtype} not in {allowed_w_dtypes}")

    weight_was_2d = weight.ndim == 2
    if weight.ndim == 3:
        if int(weight.shape[0]) != g_dim or int(weight.shape[2]) != k_dim:
            raise ValueError(
                f"{fn_name} weight shape {tuple(weight.shape)} incompatible with x {tuple(x.shape)}"
            )
        n_dim = int(weight.shape[1])
        w_3d = weight
    elif weight.ndim == 2:
        if int(weight.shape[1]) != k_dim or g_dim <= 0 or (int(weight.shape[0]) % g_dim) != 0:
            raise ValueError(
                f"{fn_name} 2D weight shape {tuple(weight.shape)} incompatible with G={g_dim}, K={k_dim}"
            )
        n_dim = int(weight.shape[0]) // g_dim
        w_3d = weight.reshape(g_dim, n_dim, k_dim)
    else:
        raise ValueError(
            f"{fn_name} weight must be 3D [G, N, K] or 2D [G*N, K], got {tuple(weight.shape)}"
        )

    t_dim = 1
    for s in lead_shape:
        t_dim *= s
    x_3d = x.reshape(t_dim, g_dim, k_dim)
    return x_3d, w_3d, t_dim, g_dim, n_dim, k_dim, lead_shape, weight_was_2d


def _select_sm100_grouped_woa_bf16_route(
    t_dim: int,
    g_dim: int,
    n_dim: int,
    n_sms: int,
) -> tuple[str, int | str] | None:
    n_tiles_64 = (n_dim + 63) // 64
    occ2_cap = 2 * n_sms
    if t_dim <= 8 and g_dim * n_tiles_64 <= occ2_cap:
        return ("lean", 8)
    if t_dim <= 16 and g_dim * n_tiles_64 <= occ2_cap:
        return ("lean", 16)
    if t_dim <= 32 and g_dim * n_tiles_64 <= occ2_cap:
        return ("lean", 32)
    if t_dim <= 64:
        if g_dim * n_tiles_64 * ((t_dim + 31) // 32) <= n_sms:
            return ("lean", 32)
        if g_dim * n_tiles_64 <= n_sms:
            return ("lean", 64)
    elif t_dim <= 128 and g_dim * n_tiles_64 * ((t_dim + 63) // 64) <= n_sms:
        return ("lean", 64)

    if t_dim <= 256:
        spec_key = "q128_c11"
    elif n_dim >= 512 and t_dim >= 512:
        spec_key = "q256_c22"
    else:
        spec_key = "q256_c21"

    tile_m, tile_n, _, cluster_m, cluster_n = _GROUPED_WOA_QUACK_SPECS[spec_key]
    m_clusters = (t_dim + tile_m - 1) // tile_m
    n_clusters = ((n_dim + tile_n - 1) // tile_n + cluster_n - 1) // cluster_n
    if m_clusters * n_clusters > 65535 or g_dim * cluster_m > 65535:
        return None
    return ("quack", spec_key)


def _launch_grouped_woa_bf16_fwd(x_3d: torch.Tensor, w_3d: torch.Tensor) -> torch.Tensor:
    t_dim, g_dim, k_dim = int(x_3d.shape[0]), int(x_3d.shape[1]), int(x_3d.shape[2])
    n_dim = int(w_3d.shape[1])
    out = torch.empty((t_dim, g_dim, n_dim), device=x_3d.device, dtype=torch.bfloat16)
    if t_dim == 0 or g_dim == 0 or n_dim == 0:
        return out
    if k_dim == 0:
        out.zero_()
        return out

    # SM100 CuTe tcgen05 fast path (sequential UMMA_K=16 FP32 -> 0-ULP across G=1==G=8, T=1==T=N).
    if (
        _HAS_SM100_CUTE
        and is_sm100(x_3d.device)
        and (k_dim & 7) == 0
        and (n_dim & 7) == 0
    ):
        route = _select_sm100_grouped_woa_bf16_route(t_dim, g_dim, n_dim, sm_count(x_3d.device))
        if route is not None:
            x_buf = x_3d if _is_tma_aligned_3d(x_3d, leading_dim=2) else x_3d.contiguous().clone()
            w_buf = w_3d if _is_tma_aligned_3d(w_3d, leading_dim=2) else w_3d.contiguous().clone()
            kind, spec = route
            with torch.cuda.device(x_buf.device):
                if kind == "lean":
                    fn = _get_grouped_woa_lean_cute_kernel(int(spec))
                    fn(x_buf, w_buf, out)
                else:
                    spec_key = str(spec)
                    _, _, _, cluster_m, cluster_n = _GROUPED_WOA_QUACK_SPECS[spec_key]
                    fn = _get_grouped_woa_quack_cute_kernel(spec_key)
                    sched_rt = _get_grouped_woa_quack_sched_runtime(
                        x_buf.device, cluster_m * cluster_n
                    )
                    fn(
                        x_buf,
                        w_buf,
                        out,
                        None,
                        _GROUPED_WOA_QUACK_EPI_STATIC,
                        sched_rt,
                        None,
                        None,
                        None,
                    )
            return out

    x_buf = x_3d if x_3d.stride(2) == 1 else x_3d.contiguous()
    w_buf = w_3d if w_3d.stride(2) == 1 else w_3d.contiguous()
    bk = 64
    if t_dim <= 16:
        bm, bn, stages = 16, 64, 2
    elif t_dim <= 64:
        bm, bn, stages = 32, 64, 2
    else:
        bm = 64
        bn = 128 if n_dim >= 128 else 64
        stages = 3
    grid = (triton.cdiv(t_dim, bm), triton.cdiv(n_dim, bn), g_dim)
    with torch.cuda.device(x_buf.device):
        _dsv41_grouped_wo_a_bf16_triton_kernel[grid](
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


class _Dsv41GroupedWoABf16Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x_3d: torch.Tensor, w_3d: torch.Tensor) -> torch.Tensor:
        out = _launch_grouped_woa_bf16_fwd(x_3d, w_3d)
        ctx.save_for_backward(x_3d, w_3d)
        return out

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        need_dx, need_dw = bool(ctx.needs_input_grad[0]), bool(ctx.needs_input_grad[1])
        if not (need_dx or need_dw):
            return None, None
        if grad_output.is_cuda:
            torch.cuda.set_device(grad_output.device)
        x_3d, w_3d = ctx.saved_tensors
        t_dim, g_dim, k_dim = int(x_3d.shape[0]), int(x_3d.shape[1]), int(x_3d.shape[2])
        n_dim = int(w_3d.shape[1])
        if t_dim == 0 or g_dim == 0 or k_dim == 0 or n_dim == 0:
            dx = torch.zeros_like(x_3d) if need_dx else None
            dw = torch.zeros_like(w_3d) if need_dw else None
            return dx, dw

        dy = grad_output.reshape(t_dim, g_dim, n_dim)
        if dy.dtype != w_3d.dtype:
            dy = dy.to(w_3d.dtype)
        dy_c = dy if dy.is_contiguous() else dy.contiguous()

        dx: torch.Tensor | None = None
        dw: torch.Tensor | None = None
        if need_dx:
            dx = torch.empty((t_dim, g_dim, k_dim), device=dy_c.device, dtype=dy_c.dtype)
            w_c = w_3d if w_3d.stride(2) == 1 else w_3d.contiguous()
            torch.bmm(dy_c.transpose(0, 1), w_c, out=dx.transpose(0, 1))
            if dx.dtype != x_3d.dtype:
                dx = dx.to(x_3d.dtype)
        if need_dw:
            x_c = x_3d if x_3d.is_contiguous() else x_3d.contiguous()
            if x_c.dtype != dy_c.dtype:
                x_c = x_c.to(dy_c.dtype)
            dw = torch.bmm(dy_c.permute(1, 2, 0), x_c.transpose(0, 1))
            if dw.dtype != w_3d.dtype:
                dw = dw.to(w_3d.dtype)
        return dx, dw


def dsv41_grouped_wo_a_bf16(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    n_groups: int | None = None,
) -> torch.Tensor:
    """0-ULP BF16 grouped ``wo_a`` projection ``[..., G, 4096] x [G, 1024, 4096]^T``.

    Bitwise identical (``diff_bits == 0``) between ``TP=1 (G=8)`` and
    ``TP=8 (G=1)`` and across ``T=1`` vs ``T=4096`` (``P == D == F``).
    Accepts 3D ``[G, N, K]`` or 2D ``[G * N, K]`` weights and arbitrary leading
    dimensions on ``x``.
    """
    x_3d, w_3d, _, g_dim, n_dim, _, lead_shape, _ = _normalize_grouped_woa_inputs(
        x, weight, n_groups=n_groups, fn_name="dsv41_grouped_wo_a_bf16"
    )
    if torch.is_grad_enabled() and (x_3d.requires_grad or w_3d.requires_grad):
        out_3d = _Dsv41GroupedWoABf16Fn.apply(x_3d, w_3d)
    else:
        out_3d = _launch_grouped_woa_bf16_fwd(x_3d, w_3d)
    return out_3d.reshape(*lead_shape, g_dim, n_dim)


def _get_grouped_woa_fp8_transpose_quant_cute_kernel(
    *, amax_floor: float = 1e-4
) -> Any:
    floor_val = float(amax_floor)
    key: tuple[Any, ...] = (
        ("dsv41_grouped_woa_fp8_tquant_sm100_v1",)
        if floor_val == UE8M0_AMAX_FLOOR_FWD
        else ("dsv41_grouped_woa_fp8_tquant_sm100_v1", floor_val)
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
            s0, s1, s2, s3, s4 = (
                cute.sym_int(),
                cute.sym_int(),
                cute.sym_int(),
                cute.sym_int(),
                cute.sym_int(),
            )
            mX = cute.runtime.make_fake_tensor(
                cutlass.BFloat16,
                (s0, s1, s2),
                stride=(cute.sym_int64(divisibility=8), cute.sym_int64(divisibility=8), 1),
                assumed_align=16,
            )
            mQ = cute.runtime.make_fake_tensor(
                cutlass.Float8E4M3FN,
                (s3, s2),
                stride=(cute.sym_int64(divisibility=16), 1),
                assumed_align=16,
            )
            mS = cute.runtime.make_fake_tensor(
                cutlass.Int32,
                (s3, s4),
                stride=(1, cute.sym_int64()),
                assumed_align=16,
            )
            obj = _Dsv41GroupedWoAFp8TransposeQuantSm100(amax_floor=floor_val)
            return cute.compile(
                obj,
                mX,
                mQ,
                mS,
                Int32(0),
                Int32(0),
                Int32(0),
                Int32(0),
                Int64(0),
                Int64(0),
                Int64(0),
                cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
                options=_CUTE_COMPILE_OPTS,
            )

        fn = load_or_compile_cute_aot(
            key_parts=key,
            source_files=_AOT_SOURCES,
            compile_options=_CUTE_COMPILE_OPTS,
            cuda_arch="sm_100a",
            enable_tvm_ffi=True,
            build_fn=_build,
        )
        cache[key] = fn
        return fn


def _get_grouped_woa_fp8_col_quant_cute_kernel() -> Any:
    key = ("dsv41_grouped_woa_fp8_col_quant_sm100_v1",)
    lock, cache = _compiled_cache()
    cached = cache.get(key)
    if cached is not None:
        return cached
    with lock:
        cached = cache.get(key)
        if cached is not None:
            return cached

        def _build() -> Any:
            s0, s1, s2, s3, s4 = (
                cute.sym_int(),
                cute.sym_int(),
                cute.sym_int(),
                cute.sym_int(),
                cute.sym_int(),
            )
            mSrc = cute.runtime.make_fake_tensor(
                cutlass.BFloat16,
                (s0, s1, s2),
                stride=(cute.sym_int64(divisibility=8), cute.sym_int64(divisibility=8), 1),
                assumed_align=16,
            )
            mOutQ = cute.runtime.make_fake_tensor(
                cutlass.Float8E4M3FN,
                (s3, s2),
                stride=(cute.sym_int64(divisibility=16), 1),
                assumed_align=16,
            )
            mOutS = cute.runtime.make_fake_tensor(
                cutlass.Int32,
                (s4, s2),
                stride=(cute.sym_int64(divisibility=16), 1),
                assumed_align=16,
            )
            obj = _Dsv41GroupedWoAFp8ColQuantSm100(amax_floor=UE8M0_AMAX_FLOOR_BWD)
            return cute.compile(
                obj,
                mSrc,
                mOutQ,
                mOutS,
                Int32(0),
                Int32(0),
                Int32(0),
                Int32(0),
                Int32(0),
                Int64(0),
                Int64(0),
                cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
                options=_CUTE_COMPILE_OPTS,
            )

        fn = load_or_compile_cute_aot(
            key_parts=key,
            source_files=_AOT_SOURCES,
            compile_options=_CUTE_COMPILE_OPTS,
            cuda_arch="sm_100a",
            enable_tvm_ffi=True,
            build_fn=_build,
        )
        cache[key] = fn
        return fn


def _get_grouped_woa_untranspose_cute_kernel() -> Any:
    key = ("dsv41_grouped_woa_untranspose_sm100_v1",)
    lock, cache = _compiled_cache()
    cached = cache.get(key)
    if cached is not None:
        return cached
    with lock:
        cached = cache.get(key)
        if cached is not None:
            return cached

        def _build() -> Any:
            s0, s1, s2, s3 = cute.sym_int(), cute.sym_int(), cute.sym_int(), cute.sym_int()
            mSrc = cute.runtime.make_fake_tensor(
                cutlass.BFloat16,
                (s0, s1),
                stride=(cute.sym_int64(divisibility=8), 1),
                assumed_align=16,
            )
            mDst = cute.runtime.make_fake_tensor(
                cutlass.BFloat16,
                (s2, s3, s1),
                stride=(cute.sym_int64(divisibility=8), cute.sym_int64(divisibility=8), 1),
                assumed_align=16,
            )
            obj = _Dsv41GroupedWoAUntransposeSm100()
            return cute.compile(
                obj,
                mSrc,
                mDst,
                Int32(0),
                Int32(0),
                Int32(0),
                Int32(0),
                cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
                options=_CUTE_COMPILE_OPTS,
            )

        fn = load_or_compile_cute_aot(
            key_parts=key,
            source_files=_AOT_SOURCES,
            compile_options=_CUTE_COMPILE_OPTS,
            cuda_arch="sm_100a",
            enable_tvm_ffi=True,
            build_fn=_build,
        )
        cache[key] = fn
        return fn


def _ensure_mn_major_fp8_scale_2d(scale_2d: torch.Tensor) -> torch.Tensor:
    if int(scale_2d.shape[-2]) > 1 and scale_2d.stride(-2) != 1:
        return scale_2d.transpose(-2, -1).contiguous().transpose(-2, -1)
    return scale_2d


def _ensure_mn_major_fp8_scale_3d(scale_3d: torch.Tensor) -> torch.Tensor:
    if int(scale_3d.shape[-2]) > 1 and scale_3d.stride(-2) != 1:
        return scale_3d.transpose(-2, -1).contiguous().transpose(-2, -1)
    return scale_3d


def _run_grouped_woa_fp8_prequant(
    x_3d: torch.Tensor,
    w_fp8: torch.Tensor,
    w_scale: torch.Tensor,
    *,
    use_ue8m0: bool = True,
) -> torch.Tensor:
    """Run ``0-ULP`` ``1x128/128x128`` UE8M0 FP8 W8A8 grouped ``wo_a`` matching ``G=1 == G=8``."""
    t_dim, g_dim, k_dim = int(x_3d.shape[0]), int(x_3d.shape[1]), int(x_3d.shape[2])
    n_dim = int(w_fp8.shape[1])
    if not sm100_fp8_linear_eligible(k_dim, n_dim):
        raise ValueError(
            f"dsv41_grouped_wo_a_fp8 requires K%128==0 and N%64==0 (N>=64), got K={k_dim}, N={n_dim}"
        )
    if not use_ue8m0:
        raise ValueError(
            "SM100 DeepGEMM FP8 W8A8 requires UE8M0 hardware scales (use_ue8m0=True)"
        )
    dev = x_3d.device
    if not is_sm100(dev):
        raise RuntimeError("dsv41_grouped_wo_a_fp8 requires SM100 CUDA tensors")
    if t_dim == 0 or g_dim == 0 or n_dim == 0:
        return torch.empty((t_dim, g_dim, n_dim), device=dev, dtype=torch.bfloat16)

    # G == 1 (TP=8 rollout): zero-copy direct sm100_fp8_linear_forward (Lean CuTe small-M / DeepGEMM).
    if g_dim == 1:
        x_2d = x_3d.reshape(t_dim, k_dim)
        if not x_2d.is_contiguous():
            x_2d = x_2d.contiguous()
        w_q0 = w_fp8[0] if w_fp8[0].is_contiguous() else w_fp8[0].contiguous()
        w_s0 = _ensure_mn_major_fp8_scale_2d(w_scale[0])
        out_2d = sm100_fp8_linear_forward(
            x_2d,
            w_q0,
            w_s0,
            use_ue8m0=True,
        )
        return out_2d.unsqueeze(1)

    # G > 1 (TP=1 training): fused SM100 CuTe transpose+quant -> single-launch
    # deep_gemm.m_grouped_fp8_gemm_nt_contiguous -> vectorized 128-bit untranspose.
    # Verified 0-ULP (diff_bits == 0) identical to G=1 sm100_fp8_linear_forward across all T.
    if (
        _HAS_SM100_CUTE
        and (k_dim & 127) == 0
        and (n_dim & 7) == 0
        and w_scale.dtype is torch.int32
    ):
        try:
            import deep_gemm

            m_grouped_fn = getattr(deep_gemm, "m_grouped_fp8_gemm_nt_contiguous", None)
        except Exception:
            m_grouped_fn = None
        if m_grouped_fn is not None:
            t_pad = ((t_dim + 127) // 128) * 128
            total_rows = g_dim * t_pad
            s_cols = (k_dim + 511) >> 9
            x_in = x_3d if _is_tma_aligned_3d(x_3d, leading_dim=2) else x_3d.contiguous().clone()
            w_fp8_c = w_fp8 if w_fp8.is_contiguous() else w_fp8.contiguous()
            w_scale_mn = _ensure_mn_major_fp8_scale_3d(w_scale)

            cur_dev = torch.cuda.current_device()
            dev_idx = dev.index if dev.index is not None else cur_dev
            dev_ctx = torch.cuda.device(dev) if dev_idx != cur_dev else contextlib.nullcontext()
            with dev_ctx:
                q_fp8 = torch.empty((total_rows, k_dim), device=dev, dtype=torch.float8_e4m3fn)
                s_i32 = torch.empty_strided(
                    (total_rows, s_cols), (1, total_rows), device=dev, dtype=torch.int32
                )
                m_indices = torch.arange(g_dim, device=dev, dtype=torch.int32).repeat_interleave(
                    t_pad
                )
                y_flat = torch.empty((total_rows, n_dim), device=dev, dtype=torch.bfloat16)
                out_3d = torch.empty((t_dim, g_dim, n_dim), device=dev, dtype=torch.bfloat16)
                tquant_fn = _get_grouped_woa_fp8_transpose_quant_cute_kernel()
                tquant_fn(
                    x_in,
                    q_fp8,
                    s_i32,
                    t_dim,
                    g_dim,
                    t_pad,
                    k_dim,
                    int(x_in.stride(0)),
                    int(x_in.stride(1)),
                    int(s_i32.stride(1)),
                )
                m_grouped_fn((q_fp8, s_i32), (w_fp8_c, w_scale_mn), y_flat, m_indices)
                untr_fn = _get_grouped_woa_untranspose_cute_kernel()
                untr_fn(y_flat, out_3d, t_dim, g_dim, t_pad, n_dim)
            return out_3d

    # Exact fallback for g_dim > 1: per-group sm100_fp8_linear_forward (0-ULP identical to G=1).
    x_c = x_3d if x_3d.stride(2) == 1 else x_3d.contiguous()
    out_3d = torch.empty((t_dim, g_dim, n_dim), device=dev, dtype=torch.bfloat16)
    x_g_buf = torch.empty((t_dim, k_dim), device=dev, dtype=x_c.dtype)
    out_g_buf = torch.empty((t_dim, n_dim), device=dev, dtype=torch.bfloat16)
    cur_dev = torch.cuda.current_device()
    dev_idx = dev.index if dev.index is not None else cur_dev
    dev_ctx = torch.cuda.device(dev) if dev_idx != cur_dev else contextlib.nullcontext()
    with dev_ctx:
        for g in range(g_dim):
            w_qg = w_fp8[g] if w_fp8[g].is_contiguous() else w_fp8[g].contiguous()
            w_sg = _ensure_mn_major_fp8_scale_2d(w_scale[g])
            _dsv41_strided_row_copy(x_c[:, g, :], x_g_buf)
            sm100_fp8_linear_forward(
                x_g_buf,
                w_qg,
                w_sg,
                use_ue8m0=True,
                out=out_g_buf,
            )
            _dsv41_strided_row_copy(out_g_buf, out_3d[:, g, :])
    return out_3d


@triton.jit(do_not_specialize=["num_rows"])
def _dsv41_strided_row_copy_kernel(
    src_ptr,
    dst_ptr,
    num_rows,
    src_stride_r,
    dst_stride_r,
    COLS: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
) -> None:
    """16B-coalesced 64-bit-addressed 2D strided row copy ``dst[r, :] = src[r, :]``."""
    row = tl.program_id(0).to(tl.int64)
    col_blk = tl.program_id(1).to(tl.int64)
    rows_i64 = num_rows + tl.zeros((), dtype=tl.int64)
    if row >= rows_i64:
        return
    s_st = src_stride_r + tl.zeros((), dtype=tl.int64)
    d_st = dst_stride_r + tl.zeros((), dtype=tl.int64)
    offs = col_blk * BLOCK_COLS + tl.arange(0, BLOCK_COLS).to(tl.int64)
    mask = offs < COLS
    vals = tl.load(src_ptr + row * s_st + offs, mask=mask)
    tl.store(dst_ptr + row * d_st + offs, vals, mask=mask)


def _dsv41_strided_row_copy(src_2d: torch.Tensor, dst_2d: torch.Tensor) -> None:
    """Copy 2D ``[R, C]`` tensor with stride-1 inner dim via 16B-coalesced Triton kernel."""
    num_rows, cols = int(src_2d.shape[0]), int(src_2d.shape[1])
    if num_rows == 0 or cols == 0:
        return
    if (
        src_2d.is_cuda
        and dst_2d.is_cuda
        and src_2d.device == dst_2d.device
        and src_2d.dtype == dst_2d.dtype
        and src_2d.stride(1) == 1
        and dst_2d.stride(1) == 1
    ):
        block_cols = 1024 if cols >= 1024 else max(64, triton.next_power_of_2(cols))
        grid = (num_rows, triton.cdiv(cols, block_cols))
        with torch.cuda.device(dst_2d.device):
            _dsv41_strided_row_copy_kernel[grid](
                src_2d,
                dst_2d,
                num_rows,
                src_2d.stride(0),
                dst_2d.stride(0),
                COLS=cols,
                BLOCK_COLS=block_cols,
                num_warps=4,
                num_stages=1,
            )
        return
    dst_2d.copy_(src_2d)


def dsv41_grouped_wo_a_fp8_forward(
    x: torch.Tensor,
    w_fp8: torch.Tensor,
    w_scale: torch.Tensor,
    *,
    use_ue8m0: bool = True,
) -> torch.Tensor:
    """0-ULP pre-quantized ``1x128/128x128`` UE8M0 FP8 W8A8 grouped ``wo_a`` forward.

    Args:
        x: ``[..., G, K]`` BF16 input (``K=4096``).
        w_fp8: ``[G, N, K]`` (or ``[N, K]`` when ``G=1``) ``float8_e4m3fn`` weight.
        w_scale: ``[G, N, K // 512]`` (or ``[N, K // 512]`` when ``G=1``) packed
            ``int32`` UE8M0 MN-major scales from :func:`fp8_quantize_weight_128x128`.
    """
    if not x.is_cuda or not w_fp8.is_cuda or not w_scale.is_cuda:
        raise ValueError("dsv41_grouped_wo_a_fp8_forward requires CUDA tensors")
    if x.ndim < 3:
        raise ValueError(f"Expected x shaped [..., G, K], got {tuple(x.shape)}")
    lead_shape = tuple(int(s) for s in x.shape[:-2])
    g_dim, k_dim = int(x.shape[-2]), int(x.shape[-1])
    if w_fp8.ndim == 2 and g_dim == 1:
        w_fp8_3d = w_fp8.unsqueeze(0)
        w_scale_3d = w_scale.unsqueeze(0)
    elif w_fp8.ndim == 3 and w_scale.ndim == 3:
        w_fp8_3d = w_fp8
        w_scale_3d = w_scale
    else:
        raise ValueError(
            f"Incompatible w_fp8/w_scale shapes {tuple(w_fp8.shape)}/{tuple(w_scale.shape)} for G={g_dim}"
        )
    if int(w_fp8_3d.shape[0]) != g_dim or int(w_fp8_3d.shape[2]) != k_dim:
        raise ValueError(
            f"w_fp8 shape {tuple(w_fp8_3d.shape)} incompatible with x {tuple(x.shape)}"
        )
    t_dim = 1
    for s in lead_shape:
        t_dim *= s
    x_3d = x.reshape(t_dim, g_dim, k_dim)
    out_3d = _run_grouped_woa_fp8_prequant(x_3d, w_fp8_3d, w_scale_3d, use_ue8m0=use_ue8m0)
    return out_3d.reshape(*lead_shape, g_dim, int(w_fp8_3d.shape[1]))


def _quantize_grouped_woa_weight_fp8(
    w_3d: torch.Tensor,
    *,
    use_ue8m0: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    g_dim = int(w_3d.shape[0])
    if g_dim == 1:
        wq, ws = extract_fp8_weight_for_deepgemm(w_3d[0], use_ue8m0=use_ue8m0)
        return wq.unsqueeze(0), ws.unsqueeze(0)
    return fp8_quantize_weight_128x128(
        w_3d,
        use_ue8m0=use_ue8m0,
        transform_for_deepgemm=True,
    )


class _Dsv41GroupedWoAFp8Fn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        x_3d: torch.Tensor,
        w_3d: torch.Tensor,
        use_ue8m0: bool,
        fp8_backward: bool,
    ) -> torch.Tensor:
        w_fp8, w_scale = _quantize_grouped_woa_weight_fp8(w_3d, use_ue8m0=use_ue8m0)
        out = _run_grouped_woa_fp8_prequant(x_3d, w_fp8, w_scale, use_ue8m0=use_ue8m0)
        ctx.fp8_backward = bool(fp8_backward)
        ctx.save_for_backward(x_3d, w_3d)
        return out

    @staticmethod
    def backward(
        ctx: Any,
        grad_output: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, None, None]:
        need_dx, need_dw = bool(ctx.needs_input_grad[0]), bool(ctx.needs_input_grad[1])
        if not (need_dx or need_dw):
            return None, None, None, None
        if grad_output.is_cuda:
            torch.cuda.set_device(grad_output.device)
        x_3d, w_3d = ctx.saved_tensors
        t_dim, g_dim, k_dim = int(x_3d.shape[0]), int(x_3d.shape[1]), int(x_3d.shape[2])
        n_dim = int(w_3d.shape[1])
        if t_dim == 0 or g_dim == 0 or k_dim == 0 or n_dim == 0:
            dx = torch.zeros_like(x_3d) if need_dx else None
            dw = torch.zeros_like(w_3d) if need_dw else None
            return dx, dw, None, None

        dy = grad_output.reshape(t_dim, g_dim, n_dim)
        if dy.dtype != torch.bfloat16:
            dy = dy.to(torch.bfloat16)

        if ctx.fp8_backward:
            dy_c = dy if dy.stride(2) == 1 else dy.contiguous()
            x_c = x_3d if x_3d.stride(2) == 1 else x_3d.contiguous()
            if g_dim == 1:
                # Single-group (TP=8) delegates to standard sm100_fp8_linear_backward
                # without force_fp8=True (its built-in threshold uses BF16 for small
                # M <= 512 or < 64B MACs and FP8 above). In contrast, the G > 1 grouped
                # path below executes SM100 FP8 for all T >= 1 with eligible (N, K) so
                # all G groups fuse into single m_grouped / k_grouped DeepGEMM launches.
                dy_0 = dy_c[:, 0, :]
                x_0 = x_c[:, 0, :]
                gx, gw = sm100_fp8_linear_backward(
                    dy_0 if dy_0.is_contiguous() else dy_0.contiguous(),
                    x_0 if x_0.is_contiguous() else x_0.contiguous(),
                    w_3d[0],
                    need_x=need_dx,
                    need_w=need_dw,
                )
                dx = gx.unsqueeze(1) if gx is not None else None
                dw_3d = gw.unsqueeze(0) if gw is not None else None
                return dx, dw_3d, None, None

            # Grouped SM100 FP8 backward fast path (G > 1):
            # - dgrad: single CuTe tquant (amax_floor=1e-12) + batched weight quant/transpose +
            #   single m_grouped_fp8_gemm_nt_contiguous + single CuTe untranspose.
            # - wgrad: single strided CuTe col-quant on dy and x + single
            #   k_grouped_fp8_gemm_tn_contiguous writing directly into dw_3d.
            # Eliminates 3*G _dsv41_strided_row_copy + G dw_3d[g].copy_ + 8x quant/GEMM launches.
            dev = dy_c.device
            dx: torch.Tensor | None = None
            dw_3d: torch.Tensor | None = None
            m_grouped_fn: Any = None
            k_grouped_fn: Any = None
            if _HAS_SM100_CUTE and is_sm100(dev):
                try:
                    import deep_gemm

                    m_grouped_fn = getattr(deep_gemm, "m_grouped_fp8_gemm_nt_contiguous", None)
                    k_grouped_fn = getattr(deep_gemm, "k_grouped_fp8_gemm_tn_contiguous", None)
                except Exception:
                    m_grouped_fn = None
                    k_grouped_fn = None

            t_pad = ((t_dim + 127) // 128) * 128
            total_rows = g_dim * t_pad
            can_grouped_dgrad = bool(
                need_dx
                and m_grouped_fn is not None
                and sm100_fp8_dgrad_eligible(n_dim, k_dim)
                and (n_dim & 127) == 0
                and (k_dim & 7) == 0
            )
            can_grouped_wgrad = bool(
                need_dw
                and k_grouped_fn is not None
                and sm100_fp8_wgrad_eligible(n_dim, k_dim)
                and (n_dim & 127) == 0
                and (k_dim & 127) == 0
                and x_c.dtype is torch.bfloat16
                and w_3d.dtype is torch.bfloat16
            )

            if can_grouped_dgrad or can_grouped_wgrad:
                cur_dev = torch.cuda.current_device()
                dev_idx = dev.index if dev.index is not None else cur_dev
                dev_ctx = torch.cuda.device(dev) if dev_idx != cur_dev else contextlib.nullcontext()
                dy_in = (
                    dy_c if _is_tma_aligned_3d(dy_c, leading_dim=2) else dy_c.contiguous().clone()
                )
                with dev_ctx:
                    if can_grouped_dgrad:
                        s_cols_n = (n_dim + 511) >> 9
                        dy_q = torch.empty(
                            (total_rows, n_dim), device=dev, dtype=torch.float8_e4m3fn
                        )
                        dy_s = torch.empty_strided(
                            (total_rows, s_cols_n), (1, total_rows), device=dev, dtype=torch.int32
                        )
                        tquant_bwd_fn = _get_grouped_woa_fp8_transpose_quant_cute_kernel(
                            amax_floor=FP8_BWD_SCALE_FLOOR
                        )
                        tquant_bwd_fn(
                            dy_in,
                            dy_q,
                            dy_s,
                            t_dim,
                            g_dim,
                            t_pad,
                            n_dim,
                            int(dy_in.stride(0)),
                            int(dy_in.stride(1)),
                            int(dy_s.stride(1)),
                        )
                        w_t_q, w_t_s = fp8_quantize_weight_128x128_transposed(
                            w_3d,
                            use_ue8m0=True,
                            round_bf16=True,
                            transform_for_deepgemm=True,
                        )
                        w_t_s_mn = _ensure_mn_major_fp8_scale_3d(w_t_s)
                        m_indices = torch.arange(
                            g_dim, device=dev, dtype=torch.int32
                        ).repeat_interleave(t_pad)
                        dx_flat = torch.empty(
                            (total_rows, k_dim), device=dev, dtype=torch.bfloat16
                        )
                        m_grouped_fn((dy_q, dy_s), (w_t_q, w_t_s_mn), dx_flat, m_indices)
                        del dy_q, dy_s, w_t_q, w_t_s, w_t_s_mn, m_indices
                        dx_bf16 = torch.empty(
                            (t_dim, g_dim, k_dim), device=dev, dtype=torch.bfloat16
                        )
                        untr_fn = _get_grouped_woa_untranspose_cute_kernel()
                        untr_fn(dx_flat, dx_bf16, t_dim, g_dim, t_pad, k_dim)
                        del dx_flat
                        dx = dx_bf16 if x_c.dtype is torch.bfloat16 else dx_bf16.to(x_c.dtype)

                    if can_grouped_wgrad:
                        x_in = (
                            x_c
                            if _is_tma_aligned_3d(x_c, leading_dim=2)
                            else x_c.contiguous().clone()
                        )
                        sf_per_group = (t_pad + 511) >> 9
                        total_sf = g_dim * sf_per_group
                        col_quant_fn = _get_grouped_woa_fp8_col_quant_cute_kernel()

                        dy_cq = torch.empty(
                            (total_rows, n_dim), device=dev, dtype=torch.float8_e4m3fn
                        )
                        dy_cs = torch.empty((total_sf, n_dim), device=dev, dtype=torch.int32)
                        col_quant_fn(
                            dy_in,
                            dy_cq,
                            dy_cs,
                            t_dim,
                            g_dim,
                            t_pad,
                            sf_per_group,
                            n_dim,
                            int(dy_in.stride(0)),
                            int(dy_in.stride(1)),
                        )

                        x_cq = torch.empty(
                            (total_rows, k_dim), device=dev, dtype=torch.float8_e4m3fn
                        )
                        x_cs = torch.empty((total_sf, k_dim), device=dev, dtype=torch.int32)
                        col_quant_fn(
                            x_in,
                            x_cq,
                            x_cs,
                            t_dim,
                            g_dim,
                            t_pad,
                            sf_per_group,
                            k_dim,
                            int(x_in.stride(0)),
                            int(x_in.stride(1)),
                        )

                        psum_i32 = (
                            torch.arange(1, g_dim + 1, device=dev, dtype=torch.int32) * t_pad
                        )
                        dw_3d = torch.zeros((g_dim, n_dim, k_dim), device=dev, dtype=w_3d.dtype)
                        k_grouped_fn(
                            (dy_cq, dy_cs),
                            (x_cq, x_cs),
                            dw_3d,
                            None,
                            psum_i32,
                            c=dw_3d,
                            recipe=(1, 1, 128),
                            compiled_dims="mn",
                            use_psum_layout=True,
                        )
                        del dy_cq, dy_cs, x_cq, x_cs, psum_i32

            # Exact fallback for non-SM100 or ineligible shapes (per-group sm100_fp8_linear_backward).
            rem_dx = bool(need_dx and dx is None)
            rem_dw = bool(need_dw and dw_3d is None)
            if rem_dx or rem_dw:
                if rem_dx:
                    dx = torch.empty((t_dim, g_dim, k_dim), device=dev, dtype=x_c.dtype)
                if rem_dw:
                    dw_3d = torch.empty((g_dim, n_dim, k_dim), device=dev, dtype=w_3d.dtype)
                dy_g_buf = torch.empty((t_dim, n_dim), device=dev, dtype=dy_c.dtype)
                x_g_buf = (
                    torch.empty((t_dim, k_dim), device=dev, dtype=x_c.dtype) if rem_dw else None
                )
                for g in range(g_dim):
                    _dsv41_strided_row_copy(dy_c[:, g, :], dy_g_buf)
                    if rem_dw:
                        assert x_g_buf is not None
                        _dsv41_strided_row_copy(x_c[:, g, :], x_g_buf)
                        gx, gw = sm100_fp8_linear_backward(
                            dy_g_buf,
                            x_g_buf,
                            w_3d[g],
                            need_x=rem_dx,
                            need_w=True,
                        )
                    else:
                        gx = sm100_fp8_dgrad(
                            dy_g_buf,
                            w_3d[g],
                            out_dtype=x_c.dtype,
                        )
                        gw = None
                    if rem_dx and dx is not None and gx is not None:
                        _dsv41_strided_row_copy(gx, dx[:, g, :])
                        del gx
                    if rem_dw and dw_3d is not None and gw is not None:
                        dw_3d[g].copy_(gw)
                        del gw
            return dx, dw_3d, None, None

        dy_c = dy if dy.is_contiguous() else dy.contiguous()
        dx_out: torch.Tensor | None = None
        dw_out: torch.Tensor | None = None
        if need_dx:
            dx_out = torch.empty((t_dim, g_dim, k_dim), device=dy_c.device, dtype=torch.bfloat16)
            w_bf16 = w_3d if (w_3d.dtype == torch.bfloat16 and w_3d.stride(2) == 1) else w_3d.to(torch.bfloat16).contiguous()
            torch.bmm(dy_c.transpose(0, 1), w_bf16, out=dx_out.transpose(0, 1))
            if dx_out.dtype != x_3d.dtype:
                dx_out = dx_out.to(x_3d.dtype)
        if need_dw:
            x_bf16 = x_3d if (x_3d.dtype == torch.bfloat16 and x_3d.is_contiguous()) else x_3d.to(torch.bfloat16).contiguous()
            dw_out = torch.bmm(dy_c.permute(1, 2, 0), x_bf16.transpose(0, 1))
            if dw_out.dtype != w_3d.dtype:
                dw_out = dw_out.to(w_3d.dtype)
        return dx_out, dw_out, None, None


def dsv41_grouped_wo_a_fp8(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    n_groups: int | None = None,
    use_ue8m0: bool = True,
    fp8_backward: bool = False,
) -> torch.Tensor:
    """0-ULP ``1x128/128x128`` UE8M0 FP8 W8A8 grouped ``wo_a`` forward + autograd backward.

    Matches ``TP=1 (G=8)`` and ``TP=8 (G=1)`` bit-for-bit across all ``T`` in forward.
    When ``fp8_backward=True`` on SM100, ``G > 1`` executes single-launch grouped FP8
    backward (``m_grouped_fp8_gemm_nt_contiguous`` / ``k_grouped_fp8_gemm_tn_contiguous``)
    for all ``T >= 1`` with eligible ``(N, K)`` (and BF16 ``x``/``weight``), whereas ``G == 1``
    delegates to :func:`sm100_fp8_linear_backward`'s standard shape-threshold policy (BF16
    below ``M <= 512`` or ``64B`` MACs, FP8 above).
    """
    x_3d, w_3d, _, g_dim, n_dim, _, lead_shape, _ = _normalize_grouped_woa_inputs(
        x, weight, n_groups=n_groups, fn_name="dsv41_grouped_wo_a_fp8"
    )
    if torch.is_grad_enabled() and (x_3d.requires_grad or w_3d.requires_grad):
        out_3d = _Dsv41GroupedWoAFp8Fn.apply(x_3d, w_3d, bool(use_ue8m0), bool(fp8_backward))
    else:
        w_fp8, w_scale = _quantize_grouped_woa_weight_fp8(w_3d, use_ue8m0=bool(use_ue8m0))
        out_3d = _run_grouped_woa_fp8_prequant(x_3d, w_fp8, w_scale, use_ue8m0=bool(use_ue8m0))
    return out_3d.reshape(*lead_shape, g_dim, n_dim)


# ============================================================================
# 9. SM100 CuTe AOT Precompilation Helper
# ============================================================================


def precompile_deepseek_v41_sparse_mqa_cute(
    device: torch.device | int | None = None,
    *,
    forward_only: bool = False,
) -> dict[str, Any]:
    """Precompile and AOT-cache all DeepSeek-V4.1 SM100 CuTe CSA2 MQA & ``wo_a`` kernels."""
    if not _HAS_SM100_CUTE:
        raise RuntimeError("SM100 CuTe DSL is unavailable in this environment")
    if device is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    elif isinstance(device, int):
        dev = torch.device("cuda", device)
    else:
        dev = device
    if not is_sm100(dev):
        raise RuntimeError(
            f"precompile_deepseek_v41_sparse_mqa_cute requires SM100 CUDA device, got {dev}"
        )
    compiled: list[str] = []
    with torch.cuda.device(dev):
        torch.cuda.current_stream(dev)
        for kv_mode in (0, 1, 2):
            for split_kv in (False, True):
                for half_heads in (False, True):
                    _get_sparse_mqa_cute_kernel(kv_mode, split_kv, half_heads=half_heads)
                    compiled.append(f"mqa_fwd_m{kv_mode}_s{int(split_kv)}_hh{int(half_heads)}")
        _get_sparse_mqa_merge_cute_kernel()
        compiled.append("mqa_merge")
        if not forward_only:
            _get_sparse_mqa_bwd_cute_kernel()
            compiled.append("mqa_bwd_fp8")
        for bn in _GROUPED_WOA_LEAN_BNS:
            _get_grouped_woa_lean_cute_kernel(bn)
            compiled.append(f"woa_lean_{bn}")
        for spec_key in _GROUPED_WOA_QUACK_SPECS:
            _get_grouped_woa_quack_cute_kernel(spec_key)
            compiled.append(f"woa_quack_{spec_key}")
        _get_grouped_woa_fp8_transpose_quant_cute_kernel()
        compiled.append("woa_fp8_tquant")
        if not forward_only:
            _get_grouped_woa_fp8_transpose_quant_cute_kernel(amax_floor=FP8_BWD_SCALE_FLOOR)
            compiled.append("woa_fp8_tquant_bwd")
            _get_grouped_woa_fp8_col_quant_cute_kernel()
            compiled.append("woa_fp8_col_quant")
        _get_grouped_woa_untranspose_cute_kernel()
        compiled.append("woa_untranspose")
    return {"device": str(dev), "kernels": tuple(compiled)}


__all__ = [
    "DSV41_MQA_BLOCK_K",
    "DSV41_MQA_DEFAULT_TOPK",
    "DSV41_MQA_HEAD_DIM",
    "DSV41_MQA_NUM_HEADS",
    "DSV41_MQA_REGION_SIZE",
    "DSV41_MQA_SLIDING_WINDOW",
    "DSV41_MQA_SOFTMAX_SCALE",
    "DSV41_O_GROUPS",
    "DSV41_O_IN_FEATURES_PER_GROUP",
    "DSV41_O_LORA_RANK",
    "dsv41_build_window_topk_idxs",
    "dsv41_grouped_wo_a_bf16",
    "dsv41_grouped_wo_a_fp8",
    "dsv41_grouped_wo_a_fp8_forward",
    "dsv41_mqa_write_kv_cache",
    "dsv41_mqa_write_window_ring_cache",
    "dsv41_sparse_mqa_autograd",
    "dsv41_sparse_mqa_forward_contiguous",
    "dsv41_sparse_mqa_forward_paged",
    "dsv41_sparse_mqa_forward_paged_dual",
    "precompile_deepseek_v41_sparse_mqa_cute",
]
