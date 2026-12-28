# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""SM100 Blackwell CuTe DSL ``tcgen05`` 0-ULP P == D == F Text Attention for Inkling-2.

Implements three warp-specialized SM100 (``sm_100a``) CuTe DSL kernels sharing one
frozen bitwise-identical (``diff_bits == 0``) fixed-region arithmetic contract across
Prefill (``P``), Paged Decode (``D``), and Training Forward (``F``):

1. :class:`Inkling2DecodeSm100` — zero-TMEM 4-warp (``block=(128, 1, 1)``)
   ``mma.sync.m16n8k16.bf16`` + TMA paged decode (``D=128``, ``KV_TILE=64``,
   ``GQA <= 8``, ``~42 KiB`` SMEM for 5 CTAs/SM on Full and ``~83 KiB`` 2-stage
   K/V + ``cluster=(1, 1, 4)`` DSMEM ascending fold on SWA, coalesced ``LDG.128``
   materialized ``sRel`` or vectorized ``mma.sync.m16n8k16`` on-the-fly ``K=16``
   ``sRel`` preload, L2-resident ``mP0`` writes with ``EVICT_FIRST`` KV TMA,
   ``page_size in (16, 32, 64, 128, 256)``, last-tile vectorized SMEM ``V`` OOB
   zeroing, and PDL signal).
2. :class:`Inkling2OrderedMergeSm100` — PDL-overlapped 1-warp/row (``block=(32, 1, 1)``)
   strict ascending-order FP32 region merge with 32-slot warp-cooperative ``mL0``
   preload, 4-slot batched ``LDG.128`` prefetch on L2-resident ``mP0``, packed
   FP32x2 fold, and fused vectorized ``gate_sink`` epilogue (``Int64`` 320K+).
3. :class:`Inkling2PrefillSm100` — ``CtaGroup.ONE`` 3-warpgroup (``384`` threads)
   ``BN=128`` ``S0/S1`` ping-pong ``tcgen05`` prefill/training forward for SWA
   layers (``BM=128, BN=128``, materialized 2-stage paired ``(136, 8)`` 2D TMA
   ``mRel`` OR on-the-fly ``tcgen05.mma(128, 128, 16)`` with 3-slot zero-conflict
   ``sRelRing`` reuse + deferred ``FOLD_O``, TMEM ``O -> G`` register-free
   ascending region fold in ``512`` TMEM cols, varlen & paged).
4. :class:`Inkling2PrefillDualQSm100` — ``CtaGroup.ONE`` 4-warpgroup (``512`` threads)
   ``q_stage=2, BN=128`` 180-degree staggered ``tcgen05`` prefill/training forward
   for Full layers (``256`` Q-rows/CTA, merged dual-WG Softmax for minimal I-cache
   footprint, direct ``LDG.128`` materialized ``mRel`` OR on-the-fly
   ``tcgen05.mma(128, 128, 16)`` with pure-register 3-fence TMEM drain + 4-stage
   logarithmic barrel shift on ``<= 9`` relative pairs leaving ``>= 94%`` non-rel
   tiles untouched, zero-``mScratch`` hybrid RF + XOR-swizzled SMEM ``O -> G``
   fold in ``<= 226.4 KiB`` SMEM, varlen & paged).

All three forward attention kernels (:class:`Inkling2DecodeSm100`,
:class:`Inkling2PrefillSm100`, and :class:`Inkling2PrefillDualQSm100`) support:
  * Direct unsheared materialized ``rel_logits [T_q, HQ, 1024]`` BF16, AND
  * On-the-fly Tensor Core ``K=16`` ``r_eff [T_q, HQ, 16] @ rel_proj [16, 1024]``
    (``tcgen05.mma`` in Prefill/DualQ, ``mma.sync.m16n8k16`` in Decode; ``64x``
    HBM savings and bitwise ``0-ULP`` identical to materialized ``tl.dot``
    ``rel_logits`` across ``P == D == F == materialized``).

Acyclic boundary: imports strictly from ``invariant_kernel.kernels.common`` and
``.spec``; zero non-I/O env knobs; all inline-PTX math primitives imported from
``..common.cute_ptx_math``; every compiled kernel cached via
:func:`load_or_compile_cute_aot` with cache-hit-safe ``torch.cuda.set_device`` guards.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
import threading
from typing import Any

import torch

from ..common.arch import is_sm100 as _is_sm100_arch, sm_count as _sm_count_arch
from ..common.cute_aot_cache import (
    is_aligned_16b,
    load_or_compile_cute_aot,
    make_fake_1d,
    make_fake_2d,
    make_fake_3d_bf16,
    make_fake_4d_bf16,
)
from .spec import (
    D as _HEAD_DIM,
    D_REL,
    GQA as _DEFAULT_GQA,
    KV_TILE,
    LAZY_RESCALE_LOG2,
    LN2,
    LOG2_E,
    REL_EXTENT,
    R_GLOBAL,
    R_SWA,
    W_SWA,
)

try:
    from cuda.bindings import driver as cuda
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.nvgpu import cpasync, tcgen05
    import cutlass.pipeline as pipeline
    import cutlass.utils as utils
    import cutlass.utils.blackwell_helpers as bh
    from cutlass import BFloat16, Float32, Int32, Int64, Uint32, const_expr
    from flash_attn.cute import blackwell_helpers as fbh

    from ..common import cute_ptx_math as _cute_ptx_math
    from ..common import cute_ptx_mem as _cute_ptx_mem
    from ..common.cute_ptx_math import (
        _add_rn,
        _cvt_bf16_rn,
        _ex2_ftz,
        _ex2_noftz,
        _fma_rn,
        _ld_shared_cluster_f32,
        _ldmatrix_x2_sync,
        _ldmatrix_x4_sync,
        _ldmatrix_x4_trans_sync,
        _lg2_ftz,
        _mma_m16n8k16_bf16,
        _mul_rn,
        _pack_bf16x2,
        _rcp_approx_noftz_f32,
        _rcp_rn,
        _sub_rn,
        _unpack_bf16x2,
    )
    from ..common.cute_ptx_mem import (
        ld_global_u32,
        ld_global_v4_f32,
        ld_global_v4_u32,
        ld_shared_v4_f32,
        ld_shared_v4_u32,
        st_global_cs_v2_u32,
        st_global_cs_v4_u32,
        st_global_v4_f32,
        st_shared_v4_f32,
        st_shared_v4_u32,
    )

    _HAS_CUTE_SM100 = True
except Exception:  # pragma: no cover - CPU-only without CUTLASS DSL
    cuda = None  # type: ignore[assignment]
    cutlass = None  # type: ignore[assignment]
    cute = None  # type: ignore[assignment]
    cpasync = None  # type: ignore[assignment]
    tcgen05 = None  # type: ignore[assignment]
    pipeline = None  # type: ignore[assignment]
    utils = None  # type: ignore[assignment]
    bh = None  # type: ignore[assignment]
    fbh = None  # type: ignore[assignment]
    _cute_ptx_math = None  # type: ignore[assignment]
    _cute_ptx_mem = None  # type: ignore[assignment]
    _HAS_CUTE_SM100 = False


_EVICT_FIRST = 0x12F0000000000000
_EVICT_NORMAL = 0x1000000000000000
_EVICT_LAST = 0x14F0000000000000

_SUPPORTED_PAGE_SIZES: frozenset[int] = frozenset({16, 32, 64, 128, 256})
_PREFILL_BM: int = 128
_PREFILL_THREADS: int = 384
_PREFILL_LAUNCH_REGS: int = (65536 // _PREFILL_THREADS) // 8 * 8  # 168 regs/thread at launch for 384T CTA
_PREFILL_REL_BOX_D: int = 136
_PREFILL_REL_BOX_M: int = 8
_PREFILL_REL_NUM_BOXES: int = 17
_PREFILL_REL_STAGE_ELEMS: int = _PREFILL_REL_NUM_BOXES * _PREFILL_REL_BOX_M * _PREFILL_REL_BOX_D  # 18,496 bf16 (36,992 B)
_PREFILL_REL_STAGE_BYTES: int = _PREFILL_REL_STAGE_ELEMS * 2
_PREFILL_REL_ROW_BYTES: int = _PREFILL_REL_BOX_D * 2  # 272 B (68 banks -> 0 conflicts on LDS.128)
_PREFILL_EPI_ROW_BYTES: int = 144  # 72 bf16 = 144 B (36 banks -> 0 conflicts on epilogue staging)
_PREFILL_DUALQ_CTA_BM: int = 256  # q_stage=2 (2 x 128 Q-rows per CTA for Full layers)
_PREFILL_DUALQ_THREADS: int = 512
_PREFILL_DUALQ_LAUNCH_REGS: int = (65536 // _PREFILL_DUALQ_THREADS) // 8 * 8  # 128 regs/thread

_COMPILE_LOCK = threading.Lock()
_DECODE_CACHE: dict[tuple[Any, ...], Any] = {}
_MERGE_CACHE: dict[tuple[Any, ...], Any] = {}
_PREFILL_CACHE: dict[tuple[Any, ...], Any] = {}
_DUMMIES_LOCK = threading.Lock()
_DUMMIES: dict[int, dict[str, torch.Tensor]] = {}


def is_inkling2_cute_sm100_available(device: torch.device | None = None) -> bool:
    """Return True when SM100 CuTe DSL kernels can run on ``device``."""
    if not _HAS_CUTE_SM100 or not torch.cuda.is_available():
        return False
    if device is not None and device.type != "cuda":
        return False
    return bool(_is_sm100_arch(device))


def can_use_inkling2_cute_varlen(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel_logits: torch.Tensor | None,
    sinks: torch.Tensor,
    gate: torch.Tensor | None,
    *,
    r_eff: torch.Tensor | None = None,
    rel_proj: torch.Tensor | None = None,
    region_size: int = R_GLOBAL,
    window_size: int = W_SWA,
    is_local: bool = False,
) -> bool:
    """Check eligibility for SM100 CuTe varlen forward ``Inkling2PrefillSm100``."""
    if not is_inkling2_cute_sm100_available(q.device):
        return False
    if q.dtype != torch.bfloat16 or k.dtype != torch.bfloat16 or v.dtype != torch.bfloat16:
        return False
    if sinks.dtype != torch.bfloat16:
        return False
    if gate is not None and gate.dtype != torch.bfloat16:
        return False
    if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
        return False
    hq, d = int(q.shape[1]), int(q.shape[2])
    hkv = int(k.shape[1])
    if d != _HEAD_DIM or int(k.shape[2]) != _HEAD_DIM or int(v.shape[2]) != _HEAD_DIM:
        return False
    if hkv <= 0 or hq <= 0 or (hq % hkv) != 0 or (hq // hkv) > 8:
        return False
    if region_size <= 0 or (region_size % KV_TILE) != 0:
        return False
    if is_local and window_size != W_SWA:
        return False
    if not (is_aligned_16b(q) and is_aligned_16b(k) and is_aligned_16b(v)):
        return False
    if gate is not None and not is_aligned_16b(gate):
        return False
    if rel_logits is not None:
        if (
            rel_logits.dtype != torch.bfloat16
            or int(rel_logits.shape[-1]) != REL_EXTENT
            or not is_aligned_16b(rel_logits)
        ):
            return False
    else:
        if (
            r_eff is None
            or rel_proj is None
            or r_eff.dtype != torch.bfloat16
            or rel_proj.dtype != torch.bfloat16
            or int(r_eff.shape[-1]) != D_REL
            or tuple(rel_proj.shape) != (D_REL, REL_EXTENT)
            or not is_aligned_16b(r_eff)
        ):
            return False
    return True


def can_use_inkling2_cute_paged(
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    rel_logits: torch.Tensor | None,
    sinks: torch.Tensor,
    gate: torch.Tensor | None,
    *,
    r_eff: torch.Tensor | None = None,
    rel_proj: torch.Tensor | None = None,
    region_size: int = R_GLOBAL,
    window_size: int = W_SWA,
    is_local: bool = False,
) -> bool:
    """Check eligibility for SM100 CuTe paged prefill & paged decode kernels."""
    if not is_inkling2_cute_sm100_available(q.device):
        return False
    if (
        q.dtype != torch.bfloat16
        or key_cache.dtype != torch.bfloat16
        or value_cache.dtype != torch.bfloat16
        or sinks.dtype != torch.bfloat16
    ):
        return False
    if gate is not None and gate.dtype != torch.bfloat16:
        return False
    if q.ndim != 3 or key_cache.ndim != 4 or value_cache.ndim != 4:
        return False
    hq, d = int(q.shape[1]), int(q.shape[2])
    page_size, hkv = int(key_cache.shape[1]), int(key_cache.shape[2])
    if page_size not in _SUPPORTED_PAGE_SIZES:
        return False
    if d != _HEAD_DIM or int(key_cache.shape[3]) != _HEAD_DIM or int(value_cache.shape[3]) != _HEAD_DIM:
        return False
    if hkv <= 0 or hq <= 0 or (hq % hkv) != 0 or (hq // hkv) > 8:
        return False
    if region_size <= 0 or (region_size % KV_TILE) != 0:
        return False
    if is_local and window_size != W_SWA:
        return False
    if not (is_aligned_16b(q) and is_aligned_16b(key_cache) and is_aligned_16b(value_cache)):
        return False
    if gate is not None and not is_aligned_16b(gate):
        return False
    if rel_logits is not None:
        if (
            rel_logits.dtype != torch.bfloat16
            or int(rel_logits.shape[-1]) != REL_EXTENT
            or not is_aligned_16b(rel_logits)
        ):
            return False
    else:
        if (
            r_eff is None
            or rel_proj is None
            or r_eff.dtype != torch.bfloat16
            or rel_proj.dtype != torch.bfloat16
            or int(r_eff.shape[-1]) != D_REL
            or tuple(rel_proj.shape) != (D_REL, REL_EXTENT)
            or not is_aligned_16b(r_eff)
        ):
            return False
    return True


def _get_dummies(device: torch.device) -> dict[str, torch.Tensor]:
    dev_idx = 0 if device.index is None else int(device.index)
    with _DUMMIES_LOCK:
        d = _DUMMIES.get(dev_idx)
        if d is None:
            torch.cuda.set_device(dev_idx)
            d = {
                "rel_proj_t": torch.empty((REL_EXTENT, D_REL), dtype=torch.bfloat16, device=device),
                "lse": torch.empty((1, 1), dtype=torch.float32, device=device),
                "po": torch.empty((1, 1, 1, _HEAD_DIM), dtype=torch.float32, device=device),
                "pl": torch.empty((1, 1, 1), dtype=torch.float32, device=device),
                "cu": torch.zeros((2,), dtype=torch.int32, device=device),
                "bt": torch.zeros((1, 1), dtype=torch.int32, device=device),
            }
            _DUMMIES[dev_idx] = d
        return d


def inkling2_dot16_otf_reference(
    r_eff: torch.Tensor,
    rel_proj: torch.Tensor,
) -> torch.Tensor:
    """Reference for the SM100 Tensor Core on-the-fly ``K=16`` relative dot.

    On CUDA BF16, dispatches to ``torch.matmul`` (cuBLASLt Tensor Core ``K=16``),
    which is bitwise ``0-ULP`` identical to SM100 ``tcgen05.mma(128, 128, 16)``,
    ``mma.sync.m16n8k16``, and Triton ``tl.dot`` ``_rel_logits_gemm_fwd_impl``.
    On CPU / non-BF16, computes the deterministic FP32 paired-FMA ``K=16`` dot
    rounded to BF16.
    """
    if (
        r_eff.is_cuda
        and rel_proj.is_cuda
        and r_eff.dtype == torch.bfloat16
        and rel_proj.dtype == torch.bfloat16
        and int(r_eff.shape[-1]) == D_REL
    ):
        return torch.matmul(r_eff.reshape(-1, D_REL), rel_proj).view(
            *r_eff.shape[:-1], int(rel_proj.shape[-1])
        )
    r_f = r_eff.to(torch.float32)
    p_f = rel_proj.to(torch.float32)  # [16, rel_extent]
    acc0 = r_f[..., 0:1] * p_f[0:1, :]
    acc1 = r_f[..., 1:2] * p_f[1:2, :]
    for k in range(2, D_REL, 2):
        acc0 = torch.addcmul(acc0, r_f[..., k : k + 1], p_f[k : k + 1, :])
        acc1 = torch.addcmul(acc1, r_f[..., k + 1 : k + 2], p_f[k + 1 : k + 2, :])
    return (acc0 + acc1).to(torch.bfloat16)


# ============================================================================
# Shared SM100 CuTe 0-ULP Device Math Primitives (Composed Over cute_ptx_math)
# ============================================================================

if _HAS_CUTE_SM100:

    @cute.jit
    def _inkling2_sigmoid_exact(x: Float32) -> Float32:
        """Exact non-FTZ sigmoid matching Inkling-2 vLLM/Triton contract bit-for-bit."""
        e = _ex2_noftz(_mul_rn(_sub_rn(Float32(0.0), x), Float32(LOG2_E)))
        return _rcp_approx_noftz_f32(_add_rn(e, Float32(1.0)))

    @cute.jit
    def _inkling2_sum8_tree(
        p0: Float32,
        p1: Float32,
        p2: Float32,
        p3: Float32,
        p4: Float32,
        p5: Float32,
        p6: Float32,
        p7: Float32,
    ) -> Float32:
        """Exact 3-level IEEE RN binary sum tree over 8 FP32 lanes (packed FP32x2)."""
        a0, a1 = cute.arch.add_packed_f32x2((p0, p2), (p1, p3))
        a2, a3 = cute.arch.add_packed_f32x2((p4, p6), (p5, p7))
        b0, b1 = cute.arch.add_packed_f32x2((a0, a2), (a1, a3))
        return _add_rn(b0, b1)

    @cute.jit
    def _inkling2_fmax64(t: cute.Tensor) -> Float32:
        m0 = cute.arch.fmax(cute.arch.fmax(t[0], t[1]), cute.arch.fmax(t[2], t[3]))
        m1 = cute.arch.fmax(cute.arch.fmax(t[4], t[5]), cute.arch.fmax(t[6], t[7]))
        m2 = cute.arch.fmax(cute.arch.fmax(t[8], t[9]), cute.arch.fmax(t[10], t[11]))
        m3 = cute.arch.fmax(cute.arch.fmax(t[12], t[13]), cute.arch.fmax(t[14], t[15]))
        m4 = cute.arch.fmax(cute.arch.fmax(t[16], t[17]), cute.arch.fmax(t[18], t[19]))
        m5 = cute.arch.fmax(cute.arch.fmax(t[20], t[21]), cute.arch.fmax(t[22], t[23]))
        m6 = cute.arch.fmax(cute.arch.fmax(t[24], t[25]), cute.arch.fmax(t[26], t[27]))
        m7 = cute.arch.fmax(cute.arch.fmax(t[28], t[29]), cute.arch.fmax(t[30], t[31]))
        m8 = cute.arch.fmax(cute.arch.fmax(t[32], t[33]), cute.arch.fmax(t[34], t[35]))
        m9 = cute.arch.fmax(cute.arch.fmax(t[36], t[37]), cute.arch.fmax(t[38], t[39]))
        m10 = cute.arch.fmax(cute.arch.fmax(t[40], t[41]), cute.arch.fmax(t[42], t[43]))
        m11 = cute.arch.fmax(cute.arch.fmax(t[44], t[45]), cute.arch.fmax(t[46], t[47]))
        m12 = cute.arch.fmax(cute.arch.fmax(t[48], t[49]), cute.arch.fmax(t[50], t[51]))
        m13 = cute.arch.fmax(cute.arch.fmax(t[52], t[53]), cute.arch.fmax(t[54], t[55]))
        m14 = cute.arch.fmax(cute.arch.fmax(t[56], t[57]), cute.arch.fmax(t[58], t[59]))
        m15 = cute.arch.fmax(cute.arch.fmax(t[60], t[61]), cute.arch.fmax(t[62], t[63]))
        q0 = cute.arch.fmax(cute.arch.fmax(m0, m1), cute.arch.fmax(m2, m3))
        q1 = cute.arch.fmax(cute.arch.fmax(m4, m5), cute.arch.fmax(m6, m7))
        q2 = cute.arch.fmax(cute.arch.fmax(m8, m9), cute.arch.fmax(m10, m11))
        q3 = cute.arch.fmax(cute.arch.fmax(m12, m13), cute.arch.fmax(m14, m15))
        return cute.arch.fmax(cute.arch.fmax(q0, q1), cute.arch.fmax(q2, q3))

    # ========================================================================
    # Kernel 1: SM100 Zero-TMEM 4-Warp MMA + TMA Paged Decode (GQA <= 8)
    # ========================================================================

    class Inkling2DecodeSm100:
        """SM100 zero-TMEM 4-warp ``mma.sync.m16n8k16`` + TMA paged decode (D=128, KV64).

        Eliminates ``tcgen05`` 1-CTA/SM TMEM serialization using 128-thread CTAs with
        ~38-46 KiB SMEM (4-5 CTAs/SM on B200) while preserving exact ``0-ULP``
        ``P == D == F`` arithmetic against :class:`Inkling2PrefillSm100`.

        Modes:
          * ``variant=4, cluster_size=1``: single-CTA ascending region fold writing final
            gated+sink output & optional LSE directly (zero workspace, zero merge).
          * ``variant=4, cluster_size=4``: 4-CTA SM100 DSMEM cluster fold for SWA decode
            (<= 5 regions; Rank 0 owns slots 0 & 4, Ranks 1..3 own slots 1..3; zero HBM
            workspace, zero merge launch, 4x wave fill).
          * ``variant=3, cluster_size=1``: wave-filling fixed-region Split-KV worker writing
            coalesced FP32 ``(mP0, mL0)`` + PDL signal for :class:`Inkling2OrderedMergeSm100`.
        """

        def __init__(
            self,
            *,
            gqa: int = _DEFAULT_GQA,
            region_size: int = R_GLOBAL,
            page_size: int = 64,
            is_local: bool = False,
            variant: int = 4,
            has_gate: bool = True,
            store_lse: bool = False,
            use_otf_rel: bool = False,
            is_single_q: bool = True,
            cluster_size: int = 1,
            k_stages: int = 1,
            v_stages: int = 1,
            p_stages: int = 1,
            window_size: int = W_SWA,
            rel_extent: int = REL_EXTENT,
            evict_kv: bool = True,
            pdl_signal: bool = True,
        ) -> None:
            if not (1 <= gqa <= 8):
                raise ValueError(f"Inkling2DecodeSm100 requires 1 <= gqa <= 8, got {gqa}")
            if region_size <= 0 or (region_size % KV_TILE) != 0:
                raise ValueError(f"region_size must be a positive multiple of {KV_TILE}, got {region_size}")
            if page_size not in _SUPPORTED_PAGE_SIZES:
                raise ValueError(f"Unsupported page_size={page_size}, expected one of {sorted(_SUPPORTED_PAGE_SIZES)}")
            if variant not in (3, 4):
                raise ValueError(f"variant must be 3 (split) or 4 (single-CTA fold), got {variant}")
            if cluster_size not in (1, 4):
                raise ValueError(f"cluster_size must be 1 or 4, got {cluster_size}")
            if cluster_size > 1 and (variant != 4 or not is_single_q):
                raise ValueError("cluster_size > 1 requires variant=4 and is_single_q=True")
            self.gqa = int(gqa)
            self.region_size = int(region_size)
            self.page_size = int(page_size)
            self.n_sub = KV_TILE // self.page_size if self.page_size < KV_TILE else 1
            self.tiles_per_page = self.page_size // KV_TILE if self.page_size > KV_TILE else 1
            self.page_tile_shift = self.tiles_per_page.bit_length() - 1
            self.page_tile_mask = self.tiles_per_page - 1
            self.is_local = bool(is_local)
            self.variant = int(variant)
            self.has_gate = bool(has_gate)
            self.store_lse = bool(store_lse)
            self.use_otf_rel = bool(use_otf_rel)
            self.is_single_q = bool(is_single_q)
            self.cluster_size = int(cluster_size)
            self.use_cluster = self.cluster_size > 1
            self.heads_per_rank = (self.gqa + self.cluster_size - 1) // self.cluster_size
            self.k_stages = int(k_stages)
            self.v_stages = int(v_stages)
            self.kv_stages = 2 if (self.k_stages >= 2 and self.v_stages >= 2) else 1
            self.p_stages = int(p_stages)
            self.window_size = int(window_size)
            self.rel_extent = int(rel_extent)
            self.evict_kv = bool(evict_kv)
            self.pdl_signal = bool(pdl_signal and variant == 3)
            self.ss: Any = None

        @cute.jit
        def __call__(
            self,
            mQ_raw: cute.Tensor,       # [total_q, HQ, 128] bf16
            mKeyCache: cute.Tensor,    # [num_blocks, page_size, HKV, 128] bf16
            mValCache: cute.Tensor,    # [num_blocks, page_size, HKV, 128] bf16
            mRel: cute.Tensor,         # [total_q, HQ, 1024] or [total_q, HQ, 16] bf16
            mRelProjT: cute.Tensor,    # [1024, 16] bf16
            mSinks: cute.Tensor,       # [total_q, HQ] bf16
            mGate: cute.Tensor,        # [total_q, HQ, 128] bf16
            mOut: cute.Tensor,         # [total_q, HQ, 128] bf16
            mLse: cute.Tensor,         # [total_q, HQ] fp32
            mP0: cute.Tensor,          # [total_q, HQ, max_slots, 128] fp32
            mL0: cute.Tensor,          # [total_q, HQ, max_slots] fp32
            mTable: cute.Tensor,       # [B, max_pages] int32
            mUsedK: cute.Tensor,       # [B] int32
            mCuQ: cute.Tensor,         # [B + 1] int32
            inv_scale: Float32,
            scale_log2: Float32,
            B: Int32,
            HKV: Int32,
            nc: Int32,
            max_slots: Int32,
            stream: cuda.CUstream,
        ):
            mma_qk = bh.make_trivial_tiled_mma(
                BFloat16,
                BFloat16,
                cute.nvgpu.OperandMajorMode.K,
                cute.nvgpu.OperandMajorMode.K,
                Float32,
                tcgen05.CtaGroup.ONE,
                (64, 8),
            )
            tiler_qk = (64, 8, _HEAD_DIM)
            # Slots 0..kv_stages-1 = sK (16 KiB each), Slots kv_stages..2*kv_stages-1 = sV (16 KiB each)
            sKV_layout = bh.make_smem_layout_a(mma_qk, tiler_qk, BFloat16, 2 * self.kv_stages)
            tma_op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)

            num_blocks = mKeyCache.shape[0]
            sk_blk, sk_tok, sk_h = mKeyCache.stride[0], mKeyCache.stride[1], mKeyCache.stride[2]
            sv_blk, sv_tok, sv_h = mValCache.stride[0], mValCache.stride[1], mValCache.stride[2]

            if const_expr(self.page_size == 64):
                mK = cute.make_tensor(
                    mKeyCache.iterator,
                    cute.make_layout((64, _HEAD_DIM, HKV, num_blocks), stride=(sk_tok, 1, sk_h, sk_blk)),
                )
                mV = cute.make_tensor(
                    mValCache.iterator,
                    cute.make_layout((64, _HEAD_DIM, HKV, num_blocks), stride=(sv_tok, 1, sv_h, sv_blk)),
                )
                tma_K, mK_tma = cute.nvgpu.make_tiled_tma_atom_A(
                    tma_op, mK, cute.select(sKV_layout, mode=[0, 1, 2]), tiler_qk, mma_qk, (1, 1, 1, 1)
                )
                tma_V, mV_tma = cute.nvgpu.make_tiled_tma_atom_A(
                    tma_op, mV, cute.select(sKV_layout, mode=[0, 1, 2]), tiler_qk, mma_qk, (1, 1, 1, 1)
                )
            elif const_expr(self.page_size > KV_TILE):
                mK = cute.make_tensor(
                    mKeyCache.iterator,
                    cute.make_layout(
                        (64, _HEAD_DIM, self.tiles_per_page, HKV, num_blocks),
                        stride=(sk_tok, 1, sk_tok * 64, sk_h, sk_blk),
                    ),
                )
                mV = cute.make_tensor(
                    mValCache.iterator,
                    cute.make_layout(
                        (64, _HEAD_DIM, self.tiles_per_page, HKV, num_blocks),
                        stride=(sv_tok, 1, sv_tok * 64, sv_h, sv_blk),
                    ),
                )
                tma_K, mK_tma = cute.nvgpu.make_tiled_tma_atom_A(
                    tma_op, mK, cute.select(sKV_layout, mode=[0, 1, 2]), tiler_qk, mma_qk, (1, 1, 1, 1)
                )
                tma_V, mV_tma = cute.nvgpu.make_tiled_tma_atom_A(
                    tma_op, mV, cute.select(sKV_layout, mode=[0, 1, 2]), tiler_qk, mma_qk, (1, 1, 1, 1)
                )
            else:
                mK_5d = cute.make_tensor(
                    mKeyCache.iterator,
                    cute.make_layout(
                        (self.page_size, 64, 2, HKV, num_blocks),
                        stride=(sk_tok, 1, 64, sk_h, sk_blk),
                    ),
                )
                mV_5d = cute.make_tensor(
                    mValCache.iterator,
                    cute.make_layout(
                        (self.page_size, 64, 2, HKV, num_blocks),
                        stride=(sv_tok, 1, 64, sv_h, sv_blk),
                    ),
                )
                sKV_page_l = cute.make_composed_layout(
                    sKV_layout.inner, 0, cute.make_layout((self.page_size, 64, 2), stride=(64, 1, 4096))
                )
                tma_K, mK_tma = cpasync.make_tiled_tma_atom(tma_op, mK_5d, sKV_page_l, (self.page_size, 64, 2))
                tma_V, mV_tma = cpasync.make_tiled_tma_atom(tma_op, mV_5d, sKV_page_l, (self.page_size, 64, 2))

            tx_kv = 64 * _HEAD_DIM * 2
            peer_o_elems = (2 * 8 * _HEAD_DIM) if self.use_cluster else 1
            peer_lse_elems = (2 * 8) if self.use_cluster else 1
            rel_smem_elems = 8 * 272

            @cute.struct
            class SS:
                sKV: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(sKV_layout)], 1024]
                sQ: cute.struct.Align[cute.struct.MemRange[BFloat16, 8 * _HEAD_DIM], 128]
                sRel: cute.struct.Align[cute.struct.MemRange[BFloat16, rel_smem_elems], 128]
                sP: cute.struct.Align[cute.struct.MemRange[BFloat16, 8 * 64], 128]
                sPeerO: cute.struct.Align[cute.struct.MemRange[Float32, peer_o_elems], 128]
                sPeerLse: cute.struct.Align[cute.struct.MemRange[Float32, peer_lse_elems], 16]
                tma_mbar: cute.struct.Align[cute.struct.MemRange[Int64, 2 * self.kv_stages], 8]
                sRedMax: cute.struct.Align[cute.struct.MemRange[Float32, 4 * 8], 16]
                sRedSum: cute.struct.Align[cute.struct.MemRange[Float32, 4 * 8], 16]
                sNorm: cute.struct.Align[cute.struct.MemRange[Float32, 8], 16]
                sSplitLse: cute.struct.Align[cute.struct.MemRange[Float32, 8], 16]
                sSplitInv: cute.struct.Align[cute.struct.MemRange[Float32, 8], 16]

            self.ss = SS
            if const_expr(self.use_cluster):
                grid_z = Int32(self.cluster_size)
            elif const_expr(self.variant == 4):
                grid_z = Int32(1)
            else:
                grid_z = nc
            self.kernel(
                mQ_raw,
                mK_tma,
                mV_tma,
                mRel,
                mRelProjT,
                mSinks,
                mGate,
                mOut,
                mLse,
                mP0,
                mL0,
                mTable,
                mUsedK,
                mCuQ,
                tma_K,
                tma_V,
                mma_qk,
                sKV_layout,
                tx_kv,
                inv_scale,
                scale_log2,
                nc,
                max_slots,
            ).launch(
                grid=(B, HKV, grid_z),
                block=(128, 1, 1),
                cluster=(1, 1, self.cluster_size),
                smem=SS.size_in_bytes(),
                stream=stream,
            )

        @cute.jit
        def _load_kv_tile(
            self,
            slot: Int32,
            tile: Int32,
            b: Int32,
            kh: Int32,
            nk: Int32,
            tidx: Int32,
            warp_id: Int32,
            mbar_base,
            tx_kv: cutlass.Constexpr[int],
            cp_kv: Int64,
            tma_atom,
            tKVs,
            tKVg,
            mTable,
        ):
            if warp_id == Int32(0):
                mb = mbar_base + slot
                if tidx == Int32(0):
                    cute.arch.mbarrier_arrive_and_expect_tx(mb, tx_kv)
                cute.arch.sync_warp()
                if const_expr(self.page_size == 64):
                    p_id = mTable[b, tile]
                    cute.copy(tma_atom, tKVg[None, 0, p_id], tKVs[None, slot], tma_bar_ptr=mb, cache_policy=cp_kv)
                elif const_expr(self.page_size > KV_TILE):
                    p_id = mTable[b, tile >> Int32(self.page_tile_shift)]
                    t_sub = tile & Int32(self.page_tile_mask)
                    cute.copy(tma_atom, tKVg[None, 0, 0, t_sub, p_id], tKVs[None, slot], tma_bar_ptr=mb, cache_policy=cp_kv)
                else:
                    lp = tile * Int32(self.n_sub)
                    p0 = mTable[b, lp]
                    tile_k0 = tile * Int32(64)
                    for pg in cutlass.range_constexpr(self.n_sub):
                        p_pg = mTable[b, lp + Int32(pg)] if (tile_k0 + Int32(pg * self.page_size) < nk) else p0
                        cute.copy(
                            tma_atom,
                            tKVg[None, (0, 0, 0, kh, p_pg)],
                            tKVs[None, pg, slot],
                            tma_bar_ptr=mb,
                            cache_policy=cp_kv,
                        )

        @cute.jit
        def _load_reff_b_regs(
            self,
            tok_i64: Int64,
            kh: Int32,
            g_id: Int32,
            t_id: Int32,
            mRel: cute.Tensor,
        ):
            """Load [gqa<=8, 16] r_eff into mma.sync.m16n8k16 operand-B regs (rB0, rB1)."""
            rB0 = Uint32(0)
            rB1 = Uint32(0)
            if g_id < Int32(self.gqa):
                hq_b = Int64(kh * self.gqa + g_id)
                r_row = (
                    mRel.iterator.toint()
                    + tok_i64 * Int64(mRel.stride[0]) * Int64(2)
                    + hq_b * Int64(mRel.stride[1]) * Int64(2)
                )
                if (r_row & Int64(3)) == Int64(0):
                    rB0 = Uint32(ld_global_u32(r_row + Int64(t_id * Int32(4))))
                    rB1 = Uint32(ld_global_u32(r_row + Int64(Int32(16) + t_id * Int32(4))))
                else:
                    k0 = Int64(t_id * Int32(2))
                    rB0 = _pack_bf16x2(
                        mRel[tok_i64, hq_b, k0].to(Float32),
                        mRel[tok_i64, hq_b, k0 + Int64(1)].to(Float32),
                    )
                    rB1 = _pack_bf16x2(
                        mRel[tok_i64, hq_b, k0 + Int64(8)].to(Float32),
                        mRel[tok_i64, hq_b, k0 + Int64(9)].to(Float32),
                    )
            return rB0, rB1

        @cute.jit
        def _preload_rel_chunk(
            self,
            chunk_tile0: Int32,
            chunk_tiles: Int32,
            pos_q: Int32,
            tok_i64: Int64,
            kh: Int32,
            warp_id: Int32,
            lane: Int32,
            g_id: Int32,
            t_id: Int32,
            h0: Int32,
            h1: Int32,
            h0_ok,
            h1_ok,
            rB0: Uint32,
            rB1: Uint32,
            mRel: cute.Tensor,
            mRelProjT: cute.Tensor,
            sRel,
            sRel_base: Uint32,
        ):
            """Preload up to 4 tiles (272 BF16/head) of rel bias into SMEM sRel via LDG.128 or OTF mma.sync."""
            chunk_end_k = (chunk_tile0 + chunk_tiles) * Int32(64) - Int32(1)
            d_lo_chk = pos_q - chunk_end_k
            d_hi_chk = pos_q - chunk_tile0 * Int32(64)
            has_rel_chk = (d_lo_chk < Int32(self.rel_extent)) and (d_hi_chk >= Int32(0))
            rel_d_base = Int32(0)
            if has_rel_chk:
                d_cl = d_lo_chk if d_lo_chk > Int32(0) else Int32(0)
                if const_expr(not self.use_otf_rel):
                    rel_d_base = d_cl & ~Int32(7)
                    rel_base = mRel.iterator.toint() + tok_i64 * Int64(mRel.stride[0]) * Int64(2)
                    srel_h_b = Int64(mRel.stride[1]) * Int64(2)
                    for hp in cutlass.range_constexpr(2):
                        h_r = warp_id + Int32(hp * 4)
                        if h_r < Int32(self.gqa):
                            hq_r = Int64(kh * self.gqa + h_r)
                            row_g = rel_base + hq_r * srel_h_b
                            row_s = sRel_base + Uint32(h_r * Int32(272 * 2))
                            if (row_g & Int64(15)) == Int64(0):
                                d0 = rel_d_base + lane * Int32(8)
                                if d0 < Int32(self.rel_extent):
                                    r0, r1, r2, r3 = ld_global_v4_u32(row_g + Int64(d0) * Int64(2))
                                    st_shared_v4_u32(row_s + Uint32(lane * Int32(16)), r0, r1, r2, r3)
                                if lane < Int32(2):
                                    d1 = rel_d_base + (Int32(32) + lane) * Int32(8)
                                    if d1 < Int32(self.rel_extent):
                                        r0, r1, r2, r3 = ld_global_v4_u32(row_g + Int64(d1) * Int64(2))
                                        st_shared_v4_u32(row_s + Uint32((Int32(32) + lane) * Int32(16)), r0, r1, r2, r3)
                            else:
                                for u_i in cutlass.range_constexpr(9):
                                    off = lane + Int32(u_i * 32)
                                    if off < Int32(272):
                                        dd = rel_d_base + off
                                        if dd < Int32(self.rel_extent):
                                            sRel[h_r, off] = mRel[tok_i64, hq_r, Int64(dd)]
                else:
                    # Exact 0-ULP K=16 Tensor Core mma.sync.m16n8k16: [16 dist, 16] @ [8 heads, 16]^T -> BF16
                    rel_d_base = d_cl & ~Int32(15)
                    d_hi_cl = d_hi_chk if d_hi_chk < Int32(self.rel_extent - 1) else Int32(self.rel_extent - 1)
                    n_mtiles = ((d_hi_cl - rel_d_base) >> Int32(4)) + Int32(1)
                    proj_base = mRelProjT.iterator.toint()
                    m_t = warp_id
                    while m_t < n_mtiles:
                        d0 = rel_d_base + m_t * Int32(16) + g_id
                        d1 = d0 + Int32(8)
                        a0 = Uint32(0)
                        a2 = Uint32(0)
                        if d0 < Int32(self.rel_extent):
                            p0 = proj_base + Int64(d0) * Int64(32)
                            a0 = Uint32(ld_global_u32(p0 + Int64(t_id * Int32(4))))
                            a2 = Uint32(ld_global_u32(p0 + Int64(Int32(16) + t_id * Int32(4))))
                        a1 = Uint32(0)
                        a3 = Uint32(0)
                        if d1 < Int32(self.rel_extent):
                            p1 = proj_base + Int64(d1) * Int64(32)
                            a1 = Uint32(ld_global_u32(p1 + Int64(t_id * Int32(4))))
                            a3 = Uint32(ld_global_u32(p1 + Int64(Int32(16) + t_id * Int32(4))))
                        c0, c1, c2, c3 = _mma_m16n8k16_bf16(
                            a0, a1, a2, a3, rB0, rB1,
                            Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0),
                        )
                        off0 = m_t * Int32(16) + g_id
                        off1 = off0 + Int32(8)
                        if h0_ok:
                            sRel[h0, off0] = _cvt_bf16_rn(c0)
                            sRel[h0, off1] = _cvt_bf16_rn(c2)
                        if h1_ok:
                            sRel[h1, off0] = _cvt_bf16_rn(c1)
                            sRel[h1, off1] = _cvt_bf16_rn(c3)
                        m_t += Int32(4)
            return rel_d_base

        @cute.jit
        def _run_region_tiles(
            self,
            first_tile: Int32,
            n_tiles: Int32,
            b: Int32,
            kh: Int32,
            nk: Int32,
            pos_q: Int32,
            tok_i64: Int64,
            tidx: Int32,
            warp_id: Int32,
            lane: Int32,
            g_id: Int32,
            t_id: Int32,
            h0: Int32,
            h1: Int32,
            h0_ok,
            h1_ok,
            col_lo: Int32,
            col_hi: Int32,
            k_col_hi: Int32,
            k_r7: Int32,
            slot_k_base: Uint32,
            slot_v_base: Uint32,
            sV_base: Uint32,
            p_ldm_base: Uint32,
            v_swz0: Uint32,
            v_swz1: Uint32,
            inv_scale: Float32,
            scale_log2: Float32,
            cp_kv: Int64,
            tx_kv: cutlass.Constexpr[int],
            mbar_base,
            ph_k: Int32,
            ph_v: Int32,
            tma_K,
            tma_V,
            tKs,
            tKg,
            tVs,
            tVg,
            mTable,
            mRel,
            mRelProjT,
            rQ0,
            rQ1,
            rB0: Uint32,
            rB1: Uint32,
            rSplitAcc,
            sRel,
            sRel_base: Uint32,
            sP,
            sRedMax,
            sRedSum,
            sNorm,
            sSplitInv,
            sSplitLse,
            preloaded_prologue: cutlass.Constexpr[bool],
            rel_d_base_in: Int32,
        ):
            rel_d_base = rel_d_base_in
            if const_expr(not preloaded_prologue):
                # Prologue: prefetch K(0), V(0) [and K(1), V(1) when kv_stages==2]
                self._load_kv_tile(
                    Int32(0), first_tile, b, kh, nk, tidx, warp_id, mbar_base, tx_kv, cp_kv, tma_K, tKs, tKg, mTable
                )
                self._load_kv_tile(
                    Int32(self.kv_stages), first_tile, b, kh, nk, tidx, warp_id, mbar_base, tx_kv, cp_kv, tma_V, tVs, tVg, mTable
                )
                if const_expr(self.kv_stages == 2):
                    if n_tiles > Int32(1):
                        self._load_kv_tile(
                            Int32(1), first_tile + Int32(1), b, kh, nk, tidx, warp_id, mbar_base, tx_kv, cp_kv, tma_K, tKs, tKg, mTable
                        )
                        self._load_kv_tile(
                            Int32(3), first_tile + Int32(1), b, kh, nk, tidx, warp_id, mbar_base, tx_kv, cp_kv, tma_V, tVs, tVg, mTable
                        )
                chk_t = Int32(4) if n_tiles > Int32(4) else n_tiles
                rel_d_base = self._preload_rel_chunk(
                    first_tile, chk_t, pos_q, tok_i64, kh, warp_id, lane, g_id, t_id,
                    h0, h1, h0_ok, h1_ok, rB0, rB1, mRel, mRelProjT, sRel, sRel_base,
                )
                cute.arch.barrier()

            neg_inf = Float32(-float("inf"))
            rSplitMax0 = neg_inf
            rSplitMax1 = neg_inf
            rP0 = cute.make_rmem_tensor((4,), Uint32)
            rP1 = cute.make_rmem_tensor((4,), Uint32)

            for t_i in cutlass.range(0, n_tiles, unroll=1):
                tile = first_tile + t_i
                kv_base = tile * Int32(64)
                is_first = t_i == Int32(0)
                is_last = (t_i + Int32(1)) == n_tiles
                has_rel_tile = (kv_base + Int32(63)) >= (pos_q - Int32(self.rel_extent - 1))
                st = (t_i & Int32(1)) if const_expr(self.kv_stages == 2) else Int32(0)
                k_slot_addr = slot_k_base + (Uint32(st * Int32(16384)) if const_expr(self.kv_stages == 2) else Uint32(0))
                v_slot_addr = slot_v_base + (Uint32(st * Int32(16384)) if const_expr(self.kv_stages == 2) else Uint32(0))
                v_base_cur = sV_base + (Uint32(st * Int32(16384)) if const_expr(self.kv_stages == 2) else Uint32(0))

                if t_i > Int32(0) and (t_i & Int32(3)) == Int32(0):
                    rem_t = n_tiles - t_i
                    chk_t2 = Int32(4) if rem_t > Int32(4) else rem_t
                    rel_d_base = self._preload_rel_chunk(
                        tile, chk_t2, pos_q, tok_i64, kh, warp_id, lane, g_id, t_id,
                        h0, h1, h0_ok, h1_ok, rB0, rB1, mRel, mRelProjT, sRel, sRel_base,
                    )
                    cute.arch.barrier()

                # 1. Wait K(t) -> 2-deep pipelined ldmatrix + mma.sync.m16n8k16 (kb = 0..7)
                cute.arch.mbarrier_wait(mbar_base + st, (ph_k >> st) & Int32(1))
                ph_k = ph_k ^ (Int32(1) << st)

                c0, c1, c2, c3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                pa0, pa1, pa2, pa3 = _ldmatrix_x4_sync(k_slot_addr + Uint32((k_col_hi ^ k_r7) * 16))
                na0, na1, na2, na3 = _ldmatrix_x4_sync(k_slot_addr + Uint32(((2 + k_col_hi) ^ k_r7) * 16))
                for kb in cutlass.range_constexpr(8):
                    c0, c1, c2, c3 = _mma_m16n8k16_bf16(
                        pa0, pa1, pa2, pa3, rQ0[kb], rQ1[kb], c0, c1, c2, c3
                    )
                    pa0, pa1, pa2, pa3 = na0, na1, na2, na3
                    if cutlass.const_expr(kb + 2 < 8):
                        kn = kb + 2
                        slab = kn >> 2
                        chunk = ((kn & 3) * 2) + k_col_hi
                        swz = chunk ^ k_r7
                        na0, na1, na2, na3 = _ldmatrix_x4_sync(
                            k_slot_addr + Uint32(slab * 8192) + Uint32(swz * 16)
                        )

                # 2. Exact 0-ULP rel_bias (from SMEM sRel!) + causal/SWA mask + warp max
                k_lo = kv_base + col_lo
                k_hi = kv_base + col_hi
                d_lo = pos_q - k_lo
                d_hi = pos_q - k_hi
                vis_lo = (k_lo < nk) and (d_lo >= Int32(0))
                vis_hi = (k_hi < nk) and (d_hi >= Int32(0))
                if const_expr(self.is_local):
                    vis_lo = vis_lo and (d_lo < Int32(self.window_size))
                    vis_hi = vis_hi and (d_hi < Int32(self.window_size))

                s0 = neg_inf
                s1 = neg_inf
                s2 = neg_inf
                s3 = neg_inf
                if vis_lo and h0_ok:
                    v0 = c0
                    if has_rel_tile and (d_lo < Int32(self.rel_extent)):
                        v0 = _fma_rn(sRel[h0, d_lo - rel_d_base].to(Float32), inv_scale, v0)
                    s0 = v0
                if vis_lo and h1_ok:
                    v1 = c1
                    if has_rel_tile and (d_lo < Int32(self.rel_extent)):
                        v1 = _fma_rn(sRel[h1, d_lo - rel_d_base].to(Float32), inv_scale, v1)
                    s1 = v1
                if vis_hi and h0_ok:
                    v2 = c2
                    if has_rel_tile and (d_hi < Int32(self.rel_extent)):
                        v2 = _fma_rn(sRel[h0, d_hi - rel_d_base].to(Float32), inv_scale, v2)
                    s2 = v2
                if vis_hi and h1_ok:
                    v3 = c3
                    if has_rel_tile and (d_hi < Int32(self.rel_extent)):
                        v3 = _fma_rn(sRel[h1, d_hi - rel_d_base].to(Float32), inv_scale, v3)
                    s3 = v3

                m0 = cute.arch.fmax(s0, s2)
                m1 = cute.arch.fmax(s1, s3)
                m0 = cute.arch.fmax(m0, cute.arch.shuffle_sync_bfly(m0, offset=4, mask=-1, mask_and_clamp=31))
                m0 = cute.arch.fmax(m0, cute.arch.shuffle_sync_bfly(m0, offset=8, mask=-1, mask_and_clamp=31))
                m0 = cute.arch.fmax(m0, cute.arch.shuffle_sync_bfly(m0, offset=16, mask=-1, mask_and_clamp=31))
                m1 = cute.arch.fmax(m1, cute.arch.shuffle_sync_bfly(m1, offset=4, mask=-1, mask_and_clamp=31))
                m1 = cute.arch.fmax(m1, cute.arch.shuffle_sync_bfly(m1, offset=8, mask=-1, mask_and_clamp=31))
                m1 = cute.arch.fmax(m1, cute.arch.shuffle_sync_bfly(m1, offset=16, mask=-1, mask_and_clamp=31))
                if g_id == Int32(0):
                    sRedMax[warp_id, h0] = m0
                    sRedMax[warp_id, h1] = m1
                if is_first:
                    if tidx < Int32(self.gqa):
                        sNorm[tidx] = Float32(0.0)

                # Barrier #1: frees sK[st] and syncs sRedMax + sNorm reset
                cute.arch.barrier()

                if t_i + Int32(self.kv_stages) < n_tiles:
                    self._load_kv_tile(
                        st, tile + Int32(self.kv_stages), b, kh, nk, tidx, warp_id, mbar_base, tx_kv, cp_kv, tma_K, tKs, tKg, mTable
                    )

                # 3. Exact 0-ULP Lazy-Rescale Softmax + 6-level binary sum tree
                mt0 = cute.arch.fmax(
                    cute.arch.fmax(sRedMax[0, h0], sRedMax[1, h0]),
                    cute.arch.fmax(sRedMax[2, h0], sRedMax[3, h0]),
                )
                mt1 = cute.arch.fmax(
                    cute.arch.fmax(sRedMax[0, h1], sRedMax[1, h1]),
                    cute.arch.fmax(sRedMax[2, h1], sRedMax[3, h1]),
                )
                nm0 = mt0 if is_first else cute.arch.fmax(rSplitMax0, mt0)
                nm1 = mt1 if is_first else cute.arch.fmax(rSplitMax1, mt1)
                ms0 = Float32(0.0) if nm0 == neg_inf else nm0
                ms1 = Float32(0.0) if nm1 == neg_inf else nm1
                al0 = Float32(0.0)
                al1 = Float32(0.0)
                mu0 = ms0
                mu1 = ms1
                if not is_first:
                    ch0 = _mul_rn(_sub_rn(rSplitMax0, ms0), scale_log2)
                    if ch0 >= Float32(LAZY_RESCALE_LOG2):
                        mu0 = rSplitMax0
                        nm0 = rSplitMax0
                        al0 = Float32(1.0)
                    else:
                        al0 = _ex2_ftz(ch0)
                    ch1 = _mul_rn(_sub_rn(rSplitMax1, ms1), scale_log2)
                    if ch1 >= Float32(LAZY_RESCALE_LOG2):
                        mu1 = rSplitMax1
                        nm1 = rSplitMax1
                        al1 = Float32(1.0)
                    else:
                        al1 = _ex2_ftz(ch1)
                rSplitMax0 = nm0
                rSplitMax1 = nm1

                neg_ms0 = _sub_rn(Float32(0.0), _mul_rn(mu0, scale_log2))
                neg_ms1 = _sub_rn(Float32(0.0), _mul_rn(mu1, scale_log2))
                p0 = _ex2_ftz(_fma_rn(s0, scale_log2, neg_ms0))
                p1 = _ex2_ftz(_fma_rn(s1, scale_log2, neg_ms1))
                p2 = _ex2_ftz(_fma_rn(s2, scale_log2, neg_ms0))
                p3 = _ex2_ftz(_fma_rn(s3, scale_log2, neg_ms1))

                if h0_ok:
                    sP[h0, col_lo] = _cvt_bf16_rn(p0)
                    sP[h0, col_hi] = _cvt_bf16_rn(p2)
                if h1_ok:
                    sP[h1, col_lo] = _cvt_bf16_rn(p1)
                    sP[h1, col_hi] = _cvt_bf16_rn(p3)

                sum0_lo = _add_rn(p0, cute.arch.shuffle_sync_bfly(p0, offset=4, mask=-1, mask_and_clamp=31))
                sum0_lo = _add_rn(sum0_lo, cute.arch.shuffle_sync_bfly(sum0_lo, offset=8, mask=-1, mask_and_clamp=31))
                sum0_lo = _add_rn(sum0_lo, cute.arch.shuffle_sync_bfly(sum0_lo, offset=16, mask=-1, mask_and_clamp=31))
                sum0_hi = _add_rn(p2, cute.arch.shuffle_sync_bfly(p2, offset=4, mask=-1, mask_and_clamp=31))
                sum0_hi = _add_rn(sum0_hi, cute.arch.shuffle_sync_bfly(sum0_hi, offset=8, mask=-1, mask_and_clamp=31))
                sum0_hi = _add_rn(sum0_hi, cute.arch.shuffle_sync_bfly(sum0_hi, offset=16, mask=-1, mask_and_clamp=31))

                sum1_lo = _add_rn(p1, cute.arch.shuffle_sync_bfly(p1, offset=4, mask=-1, mask_and_clamp=31))
                sum1_lo = _add_rn(sum1_lo, cute.arch.shuffle_sync_bfly(sum1_lo, offset=8, mask=-1, mask_and_clamp=31))
                sum1_lo = _add_rn(sum1_lo, cute.arch.shuffle_sync_bfly(sum1_lo, offset=16, mask=-1, mask_and_clamp=31))
                sum1_hi = _add_rn(p3, cute.arch.shuffle_sync_bfly(p3, offset=4, mask=-1, mask_and_clamp=31))
                sum1_hi = _add_rn(sum1_hi, cute.arch.shuffle_sync_bfly(sum1_hi, offset=8, mask=-1, mask_and_clamp=31))
                sum1_hi = _add_rn(sum1_hi, cute.arch.shuffle_sync_bfly(sum1_hi, offset=16, mask=-1, mask_and_clamp=31))

                if g_id == Int32(0):
                    sRedSum[warp_id, h0] = _add_rn(sum0_lo, sum0_hi)
                    sRedSum[warp_id, h1] = _add_rn(sum1_lo, sum1_hi)

                # Barrier #2: syncs sP and sRedSum
                cute.arch.barrier()

                if warp_id == Int32(0) and g_id == Int32(0):
                    s_tot0 = _add_rn(
                        _add_rn(sRedSum[0, h0], sRedSum[1, h0]),
                        _add_rn(sRedSum[2, h0], sRedSum[3, h0]),
                    )
                    s_tot1 = _add_rn(
                        _add_rn(sRedSum[0, h1], sRedSum[1, h1]),
                        _add_rn(sRedSum[2, h1], sRedSum[3, h1]),
                    )
                    if h0_ok:
                        nv0 = s_tot0 if is_first else _fma_rn(sNorm[h0], al0, s_tot0)
                        sNorm[h0] = nv0
                        if is_last:
                            empty0 = nv0 <= Float32(0.0)
                            sSplitInv[h0] = Float32(0.0) if empty0 else _rcp_rn(nv0)
                            sSplitLse[h0] = neg_inf if empty0 else _fma_rn(nm0, scale_log2, _lg2_ftz(nv0))
                    if h1_ok:
                        nv1 = s_tot1 if is_first else _fma_rn(sNorm[h1], al1, s_tot1)
                        sNorm[h1] = nv1
                        if is_last:
                            empty1 = nv1 <= Float32(0.0)
                            sSplitInv[h1] = Float32(0.0) if empty1 else _rcp_rn(nv1)
                            sSplitLse[h1] = neg_inf if empty1 else _fma_rn(nm1, scale_log2, _lg2_ftz(nv1))

                for kb in cutlass.range_constexpr(4):
                    rP0[kb], rP1[kb] = _ldmatrix_x2_sync(p_ldm_base + Uint32(kb * 32))

                # 4. Wait V(t), zero OOB NaN-tail if needed, rescale rSplitAcc, run exact PV MMA
                cute.arch.mbarrier_wait(mbar_base + Int32(self.kv_stages) + st, (ph_v >> st) & Int32(1))
                ph_v = ph_v ^ (Int32(1) << st)

                if kv_base + Int32(64) > nk:
                    valid_rows = nk - kv_base
                    if valid_rows < Int32(0):
                        valid_rows = Int32(0)
                    d_chunk = tidx & Int32(15)
                    row_off_t = tidx >> Int32(4)
                    slab_b = (d_chunk >> Int32(3)) * Int32(8192)
                    ch_in_slab = d_chunk & Int32(7)
                    z = Uint32(0)
                    k_row = valid_rows + row_off_t
                    while k_row < Int32(64):
                        swz_b = (ch_in_slab ^ (k_row & Int32(7))) * Int32(16)
                        st_shared_v4_u32(v_base_cur + Uint32(slab_b + k_row * Int32(128) + swz_b), z, z, z, z)
                        k_row += Int32(8)
                    cute.arch.barrier()

                if is_first:
                    for i in cutlass.range_constexpr(8):
                        rSplitAcc[i] = Float32(0.0)
                else:
                    if al0 != Float32(1.0):
                        rSplitAcc[0] = _mul_rn(rSplitAcc[0], al0)
                        rSplitAcc[2] = _mul_rn(rSplitAcc[2], al0)
                        rSplitAcc[4] = _mul_rn(rSplitAcc[4], al0)
                        rSplitAcc[6] = _mul_rn(rSplitAcc[6], al0)
                    if al1 != Float32(1.0):
                        rSplitAcc[1] = _mul_rn(rSplitAcc[1], al1)
                        rSplitAcc[3] = _mul_rn(rSplitAcc[3], al1)
                        rSplitAcc[5] = _mul_rn(rSplitAcc[5], al1)
                        rSplitAcc[7] = _mul_rn(rSplitAcc[7], al1)

                for kb in cutlass.range_constexpr(4):
                    row_off = v_slot_addr + Uint32(kb * 2048)
                    a00, a01, a02, a03 = _ldmatrix_x4_trans_sync(row_off + v_swz0)
                    a10, a11, a12, a13 = _ldmatrix_x4_trans_sync(row_off + v_swz1)
                    rp0, rp1 = rP0[kb], rP1[kb]
                    rSplitAcc[0], rSplitAcc[1], rSplitAcc[2], rSplitAcc[3] = _mma_m16n8k16_bf16(
                        a00, a01, a02, a03, rp0, rp1,
                        rSplitAcc[0], rSplitAcc[1], rSplitAcc[2], rSplitAcc[3],
                    )
                    rSplitAcc[4], rSplitAcc[5], rSplitAcc[6], rSplitAcc[7] = _mma_m16n8k16_bf16(
                        a10, a11, a12, a13, rp0, rp1,
                        rSplitAcc[4], rSplitAcc[5], rSplitAcc[6], rSplitAcc[7],
                    )

                # Barrier #3: frees sV[st] and syncs sSplitInv/sSplitLse
                cute.arch.barrier()

                if t_i + Int32(self.kv_stages) < n_tiles:
                    self._load_kv_tile(
                        Int32(self.kv_stages) + st,
                        tile + Int32(self.kv_stages),
                        b, kh, nk, tidx, warp_id, mbar_base, tx_kv, cp_kv, tma_V, tVs, tVg, mTable,
                    )

            return ph_k, ph_v

        @cute.jit
        def _emit_head_out(
            self,
            tok_i64: Int64,
            hq_i64: Int64,
            tidx: Int32,
            acc_val: Float32,
            max_val: Float32,
            den_val: Float32,
            mSinks: cute.Tensor,
            mGate: cute.Tensor,
            mOut: cute.Tensor,
            mLse: cute.Tensor,
        ):
            d_i64 = Int64(tidx)
            empty = den_val <= Float32(0.0)
            inv_l = Float32(0.0) if empty else _rcp_rn(den_val)
            lse_log2 = Float32(-float("inf")) if empty else _add_rn(max_val, _lg2_ftz(den_val))
            lse_nat = Float32(-float("inf")) if empty else _mul_rn(lse_log2, Float32(LN2))
            sink_f = mSinks[tok_i64, hq_i64].to(Float32)
            sink_sig = Float32(0.0) if empty else _inkling2_sigmoid_exact(_sub_rn(lse_nat, sink_f))
            o_fp32 = _mul_rn(acc_val, inv_l)
            if const_expr(self.has_gate):
                g_f = mGate[tok_i64, hq_i64, d_i64].to(Float32)
                g_sig = _inkling2_sigmoid_exact(g_f)
                out_val = _mul_rn(_mul_rn(o_fp32, g_sig), sink_sig)
            else:
                out_val = _mul_rn(o_fp32, sink_sig)
            mOut[tok_i64, hq_i64, d_i64] = _cvt_bf16_rn(out_val)
            if const_expr(self.store_lse):
                if tidx == Int32(0):
                    mLse[tok_i64, hq_i64] = lse_nat

        @cute.kernel
        def kernel(
            self,
            mQ_raw,
            mK,
            mV,
            mRel,
            mRelProjT,
            mSinks,
            mGate,
            mOut,
            mLse,
            mP0,
            mL0,
            mTable,
            mUsedK,
            mCuQ,
            tma_K,
            tma_V,
            mma_qk,
            sKV_layout,
            tx_kv: cutlass.Constexpr[int],
            inv_scale: Float32,
            scale_log2: Float32,
            nc: Int32,
            max_slots: Int32,
        ):
            tidx, _, _ = cute.arch.thread_idx()
            b, kh, c = cute.arch.block_idx()
            warp_id = tidx >> Int32(5)
            lane = tidx & Int32(31)
            g_id = lane >> Int32(2)
            t_id = lane & Int32(3)

            smem = utils.SmemAllocator()
            storage = smem.allocate(self.ss)
            mbar_base = storage.tma_mbar.data_ptr()
            if tidx == Int32(0):
                for m_i in cutlass.range_constexpr(2 * self.kv_stages):
                    cute.arch.mbarrier_init(mbar_base + Int32(m_i), 1)
            cute.arch.mbarrier_init_fence()

            sKV = storage.sKV.get_tensor(sKV_layout.outer, swizzle=sKV_layout.inner)
            sKV_base = Uint32(storage.sKV.data_ptr().toint())
            sV_base = sKV_base + Uint32(self.kv_stages * 16384)
            sQ_base = Uint32(storage.sQ.data_ptr().toint())
            sRel = storage.sRel.get_tensor(cute.make_layout((8, 272), stride=(272, 1)))
            sRel_base = Uint32(storage.sRel.data_ptr().toint())
            sP = storage.sP.get_tensor(cute.make_layout((8, 64), stride=(64, 1)))
            sP_base = Uint32(storage.sP.data_ptr().toint())
            sRedMax = storage.sRedMax.get_tensor(cute.make_layout((4, 8), stride=(8, 1)))
            sRedSum = storage.sRedSum.get_tensor(cute.make_layout((4, 8), stride=(8, 1)))
            sNorm = storage.sNorm.get_tensor(cute.make_layout((8,)))
            sSplitLse = storage.sSplitLse.get_tensor(cute.make_layout((8,)))
            sSplitInv = storage.sSplitInv.get_tensor(cute.make_layout((8,)))

            # Zero inactive heads of sP once per CTA
            if const_expr(self.gqa < 8):
                for h_pad in cutlass.range_constexpr(self.gqa, 8):
                    if tidx < Int32(64):
                        sP[h_pad, tidx] = BFloat16(0.0)

            thr_qk = mma_qk.get_slice(0)
            if const_expr(self.page_size == 64):
                gK = cute.local_tile(mK[None, None, kh, None], (64, _HEAD_DIM, 1), (0, 0, None))
                gV = cute.local_tile(mV[None, None, kh, None], (64, _HEAD_DIM, 1), (0, 0, None))
                tKs, tKg = cpasync.tma_partition(
                    tma_K, 0, cute.make_layout(1),
                    cute.group_modes(sKV, 0, 3), cute.group_modes(thr_qk.partition_A(gK), 0, 3),
                )
                tVs, tVg = cpasync.tma_partition(
                    tma_V, 0, cute.make_layout(1),
                    cute.group_modes(sKV, 0, 3), cute.group_modes(thr_qk.partition_A(gV), 0, 3),
                )
            elif const_expr(self.page_size > KV_TILE):
                gK = cute.local_tile(mK[None, None, None, kh, None], (64, _HEAD_DIM, 1, 1), (0, 0, None, None))
                gV = cute.local_tile(mV[None, None, None, kh, None], (64, _HEAD_DIM, 1, 1), (0, 0, None, None))
                tKs, tKg = cpasync.tma_partition(
                    tma_K, 0, cute.make_layout(1),
                    cute.group_modes(sKV, 0, 3), cute.group_modes(thr_qk.partition_A(gK), 0, 3),
                )
                tVs, tVg = cpasync.tma_partition(
                    tma_V, 0, cute.make_layout(1),
                    cute.group_modes(sKV, 0, 3), cute.group_modes(thr_qk.partition_A(gV), 0, 3),
                )
            else:
                sKV_paged = storage.sKV.get_tensor(
                    cute.make_layout(
                        (self.page_size, 64, 2, self.n_sub, 2 * self.kv_stages),
                        stride=(64, 1, 4096, self.page_size * 64, 8192),
                    ),
                    swizzle=sKV_layout.inner,
                )
                tKs, tKg = cpasync.tma_partition(
                    tma_K, 0, cute.make_layout(1),
                    cute.group_modes(sKV_paged, 0, 3), cute.zipped_divide(mK, (self.page_size, 64, 2)),
                )
                tVs, tVg = cpasync.tma_partition(
                    tma_V, 0, cute.make_layout(1),
                    cute.group_modes(sKV_paged, 0, 3), cute.zipped_divide(mV, (self.page_size, 64, 2)),
                )

            cute.arch.barrier()

            nk = mUsedK[b]
            if const_expr(self.is_single_q):
                q_start = b
                q_len = Int32(1)
            else:
                q_start = mCuQ[b]
                q_len = mCuQ[b + Int32(1)] - q_start
            past = nk - q_len
            region_sz = Int32(self.region_size)
            cp_kv = Int64(_EVICT_FIRST if self.evict_kv else _EVICT_NORMAL)
            neg_inf = Float32(-float("inf"))

            # Precompute warp-MMA lane coordinates
            l8 = lane & Int32(7)
            hi8 = (lane >> Int32(3)) & Int32(1)
            q_ldm_base = sQ_base + Uint32((l8 * Int32(_HEAD_DIM) + hi8 * Int32(8)) * Int32(2))
            p_ldm_base = sP_base + Uint32((l8 * Int32(64) + hi8 * Int32(8)) * Int32(2))

            k_row_l = warp_id * Int32(16) + (lane & Int32(15))
            k_col_hi = (lane >> Int32(4)) & Int32(1)
            k_r7 = k_row_l & Int32(7)
            slot_k_base = sKV_base + Uint32(k_row_l * Int32(128))

            v_slab = warp_id >> Int32(1)
            v_dhalf = warp_id & Int32(1)
            v_tok_off = ((lane >> Int32(1)) & Int32(8)) | (lane & Int32(7))
            v_col_hi = (lane >> Int32(3)) & Int32(1)
            v_r7 = v_tok_off & Int32(7)
            slot_v_base = sV_base + Uint32(v_slab * Int32(8192)) + Uint32(v_tok_off * Int32(128))
            v_swz0 = Uint32(((v_dhalf * Int32(4) + v_col_hi) ^ v_r7) * Int32(16))
            v_swz1 = Uint32(((v_dhalf * Int32(4) + Int32(2) + v_col_hi) ^ v_r7) * Int32(16))

            h0 = t_id * Int32(2)
            h1 = h0 + Int32(1)
            h0_ok = h0 < Int32(self.gqa)
            h1_ok = h1 < Int32(self.gqa)
            col_lo = warp_id * Int32(16) + g_id
            col_hi = col_lo + Int32(8)

            rQ0 = cute.make_rmem_tensor((8,), Uint32)
            rQ1 = cute.make_rmem_tensor((8,), Uint32)
            rSplitAcc = cute.make_rmem_tensor((8,), Float32)
            rTotalAcc = cute.make_rmem_tensor((8,), Float32)

            q_base = mQ_raw.iterator.toint()
            sq0_b = Int64(mQ_raw.stride[0]) * Int64(2)
            sq1_b = Int64(mQ_raw.stride[1]) * Int64(2)
            h_ld = tidx >> Int32(4)
            d8_ld = tidx & Int32(15)
            p0_base = mP0.iterator.toint()
            sp0_0 = Int64(mP0.stride[0]) * Int64(4)
            sp0_1 = Int64(mP0.stride[1]) * Int64(4)
            sp0_2 = Int64(mP0.stride[2]) * Int64(4)

            ph_k = Int32(0)
            ph_v = Int32(0)

            for q_loc in cutlass.range(0, q_len, unroll=1):
                tok_idx = q_start + q_loc
                tok_i64 = Int64(tok_idx)
                pos_q = past + q_loc

                has_keys = (nk > Int32(0)) and (pos_q >= Int32(0))
                r_start = Int32(0)
                if const_expr(self.is_local):
                    lo_w = pos_q - Int32(self.window_size - 1)
                    r_start = (lo_w if lo_w > Int32(0) else Int32(0)) // region_sz
                r_end_incl = (pos_q if pos_q < nk - Int32(1) else nk - Int32(1)) // region_sz
                num_active = (
                    (r_end_incl - r_start + Int32(1))
                    if (has_keys and r_end_incl >= r_start)
                    else Int32(0)
                )

                # ------------------------------------------------------------
                # Mode A: Cluster-4 DSMEM SWA Fold (variant=4, cluster_size=4)
                # Fire TMA K/V for slot c FIRST so Q, sRel, sPeerLse overlap HBM!
                # ------------------------------------------------------------
                if const_expr(self.use_cluster):
                    sPeerO = storage.sPeerO.get_tensor(cute.make_layout((2, 8, _HEAD_DIM), stride=(1024, _HEAD_DIM, 1)))
                    sPeerLse = storage.sPeerLse.get_tensor(cute.make_layout((2, 8), stride=(8, 1)))

                    first_t0 = Int32(0)
                    n_t0 = Int32(0)
                    has_s0 = c < num_active
                    if has_s0:
                        r_idx0 = r_start + c
                        begin0 = r_idx0 * region_sz
                        end_cap0 = pos_q + Int32(1)
                        end_r0 = begin0 + region_sz
                        end0 = nk if nk < end_cap0 else end_cap0
                        end0 = end0 if end0 < end_r0 else end_r0
                        low_k0 = begin0
                        if const_expr(self.is_local):
                            lo_w0 = pos_q - Int32(self.window_size - 1)
                            if lo_w0 > low_k0:
                                low_k0 = lo_w0
                        first_t0 = low_k0 >> Int32(6)
                        last_t0 = (end0 - Int32(1)) >> Int32(6)
                        n_t0 = last_t0 - first_t0 + Int32(1)
                        self._load_kv_tile(
                            Int32(0), first_t0, b, kh, nk, tidx, warp_id, mbar_base, tx_kv, cp_kv, tma_K, tKs, tKg, mTable
                        )
                        self._load_kv_tile(
                            Int32(self.kv_stages), first_t0, b, kh, nk, tidx, warp_id, mbar_base, tx_kv, cp_kv, tma_V, tVs, tVg, mTable
                        )
                        if const_expr(self.kv_stages == 2):
                            if n_t0 > Int32(1):
                                self._load_kv_tile(
                                    Int32(1), first_t0 + Int32(1), b, kh, nk, tidx, warp_id, mbar_base, tx_kv, cp_kv, tma_K, tKs, tKg, mTable
                                )
                                self._load_kv_tile(
                                    Int32(3), first_t0 + Int32(1), b, kh, nk, tidx, warp_id, mbar_base, tx_kv, cp_kv, tma_V, tVs, tVg, mTable
                                )

                    # In parallel with TMA K/V: load Q, preload sRel, init sPeerLse
                    sQ_dst = sQ_base + Uint32((h_ld * Int32(_HEAD_DIM) + d8_ld * Int32(8)) * Int32(2))
                    if h_ld < Int32(self.gqa):
                        hq_ld = Int64(kh * self.gqa + h_ld)
                        qw0, qw1, qw2, qw3 = ld_global_v4_u32(
                            q_base + tok_i64 * sq0_b + hq_ld * sq1_b + Int64(d8_ld * 16)
                        )
                        st_shared_v4_u32(sQ_dst, qw0, qw1, qw2, qw3)
                    else:
                        z = Uint32(0)
                        st_shared_v4_u32(sQ_dst, z, z, z, z)
                    if tidx < Int32(16):
                        sPeerLse[tidx >> Int32(3), tidx & Int32(7)] = neg_inf
                    rB0 = Uint32(0)
                    rB1 = Uint32(0)
                    if const_expr(self.use_otf_rel):
                        rB0, rB1 = self._load_reff_b_regs(tok_i64, kh, g_id, t_id, mRel)
                    rel_d0 = Int32(0)
                    if has_s0:
                        chk_t0 = Int32(4) if n_t0 > Int32(4) else n_t0
                        rel_d0 = self._preload_rel_chunk(
                            first_t0, chk_t0, pos_q, tok_i64, kh, warp_id, lane, g_id, t_id,
                            h0, h1, h0_ok, h1_ok, rB0, rB1, mRel, mRelProjT, sRel, sRel_base,
                        )
                    cute.arch.barrier()

                    for kb in cutlass.range_constexpr(8):
                        rQ0[kb], rQ1[kb] = _ldmatrix_x2_sync(q_ldm_base + Uint32(kb * 32))

                    # Slot c (local_slot=0, prologue TMA + sRel already overlapped!)
                    if has_s0:
                        ph_k, ph_v = self._run_region_tiles(
                            first_t0, n_t0, b, kh, nk, pos_q, tok_i64,
                            tidx, warp_id, lane, g_id, t_id, h0, h1, h0_ok, h1_ok, col_lo, col_hi,
                            k_col_hi, k_r7, slot_k_base, slot_v_base, sV_base, p_ldm_base,
                            v_swz0, v_swz1, inv_scale, scale_log2, cp_kv, tx_kv, mbar_base,
                            ph_k, ph_v, tma_K, tma_V, tKs, tKg, tVs, tVg, mTable, mRel, mRelProjT,
                            rQ0, rQ1, rB0, rB1, rSplitAcc, sRel, sRel_base, sP, sRedMax, sRedSum, sNorm,
                            sSplitInv, sSplitLse, True, rel_d0,
                        )
                        inv0 = sSplitInv[h0]
                        inv1 = sSplitInv[h1]
                        for dm in cutlass.range_constexpr(2):
                            d0 = warp_id * Int32(32) + Int32(dm * 16) + g_id
                            d1 = d0 + Int32(8)
                            if h0_ok:
                                sPeerO[0, h0, d0] = _mul_rn(rSplitAcc[dm * 4 + 0], inv0)
                                sPeerO[0, h0, d1] = _mul_rn(rSplitAcc[dm * 4 + 2], inv0)
                            if h1_ok:
                                sPeerO[0, h1, d0] = _mul_rn(rSplitAcc[dm * 4 + 1], inv1)
                                sPeerO[0, h1, d1] = _mul_rn(rSplitAcc[dm * 4 + 3], inv1)
                        if tidx < Int32(self.gqa):
                            sPeerLse[0, tidx] = sSplitLse[tidx]

                    # Rank 0 also computes slot 4 (local_slot=1) when unaligned window spans 5 regions
                    if c == Int32(0) and Int32(4) < num_active:
                        r_idx4 = r_start + Int32(4)
                        begin4 = r_idx4 * region_sz
                        end_cap4 = pos_q + Int32(1)
                        end_r4 = begin4 + region_sz
                        end4 = nk if nk < end_cap4 else end_cap4
                        end4 = end4 if end4 < end_r4 else end_r4
                        low_k4 = begin4
                        if const_expr(self.is_local):
                            lo_w4 = pos_q - Int32(self.window_size - 1)
                            if lo_w4 > low_k4:
                                low_k4 = lo_w4
                        first_t4 = low_k4 >> Int32(6)
                        last_t4 = (end4 - Int32(1)) >> Int32(6)
                        n_t4 = last_t4 - first_t4 + Int32(1)
                        ph_k, ph_v = self._run_region_tiles(
                            first_t4, n_t4, b, kh, nk, pos_q, tok_i64,
                            tidx, warp_id, lane, g_id, t_id, h0, h1, h0_ok, h1_ok, col_lo, col_hi,
                            k_col_hi, k_r7, slot_k_base, slot_v_base, sV_base, p_ldm_base,
                            v_swz0, v_swz1, inv_scale, scale_log2, cp_kv, tx_kv, mbar_base,
                            ph_k, ph_v, tma_K, tma_V, tKs, tKg, tVs, tVg, mTable, mRel, mRelProjT,
                            rQ0, rQ1, rB0, rB1, rSplitAcc, sRel, sRel_base, sP, sRedMax, sRedSum, sNorm,
                            sSplitInv, sSplitLse, False, Int32(0),
                        )
                        inv0 = sSplitInv[h0]
                        inv1 = sSplitInv[h1]
                        for dm in cutlass.range_constexpr(2):
                            d0 = warp_id * Int32(32) + Int32(dm * 16) + g_id
                            d1 = d0 + Int32(8)
                            if h0_ok:
                                sPeerO[1, h0, d0] = _mul_rn(rSplitAcc[dm * 4 + 0], inv0)
                                sPeerO[1, h0, d1] = _mul_rn(rSplitAcc[dm * 4 + 2], inv0)
                            if h1_ok:
                                sPeerO[1, h1, d0] = _mul_rn(rSplitAcc[dm * 4 + 1], inv1)
                                sPeerO[1, h1, d1] = _mul_rn(rSplitAcc[dm * 4 + 3], inv1)
                        if tidx < Int32(self.gqa):
                            sPeerLse[1, tidx] = sSplitLse[tidx]

                    cute.arch.cluster_arrive()
                    cute.arch.cluster_wait()

                    # Pre-map peer DSMEM pointers once outside head loop
                    plse_p0 = Int32(cute.arch.map_dsmem_ptr(storage.sPeerLse.data_ptr(), 0).toint())
                    plse_p1 = Int32(cute.arch.map_dsmem_ptr(storage.sPeerLse.data_ptr(), 1).toint())
                    plse_p2 = Int32(cute.arch.map_dsmem_ptr(storage.sPeerLse.data_ptr(), 2).toint())
                    plse_p3 = Int32(cute.arch.map_dsmem_ptr(storage.sPeerLse.data_ptr(), 3).toint())
                    po_p0 = Int32(cute.arch.map_dsmem_ptr(storage.sPeerO.data_ptr(), 0).toint())
                    po_p1 = Int32(cute.arch.map_dsmem_ptr(storage.sPeerO.data_ptr(), 1).toint())
                    po_p2 = Int32(cute.arch.map_dsmem_ptr(storage.sPeerO.data_ptr(), 2).toint())
                    po_p3 = Int32(cute.arch.map_dsmem_ptr(storage.sPeerO.data_ptr(), 3).toint())

                    rHAcc = cute.make_rmem_tensor((self.heads_per_rank,), Float32)
                    rHMax = cute.make_rmem_tensor((self.heads_per_rank,), Float32)
                    rHDen = cute.make_rmem_tensor((self.heads_per_rank,), Float32)
                    for hp in cutlass.range_constexpr(self.heads_per_rank):
                        h_id = c + Int32(hp * self.cluster_size)
                        o_tot = Float32(0.0)
                        m_tot = neg_inf
                        l_tot = Float32(0.0)
                        if h_id < Int32(self.gqa):
                            # Pipelined 5-slot DSMEM reads -> strict ascending 0->1->2->3->4 fold
                            off_l0 = h_id * Int32(4)
                            off_l1 = (Int32(8) + h_id) * Int32(4)
                            off_o0 = (h_id * Int32(_HEAD_DIM) + tidx) * Int32(4)
                            off_o1 = ((Int32(8) + h_id) * Int32(_HEAD_DIM) + tidx) * Int32(4)
                            lp0 = _ld_shared_cluster_f32(plse_p0 + off_l0)
                            lp1 = _ld_shared_cluster_f32(plse_p1 + off_l0)
                            lp2 = _ld_shared_cluster_f32(plse_p2 + off_l0)
                            lp3 = _ld_shared_cluster_f32(plse_p3 + off_l0)
                            lp4 = _ld_shared_cluster_f32(plse_p0 + off_l1)
                            op0 = _ld_shared_cluster_f32(po_p0 + off_o0) if lp0 != neg_inf else Float32(0.0)
                            op1 = _ld_shared_cluster_f32(po_p1 + off_o0) if lp1 != neg_inf else Float32(0.0)
                            op2 = _ld_shared_cluster_f32(po_p2 + off_o0) if lp2 != neg_inf else Float32(0.0)
                            op3 = _ld_shared_cluster_f32(po_p3 + off_o0) if lp3 != neg_inf else Float32(0.0)
                            op4 = _ld_shared_cluster_f32(po_p0 + off_o1) if lp4 != neg_inf else Float32(0.0)
                            for plse, po_val in ((lp0, op0), (lp1, op1), (lp2, op2), (lp3, op3), (lp4, op4)):
                                if plse != neg_inf:
                                    new_max = cute.arch.fmax(m_tot, plse)
                                    old_s = Float32(1.0) if m_tot == new_max else _ex2_noftz(_sub_rn(m_tot, new_max))
                                    new_s = Float32(1.0) if plse == new_max else _ex2_noftz(_sub_rn(plse, new_max))
                                    o_tot = _fma_rn(o_tot, old_s, _mul_rn(po_val, new_s))
                                    l_tot = _fma_rn(l_tot, old_s, new_s)
                                    m_tot = new_max
                        rHAcc[hp] = o_tot
                        rHMax[hp] = m_tot
                        rHDen[hp] = l_tot

                    cute.arch.cluster_arrive_relaxed()
                    cute.arch.cluster_wait()

                    for hp in cutlass.range_constexpr(self.heads_per_rank):
                        h_id = c + Int32(hp * self.cluster_size)
                        if h_id < Int32(self.gqa):
                            self._emit_head_out(
                                tok_i64, Int64(kh * self.gqa + h_id), tidx,
                                rHAcc[hp], rHMax[hp], rHDen[hp], mSinks, mGate, mOut, mLse,
                            )

                # ------------------------------------------------------------
                # Mode B: Single-CTA Fold (variant=4) or Split-KV (variant=3)
                # ------------------------------------------------------------
                else:
                    # Coalesced 128-bit load of Q[gqa, 128] into sQ[8, 128] (zero-padding gqa..7)
                    sQ_dst = sQ_base + Uint32((h_ld * Int32(_HEAD_DIM) + d8_ld * Int32(8)) * Int32(2))
                    if h_ld < Int32(self.gqa):
                        hq_ld = Int64(kh * self.gqa + h_ld)
                        qw0, qw1, qw2, qw3 = ld_global_v4_u32(
                            q_base + tok_i64 * sq0_b + hq_ld * sq1_b + Int64(d8_ld * 16)
                        )
                        st_shared_v4_u32(sQ_dst, qw0, qw1, qw2, qw3)
                    else:
                        z = Uint32(0)
                        st_shared_v4_u32(sQ_dst, z, z, z, z)
                    cute.arch.barrier()

                    for kb in cutlass.range_constexpr(8):
                        rQ0[kb], rQ1[kb] = _ldmatrix_x2_sync(q_ldm_base + Uint32(kb * 32))

                    rB0 = Uint32(0)
                    rB1 = Uint32(0)
                    if const_expr(self.use_otf_rel):
                        rB0, rB1 = self._load_reff_b_regs(tok_i64, kh, g_id, t_id, mRel)

                    rTotalMax0 = neg_inf
                    rTotalMax1 = neg_inf
                    rTotalDen0 = Float32(0.0)
                    rTotalDen1 = Float32(0.0)
                    if const_expr(self.variant == 4):
                        for i in cutlass.range_constexpr(8):
                            rTotalAcc[i] = Float32(0.0)

                    sp_start = Int32(0) if const_expr(self.variant == 4) else c
                    sp_end = num_active if const_expr(self.variant == 4) else max_slots
                    sp_step = Int32(1) if const_expr(self.variant == 4) else nc

                    for slot in cutlass.range(sp_start, sp_end, sp_step, unroll=1):
                        if slot < num_active:
                            r_idx = r_start + slot
                            begin = r_idx * region_sz
                            end_cap = pos_q + Int32(1)
                            end_r = begin + region_sz
                            end = nk if nk < end_cap else end_cap
                            end = end if end < end_r else end_r
                            low_k = begin
                            if const_expr(self.is_local):
                                lo_w2 = pos_q - Int32(self.window_size - 1)
                                if lo_w2 > low_k:
                                    low_k = lo_w2
                            first_tile = low_k >> Int32(6)
                            last_tile = (end - Int32(1)) >> Int32(6)
                            n_tiles = last_tile - first_tile + Int32(1)

                            ph_k, ph_v = self._run_region_tiles(
                                first_tile, n_tiles, b, kh, nk, pos_q, tok_i64,
                                tidx, warp_id, lane, g_id, t_id, h0, h1, h0_ok, h1_ok, col_lo, col_hi,
                                k_col_hi, k_r7, slot_k_base, slot_v_base, sV_base, p_ldm_base,
                                v_swz0, v_swz1, inv_scale, scale_log2, cp_kv, tx_kv, mbar_base,
                                ph_k, ph_v, tma_K, tma_V, tKs, tKg, tVs, tVg, mTable, mRel, mRelProjT,
                                rQ0, rQ1, rB0, rB1, rSplitAcc, sRel, sRel_base, sP, sRedMax, sRedSum, sNorm,
                                sSplitInv, sSplitLse, False, Int32(0),
                            )

                            if const_expr(self.variant == 4):
                                if h0_ok:
                                    plse0 = sSplitLse[h0]
                                    if plse0 != neg_inf:
                                        inv0 = sSplitInv[h0]
                                        new_max0 = cute.arch.fmax(rTotalMax0, plse0)
                                        old_s0 = Float32(1.0) if rTotalMax0 == new_max0 else _ex2_noftz(_sub_rn(rTotalMax0, new_max0))
                                        new_s0 = Float32(1.0) if plse0 == new_max0 else _ex2_noftz(_sub_rn(plse0, new_max0))
                                        rTotalDen0 = _fma_rn(rTotalDen0, old_s0, new_s0)
                                        rTotalMax0 = new_max0
                                        for dm in cutlass.range_constexpr(2):
                                            rTotalAcc[dm * 4 + 0] = _fma_rn(
                                                rTotalAcc[dm * 4 + 0], old_s0, _mul_rn(_mul_rn(rSplitAcc[dm * 4 + 0], inv0), new_s0)
                                            )
                                            rTotalAcc[dm * 4 + 2] = _fma_rn(
                                                rTotalAcc[dm * 4 + 2], old_s0, _mul_rn(_mul_rn(rSplitAcc[dm * 4 + 2], inv0), new_s0)
                                            )
                                if h1_ok:
                                    plse1 = sSplitLse[h1]
                                    if plse1 != neg_inf:
                                        inv1 = sSplitInv[h1]
                                        new_max1 = cute.arch.fmax(rTotalMax1, plse1)
                                        old_s1 = Float32(1.0) if rTotalMax1 == new_max1 else _ex2_noftz(_sub_rn(rTotalMax1, new_max1))
                                        new_s1 = Float32(1.0) if plse1 == new_max1 else _ex2_noftz(_sub_rn(plse1, new_max1))
                                        rTotalDen1 = _fma_rn(rTotalDen1, old_s1, new_s1)
                                        rTotalMax1 = new_max1
                                        for dm in cutlass.range_constexpr(2):
                                            rTotalAcc[dm * 4 + 1] = _fma_rn(
                                                rTotalAcc[dm * 4 + 1], old_s1, _mul_rn(_mul_rn(rSplitAcc[dm * 4 + 1], inv1), new_s1)
                                            )
                                            rTotalAcc[dm * 4 + 3] = _fma_rn(
                                                rTotalAcc[dm * 4 + 3], old_s1, _mul_rn(_mul_rn(rSplitAcc[dm * 4 + 3], inv1), new_s1)
                                            )
                            else:
                                # Stage normalized FP32 partials into dead sKV[0] (4 KiB <= 16 KiB) for coalesced STG.128!
                                sStage = cute.make_tensor(
                                    cute.recast_ptr(storage.sKV.data_ptr(), dtype=Float32),
                                    cute.make_layout((8, _HEAD_DIM), stride=(_HEAD_DIM, 1)),
                                )
                                inv0 = sSplitInv[h0]
                                inv1 = sSplitInv[h1]
                                for dm in cutlass.range_constexpr(2):
                                    d0 = warp_id * Int32(32) + Int32(dm * 16) + g_id
                                    d1 = d0 + Int32(8)
                                    if h0_ok:
                                        sStage[h0, d0] = _mul_rn(rSplitAcc[dm * 4 + 0], inv0)
                                        sStage[h0, d1] = _mul_rn(rSplitAcc[dm * 4 + 2], inv0)
                                    if h1_ok:
                                        sStage[h1, d0] = _mul_rn(rSplitAcc[dm * 4 + 1], inv1)
                                        sStage[h1, d1] = _mul_rn(rSplitAcc[dm * 4 + 3], inv1)
                                cute.arch.barrier()
                                slot_i64 = Int64(slot)
                                sStage_base = Uint32(storage.sKV.data_ptr().toint())
                                # 4 warps write up to 4 heads concurrently via coalesced STG.128 (32 lanes x 16B = 512B!)
                                h_w = warp_id
                                while h_w < Int32(self.gqa):
                                    hq_i64 = Int64(kh * self.gqa + h_w)
                                    v0, v1, v2, v3 = ld_shared_v4_f32(
                                        sStage_base + Uint32(h_w * Int32(512) + lane * Int32(16))
                                    )
                                    p_dst = p0_base + tok_i64 * sp0_0 + hq_i64 * sp0_1 + slot_i64 * sp0_2 + Int64(lane * 16)
                                    # Keep mP0 resident in 126 MB L2 for PDL Merge (KV streams with EVICT_FIRST)!
                                    st_global_v4_f32(p_dst, v0, v1, v2, v3)
                                    if lane == Int32(0):
                                        mL0[tok_i64, hq_i64, slot_i64] = sSplitLse[h_w]
                                    h_w += Int32(4)
                                cute.arch.barrier()
                        elif const_expr(self.variant == 3):
                            if tidx < Int32(self.gqa):
                                hq_i64 = Int64(kh * self.gqa + tidx)
                                mL0[tok_i64, hq_i64, Int64(slot)] = neg_inf

                    if const_expr(self.variant == 4):
                        # Stage final FP32 totals + max/den into dead sKV[0] for coalesced per-D epilogue!
                        sStage = cute.make_tensor(
                            cute.recast_ptr(storage.sKV.data_ptr(), dtype=Float32),
                            cute.make_layout((8, _HEAD_DIM), stride=(_HEAD_DIM, 1)),
                        )
                        for dm in cutlass.range_constexpr(2):
                            d0 = warp_id * Int32(32) + Int32(dm * 16) + g_id
                            d1 = d0 + Int32(8)
                            if h0_ok:
                                sStage[h0, d0] = rTotalAcc[dm * 4 + 0]
                                sStage[h0, d1] = rTotalAcc[dm * 4 + 2]
                            if h1_ok:
                                sStage[h1, d0] = rTotalAcc[dm * 4 + 1]
                                sStage[h1, d1] = rTotalAcc[dm * 4 + 3]
                        if warp_id == Int32(0) and g_id == Int32(0):
                            if h0_ok:
                                sSplitLse[h0] = rTotalMax0
                                sSplitInv[h0] = rTotalDen0
                            if h1_ok:
                                sSplitLse[h1] = rTotalMax1
                                sSplitInv[h1] = rTotalDen1
                        cute.arch.barrier()
                        for h in cutlass.range_constexpr(self.gqa):
                            self._emit_head_out(
                                tok_i64, Int64(kh * self.gqa + h), tidx,
                                sStage[h, tidx], sSplitLse[h], sSplitInv[h], mSinks, mGate, mOut, mLse,
                            )
                        cute.arch.barrier()

            if const_expr(self.pdl_signal):
                cute.arch.griddepcontrol_launch_dependents()

    # ========================================================================
    # Kernel 2: PDL-Enabled Vectorized 1-Warp/Row Ordered Merge + Epilogue
    # ========================================================================

    class Inkling2OrderedMergeSm100:
        """PDL-enabled strict ascending log2 region merge + fused ``gate_sink`` epilogue.

        Uses 1 warp (32 threads) per ``(tok, head)`` row: warp-cooperative 32-slot ``mL0``
        preload + ``shuffle_sync`` broadcast, coalesced 128-bit ``LDG.128`` on ``mP0``,
        packed FP32x2 ascending fold, and coalesced 64-bit ``STG.CS.64`` on ``mOut``.
        """

        def __init__(
            self,
            *,
            has_gate: bool = True,
            store_lse: bool = False,
            use_pdl: bool = True,
        ) -> None:
            self.has_gate = bool(has_gate)
            self.store_lse = bool(store_lse)
            self.use_pdl = bool(use_pdl)

        @cute.jit
        def __call__(
            self,
            mP0: cute.Tensor,     # [total_q, HQ, max_slots, 128] fp32
            mL0: cute.Tensor,     # [total_q, HQ, max_slots] fp32
            mSinks: cute.Tensor,  # [total_q, HQ] bf16
            mGate: cute.Tensor,   # [total_q, HQ, 128] bf16
            mOut: cute.Tensor,    # [total_q, HQ, 128] bf16
            mLse: cute.Tensor,    # [total_q, HQ] fp32
            total_q: Int32,
            HQ: Int32,
            max_slots: Int32,
            stream: cuda.CUstream,
        ):
            self.kernel(
                mP0, mL0, mSinks, mGate, mOut, mLse, HQ, max_slots
            ).launch(
                grid=(total_q * HQ, 1, 1),
                block=(32, 1, 1),
                stream=stream,
                use_pdl=self.use_pdl,
            )

        @cute.kernel
        def kernel(
            self,
            mP0: cute.Tensor,
            mL0: cute.Tensor,
            mSinks: cute.Tensor,
            mGate: cute.Tensor,
            mOut: cute.Tensor,
            mLse: cute.Tensor,
            HQ: Int32,
            max_slots: Int32,
        ):
            if const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()
            row = Int64(cute.arch.block_idx()[0])
            lane = cute.arch.thread_idx()[0]
            hq_i64 = Int64(HQ)
            tok_i64 = row // hq_i64
            head_i64 = row - tok_i64 * hq_i64

            p0_row_base = (
                mP0.iterator.toint()
                + tok_i64 * Int64(mP0.stride[0]) * Int64(4)
                + head_i64 * Int64(mP0.stride[1]) * Int64(4)
                + Int64(lane * Int32(16))
            )
            p0_slot_stride_b = Int64(mP0.stride[2]) * Int64(4)

            o0, o1, o2, o3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
            m_tot = Float32(-float("inf"))
            l_tot = Float32(0.0)
            neg_inf = Float32(-float("inf"))

            for s_base in cutlass.range(0, max_slots, 32, unroll=1):
                s_idx = s_base + lane
                lse_lane = mL0[tok_i64, head_i64, Int64(s_idx)] if s_idx < max_slots else neg_inf
                n_rem = max_slots - s_base
                n_chunk = Int32(32) if n_rem > Int32(32) else n_rem
                for k4 in cutlass.range(0, n_chunk, 4, unroll=1):
                    l0 = cute.arch.shuffle_sync(lse_lane, k4)
                    l1 = cute.arch.shuffle_sync(lse_lane, k4 + Int32(1)) if (k4 + Int32(1)) < n_chunk else neg_inf
                    l2 = cute.arch.shuffle_sync(lse_lane, k4 + Int32(2)) if (k4 + Int32(2)) < n_chunk else neg_inf
                    l3 = cute.arch.shuffle_sync(lse_lane, k4 + Int32(3)) if (k4 + Int32(3)) < n_chunk else neg_inf
                    # Issue up to 4 L2-cached LDG.128 concurrently before strict ascending 0->1->2->3 fold
                    a0, a1, a2, a3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                    b0, b1, b2, b3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                    c0, c1, c2, c3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                    d0, d1, d2, d3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                    if l0 != neg_inf:
                        a0, a1, a2, a3 = ld_global_v4_f32(p0_row_base + Int64(s_base + k4) * p0_slot_stride_b)
                    if l1 != neg_inf:
                        b0, b1, b2, b3 = ld_global_v4_f32(p0_row_base + Int64(s_base + k4 + Int32(1)) * p0_slot_stride_b)
                    if l2 != neg_inf:
                        c0, c1, c2, c3 = ld_global_v4_f32(p0_row_base + Int64(s_base + k4 + Int32(2)) * p0_slot_stride_b)
                    if l3 != neg_inf:
                        d0, d1, d2, d3 = ld_global_v4_f32(p0_row_base + Int64(s_base + k4 + Int32(3)) * p0_slot_stride_b)
                    for lse_r, r0, r1, r2, r3 in (
                        (l0, a0, a1, a2, a3),
                        (l1, b0, b1, b2, b3),
                        (l2, c0, c1, c2, c3),
                        (l3, d0, d1, d2, d3),
                    ):
                        if lse_r != neg_inf:
                            new_max = cute.arch.fmax(m_tot, lse_r)
                            old_s = Float32(1.0) if m_tot == new_max else _ex2_noftz(_sub_rn(m_tot, new_max))
                            new_s = Float32(1.0) if lse_r == new_max else _ex2_noftz(_sub_rn(lse_r, new_max))
                            ns2 = (new_s, new_s)
                            os2 = (old_s, old_s)
                            p01 = cute.arch.mul_packed_f32x2((r0, r1), ns2)
                            p23 = cute.arch.mul_packed_f32x2((r2, r3), ns2)
                            o0, o1 = cute.arch.fma_packed_f32x2((o0, o1), os2, p01)
                            o2, o3 = cute.arch.fma_packed_f32x2((o2, o3), os2, p23)
                            l_tot = _fma_rn(l_tot, old_s, new_s)
                            m_tot = new_max

            empty = l_tot <= Float32(0.0)
            inv_l = Float32(0.0) if empty else _rcp_rn(l_tot)
            lse_log2 = neg_inf if empty else _add_rn(m_tot, _lg2_ftz(l_tot))
            lse_nat = neg_inf if empty else _mul_rn(lse_log2, Float32(LN2))
            sink_f = mSinks[tok_i64, head_i64].to(Float32)
            sink_sig = Float32(0.0) if empty else _inkling2_sigmoid_exact(_sub_rn(lse_nat, sink_f))
            inv_l2 = (inv_l, inv_l)
            ss2 = (sink_sig, sink_sig)
            v0, v1 = cute.arch.mul_packed_f32x2((o0, o1), inv_l2)
            v2, v3 = cute.arch.mul_packed_f32x2((o2, o3), inv_l2)
            d0_i64 = Int64(lane * Int32(4))

            if const_expr(self.has_gate):
                g_row = (
                    mGate.iterator.toint()
                    + tok_i64 * Int64(mGate.stride[0]) * Int64(2)
                    + head_i64 * Int64(mGate.stride[1]) * Int64(2)
                )
                g0, g1, g2, g3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                if (g_row & Int64(7)) == Int64(0):
                    ga = Uint32(ld_global_u32(g_row + Int64(lane * Int32(8))))
                    gb = Uint32(ld_global_u32(g_row + Int64(lane * Int32(8) + Int32(4))))
                    g0, g1 = _unpack_bf16x2(ga)
                    g2, g3 = _unpack_bf16x2(gb)
                else:
                    g0 = mGate[tok_i64, head_i64, d0_i64 + Int64(0)].to(Float32)
                    g1 = mGate[tok_i64, head_i64, d0_i64 + Int64(1)].to(Float32)
                    g2 = mGate[tok_i64, head_i64, d0_i64 + Int64(2)].to(Float32)
                    g3 = mGate[tok_i64, head_i64, d0_i64 + Int64(3)].to(Float32)
                v0, v1 = cute.arch.mul_packed_f32x2(
                    (v0, v1), (_inkling2_sigmoid_exact(g0), _inkling2_sigmoid_exact(g1))
                )
                v2, v3 = cute.arch.mul_packed_f32x2(
                    (v2, v3), (_inkling2_sigmoid_exact(g2), _inkling2_sigmoid_exact(g3))
                )

            v0, v1 = cute.arch.mul_packed_f32x2((v0, v1), ss2)
            v2, v3 = cute.arch.mul_packed_f32x2((v2, v3), ss2)

            o_row = (
                mOut.iterator.toint()
                + tok_i64 * Int64(mOut.stride[0]) * Int64(2)
                + head_i64 * Int64(mOut.stride[1]) * Int64(2)
            )
            if (o_row & Int64(7)) == Int64(0):
                st_global_cs_v2_u32(
                    o_row + Int64(lane * Int32(8)),
                    _pack_bf16x2(v0, v1),
                    _pack_bf16x2(v2, v3),
                )
            else:
                mOut[tok_i64, head_i64, d0_i64 + Int64(0)] = _cvt_bf16_rn(v0)
                mOut[tok_i64, head_i64, d0_i64 + Int64(1)] = _cvt_bf16_rn(v1)
                mOut[tok_i64, head_i64, d0_i64 + Int64(2)] = _cvt_bf16_rn(v2)
                mOut[tok_i64, head_i64, d0_i64 + Int64(3)] = _cvt_bf16_rn(v3)
            if const_expr(self.store_lse):
                if lane == Int32(0):
                    mLse[tok_i64, head_i64] = lse_nat

    # ========================================================================
    # Kernel 3: SM100 CuTe 3-WG BN=128 S0/S1 Ping-Pong tcgen05 Prefill (TMEM G)
    # ========================================================================

    class Inkling2PrefillSm100:
        """SM100 3-WG (384T) ``BN=128`` ``S0/S1`` ping-pong ``tcgen05`` Prefill/Training Forward.

        Processes ``BM=128`` Q-rows per CTA against ``BN=128`` paired KV tiles (``2 x KV_TILE=64``
        loaded via 64-row TMA into swizzled ``sK_128``) with 2-stage TMEM ``S0/S1`` ping-pong,
        decoupled ``rS``/``rP`` buffers (overlapping ``F2FP``
        and ``FADD2`` inside ``MUFU.EX2`` shadows), paired ``(136, 8)`` 2D TMA ``mRel`` loads,
        ``split_P_arrive`` (``P_a/P_b``), and register-free TMEM ``O -> G`` ascending region fold.

        TMEM map (512 cols allocated, 512 cols used):
          * Cols ``0..127``:   ``S0`` (128x128 FP32) overlaid with ``P0_a`` (``0..31``) + ``P0_b`` (``32..63``)
          * Cols ``128..255``: ``S1`` (128x128 FP32) overlaid with ``P1_a`` (``128..159``) + ``P1_b`` (``160..191``)
          * Cols ``256..383``: ``O``  (128x128 FP32 active region accumulator)
          * Cols ``384..511``: ``G``  (128x128 FP32 ascending fold accumulator — 0 HBM/L2 scratch!)

        SMEM map (``221.8 KiB <= 227 KiB``):
          * ``sQ`` (32 KiB) + ``sK_128`` (2x32=64 KiB) + ``sV_64`` (3x16=48 KiB) + ``sRel`` (2x36.1=72.25 KiB)
          * 2 paired ``128-KV`` (4 64-KV tiles!) async TMA ``mRel`` stages + 2 ``sK_128`` + 3 ``sV``.

        Warpgroups (384T, ``232 + 168 + 104 = 504 <= 512`` regs/WG -> guaranteed 0 spills):
          * WG0 (Warps 0..3, 232 regs):  Softmax + ``Ld32x32bOp`` + paired TMA ``sRel`` (``S0/S1`` ping-pong).
          * WG1 (Warps 4..7, 168 regs):  Event-driven 16-col rescale + TMEM ``O->G`` fold + coalesced epilogue.
          * WG2 (Warps 8..11, 104 regs): W8 ``QK_128(p)->PV_a(p-1)->PV_b(p-1)``, W9 TMA Q+K, W10 TMA V, W11 TMA Rel.
        """

        def __init__(
            self,
            *,
            gqa: int = _DEFAULT_GQA,
            region_size: int = R_GLOBAL,
            is_local: bool = False,
            is_paged: bool = False,
            page_size: int = 1,
            has_gate: bool = True,
            store_lse: bool = False,
            store_osink: bool = False,
            use_otf_rel: bool = False,
            k_stages: int = 2,
            v_stages: int = 3,
            rel_stages: int = 2,
            window_size: int = W_SWA,
            rel_extent: int = REL_EXTENT,
            evict_kv: bool = False,
            reg_sm: int = 232,
            reg_corr: int = 168,
            reg_other: int = 104,
        ) -> None:
            if not (1 <= gqa <= 8):
                raise ValueError(f"Inkling2PrefillSm100 requires 1 <= gqa <= 8, got {gqa}")
            if region_size <= 0 or (region_size % KV_TILE) != 0:
                raise ValueError(f"region_size must be a positive multiple of {KV_TILE}, got {region_size}")
            if is_paged and page_size not in _SUPPORTED_PAGE_SIZES:
                raise ValueError(f"Unsupported paged page_size={page_size}")
            if k_stages < 1 or v_stages < 1 or rel_stages < 1:
                raise ValueError(
                    f"Inkling2PrefillSm100 requires k_stages, v_stages, rel_stages >= 1, got ({k_stages}, {v_stages}, {rel_stages})"
                )
            self.gqa = int(gqa)
            self.region_size = int(region_size)
            self.is_local = bool(is_local)
            self.is_paged = bool(is_paged)
            self.page_size = int(page_size) if is_paged else 1
            self.n_sub = KV_TILE // self.page_size if (is_paged and self.page_size < KV_TILE) else 1
            self.tiles_per_page = self.page_size // KV_TILE if (is_paged and self.page_size > KV_TILE) else 1
            self.page_tile_shift = self.tiles_per_page.bit_length() - 1
            self.page_tile_mask = self.tiles_per_page - 1
            self.has_gate = bool(has_gate)
            self.store_lse = bool(store_lse)
            self.store_osink = bool(store_osink and has_gate)
            self.use_otf_rel = bool(use_otf_rel)
            self.k_stages = int(k_stages)
            self.v_stages = int(v_stages)
            self.rel_stages = int(rel_stages)
            self.window_size = int(window_size)
            self.rel_extent = int(rel_extent)
            self.evict_kv = bool(evict_kv)
            self.reg_sm = int(reg_sm)
            self.reg_corr = int(reg_corr)
            self.reg_other = int(reg_other)
            self.ss: Any = None

        @cute.jit
        def __call__(
            self,
            mQ_raw: cute.Tensor,      # [total_q, HQ, 128] bf16
            mK_raw: cute.Tensor,      # [total_k, HKV, 128] or [num_blocks, page_size, HKV, 128]
            mV_raw: cute.Tensor,      # [total_k, HKV, 128] or [num_blocks, page_size, HKV, 128]
            mRel: cute.Tensor,        # [total_q, HQ, 1024] or [total_q, HQ, 16] bf16
            mRelProjT: cute.Tensor,   # [1024, 16] bf16
            mSinks: cute.Tensor,      # [total_q, HQ] bf16
            mGate: cute.Tensor,       # [total_q, HQ, 128] bf16
            mOut: cute.Tensor,        # [total_q, HQ, 128] bf16
            mLse: cute.Tensor,        # [total_q, HQ] fp32
            mOSink: cute.Tensor,      # [total_q, HQ, 128] bf16
            mCuQ: cute.Tensor,        # [B + 1] int32
            mCuK: cute.Tensor,        # [B + 1] int32 (varlen) or seqused_k [B] int32 (paged)
            mTable: cute.Tensor,      # [B, max_pages] int32 (paged) or dummy
            inv_scale: Float32,
            scale_log2: Float32,
            B: Int32,
            HQ: Int32,
            num_m_blocks: Int32,
            stream: cuda.CUstream,
        ):
            mma_qk = bh.make_trivial_tiled_mma(
                BFloat16,
                BFloat16,
                cute.nvgpu.OperandMajorMode.K,
                cute.nvgpu.OperandMajorMode.K,
                Float32,
                tcgen05.CtaGroup.ONE,
                (_PREFILL_BM, 128),
            )
            mma_qk64 = bh.make_trivial_tiled_mma(
                BFloat16,
                BFloat16,
                cute.nvgpu.OperandMajorMode.K,
                cute.nvgpu.OperandMajorMode.K,
                Float32,
                tcgen05.CtaGroup.ONE,
                (_PREFILL_BM, KV_TILE),
            )
            mma_pv = bh.make_trivial_tiled_mma(
                BFloat16,
                BFloat16,
                cute.nvgpu.OperandMajorMode.K,
                cute.nvgpu.OperandMajorMode.MN,
                Float32,
                tcgen05.CtaGroup.ONE,
                (_PREFILL_BM, _HEAD_DIM),
                tcgen05.OperandSource.TMEM,
            )
            tiler_qk = (_PREFILL_BM, 128, _HEAD_DIM)
            tiler_pv = (_PREFILL_BM, _HEAD_DIM, KV_TILE)
            tiler_rel = (_PREFILL_BM, 128, D_REL)

            sQ_layout = bh.make_smem_layout_a(mma_qk, tiler_qk, BFloat16, 1)
            sK_layout = bh.make_smem_layout_b(mma_qk, tiler_qk, BFloat16, self.k_stages)
            sV_layout = bh.make_smem_layout_b(mma_pv, tiler_pv, BFloat16, self.v_stages)
            tP_layout = bh.make_smem_layout_a(mma_pv, tiler_pv, BFloat16, 1)
            sR_layout = bh.make_smem_layout_a(mma_qk, tiler_rel, BFloat16, 1)
            sRP_layout = bh.make_smem_layout_b(mma_qk, tiler_rel, BFloat16, 2)

            tma_op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
            mQ = cute.make_tensor(
                mQ_raw.iterator,
                cute.make_layout(
                    (mQ_raw.shape[0], _HEAD_DIM, HQ),
                    stride=(mQ_raw.stride[0], 1, mQ_raw.stride[1]),
                ),
            )
            tma_Q, mQ_tma = cute.nvgpu.make_tiled_tma_atom_A(
                tma_op, mQ, cute.select(sQ_layout, mode=[0, 1, 2]), tiler_qk, mma_qk, (1, 1, 1, 1)
            )

            if const_expr(not self.is_paged):
                mK_3d = cute.make_tensor(
                    mK_raw.iterator,
                    cute.make_layout(
                        (mK_raw.shape[0], 64, 2, mK_raw.shape[1]),
                        stride=(mK_raw.stride[0], 1, 64, mK_raw.stride[1]),
                    ),
                )
                sK_half_l = cute.make_composed_layout(
                    sK_layout.inner, 0, cute.make_layout((64, 64, 2), stride=(64, 1, 8192))
                )
                tma_K, mK_tma = cpasync.make_tiled_tma_atom(tma_op, mK_3d, sK_half_l, (64, 64, 2))
                mV = cute.make_tensor(
                    mV_raw.iterator,
                    cute.make_layout(
                        (_HEAD_DIM, mV_raw.shape[0], mV_raw.shape[1]),
                        stride=(1, mV_raw.stride[0], mV_raw.stride[1]),
                    ),
                )
                tma_V, mV_tma = cute.nvgpu.make_tiled_tma_atom_B(
                    tma_op, mV, cute.select(sV_layout, mode=[0, 1, 2]), tiler_pv, mma_pv, (1, 1, 1, 1)
                )
            else:
                num_blocks = mK_raw.shape[0]
                hkv = mK_raw.shape[2]
                sk_blk, sk_tok, sk_h = mK_raw.stride[0], mK_raw.stride[1], mK_raw.stride[2]
                sv_blk, sv_tok, sv_h = mV_raw.stride[0], mV_raw.stride[1], mV_raw.stride[2]
                if const_expr(self.page_size >= KV_TILE):
                    mK_5d = cute.make_tensor(
                        mK_raw.iterator,
                        cute.make_layout(
                            (self.page_size, 64, 2, hkv, num_blocks),
                            stride=(sk_tok, 1, 64, sk_h, sk_blk),
                        ),
                    )
                    sK_half_l = cute.make_composed_layout(
                        sK_layout.inner, 0, cute.make_layout((64, 64, 2), stride=(64, 1, 8192))
                    )
                    tma_K, mK_tma = cpasync.make_tiled_tma_atom(tma_op, mK_5d, sK_half_l, (64, 64, 2))
                    if const_expr(self.page_size == 64):
                        mV = cute.make_tensor(
                            mV_raw.iterator,
                            cute.make_layout((_HEAD_DIM, 64, hkv, num_blocks), stride=(1, sv_tok, sv_h, sv_blk)),
                        )
                    else:
                        mV = cute.make_tensor(
                            mV_raw.iterator,
                            cute.make_layout(
                                (_HEAD_DIM, 64, self.tiles_per_page, hkv, num_blocks),
                                stride=(1, sv_tok, sv_tok * 64, sv_h, sv_blk),
                            ),
                        )
                    tma_V, mV_tma = cute.nvgpu.make_tiled_tma_atom_B(
                        tma_op, mV, cute.select(sV_layout, mode=[0, 1, 2]), tiler_pv, mma_pv, (1, 1, 1, 1)
                    )
                else:
                    mK_3d = cute.make_tensor(
                        mK_raw.iterator,
                        cute.make_layout(
                            (self.page_size, 64, 2, hkv, num_blocks),
                            stride=(sk_tok, 1, 64, sk_h, sk_blk),
                        ),
                    )
                    mV_3d = cute.make_tensor(
                        mV_raw.iterator,
                        cute.make_layout(
                            (64, self.page_size, 2, hkv, num_blocks),
                            stride=(1, sv_tok, 64, sv_h, sv_blk),
                        ),
                    )
                    sK_page_l = cute.make_composed_layout(
                        sK_layout.inner, 0, cute.make_layout((self.page_size, 64, 2), stride=(64, 1, 8192))
                    )
                    sV_page_l = cute.make_composed_layout(
                        sV_layout.inner, 0, cute.make_layout((64, self.page_size, 2), stride=(1, 64, 4096))
                    )
                    tma_K, mK_tma = cpasync.make_tiled_tma_atom(
                        tma_op, mK_3d, sK_page_l, (self.page_size, 64, 2)
                    )
                    tma_V, mV_tma = cpasync.make_tiled_tma_atom(
                        tma_op, mV_3d, sV_page_l, (64, self.page_size, 2)
                    )

            if const_expr(not self.use_otf_rel):
                mRel_3d = cute.make_tensor(
                    mRel.iterator,
                    cute.make_layout(
                        (self.rel_extent, mRel.shape[0], HQ),
                        stride=(1, mRel.stride[0], mRel.stride[1]),
                    ),
                )
                sRel_box_l = cute.make_layout(
                    (_PREFILL_REL_BOX_D, _PREFILL_REL_BOX_M),
                    stride=(1, _PREFILL_REL_BOX_D),
                )
                tma_rel, mRel_tma = cpasync.make_tiled_tma_atom(
                    tma_op, mRel_3d, sRel_box_l, (_PREFILL_REL_BOX_D, _PREFILL_REL_BOX_M)
                )
                tma_RP = tma_Q
                mRP_tma = mRelProjT
            else:
                mR_3d = cute.make_tensor(
                    mRel.iterator,
                    cute.make_layout(
                        (mRel.shape[0], D_REL, HQ),
                        stride=(mRel.stride[0], 1, mRel.stride[1]),
                    ),
                )
                tma_rel, mRel_tma = cute.nvgpu.make_tiled_tma_atom_A(
                    tma_op, mR_3d, cute.select(sR_layout, mode=[0, 1, 2]), tiler_rel, mma_qk, (1, 1, 1, 1)
                )
                tma_RP, mRP_tma = cute.nvgpu.make_tiled_tma_atom_B(
                    tma_op, mRelProjT, cute.select(sRP_layout, mode=[0, 1, 2]), tiler_rel, mma_qk, (1, 1, 1, 1)
                )

            tx_q = _PREFILL_BM * _HEAD_DIM * 2
            tx_k_pair = 2 * KV_TILE * _HEAD_DIM * 2
            tx_v = KV_TILE * _HEAD_DIM * 2
            tx_r = _PREFILL_BM * D_REL * 2
            tx_rp = 128 * D_REL * 2
            rel_smem_elems = (
                (3 * _PREFILL_BM * 128)
                if self.use_otf_rel
                else (self.rel_stages * _PREFILL_REL_STAGE_ELEMS)
            )
            r_smem_elems = cute.cosize(sR_layout) if self.use_otf_rel else 1
            rp_smem_elems = cute.cosize(sRP_layout) if self.use_otf_rel else 1

            @cute.struct
            class SS:
                sQ: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(sQ_layout)], 1024]
                sK: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(sK_layout)], 1024]
                sV: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(sV_layout)], 1024]
                sRelProj: cute.struct.Align[cute.struct.MemRange[BFloat16, rel_smem_elems], 1024]
                sR: cute.struct.Align[cute.struct.MemRange[BFloat16, r_smem_elems], 1024]
                sRP: cute.struct.Align[cute.struct.MemRange[BFloat16, rp_smem_elems], 1024]
                sAlpha: cute.struct.Align[cute.struct.MemRange[Float32, 2 * 2 * _PREFILL_BM], 16]
                sStats: cute.struct.Align[cute.struct.MemRange[Float32, 3 * 2 * _PREFILL_BM], 16]
                sNeedRes: cute.struct.Align[cute.struct.MemRange[Int32, 2 * 2 * 4], 16]
                sCmd: cute.struct.Align[cute.struct.MemRange[Int32, 2], 16]
                sCmdArg: cute.struct.Align[cute.struct.MemRange[Int32, 2], 16]
                mq: cute.struct.Align[cute.struct.MemRange[Int64, 2], 8]
                mk: cute.struct.Align[cute.struct.MemRange[Int64, self.k_stages * 2], 8]
                mv: cute.struct.Align[cute.struct.MemRange[Int64, self.v_stages * 2], 8]
                mrel: cute.struct.Align[cute.struct.MemRange[Int64, self.rel_stages * 2], 8]
                mr: cute.struct.Align[cute.struct.MemRange[Int64, 2], 8]
                mrp: cute.struct.Align[cute.struct.MemRange[Int64, 4], 8]
                mrel_free: cute.struct.Align[cute.struct.MemRange[Int64, 2], 8]
                mrel_ready: cute.struct.Align[cute.struct.MemRange[Int64, 2], 8]
                ms: cute.struct.Align[cute.struct.MemRange[Int64, 4], 8]
                mpa: cute.struct.Align[cute.struct.MemRange[Int64, 4], 8]
                mpb: cute.struct.Align[cute.struct.MemRange[Int64, 4], 8]
                mcmd: cute.struct.Align[cute.struct.MemRange[Int64, 4], 8]
                ta: cute.struct.Align[cute.struct.MemRange[Int32, 1], 16]

            self.ss = SS
            hkv_grid = HQ // Int32(self.gqa)
            self.kernel(
                mQ_tma,
                mK_tma,
                mV_tma,
                mRel_tma,
                mRP_tma,
                mSinks,
                mGate,
                mOut,
                mLse,
                mOSink,
                mCuQ,
                mCuK,
                mTable,
                tma_Q,
                tma_K,
                tma_V,
                tma_rel,
                tma_RP,
                mma_qk,
                mma_qk64,
                mma_pv,
                sQ_layout,
                sK_layout,
                sV_layout,
                tP_layout,
                sR_layout,
                sRP_layout,
                tx_q,
                tx_k_pair,
                tx_v,
                tx_r,
                tx_rp,
                inv_scale,
                scale_log2,
                num_m_blocks,
            ).launch(
                grid=(B * num_m_blocks * Int32(self.gqa), hkv_grid, 1),
                block=(_PREFILL_THREADS, 1, 1),
                smem=SS.size_in_bytes(),
                stream=stream,
                min_blocks_per_mp=1,
            )

        @cute.jit
        def _compute_cta_meta(self, mCuQ, mCuK, num_m_blocks: Int32):
            # LPT descending m_block outermost, GQA heads consecutive innermost for 6x KV L2 reuse!
            bx_all, kv_h, _ = cute.arch.block_idx()
            mg = num_m_blocks * Int32(self.gqa)
            b = bx_all // mg
            bx = bx_all - b * mg
            m_rev = bx // Int32(self.gqa)
            g_off = bx - m_rev * Int32(self.gqa)
            m_block = num_m_blocks - Int32(1) - m_rev
            head_q = kv_h * Int32(self.gqa) + g_off

            q_start = mCuQ[b]
            q_len = mCuQ[b + Int32(1)] - q_start
            if const_expr(self.is_paged):
                kv_start = Int32(0)
                seqlen_k = mCuK[b]
            else:
                kv_start = mCuK[b]
                seqlen_k = mCuK[b + Int32(1)] - kv_start
            past = seqlen_k - q_len
            region_sz = Int32(self.region_size)

            q_local_0 = m_block * Int32(_PREFILL_BM)
            has_q = q_local_0 < q_len
            min_pos_q = past + q_local_0
            q_last = q_local_0 + Int32(_PREFILL_BM)
            q_last = q_last if q_last < q_len else q_len
            max_pos_q = past + q_last - Int32(1)
            has_keys = has_q and (seqlen_k > Int32(0)) and (max_pos_q >= Int32(0))
            r_start = Int32(0)
            if const_expr(self.is_local):
                lo_w = min_pos_q - Int32(self.window_size - 1)
                r_start = (lo_w if lo_w > Int32(0) else Int32(0)) // region_sz
            r_end = (max_pos_q if max_pos_q < seqlen_k - Int32(1) else seqlen_k - Int32(1)) // region_sz
            num_active = (
                (r_end - r_start + Int32(1))
                if (has_keys and r_end >= r_start)
                else Int32(0)
            )
            return (
                b, kv_h, m_block, head_q,
                q_start, q_len, kv_start, seqlen_k, past, region_sz,
                q_local_0, has_q, min_pos_q, max_pos_q, r_start, num_active,
            )

        @cute.jit
        def _w8_wait_v_and_zero_oob(self, tile: Int32, seqlen_k: Int32, lane: Int32, pv, svc, sV_flat):
            pv.consumer_wait(svc)
            v_slot = svc.index
            kv_base = tile * Int32(64)
            if kv_base + Int32(64) > seqlen_k:
                valid_rows = seqlen_k - kv_base
                if valid_rows < Int32(0):
                    valid_rows = Int32(0)
                for k_off in cutlass.range(valid_rows, 64, unroll=1):
                    for d_i in cutlass.range_constexpr(4):
                        d = lane + d_i * Int32(32)
                        sV_flat[d & Int32(63), k_off, d >> Int32(6), v_slot] = BFloat16(0.0)
                cute.arch.sync_warp()
                cute.arch.fence_proxy("async.shared", space="cta")
            return v_slot, svc

        @cute.jit
        def _w8_pv_step(
            self,
            ab_idx: cutlass.Constexpr[int],
            s_slot: Int32,
            rstart: Int32,
            rend: Int32,
            freg: Int32,
            v_slot: Int32,
            lane: Int32,
            mma_pv,
            tO,
            tOrP_0,
            tOrP_1,
            tOrV,
            sNeedRes,
            sCmd,
            sCmdArg,
            pp_ab,
            p_c,
            pcmd,
            cmd_p,
            o_busy: Int32,
            o_widx: Int32,
            o_wph: Int32,
            other_busy: Int32,
            other_widx: Int32,
            sbuf: Int32,
        ):
            pp_ab.consumer_wait(p_c)
            if o_busy != Int32(0):
                pcmd.sync_object_empty.wait(o_widx, o_wph)
                o_busy = Int32(0)
            if rstart == Int32(0):
                nr = (
                    sNeedRes[s_slot, ab_idx, 0]
                    | sNeedRes[s_slot, ab_idx, 1]
                    | sNeedRes[s_slot, ab_idx, 2]
                    | sNeedRes[s_slot, ab_idx, 3]
                )
                if nr != Int32(0):
                    pcmd.producer_acquire(cmd_p)
                    if other_busy != Int32(0) and cmd_p.index == other_widx:
                        other_busy = Int32(0)
                    if lane == Int32(0):
                        sCmd[cmd_p.index] = Int32(1)
                        sCmdArg[cmd_p.index] = (s_slot << Int32(1)) | Int32(ab_idx)
                    cute.arch.sync_warp()
                    cute.arch.fence_view_async_shared()
                    rw_idx = cmd_p.index
                    rw_ph = cmd_p.phase ^ Int32(1)
                    pcmd.producer_commit(cmd_p)
                    cmd_p.advance()
                    pcmd.sync_object_empty.wait(rw_idx, rw_ph)
                    other_busy = Int32(0)
            if s_slot == Int32(0):
                if rstart != Int32(0):
                    fbh.gemm(mma_pv, tO, tOrP_0, tOrV[None, None, None, v_slot], zero_init=True)
                else:
                    fbh.gemm(mma_pv, tO, tOrP_0, tOrV[None, None, None, v_slot], zero_init=False)
            else:
                if rstart != Int32(0):
                    fbh.gemm(mma_pv, tO, tOrP_1, tOrV[None, None, None, v_slot], zero_init=True)
                else:
                    fbh.gemm(mma_pv, tO, tOrP_1, tOrV[None, None, None, v_slot], zero_init=False)
            pp_ab.consumer_release(p_c)
            p_c.advance()
            if rend != Int32(0):
                pcmd.producer_acquire(cmd_p)
                if other_busy != Int32(0) and cmd_p.index == other_widx:
                    other_busy = Int32(0)
                if lane == Int32(0):
                    sCmd[cmd_p.index] = Int32(2)
                    sCmdArg[cmd_p.index] = (freg << Int32(2)) | sbuf
                cute.arch.sync_warp()
                cute.arch.fence_view_async_shared()
                o_widx = cmd_p.index
                o_wph = cmd_p.phase ^ Int32(1)
                o_busy = Int32(1)
                pcmd.producer_commit(cmd_p)
                cmd_p.advance()
                sbuf = Int32(0) if sbuf == Int32(2) else (sbuf + Int32(1))
            return p_c, cmd_p, o_busy, o_widx, o_wph, other_busy, sbuf

        @cute.jit
        def _w8_push_rel_cmd(
            self,
            cmd_id: Int32,
            cmd_arg: Int32,
            lane: Int32,
            sCmd,
            sCmdArg,
            pcmd,
            cmd_p,
            o_busy: Int32,
            o_widx: Int32,
        ):
            pcmd.producer_acquire(cmd_p)
            if o_busy != Int32(0) and cmd_p.index == o_widx:
                o_busy = Int32(0)
            if lane == Int32(0):
                sCmd[cmd_p.index] = cmd_id
                sCmdArg[cmd_p.index] = cmd_arg
            cute.arch.sync_warp()
            cute.arch.fence_view_async_shared()
            w_idx = cmd_p.index
            w_ph = cmd_p.phase ^ Int32(1)
            pcmd.producer_commit(cmd_p)
            cmd_p.advance()
            return cmd_p, o_busy, w_idx, w_ph

        @cute.jit
        def _w9_load_k_half(
            self,
            half: cutlass.Constexpr[int],
            tile: Int32,
            k_slot: Int32,
            b: Int32,
            kv_h: Int32,
            seqlen_k: Int32,
            cp_kv: Int64,
            bk,
            tma_K,
            tKs,
            tKg,
            mTable,
        ):
            if const_expr(not self.is_paged):
                cute.copy(tma_K, tKg[None, tile], tKs[None, half, k_slot], tma_bar_ptr=bk, cache_policy=cp_kv)
            elif const_expr(self.page_size == 64):
                p_id = mTable[b, tile]
                cute.copy(tma_K, tKg[None, (0, 0, 0, kv_h, p_id)], tKs[None, half, k_slot], tma_bar_ptr=bk, cache_policy=cp_kv)
            elif const_expr(self.page_size > KV_TILE):
                p_id = mTable[b, tile >> Int32(self.page_tile_shift)]
                t_sub = tile & Int32(self.page_tile_mask)
                cute.copy(tma_K, tKg[None, (t_sub, 0, 0, kv_h, p_id)], tKs[None, half, k_slot], tma_bar_ptr=bk, cache_policy=cp_kv)
            else:
                lp = tile * Int32(self.n_sub)
                p0 = mTable[b, lp]
                tile_k0 = tile * Int32(64)
                for pg in cutlass.range_constexpr(self.n_sub):
                    p_pg = mTable[b, lp + Int32(pg)] if (tile_k0 + Int32(pg * self.page_size) < seqlen_k) else p0
                    cute.copy(
                        tma_K,
                        tKg[None, (0, 0, 0, kv_h, p_pg)],
                        tKs[None, pg, half, k_slot],
                        tma_bar_ptr=bk,
                        cache_policy=cp_kv,
                    )

        @cute.kernel
        def kernel(
            self,
            mQ,
            mK,
            mV,
            mRel,
            mRelProjT,
            mSinks,
            mGate,
            mOut,
            mLse,
            mOSink,
            mCuQ,
            mCuK,
            mTable,
            tma_Q,
            tma_K,
            tma_V,
            tma_rel,
            tma_RP,
            mma_qk,
            mma_qk64,
            mma_pv,
            sQ_layout,
            sK_layout,
            sV_layout,
            tP_layout,
            sR_layout,
            sRP_layout,
            tx_q: cutlass.Constexpr[int],
            tx_k_pair: cutlass.Constexpr[int],
            tx_v: cutlass.Constexpr[int],
            tx_r: cutlass.Constexpr[int],
            tx_rp: cutlass.Constexpr[int],
            inv_scale: Float32,
            scale_log2: Float32,
            num_m_blocks: Int32,
        ):
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            smem = utils.SmemAllocator()
            storage = smem.allocate(self.ss)

            cv = cute.make_layout((1, 1, 1, 1))
            t1 = pipeline.CooperativeGroup(pipeline.Agent.Thread)
            tw4 = pipeline.CooperativeGroup(pipeline.Agent.Thread, 4)
            tw128 = pipeline.CooperativeGroup(pipeline.Agent.Thread, 128)
            pq = pipeline.PipelineTmaUmma.create(
                num_stages=1, producer_group=t1, consumer_group=t1, tx_count=tx_q,
                barrier_storage=storage.mq.data_ptr(), cta_layout_vmnk=cv, defer_sync=True,
            )
            pk = pipeline.PipelineTmaUmma.create(
                num_stages=self.k_stages, producer_group=t1, consumer_group=t1, tx_count=tx_k_pair,
                barrier_storage=storage.mk.data_ptr(), cta_layout_vmnk=cv, defer_sync=True,
            )
            pv = pipeline.PipelineTmaUmma.create(
                num_stages=self.v_stages, producer_group=t1, consumer_group=t1, tx_count=tx_v,
                barrier_storage=storage.mv.data_ptr(), cta_layout_vmnk=cv, defer_sync=True,
            )
            prel = pipeline.PipelineTmaAsync.create(
                num_stages=self.rel_stages, producer_group=t1, consumer_group=tw4, tx_count=_PREFILL_REL_STAGE_BYTES,
                barrier_storage=storage.mrel.data_ptr(), cta_layout_vmnk=cv, defer_sync=True,
            )
            pr = pipeline.PipelineTmaUmma.create(
                num_stages=1, producer_group=t1, consumer_group=t1, tx_count=tx_r,
                barrier_storage=storage.mr.data_ptr(), cta_layout_vmnk=cv, defer_sync=True,
            )
            prp = pipeline.PipelineTmaUmma.create(
                num_stages=2, producer_group=t1, consumer_group=t1, tx_count=tx_rp,
                barrier_storage=storage.mrp.data_ptr(), cta_layout_vmnk=cv, defer_sync=True,
            )
            ps = pipeline.PipelineUmmaAsync.create(
                num_stages=2, producer_group=t1, consumer_group=tw128,
                barrier_storage=storage.ms.data_ptr(), cta_layout_vmnk=cv, defer_sync=True,
            )
            ppa = pipeline.PipelineAsyncUmma.create(
                num_stages=2, producer_group=tw128, consumer_group=t1,
                barrier_storage=storage.mpa.data_ptr(), cta_layout_vmnk=cv, defer_sync=True,
            )
            ppb = pipeline.PipelineAsyncUmma.create(
                num_stages=2, producer_group=tw128, consumer_group=t1,
                barrier_storage=storage.mpb.data_ptr(), cta_layout_vmnk=cv, defer_sync=True,
            )
            pcmd = pipeline.PipelineUmmaAsync.create(
                num_stages=2, producer_group=t1, consumer_group=tw128,
                barrier_storage=storage.mcmd.data_ptr(), cta_layout_vmnk=cv, defer_sync=True,
            )
            if const_expr(self.use_otf_rel):
                if cute.arch.thread_idx()[0] == Int32(0):
                    cute.arch.mbarrier_init(storage.mrel_free.data_ptr(), 128)
                    cute.arch.mbarrier_init(storage.mrel_free.data_ptr() + Int32(1), 128)
                    cute.arch.mbarrier_init(storage.mrel_ready.data_ptr(), 128)
                    cute.arch.mbarrier_init(storage.mrel_ready.data_ptr() + Int32(1), 128)
            cute.arch.mbarrier_init_fence()
            cute.arch.barrier()

            tmem_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=288)
            tmem_free_bar = pipeline.NamedBarrier(barrier_id=2, num_threads=288)
            tm = utils.TmemAllocator(
                storage.ta.data_ptr(),
                barrier_for_retrieve=tmem_bar,
                allocator_warp_id=8,
            )

            # ----------------------------------------------------------------
            # WG0 (Warps 0..3): Softmax + LdRed32x32bOp + Paired (136,8) sRel
            # ----------------------------------------------------------------
            if warp_idx < Int32(4):
                if const_expr(self.reg_sm > _PREFILL_LAUNCH_REGS):
                    cute.arch.setmaxregister_increase(self.reg_sm)
                elif const_expr(self.reg_sm > 0 and self.reg_sm < _PREFILL_LAUNCH_REGS):
                    cute.arch.setmaxregister_decrease(self.reg_sm)

                tm.wait_for_alloc()
                tmem_ptr = tm.retrieve_ptr(Float32)
                local_c = cute.arch.thread_idx()[0]
                (
                    b, kv_h, m_block, head_q,
                    q_start, q_len, kv_start, seqlen_k, past, region_sz,
                    q_local_0, has_q, min_pos_q, max_pos_q, r_start, num_active,
                ) = self._compute_cta_meta(mCuQ, mCuK, num_m_blocks)

                if num_active > Int32(0):
                    q_local = q_local_0 + local_c
                    q_valid = q_local < q_len
                    tok_i64 = Int64(q_start + q_local) if q_valid else Int64(0)
                    hq_i64 = Int64(head_q)
                    pos_q = past + q_local
                    warp_in_wg = local_c >> Int32(5)
                    lane_sm = local_c & Int32(31)

                    sAlpha = storage.sAlpha.get_tensor(
                        cute.make_layout((2, 2, _PREFILL_BM), stride=(2 * _PREFILL_BM, _PREFILL_BM, 1))
                    )
                    sStats = storage.sStats.get_tensor(
                        cute.make_layout((3, 2, _PREFILL_BM), stride=(2 * _PREFILL_BM, _PREFILL_BM, 1))
                    )
                    sNeedRes = storage.sNeedRes.get_tensor(cute.make_layout((2, 2, 4), stride=(8, 4, 1)))
                    sRel_base_u32 = Uint32(storage.sRelProj.data_ptr().toint())

                    thr_qk64 = mma_qk64.get_slice(0)
                    tS64_l = thr_qk64.make_fragment_C(thr_qk64.partition_shape_C((_PREFILL_BM, KV_TILE))).layout
                    tS_probe = cute.make_tensor(tmem_ptr, tS64_l)[(None, None), 0, 0]
                    ld_atom_s = cute.make_copy_atom(
                        tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(64)), Float32
                    )
                    thr_ld_s = tcgen05.make_tmem_copy(ld_atom_s, tS_probe).get_slice(local_c)
                    tScS64 = thr_qk64.partition_C(cute.make_identity_tensor((_PREFILL_BM, KV_TILE)))[(None, None), 0, 0]
                    s64_shape = thr_ld_s.partition_D(tScS64).shape

                    tP32_l = cute.composition(tS_probe.layout, cute.make_layout((_PREFILL_BM, 32)))
                    tP_probe = cute.make_tensor(tmem_ptr, tP32_l)
                    st_atom_p = cute.make_copy_atom(
                        tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(32)), Float32
                    )
                    thr_st_p = tcgen05.make_tmem_copy(st_atom_p, tP_probe).get_slice(local_c)
                    p32_shape = thr_st_p.partition_S(cute.make_identity_tensor((_PREFILL_BM, 32))).shape

                    rS = cute.make_rmem_tensor(s64_shape, Float32)
                    # Decoupled rP buffer eliminates WAR register hazards so F2FP/FADD2 overlap MUFU.EX2!
                    rP_f32 = cute.make_rmem_tensor(p32_shape, Float32)
                    rP_u32 = cute.make_tensor(cute.recast_ptr(rP_f32.iterator, dtype=Uint32), (32,))

                    s_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 2)
                    pa_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 2)
                    pb_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 2)
                    rel_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.rel_stages)

                    inv_s2 = (inv_scale, inv_scale)
                    sl2_2 = (scale_log2, scale_log2)
                    r_shift = (min_pos_q - Int32(127)) & Int32(7)
                    row_srel = local_c + r_shift
                    u_box = (local_c & Int32(7)) if const_expr(self.use_otf_rel) else (row_srel & Int32(7))
                    s2_b = (u_box & Int32(4)) != Int32(0)
                    s1_b = (u_box & Int32(2)) != Int32(0)
                    odd_b = (u_box & Int32(1)) != Int32(0)
                    rel_row_off_u32 = Uint32(row_srel * Int32(_PREFILL_REL_ROW_BYTES))
                    row_slot_off_u32 = Uint32(local_c * Int32(256))
                    swz_ring_r = local_c & Int32(7)
                    slot0_d_sm = Int32(-999999)
                    slot1_d_sm = Int32(-999999)
                    slot2_d_sm = Int32(-999999)
                    prev_hi_sm = Int32(0)
                    rel_k_sm = Int32(0)
                    sbuf = Int32(0)

                    for slot in cutlass.range(0, num_active, unroll=1):
                        r_idx = r_start + slot
                        begin = r_idx * region_sz
                        end_r = begin + region_sz
                        end = seqlen_k if seqlen_k < (max_pos_q + Int32(1)) else (max_pos_q + Int32(1))
                        end = end if end < end_r else end_r
                        low_k = begin
                        if const_expr(self.is_local):
                            lo_w2 = min_pos_q - Int32(self.window_size - 1)
                            if lo_w2 > low_k:
                                low_k = lo_w2
                        first_tile = low_k >> Int32(6)
                        last_tile = (end - Int32(1)) >> Int32(6)
                        n_tiles = last_tile - first_tile + Int32(1)

                        m_r = Float32(-float("inf"))
                        l_r = Float32(0.0)

                        for t_p in cutlass.range(0, n_tiles, 2, unroll=1):
                            tile_a = first_tile + t_p
                            has_b = (t_p + Int32(1)) < n_tiles
                            kv_base_a = tile_a * Int32(64)
                            kv_max_pair = (kv_base_a + Int32(127)) if has_b else (kv_base_a + Int32(63))
                            has_rel_pair = kv_max_pair >= (min_pos_q - Int32(self.rel_extent - 1))

                            ps.consumer_wait(s_cons)
                            s_slot = s_cons.index
                            s_base = tmem_ptr + s_slot * Int32(128)
                            n_ab = Int32(2) if has_b else Int32(1)
                            pair_rel_base = Uint32(0)
                            lo_row_u32 = Uint32(0)
                            hi_row_u32 = Uint32(0)
                            if const_expr(not self.use_otf_rel):
                                if has_rel_pair:
                                    prel.consumer_wait(rel_cons)
                                    pair_rel_base = (
                                        sRel_base_u32
                                        + Uint32(rel_cons.index * Int32(_PREFILL_REL_STAGE_BYTES))
                                        + rel_row_off_u32
                                    )
                            else:
                                if has_rel_pair:
                                    d_hi_sm = min_pos_q - kv_base_a + Int32(1)
                                    d_lo_sm = d_hi_sm - Int32(128)
                                    hi_s = Int32(0)
                                    lo_s = Int32(1)
                                    if slot0_d_sm == d_hi_sm:
                                        hi_s = Int32(0)
                                        lo_s = Int32(3) - prev_hi_sm - hi_s
                                    elif slot1_d_sm == d_hi_sm:
                                        hi_s = Int32(1)
                                        lo_s = Int32(3) - prev_hi_sm - hi_s
                                    elif slot2_d_sm == d_hi_sm:
                                        hi_s = Int32(2)
                                        lo_s = Int32(3) - prev_hi_sm - hi_s
                                    else:
                                        hi_s = Int32(0)
                                        lo_s = Int32(1)
                                        slot2_d_sm = Int32(-999999)
                                    prev_hi_sm = hi_s
                                    if hi_s == Int32(0):
                                        slot0_d_sm = d_hi_sm
                                    elif hi_s == Int32(1):
                                        slot1_d_sm = d_hi_sm
                                    else:
                                        slot2_d_sm = d_hi_sm
                                    if lo_s == Int32(0):
                                        slot0_d_sm = d_lo_sm
                                    elif lo_s == Int32(1):
                                        slot1_d_sm = d_lo_sm
                                    else:
                                        slot2_d_sm = d_lo_sm
                                    lo_row_u32 = sRel_base_u32 + Uint32(lo_s * Int32(32768)) + row_slot_off_u32
                                    hi_row_u32 = sRel_base_u32 + Uint32(hi_s * Int32(32768)) + row_slot_off_u32
                                    cute.arch.mbarrier_wait(
                                        storage.mrel_ready.data_ptr() + (rel_k_sm & Int32(1)),
                                        (rel_k_sm >> Int32(1)) & Int32(1),
                                    )

                            for ab_i in cutlass.range(0, n_ab, unroll=1):
                                tile = tile_a + ab_i
                                kv_base = tile * Int32(64)
                                is_r_start = tile == first_tile
                                is_r_end = tile == last_tile
                                release_ps_now = (ab_i + Int32(1)) == n_ab
                                has_rel_tile = (kv_base + Int32(63)) >= (min_pos_q - Int32(self.rel_extent - 1))

                                tS_h = cute.make_tensor(s_base + ab_i * Int32(64), tS64_l)[(None, None), 0, 0]
                                cute.copy(thr_ld_s, thr_ld_s.partition_S(tS_h), rS)
                                cute.arch.fence_view_async_tmem_load()

                                need_mask = (
                                    (not q_valid)
                                    or (kv_base + Int32(63) > pos_q)
                                    or (kv_base + Int32(64) > seqlen_k)
                                )
                                if const_expr(self.is_local):
                                    need_mask = need_mask or (kv_base < (pos_q - Int32(self.window_size - 1)))

                                if has_rel_tile or need_mask:
                                    if has_rel_tile:
                                        if const_expr(not self.use_otf_rel):
                                            row_rel_addr = pair_rel_base + (
                                                Uint32(128) if ab_i == Int32(0) else Uint32(0)
                                            )
                                            c0, c1, c2, c3 = ld_shared_v4_u32(row_rel_addr)
                                            for blk in cutlass.range_constexpr(8):
                                                n0, n1, n2, n3 = ld_shared_v4_u32(
                                                    row_rel_addr + Uint32((blk + 1) * 16)
                                                )
                                                bt0 = c2 if s2_b else c0
                                                bt1 = c3 if s2_b else c1
                                                bt2 = n0 if s2_b else c2
                                                bt3 = n1 if s2_b else c3
                                                bt4 = n2 if s2_b else n0
                                                bt5 = n3 if s2_b else n1
                                                a0 = bt1 if s1_b else bt0
                                                a1 = bt2 if s1_b else bt1
                                                a2 = bt3 if s1_b else bt2
                                                a3 = bt4 if s1_b else bt3
                                                a4 = bt5 if s1_b else bt4
                                                w0 = ((a0 >> Uint32(16)) | (a1 << Uint32(16))) if odd_b else a0
                                                w1 = ((a1 >> Uint32(16)) | (a2 << Uint32(16))) if odd_b else a1
                                                w2 = ((a2 >> Uint32(16)) | (a3 << Uint32(16))) if odd_b else a2
                                                w3 = ((a3 >> Uint32(16)) | (a4 << Uint32(16))) if odd_b else a3
                                                base_col = 64 - (blk + 1) * 8
                                                lo0, hi0 = _unpack_bf16x2(w0)
                                                rS[base_col + 6], rS[base_col + 7] = cute.arch.fma_packed_f32x2(
                                                    (hi0, lo0), inv_s2, (rS[base_col + 6], rS[base_col + 7])
                                                )
                                                lo1, hi1 = _unpack_bf16x2(w1)
                                                rS[base_col + 4], rS[base_col + 5] = cute.arch.fma_packed_f32x2(
                                                    (hi1, lo1), inv_s2, (rS[base_col + 4], rS[base_col + 5])
                                                )
                                                lo2, hi2 = _unpack_bf16x2(w2)
                                                rS[base_col + 2], rS[base_col + 3] = cute.arch.fma_packed_f32x2(
                                                    (hi2, lo2), inv_s2, (rS[base_col + 2], rS[base_col + 3])
                                                )
                                                lo3, hi3 = _unpack_bf16x2(w3)
                                                rS[base_col + 0], rS[base_col + 1] = cute.arch.fma_packed_f32x2(
                                                    (hi3, lo3), inv_s2, (rS[base_col + 0], rS[base_col + 1])
                                                )
                                                c0, c1, c2, c3 = n0, n1, n2, n3
                                        else:
                                            lin_start = local_c + (Int32(64) if ab_i == Int32(0) else Int32(0))
                                            ch0_r = lin_start >> Int32(3)
                                            rp0 = lo_row_u32 if ch0_r < Int32(16) else hi_row_u32
                                            c0, c1, c2, c3 = ld_shared_v4_u32(
                                                rp0 + Uint32(((ch0_r & Int32(15)) ^ swz_ring_r) * Int32(16))
                                            )
                                            for blk in cutlass.range_constexpr(8):
                                                ch_n = ch0_r + Int32(blk + 1)
                                                rpn = lo_row_u32 if ch_n < Int32(16) else hi_row_u32
                                                n0, n1, n2, n3 = ld_shared_v4_u32(
                                                    rpn + Uint32(((ch_n & Int32(15)) ^ swz_ring_r) * Int32(16))
                                                )
                                                bt0 = c2 if s2_b else c0
                                                bt1 = c3 if s2_b else c1
                                                bt2 = n0 if s2_b else c2
                                                bt3 = n1 if s2_b else c3
                                                bt4 = n2 if s2_b else n0
                                                bt5 = n3 if s2_b else n1
                                                a0 = bt1 if s1_b else bt0
                                                a1 = bt2 if s1_b else bt1
                                                a2 = bt3 if s1_b else bt2
                                                a3 = bt4 if s1_b else bt3
                                                a4 = bt5 if s1_b else bt4
                                                w0 = ((a0 >> Uint32(16)) | (a1 << Uint32(16))) if odd_b else a0
                                                w1 = ((a1 >> Uint32(16)) | (a2 << Uint32(16))) if odd_b else a1
                                                w2 = ((a2 >> Uint32(16)) | (a3 << Uint32(16))) if odd_b else a2
                                                w3 = ((a3 >> Uint32(16)) | (a4 << Uint32(16))) if odd_b else a3
                                                base_col = 64 - (blk + 1) * 8
                                                lo0, hi0 = _unpack_bf16x2(w0)
                                                rS[base_col + 6], rS[base_col + 7] = cute.arch.fma_packed_f32x2(
                                                    (hi0, lo0), inv_s2, (rS[base_col + 6], rS[base_col + 7])
                                                )
                                                lo1, hi1 = _unpack_bf16x2(w1)
                                                rS[base_col + 4], rS[base_col + 5] = cute.arch.fma_packed_f32x2(
                                                    (hi1, lo1), inv_s2, (rS[base_col + 4], rS[base_col + 5])
                                                )
                                                lo2, hi2 = _unpack_bf16x2(w2)
                                                rS[base_col + 2], rS[base_col + 3] = cute.arch.fma_packed_f32x2(
                                                    (hi2, lo2), inv_s2, (rS[base_col + 2], rS[base_col + 3])
                                                )
                                                lo3, hi3 = _unpack_bf16x2(w3)
                                                rS[base_col + 0], rS[base_col + 1] = cute.arch.fma_packed_f32x2(
                                                    (hi3, lo3), inv_s2, (rS[base_col + 0], rS[base_col + 1])
                                                )
                                                c0, c1, c2, c3 = n0, n1, n2, n3
                                            if release_ps_now:
                                                cute.arch.mbarrier_arrive(
                                                    storage.mrel_free.data_ptr() + (rel_k_sm & Int32(1))
                                                )
                                                rel_k_sm += Int32(1)
                                    if need_mask:
                                        for c_i in cutlass.range(64, unroll_full=True):
                                            k_pos = kv_base + Int32(c_i)
                                            dist = pos_q - k_pos
                                            vis = q_valid and (k_pos < seqlen_k) and (dist >= Int32(0))
                                            if const_expr(self.is_local):
                                                vis = vis and (dist < Int32(self.window_size))
                                            if not vis:
                                                rS[c_i] = Float32(-float("inf"))
                                m_tile = _inkling2_fmax64(rS)

                                m_new = m_tile if is_r_start else cute.arch.fmax(m_r, m_tile)
                                m_safe = Float32(0.0) if m_new == Float32(-float("inf")) else m_new
                                alpha = Float32(0.0)
                                m_use = m_safe
                                if not is_r_start:
                                    change = _mul_rn(_sub_rn(m_r, m_safe), scale_log2)
                                    if change >= Float32(LAZY_RESCALE_LOG2):
                                        m_use = m_r
                                        m_new = m_r
                                        alpha = Float32(1.0)
                                    else:
                                        alpha = _ex2_ftz(change)

                                neg_ms = _sub_rn(Float32(0.0), _mul_rn(m_use, scale_log2))
                                nms_2 = (neg_ms, neg_ms)
                                oct_s = cute.make_rmem_tensor((8,), Float32)
                                for b8 in cutlass.range_constexpr(8):
                                    c0 = b8 * 8
                                    x0, x1 = cute.arch.fma_packed_f32x2((rS[c0 + 0], rS[c0 + 1]), sl2_2, nms_2)
                                    x2, x3 = cute.arch.fma_packed_f32x2((rS[c0 + 2], rS[c0 + 3]), sl2_2, nms_2)
                                    x4, x5 = cute.arch.fma_packed_f32x2((rS[c0 + 4], rS[c0 + 5]), sl2_2, nms_2)
                                    x6, x7 = cute.arch.fma_packed_f32x2((rS[c0 + 6], rS[c0 + 7]), sl2_2, nms_2)
                                    e0 = _ex2_ftz(x0)
                                    e1 = _ex2_ftz(x1)
                                    rP_u32[b8 * 4 + 0] = _pack_bf16x2(e0, e1)
                                    e2 = _ex2_ftz(x2)
                                    e3 = _ex2_ftz(x3)
                                    rP_u32[b8 * 4 + 1] = _pack_bf16x2(e2, e3)
                                    e4 = _ex2_ftz(x4)
                                    e5 = _ex2_ftz(x5)
                                    rP_u32[b8 * 4 + 2] = _pack_bf16x2(e4, e5)
                                    e6 = _ex2_ftz(x6)
                                    e7 = _ex2_ftz(x7)
                                    rP_u32[b8 * 4 + 3] = _pack_bf16x2(e6, e7)
                                    oct_s[b8] = _inkling2_sum8_tree(e0, e1, e2, e3, e4, e5, e6, e7)

                                s01, s23 = cute.arch.add_packed_f32x2((oct_s[0], oct_s[2]), (oct_s[1], oct_s[3]))
                                s45, s67 = cute.arch.add_packed_f32x2((oct_s[4], oct_s[6]), (oct_s[5], oct_s[7]))
                                s03, s47 = cute.arch.add_packed_f32x2((s01, s45), (s23, s67))
                                tile_sum = _add_rn(s03, s47)
                                l_r = tile_sum if is_r_start else _fma_rn(l_r, alpha, tile_sum)
                                m_r = m_new

                                alpha_eff = (
                                    Float32(1.0)
                                    if (is_r_start or (not q_valid) or (m_r == Float32(-float("inf"))))
                                    else alpha
                                )
                                need_res_w = Int32(1) if cute.arch.vote_any_sync(alpha_eff != Float32(1.0)) else Int32(0)
                                if lane_sm == Int32(0):
                                    sNeedRes[s_slot, ab_i, warp_in_wg] = need_res_w
                                if not is_r_start:
                                    sAlpha[s_slot, ab_i, local_c] = alpha_eff
                                if is_r_end:
                                    sStats[sbuf, 0, local_c] = m_r
                                    sStats[sbuf, 1, local_c] = l_r
                                    sbuf = Int32(0) if sbuf == Int32(2) else (sbuf + Int32(1))

                                tP_h = cute.make_tensor(s_base + ab_i * Int32(32), tP32_l)
                                if ab_i == Int32(0):
                                    ppa.producer_acquire(pa_prod)
                                else:
                                    ppb.producer_acquire(pb_prod)
                                cute.copy(thr_st_p, rP_f32, thr_st_p.partition_D(tP_h))
                                cute.arch.fence_view_async_tmem_store()
                                if release_ps_now:
                                    ps.consumer_release(s_cons)
                                    s_cons.advance()
                                if ab_i == Int32(0):
                                    ppa.producer_commit(pa_prod)
                                    pa_prod.advance()
                                else:
                                    ppb.producer_commit(pb_prod)
                                    pb_prod.advance()

                            if const_expr(not self.use_otf_rel):
                                if has_rel_pair:
                                    cute.arch.fence_view_async_shared()
                                    cute.arch.sync_warp()
                                    prel.consumer_release(rel_cons)
                                    rel_cons.advance()
                tmem_free_bar.arrive()

            # ----------------------------------------------------------------
            # WG1 (Warps 4..7): Event-Driven Rescale / TMEM O->G Fold + Epilogue
            # ----------------------------------------------------------------
            elif warp_idx < Int32(8):
                if const_expr(self.reg_corr > _PREFILL_LAUNCH_REGS):
                    cute.arch.setmaxregister_increase(self.reg_corr)
                elif const_expr(self.reg_corr > 0 and self.reg_corr < _PREFILL_LAUNCH_REGS):
                    cute.arch.setmaxregister_decrease(self.reg_corr)

                tm.wait_for_alloc()
                tmem_ptr = tm.retrieve_ptr(Float32)
                local_c = cute.arch.thread_idx()[0] - Int32(128)
                warp_in_wg = warp_idx - Int32(4)
                (
                    b, kv_h, m_block, head_q,
                    q_start, q_len, kv_start, seqlen_k, past, region_sz,
                    q_local_0, has_q, min_pos_q, max_pos_q, r_start, num_active,
                ) = self._compute_cta_meta(mCuQ, mCuK, num_m_blocks)

                sAlpha = storage.sAlpha.get_tensor(
                    cute.make_layout((2, 2, _PREFILL_BM), stride=(2 * _PREFILL_BM, _PREFILL_BM, 1))
                )
                sStats = storage.sStats.get_tensor(
                    cute.make_layout((3, 2, _PREFILL_BM), stride=(2 * _PREFILL_BM, _PREFILL_BM, 1))
                )
                sCmd = storage.sCmd.get_tensor(cute.make_layout((2,)))
                sCmdArg = storage.sCmdArg.get_tensor(cute.make_layout((2,)))
                # Alias dead sRelProj (96 KiB OTF / 72.25 KiB mat, always >= 36.8 KiB) for 2-pass epilogue staging
                sEpi0_base = Uint32(storage.sRelProj.data_ptr().toint())

                thr_pv = mma_pv.get_slice(0)
                tOtO_l = thr_pv.make_fragment_C(thr_pv.partition_shape_C((_PREFILL_BM, _HEAD_DIM))).layout
                tO_sub = cute.make_tensor(tmem_ptr + 256, tOtO_l)[(None, None), 0, 0]
                tG_sub = cute.make_tensor(tmem_ptr + 384, tOtO_l)[(None, None), 0, 0]
                chunk16 = cute.make_layout((_PREFILL_BM, 16))
                tO16_l = cute.composition(tO_sub.layout, chunk16)
                ld_atom_16 = cute.make_copy_atom(
                    tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(16)), Float32
                )
                st_atom_16 = cute.make_copy_atom(
                    tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(16)), Float32
                )
                tO_probe = cute.make_tensor(tO_sub.iterator, tO16_l)
                thr_ld_16 = tcgen05.make_tmem_copy(ld_atom_16, tO_probe).get_slice(local_c)
                thr_st_16 = tcgen05.make_tmem_copy(st_atom_16, tO_probe).get_slice(local_c)
                tOc16 = cute.composition(
                    thr_pv.partition_C(cute.make_identity_tensor((_PREFILL_BM, _HEAD_DIM)))[(None, None), 0, 0],
                    chunk16,
                )
                c16_shape = thr_ld_16.partition_D(tOc16).shape
                pbuf = cute.make_rmem_tensor(c16_shape, Float32)
                gbuf = cute.make_rmem_tensor(c16_shape, Float32)

                m_tot = Float32(-float("inf"))
                l_tot = Float32(0.0)

                if num_active > Int32(0):
                    sRelRing_base_w1 = Uint32(storage.sRelProj.data_ptr().toint()) + Uint32(local_c * Int32(256))
                    swz_ring_w1 = local_c & Int32(7)
                    cmd_c = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 2)
                    running = Int32(1)
                    while running != Int32(0):
                        pcmd.consumer_wait(cmd_c)
                        c_slot = cmd_c.index
                        cmd = sCmd[c_slot]
                        arg = sCmdArg[c_slot]
                        if cmd == Int32(1):
                            # RESCALE_O (rare alpha != 1.0 tiles)
                            s_s = arg >> Int32(1)
                            ab_s = arg & Int32(1)
                            alpha_v = sAlpha[s_s, ab_s, local_c]
                            if cute.arch.vote_any_sync(alpha_v != Float32(1.0)):
                                ap = (alpha_v, alpha_v)
                                for c_i in cutlass.range(0, 8, unroll=1):
                                    tO_c = cute.make_tensor(tO_sub.iterator + c_i * Int32(16), tO16_l)
                                    cute.copy(thr_ld_16, thr_ld_16.partition_S(tO_c), pbuf)
                                    cute.arch.fence_view_async_tmem_load()
                                    for j in cutlass.range_constexpr(0, 16, 2):
                                        pbuf[j], pbuf[j + 1] = cute.arch.mul_packed_f32x2((pbuf[j], pbuf[j + 1]), ap)
                                    cute.copy(thr_st_16, pbuf, thr_st_16.partition_D(tO_c))
                                cute.arch.fence_view_async_tmem_store()
                        elif cmd == Int32(2):
                            # FOLD_O -> TMEM G (~120 cycles total, 0 L2/HBM traffic!)
                            sb = arg & Int32(3)
                            is_first_reg = (arg >> Int32(2)) != Int32(0)
                            r_m = sStats[sb, 0, local_c]
                            r_l = sStats[sb, 1, local_c]
                            empty_r = r_l <= Float32(0.0)
                            inv_l_r = Float32(0.0) if empty_r else _rcp_rn(r_l)
                            lse_r = (
                                Float32(-float("inf"))
                                if empty_r
                                else _fma_rn(r_m, scale_log2, _lg2_ftz(r_l))
                            )
                            valid_r = lse_r != Float32(-float("inf"))
                            new_max = cute.arch.fmax(m_tot, lse_r) if valid_r else m_tot
                            old_s = Float32(1.0)
                            new_s = Float32(0.0)
                            if valid_r:
                                old_s = Float32(1.0) if m_tot == new_max else _ex2_noftz(_sub_rn(m_tot, new_max))
                                new_s = Float32(1.0) if lse_r == new_max else _ex2_noftz(_sub_rn(lse_r, new_max))
                            inv_l_r_2 = (inv_l_r, inv_l_r)
                            old_s_2 = (old_s, old_s)
                            new_s_2 = (new_s, new_s)
                            for c_i in cutlass.range(0, 8, unroll=1):
                                tO_c = cute.make_tensor(tO_sub.iterator + c_i * Int32(16), tO16_l)
                                tG_c = cute.make_tensor(tG_sub.iterator + c_i * Int32(16), tO16_l)
                                cute.copy(thr_ld_16, thr_ld_16.partition_S(tO_c), pbuf)
                                if not is_first_reg:
                                    cute.copy(thr_ld_16, thr_ld_16.partition_S(tG_c), gbuf)
                                cute.arch.fence_view_async_tmem_load()
                                if is_first_reg:
                                    if valid_r:
                                        for j in cutlass.range_constexpr(0, 16, 2):
                                            or0, or1 = cute.arch.mul_packed_f32x2((pbuf[j], pbuf[j + 1]), inv_l_r_2)
                                            ns0, ns1 = cute.arch.mul_packed_f32x2((or0, or1), new_s_2)
                                            gbuf[j], gbuf[j + 1] = cute.arch.fma_packed_f32x2(
                                                (Float32(0.0), Float32(0.0)), old_s_2, (ns0, ns1)
                                            )
                                    else:
                                        for j in cutlass.range_constexpr(16):
                                            gbuf[j] = Float32(0.0)
                                else:
                                    if valid_r:
                                        for j in cutlass.range_constexpr(0, 16, 2):
                                            or0, or1 = cute.arch.mul_packed_f32x2((pbuf[j], pbuf[j + 1]), inv_l_r_2)
                                            ns0, ns1 = cute.arch.mul_packed_f32x2((or0, or1), new_s_2)
                                            gbuf[j], gbuf[j + 1] = cute.arch.fma_packed_f32x2(
                                                (gbuf[j], gbuf[j + 1]), old_s_2, (ns0, ns1)
                                            )
                                cute.copy(thr_st_16, gbuf, thr_st_16.partition_D(tG_c))
                            cute.arch.fence_view_async_tmem_store()
                            if valid_r:
                                l_tot = _fma_rn(l_tot, old_s, new_s)
                                m_tot = new_max
                        elif const_expr(self.use_otf_rel) and (cmd == Int32(4) or cmd == Int32(5)):
                            # DRAIN_REL (cmd=4: 2x-pipelined TMEM S -> BF16 -> 3-slot sRelRing) or ZERO_REL (cmd=5)
                            # arg bits: [0]=s_slot, [2:1]=ring_slot(0..2), [3]=wait_en, [4]=wait_idx, [5]=wait_ph,
                            #           [6]=sig_ready, [7]=ready_idx
                            s_s = arg & Int32(1)
                            ring_s = (arg >> Int32(1)) & Int32(3)
                            wait_en = (arg >> Int32(3)) & Int32(1)
                            wait_idx = (arg >> Int32(4)) & Int32(1)
                            wait_ph = (arg >> Int32(5)) & Int32(1)
                            sig_ready = (arg >> Int32(6)) & Int32(1)
                            ready_idx = (arg >> Int32(7)) & Int32(1)
                            if wait_en != Int32(0):
                                cute.arch.mbarrier_wait(storage.mrel_free.data_ptr() + wait_idx, wait_ph)
                            dst_row_u32 = sRelRing_base_w1 + Uint32(ring_s * Int32(32768))
                            if cmd == Int32(4):
                                s_iter = tmem_ptr + s_s * Int32(128)
                                for c2 in cutlass.range(0, 8, 2, unroll=1):
                                    tR_a = cute.make_tensor(s_iter + c2 * Int32(16), tO16_l)
                                    tR_b = cute.make_tensor(s_iter + (c2 + Int32(1)) * Int32(16), tO16_l)
                                    cute.copy(thr_ld_16, thr_ld_16.partition_S(tR_a), pbuf)
                                    cute.copy(thr_ld_16, thr_ld_16.partition_S(tR_b), gbuf)
                                    cute.arch.fence_view_async_tmem_load()
                                    st_shared_v4_u32(
                                        dst_row_u32 + Uint32(((c2 * Int32(2)) ^ swz_ring_w1) * Int32(16)),
                                        _pack_bf16x2(pbuf[0], pbuf[1]),
                                        _pack_bf16x2(pbuf[2], pbuf[3]),
                                        _pack_bf16x2(pbuf[4], pbuf[5]),
                                        _pack_bf16x2(pbuf[6], pbuf[7]),
                                    )
                                    st_shared_v4_u32(
                                        dst_row_u32 + Uint32(((c2 * Int32(2) + Int32(1)) ^ swz_ring_w1) * Int32(16)),
                                        _pack_bf16x2(pbuf[8], pbuf[9]),
                                        _pack_bf16x2(pbuf[10], pbuf[11]),
                                        _pack_bf16x2(pbuf[12], pbuf[13]),
                                        _pack_bf16x2(pbuf[14], pbuf[15]),
                                    )
                                    st_shared_v4_u32(
                                        dst_row_u32 + Uint32(((c2 * Int32(2) + Int32(2)) ^ swz_ring_w1) * Int32(16)),
                                        _pack_bf16x2(gbuf[0], gbuf[1]),
                                        _pack_bf16x2(gbuf[2], gbuf[3]),
                                        _pack_bf16x2(gbuf[4], gbuf[5]),
                                        _pack_bf16x2(gbuf[6], gbuf[7]),
                                    )
                                    st_shared_v4_u32(
                                        dst_row_u32 + Uint32(((c2 * Int32(2) + Int32(3)) ^ swz_ring_w1) * Int32(16)),
                                        _pack_bf16x2(gbuf[8], gbuf[9]),
                                        _pack_bf16x2(gbuf[10], gbuf[11]),
                                        _pack_bf16x2(gbuf[12], gbuf[13]),
                                        _pack_bf16x2(gbuf[14], gbuf[15]),
                                    )
                            else:
                                z0 = Uint32(0)
                                for c_k in cutlass.range_constexpr(16):
                                    st_shared_v4_u32(
                                        dst_row_u32 + Uint32((Int32(c_k) ^ swz_ring_w1) * Int32(16)),
                                        z0, z0, z0, z0,
                                    )
                            if sig_ready != Int32(0):
                                cute.arch.mbarrier_arrive(storage.mrel_ready.data_ptr() + ready_idx)
                        else:
                            running = Int32(0)
                        pcmd.consumer_release(cmd_c)
                        cmd_c.advance()

                # Vectorized 2-pass coalesced LDG.128/STG.128 epilogue from TMEM G
                q_local = q_local_0 + local_c
                q_valid = q_local < q_len
                tok_i64 = Int64(q_start + q_local) if q_valid else Int64(0)
                hq_i64 = Int64(head_q)
                g_base = mGate.iterator.toint()
                sg0_b = Int64(mGate.stride[0]) * Int64(2)
                sg1_b = Int64(mGate.stride[1]) * Int64(2)
                o_base = mOut.iterator.toint()
                so0_b = Int64(mOut.stride[0]) * Int64(2)
                so1_b = Int64(mOut.stride[1]) * Int64(2)
                os_base = mOSink.iterator.toint()
                sos0_b = Int64(mOSink.stride[0]) * Int64(2)
                sos1_b = Int64(mOSink.stride[1]) * Int64(2)

                if num_active > Int32(0):
                    empty_tot = l_tot <= Float32(0.0)
                    inv_l = Float32(0.0) if empty_tot else _rcp_rn(l_tot)
                    lse_log2 = Float32(-float("inf")) if empty_tot else _add_rn(m_tot, _lg2_ftz(l_tot))
                    lse_nat = Float32(-float("inf")) if empty_tot else _mul_rn(lse_log2, Float32(LN2))
                    sink_sig = Float32(0.0)
                    if q_valid:
                        sink_f = mSinks[tok_i64, hq_i64].to(Float32)
                        sink_sig = (
                            Float32(0.0)
                            if empty_tot
                            else _inkling2_sigmoid_exact(_sub_rn(lse_nat, sink_f))
                        )
                        if const_expr(self.store_lse):
                            mLse[tok_i64, hq_i64] = lse_nat

                    lane_g = local_c & Int32(31)
                    m_base_g = warp_in_wg * Int32(32)
                    row_in_4 = lane_g >> Int32(3)
                    col8 = lane_g & Int32(7)
                    col8_b = Int64(col8 * 16)
                    sEpi1_base = sEpi0_base + Uint32(_PREFILL_BM * _PREFILL_EPI_ROW_BYTES)
                    inv_l2 = (inv_l, inv_l)
                    sink_s2 = (sink_sig, sink_sig)
                    row_s0 = sEpi0_base + Uint32(local_c * _PREFILL_EPI_ROW_BYTES)
                    row_s1 = sEpi1_base + Uint32(local_c * _PREFILL_EPI_ROW_BYTES)

                    for half_i in cutlass.range(0, 2, unroll=1):
                        d_half_b = Int64(half_i) * Int64(128)
                        if const_expr(self.has_gate):
                            g_head_off = hq_i64 * sg1_b + d_half_b + col8_b
                            for r_blk in cutlass.range(0, 32, 4, unroll=1):
                                m_r = m_base_g + r_blk + row_in_4
                                q_r = q_local_0 + m_r
                                if q_r < q_len:
                                    g_addr = g_base + Int64(q_start + q_r) * sg0_b + g_head_off
                                    gw0, gw1, gw2, gw3 = ld_global_v4_u32(g_addr)
                                    s_addr = sEpi0_base + Uint32(m_r * _PREFILL_EPI_ROW_BYTES + col8 * 16)
                                    st_shared_v4_u32(s_addr, gw0, gw1, gw2, gw3)
                            cute.arch.sync_warp()

                        for c_sub in cutlass.range(0, 4, unroll=1):
                            c_idx = half_i * Int32(4) + c_sub
                            tG_c = cute.make_tensor(tG_sub.iterator + c_idx * Int32(16), tO16_l)
                            cute.copy(thr_ld_16, thr_ld_16.partition_S(tG_c), gbuf)
                            cute.arch.fence_view_async_tmem_load()

                            if q_valid:
                                for blk in cutlass.range_constexpr(2):
                                    off_b = Uint32((c_sub * Int32(2) + Int32(blk)) * Int32(16))
                                    j0 = blk * 8
                                    o0, o1 = cute.arch.mul_packed_f32x2((gbuf[j0 + 0], gbuf[j0 + 1]), inv_l2)
                                    o2, o3 = cute.arch.mul_packed_f32x2((gbuf[j0 + 2], gbuf[j0 + 3]), inv_l2)
                                    o4, o5 = cute.arch.mul_packed_f32x2((gbuf[j0 + 4], gbuf[j0 + 5]), inv_l2)
                                    o6, o7 = cute.arch.mul_packed_f32x2((gbuf[j0 + 6], gbuf[j0 + 7]), inv_l2)
                                    if const_expr(self.store_osink):
                                        os0, os1 = cute.arch.mul_packed_f32x2((o0, o1), sink_s2)
                                        os2, os3 = cute.arch.mul_packed_f32x2((o2, o3), sink_s2)
                                        os4, os5 = cute.arch.mul_packed_f32x2((o4, o5), sink_s2)
                                        os6, os7 = cute.arch.mul_packed_f32x2((o6, o7), sink_s2)
                                        st_shared_v4_u32(
                                            row_s1 + off_b,
                                            _pack_bf16x2(os0, os1),
                                            _pack_bf16x2(os2, os3),
                                            _pack_bf16x2(os4, os5),
                                            _pack_bf16x2(os6, os7),
                                        )
                                    if const_expr(self.has_gate):
                                        gw0, gw1, gw2, gw3 = ld_shared_v4_u32(row_s0 + off_b)
                                        g0, g1 = _unpack_bf16x2(gw0)
                                        g2, g3 = _unpack_bf16x2(gw1)
                                        g4, g5 = _unpack_bf16x2(gw2)
                                        g6, g7 = _unpack_bf16x2(gw3)
                                        o0, o1 = cute.arch.mul_packed_f32x2(
                                            (o0, o1), (_inkling2_sigmoid_exact(g0), _inkling2_sigmoid_exact(g1))
                                        )
                                        o2, o3 = cute.arch.mul_packed_f32x2(
                                            (o2, o3), (_inkling2_sigmoid_exact(g2), _inkling2_sigmoid_exact(g3))
                                        )
                                        o4, o5 = cute.arch.mul_packed_f32x2(
                                            (o4, o5), (_inkling2_sigmoid_exact(g4), _inkling2_sigmoid_exact(g5))
                                        )
                                        o6, o7 = cute.arch.mul_packed_f32x2(
                                            (o6, o7), (_inkling2_sigmoid_exact(g6), _inkling2_sigmoid_exact(g7))
                                        )
                                    f0, f1 = cute.arch.mul_packed_f32x2((o0, o1), sink_s2)
                                    f2, f3 = cute.arch.mul_packed_f32x2((o2, o3), sink_s2)
                                    f4, f5 = cute.arch.mul_packed_f32x2((o4, o5), sink_s2)
                                    f6, f7 = cute.arch.mul_packed_f32x2((o6, o7), sink_s2)
                                    st_shared_v4_u32(
                                        row_s0 + off_b,
                                        _pack_bf16x2(f0, f1),
                                        _pack_bf16x2(f2, f3),
                                        _pack_bf16x2(f4, f5),
                                        _pack_bf16x2(f6, f7),
                                    )
                        cute.arch.sync_warp()

                        o_head_off = hq_i64 * so1_b + d_half_b + col8_b
                        os_head_off = hq_i64 * sos1_b + d_half_b + col8_b
                        for r_blk in cutlass.range(0, 32, 4, unroll=1):
                            m_r = m_base_g + r_blk + row_in_4
                            q_r = q_local_0 + m_r
                            if q_r < q_len:
                                tok_u = Int64(q_start + q_r)
                                s_off = Uint32(m_r * _PREFILL_EPI_ROW_BYTES + col8 * 16)
                                w0, w1, w2, w3 = ld_shared_v4_u32(sEpi0_base + s_off)
                                st_global_cs_v4_u32(o_base + tok_u * so0_b + o_head_off, w0, w1, w2, w3)
                                if const_expr(self.store_osink):
                                    sw0, sw1, sw2, sw3 = ld_shared_v4_u32(sEpi1_base + s_off)
                                    st_global_cs_v4_u32(os_base + tok_u * sos0_b + os_head_off, sw0, sw1, sw2, sw3)
                        cute.arch.sync_warp()
                elif has_q and q_valid:
                    if const_expr(self.store_lse):
                        mLse[tok_i64, hq_i64] = Float32(-float("inf"))
                    z = Uint32(0)
                    o_row = o_base + tok_i64 * so0_b + hq_i64 * so1_b
                    os_row = os_base + tok_i64 * sos0_b + hq_i64 * sos1_b
                    for blk in cutlass.range(0, 16, unroll=1):
                        off_b = Int64(blk) * Int64(16)
                        st_global_cs_v4_u32(o_row + off_b, z, z, z, z)
                        if const_expr(self.store_osink):
                            st_global_cs_v4_u32(os_row + off_b, z, z, z, z)
                tmem_free_bar.arrive()

            # ----------------------------------------------------------------
            # WG2 (Warps 8..11): MMA (W8) + TMA Q/K (W9) + TMA V (W10) + TMA Rel (W11)
            # ----------------------------------------------------------------
            else:
                if const_expr(self.reg_other > 0 and self.reg_other < _PREFILL_LAUNCH_REGS):
                    cute.arch.setmaxregister_decrease(self.reg_other)

                if warp_idx == Int32(8):
                    tm.allocate(512)
                    tm.wait_for_alloc()
                    tmem_ptr = tm.retrieve_ptr(Float32)

                    (
                        b, kv_h, m_block, head_q,
                        q_start, q_len, kv_start, seqlen_k, past, region_sz,
                        q_local_0, has_q, min_pos_q, max_pos_q, r_start, num_active,
                    ) = self._compute_cta_meta(mCuQ, mCuK, num_m_blocks)

                    if num_active > Int32(0):
                        sQ = storage.sQ.get_tensor(sQ_layout.outer, swizzle=sQ_layout.inner)
                        sK = storage.sK.get_tensor(sK_layout.outer, swizzle=sK_layout.inner)
                        sV = storage.sV.get_tensor(sV_layout.outer, swizzle=sV_layout.inner)
                        sV_flat = storage.sV.get_tensor(
                            cute.make_layout((64, 64, 2, self.v_stages), stride=(1, 64, 4096, 8192)),
                            swizzle=sV_layout.inner,
                        )
                        sNeedRes = storage.sNeedRes.get_tensor(cute.make_layout((2, 2, 4), stride=(8, 4, 1)))
                        sCmd = storage.sCmd.get_tensor(cute.make_layout((2,)))
                        sCmdArg = storage.sCmdArg.get_tensor(cute.make_layout((2,)))
                        thr_qk = mma_qk.get_slice(0)
                        thr_pv = mma_pv.get_slice(0)
                        tStS128_l = thr_qk.make_fragment_C(thr_qk.partition_shape_C((_PREFILL_BM, 128))).layout
                        tOtO_l = thr_pv.make_fragment_C(thr_pv.partition_shape_C((_PREFILL_BM, _HEAD_DIM))).layout
                        tS_0 = cute.make_tensor(tmem_ptr, tStS128_l)
                        tS_1 = cute.make_tensor(tmem_ptr + 128, tStS128_l)
                        tO = cute.make_tensor(tmem_ptr + 256, tOtO_l)
                        tP_0_m = cute.make_tensor(cute.recast_ptr(tmem_ptr, dtype=BFloat16), tP_layout.outer)
                        tOrP_0a = thr_pv.make_fragment_A(tP_0_m)[None, None, None, 0]
                        tOrP_0b = cute.make_tensor(tOrP_0a.iterator + 64, tOrP_0a.layout)
                        tOrP_1a = cute.make_tensor(tOrP_0a.iterator + 256, tOrP_0a.layout)
                        tOrP_1b = cute.make_tensor(tOrP_0a.iterator + 320, tOrP_0a.layout)
                        tSrQ = thr_qk.make_fragment_A(sQ)
                        tSrK = thr_qk.make_fragment_B(sK)
                        tOrV = thr_pv.make_fragment_B(sV)
                        if const_expr(self.use_otf_rel):
                            sR_t = storage.sR.get_tensor(sR_layout.outer, swizzle=sR_layout.inner)
                            sRP_t = storage.sRP.get_tensor(sRP_layout.outer, swizzle=sRP_layout.inner)
                            tSrR = thr_qk.make_fragment_A(sR_t)
                            tSrRP = thr_qk.make_fragment_B(sRP_t)

                        lane = cute.arch.thread_idx()[0] & Int32(31)
                        sqc = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
                        skc = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.k_stages)
                        svc = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.v_stages)
                        src_r = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
                        srpc = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 2)
                        s_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 2)
                        pa_c = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 2)
                        pb_c = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 2)
                        cmd_p = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 2)

                        pq.consumer_wait(sqc)
                        if const_expr(self.use_otf_rel):
                            pr.consumer_wait(src_r)

                        prev_valid = Int32(0)
                        prev_s_slot = Int32(0)
                        prev_tile_a = Int32(0)
                        prev_has_b = Int32(0)
                        prev_rs_a = Int32(0)
                        prev_re_a = Int32(0)
                        prev_rs_b = Int32(0)
                        prev_re_b = Int32(0)
                        prev_freg = Int32(0)
                        o_busy = Int32(0)
                        o_widx = Int32(0)
                        o_wph = Int32(0)
                        pend_fold = Int32(0)
                        pend_freg = Int32(0)
                        pend_sbuf = Int32(0)
                        sbuf = Int32(0)
                        slot0_d_w8 = Int32(-999999)
                        slot1_d_w8 = Int32(-999999)
                        slot2_d_w8 = Int32(-999999)
                        prev_hi_w8 = Int32(0)
                        rel_k_w8 = Int32(0)

                        for slot in cutlass.range(0, num_active, unroll=1):
                            r_idx = r_start + slot
                            begin = r_idx * region_sz
                            end_r = begin + region_sz
                            end = seqlen_k if seqlen_k < (max_pos_q + Int32(1)) else (max_pos_q + Int32(1))
                            end = end if end < end_r else end_r
                            low_k = begin
                            if const_expr(self.is_local):
                                lo_w2 = min_pos_q - Int32(self.window_size - 1)
                                if lo_w2 > low_k:
                                    low_k = lo_w2
                            first_tile = low_k >> Int32(6)
                            last_tile = (end - Int32(1)) >> Int32(6)
                            n_tiles = last_tile - first_tile + Int32(1)
                            freg = Int32(1) if slot == Int32(0) else Int32(0)

                            for t_p in cutlass.range(0, n_tiles, 2, unroll=1):
                                tile_a = first_tile + t_p
                                has_b = (t_p + Int32(1)) < n_tiles
                                tile_b = tile_a + Int32(1)

                                if const_expr(not self.use_otf_rel):
                                    pk.consumer_wait(skc)
                                    k_slot = skc.index
                                    ps.producer_acquire(s_prod)
                                    cur_s_slot = s_prod.index
                                    if cur_s_slot == Int32(0):
                                        fbh.gemm(
                                            mma_qk, tS_0, tSrQ[None, None, None, 0], tSrK[None, None, None, k_slot],
                                            zero_init=True,
                                        )
                                    else:
                                        fbh.gemm(
                                            mma_qk, tS_1, tSrQ[None, None, None, 0], tSrK[None, None, None, k_slot],
                                            zero_init=True,
                                        )
                                    ps.producer_commit(s_prod)
                                    s_prod.advance()
                                    pk.consumer_release(skc)
                                    skc.advance()

                                    if prev_valid != Int32(0):
                                        va_slot, svc = self._w8_wait_v_and_zero_oob(
                                            prev_tile_a, seqlen_k, lane, pv, svc, sV_flat
                                        )
                                        pa_c, cmd_p, o_busy, o_widx, o_wph, _, sbuf = self._w8_pv_step(
                                            0, prev_s_slot, prev_rs_a, prev_re_a, prev_freg, va_slot, lane,
                                            mma_pv, tO, tOrP_0a, tOrP_1a, tOrV, sNeedRes, sCmd, sCmdArg,
                                            ppa, pa_c, pcmd, cmd_p, o_busy, o_widx, o_wph, Int32(0), Int32(0), sbuf,
                                        )
                                        pv.consumer_release(svc)
                                        svc.advance()

                                        if prev_has_b != Int32(0):
                                            vb_slot, svc = self._w8_wait_v_and_zero_oob(
                                                prev_tile_a + Int32(1), seqlen_k, lane, pv, svc, sV_flat
                                            )
                                            pb_c, cmd_p, o_busy, o_widx, o_wph, _, sbuf = self._w8_pv_step(
                                                1, prev_s_slot, prev_rs_b, prev_re_b, prev_freg, vb_slot, lane,
                                                mma_pv, tO, tOrP_0b, tOrP_1b, tOrV, sNeedRes, sCmd, sCmdArg,
                                                ppb, pb_c, pcmd, cmd_p, o_busy, o_widx, o_wph, Int32(0), Int32(0), sbuf,
                                            )
                                            pv.consumer_release(svc)
                                            svc.advance()
                                else:
                                    # Zero-bubble 3-slot sRelRing tcgen05 K=16 schedule:
                                    #   Rel_MMA(p) -> DRAIN_REL(p) -> deferred FOLD_O(p-1) -> QK(p) -> PV(p-1)!
                                    # Pushing DRAIN_REL BEFORE deferred FOLD_O lets QK(p)+Softmax(p) overlap FOLD_O!
                                    kv_base_a = tile_a * Int32(64)
                                    kv_max_pair = (kv_base_a + Int32(127)) if has_b else (kv_base_a + Int32(63))
                                    has_rel_pair = kv_max_pair >= (min_pos_q - Int32(self.rel_extent - 1))

                                    ps.producer_acquire(s_prod)
                                    cur_s_slot = s_prod.index

                                    if has_rel_pair:
                                        d_hi = min_pos_q - kv_base_a + Int32(1)
                                        d_lo = d_hi - Int32(128)
                                        hi_slot = Int32(0)
                                        lo_slot = Int32(1)
                                        need_hi = Int32(1)
                                        if slot0_d_w8 == d_hi:
                                            hi_slot = Int32(0)
                                            lo_slot = Int32(3) - prev_hi_w8 - hi_slot
                                            need_hi = Int32(0)
                                        elif slot1_d_w8 == d_hi:
                                            hi_slot = Int32(1)
                                            lo_slot = Int32(3) - prev_hi_w8 - hi_slot
                                            need_hi = Int32(0)
                                        elif slot2_d_w8 == d_hi:
                                            hi_slot = Int32(2)
                                            lo_slot = Int32(3) - prev_hi_w8 - hi_slot
                                            need_hi = Int32(0)
                                        else:
                                            slot2_d_w8 = Int32(-999999)
                                        prev_hi_w8 = hi_slot
                                        if hi_slot == Int32(0):
                                            slot0_d_w8 = d_hi
                                        elif hi_slot == Int32(1):
                                            slot1_d_w8 = d_hi
                                        else:
                                            slot2_d_w8 = d_hi
                                        if lo_slot == Int32(0):
                                            slot0_d_w8 = d_lo
                                        elif lo_slot == Int32(1):
                                            slot1_d_w8 = d_lo
                                        else:
                                            slot2_d_w8 = d_lo
                                        valid_hi = (d_hi < Int32(self.rel_extent)) and ((d_hi + Int32(127)) >= Int32(0))
                                        valid_lo = (d_lo < Int32(self.rel_extent)) and ((d_lo + Int32(127)) >= Int32(0))
                                        ready_idx = rel_k_w8 & Int32(1)
                                        if need_hi != Int32(0):
                                            hi_cmd = Int32(5)
                                            if valid_hi:
                                                prp.consumer_wait(srpc)
                                                rp_s = srpc.index
                                                if cur_s_slot == Int32(0):
                                                    fbh.gemm(mma_qk, tS_0, tSrR[None, None, None, 0], tSrRP[None, None, None, rp_s], zero_init=True)
                                                else:
                                                    fbh.gemm(mma_qk, tS_1, tSrR[None, None, None, 0], tSrRP[None, None, None, rp_s], zero_init=True)
                                                prp.consumer_release(srpc)
                                                srpc.advance()
                                                hi_cmd = Int32(4)
                                            w_en_hi = Int32(1) if rel_k_w8 >= Int32(1) else Int32(0)
                                            kw_hi = rel_k_w8 - Int32(1)
                                            hi_arg = (
                                                cur_s_slot
                                                | (hi_slot << Int32(1))
                                                | (w_en_hi << Int32(3))
                                                | ((kw_hi & Int32(1)) << Int32(4))
                                                | (((kw_hi >> Int32(1)) & Int32(1)) << Int32(5))
                                            )
                                            cmd_p, o_busy, hi_widx, hi_wph = self._w8_push_rel_cmd(
                                                hi_cmd, hi_arg, lane, sCmd, sCmdArg, pcmd, cmd_p, o_busy, o_widx
                                            )
                                            pcmd.sync_object_empty.wait(hi_widx, hi_wph)
                                            o_busy = Int32(0)
                                        lo_cmd = Int32(5)
                                        if valid_lo:
                                            prp.consumer_wait(srpc)
                                            rp_s = srpc.index
                                            if cur_s_slot == Int32(0):
                                                fbh.gemm(mma_qk, tS_0, tSrR[None, None, None, 0], tSrRP[None, None, None, rp_s], zero_init=True)
                                            else:
                                                fbh.gemm(mma_qk, tS_1, tSrR[None, None, None, 0], tSrRP[None, None, None, rp_s], zero_init=True)
                                            prp.consumer_release(srpc)
                                            srpc.advance()
                                            lo_cmd = Int32(4)
                                        w_en_lo = Int32(1) if (need_hi == Int32(0) and rel_k_w8 >= Int32(2)) else Int32(0)
                                        kw_lo = rel_k_w8 - Int32(2)
                                        lo_arg = (
                                            cur_s_slot
                                            | (lo_slot << Int32(1))
                                            | (w_en_lo << Int32(3))
                                            | ((kw_lo & Int32(1)) << Int32(4))
                                            | (((kw_lo >> Int32(1)) & Int32(1)) << Int32(5))
                                            | Int32(64)
                                            | (ready_idx << Int32(7))
                                        )
                                        cmd_p, o_busy, dr_widx, dr_wph = self._w8_push_rel_cmd(
                                            lo_cmd, lo_arg, lane, sCmd, sCmdArg, pcmd, cmd_p, o_busy, o_widx
                                        )
                                        if pend_fold != Int32(0):
                                            cmd_p, _, o_widx, o_wph = self._w8_push_rel_cmd(
                                                Int32(2), (pend_freg << Int32(2)) | pend_sbuf,
                                                lane, sCmd, sCmdArg, pcmd, cmd_p, Int32(0), Int32(0),
                                            )
                                            o_busy = Int32(1)
                                            pend_fold = Int32(0)
                                        pk.consumer_wait(skc)
                                        pcmd.sync_object_empty.wait(dr_widx, dr_wph)
                                        rel_k_w8 += Int32(1)
                                    else:
                                        if pend_fold != Int32(0):
                                            cmd_p, _, o_widx, o_wph = self._w8_push_rel_cmd(
                                                Int32(2), (pend_freg << Int32(2)) | pend_sbuf,
                                                lane, sCmd, sCmdArg, pcmd, cmd_p, Int32(0), Int32(0),
                                            )
                                            o_busy = Int32(1)
                                            pend_fold = Int32(0)
                                        pk.consumer_wait(skc)

                                    k_slot = skc.index
                                    if cur_s_slot == Int32(0):
                                        fbh.gemm(
                                            mma_qk, tS_0, tSrQ[None, None, None, 0], tSrK[None, None, None, k_slot],
                                            zero_init=True,
                                        )
                                    else:
                                        fbh.gemm(
                                            mma_qk, tS_1, tSrQ[None, None, None, 0], tSrK[None, None, None, k_slot],
                                            zero_init=True,
                                        )
                                    ps.producer_commit(s_prod)
                                    s_prod.advance()
                                    pk.consumer_release(skc)
                                    skc.advance()

                                    if prev_valid != Int32(0):
                                        va_slot, svc = self._w8_wait_v_and_zero_oob(
                                            prev_tile_a, seqlen_k, lane, pv, svc, sV_flat
                                        )
                                        pa_c, cmd_p, o_busy, o_widx, o_wph, _, sbuf = self._w8_pv_step(
                                            0, prev_s_slot, prev_rs_a, Int32(0), prev_freg, va_slot, lane,
                                            mma_pv, tO, tOrP_0a, tOrP_1a, tOrV, sNeedRes, sCmd, sCmdArg,
                                            ppa, pa_c, pcmd, cmd_p, o_busy, o_widx, o_wph, Int32(0), Int32(0), sbuf,
                                        )
                                        pv.consumer_release(svc)
                                        svc.advance()
                                        if prev_re_a != Int32(0):
                                            pend_fold = Int32(1)
                                            pend_freg = prev_freg
                                            pend_sbuf = sbuf
                                            sbuf = Int32(0) if sbuf == Int32(2) else (sbuf + Int32(1))

                                        if prev_has_b != Int32(0):
                                            vb_slot, svc = self._w8_wait_v_and_zero_oob(
                                                prev_tile_a + Int32(1), seqlen_k, lane, pv, svc, sV_flat
                                            )
                                            pb_c, cmd_p, o_busy, o_widx, o_wph, _, sbuf = self._w8_pv_step(
                                                1, prev_s_slot, prev_rs_b, Int32(0), prev_freg, vb_slot, lane,
                                                mma_pv, tO, tOrP_0b, tOrP_1b, tOrV, sNeedRes, sCmd, sCmdArg,
                                                ppb, pb_c, pcmd, cmd_p, o_busy, o_widx, o_wph, Int32(0), Int32(0), sbuf,
                                            )
                                            pv.consumer_release(svc)
                                            svc.advance()
                                            if prev_re_b != Int32(0):
                                                pend_fold = Int32(1)
                                                pend_freg = prev_freg
                                                pend_sbuf = sbuf
                                                sbuf = Int32(0) if sbuf == Int32(2) else (sbuf + Int32(1))

                                prev_valid = Int32(1)
                                prev_s_slot = cur_s_slot
                                prev_tile_a = tile_a
                                prev_has_b = Int32(1) if has_b else Int32(0)
                                prev_rs_a = Int32(1) if tile_a == first_tile else Int32(0)
                                prev_re_a = Int32(1) if tile_a == last_tile else Int32(0)
                                prev_rs_b = Int32(1) if tile_b == first_tile else Int32(0)
                                prev_re_b = Int32(1) if tile_b == last_tile else Int32(0)
                                prev_freg = freg

                        if const_expr(self.use_otf_rel):
                            if pend_fold != Int32(0):
                                cmd_p, _, o_widx, o_wph = self._w8_push_rel_cmd(
                                    Int32(2), (pend_freg << Int32(2)) | pend_sbuf,
                                    lane, sCmd, sCmdArg, pcmd, cmd_p, Int32(0), Int32(0),
                                )
                                o_busy = Int32(1)
                                pend_fold = Int32(0)

                        if prev_valid != Int32(0):
                            va_slot, svc = self._w8_wait_v_and_zero_oob(
                                prev_tile_a, seqlen_k, lane, pv, svc, sV_flat
                            )
                            pa_c, cmd_p, o_busy, o_widx, o_wph, _, sbuf = self._w8_pv_step(
                                0, prev_s_slot, prev_rs_a, prev_re_a, prev_freg, va_slot, lane,
                                mma_pv, tO, tOrP_0a, tOrP_1a, tOrV, sNeedRes, sCmd, sCmdArg,
                                ppa, pa_c, pcmd, cmd_p, o_busy, o_widx, o_wph, Int32(0), Int32(0), sbuf,
                            )
                            pv.consumer_release(svc)
                            svc.advance()

                            if prev_has_b != Int32(0):
                                vb_slot, svc = self._w8_wait_v_and_zero_oob(
                                    prev_tile_a + Int32(1), seqlen_k, lane, pv, svc, sV_flat
                                )
                                pb_c, cmd_p, o_busy, o_widx, o_wph, _, sbuf = self._w8_pv_step(
                                    1, prev_s_slot, prev_rs_b, prev_re_b, prev_freg, vb_slot, lane,
                                    mma_pv, tO, tOrP_0b, tOrP_1b, tOrV, sNeedRes, sCmd, sCmdArg,
                                    ppb, pb_c, pcmd, cmd_p, o_busy, o_widx, o_wph, Int32(0), Int32(0), sbuf,
                                )
                                pv.consumer_release(svc)
                                svc.advance()

                        pcmd.producer_acquire(cmd_p)
                        if lane == Int32(0):
                            sCmd[cmd_p.index] = Int32(3)
                            sCmdArg[cmd_p.index] = Int32(0)
                        cute.arch.sync_warp()
                        cute.arch.fence_view_async_shared()
                        pcmd.producer_commit(cmd_p)
                        cmd_p.advance()
                        pq.consumer_release(sqc)
                        if const_expr(self.use_otf_rel):
                            pr.consumer_release(src_r)

                    tm.relinquish_alloc_permit()
                    tmem_free_bar.arrive_and_wait()
                    tm.free(tmem_ptr)

                elif warp_idx == Int32(9):
                    (
                        b, kv_h, m_block, head_q,
                        q_start, q_len, kv_start, seqlen_k, past, region_sz,
                        q_local_0, has_q, min_pos_q, max_pos_q, r_start, num_active,
                    ) = self._compute_cta_meta(mCuQ, mCuK, num_m_blocks)
                    if num_active > Int32(0):
                        cp_kv = Int64(_EVICT_FIRST if self.evict_kv else _EVICT_NORMAL)
                        sQ = storage.sQ.get_tensor(sQ_layout.outer, swizzle=sQ_layout.inner)
                        thr_qk = mma_qk.get_slice(0)
                        sqp = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
                        skp = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.k_stages)

                        mQ_off = cute.domain_offset((q_start, 0, 0), mQ)
                        gQ0 = cute.local_tile(mQ_off[None, None, head_q], (_PREFILL_BM, _HEAD_DIM), (m_block, 0))
                        tQs0, tQg0 = cpasync.tma_partition(
                            tma_Q, 0, cute.make_layout(1),
                            cute.group_modes(sQ[None, None, None, 0], 0, 3),
                            cute.group_modes(thr_qk.partition_A(gQ0), 0, 3),
                        )
                        pq.producer_acquire(sqp)
                        cute.copy(tma_Q, tQg0, tQs0, tma_bar_ptr=pq.producer_get_barrier(sqp), cache_policy=Int64(_EVICT_FIRST))
                        sqp.advance()

                        if const_expr(not self.is_paged):
                            sK_halves = storage.sK.get_tensor(
                                cute.make_layout((64, 64, 2, 2, self.k_stages), stride=(64, 1, 8192, 4096, 16384)),
                                swizzle=sK_layout.inner,
                            )
                            mK_off = cute.domain_offset((kv_start, 0, 0, 0), mK)
                            gK_all = cute.local_tile(mK_off[None, None, None, kv_h], (64, 64, 2), (None, 0, 0))
                            tKs, tKg = cpasync.tma_partition(
                                tma_K, 0, cute.make_layout(1),
                                cute.group_modes(sK_halves, 0, 3),
                                cute.group_modes(gK_all, 0, 3),
                            )
                        elif const_expr(self.page_size >= KV_TILE):
                            sK_halves = storage.sK.get_tensor(
                                cute.make_layout((64, 64, 2, 2, self.k_stages), stride=(64, 1, 8192, 4096, 16384)),
                                swizzle=sK_layout.inner,
                            )
                            tKs, tKg = cpasync.tma_partition(
                                tma_K, 0, cute.make_layout(1),
                                cute.group_modes(sK_halves, 0, 3),
                                cute.zipped_divide(mK, (64, 64, 2)),
                            )
                        else:
                            sK_paged = storage.sK.get_tensor(
                                cute.make_layout(
                                    (self.page_size, 64, 2, self.n_sub, 2, self.k_stages),
                                    stride=(64, 1, 8192, self.page_size * 64, 4096, 16384),
                                ),
                                swizzle=sK_layout.inner,
                            )
                            tKs, tKg = cpasync.tma_partition(
                                tma_K, 0, cute.make_layout(1),
                                cute.group_modes(sK_paged, 0, 3),
                                cute.zipped_divide(mK, (self.page_size, 64, 2)),
                            )

                        for slot in cutlass.range(0, num_active, unroll=1):
                            r_idx = r_start + slot
                            begin = r_idx * region_sz
                            end_r = begin + region_sz
                            end = seqlen_k if seqlen_k < (max_pos_q + Int32(1)) else (max_pos_q + Int32(1))
                            end = end if end < end_r else end_r
                            low_k = begin
                            if const_expr(self.is_local):
                                lo_w2 = min_pos_q - Int32(self.window_size - 1)
                                if lo_w2 > low_k:
                                    low_k = lo_w2
                            first_tile = low_k >> Int32(6)
                            last_tile = (end - Int32(1)) >> Int32(6)
                            n_tiles = last_tile - first_tile + Int32(1)
                            for t_p in cutlass.range(0, n_tiles, 2, unroll=1):
                                tile_a = first_tile + t_p
                                tile_b = (tile_a + Int32(1)) if ((t_p + Int32(1)) < n_tiles) else tile_a
                                pk.producer_acquire(skp)
                                bk = pk.producer_get_barrier(skp)
                                self._w9_load_k_half(0, tile_a, skp.index, b, kv_h, seqlen_k, cp_kv, bk, tma_K, tKs, tKg, mTable)
                                self._w9_load_k_half(1, tile_b, skp.index, b, kv_h, seqlen_k, cp_kv, bk, tma_K, tKs, tKg, mTable)
                                skp.advance()

                elif warp_idx == Int32(10):
                    (
                        b, kv_h, m_block, head_q,
                        q_start, q_len, kv_start, seqlen_k, past, region_sz,
                        q_local_0, has_q, min_pos_q, max_pos_q, r_start, num_active,
                    ) = self._compute_cta_meta(mCuQ, mCuK, num_m_blocks)
                    if num_active > Int32(0):
                        cp_kv = Int64(_EVICT_FIRST if self.evict_kv else _EVICT_NORMAL)
                        sV = storage.sV.get_tensor(sV_layout.outer, swizzle=sV_layout.inner)
                        thr_pv = mma_pv.get_slice(0)
                        svp = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.v_stages)
                        if const_expr(not self.is_paged):
                            mV_off = cute.domain_offset((0, kv_start, 0), mV)
                            gV_all = cute.local_tile(mV_off[None, None, kv_h], (_HEAD_DIM, KV_TILE), (0, None))
                            tVs, tVg = cpasync.tma_partition(
                                tma_V, 0, cute.make_layout(1),
                                cute.group_modes(sV, 0, 3),
                                cute.group_modes(thr_pv.partition_B(gV_all), 0, 3),
                            )
                        elif const_expr(self.page_size == 64):
                            gV = cute.local_tile(mV[None, None, kv_h, None], (_HEAD_DIM, 64, 1), (0, 0, None))
                            tVs, tVg = cpasync.tma_partition(
                                tma_V, 0, cute.make_layout(1),
                                cute.group_modes(sV, 0, 3),
                                cute.group_modes(thr_pv.partition_B(gV), 0, 3),
                            )
                        elif const_expr(self.page_size > KV_TILE):
                            gV = cute.local_tile(
                                mV[None, None, None, kv_h, None], (_HEAD_DIM, 64, 1, 1), (0, 0, None, None)
                            )
                            tVs, tVg = cpasync.tma_partition(
                                tma_V, 0, cute.make_layout(1),
                                cute.group_modes(sV, 0, 3),
                                cute.group_modes(thr_pv.partition_B(gV), 0, 3),
                            )
                        else:
                            sV_paged = storage.sV.get_tensor(
                                cute.make_layout(
                                    (64, self.page_size, 2, self.n_sub, self.v_stages),
                                    stride=(1, 64, 4096, self.page_size * 64, 8192),
                                ),
                                swizzle=sV_layout.inner,
                            )
                            tVs, tVg = cpasync.tma_partition(
                                tma_V, 0, cute.make_layout(1),
                                cute.group_modes(sV_paged, 0, 3),
                                cute.zipped_divide(mV, (64, self.page_size, 2)),
                            )

                        for slot in cutlass.range(0, num_active, unroll=1):
                            r_idx = r_start + slot
                            begin = r_idx * region_sz
                            end_r = begin + region_sz
                            end = seqlen_k if seqlen_k < (max_pos_q + Int32(1)) else (max_pos_q + Int32(1))
                            end = end if end < end_r else end_r
                            low_k = begin
                            if const_expr(self.is_local):
                                lo_w2 = min_pos_q - Int32(self.window_size - 1)
                                if lo_w2 > low_k:
                                    low_k = lo_w2
                            first_tile = low_k >> Int32(6)
                            last_tile = (end - Int32(1)) >> Int32(6)
                            n_tiles = last_tile - first_tile + Int32(1)
                            for t_i in cutlass.range(0, n_tiles, unroll=1):
                                tile = first_tile + t_i
                                pv.producer_acquire(svp)
                                bv = pv.producer_get_barrier(svp)
                                if const_expr(not self.is_paged):
                                    cute.copy(tma_V, tVg[None, tile], tVs[None, svp.index], tma_bar_ptr=bv, cache_policy=cp_kv)
                                elif const_expr(self.page_size == 64):
                                    p_id = mTable[b, tile]
                                    cute.copy(tma_V, tVg[None, 0, p_id], tVs[None, svp.index], tma_bar_ptr=bv, cache_policy=cp_kv)
                                elif const_expr(self.page_size > KV_TILE):
                                    p_id = mTable[b, tile >> Int32(self.page_tile_shift)]
                                    t_sub = tile & Int32(self.page_tile_mask)
                                    cute.copy(tma_V, tVg[None, 0, 0, t_sub, p_id], tVs[None, svp.index], tma_bar_ptr=bv, cache_policy=cp_kv)
                                else:
                                    lp = tile * Int32(self.n_sub)
                                    p0 = mTable[b, lp]
                                    tile_k0 = tile * Int32(64)
                                    for pg in cutlass.range_constexpr(self.n_sub):
                                        p_pg = mTable[b, lp + Int32(pg)] if (tile_k0 + Int32(pg * self.page_size) < seqlen_k) else p0
                                        cute.copy(tma_V, tVg[None, (0, 0, 0, kv_h, p_pg)], tVs[None, pg, svp.index], tma_bar_ptr=bv, cache_policy=cp_kv)
                                svp.advance()

                elif warp_idx == Int32(11):
                    (
                        b, kv_h, m_block, head_q,
                        q_start, q_len, kv_start, seqlen_k, past, region_sz,
                        q_local_0, has_q, min_pos_q, max_pos_q, r_start, num_active,
                    ) = self._compute_cta_meta(mCuQ, mCuK, num_m_blocks)
                    if num_active > Int32(0):
                        if const_expr(not self.use_otf_rel):
                            srp = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.rel_stages)
                            sRel_boxes = storage.sRelProj.get_tensor(
                                cute.make_layout(
                                    (
                                        _PREFILL_REL_BOX_D,
                                        _PREFILL_REL_BOX_M,
                                        _PREFILL_REL_NUM_BOXES,
                                        self.rel_stages,
                                    ),
                                    stride=(
                                        1,
                                        _PREFILL_REL_BOX_D,
                                        _PREFILL_REL_BOX_D * _PREFILL_REL_BOX_M,
                                        _PREFILL_REL_STAGE_ELEMS,
                                    ),
                                )
                            )
                            r_shift = (min_pos_q - Int32(127)) & Int32(7)
                            t_base = q_start + q_local_0 - r_shift

                            for slot in cutlass.range(0, num_active, unroll=1):
                                r_idx = r_start + slot
                                begin = r_idx * region_sz
                                end_r = begin + region_sz
                                end = seqlen_k if seqlen_k < (max_pos_q + Int32(1)) else (max_pos_q + Int32(1))
                                end = end if end < end_r else end_r
                                low_k = begin
                                if const_expr(self.is_local):
                                    lo_w2 = min_pos_q - Int32(self.window_size - 1)
                                    if lo_w2 > low_k:
                                        low_k = lo_w2
                                first_tile = low_k >> Int32(6)
                                last_tile = (end - Int32(1)) >> Int32(6)
                                n_tiles = last_tile - first_tile + Int32(1)
                                for t_p in cutlass.range(0, n_tiles, 2, unroll=1):
                                    tile_a = first_tile + t_p
                                    has_b = (t_p + Int32(1)) < n_tiles
                                    kv_base_a = tile_a * Int32(64)
                                    kv_max_pair = (kv_base_a + Int32(127)) if has_b else (kv_base_a + Int32(63))
                                    if kv_max_pair >= (min_pos_q - Int32(self.rel_extent - 1)):
                                        prel.producer_acquire(srp)
                                        b_bar = prel.producer_get_barrier(srp)
                                        st_idx = srp.index
                                        d_base = ((min_pos_q - kv_base_a) - Int32(127)) - r_shift
                                        for g in cutlass.range(0, _PREFILL_REL_NUM_BOXES, unroll=1):
                                            g8 = g * Int32(8)
                                            mRel_off = cute.domain_offset((d_base + g8, t_base + g8, 0), mRel)
                                            gBox = cute.local_tile(
                                                mRel_off[None, None, head_q],
                                                (_PREFILL_REL_BOX_D, _PREFILL_REL_BOX_M),
                                                (0, 0),
                                            )
                                            tRs, tRg = cpasync.tma_partition(
                                                tma_rel, 0, cute.make_layout(1),
                                                cute.group_modes(sRel_boxes[None, None, g, st_idx], 0, 2),
                                                cute.group_modes(gBox, 0, 2),
                                            )
                                            cute.copy(tma_rel, tRg, tRs, tma_bar_ptr=b_bar, cache_policy=Int64(_EVICT_FIRST))
                                        srp.advance()
                        else:
                            # OTF TMA producer: load sR [128, 16] once + stream 128-row sRP chunks with HW OOB zero-fill!
                            sR_t = storage.sR.get_tensor(sR_layout.outer, swizzle=sR_layout.inner)
                            sRP_t = storage.sRP.get_tensor(sRP_layout.outer, swizzle=sRP_layout.inner)
                            thr_rel = mma_qk.get_slice(0)
                            sr_p = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
                            srp_p = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 2)

                            mR_off = cute.domain_offset((q_start, 0, 0), mRel)
                            gR0 = cute.local_tile(mR_off[None, None, head_q], (_PREFILL_BM, D_REL), (m_block, 0))
                            tRs0, tRg0 = cpasync.tma_partition(
                                tma_rel, 0, cute.make_layout(1),
                                cute.group_modes(sR_t[None, None, None, 0], 0, 3),
                                cute.group_modes(thr_rel.partition_A(gR0), 0, 3),
                            )
                            pr.producer_acquire(sr_p)
                            cute.copy(tma_rel, tRg0, tRs0, tma_bar_ptr=pr.producer_get_barrier(sr_p), cache_policy=Int64(_EVICT_FIRST))
                            sr_p.advance()

                            slot0_d_w11 = Int32(-999999)
                            slot1_d_w11 = Int32(-999999)
                            slot2_d_w11 = Int32(-999999)
                            prev_hi_w11 = Int32(0)
                            for slot in cutlass.range(0, num_active, unroll=1):
                                r_idx = r_start + slot
                                begin = r_idx * region_sz
                                end_r = begin + region_sz
                                end = seqlen_k if seqlen_k < (max_pos_q + Int32(1)) else (max_pos_q + Int32(1))
                                end = end if end < end_r else end_r
                                low_k = begin
                                if const_expr(self.is_local):
                                    lo_w2 = min_pos_q - Int32(self.window_size - 1)
                                    if lo_w2 > low_k:
                                        low_k = lo_w2
                                first_tile = low_k >> Int32(6)
                                last_tile = (end - Int32(1)) >> Int32(6)
                                n_tiles = last_tile - first_tile + Int32(1)
                                for t_p in cutlass.range(0, n_tiles, 2, unroll=1):
                                    tile_a = first_tile + t_p
                                    has_b = (t_p + Int32(1)) < n_tiles
                                    kv_base_a = tile_a * Int32(64)
                                    kv_max_pair = (kv_base_a + Int32(127)) if has_b else (kv_base_a + Int32(63))
                                    if kv_max_pair >= (min_pos_q - Int32(self.rel_extent - 1)):
                                        d_hi = min_pos_q - kv_base_a + Int32(1)
                                        d_lo = d_hi - Int32(128)
                                        hi_slot = Int32(0)
                                        lo_slot = Int32(1)
                                        need_hi = Int32(1)
                                        if slot0_d_w11 == d_hi:
                                            hi_slot = Int32(0)
                                            lo_slot = Int32(3) - prev_hi_w11 - hi_slot
                                            need_hi = Int32(0)
                                        elif slot1_d_w11 == d_hi:
                                            hi_slot = Int32(1)
                                            lo_slot = Int32(3) - prev_hi_w11 - hi_slot
                                            need_hi = Int32(0)
                                        elif slot2_d_w11 == d_hi:
                                            hi_slot = Int32(2)
                                            lo_slot = Int32(3) - prev_hi_w11 - hi_slot
                                            need_hi = Int32(0)
                                        else:
                                            slot2_d_w11 = Int32(-999999)
                                        prev_hi_w11 = hi_slot
                                        if hi_slot == Int32(0):
                                            slot0_d_w11 = d_hi
                                        elif hi_slot == Int32(1):
                                            slot1_d_w11 = d_hi
                                        else:
                                            slot2_d_w11 = d_hi
                                        if lo_slot == Int32(0):
                                            slot0_d_w11 = d_lo
                                        elif lo_slot == Int32(1):
                                            slot1_d_w11 = d_lo
                                        else:
                                            slot2_d_w11 = d_lo
                                        if need_hi != Int32(0) and (d_hi < Int32(self.rel_extent)) and ((d_hi + Int32(127)) >= Int32(0)):
                                            mRP_off = cute.domain_offset((d_hi, 0), mRelProjT)
                                            gRP = cute.local_tile(mRP_off, (128, D_REL), (0, 0))
                                            tRPs, tRPg = cpasync.tma_partition(
                                                tma_RP, 0, cute.make_layout(1),
                                                cute.group_modes(sRP_t[None, None, None, srp_p.index], 0, 3),
                                                cute.group_modes(thr_rel.partition_B(gRP), 0, 3),
                                            )
                                            prp.producer_acquire(srp_p)
                                            cute.copy(tma_RP, tRPg, tRPs, tma_bar_ptr=prp.producer_get_barrier(srp_p), cache_policy=Int64(_EVICT_LAST))
                                            srp_p.advance()
                                        if (d_lo < Int32(self.rel_extent)) and ((d_lo + Int32(127)) >= Int32(0)):
                                            mRP_off = cute.domain_offset((d_lo, 0), mRelProjT)
                                            gRP = cute.local_tile(mRP_off, (128, D_REL), (0, 0))
                                            tRPs, tRPg = cpasync.tma_partition(
                                                tma_RP, 0, cute.make_layout(1),
                                                cute.group_modes(sRP_t[None, None, None, srp_p.index], 0, 3),
                                                cute.group_modes(thr_rel.partition_B(gRP), 0, 3),
                                            )
                                            prp.producer_acquire(srp_p)
                                            cute.copy(tma_RP, tRPg, tRPs, tma_bar_ptr=prp.producer_get_barrier(srp_p), cache_policy=Int64(_EVICT_LAST))
                                            srp_p.advance()


    # ========================================================================
    # Kernel 4: SM100 CuTe 4-WG (512T) q_stage=2 BN=128 Staggered Full Prefill
    # ========================================================================

    class Inkling2PrefillDualQSm100:
        """SM100 4-WG (512T) ``q_stage=2, BN=128`` 180-deg staggered ``tcgen05`` Full Prefill.

        Compile-time specialized for non-local (Full) materialized and on-the-fly attention
        layers where ``>94%`` of KV tiles lie outside ``rel_extent=1024``: processes ``256``
        Q-rows per CTA (``Q0`` + ``Q1``, ``128`` rows each) with two 180-degree staggered
        Softmax warpgroups (merged WG0+WG1 code path for minimal L1 I-cache footprint),
        direct ``LDG.128`` ``mRel`` (materialized) or ``tcgen05.mma(128, 128, 16)`` +
        pure-register 3-fence TMEM drain + 4-stage barrel shift (OTF) on the ``<= 9``
        relative-bias KV pairs, and a zero-``mScratch`` hybrid RF + XOR-swizzled SMEM
        ``O -> G`` ascending region fold.

        TMEM map (512 cols allocated, 512 cols used):
          * Cols ``0..127``:   ``S0`` (128x128 FP32) overlaid with ``P0_a`` (``0..31``) + ``P0_b`` (``32..63``)
          * Cols ``128..255``: ``S1`` (128x128 FP32) overlaid with ``P1_a`` (``128..159``) + ``P1_b`` (``160..191``)
          * Cols ``256..383``: ``O0`` (128x128 FP32 active region accumulator for ``Q0``)
          * Cols ``384..511``: ``O1`` (128x128 FP32 active region accumulator for ``Q1``)
          * On OTF rel pairs, idle ``tS1`` serves as scratchpad for ``Q0`` rel chunks and
            idle ``tS0`` serves as scratchpad for ``Q1`` rel chunks (zero extra TMEM).

        SMEM map (``<= 226.4 KiB <= 227 KiB``):
          * ``sQ`` (2x32=64 KiB) + ``sK_128`` (1x32=32 KiB) + ``sV_64`` (2x16=32 KiB)
            + OTF ``sR`` (2x4=8 KiB) + ``sRP`` (4 KiB) + ``sG0`` (32 KiB) + ``sG1`` (48 KiB)
            + control/stats (``~6.4 KiB``).

        Warpgroups (512T, ``168 + 168 + 128 + 40 = 504 <= 512`` regs/WG -> guaranteed 0 spills):
          * WG0/WG1 (Warps 0..7, 168 regs): Merged Softmax + materialized ``LDG.128`` or OTF TMEM rel.
          * WG2 (Warps 8..11, 128 regs):    Rescale + RF/SMEM ``O->G`` fold (``64+32`` RF + ``64+96`` SMEM) + epilogue.
          * WG3 (Warps 12..15, 40 regs):    W12 ``QK0->PV1->[Rel0]->QK1->PV0->[Rel1]``, W13 TMA Q+K, W14 TMA V, W15 TMA R+RP.
        """

        def __init__(
            self,
            *,
            gqa: int = _DEFAULT_GQA,
            region_size: int = R_GLOBAL,
            is_local: bool = False,
            is_paged: bool = False,
            page_size: int = 1,
            has_gate: bool = True,
            store_lse: bool = False,
            store_osink: bool = False,
            use_otf_rel: bool = False,
            k_stages: int = 1,
            v_stages: int = 2,
            window_size: int = W_SWA,
            rel_extent: int = REL_EXTENT,
            evict_kv: bool = False,
            reg_sm: int = 168,
            reg_corr: int = 136,
            reg_other: int = 40,
        ) -> None:
            if not (1 <= gqa <= 8):
                raise ValueError(f"Inkling2PrefillDualQSm100 requires 1 <= gqa <= 8, got {gqa}")
            if region_size <= 0 or (region_size % KV_TILE) != 0:
                raise ValueError(f"region_size must be a positive multiple of {KV_TILE}, got {region_size}")
            if is_paged and page_size not in _SUPPORTED_PAGE_SIZES:
                raise ValueError(f"Unsupported paged page_size={page_size}")
            self.gqa = int(gqa)
            self.region_size = int(region_size)
            self.is_local = bool(is_local)
            self.is_paged = bool(is_paged)
            self.page_size = int(page_size) if is_paged else 1
            self.n_sub = KV_TILE // self.page_size if (is_paged and self.page_size < KV_TILE) else 1
            self.tiles_per_page = self.page_size // KV_TILE if (is_paged and self.page_size > KV_TILE) else 1
            self.page_tile_shift = self.tiles_per_page.bit_length() - 1
            self.page_tile_mask = self.tiles_per_page - 1
            self.has_gate = bool(has_gate)
            self.store_lse = bool(store_lse)
            self.store_osink = bool(store_osink and has_gate)
            self.use_otf_rel = bool(use_otf_rel)
            self.k_stages = int(k_stages)
            self.v_stages = max(2, int(v_stages))
            self.window_size = int(window_size)
            self.rel_extent = int(rel_extent)
            self.evict_kv = bool(evict_kv)
            self.reg_sm = int(reg_sm)
            self.reg_corr = int(reg_corr)
            self.reg_other = int(reg_other)
            self.ss: Any = None

        @cute.jit
        def __call__(
            self,
            mQ_raw: cute.Tensor,
            mK_raw: cute.Tensor,
            mV_raw: cute.Tensor,
            mRel: cute.Tensor,
            mRelProjT: cute.Tensor,
            mSinks: cute.Tensor,
            mGate: cute.Tensor,
            mOut: cute.Tensor,
            mLse: cute.Tensor,
            mOSink: cute.Tensor,
            mCuQ: cute.Tensor,
            mCuK: cute.Tensor,
            mTable: cute.Tensor,
            inv_scale: Float32,
            scale_log2: Float32,
            B: Int32,
            HQ: Int32,
            num_m_blocks: Int32,
            stream: cuda.CUstream,
        ):
            mma_qk = bh.make_trivial_tiled_mma(
                BFloat16,
                BFloat16,
                cute.nvgpu.OperandMajorMode.K,
                cute.nvgpu.OperandMajorMode.K,
                Float32,
                tcgen05.CtaGroup.ONE,
                (_PREFILL_BM, 128),
            )
            mma_qk64 = bh.make_trivial_tiled_mma(
                BFloat16,
                BFloat16,
                cute.nvgpu.OperandMajorMode.K,
                cute.nvgpu.OperandMajorMode.K,
                Float32,
                tcgen05.CtaGroup.ONE,
                (_PREFILL_BM, KV_TILE),
            )
            mma_pv = bh.make_trivial_tiled_mma(
                BFloat16,
                BFloat16,
                cute.nvgpu.OperandMajorMode.K,
                cute.nvgpu.OperandMajorMode.MN,
                Float32,
                tcgen05.CtaGroup.ONE,
                (_PREFILL_BM, _HEAD_DIM),
                tcgen05.OperandSource.TMEM,
            )
            tiler_qk = (_PREFILL_BM, 128, _HEAD_DIM)
            tiler_pv = (_PREFILL_BM, _HEAD_DIM, KV_TILE)
            tiler_rel = (_PREFILL_BM, 128, D_REL)

            sQ_layout = bh.make_smem_layout_a(mma_qk, tiler_qk, BFloat16, 2)
            sK_layout = bh.make_smem_layout_b(mma_qk, tiler_qk, BFloat16, self.k_stages)
            sV_layout = bh.make_smem_layout_b(mma_pv, tiler_pv, BFloat16, self.v_stages)
            tP_layout = bh.make_smem_layout_a(mma_pv, tiler_pv, BFloat16, 1)
            sR_layout = bh.make_smem_layout_a(mma_qk, tiler_rel, BFloat16, 2)
            sRP_layout = bh.make_smem_layout_b(mma_qk, tiler_rel, BFloat16, 1)

            tma_op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
            mQ = cute.make_tensor(
                mQ_raw.iterator,
                cute.make_layout(
                    (mQ_raw.shape[0], _HEAD_DIM, HQ),
                    stride=(mQ_raw.stride[0], 1, mQ_raw.stride[1]),
                ),
            )
            tma_Q, mQ_tma = cute.nvgpu.make_tiled_tma_atom_A(
                tma_op, mQ, cute.select(sQ_layout, mode=[0, 1, 2]), tiler_qk, mma_qk, (1, 1, 1, 1)
            )

            if const_expr(not self.is_paged):
                mK_3d = cute.make_tensor(
                    mK_raw.iterator,
                    cute.make_layout(
                        (mK_raw.shape[0], 64, 2, mK_raw.shape[1]),
                        stride=(mK_raw.stride[0], 1, 64, mK_raw.stride[1]),
                    ),
                )
                sK_half_l = cute.make_composed_layout(
                    sK_layout.inner, 0, cute.make_layout((64, 64, 2), stride=(64, 1, 8192))
                )
                tma_K, mK_tma = cpasync.make_tiled_tma_atom(tma_op, mK_3d, sK_half_l, (64, 64, 2))
                mV = cute.make_tensor(
                    mV_raw.iterator,
                    cute.make_layout(
                        (_HEAD_DIM, mV_raw.shape[0], mV_raw.shape[1]),
                        stride=(1, mV_raw.stride[0], mV_raw.stride[1]),
                    ),
                )
                tma_V, mV_tma = cute.nvgpu.make_tiled_tma_atom_B(
                    tma_op, mV, cute.select(sV_layout, mode=[0, 1, 2]), tiler_pv, mma_pv, (1, 1, 1, 1)
                )
            else:
                num_blocks = mK_raw.shape[0]
                hkv = mK_raw.shape[2]
                sk_blk, sk_tok, sk_h = mK_raw.stride[0], mK_raw.stride[1], mK_raw.stride[2]
                sv_blk, sv_tok, sv_h = mV_raw.stride[0], mV_raw.stride[1], mV_raw.stride[2]
                if const_expr(self.page_size >= KV_TILE):
                    mK_5d = cute.make_tensor(
                        mK_raw.iterator,
                        cute.make_layout(
                            (self.page_size, 64, 2, hkv, num_blocks),
                            stride=(sk_tok, 1, 64, sk_h, sk_blk),
                        ),
                    )
                    sK_half_l = cute.make_composed_layout(
                        sK_layout.inner, 0, cute.make_layout((64, 64, 2), stride=(64, 1, 8192))
                    )
                    tma_K, mK_tma = cpasync.make_tiled_tma_atom(tma_op, mK_5d, sK_half_l, (64, 64, 2))
                    if const_expr(self.page_size == 64):
                        mV = cute.make_tensor(
                            mV_raw.iterator,
                            cute.make_layout((_HEAD_DIM, 64, hkv, num_blocks), stride=(1, sv_tok, sv_h, sv_blk)),
                        )
                    else:
                        mV = cute.make_tensor(
                            mV_raw.iterator,
                            cute.make_layout(
                                (_HEAD_DIM, 64, self.tiles_per_page, hkv, num_blocks),
                                stride=(1, sv_tok, sv_tok * 64, sv_h, sv_blk),
                            ),
                        )
                    tma_V, mV_tma = cute.nvgpu.make_tiled_tma_atom_B(
                        tma_op, mV, cute.select(sV_layout, mode=[0, 1, 2]), tiler_pv, mma_pv, (1, 1, 1, 1)
                    )
                else:
                    mK_3d = cute.make_tensor(
                        mK_raw.iterator,
                        cute.make_layout(
                            (self.page_size, 64, 2, hkv, num_blocks),
                            stride=(sk_tok, 1, 64, sk_h, sk_blk),
                        ),
                    )
                    mV_3d = cute.make_tensor(
                        mV_raw.iterator,
                        cute.make_layout(
                            (64, self.page_size, 2, hkv, num_blocks),
                            stride=(1, sv_tok, 64, sv_h, sv_blk),
                        ),
                    )
                    sK_page_l = cute.make_composed_layout(
                        sK_layout.inner, 0, cute.make_layout((self.page_size, 64, 2), stride=(64, 1, 8192))
                    )
                    sV_page_l = cute.make_composed_layout(
                        sV_layout.inner, 0, cute.make_layout((64, self.page_size, 2), stride=(1, 64, 4096))
                    )
                    tma_K, mK_tma = cpasync.make_tiled_tma_atom(
                        tma_op, mK_3d, sK_page_l, (self.page_size, 64, 2)
                    )
                    tma_V, mV_tma = cpasync.make_tiled_tma_atom(
                        tma_op, mV_3d, sV_page_l, (64, self.page_size, 2)
                    )

            if const_expr(self.use_otf_rel):
                mR_3d = cute.make_tensor(
                    mRel.iterator,
                    cute.make_layout(
                        (mRel.shape[0], D_REL, HQ),
                        stride=(mRel.stride[0], 1, mRel.stride[1]),
                    ),
                )
                tma_R, mRel_arg = cute.nvgpu.make_tiled_tma_atom_A(
                    tma_op, mR_3d, cute.select(sR_layout, mode=[0, 1, 2]), tiler_rel, mma_qk, (1, 1, 1, 1)
                )
                tma_RP, mRP_arg = cute.nvgpu.make_tiled_tma_atom_B(
                    tma_op, mRelProjT, cute.select(sRP_layout, mode=[0, 1, 2]), tiler_rel, mma_qk, (1, 1, 1, 1)
                )
            else:
                tma_R = tma_Q
                mRel_arg = mRel
                tma_RP = tma_Q
                mRP_arg = mRelProjT

            tx_q = _PREFILL_BM * _HEAD_DIM * 2
            tx_k_pair = 2 * KV_TILE * _HEAD_DIM * 2
            tx_v = KV_TILE * _HEAD_DIM * 2
            tx_r = _PREFILL_BM * D_REL * 2
            tx_rp = 128 * D_REL * 2
            r_smem_elems = cute.cosize(sR_layout) if self.use_otf_rel else 1
            rp_smem_elems = cute.cosize(sRP_layout) if self.use_otf_rel else 1

            @cute.struct
            class SS:
                sQ: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(sQ_layout)], 1024]
                sK: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(sK_layout)], 1024]
                sV: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(sV_layout)], 1024]
                sR: cute.struct.Align[cute.struct.MemRange[BFloat16, r_smem_elems], 1024]
                sRP: cute.struct.Align[cute.struct.MemRange[BFloat16, rp_smem_elems], 1024]
                sG0: cute.struct.Align[cute.struct.MemRange[Float32, _PREFILL_BM * 64], 128]
                sG1: cute.struct.Align[cute.struct.MemRange[Float32, _PREFILL_BM * 96], 128]
                sAlpha: cute.struct.Align[cute.struct.MemRange[Float32, 2 * 2 * _PREFILL_BM], 16]
                sStats: cute.struct.Align[cute.struct.MemRange[Float32, 2 * 2 * 2 * _PREFILL_BM], 16]
                sNeedRes: cute.struct.Align[cute.struct.MemRange[Int32, 2 * 2 * 4], 16]
                sCmd: cute.struct.Align[cute.struct.MemRange[Int32, 2], 16]
                sCmdArg: cute.struct.Align[cute.struct.MemRange[Int32, 2], 16]
                mq0: cute.struct.Align[cute.struct.MemRange[Int64, 2], 8]
                mq1: cute.struct.Align[cute.struct.MemRange[Int64, 2], 8]
                mk: cute.struct.Align[cute.struct.MemRange[Int64, self.k_stages * 2], 8]
                mv: cute.struct.Align[cute.struct.MemRange[Int64, self.v_stages * 2], 8]
                mr0: cute.struct.Align[cute.struct.MemRange[Int64, 2], 8]
                mr1: cute.struct.Align[cute.struct.MemRange[Int64, 2], 8]
                mrp: cute.struct.Align[cute.struct.MemRange[Int64, 2], 8]
                mrel: cute.struct.Align[cute.struct.MemRange[Int64, 4], 8]
                ms: cute.struct.Align[cute.struct.MemRange[Int64, 4], 8]
                mpa: cute.struct.Align[cute.struct.MemRange[Int64, 4], 8]
                mpb: cute.struct.Align[cute.struct.MemRange[Int64, 4], 8]
                mcmd: cute.struct.Align[cute.struct.MemRange[Int64, 4], 8]
                ta: cute.struct.Align[cute.struct.MemRange[Int32, 1], 16]

            self.ss = SS
            hkv_grid = HQ // Int32(self.gqa)
            self.kernel(
                mQ_tma,
                mK_tma,
                mV_tma,
                mRel_arg,
                mRP_arg,
                mSinks,
                mGate,
                mOut,
                mLse,
                mOSink,
                mCuQ,
                mCuK,
                mTable,
                tma_Q,
                tma_K,
                tma_V,
                tma_R,
                tma_RP,
                mma_qk,
                mma_qk64,
                mma_pv,
                sQ_layout,
                sK_layout,
                sV_layout,
                tP_layout,
                sR_layout,
                sRP_layout,
                tx_q,
                tx_k_pair,
                tx_v,
                tx_r,
                tx_rp,
                inv_scale,
                scale_log2,
                num_m_blocks,
            ).launch(
                grid=(B * num_m_blocks * Int32(self.gqa), hkv_grid, 1),
                block=(_PREFILL_DUALQ_THREADS, 1, 1),
                smem=SS.size_in_bytes(),
                stream=stream,
                min_blocks_per_mp=1,
            )

        @cute.jit
        def _compute_cta_meta(self, mCuQ, mCuK, num_m_blocks: Int32):
            bx_all, kv_h, _ = cute.arch.block_idx()
            mg = num_m_blocks * Int32(self.gqa)
            b = bx_all // mg
            bx = bx_all - b * mg
            m_rev = bx // Int32(self.gqa)
            g_off = bx - m_rev * Int32(self.gqa)
            m_block = num_m_blocks - Int32(1) - m_rev
            head_q = kv_h * Int32(self.gqa) + g_off

            q_start = mCuQ[b]
            q_len = mCuQ[b + Int32(1)] - q_start
            if const_expr(self.is_paged):
                kv_start = Int32(0)
                seqlen_k = mCuK[b]
            else:
                kv_start = mCuK[b]
                seqlen_k = mCuK[b + Int32(1)] - kv_start
            past = seqlen_k - q_len
            region_sz = Int32(self.region_size)

            q_local_0 = m_block * Int32(_PREFILL_DUALQ_CTA_BM)
            has_q = q_local_0 < q_len
            min_pos_q = past + q_local_0
            q_last = q_local_0 + Int32(_PREFILL_DUALQ_CTA_BM)
            q_last = q_last if q_last < q_len else q_len
            max_pos_q = past + q_last - Int32(1)
            has_keys = has_q and (seqlen_k > Int32(0)) and (max_pos_q >= Int32(0))
            r_start = Int32(0)
            if const_expr(self.is_local):
                lo_w = min_pos_q - Int32(self.window_size - 1)
                r_start = (lo_w if lo_w > Int32(0) else Int32(0)) // region_sz
            r_end = (max_pos_q if max_pos_q < seqlen_k - Int32(1) else seqlen_k - Int32(1)) // region_sz
            num_active = (
                (r_end - r_start + Int32(1))
                if (has_keys and r_end >= r_start)
                else Int32(0)
            )
            return (
                b, kv_h, m_block, head_q,
                q_start, q_len, kv_start, seqlen_k, past, region_sz,
                q_local_0, has_q, min_pos_q, max_pos_q, r_start, num_active,
            )

        @cute.jit
        def _wg_apply_rel_chunk(
            self,
            warp_grp: Int32,
            warp_in_wg: Int32,
            lane_sm: Int32,
            rel_tmem_base,
            tP32_l,
            tP16_l,
            thr_ld_rel32,
            thr_ld_rel16,
            rP_f32,
            rRelTmp,
            rP_u32,
            rRelHi,
            rRelHi_f32,
            rS,
            inv_s2,
        ):
            if (warp_in_wg >> Int32(1)) == warp_grp:
                base_col_w = (warp_in_wg & Int32(1)) * Int32(32)
                # 3-fence pipelined 96-col TMEM drain reusing rP_f32 + rRelTmp + rRelHi (0 extra regs!)
                tR_0 = cute.make_tensor(rel_tmem_base + base_col_w, tP32_l)
                tR_2 = cute.make_tensor(rel_tmem_base + base_col_w + Int32(32), tP16_l)
                tR_3 = cute.make_tensor(rel_tmem_base + base_col_w + Int32(48), tP16_l)
                tR_4 = cute.make_tensor(rel_tmem_base + base_col_w + Int32(64), tP16_l)
                tR_5 = cute.make_tensor(rel_tmem_base + base_col_w + Int32(80), tP16_l)
                cute.copy(thr_ld_rel32, thr_ld_rel32.partition_S(tR_0), rP_f32)
                cute.copy(thr_ld_rel16, thr_ld_rel16.partition_S(tR_2), rRelTmp)
                cute.arch.fence_view_async_tmem_load()
                for k in cutlass.range_constexpr(16):
                    rP_u32[k] = _pack_bf16x2(rP_f32[k * 2], rP_f32[k * 2 + 1])
                for k in cutlass.range_constexpr(8):
                    rP_u32[16 + k] = _pack_bf16x2(rRelTmp[k * 2], rRelTmp[k * 2 + 1])
                cute.copy(thr_ld_rel16, thr_ld_rel16.partition_S(tR_3), rRelTmp)
                cute.copy(thr_ld_rel16, thr_ld_rel16.partition_S(tR_4), rRelHi_f32)
                cute.arch.fence_view_async_tmem_load()
                for k in cutlass.range_constexpr(8):
                    rP_u32[24 + k] = _pack_bf16x2(rRelTmp[k * 2], rRelTmp[k * 2 + 1])
                for k in cutlass.range_constexpr(8):
                    rRelHi[k] = _pack_bf16x2(rRelHi_f32[k * 2], rRelHi_f32[k * 2 + 1])
                cute.copy(thr_ld_rel16, thr_ld_rel16.partition_S(tR_5), rRelTmp)
                cute.arch.fence_view_async_tmem_load()
                for k in cutlass.range_constexpr(8):
                    rRelHi[8 + k] = _pack_bf16x2(rRelTmp[k * 2], rRelTmp[k * 2 + 1])

                q1_b = (lane_sm & Int32(16)) != Int32(0)
                q0_b = (lane_sm & Int32(8)) != Int32(0)
                s2_r = (lane_sm & Int32(4)) != Int32(0)
                s1_r = (lane_sm & Int32(2)) != Int32(0)
                odd_r = (lane_sm & Int32(1)) != Int32(0)

                # 4-stage in-place logarithmic word barrel shift (w_off = lane_sm >> 1 in 0..15)
                for i in cutlass.range_constexpr(40):
                    v0 = Uint32(rP_u32[i]) if const_expr(i < 32) else Uint32(rRelHi[i - 32])
                    v1 = Uint32(rP_u32[i + 8]) if const_expr(i + 8 < 32) else Uint32(rRelHi[i + 8 - 32])
                    nv = v1 if q1_b else v0
                    if const_expr(i < 32):
                        rP_u32[i] = nv
                    else:
                        rRelHi[i - 32] = nv
                for i in cutlass.range_constexpr(36):
                    v0 = Uint32(rP_u32[i]) if const_expr(i < 32) else Uint32(rRelHi[i - 32])
                    v1 = Uint32(rP_u32[i + 4]) if const_expr(i + 4 < 32) else Uint32(rRelHi[i + 4 - 32])
                    nv = v1 if q0_b else v0
                    if const_expr(i < 32):
                        rP_u32[i] = nv
                    else:
                        rRelHi[i - 32] = nv
                for i in cutlass.range_constexpr(34):
                    v0 = Uint32(rP_u32[i]) if const_expr(i < 32) else Uint32(rRelHi[i - 32])
                    v1 = Uint32(rP_u32[i + 2]) if const_expr(i + 2 < 32) else Uint32(rRelHi[i + 2 - 32])
                    nv = v1 if s2_r else v0
                    if const_expr(i < 32):
                        rP_u32[i] = nv
                    else:
                        rRelHi[i - 32] = nv
                for i in cutlass.range_constexpr(33):
                    v0 = Uint32(rP_u32[i]) if const_expr(i < 32) else Uint32(rRelHi[i - 32])
                    v1 = Uint32(rP_u32[i + 1]) if const_expr(i + 1 < 32) else Uint32(rRelHi[i + 1 - 32])
                    nv = v1 if s1_r else v0
                    if const_expr(i < 32):
                        rP_u32[i] = nv
                    else:
                        rRelHi[i - 32] = nv

                for j in cutlass.range_constexpr(32):
                    u_cur = Uint32(rP_u32[j])
                    u_nxt = Uint32(rP_u32[j + 1]) if const_expr(j + 1 < 32) else Uint32(rRelHi[0])
                    w = Uint32((u_cur >> Uint32(16)) | (u_nxt << Uint32(16))) if odd_r else u_cur
                    lo, hi = _unpack_bf16x2(w)
                    c_even = 62 - j * 2
                    rS[c_even], rS[c_even + 1] = cute.arch.fma_packed_f32x2(
                        (hi, lo), inv_s2, (rS[c_even], rS[c_even + 1])
                    )

        @cute.jit
        def _run_softmax_wg(
            self,
            q_idx: Int32,
            local_c: Int32,
            tmem_ptr,
            mCuQ,
            mCuK,
            mRel,
            mRelProjT,
            mma_qk64,
            inv_scale: Float32,
            scale_log2: Float32,
            num_m_blocks: Int32,
            storage,
        ):
            (
                b, kv_h, m_block, head_q,
                q_start, q_len, kv_start, seqlen_k, past, region_sz,
                q_local_0, has_q, min_pos_q, max_pos_q, r_start, num_active,
            ) = self._compute_cta_meta(mCuQ, mCuK, num_m_blocks)

            if num_active > Int32(0):
                q_local_wg = q_local_0 + q_idx * Int32(_PREFILL_BM)
                q_local = q_local_wg + local_c
                q_valid = q_local < q_len
                tok_i64 = Int64(q_start + q_local) if q_valid else Int64(0)
                hq_i64 = Int64(head_q)
                pos_q = past + q_local
                min_pos_wg = past + q_local_wg
                q_last_wg = q_local_wg + Int32(_PREFILL_BM)
                q_last_wg = q_last_wg if q_last_wg < q_len else q_len
                max_pos_wg = past + q_last_wg - Int32(1)
                wg_has_q = q_local_wg < q_len
                warp_in_wg = local_c >> Int32(5)
                lane_sm = local_c & Int32(31)

                sAlpha = storage.sAlpha.get_tensor(
                    cute.make_layout((2, 2, _PREFILL_BM), stride=(2 * _PREFILL_BM, _PREFILL_BM, 1))
                )
                sStats = storage.sStats.get_tensor(
                    cute.make_layout((2, 2, 2, _PREFILL_BM), stride=(4 * _PREFILL_BM, 2 * _PREFILL_BM, _PREFILL_BM, 1))
                )
                sNeedRes = storage.sNeedRes.get_tensor(cute.make_layout((2, 2, 4), stride=(8, 4, 1)))

                rel_row_base = Int64(0)
                if const_expr(not self.use_otf_rel):
                    rel_row_base = (
                        mRel.iterator.toint()
                        + tok_i64 * Int64(mRel.stride[0]) * Int64(2)
                        + hq_i64 * Int64(mRel.stride[1]) * Int64(2)
                    )

                thr_qk64 = mma_qk64.get_slice(0)
                tS64_l = thr_qk64.make_fragment_C(thr_qk64.partition_shape_C((_PREFILL_BM, KV_TILE))).layout
                tS_probe = cute.make_tensor(tmem_ptr, tS64_l)[(None, None), 0, 0]
                ld_atom_s = cute.make_copy_atom(
                    tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(64)), Float32
                )
                thr_ld_s = tcgen05.make_tmem_copy(ld_atom_s, tS_probe).get_slice(local_c)
                tScS64 = thr_qk64.partition_C(cute.make_identity_tensor((_PREFILL_BM, KV_TILE)))[(None, None), 0, 0]
                s64_shape = thr_ld_s.partition_D(tScS64).shape

                tP32_l = cute.composition(tS_probe.layout, cute.make_layout((_PREFILL_BM, 32)))
                tP_probe = cute.make_tensor(tmem_ptr, tP32_l)
                st_atom_p = cute.make_copy_atom(
                    tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(32)), Float32
                )
                thr_st_p = tcgen05.make_tmem_copy(st_atom_p, tP_probe).get_slice(local_c)
                p32_shape = thr_st_p.partition_S(cute.make_identity_tensor((_PREFILL_BM, 32))).shape
                ld_atom_rel32 = cute.make_copy_atom(
                    tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(32)), Float32
                )
                thr_ld_rel32 = tcgen05.make_tmem_copy(ld_atom_rel32, tP_probe).get_slice(local_c)
                tP16_l = cute.composition(tS_probe.layout, cute.make_layout((_PREFILL_BM, 16)))
                tP16_probe = cute.make_tensor(tmem_ptr, tP16_l)
                ld_atom_rel16 = cute.make_copy_atom(
                    tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(16)), Float32
                )
                thr_ld_rel16 = tcgen05.make_tmem_copy(ld_atom_rel16, tP16_probe).get_slice(local_c)
                p16_shape = thr_ld_rel16.partition_D(
                    cute.composition(tScS64, cute.make_layout((_PREFILL_BM, 16)))
                ).shape

                rS = cute.make_rmem_tensor(s64_shape, Float32)
                rP_f32 = cute.make_rmem_tensor(p32_shape, Float32)
                rP_u32 = cute.make_tensor(cute.recast_ptr(rP_f32.iterator, dtype=Uint32), (32,))
                rRelTmp = cute.make_rmem_tensor(p16_shape, Float32)
                rRelHi_f32 = cute.make_rmem_tensor(p16_shape, Float32)
                rRelHi = cute.make_tensor(cute.recast_ptr(rRelHi_f32.iterator, dtype=Uint32), (16,))

                s_base = tmem_ptr + q_idx * Int32(128)
                q_off2 = q_idx * Int32(2)
                # Pack 4 phase bits: bit0=s_ph(0), bit1=pa_ph(1), bit2=pb_ph(1), bit3=rel_ph(0) -> init 0b0110 = 6
                ph_bits = Int32(6)

                inv_s2 = (inv_scale, inv_scale)
                sl2_2 = (scale_log2, scale_log2)
                s2_b = False
                s1_b = False
                odd_b = False
                if const_expr(not self.use_otf_rel):
                    u_box = (pos_q - Int32(63)) & Int32(7)
                    s2_b = (u_box & Int32(4)) != Int32(0)
                    s1_b = (u_box & Int32(2)) != Int32(0)
                    odd_b = (u_box & Int32(1)) != Int32(0)
                sbuf = Int32(0)

                for slot in cutlass.range(0, num_active, unroll=1):
                    r_idx = r_start + slot
                    begin = r_idx * region_sz
                    end_r = begin + region_sz
                    end = seqlen_k if seqlen_k < (max_pos_q + Int32(1)) else (max_pos_q + Int32(1))
                    end = end if end < end_r else end_r
                    low_k = begin
                    if const_expr(self.is_local):
                        lo_w2 = min_pos_q - Int32(self.window_size - 1)
                        if lo_w2 > low_k:
                            low_k = lo_w2
                    first_tile = low_k >> Int32(6)
                    last_tile = (end - Int32(1)) >> Int32(6)
                    n_tiles = last_tile - first_tile + Int32(1)

                    m_r = Float32(-float("inf"))
                    l_r = Float32(0.0)

                    for t_p in cutlass.range(0, n_tiles, 2, unroll=1):
                        tile_a = first_tile + t_p
                        has_b = (t_p + Int32(1)) < n_tiles
                        n_ab = Int32(2) if has_b else Int32(1)

                        cute.arch.mbarrier_wait(storage.ms.data_ptr() + q_off2, ph_bits & Int32(1))

                        for ab_i in cutlass.range(0, n_ab, unroll=1):
                            tile = tile_a + ab_i
                            kv_base = tile * Int32(64)
                            is_r_start = tile == first_tile
                            is_r_end = tile == last_tile
                            release_ps_now = (ab_i + Int32(1)) == n_ab
                            has_rel_tile = (
                                wg_has_q
                                and (kv_base <= max_pos_wg)
                                and ((kv_base + Int32(63)) >= (min_pos_wg - Int32(self.rel_extent - 1)))
                            )

                            tS_h = cute.make_tensor(s_base + ab_i * Int32(64), tS64_l)[(None, None), 0, 0]
                            cute.copy(thr_ld_s, thr_ld_s.partition_S(tS_h), rS)
                            cute.arch.fence_view_async_tmem_load()

                            need_mask = (
                                (not q_valid)
                                or (kv_base + Int32(63) > pos_q)
                                or (kv_base + Int32(64) > seqlen_k)
                            )
                            if const_expr(self.is_local):
                                need_mask = need_mask or (kv_base < (pos_q - Int32(self.window_size - 1)))

                            if has_rel_tile or need_mask:
                                if has_rel_tile:
                                    if const_expr(not self.use_otf_rel):
                                        d_min = pos_q - (kv_base + Int32(63))
                                        d_aln = d_min & ~Int32(7)
                                        c0, c1, c2, c3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                                        if q_valid and (d_aln >= Int32(0)) and (d_aln < Int32(self.rel_extent)):
                                            c0, c1, c2, c3 = ld_global_v4_u32(
                                                rel_row_base + Int64(d_aln) * Int64(2)
                                            )
                                        for blk in cutlass.range_constexpr(8):
                                            d_n = d_aln + Int32((blk + 1) * 8)
                                            n0, n1, n2, n3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                                            if q_valid and (d_n >= Int32(0)) and (d_n < Int32(self.rel_extent)):
                                                n0, n1, n2, n3 = ld_global_v4_u32(
                                                    rel_row_base + Int64(d_n) * Int64(2)
                                                )
                                            bt0 = c2 if s2_b else c0
                                            bt1 = c3 if s2_b else c1
                                            bt2 = n0 if s2_b else c2
                                            bt3 = n1 if s2_b else c3
                                            bt4 = n2 if s2_b else n0
                                            bt5 = n3 if s2_b else n1
                                            a0 = bt1 if s1_b else bt0
                                            a1 = bt2 if s1_b else bt1
                                            a2 = bt3 if s1_b else bt2
                                            a3 = bt4 if s1_b else bt3
                                            a4 = bt5 if s1_b else bt4
                                            w0 = ((a0 >> Uint32(16)) | (a1 << Uint32(16))) if odd_b else a0
                                            w1 = ((a1 >> Uint32(16)) | (a2 << Uint32(16))) if odd_b else a1
                                            w2 = ((a2 >> Uint32(16)) | (a3 << Uint32(16))) if odd_b else a2
                                            w3 = ((a3 >> Uint32(16)) | (a4 << Uint32(16))) if odd_b else a3
                                            base_col = 64 - (blk + 1) * 8
                                            lo0, hi0 = _unpack_bf16x2(w0)
                                            rS[base_col + 6], rS[base_col + 7] = cute.arch.fma_packed_f32x2(
                                                (hi0, lo0), inv_s2, (rS[base_col + 6], rS[base_col + 7])
                                            )
                                            lo1, hi1 = _unpack_bf16x2(w1)
                                            rS[base_col + 4], rS[base_col + 5] = cute.arch.fma_packed_f32x2(
                                                (hi1, lo1), inv_s2, (rS[base_col + 4], rS[base_col + 5])
                                            )
                                            lo2, hi2 = _unpack_bf16x2(w2)
                                            rS[base_col + 2], rS[base_col + 3] = cute.arch.fma_packed_f32x2(
                                                (hi2, lo2), inv_s2, (rS[base_col + 2], rS[base_col + 3])
                                            )
                                            lo3, hi3 = _unpack_bf16x2(w3)
                                            rS[base_col + 0], rS[base_col + 1] = cute.arch.fma_packed_f32x2(
                                                (hi3, lo3), inv_s2, (rS[base_col + 0], rS[base_col + 1])
                                            )
                                            c0, c1, c2, c3 = n0, n1, n2, n3
                                    else:
                                        d_t = min_pos_wg - kv_base
                                        d_a = d_t - Int32(63)
                                        d_b = d_t + Int32(1)
                                        valid_a = (d_a < Int32(self.rel_extent)) and ((d_a + Int32(126)) >= Int32(0))
                                        valid_b = (d_b < Int32(self.rel_extent)) and ((d_b + Int32(126)) >= Int32(0))
                                        rel_tmem_base = tmem_ptr + (Int32(1) - q_idx) * Int32(128)
                                        for grp in cutlass.range(0, 2, unroll=1):
                                            do_g = valid_a if grp == Int32(0) else valid_b
                                            if do_g:
                                                cute.arch.mbarrier_wait(
                                                    storage.mrel.data_ptr() + q_off2, (ph_bits >> Int32(3)) & Int32(1)
                                                )
                                                self._wg_apply_rel_chunk(
                                                    grp, warp_in_wg, lane_sm, rel_tmem_base,
                                                    tP32_l, tP16_l, thr_ld_rel32, thr_ld_rel16,
                                                    rP_f32, rRelTmp, rP_u32, rRelHi, rRelHi_f32,
                                                    rS, inv_s2,
                                                )
                                                cute.arch.mbarrier_arrive(storage.mrel.data_ptr() + q_off2 + Int32(1))
                                                ph_bits = ph_bits ^ Int32(8)
                                if need_mask:
                                    for c_i in cutlass.range(64, unroll_full=True):
                                        k_pos = kv_base + Int32(c_i)
                                        dist = pos_q - k_pos
                                        vis = q_valid and (k_pos < seqlen_k) and (dist >= Int32(0))
                                        if const_expr(self.is_local):
                                            vis = vis and (dist < Int32(self.window_size))
                                        if not vis:
                                            rS[c_i] = Float32(-float("inf"))
                            m_tile = _inkling2_fmax64(rS)

                            m_new = m_tile if is_r_start else cute.arch.fmax(m_r, m_tile)
                            m_safe = Float32(0.0) if m_new == Float32(-float("inf")) else m_new
                            alpha = Float32(0.0)
                            m_use = m_safe
                            if not is_r_start:
                                change = _mul_rn(_sub_rn(m_r, m_safe), scale_log2)
                                if change >= Float32(LAZY_RESCALE_LOG2):
                                    m_use = m_r
                                    m_new = m_r
                                    alpha = Float32(1.0)
                                else:
                                    alpha = _ex2_ftz(change)

                            neg_ms = _sub_rn(Float32(0.0), _mul_rn(m_use, scale_log2))
                            nms_2 = (neg_ms, neg_ms)
                            oct_s = cute.make_rmem_tensor((8,), Float32)
                            for b8 in cutlass.range_constexpr(8):
                                c0 = b8 * 8
                                x0, x1 = cute.arch.fma_packed_f32x2((rS[c0 + 0], rS[c0 + 1]), sl2_2, nms_2)
                                x2, x3 = cute.arch.fma_packed_f32x2((rS[c0 + 2], rS[c0 + 3]), sl2_2, nms_2)
                                x4, x5 = cute.arch.fma_packed_f32x2((rS[c0 + 4], rS[c0 + 5]), sl2_2, nms_2)
                                x6, x7 = cute.arch.fma_packed_f32x2((rS[c0 + 6], rS[c0 + 7]), sl2_2, nms_2)
                                e0 = _ex2_ftz(x0)
                                e1 = _ex2_ftz(x1)
                                rP_u32[b8 * 4 + 0] = _pack_bf16x2(e0, e1)
                                e2 = _ex2_ftz(x2)
                                e3 = _ex2_ftz(x3)
                                rP_u32[b8 * 4 + 1] = _pack_bf16x2(e2, e3)
                                e4 = _ex2_ftz(x4)
                                e5 = _ex2_ftz(x5)
                                rP_u32[b8 * 4 + 2] = _pack_bf16x2(e4, e5)
                                e6 = _ex2_ftz(x6)
                                e7 = _ex2_ftz(x7)
                                rP_u32[b8 * 4 + 3] = _pack_bf16x2(e6, e7)
                                oct_s[b8] = _inkling2_sum8_tree(e0, e1, e2, e3, e4, e5, e6, e7)

                            s01, s23 = cute.arch.add_packed_f32x2((oct_s[0], oct_s[2]), (oct_s[1], oct_s[3]))
                            s45, s67 = cute.arch.add_packed_f32x2((oct_s[4], oct_s[6]), (oct_s[5], oct_s[7]))
                            s03, s47 = cute.arch.add_packed_f32x2((s01, s45), (s23, s67))
                            tile_sum = _add_rn(s03, s47)
                            l_r = tile_sum if is_r_start else _fma_rn(l_r, alpha, tile_sum)
                            m_r = m_new

                            alpha_eff = (
                                Float32(1.0)
                                if (is_r_start or (not q_valid) or (m_r == Float32(-float("inf"))))
                                else alpha
                            )
                            need_res_w = Int32(1) if cute.arch.vote_any_sync(alpha_eff != Float32(1.0)) else Int32(0)
                            if lane_sm == Int32(0):
                                sNeedRes[q_idx, ab_i, warp_in_wg] = need_res_w
                            if not is_r_start:
                                sAlpha[q_idx, ab_i, local_c] = alpha_eff
                            if is_r_end:
                                sStats[q_idx, sbuf, 0, local_c] = m_r
                                sStats[q_idx, sbuf, 1, local_c] = l_r
                                sbuf = Int32(1) - sbuf

                            tP_h = cute.make_tensor(s_base + ab_i * Int32(32), tP32_l)
                            if ab_i == Int32(0):
                                cute.arch.mbarrier_wait(
                                    storage.mpa.data_ptr() + q_off2 + Int32(1), (ph_bits >> Int32(1)) & Int32(1)
                                )
                            else:
                                cute.arch.mbarrier_wait(
                                    storage.mpb.data_ptr() + q_off2 + Int32(1), (ph_bits >> Int32(2)) & Int32(1)
                                )
                            cute.copy(thr_st_p, rP_f32, thr_st_p.partition_D(tP_h))
                            cute.arch.fence_view_async_tmem_store()
                            if release_ps_now:
                                cute.arch.mbarrier_arrive(storage.ms.data_ptr() + q_off2 + Int32(1))
                                ph_bits = ph_bits ^ Int32(1)
                            if ab_i == Int32(0):
                                cute.arch.mbarrier_arrive(storage.mpa.data_ptr() + q_off2)
                                ph_bits = ph_bits ^ Int32(2)
                            else:
                                cute.arch.mbarrier_arrive(storage.mpb.data_ptr() + q_off2)
                                ph_bits = ph_bits ^ Int32(4)

        @cute.jit
        def _wg2_emit_epilogue(
            self,
            q_idx: cutlass.Constexpr[int],
            rf_cols: cutlass.Constexpr[int],
            local_c: Int32,
            warp_in_wg: Int32,
            q_start: Int32,
            q_len: Int32,
            q_local_0: Int32,
            head_q: Int32,
            num_active: Int32,
            m_tot: Float32,
            l_tot: Float32,
            rG,
            sG_base: Uint32,
            sEpi0_base: Uint32,
            mSinks,
            mGate,
            mOut,
            mLse,
            mOSink,
        ):
            q_local_wg = q_local_0 + Int32(q_idx * _PREFILL_BM)
            has_q_wg = q_local_wg < q_len
            q_local = q_local_wg + local_c
            q_valid = q_local < q_len
            tok_i64 = Int64(q_start + q_local) if q_valid else Int64(0)
            hq_i64 = Int64(head_q)
            g_base = mGate.iterator.toint()
            sg0_b = Int64(mGate.stride[0]) * Int64(2)
            sg1_b = Int64(mGate.stride[1]) * Int64(2)
            o_base = mOut.iterator.toint()
            so0_b = Int64(mOut.stride[0]) * Int64(2)
            so1_b = Int64(mOut.stride[1]) * Int64(2)
            os_base = mOSink.iterator.toint()
            sos0_b = Int64(mOSink.stride[0]) * Int64(2)
            sos1_b = Int64(mOSink.stride[1]) * Int64(2)

            if num_active > Int32(0) and has_q_wg:
                empty_tot = l_tot <= Float32(0.0)
                inv_l = Float32(0.0) if empty_tot else _rcp_rn(l_tot)
                lse_log2 = Float32(-float("inf")) if empty_tot else _add_rn(m_tot, _lg2_ftz(l_tot))
                lse_nat = Float32(-float("inf")) if empty_tot else _mul_rn(lse_log2, Float32(LN2))
                sink_sig = Float32(0.0)
                if q_valid:
                    sink_f = mSinks[tok_i64, hq_i64].to(Float32)
                    sink_sig = (
                        Float32(0.0)
                        if empty_tot
                        else _inkling2_sigmoid_exact(_sub_rn(lse_nat, sink_f))
                    )
                    if const_expr(self.store_lse):
                        mLse[tok_i64, hq_i64] = lse_nat

                lane_g = local_c & Int32(31)
                m_base_g = warp_in_wg * Int32(32)
                row_in_4 = lane_g >> Int32(3)
                col8 = lane_g & Int32(7)
                col8_b = Int64(col8 * 16)
                sEpi1_base = sEpi0_base + Uint32(_PREFILL_BM * _PREFILL_EPI_ROW_BYTES)
                inv_l2 = (inv_l, inv_l)
                sink_s2 = (sink_sig, sink_sig)
                row_s0 = sEpi0_base + Uint32(local_c * _PREFILL_EPI_ROW_BYTES)
                row_s1 = sEpi1_base + Uint32(local_c * _PREFILL_EPI_ROW_BYTES)
                smem_cols_c = 128 - rf_cols
                row_sg = sG_base + Uint32(local_c * (smem_cols_c * 4))
                swz_r = local_c & Int32(7)

                for half_i in cutlass.range_constexpr(2):
                    d_half_b = Int64(half_i) * Int64(128)
                    if const_expr(self.has_gate):
                        g_head_off = hq_i64 * sg1_b + d_half_b + col8_b
                        for r_blk in cutlass.range(0, 32, 4, unroll=1):
                            m_r = m_base_g + r_blk + row_in_4
                            q_r = q_local_wg + m_r
                            if q_r < q_len:
                                g_addr = g_base + Int64(q_start + q_r) * sg0_b + g_head_off
                                gw0, gw1, gw2, gw3 = ld_global_v4_u32(g_addr)
                                s_addr = sEpi0_base + Uint32(m_r * _PREFILL_EPI_ROW_BYTES + col8 * 16)
                                st_shared_v4_u32(s_addr, gw0, gw1, gw2, gw3)
                        cute.arch.sync_warp()

                    if q_valid:
                        for blk in cutlass.range_constexpr(8):
                            col0 = half_i * 64 + blk * 8
                            off_b = Uint32(blk * 16)
                            if const_expr(col0 < rf_cols):
                                g0, g1, g2, g3 = rG[col0 + 0], rG[col0 + 1], rG[col0 + 2], rG[col0 + 3]
                                g4, g5, g6, g7 = rG[col0 + 4], rG[col0 + 5], rG[col0 + 6], rG[col0 + 7]
                            else:
                                ch0 = (col0 - rf_cols) // 4
                                ch1 = ch0 + 1
                                g0, g1, g2, g3 = ld_shared_v4_f32(row_sg + Uint32((Int32(ch0) ^ swz_r) * Int32(16)))
                                g4, g5, g6, g7 = ld_shared_v4_f32(row_sg + Uint32((Int32(ch1) ^ swz_r) * Int32(16)))
                            o0, o1 = cute.arch.mul_packed_f32x2((g0, g1), inv_l2)
                            o2, o3 = cute.arch.mul_packed_f32x2((g2, g3), inv_l2)
                            o4, o5 = cute.arch.mul_packed_f32x2((g4, g5), inv_l2)
                            o6, o7 = cute.arch.mul_packed_f32x2((g6, g7), inv_l2)
                            if const_expr(self.store_osink):
                                os0, os1 = cute.arch.mul_packed_f32x2((o0, o1), sink_s2)
                                os2, os3 = cute.arch.mul_packed_f32x2((o2, o3), sink_s2)
                                os4, os5 = cute.arch.mul_packed_f32x2((o4, o5), sink_s2)
                                os6, os7 = cute.arch.mul_packed_f32x2((o6, o7), sink_s2)
                                st_shared_v4_u32(
                                    row_s1 + off_b,
                                    _pack_bf16x2(os0, os1),
                                    _pack_bf16x2(os2, os3),
                                    _pack_bf16x2(os4, os5),
                                    _pack_bf16x2(os6, os7),
                                )
                            if const_expr(self.has_gate):
                                gw0, gw1, gw2, gw3 = ld_shared_v4_u32(row_s0 + off_b)
                                ga0, ga1 = _unpack_bf16x2(gw0)
                                ga2, ga3 = _unpack_bf16x2(gw1)
                                ga4, ga5 = _unpack_bf16x2(gw2)
                                ga6, ga7 = _unpack_bf16x2(gw3)
                                o0, o1 = cute.arch.mul_packed_f32x2(
                                    (o0, o1), (_inkling2_sigmoid_exact(ga0), _inkling2_sigmoid_exact(ga1))
                                )
                                o2, o3 = cute.arch.mul_packed_f32x2(
                                    (o2, o3), (_inkling2_sigmoid_exact(ga2), _inkling2_sigmoid_exact(ga3))
                                )
                                o4, o5 = cute.arch.mul_packed_f32x2(
                                    (o4, o5), (_inkling2_sigmoid_exact(ga4), _inkling2_sigmoid_exact(ga5))
                                )
                                o6, o7 = cute.arch.mul_packed_f32x2(
                                    (o6, o7), (_inkling2_sigmoid_exact(ga6), _inkling2_sigmoid_exact(ga7))
                                )
                            f0, f1 = cute.arch.mul_packed_f32x2((o0, o1), sink_s2)
                            f2, f3 = cute.arch.mul_packed_f32x2((o2, o3), sink_s2)
                            f4, f5 = cute.arch.mul_packed_f32x2((o4, o5), sink_s2)
                            f6, f7 = cute.arch.mul_packed_f32x2((o6, o7), sink_s2)
                            st_shared_v4_u32(
                                row_s0 + off_b,
                                _pack_bf16x2(f0, f1),
                                _pack_bf16x2(f2, f3),
                                _pack_bf16x2(f4, f5),
                                _pack_bf16x2(f6, f7),
                            )
                    cute.arch.sync_warp()

                    o_head_off = hq_i64 * so1_b + d_half_b + col8_b
                    os_head_off = hq_i64 * sos1_b + d_half_b + col8_b
                    for r_blk in cutlass.range(0, 32, 4, unroll=1):
                        m_r = m_base_g + r_blk + row_in_4
                        q_r = q_local_wg + m_r
                        if q_r < q_len:
                            tok_u = Int64(q_start + q_r)
                            s_off = Uint32(m_r * _PREFILL_EPI_ROW_BYTES + col8 * 16)
                            w0, w1, w2, w3 = ld_shared_v4_u32(sEpi0_base + s_off)
                            st_global_cs_v4_u32(o_base + tok_u * so0_b + o_head_off, w0, w1, w2, w3)
                            if const_expr(self.store_osink):
                                sw0, sw1, sw2, sw3 = ld_shared_v4_u32(sEpi1_base + s_off)
                                st_global_cs_v4_u32(os_base + tok_u * sos0_b + os_head_off, sw0, sw1, sw2, sw3)
                    cute.arch.sync_warp()
            elif has_q_wg and q_valid:
                if const_expr(self.store_lse):
                    mLse[tok_i64, hq_i64] = Float32(-float("inf"))
                z = Uint32(0)
                o_row = o_base + tok_i64 * so0_b + hq_i64 * so1_b
                os_row = os_base + tok_i64 * sos0_b + hq_i64 * sos1_b
                for blk in cutlass.range(0, 16, unroll=1):
                    off_b = Int64(blk) * Int64(16)
                    st_global_cs_v4_u32(o_row + off_b, z, z, z, z)
                    if const_expr(self.store_osink):
                        st_global_cs_v4_u32(os_row + off_b, z, z, z, z)

        @cute.jit
        def _w12_wait_v_and_zero_oob(self, tile: Int32, seqlen_k: Int32, lane: Int32, pv, svc, sV_flat):
            pv.consumer_wait(svc)
            v_slot = svc.index
            kv_base = tile * Int32(64)
            if kv_base + Int32(64) > seqlen_k:
                valid_rows = seqlen_k - kv_base
                if valid_rows < Int32(0):
                    valid_rows = Int32(0)
                for k_off in cutlass.range(valid_rows, 64, unroll=1):
                    for d_i in cutlass.range_constexpr(4):
                        d = lane + d_i * Int32(32)
                        sV_flat[d & Int32(63), k_off, d >> Int32(6), v_slot] = BFloat16(0.0)
                cute.arch.sync_warp()
                cute.arch.fence_proxy("async.shared", space="cta")
            return v_slot, svc

        @cute.jit
        def _w12_pv_step(
            self,
            q_idx: cutlass.Constexpr[int],
            ab_idx: cutlass.Constexpr[int],
            rstart: Int32,
            rend: Int32,
            freg: Int32,
            v_slot: Int32,
            lane: Int32,
            mma_pv,
            tO,
            tOrP,
            tOrV,
            sNeedRes,
            sCmd,
            sCmdArg,
            pp_ab,
            p_c,
            pcmd,
            cmd_p,
            o_busy: Int32,
            o_widx: Int32,
            o_wph: Int32,
            other_busy: Int32,
            other_widx: Int32,
            sbuf: Int32,
        ):
            pp_ab.consumer_wait(p_c)
            if o_busy != Int32(0):
                pcmd.sync_object_empty.wait(o_widx, o_wph)
                o_busy = Int32(0)
            if rstart == Int32(0):
                nr = (
                    sNeedRes[q_idx, ab_idx, 0]
                    | sNeedRes[q_idx, ab_idx, 1]
                    | sNeedRes[q_idx, ab_idx, 2]
                    | sNeedRes[q_idx, ab_idx, 3]
                )
                if nr != Int32(0):
                    pcmd.producer_acquire(cmd_p)
                    if other_busy != Int32(0) and cmd_p.index == other_widx:
                        other_busy = Int32(0)
                    if lane == Int32(0):
                        sCmd[cmd_p.index] = Int32(1)
                        sCmdArg[cmd_p.index] = Int32((q_idx << 1) | ab_idx)
                    cute.arch.sync_warp()
                    cute.arch.fence_view_async_shared()
                    rw_idx = cmd_p.index
                    rw_ph = cmd_p.phase ^ Int32(1)
                    pcmd.producer_commit(cmd_p)
                    cmd_p.advance()
                    pcmd.sync_object_empty.wait(rw_idx, rw_ph)
                    other_busy = Int32(0)
            if rstart != Int32(0):
                fbh.gemm(mma_pv, tO, tOrP, tOrV[None, None, None, v_slot], zero_init=True)
            else:
                fbh.gemm(mma_pv, tO, tOrP, tOrV[None, None, None, v_slot], zero_init=False)
            pp_ab.consumer_release(p_c)
            p_c.advance()
            if rend != Int32(0):
                pcmd.producer_acquire(cmd_p)
                if other_busy != Int32(0) and cmd_p.index == other_widx:
                    other_busy = Int32(0)
                if lane == Int32(0):
                    sCmd[cmd_p.index] = Int32(2)
                    sCmdArg[cmd_p.index] = Int32(q_idx) | (freg << Int32(1)) | (sbuf << Int32(2))
                cute.arch.sync_warp()
                cute.arch.fence_view_async_shared()
                o_widx = cmd_p.index
                o_wph = cmd_p.phase ^ Int32(1)
                o_busy = Int32(1)
                pcmd.producer_commit(cmd_p)
                cmd_p.advance()
                sbuf = Int32(1) - sbuf
            return p_c, cmd_p, o_busy, o_widx, o_wph, other_busy, sbuf

        @cute.jit
        def _w13_load_k_half(
            self,
            half: cutlass.Constexpr[int],
            tile: Int32,
            k_slot: Int32,
            b: Int32,
            kv_h: Int32,
            seqlen_k: Int32,
            cp_kv: Int64,
            bk,
            tma_K,
            tKs,
            tKg,
            mTable,
        ):
            if const_expr(not self.is_paged):
                cute.copy(tma_K, tKg[None, tile], tKs[None, half, k_slot], tma_bar_ptr=bk, cache_policy=cp_kv)
            elif const_expr(self.page_size == 64):
                p_id = mTable[b, tile]
                cute.copy(tma_K, tKg[None, (0, 0, 0, kv_h, p_id)], tKs[None, half, k_slot], tma_bar_ptr=bk, cache_policy=cp_kv)
            elif const_expr(self.page_size > KV_TILE):
                p_id = mTable[b, tile >> Int32(self.page_tile_shift)]
                t_sub = tile & Int32(self.page_tile_mask)
                cute.copy(tma_K, tKg[None, (t_sub, 0, 0, kv_h, p_id)], tKs[None, half, k_slot], tma_bar_ptr=bk, cache_policy=cp_kv)
            else:
                lp = tile * Int32(self.n_sub)
                p0 = mTable[b, lp]
                tile_k0 = tile * Int32(64)
                for pg in cutlass.range_constexpr(self.n_sub):
                    p_pg = mTable[b, lp + Int32(pg)] if (tile_k0 + Int32(pg * self.page_size) < seqlen_k) else p0
                    cute.copy(
                        tma_K,
                        tKg[None, (0, 0, 0, kv_h, p_pg)],
                        tKs[None, pg, half, k_slot],
                        tma_bar_ptr=bk,
                        cache_policy=cp_kv,
                    )

        @cute.jit
        def _w12_issue_rel_chunk(
            self,
            q_idx: cutlass.Constexpr[int],
            mma_qk,
            tS_scratch,
            tSrR,
            tSrRP,
            prp,
            srpc,
            prel_q,
            rel_p,
        ):
            prp.consumer_wait(srpc)
            prel_q.producer_acquire(rel_p)
            fbh.gemm(
                mma_qk, tS_scratch, tSrR[None, None, None, q_idx], tSrRP[None, None, None, 0],
                zero_init=True,
            )
            rw_ph = rel_p.phase ^ Int32(1)
            prel_q.producer_commit(rel_p)
            rel_p.advance()
            prp.consumer_release(srpc)
            srpc.advance()
            return srpc, rel_p, rw_ph

        @cute.jit
        def _w12_serve_rel_tile(
            self,
            q_idx: cutlass.Constexpr[int],
            tile: Int32,
            wg_has_q: bool,
            min_pos_wg: Int32,
            max_pos_wg: Int32,
            mma_qk,
            tS_scratch,
            tSrR,
            tSrRP,
            prp,
            srpc,
            prel_q,
            rel_p,
        ):
            kv_base = tile * Int32(64)
            has_rel_t = (
                wg_has_q
                and (kv_base <= max_pos_wg)
                and ((kv_base + Int32(63)) >= (min_pos_wg - Int32(self.rel_extent - 1)))
            )
            if has_rel_t:
                d_t = min_pos_wg - kv_base
                d_a = d_t - Int32(63)
                d_b = d_t + Int32(1)
                valid_a = (d_a < Int32(self.rel_extent)) and ((d_a + Int32(126)) >= Int32(0))
                valid_b = (d_b < Int32(self.rel_extent)) and ((d_b + Int32(126)) >= Int32(0))
                if valid_a:
                    srpc, rel_p, rw_ph = self._w12_issue_rel_chunk(
                        q_idx, mma_qk, tS_scratch, tSrR, tSrRP, prp, srpc, prel_q, rel_p,
                    )
                    prel_q.sync_object_empty.wait(Int32(0), rw_ph)
                if valid_b:
                    srpc, rel_p, rw_ph = self._w12_issue_rel_chunk(
                        q_idx, mma_qk, tS_scratch, tSrR, tSrRP, prp, srpc, prel_q, rel_p,
                    )
                    prel_q.sync_object_empty.wait(Int32(0), rw_ph)
            return srpc, rel_p

        @cute.jit
        def _w12_serve_rel_q(
            self,
            q_idx: cutlass.Constexpr[int],
            tile_a: Int32,
            has_b: bool,
            wg_has_q: bool,
            min_pos_wg: Int32,
            max_pos_wg: Int32,
            mma_qk,
            tS_scratch,
            tSrR,
            tSrRP,
            prp,
            srpc,
            prel_q,
            rel_p,
        ):
            n_ab = Int32(2) if has_b else Int32(1)
            for ab_i in cutlass.range(0, n_ab, unroll=1):
                srpc, rel_p = self._w12_serve_rel_tile(
                    q_idx, tile_a + ab_i, wg_has_q, min_pos_wg, max_pos_wg,
                    mma_qk, tS_scratch, tSrR, tSrRP, prp, srpc, prel_q, rel_p,
                )
            return srpc, rel_p

        @cute.jit
        def _w15_load_rel_q(
            self,
            tile_a: Int32,
            has_b: bool,
            wg_has_q: bool,
            min_pos_wg: Int32,
            max_pos_wg: Int32,
            mRelProjT,
            tma_RP,
            thr_rel,
            sRP_t,
            prp,
            srp_p,
        ):
            n_ab = Int32(2) if has_b else Int32(1)
            for ab_i in cutlass.range(0, n_ab, unroll=1):
                kv_base = (tile_a + ab_i) * Int32(64)
                has_rel_t = (
                    wg_has_q
                    and (kv_base <= max_pos_wg)
                    and ((kv_base + Int32(63)) >= (min_pos_wg - Int32(self.rel_extent - 1)))
                )
                if has_rel_t:
                    d_t = min_pos_wg - kv_base
                    d_a = d_t - Int32(63)
                    d_b = d_t + Int32(1)
                    valid_a = (d_a < Int32(self.rel_extent)) and ((d_a + Int32(126)) >= Int32(0))
                    valid_b = (d_b < Int32(self.rel_extent)) and ((d_b + Int32(126)) >= Int32(0))
                    if valid_a:
                        mRP_off = cute.domain_offset((d_a, 0), mRelProjT)
                        gRP = cute.local_tile(mRP_off, (128, D_REL), (0, 0))
                        tRPs, tRPg = cpasync.tma_partition(
                            tma_RP, 0, cute.make_layout(1),
                            cute.group_modes(sRP_t[None, None, None, 0], 0, 3),
                            cute.group_modes(thr_rel.partition_B(gRP), 0, 3),
                        )
                        prp.producer_acquire(srp_p)
                        cute.copy(
                            tma_RP, tRPg, tRPs, tma_bar_ptr=prp.producer_get_barrier(srp_p),
                            cache_policy=Int64(_EVICT_LAST),
                        )
                        srp_p.advance()
                    if valid_b:
                        mRP_off = cute.domain_offset((d_b, 0), mRelProjT)
                        gRP = cute.local_tile(mRP_off, (128, D_REL), (0, 0))
                        tRPs, tRPg = cpasync.tma_partition(
                            tma_RP, 0, cute.make_layout(1),
                            cute.group_modes(sRP_t[None, None, None, 0], 0, 3),
                            cute.group_modes(thr_rel.partition_B(gRP), 0, 3),
                        )
                        prp.producer_acquire(srp_p)
                        cute.copy(
                            tma_RP, tRPg, tRPs, tma_bar_ptr=prp.producer_get_barrier(srp_p),
                            cache_policy=Int64(_EVICT_LAST),
                        )
                        srp_p.advance()
            return srp_p

        @cute.kernel
        def kernel(
            self,
            mQ,
            mK,
            mV,
            mRel,
            mRelProjT,
            mSinks,
            mGate,
            mOut,
            mLse,
            mOSink,
            mCuQ,
            mCuK,
            mTable,
            tma_Q,
            tma_K,
            tma_V,
            tma_R,
            tma_RP,
            mma_qk,
            mma_qk64,
            mma_pv,
            sQ_layout,
            sK_layout,
            sV_layout,
            tP_layout,
            sR_layout,
            sRP_layout,
            tx_q: cutlass.Constexpr[int],
            tx_k_pair: cutlass.Constexpr[int],
            tx_v: cutlass.Constexpr[int],
            tx_r: cutlass.Constexpr[int],
            tx_rp: cutlass.Constexpr[int],
            inv_scale: Float32,
            scale_log2: Float32,
            num_m_blocks: Int32,
        ):
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            smem = utils.SmemAllocator()
            storage = smem.allocate(self.ss)

            cv = cute.make_layout((1, 1, 1, 1))
            t1 = pipeline.CooperativeGroup(pipeline.Agent.Thread)
            tw128 = pipeline.CooperativeGroup(pipeline.Agent.Thread, 128)
            pq0 = pipeline.PipelineTmaUmma.create(
                num_stages=1, producer_group=t1, consumer_group=t1, tx_count=tx_q,
                barrier_storage=storage.mq0.data_ptr(), cta_layout_vmnk=cv, defer_sync=True,
            )
            pq1 = pipeline.PipelineTmaUmma.create(
                num_stages=1, producer_group=t1, consumer_group=t1, tx_count=tx_q,
                barrier_storage=storage.mq1.data_ptr(), cta_layout_vmnk=cv, defer_sync=True,
            )
            pk = pipeline.PipelineTmaUmma.create(
                num_stages=self.k_stages, producer_group=t1, consumer_group=t1, tx_count=tx_k_pair,
                barrier_storage=storage.mk.data_ptr(), cta_layout_vmnk=cv, defer_sync=True,
            )
            pv = pipeline.PipelineTmaUmma.create(
                num_stages=self.v_stages, producer_group=t1, consumer_group=t1, tx_count=tx_v,
                barrier_storage=storage.mv.data_ptr(), cta_layout_vmnk=cv, defer_sync=True,
            )
            pr0 = pipeline.PipelineTmaUmma.create(
                num_stages=1, producer_group=t1, consumer_group=t1, tx_count=tx_r,
                barrier_storage=storage.mr0.data_ptr(), cta_layout_vmnk=cv, defer_sync=True,
            )
            pr1 = pipeline.PipelineTmaUmma.create(
                num_stages=1, producer_group=t1, consumer_group=t1, tx_count=tx_r,
                barrier_storage=storage.mr1.data_ptr(), cta_layout_vmnk=cv, defer_sync=True,
            )
            prp = pipeline.PipelineTmaUmma.create(
                num_stages=1, producer_group=t1, consumer_group=t1, tx_count=tx_rp,
                barrier_storage=storage.mrp.data_ptr(), cta_layout_vmnk=cv, defer_sync=True,
            )
            prel0 = pipeline.PipelineUmmaAsync.create(
                num_stages=1, producer_group=t1, consumer_group=tw128,
                barrier_storage=storage.mrel.data_ptr(), cta_layout_vmnk=cv, defer_sync=True,
            )
            prel1 = pipeline.PipelineUmmaAsync.create(
                num_stages=1, producer_group=t1, consumer_group=tw128,
                barrier_storage=storage.mrel.data_ptr() + Int32(2), cta_layout_vmnk=cv, defer_sync=True,
            )
            ps0 = pipeline.PipelineUmmaAsync.create(
                num_stages=1, producer_group=t1, consumer_group=tw128,
                barrier_storage=storage.ms.data_ptr(), cta_layout_vmnk=cv, defer_sync=True,
            )
            ps1 = pipeline.PipelineUmmaAsync.create(
                num_stages=1, producer_group=t1, consumer_group=tw128,
                barrier_storage=storage.ms.data_ptr() + Int32(2), cta_layout_vmnk=cv, defer_sync=True,
            )
            ppa0 = pipeline.PipelineAsyncUmma.create(
                num_stages=1, producer_group=tw128, consumer_group=t1,
                barrier_storage=storage.mpa.data_ptr(), cta_layout_vmnk=cv, defer_sync=True,
            )
            ppb0 = pipeline.PipelineAsyncUmma.create(
                num_stages=1, producer_group=tw128, consumer_group=t1,
                barrier_storage=storage.mpb.data_ptr(), cta_layout_vmnk=cv, defer_sync=True,
            )
            ppa1 = pipeline.PipelineAsyncUmma.create(
                num_stages=1, producer_group=tw128, consumer_group=t1,
                barrier_storage=storage.mpa.data_ptr() + Int32(2), cta_layout_vmnk=cv, defer_sync=True,
            )
            ppb1 = pipeline.PipelineAsyncUmma.create(
                num_stages=1, producer_group=tw128, consumer_group=t1,
                barrier_storage=storage.mpb.data_ptr() + Int32(2), cta_layout_vmnk=cv, defer_sync=True,
            )
            pcmd = pipeline.PipelineUmmaAsync.create(
                num_stages=2, producer_group=t1, consumer_group=tw128,
                barrier_storage=storage.mcmd.data_ptr(), cta_layout_vmnk=cv, defer_sync=True,
            )
            cute.arch.mbarrier_init_fence()
            cute.arch.barrier()

            tmem_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=416)
            tmem_free_bar = pipeline.NamedBarrier(barrier_id=2, num_threads=416)
            tm = utils.TmemAllocator(
                storage.ta.data_ptr(),
                barrier_for_retrieve=tmem_bar,
                allocator_warp_id=12,
            )

            if warp_idx < Int32(8):
                if const_expr(self.reg_sm > _PREFILL_DUALQ_LAUNCH_REGS):
                    cute.arch.setmaxregister_increase(self.reg_sm)
                elif const_expr(self.reg_sm > 0 and self.reg_sm < _PREFILL_DUALQ_LAUNCH_REGS):
                    cute.arch.setmaxregister_decrease(self.reg_sm)

                tm.wait_for_alloc()
                tmem_ptr = tm.retrieve_ptr(Float32)
                q_idx_wg = warp_idx >> Int32(2)
                local_c_wg = cute.arch.thread_idx()[0] & Int32(127)
                self._run_softmax_wg(
                    q_idx_wg, local_c_wg, tmem_ptr, mCuQ, mCuK, mRel, mRelProjT,
                    mma_qk64, inv_scale, scale_log2, num_m_blocks, storage,
                )
                tmem_free_bar.arrive()

            elif warp_idx < Int32(12):
                if const_expr(self.reg_corr > _PREFILL_DUALQ_LAUNCH_REGS):
                    cute.arch.setmaxregister_increase(self.reg_corr)
                elif const_expr(self.reg_corr > 0 and self.reg_corr < _PREFILL_DUALQ_LAUNCH_REGS):
                    cute.arch.setmaxregister_decrease(self.reg_corr)

                tm.wait_for_alloc()
                tmem_ptr = tm.retrieve_ptr(Float32)
                local_c = cute.arch.thread_idx()[0] - Int32(256)
                warp_in_wg = warp_idx - Int32(8)
                (
                    b, kv_h, m_block, head_q,
                    q_start, q_len, kv_start, seqlen_k, past, region_sz,
                    q_local_0, has_q, min_pos_q, max_pos_q, r_start, num_active,
                ) = self._compute_cta_meta(mCuQ, mCuK, num_m_blocks)

                sAlpha = storage.sAlpha.get_tensor(
                    cute.make_layout((2, 2, _PREFILL_BM), stride=(2 * _PREFILL_BM, _PREFILL_BM, 1))
                )
                sStats = storage.sStats.get_tensor(
                    cute.make_layout((2, 2, 2, _PREFILL_BM), stride=(4 * _PREFILL_BM, 2 * _PREFILL_BM, _PREFILL_BM, 1))
                )
                sCmd = storage.sCmd.get_tensor(cute.make_layout((2,)))
                sCmdArg = storage.sCmdArg.get_tensor(cute.make_layout((2,)))
                sG0_base = Uint32(storage.sG0.data_ptr().toint())
                sG1_base = Uint32(storage.sG1.data_ptr().toint())
                sEpi0_base = Uint32(storage.sQ.data_ptr().toint())

                thr_pv = mma_pv.get_slice(0)
                tOtO_l = thr_pv.make_fragment_C(thr_pv.partition_shape_C((_PREFILL_BM, _HEAD_DIM))).layout
                tO0_sub = cute.make_tensor(tmem_ptr + 256, tOtO_l)[(None, None), 0, 0]
                tO1_sub = cute.make_tensor(tmem_ptr + 384, tOtO_l)[(None, None), 0, 0]
                chunk8 = cute.make_layout((_PREFILL_BM, 8))
                tO8_l = cute.composition(tO0_sub.layout, chunk8)
                ld_atom_8 = cute.make_copy_atom(
                    tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(8)), Float32
                )
                st_atom_8 = cute.make_copy_atom(
                    tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(8)), Float32
                )
                tO_probe = cute.make_tensor(tO0_sub.iterator, tO8_l)
                thr_ld_8 = tcgen05.make_tmem_copy(ld_atom_8, tO_probe).get_slice(local_c)
                thr_st_8 = tcgen05.make_tmem_copy(st_atom_8, tO_probe).get_slice(local_c)
                tOc8 = cute.composition(
                    thr_pv.partition_C(cute.make_identity_tensor((_PREFILL_BM, _HEAD_DIM)))[(None, None), 0, 0],
                    chunk8,
                )
                c8_shape = thr_ld_8.partition_D(tOc8).shape
                pbuf = cute.make_rmem_tensor(c8_shape, Float32)

                rG0 = cute.make_rmem_tensor((64,), Float32)
                rG1 = cute.make_rmem_tensor((32,), Float32)
                for i in cutlass.range_constexpr(0, 64, 4):
                    rG0[i + 0] = Float32(0.0)
                    rG0[i + 1] = Float32(0.0)
                    rG0[i + 2] = Float32(0.0)
                    rG0[i + 3] = Float32(0.0)
                for i in cutlass.range_constexpr(0, 32, 4):
                    rG1[i + 0] = Float32(0.0)
                    rG1[i + 1] = Float32(0.0)
                    rG1[i + 2] = Float32(0.0)
                    rG1[i + 3] = Float32(0.0)

                m_tot0 = Float32(-float("inf"))
                l_tot0 = Float32(0.0)
                m_tot1 = Float32(-float("inf"))
                l_tot1 = Float32(0.0)
                swz_r = local_c & Int32(7)
                row_sg0 = sG0_base + Uint32(local_c * Int32(64 * 4))
                row_sg1 = sG1_base + Uint32(local_c * Int32(96 * 4))

                if num_active > Int32(0):
                    cmd_c = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 2)
                    running = Int32(1)
                    while running != Int32(0):
                        pcmd.consumer_wait(cmd_c)
                        c_slot = cmd_c.index
                        cmd = sCmd[c_slot]
                        arg = sCmdArg[c_slot]
                        if cmd == Int32(1):
                            q_s = arg >> Int32(1)
                            ab_s = arg & Int32(1)
                            alpha_v = sAlpha[q_s, ab_s, local_c]
                            if cute.arch.vote_any_sync(alpha_v != Float32(1.0)):
                                ap = (alpha_v, alpha_v)
                                o_iter = tO0_sub.iterator if q_s == Int32(0) else tO1_sub.iterator
                                for c_i in cutlass.range(0, 16, unroll=1):
                                    tO_c = cute.make_tensor(o_iter + c_i * Int32(8), tO8_l)
                                    cute.copy(thr_ld_8, thr_ld_8.partition_S(tO_c), pbuf)
                                    cute.arch.fence_view_async_tmem_load()
                                    for j in cutlass.range_constexpr(0, 8, 2):
                                        pbuf[j], pbuf[j + 1] = cute.arch.mul_packed_f32x2((pbuf[j], pbuf[j + 1]), ap)
                                    cute.copy(thr_st_8, pbuf, thr_st_8.partition_D(tO_c))
                                cute.arch.fence_view_async_tmem_store()
                        elif cmd == Int32(2):
                            q_f = arg & Int32(1)
                            is_first_reg = ((arg >> Int32(1)) & Int32(1)) != Int32(0)
                            sb = arg >> Int32(2)
                            r_m = sStats[q_f, sb, 0, local_c]
                            r_l = sStats[q_f, sb, 1, local_c]
                            empty_r = r_l <= Float32(0.0)
                            inv_l_r = Float32(0.0) if empty_r else _rcp_rn(r_l)
                            lse_r = (
                                Float32(-float("inf"))
                                if empty_r
                                else _fma_rn(r_m, scale_log2, _lg2_ftz(r_l))
                            )
                            valid_r = lse_r != Float32(-float("inf"))
                            m_cur = m_tot0 if q_f == Int32(0) else m_tot1
                            new_max = cute.arch.fmax(m_cur, lse_r) if valid_r else m_cur
                            old_s = Float32(1.0)
                            new_s = Float32(0.0)
                            if valid_r:
                                old_s = Float32(1.0) if m_cur == new_max else _ex2_noftz(_sub_rn(m_cur, new_max))
                                new_s = Float32(1.0) if lse_r == new_max else _ex2_noftz(_sub_rn(lse_r, new_max))
                            inv_l_r_2 = (inv_l_r, inv_l_r)
                            old_s_2 = (old_s, old_s)
                            new_s_2 = (new_s, new_s)

                            if q_f == Int32(0):
                                for c_i in cutlass.range_constexpr(8):
                                    tO_c = cute.make_tensor(tO0_sub.iterator + Int32(c_i * 8), tO8_l)
                                    cute.copy(thr_ld_8, thr_ld_8.partition_S(tO_c), pbuf)
                                    cute.arch.fence_view_async_tmem_load()
                                    if is_first_reg:
                                        if valid_r:
                                            for j in cutlass.range_constexpr(0, 8, 2):
                                                or0, or1 = cute.arch.mul_packed_f32x2((pbuf[j], pbuf[j + 1]), inv_l_r_2)
                                                ns0, ns1 = cute.arch.mul_packed_f32x2((or0, or1), new_s_2)
                                                rG0[c_i * 8 + j], rG0[c_i * 8 + j + 1] = cute.arch.fma_packed_f32x2(
                                                    (Float32(0.0), Float32(0.0)), old_s_2, (ns0, ns1)
                                                )
                                        else:
                                            for j in cutlass.range_constexpr(8):
                                                rG0[c_i * 8 + j] = Float32(0.0)
                                    elif valid_r:
                                        for j in cutlass.range_constexpr(0, 8, 2):
                                            or0, or1 = cute.arch.mul_packed_f32x2((pbuf[j], pbuf[j + 1]), inv_l_r_2)
                                            ns0, ns1 = cute.arch.mul_packed_f32x2((or0, or1), new_s_2)
                                            rG0[c_i * 8 + j], rG0[c_i * 8 + j + 1] = cute.arch.fma_packed_f32x2(
                                                (rG0[c_i * 8 + j], rG0[c_i * 8 + j + 1]), old_s_2, (ns0, ns1)
                                            )
                                for c_i in cutlass.range(8, 16, unroll=1):
                                    tO_c = cute.make_tensor(tO0_sub.iterator + c_i * Int32(8), tO8_l)
                                    cute.copy(thr_ld_8, thr_ld_8.partition_S(tO_c), pbuf)
                                    cute.arch.fence_view_async_tmem_load()
                                    ch0 = (c_i - Int32(8)) * Int32(2)
                                    a_s0 = row_sg0 + Uint32((ch0 ^ swz_r) * Int32(16))
                                    a_s1 = row_sg0 + Uint32(((ch0 + Int32(1)) ^ swz_r) * Int32(16))
                                    if is_first_reg:
                                        if valid_r:
                                            or0, or1 = cute.arch.mul_packed_f32x2((pbuf[0], pbuf[1]), inv_l_r_2)
                                            or2, or3 = cute.arch.mul_packed_f32x2((pbuf[2], pbuf[3]), inv_l_r_2)
                                            ns0, ns1 = cute.arch.mul_packed_f32x2((or0, or1), new_s_2)
                                            ns2, ns3 = cute.arch.mul_packed_f32x2((or2, or3), new_s_2)
                                            g0, g1 = cute.arch.fma_packed_f32x2((Float32(0.0), Float32(0.0)), old_s_2, (ns0, ns1))
                                            g2, g3 = cute.arch.fma_packed_f32x2((Float32(0.0), Float32(0.0)), old_s_2, (ns2, ns3))
                                            st_shared_v4_f32(a_s0, g0, g1, g2, g3)
                                            or4, or5 = cute.arch.mul_packed_f32x2((pbuf[4], pbuf[5]), inv_l_r_2)
                                            or6, or7 = cute.arch.mul_packed_f32x2((pbuf[6], pbuf[7]), inv_l_r_2)
                                            ns4, ns5 = cute.arch.mul_packed_f32x2((or4, or5), new_s_2)
                                            ns6, ns7 = cute.arch.mul_packed_f32x2((or6, or7), new_s_2)
                                            g4, g5 = cute.arch.fma_packed_f32x2((Float32(0.0), Float32(0.0)), old_s_2, (ns4, ns5))
                                            g6, g7 = cute.arch.fma_packed_f32x2((Float32(0.0), Float32(0.0)), old_s_2, (ns6, ns7))
                                            st_shared_v4_f32(a_s1, g4, g5, g6, g7)
                                        else:
                                            zf = Float32(0.0)
                                            st_shared_v4_f32(a_s0, zf, zf, zf, zf)
                                            st_shared_v4_f32(a_s1, zf, zf, zf, zf)
                                    elif valid_r:
                                        g0, g1, g2, g3 = ld_shared_v4_f32(a_s0)
                                        g4, g5, g6, g7 = ld_shared_v4_f32(a_s1)
                                        or0, or1 = cute.arch.mul_packed_f32x2((pbuf[0], pbuf[1]), inv_l_r_2)
                                        or2, or3 = cute.arch.mul_packed_f32x2((pbuf[2], pbuf[3]), inv_l_r_2)
                                        ns0, ns1 = cute.arch.mul_packed_f32x2((or0, or1), new_s_2)
                                        ns2, ns3 = cute.arch.mul_packed_f32x2((or2, or3), new_s_2)
                                        g0, g1 = cute.arch.fma_packed_f32x2((g0, g1), old_s_2, (ns0, ns1))
                                        g2, g3 = cute.arch.fma_packed_f32x2((g2, g3), old_s_2, (ns2, ns3))
                                        st_shared_v4_f32(a_s0, g0, g1, g2, g3)
                                        or4, or5 = cute.arch.mul_packed_f32x2((pbuf[4], pbuf[5]), inv_l_r_2)
                                        or6, or7 = cute.arch.mul_packed_f32x2((pbuf[6], pbuf[7]), inv_l_r_2)
                                        ns4, ns5 = cute.arch.mul_packed_f32x2((or4, or5), new_s_2)
                                        ns6, ns7 = cute.arch.mul_packed_f32x2((or6, or7), new_s_2)
                                        g4, g5 = cute.arch.fma_packed_f32x2((g4, g5), old_s_2, (ns4, ns5))
                                        g6, g7 = cute.arch.fma_packed_f32x2((g6, g7), old_s_2, (ns6, ns7))
                                        st_shared_v4_f32(a_s1, g4, g5, g6, g7)
                                if valid_r:
                                    l_tot0 = _fma_rn(l_tot0, old_s, new_s)
                                    m_tot0 = new_max
                            else:
                                for c_i in cutlass.range_constexpr(4):
                                    tO_c = cute.make_tensor(tO1_sub.iterator + Int32(c_i * 8), tO8_l)
                                    cute.copy(thr_ld_8, thr_ld_8.partition_S(tO_c), pbuf)
                                    cute.arch.fence_view_async_tmem_load()
                                    if is_first_reg:
                                        if valid_r:
                                            for j in cutlass.range_constexpr(0, 8, 2):
                                                or0, or1 = cute.arch.mul_packed_f32x2((pbuf[j], pbuf[j + 1]), inv_l_r_2)
                                                ns0, ns1 = cute.arch.mul_packed_f32x2((or0, or1), new_s_2)
                                                rG1[c_i * 8 + j], rG1[c_i * 8 + j + 1] = cute.arch.fma_packed_f32x2(
                                                    (Float32(0.0), Float32(0.0)), old_s_2, (ns0, ns1)
                                                )
                                        else:
                                            for j in cutlass.range_constexpr(8):
                                                rG1[c_i * 8 + j] = Float32(0.0)
                                    elif valid_r:
                                        for j in cutlass.range_constexpr(0, 8, 2):
                                            or0, or1 = cute.arch.mul_packed_f32x2((pbuf[j], pbuf[j + 1]), inv_l_r_2)
                                            ns0, ns1 = cute.arch.mul_packed_f32x2((or0, or1), new_s_2)
                                            rG1[c_i * 8 + j], rG1[c_i * 8 + j + 1] = cute.arch.fma_packed_f32x2(
                                                (rG1[c_i * 8 + j], rG1[c_i * 8 + j + 1]), old_s_2, (ns0, ns1)
                                            )
                                for c_i in cutlass.range(4, 16, unroll=1):
                                    tO_c = cute.make_tensor(tO1_sub.iterator + c_i * Int32(8), tO8_l)
                                    cute.copy(thr_ld_8, thr_ld_8.partition_S(tO_c), pbuf)
                                    cute.arch.fence_view_async_tmem_load()
                                    ch0 = (c_i - Int32(4)) * Int32(2)
                                    a_s0 = row_sg1 + Uint32((ch0 ^ swz_r) * Int32(16))
                                    a_s1 = row_sg1 + Uint32(((ch0 + Int32(1)) ^ swz_r) * Int32(16))
                                    if is_first_reg:
                                        if valid_r:
                                            or0, or1 = cute.arch.mul_packed_f32x2((pbuf[0], pbuf[1]), inv_l_r_2)
                                            or2, or3 = cute.arch.mul_packed_f32x2((pbuf[2], pbuf[3]), inv_l_r_2)
                                            ns0, ns1 = cute.arch.mul_packed_f32x2((or0, or1), new_s_2)
                                            ns2, ns3 = cute.arch.mul_packed_f32x2((or2, or3), new_s_2)
                                            g0, g1 = cute.arch.fma_packed_f32x2((Float32(0.0), Float32(0.0)), old_s_2, (ns0, ns1))
                                            g2, g3 = cute.arch.fma_packed_f32x2((Float32(0.0), Float32(0.0)), old_s_2, (ns2, ns3))
                                            st_shared_v4_f32(a_s0, g0, g1, g2, g3)
                                            or4, or5 = cute.arch.mul_packed_f32x2((pbuf[4], pbuf[5]), inv_l_r_2)
                                            or6, or7 = cute.arch.mul_packed_f32x2((pbuf[6], pbuf[7]), inv_l_r_2)
                                            ns4, ns5 = cute.arch.mul_packed_f32x2((or4, or5), new_s_2)
                                            ns6, ns7 = cute.arch.mul_packed_f32x2((or6, or7), new_s_2)
                                            g4, g5 = cute.arch.fma_packed_f32x2((Float32(0.0), Float32(0.0)), old_s_2, (ns4, ns5))
                                            g6, g7 = cute.arch.fma_packed_f32x2((Float32(0.0), Float32(0.0)), old_s_2, (ns6, ns7))
                                            st_shared_v4_f32(a_s1, g4, g5, g6, g7)
                                        else:
                                            zf = Float32(0.0)
                                            st_shared_v4_f32(a_s0, zf, zf, zf, zf)
                                            st_shared_v4_f32(a_s1, zf, zf, zf, zf)
                                    elif valid_r:
                                        g0, g1, g2, g3 = ld_shared_v4_f32(a_s0)
                                        g4, g5, g6, g7 = ld_shared_v4_f32(a_s1)
                                        or0, or1 = cute.arch.mul_packed_f32x2((pbuf[0], pbuf[1]), inv_l_r_2)
                                        or2, or3 = cute.arch.mul_packed_f32x2((pbuf[2], pbuf[3]), inv_l_r_2)
                                        ns0, ns1 = cute.arch.mul_packed_f32x2((or0, or1), new_s_2)
                                        ns2, ns3 = cute.arch.mul_packed_f32x2((or2, or3), new_s_2)
                                        g0, g1 = cute.arch.fma_packed_f32x2((g0, g1), old_s_2, (ns0, ns1))
                                        g2, g3 = cute.arch.fma_packed_f32x2((g2, g3), old_s_2, (ns2, ns3))
                                        st_shared_v4_f32(a_s0, g0, g1, g2, g3)
                                        or4, or5 = cute.arch.mul_packed_f32x2((pbuf[4], pbuf[5]), inv_l_r_2)
                                        or6, or7 = cute.arch.mul_packed_f32x2((pbuf[6], pbuf[7]), inv_l_r_2)
                                        ns4, ns5 = cute.arch.mul_packed_f32x2((or4, or5), new_s_2)
                                        ns6, ns7 = cute.arch.mul_packed_f32x2((or6, or7), new_s_2)
                                        g4, g5 = cute.arch.fma_packed_f32x2((g4, g5), old_s_2, (ns4, ns5))
                                        g6, g7 = cute.arch.fma_packed_f32x2((g6, g7), old_s_2, (ns6, ns7))
                                        st_shared_v4_f32(a_s1, g4, g5, g6, g7)
                                if valid_r:
                                    l_tot1 = _fma_rn(l_tot1, old_s, new_s)
                                    m_tot1 = new_max
                        else:
                            running = Int32(0)
                        pcmd.consumer_release(cmd_c)
                        cmd_c.advance()

                self._wg2_emit_epilogue(
                    0, 64, local_c, warp_in_wg, q_start, q_len, q_local_0, head_q, num_active,
                    m_tot0, l_tot0, rG0, sG0_base, sEpi0_base, mSinks, mGate, mOut, mLse, mOSink,
                )
                self._wg2_emit_epilogue(
                    1, 32, local_c, warp_in_wg, q_start, q_len, q_local_0, head_q, num_active,
                    m_tot1, l_tot1, rG1, sG1_base, sEpi0_base, mSinks, mGate, mOut, mLse, mOSink,
                )
                tmem_free_bar.arrive()

            else:
                if const_expr(self.reg_other > 0 and self.reg_other < _PREFILL_DUALQ_LAUNCH_REGS):
                    cute.arch.setmaxregister_decrease(self.reg_other)

                if warp_idx == Int32(12):
                    tm.allocate(512)
                    tm.wait_for_alloc()
                    tmem_ptr = tm.retrieve_ptr(Float32)

                    (
                        b, kv_h, m_block, head_q,
                        q_start, q_len, kv_start, seqlen_k, past, region_sz,
                        q_local_0, has_q, min_pos_q, max_pos_q, r_start, num_active,
                    ) = self._compute_cta_meta(mCuQ, mCuK, num_m_blocks)

                    if num_active > Int32(0):
                        sQ = storage.sQ.get_tensor(sQ_layout.outer, swizzle=sQ_layout.inner)
                        sK = storage.sK.get_tensor(sK_layout.outer, swizzle=sK_layout.inner)
                        sV = storage.sV.get_tensor(sV_layout.outer, swizzle=sV_layout.inner)
                        sV_flat = storage.sV.get_tensor(
                            cute.make_layout((64, 64, 2, self.v_stages), stride=(1, 64, 4096, 8192)),
                            swizzle=sV_layout.inner,
                        )
                        sNeedRes = storage.sNeedRes.get_tensor(cute.make_layout((2, 2, 4), stride=(8, 4, 1)))
                        sCmd = storage.sCmd.get_tensor(cute.make_layout((2,)))
                        sCmdArg = storage.sCmdArg.get_tensor(cute.make_layout((2,)))
                        thr_qk = mma_qk.get_slice(0)
                        thr_pv = mma_pv.get_slice(0)
                        tStS128_l = thr_qk.make_fragment_C(thr_qk.partition_shape_C((_PREFILL_BM, 128))).layout
                        tOtO_l = thr_pv.make_fragment_C(thr_pv.partition_shape_C((_PREFILL_BM, _HEAD_DIM))).layout
                        tS0 = cute.make_tensor(tmem_ptr, tStS128_l)
                        tS1 = cute.make_tensor(tmem_ptr + 128, tStS128_l)
                        tO0 = cute.make_tensor(tmem_ptr + 256, tOtO_l)
                        tO1 = cute.make_tensor(tmem_ptr + 384, tOtO_l)
                        tP_0_m = cute.make_tensor(cute.recast_ptr(tmem_ptr, dtype=BFloat16), tP_layout.outer)
                        tOrP_0a = thr_pv.make_fragment_A(tP_0_m)[None, None, None, 0]
                        tOrP_0b = cute.make_tensor(tOrP_0a.iterator + 64, tOrP_0a.layout)
                        tOrP_1a = cute.make_tensor(tOrP_0a.iterator + 256, tOrP_0a.layout)
                        tOrP_1b = cute.make_tensor(tOrP_0a.iterator + 320, tOrP_0a.layout)
                        tSrQ = thr_qk.make_fragment_A(sQ)
                        tSrK = thr_qk.make_fragment_B(sK)
                        tOrV = thr_pv.make_fragment_B(sV)
                        if const_expr(self.use_otf_rel):
                            sR_t = storage.sR.get_tensor(sR_layout.outer, swizzle=sR_layout.inner)
                            sRP_t = storage.sRP.get_tensor(sRP_layout.outer, swizzle=sRP_layout.inner)
                            tSrR = thr_qk.make_fragment_A(sR_t)
                            tSrRP = thr_qk.make_fragment_B(sRP_t)

                        lane = cute.arch.thread_idx()[0] & Int32(31)
                        sq0c = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
                        sq1c = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
                        sr0c = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
                        sr1c = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
                        srpc = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
                        rel0_p = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
                        rel1_p = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
                        skc = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.k_stages)
                        sv_wait = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.v_stages)
                        sv_rel = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.v_stages)
                        s0_p = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
                        s1_p = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
                        pa0_c = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
                        pb0_c = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
                        pa1_c = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
                        pb1_c = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
                        cmd_p = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 2)

                        wg0_has_q = q_local_0 < q_len
                        min_pos_q0 = past + q_local_0
                        q_last_q0 = q_local_0 + Int32(_PREFILL_BM)
                        q_last_q0 = q_last_q0 if q_last_q0 < q_len else q_len
                        max_pos_q0 = past + q_last_q0 - Int32(1)
                        q_local_1 = q_local_0 + Int32(_PREFILL_BM)
                        wg1_has_q = q_local_1 < q_len
                        min_pos_q1 = past + q_local_1
                        q_last_q1 = q_local_1 + Int32(_PREFILL_BM)
                        q_last_q1 = q_last_q1 if q_last_q1 < q_len else q_len
                        max_pos_q1 = past + q_last_q1 - Int32(1)

                        pq0.consumer_wait(sq0c)
                        if const_expr(self.use_otf_rel):
                            pr0.consumer_wait(sr0c)
                        q1_waited = Int32(0)

                        has_prev = Int32(0)
                        prev_has_b = Int32(0)
                        prev_va_slot = Int32(0)
                        prev_vb_slot = Int32(0)
                        prev_rs_a = Int32(0)
                        prev_re_a = Int32(0)
                        prev_rs_b = Int32(0)
                        prev_re_b = Int32(0)
                        prev_freg = Int32(0)
                        o0_busy = Int32(0)
                        o0_widx = Int32(0)
                        o0_wph = Int32(0)
                        o1_busy = Int32(0)
                        o1_widx = Int32(0)
                        o1_wph = Int32(0)
                        sbuf0 = Int32(0)
                        sbuf1 = Int32(0)

                        for slot in cutlass.range(0, num_active, unroll=1):
                            r_idx = r_start + slot
                            begin = r_idx * region_sz
                            end_r = begin + region_sz
                            end = seqlen_k if seqlen_k < (max_pos_q + Int32(1)) else (max_pos_q + Int32(1))
                            end = end if end < end_r else end_r
                            low_k = begin
                            if const_expr(self.is_local):
                                lo_w2 = min_pos_q - Int32(self.window_size - 1)
                                if lo_w2 > low_k:
                                    low_k = lo_w2
                            first_tile = low_k >> Int32(6)
                            last_tile = (end - Int32(1)) >> Int32(6)
                            n_tiles = last_tile - first_tile + Int32(1)
                            freg = Int32(1) if slot == Int32(0) else Int32(0)

                            for t_p in cutlass.range(0, n_tiles, 2, unroll=1):
                                tile_a = first_tile + t_p
                                has_b = (t_p + Int32(1)) < n_tiles
                                tile_b = tile_a + Int32(1)
                                rs_a = Int32(1) if tile_a == first_tile else Int32(0)
                                re_a = Int32(1) if tile_a == last_tile else Int32(0)
                                rs_b = Int32(1) if tile_b == first_tile else Int32(0)
                                re_b = Int32(1) if tile_b == last_tile else Int32(0)

                                has_rel_q0 = False
                                has_rel_q1 = False
                                if const_expr(self.use_otf_rel):
                                    kv_a = tile_a * Int32(64)
                                    kv_b = tile_b * Int32(64)
                                    rel_lo_q0 = min_pos_q0 - Int32(self.rel_extent - 1)
                                    rel_lo_q1 = min_pos_q1 - Int32(self.rel_extent - 1)
                                    has_rel_q0 = wg0_has_q and (
                                        ((kv_a <= max_pos_q0) and ((kv_a + Int32(63)) >= rel_lo_q0))
                                        or (has_b and (kv_b <= max_pos_q0) and ((kv_b + Int32(63)) >= rel_lo_q0))
                                    )
                                    has_rel_q1 = wg1_has_q and (
                                        ((kv_a <= max_pos_q1) and ((kv_a + Int32(63)) >= rel_lo_q1))
                                        or (has_b and (kv_b <= max_pos_q1) and ((kv_b + Int32(63)) >= rel_lo_q1))
                                    )

                                pk.consumer_wait(skc)
                                k_slot = skc.index
                                ps0.producer_acquire(s0_p)
                                fbh.gemm(
                                    mma_qk, tS0, tSrQ[None, None, None, 0], tSrK[None, None, None, k_slot],
                                    zero_init=True,
                                )
                                ps0.producer_commit(s0_p)
                                s0_p.advance()

                                if has_prev != Int32(0):
                                    pa1_c, cmd_p, o1_busy, o1_widx, o1_wph, o0_busy, sbuf1 = self._w12_pv_step(
                                        1, 0, prev_rs_a, prev_re_a, prev_freg, prev_va_slot, lane,
                                        mma_pv, tO1, tOrP_1a, tOrV, sNeedRes, sCmd, sCmdArg,
                                        ppa1, pa1_c, pcmd, cmd_p, o1_busy, o1_widx, o1_wph, o0_busy, o0_widx, sbuf1,
                                    )
                                    pv.consumer_release(sv_rel)
                                    sv_rel.advance()
                                    if prev_has_b != Int32(0):
                                        pb1_c, cmd_p, o1_busy, o1_widx, o1_wph, o0_busy, sbuf1 = self._w12_pv_step(
                                            1, 1, prev_rs_b, prev_re_b, prev_freg, prev_vb_slot, lane,
                                            mma_pv, tO1, tOrP_1b, tOrV, sNeedRes, sCmd, sCmdArg,
                                            ppb1, pb1_c, pcmd, cmd_p, o1_busy, o1_widx, o1_wph, o0_busy, o0_widx, sbuf1,
                                        )
                                        pv.consumer_release(sv_rel)
                                        sv_rel.advance()

                                if const_expr(self.use_otf_rel):
                                    if has_rel_q0:
                                        srpc, rel0_p = self._w12_serve_rel_q(
                                            0, tile_a, has_b, wg0_has_q, min_pos_q0, max_pos_q0,
                                            mma_qk, tS1, tSrR, tSrRP, prp, srpc, prel0, rel0_p,
                                        )

                                if q1_waited == Int32(0):
                                    pq1.consumer_wait(sq1c)
                                    if const_expr(self.use_otf_rel):
                                        pr1.consumer_wait(sr1c)
                                    q1_waited = Int32(1)
                                ps1.producer_acquire(s1_p)
                                fbh.gemm(
                                    mma_qk, tS1, tSrQ[None, None, None, 1], tSrK[None, None, None, k_slot],
                                    zero_init=True,
                                )
                                ps1.producer_commit(s1_p)
                                s1_p.advance()
                                pk.consumer_release(skc)
                                skc.advance()

                                va_slot, sv_wait = self._w12_wait_v_and_zero_oob(
                                    tile_a, seqlen_k, lane, pv, sv_wait, sV_flat
                                )
                                sv_wait.advance()
                                pa0_c, cmd_p, o0_busy, o0_widx, o0_wph, o1_busy, sbuf0 = self._w12_pv_step(
                                    0, 0, rs_a, re_a, freg, va_slot, lane,
                                    mma_pv, tO0, tOrP_0a, tOrV, sNeedRes, sCmd, sCmdArg,
                                    ppa0, pa0_c, pcmd, cmd_p, o0_busy, o0_widx, o0_wph, o1_busy, o1_widx, sbuf0,
                                )
                                vb_slot = Int32(0)
                                if has_b:
                                    vb_slot, sv_wait = self._w12_wait_v_and_zero_oob(
                                        tile_b, seqlen_k, lane, pv, sv_wait, sV_flat
                                    )
                                    sv_wait.advance()
                                    pb0_c, cmd_p, o0_busy, o0_widx, o0_wph, o1_busy, sbuf0 = self._w12_pv_step(
                                        0, 1, rs_b, re_b, freg, vb_slot, lane,
                                        mma_pv, tO0, tOrP_0b, tOrV, sNeedRes, sCmd, sCmdArg,
                                        ppb0, pb0_c, pcmd, cmd_p, o0_busy, o0_widx, o0_wph, o1_busy, o1_widx, sbuf0,
                                    )

                                if const_expr(self.use_otf_rel):
                                    if has_rel_q1:
                                        srpc, rel1_p = self._w12_serve_rel_q(
                                            1, tile_a, has_b, wg1_has_q, min_pos_q1, max_pos_q1,
                                            mma_qk, tS0, tSrR, tSrRP, prp, srpc, prel1, rel1_p,
                                        )

                                has_prev = Int32(1)
                                prev_has_b = Int32(1) if has_b else Int32(0)
                                prev_va_slot = va_slot
                                prev_vb_slot = vb_slot
                                prev_rs_a = rs_a
                                prev_re_a = re_a
                                prev_rs_b = rs_b
                                prev_re_b = re_b
                                prev_freg = freg

                        if has_prev != Int32(0):
                            pa1_c, cmd_p, o1_busy, o1_widx, o1_wph, o0_busy, sbuf1 = self._w12_pv_step(
                                1, 0, prev_rs_a, prev_re_a, prev_freg, prev_va_slot, lane,
                                mma_pv, tO1, tOrP_1a, tOrV, sNeedRes, sCmd, sCmdArg,
                                ppa1, pa1_c, pcmd, cmd_p, o1_busy, o1_widx, o1_wph, o0_busy, o0_widx, sbuf1,
                            )
                            pv.consumer_release(sv_rel)
                            sv_rel.advance()
                            if prev_has_b != Int32(0):
                                pb1_c, cmd_p, o1_busy, o1_widx, o1_wph, o0_busy, sbuf1 = self._w12_pv_step(
                                    1, 1, prev_rs_b, prev_re_b, prev_freg, prev_vb_slot, lane,
                                    mma_pv, tO1, tOrP_1b, tOrV, sNeedRes, sCmd, sCmdArg,
                                    ppb1, pb1_c, pcmd, cmd_p, o1_busy, o1_widx, o1_wph, o0_busy, o0_widx, sbuf1,
                                )
                                pv.consumer_release(sv_rel)
                                sv_rel.advance()

                        if o0_busy != Int32(0):
                            pcmd.sync_object_empty.wait(o0_widx, o0_wph)
                            o0_busy = Int32(0)
                        if o1_busy != Int32(0):
                            pcmd.sync_object_empty.wait(o1_widx, o1_wph)
                            o1_busy = Int32(0)

                        pq0.consumer_release(sq0c)
                        if const_expr(self.use_otf_rel):
                            pr0.consumer_release(sr0c)
                        if q1_waited != Int32(0):
                            pq1.consumer_release(sq1c)
                            if const_expr(self.use_otf_rel):
                                pr1.consumer_release(sr1c)
                        pcmd.producer_acquire(cmd_p)
                        if lane == Int32(0):
                            sCmd[cmd_p.index] = Int32(3)
                            sCmdArg[cmd_p.index] = Int32(0)
                        cute.arch.sync_warp()
                        cute.arch.fence_view_async_shared()
                        pcmd.producer_commit(cmd_p)
                        cmd_p.advance()

                    tm.relinquish_alloc_permit()
                    tmem_free_bar.arrive_and_wait()
                    tm.free(tmem_ptr)

                elif warp_idx == Int32(13):
                    (
                        b, kv_h, m_block, head_q,
                        q_start, q_len, kv_start, seqlen_k, past, region_sz,
                        q_local_0, has_q, min_pos_q, max_pos_q, r_start, num_active,
                    ) = self._compute_cta_meta(mCuQ, mCuK, num_m_blocks)
                    if num_active > Int32(0):
                        cp_kv = Int64(_EVICT_FIRST if self.evict_kv else _EVICT_NORMAL)
                        sQ = storage.sQ.get_tensor(sQ_layout.outer, swizzle=sQ_layout.inner)
                        thr_qk = mma_qk.get_slice(0)
                        sq0p = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
                        sq1p = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
                        skp = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.k_stages)

                        mQ_off = cute.domain_offset((q_start, 0, 0), mQ)
                        gQ0 = cute.local_tile(mQ_off[None, None, head_q], (_PREFILL_BM, _HEAD_DIM), (m_block * Int32(2), 0))
                        gQ1 = cute.local_tile(
                            mQ_off[None, None, head_q], (_PREFILL_BM, _HEAD_DIM), (m_block * Int32(2) + Int32(1), 0)
                        )
                        tQs0, tQg0 = cpasync.tma_partition(
                            tma_Q, 0, cute.make_layout(1),
                            cute.group_modes(sQ[None, None, None, 0], 0, 3),
                            cute.group_modes(thr_qk.partition_A(gQ0), 0, 3),
                        )
                        tQs1, tQg1 = cpasync.tma_partition(
                            tma_Q, 0, cute.make_layout(1),
                            cute.group_modes(sQ[None, None, None, 1], 0, 3),
                            cute.group_modes(thr_qk.partition_A(gQ1), 0, 3),
                        )
                        pq0.producer_acquire(sq0p)
                        cute.copy(tma_Q, tQg0, tQs0, tma_bar_ptr=pq0.producer_get_barrier(sq0p), cache_policy=Int64(_EVICT_FIRST))
                        sq0p.advance()
                        pq1.producer_acquire(sq1p)
                        cute.copy(tma_Q, tQg1, tQs1, tma_bar_ptr=pq1.producer_get_barrier(sq1p), cache_policy=Int64(_EVICT_FIRST))
                        sq1p.advance()

                        if const_expr(not self.is_paged):
                            sK_halves = storage.sK.get_tensor(
                                cute.make_layout((64, 64, 2, 2, self.k_stages), stride=(64, 1, 8192, 4096, 16384)),
                                swizzle=sK_layout.inner,
                            )
                            mK_off = cute.domain_offset((kv_start, 0, 0, 0), mK)
                            gK_all = cute.local_tile(mK_off[None, None, None, kv_h], (64, 64, 2), (None, 0, 0))
                            tKs, tKg = cpasync.tma_partition(
                                tma_K, 0, cute.make_layout(1),
                                cute.group_modes(sK_halves, 0, 3),
                                cute.group_modes(gK_all, 0, 3),
                            )
                        elif const_expr(self.page_size >= KV_TILE):
                            sK_halves = storage.sK.get_tensor(
                                cute.make_layout((64, 64, 2, 2, self.k_stages), stride=(64, 1, 8192, 4096, 16384)),
                                swizzle=sK_layout.inner,
                            )
                            tKs, tKg = cpasync.tma_partition(
                                tma_K, 0, cute.make_layout(1),
                                cute.group_modes(sK_halves, 0, 3),
                                cute.zipped_divide(mK, (64, 64, 2)),
                            )
                        else:
                            sK_paged = storage.sK.get_tensor(
                                cute.make_layout(
                                    (self.page_size, 64, 2, self.n_sub, 2, self.k_stages),
                                    stride=(64, 1, 8192, self.page_size * 64, 4096, 16384),
                                ),
                                swizzle=sK_layout.inner,
                            )
                            tKs, tKg = cpasync.tma_partition(
                                tma_K, 0, cute.make_layout(1),
                                cute.group_modes(sK_paged, 0, 3),
                                cute.zipped_divide(mK, (self.page_size, 64, 2)),
                            )

                        for slot in cutlass.range(0, num_active, unroll=1):
                            r_idx = r_start + slot
                            begin = r_idx * region_sz
                            end_r = begin + region_sz
                            end = seqlen_k if seqlen_k < (max_pos_q + Int32(1)) else (max_pos_q + Int32(1))
                            end = end if end < end_r else end_r
                            low_k = begin
                            if const_expr(self.is_local):
                                lo_w2 = min_pos_q - Int32(self.window_size - 1)
                                if lo_w2 > low_k:
                                    low_k = lo_w2
                            first_tile = low_k >> Int32(6)
                            last_tile = (end - Int32(1)) >> Int32(6)
                            n_tiles = last_tile - first_tile + Int32(1)
                            for t_p in cutlass.range(0, n_tiles, 2, unroll=1):
                                tile_a = first_tile + t_p
                                tile_b = (tile_a + Int32(1)) if ((t_p + Int32(1)) < n_tiles) else tile_a
                                pk.producer_acquire(skp)
                                bk = pk.producer_get_barrier(skp)
                                self._w13_load_k_half(0, tile_a, skp.index, b, kv_h, seqlen_k, cp_kv, bk, tma_K, tKs, tKg, mTable)
                                self._w13_load_k_half(1, tile_b, skp.index, b, kv_h, seqlen_k, cp_kv, bk, tma_K, tKs, tKg, mTable)
                                skp.advance()

                elif warp_idx == Int32(14):
                    (
                        b, kv_h, m_block, head_q,
                        q_start, q_len, kv_start, seqlen_k, past, region_sz,
                        q_local_0, has_q, min_pos_q, max_pos_q, r_start, num_active,
                    ) = self._compute_cta_meta(mCuQ, mCuK, num_m_blocks)
                    if num_active > Int32(0):
                        cp_kv = Int64(_EVICT_FIRST if self.evict_kv else _EVICT_NORMAL)
                        sV = storage.sV.get_tensor(sV_layout.outer, swizzle=sV_layout.inner)
                        thr_pv = mma_pv.get_slice(0)
                        svp = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.v_stages)
                        if const_expr(not self.is_paged):
                            mV_off = cute.domain_offset((0, kv_start, 0), mV)
                            gV_all = cute.local_tile(mV_off[None, None, kv_h], (_HEAD_DIM, KV_TILE), (0, None))
                            tVs, tVg = cpasync.tma_partition(
                                tma_V, 0, cute.make_layout(1),
                                cute.group_modes(sV, 0, 3),
                                cute.group_modes(thr_pv.partition_B(gV_all), 0, 3),
                            )
                        elif const_expr(self.page_size == 64):
                            gV = cute.local_tile(mV[None, None, kv_h, None], (_HEAD_DIM, 64, 1), (0, 0, None))
                            tVs, tVg = cpasync.tma_partition(
                                tma_V, 0, cute.make_layout(1),
                                cute.group_modes(sV, 0, 3),
                                cute.group_modes(thr_pv.partition_B(gV), 0, 3),
                            )
                        elif const_expr(self.page_size > KV_TILE):
                            gV = cute.local_tile(
                                mV[None, None, None, kv_h, None], (_HEAD_DIM, 64, 1, 1), (0, 0, None, None)
                            )
                            tVs, tVg = cpasync.tma_partition(
                                tma_V, 0, cute.make_layout(1),
                                cute.group_modes(sV, 0, 3),
                                cute.group_modes(thr_pv.partition_B(gV), 0, 3),
                            )
                        else:
                            sV_paged = storage.sV.get_tensor(
                                cute.make_layout(
                                    (64, self.page_size, 2, self.n_sub, self.v_stages),
                                    stride=(1, 64, 4096, self.page_size * 64, 8192),
                                ),
                                swizzle=sV_layout.inner,
                            )
                            tVs, tVg = cpasync.tma_partition(
                                tma_V, 0, cute.make_layout(1),
                                cute.group_modes(sV_paged, 0, 3),
                                cute.zipped_divide(mV, (64, self.page_size, 2)),
                            )

                        for slot in cutlass.range(0, num_active, unroll=1):
                            r_idx = r_start + slot
                            begin = r_idx * region_sz
                            end_r = begin + region_sz
                            end = seqlen_k if seqlen_k < (max_pos_q + Int32(1)) else (max_pos_q + Int32(1))
                            end = end if end < end_r else end_r
                            low_k = begin
                            if const_expr(self.is_local):
                                lo_w2 = min_pos_q - Int32(self.window_size - 1)
                                if lo_w2 > low_k:
                                    low_k = lo_w2
                            first_tile = low_k >> Int32(6)
                            last_tile = (end - Int32(1)) >> Int32(6)
                            n_tiles = last_tile - first_tile + Int32(1)
                            for t_i in cutlass.range(0, n_tiles, unroll=1):
                                tile = first_tile + t_i
                                pv.producer_acquire(svp)
                                bv = pv.producer_get_barrier(svp)
                                if const_expr(not self.is_paged):
                                    cute.copy(tma_V, tVg[None, tile], tVs[None, svp.index], tma_bar_ptr=bv, cache_policy=cp_kv)
                                elif const_expr(self.page_size == 64):
                                    p_id = mTable[b, tile]
                                    cute.copy(tma_V, tVg[None, 0, p_id], tVs[None, svp.index], tma_bar_ptr=bv, cache_policy=cp_kv)
                                elif const_expr(self.page_size > KV_TILE):
                                    p_id = mTable[b, tile >> Int32(self.page_tile_shift)]
                                    t_sub = tile & Int32(self.page_tile_mask)
                                    cute.copy(tma_V, tVg[None, 0, 0, t_sub, p_id], tVs[None, svp.index], tma_bar_ptr=bv, cache_policy=cp_kv)
                                else:
                                    lp = tile * Int32(self.n_sub)
                                    p0 = mTable[b, lp]
                                    tile_k0 = tile * Int32(64)
                                    for pg in cutlass.range_constexpr(self.n_sub):
                                        p_pg = mTable[b, lp + Int32(pg)] if (tile_k0 + Int32(pg * self.page_size) < seqlen_k) else p0
                                        cute.copy(tma_V, tVg[None, (0, 0, 0, kv_h, p_pg)], tVs[None, pg, svp.index], tma_bar_ptr=bv, cache_policy=cp_kv)
                                svp.advance()

                elif warp_idx == Int32(15):
                    if const_expr(self.use_otf_rel):
                        (
                            b, kv_h, m_block, head_q,
                            q_start, q_len, kv_start, seqlen_k, past, region_sz,
                            q_local_0, has_q, min_pos_q, max_pos_q, r_start, num_active,
                        ) = self._compute_cta_meta(mCuQ, mCuK, num_m_blocks)
                        if num_active > Int32(0):
                            sR_t = storage.sR.get_tensor(sR_layout.outer, swizzle=sR_layout.inner)
                            sRP_t = storage.sRP.get_tensor(sRP_layout.outer, swizzle=sRP_layout.inner)
                            thr_rel = mma_qk.get_slice(0)
                            sr0_p = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
                            sr1_p = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
                            srp_p = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)

                            mR_off = cute.domain_offset((q_start, 0, 0), mRel)
                            gR0 = cute.local_tile(mR_off[None, None, head_q], (_PREFILL_BM, D_REL), (m_block * Int32(2), 0))
                            gR1 = cute.local_tile(
                                mR_off[None, None, head_q], (_PREFILL_BM, D_REL), (m_block * Int32(2) + Int32(1), 0)
                            )
                            tRs0, tRg0 = cpasync.tma_partition(
                                tma_R, 0, cute.make_layout(1),
                                cute.group_modes(sR_t[None, None, None, 0], 0, 3),
                                cute.group_modes(thr_rel.partition_A(gR0), 0, 3),
                            )
                            tRs1, tRg1 = cpasync.tma_partition(
                                tma_R, 0, cute.make_layout(1),
                                cute.group_modes(sR_t[None, None, None, 1], 0, 3),
                                cute.group_modes(thr_rel.partition_A(gR1), 0, 3),
                            )
                            pr0.producer_acquire(sr0_p)
                            cute.copy(
                                tma_R, tRg0, tRs0, tma_bar_ptr=pr0.producer_get_barrier(sr0_p),
                                cache_policy=Int64(_EVICT_FIRST),
                            )
                            sr0_p.advance()
                            pr1.producer_acquire(sr1_p)
                            cute.copy(
                                tma_R, tRg1, tRs1, tma_bar_ptr=pr1.producer_get_barrier(sr1_p),
                                cache_policy=Int64(_EVICT_FIRST),
                            )
                            sr1_p.advance()

                            wg0_has_q = q_local_0 < q_len
                            min_pos_q0 = past + q_local_0
                            q_last_q0 = q_local_0 + Int32(_PREFILL_BM)
                            q_last_q0 = q_last_q0 if q_last_q0 < q_len else q_len
                            max_pos_q0 = past + q_last_q0 - Int32(1)
                            q_local_1 = q_local_0 + Int32(_PREFILL_BM)
                            wg1_has_q = q_local_1 < q_len
                            min_pos_q1 = past + q_local_1
                            q_last_q1 = q_local_1 + Int32(_PREFILL_BM)
                            q_last_q1 = q_last_q1 if q_last_q1 < q_len else q_len
                            max_pos_q1 = past + q_last_q1 - Int32(1)

                            for slot in cutlass.range(0, num_active, unroll=1):
                                r_idx = r_start + slot
                                begin = r_idx * region_sz
                                end_r = begin + region_sz
                                end = seqlen_k if seqlen_k < (max_pos_q + Int32(1)) else (max_pos_q + Int32(1))
                                end = end if end < end_r else end_r
                                low_k = begin
                                if const_expr(self.is_local):
                                    lo_w2 = min_pos_q - Int32(self.window_size - 1)
                                    if lo_w2 > low_k:
                                        low_k = lo_w2
                                first_tile = low_k >> Int32(6)
                                last_tile = (end - Int32(1)) >> Int32(6)
                                n_tiles = last_tile - first_tile + Int32(1)
                                if (end - Int32(1)) >= (min_pos_q0 - Int32(self.rel_extent - 1)):
                                    for t_p in cutlass.range(0, n_tiles, 2, unroll=1):
                                        tile_a = first_tile + t_p
                                        has_b = (t_p + Int32(1)) < n_tiles
                                        srp_p = self._w15_load_rel_q(
                                            tile_a, has_b, wg0_has_q, min_pos_q0, max_pos_q0,
                                            mRelProjT, tma_RP, thr_rel, sRP_t, prp, srp_p,
                                        )
                                        srp_p = self._w15_load_rel_q(
                                            tile_a, has_b, wg1_has_q, min_pos_q1, max_pos_q1,
                                            mRelProjT, tma_RP, thr_rel, sRP_t, prp, srp_p,
                                        )

# ============================================================================
# Offline-Capable Fake-Tensor Compilation & Persistent AOT Cache
# ============================================================================


def _source_files() -> tuple[Path, ...]:
    files = [Path(__file__), Path(__file__).with_name("spec.py")]
    if _cute_ptx_math is not None:
        files.append(Path(_cute_ptx_math.__file__))
    if _cute_ptx_mem is not None:
        files.append(Path(_cute_ptx_mem.__file__))
    return tuple(files)


def _compile_decode_kernel(
    *,
    gqa: int,
    region_size: int,
    page_size: int,
    is_local: bool,
    variant: int,
    has_gate: bool,
    store_lse: bool,
    use_otf_rel: bool,
    is_single_q: bool,
    cluster_size: int = 1,
    extra_options: str = "",
    use_aot_cache: bool = True,
) -> Any:
    if not _HAS_CUTE_SM100:
        raise RuntimeError("CUTLASS CuTe DSL is required for Inkling-2 SM100 decode")
    kv_stages = 2 if is_local else 1
    key = (
        "inkling2_decode_sm100_v4_tc_otf",
        gqa,
        region_size,
        page_size,
        bool(is_local),
        variant,
        bool(has_gate),
        bool(store_lse),
        bool(use_otf_rel),
        bool(is_single_q),
        int(cluster_size),
        kv_stages,
        extra_options,
    )
    if use_aot_cache and not extra_options:
        cached = _DECODE_CACHE.get(key)
        if cached is not None:
            return cached

    compile_opts = ("--enable-tvm-ffi " + extra_options).strip()

    def _build():
        mod = Inkling2DecodeSm100(
            gqa=gqa,
            region_size=region_size,
            page_size=page_size,
            is_local=is_local,
            variant=variant,
            has_gate=has_gate,
            store_lse=store_lse,
            use_otf_rel=use_otf_rel,
            is_single_q=is_single_q,
            cluster_size=cluster_size,
            k_stages=kv_stages,
            v_stages=kv_stages,
        )
        cu_stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
        rel_d = D_REL if use_otf_rel else REL_EXTENT
        fq = make_fake_3d_bf16(_HEAD_DIM)
        fk = make_fake_4d_bf16(page_size, _HEAD_DIM)
        fv = make_fake_4d_bf16(page_size, _HEAD_DIM)
        frel = make_fake_3d_bf16(rel_d, align_d0=1, align_d1=1, assumed_align=2)
        frel_proj_t = cute.runtime.make_fake_tensor(
            BFloat16, (REL_EXTENT, D_REL), stride=(D_REL, 1), assumed_align=16
        )
        fsinks = make_fake_2d(BFloat16, assumed_align=2)
        fgate = make_fake_3d_bf16(_HEAD_DIM, align_d0=1, align_d1=1, assumed_align=2)
        fout = make_fake_3d_bf16(_HEAD_DIM, align_d0=1, align_d1=1, assumed_align=2)
        flse = make_fake_2d(Float32, assumed_align=4)
        fp0 = cute.runtime.make_fake_tensor(
            Float32,
            (cute.sym_int32(), cute.sym_int32(), cute.sym_int32(), _HEAD_DIM),
            stride=(cute.sym_int64(), cute.sym_int64(), cute.sym_int64(), 1),
            assumed_align=16,
        )
        fl0 = cute.runtime.make_fake_tensor(
            Float32,
            (cute.sym_int32(), cute.sym_int32(), cute.sym_int32()),
            stride=(cute.sym_int64(), cute.sym_int64(), 1),
            assumed_align=4,
        )
        ftab = make_fake_2d(Int32, assumed_align=4)
        fuk = make_fake_1d(Int32, assumed_align=4, compact=True)
        fcuq = make_fake_1d(Int32, assumed_align=4, compact=True)
        return cute.compile(
            mod,
            fq,
            fk,
            fv,
            frel,
            frel_proj_t,
            fsinks,
            fgate,
            fout,
            flse,
            fp0,
            fl0,
            ftab,
            fuk,
            fcuq,
            Float32(1.0),
            Float32(1.0),
            Int32(1),
            Int32(1),
            Int32(1),
            Int32(1),
            cu_stream,
            options=compile_opts,
        )

    with _COMPILE_LOCK:
        if use_aot_cache and not extra_options:
            cached = _DECODE_CACHE.get(key)
            if cached is not None:
                return cached
        fn = load_or_compile_cute_aot(
            key_parts=key,
            source_files=_source_files(),
            compile_options=compile_opts,
            cuda_arch="sm_100a",
            enable_tvm_ffi=True,
            enabled=use_aot_cache and not extra_options,
            build_fn=_build,
        )
        if use_aot_cache and not extra_options:
            _DECODE_CACHE[key] = fn
        return fn


def _compile_merge_kernel(
    *,
    has_gate: bool,
    store_lse: bool,
    use_pdl: bool = True,
    extra_options: str = "",
    use_aot_cache: bool = True,
) -> Any:
    if not _HAS_CUTE_SM100:
        raise RuntimeError("CUTLASS CuTe DSL is required for Inkling-2 SM100 merge")
    key = ("inkling2_merge_sm100_v3_warp32", bool(has_gate), bool(store_lse), bool(use_pdl), extra_options)
    if use_aot_cache and not extra_options:
        cached = _MERGE_CACHE.get(key)
        if cached is not None:
            return cached

    compile_opts = ("--enable-tvm-ffi " + extra_options).strip()

    def _build():
        mod = Inkling2OrderedMergeSm100(
            has_gate=has_gate, store_lse=store_lse, use_pdl=use_pdl
        )
        cu_stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
        fp0 = cute.runtime.make_fake_tensor(
            Float32,
            (cute.sym_int32(), cute.sym_int32(), cute.sym_int32(), _HEAD_DIM),
            stride=(cute.sym_int64(), cute.sym_int64(), cute.sym_int64(), 1),
            assumed_align=16,
        )
        fl0 = cute.runtime.make_fake_tensor(
            Float32,
            (cute.sym_int32(), cute.sym_int32(), cute.sym_int32()),
            stride=(cute.sym_int64(), cute.sym_int64(), 1),
            assumed_align=4,
        )
        fsinks = make_fake_2d(BFloat16, assumed_align=2)
        fgate = make_fake_3d_bf16(_HEAD_DIM, align_d0=1, align_d1=1, assumed_align=2)
        fout = make_fake_3d_bf16(_HEAD_DIM, align_d0=1, align_d1=1, assumed_align=2)
        flse = make_fake_2d(Float32, assumed_align=4)
        return cute.compile(
            mod,
            fp0,
            fl0,
            fsinks,
            fgate,
            fout,
            flse,
            Int32(1),
            Int32(1),
            Int32(1),
            cu_stream,
            options=compile_opts,
        )

    with _COMPILE_LOCK:
        if use_aot_cache and not extra_options:
            cached = _MERGE_CACHE.get(key)
            if cached is not None:
                return cached
        fn = load_or_compile_cute_aot(
            key_parts=key,
            source_files=_source_files(),
            compile_options=compile_opts,
            cuda_arch="sm_100a",
            enable_tvm_ffi=True,
            enabled=use_aot_cache and not extra_options,
            build_fn=_build,
        )
        if use_aot_cache and not extra_options:
            _MERGE_CACHE[key] = fn
        return fn


def _compile_prefill_kernel(
    *,
    gqa: int,
    region_size: int,
    is_local: bool,
    is_paged: bool,
    page_size: int,
    has_gate: bool,
    store_lse: bool,
    store_osink: bool,
    use_otf_rel: bool,
    extra_options: str = "",
    use_aot_cache: bool = True,
) -> Any:
    if not _HAS_CUTE_SM100:
        raise RuntimeError("CUTLASS CuTe DSL is required for Inkling-2 SM100 prefill")
    eff_page = int(page_size) if is_paged else 1
    eff_osink = bool(store_osink and has_gate)
    use_dual_q = not is_local
    if use_dual_q:
        # 4-WG (512T) q_stage=2 BN=128 staggered Full prefill (0 spills, <= 226.4 KiB <= 227 KiB)
        k_stages, v_stages, rel_stages = (1, 2, 1)
        tag = (
            "inkling2_prefill_sm100_v20_dualq_tc_otf"
            if use_otf_rel
            else "inkling2_prefill_sm100_v14_dualq_full"
        )
    elif use_otf_rel:
        k_stages, v_stages, rel_stages = (1, 3, 1)
        tag = "inkling2_prefill_sm100_v14_tc_otf_3slot_epi"
    else:
        # 3-WG (384T) q_stage=1 BN=128 SWA prefill: 2x sK_128 + 3x sV_64 + 2x (136,8) TMA sRel = 221.8 KiB
        k_stages, v_stages, rel_stages = (2, 3, 2)
        tag = "inkling2_prefill_sm100_v10_bn128_rel136_epi"
    key = (
        tag,
        gqa,
        region_size,
        bool(is_local),
        bool(is_paged),
        eff_page,
        bool(has_gate),
        bool(store_lse),
        eff_osink,
        bool(use_otf_rel),
        k_stages,
        v_stages,
        rel_stages,
        extra_options,
    )
    if use_aot_cache and not extra_options:
        cached = _PREFILL_CACHE.get(key)
        if cached is not None:
            return cached

    compile_opts = ("--enable-tvm-ffi " + extra_options).strip()

    def _build():
        if use_dual_q:
            mod = Inkling2PrefillDualQSm100(
                gqa=gqa,
                region_size=region_size,
                is_local=is_local,
                is_paged=is_paged,
                page_size=eff_page,
                has_gate=has_gate,
                store_lse=store_lse,
                store_osink=eff_osink,
                use_otf_rel=use_otf_rel,
                k_stages=k_stages,
                v_stages=v_stages,
            )
        else:
            mod = Inkling2PrefillSm100(
                gqa=gqa,
                region_size=region_size,
                is_local=is_local,
                is_paged=is_paged,
                page_size=eff_page,
                has_gate=has_gate,
                store_lse=store_lse,
                store_osink=eff_osink,
                use_otf_rel=use_otf_rel,
                k_stages=k_stages,
                v_stages=v_stages,
                rel_stages=rel_stages,
            )
        cu_stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
        rel_d = D_REL if use_otf_rel else REL_EXTENT
        fq = make_fake_3d_bf16(_HEAD_DIM)
        fk = make_fake_4d_bf16(eff_page, _HEAD_DIM) if is_paged else make_fake_3d_bf16(_HEAD_DIM)
        fv = make_fake_4d_bf16(eff_page, _HEAD_DIM) if is_paged else make_fake_3d_bf16(_HEAD_DIM)
        frel = make_fake_3d_bf16(rel_d, align_d0=8, align_d1=8, assumed_align=16)
        frel_proj_t = cute.runtime.make_fake_tensor(
            BFloat16, (REL_EXTENT, D_REL), stride=(D_REL, 1), assumed_align=16
        )
        fsinks = make_fake_2d(BFloat16, assumed_align=2)
        fgate = make_fake_3d_bf16(_HEAD_DIM, align_d0=8, align_d1=8, assumed_align=16)
        fout = make_fake_3d_bf16(_HEAD_DIM, align_d0=8, align_d1=8, assumed_align=16)
        flse = make_fake_2d(Float32, assumed_align=4)
        fosink = make_fake_3d_bf16(_HEAD_DIM, align_d0=8, align_d1=8, assumed_align=16)
        fcuq = make_fake_1d(Int32, assumed_align=4, compact=True)
        fcuk = make_fake_1d(Int32, assumed_align=4, compact=True)
        ftab = make_fake_2d(Int32, assumed_align=4)
        return cute.compile(
            mod,
            fq,
            fk,
            fv,
            frel,
            frel_proj_t,
            fsinks,
            fgate,
            fout,
            flse,
            fosink,
            fcuq,
            fcuk,
            ftab,
            Float32(1.0),
            Float32(1.0),
            Int32(1),
            Int32(1),
            Int32(1),
            cu_stream,
            options=compile_opts,
        )

    with _COMPILE_LOCK:
        if use_aot_cache and not extra_options:
            cached = _PREFILL_CACHE.get(key)
            if cached is not None:
                return cached
        fn = load_or_compile_cute_aot(
            key_parts=key,
            source_files=_source_files(),
            compile_options=compile_opts,
            cuda_arch="sm_100a",
            enable_tvm_ffi=True,
            enabled=use_aot_cache and not extra_options,
            build_fn=_build,
        )
        if use_aot_cache and not extra_options:
            _PREFILL_CACHE[key] = fn
        return fn


# ============================================================================
# Public Runtime Launchers (Cache-Hit-Safe torch.cuda.set_device Guards)
# ============================================================================


_CUDA_MAX_GRID_X: int = (1 << 31) - 1


def _inkling2_prefill_batch_chunk_size(batch: int, num_m_blocks: int, gqa: int) -> int:
    """Return max batch elements per launch keeping ``B_chunk * num_m_blocks * gqa <= INT32_MAX``."""
    per_batch_ctas = int(num_m_blocks) * int(gqa)
    if per_batch_ctas <= 0:
        return max(1, int(batch))
    if per_batch_ctas > _CUDA_MAX_GRID_X:
        raise ValueError(
            f"Inkling-2 prefill per-document CTA product num_m_blocks*gqa={per_batch_ctas} "
            f"exceeds CUDA gridDim.x limit {_CUDA_MAX_GRID_X}"
        )
    return max(1, _CUDA_MAX_GRID_X // per_batch_ctas)


def launch_inkling2_cute_prefill_varlen(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel_logits: torch.Tensor | None,
    sinks: torch.Tensor,
    gate: torch.Tensor | None,
    out: torch.Tensor,
    lse: torch.Tensor | None,
    o_sink: torch.Tensor | None,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    *,
    is_local: bool,
    region_size: int,
    softmax_scale: float,
    r_eff: torch.Tensor | None = None,
    rel_proj: torch.Tensor | None = None,
) -> None:
    """Launch SM100 CuTe ``Inkling2PrefillSm100`` on packed contiguous varlen inputs."""
    torch.cuda.set_device(q.device)
    hq, hkv = int(q.shape[1]), int(k.shape[1])
    gqa = hq // hkv
    batch = int(cu_seqlens_q.shape[0]) - 1
    use_otf = rel_logits is None
    cta_bm = _PREFILL_DUALQ_CTA_BM if (not is_local) else _PREFILL_BM
    num_m_blocks = (int(max_seqlen_q) + cta_bm - 1) // cta_bm
    if batch <= 0 or num_m_blocks <= 0:
        return
    dummies = _get_dummies(q.device)
    rel_arg = r_eff if use_otf else rel_logits
    assert rel_arg is not None
    rel_proj_t = rel_proj.transpose(0, 1).contiguous() if use_otf and rel_proj is not None else dummies["rel_proj_t"]
    has_gate = gate is not None
    store_lse = lse is not None
    store_osink = bool(o_sink is not None and has_gate)

    fn = _compile_prefill_kernel(
        gqa=gqa,
        region_size=region_size,
        is_local=is_local,
        is_paged=False,
        page_size=1,
        has_gate=has_gate,
        store_lse=store_lse,
        store_osink=store_osink,
        use_otf_rel=use_otf,
    )
    max_batch = _inkling2_prefill_batch_chunk_size(batch, num_m_blocks, gqa)
    for b0 in range(0, batch, max_batch):
        b1 = min(batch, b0 + max_batch)
        fn(
            q,
            k,
            v,
            rel_arg,
            rel_proj_t,
            sinks,
            gate if has_gate else out,
            out,
            lse if store_lse else dummies["lse"],
            o_sink if store_osink else out,
            cu_seqlens_q[b0 : b1 + 1],
            cu_seqlens_k[b0 : b1 + 1],
            dummies["bt"],
            float(1.0 / softmax_scale),
            float(softmax_scale * LOG2_E),
            b1 - b0,
            hq,
            num_m_blocks,
        )


def launch_inkling2_cute_prefill_paged(
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    rel_logits: torch.Tensor | None,
    sinks: torch.Tensor,
    gate: torch.Tensor | None,
    out: torch.Tensor,
    lse: torch.Tensor | None,
    cu_seqlens_q: torch.Tensor,
    seqused_k: torch.Tensor,
    block_table: torch.Tensor,
    max_seqlen_q: int,
    *,
    is_local: bool,
    region_size: int,
    softmax_scale: float,
    r_eff: torch.Tensor | None = None,
    rel_proj: torch.Tensor | None = None,
) -> None:
    """Launch SM100 CuTe ``Inkling2PrefillSm100`` on paged KV caches."""
    torch.cuda.set_device(q.device)
    hq, hkv = int(q.shape[1]), int(key_cache.shape[2])
    gqa = hq // hkv
    page_size = int(key_cache.shape[1])
    batch = int(seqused_k.shape[0])
    use_otf = rel_logits is None
    cta_bm = _PREFILL_DUALQ_CTA_BM if (not is_local) else _PREFILL_BM
    num_m_blocks = (int(max_seqlen_q) + cta_bm - 1) // cta_bm
    if batch <= 0 or num_m_blocks <= 0:
        return
    dummies = _get_dummies(q.device)
    rel_arg = r_eff if use_otf else rel_logits
    assert rel_arg is not None
    rel_proj_t = rel_proj.transpose(0, 1).contiguous() if use_otf and rel_proj is not None else dummies["rel_proj_t"]
    has_gate = gate is not None
    store_lse = lse is not None

    fn = _compile_prefill_kernel(
        gqa=gqa,
        region_size=region_size,
        is_local=is_local,
        is_paged=True,
        page_size=page_size,
        has_gate=has_gate,
        store_lse=store_lse,
        store_osink=False,
        use_otf_rel=use_otf,
    )
    max_batch = _inkling2_prefill_batch_chunk_size(batch, num_m_blocks, gqa)
    for b0 in range(0, batch, max_batch):
        b1 = min(batch, b0 + max_batch)
        fn(
            q,
            key_cache,
            value_cache,
            rel_arg,
            rel_proj_t,
            sinks,
            gate if has_gate else out,
            out,
            lse if store_lse else dummies["lse"],
            out,
            cu_seqlens_q[b0 : b1 + 1],
            seqused_k[b0:b1],
            block_table[b0:b1],
            float(1.0 / softmax_scale),
            float(softmax_scale * LOG2_E),
            b1 - b0,
            hq,
            num_m_blocks,
        )


def launch_inkling2_cute_decode_paged(
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    rel_logits: torch.Tensor | None,
    sinks: torch.Tensor,
    gate: torch.Tensor | None,
    out: torch.Tensor,
    lse: torch.Tensor | None,
    cu_seqlens_q: torch.Tensor,
    seqused_k: torch.Tensor,
    block_table: torch.Tensor,
    *,
    is_local: bool,
    region_size: int,
    softmax_scale: float,
    is_single_q: bool,
    split_mode: bool,
    nc: int = 1,
    max_slots: int = 1,
    partial_o: torch.Tensor | None = None,
    partial_lse: torch.Tensor | None = None,
    r_eff: torch.Tensor | None = None,
    rel_proj: torch.Tensor | None = None,
) -> None:
    """Launch SM100 CuTe ``Inkling2DecodeSm100`` (+ PDL ``Inkling2OrderedMergeSm100`` when split)."""
    torch.cuda.set_device(q.device)
    total_q, hq = int(q.shape[0]), int(q.shape[1])
    page_size, hkv = int(key_cache.shape[1]), int(key_cache.shape[2])
    gqa = hq // hkv
    batch = int(seqused_k.shape[0])
    if total_q <= 0 or batch <= 0:
        return
    use_otf = rel_logits is None
    dummies = _get_dummies(q.device)
    rel_arg = r_eff if use_otf else rel_logits
    assert rel_arg is not None
    rel_proj_t = rel_proj.transpose(0, 1).contiguous() if use_otf and rel_proj is not None else dummies["rel_proj_t"]
    has_gate = gate is not None
    store_lse = lse is not None
    sm_cnt = _sm_count_arch(q.device)

    # SWA single-Q decode: use 4-CTA SM100 DSMEM cluster fold (0 HBM scratch, 0 merge, 4x CTAs)
    max_swa_slots = (W_SWA + int(region_size) - 1) // int(region_size) + 1
    use_cluster4 = bool(
        is_local
        and is_single_q
        and (max_swa_slots <= 5)
        and (batch * hkv <= sm_cnt * 2)
    )
    if use_cluster4:
        variant = 4
        cluster_size = 4
        eff_split = False
        eff_nc = 1
    else:
        variant = 3 if split_mode else 4
        cluster_size = 1
        eff_split = bool(split_mode)
        if eff_split:
            # Wave-fill 4 CTAs/SM for zero-TMEM 128-thread decode while avoiding tail imbalance
            base_work = max(batch * hkv, 1)
            target_nc = max(int(nc), (4 * sm_cnt) // base_work)
            target_nc = min(int(max_slots), max(1, target_nc))
            per_cta = (int(max_slots) + target_nc - 1) // target_nc
            eff_nc = (int(max_slots) + per_cta - 1) // per_cta
        else:
            eff_nc = 1

    fn_dec = _compile_decode_kernel(
        gqa=gqa,
        region_size=region_size,
        page_size=page_size,
        is_local=is_local,
        variant=variant,
        has_gate=has_gate,
        store_lse=store_lse,
        use_otf_rel=use_otf,
        is_single_q=is_single_q,
        cluster_size=cluster_size,
    )
    po_arg = partial_o if eff_split and partial_o is not None else dummies["po"]
    pl_arg = partial_lse if eff_split and partial_lse is not None else dummies["pl"]
    fn_dec(
        q,
        key_cache,
        value_cache,
        rel_arg,
        rel_proj_t,
        sinks,
        gate if has_gate else out,
        out,
        lse if store_lse else dummies["lse"],
        po_arg,
        pl_arg,
        block_table,
        seqused_k,
        cu_seqlens_q,
        float(1.0 / softmax_scale),
        float(softmax_scale * LOG2_E),
        batch,
        hkv,
        int(eff_nc),
        int(max_slots),
    )

    if eff_split:
        fn_merge = _compile_merge_kernel(has_gate=has_gate, store_lse=store_lse, use_pdl=True)
        fn_merge(
            po_arg,
            pl_arg,
            sinks,
            gate if has_gate else out,
            out,
            lse if store_lse else dummies["lse"],
            total_q,
            hq,
            int(max_slots),
        )


def precompile_inkling2_attention_cute(
    device: torch.device | None = None,
    *,
    page_sizes: Sequence[int] = (16, 64, 256),
    include_otf_rel: bool = True,
    use_aot_cache: bool = True,
) -> dict[str, int]:
    """Precompile Inkling-2-Small SM100 CuTe attention AOT binaries (works offline on CPU!).

    Hook for ``tools/precompile_kernels.py`` (pass ``device`` on GPU or ``None`` for
    offline CPU ``sm_100a`` compilation).
    """
    if device is not None and device.type == "cuda":
        torch.cuda.set_device(device)
    if not _HAS_CUTE_SM100:
        raise RuntimeError("CUTLASS CuTe DSL is required to precompile Inkling-2 SM100 attention")

    counts = {"decode": 0, "merge": 0, "prefill_varlen": 0, "prefill_paged": 0}
    otf_modes = (False, True) if include_otf_rel else (False,)
    layer_modes = ((False, R_GLOBAL), (True, R_SWA))

    # 1. Merge kernels (PDL, gated/ungated x lse)
    for has_gate in (True, False):
        for store_lse in (False, True):
            _compile_merge_kernel(
                has_gate=has_gate, store_lse=store_lse, use_pdl=True, use_aot_cache=use_aot_cache
            )
            counts["merge"] += 1

    # 2. Paged Decode kernels (production GQA=6, gated, single-token fast path + SWA cluster-4)
    for is_local, r_size in layer_modes:
        for page_size in page_sizes:
            for variant in (4, 3):
                for use_otf in otf_modes:
                    _compile_decode_kernel(
                        gqa=_DEFAULT_GQA,
                        region_size=r_size,
                        page_size=int(page_size),
                        is_local=is_local,
                        variant=variant,
                        has_gate=True,
                        store_lse=False,
                        use_otf_rel=use_otf,
                        is_single_q=True,
                        cluster_size=1,
                        use_aot_cache=use_aot_cache,
                    )
                    counts["decode"] += 1
            if is_local:
                for use_otf in otf_modes:
                    _compile_decode_kernel(
                        gqa=_DEFAULT_GQA,
                        region_size=r_size,
                        page_size=int(page_size),
                        is_local=True,
                        variant=4,
                        has_gate=True,
                        store_lse=False,
                        use_otf_rel=use_otf,
                        is_single_q=True,
                        cluster_size=4,
                        use_aot_cache=use_aot_cache,
                    )
                    counts["decode"] += 1

    # 3. Varlen Prefill / Training Forward kernels (GQA=6, gated, store_lse + store_osink)
    for is_local, r_size in layer_modes:
        for use_otf in otf_modes:
            for store_train in (False, True):
                _compile_prefill_kernel(
                    gqa=_DEFAULT_GQA,
                    region_size=r_size,
                    is_local=is_local,
                    is_paged=False,
                    page_size=1,
                    has_gate=True,
                    store_lse=store_train,
                    store_osink=store_train,
                    use_otf_rel=use_otf,
                    use_aot_cache=use_aot_cache,
                )
                counts["prefill_varlen"] += 1

    # 4. Paged Prefill kernels (GQA=6, gated, inference)
    for is_local, r_size in layer_modes:
        for page_size in page_sizes:
            for use_otf in otf_modes:
                _compile_prefill_kernel(
                    gqa=_DEFAULT_GQA,
                    region_size=r_size,
                    is_local=is_local,
                    is_paged=True,
                    page_size=int(page_size),
                    has_gate=True,
                    store_lse=False,
                    store_osink=False,
                    use_otf_rel=use_otf,
                    use_aot_cache=use_aot_cache,
                )
                counts["prefill_paged"] += 1

    return counts


__all__ = [
    "Inkling2DecodeSm100",
    "Inkling2OrderedMergeSm100",
    "Inkling2PrefillSm100",
    "can_use_inkling2_cute_paged",
    "can_use_inkling2_cute_varlen",
    "inkling2_dot16_otf_reference",
    "is_inkling2_cute_sm100_available",
    "launch_inkling2_cute_decode_paged",
    "launch_inkling2_cute_prefill_paged",
    "launch_inkling2_cute_prefill_varlen",
    "precompile_inkling2_attention_cute",
]
