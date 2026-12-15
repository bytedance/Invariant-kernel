# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Standalone SM100 CuTe implementation of the Qwen3.8 F O projection.

The official checkpoint/FSDP Parameter remains contiguous ``[2560, 6144]``.
Computes four increasing-K1536 FP32 accumulator leaves via SM100 ``tcgen05`` UMMA
and TMA A/B loads / D stores, casts every leaf to BF16, and evaluates the fixed
BF16 tree ``(leaf0 + leaf1) + (leaf2 + leaf3)``.

Physical schedule (SM100 v5 zero-spill, wave-balanced):
- Decode tiny-M (``M <= 32, output_leaf == -1``): single-wave 4-leaf batched
  swapped-AB ``W @ X^T`` QuACK ``GemmDefaultSm100`` (``128x32, tile_k=64, use_pdl=True``,
  ``4 * 20 = 80 <= 148`` SMs) over zero-copy ``[4, 2560, 1536]``/``[4, M, 1536]``
  TMA views + reusable per-device scratch + fused PDL BF16 tree reducer (``BLOCK=1024``).
- Decode batch-64 (``32 < M <= 64, output_leaf == -1``): single-wave 4-leaf batched
  QuACK ``GemmDefaultSm100`` (``64x80, tile_k=128, use_pdl=True``, ``4 * 32 = 128``
  exact N-tiles in 1 wave) + fused PDL BF16 tree reducer.
- Decode batch-128 (``64 < M <= 128, output_leaf == -1``): single-wave 4-leaf
  batched QuACK ``GemmDefaultSm100`` (``128x80, tile_k=64, use_pdl=True``, ``4 * 32 = 128``
  exact N-tiles in 1 wave) + fused PDL BF16 tree reducer.
- High-concurrency decode / short prefill (``128 < M <= 640``): workspace-free
  non-persistent 2-CTA virtual 4-leaf kernels wave-balanced to 148 SMs:
  ``128x64`` swapped-AB ``tile_k=128`` (``M <= 192``, ``120`` CTAs),
  ``128x96`` direct (``192 < M <= 256``, ``108`` CTAs),
  ``128x128`` ``cluster=(2,2)`` (``256 < M <= 384``, ``120`` CTAs),
  ``128x160`` ``cluster=(2,2)`` (``384 < M <= 512``, ``128`` CTAs), and
  ``128x192`` ``cluster=(2,1)`` (``512 < M <= 640``, ``140`` CTAs — eliminates the ``512->513`` cliff).
- Short prefill (``640 < M <= 2048``): workspace-free swapped-AB 2-CTA CLC
  ``256x160`` (``256`` along ``N=2560`` = 10 exact tiles, ``160`` along ``M``;
  ``M=1024`` & ``M=1025`` both run in 1 wave = 140 CTAs with zero ``+1`` cliff).
- Medium-short prefill (``2048 < M <= 6144``): workspace-free swapped-AB 2-CTA
  CLC ``256x192`` (``M=4096`` = ``10 * 22 * 2 = 440`` CTAs = 99.1% of 3 waves).
- Mid prefill (``6144 < M <= 32768``): workspace-free 2-CTA CLC ``256x160``
  (``acc_stages=3, Heuristic, swizzle=8, evict_b="last"``).
- Long prefill (``32768 < M <= 98304``): workspace-free swapped-AB 2-CTA CLC
  ``256x256`` (``acc_stages=2, Heuristic, swizzle=8, evict_a="last"``).
- Very long prefill (``M > 98304``): workspace-free 2-CTA CLC ``256x256``
  (``acc_stages=2, AlongN, swizzle=16, evict_a="first", evict_b="last"``).
- Compiled kernels are persisted to local NVMe via ``_cute_aot_cache``.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

import torch
import triton
import triton.language as tl


QWEN38_CUTE_DSL_VERSION = "4.7.1"
_SUPPORTED_CUTE_DSL_VERSIONS = frozenset({"4.6.2", "4.7.1"})
QWEN38_O_PROJECTION_HIDDEN = 2560
QWEN38_O_PROJECTION_K = 6144
QWEN38_O_PROJECTION_LEAF_K = 1536
QWEN38_O_PROJECTION_LEAVES = 4
QWEN38_O_PROJECTION_DECODE_TINY_MAX_M = 32
QWEN38_O_PROJECTION_DECODE_SMALL_MAX_M = 64
QWEN38_O_PROJECTION_DECODE_MAX_M = 128
QWEN38_O_PROJECTION_MMA_TILES = (
    (128, 32),
    (128, 80),
    (256, 160),
    (256, 192),
    (256, 256),
)
QWEN38_O_PROJECTION_CLUSTER = (2, 1)

# Spec tuple: (tile_m, tile_n, mode_tag, swizzle, evict_a, swapped_ab, cluster_n, tile_k, persistent)
# mode_tag: "decode_pdl" (batched 4-leaf + PDL tree) or raster tag ("M", "N", "H")
# evict_a: False (default), True (evict_a="first"), or "last_first" (evict_a="last", evict_b="first")
_SpecTuple = tuple[int, int, str, int, bool | str, bool, int, int, bool]
_PRODUCTION_SPECS: tuple[_SpecTuple, ...] = (
    (128, 32, "decode_pdl", 8, False, True, 1, 64, True),
    (64, 80, "decode_pdl", 8, False, False, 1, 128, True),
    (128, 80, "decode_pdl", 8, False, False, 1, 64, True),
    (128, 64, "H", 1, "first_last", True, 1, 128, False),
    (128, 96, "H", 1, False, False, 1, 64, False),
    (128, 128, "H", 1, "last_first", False, 2, 64, False),
    (128, 160, "H", 1, "last_first", False, 2, 64, False),
    (128, 192, "H", 1, "last_first", False, 1, 64, False),
    (256, 160, "M", 1, False, True, 1, 64, True),
    (256, 192, "M", 1, False, True, 1, 64, True),
    (256, 160, "H", 8, False, False, 1, 64, True),
    (256, 256, "H", 8, False, True, 1, 64, True),
    (256, 256, "N", 16, True, False, 1, 64, True),
)
_COMPILED_SPECS: set[tuple[int, int, _SpecTuple, int, int, int]] = set()
_DECODE_SCRATCH: dict[int, torch.Tensor] = {}


@dataclass(frozen=True)
class _LeanOProjSpec:
    """Configuration for a lean non-persistent 4-leaf TMA-store O-projection kernel."""

    tile_m: int
    tile_n: int
    tile_k: int = 64
    cluster_m: int = 2
    cluster_n: int = 1
    num_warps: int = 6
    acc_stage: int = 3
    epi_tile_n: int = 48
    epi_stage: int = 3
    early_pdl_tail: int = 8
    evict_a: str | None = None
    evict_b: str | None = None

    def __post_init__(self) -> None:
        if self.cluster_m % 2 == 0 and (self.tile_n <= 0 or self.tile_n % 16 != 0):
            raise ValueError(
                f"_LeanOProjSpec: 2-CTA MMA requires tile_n % 16 == 0, got {self.tile_n}"
            )
        if self.acc_stage < QWEN38_O_PROJECTION_LEAVES and self.num_warps < 6:
            raise ValueError("_LeanOProjSpec requires num_warps >= 6 when acc_stage < 4")


# Lean 4-leaf TMA-store schedules covering small-M decode/prefill tails (output_leaf == -1):
# - 128 < M <= 256: 4-warp acc_stage=4 128x80 (zero prefix/aux_buf; beats cuBLAS at M=192/193/256)
# - 384 < M <= 512: 6-warp acc_stage=3 128x144 (beats cuBLAS at M=512)
# - 640 < M <= 1024: 6-warp acc_stage=3 256x144 (closes M=1024 1.16x tail to ~1.01x)
_LEAN_V4_SPECS: tuple[_LeanOProjSpec, ...] = (
    _LeanOProjSpec(
        tile_m=128, tile_n=80, num_warps=4, acc_stage=4, epi_tile_n=16, epi_stage=4,
    ),
    _LeanOProjSpec(
        tile_m=128, tile_n=144, num_warps=6, acc_stage=3, epi_tile_n=48, epi_stage=3,
        evict_a="first", evict_b="last",
    ),
    _LeanOProjSpec(
        tile_m=256, tile_n=144, num_warps=6, acc_stage=3, epi_tile_n=48, epi_stage=3,
    ),
)
_COMPILED_LEAN_SPECS: set[tuple[int, _LeanOProjSpec]] = set()


def _lean_spec_for_m(m: int, output_leaf: int = -1) -> _LeanOProjSpec | None:
    """Return a lean 4-leaf TMA-store spec for small-M tails, or None to use ``_spec_for_m``."""
    if output_leaf != -1:
        return None
    if 128 < m <= 256:
        return _LEAN_V4_SPECS[0]
    if 384 < m <= 512:
        return _LEAN_V4_SPECS[1]
    if 640 < m <= 1024:
        return _LEAN_V4_SPECS[2]
    return None


@triton.jit
def _qwen38_tp4_bf16_tree_pdl_kernel(
    leaves_ptr,
    out_ptr,
    total_elems,
    STRIDE_LEAF: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    ix = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mask = ix < total_elems
    tl.extra.cuda.gdc_wait()
    l0 = tl.load(leaves_ptr + ix, mask=mask, other=0.0).to(tl.float32)
    l1 = tl.load(leaves_ptr + STRIDE_LEAF + ix, mask=mask, other=0.0).to(tl.float32)
    l2 = tl.load(leaves_ptr + 2 * STRIDE_LEAF + ix, mask=mask, other=0.0).to(tl.float32)
    l3 = tl.load(leaves_ptr + 3 * STRIDE_LEAF + ix, mask=mask, other=0.0).to(tl.float32)
    pair01 = (l0 + l1).to(tl.bfloat16).to(tl.float32)
    pair23 = (l2 + l3).to(tl.bfloat16).to(tl.float32)
    out = (pair01 + pair23).to(tl.bfloat16)
    tl.extra.cuda.gdc_launch_dependents()
    tl.store(out_ptr + ix, out, mask=mask)


def _spec_for_m(m: int, output_leaf: int = -1) -> _SpecTuple:
    if m <= QWEN38_O_PROJECTION_DECODE_TINY_MAX_M and output_leaf == -1:
        return _PRODUCTION_SPECS[0]
    if m <= QWEN38_O_PROJECTION_DECODE_SMALL_MAX_M and output_leaf == -1:
        return _PRODUCTION_SPECS[1]
    if m <= QWEN38_O_PROJECTION_DECODE_MAX_M and output_leaf == -1:
        return _PRODUCTION_SPECS[2]
    if m <= 192:
        return _PRODUCTION_SPECS[3]
    if m <= 256:
        return _PRODUCTION_SPECS[4]
    if m <= 384:
        return _PRODUCTION_SPECS[5]
    if m <= 512:
        return _PRODUCTION_SPECS[6]
    if m <= 640:
        return _PRODUCTION_SPECS[7]
    if m <= 2048:
        return _PRODUCTION_SPECS[8]
    if m <= 6144:
        return _PRODUCTION_SPECS[9]
    if m <= 32768:
        return _PRODUCTION_SPECS[10]
    if m <= 98304:
        return _PRODUCTION_SPECS[11]
    return _PRODUCTION_SPECS[12]


def qwen38_o_projection_cute_status() -> dict[str, Any]:
    """Return import/config availability without creating a CUDA context."""

    try:
        import cutlass
        import cutlass.cute  # noqa: F401
        from cuda.bindings.driver import CUstream  # noqa: F401
        from quack.compile_utils import make_fake_tensor  # noqa: F401
    except Exception as exc:
        return {
            "available": False,
            "cutlass_dsl_version": None,
            "mma_tiles": QWEN38_O_PROJECTION_MMA_TILES,
            "cluster": QWEN38_O_PROJECTION_CLUSTER,
            "leaf_k": QWEN38_O_PROJECTION_LEAF_K,
            "error": str(exc),
        }
    version = getattr(cutlass, "__version__", None)
    if version not in _SUPPORTED_CUTE_DSL_VERSIONS:
        return {
            "available": False,
            "cutlass_dsl_version": version,
            "mma_tiles": QWEN38_O_PROJECTION_MMA_TILES,
            "cluster": QWEN38_O_PROJECTION_CLUSTER,
            "leaf_k": QWEN38_O_PROJECTION_LEAF_K,
            "error": (
                "Qwen3.8 O projection requires CUTLASS DSL in "
                f"{sorted(_SUPPORTED_CUTE_DSL_VERSIONS)}; got {version}"
            ),
        }
    return {
        "available": True,
        "cutlass_dsl_version": version,
        "mma_tiles": QWEN38_O_PROJECTION_MMA_TILES,
        "cluster": QWEN38_O_PROJECTION_CLUSTER,
        "leaf_k": QWEN38_O_PROJECTION_LEAF_K,
        "error": None,
    }


def _get_decode_scratch(device_index: int) -> torch.Tensor:
    buf = _DECODE_SCRATCH.get(device_index)
    if buf is None:
        with torch.cuda.device(device_index):
            buf = torch.empty(
                (QWEN38_O_PROJECTION_LEAVES, QWEN38_O_PROJECTION_DECODE_MAX_M, QWEN38_O_PROJECTION_HIDDEN),
                device=torch.device("cuda", device_index),
                dtype=torch.bfloat16,
            )
        if not torch.cuda.is_current_stream_capturing():
            _DECODE_SCRATCH[device_index] = buf
    return buf


@cache
def _compile_batched_split4_pdl(
    device_index: int,
    spec: _SpecTuple,
) -> tuple[Any, Any, Any]:
    import cutlass
    import cutlass.cute as cute
    import quack.copy_utils as copy_utils
    from quack.compile_utils import make_fake_stream
    from quack.cute_dsl_utils import get_max_active_clusters
    from quack.gemm_default_epi import GemmDefaultSm100
    from quack.tile_scheduler import RasterOrderOption, TileSchedulerOptions

    from ..common.cute_aot_cache import load_or_compile_cute_aot
    from ..common.linear.sm100_core import _compile_quack_module
    from ..common.moe.sm100_swiglu import _patch_quack_sm100

    _patch_quack_sm100()
    tile_m, tile_n, _tag, swizzle, _evict_a, swapped_ab, _cluster_n, tile_k, _persistent = spec
    stride_leaf = QWEN38_O_PROJECTION_DECODE_MAX_M * QWEN38_O_PROJECTION_HIDDEN
    ms = cute.sym_int()
    if swapped_ab:
        a4f = cute.runtime.make_fake_tensor(
            cutlass.BFloat16,
            (QWEN38_O_PROJECTION_LEAVES, QWEN38_O_PROJECTION_HIDDEN, QWEN38_O_PROJECTION_LEAF_K),
            stride=(QWEN38_O_PROJECTION_LEAF_K, QWEN38_O_PROJECTION_K, 1),
            assumed_align=16,
        )
        b4f = cute.runtime.make_fake_tensor(
            cutlass.BFloat16,
            (QWEN38_O_PROJECTION_LEAVES, ms, QWEN38_O_PROJECTION_LEAF_K),
            stride=(QWEN38_O_PROJECTION_LEAF_K, QWEN38_O_PROJECTION_K, 1),
            assumed_align=16,
        )
        d4f = cute.runtime.make_fake_tensor(
            cutlass.BFloat16,
            (QWEN38_O_PROJECTION_LEAVES, QWEN38_O_PROJECTION_HIDDEN, ms),
            stride=(stride_leaf, 1, QWEN38_O_PROJECTION_HIDDEN),
            assumed_align=16,
        )
    else:
        a4f = cute.runtime.make_fake_tensor(
            cutlass.BFloat16,
            (QWEN38_O_PROJECTION_LEAVES, ms, QWEN38_O_PROJECTION_LEAF_K),
            stride=(QWEN38_O_PROJECTION_LEAF_K, QWEN38_O_PROJECTION_K, 1),
            assumed_align=16,
        )
        b4f = cute.runtime.make_fake_tensor(
            cutlass.BFloat16,
            (QWEN38_O_PROJECTION_LEAVES, QWEN38_O_PROJECTION_HIDDEN, QWEN38_O_PROJECTION_LEAF_K),
            stride=(QWEN38_O_PROJECTION_LEAF_K, QWEN38_O_PROJECTION_K, 1),
            assumed_align=16,
        )
        d4f = cute.runtime.make_fake_tensor(
            cutlass.BFloat16,
            (QWEN38_O_PROJECTION_LEAVES, ms, QWEN38_O_PROJECTION_HIDDEN),
            stride=(stride_leaf, QWEN38_O_PROJECTION_HIDDEN, 1),
            assumed_align=16,
        )
    kern = GemmDefaultSm100(
        cutlass.Float32,
        cutlass.BFloat16,
        (tile_m, tile_n, tile_k),
        (1, 1, 1),
        use_clc_persistence=False,
        use_pdl=True,
        split_k=1,
    )
    epi_c = GemmDefaultSm100.EpilogueArguments()
    epi_r = GemmDefaultSm100.EpilogueArguments(add_to_output=None, rounding_mode=None)
    with torch.cuda.device(device_index):
        max_active = get_max_active_clusters(1)
    sc = TileSchedulerOptions(
        max_active_clusters=cutlass.Int32(max_active),
        raster_order=RasterOrderOption.Heuristic,
        max_swizzle_size=cutlass.Int32(swizzle),
    )
    sr = sc._replace(raster_order=None)
    compile_opts = "--enable-tvm-ffi"

    def _build():
        with torch.cuda.device(device_index):
            return _compile_quack_module(
                cute, cutlass, copy_utils, None, None,
                kern, a4f, b4f, d4f, None, epi_c, sc, None, make_fake_stream(), None, None,
                options=compile_opts,
            )

    fn = load_or_compile_cute_aot(
        key_parts=("qwen38_o_projection_decode_pdl_sm100_v5", tile_m, tile_n, tile_k, swapped_ab, stride_leaf),
        source_files=(__file__,),
        compile_options=compile_opts,
        cuda_arch="sm_100a",
        enable_tvm_ffi=True,
        build_fn=_build,
    )
    scratch = _get_decode_scratch(device_index)
    with torch.cuda.device(device_index):
        o_w = torch.empty((8, QWEN38_O_PROJECTION_HIDDEN), device=scratch.device, dtype=torch.bfloat16)
        tot = 8 * QWEN38_O_PROJECTION_HIDDEN
        _qwen38_tp4_bf16_tree_pdl_kernel[(triton.cdiv(tot, 1024),)](
            scratch, o_w, tot, STRIDE_LEAF=stride_leaf, BLOCK=1024,
            num_warps=4, enable_fp_fusion=False, launch_pdl=True,
        )
    _COMPILED_SPECS.add(
        (
            device_index,
            -1,
            spec,
            QWEN38_O_PROJECTION_HIDDEN,
            QWEN38_O_PROJECTION_K,
            QWEN38_O_PROJECTION_LEAVES,
        )
    )
    return fn, epi_r, sr


def _run_batched_split4_pdl(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    output: torch.Tensor,
    m: int,
    device_index: int,
    spec: _SpecTuple,
) -> None:
    fn, epi_r, sr = _compile_batched_split4_pdl(device_index, spec)
    scratch = _get_decode_scratch(device_index)
    stride_leaf = QWEN38_O_PROJECTION_DECODE_MAX_M * QWEN38_O_PROJECTION_HIDDEN
    swapped_ab = spec[5]
    if swapped_ab:
        a4 = weight.view(QWEN38_O_PROJECTION_HIDDEN, QWEN38_O_PROJECTION_K).as_strided(
            (QWEN38_O_PROJECTION_LEAVES, QWEN38_O_PROJECTION_HIDDEN, QWEN38_O_PROJECTION_LEAF_K),
            (QWEN38_O_PROJECTION_LEAF_K, QWEN38_O_PROJECTION_K, 1),
        )
        b4 = hidden_states.view(m, QWEN38_O_PROJECTION_K).as_strided(
            (QWEN38_O_PROJECTION_LEAVES, m, QWEN38_O_PROJECTION_LEAF_K),
            (QWEN38_O_PROJECTION_LEAF_K, QWEN38_O_PROJECTION_K, 1),
        )
        d4 = scratch[:, :m, :].transpose(1, 2)
    else:
        a4 = hidden_states.view(m, QWEN38_O_PROJECTION_K).as_strided(
            (QWEN38_O_PROJECTION_LEAVES, m, QWEN38_O_PROJECTION_LEAF_K),
            (QWEN38_O_PROJECTION_LEAF_K, QWEN38_O_PROJECTION_K, 1),
        )
        b4 = weight.view(QWEN38_O_PROJECTION_HIDDEN, QWEN38_O_PROJECTION_K).as_strided(
            (QWEN38_O_PROJECTION_LEAVES, QWEN38_O_PROJECTION_HIDDEN, QWEN38_O_PROJECTION_LEAF_K),
            (QWEN38_O_PROJECTION_LEAF_K, QWEN38_O_PROJECTION_K, 1),
        )
        d4 = scratch[:, :m, :]
    fn(a4, b4, d4, None, epi_r, sr, None, None, None)
    tot = m * QWEN38_O_PROJECTION_HIDDEN
    _qwen38_tp4_bf16_tree_pdl_kernel[(triton.cdiv(tot, 1024),)](
        scratch,
        output.view(m, QWEN38_O_PROJECTION_HIDDEN),
        tot,
        STRIDE_LEAF=stride_leaf,
        BLOCK=1024,
        num_warps=4,
        enable_fp_fusion=False,
        launch_pdl=True,
    )


_Q4_TREE_SPECS: tuple[_SpecTuple, ...] = (
    _PRODUCTION_SPECS[3],
    _PRODUCTION_SPECS[5],
    _PRODUCTION_SPECS[8],
    _PRODUCTION_SPECS[11],
)


def _is_q38_tp4_shape(hidden_size: int, k_size: int, num_leaves: int) -> bool:
    return (hidden_size, k_size, num_leaves) == (
        QWEN38_O_PROJECTION_HIDDEN,
        QWEN38_O_PROJECTION_K,
        QWEN38_O_PROJECTION_LEAVES,
    )


def _spec_for_m_q4_tree(m: int) -> _SpecTuple:
    if m <= 192:
        return _Q4_TREE_SPECS[0]
    if m <= 640:
        return _Q4_TREE_SPECS[1]
    if m <= 6144:
        return _Q4_TREE_SPECS[2]
    return _Q4_TREE_SPECS[3]


@cache
def _compile_qwen38_o_projection(
    device_index: int,
    output_leaf: int,
    spec: _SpecTuple,
    hidden_size: int = QWEN38_O_PROJECTION_HIDDEN,
    k_size: int = QWEN38_O_PROJECTION_K,
    num_leaves: int = QWEN38_O_PROJECTION_LEAVES,
) -> tuple[Any, Any]:
    import cutlass
    import cutlass.cute as cute
    import quack.copy_utils as copy_utils
    from quack.compile_utils import make_fake_stream, make_fake_tensor
    from quack.cute_dsl_utils import get_max_active_clusters
    from quack.tile_scheduler import RasterOrderOption, TileSchedulerOptions

    from . import _o_projection_kernel as kernel_mod
    from ..common.cute_aot_cache import load_or_compile_cute_aot
    from ._o_projection_kernel import Qwen38OProjectionKernel
    from ..common.linear.sm100_core import EVICT_POLICY_HINTS, _compile_quack_module, _validate_2cta_tile_n
    from ..common.moe.sm100_swiglu import _patch_quack_sm100
    from .gr.virtual import sm100 as sm100_mod
    from .gr.virtual.sm100 import VirtualEpilogueArguments

    status = qwen38_o_projection_cute_status()
    if not status["available"]:
        raise RuntimeError(str(status["error"]))

    tile_m, tile_n, raster_tag, swizzle, evict_a, swapped_ab, cluster_n, tile_k, persistent = spec
    if (
        raster_tag == "decode_pdl"
        and output_leaf == -1
        and _is_q38_tp4_shape(hidden_size, k_size, num_leaves)
    ):
        _compile_batched_split4_pdl(device_index, spec)
        return None, None

    _patch_quack_sm100()
    if raster_tag == "decode_pdl":
        tile_m, tile_n, raster_tag, swizzle, evict_a, swapped_ab, cluster_n, tile_k, persistent = _PRODUCTION_SPECS[8]
    cluster_m = 2
    _validate_2cta_tile_n(cluster_m, tile_n, context="Qwen38OProjectionKernel")
    acc_stages = min(num_leaves, 512 // tile_n)
    epi_stages = 2 if persistent else 1
    raster_map = {
        "M": RasterOrderOption.AlongM,
        "N": RasterOrderOption.AlongN,
        "H": RasterOrderOption.Heuristic,
    }
    raster = raster_map[raster_tag]
    if evict_a == "last_first":
        policy_a = EVICT_POLICY_HINTS["last"]
        policy_b = EVICT_POLICY_HINTS["first"]
    elif evict_a == "first_last":
        policy_a = EVICT_POLICY_HINTS["first"]
        policy_b = EVICT_POLICY_HINTS["last"]
    elif swapped_ab:
        policy_a = EVICT_POLICY_HINTS["last"] if raster_tag == "H" else None
        policy_b = EVICT_POLICY_HINTS["first"] if evict_a else None
    else:
        policy_a = EVICT_POLICY_HINTS["first"] if evict_a else None
        policy_b = EVICT_POLICY_HINTS["last"]

    m = cute.sym_int()
    if swapped_ab:
        a = make_fake_tensor(cutlass.BFloat16, (hidden_size, k_size), divisibility=8)
        b = make_fake_tensor(cutlass.BFloat16, (m, k_size), divisibility=8)
        d = cute.runtime.make_fake_tensor(
            cutlass.BFloat16,
            (hidden_size, m),
            stride=(1, hidden_size),
            assumed_align=16,
        )
    else:
        a = make_fake_tensor(cutlass.BFloat16, (m, k_size), divisibility=8)
        b = make_fake_tensor(cutlass.BFloat16, (hidden_size, k_size), divisibility=8)
        d = make_fake_tensor(cutlass.BFloat16, (m, hidden_size), divisibility=8)
    epi = VirtualEpilogueArguments(debug=None)
    with torch.cuda.device(device_index):
        max_clusters = get_max_active_clusters(cluster_m * cluster_n) if persistent else 0
    sched_c = TileSchedulerOptions(
        max_active_clusters=cutlass.Int32(max_clusters),
        raster_order=raster,
        max_swizzle_size=cutlass.Int32(swizzle),
    )
    sched_r = sched_c._replace(raster_order=None)
    kernel = Qwen38OProjectionKernel(
        tile_m=tile_m,
        tile_n=tile_n,
        cluster_m=cluster_m,
        cluster_n=cluster_n,
        tile_k=tile_k,
        persistent=persistent,
        use_clc_persistence=persistent,
        acc_stages=acc_stages,
        epi_stages=epi_stages,
        output_leaf=output_leaf,
        virtual_splits=num_leaves,
    )
    compile_opts = "--enable-tvm-ffi"

    def _build():
        with torch.cuda.device(device_index):
            return _compile_quack_module(
                cute, cutlass, copy_utils, policy_a, policy_b,
                kernel, a, b, d, None, epi, sched_c, None, make_fake_stream(), None, None,
                options=compile_opts,
            )

    compiled = load_or_compile_cute_aot(
        key_parts=(
            "qwen38_o_projection_sm100_v6",
            hidden_size,
            k_size,
            num_leaves,
            tile_m,
            tile_n,
            cluster_m,
            cluster_n,
            tile_k,
            persistent,
            acc_stages,
            epi_stages,
            swizzle,
            raster_tag,
            swapped_ab,
            policy_a,
            policy_b,
            output_leaf,
        ),
        source_files=(__file__, Path(kernel_mod.__file__).resolve(), Path(sm100_mod.__file__).resolve()),
        compile_options=compile_opts,
        cuda_arch="sm_100a",
        enable_tvm_ffi=True,
        build_fn=_build,
    )
    _COMPILED_SPECS.add((device_index, output_leaf, spec, hidden_size, k_size, num_leaves))
    return compiled, sched_r


@cache
def _compile_lean_v4_o_projection(
    device_index: int,
    spec: _LeanOProjSpec,
) -> Any:
    import cutlass
    import cutlass.cute as cute
    from quack.compile_utils import make_fake_stream, make_fake_tensor

    from . import _o_projection_kernel as kernel_mod
    from ..common.cute_aot_cache import load_or_compile_cute_aot
    from ._o_projection_kernel import LeanQwen38OProjectionKernel

    status = qwen38_o_projection_cute_status()
    if not status["available"]:
        raise RuntimeError(str(status["error"]))

    m = cute.sym_int()
    a = make_fake_tensor(cutlass.BFloat16, (m, QWEN38_O_PROJECTION_K), divisibility=8)
    b = make_fake_tensor(
        cutlass.BFloat16, (QWEN38_O_PROJECTION_HIDDEN, QWEN38_O_PROJECTION_K), divisibility=8
    )
    d = make_fake_tensor(cutlass.BFloat16, (m, QWEN38_O_PROJECTION_HIDDEN), divisibility=8)
    kernel = LeanQwen38OProjectionKernel(
        (spec.tile_m, spec.tile_n, spec.tile_k),
        (spec.cluster_m, spec.cluster_n),
        acc_stage=spec.acc_stage,
        epi_stage=spec.epi_stage,
        epi_tile_n=spec.epi_tile_n,
        early_pdl_tail=spec.early_pdl_tail,
        use_pdl=True,
        evict_a=spec.evict_a,
        evict_b=spec.evict_b,
        num_warps=spec.num_warps,
    )
    compile_opts = "--enable-tvm-ffi"

    def _build():
        with torch.cuda.device(device_index):
            return cute.compile(kernel, a, b, d, make_fake_stream(), options=compile_opts)

    compiled = load_or_compile_cute_aot(
        key_parts=("qwen38_o_projection_lean_v4_sm100_v1", spec),
        source_files=(__file__, Path(kernel_mod.__file__).resolve()),
        compile_options=compile_opts,
        cuda_arch="sm_100a",
        enable_tvm_ffi=True,
        build_fn=_build,
    )
    _COMPILED_LEAN_SPECS.add((device_index, spec))
    return compiled


def qwen38_o_projection_cute_prepare(
    device: torch.device | int | None = None,
    *,
    include_leaf_diagnostics: bool = False,
    hidden_size: int = QWEN38_O_PROJECTION_HIDDEN,
    k_size: int = QWEN38_O_PROJECTION_K,
    tp_size: int = QWEN38_O_PROJECTION_LEAVES,
) -> None:
    """Compile/load the production specializations before CUDA Graph capture."""

    if device is None:
        device_index = torch.cuda.current_device()
    elif isinstance(device, int):
        device_index = device
    else:
        device_index = device.index
        if device_index is None:
            device_index = torch.cuda.current_device()
    torch.cuda.set_device(device_index)
    if tp_size == 1:
        return
    if _is_q38_tp4_shape(hidden_size, k_size, tp_size):
        for lean_spec in _LEAN_V4_SPECS:
            _compile_lean_v4_o_projection(device_index, lean_spec)
        for spec in _PRODUCTION_SPECS:
            _compile_qwen38_o_projection(device_index, -1, spec)
            if include_leaf_diagnostics and spec[2] != "decode_pdl":
                for leaf in range(QWEN38_O_PROJECTION_LEAVES):
                    _compile_qwen38_o_projection(device_index, leaf, spec)
        return
    for spec in _Q4_TREE_SPECS:
        _compile_qwen38_o_projection(
            device_index,
            -1,
            spec,
            hidden_size=hidden_size,
            k_size=k_size,
            num_leaves=tp_size,
        )
        if include_leaf_diagnostics:
            for leaf in range(tp_size):
                _compile_qwen38_o_projection(
                    device_index,
                    leaf,
                    spec,
                    hidden_size=hidden_size,
                    k_size=k_size,
                    num_leaves=tp_size,
                )


def qwen38_o_projection_cute_forward(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    output: torch.Tensor,
    *,
    output_leaf: int = -1,
    tp_size: int | None = None,
) -> None:
    """Launch the fixed-shape SM100 CuTe O-projection into caller-owned output."""

    hidden_size, k_size = int(weight.shape[0]), int(weight.shape[1])
    if tp_size is None:
        from .spec import QWEN4_35B_A3B_SPEC

        if (hidden_size, k_size) == (QWEN38_O_PROJECTION_HIDDEN, QWEN38_O_PROJECTION_K):
            num_leaves = QWEN38_O_PROJECTION_LEAVES
        elif (hidden_size, k_size) == (
            QWEN4_35B_A3B_SPEC.linear.hidden_size,
            QWEN4_35B_A3B_SPEC.linear.attn_total_width,
        ):
            num_leaves = QWEN4_35B_A3B_SPEC.default_rollout_tp
        else:
            raise RuntimeError(
                f"Unsupported O-projection weight shape {(hidden_size, k_size)}"
            )
    else:
        num_leaves = int(tp_size)

    if num_leaves == 1:
        if output_leaf not in (-1, 0):
            raise RuntimeError("Qwen3.8 O-projection output_leaf must be -1 or 0 for tp_size=1")
        m = hidden_states.numel() // k_size
        if m == 0:
            return
        from .linear import qwen38_bf16_linear_forward

        qwen38_bf16_linear_forward(
            hidden_states.detach().view(m, k_size),
            weight.detach().view(hidden_size, k_size),
            output=output.view(m, hidden_size),
        )
        return

    if num_leaves not in (2, 4):
        raise RuntimeError(f"Qwen3.8 O-projection tp_size must be in (1, 2, 4), got {num_leaves}")
    if output_leaf != -1 and not (0 <= output_leaf < num_leaves):
        raise RuntimeError(
            f"Qwen3.8 O-projection output_leaf must be -1 or in [0, {num_leaves})"
        )
    m = hidden_states.numel() // k_size
    if m == 0:
        return
    device_index = hidden_states.device.index
    if device_index is None:
        device_index = torch.cuda.current_device()
    torch.cuda.set_device(device_index)

    is_q38_tp4 = _is_q38_tp4_shape(hidden_size, k_size, num_leaves)
    if is_q38_tp4:
        lean_spec = _lean_spec_for_m(m, output_leaf)
        if lean_spec is not None:
            if torch.cuda.is_current_stream_capturing():
                if (device_index, lean_spec) not in _COMPILED_LEAN_SPECS:
                    raise RuntimeError(
                        "Qwen3.8 CuTe O projection must be prepared before CUDA Graph capture"
                    )
            compiled_lean = _compile_lean_v4_o_projection(device_index, lean_spec)
            compiled_lean(
                hidden_states.detach().view(m, k_size),
                weight.detach().view(hidden_size, k_size),
                output.view(m, hidden_size),
            )
            return
        spec = _spec_for_m(m, output_leaf)
    else:
        spec = _spec_for_m_q4_tree(m)

    if torch.cuda.is_current_stream_capturing():
        if (device_index, output_leaf, spec, hidden_size, k_size, num_leaves) not in _COMPILED_SPECS:
            raise RuntimeError(
                "Qwen3.8 CuTe O projection must be prepared before CUDA Graph capture"
            )
    if is_q38_tp4 and spec[2] == "decode_pdl" and output_leaf == -1:
        _run_batched_split4_pdl(hidden_states.detach(), weight.detach(), output, m, device_index, spec)
        return

    from .gr.virtual.sm100 import VirtualEpilogueArguments

    compiled, sched_r = _compile_qwen38_o_projection(
        device_index,
        output_leaf,
        spec,
        hidden_size=hidden_size,
        k_size=k_size,
        num_leaves=num_leaves,
    )
    x_2d = hidden_states.detach().view(m, k_size)
    w_2d = weight.detach().view(hidden_size, k_size)
    y_2d = output.view(m, hidden_size)
    if spec[5]:
        compiled(
            w_2d,
            x_2d,
            y_2d.t(),
            None,
            VirtualEpilogueArguments(debug=None, add_to_output=None, rounding_mode=None),
            sched_r,
            None,
            None,
            None,
        )
    else:
        compiled(
            x_2d,
            w_2d,
            y_2d,
            None,
            VirtualEpilogueArguments(debug=None, add_to_output=None, rounding_mode=None),
            sched_r,
            None,
            None,
            None,
        )


__all__ = [
    "QWEN38_CUTE_DSL_VERSION",
    "QWEN38_O_PROJECTION_CLUSTER",
    "QWEN38_O_PROJECTION_LEAF_K",
    "QWEN38_O_PROJECTION_LEAVES",
    "QWEN38_O_PROJECTION_MMA_TILES",
    "qwen38_o_projection_cute_forward",
    "qwen38_o_projection_cute_prepare",
    "qwen38_o_projection_cute_status",
]
