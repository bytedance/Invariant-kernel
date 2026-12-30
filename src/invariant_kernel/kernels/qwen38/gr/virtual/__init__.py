# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""SM100/BF16 GR virtual split-K kernels with persistent local-NVMe CuTe AOT cache."""
from functools import lru_cache
from pathlib import Path

from ...spec import ALL_QWEN4_SPECS
from ....common.arch import is_sm100, is_sm103

_PDL_ENABLED = True
_PATCHED_QUACK = False
_EXPLICIT_PDL_MOD = None


def _ensure_quack_patched():
    global _PATCHED_QUACK
    if not _PATCHED_QUACK:
        from ....common.moe.sm100_swiglu import _patch_quack_sm100
        _patch_quack_sm100()
        _PATCHED_QUACK = True


def configure_pdl(enabled):
    """Set the explicit-reducer PDL schedule (enabled by default on SM100)."""
    global _PDL_ENABLED
    if type(enabled) is not bool:
        raise TypeError("GR PDL policy must be bool")
    _PDL_ENABLED = enabled


@lru_cache(maxsize=64)
def _compile(
    tile_m,
    tile_n,
    n,
    debug,
    ab_stages=None,
    acc_stages=None,
    epilogue_n=None,
    region_unroll=1,
    cluster_m=1,
    use_clc=False,
    epi_stages=None,
    tile_k=64,
    cluster_n=1,
    persistent=True,
    raster_order="Heuristic",
    swizzle=8,
    k=10240,
):
    import cutlass
    import cutlass.cute as cute
    from quack.compile_utils import make_fake_tensor, make_fake_stream
    from quack.cute_dsl_utils import get_max_active_clusters
    from quack.tile_scheduler import RasterOrderOption, TileSchedulerOptions
    from ....common.cute_aot_cache import load_or_compile_cute_aot
    from . import sm100 as sm100_mod
    from .sm100 import VirtualGemmSm100, VirtualEpilogueArguments
    import torch

    _ensure_quack_patched()
    raster_map = {
        "Heuristic": RasterOrderOption.Heuristic,
        "AlongM": RasterOrderOption.AlongM,
        "AlongN": RasterOrderOption.AlongN,
    }
    split_k = k // 1024
    m = cute.sym_int()
    a = make_fake_tensor(cutlass.BFloat16, (m, k), divisibility=8)
    b = make_fake_tensor(cutlass.BFloat16, (n, k), divisibility=8)
    d = make_fake_tensor(cutlass.BFloat16, (m, n), divisibility=8)
    observer = make_fake_tensor(cutlass.Float32, (2, split_k, m, n), divisibility=4) if debug else None
    epi = VirtualEpilogueArguments(debug=observer)
    cluster_size = cluster_m * cluster_n
    with torch.cuda.device(torch.cuda.current_device()):
        max_clusters = get_max_active_clusters(cluster_size) if persistent else 0
    sched = TileSchedulerOptions(
        max_active_clusters=cutlass.Int32(max_clusters),
        raster_order=raster_map[raster_order],
        max_swizzle_size=cutlass.Int32(swizzle),
    )
    obj = VirtualGemmSm100(
        tile_m,
        tile_n,
        ab_stages=ab_stages,
        acc_stages=acc_stages,
        epilogue_n=epilogue_n,
        region_unroll=region_unroll,
        cluster_m=cluster_m,
        cluster_n=cluster_n,
        tile_k=tile_k,
        persistent=persistent,
        use_clc_persistence=use_clc,
        epi_stages=epi_stages,
        virtual_splits=split_k,
    )
    compile_opts = "--enable-tvm-ffi"

    def _build():
        return cute.compile(
            obj, a, b, d, None, epi, sched, None, make_fake_stream(), None, None,
            options=compile_opts,
        )

    compiled = load_or_compile_cute_aot(
        key_parts=(
            "qwen38_gr_virtual_sm100",
            tile_m,
            tile_n,
            n,
            bool(debug),
            ab_stages,
            acc_stages,
            epilogue_n,
            region_unroll,
            cluster_m,
            use_clc,
            epi_stages,
            tile_k,
            cluster_n,
            bool(persistent),
            raster_order,
            swizzle,
            k,
        ),
        source_files=(__file__, Path(sm100_mod.__file__).resolve()),
        compile_options=compile_opts,
        enable_tvm_ffi=True,
        build_fn=_build,
    )
    return compiled, sched._replace(raster_order=None), obj


def _virtual_gemm_validated(
    x, weight, out, m, n, k, *, tile_m=128, tile_n=128, debug=None,
    ab_stages=None, acc_stages=None, epilogue_n=None, region_unroll=1,
    cluster_m=1, use_clc=False, epi_stages=None, tile_k=64,
    cluster_n=1, persistent=True, raster_order="Heuristic", swizzle=8,
):
    from .sm100 import VirtualEpilogueArguments

    del m
    compiled, sched, _ = _compile(
        tile_m, tile_n, n, debug is not None, ab_stages, acc_stages, epilogue_n,
        region_unroll, cluster_m, use_clc, epi_stages, tile_k, cluster_n, persistent,
        raster_order, swizzle, k,
    )
    compiled(x, weight, out, None, VirtualEpilogueArguments(debug=debug, add_to_output=None, rounding_mode=None), sched, None, None, None)
    return out


def virtual_gemm(x, weight, out, *, tile_m=128, tile_n=128, debug=None,
                 ab_stages=None, acc_stages=None, epilogue_n=None, region_unroll=1,
                 cluster_m=1, use_clc=False, epi_stages=None, tile_k=64,
                 cluster_n=1, persistent=True, raster_order="Heuristic", swizzle=8):
    """out = BF16(fold_s FP32_MMA(x[:,1024*s:1024*(s+1)], W))."""
    from ....common.linear.sm100_core import _validate_2cta_tile_n
    import torch
    if tile_m not in (64, 128, 256) or tile_n not in (16, 32, 48, 64, 80, 96, 112, 128, 160, 176, 192, 256):
        raise ValueError('unsupported physical tile')
    if tile_k not in (64, 128) or cluster_m not in (1, 2) or cluster_n not in (1, 2):
        raise ValueError('unsupported tile_k or cluster shape')
    _validate_2cta_tile_n(cluster_m, tile_n, context="virtual_gemm")
    if raster_order not in ("Heuristic", "AlongM", "AlongN") or swizzle < 1:
        raise ValueError('unsupported raster_order or swizzle')
    m, n = _validate_operands(x, weight, out)
    k = int(x.shape[1])
    split_k = k // 1024
    if acc_stages not in (None, 1, 2, 4) or region_unroll not in (1, split_k):
        raise ValueError('unsupported TMEM stages or region unroll')
    if epilogue_n not in (None, 16, 32, 64) or (epilogue_n is not None and tile_n % epilogue_n):
        raise ValueError('epilogue N subtile must divide tile N')
    if debug is not None and (debug.shape != (2, split_k, m, n) or debug.dtype != torch.float32 or
                               debug.device != x.device or not debug.is_contiguous()):
        raise ValueError(f'debug must be contiguous FP32 [2,{split_k},M,N] on the input device')
    torch.cuda.set_device(x.device)
    return _virtual_gemm_validated(
        x, weight, out, m, n, k,
        tile_m=tile_m, tile_n=tile_n, debug=debug, ab_stages=ab_stages,
        acc_stages=acc_stages, epilogue_n=epilogue_n, region_unroll=region_unroll,
        cluster_m=cluster_m, use_clc=use_clc, epi_stages=epi_stages, tile_k=tile_k,
        cluster_n=cluster_n, persistent=persistent, raster_order=raster_order,
        swizzle=swizzle,
    )


_ORIG_VIRTUAL_GEMM = virtual_gemm


_ALLOWED_N_BY_K: dict[int, tuple[int, ...]] = {
    spec.gr.hyper_hidden_size: (
        spec.gr.hc_count,
        spec.gr.low_rank,
        spec.gr.merged_down_width,
    )
    for spec in ALL_QWEN4_SPECS
}
_UNPADDED_GR_NS: frozenset[int] = frozenset(spec.gr.low_rank for spec in ALL_QWEN4_SPECS)
_LARGE_TILE_N_BY_N: dict[int, int] = {256: 128, 272: 160, 320: 160, 336: 192}


def _validate_operands(x, weight, out):
    import torch
    if x.ndim != 2 or weight.ndim != 2:
        raise ValueError('GR virtual GEMM requires 2D A/B with K=8192 or K=10240')
    k = int(x.shape[1])
    allowed_n = _ALLOWED_N_BY_K.get(k)
    if allowed_n is None or int(weight.shape[1]) != k:
        raise ValueError('GR virtual GEMM requires 2D A/B with K=8192 or K=10240')
    m, n = int(x.shape[0]), int(weight.shape[0])
    if m < 1 or n not in allowed_n or tuple(out.shape) != (m, n):
        raise ValueError(
            f'GR virtual GEMM requires M>0, N in {allowed_n} for K={k}, and matching output'
        )
    for t in (x, weight, out):
        if t.dtype != torch.bfloat16 or not t.is_cuda or t.device != x.device:
            raise ValueError('GR virtual GEMM requires BF16 operands on the same CUDA device')
        if t.stride(1) != 1 or t.stride(0) % 8 or t.data_ptr() % 16:
            raise ValueError('GR virtual GEMM requires row-major, 16-byte-aligned rows')
    if not is_sm100(x.device):
        raise ValueError('GR virtual GEMM requires SM100')
    return m, n


def _selected_virtual_config(m, n, k=10240, dev=None):
    """Physical SM100 schedule for virtual split-K (0-ULP identical S8/S10 BK64 DAG)."""
    del k
    if n == 4:
        if m < 2048:
            return None
        return {
            "tile_m": 64, "tile_n": 16, "tile_k": 64,
            "cluster_m": 1, "cluster_n": 1, "persistent": True,
            "use_clc": False, "acc_stages": None, "epi_stages": None,
        }
    if m <= 127:
        return None
    if m <= 384:
        # Both B200 (SM100) and GB300 (SM103) use 2C C++ reduce_pdl.cu explicit_pdl (0-ULP).
        return None
    is_unpadded = n in _UNPADDED_GR_NS
    large_tile_n = _LARGE_TILE_N_BY_N.get(n, 192)
    if m <= 768:
        return {
            "tile_m": 128, "tile_n": 32, "tile_k": 128,
            "cluster_m": 2, "cluster_n": 1, "persistent": False,
            "use_clc": False, "acc_stages": 4, "epi_stages": 1,
        }
    if m <= 2048:
        return {
            "tile_m": 128, "tile_n": 64, "tile_k": 128,
            "cluster_m": 2, "cluster_n": 1, "persistent": False,
            "use_clc": False, "acc_stages": 4 if is_unpadded else None, "epi_stages": 1,
        }
    if m <= 6144:
        return {
            "tile_m": 128, "tile_n": large_tile_n, "tile_k": 64,
            "cluster_m": 2, "cluster_n": 2, "persistent": False,
            "use_clc": False, "acc_stages": None, "epi_stages": None,
        }
    if is_unpadded and m <= 24576:
        return {
            "tile_m": 256, "tile_n": large_tile_n, "tile_k": 64,
            "cluster_m": 2, "cluster_n": 2, "persistent": True,
            "use_clc": True, "acc_stages": None, "epi_stages": 2,
        }
    # Large M: 2-CTA CLC 256x{large_tile_n} with AlongM swizzle=1 visits N-tiles of each
    # M-pair back-to-back in L2 cache, eliminating A-matrix HBM re-reads.
    return {
        "tile_m": 256, "tile_n": large_tile_n, "tile_k": 64,
        "cluster_m": 2, "cluster_n": 1, "persistent": True,
        "use_clc": True, "acc_stages": None, "epi_stages": 2,
        "raster_order": "AlongM", "swizzle": 1,
    }


def selected_tile(m, n, k=10240, dev=None):
    """Physical realization only: every branch uses the same S8/S10 BK64 DAG."""
    cfg = _selected_virtual_config(m, n, k, dev=dev)
    return None if cfg is None else (cfg["tile_m"], cfg["tile_n"])


def gr_gemm(x, weight, out):
    """Explicit PDL split-K for small/medium M; calibrated SM100 virtual split-K for large M."""
    import torch
    _ensure_quack_patched()
    m, n = _validate_operands(x, weight, out)
    k = int(x.shape[1])
    split_k = k // 1024
    torch.cuda.set_device(x.device)
    cfg = _selected_virtual_config(m, n, k, dev=x.device)
    if cfg is not None:
        if virtual_gemm is _ORIG_VIRTUAL_GEMM:
            return _virtual_gemm_validated(x, weight, out, m, n, k, **cfg)
        return virtual_gemm(x, weight, out, **cfg)
    if _PDL_ENABLED:
        global _EXPLICIT_PDL_MOD
        if _EXPLICIT_PDL_MOD is None:
            from . import explicit_pdl as _explicit_pdl_mod
            _EXPLICIT_PDL_MOD = _explicit_pdl_mod
        if _EXPLICIT_PDL_MOD.explicit_gemm_pdl is _EXPLICIT_PDL_MOD._ORIG_EXPLICIT_GEMM_PDL:
            return _EXPLICIT_PDL_MOD._explicit_gemm_pdl_validated(x, weight, out, m, n, k)
        return _EXPLICIT_PDL_MOD.explicit_gemm_pdl(x, weight, out)
    from quack.gemm import gemm
    from quack.gemm_config import SplitKMode
    gemm(x.unsqueeze(0), weight.unsqueeze(0), out.unsqueeze(0), None, None,
         tile_M=64, tile_N=64, tile_K=64, cluster_M=1, cluster_N=1,
         pingpong=False, persistent=True, is_dynamic_persistent=False,
         split_k=split_k, split_k_mode=SplitKMode.SEPARATE)
    return out
