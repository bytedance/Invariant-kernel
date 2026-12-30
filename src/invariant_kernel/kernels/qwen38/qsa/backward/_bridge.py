# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Zero-carrier SM100 CuTe QSA D=256 split-K/V backward launcher with NVMe AOT caching.

Uses split-pass SM100 v2 kernels for sequences up to 524,288 tokens:
  1. Fused head-major ``(scaled_lse, -sum(O*dO))`` preprocessing.
  2. Zero-host-sync GPU-predicated deterministic ``dQ``:
     - ``QsaBwdDqDenseTileSm100`` (B_q=128, B_kv=64, strict ascending KV tiles) on
       block-dense routes (e.g. packed 8x4096, 1x8193, homogeneous windows).
     - ``QsaBwdDqSparseSm100`` (B_n=128, k_stage=2 double-buffered K) on ultra-sparse
       long-context routes.
     Both compute ``dQ`` with zero cross-CTA atomics -> bitwise ``dq_diff_bits == 0``.
  3. K-split sub-tile pipelined KV-outer ``dKV`` (``QsaBwdDkvKvOuterSm100``) over
     L2-resident Q-slabs (<= 65,536 queries/slab), cutting FP32 global atomics by
     128x-171x and saturating Blackwell SM compute (>70% SOL).
Multi-batch ``B > 1`` inputs with ``B * S <= 524,288`` are packed into a single fused
launch. Sequences exceeding 524,288 tokens fall back to ``QsaBackwardSm100D256``.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import torch

from ....common.arch import cute_compile_options
from ....common.cute_aot_cache import load_or_compile_cute_aot
from .._cute_common import QWEN38_QSA_SUPPORTED_HEAD_PAIRS
from . import _qsa_d256 as _qsa_d256_mod
from ._qsa_d256 import (
    QsaBackwardSm100D256,
    QsaBwdConvertDkvSm100,
    QsaBwdDkvKvOuterSm100,
    QsaBwdDqDenseTileSm100,
    QsaBwdDqSparseSm100,
    QsaBwdKvCsrBuilderSm100,
    QsaBwdLseOdOSm100,
    QsaBwdPackBatchRoutesSm100,
    QsaBwdQOuterCsrBuilderSm100,
)

_MAX_V2_SEQLEN = 524288
_MAX_AVG_DENSE_TILES_PER_QB = 96
_Q_SLAB_MAX = 8192


def _qsa_bwd_compile_opts() -> str:
    return cute_compile_options("--opt-level 3 --enable-tvm-ffi")
_AOT_KEY_PREFIX = "qwen38_qsa_d256_sm100_bwd_v2"


def _aot_sources() -> tuple[str, Path, Path]:
    qsa_path = Path(_qsa_d256_mod.__file__).resolve()
    ptx_math_path = qsa_path.parents[3] / "common" / "cute_ptx_math.py"
    return (__file__, qsa_path, ptx_math_path)


@lru_cache(maxsize=8)
def _compile_v2_lse_odo(num_q_heads: int = 24):
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.typing import Int32

    hq = int(num_q_heads)
    op = QsaBwdLseOdOSm100(cutlass.BFloat16, num_q_heads=hq)
    s = cute.sym_int()
    q_f = cute.runtime.make_fake_compact_tensor(cutlass.BFloat16, (s, hq, 256), stride_order=(2, 1, 0), assumed_align=16)
    l_f = cute.runtime.make_fake_compact_tensor(cutlass.Float32, (s, hq), stride_order=(1, 0), assumed_align=16)
    lo_f = cute.runtime.make_fake_compact_tensor(cutlass.Float32, (hq, s, 2), stride_order=(2, 1, 0), assumed_align=8)

    def _build():
        return cute.compile(
            op, Int32(128), q_f, q_f, l_f, lo_f,
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options=_qsa_bwd_compile_opts(),
        )

    return load_or_compile_cute_aot(
        key_parts=(_AOT_KEY_PREFIX, "lse_odo", hq),
        source_files=_aot_sources(),
        compile_options=_qsa_bwd_compile_opts(),
        enable_tvm_ffi=True,
        build_fn=_build,
    )


@lru_cache(maxsize=2)
def _compile_v2_pack_routes():
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.typing import Int32

    op = QsaBwdPackBatchRoutesSm100()
    n, k = cute.sym_int(), cute.sym_int()
    r_f = cute.runtime.make_fake_compact_tensor(cutlass.Int32, (n, k), stride_order=(1, 0), assumed_align=4)
    c_f = cute.runtime.make_fake_compact_tensor(cutlass.Int32, (n,), stride_order=(0,), assumed_align=4)

    def _build():
        return cute.compile(
            op, Int32(128), Int32(64), Int32(2051), r_f, c_f, r_f,
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options=_qsa_bwd_compile_opts(),
        )

    return load_or_compile_cute_aot(
        key_parts=(_AOT_KEY_PREFIX, "pack_routes"),
        source_files=_aot_sources(),
        compile_options=_qsa_bwd_compile_opts(),
        enable_tvm_ffi=True,
        build_fn=_build,
    )


@lru_cache(maxsize=4)
def _compile_v2_qouter_csr(max_kv_blks: int):
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.typing import Int32

    op = QsaBwdQOuterCsrBuilderSm100(max_kv_blks=max_kv_blks)
    s, k, nq, no, nt = cute.sym_int(), cute.sym_int(), cute.sym_int(), cute.sym_int(), cute.sym_int()
    r_f = cute.runtime.make_fake_compact_tensor(cutlass.Int32, (s, k), stride_order=(1, 0), assumed_align=4)
    c_f = cute.runtime.make_fake_compact_tensor(cutlass.Int32, (s,), stride_order=(0,), assumed_align=4)
    d_f = cute.runtime.make_fake_compact_tensor(cutlass.Int32, (nq,), stride_order=(0,), assumed_align=4)
    o_f = cute.runtime.make_fake_compact_tensor(cutlass.Int32, (no,), stride_order=(0,), assumed_align=4)
    u_f = cute.runtime.make_fake_compact_tensor(cutlass.Int32, (1,), stride_order=(0,), assumed_align=4)
    tk_f = cute.runtime.make_fake_compact_tensor(cutlass.Int32, (nt,), stride_order=(0,), assumed_align=4)
    mk_f = cute.runtime.make_fake_compact_tensor(cutlass.Uint32, (nt, 128, 2), stride_order=(2, 1, 0), assumed_align=8)

    def _build():
        return cute.compile(
            op, Int32(128), Int32(2051), Int32(1), Int32(2), Int32(0),
            r_f, c_f, d_f, o_f, u_f, tk_f, mk_f,
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options=_qsa_bwd_compile_opts(),
        )

    return load_or_compile_cute_aot(
        key_parts=(_AOT_KEY_PREFIX, "qouter_csr", int(max_kv_blks)),
        source_files=_aot_sources(),
        compile_options=_qsa_bwd_compile_opts(),
        enable_tvm_ffi=True,
        build_fn=_build,
    )


@lru_cache(maxsize=8)
def _compile_v2_dq_dense(num_q_heads: int = 24, num_kv_heads: int = 2):
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.typing import Float32, Int32

    hq, hkv = int(num_q_heads), int(num_kv_heads)
    op = QsaBwdDqDenseTileSm100(
        cutlass.BFloat16, num_load_warps=8, num_q_heads=hq, num_kv_heads=hkv
    )
    s, no, nt = cute.sym_int(), cute.sym_int(), cute.sym_int()
    u_f = cute.runtime.make_fake_compact_tensor(cutlass.Int32, (1,), stride_order=(0,), assumed_align=4)
    q_f = cute.runtime.make_fake_compact_tensor(cutlass.BFloat16, (s, hq, 256), stride_order=(2, 1, 0), assumed_align=16)
    k_f = cute.runtime.make_fake_compact_tensor(cutlass.BFloat16, (s, hkv, 256), stride_order=(2, 1, 0), assumed_align=16)
    lo_f = cute.runtime.make_fake_compact_tensor(cutlass.Float32, (hq, s, 2), stride_order=(2, 1, 0), assumed_align=8)
    qo_f = cute.runtime.make_fake_compact_tensor(cutlass.Int32, (no,), stride_order=(0,), assumed_align=4)
    tk_f = cute.runtime.make_fake_compact_tensor(cutlass.Int32, (nt,), stride_order=(0,), assumed_align=4)
    mk_f = cute.runtime.make_fake_compact_tensor(cutlass.Uint32, (nt, 128, 2), stride_order=(2, 1, 0), assumed_align=8)

    def _build():
        return cute.compile(
            op, Int32(128), Int32(1), u_f, q_f, k_f, k_f, q_f, lo_f, qo_f, tk_f, mk_f, q_f,
            Float32(1.0 / 16.0),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options=_qsa_bwd_compile_opts(),
        )

    return load_or_compile_cute_aot(
        key_parts=(_AOT_KEY_PREFIX, "dq_dense_v2", hq, hkv),
        source_files=_aot_sources(),
        compile_options=_qsa_bwd_compile_opts(),
        enable_tvm_ffi=True,
        build_fn=_build,
    )


@lru_cache(maxsize=8)
def _compile_v2_dq_sparse(num_q_heads: int = 24, num_kv_heads: int = 2):
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.typing import Float32, Int32

    hq, hkv = int(num_q_heads), int(num_kv_heads)
    op = QsaBwdDqSparseSm100(
        cutlass.BFloat16, num_load_warps=8, num_q_heads=hq, num_kv_heads=hkv
    )
    s, k = cute.sym_int(), cute.sym_int()
    u_f = cute.runtime.make_fake_compact_tensor(cutlass.Int32, (1,), stride_order=(0,), assumed_align=4)
    q_f = cute.runtime.make_fake_compact_tensor(cutlass.BFloat16, (s, hq, 256), stride_order=(2, 1, 0), assumed_align=16)
    k_f = cute.runtime.make_fake_compact_tensor(cutlass.BFloat16, (s, hkv, 256), stride_order=(2, 1, 0), assumed_align=16)
    lo_f = cute.runtime.make_fake_compact_tensor(cutlass.Float32, (hq, s, 2), stride_order=(2, 1, 0), assumed_align=8)
    r_f = cute.runtime.make_fake_compact_tensor(cutlass.Int32, (s, k), stride_order=(1, 0), assumed_align=4)
    c_f = cute.runtime.make_fake_compact_tensor(cutlass.Int32, (s,), stride_order=(0,), assumed_align=4)

    def _build():
        return cute.compile(
            op, Int32(128), Int32(2051), u_f, q_f, k_f, k_f, q_f, lo_f, r_f, c_f, q_f,
            Float32(1.0 / 16.0),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options=_qsa_bwd_compile_opts(),
        )

    return load_or_compile_cute_aot(
        key_parts=(_AOT_KEY_PREFIX, "dq_sparse", hq, hkv),
        source_files=_aot_sources(),
        compile_options=_qsa_bwd_compile_opts(),
        enable_tvm_ffi=True,
        build_fn=_build,
    )


@lru_cache(maxsize=8)
def _compile_v2_kv_csr(max_kv_blks: int):
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.typing import Int32

    op = QsaBwdKvCsrBuilderSm100(max_kv_blks=max_kv_blks)
    s, k, nb, e = cute.sym_int(), cute.sym_int(), cute.sym_int(), cute.sym_int()
    r_f = cute.runtime.make_fake_compact_tensor(cutlass.Int32, (s, k), stride_order=(1, 0), assumed_align=4)
    c_f = cute.runtime.make_fake_compact_tensor(cutlass.Int32, (s,), stride_order=(0,), assumed_align=4)
    d_f = cute.runtime.make_fake_compact_tensor(cutlass.Int32, (nb,), stride_order=(0,), assumed_align=4)
    cq_f = cute.runtime.make_fake_compact_tensor(cutlass.Int32, (e,), stride_order=(0,), assumed_align=4)
    cm_f = cute.runtime.make_fake_compact_tensor(cutlass.Uint32, (e, 2), stride_order=(1, 0), assumed_align=8)

    def _build():
        return cute.compile(
            op, Int32(128), Int32(2051), Int32(0), Int32(128), Int32(2), Int32(0),
            r_f, c_f, d_f, d_f, cq_f, cm_f,
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options=_qsa_bwd_compile_opts(),
        )

    return load_or_compile_cute_aot(
        key_parts=(_AOT_KEY_PREFIX, "kv_csr", int(max_kv_blks)),
        source_files=_aot_sources(),
        compile_options=_qsa_bwd_compile_opts(),
        enable_tvm_ffi=True,
        build_fn=_build,
    )


@lru_cache(maxsize=8)
def _compile_v2_dkv(num_q_heads: int = 24, num_kv_heads: int = 2):
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.typing import Float32, Int32

    hq, hkv = int(num_q_heads), int(num_kv_heads)
    op = QsaBwdDkvKvOuterSm100(
        cutlass.BFloat16, num_load_warps=8, num_q_heads=hq, num_kv_heads=hkv
    )
    s, no, e = cute.sym_int(), cute.sym_int(), cute.sym_int()
    q_f = cute.runtime.make_fake_compact_tensor(cutlass.BFloat16, (s, hq, 256), stride_order=(2, 1, 0), assumed_align=16)
    k_f = cute.runtime.make_fake_compact_tensor(cutlass.BFloat16, (s, hkv, 256), stride_order=(2, 1, 0), assumed_align=16)
    lo_f = cute.runtime.make_fake_compact_tensor(cutlass.Float32, (hq, s, 2), stride_order=(2, 1, 0), assumed_align=8)
    ko_f = cute.runtime.make_fake_compact_tensor(cutlass.Int32, (no,), stride_order=(0,), assumed_align=4)
    cq_f = cute.runtime.make_fake_compact_tensor(cutlass.Int32, (e,), stride_order=(0,), assumed_align=4)
    cm_f = cute.runtime.make_fake_compact_tensor(cutlass.Uint32, (e, 2), stride_order=(1, 0), assumed_align=8)
    dkv_f = cute.runtime.make_fake_compact_tensor(cutlass.Float32, (hkv, s, 512), stride_order=(2, 1, 0), assumed_align=16)

    def _build():
        return cute.compile(
            op, Int32(128), Int32(2), q_f, k_f, k_f, q_f, lo_f, ko_f, cq_f, cm_f, dkv_f,
            Float32(1.0 / 16.0),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options=_qsa_bwd_compile_opts(),
        )

    return load_or_compile_cute_aot(
        key_parts=(_AOT_KEY_PREFIX, "dkv_kv_outer_v2", hq, hkv),
        source_files=_aot_sources(),
        compile_options=_qsa_bwd_compile_opts(),
        enable_tvm_ffi=True,
        build_fn=_build,
    )


@lru_cache(maxsize=4)
def _compile_v2_convert_dkv(num_kv_heads: int = 2):
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.typing import Int32

    hkv = int(num_kv_heads)
    op = QsaBwdConvertDkvSm100(cutlass.BFloat16, num_kv_heads=hkv)
    s = cute.sym_int()
    dkv_f = cute.runtime.make_fake_compact_tensor(cutlass.Float32, (hkv, s, 512), stride_order=(2, 1, 0), assumed_align=16)
    k_f = cute.runtime.make_fake_compact_tensor(cutlass.BFloat16, (s, hkv, 256), stride_order=(2, 1, 0), assumed_align=16)

    def _build():
        return cute.compile(
            op, Int32(128), dkv_f, k_f, k_f,
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options=_qsa_bwd_compile_opts(),
        )

    return load_or_compile_cute_aot(
        key_parts=(_AOT_KEY_PREFIX, "convert_dkv", hkv),
        source_files=_aot_sources(),
        compile_options=_qsa_bwd_compile_opts(),
        enable_tvm_ffi=True,
        build_fn=_build,
    )


@lru_cache(maxsize=16)
def _compile_qsa_d256_backward_legacy(
    max_topk: int,
    num_q_heads: int = 24,
    num_kv_heads: int = 2,
):
    """Fallback single-pass query-outer kernel for seqlen > 524,288."""
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.typing import Float32, Int32

    hq, hkv = int(num_q_heads), int(num_kv_heads)
    kernel = QsaBackwardSm100D256(
        cutlass.BFloat16, max_topk=max_topk, num_q_heads=hq, num_kv_heads=hkv
    )
    s = cute.sym_int()
    ws_lse_len = cute.sym_int()
    ws_dkv_len = cute.sym_int()

    q_fake = cute.runtime.make_fake_compact_tensor(cutlass.BFloat16, (s, hq, 256), stride_order=(2, 1, 0), assumed_align=16)
    k_fake = cute.runtime.make_fake_compact_tensor(cutlass.BFloat16, (s, hkv, 256), stride_order=(2, 1, 0), assumed_align=16)
    v_fake = cute.runtime.make_fake_compact_tensor(cutlass.BFloat16, (s, hkv, 256), stride_order=(2, 1, 0), assumed_align=16)
    out_fake = cute.runtime.make_fake_compact_tensor(cutlass.BFloat16, (s, hq, 256), stride_order=(2, 1, 0), assumed_align=16)
    do_fake = cute.runtime.make_fake_compact_tensor(cutlass.BFloat16, (s, hq, 256), stride_order=(2, 1, 0), assumed_align=16)
    lse_fake = cute.runtime.make_fake_compact_tensor(cutlass.Float32, (s, hq), stride_order=(1, 0), assumed_align=16)
    routes_fake = cute.runtime.make_fake_compact_tensor(cutlass.Int32, (s, max_topk), stride_order=(1, 0), assumed_align=4)
    counts_fake = cute.runtime.make_fake_compact_tensor(cutlass.Int32, (s,), stride_order=(0,), assumed_align=4)
    dq_fake = cute.runtime.make_fake_compact_tensor(cutlass.BFloat16, (s, hq, 256), stride_order=(2, 1, 0), assumed_align=16)
    dk_fake = cute.runtime.make_fake_compact_tensor(cutlass.BFloat16, (s, hkv, 256), stride_order=(2, 1, 0), assumed_align=16)
    dv_fake = cute.runtime.make_fake_compact_tensor(cutlass.BFloat16, (s, hkv, 256), stride_order=(2, 1, 0), assumed_align=16)
    ws_lse_fake = cute.runtime.make_fake_compact_tensor(cutlass.Uint8, (ws_lse_len,), stride_order=(0,), assumed_align=16)
    ws_dkv_fake = cute.runtime.make_fake_compact_tensor(cutlass.Uint8, (ws_dkv_len,), stride_order=(0,), assumed_align=16)

    compile_opts = cute_compile_options("--enable-tvm-ffi")

    def _build():
        return cute.compile(
            kernel,
            Int32(128),
            q_fake, k_fake, v_fake, out_fake, do_fake, lse_fake, routes_fake, counts_fake,
            dq_fake, dk_fake, dv_fake, ws_lse_fake, ws_dkv_fake, Int32(0), Float32(1.0 / 16.0),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options=compile_opts,
        )

    return load_or_compile_cute_aot(
        key_parts=("qwen38_qsa_d256_sm100_bwd_v1", int(max_topk), hq, hkv),
        source_files=_aot_sources(),
        compile_options=compile_opts,
        enable_tvm_ffi=True,
        build_fn=_build,
    )


def _compile_qsa_d256_backward(
    max_topk: int = 2051,
    num_q_heads: int = 24,
    num_kv_heads: int = 2,
):
    """Precompile and return the SM100 v2 QSA backward kernel bundle (used by precompile_kernels.py)."""
    _ = int(max_topk)
    hq, hkv = int(num_q_heads), int(num_kv_heads)
    return (
        _compile_v2_lse_odo(hq),
        _compile_v2_pack_routes(),
        _compile_v2_qouter_csr(2048),
        _compile_v2_qouter_csr(8192),
        _compile_v2_dq_dense(hq, hkv),
        _compile_v2_dq_sparse(hq, hkv),
        _compile_v2_kv_csr(1024),
        _compile_v2_kv_csr(2048),
        _compile_v2_kv_csr(4096),
        _compile_v2_kv_csr(8192),
        _compile_v2_dkv(hq, hkv),
        _compile_v2_convert_dkv(hkv),
    )


def _select_kv_csr_tier(num_kv_blks: int) -> int:
    if num_kv_blks <= 1024:
        return 1024
    if num_kv_blks <= 2048:
        return 2048
    if num_kv_blks <= 4096:
        return 4096
    return 8192


def _run_v2_packed(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    dout: torch.Tensor,
    lse: torch.Tensor,
    routes: torch.Tensor,
    counts: torch.Tensor,
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    sm_scale: float,
) -> None:
    """Execute zero-host-sync split-pass v2 backward on packed [S, ...] tensors (S <= 524,288)."""
    device = q.device
    seq_len = int(q.shape[0])
    num_q_heads = int(q.shape[1])
    num_kv_heads = int(k.shape[1])
    topk_stride = int(routes.shape[1])
    num_qb = (seq_len + 127) // 128
    num_kv_blks = (seq_len + 63) // 64

    fn_lse_odo = _compile_v2_lse_odo(num_q_heads)
    fn_dq_dense = _compile_v2_dq_dense(num_q_heads, num_kv_heads)
    fn_dq_sparse = _compile_v2_dq_sparse(num_q_heads, num_kv_heads)
    fn_dkv = _compile_v2_dkv(num_q_heads, num_kv_heads)
    fn_convert = _compile_v2_convert_dkv(num_kv_heads)
    fn_qouter = _compile_v2_qouter_csr(2048 if num_kv_blks <= 2048 else 8192)
    fn_kv_csr = _compile_v2_kv_csr(_select_kv_csr_tier(num_kv_blks))

    # 1. Head-major packed [Hq, S, 2] Float32 (scaled_lse, -sum(O*dO)).
    lse_odo = torch.empty((num_q_heads, seq_len, 2), device=device, dtype=torch.float32)
    fn_lse_odo(seq_len, out, dout, lse, lse_odo)

    # 2. Deterministic dQ via GPU-predicated dual dispatch (zero host sync, dq_diff_bits == 0).
    max_dense_tiles = max(1, num_qb * min(_MAX_AVG_DENSE_TILES_PER_QB, num_kv_blks))
    qb_deg = torch.empty((num_qb,), device=device, dtype=torch.int32)
    qb_offs = torch.zeros((num_qb + 1,), device=device, dtype=torch.int32)
    use_dense = torch.ones((1,), device=device, dtype=torch.int32)
    tile_kvb = torch.empty((max_dense_tiles,), device=device, dtype=torch.int32)
    masks = torch.empty((max_dense_tiles, 128, 2), device=device, dtype=torch.uint32)

    fn_qouter(seq_len, topk_stride, num_qb, num_kv_blks, 0, routes, counts, qb_deg, qb_offs, use_dense, tile_kvb, masks)
    torch.cumsum(qb_deg, dim=0, out=qb_offs[1:])
    # Clear use_dense on GPU if total active Q-outer tiles exceed static dense buffer capacity.
    use_dense.mul_(qb_offs[-1:] <= max_dense_tiles)
    fn_qouter(seq_len, topk_stride, num_qb, num_kv_blks, 1, routes, counts, qb_deg, qb_offs, use_dense, tile_kvb, masks)

    fn_dq_dense(seq_len, num_qb, use_dense, q, k, v, dout, lse_odo, qb_offs, tile_kvb, masks, dq, sm_scale)
    fn_dq_sparse(seq_len, topk_stride, use_dense, q, k, v, dout, lse_odo, routes, counts, dq, sm_scale)

    # Release Q-outer buffers before allocating KV-outer CSR + dKV accumulator.
    del qb_deg, qb_offs, use_dense, tile_kvb, masks

    # 3. K-split sub-tile pipelined KV-outer dKV over L2-resident Q-slabs.
    # Cap slab_size at 8192 so CSR buffers stay <=50 MiB at 32K (<=100 MiB at 65K)
    # and Q/dO stay hot in B200's 128 MiB L2 without triggering allocator retries
    # near 175+ GiB FSDP2 peak reserved HBM.
    slab_size = min(seq_len, _Q_SLAB_MAX)
    max_edges = max(1, slab_size * min(topk_stride, num_kv_blks))
    kv_deg = torch.empty((num_kv_blks,), device=device, dtype=torch.int32)
    kv_offs = torch.zeros((num_kv_blks + 1,), device=device, dtype=torch.int32)
    kv_cur = torch.empty((num_kv_blks,), device=device, dtype=torch.int32)
    csr_q = torch.empty((max_edges,), device=device, dtype=torch.int32)
    csr_mask = torch.empty((max_edges, 2), device=device, dtype=torch.uint32)
    dkv_acc = torch.zeros((num_kv_heads, seq_len, 512), device=device, dtype=torch.float32)

    for q_lo in range(0, seq_len, slab_size):
        q_cnt = min(slab_size, seq_len - q_lo)
        kv_deg.zero_()
        fn_kv_csr(seq_len, topk_stride, q_lo, q_cnt, num_kv_blks, 0, routes, counts, kv_deg, kv_cur, csr_q, csr_mask)
        kv_offs[0].zero_()
        torch.cumsum(kv_deg, dim=0, out=kv_offs[1:])
        kv_cur.copy_(kv_offs[:-1])
        fn_kv_csr(seq_len, topk_stride, q_lo, q_cnt, num_kv_blks, 1, routes, counts, kv_deg, kv_cur, csr_q, csr_mask)
        fn_dkv(seq_len, num_kv_blks, q, k, v, dout, lse_odo, kv_offs, csr_q, csr_mask, dkv_acc, sm_scale)

    # 4. Fused FP32 -> BF16 conversion for all KV heads in one launch.
    fn_convert(seq_len, dkv_acc, dk, dv)


def run_qsa_d256_backward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    dout: torch.Tensor,
    lse: torch.Tensor,
    routes: torch.Tensor,
    counts: torch.Tensor,
    *,
    scale: float = 1.0 / 16.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Execute native D=256 zero-carrier QSA backward on SM100."""
    b, s, h, d = q.shape
    hkv = int(k.shape[2]) if k.ndim == 4 else -1
    max_topk = routes.shape[-1]
    if (
        d != 256
        or (h, hkv) not in QWEN38_QSA_SUPPORTED_HEAD_PAIRS
        or k.shape != (b, s, hkv, 256)
        or v.shape != (b, s, hkv, 256)
    ):
        raise ValueError(
            "QSA D=256 backward requires Q [B,S,Hq,256] and split K/V [B,S,Hkv,256] "
            "for (Hq, Hkv) in {(24, 2), (16, 2), (8, 1), (6, 1)}"
        )
    from ....common.arch import is_sm100

    if not is_sm100(q.device):
        raise ValueError("QSA CuTe D=256 backward requires B200/SM100")

    q_c = q.contiguous()
    k_c = k.contiguous()
    v_c = v.contiguous()
    out_c = out.contiguous()
    dout_c = dout.contiguous()
    lse_c = lse.contiguous()
    routes_c = routes.contiguous()
    counts_c = counts.contiguous()

    dq = torch.empty_like(q_c)
    dk = torch.empty_like(k_c)
    dv = torch.empty_like(v_c)

    sm_scale = float(scale)
    seq_len = int(s)
    total_rows = int(b * s)

    with torch.cuda.device(q.device):
        if total_rows <= _MAX_V2_SEQLEN:
            if b == 1:
                _run_v2_packed(
                    q_c[0], k_c[0], v_c[0], out_c[0], dout_c[0], lse_c[0],
                    routes_c[0], counts_c[0], dq[0], dk[0], dv[0], sm_scale,
                )
            else:
                routes_packed = torch.empty((total_rows, max_topk), device=q.device, dtype=torch.int32)
                counts_flat = counts_c.reshape(total_rows)
                fn_pack = _compile_v2_pack_routes()
                fn_pack(total_rows, seq_len, int(max_topk), routes_c.reshape(total_rows, max_topk), counts_flat, routes_packed)
                _run_v2_packed(
                    q_c.reshape(total_rows, h, 256),
                    k_c.reshape(total_rows, hkv, 256),
                    v_c.reshape(total_rows, hkv, 256),
                    out_c.reshape(total_rows, h, 256),
                    dout_c.reshape(total_rows, h, 256),
                    lse_c.reshape(total_rows, h),
                    routes_packed,
                    counts_flat,
                    dq.reshape(total_rows, h, 256),
                    dk.reshape(total_rows, hkv, 256),
                    dv.reshape(total_rows, hkv, 256),
                    sm_scale,
                )
        elif seq_len <= _MAX_V2_SEQLEN:
            for b_idx in range(b):
                _run_v2_packed(
                    q_c[b_idx], k_c[b_idx], v_c[b_idx], out_c[b_idx], dout_c[b_idx], lse_c[b_idx],
                    routes_c[b_idx], counts_c[b_idx], dq[b_idx], dk[b_idx], dv[b_idx], sm_scale,
                )
        else:
            ws_lse = torch.empty(QsaBackwardSm100D256.workspace_lse_bytes(seq_len), device=q.device, dtype=torch.uint8)
            ws_dkv = torch.empty(QsaBackwardSm100D256.workspace_dkv_bytes(seq_len), device=q.device, dtype=torch.uint8)
            compiled = _compile_qsa_d256_backward_legacy(max_topk, h, hkv)
            for b_idx in range(b):
                for kv_grp in range(hkv):
                    compiled(
                        seq_len, q_c[b_idx], k_c[b_idx], v_c[b_idx], out_c[b_idx], dout_c[b_idx],
                        lse_c[b_idx], routes_c[b_idx], counts_c[b_idx], dq[b_idx], dk[b_idx], dv[b_idx],
                        ws_lse, ws_dkv, kv_grp, sm_scale,
                    )

    return dq, dk, dv


__all__ = ["run_qsa_d256_backward"]
