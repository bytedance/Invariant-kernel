# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""SM100 (B200) CuTe tcgen05 / warp-MMA QSA sparse attention forward (P, D, F).

Compile/cache/dispatch entry point for the modular QSA SM100 kernels:
- Rollout Paged Decode (D): ``_cute_decode.py`` (``QsaDecodeSm100D256`` for
  ``rows <= sm_count`` and zero-TMEM 4-warp ``QsaDecodeWarpMmaSm100D256`` for
  ``rows > sm_count``).
- Rollout Paged Prefill (P) & Training Contiguous Forward (F): ``_cute_prefill.py``
  (``QsaForwardSm100D256``).
- Split Compaction & Sequential 8-Split Reduction: ``_cute_split_merge.py``
  (``QsaCompactSplitsSm100`` & ``QsaMergeSplitsSm100``).
- Shared inline-PTX / MLIR CuTe primitives: ``kernels/common/cute_ptx_math.py``.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Optional

import cutlass.cute as cute
from cutlass.cute.typing import Float32, Int32, Int64
import torch
import triton
import triton.language as tl

from ...common import cute_ptx_math as _cute_ptx_math
from ...common.arch import cute_compile_options, sm_count
from ...common.cute_aot_cache import load_or_compile_cute_aot
from . import _cute_common, _cute_decode, _cute_prefill, _cute_split_merge
from ._cute_common import (
    QWEN38_QSA_FWD_TOPK,
    QWEN38_QSA_SUPPORTED_HEAD_PAIRS,
    QWEN38_QSA_SUPPORTED_PAGED_CUTE_HEAD_PAIRS,
    make_qsa_fake_kv_3d as _make_fake_kv_3d,
    resolve_qsa_num_kv_heads as _resolve_hkv,
)
from ._cute_decode import QsaDecodeSm100D256, QsaDecodeWarpMmaSm100D256
from ._cute_prefill import (
    QsaClassifyBlocksSm100,
    QsaForwardSm100D256,
    QsaSparseWarpMmaSm100D256,
    compile_qsa_cute_classify,
    compile_qsa_cute_sparse,
)
from ._cute_split_merge import QsaCompactSplitsSm100, QsaMergeSplitsSm100


_AOT_SOURCES: tuple[Path, ...] = (
    Path(__file__).resolve(),
    Path(_cute_common.__file__).resolve(),
    Path(_cute_decode.__file__).resolve(),
    Path(_cute_prefill.__file__).resolve(),
    Path(_cute_split_merge.__file__).resolve(),
    Path(_cute_ptx_math.__file__).resolve(),
)


@triton.jit
def _qwen38_qsa_sigmoid_gate_fwd_kernel(
    ungated_ptr,
    gate_ptr,
    out_ptr,
    n_elements: tl.int64,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mask = offs < n_elements
    u = tl.load(ungated_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    sig = tl.sigmoid(g).to(tl.bfloat16).to(tl.float32)
    tl.store(out_ptr + offs, (u * sig).to(tl.bfloat16), mask=mask)


def qwen38_qsa_apply_sigmoid_gate(
    ungated: torch.Tensor,
    gate: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Bandwidth-roof 128-bit vectorized BF16 ungated * sigmoid(gate) kernel."""
    if out is None:
        out = torch.empty_like(ungated)
    n_elem = ungated.numel()
    if n_elem == 0:
        return out
    torch.cuda.set_device(ungated.device)
    block = 2048 if n_elem >= (1 << 20) else 1024
    num_warps = 8 if block == 2048 else 4
    grid = ((n_elem + block - 1) // block,)
    _qwen38_qsa_sigmoid_gate_fwd_kernel[grid](
        ungated,
        gate,
        out,
        n_elem,
        BLOCK=block,
        num_warps=num_warps,
    )
    return out


def _mark_3d(t: torch.Tensor, align: int = 16):
    return cute.runtime.from_dlpack(t, assumed_align=align).mark_compact_shape_dynamic(
        mode=0, stride_order=(0, 1, 2)
    )


def _mark_2d(t: torch.Tensor, align: int = 4):
    return cute.runtime.from_dlpack(t, assumed_align=align).mark_compact_shape_dynamic(
        mode=0, stride_order=(0, 1)
    )


def _mark_1d(t: torch.Tensor, align: int = 4):
    return cute.runtime.from_dlpack(t, assumed_align=align).mark_compact_shape_dynamic(
        mode=0, stride_order=(0,)
    )


@lru_cache(maxsize=64)
def _compile_qsa_cute_decode_cached(
    cluster_size: int,
    use_pdl_split: bool,
    evict_kv: bool,
    fused_gate: bool,
    group_size: int,
    num_kv_heads: int,
):
    device = torch.device("cuda", torch.cuda.current_device())
    hq = group_size * num_kv_heads
    q = torch.empty((2, hq, 256), device=device, dtype=torch.bfloat16)
    kc = torch.empty((4, 64, num_kv_heads, 256), device=device, dtype=torch.bfloat16)
    vc = torch.empty((4, 64, num_kv_heads, 256), device=device, dtype=torch.bfloat16)
    k_tma = torch.as_strided(kc, (256, 256, num_kv_heads, 1), (num_kv_heads * 256, 1, 256, num_kv_heads * 256))
    v_tma = torch.as_strided(vc, (256, 256, num_kv_heads, 1), (1, num_kv_heads * 256, 256, num_kv_heads * 256))
    routes = torch.zeros((2, 2052), device=device, dtype=torch.int32)
    bt = torch.zeros((2, 4), device=device, dtype=torch.int32)
    t2r = torch.zeros((2,), device=device, dtype=torch.int32)
    gate = torch.empty((2, hq, 256), device=device, dtype=torch.bfloat16)
    out = torch.empty((2, hq, 256), device=device, dtype=torch.bfloat16)
    pout = torch.empty((8, 2, hq, 256), device=device, dtype=torch.float32)
    plse = torch.empty((8, 2, hq), device=device, dtype=torch.float32)

    op = QsaDecodeSm100D256(
        cluster_size=cluster_size,
        use_pdl_split=use_pdl_split,
        evict_kv=evict_kv,
        fused_gate=fused_gate,
        group_size=group_size,
        num_kv_heads=num_kv_heads,
    )
    compile_opts = cute_compile_options("--opt-level 3 --enable-tvm-ffi", device=device)

    def _build():
        return cute.compile(
            op,
            Int32(2),
            Int64(256),
            Int32(2),
            Int32(4),
            Int32(64),
            Int32(64),
            Int32(1),
            Int32(0),
            _mark_3d(q, 16),
            cute.runtime.from_dlpack(k_tma, assumed_align=16).mark_layout_dynamic(leading_dim=1),
            cute.runtime.from_dlpack(v_tma, assumed_align=16).mark_layout_dynamic(leading_dim=0),
            _make_fake_kv_3d(num_kv_heads),
            _make_fake_kv_3d(num_kv_heads),
            cute.runtime.from_dlpack(routes, assumed_align=4).mark_layout_dynamic(leading_dim=1),
            cute.runtime.from_dlpack(bt, assumed_align=4).mark_layout_dynamic(leading_dim=1),
            _mark_1d(t2r, 4),
            _mark_3d(gate, 16),
            _mark_3d(out, 16),
            cute.runtime.from_dlpack(pout, assumed_align=16).mark_compact_shape_dynamic(
                mode=1, stride_order=(0, 1, 2, 3)
            ),
            cute.runtime.from_dlpack(plse, assumed_align=4).mark_compact_shape_dynamic(
                mode=1, stride_order=(0, 1, 2)
            ),
            Float32(0.0625),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options=compile_opts,
        )

    return load_or_compile_cute_aot(
        key_parts=(
            "qwen38_qsa_cute_decode_sm100_v24",
            hq,
            num_kv_heads,
            op.group_size,
            op.cluster_size,
            op.use_pdl_split,
            op.evict_kv,
            op.fused_gate,
            op.k_stages,
            op.v_stages,
        ),
        source_files=_AOT_SOURCES,
        compile_options=compile_opts,
        enable_tvm_ffi=True,
        build_fn=_build,
    )


def _compile_qsa_cute_decode(
    cluster_size: int,
    use_pdl_split: bool = False,
    evict_kv: bool = False,
    fused_gate: bool = False,
    group_size: int = 6,
    num_kv_heads: int = 1,
):
    return _compile_qsa_cute_decode_cached(
        cluster_size, use_pdl_split, evict_kv, fused_gate, group_size, num_kv_heads
    )


@lru_cache(maxsize=32)
def _compile_qsa_cute_decode_warp_mma_cached(
    evict_kv: bool,
    fused_gate: bool,
    group_size: int,
    num_kv_heads: int,
):
    device = torch.device("cuda", torch.cuda.current_device())
    hq = group_size * num_kv_heads
    q = torch.empty((2, hq, 256), device=device, dtype=torch.bfloat16)
    kc = torch.empty((4, 64, num_kv_heads, 256), device=device, dtype=torch.bfloat16)
    vc = torch.empty((4, 64, num_kv_heads, 256), device=device, dtype=torch.bfloat16)
    k_tma = torch.as_strided(kc, (256, 256, num_kv_heads, 1), (num_kv_heads * 256, 1, 256, num_kv_heads * 256))
    v_tma = torch.as_strided(vc, (256, 256, num_kv_heads, 1), (num_kv_heads * 256, 1, 256, num_kv_heads * 256))
    routes = torch.zeros((2, 2052), device=device, dtype=torch.int32)
    bt = torch.zeros((2, 4), device=device, dtype=torch.int32)
    t2r = torch.zeros((2,), device=device, dtype=torch.int32)
    gate = torch.empty((2, hq, 256), device=device, dtype=torch.bfloat16)
    out = torch.empty((2, hq, 256), device=device, dtype=torch.bfloat16)

    op = QsaDecodeWarpMmaSm100D256(
        evict_kv=evict_kv,
        fused_gate=fused_gate,
        group_size=group_size,
        num_kv_heads=num_kv_heads,
    )
    compile_opts = cute_compile_options("--opt-level 3 --enable-tvm-ffi", device=device)

    def _build():
        return cute.compile(
            op,
            Int32(2),
            Int64(256),
            Int32(2),
            Int32(4),
            Int32(64),
            Int32(64),
            Int32(1),
            Int32(0),
            _mark_3d(q, 16),
            cute.runtime.from_dlpack(k_tma, assumed_align=16).mark_layout_dynamic(leading_dim=1),
            cute.runtime.from_dlpack(v_tma, assumed_align=16).mark_layout_dynamic(leading_dim=1),
            _make_fake_kv_3d(num_kv_heads),
            _make_fake_kv_3d(num_kv_heads),
            cute.runtime.from_dlpack(routes, assumed_align=4).mark_layout_dynamic(leading_dim=1),
            cute.runtime.from_dlpack(bt, assumed_align=4).mark_layout_dynamic(leading_dim=1),
            _mark_1d(t2r, 4),
            _mark_3d(gate, 16),
            _mark_3d(out, 16),
            Float32(0.0625),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options=compile_opts,
        )

    return load_or_compile_cute_aot(
        key_parts=(
            "qwen38_qsa_cute_decode_warp_mma_sm100_v5",
            hq,
            num_kv_heads,
            op.group_size,
            op.evict_kv,
            op.fused_gate,
            op.kv_stages,
        ),
        source_files=_AOT_SOURCES,
        compile_options=compile_opts,
        enable_tvm_ffi=True,
        build_fn=_build,
    )


def _compile_qsa_cute_decode_warp_mma(
    evict_kv: bool = True,
    fused_gate: bool = False,
    group_size: int = 6,
    num_kv_heads: int = 1,
):
    return _compile_qsa_cute_decode_warp_mma_cached(
        evict_kv, fused_gate, group_size, num_kv_heads
    )


@lru_cache(maxsize=64)
def _compile_qsa_cute_fwd_cached(
    group_size: int,
    r_q: int,
    paged_kv: bool,
    split_mode: bool,
    write_lse: bool,
    hkv: int,
    n_sms: int,
):
    device = torch.device("cuda", torch.cuda.current_device())
    hq = group_size * hkv
    q = torch.empty((2, hq, 256), device=device, dtype=torch.bfloat16)
    kc = torch.empty((2, 64, hkv, 256), device=device, dtype=torch.bfloat16)
    vc = torch.empty((2, 64, hkv, 256), device=device, dtype=torch.bfloat16)
    k, v = kc.view(128, hkv, 256), vc.view(128, hkv, 256)
    k_tma = k.permute(0, 2, 1).unsqueeze(-1)
    v_tma = v.permute(0, 2, 1).unsqueeze(-1)
    routes = torch.zeros((2, 2052), device=device, dtype=torch.int32)
    bt = torch.zeros((2, 4), device=device, dtype=torch.int32)
    starts = torch.zeros((2,), device=device, dtype=torch.int64)
    lens = torch.ones((2,), device=device, dtype=torch.int32)
    tok2req = torch.zeros((2,), device=device, dtype=torch.int32)
    out = torch.empty((2, hq, 256), device=device, dtype=torch.bfloat16)
    lse = torch.empty((2, hq), device=device, dtype=torch.float32)
    pout = torch.empty((8, 2, hq, 256), device=device, dtype=torch.float32)
    plse = torch.empty((8, 2, hq), device=device, dtype=torch.float32)
    tot = torch.empty((n_sms, 64, 128, 4), device=device, dtype=torch.float32)
    wc = torch.zeros((8,), device=device, dtype=torch.int32)
    active_list = torch.zeros((8192,), device=device, dtype=torch.int32)

    op = QsaForwardSm100D256(
        group_size=group_size,
        r_q=r_q,
        paged_kv=paged_kv,
        split_mode=split_mode,
        write_lse=write_lse,
        dynamic_lpt=not split_mode,
        persistent_sm_ctas=n_sms,
        num_kv_heads=hkv,
    )
    compile_opts = cute_compile_options("--opt-level 3 --enable-tvm-ffi", device=device)

    def _build():
        k_arg = _make_fake_kv_3d(hkv) if paged_kv else _mark_3d(k, 16)
        v_arg = _make_fake_kv_3d(hkv) if paged_kv else _mark_3d(v, 16)
        return cute.compile(
            op,
            Int32(2),
            Int64(128),
            Int32(64),
            Int32(64),
            Int32(1),
            Int32(0),
            Int32(2),
            Int32(4),
            _mark_3d(q, 16),
            cute.runtime.from_dlpack(k_tma, assumed_align=16).mark_layout_dynamic(leading_dim=1),
            cute.runtime.from_dlpack(v_tma, assumed_align=16).mark_layout_dynamic(leading_dim=1),
            k_arg,
            v_arg,
            cute.runtime.from_dlpack(routes, assumed_align=4).mark_layout_dynamic(leading_dim=1),
            cute.runtime.from_dlpack(bt, assumed_align=4).mark_layout_dynamic(leading_dim=1),
            _mark_1d(starts, 8),
            _mark_1d(lens, 4),
            _mark_1d(tok2req, 4),
            _mark_3d(out, 16),
            _mark_2d(lse, 4),
            cute.runtime.from_dlpack(pout, assumed_align=16).mark_compact_shape_dynamic(
                mode=1, stride_order=(0, 1, 2, 3)
            ),
            cute.runtime.from_dlpack(plse, assumed_align=4).mark_compact_shape_dynamic(
                mode=1, stride_order=(0, 1, 2)
            ),
            cute.runtime.from_dlpack(tot, assumed_align=16).mark_compact_shape_dynamic(
                mode=0, stride_order=(0, 1, 2, 3)
            ),
            _mark_1d(wc, 4),
            _mark_1d(active_list, 4),
            Float32(0.0625),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options=compile_opts,
        )

    return load_or_compile_cute_aot(
        key_parts=(
            "qwen38_qsa_cute_fwd_sm100_v33",
            hq,
            hkv,
            group_size,
            r_q,
            paged_kv,
            split_mode,
            write_lse,
            n_sms,
        ),
        source_files=_AOT_SOURCES,
        compile_options=compile_opts,
        enable_tvm_ffi=True,
        build_fn=_build,
    )


def _compile_qsa_cute_fwd(
    group_size: int,
    r_q: int,
    paged_kv: bool,
    split_mode: bool,
    write_lse: bool,
    num_kv_heads: Optional[int] = None,
):
    device = torch.device("cuda", torch.cuda.current_device())
    n_sms = max(2, sm_count(device))
    return _compile_qsa_cute_fwd_cached(
        group_size, r_q, paged_kv, split_mode, write_lse, _resolve_hkv(group_size, num_kv_heads), n_sms
    )


@lru_cache(maxsize=32)
def _compile_qsa_cute_classify_cached(group_size: int, r_q: int, split_mode: bool, hkv: int):
    return compile_qsa_cute_classify(group_size, r_q, split_mode, _AOT_SOURCES, num_kv_heads=hkv)


def _compile_qsa_cute_classify(
    group_size: int,
    r_q: int,
    split_mode: bool,
    num_kv_heads: Optional[int] = None,
):
    return _compile_qsa_cute_classify_cached(
        group_size, r_q, split_mode, _resolve_hkv(group_size, num_kv_heads)
    )


@lru_cache(maxsize=64)
def _compile_qsa_cute_sparse_cached(
    group_size: int,
    paged_kv: bool,
    write_lse: bool,
    fused_gate: bool,
    write_ungated: bool,
    hkv: int,
):
    return compile_qsa_cute_sparse(
        group_size,
        paged_kv,
        write_lse,
        fused_gate,
        write_ungated,
        _AOT_SOURCES,
        num_kv_heads=hkv,
    )


def _compile_qsa_cute_sparse(
    group_size: int,
    paged_kv: bool,
    write_lse: bool,
    fused_gate: bool = False,
    write_ungated: bool = True,
    num_kv_heads: Optional[int] = None,
):
    return _compile_qsa_cute_sparse_cached(
        group_size,
        paged_kv,
        write_lse,
        fused_gate,
        write_ungated,
        _resolve_hkv(group_size, num_kv_heads),
    )


@lru_cache(maxsize=16)
def _compile_qsa_cute_compact_splits_cached(group_size: int, r_q: int, hkv: int):
    device = torch.device("cuda", torch.cuda.current_device())
    hq = group_size * hkv
    routes = torch.zeros((2, 2052), device=device, dtype=torch.int32)
    plse = torch.empty((8, 2, hq), device=device, dtype=torch.float32)
    wc = torch.zeros((8,), device=device, dtype=torch.int32)
    active_list = torch.zeros((8192,), device=device, dtype=torch.int32)

    op = QsaCompactSplitsSm100(group_size=group_size, r_q=r_q, num_kv_heads=hkv)
    compile_opts = cute_compile_options("--opt-level 3 --enable-tvm-ffi", device=device)

    def _build():
        return cute.compile(
            op,
            Int32(2),
            Int32(0),
            cute.runtime.from_dlpack(routes, assumed_align=4).mark_layout_dynamic(leading_dim=1),
            cute.runtime.from_dlpack(plse, assumed_align=4).mark_compact_shape_dynamic(
                mode=1, stride_order=(0, 1, 2)
            ),
            _mark_1d(wc, 4),
            _mark_1d(active_list, 4),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options=compile_opts,
        )

    return load_or_compile_cute_aot(
        key_parts=("qwen38_qsa_cute_compact_splits_sm100_v3", hq, hkv, group_size, r_q),
        source_files=_AOT_SOURCES,
        compile_options=compile_opts,
        enable_tvm_ffi=True,
        build_fn=_build,
    )


def _compile_qsa_cute_compact_splits(
    group_size: int,
    r_q: int,
    num_kv_heads: Optional[int] = None,
):
    return _compile_qsa_cute_compact_splits_cached(
        group_size, r_q, _resolve_hkv(group_size, num_kv_heads)
    )


@lru_cache(maxsize=64)
def _compile_qsa_cute_merge(
    num_heads: int,
    write_lse: bool,
    fused_gate: bool = False,
    write_ungated: bool = True,
):
    device = torch.device("cuda", torch.cuda.current_device())
    pout = torch.empty((8, 2, num_heads, 256), device=device, dtype=torch.float32)
    plse = torch.empty((8, 2, num_heads), device=device, dtype=torch.float32)
    out = torch.empty((2, num_heads, 256), device=device, dtype=torch.bfloat16)
    lse = torch.empty((2, num_heads), device=device, dtype=torch.float32)

    op = QsaMergeSplitsSm100(
        num_heads,
        write_lse=write_lse,
        fused_gate=fused_gate,
        write_ungated=write_ungated,
    )
    merge_opts = cute_compile_options("--opt-level 3 --enable-tvm-ffi", device=device)

    def _build():
        return cute.compile(
            op,
            Int32(2),
            cute.runtime.from_dlpack(pout, assumed_align=16).mark_compact_shape_dynamic(
                mode=1, stride_order=(0, 1, 2, 3)
            ),
            cute.runtime.from_dlpack(plse, assumed_align=4).mark_compact_shape_dynamic(
                mode=1, stride_order=(0, 1, 2)
            ),
            _mark_3d(out, 16),
            _mark_3d(out, 16),
            _mark_3d(out, 16),
            _mark_2d(lse, 4),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options=merge_opts,
        )

    return load_or_compile_cute_aot(
        key_parts=(
            "qwen38_qsa_cute_merge_sm100_v13",
            num_heads,
            op.heads_per_cta,
            write_lse,
            fused_gate,
            write_ungated,
        ),
        source_files=_AOT_SOURCES,
        compile_options=merge_opts,
        enable_tvm_ffi=True,
        build_fn=_build,
    )


_DUMMY_CACHE: dict[tuple[int, int, int], tuple[torch.Tensor, ...]] = {}
_TOTAL_SCRATCH_CACHE: dict[int, torch.Tensor] = {}
_WORK_COUNTER_CACHE: dict[int, torch.Tensor] = {}
_ACTIVE_LIST_CACHE: dict[int, torch.Tensor] = {}
_HET_COUNTER_CACHE: dict[int, torch.Tensor] = {}
_HET_LIST_CACHE: dict[int, torch.Tensor] = {}
_SPLIT_EXACT_CACHE: dict[tuple[int, int, int], tuple[torch.Tensor, torch.Tensor]] = {}


def _get_dummies(device: torch.device, hq: int, hkv: Optional[int] = None):
    idx = device.index if device.index is not None else torch.cuda.current_device()
    hkv_eff = (1 if hq in (6, 8) else 2) if hkv is None else int(hkv)
    key = (idx, hq, hkv_eff)
    cached = _DUMMY_CACHE.get(key)
    if cached is None:
        with torch.cuda.device(device):
            d_bt = torch.zeros((1, 1), device=device, dtype=torch.int32)
            d_starts = torch.zeros((1,), device=device, dtype=torch.int64)
            d_lens = torch.zeros((1,), device=device, dtype=torch.int32)
            d_bf16 = torch.empty((1, hq, 256), device=device, dtype=torch.bfloat16)
            d_lse = torch.empty((1, hq), device=device, dtype=torch.float32)
            d_pout = torch.empty((8, 1, hq, 256), device=device, dtype=torch.float32)
            d_plse = torch.empty((8, 1, hq), device=device, dtype=torch.float32)
            d_tot = torch.empty((1, 64, 128, 4), device=device, dtype=torch.float32)
            d_wc = torch.zeros((8,), device=device, dtype=torch.int32)
            d_kv_buf = torch.empty((64, hkv_eff, 256), device=device, dtype=torch.bfloat16)
            d_kv_tma = d_kv_buf.permute(0, 2, 1).unsqueeze(-1)
            d_v_tma_mn = torch.as_strided(
                d_kv_buf,
                (256, 64, hkv_eff, 1),
                (1, 256 * hkv_eff, 256, 64 * 256 * hkv_eff),
            )
        cached = (d_bt, d_starts, d_lens, d_bf16, d_lse, d_pout, d_plse, d_tot, d_wc, d_kv_tma, d_v_tma_mn)
        if not torch.cuda.is_current_stream_capturing():
            _DUMMY_CACHE[key] = cached
    return cached


def _get_total_scratch(device: torch.device) -> torch.Tensor:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    buf = _TOTAL_SCRATCH_CACHE.get(idx)
    if buf is None:
        n_sms = max(2, sm_count(device))
        with torch.cuda.device(device):
            buf = torch.empty(
                (n_sms, 64, 128, 4),
                device=device,
                dtype=torch.float32,
            )
        if not torch.cuda.is_current_stream_capturing():
            _TOTAL_SCRATCH_CACHE[idx] = buf
    return buf


def _get_work_counters(device: torch.device) -> torch.Tensor:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    buf = _WORK_COUNTER_CACHE.get(idx)
    if buf is None:
        with torch.cuda.device(device):
            buf = torch.zeros((8,), device=device, dtype=torch.int32)
        if not torch.cuda.is_current_stream_capturing():
            _WORK_COUNTER_CACHE[idx] = buf
    return buf


def _get_active_list(device: torch.device, min_elems: int = 8192) -> torch.Tensor:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    buf = _ACTIVE_LIST_CACHE.get(idx)
    if buf is None or buf.numel() < min_elems:
        alloc = max(8192, min_elems)
        with torch.cuda.device(device):
            buf = torch.empty((alloc,), device=device, dtype=torch.int32)
        if not torch.cuda.is_current_stream_capturing():
            _ACTIVE_LIST_CACHE[idx] = buf
    return buf


def _get_het_counters(device: torch.device) -> torch.Tensor:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    buf = _HET_COUNTER_CACHE.get(idx)
    if buf is None:
        with torch.cuda.device(device):
            buf = torch.zeros((2,), device=device, dtype=torch.int32)
        if not torch.cuda.is_current_stream_capturing():
            _HET_COUNTER_CACHE[idx] = buf
    return buf


def _get_het_list(device: torch.device, min_elems: int = 8192) -> torch.Tensor:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    buf = _HET_LIST_CACHE.get(idx)
    if buf is None or buf.numel() < min_elems:
        alloc = max(8192, min_elems)
        with torch.cuda.device(device):
            buf = torch.empty((alloc,), device=device, dtype=torch.int32)
        if not torch.cuda.is_current_stream_capturing():
            _HET_LIST_CACHE[idx] = buf
    return buf


def _get_split_buffers(device: torch.device, rows: int, hq: int) -> tuple[torch.Tensor, torch.Tensor]:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (idx, rows, hq)
    cached = _SPLIT_EXACT_CACHE.get(key)
    if cached is None:
        with torch.cuda.device(device):
            pout = torch.empty((8, rows, hq, 256), device=device, dtype=torch.float32)
            plse = torch.empty((8, rows, hq), device=device, dtype=torch.float32)
        cached = (pout, plse)
        if not torch.cuda.is_current_stream_capturing() and len(_SPLIT_EXACT_CACHE) < 32:
            _SPLIT_EXACT_CACHE[key] = cached
    return cached


def _is_compact_3d(t: torch.Tensor) -> bool:
    return (
        t.ndim == 3
        and t.stride(2) == 1
        and t.stride(1) == t.shape[2]
        and t.stride(0) == t.shape[1] * t.shape[2]
        and (t.data_ptr() % 16) == 0
    )


def try_qwen38_qsa_cute_paged_forward(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    out: torch.Tensor,
    *,
    gate: Optional[torch.Tensor] = None,
    scale: float = 1.0 / 16.0,
) -> bool:
    """Fast SM100 CuTe paged QSA forward (transposed decode, warp-MMA decode, split-8 & dynamic-LPT prefill).

    Supports both contiguous ``LBNHC`` ``[num_blocks, page_size, 1, 256]`` caches and
    vLLM 0.32's block-outermost / page-padded interleaved ``BLNHC``/``BLHNC`` views
    (arbitrary ``page_size >= 1``, ``stride(1)`` divisible by 256, ``stride(0)`` a multiple
    of ``stride(1)`` >= ``page_size * stride(1)``), both 2051-col and packed 2052-col
    ``logical_indices`` (with trailing ``valid_count``), and fused 0-ULP sigmoid gate.
    """
    if k_cache.ndim != 4 or v_cache.shape != k_cache.shape:
        return False
    num_blocks, page_size, hkv, hd = k_cache.shape
    if num_blocks <= 0 or page_size <= 0 or hd != 256:
        return False
    if q.ndim != 3 or q.shape[2] != 256:
        return False
    hq = q.shape[1]
    if (hq, hkv) not in QWEN38_QSA_SUPPORTED_PAGED_CUTE_HEAD_PAIRS:
        return False
    group_size = hq // hkv
    if k_cache.stride(3) != 1 or v_cache.stride(3) != 1:
        return False
    k_stride_tok = k_cache.stride(1)
    v_stride_tok = v_cache.stride(1)
    if (
        k_stride_tok != v_stride_tok
        or k_stride_tok < 256
        or (k_stride_tok % 256) != 0
        or (k_cache.data_ptr() % 16) != 0
        or (v_cache.data_ptr() % 16) != 0
    ):
        return False
    if hkv > 1:
        k_stride_head = k_cache.stride(2)
        v_stride_head = v_cache.stride(2)
        if k_stride_head != v_stride_head or k_stride_head < 256 or (k_stride_head % 256) != 0:
            return False
    else:
        k_stride_head = 256
        v_stride_head = 256
    if num_blocks == 1:
        block_stride_tokens = page_size
    else:
        k_stride_blk = k_cache.stride(0)
        v_stride_blk = v_cache.stride(0)
        if (
            k_stride_blk != v_stride_blk
            or k_stride_blk < page_size * k_stride_tok
            or (k_stride_blk % k_stride_tok) != 0
        ):
            return False
        block_stride_tokens = k_stride_blk // k_stride_tok
        if block_stride_tokens >= (1 << 31):
            return False
    if not (_is_compact_3d(q) and _is_compact_3d(out)):
        return False
    if gate is not None and not _is_compact_3d(gate):
        return False
    if (
        logical_indices.ndim != 2
        or logical_indices.shape[1] not in (QWEN38_QSA_FWD_TOPK, QWEN38_QSA_FWD_TOPK + 1)
        or logical_indices.stride(1) != 1
        or (logical_indices.data_ptr() % 4) != 0
    ):
        return False
    if (
        block_table.ndim != 2
        or block_table.stride(1) != 1
        or (block_table.data_ptr() % 4) != 0
        or not token_to_req.is_contiguous()
    ):
        return False

    rows = q.shape[0]
    if rows == 0:
        return True
    torch.cuda.set_device(q.device)
    kv_rows = (num_blocks - 1) * block_stride_tokens + page_size
    kv_row_stride = 1
    k_3d = torch.as_strided(k_cache, (kv_rows, hkv, 256), (k_stride_tok, k_stride_head, 1))
    v_3d = torch.as_strided(v_cache, (kv_rows, hkv, 256), (v_stride_tok, v_stride_head, 1))
    num_reqs, max_blks = block_table.shape
    has_valid_count = 1 if logical_indices.shape[1] == QWEN38_QSA_FWD_TOPK + 1 else 0
    _, d_starts, d_lens, d_bf16, d_lse, d_pout, d_plse, d_tot, d_wc, d_kv_tma, d_v_tma_mn = _get_dummies(
        q.device, hq, hkv
    )
    has_gate = gate is not None
    gate_t = gate if has_gate else out

    if 64 <= kv_rows < (1 << 31) - 1:
        k_tma = torch.as_strided(
            k_cache, (kv_rows, 256, hkv, 1), (k_stride_tok, 1, k_stride_head, k_stride_tok)
        )
        v_tma_k = torch.as_strided(
            v_cache, (kv_rows, 256, hkv, 1), (v_stride_tok, 1, v_stride_head, v_stride_tok)
        )
        v_tma_mn = torch.as_strided(
            v_cache, (256, kv_rows, hkv, 1), (1, v_stride_tok, v_stride_head, v_stride_tok)
        )
    else:
        k_tma = d_kv_tma
        v_tma_k = d_kv_tma
        v_tma_mn = d_v_tma_mn

    if group_size in (6, 8) and (rows <= 128 or rows <= num_reqs * 4):
        n_sms = sm_count(q.device)
        eff_rows = rows * hkv
        if eff_rows > n_sms:
            wm_fn = _compile_qsa_cute_decode_warp_mma(
                True, has_gate, group_size=group_size, num_kv_heads=hkv
            )
            wm_fn(
                rows, kv_rows, num_reqs, max_blks,
                page_size, block_stride_tokens, kv_row_stride, has_valid_count,
                q, k_tma, v_tma_k, k_3d, v_3d, logical_indices,
                block_table, token_to_req,
                gate_t, out, float(scale),
            )
            return True
        # 152-SM GB300 fits 19x8 / 38x4 / 76x2 clusters in one wave; keep B200 (148-SM) exact (18, 36, 72).
        c8_hi, c4_hi, c2_hi = (19, 38, 76) if sm_count(q.device) >= 152 else (18, 36, 72)
        if 8 < eff_rows <= c8_hi:
            part_out, part_lse = _get_split_buffers(q.device, rows, hq)
            dec_fn = _compile_qsa_cute_decode(
                8, True, False, False, group_size=group_size, num_kv_heads=hkv
            )
            merge_fn = _compile_qsa_cute_merge(hq, False, has_gate, not has_gate)
            dec_fn(
                rows, kv_rows, num_reqs, max_blks,
                page_size, block_stride_tokens, kv_row_stride, has_valid_count,
                q, k_tma, v_tma_mn, k_3d, v_3d, logical_indices,
                block_table, token_to_req,
                d_bf16, d_bf16, part_out, part_lse, float(scale),
            )
            merge_fn(rows, part_out, part_lse, out, gate_t, out, d_lse)
            return True
        if eff_rows <= 8:
            cluster_size, evict_kv = 8, False
        elif eff_rows <= c4_hi:
            cluster_size, evict_kv = 4, False
        elif eff_rows <= c2_hi:
            cluster_size, evict_kv = 2, True
        else:
            cluster_size, evict_kv = 1, True
        dec_fn = _compile_qsa_cute_decode(
            cluster_size, False, evict_kv, has_gate, group_size=group_size, num_kv_heads=hkv
        )
        dec_fn(
            rows, kv_rows, num_reqs, max_blks,
            page_size, block_stride_tokens, kv_row_stride, has_valid_count,
            q, k_tma, v_tma_mn, k_3d, v_3d, logical_indices,
            block_table, token_to_req,
            gate_t, out, d_pout, d_plse, float(scale),
        )
        return True

    if rows <= 2048:
        # At group_size=8, r_q=16 -> sEpiPart=130 KiB > 128 KiB sK+sV alias; use r_q=14 (116.5 KiB).
        r_q_split = 20 if group_size == 6 else (8 if group_size == 12 else 14)
        part_out, part_lse = _get_split_buffers(q.device, rows, hq)
        work_cnt = _get_work_counters(q.device)
        active_list = _get_active_list(q.device, 8192)
        het_cnt = _get_het_counters(q.device)
        het_list = _get_het_list(q.device, rows)
        classify_fn = _compile_qsa_cute_classify(group_size, r_q_split, True, num_kv_heads=hkv)
        fn = _compile_qsa_cute_fwd(group_size, r_q_split, True, True, False, num_kv_heads=hkv)
        merge_fn = _compile_qsa_cute_merge(hq, False, has_gate, not has_gate)
        sparse_fn = _compile_qsa_cute_sparse(group_size, True, False, has_gate, not has_gate, num_kv_heads=hkv)
        classify_fn(rows, num_reqs, has_valid_count, logical_indices, token_to_req, part_lse, work_cnt, active_list, het_cnt, het_list)
        fn(
            rows, kv_rows, page_size, block_stride_tokens, kv_row_stride, has_valid_count, num_reqs, max_blks,
            q, k_tma, v_tma_k, k_3d, v_3d, logical_indices,
            block_table, d_starts, d_lens, token_to_req,
            d_bf16, d_lse, part_out, part_lse, d_tot, work_cnt, active_list, float(scale),
        )
        merge_fn(rows, part_out, part_lse, out, gate_t, out, d_lse)
        sparse_fn(
            rows, kv_rows, num_reqs, max_blks, page_size, block_stride_tokens, kv_row_stride, has_valid_count,
            q, k_tma, v_tma_k, k_3d, v_3d, logical_indices,
            block_table, d_starts, d_lens, token_to_req,
            out, gate_t, out, d_lse, het_cnt, het_list, float(scale),
        )
        return True

    r_q_long = 8 if group_size == 12 else 16
    q_blocks = (rows + r_q_long - 1) // r_q_long
    tot_scratch = _get_total_scratch(q.device)
    work_cnt = _get_work_counters(q.device)
    active_list = _get_active_list(q.device, q_blocks)
    het_cnt = _get_het_counters(q.device)
    het_list = _get_het_list(q.device, rows)
    classify_fn = _compile_qsa_cute_classify(group_size, r_q_long, False, num_kv_heads=hkv)
    fn = _compile_qsa_cute_fwd(group_size, r_q_long, True, False, False, num_kv_heads=hkv)
    sparse_fn = _compile_qsa_cute_sparse(group_size, True, False, False, True, num_kv_heads=hkv)
    classify_fn(rows, num_reqs, has_valid_count, logical_indices, token_to_req, d_plse, work_cnt, active_list, het_cnt, het_list)
    fn(
        rows, kv_rows, page_size, block_stride_tokens, kv_row_stride, has_valid_count, num_reqs, max_blks,
        q, k_tma, v_tma_k, k_3d, v_3d, logical_indices,
        block_table, d_starts, d_lens, token_to_req,
        out, d_lse, d_pout, d_plse, tot_scratch, work_cnt, active_list, float(scale),
    )
    sparse_fn(
        rows, kv_rows, num_reqs, max_blks, page_size, block_stride_tokens, kv_row_stride, has_valid_count,
        q, k_tma, v_tma_k, k_3d, v_3d, logical_indices,
        block_table, d_starts, d_lens, token_to_req,
        out, gate_t, out, d_lse, het_cnt, het_list, float(scale),
    )
    if has_gate:
        qwen38_qsa_apply_sigmoid_gate(out, gate, out)
    return True


def try_qwen38_qsa_cute_contiguous_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    logical_indices: torch.Tensor,
    sequence_starts: torch.Tensor,
    sequence_lengths: torch.Tensor,
    token_to_req: torch.Tensor,
    out: torch.Tensor,
    *,
    gate: Optional[torch.Tensor] = None,
    gated_out: Optional[torch.Tensor] = None,
    lse: Optional[torch.Tensor] = None,
    write_ungated: bool = True,
    scale: float = 1.0 / 16.0,
) -> bool:
    """Fast SM100 CuTe contiguous QSA forward (24Q/2KV, 16Q/2KV, 8Q/1KV, 6Q/1KV)."""
    if not (_is_compact_3d(q) and _is_compact_3d(k) and _is_compact_3d(v)):
        return False
    if q.shape[2] != 256 or k.shape[2] != 256 or v.shape != k.shape:
        return False
    hq = q.shape[1]
    hkv = k.shape[1]
    if (hq, hkv) not in QWEN38_QSA_SUPPORTED_HEAD_PAIRS:
        return False
    group_size = hq // hkv
    has_gate = gate is not None and gated_out is not None
    if not write_ungated and not has_gate:
        return False
    if write_ungated and not _is_compact_3d(out):
        return False
    if has_gate and not (_is_compact_3d(gate) and _is_compact_3d(gated_out)):
        return False
    write_lse = lse is not None
    if write_lse and not lse.is_contiguous():
        return False
    if (
        logical_indices.ndim != 2
        or logical_indices.shape[1] not in (QWEN38_QSA_FWD_TOPK, QWEN38_QSA_FWD_TOPK + 1)
        or logical_indices.stride(1) != 1
        or (logical_indices.data_ptr() % 4) != 0
    ):
        return False
    if not (sequence_starts.is_contiguous() and sequence_lengths.is_contiguous() and token_to_req.is_contiguous()):
        return False

    rows = q.shape[0]
    if rows == 0:
        return True
    torch.cuda.set_device(q.device)
    kv_rows = k.shape[0]
    num_reqs = sequence_starts.shape[0]
    has_valid_count = 1 if logical_indices.shape[1] == QWEN38_QSA_FWD_TOPK + 1 else 0
    d_bt, _, _, d_bf16, d_lse, d_pout, d_plse, d_tot, d_wc, d_kv_tma, _ = _get_dummies(
        q.device, hq, hkv
    )

    if kv_rows >= 64:
        k_tma_fwd = k.permute(0, 2, 1).unsqueeze(-1)
        v_tma_fwd = v.permute(0, 2, 1).unsqueeze(-1)
    else:
        k_tma_fwd = d_kv_tma
        v_tma_fwd = d_kv_tma

    ung_target = out if write_ungated else gated_out
    lse_t = lse if write_lse else d_lse
    gate_t = gate if has_gate else ung_target
    gated_t = gated_out if has_gate else ung_target

    if rows <= 1536:
        if rows <= 64:
            r_q = 1
        elif group_size == 12:
            r_q = 8
        elif group_size == 8:
            # At group_size=8, r_q=16 -> sEpiPart=130 KiB > 128 KiB sK+sV alias; use r_q=14 (116.5 KiB).
            r_q = 14
        else:
            r_q = 20
        part_out, part_lse = _get_split_buffers(q.device, rows, hq)
        work_cnt = _get_work_counters(q.device)
        active_list = _get_active_list(q.device, 8192)
        if r_q > 1:
            het_cnt = _get_het_counters(q.device)
            het_list = _get_het_list(q.device, rows)
            classify_fn = _compile_qsa_cute_classify(group_size, r_q, True, num_kv_heads=hkv)
            classify_fn(rows, num_reqs, has_valid_count, logical_indices, token_to_req, part_lse, work_cnt, active_list, het_cnt, het_list)
        fn = _compile_qsa_cute_fwd(group_size, r_q, False, True, False, num_kv_heads=hkv)
        merge_fn = _compile_qsa_cute_merge(hq, write_lse, has_gate, write_ungated)
        fn(
            rows, kv_rows, 64, 64, 1, has_valid_count, num_reqs, 1,
            q, k_tma_fwd, v_tma_fwd, k, v, logical_indices,
            d_bt, sequence_starts, sequence_lengths, token_to_req,
            d_bf16, d_lse, part_out, part_lse, d_tot, work_cnt, active_list, float(scale),
        )
        merge_fn(rows, part_out, part_lse, ung_target, gate_t, gated_t, lse_t)
        if r_q > 1:
            sparse_fn = _compile_qsa_cute_sparse(
                group_size, False, write_lse, has_gate, write_ungated, num_kv_heads=hkv
            )
            sparse_fn(
                rows, kv_rows, num_reqs, 1, 64, 64, 1, has_valid_count,
                q, k_tma_fwd, v_tma_fwd, k, v, logical_indices,
                d_bt, sequence_starts, sequence_lengths, token_to_req,
                ung_target, gate_t, gated_t, lse_t, het_cnt, het_list, float(scale),
            )
        return True

    r_q_long = 8 if group_size == 12 else 16
    q_blocks = (rows + r_q_long - 1) // r_q_long
    tot_scratch = _get_total_scratch(q.device)
    work_cnt = _get_work_counters(q.device)
    active_list = _get_active_list(q.device, q_blocks)
    het_cnt = _get_het_counters(q.device)
    het_list = _get_het_list(q.device, rows)
    classify_fn = _compile_qsa_cute_classify(group_size, r_q_long, False, num_kv_heads=hkv)
    fn = _compile_qsa_cute_fwd(group_size, r_q_long, False, False, write_lse, num_kv_heads=hkv)
    sparse_fn = _compile_qsa_cute_sparse(group_size, False, write_lse, False, True, num_kv_heads=hkv)
    classify_fn(rows, num_reqs, has_valid_count, logical_indices, token_to_req, d_plse, work_cnt, active_list, het_cnt, het_list)
    fn(
        rows, kv_rows, 64, 64, 1, has_valid_count, num_reqs, 1,
        q, k_tma_fwd, v_tma_fwd, k, v, logical_indices,
        d_bt, sequence_starts, sequence_lengths, token_to_req,
        ung_target, lse_t, d_pout, d_plse, tot_scratch, work_cnt, active_list, float(scale),
    )
    sparse_fn(
        rows, kv_rows, num_reqs, 1, 64, 64, 1, has_valid_count,
        q, k_tma_fwd, v_tma_fwd, k, v, logical_indices,
        d_bt, sequence_starts, sequence_lengths, token_to_req,
        ung_target, gate_t, gated_t, lse_t, het_cnt, het_list, float(scale),
    )
    if has_gate:
        qwen38_qsa_apply_sigmoid_gate(ung_target, gate, gated_out)
    return True


__all__ = [
    "QsaClassifyBlocksSm100",
    "QsaCompactSplitsSm100",
    "QsaDecodeSm100D256",
    "QsaDecodeWarpMmaSm100D256",
    "QsaForwardSm100D256",
    "QsaMergeSplitsSm100",
    "QsaSparseWarpMmaSm100D256",
    "qwen38_qsa_apply_sigmoid_gate",
    "try_qwen38_qsa_cute_contiguous_forward",
    "try_qwen38_qsa_cute_paged_forward",
]
