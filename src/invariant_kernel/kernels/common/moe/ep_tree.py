# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Shared canonical EP BF16 binary-tree reducers and K=8 virtual-EP combine.

Provides model-agnostic, topology-invariant Expert Parallelism (EP) primitives
shared across GLM-5.3, Inkling-2, and future MoE models:

- :func:`canonical_bf16_tree_reduce`: canonical pairwise BF16 binary-tree
  reduction matching :mod:`invariant_kernel.kernels.common.dist_p2p` for
  either a stacked ``[L, M, N]`` tensor or a sequence of ``1, 2, 4, or 8``
  leaf tensors.
- :func:`combine_k8_ep_tree`: combines ``K=8`` routed MoE outputs across
  ``ep_tree_leaves in (2, 4, 8)`` virtual EP leaves via
  :func:`sm100_swiglu_moe_combine_slots`.
- :func:`get_ep_symm_ring`, :func:`reduce_ep_bf16_tree`,
  :class:`EpAllReduceGradFn`, and :class:`EpTreeReduceOutputFn`: reusable
  ``SymmP2P`` NVLink BF16 binary-tree collective & autograd wrappers with
  bounded NCCL ``all_gather`` fallback.
"""

from __future__ import annotations

from collections.abc import Sequence
import os
from pathlib import Path
import threading
from typing import Any, Callable

import torch
import torch.distributed as dist

from ..arch import cute_compile_options, is_sm100
from ..cute_aot_cache import load_or_compile_cute_aot
from ..dist_p2p import (
    DEFAULT_SYMM_MAX_BYTES,
    SYMM_NUM_SLOTS,
    SYMM_SIG_BYTES,
    SYMM_SLOT_ALIGN_BYTES,
    SymmP2PPool,
    SymmSlotRing,
    align_up,
    bounded_all_gather_fallback,
    canonical_bf16_tree_reduce as _dist_canonical_bf16_tree_reduce,
    p2p_allreduce_into,
)
from .sm100_swiglu import sm100_swiglu_moe_combine_slots

SUPPORTED_TREE_LEAVES: tuple[int, ...] = (1, 2, 4, 8)
SUPPORTED_K8_EP_TREE_LEAVES: tuple[int, ...] = (2, 4, 8)

_SYMM_RING_LOCK = threading.Lock()
_SYMM_RING_CACHE: dict[int, SymmSlotRing] = {}

_RSAG_MAX_BYTES: int = 48 * 1024 * 1024  # 2x(s0+s1) for <=12 MiB BF16 EP8 (44 MiB + sig)
_RSAG_SIG_BYTES: int = 65536
_RSAG_POOL_LOCK = threading.Lock()
_RSAG_META_CACHE: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]] = {}
_RSAG_RUNNER_CACHE: dict[tuple[int, int, int, int], Callable[..., None]] = {}


def _ep_tree_rsag_enabled() -> bool:
    return os.environ.get("EP_TREE_RSAG", "1") != "0"


def _get_ep_rsag_meta(
    ep_group: dist.ProcessGroup,
    device: torch.device,
    ep_size: int,
    slot_bytes_needed: int,
    *,
    tag: str = "moe_ep_rsag",
) -> tuple[SymmP2PPool, torch.Tensor, torch.Tensor, torch.Tensor, int] | None:
    if ep_size != 8 or not is_sm100(device):
        return None
    # Align slot capacity to 1 MiB so +1 canary (e.g. m=1536 -> 1537) reuses the same pool.
    per_slot = align_up(max(4096, int(slot_bytes_needed)), 1024 * 1024)
    total_bytes = align_up(4 * per_slot, 4096) + _RSAG_SIG_BYTES
    if total_bytes > _RSAG_MAX_BYTES:
        return None
    pool = SymmP2PPool.get_or_create(
        ep_group,
        device,
        total_bytes,
        expected_world_size=ep_size,
        tag=tag,
        max_bytes=_RSAG_MAX_BYTES,
        prefer_vmm=True,
    )
    if pool is None or pool.world_size != ep_size:
        return None
    with _RSAG_POOL_LOCK:
        cached = _RSAG_META_CACHE.get(id(pool))
        if cached is not None and cached[3] == pool.generation:
            if cached[4] >= int(slot_bytes_needed):
                return pool, cached[0], cached[1], cached[2], cached[4]
            return None
        sig_base = align_up(4 * per_slot, 4096)
        peer_u8 = pool.peer_u8
        buf_ptrs = [int(peer_u8[p].data_ptr()) for p in range(ep_size)]
        sig_ptrs = [int(peer_u8[p].data_ptr()) + sig_base for p in range(ep_size)]
        meta_ptrs = torch.tensor(buf_ptrs + sig_ptrs, dtype=torch.int64, device=device)
        # Per-CTA epoch counters (max 256 CTAs); [0..255] updated only by owning CTA after barrier 2.
        state = torch.zeros((256,), dtype=torch.int32, device=device)
        epoch = torch.zeros((256,), dtype=torch.int32, device=device)
        peer_u8[pool.rank][sig_base : sig_base + _RSAG_SIG_BYTES].zero_()
        torch.cuda.synchronize(device)  # host-sync-ok: one-time publish zeroed RSAG sig pad
        dist.barrier(group=ep_group)
        _RSAG_META_CACHE[id(pool)] = (meta_ptrs, state, epoch, pool.generation, per_slot)
        return pool, meta_ptrs, state, epoch, per_slot


def _compile_ep8_rsag_pcta_runner(
    rank: int,
    n_ctas: int = 128,
    num_threads: int = 512,
    use_l2_ef: bool = True,
) -> Callable[..., None]:
    """Compile AOT-cached 0-ULP EP=8 BF16 2-stage RS+AG (per-CTA barrier, pf7, coherent L2 loads, v4.u64)."""
    ws = 8
    rk = int(rank)
    ctas_c = int(n_ctas)
    thr_c = int(num_threads)
    assert 1 <= ctas_c <= 256
    ld_s_asm = (
        "ld.global.cg.L2::evict_first.v4.u64 {$0, $1, $2, $3}, [$4];"
        if use_l2_ef
        else "ld.global.cg.v4.u64 {$0, $1, $2, $3}, [$4];"
    )

    def _build() -> Any:
        import cutlass
        import cutlass.cute as cute
        from cutlass._mlir.dialects import llvm
        from cutlass.cutlass_dsl import dsl_user_op
        from quack.compile_utils import make_fake_stream, make_fake_tensor as fake_tensor

        from ..cute_ptx_math import bf16x4_add_rn_i64
        from ..cute_ptx_mem import (
            ld_global_cg_u32,
            ld_global_nc_u64,
            st_global_cg_u32,
            st_release_sys_global_u32,
            wait_acquire_sys_global_u32,
        )

        @dsl_user_op
        def _ld_v4_64_coh(addr, *, loc=None, ip=None):
            i64 = cutlass.Int64.mlir_type
            st = llvm.StructType.get_literal([i64] * 4)
            res = llvm.inline_asm(
                st,
                [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
                ld_s_asm,
                "=l,=l,=l,=l,l",
                has_side_effects=True,
                is_align_stack=False,
                loc=loc,
                ip=ip,
            )
            return tuple(cutlass.Int64(llvm.extractvalue(i64, res, [i], loc=loc, ip=ip)) for i in range(4))

        @dsl_user_op
        def _st_v4_64_cs(addr, v0, v1, v2, v3, *, loc=None, ip=None):
            llvm.inline_asm(
                None,
                [
                    cutlass.Int64(addr).ir_value(loc=loc, ip=ip),
                    cutlass.Int64(v0).ir_value(loc=loc, ip=ip),
                    cutlass.Int64(v1).ir_value(loc=loc, ip=ip),
                    cutlass.Int64(v2).ir_value(loc=loc, ip=ip),
                    cutlass.Int64(v3).ir_value(loc=loc, ip=ip),
                ],
                "st.global.cs.v4.u64 [$0], {$1, $2, $3, $4};",
                "l,l,l,l,l",
                has_side_effects=True,
                is_align_stack=False,
                loc=loc,
                ip=ip,
            )

        @dsl_user_op
        def _ld_v4_64_nc(addr, *, loc=None, ip=None):
            i64 = cutlass.Int64.mlir_type
            st = llvm.StructType.get_literal([i64] * 4)
            res = llvm.inline_asm(
                st,
                [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
                "ld.global.nc.v4.u64 {$0, $1, $2, $3}, [$4];",
                "=l,=l,=l,=l,l",
                has_side_effects=True,
                is_align_stack=False,
                loc=loc,
                ip=ip,
            )
            return tuple(cutlass.Int64(llvm.extractvalue(i64, res, [i], loc=loc, ip=ip)) for i in range(4))

        def _add64(a, b):
            return tuple(bf16x4_add_rn_i64(a[i], b[i]) for i in range(4))

        class _Ep8RsagPctaKernel:
            @cute.jit
            def __call__(self, mInp, mOut, mMeta, mEpoch, per_slot_b, stream):
                self.kernel(mInp, mOut, mMeta, mEpoch, per_slot_b).launch(
                    grid=(ctas_c, 1, 1), block=(thr_c, 1, 1), stream=stream
                )

            @cute.kernel
            def kernel(self, mInp, mOut, mMeta, mEpoch, per_slot_b):
                bidx, _, _ = cute.arch.block_idx()
                tidx, _, _ = cute.arch.thread_idx()
                pid = cutlass.Int64(bidx)
                tid = cutlass.Int64(tidx)
                inp_p = mInp.iterator.toint()
                out_p = mOut.iterator.toint()
                meta_p = mMeta.iterator.toint()
                ep_p = mEpoch.iterator.toint()
                n_elems = cutlass.Int64(cute.size(mInp))
                rk64 = cutlass.Int64(rk)

                bs = tuple(ld_global_nc_u64(meta_p + cutlass.Int64(i * 8)) for i in range(ws))
                my_sig_b = ld_global_nc_u64(meta_p + cutlass.Int64(64 + rk * 8))

                # Each CTA tracks its own epoch so per-CTA barriers require no cross-CTA sys fence.
                ep_addr = ep_p + pid * cutlass.Int64(4)
                ep = ld_global_cg_u32(ep_addr) + cutlass.Int32(1)
                slot = ep & cutlass.Int32(1)
                sig1 = ep * cutlass.Int32(2) - cutlass.Int32(1)
                sig2 = ep * cutlass.Int32(2)

                s0_off = cutlass.Int64(slot) * per_slot_b
                s1_off = (cutlass.Int64(2) + cutlass.Int64(slot)) * per_slot_b
                my_s0 = bs[rk] + s0_off
                my_s1 = bs[rk] + s1_off

                n_v8 = n_elems >> cutlass.Int64(4)  # 16 BF16 per v4.u64 (32 B)
                slice_v = (n_v8 + cutlass.Int64(7)) >> cutlass.Int64(3)
                slice_b = (((slice_v << cutlass.Int64(5)) + cutlass.Int64(255)) >> cutlass.Int64(8)) << cutlass.Int64(8)
                all_stride = cutlass.Int64(ctas_c * thr_c)
                v = pid * cutlass.Int64(thr_c) + tid

                # Stage 1: Prefetch all 7 peer shards from read-only local input, then push concurrently.
                while v < slice_v:
                    lo = v << cutlass.Int64(5)
                    p_1 = (rk + 1) % ws; a1 = _ld_v4_64_nc(inp_p + (cutlass.Int64(p_1) * slice_v << cutlass.Int64(5)) + lo)
                    p_2 = (rk + 2) % ws; a2 = _ld_v4_64_nc(inp_p + (cutlass.Int64(p_2) * slice_v << cutlass.Int64(5)) + lo)
                    p_3 = (rk + 3) % ws; a3 = _ld_v4_64_nc(inp_p + (cutlass.Int64(p_3) * slice_v << cutlass.Int64(5)) + lo)
                    p_4 = (rk + 4) % ws; a4 = _ld_v4_64_nc(inp_p + (cutlass.Int64(p_4) * slice_v << cutlass.Int64(5)) + lo)
                    p_5 = (rk + 5) % ws; a5 = _ld_v4_64_nc(inp_p + (cutlass.Int64(p_5) * slice_v << cutlass.Int64(5)) + lo)
                    p_6 = (rk + 6) % ws; a6 = _ld_v4_64_nc(inp_p + (cutlass.Int64(p_6) * slice_v << cutlass.Int64(5)) + lo)
                    p_7 = (rk + 7) % ws; a7 = _ld_v4_64_nc(inp_p + (cutlass.Int64(p_7) * slice_v << cutlass.Int64(5)) + lo)
                    _st_v4_64_cs(bs[p_1] + s0_off + cutlass.Int64(rk if rk < p_1 else rk - 1) * slice_b + lo, a1[0], a1[1], a1[2], a1[3])
                    _st_v4_64_cs(bs[p_2] + s0_off + cutlass.Int64(rk if rk < p_2 else rk - 1) * slice_b + lo, a2[0], a2[1], a2[2], a2[3])
                    _st_v4_64_cs(bs[p_3] + s0_off + cutlass.Int64(rk if rk < p_3 else rk - 1) * slice_b + lo, a3[0], a3[1], a3[2], a3[3])
                    _st_v4_64_cs(bs[p_4] + s0_off + cutlass.Int64(rk if rk < p_4 else rk - 1) * slice_b + lo, a4[0], a4[1], a4[2], a4[3])
                    _st_v4_64_cs(bs[p_5] + s0_off + cutlass.Int64(rk if rk < p_5 else rk - 1) * slice_b + lo, a5[0], a5[1], a5[2], a5[3])
                    _st_v4_64_cs(bs[p_6] + s0_off + cutlass.Int64(rk if rk < p_6 else rk - 1) * slice_b + lo, a6[0], a6[1], a6[2], a6[3])
                    _st_v4_64_cs(bs[p_7] + s0_off + cutlass.Int64(rk if rk < p_7 else rk - 1) * slice_b + lo, a7[0], a7[1], a7[2], a7[3])
                    v = v + all_stride

                # Per-CTA barrier 1 (256B CTA stride, +0/+128 separate cache lines for b1/b2 -> zero false sharing).
                cute.arch.barrier()
                if tidx < ws and tidx != rk:
                    psig = ld_global_nc_u64(meta_p + cutlass.Int64(64) + tid * cutlass.Int64(8))
                    st_release_sys_global_u32(psig + pid * cutlass.Int64(256) + rk64 * cutlass.Int64(4), sig1)
                    wait_acquire_sys_global_u32(my_sig_b + pid * cutlass.Int64(256) + tid * cutlass.Int64(4), sig1)
                cute.arch.barrier()

                # Stage 2: Exact canonical BF16 binary-tree reduce (coherent L2 loads) + AG push.
                my_g_b = rk64 * slice_v << cutlass.Int64(5)
                s_map = tuple(cutlass.Int64(j if j < rk else (j - 1)) for j in range(ws))
                v = pid * cutlass.Int64(thr_c) + tid
                while v < slice_v:
                    lo = v << cutlass.Int64(5)
                    ob = my_g_b + lo
                    r0 = _ld_v4_64_nc(inp_p + ob) if cutlass.const_expr(rk == 0) else _ld_v4_64_coh(my_s0 + s_map[0] * slice_b + lo)
                    r1 = _ld_v4_64_nc(inp_p + ob) if cutlass.const_expr(rk == 1) else _ld_v4_64_coh(my_s0 + s_map[1] * slice_b + lo)
                    r2 = _ld_v4_64_nc(inp_p + ob) if cutlass.const_expr(rk == 2) else _ld_v4_64_coh(my_s0 + s_map[2] * slice_b + lo)
                    r3 = _ld_v4_64_nc(inp_p + ob) if cutlass.const_expr(rk == 3) else _ld_v4_64_coh(my_s0 + s_map[3] * slice_b + lo)
                    r4 = _ld_v4_64_nc(inp_p + ob) if cutlass.const_expr(rk == 4) else _ld_v4_64_coh(my_s0 + s_map[4] * slice_b + lo)
                    r5 = _ld_v4_64_nc(inp_p + ob) if cutlass.const_expr(rk == 5) else _ld_v4_64_coh(my_s0 + s_map[5] * slice_b + lo)
                    r6 = _ld_v4_64_nc(inp_p + ob) if cutlass.const_expr(rk == 6) else _ld_v4_64_coh(my_s0 + s_map[6] * slice_b + lo)
                    r7 = _ld_v4_64_nc(inp_p + ob) if cutlass.const_expr(rk == 7) else _ld_v4_64_coh(my_s0 + s_map[7] * slice_b + lo)
                    q = _add64(_add64(_add64(r0, r1), _add64(r2, r3)), _add64(_add64(r4, r5), _add64(r6, r7)))
                    _st_v4_64_cs(out_p + ob, q[0], q[1], q[2], q[3])
                    for step in cutlass.range_constexpr(1, ws):
                        p2 = (rk + step) % ws
                        ss2 = rk if rk < p2 else (rk - 1)
                        _st_v4_64_cs(bs[p2] + s1_off + cutlass.Int64(ss2) * slice_b + lo, q[0], q[1], q[2], q[3])
                    v = v + all_stride

                # Per-CTA barrier 2 (+128B line) + advance local CTA epoch.
                cute.arch.barrier()
                if tidx < ws and tidx != rk:
                    psig = ld_global_nc_u64(meta_p + cutlass.Int64(64) + tid * cutlass.Int64(8))
                    st_release_sys_global_u32(psig + pid * cutlass.Int64(256) + cutlass.Int64(128) + rk64 * cutlass.Int64(4), sig2)
                    wait_acquire_sys_global_u32(my_sig_b + pid * cutlass.Int64(256) + cutlass.Int64(128) + tid * cutlass.Int64(4), sig2)
                    if tidx == (rk + 1) % ws:
                        st_global_cg_u32(ep_addr, ep)
                cute.arch.barrier()

                # Stage 3: Prefetch all 7 reduced peer shards from L2, write to out_p.
                v = pid * cutlass.Int64(thr_c) + tid
                while v < slice_v:
                    lo = v << cutlass.Int64(5)
                    q_1 = (rk + 1) % ws; b1 = _ld_v4_64_coh(my_s1 + cutlass.Int64(q_1 if q_1 < rk else q_1 - 1) * slice_b + lo)
                    q_2 = (rk + 2) % ws; b2 = _ld_v4_64_coh(my_s1 + cutlass.Int64(q_2 if q_2 < rk else q_2 - 1) * slice_b + lo)
                    q_3 = (rk + 3) % ws; b3 = _ld_v4_64_coh(my_s1 + cutlass.Int64(q_3 if q_3 < rk else q_3 - 1) * slice_b + lo)
                    q_4 = (rk + 4) % ws; b4 = _ld_v4_64_coh(my_s1 + cutlass.Int64(q_4 if q_4 < rk else q_4 - 1) * slice_b + lo)
                    q_5 = (rk + 5) % ws; b5 = _ld_v4_64_coh(my_s1 + cutlass.Int64(q_5 if q_5 < rk else q_5 - 1) * slice_b + lo)
                    q_6 = (rk + 6) % ws; b6 = _ld_v4_64_coh(my_s1 + cutlass.Int64(q_6 if q_6 < rk else q_6 - 1) * slice_b + lo)
                    q_7 = (rk + 7) % ws; b7 = _ld_v4_64_coh(my_s1 + cutlass.Int64(q_7 if q_7 < rk else q_7 - 1) * slice_b + lo)
                    _st_v4_64_cs(out_p + (cutlass.Int64(q_1) * slice_v << cutlass.Int64(5)) + lo, b1[0], b1[1], b1[2], b1[3])
                    _st_v4_64_cs(out_p + (cutlass.Int64(q_2) * slice_v << cutlass.Int64(5)) + lo, b2[0], b2[1], b2[2], b2[3])
                    _st_v4_64_cs(out_p + (cutlass.Int64(q_3) * slice_v << cutlass.Int64(5)) + lo, b3[0], b3[1], b3[2], b3[3])
                    _st_v4_64_cs(out_p + (cutlass.Int64(q_4) * slice_v << cutlass.Int64(5)) + lo, b4[0], b4[1], b4[2], b4[3])
                    _st_v4_64_cs(out_p + (cutlass.Int64(q_5) * slice_v << cutlass.Int64(5)) + lo, b5[0], b5[1], b5[2], b5[3])
                    _st_v4_64_cs(out_p + (cutlass.Int64(q_6) * slice_v << cutlass.Int64(5)) + lo, b6[0], b6[1], b6[2], b6[3])
                    _st_v4_64_cs(out_p + (cutlass.Int64(q_7) * slice_v << cutlass.Int64(5)) + lo, b7[0], b7[1], b7[2], b7[3])
                    v = v + all_stride

        ns = cute.sym_int()
        return cute.compile(
            _Ep8RsagPctaKernel(),
            fake_tensor(cutlass.BFloat16, (ns,), divisibility=16, leading_dim=0),
            fake_tensor(cutlass.BFloat16, (ns,), divisibility=16, leading_dim=0),
            fake_tensor(cutlass.Int64, (16,), divisibility=1, leading_dim=0),
            fake_tensor(cutlass.Int32, (256,), divisibility=1, leading_dim=0),
            cutlass.Int64(0),
            make_fake_stream(),
            options=cute_compile_options("--enable-tvm-ffi"),
        )

    compiled = load_or_compile_cute_aot(
        key_parts=("ep8_rsag_pcta_v3", rk, ctas_c, thr_c, int(use_l2_ef)),
        source_files=(Path(__file__),),
        compile_options=cute_compile_options("--enable-tvm-ffi"),
        enable_tvm_ffi=True,
        build_fn=_build,
    )

    def _run(inp: torch.Tensor, out: torch.Tensor, meta: torch.Tensor, state: torch.Tensor, epoch: torch.Tensor, per_slot_b: int) -> None:
        del state
        compiled(inp, out, meta, epoch, int(per_slot_b))

    return _run


def _get_ep8_rsag_leader_runner(rank: int, n_ctas: int = 128, num_threads: int = 512) -> Callable[..., None]:
    ctas_c = int(os.environ.get("EP_TREE_RSAG_CTAS", str(n_ctas)))
    use_ef = int(os.environ.get("EP_TREE_RSAG_L2EF", "1") != "0")
    key = (int(rank), ctas_c, int(num_threads), use_ef)
    r = _RSAG_RUNNER_CACHE.get(key)
    if r is not None:
        return r
    with _RSAG_POOL_LOCK:
        r = _RSAG_RUNNER_CACHE.get(key)
        if r is None:
            r = _compile_ep8_rsag_pcta_runner(rank, ctas_c, num_threads, use_l2_ef=bool(use_ef))
            _RSAG_RUNNER_CACHE[key] = r
        return r


def canonical_bf16_tree_reduce(
    leaves: Sequence[torch.Tensor] | torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Reduce ``1, 2, 4, or 8`` BF16 leaf tensors in canonical SymmP2P binary-tree order."""
    if isinstance(leaves, torch.Tensor):
        return _dist_canonical_bf16_tree_reduce(leaves, output=out)
    n = len(leaves)
    if n not in SUPPORTED_TREE_LEAVES:
        raise ValueError(
            f"canonical_bf16_tree_reduce requires 1, 2, 4, or 8 leaves, got {n}"
        )
    if n == 1:
        res = leaves[0]
        if out is not None and out is not res:
            out.copy_(res)
            return out
        return res
    first = leaves[0]
    if first.is_cuda and first.dtype is torch.bfloat16 and first.ndim == 2:
        return _dist_canonical_bf16_tree_reduce(
            torch.stack(list(leaves), dim=0).contiguous(), output=out
        )
    if n == 2:
        res = leaves[0] + leaves[1]
    elif n == 4:
        res = (leaves[0] + leaves[1]) + (leaves[2] + leaves[3])
    else:
        lo = (leaves[0] + leaves[1]) + (leaves[2] + leaves[3])
        hi = (leaves[4] + leaves[5]) + (leaves[6] + leaves[7])
        res = lo + hi
    if out is not None:
        out.copy_(res)
        return out
    return res


def combine_k8_ep_tree(
    y_rows: torch.Tensor,
    inv_perm: torch.Tensor | None,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    out: torch.Tensor | None = None,
    *,
    num_experts: int,
    ep_tree_leaves: int,
    caller_name: str = "combine_k8_ep_tree",
) -> torch.Tensor:
    """Combine ``K=8`` routed MoE outputs across ``ep_tree_leaves in (2, 4, 8)`` virtual EP leaves."""
    leaves = int(ep_tree_leaves)
    if leaves not in SUPPORTED_K8_EP_TREE_LEAVES:
        raise ValueError(
            f"{caller_name} requires ep_tree_leaves in (2, 4, 8), got {leaves}"
        )
    top_k = int(topk_ids.shape[1])
    if top_k != 8:
        raise ValueError(f"{caller_name} requires top_k=8, got {top_k}")
    if int(num_experts) % leaves != 0:
        raise ValueError(
            f"num_experts={num_experts} must be divisible by ep_tree_leaves={leaves}"
        )
    y_c = y_rows if y_rows.is_contiguous() else y_rows.contiguous()
    ids_c = (
        topk_ids
        if (topk_ids.dtype is torch.int32 and topk_ids.is_contiguous())
        else topk_ids.to(torch.int32).contiguous()
    )
    w_c = (
        topk_weights
        if (topk_weights.dtype is torch.float32 and topk_weights.is_contiguous())
        else topk_weights.to(torch.float32).contiguous()
    )
    inv_c = (
        (
            inv_perm
            if (inv_perm.dtype is torch.int32 and inv_perm.is_contiguous())
            else inv_perm.to(torch.int32).contiguous()
        )
        if inv_perm is not None
        else None
    )
    return sm100_swiglu_moe_combine_slots(
        y_c,
        w_c,
        ids_c,
        int(num_experts),
        expert_offset=0,
        inverse=inv_c,
        out=out,
        ep_tree_leaves=leaves,
    )


def resolve_ep_rank_world(ep_group: dist.ProcessGroup | None) -> tuple[int, int]:
    """Return ``(rank, world_size)`` for ``ep_group``, or ``(0, 1)`` when distributed is inactive."""
    if ep_group is None or not dist.is_available() or not dist.is_initialized():
        return 0, 1
    world_size = int(dist.get_world_size(ep_group))
    if world_size <= 1:
        return 0, 1
    return int(dist.get_rank(ep_group)), world_size


def get_ep_symm_ring(
    ep_group: dist.ProcessGroup,
    device: torch.device,
    ep_size: int,
    slot_bytes_needed: int,
    *,
    tag: str = "moe_ep",
) -> SymmSlotRing | None:
    """Return a cached :class:`SymmSlotRing` for ``ep_group`` when payload fits the 40 MiB budget."""
    payload_budget = DEFAULT_SYMM_MAX_BYTES - SYMM_SIG_BYTES
    max_slot_bytes = (
        payload_budget // (SYMM_NUM_SLOTS * SYMM_SLOT_ALIGN_BYTES)
    ) * SYMM_SLOT_ALIGN_BYTES
    slot_bytes = align_up(
        max(int(slot_bytes_needed), SYMM_SLOT_ALIGN_BYTES), SYMM_SLOT_ALIGN_BYTES
    )
    if slot_bytes > max_slot_bytes:
        return None
    total_bytes = SYMM_NUM_SLOTS * slot_bytes + SYMM_SIG_BYTES
    pool = SymmP2PPool.get_or_create(
        ep_group,
        device,
        total_bytes,
        expected_world_size=ep_size,
        tag=tag,
        max_bytes=DEFAULT_SYMM_MAX_BYTES,
    )
    if pool is None:
        return None
    with _SYMM_RING_LOCK:
        ring = _SYMM_RING_CACHE.get(id(pool))
        if ring is None or ring.pool is not pool:
            ring = SymmSlotRing(
                pool,
                slot_bytes=slot_bytes,
                sig_bytes=SYMM_SIG_BYTES,
                num_slots=SYMM_NUM_SLOTS,
                max_bytes=DEFAULT_SYMM_MAX_BYTES,
            )
            _SYMM_RING_CACHE[id(pool)] = ring
            return ring
        if ring.slot_bytes < slot_bytes or ring._generation != pool.generation:
            if not ring.ensure_layout(slot_bytes, sig_bytes=SYMM_SIG_BYTES):
                return None
        return ring


def reduce_ep_bf16_tree(
    local_partial: torch.Tensor,
    *,
    ep_group: dist.ProcessGroup,
    ep_size: int,
    use_symm_p2p: bool = True,
    tag: str = "moe_ep",
) -> torch.Tensor:
    """Reduce ``ep_size`` BF16 rank partials in canonical SymmP2P binary-tree order."""
    m, hidden = int(local_partial.shape[0]), int(local_partial.shape[1])
    if m == 0 or ep_size <= 1:
        return local_partial
    if local_partial.is_cuda:
        torch.cuda.set_device(local_partial.device)
    out = local_partial if local_partial.is_contiguous() else local_partial.contiguous()
    elem_count = m * hidden
    if use_symm_p2p and out.is_cuda and out.dtype is torch.bfloat16:
        if (
            ep_size == 8
            and _ep_tree_rsag_enabled()
            and is_sm100(out.device)
            and (elem_count % 128 == 0)
            and elem_count >= 524288
            and not torch.cuda.is_current_stream_capturing()
        ):
            n_v8 = elem_count >> 4
            slice_b = align_up(((n_v8 + 7) >> 3) * 32, SYMM_SLOT_ALIGN_BYTES)
            per_slot_need = 7 * slice_b
            rsag = _get_ep_rsag_meta(ep_group, out.device, ep_size, per_slot_need, tag=f"{tag}_rsag")
            if rsag is not None:
                pool, meta_ptrs, state, epoch, per_slot = rsag
                if (out.data_ptr() & 31) != 0:
                    tmp = out.clone()
                    run_t = tmp.view(-1)
                    _get_ep8_rsag_leader_runner(pool.rank)(run_t, run_t, meta_ptrs, state, epoch, per_slot)
                    out.copy_(tmp)
                    return out
                flat = out.view(-1)
                _get_ep8_rsag_leader_runner(pool.rank)(flat, flat, meta_ptrs, state, epoch, per_slot)
                return out
        slot_bytes_needed = elem_count * 2
        ring = get_ep_symm_ring(ep_group, out.device, ep_size, slot_bytes_needed, tag=tag)
        if ring is not None and ring.slot_bytes >= slot_bytes_needed:
            is_capturing = torch.cuda.is_current_stream_capturing()
            p2p_allreduce_into(
                ring,
                out,
                out,
                elem_count,
                is_capturing=is_capturing,
            )
            return out
    bounded_all_gather_fallback(
        out,
        m=m,
        n=hidden,
        world_size=ep_size,
        group=ep_group,
    )
    return out


class EpAllReduceGradFn(torch.autograd.Function):
    """Identity in forward; FP32 sum-reduces replicated-input gradient across ``ep_group``."""

    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        tensor: torch.Tensor,
        ep_group: dist.ProcessGroup,
    ) -> torch.Tensor:
        ctx.ep_group = ep_group
        ctx.orig_dtype = tensor.dtype
        return tensor

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx,
        grad_output: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, None]:
        if grad_output is None or not ctx.needs_input_grad[0]:
            return None, None
        grad_f32 = grad_output.to(torch.float32)
        dist.all_reduce(  # p2p-exempt: FP32 backward gradient reduction across EP ranks (forward uses dist_p2p SymmP2PPool)
            grad_f32, op=dist.ReduceOp.SUM, group=ctx.ep_group
        )
        return grad_f32.to(ctx.orig_dtype), None


class EpTreeReduceOutputFn(torch.autograd.Function):
    """Canonical BF16 binary-tree forward reduce across ``ep_group``; identity in backward."""

    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        local_out: torch.Tensor,
        ep_group: dist.ProcessGroup,
        ep_size: int,
        use_symm_p2p: bool,
        tag: str = "moe_ep",
    ) -> torch.Tensor:
        del ctx
        return reduce_ep_bf16_tree(
            local_out,
            ep_group=ep_group,
            ep_size=ep_size,
            use_symm_p2p=use_symm_p2p,
            tag=tag,
        )

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx,
        grad_output: torch.Tensor,
    ) -> tuple[torch.Tensor, None, None, None, None]:
        del ctx
        return grad_output, None, None, None, None


__all__ = [
    "EpAllReduceGradFn",
    "EpTreeReduceOutputFn",
    "SUPPORTED_K8_EP_TREE_LEAVES",
    "SUPPORTED_TREE_LEAVES",
    "canonical_bf16_tree_reduce",
    "combine_k8_ep_tree",
    "get_ep_symm_ring",
    "reduce_ep_bf16_tree",
    "resolve_ep_rank_world",
]
