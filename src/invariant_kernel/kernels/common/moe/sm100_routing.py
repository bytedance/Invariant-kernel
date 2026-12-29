# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Shared SM100 (B200) CuTe DSL exact 0-ULP MoE top-k routing kernels.

Provides bit-exact SM100 realizations for all three model routing contracts:
- Qwen3.5 ``E=256, K=8`` BF16 logits (optional fused FP32 expanded logits store
  and optional ``is_padding`` mask), using lossless 32-bit packed ``(key16, id)``
  keys in a sub-warp streaming bitonic top-8 network (``T_row=4``) with exact
  Qwen3.5 Triton butterfly-sum softmax denominator and ``div.full.f32``.
- Qwen3.8 ``E=512, K=10`` BF16 logits (optional fused FP32 expanded logits store
  and optional ``is_padding`` mask), using lossless 32-bit packed ``(key16, id)``
  keys in a sub-warp streaming bitonic top-16 network (``T_row=4``) with split
  epilogue and exact Qwen3.8 Triton pair+butterfly softmax denominator.
- Gemma 4 ``E=128, K=8`` FP32 logits with BF16/FP32 ``per_expert_scale[128]``,
  using a single-pass certified top-25-bit ``Tag7`` bitonic top-8 network
  (``T_row=2``) that tracks the exact 9th-smallest dropped tag to mathematically
  certify top-8 membership with zero re-reads, falling back warp-uniformly
  (``vote.sync.any.pred``) to exact 64-bit ``(key32, id)`` bitonic top-8 only on
  rank-8/9 top-25-bit mantissa collisions, with exact Gemma 4 ``ex2.approx.ftz``
  and left-to-right 4+4 softmax reduction.

All kernels use 64-bit (``Int64``) row addressing up to ``262K+``, compile via
TVM-FFI with persistent NVMe AOT caching (``load_or_compile_cute_aot``), and
require zero non-I/O environment knobs.
"""

import functools
import math
from pathlib import Path
from typing import Any, Optional

import torch

from ..arch import is_sm100
from ..cute_aot_cache import load_or_compile_cute_aot
from .. import cute_ptx_math as _ptx_math
from .. import cute_ptx_mem as _ptx_mem

_LOG2E_F32 = 1.4426950408889634
_SM100_CACHE: dict[int, bool] = {}
_QWEN38_SMALL_M_MAX_M: int = 8192

# Optimal sorting networks (Bert Dobbelaere) for sizes 8 and 16.
_NET_8 = (
    ((0, 2), (1, 3), (4, 6), (5, 7)),
    ((0, 4), (1, 5), (2, 6), (3, 7)),
    ((0, 1), (2, 3), (4, 5), (6, 7)),
    ((2, 4), (3, 5)),
    ((1, 4), (3, 6)),
    ((1, 2), (3, 4), (5, 6)),
)

_NET_16 = (
    ((0, 13), (1, 12), (2, 15), (3, 14), (4, 8), (5, 6), (7, 11), (9, 10)),
    ((0, 5), (1, 7), (2, 9), (3, 4), (6, 13), (8, 14), (10, 15), (11, 12)),
    ((0, 1), (2, 3), (4, 5), (6, 8), (7, 9), (10, 11), (12, 13), (14, 15)),
    ((0, 2), (1, 3), (4, 10), (5, 11), (6, 7), (8, 9), (12, 14), (13, 15)),
    ((1, 2), (3, 12), (4, 6), (5, 7), (8, 10), (9, 11), (13, 14)),
    ((1, 4), (2, 6), (5, 8), (7, 10), (9, 13), (11, 14)),
    ((2, 4), (3, 6), (9, 12), (11, 13)),
    ((3, 5), (6, 8), (7, 9), (10, 12)),
    ((3, 4), (5, 6), (7, 8), (9, 10), (11, 12)),
    ((6, 7), (8, 9)),
)


def _is_sm100_device(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    idx = device.index if device.index is not None else torch.cuda.current_device()
    cached = _SM100_CACHE.get(idx)
    if cached is None:
        cached = is_sm100(device)
        _SM100_CACHE[idx] = cached
    return cached


@functools.cache
def _compiled_cache(*key: Any) -> dict[str, Any]:
    return {}


def _build_ptx_ops():
    """Construct CuTe DSL inline-PTX routing ops lazily (avoids import-time cutlass load)."""
    cache = _compiled_cache("_ptx_ops")
    ops = cache.get("ops")
    if ops is not None:
        return ops

    import cutlass
    import cutlass.cute as cute
    from cutlass._mlir.dialects import llvm
    from cutlass.cutlass_dsl import dsl_user_op

    @dsl_user_op
    def min_s32(a, b, *, loc=None, ip=None):
        return cutlass.Int32(
            llvm.inline_asm(
                cutlass.Int32.mlir_type,
                [
                    cutlass.Int32(a).ir_value(loc=loc, ip=ip),
                    cutlass.Int32(b).ir_value(loc=loc, ip=ip),
                ],
                "min.s32 $0, $1, $2;",
                "=r,r,r",
                has_side_effects=False,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def max_s32(a, b, *, loc=None, ip=None):
        return cutlass.Int32(
            llvm.inline_asm(
                cutlass.Int32.mlir_type,
                [
                    cutlass.Int32(a).ir_value(loc=loc, ip=ip),
                    cutlass.Int32(b).ir_value(loc=loc, ip=ip),
                ],
                "max.s32 $0, $1, $2;",
                "=r,r,r",
                has_side_effects=False,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def min_s64(a, b, *, loc=None, ip=None):
        return cutlass.Int64(
            llvm.inline_asm(
                cutlass.Int64.mlir_type,
                [
                    cutlass.Int64(a).ir_value(loc=loc, ip=ip),
                    cutlass.Int64(b).ir_value(loc=loc, ip=ip),
                ],
                "min.s64 $0, $1, $2;",
                "=l,l,l",
                has_side_effects=False,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def max_s64(a, b, *, loc=None, ip=None):
        return cutlass.Int64(
            llvm.inline_asm(
                cutlass.Int64.mlir_type,
                [
                    cutlass.Int64(a).ir_value(loc=loc, ip=ip),
                    cutlass.Int64(b).ir_value(loc=loc, ip=ip),
                ],
                "max.s64 $0, $1, $2;",
                "=l,l,l",
                has_side_effects=False,
                loc=loc,
                ip=ip,
            )
        )

    from ..cute_ptx_math import (
        shfl_bfly_f32,
        shfl_bfly_s32,
        shfl_bfly_s64,
        shfl_idx_f32,
    )

    @dsl_user_op
    def vote_any_nz(pred_i32, *, loc=None, ip=None):
        return cutlass.Int32(
            llvm.inline_asm(
                cutlass.Int32.mlir_type,
                [cutlass.Int32(pred_i32).ir_value(loc=loc, ip=ip)],
                "{ .reg .pred p, q; setp.ne.s32 p, $1, 0;"
                " vote.sync.any.pred q, p, 0xffffffff; selp.s32 $0, 1, 0, q; }",
                "=r,r",
                has_side_effects=True,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def f32_to_tag7(a, col, *, loc=None, ip=None):
        return cutlass.Int32(
            llvm.inline_asm(
                cutlass.Int32.mlir_type,
                [
                    cutlass.Float32(a).ir_value(loc=loc, ip=ip),
                    cutlass.Int32(col).ir_value(loc=loc, ip=ip),
                ],
                "{ .reg .b32 b, m, k; .reg .pred p;"
                " mov.b32 b, $1;"
                " setp.lt.s32 p, b, 0;"
                " selp.b32 m, -2147483648, -1, p;"
                " xor.b32 k, b, m;"
                " and.b32 k, k, -128;"
                " or.b32 $0, k, $2; }",
                "=r,f,r",
                has_side_effects=False,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def f32_to_packed_s64(a, col, *, loc=None, ip=None):
        return cutlass.Int64(
            llvm.inline_asm(
                cutlass.Int64.mlir_type,
                [
                    cutlass.Float32(a).ir_value(loc=loc, ip=ip),
                    cutlass.Int32(col).ir_value(loc=loc, ip=ip),
                ],
                "{ .reg .b32 b, m, k; .reg .pred p;"
                " mov.b32 b, $1;"
                " setp.lt.s32 p, b, 0;"
                " selp.b32 m, -2147483648, -1, p;"
                " xor.b32 k, b, m;"
                " mov.b64 $0, {$2, k}; }",
                "=l,f,r",
                has_side_effects=False,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def packed_s64_to_f32(a, *, loc=None, ip=None):
        return cutlass.Float32(
            llvm.inline_asm(
                cutlass.Float32.mlir_type,
                [cutlass.Int64(a).ir_value(loc=loc, ip=ip)],
                "{ .reg .b32 lo, k, m; .reg .pred p;"
                " mov.b64 {lo, k}, $1;"
                " setp.lt.s32 p, k, 0;"
                " selp.b32 m, -1, -2147483648, p;"
                " xor.b32 $0, k, m; }",
                "=f,l",
                has_side_effects=False,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def packed_s64_to_id(a, *, loc=None, ip=None):
        return cutlass.Int32(
            llvm.inline_asm(
                cutlass.Int32.mlir_type,
                [cutlass.Int64(a).ir_value(loc=loc, ip=ip)],
                "{ .reg .b32 hi; mov.b64 {$0, hi}, $1; }",
                "=r,l",
                has_side_effects=False,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def bf16_f32_to_packed_key(fval, col, *, loc=None, ip=None):
        return cutlass.Int32(
            llvm.inline_asm(
                cutlass.Int32.mlir_type,
                [
                    cutlass.Float32(fval).ir_value(loc=loc, ip=ip),
                    cutlass.Int32(col).ir_value(loc=loc, ip=ip),
                ],
                "{ .reg .b32 b, m, s; .reg .pred p;"
                " mov.b32 b, $1;"
                " setp.lt.s32 p, b, 0;"
                " selp.b32 m, -2147483648, -65536, p;"
                " xor.b32 s, b, m;"
                " or.b32 $0, s, $2; }",
                "=r,f,r",
                has_side_effects=False,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def redux_min_s32(val, *, loc=None, ip=None):
        return cutlass.Int32(
            llvm.inline_asm(
                cutlass.Int32.mlir_type,
                [cutlass.Int32(val).ir_value(loc=loc, ip=ip)],
                "redux.sync.min.s32 $0, $1, 0xffffffff;",
                "=r,r",
                has_side_effects=True,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def bf16x2_to_packed_keys(u32_pair, col_even, *, loc=None, ip=None):
        ty = cutlass.Int32.mlir_type
        res_ty = llvm.StructType.get_literal([ty, ty])
        res = llvm.inline_asm(
            res_ty,
            [
                cutlass.Uint32(u32_pair).ir_value(loc=loc, ip=ip),
                cutlass.Int32(col_even).ir_value(loc=loc, ip=ip),
            ],
            "{ .reg .b32 b0, b1, m0, m1, s0, s1, c1; .reg .pred p0, p1;"
            " shl.b32 b0, $2, 16;"
            " setp.lt.s32 p0, b0, 0;"
            " selp.b32 m0, -2147483648, -65536, p0;"
            " xor.b32 s0, b0, m0;"
            " or.b32 $0, s0, $3;"
            " and.b32 b1, $2, -65536;"
            " setp.lt.s32 p1, b1, 0;"
            " selp.b32 m1, -2147483648, -65536, p1;"
            " xor.b32 s1, b1, m1;"
            " add.s32 c1, $3, 1;"
            " or.b32 $1, s1, c1; }",
            "=r,=r,r,r",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
        return (
            cutlass.Int32(llvm.extractvalue(ty, res, [0], loc=loc, ip=ip)),
            cutlass.Int32(llvm.extractvalue(ty, res, [1], loc=loc, ip=ip)),
        )

    @dsl_user_op
    def packed_key_to_f32(k, *, loc=None, ip=None):
        return cutlass.Float32(
            llvm.inline_asm(
                cutlass.Float32.mlir_type,
                [cutlass.Int32(k).ir_value(loc=loc, ip=ip)],
                "{ .reg .b32 hi, m; .reg .pred p;"
                " and.b32 hi, $1, -65536;"
                " setp.lt.s32 p, $1, 0;"
                " selp.b32 m, -65536, -2147483648, p;"
                " xor.b32 $0, hi, m; }",
                "=f,r",
                has_side_effects=False,
                loc=loc,
                ip=ip,
            )
        )

    @cute.jit
    def sort_net_s32(arr: cute.Tensor, k: cutlass.Constexpr[int]):
        net = _NET_8 if k == 8 else _NET_16
        for level in net:
            for i, j in level:
                a, b = arr[i], arr[j]
                arr[i] = min_s32(a, b)
                arr[j] = max_s32(a, b)

    @cute.jit
    def bitonic_merge_s32(arr: cute.Tensor, k: cutlass.Constexpr[int]):
        num_levels = int(math.log2(k))
        for level in cutlass.range_constexpr(num_levels):
            length = k >> level
            step = length // 2
            for i in cutlass.range_constexpr(k // length):
                base = i * length
                for j in cutlass.range_constexpr(step):
                    a, b = arr[base + j], arr[base + j + step]
                    arr[base + j] = min_s32(a, b)
                    arr[base + j + step] = max_s32(a, b)

    @cute.jit
    def topk_merge_s32(arr0: cute.Tensor, arr1: cute.Tensor, k: cutlass.Constexpr[int]):
        for i in cutlass.range_constexpr(k):
            arr0[i] = min_s32(arr0[i], arr1[k - 1 - i])
        bitonic_merge_s32(arr0, k)

    @cute.jit
    def topk_merge_s32_track9(
        arr0: cute.Tensor, arr1: cute.Tensor, cur_9th: cutlass.Int32
    ) -> cutlass.Int32:
        d0 = max_s32(arr0[0], arr1[7])
        arr0[0] = min_s32(arr0[0], arr1[7])
        d1 = max_s32(arr0[1], arr1[6])
        arr0[1] = min_s32(arr0[1], arr1[6])
        d2 = max_s32(arr0[2], arr1[5])
        arr0[2] = min_s32(arr0[2], arr1[5])
        d3 = max_s32(arr0[3], arr1[4])
        arr0[3] = min_s32(arr0[3], arr1[4])
        d4 = max_s32(arr0[4], arr1[3])
        arr0[4] = min_s32(arr0[4], arr1[3])
        d5 = max_s32(arr0[5], arr1[2])
        arr0[5] = min_s32(arr0[5], arr1[2])
        d6 = max_s32(arr0[6], arr1[1])
        arr0[6] = min_s32(arr0[6], arr1[1])
        d7 = max_s32(arr0[7], arr1[0])
        arr0[7] = min_s32(arr0[7], arr1[0])
        bitonic_merge_s32(arr0, 8)
        m_drop = min_s32(
            min_s32(min_s32(d0, d1), min_s32(d2, d3)),
            min_s32(min_s32(d4, d5), min_s32(d6, d7)),
        )
        return min_s32(cur_9th, m_drop)

    @cute.jit
    def sort_net_s64(arr: cute.Tensor):
        for level in _NET_8:
            for i, j in level:
                a, b = arr[i], arr[j]
                arr[i] = min_s64(a, b)
                arr[j] = max_s64(a, b)

    @cute.jit
    def bitonic_merge_s64(arr: cute.Tensor):
        for level in cutlass.range_constexpr(3):
            length = 8 >> level
            step = length // 2
            for i in cutlass.range_constexpr(8 // length):
                base = i * length
                for j in cutlass.range_constexpr(step):
                    a, b = arr[base + j], arr[base + j + step]
                    arr[base + j] = min_s64(a, b)
                    arr[base + j + step] = max_s64(a, b)

    @cute.jit
    def topk_merge_s64(arr0: cute.Tensor, arr1: cute.Tensor):
        for i in cutlass.range_constexpr(8):
            arr0[i] = min_s64(arr0[i], arr1[7 - i])
        bitonic_merge_s64(arr0)

    ops = {
        "min_s32": min_s32,
        "max_s32": max_s32,
        "shfl_bfly_s32": shfl_bfly_s32,
        "shfl_bfly_f32": shfl_bfly_f32,
        "shfl_idx_f32": shfl_idx_f32,
        "shfl_bfly_s64": shfl_bfly_s64,
        "vote_any_nz": vote_any_nz,
        "f32_to_tag7": f32_to_tag7,
        "f32_to_packed_s64": f32_to_packed_s64,
        "packed_s64_to_f32": packed_s64_to_f32,
        "packed_s64_to_id": packed_s64_to_id,
        "bf16_f32_to_packed_key": bf16_f32_to_packed_key,
        "bf16x2_to_packed_keys": bf16x2_to_packed_keys,
        "redux_min_s32": redux_min_s32,
        "packed_key_to_f32": packed_key_to_f32,
        "sort_net_s32": sort_net_s32,
        "topk_merge_s32": topk_merge_s32,
        "topk_merge_s32_track9": topk_merge_s32_track9,
        "sort_net_s64": sort_net_s64,
        "topk_merge_s64": topk_merge_s64,
    }
    cache["ops"] = ops
    return ops


def _get_qwen35_compiled(has_expanded: bool, has_padding: bool):
    cache = _compiled_cache("qwen35_256_k8", has_expanded, has_padding)
    compiled = cache.get("fn")
    if compiled is not None:
        return compiled

    def _build():
        import cutlass
        import cutlass.cute as cute

        ops = _build_ptx_ops()
        bf16_to_pk = ops["bf16_f32_to_packed_key"]
        pk_to_f32 = ops["packed_key_to_f32"]
        sort_net_s32 = ops["sort_net_s32"]
        topk_merge_s32 = ops["topk_merge_s32"]
        shfl_bfly_s32 = ops["shfl_bfly_s32"]
        shfl_bfly_f32 = ops["shfl_bfly_f32"]
        add_rn = _ptx_math.add_rn
        sub_rn = _ptx_math.sub_rn
        mul_rn = _ptx_math.mul_rn
        div_full = _ptx_math.div_full
        ex2_noftz = _ptx_math.ex2_noftz

        t_row = 4
        num_threads = 128
        rows_per_cta = num_threads // t_row
        chunks_per_thread = (256 // t_row) // 8  # 8 chunks of 8 BF16s per thread

        @cute.kernel
        def _kernel(
            mX: cute.Tensor,
            mW: cute.Tensor,
            mI: cute.Tensor,
            mExp: Optional[cute.Tensor],
            mPad: Optional[cute.Tensor],
        ):
            tidx, _, _ = cute.arch.thread_idx()
            bidx, _, _ = cute.arch.block_idx()
            sub_lane = tidx & (t_row - 1)
            row_in_cta = tidx // t_row
            row = cutlass.Int64(bidx) * cutlass.Int64(rows_per_cta) + cutlass.Int64(row_in_cta)
            M = cutlass.Int64(mX.shape[0])
            valid_row = row < M
            safe_row = row if valid_row else cutlass.Int64(0)

            topk = cute.make_rmem_tensor(cute.make_layout((8,), stride=(1,)), cutlass.Int32)
            other = cute.make_rmem_tensor(cute.make_layout((8,), stride=(1,)), cutlass.Int32)
            r_bf = cute.make_rmem_tensor(cute.make_layout((8,), stride=(1,)), cutlass.BFloat16)

            for c in cutlass.range_constexpr(chunks_per_thread):
                chunk_idx = c * t_row + sub_lane
                col_base = chunk_idx << 3
                cute.autovec_copy(cute.local_tile(mX, (1, 8), (safe_row, chunk_idx)), r_bf)
                f0 = cutlass.Float32(r_bf[0])
                f1 = cutlass.Float32(r_bf[1])
                f2 = cutlass.Float32(r_bf[2])
                f3 = cutlass.Float32(r_bf[3])
                f4 = cutlass.Float32(r_bf[4])
                f5 = cutlass.Float32(r_bf[5])
                f6 = cutlass.Float32(r_bf[6])
                f7 = cutlass.Float32(r_bf[7])
                if cutlass.const_expr(has_expanded):
                    if valid_row:
                        r_lo = cute.make_rmem_tensor(cute.make_layout((4,), stride=(1,)), cutlass.Float32)
                        r_hi = cute.make_rmem_tensor(cute.make_layout((4,), stride=(1,)), cutlass.Float32)
                        r_lo[0] = f0
                        r_lo[1] = f1
                        r_lo[2] = f2
                        r_lo[3] = f3
                        r_hi[0] = f4
                        r_hi[1] = f5
                        r_hi[2] = f6
                        r_hi[3] = f7
                        cute.autovec_copy(r_lo, cute.local_tile(mExp, (1, 4), (row, chunk_idx * 2)))
                        cute.autovec_copy(r_hi, cute.local_tile(mExp, (1, 4), (row, chunk_idx * 2 + 1)))
                dst = topk if c == 0 else other
                dst[0] = bf16_to_pk(f0, col_base + 0)
                dst[1] = bf16_to_pk(f1, col_base + 1)
                dst[2] = bf16_to_pk(f2, col_base + 2)
                dst[3] = bf16_to_pk(f3, col_base + 3)
                dst[4] = bf16_to_pk(f4, col_base + 4)
                dst[5] = bf16_to_pk(f5, col_base + 5)
                dst[6] = bf16_to_pk(f6, col_base + 6)
                dst[7] = bf16_to_pk(f7, col_base + 7)
                sort_net_s32(dst, 8)
                if cutlass.const_expr(c > 0):
                    topk_merge_s32(topk, other, 8)

            for s in cutlass.range_constexpr(2):  # log2(t_row=4)
                off = 1 << s
                for j in cutlass.range_constexpr(8):
                    other[j] = shfl_bfly_s32(topk[j], off)
                topk_merge_s32(topk, other, 8)

            # Exact Qwen3.5 Triton butterfly-sum softmax denominator split across sub_lane 0 & 1:
            # ((e0+e4)+(e2+e6)) + ((e1+e5)+(e3+e7))
            max_l = pk_to_f32(topk[0])
            k0 = topk[0] if (sub_lane & 1) == 0 else topk[4]
            k1 = topk[1] if (sub_lane & 1) == 0 else topk[5]
            k2 = topk[2] if (sub_lane & 1) == 0 else topk[6]
            k3 = topk[3] if (sub_lane & 1) == 0 else topk[7]
            e0 = ex2_noftz(mul_rn(sub_rn(pk_to_f32(k0), max_l), cutlass.Float32(_LOG2E_F32)))
            e1 = ex2_noftz(mul_rn(sub_rn(pk_to_f32(k1), max_l), cutlass.Float32(_LOG2E_F32)))
            e2 = ex2_noftz(mul_rn(sub_rn(pk_to_f32(k2), max_l), cutlass.Float32(_LOG2E_F32)))
            e3 = ex2_noftz(mul_rn(sub_rn(pk_to_f32(k3), max_l), cutlass.Float32(_LOG2E_F32)))
            p04 = add_rn(e0, shfl_bfly_f32(e0, 1))
            p15 = add_rn(e1, shfl_bfly_f32(e1, 1))
            p26 = add_rn(e2, shfl_bfly_f32(e2, 1))
            p37 = add_rn(e3, shfl_bfly_f32(e3, 1))
            denom = add_rn(add_rn(p04, p26), add_rn(p15, p37))
            if valid_row and sub_lane < 2:
                ow = cute.make_rmem_tensor(cute.make_layout((4,), stride=(1,)), cutlass.Float32)
                oi = cute.make_rmem_tensor(cute.make_layout((4,), stride=(1,)), cutlass.Int32)
                ow[0] = div_full(e0, denom)
                ow[1] = div_full(e1, denom)
                ow[2] = div_full(e2, denom)
                ow[3] = div_full(e3, denom)
                id0 = k0 & 0xFFFF
                id1 = k1 & 0xFFFF
                id2 = k2 & 0xFFFF
                id3 = k3 & 0xFFFF
                if cutlass.const_expr(has_padding):
                    if mPad[row] != cutlass.Uint8(0):
                        id0 = cutlass.Int32(-1)
                        id1 = cutlass.Int32(-1)
                        id2 = cutlass.Int32(-1)
                        id3 = cutlass.Int32(-1)
                oi[0] = id0
                oi[1] = id1
                oi[2] = id2
                oi[3] = id3
                cute.autovec_copy(ow, cute.local_tile(mW, (1, 4), (row, sub_lane)))
                cute.autovec_copy(oi, cute.local_tile(mI, (1, 4), (row, sub_lane)))

        m_sym = cute.sym_int64()
        st = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
        fx = cute.runtime.make_fake_tensor(cutlass.BFloat16, (m_sym, 256), (256, 1), assumed_align=16)
        fw = cute.runtime.make_fake_tensor(cutlass.Float32, (m_sym, 8), (8, 1), assumed_align=16)
        fi = cute.runtime.make_fake_tensor(cutlass.Int32, (m_sym, 8), (8, 1), assumed_align=16)
        fexp = cute.runtime.make_fake_tensor(cutlass.Float32, (m_sym, 256), (256, 1), assumed_align=16)
        fpad = cute.runtime.make_fake_tensor(cutlass.Uint8, (m_sym,), (1,), assumed_align=1)
        if not has_expanded and not has_padding:
            @cute.jit
            def _launch(mX: cute.Tensor, mW: cute.Tensor, mI: cute.Tensor, stream):
                M = mX.shape[0]
                grid_x = (M + rows_per_cta - 1) // rows_per_cta
                _kernel(mX, mW, mI, None, None).launch(
                    grid=(grid_x, 1, 1), block=(num_threads, 1, 1), stream=stream
                )
            return cute.compile(_launch, fx, fw, fi, st, options="--enable-tvm-ffi")
        if has_expanded and not has_padding:
            @cute.jit
            def _launch(mX: cute.Tensor, mW: cute.Tensor, mI: cute.Tensor, mExp: cute.Tensor, stream):
                M = mX.shape[0]
                grid_x = (M + rows_per_cta - 1) // rows_per_cta
                _kernel(mX, mW, mI, mExp, None).launch(
                    grid=(grid_x, 1, 1), block=(num_threads, 1, 1), stream=stream
                )
            return cute.compile(_launch, fx, fw, fi, fexp, st, options="--enable-tvm-ffi")
        if not has_expanded and has_padding:
            @cute.jit
            def _launch(mX: cute.Tensor, mW: cute.Tensor, mI: cute.Tensor, mPad: cute.Tensor, stream):
                M = mX.shape[0]
                grid_x = (M + rows_per_cta - 1) // rows_per_cta
                _kernel(mX, mW, mI, None, mPad).launch(
                    grid=(grid_x, 1, 1), block=(num_threads, 1, 1), stream=stream
                )
            return cute.compile(_launch, fx, fw, fi, fpad, st, options="--enable-tvm-ffi")

        @cute.jit
        def _launch(
            mX: cute.Tensor,
            mW: cute.Tensor,
            mI: cute.Tensor,
            mExp: cute.Tensor,
            mPad: cute.Tensor,
            stream,
        ):
            M = mX.shape[0]
            grid_x = (M + rows_per_cta - 1) // rows_per_cta
            _kernel(mX, mW, mI, mExp, mPad).launch(
                grid=(grid_x, 1, 1), block=(num_threads, 1, 1), stream=stream
            )
        return cute.compile(_launch, fx, fw, fi, fexp, fpad, st, options="--enable-tvm-ffi")

    compiled = load_or_compile_cute_aot(
        key_parts=("sm100_moe_route_q35_256_k8_v2", has_expanded, has_padding),
        source_files=(Path(__file__), Path(_ptx_math.__file__)),
        compile_options="--enable-tvm-ffi",
        enable_tvm_ffi=True,
        build_fn=_build,
    )
    cache["fn"] = compiled
    return compiled


def _get_qwen38_compiled(has_expanded: bool, has_padding: bool):
    cache = _compiled_cache("qwen38_512_k10", has_expanded, has_padding)
    compiled = cache.get("fn")
    if compiled is not None:
        return compiled

    def _build():
        import cutlass
        import cutlass.cute as cute

        ops = _build_ptx_ops()
        bf16_to_pk = ops["bf16_f32_to_packed_key"]
        pk_to_f32 = ops["packed_key_to_f32"]
        sort_net_s32 = ops["sort_net_s32"]
        topk_merge_s32 = ops["topk_merge_s32"]
        shfl_bfly_s32 = ops["shfl_bfly_s32"]
        shfl_idx_f32 = ops["shfl_idx_f32"]
        add_rn = _ptx_math.add_rn
        sub_rn = _ptx_math.sub_rn
        mul_rn = _ptx_math.mul_rn
        div_full = _ptx_math.div_full
        ex2_noftz = _ptx_math.ex2_noftz

        t_row = 4
        num_threads = 128
        rows_per_cta = num_threads // t_row
        chunks_per_thread = (512 // t_row) // 16  # 8 chunks of 16 BF16s per thread

        @cute.kernel
        def _kernel(
            mX: cute.Tensor,
            mW: cute.Tensor,
            mI: cute.Tensor,
            mExp: Optional[cute.Tensor],
            mPad: Optional[cute.Tensor],
        ):
            tidx, _, _ = cute.arch.thread_idx()
            bidx, _, _ = cute.arch.block_idx()
            lane = tidx & 31
            sub_lane = tidx & (t_row - 1)
            warp_row_base = lane & (~(t_row - 1))
            row_in_cta = tidx // t_row
            row = cutlass.Int64(bidx) * cutlass.Int64(rows_per_cta) + cutlass.Int64(row_in_cta)
            M = cutlass.Int64(mX.shape[0])
            valid_row = row < M
            safe_row = row if valid_row else cutlass.Int64(0)
            cute.arch.griddepcontrol_wait()

            topk = cute.make_rmem_tensor(cute.make_layout((16,), stride=(1,)), cutlass.Int32)
            other = cute.make_rmem_tensor(cute.make_layout((16,), stride=(1,)), cutlass.Int32)
            r0 = cute.make_rmem_tensor(cute.make_layout((8,), stride=(1,)), cutlass.BFloat16)
            r1 = cute.make_rmem_tensor(cute.make_layout((8,), stride=(1,)), cutlass.BFloat16)

            for c in cutlass.range_constexpr(chunks_per_thread):
                chunk_idx = c * t_row + sub_lane
                col_base = chunk_idx << 4
                cute.autovec_copy(cute.local_tile(mX, (1, 8), (safe_row, chunk_idx * 2)), r0)
                cute.autovec_copy(cute.local_tile(mX, (1, 8), (safe_row, chunk_idx * 2 + 1)), r1)
                dst = topk if c == 0 else other
                if cutlass.const_expr(has_expanded):
                    r_e0 = cute.make_rmem_tensor(cute.make_layout((4,), stride=(1,)), cutlass.Float32)
                    r_e1 = cute.make_rmem_tensor(cute.make_layout((4,), stride=(1,)), cutlass.Float32)
                    r_e2 = cute.make_rmem_tensor(cute.make_layout((4,), stride=(1,)), cutlass.Float32)
                    r_e3 = cute.make_rmem_tensor(cute.make_layout((4,), stride=(1,)), cutlass.Float32)
                    for j in cutlass.range_constexpr(4):
                        f_a = cutlass.Float32(r0[j])
                        f_b = cutlass.Float32(r0[4 + j])
                        f_c = cutlass.Float32(r1[j])
                        f_d = cutlass.Float32(r1[4 + j])
                        r_e0[j] = f_a
                        r_e1[j] = f_b
                        r_e2[j] = f_c
                        r_e3[j] = f_d
                        dst[j] = bf16_to_pk(f_a, col_base + j)
                        dst[4 + j] = bf16_to_pk(f_b, col_base + 4 + j)
                        dst[8 + j] = bf16_to_pk(f_c, col_base + 8 + j)
                        dst[12 + j] = bf16_to_pk(f_d, col_base + 12 + j)
                    if valid_row:
                        cute.autovec_copy(r_e0, cute.local_tile(mExp, (1, 4), (row, chunk_idx * 4 + 0)))
                        cute.autovec_copy(r_e1, cute.local_tile(mExp, (1, 4), (row, chunk_idx * 4 + 1)))
                        cute.autovec_copy(r_e2, cute.local_tile(mExp, (1, 4), (row, chunk_idx * 4 + 2)))
                        cute.autovec_copy(r_e3, cute.local_tile(mExp, (1, 4), (row, chunk_idx * 4 + 3)))
                else:
                    for j in cutlass.range_constexpr(8):
                        dst[j] = bf16_to_pk(cutlass.Float32(r0[j]), col_base + j)
                        dst[8 + j] = bf16_to_pk(cutlass.Float32(r1[j]), col_base + 8 + j)
                sort_net_s32(dst, 16)
                if cutlass.const_expr(c > 0):
                    topk_merge_s32(topk, other, 16)

            for s in cutlass.range_constexpr(2):  # log2(t_row=4)
                off = 1 << s
                for j in cutlass.range_constexpr(16):
                    other[j] = shfl_bfly_s32(topk[j], off)
                topk_merge_s32(topk, other, 16)

            # Split epilogue across sub_lane 0 (0..3), 1 (4..7), 2 (8..9) matching exact Qwen3.8 Triton tree:
            # (((e0+e1)+(e8+e9))+(e4+e5)) + ((e2+e3)+(e6+e7))
            max_l = pk_to_f32(topk[0])
            k0 = topk[0]
            k1 = topk[1]
            k2 = topk[2]
            k3 = topk[3]
            if sub_lane == 1:
                k0 = topk[4]
                k1 = topk[5]
                k2 = topk[6]
                k3 = topk[7]
            elif sub_lane == 2:
                k0 = topk[8]
                k1 = topk[9]
                k2 = topk[8]
                k3 = topk[9]

            e0 = ex2_noftz(mul_rn(sub_rn(pk_to_f32(k0), max_l), cutlass.Float32(_LOG2E_F32)))
            e1 = ex2_noftz(mul_rn(sub_rn(pk_to_f32(k1), max_l), cutlass.Float32(_LOG2E_F32)))
            e2 = ex2_noftz(mul_rn(sub_rn(pk_to_f32(k2), max_l), cutlass.Float32(_LOG2E_F32)))
            e3 = ex2_noftz(mul_rn(sub_rn(pk_to_f32(k3), max_l), cutlass.Float32(_LOG2E_F32)))

            pair_a = add_rn(e0, e1)  # p0 on lane0, p2 on lane1, p4 on lane2
            pair_b = add_rn(e2, e3)  # p1 on lane0, p3 on lane1
            p0 = shfl_idx_f32(pair_a, warp_row_base + 0)
            p1 = shfl_idx_f32(pair_b, warp_row_base + 0)
            p2 = shfl_idx_f32(pair_a, warp_row_base + 1)
            p3 = shfl_idx_f32(pair_b, warp_row_base + 1)
            p4 = shfl_idx_f32(pair_a, warp_row_base + 2)
            denom = add_rn(add_rn(add_rn(p0, p4), p2), add_rn(p1, p3))

            if valid_row and sub_lane < 3:
                is_pad = cutlass.Int32(0)
                if cutlass.const_expr(has_padding):
                    if mPad[row] != cutlass.Uint8(0):
                        is_pad = cutlass.Int32(1)
                ow = cute.make_rmem_tensor(cute.make_layout((2,), stride=(1,)), cutlass.Float32)
                oi = cute.make_rmem_tensor(cute.make_layout((2,), stride=(1,)), cutlass.Int32)
                ow[0] = div_full(e0, denom)
                ow[1] = div_full(e1, denom)
                oi[0] = cutlass.Int32(-1) if is_pad != 0 else (k0 & 0xFFFF)
                oi[1] = cutlass.Int32(-1) if is_pad != 0 else (k1 & 0xFFFF)
                cute.autovec_copy(ow, cute.local_tile(mW, (1, 2), (row, sub_lane * 2)))
                cute.autovec_copy(oi, cute.local_tile(mI, (1, 2), (row, sub_lane * 2)))
                if sub_lane < 2:
                    ow[0] = div_full(e2, denom)
                    ow[1] = div_full(e3, denom)
                    oi[0] = cutlass.Int32(-1) if is_pad != 0 else (k2 & 0xFFFF)
                    oi[1] = cutlass.Int32(-1) if is_pad != 0 else (k3 & 0xFFFF)
                    cute.autovec_copy(ow, cute.local_tile(mW, (1, 2), (row, sub_lane * 2 + 1)))
                    cute.autovec_copy(oi, cute.local_tile(mI, (1, 2), (row, sub_lane * 2 + 1)))
            cute.arch.griddepcontrol_launch_dependents()

        m_sym = cute.sym_int64()
        st = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
        fx = cute.runtime.make_fake_tensor(cutlass.BFloat16, (m_sym, 512), (512, 1), assumed_align=16)
        fw = cute.runtime.make_fake_tensor(cutlass.Float32, (m_sym, 10), (10, 1), assumed_align=8)
        fi = cute.runtime.make_fake_tensor(cutlass.Int32, (m_sym, 10), (10, 1), assumed_align=8)
        fexp = cute.runtime.make_fake_tensor(cutlass.Float32, (m_sym, 512), (512, 1), assumed_align=16)
        fpad = cute.runtime.make_fake_tensor(cutlass.Uint8, (m_sym,), (1,), assumed_align=1)
        if not has_expanded and not has_padding:
            @cute.jit
            def _launch(mX: cute.Tensor, mW: cute.Tensor, mI: cute.Tensor, stream):
                M = mX.shape[0]
                grid_x = (M + rows_per_cta - 1) // rows_per_cta
                _kernel(mX, mW, mI, None, None).launch(
                    grid=(grid_x, 1, 1), block=(num_threads, 1, 1), stream=stream, use_pdl=True
                )
            return cute.compile(_launch, fx, fw, fi, st, options="--enable-tvm-ffi")
        if has_expanded and not has_padding:
            @cute.jit
            def _launch(mX: cute.Tensor, mW: cute.Tensor, mI: cute.Tensor, mExp: cute.Tensor, stream):
                M = mX.shape[0]
                grid_x = (M + rows_per_cta - 1) // rows_per_cta
                _kernel(mX, mW, mI, mExp, None).launch(
                    grid=(grid_x, 1, 1), block=(num_threads, 1, 1), stream=stream, use_pdl=True
                )
            return cute.compile(_launch, fx, fw, fi, fexp, st, options="--enable-tvm-ffi")
        if not has_expanded and has_padding:
            @cute.jit
            def _launch(mX: cute.Tensor, mW: cute.Tensor, mI: cute.Tensor, mPad: cute.Tensor, stream):
                M = mX.shape[0]
                grid_x = (M + rows_per_cta - 1) // rows_per_cta
                _kernel(mX, mW, mI, None, mPad).launch(
                    grid=(grid_x, 1, 1), block=(num_threads, 1, 1), stream=stream, use_pdl=True
                )
            return cute.compile(_launch, fx, fw, fi, fpad, st, options="--enable-tvm-ffi")

        @cute.jit
        def _launch(
            mX: cute.Tensor,
            mW: cute.Tensor,
            mI: cute.Tensor,
            mExp: cute.Tensor,
            mPad: cute.Tensor,
            stream,
        ):
            M = mX.shape[0]
            grid_x = (M + rows_per_cta - 1) // rows_per_cta
            _kernel(mX, mW, mI, mExp, mPad).launch(
                grid=(grid_x, 1, 1), block=(num_threads, 1, 1), stream=stream, use_pdl=True
            )
        return cute.compile(_launch, fx, fw, fi, fexp, fpad, st, options="--enable-tvm-ffi")

    compiled = load_or_compile_cute_aot(
        key_parts=("sm100_moe_route_q38_512_k10_v3", has_expanded, has_padding),
        source_files=(Path(__file__), Path(_ptx_math.__file__), Path(_ptx_mem.__file__)),
        compile_options="--enable-tvm-ffi",
        enable_tvm_ffi=True,
        build_fn=_build,
    )
    cache["fn"] = compiled
    # Prewarm the small-M warp-redux variant alongside large-M during precompilation.
    _get_qwen38_small_m_compiled(has_expanded, has_padding)
    return compiled


def _get_qwen38_small_m_compiled(has_expanded: bool, has_padding: bool):
    """Return AOT-compiled small-M (M <= 8192) warp-per-row redux.sync.min.s32 + PDL Qwen3.8 router."""
    cache = _compiled_cache("qwen38_512_k10_small_m", has_expanded, has_padding)
    compiled = cache.get("fn")
    if compiled is not None:
        return compiled

    def _build():
        import cutlass
        import cutlass.cute as cute

        ops = _build_ptx_ops()
        min_s32 = ops["min_s32"]
        redux_min_s32 = ops["redux_min_s32"]
        bf16_to_pk = ops["bf16_f32_to_packed_key"]
        bf16x2_to_pk = ops["bf16x2_to_packed_keys"]
        pk_to_f32 = ops["packed_key_to_f32"]
        shfl_bfly_f32 = ops["shfl_bfly_f32"]
        shfl_idx_f32 = ops["shfl_idx_f32"]
        ld_global_v4_u32 = _ptx_mem.ld_global_v4_u32
        add_rn = _ptx_math.add_rn
        sub_rn = _ptx_math.sub_rn
        mul_rn = _ptx_math.mul_rn
        div_full = _ptx_math.div_full
        ex2_noftz = _ptx_math.ex2_noftz

        warps_per_cta = 4
        num_threads = warps_per_cta * 32

        @cute.kernel
        def _kernel(
            mX: cute.Tensor,
            mW: cute.Tensor,
            mI: cute.Tensor,
            mExp: Optional[cute.Tensor],
            mPad: Optional[cute.Tensor],
        ):
            tidx, _, _ = cute.arch.thread_idx()
            bidx, _, _ = cute.arch.block_idx()
            lane = tidx & 31
            warp_id = tidx >> 5
            row = cutlass.Int64(bidx) * cutlass.Int64(warps_per_cta) + cutlass.Int64(warp_id)
            M = cutlass.Int64(mX.shape[0])
            valid_row = row < M
            safe_row = row if valid_row else cutlass.Int64(0)

            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()

            col0 = lane << 3
            col1 = col0 + 256
            if cutlass.const_expr(has_expanded):
                r0 = cute.make_rmem_tensor(cute.make_layout((8,), stride=(1,)), cutlass.BFloat16)
                r1 = cute.make_rmem_tensor(cute.make_layout((8,), stride=(1,)), cutlass.BFloat16)
                cute.autovec_copy(cute.local_tile(mX, (1, 8), (safe_row, lane)), r0)
                cute.autovec_copy(cute.local_tile(mX, (1, 8), (safe_row, lane + 32)), r1)
                f0 = cutlass.Float32(r0[0])
                f1 = cutlass.Float32(r0[1])
                f2 = cutlass.Float32(r0[2])
                f3 = cutlass.Float32(r0[3])
                f4 = cutlass.Float32(r0[4])
                f5 = cutlass.Float32(r0[5])
                f6 = cutlass.Float32(r0[6])
                f7 = cutlass.Float32(r0[7])
                f8 = cutlass.Float32(r1[0])
                f9 = cutlass.Float32(r1[1])
                f10 = cutlass.Float32(r1[2])
                f11 = cutlass.Float32(r1[3])
                f12 = cutlass.Float32(r1[4])
                f13 = cutlass.Float32(r1[5])
                f14 = cutlass.Float32(r1[6])
                f15 = cutlass.Float32(r1[7])
                if valid_row:
                    re0 = cute.make_rmem_tensor(cute.make_layout((4,), stride=(1,)), cutlass.Float32)
                    re1 = cute.make_rmem_tensor(cute.make_layout((4,), stride=(1,)), cutlass.Float32)
                    re2 = cute.make_rmem_tensor(cute.make_layout((4,), stride=(1,)), cutlass.Float32)
                    re3 = cute.make_rmem_tensor(cute.make_layout((4,), stride=(1,)), cutlass.Float32)
                    re0[0], re0[1], re0[2], re0[3] = f0, f1, f2, f3
                    re1[0], re1[1], re1[2], re1[3] = f4, f5, f6, f7
                    re2[0], re2[1], re2[2], re2[3] = f8, f9, f10, f11
                    re3[0], re3[1], re3[2], re3[3] = f12, f13, f14, f15
                    cute.autovec_copy(re0, cute.local_tile(mExp, (1, 4), (row, lane * 2 + 0)))
                    cute.autovec_copy(re1, cute.local_tile(mExp, (1, 4), (row, lane * 2 + 1)))
                    cute.autovec_copy(re2, cute.local_tile(mExp, (1, 4), (row, (lane + 32) * 2 + 0)))
                    cute.autovec_copy(re3, cute.local_tile(mExp, (1, 4), (row, (lane + 32) * 2 + 1)))
                k0 = bf16_to_pk(f0, col0 + 0)
                k1 = bf16_to_pk(f1, col0 + 1)
                k2 = bf16_to_pk(f2, col0 + 2)
                k3 = bf16_to_pk(f3, col0 + 3)
                k4 = bf16_to_pk(f4, col0 + 4)
                k5 = bf16_to_pk(f5, col0 + 5)
                k6 = bf16_to_pk(f6, col0 + 6)
                k7 = bf16_to_pk(f7, col0 + 7)
                k8 = bf16_to_pk(f8, col1 + 0)
                k9 = bf16_to_pk(f9, col1 + 1)
                k10 = bf16_to_pk(f10, col1 + 2)
                k11 = bf16_to_pk(f11, col1 + 3)
                k12 = bf16_to_pk(f12, col1 + 4)
                k13 = bf16_to_pk(f13, col1 + 5)
                k14 = bf16_to_pk(f14, col1 + 6)
                k15 = bf16_to_pk(f15, col1 + 7)
            else:
                x_row_ptr = mX.iterator.toint() + safe_row * cutlass.Int64(1024) + cutlass.Int64(lane << 4)
                u0, u1, u2, u3 = ld_global_v4_u32(x_row_ptr)
                u4, u5, u6, u7 = ld_global_v4_u32(x_row_ptr + cutlass.Int64(512))
                k0, k1 = bf16x2_to_pk(u0, col0 + 0)
                k2, k3 = bf16x2_to_pk(u1, col0 + 2)
                k4, k5 = bf16x2_to_pk(u2, col0 + 4)
                k6, k7 = bf16x2_to_pk(u3, col0 + 6)
                k8, k9 = bf16x2_to_pk(u4, col1 + 0)
                k10, k11 = bf16x2_to_pk(u5, col1 + 2)
                k12, k13 = bf16x2_to_pk(u6, col1 + 4)
                k14, k15 = bf16x2_to_pk(u7, col1 + 6)

            q0 = min_s32(min_s32(k0, k1), min_s32(k2, k3))
            q1 = min_s32(min_s32(k4, k5), min_s32(k6, k7))
            q2 = min_s32(min_s32(k8, k9), min_s32(k10, k11))
            q3 = min_s32(min_s32(k12, k13), min_s32(k14, k15))
            lmin = min_s32(min_s32(q0, q1), min_s32(q2, q3))

            sentinel = cutlass.Int32(0x7FFFFFFF)
            my_key = cutlass.Int32(0)
            max_l = cutlass.Float32(0.0)

            for p in cutlass.range_constexpr(10):
                w = redux_min_s32(lmin)
                if lane == p:
                    my_key = w
                if cutlass.const_expr(p == 0):
                    max_l = pk_to_f32(w)
                if cutlass.const_expr(p < 9):
                    if lmin == w:
                        if q0 == w:
                            if k0 == w:
                                k0 = sentinel
                            elif k1 == w:
                                k1 = sentinel
                            elif k2 == w:
                                k2 = sentinel
                            else:
                                k3 = sentinel
                            q0 = min_s32(min_s32(k0, k1), min_s32(k2, k3))
                        elif q1 == w:
                            if k4 == w:
                                k4 = sentinel
                            elif k5 == w:
                                k5 = sentinel
                            elif k6 == w:
                                k6 = sentinel
                            else:
                                k7 = sentinel
                            q1 = min_s32(min_s32(k4, k5), min_s32(k6, k7))
                        elif q2 == w:
                            if k8 == w:
                                k8 = sentinel
                            elif k9 == w:
                                k9 = sentinel
                            elif k10 == w:
                                k10 = sentinel
                            else:
                                k11 = sentinel
                            q2 = min_s32(min_s32(k8, k9), min_s32(k10, k11))
                        else:
                            if k12 == w:
                                k12 = sentinel
                            elif k13 == w:
                                k13 = sentinel
                            elif k14 == w:
                                k14 = sentinel
                            else:
                                k15 = sentinel
                            q3 = min_s32(min_s32(k12, k13), min_s32(k14, k15))
                        lmin = min_s32(min_s32(q0, q1), min_s32(q2, q3))

            # Exact Qwen3.8 Triton reduction tree: (((e0+e1)+(e8+e9))+(e4+e5)) + ((e2+e3)+(e6+e7))
            my_e = ex2_noftz(mul_rn(sub_rn(pk_to_f32(my_key), max_l), cutlass.Float32(_LOG2E_F32)))
            pair = add_rn(my_e, shfl_bfly_f32(my_e, 1))
            p0 = shfl_idx_f32(pair, 0)
            p1 = shfl_idx_f32(pair, 2)
            p2 = shfl_idx_f32(pair, 4)
            p3 = shfl_idx_f32(pair, 6)
            p4 = shfl_idx_f32(pair, 8)
            denom = add_rn(add_rn(add_rn(p0, p4), p2), add_rn(p1, p3))

            if valid_row and lane < 10:
                is_pad = cutlass.Int32(0)
                if cutlass.const_expr(has_padding):
                    if mPad[row] != cutlass.Uint8(0):
                        is_pad = cutlass.Int32(1)
                mW[row, lane] = div_full(my_e, denom)
                mI[row, lane] = cutlass.Int32(-1) if is_pad != 0 else (my_key & 0xFFFF)

        m_sym = cute.sym_int64()
        st = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
        fx = cute.runtime.make_fake_tensor(cutlass.BFloat16, (m_sym, 512), (512, 1), assumed_align=16)
        fw = cute.runtime.make_fake_tensor(cutlass.Float32, (m_sym, 10), (10, 1), assumed_align=8)
        fi = cute.runtime.make_fake_tensor(cutlass.Int32, (m_sym, 10), (10, 1), assumed_align=8)
        fexp = cute.runtime.make_fake_tensor(cutlass.Float32, (m_sym, 512), (512, 1), assumed_align=16)
        fpad = cute.runtime.make_fake_tensor(cutlass.Uint8, (m_sym,), (1,), assumed_align=1)
        if not has_expanded and not has_padding:
            @cute.jit
            def _launch(mX: cute.Tensor, mW: cute.Tensor, mI: cute.Tensor, stream):
                M = mX.shape[0]
                grid_x = (M + warps_per_cta - 1) // warps_per_cta
                _kernel(mX, mW, mI, None, None).launch(
                    grid=(grid_x, 1, 1), block=(num_threads, 1, 1), stream=stream, use_pdl=True
                )
            return cute.compile(_launch, fx, fw, fi, st, options="--enable-tvm-ffi")
        if has_expanded and not has_padding:
            @cute.jit
            def _launch(mX: cute.Tensor, mW: cute.Tensor, mI: cute.Tensor, mExp: cute.Tensor, stream):
                M = mX.shape[0]
                grid_x = (M + warps_per_cta - 1) // warps_per_cta
                _kernel(mX, mW, mI, mExp, None).launch(
                    grid=(grid_x, 1, 1), block=(num_threads, 1, 1), stream=stream, use_pdl=True
                )
            return cute.compile(_launch, fx, fw, fi, fexp, st, options="--enable-tvm-ffi")
        if not has_expanded and has_padding:
            @cute.jit
            def _launch(mX: cute.Tensor, mW: cute.Tensor, mI: cute.Tensor, mPad: cute.Tensor, stream):
                M = mX.shape[0]
                grid_x = (M + warps_per_cta - 1) // warps_per_cta
                _kernel(mX, mW, mI, None, mPad).launch(
                    grid=(grid_x, 1, 1), block=(num_threads, 1, 1), stream=stream, use_pdl=True
                )
            return cute.compile(_launch, fx, fw, fi, fpad, st, options="--enable-tvm-ffi")

        @cute.jit
        def _launch(
            mX: cute.Tensor,
            mW: cute.Tensor,
            mI: cute.Tensor,
            mExp: cute.Tensor,
            mPad: cute.Tensor,
            stream,
        ):
            M = mX.shape[0]
            grid_x = (M + warps_per_cta - 1) // warps_per_cta
            _kernel(mX, mW, mI, mExp, mPad).launch(
                grid=(grid_x, 1, 1), block=(num_threads, 1, 1), stream=stream, use_pdl=True
            )
        return cute.compile(_launch, fx, fw, fi, fexp, fpad, st, options="--enable-tvm-ffi")

    compiled = load_or_compile_cute_aot(
        key_parts=("sm100_moe_route_q38_512_k10_small_m_v1", has_expanded, has_padding),
        source_files=(Path(__file__), Path(_ptx_math.__file__), Path(_ptx_mem.__file__)),
        compile_options="--enable-tvm-ffi",
        enable_tvm_ffi=True,
        build_fn=_build,
    )
    cache["fn"] = compiled
    return compiled


def _get_gemma4_compiled(scale_is_bf16: bool, *, pairwise_f32x2: bool = False):
    cache = _compiled_cache("gemma4_128_k8", scale_is_bf16, pairwise_f32x2)
    compiled = cache.get("fn")
    if compiled is not None:
        return compiled

    def _build():
        import cutlass
        import cutlass.cute as cute

        ops = _build_ptx_ops()
        min_s32 = ops["min_s32"]
        f32_to_tag7 = ops["f32_to_tag7"]
        f32_to_packed_s64 = ops["f32_to_packed_s64"]
        packed_s64_to_f32 = ops["packed_s64_to_f32"]
        packed_s64_to_id = ops["packed_s64_to_id"]
        sort_net_s32 = ops["sort_net_s32"]
        topk_merge_s32_track9 = ops["topk_merge_s32_track9"]
        sort_net_s64 = ops["sort_net_s64"]
        topk_merge_s64 = ops["topk_merge_s64"]
        shfl_bfly_s32 = ops["shfl_bfly_s32"]
        shfl_bfly_f32 = ops["shfl_bfly_f32"]
        shfl_bfly_s64 = ops["shfl_bfly_s64"]
        vote_any_nz = ops["vote_any_nz"]
        add_rn = _ptx_math.add_rn
        sub_rn = _ptx_math.sub_rn
        mul_rn = _ptx_math.mul_rn
        div_full = _ptx_math.div_full
        ex2_ftz = _ptx_math.ex2_ftz

        t_row = 2
        num_threads = 128
        rows_per_cta = num_threads // t_row
        chunks_per_thread = (128 // t_row) // 8  # 8 chunks of 8 FP32s per thread
        scale_dtype = cutlass.BFloat16 if scale_is_bf16 else cutlass.Float32
        SmemAllocator = (
            getattr(getattr(cutlass, "memory", None), "SmemAllocator", None)
            or cutlass.utils.SmemAllocator
        )

        @cute.kernel
        def _kernel(
            mX: cute.Tensor,
            mS: cute.Tensor,
            mW: cute.Tensor,
            mI: cute.Tensor,
        ):
            tidx, _, _ = cute.arch.thread_idx()
            bidx, _, _ = cute.arch.block_idx()
            sub_lane = tidx & 1
            row_in_cta = tidx >> 1
            row = cutlass.Int64(bidx) * cutlass.Int64(rows_per_cta) + cutlass.Int64(row_in_cta)
            M = cutlass.Int64(mX.shape[0])

            smem = SmemAllocator()
            sS = smem.allocate_tensor(cutlass.Float32, cute.make_layout((128,), stride=(1,)), byte_alignment=16)
            if tidx < 128:
                sS[tidx] = cutlass.Float32(mS[tidx])
            cute.arch.barrier()

            valid_row = row < M
            safe_row = row if valid_row else cutlass.Int64(0)

            topk = cute.make_rmem_tensor(cute.make_layout((8,), stride=(1,)), cutlass.Int32)
            other = cute.make_rmem_tensor(cute.make_layout((8,), stride=(1,)), cutlass.Int32)
            r0 = cute.make_rmem_tensor(cute.make_layout((4,), stride=(1,)), cutlass.Float32)
            r1 = cute.make_rmem_tensor(cute.make_layout((4,), stride=(1,)), cutlass.Float32)
            min_drop = cutlass.Int32(0x7FFFFFFF)

            for c in cutlass.range_constexpr(chunks_per_thread):
                chunk_idx = c * t_row + sub_lane
                col_base = chunk_idx << 3
                cute.autovec_copy(cute.local_tile(mX, (1, 4), (safe_row, chunk_idx * 2)), r0)
                cute.autovec_copy(cute.local_tile(mX, (1, 4), (safe_row, chunk_idx * 2 + 1)), r1)
                dst = topk if c == 0 else other
                dst[0] = f32_to_tag7(r0[0], col_base + 0)
                dst[1] = f32_to_tag7(r0[1], col_base + 1)
                dst[2] = f32_to_tag7(r0[2], col_base + 2)
                dst[3] = f32_to_tag7(r0[3], col_base + 3)
                dst[4] = f32_to_tag7(r1[0], col_base + 4)
                dst[5] = f32_to_tag7(r1[1], col_base + 5)
                dst[6] = f32_to_tag7(r1[2], col_base + 6)
                dst[7] = f32_to_tag7(r1[3], col_base + 7)
                sort_net_s32(dst, 8)
                if cutlass.const_expr(c > 0):
                    min_drop = topk_merge_s32_track9(topk, other, min_drop)

            other_drop = shfl_bfly_s32(min_drop, 1)
            min_drop = min_s32(min_drop, other_drop)
            for j in cutlass.range_constexpr(8):
                other[j] = shfl_bfly_s32(topk[j], 1)
            min_drop = topk_merge_s32_track9(topk, other, min_drop)

            hi_mask = cutlass.Int32(-128)
            boundary_coll = cutlass.Int32(1) if ((topk[7] & hi_mask) == (min_drop & hi_mask)) else cutlass.Int32(0)
            any_boundary_coll = vote_any_nz(boundary_coll)

            v0 = cutlass.Float32(0.0)
            v1 = cutlass.Float32(0.0)
            v2 = cutlass.Float32(0.0)
            v3 = cutlass.Float32(0.0)
            id0 = cutlass.Int32(0)
            id1 = cutlass.Int32(0)
            id2 = cutlass.Int32(0)
            id3 = cutlass.Int32(0)
            max_l = cutlass.Float32(0.0)

            if any_boundary_coll == 0:
                intra_coll = cutlass.Int32(0)
                for j in cutlass.range_constexpr(7):
                    if (topk[j] & hi_mask) == (topk[j + 1] & hi_mask):
                        intra_coll = cutlass.Int32(1)
                if intra_coll == 0:
                    if sub_lane == 0:
                        id0 = topk[0] & 127
                        id1 = topk[1] & 127
                        id2 = topk[2] & 127
                        id3 = topk[3] & 127
                    else:
                        id0 = topk[4] & 127
                        id1 = topk[5] & 127
                        id2 = topk[6] & 127
                        id3 = topk[7] & 127
                    v0 = mX[safe_row, id0]
                    v1 = mX[safe_row, id1]
                    v2 = mX[safe_row, id2]
                    v3 = mX[safe_row, id3]
                    max_l = mX[safe_row, topk[0] & 127]
                else:
                    fin = cute.make_rmem_tensor(cute.make_layout((8,), stride=(1,)), cutlass.Int64)
                    for j in cutlass.range_constexpr(8):
                        cj = topk[j] & 127
                        fin[j] = f32_to_packed_s64(mX[safe_row, cj], cj)
                    sort_net_s64(fin)
                    max_l = packed_s64_to_f32(fin[0])
                    if sub_lane == 0:
                        v0 = packed_s64_to_f32(fin[0])
                        v1 = packed_s64_to_f32(fin[1])
                        v2 = packed_s64_to_f32(fin[2])
                        v3 = packed_s64_to_f32(fin[3])
                        id0 = packed_s64_to_id(fin[0])
                        id1 = packed_s64_to_id(fin[1])
                        id2 = packed_s64_to_id(fin[2])
                        id3 = packed_s64_to_id(fin[3])
                    else:
                        v0 = packed_s64_to_f32(fin[4])
                        v1 = packed_s64_to_f32(fin[5])
                        v2 = packed_s64_to_f32(fin[6])
                        v3 = packed_s64_to_f32(fin[7])
                        id0 = packed_s64_to_id(fin[4])
                        id1 = packed_s64_to_id(fin[5])
                        id2 = packed_s64_to_id(fin[6])
                        id3 = packed_s64_to_id(fin[7])
            else:
                tk64 = cute.make_rmem_tensor(cute.make_layout((8,), stride=(1,)), cutlass.Int64)
                ot64 = cute.make_rmem_tensor(cute.make_layout((8,), stride=(1,)), cutlass.Int64)
                for c in cutlass.range_constexpr(chunks_per_thread):
                    chunk_idx = c * t_row + sub_lane
                    col_base = chunk_idx << 3
                    cute.autovec_copy(cute.local_tile(mX, (1, 4), (safe_row, chunk_idx * 2)), r0)
                    cute.autovec_copy(cute.local_tile(mX, (1, 4), (safe_row, chunk_idx * 2 + 1)), r1)
                    dst64 = tk64 if c == 0 else ot64
                    dst64[0] = f32_to_packed_s64(r0[0], col_base + 0)
                    dst64[1] = f32_to_packed_s64(r0[1], col_base + 1)
                    dst64[2] = f32_to_packed_s64(r0[2], col_base + 2)
                    dst64[3] = f32_to_packed_s64(r0[3], col_base + 3)
                    dst64[4] = f32_to_packed_s64(r1[0], col_base + 4)
                    dst64[5] = f32_to_packed_s64(r1[1], col_base + 5)
                    dst64[6] = f32_to_packed_s64(r1[2], col_base + 6)
                    dst64[7] = f32_to_packed_s64(r1[3], col_base + 7)
                    sort_net_s64(dst64)
                    if cutlass.const_expr(c > 0):
                        topk_merge_s64(tk64, ot64)
                for j in cutlass.range_constexpr(8):
                    ot64[j] = shfl_bfly_s64(tk64[j], 1)
                topk_merge_s64(tk64, ot64)
                max_l = packed_s64_to_f32(tk64[0])
                if sub_lane == 0:
                    v0 = packed_s64_to_f32(tk64[0])
                    v1 = packed_s64_to_f32(tk64[1])
                    v2 = packed_s64_to_f32(tk64[2])
                    v3 = packed_s64_to_f32(tk64[3])
                    id0 = packed_s64_to_id(tk64[0])
                    id1 = packed_s64_to_id(tk64[1])
                    id2 = packed_s64_to_id(tk64[2])
                    id3 = packed_s64_to_id(tk64[3])
                else:
                    v0 = packed_s64_to_f32(tk64[4])
                    v1 = packed_s64_to_f32(tk64[5])
                    v2 = packed_s64_to_f32(tk64[6])
                    v3 = packed_s64_to_f32(tk64[7])
                    id0 = packed_s64_to_id(tk64[4])
                    id1 = packed_s64_to_id(tk64[5])
                    id2 = packed_s64_to_id(tk64[6])
                    id3 = packed_s64_to_id(tk64[7])

            # Exact Gemma 4 Triton softmax: ex2.approx.ftz + thread-local 4-elem sum
            # matching active Triton lowering (B200 scalar left-to-right vs SM103 add.f32x2 pairwise).
            e0 = ex2_ftz(mul_rn(sub_rn(v0, max_l), cutlass.Float32(_LOG2E_F32)))
            e1 = ex2_ftz(mul_rn(sub_rn(v1, max_l), cutlass.Float32(_LOG2E_F32)))
            e2 = ex2_ftz(mul_rn(sub_rn(v2, max_l), cutlass.Float32(_LOG2E_F32)))
            e3 = ex2_ftz(mul_rn(sub_rn(v3, max_l), cutlass.Float32(_LOG2E_F32)))
            if cutlass.const_expr(pairwise_f32x2):
                half_sum = add_rn(add_rn(e0, e2), add_rn(e1, e3))
            else:
                half_sum = add_rn(add_rn(add_rn(e0, e1), e2), e3)
            other_sum = shfl_bfly_f32(half_sum, 1)
            renorm = add_rn(half_sum, other_sum)
            renorm = renorm if renorm > cutlass.Float32(0.0) else cutlass.Float32(1.0)
            inv_r = div_full(cutlass.Float32(1.0), renorm)

            if valid_row:
                ow = cute.make_rmem_tensor(cute.make_layout((4,), stride=(1,)), cutlass.Float32)
                oi = cute.make_rmem_tensor(cute.make_layout((4,), stride=(1,)), cutlass.Int32)
                ow[0] = mul_rn(mul_rn(e0, inv_r), sS[id0])
                ow[1] = mul_rn(mul_rn(e1, inv_r), sS[id1])
                ow[2] = mul_rn(mul_rn(e2, inv_r), sS[id2])
                ow[3] = mul_rn(mul_rn(e3, inv_r), sS[id3])
                oi[0] = id0
                oi[1] = id1
                oi[2] = id2
                oi[3] = id3
                cute.autovec_copy(ow, cute.local_tile(mW, (1, 4), (row, sub_lane)))
                cute.autovec_copy(oi, cute.local_tile(mI, (1, 4), (row, sub_lane)))

        @cute.jit
        def _launch(
            mX: cute.Tensor,
            mS: cute.Tensor,
            mW: cute.Tensor,
            mI: cute.Tensor,
            stream,
        ):
            M = mX.shape[0]
            grid_x = (M + rows_per_cta - 1) // rows_per_cta
            _kernel(mX, mS, mW, mI).launch(
                grid=(grid_x, 1, 1), block=(num_threads, 1, 1), stream=stream
            )

        m_sym = cute.sym_int64()
        st = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
        return cute.compile(
            _launch,
            cute.runtime.make_fake_tensor(cutlass.Float32, (m_sym, 128), (128, 1), assumed_align=16),
            cute.runtime.make_fake_tensor(scale_dtype, (128,), (1,), assumed_align=16),
            cute.runtime.make_fake_tensor(cutlass.Float32, (m_sym, 8), (8, 1), assumed_align=16),
            cute.runtime.make_fake_tensor(cutlass.Int32, (m_sym, 8), (8, 1), assumed_align=16),
            st,
            options="--enable-tvm-ffi",
        )

    aot_tag = "sm100_moe_route_gemma4_128_k8_sm103_f32x2_v1" if pairwise_f32x2 else "sm100_moe_route_gemma4_128_k8_v1"
    compiled = load_or_compile_cute_aot(
        key_parts=(aot_tag, scale_is_bf16),
        source_files=(Path(__file__), Path(_ptx_math.__file__)),
        compile_options="--enable-tvm-ffi",
        enable_tvm_ffi=True,
        build_fn=_build,
    )
    cache["fn"] = compiled
    return compiled


def can_use_sm100_ordered_topk(
    logits: torch.Tensor,
    weights: torch.Tensor,
    ids: torch.Tensor,
    row_stride: int,
    E: int,
    K: int,
    expanded_logits: torch.Tensor | None = None,
    is_padding: torch.Tensor | None = None,
) -> bool:
    if (E, K) not in ((256, 8), (512, 10)):
        return False
    if not isinstance(logits, torch.Tensor) or not logits.is_cuda:
        return False
    if not _is_sm100_device(logits.device):
        return False
    if logits.dtype is not torch.bfloat16 or row_stride != E or not logits.is_contiguous():
        return False
    if weights.dtype is not torch.float32 or ids.dtype is not torch.int32:
        return False
    if not weights.is_contiguous() or not ids.is_contiguous():
        return False
    out_align = 16 if K == 8 else 8
    if logits.data_ptr() % 16 != 0 or weights.data_ptr() % out_align != 0 or ids.data_ptr() % out_align != 0:
        return False
    if expanded_logits is not None:
        if (
            expanded_logits.dtype is not torch.float32
            or not expanded_logits.is_contiguous()
            or expanded_logits.shape != logits.shape
            or expanded_logits.data_ptr() % 16 != 0
        ):
            return False
    if is_padding is not None:
        if (
            is_padding.dtype is not torch.bool
            or not is_padding.is_contiguous()
            or is_padding.shape != (logits.shape[0],)
        ):
            return False
    return True


def sm100_ordered_topk_into(
    logits: torch.Tensor,
    weights: torch.Tensor,
    ids: torch.Tensor,
    *,
    E: int,
    K: int,
    expanded_logits: torch.Tensor | None = None,
    is_padding: torch.Tensor | None = None,
) -> None:
    if logits.shape[0] == 0:
        return
    torch.cuda.set_device(logits.device)
    has_expanded = expanded_logits is not None
    has_padding = is_padding is not None
    if E == 256 and K == 8:
        fn = _get_qwen35_compiled(has_expanded, has_padding)
    elif E == 512 and K == 10:
        if logits.shape[0] <= _QWEN38_SMALL_M_MAX_M:
            fn = _get_qwen38_small_m_compiled(has_expanded, has_padding)
        else:
            fn = _get_qwen38_compiled(has_expanded, has_padding)
    else:
        raise ValueError(f"Unsupported SM100 ordered top-k shape (E={E}, K={K})")
    if not has_expanded and not has_padding:
        fn(logits, weights, ids)
    elif has_expanded and not has_padding:
        fn(logits, weights, ids, expanded_logits)
    elif not has_expanded and has_padding:
        fn(logits, weights, ids, is_padding.view(torch.uint8))
    else:
        fn(logits, weights, ids, expanded_logits, is_padding.view(torch.uint8))


def can_use_sm100_gemma4_routing(
    logits: torch.Tensor,
    per_expert_scale: torch.Tensor,
    weights: torch.Tensor,
    ids: torch.Tensor,
) -> bool:
    if not logits.is_cuda or not _is_sm100_device(logits.device):
        return False
    if logits.dtype is not torch.float32 or logits.shape[1] != 128 or not logits.is_contiguous():
        return False
    if per_expert_scale.dtype not in (torch.bfloat16, torch.float32) or not per_expert_scale.is_contiguous():
        return False
    if weights.dtype is not torch.float32 or ids.dtype is not torch.int32:
        return False
    if (
        logits.data_ptr() % 16 != 0
        or per_expert_scale.data_ptr() % 16 != 0
        or weights.data_ptr() % 16 != 0
        or ids.data_ptr() % 16 != 0
    ):
        return False
    from ..arch import resolve_sm103_triton_4elem_sum_mode

    if resolve_sm103_triton_4elem_sum_mode(logits.device) == "triton":
        return False
    return True


def sm100_gemma4_routing_into(
    logits: torch.Tensor,
    per_expert_scale: torch.Tensor,
    weights: torch.Tensor,
    ids: torch.Tensor,
) -> None:
    if logits.shape[0] == 0:
        return
    torch.cuda.set_device(logits.device)
    from ..arch import resolve_sm103_triton_4elem_sum_mode

    mode = resolve_sm103_triton_4elem_sum_mode(logits.device)
    if mode == "triton":
        raise RuntimeError(
            "SM103 Gemma 4 CuTe routing cannot match unrecognized Triton reduction lowering; "
            "caller must fall back to Triton"
        )
    fn = _get_gemma4_compiled(
        per_expert_scale.dtype is torch.bfloat16,
        pairwise_f32x2=(mode == "f32x2"),
    )
    fn(logits, per_expert_scale, weights, ids)


__all__ = [
    "can_use_sm100_gemma4_routing",
    "can_use_sm100_ordered_topk",
    "sm100_gemma4_routing_into",
    "sm100_ordered_topk_into",
]
