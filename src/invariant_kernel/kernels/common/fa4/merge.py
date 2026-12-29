# Copyright (c) 2022, the respective contributors, as shown by the flash-attention AUTHORS file
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: BSD-3-Clause
#
# This file has been modified by ByteDance Ltd. and/or its affiliates on 2026-09-21.
#
# Original file was released under the BSD 3-Clause License, with the full
# license text available at src/invariant_kernel/kernels/common/fa4/LICENSE.flash-attention.
#
# This modified file is released under the same license.

"""Ordered FP32 normalized-partial merge and visible BF16 gate epilogue."""

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, const_expr

from ..cute_ptx_math import pack_bf16x2, unpack_bf16x2
from ..cute_ptx_mem import (
    ld_global_cs_v4_f32,
    ld_global_cs_v4_u32,
    st_global_cs_v4_u32,
)


@cute.kernel
def ordered_merge_kernel(partial: cute.Tensor, partial_lse: cute.Tensor,
                         gate: cute.Tensor | None, output: cute.Tensor,
                         lse: cute.Tensor, prefixes: cute.Tensor | None):
    row_raw, _, _ = cute.arch.block_idx()
    lane_raw, _, _ = cute.arch.thread_idx()
    row = Int64(row_raw)
    lane = Int64(lane_raw)
    q_count = Int64(partial_lse.shape[3])
    batch_idx = row // (q_count * Int64(16))
    q_idx = row // Int64(16) % q_count
    head_idx = row % Int64(16)
    maximum = Float32(-float("inf"))
    denominator = Float32(0.0)
    acc0 = Float32(0.0)
    acc1 = Float32(0.0)
    for region_i in cutlass.range(partial.shape[0], unroll=1):
        region = Int64(region_i)
        local_lse = partial_lse[region, batch_idx, head_idx, q_idx]
        if local_lse != -Float32.inf:
            new_maximum = cutlass.max(maximum, local_lse)
            old_scale = cute.math.exp2((maximum - new_maximum) * Float32(1.4426950408889634))
            new_scale = cute.math.exp2((local_lse - new_maximum) * Float32(1.4426950408889634))
            acc0 = acc0 * old_scale + partial[region, row, lane] * new_scale
            acc1 = acc1 * old_scale + partial[region, row, lane + Int64(128)] * new_scale
            denominator = denominator * old_scale + new_scale
            maximum = new_maximum
        if const_expr(prefixes is not None):
            prefixes[region, row, lane] = acc0
            prefixes[region, row, lane + Int64(128)] = acc1
            if lane_raw == 0:
                prefixes[region, row, Int64(256)] = maximum
                prefixes[region, row, Int64(257)] = denominator
    inverse = Float32(0.0)
    if denominator > 0.0:
        inverse = Float32(1.0) / denominator
    value0 = (acc0 * inverse).to(cutlass.BFloat16)
    value1 = (acc1 * inverse).to(cutlass.BFloat16)
    if const_expr(gate is not None):
        sigmoid0 = (Float32(1.0) / (Float32(1.0) + cute.math.exp(-gate[row, lane].to(Float32)))).to(cutlass.BFloat16)
        sigmoid1 = (Float32(1.0) / (Float32(1.0) + cute.math.exp(-gate[row, lane + Int64(128)].to(Float32)))).to(cutlass.BFloat16)
        value0 = (value0.to(Float32) * sigmoid0.to(Float32)).to(cutlass.BFloat16)
        value1 = (value1.to(Float32) * sigmoid1.to(Float32)).to(cutlass.BFloat16)
    output[row, lane] = value0
    output[row, lane + Int64(128)] = value1
    if lane_raw == 0:
        result_lse = Float32(-float("inf"))
        if denominator > 0.0:
            result_lse = maximum + cute.math.log2(denominator) * Float32(0.6931471805599453)
        lse[row] = result_lse


@cute.jit
def ordered_merge(partial: cute.Tensor, partial_lse: cute.Tensor,
                  gate: cute.Tensor | None, output: cute.Tensor,
                  lse: cute.Tensor, prefixes: cute.Tensor | None, stream):
    ordered_merge_kernel(partial, partial_lse, gate, output, lse, prefixes).launch(
        grid=(output.shape[0], 1, 1), block=(128, 1, 1), stream=stream,
    )

@cute.jit
def _ordered_merge_fold_one(
    prefixes: cute.Tensor | None,
    row,
    col0,
    lane_raw,
    log2e,
    neg_inf,
    region,
    local_lse,
    v0, v1, v2, v3, v4, v5, v6, v7,
    maximum,
    denominator,
    a0, a1, a2, a3, a4, a5, a6, a7,
):
    if local_lse != neg_inf:
        new_maximum = cutlass.max(maximum, local_lse)
        old_scale = cute.math.exp2((maximum - new_maximum) * log2e)
        new_scale = cute.math.exp2((local_lse - new_maximum) * log2e)
        a0 = a0 * old_scale + v0 * new_scale
        a1 = a1 * old_scale + v1 * new_scale
        a2 = a2 * old_scale + v2 * new_scale
        a3 = a3 * old_scale + v3 * new_scale
        a4 = a4 * old_scale + v4 * new_scale
        a5 = a5 * old_scale + v5 * new_scale
        a6 = a6 * old_scale + v6 * new_scale
        a7 = a7 * old_scale + v7 * new_scale
        denominator = denominator * old_scale + new_scale
        maximum = new_maximum
    if const_expr(prefixes is not None):
        prefixes[region, row, col0 + Int64(0)] = a0
        prefixes[region, row, col0 + Int64(1)] = a1
        prefixes[region, row, col0 + Int64(2)] = a2
        prefixes[region, row, col0 + Int64(3)] = a3
        prefixes[region, row, col0 + Int64(4)] = a4
        prefixes[region, row, col0 + Int64(5)] = a5
        prefixes[region, row, col0 + Int64(6)] = a6
        prefixes[region, row, col0 + Int64(7)] = a7
        if lane_raw == 0:
            prefixes[region, row, Int64(256)] = maximum
            prefixes[region, row, Int64(257)] = denominator
    return maximum, denominator, a0, a1, a2, a3, a4, a5, a6, a7


@cute.kernel
def ordered_merge_warp_kernel(partial: cute.Tensor, partial_lse: cute.Tensor,
                              gate: cute.Tensor | None, output: cute.Tensor,
                              lse: cute.Tensor, prefixes: cute.Tensor | None):
    block, _, _ = cute.arch.block_idx()
    thread, _, _ = cute.arch.thread_idx()
    row = Int64(block) * Int64(4) + Int64(thread // 32)
    lane_raw = thread % 32
    lane = Int64(lane_raw)
    if row < Int64(output.shape[0]):
        q_count = Int64(partial_lse.shape[3])
        batch_idx = row // (q_count * Int64(16))
        q_idx = row // Int64(16) % q_count
        head_idx = row % Int64(16)
        maximum = Float32(-float("inf"))
        denominator = Float32(0.0)
        a0 = Float32(0.0)
        a1 = Float32(0.0)
        a2 = Float32(0.0)
        a3 = Float32(0.0)
        a4 = Float32(0.0)
        a5 = Float32(0.0)
        a6 = Float32(0.0)
        a7 = Float32(0.0)

        col0 = lane * Int64(8)
        p_stride0 = Int64(partial.stride[0]) * Int64(4)
        p_row_base = (
            partial.iterator.toint()
            + (row * Int64(partial.stride[1]) + col0) * Int64(4)
        )
        num_regions = Int32(partial.shape[0])
        log2e = Float32(1.4426950408889634)
        neg_inf = -Float32.inf

        # 4-region lookahead batching with 128-bit streaming ld.global.cs.v4.f32
        # hides HBM latency while preserving strict ascending 0-ULP fold order.
        r_i = Int32(0)
        while r_i + Int32(3) < num_regions:
            r0 = Int64(r_i)
            r1 = r0 + Int64(1)
            r2 = r0 + Int64(2)
            r3 = r0 + Int64(3)
            lse0 = partial_lse[r0, batch_idx, head_idx, q_idx]
            lse1 = partial_lse[r1, batch_idx, head_idx, q_idx]
            lse2 = partial_lse[r2, batch_idx, head_idx, q_idx]
            lse3 = partial_lse[r3, batch_idx, head_idx, q_idx]

            b0 = p_row_base + r0 * p_stride0
            b1 = b0 + p_stride0
            b2 = b1 + p_stride0
            b3 = b2 + p_stride0

            p0_0 = p0_1 = p0_2 = p0_3 = p0_4 = p0_5 = p0_6 = p0_7 = Float32(0.0)
            p1_0 = p1_1 = p1_2 = p1_3 = p1_4 = p1_5 = p1_6 = p1_7 = Float32(0.0)
            p2_0 = p2_1 = p2_2 = p2_3 = p2_4 = p2_5 = p2_6 = p2_7 = Float32(0.0)
            p3_0 = p3_1 = p3_2 = p3_3 = p3_4 = p3_5 = p3_6 = p3_7 = Float32(0.0)

            if lse0 != neg_inf:
                p0_0, p0_1, p0_2, p0_3 = ld_global_cs_v4_f32(b0)
                p0_4, p0_5, p0_6, p0_7 = ld_global_cs_v4_f32(b0 + Int64(16))
            if lse1 != neg_inf:
                p1_0, p1_1, p1_2, p1_3 = ld_global_cs_v4_f32(b1)
                p1_4, p1_5, p1_6, p1_7 = ld_global_cs_v4_f32(b1 + Int64(16))
            if lse2 != neg_inf:
                p2_0, p2_1, p2_2, p2_3 = ld_global_cs_v4_f32(b2)
                p2_4, p2_5, p2_6, p2_7 = ld_global_cs_v4_f32(b2 + Int64(16))
            if lse3 != neg_inf:
                p3_0, p3_1, p3_2, p3_3 = ld_global_cs_v4_f32(b3)
                p3_4, p3_5, p3_6, p3_7 = ld_global_cs_v4_f32(b3 + Int64(16))

            maximum, denominator, a0, a1, a2, a3, a4, a5, a6, a7 = _ordered_merge_fold_one(
                prefixes, row, col0, lane_raw, log2e, neg_inf,
                r0, lse0, p0_0, p0_1, p0_2, p0_3, p0_4, p0_5, p0_6, p0_7,
                maximum, denominator, a0, a1, a2, a3, a4, a5, a6, a7,
            )
            maximum, denominator, a0, a1, a2, a3, a4, a5, a6, a7 = _ordered_merge_fold_one(
                prefixes, row, col0, lane_raw, log2e, neg_inf,
                r1, lse1, p1_0, p1_1, p1_2, p1_3, p1_4, p1_5, p1_6, p1_7,
                maximum, denominator, a0, a1, a2, a3, a4, a5, a6, a7,
            )
            maximum, denominator, a0, a1, a2, a3, a4, a5, a6, a7 = _ordered_merge_fold_one(
                prefixes, row, col0, lane_raw, log2e, neg_inf,
                r2, lse2, p2_0, p2_1, p2_2, p2_3, p2_4, p2_5, p2_6, p2_7,
                maximum, denominator, a0, a1, a2, a3, a4, a5, a6, a7,
            )
            maximum, denominator, a0, a1, a2, a3, a4, a5, a6, a7 = _ordered_merge_fold_one(
                prefixes, row, col0, lane_raw, log2e, neg_inf,
                r3, lse3, p3_0, p3_1, p3_2, p3_3, p3_4, p3_5, p3_6, p3_7,
                maximum, denominator, a0, a1, a2, a3, a4, a5, a6, a7,
            )
            r_i = r_i + Int32(4)

        while r_i < num_regions:
            region = Int64(r_i)
            lse0 = partial_lse[region, batch_idx, head_idx, q_idx]
            p0_0 = p0_1 = p0_2 = p0_3 = p0_4 = p0_5 = p0_6 = p0_7 = Float32(0.0)
            if lse0 != neg_inf:
                b0 = p_row_base + region * p_stride0
                p0_0, p0_1, p0_2, p0_3 = ld_global_cs_v4_f32(b0)
                p0_4, p0_5, p0_6, p0_7 = ld_global_cs_v4_f32(b0 + Int64(16))
            maximum, denominator, a0, a1, a2, a3, a4, a5, a6, a7 = _ordered_merge_fold_one(
                prefixes, row, col0, lane_raw, log2e, neg_inf,
                region, lse0, p0_0, p0_1, p0_2, p0_3, p0_4, p0_5, p0_6, p0_7,
                maximum, denominator, a0, a1, a2, a3, a4, a5, a6, a7,
            )
            r_i = r_i + Int32(1)

        inverse = Float32(0.0)
        if denominator > 0.0:
            inverse = Float32(1.0) / denominator

        o0 = pack_bf16x2(a0 * inverse, a1 * inverse)
        o1 = pack_bf16x2(a2 * inverse, a3 * inverse)
        o2 = pack_bf16x2(a4 * inverse, a5 * inverse)
        o3 = pack_bf16x2(a6 * inverse, a7 * inverse)

        if const_expr(gate is not None):
            g_addr = gate.iterator.toint() + (row * Int64(gate.stride[0]) + col0) * Int64(2)
            gu0, gu1, gu2, gu3 = ld_global_cs_v4_u32(g_addr)

            def _apply_gate_pair(o_u32, g_u32):
                v0, v1 = unpack_bf16x2(o_u32)
                g0, g1 = unpack_bf16x2(g_u32)
                s0 = Float32(1.0) / (Float32(1.0) + cute.math.exp(-g0))
                s1 = Float32(1.0) / (Float32(1.0) + cute.math.exp(-g1))
                su = pack_bf16x2(s0, s1)
                sf0, sf1 = unpack_bf16x2(su)
                return pack_bf16x2(v0 * sf0, v1 * sf1)

            o0 = _apply_gate_pair(o0, gu0)
            o1 = _apply_gate_pair(o1, gu1)
            o2 = _apply_gate_pair(o2, gu2)
            o3 = _apply_gate_pair(o3, gu3)

        out_addr = output.iterator.toint() + (row * Int64(output.stride[0]) + col0) * Int64(2)
        st_global_cs_v4_u32(out_addr, o0, o1, o2, o3)

        if lane_raw == 0:
            result_lse = Float32(-float("inf"))
            if denominator > 0.0:
                result_lse = maximum + cute.math.log2(denominator) * Float32(0.6931471805599453)
            lse[row] = result_lse


@cute.jit
def ordered_merge_warp(partial: cute.Tensor, partial_lse: cute.Tensor,
                       gate: cute.Tensor | None, output: cute.Tensor,
                       lse: cute.Tensor, prefixes: cute.Tensor | None, stream):
    ordered_merge_warp_kernel(partial, partial_lse, gate, output, lse, prefixes).launch(
        grid=(cute.ceil_div(output.shape[0], 4), 1, 1), block=(128, 1, 1), stream=stream,
    )

@cute.kernel
def ordered_merge_prefetch_kernel(partial: cute.Tensor, partial_lse: cute.Tensor,
                         gate: cute.Tensor | None, output: cute.Tensor,
                         lse: cute.Tensor, prefixes: cute.Tensor | None):
    row_raw, _, _ = cute.arch.block_idx()
    lane_raw, _, _ = cute.arch.thread_idx()
    row = Int64(row_raw)
    lane = Int64(lane_raw)
    q_count = Int64(partial_lse.shape[3])
    batch_idx = row // (q_count * Int64(16))
    q_idx = row // Int64(16) % q_count
    head_idx = row % Int64(16)
    maximum = Float32(-float("inf"))
    denominator = Float32(0.0)
    acc0 = Float32(0.0)
    acc1 = Float32(0.0)
    num_regions = Int64(partial.shape[0])
    for group in cutlass.range(cute.ceil_div(partial.shape[0], 8), unroll=1):
        cached_lse = cute.make_rmem_tensor((8,), Float32)
        cached0 = cute.make_rmem_tensor((8,), Float32)
        cached1 = cute.make_rmem_tensor((8,), Float32)
        cached_lse.fill(-Float32.inf)
        cached0.fill(0.0)
        cached1.fill(0.0)
        for j in cutlass.range_constexpr(8):
            region = Int64(group) * Int64(8) + Int64(j)
            if region < num_regions:
                cached_lse[j] = partial_lse[region, batch_idx, head_idx, q_idx]
                cached0[j] = partial[region, row, lane]
                cached1[j] = partial[region, row, lane + Int64(128)]
        for j in cutlass.range_constexpr(8):
            region = Int64(group) * Int64(8) + Int64(j)
            local_lse = cached_lse[j]
            if local_lse != -Float32.inf:
                new_maximum = cutlass.max(maximum, local_lse)
                old_scale = cute.math.exp2((maximum - new_maximum) * Float32(1.4426950408889634))
                new_scale = cute.math.exp2((local_lse - new_maximum) * Float32(1.4426950408889634))
                acc0 = acc0 * old_scale + cached0[j] * new_scale
                acc1 = acc1 * old_scale + cached1[j] * new_scale
                denominator = denominator * old_scale + new_scale
                maximum = new_maximum
            if const_expr(prefixes is not None):
                if region < num_regions:
                    prefixes[region, row, lane] = acc0
                    prefixes[region, row, lane + Int64(128)] = acc1
                    if lane_raw == 0:
                        prefixes[region, row, Int64(256)] = maximum
                        prefixes[region, row, Int64(257)] = denominator
    inverse = Float32(0.0)
    if denominator > 0.0:
        inverse = Float32(1.0) / denominator
    value0 = (acc0 * inverse).to(cutlass.BFloat16)
    value1 = (acc1 * inverse).to(cutlass.BFloat16)
    if const_expr(gate is not None):
        sigmoid0 = (Float32(1.0) / (Float32(1.0) + cute.math.exp(-gate[row, lane].to(Float32)))).to(cutlass.BFloat16)
        sigmoid1 = (Float32(1.0) / (Float32(1.0) + cute.math.exp(-gate[row, lane + Int64(128)].to(Float32)))).to(cutlass.BFloat16)
        value0 = (value0.to(Float32) * sigmoid0.to(Float32)).to(cutlass.BFloat16)
        value1 = (value1.to(Float32) * sigmoid1.to(Float32)).to(cutlass.BFloat16)
    output[row, lane] = value0
    output[row, lane + Int64(128)] = value1
    if lane_raw == 0:
        result_lse = Float32(-float("inf"))
        if denominator > 0.0:
            result_lse = maximum + cute.math.log2(denominator) * Float32(0.6931471805599453)
        lse[row] = result_lse


@cute.jit
def ordered_merge_prefetch(partial: cute.Tensor, partial_lse: cute.Tensor,
                  gate: cute.Tensor | None, output: cute.Tensor,
                  lse: cute.Tensor, prefixes: cute.Tensor | None, stream):
    ordered_merge_prefetch_kernel(partial, partial_lse, gate, output, lse, prefixes).launch(
        grid=(output.shape[0], 1, 1), block=(128, 1, 1), stream=stream,
    )
