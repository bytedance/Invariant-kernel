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
        accum = cute.make_rmem_tensor((8,), Float32)
        accum.fill(0.0)
        for region_i in cutlass.range(partial.shape[0], unroll=1):
            region = Int64(region_i)
            local_lse = partial_lse[region, batch_idx, head_idx, q_idx]
            if local_lse != -Float32.inf:
                new_maximum = cutlass.max(maximum, local_lse)
                old_scale = cute.math.exp2((maximum - new_maximum) * Float32(1.4426950408889634))
                new_scale = cute.math.exp2((local_lse - new_maximum) * Float32(1.4426950408889634))
                for i in cutlass.range_constexpr(8):
                    accum[i] = accum[i] * old_scale + partial[region, row, lane + Int64(i * 32)] * new_scale
                denominator = denominator * old_scale + new_scale
                maximum = new_maximum
            if const_expr(prefixes is not None):
                for i in cutlass.range_constexpr(8):
                    prefixes[region, row, lane + Int64(i * 32)] = accum[i]
                if lane_raw == 0:
                    prefixes[region, row, Int64(256)] = maximum
                    prefixes[region, row, Int64(257)] = denominator
        inverse = Float32(0.0)
        if denominator > 0.0:
            inverse = Float32(1.0) / denominator
        for i in cutlass.range_constexpr(8):
            col = lane + Int64(i * 32)
            value = (accum[i] * inverse).to(cutlass.BFloat16)
            if const_expr(gate is not None):
                sigmoid = (Float32(1.0) / (Float32(1.0) + cute.math.exp(-gate[row, col].to(Float32)))).to(cutlass.BFloat16)
                value = (value.to(Float32) * sigmoid.to(Float32)).to(cutlass.BFloat16)
            output[row, col] = value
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
