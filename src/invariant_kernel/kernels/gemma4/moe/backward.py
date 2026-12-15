# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Bounded fixed-route MoE derivatives with disposable scratch reuse.

Only backward uses this module. Forward retains the shared fixed Triton
expert arithmetic. The route kernel is extracted from the recorded source;
GELU uses the repository's existing rounding-preserving implementation.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

from ..gated_gelu import _gated_gelu_forward, _gated_gelu_backward

@triton.jit
def _route_product(P, G, row, token, col, valid,
                   H: tl.constexpr, GS0: tl.constexpr, GS1: tl.constexpr):
    p = tl.load(P + row * H + col, col < H, 0).to(tl.float32)
    g = tl.load(G + token * GS0 + col * GS1, col < H, 0).to(tl.float32)
    return tl.where(valid, p * g, 0.)


@triton.jit
def _route_vjp_kernel(P, W, G, Perm, Sentinel, DP, DW,
                      H: tl.constexpr, K: tl.constexpr,
                      GS0: tl.constexpr, GS1: tl.constexpr,
                      NEED_DP: tl.constexpr, NEED_DW: tl.constexpr,
                      FP32_WEIGHT: tl.constexpr, BLOCK: tl.constexpr,
                      LANES: tl.constexpr,
                      num_routes=-1):
    row = tl.program_id(0).to(tl.int64)
    max_routes = tl.where(
        num_routes >= 0,
        num_routes + tl.zeros((), dtype=tl.int64),
        tl.num_programs(0).to(tl.int64),
    )
    col = tl.arange(0, BLOCK)
    raw_slot = tl.load(Perm + row).to(tl.int64)
    slot_valid = (raw_slot >= 0) & (raw_slot < max_routes)
    tl.device_assert(slot_valid, "gemma4 route_vjp: permutation slot out of bounds")
    slot = tl.where(slot_valid, raw_slot, 0)
    valid = (~tl.load(Sentinel + row)) & slot_valid
    g = tl.load(G + (slot // K) * GS0 + col * GS1, slot_valid & (col < H), 0).to(tl.float32)
    g = tl.where(valid, g, 0.)
    if NEED_DW:
        if FP32_WEIGHT:
            # Match ATen's contiguous FP32 sum: four accumulators per lane,
            # left-to-right combination, then descending lane shuffles.
            # A generic tl.sum perturbs router gradients enough to amplify
            # through many BF16 decoder layers despite tiny local error.
            lane = tl.arange(0, LANES)
            a0 = tl.full((LANES,), 0., tl.float32)
            a1 = tl.full((LANES,), 0., tl.float32)
            a2 = tl.full((LANES,), 0., tl.float32)
            a3 = tl.full((LANES,), 0., tl.float32)
            for i in range(triton.cdiv(H, 4 * LANES)):
                c = i * 4 * LANES + lane * 4
                a0 += _route_product(P, G, row, slot // K, c, valid, H, GS0, GS1)
                a1 += _route_product(P, G, row, slot // K, c + 1, valid, H, GS0, GS1)
                a2 += _route_product(P, G, row, slot // K, c + 2, valid, H, GS0, GS1)
                a3 += _route_product(P, G, row, slot // K, c + 3, valid, H, GS0, GS1)
            total = ((a0 + a1) + a2) + a3
            for bit in tl.static_range(8, -1, -1):
                offset = 1 << bit
                if offset < LANES:
                    total += tl.gather(total, lane ^ offset, 0)
            value = tl.sum(tl.where(lane == 0, total, 0.), 0)
        else:
            p = tl.load(P + row * H + col, col < H, 0).to(tl.float32)
            product = tl.where(valid, p * g, 0.)
            product = product.to(P.dtype.element_ty).to(tl.float32)
            value = tl.sum(product, 0)
        tl.store(DW + slot, value, mask=slot_valid)
    # All projection reads above must finish before its storage is overwritten.
    tl.debug_barrier()
    if NEED_DP:
        weight = tl.load(W + slot, mask=slot_valid, other=0.0).to(tl.float32)
        tl.store(DP + row * H + col, g * weight, col < H)


def _activation_into(gate, up, output):
    _gated_gelu_forward[(triton.cdiv(gate.numel(), 1024),)](
        gate, up, output, gate.numel(), BLOCK=1024,
        STRIDED=True, WIDTH=gate.shape[1], GATE_STRIDE=gate.stride(0),
        UP_STRIDE=up.stride(0), OUT_STRIDE=output.stride(0),
        num_warps=4, enable_fp_fusion=False,
    )


def _activation_vjp_inplace(gate, up, gradient):
    # Each element reads its original gate/up before writing those same
    # elements. This storage is freshly recomputed, never a saved tensor.
    _gated_gelu_backward[(triton.cdiv(gate.numel(), 1024),)](
        gate, up, gradient, gate, up, gate.numel(),
        NEED_GATE=True, NEED_UP=True, BLOCK=1024, STRIDED=True,
        WIDTH=gate.shape[1], GATE_STRIDE=gate.stride(0),
        UP_STRIDE=up.stride(0), GRAD_STRIDE=gradient.stride(0),
        DGATE_STRIDE=gate.stride(0), DUP_STRIDE=up.stride(0),
        num_warps=4, enable_fp_fusion=False,
    )


@torch.no_grad()
def gemma4_moe_route_vjp(saved, needs, grad_output, ids,
                        accumulators=(None, None), *, direct_accumulation=True):
    """One nonempty chunk, preserving saved ordered routes and Quack GEMMs.

    The optional FP32 accumulators implement an ascending chunk fold of BF16
    dW values. They are private scratch owned by the complete HF operator.
    """
    from quack.gemm_interface import gemm

    hidden, gate_up_weight, down_weight, weights = saved
    x = hidden.reshape(-1, hidden.shape[-1]).contiguous()
    if x.dtype != torch.bfloat16 or not x.is_cuda:
        raise ValueError("Gemma MoE VJP requires CUDA BF16 hidden states")
    from ...common.arch import is_sm100

    if not is_sm100(x.device):
        raise ValueError("Gemma MoE VJP requires B200/SM100")
    if not x.shape[0]:
        raise ValueError("empty chunks must be handled by the complete operator")
    with torch.cuda.device(x.device):
        w13, w2 = gate_up_weight.to(x.dtype), down_weight.to(x.dtype)
        flat_ids = ids.reshape(-1)
        expert_ids, order = torch.sort(flat_ids)
        rows = (order // ids.shape[-1]).int()
        counts = torch.histc(flat_ids.int(), bins=w13.shape[0], min=0, max=w13.shape[0] - 1)
        cu = torch.cat((torch.zeros(1, device=x.device, dtype=torch.int32),
                        counts.cumsum(0, dtype=torch.int32)))
        sentinel = (expert_ids < 0) | (expert_ids >= w13.shape[0])
        fc1 = gemm(x, w13.transpose(1, 2), cu_seqlens_m=cu, A_idx=rows, tuned=False)
        gate, up = fc1.chunk(2, dim=-1)
        intermediate = torch.empty(gate.shape, device=x.device, dtype=x.dtype)
        _activation_into(gate, up, intermediate)
        need_projection_gradient = any(needs[:3])
        projected = (gemm(intermediate, w2.transpose(1, 2), cu_seqlens_m=cu, tuned=False)
                     if needs[3] else None)
        weighted_dy = (projected if projected is not None else
                       torch.empty((order.numel(), x.shape[-1]), device=x.device, dtype=x.dtype)
                       ) if need_projection_gradient else None
        route_grad = torch.empty(weights.shape, device=weights.device, dtype=weights.dtype) if needs[3] else None
        dim0 = min(512, 1 << max(0, (x.shape[-1] // 4).bit_length() - 1))
        dim1 = min(512, 1 << (order.numel().bit_length() - 1))
        lanes = min(dim0, 512 // min(dim1, 512 // min(dim0, 32)))
        dy = grad_output.reshape_as(x)
        _route_vjp_kernel[(order.numel(),)](
            projected, weights.contiguous(), dy, order, sentinel,
            weighted_dy, route_grad, x.shape[-1], ids.shape[-1],
            dy.stride(0), dy.stride(1), need_projection_gradient, needs[3],
            weights.dtype == torch.float32, triton.next_power_of_2(x.shape[-1]),
            lanes, num_routes=order.numel(), enable_fp_fusion=False,
        )
        del projected
        gradients = [None, None, None, route_grad]
        if needs[2]:
            if accumulators[1] is not None and direct_accumulation:
                from ...common.moe.backward_weight import grouped_weight_gradient_add_
                grouped_weight_gradient_add_(weighted_dy, intermediate, cu, accumulators[1])
            else:
                gradients[2] = gemm(weighted_dy.T, intermediate, cu_seqlens_k=cu, tuned=False)
        del intermediate
        if needs[0] or needs[1]:
            dintermediate = gemm(weighted_dy, w2, cu_seqlens_m=cu, tuned=False)
            del weighted_dy
            _activation_vjp_inplace(gate, up, dintermediate)
            del gate, up, dintermediate
            if needs[1]:
                if accumulators[0] is not None and direct_accumulation:
                    from ...common.moe.backward_weight import grouped_weight_gradient_gather_add_
                    grouped_weight_gradient_gather_add_(fc1, x, rows, cu, accumulators[0])
                else:
                    gradients[1] = gemm(fc1.T, x[rows.long()], cu_seqlens_k=cu, tuned=False)
            if needs[0]:
                sorted_dx = gemm(fc1, w13, cu_seqlens_m=cu, tuned=False)
                slots = torch.empty_like(sorted_dx)
                slots[order] = sorted_dx
                gradients[0] = slots.view(x.shape[0], ids.shape[-1], x.shape[-1]).sum(1).view_as(hidden)
        for index, accumulator in zip((1, 2), accumulators, strict=True):
            if accumulator is not None and gradients[index] is not None:
                accumulator.add_(gradients[index])
                gradients[index] = None
        return tuple(None if g is None else g.to(t.dtype)
                     for g, t in zip(gradients, saved, strict=True))



