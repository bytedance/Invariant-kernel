# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Deterministic Gemma 4 router backward and scale-gradient reduction kernels.

On B200/SM100, ``gemma4_stable_router_backward`` fuses the top-8 selected
softmax backward, coalesced ``[M, 128]`` ``grad_logits`` scatter-store, and
deterministic FP64 ``per_expert_scale`` gradient accumulation (preserving the
exact per-route ``per_expert_scale.dtype`` rounding boundary and single-rounded
FP64-to-BF16 output cast) into 1–2 AOT-cached CuTe DSL launches with zero
``[M, 8]`` intermediate allocations.

Off-SM100 CUDA (and standalone ``stable_router_scale_gradient`` callers) keep
the fixed-tree compensated FP32 Triton reduction with 64-bit addressing.
"""

from functools import cache
from pathlib import Path
from typing import Any

import torch
import triton
import triton.language as tl

from ...common.arch import is_sm100, sm_count
from ...common.cute_aot_cache import load_or_compile_cute_aot

_GEMMA4_ROUTER_NUM_EXPERTS = 128
_GEMMA4_ROUTER_TOP_K = 8
_ENTRIES_PER_PARTIAL = 1024
_EXPERTS_PER_PROGRAM = 4
_SM100_BWD_NUM_WARPS = 8
_SM100_BWD_ROWS_PER_TILE = _SM100_BWD_NUM_WARPS * 4  # 32 rows / CTA tile


@triton.jit
def _compensated_add(left_hi, left_lo, right_hi, right_lo):
    total = left_hi + right_hi
    recovered_right = total - left_hi
    error = (left_hi - (total - recovered_right)) + (right_hi - recovered_right)
    error = error + (left_lo + right_lo)
    high = total + error
    recovered_error = high - total
    low = (total - (high - recovered_error)) + (error - recovered_error)
    return high, low


@triton.jit
def _router_scale_partials(
    Source,
    Indices,
    Partials,
    entries,
    groups,
    EXPERTS: tl.constexpr,
    BLOCK_ENTRIES: tl.constexpr,
    BLOCK_EXPERTS: tl.constexpr,
):
    group = tl.program_id(0).to(tl.int64)
    experts = tl.program_id(1).to(tl.int64) * BLOCK_EXPERTS + tl.arange(0, BLOCK_EXPERTS).to(tl.int64)
    offsets = group * BLOCK_ENTRIES + tl.arange(0, BLOCK_ENTRIES).to(tl.int64)
    valid = offsets < entries
    index = tl.load(Indices + offsets, valid, other=-1)
    source = tl.load(Source + offsets, valid, other=0).to(tl.float32)
    values = tl.where(index[None, :] == experts[:, None], source[None, :], 0.0)
    high, low = tl.reduce(
        (values, tl.full((BLOCK_EXPERTS, BLOCK_ENTRIES), 0, tl.float32)),
        axis=1,
        combine_fn=_compensated_add,
    )
    out_off = (experts * groups.to(tl.int64) + group) * 2
    tl.store(Partials + out_off, high, experts < EXPERTS)
    tl.store(Partials + out_off + 1, low, experts < EXPERTS)


@triton.jit
def _router_scale_finalize(
    Partials,
    Output,
    groups,
    BLOCK_GROUPS: tl.constexpr,
):
    expert = tl.program_id(0).to(tl.int64)
    offsets = tl.arange(0, BLOCK_GROUPS).to(tl.int64)
    in_off = (expert * groups.to(tl.int64) + offsets) * 2
    high = tl.load(Partials + in_off, offsets < groups, other=0)
    low = tl.load(Partials + in_off + 1, offsets < groups, other=0)
    high, low = tl.reduce((high, low), axis=0, combine_fn=_compensated_add)
    tl.store(Output + expert, high + low)


def stable_router_scale_gradient(
    source: torch.Tensor,
    expert_ids: torch.Tensor,
    num_experts: int,
    *,
    return_fp32: bool = False,
) -> torch.Tensor:
    """Sum fixed rounded operands deterministically on one CUDA device.

    ``return_fp32`` exposes the pre-output-cast accumulator for qualification;
    the training path returns the original source dtype. The routing provider
    owns the contract that every expert id is in ``[0, num_experts)``.
    """
    if not source.is_cuda or not expert_ids.is_cuda:
        raise ValueError("stable router reduction requires CUDA tensors")
    if source.device != expert_ids.device or source.shape != expert_ids.shape:
        raise ValueError("router source and expert ids must have matching device and shape")
    if source.dtype not in (torch.bfloat16, torch.float32):
        raise TypeError("router source must be BF16 or FP32")
    if expert_ids.dtype not in (torch.int32, torch.int64):
        raise TypeError("router expert ids must be int32 or int64")
    if num_experts != _GEMMA4_ROUTER_NUM_EXPERTS:
        raise ValueError("stable Gemma 4 router reduction requires 128 experts")

    source = source.contiguous().view(-1)
    expert_ids = expert_ids.contiguous().view(-1)
    dtype = torch.float32 if return_fp32 else source.dtype
    output = torch.empty((num_experts,), device=source.device, dtype=dtype)
    entries = source.numel()
    if entries == 0:
        return output.zero_()
    groups = triton.cdiv(entries, _ENTRIES_PER_PARTIAL)
    partials = torch.empty((num_experts, groups, 2), device=source.device, dtype=torch.float32)
    with torch.cuda.device(source.device):
        _router_scale_partials[(groups, triton.cdiv(num_experts, _EXPERTS_PER_PROGRAM))](
            source,
            expert_ids,
            partials,
            entries,
            groups,
            num_experts,
            _ENTRIES_PER_PARTIAL,
            _EXPERTS_PER_PROGRAM,
            num_warps=4,
            enable_fp_fusion=False,
        )
        _router_scale_finalize[(num_experts,)](
            partials,
            output,
            groups,
            triton.next_power_of_2(groups),
            num_warps=4,
            enable_fp_fusion=False,
        )
    return output


@cache
def _compile_sm100_router_bwd_kernels(scale_is_bf16: bool) -> tuple[Any, Any, Any]:
    """Compile (or AOT-load) SM100 fused Gemma 4 router backward kernels."""
    import cutlass
    import cutlass.cute as cute
    from cutlass import BFloat16, Float32, Float64, Int32, Int64, const_expr
    from cutlass._mlir.dialects import llvm
    from cutlass.cutlass_dsl import dsl_user_op
    from quack.compile_utils import make_fake_tensor

    from ...common import cute_ptx_math as _ptx_mod
    from ...common import cute_ptx_mem as _ptx_mem
    from ...common.cute_ptx_math import (
        bar_warp_sync as _bar_warp_sync,
        div_full,
        ex2_noftz,
        round_bf16_f32 as _round_f32_to_bf16_as_f32,
        shfl_bfly_f32 as _shfl_bfly_f32,
    )
    from ...common.cute_ptx_mem import (
        ld_global_f32 as _ld_global_f32,
        ld_global_s32 as _ld_global_i32,
        st_global_v4_f32 as _st_global_v4_f32,
    )

    @dsl_user_op
    def _match_any_sync_u32(val, mask, *, loc=None, ip=None):
        return Int32(
            llvm.inline_asm(
                Int32.mlir_type,
                [
                    Int32(val).ir_value(loc=loc, ip=ip),
                    Int32(mask).ir_value(loc=loc, ip=ip),
                ],
                "match.any.sync.b32 $0, $1, $2;",
                "=r,r,r",
                has_side_effects=False,
            )
        )

    @dsl_user_op
    def _vote_all_sync_i32(pred_i32, mask, *, loc=None, ip=None):
        return Int32(
            llvm.inline_asm(
                Int32.mlir_type,
                [
                    Int32(pred_i32).ir_value(loc=loc, ip=ip),
                    Int32(mask).ir_value(loc=loc, ip=ip),
                ],
                "{ .reg .pred p, q; setp.ne.s32 p, $1, 0; vote.sync.all.pred q, p, $2; selp.s32 $0, 1, 0, q; }",
                "=r,r,r",
                has_side_effects=False,
            )
        )

    @dsl_user_op
    def _f64_to_bf16_rn(val, *, loc=None, ip=None):
        # Exact single-rounded FP64 -> BF16 via round-to-odd FP32 intermediate.
        return BFloat16(
            llvm.inline_asm(
                BFloat16.mlir_type,
                [Float64(val).ir_value(loc=loc, ip=ip)],
                """{
                    .reg .f32 f;
                    .reg .f64 d_back;
                    .reg .pred p_ne;
                    .reg .u32 u, u_odd;
                    cvt.rz.f32.f64 f, $1;
                    cvt.f64.f32 d_back, f;
                    setp.ne.f64 p_ne, $1, d_back;
                    mov.b32 u, f;
                    or.b32 u_odd, u, 1;
                    selp.u32 u, u_odd, u, p_ne;
                    mov.b32 f, u;
                    cvt.rn.bf16.f32 $0, f;
                }""",
                "=h,d",
                has_side_effects=False,
            )
        )

    class _Gemma4RouterBwdStage1:
        def __init__(self, single_cta: bool) -> None:
            self.scale_is_bf16 = scale_is_bf16
            self.single_cta = single_cta
            self.num_warps = _SM100_BWD_NUM_WARPS
            self.num_threads = self.num_warps * 32
            self.num_subwarps = _SM100_BWD_ROWS_PER_TILE
            self.use_pdl = not single_cta

        @cute.jit
        def __call__(
            self,
            mLogits: cute.Tensor,
            mScale: cute.Tensor,
            mIds: cute.Tensor,
            mGradW: cute.Tensor,
            mGradLogits: cute.Tensor,
            mOut: cute.Tensor,
            stream,
        ):
            grid_x = Int32(1) if const_expr(self.single_cta) else Int32(mOut.shape[0])
            self.kernel(mLogits, mScale, mIds, mGradW, mGradLogits, mOut, grid_x).launch(
                grid=[grid_x, 1, 1],
                block=[self.num_threads, 1, 1],
                stream=stream,
                use_pdl=self.use_pdl,
            )

        @cute.kernel
        def kernel(
            self,
            mLogits: cute.Tensor,
            mScale: cute.Tensor,
            mIds: cute.Tensor,
            mGradW: cute.Tensor,
            mGradLogits: cute.Tensor,
            mOut: cute.Tensor,
            grid_x: Int32,
        ):
            tidx, _, _ = cute.arch.thread_idx()
            bidx, _, _ = cute.arch.block_idx()

            warp_id = tidx >> 5
            lane_id = tidx & 31
            sub_in_warp = lane_id >> 3
            slot = lane_id & 7
            sub_id = tidx >> 3

            M = Int64(mLogits.shape[0])
            num_subwarps: cutlass.Constexpr = self.num_subwarps
            half_rows: cutlass.Constexpr = num_subwarps // 2
            scale_stride: cutlass.Constexpr = 130  # +2 pad avoids 32-way bank conflicts, 16B aligned

            s_scale_in = cute.make_tensor(
                cute.arch.alloc_smem(Float32, 128, alignment=16),
                cute.make_layout((128,)),
            )
            s_dx = cute.make_tensor(
                cute.arch.alloc_smem(Float32, num_subwarps * 128, alignment=16),
                cute.make_layout((num_subwarps, 128), stride=(128, 1)),
            )
            s_dscale = cute.make_tensor(
                cute.arch.alloc_smem(Float64, num_subwarps * scale_stride, alignment=16),
                cute.make_layout((num_subwarps, scale_stride), stride=(scale_stride, 1)),
            )
            s_half = cute.make_tensor(
                cute.arch.alloc_smem(Float64, 128, alignment=16),
                cute.make_layout((128,)),
            )

            if tidx < 128:
                s_scale_in[tidx] = Float32(mScale[tidx])
            col_e = tidx & 127
            row_off = (tidx >> 7) * half_rows
            for r in cutlass.range_constexpr(half_rows):
                s_dx[row_off + r, col_e] = Float32(0.0)
                s_dscale[row_off + r, col_e] = Float64(0.0)
            cute.arch.barrier()

            logits_base = Int64(mLogits.iterator.toint())
            ids_base = Int64(mIds.iterator.toint())
            gw_base = Int64(mGradW.iterator.toint())
            gl_base = Int64(mGradLogits.iterator.toint())

            sub_mask = Int32(0xFF) << (sub_in_warp * Int32(8))
            my_bit = Int32(1) << lane_id

            tile_rows = Int64(num_subwarps)
            stride_rows = Int64(grid_x) * tile_rows
            tile_start = Int64(bidx) * tile_rows
            warp_row_off = Int64(warp_id * 4)
            LOG2E = Float32(1.4426950408889634)

            while tile_start < M:
                row = tile_start + Int64(sub_id)
                valid = row < M

                eid = Int32(0)
                dw = Float32(0.0)
                x = Float32(0.0)
                sc = Float32(0.0)
                if valid:
                    elem_off = row * Int64(8) + Int64(slot)
                    eid = _ld_global_i32(ids_base + elem_off * Int64(4))
                    dw = _ld_global_f32(gw_base + elem_off * Int64(4))
                    x = _ld_global_f32(logits_base + (row * Int64(128) + Int64(eid)) * Int64(4))
                    sc = s_scale_in[eid]

                # Unconditional warp-uniform 8-lane sub-warp reductions (XOR 4, 2, 1 never cross 8-lane groups).
                m_val = x
                t = _shfl_bfly_f32(m_val, 4)
                m_val = t if t > m_val else m_val
                t = _shfl_bfly_f32(m_val, 2)
                m_val = t if t > m_val else m_val
                t = _shfl_bfly_f32(m_val, 1)
                m_val = t if t > m_val else m_val

                ex = ex2_noftz((x - m_val) * LOG2E)
                se = ex
                se = se + _shfl_bfly_f32(se, 4)
                se = se + _shfl_bfly_f32(se, 2)
                se = se + _shfl_bfly_f32(se, 1)

                p = div_full(ex, se)
                gwp = dw * sc

                corr = gwp * p
                corr = corr + _shfl_bfly_f32(corr, 4)
                corr = corr + _shfl_bfly_f32(corr, 2)
                corr = corr + _shfl_bfly_f32(corr, 1)
                dx = p * (gwp - corr)

                src_f32 = dw * p
                if const_expr(self.scale_is_bf16):
                    src_f32 = _round_f32_to_bf16_as_f32(src_f32)
                src_f64 = Float64(src_f32)

                # All 8 lanes of each sub-warp share the exact same `valid` and `all_unique`.
                if valid:
                    same = _match_any_sync_u32(eid, sub_mask)
                    is_unique_i32 = Int32(1) if same == my_bit else Int32(0)
                    all_unique = _vote_all_sync_i32(is_unique_i32, sub_mask)
                    if all_unique != Int32(0):
                        s_dx[sub_id, eid] = dx
                        s_dscale[sub_id, eid] = s_dscale[sub_id, eid] + src_f64
                    else:
                        for k in cutlass.range_constexpr(8):
                            if slot == k:
                                s_dx[sub_id, eid] = s_dx[sub_id, eid] + dx
                                s_dscale[sub_id, eid] = s_dscale[sub_id, eid] + src_f64
                            _bar_warp_sync(sub_mask)

                cute.arch.sync_warp()

                col4 = lane_id * Int32(4)
                w_sub0 = warp_id * Int32(4)
                for s in cutlass.range_constexpr(4):
                    r_out = tile_start + warp_row_off + Int64(s)
                    if r_out < M:
                        r_sm = w_sub0 + Int32(s)
                        v0 = s_dx[r_sm, col4]
                        v1 = s_dx[r_sm, col4 + Int32(1)]
                        v2 = s_dx[r_sm, col4 + Int32(2)]
                        v3 = s_dx[r_sm, col4 + Int32(3)]
                        out_addr = gl_base + (r_out * Int64(128) + Int64(col4)) * Int64(4)
                        _st_global_v4_f32(out_addr, v0, v1, v2, v3)

                cute.arch.sync_warp()
                if valid:
                    s_dx[sub_id, eid] = Float32(0.0)
                cute.arch.sync_warp()

                tile_start = tile_start + stride_rows

            cute.arch.barrier()

            if tidx >= 128:
                e = tidx - Int32(128)
                acc_hi = Float64(0.0)
                for sw in cutlass.range_constexpr(half_rows, num_subwarps):
                    acc_hi = acc_hi + s_dscale[sw, e]
                s_half[e] = acc_hi
            cute.arch.barrier()

            if tidx < 128:
                acc = Float64(0.0)
                for sw in cutlass.range_constexpr(half_rows):
                    acc = acc + s_dscale[sw, tidx]
                acc = acc + s_half[tidx]
                if const_expr(self.single_cta):
                    if const_expr(self.scale_is_bf16):
                        mOut[tidx] = _f64_to_bf16_rn(acc)
                    else:
                        mOut[tidx] = Float32(acc)
                else:
                    mOut[bidx, tidx] = acc

            if const_expr(self.use_pdl):
                cute.arch.griddepcontrol_launch_dependents()

    class _Gemma4RouterBwdStage2:
        def __init__(self) -> None:
            self.scale_is_bf16 = scale_is_bf16

        @cute.jit
        def __call__(self, mPartials: cute.Tensor, mGradScale: cute.Tensor, stream):
            self.kernel(mPartials, mGradScale).launch(
                grid=[4, 1, 1],
                block=[256, 1, 1],
                stream=stream,
                use_pdl=True,
            )

        @cute.kernel
        def kernel(self, mPartials: cute.Tensor, mGradScale: cute.Tensor):
            tidx, _, _ = cute.arch.thread_idx()
            bidx, _, _ = cute.arch.block_idx()
            warp_id = tidx >> 5
            lane_id = tidx & 31
            expert = bidx * Int32(32) + lane_id

            s_red = cute.make_tensor(
                cute.arch.alloc_smem(Float64, 8 * 32, alignment=16),
                cute.make_layout((8, 32), stride=(32, 1)),
            )
            cute.arch.griddepcontrol_wait()

            G = mPartials.shape[0]
            acc = Float64(0.0)
            g = warp_id
            while g < G:
                acc = acc + mPartials[g, expert]
                g = g + Int32(8)
            s_red[warp_id, lane_id] = acc
            cute.arch.barrier()

            if warp_id == Int32(0):
                total = Float64(0.0)
                for w in cutlass.range_constexpr(8):
                    total = total + s_red[w, lane_id]
                if const_expr(self.scale_is_bf16):
                    mGradScale[expert] = _f64_to_bf16_rn(total)
                else:
                    mGradScale[expert] = Float32(total)

    sdtype = BFloat16 if scale_is_bf16 else Float32
    src_files = (Path(__file__), Path(_ptx_mod.__file__), Path(_ptx_mem.__file__))

    def _build_single() -> Any:
        m_sym = cute.sym_int()
        return cute.compile(
            _Gemma4RouterBwdStage1(single_cta=True),
            make_fake_tensor(Float32, (m_sym, _GEMMA4_ROUTER_NUM_EXPERTS), divisibility=4),
            make_fake_tensor(sdtype, (_GEMMA4_ROUTER_NUM_EXPERTS,), divisibility=1),
            make_fake_tensor(Int32, (m_sym, _GEMMA4_ROUTER_TOP_K), divisibility=4),
            make_fake_tensor(Float32, (m_sym, _GEMMA4_ROUTER_TOP_K), divisibility=4),
            make_fake_tensor(Float32, (m_sym, _GEMMA4_ROUTER_NUM_EXPERTS), divisibility=4),
            make_fake_tensor(sdtype, (_GEMMA4_ROUTER_NUM_EXPERTS,), divisibility=1),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )

    def _build_stage1() -> Any:
        m_sym = cute.sym_int()
        g_sym = cute.sym_int()
        return cute.compile(
            _Gemma4RouterBwdStage1(single_cta=False),
            make_fake_tensor(Float32, (m_sym, _GEMMA4_ROUTER_NUM_EXPERTS), divisibility=4),
            make_fake_tensor(sdtype, (_GEMMA4_ROUTER_NUM_EXPERTS,), divisibility=1),
            make_fake_tensor(Int32, (m_sym, _GEMMA4_ROUTER_TOP_K), divisibility=4),
            make_fake_tensor(Float32, (m_sym, _GEMMA4_ROUTER_TOP_K), divisibility=4),
            make_fake_tensor(Float32, (m_sym, _GEMMA4_ROUTER_NUM_EXPERTS), divisibility=4),
            make_fake_tensor(Float64, (g_sym, _GEMMA4_ROUTER_NUM_EXPERTS), divisibility=2),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )

    def _build_stage2() -> Any:
        g_sym = cute.sym_int()
        return cute.compile(
            _Gemma4RouterBwdStage2(),
            make_fake_tensor(Float64, (g_sym, _GEMMA4_ROUTER_NUM_EXPERTS), divisibility=2),
            make_fake_tensor(sdtype, (_GEMMA4_ROUTER_NUM_EXPERTS,), divisibility=1),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )

    k_single = load_or_compile_cute_aot(
        key_parts=("gemma4_router_bwd_sm100_single", scale_is_bf16, _SM100_BWD_NUM_WARPS),
        source_files=src_files,
        compile_options="--enable-tvm-ffi",
        cuda_arch="sm_100a",
        enable_tvm_ffi=True,
        build_fn=_build_single,
    )
    k_stage1 = load_or_compile_cute_aot(
        key_parts=("gemma4_router_bwd_sm100_stage1", scale_is_bf16, _SM100_BWD_NUM_WARPS),
        source_files=src_files,
        compile_options="--enable-tvm-ffi",
        cuda_arch="sm_100a",
        enable_tvm_ffi=True,
        build_fn=_build_stage1,
    )
    k_stage2 = load_or_compile_cute_aot(
        key_parts=("gemma4_router_bwd_sm100_stage2", scale_is_bf16),
        source_files=src_files,
        compile_options="--enable-tvm-ffi",
        cuda_arch="sm_100a",
        enable_tvm_ffi=True,
        build_fn=_build_stage2,
    )
    return k_single, k_stage1, k_stage2


def gemma4_stable_router_backward(
    router_logits: torch.Tensor,
    per_expert_scale: torch.Tensor,
    ids: torch.Tensor,
    grad_weights: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused deterministic SM100 backward for Gemma 4 top-8 routing + scale."""
    if not (router_logits.is_cuda and per_expert_scale.is_cuda and ids.is_cuda and grad_weights.is_cuda):
        raise ValueError("gemma4_stable_router_backward requires CUDA tensors")
    device = router_logits.device
    if not is_sm100(device):
        raise RuntimeError("gemma4_stable_router_backward supports only B200/SM100")
    if (
        per_expert_scale.device != device
        or ids.device != device
        or grad_weights.device != device
    ):
        raise ValueError("all router backward tensors must share one CUDA device")
    if router_logits.ndim != 2 or router_logits.shape[1] != _GEMMA4_ROUTER_NUM_EXPERTS:
        raise ValueError(
            f"router_logits must have shape [M, 128], got {tuple(router_logits.shape)}"
        )
    if router_logits.dtype is not torch.float32:
        raise TypeError("router_logits must be FP32")
    if tuple(per_expert_scale.shape) != (_GEMMA4_ROUTER_NUM_EXPERTS,):
        raise ValueError("per_expert_scale must have shape [128]")
    if per_expert_scale.dtype not in (torch.bfloat16, torch.float32):
        raise TypeError("per_expert_scale must be BF16 or FP32")
    m_rows = router_logits.shape[0]
    if tuple(ids.shape) != (m_rows, _GEMMA4_ROUTER_TOP_K):
        raise ValueError(f"ids must have shape [{m_rows}, 8], got {tuple(ids.shape)}")
    if ids.dtype not in (torch.int32, torch.int64):
        raise TypeError("ids must be int32 or int64")
    if tuple(grad_weights.shape) != (m_rows, _GEMMA4_ROUTER_TOP_K):
        raise ValueError(
            f"grad_weights must have shape [{m_rows}, 8], got {tuple(grad_weights.shape)}"
        )

    logits_c = router_logits.contiguous()
    scale_c = per_expert_scale.contiguous()
    grad_logits = torch.empty_like(logits_c)
    grad_scale = torch.empty_like(scale_c)
    if m_rows == 0:
        grad_scale.zero_()
        return grad_logits, grad_scale

    ids_c = ids.to(torch.int32).contiguous() if ids.dtype is not torch.int32 else ids.contiguous()
    gw_c = grad_weights.float().contiguous() if grad_weights.dtype is not torch.float32 else grad_weights.contiguous()

    k_single, k_stage1, k_stage2 = _compile_sm100_router_bwd_kernels(
        scale_c.dtype is torch.bfloat16
    )
    tiles = (m_rows + _SM100_BWD_ROWS_PER_TILE - 1) // _SM100_BWD_ROWS_PER_TILE
    with torch.cuda.device(device):
        if tiles <= 2:
            k_single(logits_c, scale_c, ids_c, gw_c, grad_logits, grad_scale)
        else:
            sms = max(1, sm_count(device))
            max_ctas = (2 * sms) if m_rows <= 32768 else (3 * sms)
            grid_x = min(tiles, max_ctas)
            partials = torch.empty(
                (grid_x, _GEMMA4_ROUTER_NUM_EXPERTS),
                device=device,
                dtype=torch.float64,
            )
            k_stage1(logits_c, scale_c, ids_c, gw_c, grad_logits, partials)
            k_stage2(partials, grad_scale)
    return grad_logits, grad_scale


__all__ = ["gemma4_stable_router_backward", "stable_router_scale_gradient"]
