# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Shared Qwen3.5-35B-A3B projection arithmetic.

Both the rollout and HF frontends call this module with the checkpoint-defined
split Parameters.  The BF16 path dispatches ``N > 1`` shapes through the
calibrated 0-ULP SM100 Lean/QuACK/DeepGEMM schedules in
:mod:`.linear_sm100`; the scalar ``N == 1`` BF16 gate executes an AOT-cached
SM100 CuTe ``mma.sync.aligned.m16n8k16`` GEMV kernel (0-ULP bitwise identical
to ``_fixed_matmul`` with ``BLOCK_K=64``) and the FP32 router reduction uses
the fixed tiled Triton program.  Nothing in this module owns model Parameters
or engine state.
"""

from __future__ import annotations

from pathlib import Path
import threading
from typing import Any

import torch

from ..common.arch import is_sm100
from ..common.cute_aot_cache import load_or_compile_cute_aot
from ..common.linear.deep_gemm_loader import (
    DEFAULT_DEEP_GEMM_VERSION,
    make_deep_gemm_loader,
)
from ..common.linear.fixed_matmul import _fixed_matmul, _qwen35_fixed_matmul_kernel

QWEN35_DEEP_GEMM_VERSION = DEFAULT_DEEP_GEMM_VERSION
QWEN35_HIDDEN_SIZE = 2048
QWEN35_VOCAB_SIZE = 248320

# (N, K) rather than torch weight shape notation.  These are the instantiated
# official text graph's bias-free BF16 sites; adding a shape creates a new
# operator candidate and must be explicit.
QWEN35_BF16_LINEAR_SHAPES = {
    (12352, 2048): "isoexec_gdn_qkvzba",
    (8192, 2048): "gdn_qkv_or_attention_q_gate",
    (4096, 2048): "gdn_z",
    (32, 2048): "gdn_a_or_b",
    (512, 2048): "attention_k_or_v_or_shared_gate_up",
    (256, 2048): "moe_router_bf16",
    (2048, 4096): "gdn_or_attention_output",
    (2048, 512): "shared_expert_down",
    (1, 2048): "shared_expert_scalar_gate",
    (248320, 2048): "lm_head",
}

# (m_max_inclusive, (warps_per_cta, bm, bk, stages)) for N=1, K=2048 SM100 GEMV.
# Every entry executes sequential K=16 mma.sync.aligned.m16n8k16 BF16->FP32 accumulation
# and single cvt.rn.bf16.f32 rounding (exact 0-ULP vs _fixed_matmul BLOCK_K=64).
_N1_SM100_SCHEDULE: tuple[tuple[int, tuple[int, int, int, int]], ...] = (
    (512, (4, 8, 2048, 1)),
    (12288, (1, 8, 256, 4)),
    (1 << 60, (1, 8, 512, 2)),
)

_N1_COMPILE_LOCK = threading.Lock()
_N1_COMPILED_RUNNERS: dict[tuple[int, int, int, int, int], Any] = {}


def _select_n1_sm100_cfg(m: int) -> tuple[int, int, int, int]:
    for m_max, cfg in _N1_SM100_SCHEDULE:
        if m <= m_max:
            return cfg
    return _N1_SM100_SCHEDULE[-1][1]


def _build_n1_sm100_gemv_class() -> type:
    """Construct the SM100 0-ULP N=1 BF16 GEMV CuTe DSL kernel lazily."""
    import cutlass
    import cutlass.cute as cute

    from ..common.cute_ptx_math import (
        cvt_bf16_rn as _cvt_bf16_rn,
        ldmatrix_x2_sync as _ldmatrix_x2,
        ldmatrix_x4_sync as _ldmatrix_x4,
        mma_m16n8k16_bf16 as _mma_m16n8k16_bf16_f32,
        syncwarp as _syncwarp,
    )
    from ..common.cute_ptx_mem import (
        cp_async_ca_16 as _cp_async_ca_16,
        cp_async_cg_256 as _cp_async_cg_256,
        cp_async_commit as _cp_async_commit,
        cp_async_wait_group as _cp_async_wait_group,
        ld_shared_u32 as _ld_shared_u32,
    )

    class _N1Sm100Gemv:
        """W-resident SMEM + cp.async pipelined X + ldmatrix + mma.sync.m16n8k16 GEMV."""

        def __init__(
            self,
            warps_per_cta: int,
            bm: int,
            bk: int,
            stages: int,
            k_dim: int = QWEN35_HIDDEN_SIZE,
        ):
            self.warps_per_cta = warps_per_cta
            self.bm = bm
            self.half_m = bm == 8
            self.compute_warps = 1 if self.half_m else (bm // 16)
            self.threads_per_cta = warps_per_cta * 32
            self.bk = bk
            self.stages = stages
            self.k_dim = k_dim
            self.chunks_per_row = bk // 8
            self.x_stage_bytes = self.bm * bk * 2
            self.w_bytes = k_dim * 2
            self.total_smem_u8 = self.w_bytes + self.stages * self.x_stage_bytes
            self.smem_dtype = cutlass.Uint8

        @cute.jit
        def __call__(self, mX, mW, mY, stream):
            m = cute.size(mX, mode=[0])
            grid_x = cute.ceil_div(m, self.bm)

            @cute.struct
            class SharedStorage:
                smem_buf: cute.struct.Align[
                    cute.struct.MemRange[self.smem_dtype, self.total_smem_u8], 128
                ]

            self.shared_storage = SharedStorage
            self.kernel(mX, mW, mY, m).launch(
                grid=(grid_x, 1, 1),
                block=(self.threads_per_cta, 1, 1),
                stream=stream,
                use_pdl=True,
            )

        @cute.kernel
        def kernel(self, mX, mW, mY, m):
            tidx, _, _ = cute.arch.thread_idx()
            bidx, _, _ = cute.arch.block_idx()
            warp_id = tidx >> 5
            lane_id = tidx & 31
            group_id = lane_id >> 2
            tid = lane_id & 3

            smem = cutlass.utils.SmemAllocator()
            storage = smem.allocate(self.shared_storage)
            smem_base_u32 = cutlass.Uint32(storage.smem_buf.data_ptr().toint())
            w_smem_u32 = smem_base_u32
            x_smem_u32 = smem_base_u32 + cutlass.Uint32(self.w_bytes)

            x_gmem_base = mX.iterator.toint()
            w_gmem_base = mW.iterator.toint()
            row_stride_bytes = cutlass.Int64(self.k_dim * 2)
            cta_row_base = cutlass.Int64(bidx) * cutlass.Int64(self.bm)
            m64 = cutlass.Int64(m)
            full_tile = (cta_row_base + cutlass.Int64(self.bm)) <= m64
            x_cta_base = x_gmem_base + cta_row_base * row_stride_bytes

            cute.arch.griddepcontrol_wait()

            # Cooperatively load the full 4 KB weight vector once into SMEM (L1-cached across CTAs).
            w_chunks = self.k_dim // 8
            w_iters = (w_chunks + self.threads_per_cta - 1) // self.threads_per_cta
            w_exact = (w_chunks % self.threads_per_cta) == 0
            for c in cutlass.range_constexpr(w_iters):
                ci = tidx + c * self.threads_per_cta
                if cutlass.const_expr(w_exact) or (ci < w_chunks):
                    _cp_async_ca_16(
                        w_smem_u32 + cutlass.Uint32(ci * 16),
                        w_gmem_base + cutlass.Int64(ci * 16),
                    )

            n_k_tiles = self.k_dim // self.bk
            chunks_per_stage = self.bm * self.chunks_per_row
            iters_per_stage = (
                chunks_per_stage + self.threads_per_cta - 1
            ) // self.threads_per_cta
            stage_exact = (chunks_per_stage % self.threads_per_cta) == 0
            n_preload = min(self.stages - 1, n_k_tiles) if self.stages > 1 else 1

            def _issue_x_stage(stage_smem, k_byte_base):
                if full_tile:
                    for idx_it in cutlass.range_constexpr(iters_per_stage):
                        flat = tidx + idx_it * self.threads_per_cta
                        if cutlass.const_expr(stage_exact) or (flat < chunks_per_stage):
                            row_l = flat // self.chunks_per_row
                            col_c = flat % self.chunks_per_row
                            swiz_c = col_c ^ (row_l & 7)
                            dst = stage_smem + cutlass.Uint32(
                                (row_l * self.chunks_per_row + swiz_c) * 16
                            )
                            src = (
                                x_cta_base
                                + cutlass.Int64(row_l) * row_stride_bytes
                                + k_byte_base
                                + cutlass.Int64(col_c * 16)
                            )
                            _cp_async_cg_256(dst, src)
                else:
                    for idx_it in cutlass.range_constexpr(iters_per_stage):
                        flat = tidx + idx_it * self.threads_per_cta
                        if cutlass.const_expr(stage_exact) or (flat < chunks_per_stage):
                            row_l = flat // self.chunks_per_row
                            col_c = flat % self.chunks_per_row
                            g_row = cta_row_base + cutlass.Int64(row_l)
                            if g_row < m64:
                                swiz_c = col_c ^ (row_l & 7)
                                dst = stage_smem + cutlass.Uint32(
                                    (row_l * self.chunks_per_row + swiz_c) * 16
                                )
                                src = (
                                    x_gmem_base
                                    + g_row * row_stride_bytes
                                    + k_byte_base
                                    + cutlass.Int64(col_c * 16)
                                )
                                _cp_async_cg_256(dst, src)
                _cp_async_commit()

            for st in cutlass.range_constexpr(n_preload):
                _issue_x_stage(
                    x_smem_u32 + cutlass.Uint32(st * self.x_stage_bytes),
                    cutlass.Int64(st * self.bk * 2),
                )

            c0 = cutlass.Float32(0.0)
            c1 = cutlass.Float32(0.0)
            c2 = cutlass.Float32(0.0)
            c3 = cutlass.Float32(0.0)

            if cutlass.const_expr(self.half_m):
                ldm_row = lane_id & 7
                ldm_col_bit = (lane_id >> 3) & 1
                row_a0 = ldm_row
                warp_row0 = cutlass.Int32(0)
            else:
                ldm_row = lane_id & 15
                ldm_col_bit = (lane_id >> 4) & 1
                warp_row0 = warp_id * 16
                row_a0 = warp_row0 + ldm_row

            zero_u32 = cutlass.Uint32(0)
            k_steps_per_tile = self.bk // 16

            for kt in cutlass.range_constexpr(n_k_tiles):
                if cutlass.const_expr(self.stages > 1):
                    next_kt = kt + n_preload
                    if cutlass.const_expr(next_kt < n_k_tiles):
                        st_w = next_kt % self.stages
                        _issue_x_stage(
                            x_smem_u32 + cutlass.Uint32(st_w * self.x_stage_bytes),
                            cutlass.Int64(next_kt * self.bk * 2),
                        )
                    rem_inflight = n_preload if (next_kt < n_k_tiles) else (n_k_tiles - 1 - kt)
                    _cp_async_wait_group(rem_inflight)
                else:
                    _cp_async_wait_group(0)

                if cutlass.const_expr(self.warps_per_cta == 1):
                    _syncwarp()
                else:
                    cute.arch.barrier()

                st_r = kt % self.stages
                stage_smem_r = x_smem_u32 + cutlass.Uint32(st_r * self.x_stage_bytes)
                w_tile_base = w_smem_u32 + cutlass.Uint32(kt * self.bk * 2)

                if cutlass.const_expr(self.compute_warps == self.warps_per_cta) or (
                    warp_id < self.compute_warps
                ):
                    for ks in cutlass.range(k_steps_per_tile, unroll_full=True):
                        w_off0 = cutlass.Uint32(ks * 32 + tid * 4)
                        b0 = _ld_shared_u32(w_tile_base + w_off0)
                        b1 = _ld_shared_u32(w_tile_base + w_off0 + cutlass.Uint32(16))

                        c_chunk = ks * 2 + ldm_col_bit
                        swiz0 = c_chunk ^ (row_a0 & 7)
                        addr0 = stage_smem_r + cutlass.Uint32(
                            (row_a0 * self.chunks_per_row + swiz0) * 16
                        )
                        if cutlass.const_expr(self.half_m):
                            a0, a2 = _ldmatrix_x2(addr0)
                            c0, c1, c2, c3 = _mma_m16n8k16_bf16_f32(
                                a0, zero_u32, a2, zero_u32, b0, b1, c0, c1, c2, c3
                            )
                        else:
                            a0, a1, a2, a3 = _ldmatrix_x4(addr0)
                            c0, c1, c2, c3 = _mma_m16n8k16_bf16_f32(
                                a0, a1, a2, a3, b0, b1, c0, c1, c2, c3
                            )

                if cutlass.const_expr(self.stages > 1 and kt + 1 < n_k_tiles):
                    if cutlass.const_expr(self.warps_per_cta == 1):
                        _syncwarp()
                    else:
                        cute.arch.barrier()

            cute.arch.griddepcontrol_launch_dependents()

            if (
                cutlass.const_expr(self.compute_warps == self.warps_per_cta)
                or (warp_id < self.compute_warps)
            ) and (tid == 0):
                base0 = cta_row_base + cutlass.Int64(warp_row0)
                r0 = base0 + cutlass.Int64(group_id)
                if r0 < m64:
                    mY[r0, 0] = _cvt_bf16_rn(c0)
                if cutlass.const_expr(not self.half_m):
                    r1 = base0 + cutlass.Int64(group_id + 8)
                    if r1 < m64:
                        mY[r1, 0] = _cvt_bf16_rn(c2)

    return _N1Sm100Gemv


_N1_GEMV_CLS: type | None = None


def _get_n1_sm100_runner(
    warps_per_cta: int,
    bm: int,
    bk: int,
    stages: int,
    k_dim: int = QWEN35_HIDDEN_SIZE,
) -> Any:
    key = (warps_per_cta, bm, bk, stages, k_dim)
    runner = _N1_COMPILED_RUNNERS.get(key)
    if runner is not None:
        return runner
    with _N1_COMPILE_LOCK:
        runner = _N1_COMPILED_RUNNERS.get(key)
        if runner is not None:
            return runner

        def _build() -> Any:
            global _N1_GEMV_CLS
            import cutlass
            import cutlass.cute as cute
            from quack.compile_utils import make_fake_stream, make_fake_tensor

            if _N1_GEMV_CLS is None:
                _N1_GEMV_CLS = _build_n1_sm100_gemv_class()
            bf16 = cutlass.BFloat16
            m_sym = cute.sym_int()
            mX = make_fake_tensor(bf16, (m_sym, k_dim), divisibility=8, leading_dim=1)
            mW = make_fake_tensor(bf16, (1, k_dim), divisibility=8, leading_dim=1)
            mY = make_fake_tensor(bf16, (m_sym, 1), divisibility=1, leading_dim=1)
            obj = _N1_GEMV_CLS(
                warps_per_cta=warps_per_cta,
                bm=bm,
                bk=bk,
                stages=stages,
                k_dim=k_dim,
            )
            return cute.compile(
                obj, mX, mW, mY, make_fake_stream(), options="--enable-tvm-ffi"
            )

        common_dir = Path(__file__).resolve().parents[1] / "common"
        runner = load_or_compile_cute_aot(
            key_parts=("qwen35_sm100_n1_mma_gemv_v2", *key),
            source_files=(
                Path(__file__),
                common_dir / "cute_ptx_math.py",
                common_dir / "cute_ptx_mem.py",
            ),
            compile_options="--enable-tvm-ffi",
            cuda_arch="sm_100a",
            enable_tvm_ffi=True,
            build_fn=_build,
        )
        _N1_COMPILED_RUNNERS[key] = runner
        return runner


def _run_qwen35_n1_sm100(hidden_states: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    m, k = int(hidden_states.shape[0]), int(hidden_states.shape[1])
    output = torch.empty((m, 1), dtype=torch.bfloat16, device=hidden_states.device)
    if m == 0:
        return output
    torch.cuda.set_device(hidden_states.device)
    warps, bm, bk, stages = _select_n1_sm100_cfg(m)
    runner = _get_n1_sm100_runner(warps, bm, bk, stages, k)
    runner(hidden_states, weight, output)
    return output


_load_deep_gemm = make_deep_gemm_loader(
    required_version=QWEN35_DEEP_GEMM_VERSION,
    consumer_label="Qwen3.5 invariant projection",
    allow_vllm_vendored=False,
    require_bf16_gemm_nt=False,
    track_sys_modules=True,
)


def _validate_bf16_linear(hidden_states: torch.Tensor, weight: torch.Tensor) -> None:
    if hidden_states.ndim != 2 or weight.ndim != 2:
        raise RuntimeError("Qwen3.5 invariant projection requires 2D input and weight")
    if hidden_states.dtype is not torch.bfloat16 or weight.dtype is not torch.bfloat16:
        raise RuntimeError("Qwen3.5 invariant projection requires BF16 input and weight")
    if hidden_states.shape[1] != weight.shape[1]:
        raise RuntimeError("Qwen3.5 invariant projection K dimensions differ")
    if (weight.shape[0], weight.shape[1]) not in QWEN35_BF16_LINEAR_SHAPES:
        raise RuntimeError(
            "unsupported Qwen3.5 invariant projection shape "
            f"{tuple(weight.shape)}"
        )
    if not hidden_states.is_cuda or hidden_states.device != weight.device:
        raise RuntimeError("Qwen3.5 invariant projection requires one CUDA device")
    if not is_sm100(hidden_states.device):
        raise RuntimeError("Qwen3.5 invariant projection supports only B200/SM100")
    if not hidden_states.is_contiguous() or not weight.is_contiguous():
        raise RuntimeError("Qwen3.5 invariant projection requires contiguous tensors")


def qwen35_bf16_linear_forward(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    """Execute the common checkpoint-defined bias-free linear forward."""
    _validate_bf16_linear(hidden_states, weight)
    if weight.shape[0] == 1:
        return _run_qwen35_n1_sm100(hidden_states, weight)
    output = torch.empty(
        (hidden_states.shape[0], weight.shape[0]),
        dtype=torch.bfloat16,
        device=hidden_states.device,
    )
    from .linear_sm100 import run_qwen35_sm100_linear_into

    run_qwen35_sm100_linear_into(
        hidden_states,
        weight,
        output,
        load_deep_gemm_fn=_load_deep_gemm,
    )
    return output


def qwen35_router_linear_forward(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    """Fixed FP32 router GEMM used by both model frontends."""
    if hidden_states.ndim != 2 or tuple(weight.shape) != (256, 2048):
        raise RuntimeError("Qwen3.5 router requires input [M,2048], weight [256,2048]")
    if hidden_states.dtype is not torch.bfloat16 or weight.dtype not in (
        torch.bfloat16,
        torch.float32,
    ):
        raise RuntimeError(
            "Qwen3.5 router requires BF16 activations and a BF16 checkpoint "
            "weight or its exact FP32 expansion"
        )
    if not hidden_states.is_cuda or hidden_states.device != weight.device:
        raise RuntimeError("Qwen3.5 router requires one CUDA device")
    x = hidden_states.float().contiguous()
    w = weight if weight.dtype is torch.float32 else weight.float().contiguous()
    if not w.is_contiguous():
        raise RuntimeError("Qwen3.5 FP32 router weight cache must be contiguous")
    return _fixed_matmul(x, w, output_dtype=torch.float32)


def qwen35_linear_reference(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    return torch.nn.functional.linear(hidden_states, weight)


__all__ = [
    "QWEN35_BF16_LINEAR_SHAPES",
    "QWEN35_DEEP_GEMM_VERSION",
    "qwen35_bf16_linear_forward",
    "qwen35_linear_reference",
    "qwen35_router_linear_forward",
]
