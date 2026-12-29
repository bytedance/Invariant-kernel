# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""SM100 grouped dW: round each chunk to BF16, add directly to FP32.

The pinned Quack (``quack-kernels==0.6.5``) owns the physical GEMM schedule.
This module overrides only its register epilogue and adapts the recorded 0.5
interface to the pinned batch-first tensors, tuple epilogue result and two
trailing scale operands.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import torch
import cutlass.cute as cute
from cutlass import BFloat16, Float32

from quack.cache import jit_cache
from quack.cute_dsl_utils import get_device_capacity, get_max_active_clusters
from quack.gemm_default_epi import GemmDefaultSm100
from quack.gemm_tvm_ffi_utils import (
    compile_gemm_kernel, make_fake_gemm_tensors, make_fake_scheduler_args,
    make_fake_varlen_args, make_scheduler_args, make_varlen_args,
)


_SOURCE_KEY = (__name__, hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


class _RoundedChunkAccumulator(GemmDefaultSm100):
    @cute.jit
    def epi_visit_subtile(self, params, epi_loop_tensors,
                         tRS_rD: cute.Tensor, tRS_rC: cute.Tensor):
        chunk = tRS_rD.load().to(BFloat16).to(Float32)
        tRS_rD.store(chunk + tRS_rC.load())
        return ()


class _RoundedFirstChunkWriter(GemmDefaultSm100):
    @cute.jit
    def epi_visit_subtile(self, params, epi_loop_tensors,
                         tRS_rD: cute.Tensor, tRS_rC: cute.Tensor):
        tRS_rD.store(tRS_rD.load().to(BFloat16).to(Float32))
        return ()


@jit_cache
def _compile_weight_gradient(
    source_key, capacity, gathered, tile, cluster,
    is_dynamic_persistent, use_tma_gather, out_major, concat_layout, overwrite,
):
    epilogue_cls = _RoundedFirstChunkWriter if overwrite else _RoundedChunkAccumulator
    mA, mB, mD, mC, m, n, k, l = make_fake_gemm_tensors(
        BFloat16, BFloat16, Float32, Float32, "m", "n",
        out_major, out_major, varlen_k=True, gather_A=gathered,
    )
    return compile_gemm_kernel(
        epilogue_cls, BFloat16, tile, cluster, tile == (256, 256), True,
        gathered, is_dynamic_persistent, capacity, mA, mB, mD,
        None if overwrite else mC,
        epilogue_cls.EpilogueArguments(),
        make_fake_scheduler_args(is_dynamic_persistent, False, l),
        make_fake_varlen_args(False, True, gathered, k),
        use_tma_gather=use_tma_gather,
        concat_layout=concat_layout,
    )


def _select_weight_tile(m_dim, n_dim, gathered, use_tma_gather):
    if m_dim >= 256 and n_dim >= 256:
        tile = (256, 256)
        cluster = (2, 1, 1)
        tma_gather = bool(use_tma_gather) if gathered else False
    else:
        tile = (128, 256)
        cluster = (1, 1, 1)
        tma_gather = False
    return tile, cluster, True, tma_gather


def _validate_aligned_bf16(tensor):
    if tensor.dtype != torch.bfloat16:
        raise ValueError("grouped MoE dW operands must be BF16")
    if tensor.stride(-1) != 1 or tensor.stride(0) % 8 or tensor.data_ptr() % 16:
        raise ValueError("grouped MoE dW requires aligned contiguous input rows")


def _launch_weight_gemm(
    a_rows, b_rows, offsets, accumulator, token_indices,
    *, transpose_out, concat_layout=None, overwrite=False, use_tma_gather=False,
):
    _validate_aligned_bf16(a_rows)
    _validate_aligned_bf16(b_rows)
    if accumulator.dtype != torch.float32:
        raise ValueError("grouped MoE dW accumulator must be FP32")
    if any(t.device != a_rows.device for t in (b_rows, offsets, accumulator)):
        raise ValueError("grouped MoE dW tensors must share a CUDA device")
    if not a_rows.is_cuda or get_device_capacity(a_rows.device) not in ((10, 0), (10, 3)):
        raise ValueError("grouped MoE dW requires Blackwell SM100/SM103 (B200/GB300)")
    gathered = token_indices is not None
    with torch.cuda.device(a_rows.device):
        a = a_rows.T
        b = b_rows.T
        out = accumulator.transpose(-2, -1) if transpose_out else accumulator
        out_major = "m" if transpose_out else "n"
        tile, cluster, is_dyn, tma_gather = _select_weight_tile(
            a.shape[0], b.shape[0], gathered, use_tma_gather,
        )
        capacity = get_device_capacity(a_rows.device)
        effective_concat = concat_layout
        if concat_layout and "out" in concat_layout:
            if overwrite:
                effective_concat = tuple(k for k in concat_layout if k != "C") or None
            elif "C" not in concat_layout:
                effective_concat = tuple(sorted((*concat_layout, "C")))
        compiled = _compile_weight_gradient(
            _SOURCE_KEY, capacity, gathered, tile, cluster,
            is_dyn, tma_gather, out_major, effective_concat, bool(overwrite),
        )
        scheduler = make_scheduler_args(
            get_max_active_clusters(cluster[0] * cluster[1], device_capacity=capacity),
            8,
            None,
        )
        varlen = make_varlen_args(None, offsets, token_indices)
        epilogue_cls = _RoundedFirstChunkWriter if overwrite else _RoundedChunkAccumulator
        compiled(
            a, b, out, None if overwrite else out,
            epilogue_cls.EpilogueArguments(add_to_output=None, rounding_mode=None),
            scheduler, varlen, None, None,
        )
    return accumulator


def grouped_weight_gradient_add_(
    gradient, inputs, offsets_with_zero, accumulator, *, overwrite=False,
):
    """Add grouped BF16(gradient.T @ inputs) to an existing FP32 tensor."""
    return _launch_weight_gemm(
        gradient, inputs, offsets_with_zero, accumulator, None,
        transpose_out=False, overwrite=overwrite, use_tma_gather=False,
    )


def grouped_weight_gradient_gather_add_(
    gradient, hidden, token_indices, offsets_with_zero, accumulator,
    *, concat_layout=None, overwrite=False, use_tma_gather=False,
):
    """Gather hidden rows within GEMM without materializing route-expanded x."""
    return _launch_weight_gemm(
        hidden, gradient, offsets_with_zero, accumulator, token_indices,
        transpose_out=True, concat_layout=concat_layout,
        overwrite=overwrite, use_tma_gather=use_tma_gather,
    )


def grouped_weight_gradient_ab_gather_add_(
    a_tokens, b_routes, token_indices, offsets_with_zero, accumulator,
    *, concat_layout=None, overwrite=False, use_tma_gather=False,
):
    """Gather a_tokens rows into accumulator (shape [E, M, N]) without transpose_out."""
    return _launch_weight_gemm(
        a_tokens, b_routes, offsets_with_zero, accumulator, token_indices,
        transpose_out=False, concat_layout=concat_layout,
        overwrite=overwrite, use_tma_gather=use_tma_gather,
    )
