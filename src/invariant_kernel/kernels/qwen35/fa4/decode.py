# Copyright (c) 2022, the respective contributors, as shown by the flash-attention AUTHORS file
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: BSD-3-Clause
#
# This file has been modified by ByteDance Ltd. and/or its affiliates on 2026-09-21.
#
# Original file was released under the BSD 3-Clause License, with the full
# license text available at src/invariant_kernel/kernels/qwen35/fa4/LICENSE.flash-attention.
#
# This modified file is released under the same license.

"""Local opt-in CUDA binding; compilation happens only while planning."""
import ctypes
from pathlib import Path

import torch

from ...common.fa4.phase_host import load_phase_decode_library

_LIB = None


def _configure_bindings(lib: ctypes.CDLL) -> None:
    lib.launch_phase_decode.argtypes = ([ctypes.c_void_p] * 8 + [ctypes.c_int] * 6
                                        + [ctypes.c_int64] * 6 + [ctypes.c_void_p])
    lib.launch_phase_decode.restype = ctypes.c_int
    lib.launch_phase_merge_fast.argtypes = ([ctypes.c_int] * 3 + [ctypes.c_void_p] * 5
                                            + [ctypes.c_int] * 3 + [ctypes.c_void_p])
    lib.launch_phase_merge_fast.restype = ctypes.c_int
    lib.launch_phase_output_gate_pdl.argtypes = (
        [ctypes.c_void_p] * 3 + [ctypes.c_int64, ctypes.c_int, ctypes.c_void_p]
    )
    lib.launch_phase_output_gate_pdl.restype = ctypes.c_int


def library(build_dir: str | Path | None = None):
    global _LIB
    if _LIB is not None and build_dir is None:
        return _LIB
    lib = load_phase_decode_library(
        Path(__file__).with_suffix('.cu'),
        build_dir=build_dir,
        default_subdir='qwen35_fa4_phase',
        configure_bindings=_configure_bindings,
    )
    if build_dir is None:
        _LIB = lib
    return lib


def launch_phase_output_gate_pdl(
    x: torch.Tensor,
    gate: torch.Tensor,
    out: torch.Tensor,
    *,
    pdl: bool,
    stream: int,
) -> None:
    """Launch the PDL-overlapped BF16 output gate epilogue."""
    status = library().launch_phase_output_gate_pdl(
        x.data_ptr(),
        gate.data_ptr(),
        out.data_ptr(),
        x.numel(),
        int(pdl),
        stream,
    )
    if status:
        raise RuntimeError(f'CUDA Qwen3.5 PDL output gate launch failed: {status}')


def launch_phase_merge_fast(
    mode: int,
    pdl: bool,
    p0: torch.Tensor,
    l0: torch.Tensor,
    gate: torch.Tensor | None,
    out: torch.Tensor,
    lse: torch.Tensor,
    splits: int,
    rows: int,
    fold_k0: int,
    stream: int,
    use_m6: bool = False,
) -> None:
    """Launch the compiled fast D=256 ordered split merge with optional BF16 gate."""
    lib = library()
    status = lib.launch_phase_merge_fast(
        mode,
        int(use_m6),
        int(pdl),
        p0.data_ptr(),
        l0.data_ptr(),
        0 if gate is None else gate.data_ptr(),
        out.data_ptr(),
        lse.data_ptr(),
        splits,
        rows,
        fold_k0,
        stream,
    )
    if status:
        raise RuntimeError(f'CUDA fast merge launch failed: {status}')


class WarpDecode:
    def __init__(self, batch, queries, capacity, region):
        self.lib = library()
        self.shape = batch, queries, capacity
        self.region = region

    def __call__(self, q, k, v, partial, lse, scale, cuq, cuk, uq, uk, table, *unused):
        ptr = lambda t: None if t is None else t.data_ptr()
        status = self.lib.launch_phase_decode(
            *map(ptr, (q, k, v, partial, lse, table, uq, uk)),
            *self.shape, k.shape[1] if table is not None else 0,
            table.shape[1] if table is not None else 0, self.region,
            *k.stride()[:3], *v.stride()[:3], torch.cuda.current_stream(q.device).cuda_stream)
        if status:
            raise RuntimeError(f'CUDA warp attention launch failed: {status}')
