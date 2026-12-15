# Copyright (c) 2022, the respective contributors, as shown by the flash-attention AUTHORS file
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: BSD-3-Clause
#
# This file has been modified by ByteDance Ltd. and/or its affiliates on 2026-09-21.
#
# Original file was released under the BSD 3-Clause License, with the full
# license text available at src/invariant_kernel/kernels/gemma4/attention/fa4/LICENSE.flash-attention.
#
# This modified file is released under the same license.

"""Local opt-in CUDA binding; compilation happens only while planning."""
import ctypes
from pathlib import Path

import torch

from ....common.fa4.phase_host import load_phase_decode_library

_LIB = None


def _configure_bindings(lib: ctypes.CDLL) -> None:
    lib.launch_phase_decode.argtypes = ([ctypes.c_void_p] * 10 + [ctypes.c_int] * 6
                                        + [ctypes.c_int64] * 6 + [ctypes.c_void_p])
    lib.launch_phase_decode.restype = ctypes.c_int
    lib.launch_phase_decode_fast.argtypes = ([ctypes.c_void_p] * 10 + [ctypes.c_int] * 6
                                             + [ctypes.c_int64] * 6 + [ctypes.c_int] * 2
                                             + [ctypes.c_void_p])
    lib.launch_phase_decode_fast.restype = ctypes.c_int
    lib.launch_phase_merge_fast.argtypes = (
        [ctypes.c_int] * 3 + [ctypes.c_void_p] * 4 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
    )
    lib.launch_phase_merge_fast.restype = ctypes.c_int


def library(build_dir: str | Path | None = None):
    global _LIB
    if _LIB is not None and build_dir is None:
        return _LIB
    lib = load_phase_decode_library(
        Path(__file__).with_suffix('.cu'),
        build_dir=build_dir,
        default_subdir='gemma4_fa4_phase',
        configure_bindings=_configure_bindings,
    )
    if build_dir is None:
        _LIB = lib
    return lib


class WarpDecode:
    def __init__(self, batch, queries, capacity, region):
        self.lib = library()
        self._launch_legacy = self.lib.launch_phase_decode
        self._launch_fast = self.lib.launch_phase_decode_fast
        self.shape = batch, queries, capacity
        self.region = region

    def __call__(self, inputs, slices, output=None, lse=None, fast_mode=0, num_warps=4):
        q, k, v, table, uq, uk = inputs
        ks0, ks1, ks2 = k.stride()[:3]
        vs0, vs1, vs2 = v.stride()[:3]
        page = k.shape[1] if table is not None else 0
        tw = table.shape[1] if table is not None else 0
        uq_ptr = None if uq is None else uq.data_ptr()
        uk_ptr = None if uk is None else uk.data_ptr()
        tbl_ptr = None if table is None else table.data_ptr()
        stream = torch.cuda.current_stream(q.device).cuda_stream
        if fast_mode:
            if fast_mode == 2:
                s0 = slices[0][1]
                p0_ptr = s0[3].data_ptr()
                l0_ptr = s0[4].data_ptr()
            else:
                p0_ptr = None
                l0_ptr = None
            status = self._launch_fast(
                q.data_ptr(), k.data_ptr(), v.data_ptr(), p0_ptr, l0_ptr,
                output.data_ptr(), lse.data_ptr(),
                tbl_ptr, uq_ptr, uk_ptr,
                self.shape[0], self.shape[1], self.shape[2], page, tw, self.region,
                ks0, ks1, ks2, vs0, vs1, vs2,
                fast_mode, num_warps, stream)
        else:
            p0, l0 = slices[0][1][3:5]
            p1, l1 = slices[1][1][3:5]
            status = self._launch_legacy(
                q.data_ptr(), k.data_ptr(), v.data_ptr(),
                p0.data_ptr(), p1.data_ptr(), l0.data_ptr(), l1.data_ptr(),
                tbl_ptr, uq_ptr, uk_ptr,
                self.shape[0], self.shape[1], self.shape[2], page, tw, self.region,
                ks0, ks1, ks2, vs0, vs1, vs2, stream)
        if status:
            raise RuntimeError(f'CUDA Gemma warp attention launch failed: {status}')


def launch_phase_merge_fast(
    p0: torch.Tensor,
    l0: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    splits: int,
    rows: int,
    mode: int,
    use_m6: bool,
    pdl: bool,
    stream: int,
    fold_k0: int = 0,
) -> None:
    lib = library()
    status = lib.launch_phase_merge_fast(
        mode, int(use_m6), int(pdl),
        p0.data_ptr(), l0.data_ptr(), out.data_ptr(), lse.data_ptr(),
        splits, rows, fold_k0, stream,
    )
    if status:
        raise RuntimeError(f'CUDA Gemma fast phase merge launch failed: {status}')
