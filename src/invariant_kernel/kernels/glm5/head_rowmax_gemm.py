# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""SM100/SM103 QuACK 256x256 GEMM + fused BF16-rounded rowmax epilogue for GLM-5.3 LM-head."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
import threading
from typing import Any, NamedTuple, Optional

import torch

from ..common.cute_aot_cache import load_or_compile_cute_aot
from ..common.linear.sm100_core import _EVICT_POLICY_HINTS, _compile_quack_module

_GLM5_HEAD_ROWMAX_TILE_N = 256
_GLM5_HEAD_ROWMAX_LOCK = threading.Lock()
_GLM5_HEAD_ROWMAX_RUNNER: Callable[
    [torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], None
] | None = None


def _get_glm5_head_rowmax_runner() -> Callable[
    [torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], None
]:
    """Compile and cache the AOT TVM-FFI SM100 QuACK 256x256 GEMM+RowMax epilogue runner."""
    global _GLM5_HEAD_ROWMAX_RUNNER
    if _GLM5_HEAD_ROWMAX_RUNNER is not None:
        return _GLM5_HEAD_ROWMAX_RUNNER
    with _GLM5_HEAD_ROWMAX_LOCK:
        if _GLM5_HEAD_ROWMAX_RUNNER is not None:
            return _GLM5_HEAD_ROWMAX_RUNNER

        import cutlass
        import cutlass.cute as cute
        import quack.copy_utils as copy_utils
        from quack.compile_utils import make_fake_stream, make_fake_tensor as fake_tensor
        from quack.cute_dsl_utils import get_max_active_clusters, mlir_namedtuple
        from quack.epilogue.mixin import ComposableEpiMixin
        from quack.epilogue.ops import ColVecReduce
        from quack.gemm_sm100 import GemmSm100
        from quack.rounding import RoundingMode
        from quack.tile_scheduler import RasterOrderOption, TileSchedulerOptions

        # Functional NamedTuple avoids PEP-563 stringified annotations under `from __future__ import annotations`.
        _RawEpiArgs = NamedTuple(
            "EpilogueArguments",
            [
                ("rowmax", Optional[cute.Tensor]),
                ("add_to_output", cutlass.Constexpr[bool]),
                ("rounding_mode", cutlass.Constexpr[int]),
                ("split_k_semaphore", Optional[cute.Tensor]),
                ("split_k_workspace", Optional[cute.Tensor]),
            ],
        )
        _RawEpiArgs.__new__.__defaults__ = (None, False, RoundingMode.RN, None, None)
        _EpiArgsCls = mlir_namedtuple(_RawEpiArgs)

        class _RowMaxEpiMixin(ComposableEpiMixin):
            _epi_ops = (ColVecReduce("rowmax", combine="max", check_oob=False),)
            _extra_param_fields = (
                ("split_k_semaphore", Optional[cute.Tensor], None),
                ("split_k_workspace", Optional[cute.Tensor], None),
            )
            EpilogueArguments = _EpiArgsCls

            def epi_to_underlying_arguments(self, args, *, loc=None, ip=None):
                self.rounding_mode = args.rounding_mode
                d = self._epi_ops_to_params_dict(args)
                d["split_k_semaphore"] = None
                d["split_k_workspace"] = None
                return self.EpilogueParams(**d)

            @cute.jit
            def epi_visit_subtile(self, params, epi_loop_tensors, tRS_rD, tRS_rC=None):
                del params, tRS_rC
                r_rm = epi_loop_tensors["rowmax"]
                for i in cutlass.range(cute.size(tRS_rD), unroll_full=True):
                    v = tRS_rD[i].to(cutlass.BFloat16).to(cutlass.Float32)
                    tRS_rD[i] = v
                    r_rm[i] = cute.arch.fmax(r_rm[i], v)
                return ()

        class _Glm5HeadRowMaxGemmSm100(_RowMaxEpiMixin, GemmSm100):
            @classmethod
            def _compute_stages(cls, *args: Any, **kwargs: Any):
                num_acc, ab_s, epi_s, epi_c = super()._compute_stages(*args, **kwargs)
                return num_acc, min(ab_s, 6), min(epi_s, 1), epi_c

        gemm_obj = _Glm5HeadRowMaxGemmSm100(
            cutlass.Float32,
            cutlass.Float32,
            (256, _GLM5_HEAD_ROWMAX_TILE_N, 64),
            (2, 1, 1),
            use_clc_persistence=True,
            use_pdl=True,
        )
        gemm_obj.is_persistent = True
        gemm_obj.occupancy = 1

        bf16 = cutlass.BFloat16
        f32 = cutlass.Float32
        m_sym, n_sym, k_sym, nt_sym = (
            cute.sym_int(),
            cute.sym_int(),
            cute.sym_int(),
            cute.sym_int(),
        )
        mA = fake_tensor(bf16, (m_sym, k_sym), divisibility=8, leading_dim=1)
        mB = fake_tensor(bf16, (n_sym, k_sym), divisibility=8, leading_dim=1)
        mD = fake_tensor(bf16, (m_sym, n_sym), divisibility=8, leading_dim=1)
        mRM = fake_tensor(f32, (1, m_sym, nt_sym), divisibility=1, leading_dim=2)
        epi_compile = _RowMaxEpiMixin.EpilogueArguments(rowmax=mRM)
        with torch.cuda.device(torch.cuda.current_device()):
            max_active_clusters = get_max_active_clusters(2)
        sched_compile = TileSchedulerOptions(
            max_active_clusters=cutlass.Int32(max_active_clusters),
            raster_order=RasterOrderOption.AlongM,
            max_swizzle_size=cutlass.Int32(16),
        )
        sched_runtime = sched_compile._replace(raster_order=None)
        policy_b = _EVICT_POLICY_HINTS["last"]

        compiled = load_or_compile_cute_aot(
            key_parts=("glm5_head_rowmax_sm100_v1", 256, 256, 64, 16, "AlongM", 6, 1, "last"),
            source_files=(Path(__file__),),
            compile_options="--enable-tvm-ffi",
            enable_tvm_ffi=True,
            build_fn=lambda: _compile_quack_module(
                cute,
                cutlass,
                copy_utils,
                None,
                policy_b,
                gemm_obj,
                mA,
                mB,
                mD,
                None,
                epi_compile,
                sched_compile,
                None,
                make_fake_stream(),
                None,
                None,
                aot_key_parts=None,
                options="--enable-tvm-ffi",
            ),
        )

        def _run_rowmax(
            x: torch.Tensor,
            w: torch.Tensor,
            out: torch.Tensor,
            pmax_2d: torch.Tensor,
        ) -> None:
            epi_rt = _RowMaxEpiMixin.EpilogueArguments(
                rowmax=pmax_2d.unsqueeze(0),
                add_to_output=None,
                rounding_mode=None,
            )
            compiled(x, w, out, None, epi_rt, sched_runtime, None, None, None)

        _GLM5_HEAD_ROWMAX_RUNNER = _run_rowmax
        return _GLM5_HEAD_ROWMAX_RUNNER


__all__ = ["_GLM5_HEAD_ROWMAX_TILE_N", "_get_glm5_head_rowmax_runner"]
