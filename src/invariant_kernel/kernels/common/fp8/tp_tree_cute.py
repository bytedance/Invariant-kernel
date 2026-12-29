# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Shared SM100 CuTe FP8 W8A8 virtual K-tree row-parallel linear (tp_size in {2, 4, 8}).

Eliminates per-rank ``.contiguous()`` slices, ``tp_size`` sequential weight/activation
quantizations, ``tp_size`` sequential DeepGEMM launches, ``[tp_size, M, N]`` HBM
leaf materialization, and separate BF16 tree reduction for FSDP/TP=1 0-ULP replay
(used by Qwen3.8 ``o_proj`` and GLM-5.3 ``o_proj``/``down_proj``/``shared_experts.down_proj``).

Physical schedule (SM100, exact ``0-ULP`` parity with per-rank
``sm100_fp8_linear_forward`` + ``canonical_bf16_tree_reduce``):
1. Single-launch ``_Sm100Fp8WeightQuant128x128BlockedSf`` (512 threads/CTA, dual-preloaded
   128-bit loads, BF16x2 SIMD max, single-warp ``redux.sync.max.f32``, exact 3-instruction
   UE8M0 scale, L2-cached 128-bit FP8 stores, ``round_bf16=True`` for FP32 weights,
   in-kernel tail-row zeroing) writing ``w_fp8 [N, K]`` + ``BlockScaledBasicChunk(32)``
   ``w_sf [ceil(N/128), K/128, 32, 4, 4]`` ``float8_e8m0fnu``.
2. Single-launch ``_Sm100Fp8ActQuant1x128BlockedSf`` (8 warps/CTA, quarter-warp 16 elems/lane,
   ``k_iters=4``, 128-bit loads and L2-cached 128-bit FP8 stores, exact 3-instruction UE8M0
   scale, ``Int64`` row addressing, in-kernel tail-row zeroing, PDL) writing ``x_fp8 [M, K]`` + ``x_sf``.
3. Single-launch ``Fp8TpTreeVirtualGemmKernel`` (:class:`VirtualGemmSm100`,
   ``sf_vec_size=32``, ``tcgen05`` ``MmaMXF8F6F4Op``, ``UMMA_K=32``, PDL) executing
   ``tp_size`` sequential K-leaves in TMEM and folding the exact canonical BF16
   binary reduction tree directly in registers before TMA S2G store:
   - ``M >= 513`` and ``N >= 256``: 2-CTA swapped-AB ``256x192`` (``acc_stages=2``,
     ``max_swizzle=16``), eliminating the legacy ``M > 6144`` cliff.
   - Otherwise: 2-CTA direct ``256x128`` (``acc_stages=3``).
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from pathlib import Path
import threading
from typing import Any

import torch

from ..arch import cute_compile_options, is_sm100, is_sm103
from ..cute_aot_cache import load_or_compile_cute_aot
from .quant import (
    alloc_fp8_stream_scratch,
    compile_sm100_act_quant_aot_runner,
    register_fp8_scratch_pool,
)

SUPPORTED_FP8_TP_TREE_CUTE_TP_SIZES: tuple[int, ...] = (2, 4, 8)
_FP8_TP_TREE_CUTE_MAX_CHUNK_ROWS: int = 32768
_FP8_TP_TREE_SWP192_MIN_M: int = 4096
_FP8_TP_TREE_SWP192_MIN_N: int = 256


@dataclass(frozen=True)
class _Fp8TpTreeSpec:
    name: str
    tile_m: int
    tile_n: int
    cluster_m: int
    cluster_n: int
    swap_ab: bool
    acc_stages: int
    epi_stages: int = 2
    max_swizzle: int = 8

    def __post_init__(self) -> None:
        if self.cluster_m % 2 == 0 and self.tile_m in (128, 256):
            if self.tile_n != 16 and (self.tile_n <= 0 or self.tile_n % 32 != 0):
                raise ValueError(
                    f"_Fp8TpTreeSpec: illegal 2-CTA tile_n={self.tile_n} for "
                    f"cluster_m={self.cluster_m}, tile_m={self.tile_m}"
                )
        if self.acc_stages < 2:
            raise ValueError(
                "_Fp8TpTreeSpec requires acc_stages >= 2 so VirtualGemmSm100 keeps "
                "overlap_accum_sf=False for multi-leaf block-scaled accumulation"
            )


_SPEC_DIR128 = _Fp8TpTreeSpec(
    name="dir128",
    tile_m=256,
    tile_n=128,
    cluster_m=2,
    cluster_n=1,
    swap_ab=False,
    acc_stages=3,
)
_SPEC_SWP192 = _Fp8TpTreeSpec(
    name="swp192",
    tile_m=256,
    tile_n=192,
    cluster_m=2,
    cluster_n=1,
    swap_ab=True,
    acc_stages=2,
    max_swizzle=16,
)
_PRODUCTION_SPECS: tuple[_Fp8TpTreeSpec, ...] = (_SPEC_DIR128, _SPEC_SWP192)

_COMPILE_LOCK = threading.Lock()
_QUANT_CLASSES: tuple[type, type] | None = None
_W_QUANT_RUNNERS: dict[bool, Any] = {}
_X_QUANT_RUNNER: Any = None
_GEMM_RUNNERS: dict[tuple[int, int, str], tuple[Any, Any, Any]] = {}
_W_SCRATCH_BY_STREAM = register_fp8_scratch_pool({})
_X_SCRATCH_BY_STREAM = register_fp8_scratch_pool({})


def _select_spec(m: int, n: int, device: torch.device | None = None) -> _Fp8TpTreeSpec:
    # Measured 5-pair ABBA crossover (0-ULP diff=0):
    # - NVL72 GB300 SM103: dir128 wins for M<=2048 and M<=4096 at N>=4096.
    # - B200 SM100: dir128 wins for N>=4096 at M<=2048; swp192 wins at N<4096 M>=1024 and N>=4096 M>=4096.
    if device is not None and not is_sm103(device):
        min_m = _FP8_TP_TREE_SWP192_MIN_M if n >= 4096 else 1024
    else:
        min_m = (_FP8_TP_TREE_SWP192_MIN_M + 1) if n >= 4096 else _FP8_TP_TREE_SWP192_MIN_M
    if m >= min_m and n >= _FP8_TP_TREE_SWP192_MIN_N:
        return _SPEC_SWP192
    return _SPEC_DIR128


def _build_blocked_sf_quant_classes() -> tuple[type, type]:
    """Lazily build SM100 CuTe weight/activation quantizers emitting BlockScaledBasicChunk(32)."""
    import cutlass
    import cutlass.cute as cute

    from ..cute_ptx_mem import (
        ld_global_v4_f32 as _ld_global_v4_f32,
        ld_global_v4_u32 as _ld_global_v4_u32,
        ld_shared_f32 as _ld_shared_f32,
        ld_shared_u32 as _ld_shared_u32,
        st_global_u32 as _st_global_u32,
        st_global_v4_u32 as _st_global_v4_u32,
        st_shared_f32 as _st_shared_f32,
        st_shared_u32 as _st_shared_u32,
    )
    from ..cute_ptx_math import (
        bf16x16_max_bf16x2 as _bf16x16_max_bf16x2,
        bf16x2_to_max_f32 as _bf16x2_to_max_f32,
        fp8_quant16_bf16_qwarp_ue8m0 as _fp8_quant16_bf16_qwarp_ue8m0,
        fp8_ue8m0_from_amax_f32 as _fp8_ue8m0_from_amax_f32,
        quant8_bf16x2_with_inv_scale as _quant8_bf16x2_with_inv_scale,
        round8_f32_to_bf16x2_and_amax_bf16x2 as _round8_f32_to_bf16x2_and_amax,
        warp_redux_max_f32 as _warp_redux_max_f32,
    )

    class _Sm100Fp8WeightQuant128x128BlockedSf:
        """512-thread dual-preloaded SM100 128x128 weight quantizer emitting BlockScaledBasicChunk(32)."""

        def __init__(self, in_f32: bool):
            self.in_f32 = in_f32
            self.smem_dtype = cutlass.Float32

        @cute.jit
        def __call__(self, mW, mQ, mS, stream):
            n = cute.size(mW, mode=[0])
            k = cute.size(mW, mode=[1])
            n_tiles = cute.ceil_div(n, 128)
            k_tiles = k >> 7

            @cute.struct
            class SharedStorage:
                warp_max: cute.struct.Align[cute.struct.MemRange[self.smem_dtype, 16], 16]

            self.shared_storage = SharedStorage
            self.kernel(mW, mQ, mS, n, k, k_tiles).launch(
                grid=(k_tiles, n_tiles, 1),
                block=(512, 1, 1),
                stream=stream,
                use_pdl=True,
            )

        @cute.kernel
        def kernel(self, mW, mQ, mS, n, k, k_tiles):
            tidx, _, _ = cute.arch.thread_idx()
            tile_k, tile_n, _ = cute.arch.block_idx()
            warp_id = tidx >> 5
            lane_id = tidx & 31
            local_r = tidx >> 3  # 0..63 (2 rows/thread -> 128 rows/CTA)
            col_c = tidx & 7     # 0..7 (16 elems/thread -> 128-bit FP8 stores)

            smem = cutlass.utils.SmemAllocator()
            storage = smem.allocate(self.shared_storage)
            smem_u32 = cutlass.Uint32(storage.warp_max.data_ptr().toint())

            cute.arch.griddepcontrol_wait()
            n64 = cutlass.Int64(n)
            k64 = cutlass.Int64(k)
            n_base = cutlass.Int64(tile_n) << 7
            k_base = cutlass.Int64(tile_k) << 7
            w_base = mW.iterator.toint()
            q_base = mQ.iterator.toint()

            max_bf16x2 = cutlass.Uint32(0)
            r0 = n_base + cutlass.Int64(local_r)
            r1 = r0 + cutlass.Int64(64)

            u0 = cutlass.Uint32(0)
            u1 = cutlass.Uint32(0)
            u2 = cutlass.Uint32(0)
            u3 = cutlass.Uint32(0)
            u4 = cutlass.Uint32(0)
            u5 = cutlass.Uint32(0)
            u6 = cutlass.Uint32(0)
            u7 = cutlass.Uint32(0)
            v0 = cutlass.Uint32(0)
            v1 = cutlass.Uint32(0)
            v2 = cutlass.Uint32(0)
            v3 = cutlass.Uint32(0)
            v4 = cutlass.Uint32(0)
            v5 = cutlass.Uint32(0)
            v6 = cutlass.Uint32(0)
            v7 = cutlass.Uint32(0)

            if cutlass.const_expr(self.in_f32):
                if r0 < n64:
                    w_addr0 = (
                        w_base + (r0 * k64 + k_base + cutlass.Int64(col_c << 4)) * cutlass.Int64(4)
                    )
                    f0, f1, f2, f3 = _ld_global_v4_f32(w_addr0)
                    f4, f5, f6, f7 = _ld_global_v4_f32(w_addr0 + cutlass.Int64(16))
                    u0, u1, u2, u3, max_bf16x2 = _round8_f32_to_bf16x2_and_amax(
                        f0, f1, f2, f3, f4, f5, f6, f7, max_bf16x2
                    )
                    f0, f1, f2, f3 = _ld_global_v4_f32(w_addr0 + cutlass.Int64(32))
                    f4, f5, f6, f7 = _ld_global_v4_f32(w_addr0 + cutlass.Int64(48))
                    u4, u5, u6, u7, max_bf16x2 = _round8_f32_to_bf16x2_and_amax(
                        f0, f1, f2, f3, f4, f5, f6, f7, max_bf16x2
                    )
                if r1 < n64:
                    w_addr1 = (
                        w_base + (r1 * k64 + k_base + cutlass.Int64(col_c << 4)) * cutlass.Int64(4)
                    )
                    f0, f1, f2, f3 = _ld_global_v4_f32(w_addr1)
                    f4, f5, f6, f7 = _ld_global_v4_f32(w_addr1 + cutlass.Int64(16))
                    v0, v1, v2, v3, max_bf16x2 = _round8_f32_to_bf16x2_and_amax(
                        f0, f1, f2, f3, f4, f5, f6, f7, max_bf16x2
                    )
                    f0, f1, f2, f3 = _ld_global_v4_f32(w_addr1 + cutlass.Int64(32))
                    f4, f5, f6, f7 = _ld_global_v4_f32(w_addr1 + cutlass.Int64(48))
                    v4, v5, v6, v7, max_bf16x2 = _round8_f32_to_bf16x2_and_amax(
                        f0, f1, f2, f3, f4, f5, f6, f7, max_bf16x2
                    )
            else:
                if r0 < n64:
                    w_addr0 = (
                        w_base + (r0 * k64 + k_base + cutlass.Int64(col_c << 4)) * cutlass.Int64(2)
                    )
                    u0, u1, u2, u3 = _ld_global_v4_u32(w_addr0)
                    u4, u5, u6, u7 = _ld_global_v4_u32(w_addr0 + cutlass.Int64(16))
                if r1 < n64:
                    w_addr1 = (
                        w_base + (r1 * k64 + k_base + cutlass.Int64(col_c << 4)) * cutlass.Int64(2)
                    )
                    v0, v1, v2, v3 = _ld_global_v4_u32(w_addr1)
                    v4, v5, v6, v7 = _ld_global_v4_u32(w_addr1 + cutlass.Int64(16))
                max_bf16x2 = _bf16x16_max_bf16x2(u0, u1, u2, u3, u4, u5, u6, u7, max_bf16x2)
                max_bf16x2 = _bf16x16_max_bf16x2(v0, v1, v2, v3, v4, v5, v6, v7, max_bf16x2)

            local_max = _bf16x2_to_max_f32(max_bf16x2)
            w_max = _warp_redux_max_f32(local_max)
            if lane_id == 0:
                _st_shared_f32(smem_u32 + cutlass.Uint32(warp_id << 2), w_max)
            cute.arch.barrier()

            if warp_id == 0:
                wm_val = cutlass.Float32(0.0)
                if lane_id < 16:
                    wm_val = _ld_shared_f32(smem_u32 + cutlass.Uint32(lane_id << 2))
                blk_max = _warp_redux_max_f32(wm_val)
                inv_sc_w0, exp_byte_w0 = _fp8_ue8m0_from_amax_f32(blk_max)
                if lane_id == 0:
                    _st_shared_f32(smem_u32, inv_sc_w0)
                    _st_shared_u32(smem_u32 + cutlass.Uint32(4), exp_byte_w0)
            cute.arch.barrier()

            inv_sc = _ld_shared_f32(smem_u32)
            exp_byte = _ld_shared_u32(smem_u32 + cutlass.Uint32(4))

            # Keep quantized FP8 + blocked SF outputs L2-resident for immediate downstream GEMM via PDL.
            if r0 < n64:
                q0, q1 = _quant8_bf16x2_with_inv_scale(u0, u1, u2, u3, inv_sc)
                q2, q3 = _quant8_bf16x2_with_inv_scale(u4, u5, u6, u7, inv_sc)
                q_addr0 = q_base + r0 * k64 + k_base + cutlass.Int64(col_c << 4)
                _st_global_v4_u32(q_addr0, q0, q1, q2, q3)
            if r1 < n64:
                q0, q1 = _quant8_bf16x2_with_inv_scale(v0, v1, v2, v3, inv_sc)
                q2, q3 = _quant8_bf16x2_with_inv_scale(v4, v5, v6, v7, inv_sc)
                q_addr1 = q_base + r1 * k64 + k_base + cutlass.Int64(col_c << 4)
                _st_global_v4_u32(q_addr1, q0, q1, q2, q3)

            # Coalesced 512B BlockScaledBasicChunk(32) store; OOB padding rows written as 0 (finite).
            if tidx < 128:
                row_loc = ((tidx & 3) << 5) | (tidx >> 2)
                g_row = n_base + cutlass.Int64(row_loc)
                s_word = exp_byte * cutlass.Uint32(0x01010101)
                if g_row >= n64:
                    s_word = cutlass.Uint32(0)
                s_base = (
                    (cutlass.Int64(tile_n) * cutlass.Int64(k_tiles) + cutlass.Int64(tile_k))
                    << 7
                )
                _st_global_u32(
                    mS.iterator.toint() + (s_base + cutlass.Int64(tidx)) * cutlass.Int64(4),
                    s_word,
                )
            cute.arch.griddepcontrol_launch_dependents()

    class _Sm100Fp8ActQuant1x128BlockedSf:
        """8-warp quarter-warp SM100 1x128 BF16->FP8 quantizer emitting BlockScaledBasicChunk(32)."""

        def __init__(self, warps_per_cta: int = 8, k_iters: int = 4):
            self.warps_per_cta = warps_per_cta
            self.k_iters = k_iters

        @cute.jit
        def __call__(self, mX, mQ, mS, stream):
            m = cute.size(mX, mode=[0])
            k = cute.size(mX, mode=[1])
            k_tiles = k >> 7
            rm = cute.ceil_div(m, 128)
            rows_padded = rm << 7
            rows_per_cta = self.warps_per_cta * 4  # 4 quarter-warps (rows) per warp -> 32 rows/CTA
            grid_m = cute.ceil_div(rows_padded, rows_per_cta)
            grid_k = cute.ceil_div(k_tiles, self.k_iters)
            self.kernel(mX, mQ, mS, m, k, k_tiles).launch(
                grid=(grid_k, grid_m, 1),
                block=(self.warps_per_cta * 32, 1, 1),
                stream=stream,
                use_pdl=True,
            )

        @cute.kernel
        def kernel(self, mX, mQ, mS, m, k, k_tiles):
            tidx, _, _ = cute.arch.thread_idx()
            pid_k, pid_m, _ = cute.arch.block_idx()
            qw_id = tidx >> 3  # 0..31 -> 32 rows/CTA
            sl = tidx & 7      # 0..7 -> 16 BF16 (32B) -> 16 FP8 (16B) per lane
            row = cutlass.Int64(pid_m) * cutlass.Int64(self.warps_per_cta * 4) + cutlass.Int64(qw_id)
            m64 = cutlass.Int64(m)
            k64 = cutlass.Int64(k)
            kt_tot = cutlass.Int64(k_tiles)
            kt_base = cutlass.Int64(pid_k) * cutlass.Int64(self.k_iters)

            r_tile = row >> 7
            r_in = row & cutlass.Int64(127)
            sf_sub = ((r_in & cutlass.Int64(31)) << 2) | (r_in >> 5)
            s_base = mS.iterator.toint()
            x_row_base = mX.iterator.toint() + row * (k64 << 1)
            q_row_base = mQ.iterator.toint() + row * k64

            cute.arch.griddepcontrol_wait()
            for ki in cutlass.range_constexpr(self.k_iters):
                kt = kt_base + cutlass.Int64(ki)
                if kt < kt_tot:
                    u0 = cutlass.Uint32(0)
                    u1 = cutlass.Uint32(0)
                    u2 = cutlass.Uint32(0)
                    u3 = cutlass.Uint32(0)
                    u4 = cutlass.Uint32(0)
                    u5 = cutlass.Uint32(0)
                    u6 = cutlass.Uint32(0)
                    u7 = cutlass.Uint32(0)
                    if row < m64:
                        xa = x_row_base + (kt << 8) + cutlass.Int64(sl << 5)
                        u0, u1, u2, u3 = _ld_global_v4_u32(xa)
                        u4, u5, u6, u7 = _ld_global_v4_u32(xa + cutlass.Int64(16))
                    q0, q1, q2, q3, exp_b = _fp8_quant16_bf16_qwarp_ue8m0(
                        u0, u1, u2, u3, u4, u5, u6, u7
                    )
                    if row < m64:
                        qa = q_row_base + (kt << 7) + cutlass.Int64(sl << 4)
                        _st_global_v4_u32(qa, q0, q1, q2, q3)
                        if sl == 0:
                            s_word = exp_b * cutlass.Uint32(0x01010101)
                            s_off = ((r_tile * kt_tot + kt) << 7) + sf_sub
                            _st_global_u32(s_base + s_off * cutlass.Int64(4), s_word)
                    else:
                        if sl == 0:
                            s_off = ((r_tile * kt_tot + kt) << 7) + sf_sub
                            _st_global_u32(s_base + s_off * cutlass.Int64(4), cutlass.Uint32(0))
            cute.arch.griddepcontrol_launch_dependents()

    return _Sm100Fp8WeightQuant128x128BlockedSf, _Sm100Fp8ActQuant1x128BlockedSf


def _get_quant_classes() -> tuple[type, type]:
    global _QUANT_CLASSES
    classes = _QUANT_CLASSES
    if classes is None:
        classes = _build_blocked_sf_quant_classes()
        _QUANT_CLASSES = classes
    return classes


def _get_w_quant_runner(in_f32: bool) -> Any:
    runner = _W_QUANT_RUNNERS.get(in_f32)
    if runner is not None:
        return runner
    with _COMPILE_LOCK:
        runner = _W_QUANT_RUNNERS.get(in_f32)
        if runner is not None:
            return runner

        def _build() -> Any:
            import cutlass
            import cutlass.cute as cute

            w_cls, _ = _get_quant_classes()
            ns = cute.sym_int(divisibility=64)
            ks = cute.sym_int(divisibility=128)
            rns = cute.sym_int()
            rks = cute.sym_int()
            w_ty = cutlass.Float32 if in_f32 else cutlass.BFloat16
            mW = cute.runtime.make_fake_tensor(w_ty, (ns, ks), stride=(ks, 1), assumed_align=16)
            mQ = cute.runtime.make_fake_tensor(
                cutlass.Float8E4M3FN, (ns, ks), stride=(ks, 1), assumed_align=16
            )
            mS = cute.runtime.make_fake_tensor(
                cutlass.Int32, (rns, rks, 128), stride=(rks * 128, 128, 1), assumed_align=16
            )
            stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
            return cute.compile(w_cls(in_f32=in_f32), mW, mQ, mS, stream, options=cute_compile_options("--enable-tvm-ffi"))

        common_dir = Path(__file__).resolve().parents[1]
        runner = load_or_compile_cute_aot(
            key_parts=("sm100_fp8_tp_tree_w_quant_blocked_sf_v2", bool(in_f32)),
            source_files=(
                Path(__file__),
                Path(__file__).with_name("quant.py"),
                common_dir / "cute_ptx_mem.py",
                common_dir / "cute_ptx_math.py",
            ),
            compile_options=cute_compile_options("--enable-tvm-ffi"),
            enable_tvm_ffi=True,
            build_fn=_build,
        )
        _W_QUANT_RUNNERS[in_f32] = runner
        return runner


def _get_x_quant_runner() -> Any:
    global _X_QUANT_RUNNER
    runner = _X_QUANT_RUNNER
    if runner is not None:
        return runner
    with _COMPILE_LOCK:
        runner = _X_QUANT_RUNNER
        if runner is not None:
            return runner
        common_dir = Path(__file__).resolve().parents[1]
        runner = compile_sm100_act_quant_aot_runner(
            key_parts=("sm100_fp8_tp_tree_x_quant_blocked_sf_v2", 8, 4),
            source_files=(
                Path(__file__),
                Path(__file__).with_name("quant.py"),
                common_dir / "cute_ptx_mem.py",
                common_dir / "cute_ptx_math.py",
            ),
            build_op_fn=lambda: _get_quant_classes()[1](8, 4),
            blocked_sf=True,
        )
        _X_QUANT_RUNNER = runner
        return runner


def _build_fp8_tp_tree_kernel_class() -> type:
    """Lazily construct the VirtualGemmSm100 subclass performing canonical BF16 K-tree folding."""
    import cutlass
    import cutlass.cute as cute
    from cutlass import Float32, const_expr
    from quack.gemm_default_epi import GemmDefaultSm100
    from ..linear.virtual_sm100 import VirtualGemmSm100

    class Fp8TpTreeVirtualGemmKernel(VirtualGemmSm100):
        def __init__(self, *, tp_size: int, spec: _Fp8TpTreeSpec):
            if tp_size not in SUPPORTED_FP8_TP_TREE_CUTE_TP_SIZES:
                raise ValueError(
                    f"Fp8TpTreeVirtualGemmKernel requires tp_size in "
                    f"{SUPPORTED_FP8_TP_TREE_CUTE_TP_SIZES}, got {tp_size}"
                )
            GemmDefaultSm100.__init__(
                self,
                Float32,
                cutlass.BFloat16,
                (spec.tile_m, spec.tile_n, 128),
                (spec.cluster_m, spec.cluster_n, 1),
                use_clc_persistence=True,
                use_pdl=True,
                split_k=1,
                sf_vec_size=32,
            )
            self.is_persistent = True
            self.virtual_splits = tp_size
            self.requested_ab_stages = None
            self.requested_acc_stages = spec.acc_stages
            self.requested_epi_stages = spec.epi_stages
            self.requested_epilogue_n = None
            self.region_unroll = tp_size
            self.prefix_dtype = cutlass.BFloat16

        @cute.jit
        def make_aux_fold_buffer(self, tTR_rAcc, epi_tile_num):
            if const_expr(self.virtual_splits == 2):
                return None
            if const_expr(self.virtual_splits == 4):
                return cute.make_rmem_tensor(cute.append(tTR_rAcc.shape, epi_tile_num), cutlass.BFloat16)
            return cute.make_rmem_tensor(
                cute.append(cute.append(tTR_rAcc.shape, epi_tile_num), 2), cutlass.BFloat16
            )

        @cute.jit
        def fold_virtual_region(self, prefix, aux_buf, tTR_rAcc, virtual_region, epi_idx):
            leaf_bf16 = tTR_rAcc.load().to(cutlass.BFloat16)
            cur = prefix[None, None, None, epi_idx]
            if const_expr(self.virtual_splits == 2):
                if virtual_region == 0:
                    cur.store(leaf_bf16)
                else:
                    cur.store(
                        (cur.load().to(self.acc_dtype) + leaf_bf16.to(self.acc_dtype)).to(
                            cutlass.BFloat16
                        )
                    )
            elif const_expr(self.virtual_splits == 4):
                p23 = aux_buf[None, None, None, epi_idx]
                if virtual_region == 0:
                    cur.store(leaf_bf16)
                elif virtual_region == 1:
                    cur.store(
                        (cur.load().to(self.acc_dtype) + leaf_bf16.to(self.acc_dtype)).to(
                            cutlass.BFloat16
                        )
                    )
                elif virtual_region == 2:
                    p23.store(leaf_bf16)
                else:
                    pair23 = (p23.load().to(self.acc_dtype) + leaf_bf16.to(self.acc_dtype)).to(
                        cutlass.BFloat16
                    )
                    cur.store(
                        (cur.load().to(self.acc_dtype) + pair23.to(self.acc_dtype)).to(
                            cutlass.BFloat16
                        )
                    )
            else:
                # tp_size == 8 canonical binary tree: (((0+1)+(2+3)) + ((4+5)+(6+7)))
                a0 = aux_buf[None, None, None, epi_idx, 0]
                a1 = aux_buf[None, None, None, epi_idx, 1]
                if virtual_region == 0:
                    cur.store(leaf_bf16)
                elif virtual_region == 1:
                    cur.store(
                        (cur.load().to(self.acc_dtype) + leaf_bf16.to(self.acc_dtype)).to(
                            cutlass.BFloat16
                        )
                    )
                elif virtual_region == 2:
                    a0.store(leaf_bf16)
                elif virtual_region == 3:
                    p23 = (a0.load().to(self.acc_dtype) + leaf_bf16.to(self.acc_dtype)).to(
                        cutlass.BFloat16
                    )
                    cur.store(
                        (cur.load().to(self.acc_dtype) + p23.to(self.acc_dtype)).to(cutlass.BFloat16)
                    )
                elif virtual_region == 4:
                    a0.store(leaf_bf16)
                elif virtual_region == 5:
                    a0.store(
                        (a0.load().to(self.acc_dtype) + leaf_bf16.to(self.acc_dtype)).to(
                            cutlass.BFloat16
                        )
                    )
                elif virtual_region == 6:
                    a1.store(leaf_bf16)
                else:
                    p67 = (a1.load().to(self.acc_dtype) + leaf_bf16.to(self.acc_dtype)).to(
                        cutlass.BFloat16
                    )
                    q4567 = (a0.load().to(self.acc_dtype) + p67.to(self.acc_dtype)).to(
                        cutlass.BFloat16
                    )
                    cur.store(
                        (cur.load().to(self.acc_dtype) + q4567.to(self.acc_dtype)).to(
                            cutlass.BFloat16
                        )
                    )

    return Fp8TpTreeVirtualGemmKernel


def _get_gemm_runner(device_index: int, tp_size: int, spec: _Fp8TpTreeSpec) -> tuple[Any, Any, Any]:
    key = (device_index, tp_size, spec.name)
    cached = _GEMM_RUNNERS.get(key)
    if cached is not None:
        return cached
    with _COMPILE_LOCK:
        cached = _GEMM_RUNNERS.get(key)
        if cached is not None:
            return cached

        import cutlass
        import cutlass.cute as cute
        from quack.compile_utils import make_fake_stream
        from quack.cute_dsl_utils import get_max_active_clusters
        from quack.gemm_tvm_ffi_utils import make_fake_sf_tensor
        from quack.tile_scheduler import RasterOrderOption, TileSchedulerOptions

        from ..moe.sm100_swiglu import _patch_quack_sm100
        from ..linear import virtual_sm100 as virtual_sm100_mod
        from ..linear.virtual_sm100 import VirtualEpilogueArguments

        _patch_quack_sm100()
        dev = torch.device("cuda", device_index)
        with torch.cuda.device(dev):
            torch.cuda.current_stream(dev)
            max_clusters = get_max_active_clusters(spec.cluster_m * spec.cluster_n)
        sched_c = TileSchedulerOptions(
            max_active_clusters=cutlass.Int32(max_clusters),
            raster_order=RasterOrderOption.Heuristic,
            max_swizzle_size=cutlass.Int32(spec.max_swizzle),
        )
        sched_r = sched_c._replace(raster_order=None)
        epi_c = VirtualEpilogueArguments(debug=None)
        epi_r = VirtualEpilogueArguments(debug=None, add_to_output=None, rounding_mode=None)

        def _build() -> Any:
            kernel_cls = _build_fp8_tp_tree_kernel_class()
            kern = kernel_cls(tp_size=tp_size, spec=spec)
            ms = cute.sym_int()
            ns = cute.sym_int(divisibility=64)
            ks = cute.sym_int(divisibility=128)
            if spec.swap_ab:
                a_f = cute.runtime.make_fake_tensor(
                    cutlass.Float8E4M3FN, (ns, ks), stride=(ks, 1), assumed_align=16
                )
                b_f = cute.runtime.make_fake_tensor(
                    cutlass.Float8E4M3FN, (ms, ks), stride=(ks, 1), assumed_align=16
                )
                d_f = cute.runtime.make_fake_tensor(
                    cutlass.BFloat16, (ns, ms), stride=(1, ns), assumed_align=16
                )
            else:
                a_f = cute.runtime.make_fake_tensor(
                    cutlass.Float8E4M3FN, (ms, ks), stride=(ks, 1), assumed_align=16
                )
                b_f = cute.runtime.make_fake_tensor(
                    cutlass.Float8E4M3FN, (ns, ks), stride=(ks, 1), assumed_align=16
                )
                d_f = cute.runtime.make_fake_tensor(
                    cutlass.BFloat16, (ms, ns), stride=(ns, 1), assumed_align=16
                )
            sfa_f = make_fake_sf_tensor(cutlass.Float8E8M0FNU, None)
            sfb_f = make_fake_sf_tensor(cutlass.Float8E8M0FNU, None)
            with torch.cuda.device(device_index):
                return cute.compile(
                    kern,
                    a_f,
                    b_f,
                    d_f,
                    None,
                    epi_c,
                    sched_c,
                    None,
                    make_fake_stream(),
                    sfa_f,
                    sfb_f,
                    options=cute_compile_options("--enable-tvm-ffi"),
                )

        common_dir = Path(__file__).resolve().parents[1]
        compiled = load_or_compile_cute_aot(
            key_parts=(
                "sm100_fp8_tp_tree_gemm_sm100_v1",
                tp_size,
                spec.name,
                spec.tile_m,
                spec.tile_n,
                spec.cluster_m,
                spec.cluster_n,
                spec.swap_ab,
                spec.acc_stages,
                spec.epi_stages,
                spec.max_swizzle,
                max_clusters,
            ),
            source_files=(
                Path(__file__),
                Path(virtual_sm100_mod.__file__),
                common_dir / "cute_ptx_mem.py",
                common_dir / "cute_ptx_math.py",
            ),
            compile_options=cute_compile_options("--enable-tvm-ffi"),
            enable_tvm_ffi=True,
            build_fn=_build,
        )
        result = (compiled, epi_r, sched_r)
        _GEMM_RUNNERS[key] = result
        return result


def sm100_fp8_tp_tree_cute_prepare(
    device: torch.device | int | None = None,
    *,
    tp_sizes: tuple[int, ...] = (4,),
    include_f32_weight: bool = False,
) -> dict[str, Any]:
    """Precompile and AOT-cache SM100 CuTe FP8 O-projection quantizers and GEMM kernels."""
    if device is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    elif isinstance(device, int):
        dev = torch.device("cuda", device)
    else:
        dev = device
    if not is_sm100(dev):
        raise RuntimeError(f"sm100_fp8_tp_tree_cute_prepare requires SM100 CUDA device, got {dev}")
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    with torch.cuda.device(dev):
        _get_w_quant_runner(False)
        if include_f32_weight:
            _get_w_quant_runner(True)
        _get_x_quant_runner()
        compiled_specs: list[tuple[int, str]] = []
        for tp in tp_sizes:
            if tp not in SUPPORTED_FP8_TP_TREE_CUTE_TP_SIZES:
                raise ValueError(
                    f"Unsupported tp_size={tp}; expected in {SUPPORTED_FP8_TP_TREE_CUTE_TP_SIZES}"
                )
            for spec in _PRODUCTION_SPECS:
                _get_gemm_runner(dev_idx, tp, spec)
                compiled_specs.append((tp, spec.name))
    return {
        "device": str(dev),
        "tp_sizes": tuple(tp_sizes),
        "specs": tuple(compiled_specs),
        "include_f32_weight": bool(include_f32_weight),
    }


def _ensure_contig_aligned16(tensor: torch.Tensor) -> torch.Tensor:
    t = tensor if tensor.is_contiguous() else tensor.contiguous()
    if (t.data_ptr() & 15) != 0:
        t = t.clone(memory_format=torch.contiguous_format)
    return t


def sm100_fp8_tp_tree_cute_forward(
    x_2d: torch.Tensor,
    weight: torch.Tensor,
    out_2d: torch.Tensor,
    *,
    tp_size: int = 4,
) -> torch.Tensor:
    """Run fused SM100 CuTe FP8 W8A8 canonical K-tree O-projection for ``tp_size in {2, 4, 8}``.

    Caller guarantees ``x_2d`` is contiguous BF16 ``[M, K]``, ``weight`` is BF16/FP32 ``[N, K]``,
    ``out_2d`` is contiguous BF16 ``[M, N]``, ``K % (128 * tp_size) == 0``, and ``N >= 64, N % 64 == 0``.
    """
    if tp_size not in SUPPORTED_FP8_TP_TREE_CUTE_TP_SIZES:
        raise ValueError(
            f"sm100_fp8_tp_tree_cute_forward requires tp_size in "
            f"{SUPPORTED_FP8_TP_TREE_CUTE_TP_SIZES}, got {tp_size}"
        )
    m, k = int(x_2d.shape[0]), int(x_2d.shape[1])
    n = int(weight.shape[0])
    if m == 0:
        return out_2d

    dev = x_2d.device
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    need_dev_ctx = dev_idx != torch.cuda.current_device()
    dev_ctx = torch.cuda.device(dev) if need_dev_ctx else contextlib.nullcontext()

    with dev_ctx:
        w_contig = _ensure_contig_aligned16(weight)
        x_aligned = _ensure_contig_aligned16(x_2d)
        in_f32 = w_contig.dtype is torch.float32

        w_runner = _get_w_quant_runner(in_f32)
        x_runner = _get_x_quant_runner()

        rn = (n + 127) >> 7
        rk = k >> 7
        w_fp8, w_sf_i32 = alloc_fp8_stream_scratch(
            _W_SCRATCH_BY_STREAM,
            n,
            k,
            n * k,
            rn * rk * 128,
            (rn, rk, 128),
            (rk * 128, 128, 1),
            dev,
            dev_idx,
        )
        w_runner(w_contig, w_fp8, w_sf_i32)
        w_sf = w_sf_i32.view(torch.float8_e8m0fnu).view(rn, rk, 32, 4, 4)

        chunk_rows = min(m, _FP8_TP_TREE_CUTE_MAX_CHUNK_ROWS)
        for r0 in range(0, m, chunk_rows):
            r1 = min(m, r0 + chunk_rows)
            cur_m = r1 - r0
            x_chunk = x_aligned if (r0 == 0 and cur_m == m) else _ensure_contig_aligned16(x_aligned[r0:r1])
            out_chunk = out_2d if (r0 == 0 and cur_m == m) else out_2d[r0:r1]
            out_aligned = (out_chunk.data_ptr() & 15) == 0
            out_dst = (
                out_chunk
                if out_aligned
                else torch.empty((cur_m, n), dtype=torch.bfloat16, device=dev)
            )

            spec = _select_spec(cur_m, n, dev)
            gemm_fn, epi_args, sched_r = _get_gemm_runner(dev_idx, tp_size, spec)

            rm = (cur_m + 127) >> 7
            x_fp8, x_sf_i32 = alloc_fp8_stream_scratch(
                _X_SCRATCH_BY_STREAM,
                cur_m,
                k,
                cur_m * k,
                rm * rk * 128,
                (rm, rk, 128),
                (rk * 128, 128, 1),
                dev,
                dev_idx,
            )
            x_runner(x_chunk, x_fp8, x_sf_i32)
            x_sf = x_sf_i32.view(torch.float8_e8m0fnu).view(rm, rk, 32, 4, 4)

            if spec.swap_ab:
                gemm_fn(w_fp8, x_fp8, out_dst.t(), None, epi_args, sched_r, None, w_sf, x_sf)
            else:
                gemm_fn(x_fp8, w_fp8, out_dst, None, epi_args, sched_r, None, x_sf, w_sf)
            if not out_aligned:
                out_chunk.copy_(out_dst)

    return out_2d


def sm100_fp8_tp_tree_cute_p2p_overlap_forward(
    x_2d: torch.Tensor,
    weight: torch.Tensor,
    out_2d: torch.Tensor,
    ring: Any,
    *,
    tp_size: int = 4,
    num_chunks: int = 4,
    chunks: Any = None,
    n_ctas_override: int | None = None,
    last_ring: Any = None,
    last_n_ctas: int | None = None,
    residual: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused FP8 K-tree GEMM overlapped with chunked 0-ULP SymmP2P AllReduce (single weight quant)."""
    from ..dist_p2p import (
        _sm100_ar_ctas_for_device,
        apply_then_p2p_allreduce_overlap,
        p2p_allreduce_into,
    )

    if tp_size not in SUPPORTED_FP8_TP_TREE_CUTE_TP_SIZES:
        raise ValueError(
            f"sm100_fp8_tp_tree_cute_p2p_overlap_forward requires tp_size in "
            f"{SUPPORTED_FP8_TP_TREE_CUTE_TP_SIZES}, got {tp_size}"
        )
    m, k = int(x_2d.shape[0]), int(x_2d.shape[1])
    n = int(weight.shape[0])
    if m == 0:
        return out_2d

    if bool(getattr(ring.pool, "is_cross_host", False)):
        # Cross-host MNNVL: avoid multi-chunk launch skew & closure dispatch overhead on Grace CPU.
        sm100_fp8_tp_tree_cute_forward(x_2d, weight, out_2d, tp_size=tp_size)
        rgl = ring if ring.num_slots >= 3 else (last_ring if last_ring is not None else ring)
        cl = _sm100_ar_ctas_for_device(out_2d.device, is_cross_host=True)
        res_1d = None if residual is None else residual.view(-1)
        p2p_allreduce_into(
            rgl, out_2d.view(-1), out_2d.view(-1), m * n,
            is_capturing=False, residual=res_1d, n_ctas_override=cl,
        )
        return out_2d

    dev = x_2d.device
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    need_dev_ctx = dev_idx != torch.cuda.current_device()
    dev_ctx = torch.cuda.device(dev) if need_dev_ctx else contextlib.nullcontext()

    with dev_ctx:
        w_contig = _ensure_contig_aligned16(weight)
        x_aligned = _ensure_contig_aligned16(x_2d)
        in_f32 = w_contig.dtype is torch.float32
        w_runner = _get_w_quant_runner(in_f32)
        x_runner = _get_x_quant_runner()

        rn = (n + 127) >> 7
        rk = k >> 7
        w_fp8, w_sf_i32 = alloc_fp8_stream_scratch(
            _W_SCRATCH_BY_STREAM,
            n,
            k,
            n * k,
            rn * rk * 128,
            (rn, rk, 128),
            (rk * 128, 128, 1),
            dev,
            dev_idx,
        )
        w_runner(w_contig, w_fp8, w_sf_i32)
        w_sf = w_sf_i32.view(torch.float8_e8m0fnu).view(rn, rk, 32, 4, 4)

        def _produce_chunk(r0: int, r1: int, out_chunk: torch.Tensor) -> None:
            cur_m = r1 - r0
            x_chunk = x_aligned if (r0 == 0 and cur_m == m) else _ensure_contig_aligned16(x_aligned[r0:r1])
            out_aligned = (out_chunk.data_ptr() & 15) == 0
            out_dst = (
                out_chunk
                if out_aligned
                else torch.empty((cur_m, n), dtype=torch.bfloat16, device=dev)
            )
            spec = _select_spec(cur_m, n, dev)
            gemm_fn, epi_args, sched_r = _get_gemm_runner(dev_idx, tp_size, spec)
            rm = (cur_m + 127) >> 7
            x_fp8, x_sf_i32 = alloc_fp8_stream_scratch(
                _X_SCRATCH_BY_STREAM,
                cur_m,
                k,
                cur_m * k,
                rm * rk * 128,
                (rm, rk, 128),
                (rk * 128, 128, 1),
                dev,
                dev_idx,
            )
            x_runner(x_chunk, x_fp8, x_sf_i32)
            x_sf = x_sf_i32.view(torch.float8_e8m0fnu).view(rm, rk, 32, 4, 4)
            if spec.swap_ab:
                gemm_fn(w_fp8, x_fp8, out_dst.t(), None, epi_args, sched_r, None, w_sf, x_sf)
            else:
                gemm_fn(x_fp8, w_fp8, out_dst, None, epi_args, sched_r, None, x_sf, w_sf)
            if not out_aligned:
                out_chunk.copy_(out_dst)

        apply_then_p2p_allreduce_overlap(
            ring,
            out_2d,
            _produce_chunk,
            chunks=chunks,
            num_chunks=num_chunks,
            align_rows=128,
            residual=residual,
            n_ctas_override=n_ctas_override,
            last_ring=last_ring,
            last_n_ctas=last_n_ctas,
        )
    return out_2d


__all__ = [
    "SUPPORTED_FP8_TP_TREE_CUTE_TP_SIZES",
    "sm100_fp8_tp_tree_cute_forward",
    "sm100_fp8_tp_tree_cute_p2p_overlap_forward",
    "sm100_fp8_tp_tree_cute_prepare",
]
