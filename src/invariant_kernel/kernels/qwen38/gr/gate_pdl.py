# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""PDL gate-mix preserving the installed eager-numerics Inductor expression.

Sigmoid rounds to BF16, multiplication rounds to BF16, four FP32 values
fold in ascending group order, division by four then the final BF16 cast.
The independent normalized operand is loaded before waiting for up GEMM.

On SM100 (B200), forward dispatches to a 128-bit vectorized CuTe DSL PDL kernel
(``GrGatePdlSm100``) that preserves exact 0-ULP bitwise parity across all 65,536
BF16 bit patterns and ``M = 1..327,680+`` with 64-bit addressing.
"""

from __future__ import annotations

from pathlib import Path
import threading
from typing import Any

import torch
import triton
import triton.language as tl

from ...common.arch import is_sm100
from ...common.cute_aot_cache import load_or_compile_cute_aot
from ..spec import ALL_QWEN4_SPECS

_SMALL_M_WARP1_CUTOFF = 64
_CUTE_COMPILE_LOCK = threading.Lock()
_CUTE_RUNNERS: dict[tuple[int, int, int], Any] = {}
_CUTE_KERNEL_CLS: type | None = None
_SUPPORTED_HIDDEN_SIZES: frozenset[int] = frozenset(
    s.gr.hidden_size for s in ALL_QWEN4_SPECS
)
_SUPPORTED_HYPER_SIZES: frozenset[int] = frozenset(
    s.gr.hyper_hidden_size for s in ALL_QWEN4_SPECS
)


def _build_gr_gate_pdl_sm100_class() -> type:
    import cutlass
    import cutlass.cute as cute
    from cutlass._mlir.dialects import llvm
    from cutlass.cutlass_dsl import dsl_user_op

    from ...common.cute_ptx_mem import (
        ld_global_u32 as _gr_gate_ld_u32,
        ld_global_v4_u32 as _gr_gate_ld_v4_u32,
        st_global_u32 as _gr_gate_st_u32,
        st_global_v4_u32 as _gr_gate_st_v4_u32,
    )

    @dsl_user_op
    def _gate_mix_bf16x2(n0, n1, n2, n3, g0, g1, g2, g3, *, loc=None, ip=None):
        """Exact 0-ULP 4-stream BF16 sigmoid gate + ascending mean on 2 packed BF16 cols."""
        def _sig_block(g_reg: str, dst_reg: str, pfx: str) -> str:
            return (
                f"  mov.b32 {{{pfx}lo, {pfx}hi}}, {g_reg};\n"
                f"  cvt.f32.bf16 {pfx}fl, {pfx}lo;\n"
                f"  cvt.f32.bf16 {pfx}fh, {pfx}hi;\n"
                f"  sub.rn.f32 {pfx}nl, fz, {pfx}fl;\n"
                f"  sub.rn.f32 {pfx}nh, fz, {pfx}fh;\n"
                f"  mul.rn.f32 {pfx}el, {pfx}nl, 0f3FB8AA3B;\n"
                f"  mul.rn.f32 {pfx}eh, {pfx}nh, 0f3FB8AA3B;\n"
                f"  ex2.approx.f32 {pfx}xl, {pfx}el;\n"
                f"  ex2.approx.f32 {pfx}xh, {pfx}eh;\n"
                f"  add.rn.f32 {pfx}dl, {pfx}xl, fone;\n"
                f"  add.rn.f32 {pfx}dh, {pfx}xh, fone;\n"
                f"  div.full.f32 {pfx}rl, fone, {pfx}dl;\n"
                f"  div.full.f32 {pfx}rh, fone, {pfx}dh;\n"
                f"  cvt.rn.bf16x2.f32 {dst_reg}, {pfx}rh, {pfx}rl;\n"
            )

        asm = "{\n"
        asm += "  .reg .b16 a_lo, a_hi, b_lo, b_hi, c_lo, c_hi, d_lo, d_hi;\n"
        asm += "  .reg .b16 p0l, p0h, p1l, p1h, p2l, p2h, p3l, p3h;\n"
        asm += "  .reg .b32 s0, s1, s2, s3, p0, p1, p2, p3;\n"
        asm += "  .reg .f32 fz, fone, fq;\n"
        for pfx in ("a_", "b_", "c_", "d_"):
            asm += (
                f"  .reg .f32 {pfx}fl, {pfx}fh, {pfx}nl, {pfx}nh, {pfx}el, {pfx}eh,"
                f" {pfx}xl, {pfx}xh, {pfx}dl, {pfx}dh, {pfx}rl, {pfx}rh;\n"
            )
        asm += "  .reg .f32 q0l, q0h, q1l, q1h, acc0l, acc0h, acc1l, acc1h, acc2l, acc2h, outl, outh;\n"
        asm += "  mov.f32 fz, 0f00000000;\n"
        asm += "  mov.f32 fone, 0f3F800000;\n"
        asm += "  mov.f32 fq, 0f3E800000;\n"
        asm += _sig_block("$5", "s0", "a_")
        asm += "  mul.rn.bf16x2 p0, $1, s0;\n"
        asm += _sig_block("$6", "s1", "b_")
        asm += "  mul.rn.bf16x2 p1, $2, s1;\n"
        asm += _sig_block("$7", "s2", "c_")
        asm += "  mul.rn.bf16x2 p2, $3, s2;\n"
        asm += _sig_block("$8", "s3", "d_")
        asm += "  mul.rn.bf16x2 p3, $4, s3;\n"
        asm += "  mov.b32 {p0l, p0h}, p0;\n"
        asm += "  mov.b32 {p1l, p1h}, p1;\n"
        asm += "  mov.b32 {p2l, p2h}, p2;\n"
        asm += "  mov.b32 {p3l, p3h}, p3;\n"
        asm += "  cvt.f32.bf16 q0l, p0l; cvt.f32.bf16 q0h, p0h;\n"
        asm += "  cvt.f32.bf16 q1l, p1l; cvt.f32.bf16 q1h, p1h;\n"
        asm += "  add.rn.f32 acc0l, q0l, q1l; add.rn.f32 acc0h, q0h, q1h;\n"
        asm += "  add.rn.f32.bf16 acc1l, p2l, acc0l; add.rn.f32.bf16 acc1h, p2h, acc0h;\n"
        asm += "  add.rn.f32.bf16 acc2l, p3l, acc1l; add.rn.f32.bf16 acc2h, p3h, acc1h;\n"
        asm += "  mul.rn.f32 outl, acc2l, fq; mul.rn.f32 outh, acc2h, fq;\n"
        asm += "  cvt.rn.bf16x2.f32 $0, outh, outl;\n"
        asm += "}"
        return cutlass.Uint32(
            llvm.inline_asm(
                cutlass.Uint32.mlir_type,
                [
                    cutlass.Uint32(x).ir_value(loc=loc, ip=ip)
                    for x in (n0, n1, n2, n3, g0, g1, g2, g3)
                ],
                asm,
                "=r,r,r,r,r,r,r,r,r",
                has_side_effects=False,
                is_align_stack=False,
                loc=loc,
                ip=ip,
            )
        )

    class GrGatePdlSm100:
        """SM100 PDL gate-mix kernel: 32-bit low-latency small-M (`vec=2`) & 128-bit BW large-M (`vec=8`)."""

        def __init__(self, warps_per_cta: int, elems_per_thread: int = 8, hidden_size: int = 2560):
            assert elems_per_thread in (2, 8)
            assert hidden_size in _SUPPORTED_HIDDEN_SIZES
            self.warps_per_cta = warps_per_cta
            self.elems_per_thread = elems_per_thread
            self.hidden_size = int(hidden_size)
            self.stream_bytes = self.hidden_size * 2
            self.warps_per_row = self.hidden_size // 256
            self.threads_per_cta = warps_per_cta * 32
            self.cols_per_cta = self.threads_per_cta * elems_per_thread
            assert self.hidden_size % self.cols_per_cta == 0
            self.ctas_per_row = self.hidden_size // self.cols_per_cta

        @cute.jit
        def __call__(self, mN, mG, mO, stream):
            m = cute.size(mN, mode=[0])
            self.kernel(mN, mG, mO).launch(
                grid=(m * self.ctas_per_row, 1, 1),
                block=(self.threads_per_cta, 1, 1),
                stream=stream,
                use_pdl=True,
            )

        @cute.kernel
        def kernel(self, mN, mG, mO):
            tidx, _, _ = cute.arch.thread_idx()
            bidx, _, _ = cute.arch.block_idx()
            sn_bytes = cutlass.Int64(mN.stride[0]) * cutlass.Int64(2)
            sg_bytes = cutlass.Int64(mG.stride[0]) * cutlass.Int64(2)
            sb = self.stream_bytes

            if cutlass.const_expr(self.elems_per_thread == 2):
                bidx64 = cutlass.Int64(bidx)
                row = bidx64 // cutlass.Int64(self.ctas_per_row)
                chunk = bidx64 - row * cutlass.Int64(self.ctas_per_row)
                col_bytes = chunk * cutlass.Int64(self.cols_per_cta * 2) + cutlass.Int64(tidx * 4)
                np = mN.iterator.toint() + row * sn_bytes + col_bytes
                n0 = _gr_gate_ld_u32(np)
                n1 = _gr_gate_ld_u32(np + cutlass.Int64(sb))
                n2 = _gr_gate_ld_u32(np + cutlass.Int64(2 * sb))
                n3 = _gr_gate_ld_u32(np + cutlass.Int64(3 * sb))
                cute.arch.griddepcontrol_wait()
                gp = mG.iterator.toint() + row * sg_bytes + col_bytes
                g0 = _gr_gate_ld_u32(gp)
                g1 = _gr_gate_ld_u32(gp + cutlass.Int64(sb))
                g2 = _gr_gate_ld_u32(gp + cutlass.Int64(2 * sb))
                g3 = _gr_gate_ld_u32(gp + cutlass.Int64(3 * sb))
                o0 = _gate_mix_bf16x2(n0, n1, n2, n3, g0, g1, g2, g3)
                cute.arch.griddepcontrol_launch_dependents()
                op = mO.iterator.toint() + row * cutlass.Int64(sb) + col_bytes
                _gr_gate_st_u32(op, o0)
            else:
                warp_in_cta = tidx >> 5
                lane = tidx & 31
                gw = cutlass.Int64(bidx) * cutlass.Int64(self.warps_per_cta) + cutlass.Int64(
                    warp_in_cta
                )
                row = gw // cutlass.Int64(self.warps_per_row)
                chunk = gw - row * cutlass.Int64(self.warps_per_row)
                col_bytes = chunk * cutlass.Int64(512) + cutlass.Int64(lane * 16)

                np = mN.iterator.toint() + row * sn_bytes + col_bytes
                n0 = _gr_gate_ld_v4_u32(np)
                n1 = _gr_gate_ld_v4_u32(np + cutlass.Int64(sb))
                n2 = _gr_gate_ld_v4_u32(np + cutlass.Int64(2 * sb))
                n3 = _gr_gate_ld_v4_u32(np + cutlass.Int64(3 * sb))

                cute.arch.griddepcontrol_wait()

                gp = mG.iterator.toint() + row * sg_bytes + col_bytes
                g0 = _gr_gate_ld_v4_u32(gp)
                g1 = _gr_gate_ld_v4_u32(gp + cutlass.Int64(sb))
                g2 = _gr_gate_ld_v4_u32(gp + cutlass.Int64(2 * sb))
                g3 = _gr_gate_ld_v4_u32(gp + cutlass.Int64(3 * sb))

                o0 = _gate_mix_bf16x2(n0[0], n1[0], n2[0], n3[0], g0[0], g1[0], g2[0], g3[0])
                o1 = _gate_mix_bf16x2(n0[1], n1[1], n2[1], n3[1], g0[1], g1[1], g2[1], g3[1])
                o2 = _gate_mix_bf16x2(n0[2], n1[2], n2[2], n3[2], g0[2], g1[2], g2[2], g3[2])
                o3 = _gate_mix_bf16x2(n0[3], n1[3], n2[3], n3[3], g0[3], g1[3], g2[3], g3[3])

                cute.arch.griddepcontrol_launch_dependents()

                op = mO.iterator.toint() + row * cutlass.Int64(sb) + col_bytes
                _gr_gate_st_v4_u32(op, o0, o1, o2, o3)

    return GrGatePdlSm100


def _get_cute_gr_gate_runner(
    warps_per_cta: int, elems_per_thread: int, hidden_size: int = 2560
) -> Any:
    key = (warps_per_cta, elems_per_thread, int(hidden_size))
    runner = _CUTE_RUNNERS.get(key)
    if runner is not None:
        return runner
    with _CUTE_COMPILE_LOCK:
        runner = _CUTE_RUNNERS.get(key)
        if runner is not None:
            return runner

        def _build() -> Any:
            global _CUTE_KERNEL_CLS
            import cutlass
            import cutlass.cute as cute

            if _CUTE_KERNEL_CLS is None:
                _CUTE_KERNEL_CLS = _build_gr_gate_pdl_sm100_class()
            bf16 = cutlass.BFloat16
            hyper_size = 4 * hidden_size
            m_sym = cute.sym_int()
            mN = cute.runtime.make_fake_tensor(
                bf16, (m_sym, hyper_size), stride=(cute.sym_int(divisibility=8), 1), assumed_align=16
            )
            mG = cute.runtime.make_fake_tensor(
                bf16, (m_sym, hyper_size), stride=(cute.sym_int(divisibility=8), 1), assumed_align=16
            )
            mO = cute.runtime.make_fake_compact_tensor(
                bf16, (m_sym, hidden_size), stride_order=(1, 0), assumed_align=16
            )
            return cute.compile(
                _CUTE_KERNEL_CLS(warps_per_cta, elems_per_thread, hidden_size=hidden_size),
                mN,
                mG,
                mO,
                cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--enable-tvm-ffi",
            )

        common_dir = Path(__file__).resolve().parents[2] / "common"
        runner = load_or_compile_cute_aot(
            key_parts=(
                "qwen38_gr_gate_pdl_sm100_v3",
                warps_per_cta,
                elems_per_thread,
                int(hidden_size),
            ),
            source_files=(Path(__file__), common_dir / "cute_ptx_mem.py"),
            compile_options="--enable-tvm-ffi",
            cuda_arch="sm_100a",
            enable_tvm_ffi=True,
            build_fn=_build,
        )
        _CUTE_RUNNERS[key] = runner
        return runner


@triton.jit
def _gate(
    N,
    G,
    O,
    M,
    SN: tl.constexpr,
    SG: tl.constexpr,
    BLOCK: tl.constexpr,
    HIDDEN: tl.constexpr = 2560,
):
    ix = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    row, col = ix // HIDDEN, ix % HIDDEN
    live = row < M
    n_base = row * SN + col
    n0 = tl.load(N + n_base, live, 0).to(tl.float32)
    n1 = tl.load(N + n_base + HIDDEN, live, 0).to(tl.float32)
    n2 = tl.load(N + n_base + 2 * HIDDEN, live, 0).to(tl.float32)
    n3 = tl.load(N + n_base + 3 * HIDDEN, live, 0).to(tl.float32)
    tl.extra.cuda.gdc_wait()
    g_base = row * SG + col
    g0 = tl.load(G + g_base, live, 0).to(tl.float32)
    g1 = tl.load(G + g_base + HIDDEN, live, 0).to(tl.float32)
    g2 = tl.load(G + g_base + 2 * HIDDEN, live, 0).to(tl.float32)
    g3 = tl.load(G + g_base + 3 * HIDDEN, live, 0).to(tl.float32)
    s0 = tl.sigmoid(g0).to(tl.bfloat16).to(tl.float32)
    s1 = tl.sigmoid(g1).to(tl.bfloat16).to(tl.float32)
    s2 = tl.sigmoid(g2).to(tl.bfloat16).to(tl.float32)
    s3 = tl.sigmoid(g3).to(tl.bfloat16).to(tl.float32)
    p0 = (n0 * s0).to(tl.bfloat16).to(tl.float32)
    p1 = (n1 * s1).to(tl.bfloat16).to(tl.float32)
    p2 = (n2 * s2).to(tl.bfloat16).to(tl.float32)
    p3 = (n3 * s3).to(tl.bfloat16).to(tl.float32)
    out = tl.div_rn(((p0 + p1) + p2) + p3, 4.)
    tl.extra.cuda.gdc_launch_dependents()
    tl.store(O + ix, out, live)


@triton.jit
def _gate_bwd(
    N, G, DO, DN, DG,
    SN: tl.constexpr, SG: tl.constexpr, SDO: tl.constexpr,
    NEED_DN: tl.constexpr, NEED_DG: tl.constexpr, BLOCK: tl.constexpr,
    HIDDEN: tl.constexpr = 2560,
):
    pid = tl.program_id(0).to(tl.int64)
    chunks_per_row: tl.constexpr = HIDDEN // BLOCK
    row = pid // chunks_per_row
    col = (pid % chunks_per_row) * BLOCK + tl.arange(0, BLOCK)
    do_val = tl.load(DO + row * SDO + col).to(tl.float32) * 0.25
    g_base = row * SG + col
    g0 = tl.load(G + g_base).to(tl.float32)
    g1 = tl.load(G + g_base + HIDDEN).to(tl.float32)
    g2 = tl.load(G + g_base + 2 * HIDDEN).to(tl.float32)
    g3 = tl.load(G + g_base + 3 * HIDDEN).to(tl.float32)
    s0 = tl.sigmoid(g0).to(tl.bfloat16).to(tl.float32)
    s1 = tl.sigmoid(g1).to(tl.bfloat16).to(tl.float32)
    s2 = tl.sigmoid(g2).to(tl.bfloat16).to(tl.float32)
    s3 = tl.sigmoid(g3).to(tl.bfloat16).to(tl.float32)
    out_base = row * tl.full((), 4 * HIDDEN, tl.int64) + col
    if NEED_DN:
        tl.store(DN + out_base, (do_val * s0).to(tl.bfloat16))
        tl.store(DN + out_base + HIDDEN, (do_val * s1).to(tl.bfloat16))
        tl.store(DN + out_base + 2 * HIDDEN, (do_val * s2).to(tl.bfloat16))
        tl.store(DN + out_base + 3 * HIDDEN, (do_val * s3).to(tl.bfloat16))
    if NEED_DG:
        n_base = row * SN + col
        n0 = tl.load(N + n_base).to(tl.float32)
        n1 = tl.load(N + n_base + HIDDEN).to(tl.float32)
        n2 = tl.load(N + n_base + 2 * HIDDEN).to(tl.float32)
        n3 = tl.load(N + n_base + 3 * HIDDEN).to(tl.float32)
        tl.store(DG + out_base, (do_val * n0 * s0 * (1.0 - s0)).to(tl.bfloat16))
        tl.store(DG + out_base + HIDDEN, (do_val * n1 * s1 * (1.0 - s1)).to(tl.bfloat16))
        tl.store(DG + out_base + 2 * HIDDEN, (do_val * n2 * s2 * (1.0 - s2)).to(tl.bfloat16))
        tl.store(DG + out_base + 3 * HIDDEN, (do_val * n3 * s3 * (1.0 - s3)).to(tl.bfloat16))


def _can_use_sm100_cute(normalized: torch.Tensor, logits: torch.Tensor) -> bool:
    return (
        is_sm100(normalized.device)
        and (normalized.data_ptr() & 15) == 0
        and (logits.data_ptr() & 15) == 0
        and (normalized.stride(0) & 7) == 0
        and (logits.stride(0) & 7) == 0
    )


def gr_gate_pdl(normalized: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
    if normalized.ndim != 2 or int(normalized.shape[1]) not in _SUPPORTED_HYPER_SIZES:
        raise ValueError("GR gate PDL requires CUDA BF16 [M,8192] or [M,10240] operands")
    m = int(normalized.shape[0])
    hyper = int(normalized.shape[1])
    hidden = hyper // 4
    if (
        logits.shape != normalized.shape
        or normalized.dtype != torch.bfloat16
        or logits.dtype != normalized.dtype
        or not normalized.is_cuda
        or logits.device != normalized.device
        or normalized.stride(1) != 1
        or logits.stride(1) != 1
    ):
        raise ValueError("GR gate PDL requires CUDA BF16 [M,8192] or [M,10240] operands")
    out = torch.empty((m, hidden), device=normalized.device, dtype=normalized.dtype)
    if m == 0:
        return out
    torch.cuda.set_device(normalized.device)
    if _can_use_sm100_cute(normalized, logits):
        warps, elems = (4, 2) if m <= _SMALL_M_WARP1_CUTOFF else (2, 8)
        runner = _get_cute_gr_gate_runner(warps, elems, hidden_size=hidden)
        runner(normalized, logits, out)
        return out
    _gate[(triton.cdiv(m * hidden, 256),)](
        normalized,
        logits,
        out,
        m,
        normalized.stride(0),
        logits.stride(0),
        256,
        HIDDEN=hidden,
        num_warps=4,
        enable_fp_fusion=False,
        launch_pdl=True,
    )
    return out


def gr_gate_pdl_backward(
    normalized: torch.Tensor,
    logits: torch.Tensor,
    grad_out: torch.Tensor,
    *,
    need_dn: bool = True,
    need_dg: bool = True,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    if not need_dn and not need_dg:
        return None, None
    orig_shape = normalized.shape
    hyper = int(normalized.shape[-1])
    if hyper not in _SUPPORTED_HYPER_SIZES:
        raise ValueError(
            f"GR gate PDL backward requires width in {sorted(_SUPPORTED_HYPER_SIZES)}, got {hyper}"
        )
    hidden = hyper // 4
    chunks = hidden // 512
    n2 = normalized.reshape(-1, hyper)
    g2 = logits.reshape(-1, hyper)
    do2 = grad_out.reshape(-1, hidden)
    if do2.stride(1) != 1:
        do2 = do2.contiguous()
    m = n2.shape[0]
    dn = torch.empty(orig_shape, device=normalized.device, dtype=torch.bfloat16) if need_dn else None
    dg = torch.empty(orig_shape, device=logits.device, dtype=torch.bfloat16) if need_dg else None
    if m == 0:
        return dn, dg
    torch.cuda.set_device(normalized.device)
    dn_ptr = n2 if dn is None else dn.view(m, hyper)
    dg_ptr = g2 if dg is None else dg.view(m, hyper)
    _gate_bwd[(m * chunks,)](
        n2,
        g2,
        do2,
        dn_ptr,
        dg_ptr,
        n2.stride(0),
        g2.stride(0),
        do2.stride(0),
        NEED_DN=need_dn,
        NEED_DG=need_dg,
        BLOCK=512,
        HIDDEN=hidden,
        num_warps=2,
        enable_fp_fusion=False,
    )
    return dn, dg
