# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Fused SM100 gather/epilogue backward pass for SwiGLU routed MoE.

Parameterizes Gemma 4's SM100 gather/epilogue backward design for Qwen3.5
(E=256, K=8, H=2048, I=512) and Qwen3.8 (E=128/512, K=10, H=2560, I=640):
- Deterministic 2-pass Triton bitmatrix counting sort (CUDA Graph replay exact,
  skipping ids == -1 padded routes).
- Fused W2 dgrad + dSwiGLU epilogue with ColVecLoad scores and ColVecReduce
  droute, eliminating materialized weighted-dy and activation intermediates.
- Token-index A_idx gathered dW2/dW13 GEMMs directly to canonical layouts.
- Coalesced 2D gather-combine across K in (2, 4, 8, 10) reusing inverse map.
"""

from __future__ import annotations

import functools
import math

import torch
import triton
import triton.language as tl

from ..arch import is_sm100
from .gather_combine import (
    _gather_combine,
    _gather_combine_k8_1d,
    _inverse_route_permutation,
)
from .sm100_swiglu import (
    INKLING2_GATE_SOFTCAP,
    INKLING2_UP_SOFTCAP,
    W13_ACTIVATION_GEGLU,
    W13_ACTIVATION_SITU,
    W13_ACTIVATION_SWIGLU,
    _patch_quack_sm100,
    _resolve_w13_activation,
    sm100_swiglu_moe_forward,
    sm100_swiglu_moe_forward_with_state,
)
from .triton_sort import (
    _sm100_sort_v2_scan_cu,
    sm100_cast_expert_weights_bf16,
    sm100_sort_v2_hist_kernel,
    sm100_sort_v2_scatter_kernel,
)

try:
    import cutlass.cute as _cute
    from cutlass import BFloat16 as _BFloat16, Float32 as _Float32, const_expr as _const_expr
    from cutlass.cutlass_dsl import dsl_user_op as _dsl_user_op
    from quack.activation import dswiglu as _q_dswiglu
    from quack.activation import sigmoid as _q_sigmoid
    from quack.activation import tanh as _q_tanh
    from quack.epilogue.frontend import gemm_epilogue as _gemm_epilogue
    from quack.epilogue.frontend import pack as _epi_pack
    from quack.epilogue.frontend import unpack as _epi_unpack
    from quack.epilogue.ops import ColVecLoad as _ColVecLoad
    from quack.epilogue.ops import ColVecReduce as _ColVecReduce
    from quack.gemm_config import GemmConfig as _QuackGemmConfig
    from quack.gemm_interface import gemm_tuned as _quack_gemm_tuned

    _HAS_QUACK_BWD = True
except Exception:
    _cute = None
    _BFloat16 = None
    _Float32 = None
    _const_expr = None
    _dsl_user_op = None
    _q_dswiglu = None
    _q_sigmoid = None
    _q_tanh = None
    _gemm_epilogue = None
    _epi_pack = None
    _epi_unpack = None
    _ColVecLoad = None
    _ColVecReduce = None
    _QuackGemmConfig = None
    _quack_gemm_tuned = None
    _HAS_QUACK_BWD = False


def _resolve_bwd_activation(
    act: int | str = "swiglu",
    gate_softcap: float | None = None,
    up_softcap: float | None = None,
) -> tuple[str, float, float]:
    act_id, gc, uc = _resolve_w13_activation(act, gate_softcap, up_softcap)
    if act_id == W13_ACTIVATION_SITU:
        return "situ", gc, uc
    if act_id == W13_ACTIVATION_GEGLU:
        return "geglu", 0.0, 0.0
    return "swiglu", 0.0, 0.0


def situ_forward_backward_reference(
    gate: torch.Tensor,
    up: torch.Tensor,
    grad_out: torch.Tensor,
    *,
    gate_softcap: float = INKLING2_GATE_SOFTCAP,
    up_softcap: float = INKLING2_UP_SOFTCAP,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Analytical FP32/FP64 reference for SiTU forward + backward ``(dgate, dup, out)``."""
    compute_dtype = (
        torch.float64
        if (gate.dtype is torch.float64 or up.dtype is torch.float64 or grad_out.dtype is torch.float64)
        else torch.float32
    )
    g = gate.to(compute_dtype)
    u = up.to(compute_dtype)
    dout = grad_out.to(compute_dtype)
    sig = torch.sigmoid(g)
    if gate_softcap > 0.0:
        tg = torch.tanh(g / gate_softcap)
        g_cap = gate_softcap * tg
        sech2_g = 1.0 - tg * tg
    else:
        g_cap = g
        sech2_g = torch.ones_like(g)
    if up_softcap > 0.0:
        tu = torch.tanh(u / up_softcap)
        u_cap = up_softcap * tu
        sech2_u = 1.0 - tu * tu
    else:
        u_cap = u
        sech2_u = torch.ones_like(u)
    fg = g_cap * sig
    out = (fg * u_cap).to(gate.dtype)
    dfg = sech2_g * sig + fg * (1.0 - sig)
    dgate = ((dout * u_cap) * dfg).to(gate.dtype)
    dup = ((dout * fg) * sech2_u).to(up.dtype)
    return dgate, dup, out


if _HAS_QUACK_BWD:

    def _bf16_x2(v):
        if _const_expr(isinstance(v, tuple)):
            return (_Float32(_BFloat16(v[0])), _Float32(_BFloat16(v[1])))
        return _Float32(_BFloat16(v))

    @_dsl_user_op
    def _dgeglu_aten_bf16_c3_bf16(x, y, dout, *, loc=None, ip=None):
        c1 = math.sqrt(2.0 / math.pi)
        c2 = 0.044715 * c1
        c3 = 3.0 * c2
        d0 = _bf16_x2(dout)
        if _const_expr(not isinstance(x, tuple)):
            x2 = x * x
            t = _q_tanh(x * (c1 + c2 * x2), loc=loc, ip=ip)
            h = 0.5 + 0.5 * t
            g = _Float32(_BFloat16(x * h))
            sech2 = t * (-t) + 1.0
            dg = x * (sech2 * (c1 + c3 * x2)) * 0.5 + h
            dx = _bf16_x2(d0 * y) * dg
            dy = d0 * g
            out = _Float32(_BFloat16(g * y))
            return dx, dy, out
        x2 = _cute.arch.mul_packed_f32x2(x, x)
        z_in = _cute.arch.fma_packed_f32x2(x2, (c2, c2), (c1, c1))
        t = _q_tanh(_cute.arch.mul_packed_f32x2(x, z_in), loc=loc, ip=ip)
        h = _cute.arch.fma_packed_f32x2(t, (0.5, 0.5), (0.5, 0.5))
        g = _bf16_x2(_cute.arch.mul_packed_f32x2(x, h))
        sech2 = _cute.arch.fma_packed_f32x2(t, (-t[0], -t[1]), (1.0, 1.0))
        dz = _cute.arch.fma_packed_f32x2(x2, (c3, c3), (c1, c1))
        dg = _cute.arch.fma_packed_f32x2(
            _cute.arch.mul_packed_f32x2(x, _cute.arch.mul_packed_f32x2(sech2, dz)),
            (0.5, 0.5),
            h,
        )
        dx = _cute.arch.mul_packed_f32x2(_bf16_x2(_cute.arch.mul_packed_f32x2(d0, y)), dg)
        dy = _cute.arch.mul_packed_f32x2(d0, g)
        out = _bf16_x2(_cute.arch.mul_packed_f32x2(g, y))
        return dx, dy, out

    @_gemm_epilogue(
        outputs=("postact",),
        ops={"score": _ColVecLoad("score")},
        reduces={"dscore": _ColVecReduce("dscore", scaled=True)},
        mode="packed_cd_b16x2",
    )
    def _epi_dswiglu_full(acc, c, score):
        x, y = _epi_unpack(c)
        dx, dy, out = _q_dswiglu(x, y, acc * score)
        return {"D": _epi_pack(dx, dy), "postact": out * score, "dscore": (out, acc)}

    @_gemm_epilogue(
        outputs=("postact",),
        ops={"score": _ColVecLoad("score")},
        reduces=None,
        mode="packed_cd_b16x2",
    )
    def _epi_dswiglu_postact(acc, c, score):
        x, y = _epi_unpack(c)
        dx, dy, out = _q_dswiglu(x, y, acc * score)
        return {"D": _epi_pack(dx, dy), "postact": out * score}

    @_gemm_epilogue(
        outputs=(),
        ops={"score": _ColVecLoad("score")},
        reduces={"dscore": _ColVecReduce("dscore", scaled=True)},
        mode="packed_cd_b16x2",
    )
    def _epi_dswiglu_dscore(acc, c, score):
        x, y = _epi_unpack(c)
        dx, dy, out = _q_dswiglu(x, y, acc * score)
        return {"D": _epi_pack(dx, dy), "dscore": (out, acc)}

    @_gemm_epilogue(
        outputs=(),
        ops={"score": _ColVecLoad("score")},
        reduces=None,
        mode="packed_cd_b16x2",
    )
    def _epi_dswiglu_only(acc, c, score):
        x, y = _epi_unpack(c)
        dx, dy, _ = _q_dswiglu(x, y, acc * score)
        return {"D": _epi_pack(dx, dy)}

    @_gemm_epilogue(
        outputs=("postact",),
        ops={"score": _ColVecLoad("score")},
        reduces={"dscore": _ColVecReduce("dscore", scaled=True)},
        mode="packed_cd_b16x2",
    )
    def _epi_dgeglu_full(acc, c, score):
        x, y = _epi_unpack(c)
        dx, dy, out = _dgeglu_aten_bf16_c3_bf16(x, y, acc * score)
        return {"D": _epi_pack(dx, dy), "postact": out * score, "dscore": (out, acc)}

    @_gemm_epilogue(
        outputs=("postact",),
        ops={"score": _ColVecLoad("score")},
        reduces=None,
        mode="packed_cd_b16x2",
    )
    def _epi_dgeglu_postact(acc, c, score):
        x, y = _epi_unpack(c)
        dx, dy, out = _dgeglu_aten_bf16_c3_bf16(x, y, acc * score)
        return {"D": _epi_pack(dx, dy), "postact": out * score}

    @_gemm_epilogue(
        outputs=(),
        ops={"score": _ColVecLoad("score")},
        reduces={"dscore": _ColVecReduce("dscore", scaled=True)},
        mode="packed_cd_b16x2",
    )
    def _epi_dgeglu_dscore(acc, c, score):
        x, y = _epi_unpack(c)
        dx, dy, out = _dgeglu_aten_bf16_c3_bf16(x, y, acc * score)
        return {"D": _epi_pack(dx, dy), "dscore": (out, acc)}

    @_gemm_epilogue(
        outputs=(),
        ops={"score": _ColVecLoad("score")},
        reduces=None,
        mode="packed_cd_b16x2",
    )
    def _epi_dgeglu_only(acc, c, score):
        x, y = _epi_unpack(c)
        dx, dy, _ = _dgeglu_aten_bf16_c3_bf16(x, y, acc * score)
        return {"D": _epi_pack(dx, dy)}

    def _make_dsitu_op(gate_softcap: float, up_softcap: float):
        gc = float(gate_softcap)
        uc = float(up_softcap)
        inv_gc = 1.0 / gc if gc > 0.0 else 0.0
        inv_uc = 1.0 / uc if uc > 0.0 else 0.0

        @_dsl_user_op
        def _dsitu_bf16(x, y, dout, *, loc=None, ip=None):
            sig = _q_sigmoid(x, loc=loc, ip=ip)
            if _const_expr(not isinstance(x, tuple)):
                if _const_expr(gc > 0.0):
                    g_scaled = x * _Float32(inv_gc)
                    tg = _q_tanh(g_scaled, loc=loc, ip=ip)
                    g_cap = _Float32(gc) * tg
                    sech2_g = tg * (-tg) + _Float32(1.0)
                else:
                    g_cap = x
                    sech2_g = _Float32(1.0)
                if _const_expr(uc > 0.0):
                    u_scaled = y * _Float32(inv_uc)
                    tu = _q_tanh(u_scaled, loc=loc, ip=ip)
                    u_cap = _Float32(uc) * tu
                    sech2_u = tu * (-tu) + _Float32(1.0)
                else:
                    u_cap = y
                    sech2_u = _Float32(1.0)
                fg = g_cap * sig
                out = _Float32(_BFloat16(fg * u_cap))
                dfg = sech2_g * sig + fg * (_Float32(1.0) - sig)
                dg = (dout * u_cap) * dfg
                du = (dout * fg) * sech2_u
                return dg, du, out

            # Pure CuTe/QuACK packed f32x2 arith (zero llvm.inline_asm so QuACK's
            # `{cutlass.vectorize = true}` epilogue loop vectorizes cleanly on SM100).
            if _const_expr(gc > 0.0):
                g_scaled = _cute.arch.mul_packed_f32x2(x, (inv_gc, inv_gc))
                tg = _q_tanh(g_scaled, loc=loc, ip=ip)
                g_cap = _cute.arch.mul_packed_f32x2((gc, gc), tg)
                sech2_g = _cute.arch.fma_packed_f32x2(tg, (-tg[0], -tg[1]), (1.0, 1.0))
            else:
                g_cap = x
                sech2_g = (_Float32(1.0), _Float32(1.0))
            if _const_expr(uc > 0.0):
                u_scaled = _cute.arch.mul_packed_f32x2(y, (inv_uc, inv_uc))
                tu = _q_tanh(u_scaled, loc=loc, ip=ip)
                u_cap = _cute.arch.mul_packed_f32x2((uc, uc), tu)
                sech2_u = _cute.arch.fma_packed_f32x2(tu, (-tu[0], -tu[1]), (1.0, 1.0))
            else:
                u_cap = y
                sech2_u = (_Float32(1.0), _Float32(1.0))
            fg = _cute.arch.mul_packed_f32x2(g_cap, sig)
            out = _bf16_x2(_cute.arch.mul_packed_f32x2(fg, u_cap))
            one_minus_sig = _cute.arch.sub_packed_f32x2((1.0, 1.0), sig)
            dfg = _cute.arch.fma_packed_f32x2(
                sech2_g,
                sig,
                _cute.arch.mul_packed_f32x2(fg, one_minus_sig),
            )
            dg = _cute.arch.mul_packed_f32x2(_cute.arch.mul_packed_f32x2(dout, u_cap), dfg)
            du = _cute.arch.mul_packed_f32x2(_cute.arch.mul_packed_f32x2(dout, fg), sech2_u)
            return dg, du, out

        return _dsitu_bf16

    @functools.cache
    def _build_dsitu_epilogues(gate_softcap: float, up_softcap: float):
        dsitu_op = _make_dsitu_op(gate_softcap, up_softcap)

        @_gemm_epilogue(
            outputs=("postact",),
            ops={"score": _ColVecLoad("score")},
            reduces={"dscore": _ColVecReduce("dscore", scaled=True)},
            mode="packed_cd_b16x2",
        )
        def _epi_dsitu_full(acc, c, score):
            x, y = _epi_unpack(c)
            dx, dy, out = dsitu_op(x, y, acc * score)
            return {"D": _epi_pack(dx, dy), "postact": out * score, "dscore": (out, acc)}

        @_gemm_epilogue(
            outputs=("postact",),
            ops={"score": _ColVecLoad("score")},
            reduces=None,
            mode="packed_cd_b16x2",
        )
        def _epi_dsitu_postact(acc, c, score):
            x, y = _epi_unpack(c)
            dx, dy, out = dsitu_op(x, y, acc * score)
            return {"D": _epi_pack(dx, dy), "postact": out * score}

        @_gemm_epilogue(
            outputs=(),
            ops={"score": _ColVecLoad("score")},
            reduces={"dscore": _ColVecReduce("dscore", scaled=True)},
            mode="packed_cd_b16x2",
        )
        def _epi_dsitu_dscore(acc, c, score):
            x, y = _epi_unpack(c)
            dx, dy, out = dsitu_op(x, y, acc * score)
            return {"D": _epi_pack(dx, dy), "dscore": (out, acc)}

        @_gemm_epilogue(
            outputs=(),
            ops={"score": _ColVecLoad("score")},
            reduces=None,
            mode="packed_cd_b16x2",
        )
        def _epi_dsitu_only(acc, c, score):
            x, y = _epi_unpack(c)
            dx, dy, _ = dsitu_op(x, y, acc * score)
            return {"D": _epi_pack(dx, dy)}

        return (_epi_dsitu_full, _epi_dsitu_postact, _epi_dsitu_dscore, _epi_dsitu_only)

    (
        _epi_dsitu_full,
        _epi_dsitu_postact,
        _epi_dsitu_dscore,
        _epi_dsitu_only,
    ) = _build_dsitu_epilogues(INKLING2_GATE_SOFTCAP, INKLING2_UP_SOFTCAP)

else:
    _epi_dswiglu_full = None
    _epi_dswiglu_postact = None
    _epi_dswiglu_dscore = None
    _epi_dswiglu_only = None
    _epi_dgeglu_full = None
    _epi_dgeglu_postact = None
    _epi_dgeglu_dscore = None
    _epi_dgeglu_only = None
    _epi_dsitu_full = None
    _epi_dsitu_postact = None
    _epi_dsitu_dscore = None
    _epi_dsitu_only = None
    _build_dsitu_epilogues = None


def _select_dswiglu_epi(need_postact: bool, need_dscore: bool):
    if need_postact and need_dscore:
        return _epi_dswiglu_full
    if need_postact:
        return _epi_dswiglu_postact
    if need_dscore:
        return _epi_dswiglu_dscore
    return _epi_dswiglu_only


def _select_dgeglu_epi(need_postact: bool, need_dscore: bool):
    if need_postact and need_dscore:
        return _epi_dgeglu_full
    if need_postact:
        return _epi_dgeglu_postact
    if need_dscore:
        return _epi_dgeglu_dscore
    return _epi_dgeglu_only


def _select_dsitu_epi(
    need_postact: bool,
    need_dscore: bool,
    gate_softcap: float = INKLING2_GATE_SOFTCAP,
    up_softcap: float = INKLING2_UP_SOFTCAP,
):
    if gate_softcap == INKLING2_GATE_SOFTCAP and up_softcap == INKLING2_UP_SOFTCAP:
        epis = (_epi_dsitu_full, _epi_dsitu_postact, _epi_dsitu_dscore, _epi_dsitu_only)
    else:
        epis = _build_dsitu_epilogues(float(gate_softcap), float(up_softcap))
    if need_postact and need_dscore:
        return epis[0]
    if need_postact:
        return epis[1]
    if need_dscore:
        return epis[2]
    return epis[3]


@triton.jit
def _scatter_xy_by_token_k8_kernel(
    X,
    DY,
    Inverse,
    XS,
    DYS,
    M,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    UNMASKED_H: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    inv_base = tok * 8
    d0 = tl.load(Inverse + inv_base + 0).to(tl.int64)
    d1 = tl.load(Inverse + inv_base + 1).to(tl.int64)
    d2 = tl.load(Inverse + inv_base + 2).to(tl.int64)
    d3 = tl.load(Inverse + inv_base + 3).to(tl.int64)
    d4 = tl.load(Inverse + inv_base + 4).to(tl.int64)
    d5 = tl.load(Inverse + inv_base + 5).to(tl.int64)
    d6 = tl.load(Inverse + inv_base + 6).to(tl.int64)
    d7 = tl.load(Inverse + inv_base + 7).to(tl.int64)
    offs = tl.arange(0, BLOCK_H).to(tl.int64)
    xb = X + tok * H
    yb = DY + tok * H
    for h0 in tl.static_range(0, H, BLOCK_H):
        col = h0 + offs
        if UNMASKED_H:
            vx = tl.load(xb + col, eviction_policy="evict_first")
            vy = tl.load(yb + col, eviction_policy="evict_first")
            if d0 >= 0:
                tl.store(XS + d0 * H + col, vx)
                tl.store(DYS + d0 * H + col, vy)
            if d1 >= 0:
                tl.store(XS + d1 * H + col, vx)
                tl.store(DYS + d1 * H + col, vy)
            if d2 >= 0:
                tl.store(XS + d2 * H + col, vx)
                tl.store(DYS + d2 * H + col, vy)
            if d3 >= 0:
                tl.store(XS + d3 * H + col, vx)
                tl.store(DYS + d3 * H + col, vy)
            if d4 >= 0:
                tl.store(XS + d4 * H + col, vx)
                tl.store(DYS + d4 * H + col, vy)
            if d5 >= 0:
                tl.store(XS + d5 * H + col, vx)
                tl.store(DYS + d5 * H + col, vy)
            if d6 >= 0:
                tl.store(XS + d6 * H + col, vx)
                tl.store(DYS + d6 * H + col, vy)
            if d7 >= 0:
                tl.store(XS + d7 * H + col, vx)
                tl.store(DYS + d7 * H + col, vy)
        else:
            mk = col < H
            vx = tl.load(xb + col, mask=mk, eviction_policy="evict_first")
            vy = tl.load(yb + col, mask=mk, eviction_policy="evict_first")
            if d0 >= 0:
                tl.store(XS + d0 * H + col, vx, mask=mk)
                tl.store(DYS + d0 * H + col, vy, mask=mk)
            if d1 >= 0:
                tl.store(XS + d1 * H + col, vx, mask=mk)
                tl.store(DYS + d1 * H + col, vy, mask=mk)
            if d2 >= 0:
                tl.store(XS + d2 * H + col, vx, mask=mk)
                tl.store(DYS + d2 * H + col, vy, mask=mk)
            if d3 >= 0:
                tl.store(XS + d3 * H + col, vx, mask=mk)
                tl.store(DYS + d3 * H + col, vy, mask=mk)
            if d4 >= 0:
                tl.store(XS + d4 * H + col, vx, mask=mk)
                tl.store(DYS + d4 * H + col, vy, mask=mk)
            if d5 >= 0:
                tl.store(XS + d5 * H + col, vx, mask=mk)
                tl.store(DYS + d5 * H + col, vy, mask=mk)
            if d6 >= 0:
                tl.store(XS + d6 * H + col, vx, mask=mk)
                tl.store(DYS + d6 * H + col, vy, mask=mk)
            if d7 >= 0:
                tl.store(XS + d7 * H + col, vx, mask=mk)
                tl.store(DYS + d7 * H + col, vy, mask=mk)


@triton.jit
def _gather_droute_kernel(
    DScoreSorted, Inverse, DRoute, TK, BLOCK: tl.constexpr, num_sorted_rows=-1
):
    slot = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = slot < TK
    max_rows = tl.where(num_sorted_rows >= 0, num_sorted_rows, TK)
    idx = tl.load(Inverse + slot, mask=mask, other=-1)
    in_bounds = (idx >= 0) & (idx < max_rows)
    tl.device_assert(
        in_bounds | (idx == -1),
        "gather_droute: inverse index out of bounds",
        mask=mask,
    )
    valid = mask & in_bounds
    safe_idx = tl.where(valid, idx, 0)
    val = tl.load(DScoreSorted + safe_idx, mask=valid, other=0.0)
    tl.store(DRoute + slot, val, mask=mask)


@triton.jit
def _route_vjp_indexed_kernel(
    P, W, G, Inverse, DP, DW,
    H: tl.constexpr, K: tl.constexpr,
    GS0: tl.constexpr, GS1: tl.constexpr,
    NEED_DP: tl.constexpr, NEED_DW: tl.constexpr,
    FP32_WEIGHT: tl.constexpr, BLOCK: tl.constexpr,
    LANES: tl.constexpr,
    num_sorted_rows=-1,
):
    slot = tl.program_id(0)
    max_rows = tl.where(num_sorted_rows >= 0, num_sorted_rows, tl.num_programs(0))
    sorted_row = tl.load(Inverse + slot)
    valid = (sorted_row >= 0) & (sorted_row < max_rows)
    tl.device_assert(
        valid | (sorted_row == -1),
        "route_vjp_indexed: inverse sorted_row out of bounds",
    )
    safe_row = tl.where(valid, sorted_row, 0).to(tl.int64)
    token = (slot // K).to(tl.int64)
    col = tl.arange(0, BLOCK)
    g = tl.load(G + token * GS0 + col * GS1, col < H, 0).to(tl.float32)
    g = tl.where(valid, g, 0.0)
    if NEED_DW:
        if FP32_WEIGHT:
            lane = tl.arange(0, LANES)
            a0 = tl.full((LANES,), 0.0, tl.float32)
            a1 = tl.full((LANES,), 0.0, tl.float32)
            a2 = tl.full((LANES,), 0.0, tl.float32)
            a3 = tl.full((LANES,), 0.0, tl.float32)
            for i in range(triton.cdiv(H, 4 * LANES)):
                c = i * 4 * LANES + lane * 4
                p0 = tl.load(P + safe_row * H + c, valid & (c < H), 0).to(tl.float32)
                g0 = tl.load(G + token * GS0 + c * GS1, c < H, 0).to(tl.float32)
                a0 += tl.where(valid, p0 * g0, 0.0)
                p1 = tl.load(P + safe_row * H + c + 1, valid & (c + 1 < H), 0).to(tl.float32)
                g1 = tl.load(G + token * GS0 + (c + 1) * GS1, c + 1 < H, 0).to(tl.float32)
                a1 += tl.where(valid, p1 * g1, 0.0)
                p2 = tl.load(P + safe_row * H + c + 2, valid & (c + 2 < H), 0).to(tl.float32)
                g2 = tl.load(G + token * GS0 + (c + 2) * GS1, c + 2 < H, 0).to(tl.float32)
                a2 += tl.where(valid, p2 * g2, 0.0)
                p3 = tl.load(P + safe_row * H + c + 3, valid & (c + 3 < H), 0).to(tl.float32)
                g3 = tl.load(G + token * GS0 + (c + 3) * GS1, c + 3 < H, 0).to(tl.float32)
                a3 += tl.where(valid, p3 * g3, 0.0)
            total = ((a0 + a1) + a2) + a3
            for bit in tl.static_range(8, -1, -1):
                offset = 1 << bit
                if offset < LANES:
                    total += tl.gather(total, lane ^ offset, 0)
            value = tl.sum(tl.where(lane == 0, total, 0.0), 0)
        else:
            p = tl.load(P + safe_row * H + col, valid & (col < H), 0).to(tl.float32)
            product = tl.where(valid, p * g, 0.0)
            product = product.to(P.dtype.element_ty).to(tl.float32)
            value = tl.sum(product, 0)
        tl.store(DW + slot, value)
    if NEED_DP:
        weight = tl.load(W + slot).to(tl.float32)
        if valid:
            tl.store(DP + safe_row * H + col, g * weight, col < H)


@triton.jit
def _gather_combine_k1_1d(
    Sorted,
    Inverse,
    Output,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    num_sorted_rows=-1,
):
    token = tl.program_id(0).to(tl.int64)
    max_rows = tl.where(
        num_sorted_rows >= 0,
        num_sorted_rows + tl.zeros((), dtype=tl.int64),
        tl.num_programs(0).to(tl.int64),
    )
    col = (tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)).to(tl.int64)
    mask = col < H
    idx = tl.load(Inverse + token).to(tl.int64)
    valid = (idx >= 0) & (idx < max_rows)
    tl.device_assert(valid | (idx == -1), "gather_combine_k1: inverse index out of bounds")
    safe_idx = tl.where(valid, idx, 0)
    vals = tl.load(Sorted + safe_idx * H + col, mask=mask & valid, other=0.0)
    tl.store(Output + token * H + col, vals.to(Output.dtype.element_ty), mask=mask)


@triton.jit
def _gather_combine_k10_1d(
    Sorted,
    Inverse,
    Output,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    UNMASKED_H: tl.constexpr = False,
    num_sorted_rows=-1,
):
    token = tl.program_id(0).to(tl.int64)
    max_rows = tl.where(
        num_sorted_rows >= 0,
        num_sorted_rows + tl.zeros((), dtype=tl.int64),
        tl.num_programs(0).to(tl.int64) * 10,
    )
    inv_base = token * 10
    i0 = tl.load(Inverse + inv_base + 0).to(tl.int64)
    i4 = tl.load(Inverse + inv_base + 4).to(tl.int64)
    i1 = tl.load(Inverse + inv_base + 1).to(tl.int64)
    i5 = tl.load(Inverse + inv_base + 5).to(tl.int64)
    i2 = tl.load(Inverse + inv_base + 2).to(tl.int64)
    i6 = tl.load(Inverse + inv_base + 6).to(tl.int64)
    i3 = tl.load(Inverse + inv_base + 3).to(tl.int64)
    i7 = tl.load(Inverse + inv_base + 7).to(tl.int64)
    i8 = tl.load(Inverse + inv_base + 8).to(tl.int64)
    i9 = tl.load(Inverse + inv_base + 9).to(tl.int64)
    m0 = (i0 >= 0) & (i0 < max_rows)
    m4 = (i4 >= 0) & (i4 < max_rows)
    m1 = (i1 >= 0) & (i1 < max_rows)
    m5 = (i5 >= 0) & (i5 < max_rows)
    m2 = (i2 >= 0) & (i2 < max_rows)
    m6 = (i6 >= 0) & (i6 < max_rows)
    m3 = (i3 >= 0) & (i3 < max_rows)
    m7 = (i7 >= 0) & (i7 < max_rows)
    m8 = (i8 >= 0) & (i8 < max_rows)
    m9 = (i9 >= 0) & (i9 < max_rows)
    tl.device_assert(
        (m0 | (i0 == -1))
        & (m1 | (i1 == -1))
        & (m2 | (i2 == -1))
        & (m3 | (i3 == -1))
        & (m4 | (i4 == -1))
        & (m5 | (i5 == -1))
        & (m6 | (i6 == -1))
        & (m7 | (i7 == -1))
        & (m8 | (i8 == -1))
        & (m9 | (i9 == -1)),
        "gather_combine_k10: inverse row index out of bounds",
    )
    z0 = tl.zeros_like(i0)
    r0 = tl.where(m0, i0, z0) * H
    r4 = tl.where(m4, i4, z0) * H
    r1 = tl.where(m1, i1, z0) * H
    r5 = tl.where(m5, i5, z0) * H
    r2 = tl.where(m2, i2, z0) * H
    r6 = tl.where(m6, i6, z0) * H
    r3 = tl.where(m3, i3, z0) * H
    r7 = tl.where(m7, i7, z0) * H
    r8 = tl.where(m8, i8, z0) * H
    r9 = tl.where(m9, i9, z0) * H
    for c0 in range(0, H, BLOCK_H):
        col = c0 + tl.arange(0, BLOCK_H)
        col64 = col.to(tl.int64)
        if UNMASKED_H:
            x0 = tl.load(Sorted + r0 + col64, mask=m0, other=0.0)
            x4 = tl.load(Sorted + r4 + col64, mask=m4, other=0.0)
            x1 = tl.load(Sorted + r1 + col64, mask=m1, other=0.0)
            x5 = tl.load(Sorted + r5 + col64, mask=m5, other=0.0)
            x2 = tl.load(Sorted + r2 + col64, mask=m2, other=0.0)
            x6 = tl.load(Sorted + r6 + col64, mask=m6, other=0.0)
            x3 = tl.load(Sorted + r3 + col64, mask=m3, other=0.0)
            x7 = tl.load(Sorted + r7 + col64, mask=m7, other=0.0)
            x8 = tl.load(Sorted + r8 + col64, mask=m8, other=0.0)
            x9 = tl.load(Sorted + r9 + col64, mask=m9, other=0.0)
        else:
            col_mask = col < H
            x0 = tl.load(Sorted + r0 + col64, mask=col_mask & m0, other=0.0)
            x4 = tl.load(Sorted + r4 + col64, mask=col_mask & m4, other=0.0)
            x1 = tl.load(Sorted + r1 + col64, mask=col_mask & m1, other=0.0)
            x5 = tl.load(Sorted + r5 + col64, mask=col_mask & m5, other=0.0)
            x2 = tl.load(Sorted + r2 + col64, mask=col_mask & m2, other=0.0)
            x6 = tl.load(Sorted + r6 + col64, mask=col_mask & m6, other=0.0)
            x3 = tl.load(Sorted + r3 + col64, mask=col_mask & m3, other=0.0)
            x7 = tl.load(Sorted + r7 + col64, mask=col_mask & m7, other=0.0)
            x8 = tl.load(Sorted + r8 + col64, mask=col_mask & m8, other=0.0)
            x9 = tl.load(Sorted + r9 + col64, mask=col_mask & m9, other=0.0)
        s = (x0.to(tl.float32) + x4.to(tl.float32)) + (x1.to(tl.float32) + x5.to(tl.float32))
        q = (x2.to(tl.float32) + x6.to(tl.float32)) + (x3.to(tl.float32) + x7.to(tl.float32))
        total = (s + q) + (x8.to(tl.float32) + x9.to(tl.float32))
        total = tl.where(total == 0, 0.0, total)
        if UNMASKED_H:
            tl.store(Output + token * H + col64, total.to(Output.dtype.element_ty))
        else:
            tl.store(Output + token * H + col64, total.to(Output.dtype.element_ty), mask=col < H)


def sm100_gather_combine(
    sorted_rows: torch.Tensor,
    order: torch.Tensor,
    *,
    top_k: int = 8,
    inverse: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Coalesced 2D gather-combine supporting K in (1, 2, 4, 8, 10) and -1 invalid slots."""
    if (
        sorted_rows.ndim != 2
        or sorted_rows.dtype != torch.bfloat16
        or not sorted_rows.is_cuda
        or not sorted_rows.is_contiguous()
    ):
        raise ValueError("gather combine requires contiguous CUDA BF16 [routes, hidden]")
    if (
        top_k not in (1, 2, 4, 8, 10)
        or order.ndim != 1
        or order.numel() != sorted_rows.shape[0]
        or order.numel() % top_k
        or not order.is_contiguous()
        or order.dtype not in (torch.int32, torch.int64)
        or order.device != sorted_rows.device
    ):
        raise ValueError("gather combine requires a contiguous integer route permutation")
    if inverse is not None and (
        inverse.ndim != 1
        or inverse.numel() != sorted_rows.shape[0]
        or not inverse.is_contiguous()
        or inverse.dtype not in (torch.int32, torch.int64)
        or inverse.device != sorted_rows.device
    ):
        raise ValueError("gather combine inverse must match sorted row count on the same device")
    if not is_sm100(sorted_rows.device):
        raise ValueError("gather combine requires B200/SM100")

    rows, width = sorted_rows.shape
    tokens = rows // top_k
    if out is not None:
        if (
            out.shape != (tokens, width)
            or out.dtype != sorted_rows.dtype
            or out.device != sorted_rows.device
            or not out.is_contiguous()
        ):
            raise ValueError("gather combine out must match contiguous [tokens, hidden] BF16 buffer")
        output = out
    else:
        output = torch.empty((tokens, width), device=sorted_rows.device, dtype=sorted_rows.dtype)
    if not rows:
        return output
    if inverse is None:
        inverse = torch.full((rows,), -1, device=order.device, dtype=torch.int32)
        _inverse_route_permutation[(triton.cdiv(rows, 256),)](order, inverse, rows, 256)
    block_h = min(1024, max(16, triton.next_power_of_2(width)))
    if top_k == 1:
        _gather_combine_k1_1d[(tokens, triton.cdiv(width, block_h))](
            sorted_rows, inverse, output, width, block_h,
            num_sorted_rows=rows, num_warps=4,
        )
    elif top_k == 8:
        _gather_combine_k8_1d[(tokens,)](
            sorted_rows, inverse, output, width, block_h,
            num_sorted_rows=rows, num_warps=4, enable_fp_fusion=False,
        )
    elif top_k == 10:
        if width % 512 == 0:
            k10_bh, k10_warps, unmasked_h = 512, 2, True
        else:
            k10_bh, k10_warps, unmasked_h = min(512, block_h), 4, (width % min(512, block_h) == 0)
        _gather_combine_k10_1d[(tokens,)](
            sorted_rows, inverse, output, width, k10_bh,
            UNMASKED_H=unmasked_h, num_sorted_rows=rows,
            num_warps=k10_warps, enable_fp_fusion=False,
        )
    else:
        _gather_combine[(tokens, triton.cdiv(width, block_h))](
            sorted_rows, inverse, output, width, top_k, block_h,
            num_sorted_rows=rows, num_warps=4, enable_fp_fusion=False,
        )
    return output


def _bitmatrix_moe_sort(
    ids_2d,
    weights_2d,
    num_experts,
    *,
    expert_offset=0,
    store_order: bool = True,
    scores_fp32: bool = False,
):
    tokens, top_k = ids_2d.shape
    total_routes = tokens * top_k
    dev = ids_2d.device
    score_dtype = torch.float32 if scores_fp32 else weights_2d.dtype
    if num_experts > 512 or top_k > 1024:
        flat_ids = ids_2d.reshape(-1) - expert_offset
        valid = (flat_ids >= 0) & (flat_ids < num_experts)
        mapped = torch.where(valid, flat_ids, num_experts)
        expert_ids, order_long = torch.sort(mapped, stable=True)
        order = order_long.int()
        rows = torch.div(order, top_k, rounding_mode="floor")
        counts = torch.histc(
            torch.where(valid, flat_ids, -1).int(),
            bins=num_experts, min=0, max=num_experts - 1,
        )
        cu = torch.cat((torch.zeros(1, device=dev, dtype=torch.int32), counts.cumsum(0, dtype=torch.int32)))
        inverse = torch.full((total_routes,), -1, device=dev, dtype=torch.int32)
        valid_sorted = expert_ids < num_experts
        slots = torch.arange(total_routes, device=dev, dtype=torch.int32)
        inverse.scatter_(0, torch.where(valid_sorted, order_long, 0), torch.where(valid_sorted, slots, -1))
        sorted_scores = weights_2d.reshape(-1)[order_long].to(score_dtype).contiguous()
        return cu, rows, (order if store_order else rows), inverse, sorted_scores

    e_bins = max(4, triton.next_power_of_2(num_experts + 1))
    e_pow2 = max(2, triton.next_power_of_2(num_experts))
    k_pow2 = max(1, triton.next_power_of_2(top_k))
    # tpb=32 quadruples CTA count over 128 on SM100 (e.g. M=512: 16 vs 4 CTAs, -4.1us sort).
    tokens_per_block = max(1, min(32 if tokens <= 2048 else 128, 1024 // k_pow2))
    n_tiles = triton.cdiv(tokens, tokens_per_block)
    tile_counts = torch.empty((n_tiles, num_experts), dtype=torch.int32, device=dev)
    cu = torch.empty((num_experts + 1,), dtype=torch.int32, device=dev)
    rows = torch.empty((total_routes,), dtype=torch.int32, device=dev)
    order = torch.empty((total_routes,), dtype=torch.int32, device=dev) if store_order else rows
    inverse = torch.empty((total_routes,), dtype=torch.int32, device=dev)
    sorted_scores = torch.empty((total_routes,), dtype=score_dtype, device=dev)

    sm100_sort_v2_hist_kernel[(n_tiles,)](
        ids_2d, tile_counts, tokens, num_experts, tokens_per_block,
        k_pow2, top_k, e_bins, EXPERT_OFFSET=expert_offset,
    )
    _sm100_sort_v2_scan_cu(tile_counts, cu, n_tiles, num_experts, e_pow2)
    sm100_sort_v2_scatter_kernel[(n_tiles,)](
        ids_2d, weights_2d, tile_counts, cu, order, rows, inverse, sorted_scores,
        tokens, num_experts, k_pow2, top_k, tokens_per_block,
        EXPERT_OFFSET=expert_offset, STORE_ORDER=store_order, STORE_SCORES=True,
    )
    return cu, rows, order, inverse, sorted_scores


def _sm100_gemm_config(
    op_kind: str,
    tokens: int,
    hidden_dim: int,
    out_fp32: bool = False,
    num_experts: int = 0,
    *,
    act: str = "swiglu",
):
    if act == "geglu":
        if op_kind == "fc1":
            if tokens <= 4096:
                return _QuackGemmConfig(tile_m=128, tile_n=256, pingpong=False, is_dynamic_persistent=True,
                                        cluster_m=1, cluster_n=1, max_swizzle_size=8, device_capacity=10, use_tma_gather=True)
            if tokens <= 8192:
                return _QuackGemmConfig(tile_m=256, tile_n=512, pingpong=False, is_dynamic_persistent=True,
                                        cluster_m=2, cluster_n=1, max_swizzle_size=8, device_capacity=10, use_tma_gather=True)
            if tokens <= 16384:
                return _QuackGemmConfig(tile_m=256, tile_n=256, pingpong=False, is_dynamic_persistent=True,
                                        cluster_m=2, cluster_n=1, max_swizzle_size=8, device_capacity=10, use_tma_gather=True)
            if tokens <= 65536:
                return _QuackGemmConfig(tile_m=256, tile_n=256, pingpong=False, is_dynamic_persistent=False,
                                        cluster_m=2, cluster_n=1, max_swizzle_size=16, device_capacity=10, use_tma_gather=True)
            return _QuackGemmConfig(tile_m=256, tile_n=256, pingpong=False, is_dynamic_persistent=True,
                                    cluster_m=2, cluster_n=1, max_swizzle_size=8, device_capacity=10, use_tma_gather=True)
        if op_kind == "epi":
            if tokens <= 2048:
                return _QuackGemmConfig(tile_m=128, tile_n=256, pingpong=False, is_dynamic_persistent=False,
                                        cluster_m=1, cluster_n=1, max_swizzle_size=8, device_capacity=10, use_tma_gather=True)
            return _QuackGemmConfig(tile_m=256, tile_n=256, pingpong=False, is_dynamic_persistent=False,
                                    cluster_m=2, cluster_n=1, max_swizzle_size=8, device_capacity=10, use_tma_gather=True)
        if op_kind == "dw2":
            if out_fp32 and tokens <= 1024:
                return _QuackGemmConfig(tile_m=128, tile_n=128, pingpong=False, is_dynamic_persistent=True,
                                        cluster_m=1, cluster_n=1, max_swizzle_size=8, device_capacity=10, use_tma_gather=False)
            if tokens <= 1024:
                return _QuackGemmConfig(tile_m=128, tile_n=256, pingpong=False, is_dynamic_persistent=True,
                                        cluster_m=1, cluster_n=1, max_swizzle_size=8, device_capacity=10, use_tma_gather=False)
            if tokens <= 8192:
                return _QuackGemmConfig(tile_m=256, tile_n=256, pingpong=False, is_dynamic_persistent=True,
                                        cluster_m=2, cluster_n=1, max_swizzle_size=8, device_capacity=10, use_tma_gather=False)
            if tokens <= 32768:
                return _QuackGemmConfig(tile_m=256, tile_n=256, pingpong=False, is_dynamic_persistent=True,
                                        cluster_m=2, cluster_n=1, max_swizzle_size=16, device_capacity=10, use_tma_gather=False)
            return _QuackGemmConfig(tile_m=256, tile_n=256, pingpong=False, is_dynamic_persistent=True,
                                    cluster_m=2, cluster_n=1, max_swizzle_size=8, device_capacity=10,
                                    use_tma_gather=not out_fp32)
        if op_kind == "dw13":
            if out_fp32 and tokens <= 1024:
                return _QuackGemmConfig(tile_m=128, tile_n=128, pingpong=False, is_dynamic_persistent=True,
                                        cluster_m=1, cluster_n=1, max_swizzle_size=8, device_capacity=10, use_tma_gather=False)
            if tokens <= 1024:
                return _QuackGemmConfig(tile_m=128, tile_n=256, pingpong=False, is_dynamic_persistent=False,
                                        cluster_m=1, cluster_n=1, max_swizzle_size=8, device_capacity=10, use_tma_gather=False)
            if tokens <= 8192:
                return _QuackGemmConfig(tile_m=256, tile_n=256, pingpong=False, is_dynamic_persistent=True,
                                        cluster_m=2, cluster_n=1, max_swizzle_size=8, device_capacity=10, use_tma_gather=False)
            if tokens <= 32768:
                return _QuackGemmConfig(tile_m=256, tile_n=256, pingpong=False, is_dynamic_persistent=True,
                                        cluster_m=2, cluster_n=1, max_swizzle_size=16, device_capacity=10, use_tma_gather=False)
            return _QuackGemmConfig(tile_m=256, tile_n=256, pingpong=False, is_dynamic_persistent=True,
                                    cluster_m=2, cluster_n=1, max_swizzle_size=16, device_capacity=10,
                                    use_tma_gather=not out_fp32)
        if op_kind == "dx":
            if tokens <= 1024:
                return _QuackGemmConfig(tile_m=128, tile_n=192, pingpong=False, is_dynamic_persistent=True,
                                        cluster_m=1, cluster_n=2, max_swizzle_size=8, device_capacity=10, use_tma_gather=False)
            if tokens <= 8192:
                return _QuackGemmConfig(tile_m=256, tile_n=256, pingpong=False, is_dynamic_persistent=True,
                                        cluster_m=2, cluster_n=1, max_swizzle_size=8, device_capacity=10, use_tma_gather=False)
            return _QuackGemmConfig(tile_m=256, tile_n=256, pingpong=False, is_dynamic_persistent=True,
                                    cluster_m=2, cluster_n=1, max_swizzle_size=16, device_capacity=10, use_tma_gather=False)
        return None
    is_q38 = hidden_dim == 2560
    is_glm5 = hidden_dim == 6144
    is_q38_complete = is_q38 and num_experts >= 512
    if op_kind == "fc1":
        if is_glm5 and 512 < tokens <= 4096:
            return _QuackGemmConfig(tile_m=256, tile_n=256, pingpong=False, is_dynamic_persistent=True,
                                    cluster_m=2, cluster_n=1, max_swizzle_size=8, device_capacity=10, use_tma_gather=True)
        if is_q38_complete:
            if tokens <= 6144:
                return _QuackGemmConfig(tile_m=128, tile_n=256, pingpong=False, is_dynamic_persistent=True,
                                        cluster_m=1, cluster_n=1, max_swizzle_size=8, device_capacity=10, use_tma_gather=True)
            if tokens <= 12288:
                return _QuackGemmConfig(tile_m=256, tile_n=512, pingpong=False, is_dynamic_persistent=True,
                                        cluster_m=2, cluster_n=1, max_swizzle_size=8, device_capacity=10, use_tma_gather=True)
            if tokens <= 24576:
                return _QuackGemmConfig(tile_m=128, tile_n=256, pingpong=False, is_dynamic_persistent=True,
                                        cluster_m=1, cluster_n=1, max_swizzle_size=8, device_capacity=10, use_tma_gather=True)
            return _QuackGemmConfig(tile_m=256, tile_n=256, pingpong=False, is_dynamic_persistent=True,
                                    cluster_m=2, cluster_n=1, max_swizzle_size=8, device_capacity=10, use_tma_gather=True)
        if is_q38:
            if tokens <= 1024:
                return _QuackGemmConfig(tile_m=128, tile_n=256, pingpong=False, is_dynamic_persistent=True,
                                        cluster_m=1, cluster_n=1, max_swizzle_size=8, device_capacity=10, use_tma_gather=True)
            if tokens <= 4096:
                return _QuackGemmConfig(tile_m=256, tile_n=512, pingpong=False, is_dynamic_persistent=True,
                                        cluster_m=2, cluster_n=1, max_swizzle_size=8, device_capacity=10, use_tma_gather=True)
            if tokens <= 8192:
                return _QuackGemmConfig(tile_m=256, tile_n=256, pingpong=False, is_dynamic_persistent=True,
                                        cluster_m=2, cluster_n=1, max_swizzle_size=8, device_capacity=10, use_tma_gather=False)
            return _QuackGemmConfig(tile_m=256, tile_n=256, pingpong=False, is_dynamic_persistent=True,
                                    cluster_m=2, cluster_n=1, max_swizzle_size=8, device_capacity=10, use_tma_gather=True)
        if tokens <= 1024:
            return _QuackGemmConfig(tile_m=256, tile_n=512, pingpong=False, is_dynamic_persistent=True,
                                    cluster_m=2, cluster_n=1, max_swizzle_size=16, device_capacity=10, use_tma_gather=False)
        if tokens <= 4096:
            return _QuackGemmConfig(tile_m=128, tile_n=256, pingpong=False, is_dynamic_persistent=True,
                                    cluster_m=1, cluster_n=1, max_swizzle_size=8, device_capacity=10, use_tma_gather=True)
        if tokens <= 8192:
            return _QuackGemmConfig(tile_m=256, tile_n=512, pingpong=False, is_dynamic_persistent=True,
                                    cluster_m=2, cluster_n=1, max_swizzle_size=16, device_capacity=10, use_tma_gather=True)
        return _QuackGemmConfig(tile_m=256, tile_n=256, pingpong=False, is_dynamic_persistent=True,
                                cluster_m=2, cluster_n=1, max_swizzle_size=8, device_capacity=10, use_tma_gather=True)
    if op_kind == "epi":
        if is_glm5 and tokens > 512:
            return _QuackGemmConfig(tile_m=256, tile_n=256, pingpong=False, is_dynamic_persistent=True,
                                    cluster_m=2, cluster_n=1, max_swizzle_size=8, device_capacity=10, use_tma_gather=True)
        if is_q38_complete:
            if tokens <= 24576:
                return _QuackGemmConfig(tile_m=128, tile_n=256, pingpong=False, is_dynamic_persistent=True,
                                        cluster_m=1, cluster_n=1, max_swizzle_size=8, device_capacity=10, use_tma_gather=True)
            return _QuackGemmConfig(tile_m=256, tile_n=256, pingpong=False, is_dynamic_persistent=True,
                                    cluster_m=2, cluster_n=1, max_swizzle_size=8, device_capacity=10, use_tma_gather=True)
        if tokens <= 2048:
            return _QuackGemmConfig(tile_m=128, tile_n=256, pingpong=False, is_dynamic_persistent=True,
                                    cluster_m=1, cluster_n=1, max_swizzle_size=8, device_capacity=10, use_tma_gather=not is_q38)
        if tokens <= 8192 and not is_q38:
            return _QuackGemmConfig(tile_m=128, tile_n=256, pingpong=False, is_dynamic_persistent=True,
                                    cluster_m=1, cluster_n=1, max_swizzle_size=8, device_capacity=10, use_tma_gather=True)
        return _QuackGemmConfig(tile_m=256, tile_n=256, pingpong=False, is_dynamic_persistent=True,
                                cluster_m=2, cluster_n=1, max_swizzle_size=8, device_capacity=10, use_tma_gather=True)
    if op_kind == "dw2":
        if is_glm5 and 512 < tokens <= 2048:
            return _QuackGemmConfig(tile_m=256, tile_n=256, pingpong=False, is_dynamic_persistent=True,
                                    cluster_m=2, cluster_n=1, max_swizzle_size=8, device_capacity=10, use_tma_gather=False)
        if out_fp32 and tokens <= 1024:
            return _QuackGemmConfig(tile_m=128, tile_n=128, pingpong=False, is_dynamic_persistent=True,
                                    cluster_m=1, cluster_n=1, max_swizzle_size=8, device_capacity=10, use_tma_gather=False)
        if not out_fp32 and is_q38 and 4096 < tokens <= 12288:
            return _QuackGemmConfig(tile_m=256, tile_n=256, pingpong=False, is_dynamic_persistent=True,
                                    cluster_m=2, cluster_n=1, max_swizzle_size=8, device_capacity=10, use_tma_gather=False)
        if tokens <= 2048:
            return _QuackGemmConfig(tile_m=128, tile_n=256, pingpong=False, is_dynamic_persistent=True,
                                    cluster_m=1, cluster_n=1, max_swizzle_size=16, device_capacity=10, use_tma_gather=False)
        if tokens <= 8192:
            return _QuackGemmConfig(tile_m=256, tile_n=256, pingpong=False, is_dynamic_persistent=True,
                                    cluster_m=2, cluster_n=1, max_swizzle_size=8, device_capacity=10, use_tma_gather=False)
        if not is_q38 and not out_fp32:
            return _QuackGemmConfig(tile_m=256, tile_n=512, pingpong=False, is_dynamic_persistent=True,
                                    cluster_m=2, cluster_n=1, max_swizzle_size=8,
                                    device_capacity=10, use_tma_gather=True)
        return _QuackGemmConfig(tile_m=256, tile_n=256, pingpong=False, is_dynamic_persistent=True,
                                cluster_m=2, cluster_n=1, max_swizzle_size=8,
                                device_capacity=10, use_tma_gather=False)
    if op_kind == "dw13":
        if is_glm5 and 512 < tokens <= 2048:
            return _QuackGemmConfig(tile_m=256, tile_n=256, pingpong=False, is_dynamic_persistent=True,
                                    cluster_m=2, cluster_n=1, max_swizzle_size=8, device_capacity=10, use_tma_gather=False)
        if out_fp32 and tokens <= 1024:
            return _QuackGemmConfig(tile_m=128, tile_n=128, pingpong=False, is_dynamic_persistent=True,
                                    cluster_m=1, cluster_n=1, max_swizzle_size=8, device_capacity=10, use_tma_gather=False)
        if not out_fp32 and is_q38 and 4096 < tokens <= 12288:
            return _QuackGemmConfig(tile_m=256, tile_n=256, pingpong=False, is_dynamic_persistent=True,
                                    cluster_m=2, cluster_n=1, max_swizzle_size=8, device_capacity=10, use_tma_gather=False)
        if is_q38_complete:
            if tokens <= 4096:
                return _QuackGemmConfig(tile_m=128, tile_n=256, pingpong=False, is_dynamic_persistent=False,
                                        cluster_m=1, cluster_n=1, max_swizzle_size=8, device_capacity=10, use_tma_gather=False)
            return _QuackGemmConfig(tile_m=256, tile_n=256, pingpong=False, is_dynamic_persistent=True,
                                    cluster_m=2, cluster_n=1, max_swizzle_size=8, device_capacity=10, use_tma_gather=False)
        if tokens <= 2048:
            return _QuackGemmConfig(tile_m=128, tile_n=256, pingpong=False, is_dynamic_persistent=False,
                                    cluster_m=1, cluster_n=1, max_swizzle_size=16, device_capacity=10, use_tma_gather=False)
        if tokens <= 8192:
            return _QuackGemmConfig(tile_m=256, tile_n=256, pingpong=False, is_dynamic_persistent=True,
                                    cluster_m=2, cluster_n=1, max_swizzle_size=8,
                                    device_capacity=10, use_tma_gather=False)
        if not out_fp32:
            return _QuackGemmConfig(tile_m=256, tile_n=256, pingpong=True,
                                    is_dynamic_persistent=True, cluster_m=2, cluster_n=1,
                                    max_swizzle_size=8, device_capacity=10, use_tma_gather=True)
        return _QuackGemmConfig(tile_m=256, tile_n=256, pingpong=False,
                                is_dynamic_persistent=True, cluster_m=2, cluster_n=1,
                                max_swizzle_size=8, device_capacity=10, use_tma_gather=False)
    if op_kind == "dx":
        if is_glm5 and 512 < tokens <= 2048:
            return _QuackGemmConfig(tile_m=256, tile_n=256, pingpong=False, is_dynamic_persistent=True,
                                    cluster_m=2, cluster_n=1, max_swizzle_size=8, device_capacity=10, use_tma_gather=False)
        if is_q38_complete:
            if tokens <= 24576:
                return _QuackGemmConfig(tile_m=128, tile_n=256, pingpong=False, is_dynamic_persistent=True,
                                        cluster_m=1, cluster_n=2, max_swizzle_size=8, device_capacity=10, use_tma_gather=False)
            return _QuackGemmConfig(tile_m=256, tile_n=256, pingpong=False, is_dynamic_persistent=True,
                                    cluster_m=2, cluster_n=1, max_swizzle_size=8, device_capacity=10, use_tma_gather=False)
        if tokens <= 1024:
            return _QuackGemmConfig(tile_m=128, tile_n=256, pingpong=False, is_dynamic_persistent=True,
                                    cluster_m=1, cluster_n=2, max_swizzle_size=16, device_capacity=10, use_tma_gather=False)
        if tokens <= 2048:
            if is_q38:
                return _QuackGemmConfig(tile_m=256, tile_n=192, pingpong=False, is_dynamic_persistent=False,
                                        cluster_m=2, cluster_n=1, max_swizzle_size=8, device_capacity=10, use_tma_gather=False)
            return _QuackGemmConfig(tile_m=128, tile_n=128, pingpong=False, is_dynamic_persistent=True,
                                    cluster_m=1, cluster_n=1, max_swizzle_size=8, device_capacity=10, use_tma_gather=False)
        if tokens <= 8192:
            if is_q38:
                return _QuackGemmConfig(tile_m=256, tile_n=256, pingpong=False, is_dynamic_persistent=False,
                                        cluster_m=2, cluster_n=1, max_swizzle_size=8, device_capacity=10, use_tma_gather=False)
            return _QuackGemmConfig(tile_m=256, tile_n=256, pingpong=False, is_dynamic_persistent=False,
                                    cluster_m=2, cluster_n=1, max_swizzle_size=16, device_capacity=10, use_tma_gather=False)
        return _QuackGemmConfig(tile_m=256, tile_n=256, pingpong=False, is_dynamic_persistent=True,
                                cluster_m=2, cluster_n=1, max_swizzle_size=16, device_capacity=10, use_tma_gather=False)
    return None


def _backward_from_sorted_state(
    x, w13, w2, grad_output,
    fc1, cu, rows, order, inverse, sorted_scores,
    weights_shape, weights_dtype, hidden_shape,
    needs, dw13_dtype, dw2_dtype,
    accumulators=(None, None), *, direct_accumulation=True, overwrite_accumulators=False,
    dx_out=None, dr_out=None, state_holder=None, act: str = "swiglu",
    gate_softcap: float = 0.0, up_softcap: float = 0.0,
):
    if act not in ("swiglu", "geglu", "situ"):
        raise ValueError(f"unsupported MoE backward activation: {act!r}")
    tokens, hidden_dim = x.shape
    num_experts = w13.shape[0]
    inter_dim = w13.shape[1] // 2
    top_k = weights_shape[-1]
    total_routes = tokens * top_k
    dev = x.device
    gradients = [None, None, None, None]

    _patch_quack_sm100()
    w13, w2 = sm100_cast_expert_weights_bf16(w13, w2)
    dy = grad_output.reshape(tokens, hidden_dim)
    dy_c = (
        dy if (dy.is_contiguous() and dy.stride(0) % 8 == 0 and dy.data_ptr() % 16 == 0)
        else (dy.clone() if dy.is_contiguous() else dy.contiguous())
    )
    # Pregather X (and dY) once to unlock non-gather 256x256 cluster_m=2 GEMMs on SM100.
    # Reuse dy_s as sorted_dx; run dw13 before dw2 when peak budget cannot hold dy_s alongside dw13+dw2.
    use_pg256 = (
        fc1 is None
        and act == "swiglu"
        and not (accumulators[0] is not None and direct_accumulation)
        and not (accumulators[1] is not None and direct_accumulation)
        and needs[0]
        and needs[1]
        and needs[2]
        and hidden_dim >= 512
        and hidden_dim % 512 == 0
        and tokens >= 256
        and tokens <= 2048
        and num_experts >= 8
        and x.dtype == torch.bfloat16
        and dy_c.dtype == torch.bfloat16
        and x.is_contiguous()
        and dw13_dtype == torch.bfloat16
        and dw2_dtype == torch.bfloat16
    )
    if use_pg256:
        from .sm100_swiglu import _gather_x_by_sorted_row_kernel
        from ..arch import is_sm103
        from quack.gemm_config import GemmConfig as _QCfg256

        cfg_256 = _QCfg256(
            tile_m=256, tile_n=256, pingpong=False, is_dynamic_persistent=True,
            cluster_m=2, cluster_n=1, max_swizzle_size=8, device_capacity=10, use_tma_gather=False,
        )
        cfg_128_c21 = _QCfg256(
            tile_m=128, tile_n=256, pingpong=False, is_dynamic_persistent=True,
            cluster_m=2, cluster_n=1, max_swizzle_size=8, device_capacity=10, use_tma_gather=False,
        )
        cfg_epi = cfg_128_c21 if is_sm103(dev) else cfg_256
        # At M*K*H*2 <= 24 MiB (e.g. M=512, K=8, H=2560), keeping dy_s for dw2 stays <= 1.047x peak.
        keep_dy_for_dw2 = (total_routes * hidden_dim * 2) <= (24 * 1024 * 1024)
        x_s = torch.empty((total_routes, hidden_dim), device=dev, dtype=x.dtype)
        dy_s = torch.empty((total_routes, hidden_dim), device=dev, dtype=dy_c.dtype)
        if top_k == 8:
            _scatter_xy_by_token_k8_kernel[(tokens,)](
                x, dy_c, inverse, x_s, dy_s, tokens, H=hidden_dim,
                BLOCK_H=512, UNMASKED_H=True, num_warps=2,
            )
        else:
            _gather_x_by_sorted_row_kernel[(total_routes,)](
                x, rows, cu, x_s, tokens, H=hidden_dim, E=num_experts,
                BLOCK_H=512, UNMASKED_H=True, EVICT_OUT=False, num_warps=2,
            )
            _gather_x_by_sorted_row_kernel[(total_routes,)](
                dy_c, rows, cu, dy_s, tokens, H=hidden_dim, E=num_experts,
                BLOCK_H=512, UNMASKED_H=True, EVICT_OUT=False, num_warps=2,
            )
        fc1_buf = torch.empty((total_routes, 2 * inter_dim), device=dev, dtype=x.dtype)
        _quack_gemm_tuned.fn(
            x_s, w13.transpose(1, 2), fc1_buf,
            cu_seqlens_m=cu, concat_layout=("B",), config=cfg_128_c21,
        )
        dfc1 = torch.empty_like(fc1_buf)
        postact = torch.empty((total_routes, inter_dim), device=dev, dtype=x.dtype)
        score_arg = sorted_scores if sorted_scores.dtype == torch.float32 else sorted_scores.float()
        del sorted_scores
        epi_fn = _select_dswiglu_epi(True, needs[3])
        epi_res = epi_fn(
            dy_s, w2, fc1_buf,
            out={"D": dfc1, "postact": postact},
            score=score_arg, cu_seqlens_m=cu, A_idx=None, tuned=False, config=cfg_epi,
        )
        del fc1_buf, w2, score_arg
        if state_holder is not None:
            state_holder[2] = None
            state_holder[4] = None
            state_holder[9] = None
        if needs[3]:
            dscore_sorted = epi_res["dscore"]
            route_grad = (
                dr_out if (dr_out is not None and dr_out.shape == weights_shape
                           and dr_out.dtype == weights_dtype and dr_out.is_contiguous())
                else torch.empty(weights_shape, device=dev, dtype=weights_dtype)
            )
            _gather_droute_kernel[(triton.cdiv(total_routes, 256),)](
                dscore_sorted, inverse, route_grad, total_routes, BLOCK=256,
                num_sorted_rows=int(dscore_sorted.numel()),
            )
            gradients[3] = route_grad
            del dscore_sorted
        del epi_res
        cfg_dx = cfg_256
        dx_flat_out = (
            dx_out.reshape(-1, hidden_dim)
            if (dx_out is not None and dx_out.shape == hidden_shape
                and dx_out.dtype == x.dtype and dx_out.is_contiguous())
            else None
        )
        if keep_dy_for_dw2:
            dw2_out = torch.empty((num_experts, hidden_dim, inter_dim), device=dev, dtype=dw2_dtype)
            _quack_gemm_tuned.fn(dy_s.T, postact, dw2_out, cu_seqlens_k=cu, config=cfg_256)
            gradients[2] = dw2_out
            del postact
            _quack_gemm_tuned.fn(dfc1, w13, dy_s, cu_seqlens_m=cu, concat_layout=("B",), config=cfg_dx)
            w13 = None
            if state_holder is not None:
                state_holder[1] = None
            combined_dx = sm100_gather_combine(dy_s, order, top_k=top_k, inverse=inverse, out=dx_flat_out)
            gradients[0] = dx_out if dx_flat_out is not None else combined_dx.view(hidden_shape)
            del dy_s, order, inverse
            dw13_out = torch.empty((num_experts, 2 * inter_dim, hidden_dim), device=dev, dtype=dw13_dtype)
            _quack_gemm_tuned.fn(
                x_s.T, dfc1, dw13_out.transpose(-2, -1),
                cu_seqlens_k=cu, concat_layout=("out",), config=cfg_256,
            )
            gradients[1] = dw13_out
            del x_s, dfc1, cu, rows
        else:
            # Run dx before dw13 to keep w13 warm in L2 and free dy_s before allocating dw13_out (0.937x peak).
            _quack_gemm_tuned.fn(dfc1, w13, dy_s, cu_seqlens_m=cu, concat_layout=("B",), config=cfg_dx)
            w13 = None
            if state_holder is not None:
                state_holder[1] = None
            combined_dx = sm100_gather_combine(dy_s, order, top_k=top_k, inverse=inverse, out=dx_flat_out)
            gradients[0] = dx_out if dx_flat_out is not None else combined_dx.view(hidden_shape)
            del dy_s, order, inverse
            dw13_out = torch.empty((num_experts, 2 * inter_dim, hidden_dim), device=dev, dtype=dw13_dtype)
            _quack_gemm_tuned.fn(
                x_s.T, dfc1, dw13_out.transpose(-2, -1),
                cu_seqlens_k=cu, concat_layout=("out",), config=cfg_256,
            )
            gradients[1] = dw13_out
            del x_s, dfc1
            dw2_out = torch.empty((num_experts, hidden_dim, inter_dim), device=dev, dtype=dw2_dtype)
            _quack_gemm_tuned.fn(
                dy_c.T, postact, dw2_out,
                cu_seqlens_k=cu, A_idx=rows,
                config=_sm100_gemm_config("dw2", tokens, hidden_dim, False, num_experts=num_experts, act=act),
            )
            gradients[2] = dw2_out
            del postact, cu, rows
        if state_holder is not None:
            state_holder[0] = None
            state_holder[3] = None
            state_holder[5] = None
            state_holder[6] = None
            state_holder[7] = None
            state_holder[8] = None
        return tuple(gradients)

    if fc1 is None:
        fc1_buf = torch.empty((total_routes, 2 * inter_dim), device=dev, dtype=x.dtype)
        _quack_gemm_tuned.fn(
            x, w13.transpose(1, 2), fc1_buf,
            cu_seqlens_m=cu, A_idx=rows, concat_layout=("B",),
            config=_sm100_gemm_config("fc1", tokens, hidden_dim, num_experts=num_experts, act=act),
        )
    else:
        fc1_buf = fc1
    del fc1

    dfc1 = torch.empty_like(fc1_buf)
    out_map = {"D": dfc1}
    postact = None
    if needs[2]:
        postact = torch.empty((total_routes, inter_dim), device=dev, dtype=x.dtype)
        out_map["postact"] = postact

    score_arg = sorted_scores if sorted_scores.dtype == torch.float32 else sorted_scores.float()
    del sorted_scores
    if act == "swiglu":
        epi_fn = _select_dswiglu_epi(needs[2], needs[3])
    elif act == "geglu":
        epi_fn = _select_dgeglu_epi(needs[2], needs[3])
    else:
        epi_fn = _select_dsitu_epi(needs[2], needs[3], gate_softcap, up_softcap)
    epi_res = epi_fn(
        dy_c, w2, fc1_buf,
        out=out_map,
        score=score_arg,
        cu_seqlens_m=cu,
        A_idx=rows,
        tuned=False,
        config=_sm100_gemm_config("epi", tokens, hidden_dim, num_experts=num_experts, act=act),
    )
    del fc1_buf, w2, score_arg
    if state_holder is not None:
        state_holder[2] = None
        state_holder[4] = None
        state_holder[9] = None

    if needs[3]:
        dscore_sorted = epi_res["dscore"]
        route_grad = (
            dr_out if (dr_out is not None and dr_out.shape == weights_shape
                       and dr_out.dtype == weights_dtype and dr_out.is_contiguous())
            else torch.empty(weights_shape, device=dev, dtype=weights_dtype)
        )
        _gather_droute_kernel[(triton.cdiv(total_routes, 256),)](
            dscore_sorted, inverse, route_grad, total_routes, BLOCK=256,
            num_sorted_rows=int(dscore_sorted.numel()),
        )
        gradients[3] = route_grad
        del dscore_sorted
    del epi_res

    def _run_dw2() -> None:
        nonlocal postact, dy_c
        if needs[2]:
            if accumulators[1] is not None and direct_accumulation:
                acc_dw2 = accumulators[1]
                if acc_dw2.is_contiguous():
                    cfg_dw2 = _sm100_gemm_config(
                        "dw2", tokens, hidden_dim, acc_dw2.dtype == torch.float32,
                        num_experts=num_experts, act=act,
                    )
                    _quack_gemm_tuned.fn(
                        dy_c.T, postact, acc_dw2,
                        add_to_output=not overwrite_accumulators,
                        cu_seqlens_k=cu, A_idx=rows, config=cfg_dw2,
                    )
                else:
                    from .backward_weight import grouped_weight_gradient_ab_gather_add_
                    grouped_weight_gradient_ab_gather_add_(
                        dy_c, postact, rows, cu, acc_dw2,
                        overwrite=overwrite_accumulators, use_tma_gather=False,
                    )
            else:
                dw2_out = torch.empty((num_experts, hidden_dim, inter_dim), device=dev, dtype=dw2_dtype)
                _quack_gemm_tuned.fn(
                    dy_c.T, postact, dw2_out,
                    cu_seqlens_k=cu, A_idx=rows,
                    config=_sm100_gemm_config(
                        "dw2", tokens, hidden_dim, dw2_dtype == torch.float32,
                        num_experts=num_experts, act=act,
                    ),
                )
                gradients[2] = dw2_out
        postact = None
        dy_c = None

    def _run_dx() -> None:
        nonlocal w13, order, inverse
        if needs[0]:
            sorted_dx = torch.empty((total_routes, hidden_dim), device=dev, dtype=x.dtype)
            _quack_gemm_tuned.fn(
                dfc1, w13, sorted_dx,
                cu_seqlens_m=cu, concat_layout=("B",),
                config=_sm100_gemm_config("dx", tokens, hidden_dim, num_experts=num_experts, act=act),
            )
            w13 = None
            if state_holder is not None:
                state_holder[1] = None
            dx_flat_out = (
                dx_out.reshape(-1, hidden_dim)
                if (dx_out is not None and dx_out.shape == hidden_shape
                    and dx_out.dtype == x.dtype and dx_out.is_contiguous())
                else None
            )
            combined_dx = sm100_gather_combine(
                sorted_dx, order, top_k=top_k, inverse=inverse, out=dx_flat_out,
            )
            gradients[0] = dx_out if dx_flat_out is not None else combined_dx.view(hidden_shape)
            del sorted_dx
        else:
            w13 = None
            if state_holder is not None:
                state_holder[1] = None
        order = None
        inverse = None
        if state_holder is not None:
            state_holder[7] = None
            state_holder[8] = None

    postact_bytes = postact.numel() * postact.element_size() if postact is not None else 0
    dw2_alloc_bytes = (
        num_experts * hidden_dim * inter_dim * (4 if dw2_dtype == torch.float32 else 2)
        if (needs[2] and not (accumulators[1] is not None and direct_accumulation))
        else 0
    )
    if postact_bytes >= dw2_alloc_bytes:
        _run_dw2()
        _run_dx()
    else:
        _run_dx()
        _run_dw2()

    if needs[1]:
        if accumulators[0] is not None and direct_accumulation:
            acc_dw13 = accumulators[0]
            if acc_dw13.is_contiguous():
                cfg_dw13 = _sm100_gemm_config(
                    "dw13", tokens, hidden_dim, acc_dw13.dtype == torch.float32,
                    num_experts=num_experts, act=act,
                )
                _quack_gemm_tuned.fn(
                    x.T, dfc1, acc_dw13.transpose(-2, -1),
                    add_to_output=not overwrite_accumulators,
                    cu_seqlens_k=cu, A_idx=rows, concat_layout=("out",), config=cfg_dw13,
                )
            else:
                from .backward_weight import grouped_weight_gradient_gather_add_
                grouped_weight_gradient_gather_add_(
                    dfc1, x, rows, cu, acc_dw13,
                    concat_layout=("out",), overwrite=overwrite_accumulators, use_tma_gather=False,
                )
        else:
            dw13_out = torch.empty((num_experts, 2 * inter_dim, hidden_dim), device=dev, dtype=dw13_dtype)
            _quack_gemm_tuned.fn(
                x.T, dfc1, dw13_out.transpose(-2, -1),
                cu_seqlens_k=cu, A_idx=rows, concat_layout=("out",),
                config=_sm100_gemm_config(
                    "dw13", tokens, hidden_dim, dw13_dtype == torch.float32,
                    num_experts=num_experts, act=act,
                ),
            )
            gradients[1] = dw13_out

    del dfc1, cu, rows
    if state_holder is not None:
        state_holder[0] = None
        state_holder[3] = None
        state_holder[5] = None
        state_holder[6] = None
    return tuple(gradients)


def _unfused_fallback_vjp(
    x, w13, w2, weights_2d, grad_output, ids_2d, needs,
    hidden_shape, weights_shape, weights_dtype, dw13_dtype, dw2_dtype,
    accumulators, direct_accumulation, overwrite_accumulators, expert_offset,
    *, act: str = "swiglu", act_fwd_fn=None, act_bwd_inplace_fn=None,
    gate_softcap: float = 0.0, up_softcap: float = 0.0,
):
    tokens, hidden_dim = x.shape
    num_experts = w13.shape[0]
    inter_dim = w13.shape[1] // 2
    top_k = ids_2d.shape[-1]
    total_routes = tokens * top_k
    dev = x.device
    cu, rows, order, inverse, _ = _bitmatrix_moe_sort(
        ids_2d, weights_2d, num_experts, expert_offset=expert_offset,
    )
    gradients = [None, None, None, None]

    fc1 = torch.empty((total_routes, 2 * inter_dim), device=dev, dtype=x.dtype)
    _quack_gemm_tuned.fn(x, w13.transpose(1, 2), fc1, cu_seqlens_m=cu, A_idx=rows, config=None)
    gate, up = fc1.chunk(2, dim=-1)
    if act == "geglu":
        intermediate = torch.empty(gate.shape, device=dev, dtype=x.dtype)
        act_fwd_fn(gate, up, intermediate)
        silu_g = None
    elif act == "situ":
        g_f = gate.to(torch.float32)
        u_f = up.to(torch.float32)
        sig_g = torch.sigmoid(g_f)
        g_cap = gate_softcap * torch.tanh(g_f / gate_softcap) if gate_softcap > 0.0 else g_f
        u_cap = up_softcap * torch.tanh(u_f / up_softcap) if up_softcap > 0.0 else u_f
        intermediate = ((g_cap * sig_g) * u_cap).to(x.dtype)
        silu_g = None
    else:
        silu_g = torch.ops.aten.silu(gate)
        intermediate = silu_g * up

    need_proj = any(needs[:3])
    projected = None
    if needs[3]:
        projected = torch.empty((total_routes, hidden_dim), device=dev, dtype=x.dtype)
        _quack_gemm_tuned.fn(intermediate, w2.transpose(1, 2), projected, cu_seqlens_m=cu, config=None)

    weighted_dy = (
        projected if projected is not None
        else torch.empty((total_routes, hidden_dim), device=dev, dtype=x.dtype)
    ) if need_proj else None
    route_grad = torch.empty(weights_shape, device=dev, dtype=weights_dtype) if needs[3] else None

    dim0 = min(512, 1 << max(0, (hidden_dim // 4).bit_length() - 1))
    dim1 = min(512, 1 << max(0, (total_routes.bit_length() - 1)))
    lanes = min(dim0, 512 // min(dim1, 512 // min(dim0, 32)))
    dy = grad_output.reshape_as(x)
    _route_vjp_indexed_kernel[(total_routes,)](
        projected, weights_2d, dy, inverse,
        weighted_dy, route_grad, hidden_dim, top_k,
        dy.stride(0), dy.stride(1), need_proj, needs[3],
        weights_dtype == torch.float32, triton.next_power_of_2(hidden_dim),
        lanes, num_sorted_rows=total_routes, enable_fp_fusion=False,
    )
    del projected
    gradients[3] = route_grad
    if needs[2]:
        if accumulators[1] is not None and direct_accumulation:
            from .backward_weight import grouped_weight_gradient_add_
            grouped_weight_gradient_add_(weighted_dy, intermediate, cu, accumulators[1], overwrite=overwrite_accumulators)
        else:
            dw2_out = torch.empty((num_experts, hidden_dim, inter_dim), device=dev, dtype=dw2_dtype)
            _quack_gemm_tuned.fn(weighted_dy.T, intermediate, dw2_out, cu_seqlens_k=cu, config=None)
            gradients[2] = dw2_out
    del intermediate
    if needs[0] or needs[1]:
        dintermediate = torch.empty((total_routes, inter_dim), device=dev, dtype=x.dtype)
        _quack_gemm_tuned.fn(weighted_dy, w2, dintermediate, cu_seqlens_m=cu, config=None)
        del weighted_dy
        if act == "geglu":
            act_bwd_inplace_fn(gate, up, dintermediate)
            dfc1 = fc1
            del gate, up, dintermediate
        elif act == "situ":
            dgate, dup, _ = situ_forward_backward_reference(
                gate, up, dintermediate,
                gate_softcap=gate_softcap, up_softcap=up_softcap,
            )
            dfc1 = torch.cat((dgate, dup), dim=-1)
            del gate, up, dgate, dup, dintermediate
        else:
            dgate = torch.ops.aten.silu_backward(dintermediate * up, gate)
            dup = silu_g * dintermediate
            dfc1 = torch.cat((dgate, dup), dim=-1)
            del gate, up, silu_g, dintermediate
        if needs[1]:
            if accumulators[0] is not None and direct_accumulation:
                from .backward_weight import grouped_weight_gradient_gather_add_
                grouped_weight_gradient_gather_add_(dfc1, x, rows, cu, accumulators[0], overwrite=overwrite_accumulators)
            else:
                dw13_out = torch.empty((num_experts, 2 * inter_dim, hidden_dim), device=dev, dtype=dw13_dtype)
                safe_rows = rows.clamp(0, max(tokens - 1, 0)).long()
                _quack_gemm_tuned.fn(dfc1.T, x[safe_rows], dw13_out, cu_seqlens_k=cu, config=None)
                gradients[1] = dw13_out
        if needs[0]:
            sorted_dx = torch.empty((total_routes, hidden_dim), device=dev, dtype=x.dtype)
            _quack_gemm_tuned.fn(dfc1, w13, sorted_dx, cu_seqlens_m=cu, config=None)
            del dfc1
            gradients[0] = sm100_gather_combine(
                sorted_dx, order, top_k=top_k, inverse=inverse,
            ).view(hidden_shape)
            del sorted_dx
        else:
            del dfc1
    del fc1
    for index, acc in zip((1, 2), accumulators, strict=True):
        if acc is not None and gradients[index] is not None:
            acc.add_(gradients[index])
            gradients[index] = None
    return tuple(gradients)


def _swiglu_route_vjp_impl(
    x, w13, w2, weights, grad_output, ids, needs,
    hidden_shape, dw13_dtype, dw2_dtype,
    accumulators=(None, None), *, direct_accumulation=True, overwrite_accumulators=False,
    dx_out=None, dr_out=None, expert_offset=0,
    act: str = "swiglu", act_fwd_fn=None, act_bwd_inplace_fn=None,
    gate_softcap: float = 0.0, up_softcap: float = 0.0,
):
    tokens, hidden_dim = x.shape
    num_experts = w13.shape[0]
    inter_dim = w13.shape[1] // 2
    top_k = ids.shape[-1]

    ids_2d = ids.reshape(tokens, top_k).contiguous()
    weights_2d = weights.reshape(tokens, top_k).contiguous()
    use_tuned_cfg = (
        hidden_dim >= 512
        and inter_dim >= 256
        and hidden_dim % 8 == 0
        and inter_dim % 8 == 0
        and (needs[0] or needs[1])
    )
    if use_tuned_cfg:
        cu, rows, order, inverse, sorted_scores = _bitmatrix_moe_sort(
            ids_2d, weights_2d, num_experts,
            expert_offset=expert_offset, store_order=False, scores_fp32=True,
        )
        res = _backward_from_sorted_state(
            x, w13, w2, grad_output,
            None, cu, rows, order, inverse, sorted_scores,
            weights.shape, weights.dtype, hidden_shape,
            needs, dw13_dtype, dw2_dtype,
            accumulators, direct_accumulation=direct_accumulation,
            overwrite_accumulators=overwrite_accumulators,
            dx_out=dx_out, dr_out=dr_out, act=act,
            gate_softcap=gate_softcap, up_softcap=up_softcap,
        )
        for index, acc in zip((1, 2), accumulators, strict=True):
            if acc is not None and res[index] is not None:
                acc.add_(res[index])
                res = tuple(None if i == index else v for i, v in enumerate(res))
        return res

    w13_b, w2_b = sm100_cast_expert_weights_bf16(w13, w2)
    return _unfused_fallback_vjp(
        x, w13_b, w2_b, weights_2d, grad_output, ids_2d, needs,
        hidden_shape, weights.shape, weights.dtype, dw13_dtype, dw2_dtype,
        accumulators, direct_accumulation, overwrite_accumulators, expert_offset,
        act=act, act_fwd_fn=act_fwd_fn, act_bwd_inplace_fn=act_bwd_inplace_fn,
        gate_softcap=gate_softcap, up_softcap=up_softcap,
    )


@torch.no_grad()
def sm100_swiglu_moe_backward(
    hidden: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    weights: torch.Tensor,
    grad_output: torch.Tensor,
    ids: torch.Tensor,
    needs: tuple[bool, bool, bool, bool] = (True, True, True, True),
    *,
    dw13_dtype: torch.dtype | None = None,
    dw2_dtype: torch.dtype | None = None,
    token_chunk: int | None = None,
    direct_accumulation: bool = True,
    expert_offset: int = 0,
    act: int | str = "swiglu",
    gate_softcap: float | None = None,
    up_softcap: float | None = None,
) -> tuple[torch.Tensor | None, ...]:
    """Compute routed SwiGLU/SiTU MoE gradients ``(dx, dw13, dw2, droute)`` on SM100."""
    act_name, gate_cap, up_cap = _resolve_bwd_activation(act, gate_softcap, up_softcap)
    if not any(needs):
        return (None, None, None, None)
    if not _HAS_QUACK_BWD:
        raise RuntimeError("SM100 SwiGLU MoE backward requires QuACK SM100")
    if not hidden.is_cuda or hidden.dtype != torch.bfloat16:
        raise ValueError("SM100 SwiGLU MoE backward requires CUDA BF16 hidden states")
    if not is_sm100(hidden.device):
        raise RuntimeError("SM100 SwiGLU MoE backward requires NVIDIA B200/SM100")

    target_dw13 = w13.dtype if dw13_dtype is None else dw13_dtype
    target_dw2 = w2.dtype if dw2_dtype is None else dw2_dtype
    tokens = int(hidden.shape[0])
    if not tokens:
        return (
            torch.zeros_like(hidden) if needs[0] else None,
            torch.zeros(w13.shape, dtype=target_dw13, device=w13.device) if needs[1] else None,
            torch.zeros(w2.shape, dtype=target_dw2, device=w2.device) if needs[2] else None,
            torch.zeros_like(weights) if needs[3] else None,
        )
    if token_chunk is not None and (isinstance(token_chunk, bool) or token_chunk <= 0):
        raise ValueError("MoE token chunk must be a positive integer or None")

    x_full = hidden.reshape(-1, hidden.shape[-1])
    with torch.cuda.device(x_full.device):
        if token_chunk is None or tokens <= token_chunk:
            return _swiglu_route_vjp_impl(
                x_full if x_full.is_contiguous() else x_full.contiguous(),
                w13, w2, weights, grad_output, ids, needs,
                hidden.shape, target_dw13, target_dw2,
                expert_offset=expert_offset,
                act=act_name, gate_softcap=gate_cap, up_softcap=up_cap,
            )

        w13_b, w2_b = sm100_cast_expert_weights_bf16(w13, w2)
        dx = torch.empty_like(hidden) if needs[0] else None
        if direct_accumulation:
            dw13 = torch.empty_like(w13, dtype=torch.float32) if needs[1] else None
            dw2 = torch.empty_like(w2, dtype=torch.float32) if needs[2] else None
        else:
            dw13 = torch.zeros_like(w13, dtype=torch.float32) if needs[1] else None
            dw2 = torch.zeros_like(w2, dtype=torch.float32) if needs[2] else None
        dr = torch.empty_like(weights) if needs[3] else None

        for chunk_idx, start in enumerate(range(0, tokens, token_chunk)):
            end = min(start + token_chunk, tokens)
            rows_slice = slice(start, end)
            chunk_hidden = hidden[rows_slice]
            chunk_x = (
                chunk_hidden if (chunk_hidden.ndim == 2 and chunk_hidden.is_contiguous())
                else chunk_hidden.reshape(-1, chunk_hidden.shape[-1]).contiguous()
            )
            dx_slice = dx[rows_slice] if (dx is not None and dx[rows_slice].is_contiguous()) else None
            dr_slice = dr[rows_slice] if (dr is not None and dr[rows_slice].is_contiguous()) else None
            chunk = _swiglu_route_vjp_impl(
                chunk_x, w13_b, w2_b, weights[rows_slice], grad_output[rows_slice], ids[rows_slice], needs,
                chunk_hidden.shape, torch.float32, torch.float32,
                (dw13, dw2), direct_accumulation=direct_accumulation,
                overwrite_accumulators=direct_accumulation and (chunk_idx == 0),
                dx_out=dx_slice, dr_out=dr_slice, expert_offset=expert_offset,
                act=act_name, gate_softcap=gate_cap, up_softcap=up_cap,
            )
            if dx is not None and chunk[0] is not dx_slice:
                dx[rows_slice] = chunk[0]
            if dr is not None and chunk[3] is not dr_slice:
                dr[rows_slice] = chunk[3]
            del chunk
        del w13_b, w2_b
        return (
            dx,
            None if dw13 is None else (dw13 if target_dw13 == torch.float32 else dw13.to(target_dw13)),
            None if dw2 is None else (dw2 if target_dw2 == torch.float32 else dw2.to(target_dw2)),
            dr,
        )


@torch.no_grad()
def sm100_swiglu_moe_backward_from_state(
    state,
    grad_output: torch.Tensor,
    needs: tuple[bool, bool, bool, bool] = (True, True, True, True),
    *,
    dw_dtype: torch.dtype = torch.bfloat16,
    droute_dtype: torch.dtype | None = None,
    release_state: bool = False,
    act: int | str = "swiglu",
    gate_softcap: float | None = None,
    up_softcap: float | None = None,
) -> tuple[torch.Tensor | None, ...]:
    """Run unchunked SM100 SwiGLU/SiTU backward reusing forward_with_state outputs."""
    act_name, gate_cap, up_cap = _resolve_bwd_activation(act, gate_softcap, up_softcap)
    hidden = state[0]
    weights = state[3]
    target_droute = weights.dtype if droute_dtype is None else droute_dtype
    if not any(needs):
        if release_state and isinstance(state, list):
            for idx in range(len(state)):
                state[idx] = None
        return (None, None, None, None)
    if not _HAS_QUACK_BWD:
        raise RuntimeError("SM100 backward_from_state requires QuACK SM100")
    if dw_dtype not in (torch.bfloat16, torch.float32):
        raise ValueError("SM100 MoE state backward dw_dtype must be bfloat16 or float32")
    if target_droute not in (torch.bfloat16, torch.float32):
        raise ValueError("SM100 MoE state backward droute_dtype must be bfloat16 or float32")
    if not hidden.is_cuda or hidden.dtype != torch.bfloat16:
        raise ValueError("SM100 SwiGLU MoE backward requires CUDA BF16 hidden states")
    if not is_sm100(hidden.device):
        raise RuntimeError("SM100 SwiGLU MoE backward requires B200/SM100")
    tokens = int(hidden.shape[0])
    weights_shape = weights.shape
    hidden_shape = hidden.shape
    if not tokens:
        w13_shape, w13_dev = state[1].shape, state[1].device
        w2_shape, w2_dev = state[2].shape, state[2].device
        if release_state and isinstance(state, list):
            for idx in range(len(state)):
                state[idx] = None
        return (
            torch.zeros_like(hidden) if needs[0] else None,
            torch.zeros(w13_shape, dtype=dw_dtype, device=w13_dev) if needs[1] else None,
            torch.zeros(w2_shape, dtype=dw_dtype, device=w2_dev) if needs[2] else None,
            torch.zeros(weights_shape, dtype=target_droute, device=hidden.device) if needs[3] else None,
        )
    x = hidden if (hidden.ndim == 2 and hidden.is_contiguous()) else hidden.reshape(tokens, -1).contiguous()
    del hidden, weights
    holder = state if (release_state and isinstance(state, list)) else None
    with torch.cuda.device(x.device):
        return _backward_from_sorted_state(
            x, state[1], state[2], grad_output,
            state[4], state[5], state[6], state[7], state[8], state[9],
            weights_shape, target_droute, hidden_shape,
            needs, dw_dtype, dw_dtype,
            state_holder=holder,
            act=act_name,
            gate_softcap=gate_cap,
            up_softcap=up_cap,
        )


class _Sm100Bf16MoEFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        w13: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        expert_offset: int,
        ep_tree_leaves: int,
        act_id: int,
        gate_softcap: float,
        up_softcap: float,
    ) -> torch.Tensor:
        dev = hidden.device
        x_bf16 = (
            hidden
            if (hidden.dtype is torch.bfloat16 and hidden.is_contiguous())
            else hidden.to(torch.bfloat16).contiguous()
        )
        w13_b = (
            w13
            if (w13.dtype is torch.bfloat16 and w13.is_contiguous())
            else w13.to(torch.bfloat16).contiguous()
        )
        w2_b = (
            w2
            if (w2.dtype is torch.bfloat16 and w2.is_contiguous())
            else w2.to(torch.bfloat16).contiguous()
        )
        hidden_dim = int(x_bf16.shape[1])
        intermediate = int(w13_b.shape[1]) // 2
        top_k = int(topk_ids.shape[1])
        can_use_state = (
            hidden_dim >= 512
            and intermediate >= 256
            and (hidden_dim & 7) == 0
            and (intermediate & 7) == 0
            and top_k in (1, 2, 4, 8, 10)
        )
        ctx.expert_offset = expert_offset
        ctx.hidden_dtype = hidden.dtype
        ctx.w13_dtype = w13.dtype
        ctx.w2_dtype = w2.dtype
        ctx.weights_dtype = topk_weights.dtype
        ctx.act_name = "situ" if act_id == W13_ACTIVATION_SITU else "swiglu"
        ctx.gate_softcap = float(gate_softcap)
        ctx.up_softcap = float(up_softcap)
        use_situ = act_id == W13_ACTIVATION_SITU
        with torch.cuda.device(dev):
            if can_use_state:
                out, state = sm100_swiglu_moe_forward_with_state(
                    x_bf16,
                    w13_b,
                    w2_b,
                    topk_weights,
                    topk_ids,
                    expert_offset=expert_offset,
                    ep_tree_leaves=ep_tree_leaves,
                    activation=act_id,
                    gate_softcap=gate_softcap if use_situ else None,
                    up_softcap=up_softcap if use_situ else None,
                )
                ctx.use_state = True
                ctx.save_for_backward(
                    state[0],
                    state[1],
                    state[2],
                    state[3],
                    state[4],
                    state[5],
                    state[6],
                    state[8],
                    state[9],
                )
            else:
                out = sm100_swiglu_moe_forward(
                    x_bf16,
                    w13_b,
                    w2_b,
                    topk_weights,
                    topk_ids,
                    expert_offset=expert_offset,
                    ep_tree_leaves=ep_tree_leaves,
                    activation=act_id,
                    gate_softcap=gate_softcap if use_situ else None,
                    up_softcap=up_softcap if use_situ else None,
                )
                ctx.use_state = False
                ctx.save_for_backward(x_bf16, w13_b, w2_b, topk_weights, topk_ids)
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        needs = (
            bool(ctx.needs_input_grad[0]),
            bool(ctx.needs_input_grad[1]),
            bool(ctx.needs_input_grad[2]),
            bool(ctx.needs_input_grad[3]),
        )
        if not any(needs):
            return (None,) * 10
        if grad_output.is_cuda:
            torch.cuda.set_device(grad_output.device)
        grad_bf16 = (
            grad_output
            if (grad_output.dtype is torch.bfloat16 and grad_output.is_contiguous())
            else grad_output.to(torch.bfloat16).contiguous()
        )
        if ctx.use_state:
            (
                x_bf16,
                w13_b,
                w2_b,
                weights_f32,
                fc1_compact,
                cu,
                rows,
                inverse_compact,
                sorted_scores,
            ) = ctx.saved_tensors
            state = [
                x_bf16,
                w13_b,
                w2_b,
                weights_f32,
                fc1_compact,
                cu,
                rows,
                rows,
                inverse_compact,
                sorted_scores,
                ctx.expert_offset,
            ]
            dw_dtype = (
                torch.float32
                if (
                    (needs[1] and ctx.w13_dtype == torch.float32)
                    or (needs[2] and ctx.w2_dtype == torch.float32)
                )
                else torch.bfloat16
            )
            droute_dtype = (
                ctx.weights_dtype
                if ctx.weights_dtype in (torch.bfloat16, torch.float32)
                else torch.float32
            )
            dx, dw13, dw2, droute = sm100_swiglu_moe_backward_from_state(
                state,
                grad_bf16,
                needs=needs,
                dw_dtype=dw_dtype,
                droute_dtype=droute_dtype,
                release_state=True,
                act=ctx.act_name,
                gate_softcap=ctx.gate_softcap,
                up_softcap=ctx.up_softcap,
            )
        else:
            x_bf16, w13_b, w2_b, topk_weights, topk_ids = ctx.saved_tensors
            weights_f32 = (
                topk_weights
                if (topk_weights.dtype is torch.float32 and topk_weights.is_contiguous())
                else topk_weights.to(torch.float32).contiguous()
            )
            dx, dw13, dw2, droute = sm100_swiglu_moe_backward(
                x_bf16,
                w13_b,
                w2_b,
                weights_f32,
                grad_bf16,
                topk_ids,
                needs=needs,
                dw13_dtype=ctx.w13_dtype,
                dw2_dtype=ctx.w2_dtype,
                direct_accumulation=True,
                expert_offset=ctx.expert_offset,
                act=ctx.act_name,
                gate_softcap=ctx.gate_softcap,
                up_softcap=ctx.up_softcap,
            )
        if dx is not None and dx.dtype is not ctx.hidden_dtype:
            dx = dx.to(ctx.hidden_dtype)
        if dw13 is not None and dw13.dtype is not ctx.w13_dtype:
            dw13 = dw13.to(ctx.w13_dtype)
        if dw2 is not None and dw2.dtype is not ctx.w2_dtype:
            dw2 = dw2.to(ctx.w2_dtype)
        if droute is not None and droute.dtype is not ctx.weights_dtype:
            droute = droute.to(ctx.weights_dtype)
        return dx, dw13, dw2, droute, None, None, None, None, None, None


def sm100_swiglu_moe_autograd(
    hidden: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    expert_offset: int = 0,
    ep_tree_leaves: int = 0,
    activation: int | str = W13_ACTIVATION_SWIGLU,
    gate_softcap: float | None = None,
    up_softcap: float | None = None,
) -> torch.Tensor:
    """Apply SM100 BF16 SwiGLU/SiTU MoE forward with exact SM100 state-reusing backward."""
    act_id, gate_cap, up_cap = _resolve_w13_activation(activation, gate_softcap, up_softcap)
    if act_id not in (W13_ACTIVATION_SWIGLU, W13_ACTIVATION_SITU):
        raise ValueError(
            f"sm100_swiglu_moe_autograd supports SwiGLU/SiTU activations, got {activation!r}"
        )
    requires_grad = torch.is_grad_enabled() and any(
        isinstance(t, torch.Tensor) and t.requires_grad
        for t in (hidden, w13, w2, topk_weights)
    )
    if requires_grad:
        return _Sm100Bf16MoEFn.apply(
            hidden,
            w13,
            w2,
            topk_weights,
            topk_ids,
            expert_offset,
            ep_tree_leaves,
            act_id,
            gate_cap,
            up_cap,
        )
    return sm100_swiglu_moe_forward(
        hidden,
        w13,
        w2,
        topk_weights,
        topk_ids,
        expert_offset=expert_offset,
        ep_tree_leaves=ep_tree_leaves,
        activation=act_id,
        gate_softcap=gate_cap if act_id == W13_ACTIVATION_SITU else None,
        up_softcap=up_cap if act_id == W13_ACTIVATION_SITU else None,
    )


__all__ = [
    "_bitmatrix_moe_sort",
    "situ_forward_backward_reference",
    "sm100_gather_combine",
    "sm100_swiglu_moe_autograd",
    "sm100_swiglu_moe_backward",
    "sm100_swiglu_moe_backward_from_state",
]
