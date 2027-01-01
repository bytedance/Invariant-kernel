# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Shared Qwen3.5 zero-centered norms, GDN gated norm, and text RoPE."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from ..common.arch import is_sm100
from ..common.rms_norm import sm100_fused_add_rms_norm_forward, sm100_rms_norm_forward

QWEN35_ZERO_CENTERED_NORM_WIDTHS = (256, 2048, 2560)
QWEN35_GDN_NORM_WIDTH = 128
QWEN35_ROPE_HEAD_DIM = 256
QWEN35_ROPE_DIM = 64


@triton.jit
def _qwen35_div_rn_nonftz(a, b):
    """ATen-compatible FP32 divide, including subnormal quotients."""
    return tl.inline_asm_elementwise(
        "div.rn.f32 $0, $1, $2;",
        "=r,r,r",
        [a, b],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _qwen35_rcp_approx_ftz(a):
    return tl.inline_asm_elementwise(
        "rcp.approx.ftz.f32 $0, $1;",
        "=r,r",
        [a],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _qwen35_min_f32_fltmax(a):
    return tl.inline_asm_elementwise(
        "min.f32 $0, $1, 0f7F7FFFFF;",
        "=f,f",
        [a],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _qwen35_silu_exact_bf16(gate):
    """Branchless IEEE-754 0-ULP FP32 SiLU for all 65,280 finite BF16 inputs.

    Replaces the slow software ``div.rn.f32`` subroutine with a 0.25-scaled
    ``rcp.approx.ftz.f32`` + 1 Newton-Raphson FMA refinement:
    - For all finite ``d = 1 + exp(-gate) >= 1``, ``d * 0.25 < 2^126``, so
      ``rcp.approx.ftz(d * 0.25)`` never flushes to zero even for
      ``gate in [-88.5, -87.5]`` where ``d in [2^126, 2^128)``; multiplying
      by ``0.25`` via non-FTZ ``mul.rn.f32`` produces an accurate subnormal
      reciprocal before NR refinement.
    - Clamping ``df = min(d, FLT_MAX)`` avoids ``0 * inf = NaN`` in the
      residual when ``gate <= -89.0`` (``d = +inf, r = 0``).
    - ORing the sign bit of ``gate`` preserves ``-0.0`` when ``gate == -0.0``.
    Exhaustively verified 0 / 65,280 FP32 bit diffs vs ``div.rn.f32``.
    """
    d = 1.0 + libdevice.exp(-gate)
    r = _qwen35_rcp_approx_ftz(d * 0.25) * 0.25
    q = gate * r
    df = _qwen35_min_f32_fltmax(d)
    res = tl.fma(tl.fma(-q, df, gate), r, q)
    sign_bit = gate.to(tl.int32, bitcast=True) & -2147483648
    return (res.to(tl.int32, bitcast=True) | sign_bit).to(tl.float32, bitcast=True)


@triton.jit(do_not_specialize=["rows"])
def _qwen35_gdn_gated_norm_kernel(
    x_ptr,
    gate_ptr,
    weight_ptr,
    out_ptr,
    rows,
    x_token_stride,
    gate_token_stride,
    eps: tl.constexpr,
    HEADS: tl.constexpr,
    BLOCK: tl.constexpr,
    ROWS_PER_PROGRAM: tl.constexpr,
    X_CONTIG: tl.constexpr = True,
    GATE_CONTIG: tl.constexpr = False,
    ALIGNED: tl.constexpr = False,
    USE_INT32: tl.constexpr = False,
    IS_SIGMOID: tl.constexpr = False,
):
    # This is the IsoExec GDN out-norm program, adapted only from its
    # zero-centred Megatron gamma to the official HF checkpoint's direct
    # scale.  For N=128, two rows share each warp (ROWS_PER_PROGRAM = 2 * W)
    # and every row receives the exact same 16-lane reduction tree.
    pid = tl.program_id(0) if USE_INT32 else tl.program_id(0).to(tl.int64)
    row = pid * ROWS_PER_PROGRAM + tl.arange(0, ROWS_PER_PROGRAM)[:, None]
    cols = tl.arange(0, BLOCK)[None, :]
    out_off = row * BLOCK + cols

    if X_CONTIG:
        x_off = out_off
    else:
        xts = x_token_stride if USE_INT32 else x_token_stride.to(tl.int64)
        x_off = (row // HEADS) * xts + (row % HEADS) * BLOCK + cols

    if GATE_CONTIG:
        gate_off = out_off
    else:
        gts = gate_token_stride if USE_INT32 else gate_token_stride.to(tl.int64)
        gate_off = (row // HEADS) * gts + (row % HEADS) * BLOCK + cols

    if ALIGNED:
        x_bf16 = tl.load(x_ptr + x_off)
        g_bf16 = tl.load(gate_ptr + gate_off)
    else:
        mask = row < rows
        x_bf16 = tl.load(x_ptr + x_off, mask=mask, other=0.0)
        g_bf16 = tl.load(gate_ptr + gate_off, mask=mask, other=0.0)
    x = x_bf16.to(tl.float32)
    gate = g_bf16.to(tl.float32)
    sum_sq = tl.sum(x * x, axis=1)[:, None]
    inv = tl.rsqrt(sum_sq / BLOCK + eps)

    # For Qwen3.8/Qwen4-Exp sigmoid gated RMSNorm, match vLLM/FLA layernorm_guard's
    # FP32-through-final-store arithmetic (and FP32 backward). For Qwen3.5 SiLU/Swish,
    # preserve the exact BF16 intermediate rounding + ATen FP32 SiLU expression.
    if IS_SIGMOID:
        weight = tl.load(weight_ptr + cols, eviction_policy="evict_last").to(tl.float32)
        out = ((x * inv) * weight) * tl.sigmoid(gate)
    else:
        weight = tl.load(weight_ptr + cols, eviction_policy="evict_last").to(tl.bfloat16)
        norm_bf16 = (x * inv).to(tl.bfloat16)
        scaled_bf16 = (norm_bf16.to(tl.float32) * weight).to(tl.bfloat16)
        gate_act = _qwen35_silu_exact_bf16(gate)
        out = scaled_bf16.to(tl.float32) * gate_act
    if ALIGNED:
        tl.store(out_ptr + out_off, out)
    else:
        tl.store(out_ptr + out_off, out, mask=mask)


def _require_sm100_bf16(tensor: torch.Tensor, operation: str) -> None:
    if not tensor.is_cuda or tensor.dtype is not torch.bfloat16:
        raise RuntimeError(f"{operation} requires BF16 CUDA tensors")
    if not is_sm100(tensor.device):
        raise RuntimeError(f"{operation} supports only B200/SM100")


def _uniform_norm_row_stride(
    tensor: torch.Tensor,
    width: int,
) -> int | None:
    """Return the physical stride between logical norm rows when uniform.

    Qwen attention's official q_proj layout is per-head ``[q256, gate256]``.
    Its Q view is therefore not contiguous, but every 256-wide Q row starts
    exactly 512 elements after the previous row.  The norm kernel already
    accepts a row stride, so packing that view first is unnecessary.  Reject
    irregular views here and retain the prior contiguous fallback.
    """

    if tensor.ndim < 1 or tensor.shape[-1] != width or tensor.stride(-1) != 1:
        return None
    if tensor.ndim == 1:
        return width
    row_stride = tensor.stride(-2)
    expected = row_stride
    for dimension in range(tensor.ndim - 2, -1, -1):
        if tensor.stride(dimension) != expected:
            return None
        expected *= tensor.shape[dimension]
    return row_stride


def qwen35_zero_centered_rms_norm_forward(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Qwen RMSNorm: ``norm(x.float()) * (1 + weight.float()) -> BF16``."""
    _require_sm100_bf16(hidden_states, "Qwen3.5 zero-centered RMSNorm")
    width = hidden_states.shape[-1]
    if width not in QWEN35_ZERO_CENTERED_NORM_WIDTHS or weight.shape != (width,):
        raise RuntimeError(
            f"unsupported Qwen3.5 RMSNorm shape {tuple(hidden_states.shape)}, {tuple(weight.shape)}"
        )
    if weight.dtype is not torch.bfloat16 or weight.device != hidden_states.device:
        raise RuntimeError("Qwen3.5 RMSNorm weight must be BF16 on the input device")
    row_stride = _uniform_norm_row_stride(hidden_states, width)
    heads = 0
    token_stride = 0
    if hidden_states.ndim == 3 and hidden_states.stride(-1) == 1:
        # Native packed QKV has a gap between tokens, not between columns.
        x = hidden_states
        row_stride = x.stride(1)
        heads, token_stride = x.shape[1], x.stride(0)
        if x.is_contiguous():
            resolved = (x, True, 0, 0, width)
        elif row_stride < 0 or token_stride < 0:
            packed = x.reshape(-1, width).contiguous()
            resolved = (packed, True, 0, 0, width)
        elif heads == 1:
            resolved = (x, False, 0, 0, token_stride)
        elif token_stride == heads * row_stride:
            resolved = (x, False, 0, 0, row_stride)
        else:
            resolved = (x, False, heads, token_stride, row_stride)
    elif row_stride is None:
        x = hidden_states.reshape(-1, width).contiguous()
        row_stride = x.stride(0)
        resolved = (x, True, 0, 0, row_stride)
    else:
        x = hidden_states
        resolved = (x, x.is_contiguous(), 0, 0, row_stride)
    return sm100_rms_norm_forward(
        hidden_states,
        weight,
        eps,
        zero_centered=True,
        use_rsqrt=True,
        use_gemma_sum=True,
        resolved_layout=resolved,
    )


def qwen35_fused_add_zero_centered_rms_norm_forward(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    *, extra: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse rollout residual add and Qwen RMSNorm without moving a cast.

    The returned pair is ``(normalized, added_residual)``.  HF deliberately
    keeps the two operations separate so autograd/gradient-checkpoint state is
    ordinary upstream-visible tensor state; this rollout helper owns no model
    Parameter and changes only launch/data-movement composition.
    """

    _require_sm100_bf16(hidden_states, "Qwen3.5 fused add RMSNorm")
    if hidden_states.shape != residual.shape:
        raise RuntimeError(
            "Qwen3.5 fused add RMSNorm requires matched input shapes"
        )
    if residual.dtype is not torch.bfloat16 or residual.device != hidden_states.device:
        raise RuntimeError(
            "Qwen3.5 fused add RMSNorm residual must be matched BF16"
        )
    width = hidden_states.shape[-1]
    if width != 2048 or weight.shape != (width,):
        raise RuntimeError(
            "Qwen3.5 fused add RMSNorm requires width 2048"
        )
    if weight.dtype is not torch.bfloat16 or weight.device != hidden_states.device:
        raise RuntimeError(
            "Qwen3.5 fused add RMSNorm weight must be BF16 on the input device"
        )
    if extra is not None and (
        extra.shape != hidden_states.shape or extra.dtype != hidden_states.dtype
        or extra.device != hidden_states.device
    ):
        raise RuntimeError("Qwen3.5 MoE add RMSNorm requires a matched BF16 summand")
    return sm100_fused_add_rms_norm_forward(
        hidden_states,
        residual,
        weight,
        eps,
        extra=extra,
        zero_centered=True,
        use_rsqrt=True,
        use_gemma_sum=True,
    )


def qwen35_gdn_gated_rms_norm_forward(
    hidden_states: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Direct-scale RMSNorm followed by the GDN SiLU output gate."""
    _require_sm100_bf16(hidden_states, "Qwen3.5 GDN gated RMSNorm")
    if hidden_states.shape != gate.shape or hidden_states.shape[-1] != 128:
        raise RuntimeError("Qwen3.5 GDN gated norm requires matched [...,128] inputs")
    if weight.shape != (128,) or gate.dtype is not torch.bfloat16:
        raise RuntimeError("Qwen3.5 GDN gated norm requires BF16 weight [128] and gate")
    if gate.device != hidden_states.device or weight.device != hidden_states.device:
        raise RuntimeError("Qwen3.5 GDN gated norm tensors must share one device")
    if hidden_states.ndim < 3 or gate.ndim != hidden_states.ndim:
        raise RuntimeError(
            "Qwen3.5 GDN gated norm requires [...,heads,128] tensors"
        )
    heads = hidden_states.shape[-2]
    if heads != 32 or gate.stride(-1) != 1 or gate.stride(-2) != 128:
        raise RuntimeError(
            "Qwen3.5 GDN gated norm requires 32 dense heads and permits "
            "striding only between tokens"
        )
    out = torch.empty(
        hidden_states.shape, dtype=hidden_states.dtype, device=hidden_states.device
    )
    rows = hidden_states.numel() // 128
    if rows == 0:
        return out

    if hidden_states.is_contiguous():
        x_in = hidden_states
        x_contig = True
        x_token_stride = 0
    elif (
        hidden_states.ndim == 3
        and hidden_states.stride(-1) == 1
        and hidden_states.stride(1) == 128
        and hidden_states.stride(0) >= 0
    ):
        x_in = hidden_states
        x_contig = hidden_states.stride(0) == heads * 128
        x_token_stride = hidden_states.stride(0)
    else:
        x3 = hidden_states.reshape(-1, heads, 128)
        if not x3.is_contiguous():
            x3 = x3.contiguous()
        x_in = x3
        x_contig = True
        x_token_stride = 0

    # Do not compact z3: IsoExec's complete module consumes the gate as the
    # strided slice of the packed qkvzba projection.
    z3 = gate if gate.ndim == 3 else gate.reshape(-1, heads, 128)
    if z3.stride(0) < 0:
        z3 = z3.contiguous()
    gate_token_stride = z3.stride(0)
    gate_contig = z3.is_contiguous() and (gate_token_stride == heads * 128 or z3.shape[0] <= 1)

    if rows <= 64:
        rows_per_program, num_warps, num_stages = 2, 1, 1
    else:
        rows_per_program, num_warps, num_stages = 16, 8, 2

    max_row = rows + rows_per_program
    max_token = (rows - 1) // heads
    max_padded_token = (max_row - 1) // heads
    use_int32 = (
        max_row * 128 < 0x7FFF_FFFF
        and (x_contig or (max_padded_token * x_token_stride + heads * 128 < 0x7FFF_FFFF))
        and (
            gate_contig
            or (
                max_token * gate_token_stride + heads * 128 < 0x7FFF_FFFF
                and max_padded_token * gate_token_stride + heads * 128 < 0x7FFF_FFFF
            )
        )
    )

    with torch.cuda.device(hidden_states.device):
        _qwen35_gdn_gated_norm_kernel[(triton.cdiv(rows, rows_per_program),)](
            x_in,
            z3,
            weight.contiguous(),
            out,
            rows,
            x_token_stride,
            gate_token_stride,
            eps=float(eps),
            HEADS=heads,
            BLOCK=128,
            ROWS_PER_PROGRAM=rows_per_program,
            X_CONTIG=x_contig,
            GATE_CONTIG=gate_contig,
            ALIGNED=(rows % rows_per_program == 0),
            USE_INT32=use_int32,
            num_warps=num_warps,
            num_stages=num_stages,
            enable_fp_fusion=False,
        )
    return out


def sm100_gdn_gated_rms_norm_forward(
    hidden_states: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    *,
    activation: str = "silu",
) -> torch.Tensor:
    """General SM100 gated RMSNorm forward supporting arbitrary ``[..., 128]`` and SiLU/sigmoid."""
    if activation not in ("silu", "swish", "sigmoid"):
        raise ValueError(
            f"sm100_gdn_gated_rms_norm_forward supports activation in ('silu', 'swish', 'sigmoid'), "
            f"got {activation!r}"
        )
    _require_sm100_bf16(hidden_states, "SM100 GDN gated RMSNorm")
    if hidden_states.shape != gate.shape or hidden_states.ndim < 2 or hidden_states.shape[-1] != 128:
        raise ValueError(
            f"SM100 GDN gated norm requires matched >=2D [..., 128] inputs, "
            f"got x={tuple(hidden_states.shape)} gate={tuple(gate.shape)}"
        )
    if weight.shape != (128,) or gate.dtype is not torch.bfloat16:
        raise ValueError("SM100 GDN gated norm requires BF16 gate and weight [128]")
    if gate.device != hidden_states.device or weight.device != hidden_states.device:
        raise ValueError("SM100 GDN gated norm tensors must share one device")
    is_sigmoid = activation == "sigmoid"
    if (
        not is_sigmoid
        and hidden_states.ndim >= 3
        and hidden_states.shape[-2] == 32
        and gate.stride(-1) == 1
        and gate.stride(-2) == 128
    ):
        return qwen35_gdn_gated_rms_norm_forward(hidden_states, gate, weight, eps)

    out = torch.empty(
        hidden_states.shape, dtype=hidden_states.dtype, device=hidden_states.device
    )
    rows = hidden_states.numel() // 128
    if rows == 0:
        return out
    x_in = hidden_states if hidden_states.is_contiguous() else hidden_states.contiguous()
    z_in = gate if gate.is_contiguous() else gate.contiguous()
    if is_sigmoid:
        if weight.dtype not in (torch.bfloat16, torch.float32):
            raise ValueError(
                f"SM100 GDN sigmoid gated norm requires BF16 or FP32 weight, got {weight.dtype}"
            )
        w_in = weight if weight.is_contiguous() else weight.contiguous()
    else:
        w_in = (
            weight
            if (weight.dtype is torch.bfloat16 and weight.is_contiguous())
            else weight.to(torch.bfloat16).contiguous()
        )
    if rows <= 64:
        rows_per_program, num_warps, num_stages = 2, 1, 1
    else:
        rows_per_program, num_warps, num_stages = 16, 8, 2
    use_int32 = (rows + rows_per_program) * 128 < 0x7FFF_FFFF
    with torch.cuda.device(hidden_states.device):
        _qwen35_gdn_gated_norm_kernel[(triton.cdiv(rows, rows_per_program),)](
            x_in,
            z_in,
            w_in,
            out,
            rows,
            0,
            0,
            eps=float(eps),
            HEADS=1,
            BLOCK=128,
            ROWS_PER_PROGRAM=rows_per_program,
            X_CONTIG=True,
            GATE_CONTIG=True,
            ALIGNED=(rows % rows_per_program == 0),
            USE_INT32=use_int32,
            IS_SIGMOID=is_sigmoid,
            num_warps=num_warps,
            num_stages=num_stages,
            enable_fp_fusion=False,
        )
    return out


@triton.jit
def _qwen35_rope_pair_kernel(
    q_ptr,
    k_ptr,
    cos_ptr,
    sin_ptr,
    q_out_ptr,
    k_out_ptr,
    q_token_stride,
    q_head_stride,
    k_token_stride,
    k_head_stride,
    cos_token_stride,
    q_out_token_stride,
    q_out_head_stride,
    k_out_token_stride,
    k_out_head_stride,
    Q_HEADS: tl.constexpr,
    K_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    ROTARY_DIM: tl.constexpr,
    CACHED: tl.constexpr = False,
    positions_ptr=None,
    axes_ptr=None,
    columns_ptr=None,
    position_token_stride: tl.constexpr = 0,
    position_axis_stride: tl.constexpr = 0,
    gate_ptr=None,
    gate_out_ptr=None,
    gate_token_stride: tl.constexpr = 0,
    gate_head_stride: tl.constexpr = 0,
    GATED: tl.constexpr = False,
):
    token = tl.program_id(0).to(tl.int64)
    combined_head = tl.program_id(1)
    is_q = combined_head < Q_HEADS
    head = tl.where(is_q, combined_head, combined_head - Q_HEADS)
    cols = tl.arange(0, HEAD_DIM)
    q_base = q_ptr + token * q_token_stride + head * q_head_stride
    k_base = k_ptr + token * k_token_stride + head * k_head_stride
    q_out_base = q_out_ptr + token * q_out_token_stride + head * q_out_head_stride
    k_out_base = k_out_ptr + token * k_out_token_stride + head * k_out_head_stride
    in_base = tl.where(is_q, q_base, k_base)
    out_base = tl.where(is_q, q_out_base, k_out_base)
    x = tl.load(in_base + cols).to(tl.float32)
    half = ROTARY_DIM // 2
    partner_col = tl.where(cols < half, cols + half, cols - half)
    partner = tl.load(in_base + partner_col, mask=cols < ROTARY_DIM, other=0.0).to(tl.float32)
    rotated = tl.where(cols < half, -partner, partner)
    if CACHED:
        c_axis = tl.load(axes_ptr + cols, cols < ROTARY_DIM, 0)
        s_axis = tl.load(axes_ptr + ROTARY_DIM + cols, cols < ROTARY_DIM, 0)
        c_col = tl.load(columns_ptr + cols, cols < ROTARY_DIM, 0)
        s_col = tl.load(columns_ptr + ROTARY_DIM + cols, cols < ROTARY_DIM, 0)
        c_pos = tl.load(positions_ptr + token * position_token_stride + c_axis * position_axis_stride,
                        cols < ROTARY_DIM, 0).to(tl.int64)
        s_pos = tl.load(positions_ptr + token * position_token_stride + s_axis * position_axis_stride,
                        cols < ROTARY_DIM, 0).to(tl.int64)
        cos = tl.load(cos_ptr + c_pos * cos_token_stride + c_col, cols < ROTARY_DIM, 1.0).to(tl.float32)
        sin = tl.load(cos_ptr + s_pos * cos_token_stride + s_col, cols < ROTARY_DIM, 0.0).to(tl.float32)
    else:
        cos = tl.load(
            cos_ptr + token * cos_token_stride + cols,
            mask=cols < ROTARY_DIM,
            other=1.0,
        ).to(tl.float32)
        sin = tl.load(
            sin_ptr + token * cos_token_stride + cols,
            mask=cols < ROTARY_DIM,
            other=0.0,
        ).to(tl.float32)
    y = tl.where(cols < ROTARY_DIM, x * cos + rotated * sin, x)
    tl.store(out_base + cols, y)
    if GATED:
        gate = tl.load(gate_ptr + token * gate_token_stride + head * gate_head_stride + cols,
                       is_q, 0)
        tl.store(gate_out_ptr + (token * Q_HEADS + head) * HEAD_DIM + cols, gate, is_q)


def qwen35_cached_rope_forward(query, key, gate, positions, table, axes, columns):
    """Native cache addressing and gate packing around the unchanged rotation."""
    _require_sm100_bf16(query, "Qwen3.5 cached RoPE")
    tokens = query.shape[0]
    if query.shape != (tokens, 16, 256) or key.shape != (tokens, 2, 256) or gate.shape != query.shape:
        raise ValueError("Qwen3.5 cached RoPE requires matched Q16/K2/gate D256")
    if any(t.device != query.device or t.dtype != torch.bfloat16 for t in (key, gate, table)):
        raise ValueError("Qwen3.5 cached RoPE requires same-device BF16 data")
    if any(t.stride(-1) != 1 for t in (query, key, gate, table)) or table.ndim != 2 or table.shape[1] != 64:
        raise ValueError("Qwen3.5 cached RoPE requires dense columns and a half-width cache")
    if positions.shape not in ((tokens,), (3, tokens)) or positions.dtype not in (torch.int32, torch.int64):
        raise ValueError("Qwen3.5 cached RoPE requires integer [T] or [3,T] positions")
    if any(t.device != query.device for t in (positions, axes, columns)):
        raise ValueError("Qwen3.5 RoPE metadata must share the data device")
    if any(t.shape != (128,) or t.dtype != torch.int64 or not t.is_contiguous() for t in (axes, columns)):
        raise ValueError("Qwen3.5 cached RoPE requires constructed axis/column maps")
    q_out = torch.empty(query.shape, dtype=query.dtype, device=query.device)
    k_out = torch.empty(key.shape, dtype=key.dtype, device=key.device)
    g_out = torch.empty(gate.shape, dtype=gate.dtype, device=gate.device)
    _qwen35_rope_pair_kernel[(tokens, 18)](
        query, key, table, table, q_out, k_out,
        query.stride(0), query.stride(1), key.stride(0), key.stride(1), table.stride(0),
        q_out.stride(0), q_out.stride(1), k_out.stride(0), k_out.stride(1),
        Q_HEADS=16, K_HEADS=2, HEAD_DIM=256, ROTARY_DIM=64,
        CACHED=True, positions_ptr=positions, axes_ptr=axes, columns_ptr=columns,
        position_token_stride=positions.stride(-1),
        position_axis_stride=positions.stride(0) if positions.ndim == 2 else 0,
        gate_ptr=gate, gate_out_ptr=g_out, GATED=True,
        gate_token_stride=gate.stride(0), gate_head_stride=gate.stride(1),
        num_warps=4, num_stages=1,
    )
    return q_out, k_out, g_out


def qwen35_text_rope_forward(
    query: torch.Tensor,
    key: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply the official text partial-NeoX RoPE to contiguous ``[T,H,256]`` Q/K."""
    _require_sm100_bf16(query, "Qwen3.5 text RoPE")
    if query.ndim != 3 or key.ndim != 3:
        raise RuntimeError("Qwen3.5 text RoPE requires Q/K [T,H,256]")
    if query.shape != (query.shape[0], 16, 256) or key.shape != (query.shape[0], 2, 256):
        raise RuntimeError("Qwen3.5-35B text RoPE requires Hq/Hkv/D=16/2/256")
    if key.dtype is not torch.bfloat16 or key.device != query.device:
        raise RuntimeError("Qwen3.5 text RoPE Q/K must be matched BF16 tensors")
    cos = cos.reshape(query.shape[0], -1).contiguous()
    sin = sin.reshape(query.shape[0], -1).contiguous()
    if cos.shape != (query.shape[0], 64) or sin.shape != cos.shape:
        raise RuntimeError("Qwen3.5 text RoPE requires per-token cos/sin [T,64]")
    if cos.dtype is not torch.bfloat16 or sin.dtype is not torch.bfloat16:
        raise RuntimeError("Qwen3.5 text RoPE cos/sin wire must be BF16")
    q = query.contiguous()
    k = key.contiguous()
    q_out = torch.empty_like(q)
    k_out = torch.empty_like(k)
    _qwen35_rope_pair_kernel[(q.shape[0], q.shape[1] + k.shape[1])](
        q,
        k,
        cos,
        sin,
        q_out,
        k_out,
        q.stride(0),
        q.stride(1),
        k.stride(0),
        k.stride(1),
        cos.stride(0),
        q_out.stride(0),
        q_out.stride(1),
        k_out.stride(0),
        k_out.stride(1),
        Q_HEADS=16,
        K_HEADS=2,
        HEAD_DIM=256,
        ROTARY_DIM=64,
        # Inactive tensor arguments avoid None-pointer lowering in Inductor.
        # CACHED/GATED are false, so these aliases are never read or written.
        positions_ptr=q, axes_ptr=q, columns_ptr=q,
        gate_ptr=q, gate_out_ptr=q_out, GATED=False,
        CACHED=False, position_token_stride=0, position_axis_stride=0,
        gate_token_stride=0, gate_head_stride=0,
        num_warps=4,
        num_stages=1,
    )
    return q_out, k_out


def neox_qk_rope_forward(
    query: torch.Tensor,
    key: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    rotary_dim: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply general SM100 split-half (full or partial) NeoX RoPE to ``[T, H, D]`` Q/K."""
    _require_sm100_bf16(query, "SM100 NeoX QK RoPE")
    if query.ndim != 3 or key.ndim != 3:
        raise ValueError("neox_qk_rope_forward requires 3D Q/K [T, H, D]")
    tokens, q_heads, head_dim = (int(d) for d in query.shape)
    k_tokens, k_heads, k_head_dim = (int(d) for d in key.shape)
    if k_tokens != tokens or k_head_dim != head_dim:
        raise ValueError(
            f"neox_qk_rope_forward Q/K mismatch: q={tuple(query.shape)} k={tuple(key.shape)}"
        )
    if head_dim <= 0 or (head_dim & (head_dim - 1)) != 0:
        raise ValueError(
            f"neox_qk_rope_forward requires power-of-two head_dim, got {head_dim}"
        )
    if key.dtype is not torch.bfloat16 or key.device != query.device:
        raise ValueError("neox_qk_rope_forward requires same-device BF16 Q and K")
    if cos.ndim < 2 or sin.shape != cos.shape:
        raise ValueError(
            f"neox_qk_rope_forward requires matching >=2D cos/sin, "
            f"got cos={tuple(cos.shape)} sin={tuple(sin.shape)}"
        )
    r_dim = int(cos.shape[-1]) if rotary_dim is None else int(rotary_dim)
    if r_dim <= 0 or (r_dim % 2) != 0 or r_dim > head_dim:
        raise ValueError(
            f"neox_qk_rope_forward requires even 0 < rotary_dim <= head_dim ({head_dim}), got {r_dim}"
        )
    if int(cos.shape[-1]) != r_dim or math.prod(cos.shape[:-1]) != tokens:
        raise ValueError(
            f"neox_qk_rope_forward expects cos/sin with trailing dim {r_dim} and "
            f"{tokens} leading tokens, got cos={tuple(cos.shape)}"
        )
    if cos.device != query.device or sin.device != query.device:
        raise ValueError("neox_qk_rope_forward requires cos/sin on query.device")
    q = query if query.is_contiguous() else query.contiguous()
    k = key if key.is_contiguous() else key.contiguous()
    q_out = torch.empty_like(q)
    k_out = torch.empty_like(k)
    if tokens == 0 or (q_heads + k_heads) == 0:
        return q_out, k_out
    cos_2d = cos.reshape(tokens, r_dim)
    sin_2d = sin.reshape(tokens, r_dim)
    cos_bf16 = cos_2d if (cos_2d.dtype is torch.bfloat16 and cos_2d.is_contiguous()) else cos_2d.to(torch.bfloat16).contiguous()
    sin_bf16 = sin_2d if (sin_2d.dtype is torch.bfloat16 and sin_2d.is_contiguous()) else sin_2d.to(torch.bfloat16).contiguous()
    dummy_i64 = torch.empty((1,), dtype=torch.int64, device=query.device)
    dummy_bf16 = torch.empty((1,), dtype=torch.bfloat16, device=query.device)
    with torch.cuda.device(query.device):
        _qwen35_rope_pair_kernel[(tokens, q_heads + k_heads)](
            q,
            k,
            cos_bf16,
            sin_bf16,
            q_out,
            k_out,
            q.stride(0),
            q.stride(1),
            k.stride(0),
            k.stride(1),
            cos_bf16.stride(0),
            q_out.stride(0),
            q_out.stride(1),
            k_out.stride(0),
            k_out.stride(1),
            Q_HEADS=q_heads,
            K_HEADS=k_heads,
            HEAD_DIM=head_dim,
            ROTARY_DIM=r_dim,
            CACHED=False,
            positions_ptr=dummy_i64,
            axes_ptr=dummy_i64,
            columns_ptr=dummy_i64,
            position_token_stride=0,
            position_axis_stride=0,
            gate_ptr=dummy_bf16,
            gate_out_ptr=dummy_bf16,
            gate_token_stride=0,
            gate_head_stride=0,
            GATED=False,
            num_warps=4,
            num_stages=1,
            enable_fp_fusion=False,
        )
    return q_out, k_out


__all__ = [
    "neox_qk_rope_forward",
    "qwen35_fused_add_zero_centered_rms_norm_forward",
    "qwen35_gdn_gated_rms_norm_forward",
    "qwen35_text_rope_forward",
    "qwen35_zero_centered_rms_norm_forward",
    "sm100_gdn_gated_rms_norm_forward",
]
