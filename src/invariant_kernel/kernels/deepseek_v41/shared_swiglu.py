# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Fused separate-input clamped SwiGLU + packed UE8M0 FP8 quant & backward for DeepSeek-V4.1.

Eliminates:
1. ``torch.cat((gate, up), dim=-1)`` memory copies ahead of shared-expert FP8
   quantization (reads separate ``gate [M, I]`` and ``up [M, I]`` directly).
2. The duplicate eager PyTorch clamped-SwiGLU forward pass on activation-checkpoint
   Pass 2 (emits BF16 ``act`` in the exact same single pass when ``emit_bf16_act=True``,
   and skips writing ``act`` completely on Pass 1 / eval when ``emit_bf16_act=False``).
3. Chunked eager PyTorch clamped-SwiGLU backward passes (replaced by a single-pass
   64-bit-addressed Triton kernel).

Arithmetic contract (``swiglu_limit > 0.0``):
- Forward FP8 quantization + packed INT32 UE8M0 scale uses the exact bit-identical
  ``0-ULP`` PTX sequence from ``kernels/common/fp8/shared_expert.py`` and
  ``kernels/common/fp8/moe.py`` (``tl_ex2_noftz``, ``tl_mul_rn``, ``tl_rcp_approx``
  imported from ``kernels/common/triton_ptx_math.py`` with ``enable_fp_fusion=False``),
  with fixed ``BLOCK_M=4``, ``BLOCK_K=128``, ``num_warps=4`` across all ``M``
  (zero regime switch, full 64-bit ``tl.int64`` row addressing for ``512K+`` tokens).
- Backward computes exact clamped SwiGLU VJP in FP32 with ``tl.int64`` row addressing.
"""

from __future__ import annotations

import contextlib
import math

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra import libdevice

from ..common.dummy_buf import get_dummy_out_buf
from ..common.fp8.quant import FP8_BLOCK_SIZE, ceil_to_ue8m0_tensor
from ..common.triton_ptx_math import tl_ex2_noftz, tl_mul_rn, tl_rcp_approx

_SHARED_SWIGLU_FWD_BLOCK_M: int = 4
_SHARED_SWIGLU_BWD_BLOCK_M: int = 4
_SHARED_SWIGLU_BWD_BLOCK_K: int = 256


@triton.jit(do_not_specialize=["M"])
def _dsv41_shared_clamped_swiglu_quant_fwd_kernel(
    Gate_ptr,
    Up_ptr,
    Q_ptr,
    S_ptr,
    Act_ptr,
    M,
    INTERMEDIATE: tl.constexpr,
    stride_gm,
    stride_um,
    stride_qm,
    stride_sm,
    stride_sk,
    stride_am,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SWIGLU_LIMIT: tl.constexpr,
    EMIT_ACT: tl.constexpr,
):
    """Fused separate-input bit-exact clamped BF16 SwiGLU + 1x128 packed UE8M0 FP8 quant."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_k4 = tl.program_id(1).to(tl.int64)
    m64 = M + tl.zeros((), dtype=tl.int64)
    inter64 = INTERMEDIATE + tl.zeros((), dtype=tl.int64)
    sgm = stride_gm + tl.zeros((), dtype=tl.int64)
    sum64 = stride_um + tl.zeros((), dtype=tl.int64)
    sqm = stride_qm + tl.zeros((), dtype=tl.int64)
    ssm = stride_sm + tl.zeros((), dtype=tl.int64)
    ssk = stride_sk + tl.zeros((), dtype=tl.int64)
    sam = stride_am + tl.zeros((), dtype=tl.int64)

    row_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
    row_mask = row_offs < m64
    packed = tl.zeros([BLOCK_M], dtype=tl.int32)

    for sub in tl.static_range(4):
        k_blk = pid_k4 * 4 + sub
        if k_blk * BLOCK_K < INTERMEDIATE:
            k_offs = k_blk * BLOCK_K + tl.arange(0, BLOCK_K).to(tl.int64)
            mask = row_mask[:, None] & (k_offs[None, :] < inter64)
            g_val = tl.load(
                Gate_ptr + row_offs[:, None] * sgm + k_offs[None, :],
                mask=mask,
                other=0.0,
            ).to(tl.float32)
            u_val = tl.load(
                Up_ptr + row_offs[:, None] * sum64 + k_offs[None, :],
                mask=mask,
                other=0.0,
            ).to(tl.float32)

            if SWIGLU_LIMIT > 0.0:
                g_val = tl.minimum(g_val, SWIGLU_LIMIT)
                u_val = tl.clamp(u_val, -SWIGLU_LIMIT, SWIGLU_LIMIT)
                # Exact 0-ULP BF16 SwiGLU matching common/fp8/{shared_expert,moe}.py.
                e_val = tl_ex2_noftz(tl_mul_rn(g_val, -1.4426950408889634))
                rcp_val = tl_rcp_approx(1.0 + e_val)
                silu = tl_mul_rn(g_val, rcp_val).to(tl.bfloat16).to(tl.float32)
                swiglu_bf16 = tl_mul_rn(silu, u_val).to(tl.bfloat16)
            else:
                denominator = 1.0 + libdevice.exp(-g_val)
                silu = tl.div_rn(g_val, denominator).to(tl.bfloat16).to(tl.float32)
                swiglu_bf16 = tl_mul_rn(silu, u_val).to(tl.bfloat16)

            if EMIT_ACT:
                tl.store(
                    Act_ptr + row_offs[:, None] * sam + k_offs[None, :],
                    swiglu_bf16.to(Act_ptr.dtype.element_ty),
                    mask=mask,
                )

            swiglu_f32 = swiglu_bf16.to(tl.float32)
            amax = tl.maximum(tl.max(tl.abs(swiglu_f32), axis=1), 1e-4)
            raw_scale = amax / 448.0
            s_int = raw_scale.to(tl.int32, bitcast=True)
            scale = ((s_int + 0x007FFFFF) & 0x7F800000).to(tl.float32, bitcast=True)
            q_vals = tl.clamp(swiglu_f32 / scale[:, None], -448.0, 448.0).to(
                Q_ptr.dtype.element_ty
            )
            tl.store(
                Q_ptr + row_offs[:, None] * sqm + k_offs[None, :],
                q_vals,
                mask=mask,
            )
            exp_byte = (scale.to(tl.int32, bitcast=True) >> 23) & 0xFF
            packed = packed | (exp_byte << (sub * 8))

    tl.store(
        S_ptr + row_offs * ssm + pid_k4 * ssk,
        packed,
        mask=row_mask,
    )


@triton.jit(do_not_specialize=["M"])
def _dsv41_shared_clamped_swiglu_bwd_kernel(
    Grad_ptr,
    Gate_ptr,
    Up_ptr,
    DGate_ptr,
    DUp_ptr,
    M,
    INTERMEDIATE: tl.constexpr,
    stride_gam,
    stride_gm,
    stride_um,
    stride_dgm,
    stride_dum,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SWIGLU_LIMIT: tl.constexpr,
):
    """Single-pass 64-bit-indexed clamped SwiGLU backward producing ``(d_gate, d_up)``."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_k = tl.program_id(1).to(tl.int64)
    m64 = M + tl.zeros((), dtype=tl.int64)
    inter64 = INTERMEDIATE + tl.zeros((), dtype=tl.int64)
    sgam = stride_gam + tl.zeros((), dtype=tl.int64)
    sgm = stride_gm + tl.zeros((), dtype=tl.int64)
    sum64 = stride_um + tl.zeros((), dtype=tl.int64)
    sdgm = stride_dgm + tl.zeros((), dtype=tl.int64)
    sdum = stride_dum + tl.zeros((), dtype=tl.int64)

    row_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
    k_offs = pid_k * BLOCK_K + tl.arange(0, BLOCK_K).to(tl.int64)
    mask = (row_offs[:, None] < m64) & (k_offs[None, :] < inter64)

    ga = tl.load(Grad_ptr + row_offs[:, None] * sgam + k_offs[None, :], mask=mask, other=0.0).to(tl.float32)
    g_raw = tl.load(Gate_ptr + row_offs[:, None] * sgm + k_offs[None, :], mask=mask, other=0.0).to(tl.float32)
    u_raw = tl.load(Up_ptr + row_offs[:, None] * sum64 + k_offs[None, :], mask=mask, other=0.0).to(tl.float32)

    if SWIGLU_LIMIT > 0.0:
        g_c = tl.minimum(g_raw, SWIGLU_LIMIT)
        u_c = tl.clamp(u_raw, -SWIGLU_LIMIT, SWIGLU_LIMIT)
    else:
        g_c = g_raw
        u_c = u_raw

    sig = tl.sigmoid(g_c)
    silu_g = g_c * sig
    d_silu_g = sig * (1.0 + g_c * (1.0 - sig))
    d_gate = ga * u_c * d_silu_g
    d_up = ga * silu_g
    if SWIGLU_LIMIT > 0.0:
        d_gate = tl.where(g_raw <= SWIGLU_LIMIT, d_gate, 0.0)
        d_up = tl.where((u_raw >= -SWIGLU_LIMIT) & (u_raw <= SWIGLU_LIMIT), d_up, 0.0)

    tl.store(
        DGate_ptr + row_offs[:, None] * sdgm + k_offs[None, :],
        d_gate.to(DGate_ptr.dtype.element_ty),
        mask=mask,
    )
    tl.store(
        DUp_ptr + row_offs[:, None] * sdum + k_offs[None, :],
        d_up.to(DUp_ptr.dtype.element_ty),
        mask=mask,
    )


def _alloc_tma_mn_major_packed_scale(m: int, s_cols: int, device: torch.device) -> torch.Tensor:
    """Allocate 16B-TMA-aligned MN-major INT32 packed-UE8M0 scale storage ``[M, s_cols]``."""
    aligned_m = ((max(m, 1) + 3) >> 2) << 2
    return torch.empty_strided((m, s_cols), (1, aligned_m), dtype=torch.int32, device=device)


def _shared_clamped_swiglu_quant_fwd_cpu_ref(
    gate: torch.Tensor,
    up: torch.Tensor,
    *,
    swiglu_limit: float,
    emit_bf16_act: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    m, inter = int(gate.shape[0]), int(gate.shape[1])
    k_blocks = math.ceil(inter / FP8_BLOCK_SIZE)
    s_cols = math.ceil(k_blocks / 4)
    device = gate.device

    g_f = gate.to(torch.float32)
    u_f = up.to(torch.float32)
    if swiglu_limit > 0.0:
        g_f = g_f.clamp(max=swiglu_limit)
        u_f = u_f.clamp(min=-swiglu_limit, max=swiglu_limit)
    silu = F.silu(g_f).to(torch.bfloat16).to(torch.float32)
    act_bf16 = (silu * u_f).to(torch.bfloat16)
    act_f32 = act_bf16.to(torch.float32)

    q = torch.empty((m, inter), dtype=torch.float8_e4m3fn, device=device)
    s = _alloc_tma_mn_major_packed_scale(m, s_cols, device)
    s.zero_()
    for k_blk in range(k_blocks):
        k0 = k_blk * FP8_BLOCK_SIZE
        k1 = min(k0 + FP8_BLOCK_SIZE, inter)
        blk = act_f32[:, k0:k1]
        amax = blk.abs().amax(dim=1).clamp(min=1e-4)
        scale = ceil_to_ue8m0_tensor(amax / 448.0)
        q[:, k0:k1] = (blk / scale.unsqueeze(1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        exp_byte = (scale.view(torch.int32) >> 23) & 0xFF
        s[:, k_blk // 4] |= exp_byte << ((k_blk % 4) * 8)
    act_out = (act_bf16 if gate.dtype is torch.bfloat16 else act_bf16.to(gate.dtype)) if emit_bf16_act else None
    return q, s, act_out


def dsv41_shared_clamped_swiglu_quant_fwd(
    gate: torch.Tensor,
    up: torch.Tensor,
    *,
    swiglu_limit: float = 10.0,
    emit_bf16_act: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Fused separate-input clamped BF16 SwiGLU + 1x128 packed UE8M0 FP8 quantization.

    Args:
        gate: ``[M, I]`` gate projection output (typically BF16).
        up: ``[M, I]`` up projection output matching ``gate`` shape/device.
        swiglu_limit: Upper clamp for ``gate`` and symmetric clamp for ``up`` (``0.0`` disables).
        emit_bf16_act: When ``True``, also writes the BF16 SwiGLU activation in the same pass
            (zero extra read). When ``False``, skips the BF16 write and returns ``None`` as the
            third tuple element.

    Returns:
        ``(act_fp8, act_scale_packed, act_bf16_or_none)``.
    """
    lim = float(swiglu_limit)
    if not math.isfinite(lim) or lim < 0.0:
        raise ValueError(
            f"dsv41_shared_clamped_swiglu_quant_fwd: swiglu_limit must be finite and >= 0.0, got {swiglu_limit!r}"
        )
    if gate.ndim != 2 or up.ndim != 2 or tuple(gate.shape) != tuple(up.shape):
        raise ValueError(
            f"dsv41_shared_clamped_swiglu_quant_fwd expects matching 2D (gate, up), "
            f"got {tuple(gate.shape)} and {tuple(up.shape)}"
        )
    if gate.device != up.device:
        raise ValueError("gate and up must share one device")

    m, inter = int(gate.shape[0]), int(gate.shape[1])
    device = gate.device
    k_blocks = math.ceil(inter / FP8_BLOCK_SIZE) if inter > 0 else 0
    s_cols = math.ceil(k_blocks / 4) if k_blocks > 0 else 0
    if m == 0 or inter == 0:
        empty_q = torch.empty((m, inter), dtype=torch.float8_e4m3fn, device=device)
        empty_s = torch.empty((m, s_cols), dtype=torch.int32, device=device)
        empty_act = torch.empty((m, inter), dtype=gate.dtype, device=device) if emit_bf16_act else None
        return empty_q, empty_s, empty_act

    if not gate.is_cuda:
        return _shared_clamped_swiglu_quant_fwd_cpu_ref(
            gate, up, swiglu_limit=lim, emit_bf16_act=bool(emit_bf16_act)
        )

    gate_c = gate if gate.is_contiguous() else gate.contiguous()
    up_c = up if up.is_contiguous() else up.contiguous()
    dev_idx = device.index
    need_dev_ctx = dev_idx is not None and torch.cuda.current_device() != dev_idx
    with torch.cuda.device(device) if need_dev_ctx else contextlib.nullcontext():
        q = torch.empty((m, inter), dtype=torch.float8_e4m3fn, device=device)
        s = _alloc_tma_mn_major_packed_scale(m, s_cols, device)
        if emit_bf16_act:
            act: torch.Tensor | None = torch.empty((m, inter), dtype=gate_c.dtype, device=device)
            act_ptr = act
            stride_am = act.stride(0)
        else:
            act = None
            act_ptr = get_dummy_out_buf(device, gate_c.dtype)
            stride_am = 0

        grid = (triton.cdiv(m, _SHARED_SWIGLU_FWD_BLOCK_M), s_cols)
        _dsv41_shared_clamped_swiglu_quant_fwd_kernel[grid](
            gate_c,
            up_c,
            q,
            s,
            act_ptr,
            m,
            inter,
            gate_c.stride(0),
            up_c.stride(0),
            q.stride(0),
            s.stride(0),
            s.stride(1),
            stride_am,
            BLOCK_M=_SHARED_SWIGLU_FWD_BLOCK_M,
            BLOCK_K=FP8_BLOCK_SIZE,
            SWIGLU_LIMIT=lim,
            EMIT_ACT=bool(emit_bf16_act),
            num_warps=4,
            num_stages=2,
            enable_fp_fusion=False,
        )
    return q, s, act


def _shared_clamped_swiglu_bwd_cpu_ref(
    grad_act: torch.Tensor,
    gate: torch.Tensor,
    up: torch.Tensor,
    *,
    swiglu_limit: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    ga = grad_act.to(torch.float32)
    g_raw = gate.to(torch.float32)
    u_raw = up.to(torch.float32)
    if swiglu_limit > 0.0:
        g_c = g_raw.clamp(max=swiglu_limit)
        u_c = u_raw.clamp(min=-swiglu_limit, max=swiglu_limit)
    else:
        g_c = g_raw
        u_c = u_raw
    sig = torch.sigmoid(g_c)
    silu_g = g_c * sig
    d_silu_g = sig * (1.0 + g_c * (1.0 - sig))
    d_gate = ga * u_c * d_silu_g
    d_up = ga * silu_g
    if swiglu_limit > 0.0:
        d_gate = torch.where(g_raw <= swiglu_limit, d_gate, torch.zeros_like(d_gate))
        d_up = torch.where(
            (u_raw >= -swiglu_limit) & (u_raw <= swiglu_limit), d_up, torch.zeros_like(d_up)
        )
    return d_gate.to(gate.dtype), d_up.to(up.dtype)


def dsv41_shared_clamped_swiglu_bwd(
    grad_act: torch.Tensor,
    gate: torch.Tensor,
    up: torch.Tensor,
    *,
    swiglu_limit: float = 10.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass clamped SwiGLU backward returning ``(d_gate, d_up)``."""
    lim = float(swiglu_limit)
    if not math.isfinite(lim) or lim < 0.0:
        raise ValueError(
            f"dsv41_shared_clamped_swiglu_bwd: swiglu_limit must be finite and >= 0.0, got {swiglu_limit!r}"
        )
    if tuple(grad_act.shape) != tuple(gate.shape) or tuple(up.shape) != tuple(gate.shape):
        raise ValueError(
            f"dsv41_shared_clamped_swiglu_bwd expects matching shapes, got "
            f"grad_act={tuple(grad_act.shape)}, gate={tuple(gate.shape)}, up={tuple(up.shape)}"
        )
    if grad_act.device != gate.device or up.device != gate.device:
        raise ValueError("grad_act, gate, and up must share one device")

    orig_shape = gate.shape
    if gate.numel() == 0:
        return torch.empty_like(gate), torch.empty_like(up)

    if not gate.is_cuda:
        return _shared_clamped_swiglu_bwd_cpu_ref(grad_act, gate, up, swiglu_limit=lim)

    inter = int(orig_shape[-1])
    m = int(gate.numel() // inter)
    ga_2d = grad_act.reshape(m, inter).contiguous()
    g_2d = gate.reshape(m, inter).contiguous()
    u_2d = up.reshape(m, inter).contiguous()

    device = gate.device
    dev_idx = device.index
    need_dev_ctx = dev_idx is not None and torch.cuda.current_device() != dev_idx
    with torch.cuda.device(device) if need_dev_ctx else contextlib.nullcontext():
        dg_2d = torch.empty((m, inter), dtype=gate.dtype, device=device)
        du_2d = torch.empty((m, inter), dtype=up.dtype, device=device)
        grid = (
            triton.cdiv(m, _SHARED_SWIGLU_BWD_BLOCK_M),
            triton.cdiv(inter, _SHARED_SWIGLU_BWD_BLOCK_K),
        )
        _dsv41_shared_clamped_swiglu_bwd_kernel[grid](
            ga_2d,
            g_2d,
            u_2d,
            dg_2d,
            du_2d,
            m,
            inter,
            ga_2d.stride(0),
            g_2d.stride(0),
            u_2d.stride(0),
            dg_2d.stride(0),
            du_2d.stride(0),
            BLOCK_M=_SHARED_SWIGLU_BWD_BLOCK_M,
            BLOCK_K=_SHARED_SWIGLU_BWD_BLOCK_K,
            SWIGLU_LIMIT=lim,
            num_warps=4,
            num_stages=2,
            enable_fp_fusion=False,
        )
    return dg_2d.reshape(orig_shape), du_2d.reshape(orig_shape)


__all__ = [
    "dsv41_shared_clamped_swiglu_bwd",
    "dsv41_shared_clamped_swiglu_quant_fwd",
]
