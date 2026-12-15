# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Fused GR glue preserving every eager BF16 materialization boundary."""
import torch
import triton as tr
import triton.language as tl
from triton.language.extra.cuda import libdevice

from ..spec import ALL_QWEN4_SPECS

_SUPPORTED_HYPER_SIZES: frozenset[int] = frozenset(
    s.gr.hyper_hidden_size for s in ALL_QWEN4_SPECS
)
_SUPPORTED_LOW_RANKS: frozenset[int] = frozenset(
    s.gr.low_rank for s in ALL_QWEN4_SPECS
)


@tr.jit
def _combine_norm(R, B, I, W, O, N, SR: tl.constexpr, SB: tl.constexpr,
                  SI: tl.constexpr, EPS: tl.constexpr, NORM: tl.constexpr,
                  launch_pdl: tl.constexpr, HIDDEN: tl.constexpr = 2560,
                  BLOCK_SIZE: tl.constexpr = 4096):
    pid = tl.program_id(0).to(tl.int64)
    row = pid // 4
    group = pid % 4
    k = tl.arange(0, BLOCK_SIZE)
    mask = k < HIDDEN
    off = group * HIDDEN + k
    # Residual/injection are independent of the preceding block reduction.
    inj = tl.load(I + row * SI + group).to(tl.float32)
    z = (inj * 0.25).to(tl.bfloat16).to(tl.float32)
    sig = (1. / (1. + libdevice.exp(-z))).to(tl.bfloat16).to(tl.float32)
    scale = (sig * 2.).to(tl.bfloat16).to(tl.float32)
    residual = tl.load(R + row * SR + off, mask, 0).to(tl.float32)
    if NORM:
        w = tl.load(W + off, mask, 0).to(tl.float32)
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    block = tl.load(B + row * SB + k, mask, 0).to(tl.float32)
    delta = (block * scale).to(tl.bfloat16).to(tl.float32)
    combined = (residual + delta).to(tl.bfloat16)
    if NORM:
        x = tl.where(mask, combined.to(tl.float32), 0.)
        rrms = tl.rsqrt(tl.fma(tl.sum(x * x, 0), 1. / HIDDEN, EPS))
        y = x * rrms
        y = tl.fma(y, w, y)
    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()
    out_row_base = row * tl.full((), 4 * HIDDEN, tl.int64)
    tl.store(O + out_row_base + off, combined, mask)
    if NORM:
        tl.store(N + out_row_base + off, y, mask)


@tr.jit
def _silu(
    X,
    Y,
    SX: tl.constexpr,
    launch_pdl: tl.constexpr,
    LOW_RANK: tl.constexpr = 320,
    BLOCK_K: tl.constexpr = 512,
):
    row = tl.program_id(0).to(tl.int64)
    k = tl.arange(0, BLOCK_K)
    mask = k < LOW_RANK
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    x = tl.load(X + row * SX + k, mask, 0).to(tl.float32)
    z = (x * .25).to(tl.bfloat16).to(tl.float32)
    y = z / (1. + libdevice.exp(-z))
    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()
    tl.store(Y + row * LOW_RANK + k, y, mask)


@tr.jit(do_not_specialize=["rows"])
def _silu_and_inject_scale_fwd(
    X,
    LORA,
    INJ,
    rows,
    SX: tl.constexpr,
    BLOCK_R: tl.constexpr,
    launch_pdl: tl.constexpr,
    LOW_RANK: tl.constexpr = 320,
    BLOCK_K: tl.constexpr = 512,
):
    """Fused 0-ULP SiLU/4 (`[:LOW_RANK]`) + inject-scale (`[LOW_RANK:LOW_RANK+4]`) from merged logits."""
    r0 = tl.program_id(0).to(tl.int64) * BLOCK_R + tl.arange(0, BLOCK_R).to(tl.int64)
    row_mask = r0 < rows.to(tl.int64)
    k = tl.arange(0, BLOCK_K)
    mask_s = row_mask[:, None] & (k[None, :] < LOW_RANK)
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    x = tl.load(X + r0[:, None] * SX + k[None, :], mask=mask_s, other=0.0).to(tl.float32)
    z = (x * 0.25).to(tl.bfloat16).to(tl.float32)
    y = z / (1.0 + libdevice.exp(-z))
    ki = tl.arange(0, 4)
    xi = tl.load(X + r0[:, None] * SX + LOW_RANK + ki[None, :], mask=row_mask[:, None], other=0.0).to(
        tl.float32
    )
    zi = (xi * 0.25).to(tl.bfloat16).to(tl.float32)
    sig = (1.0 / (1.0 + libdevice.exp(-zi))).to(tl.bfloat16).to(tl.float32)
    yi = (sig * 2.0).to(tl.bfloat16)
    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()
    tl.store(LORA + r0[:, None] * LOW_RANK + k[None, :], y, mask=mask_s)
    tl.store(INJ + r0[:, None] * 4 + ki[None, :], yi, mask=row_mask[:, None])


@tr.jit(do_not_specialize=["rows"])
def _silu_div4_bwd(
    X,
    DY,
    DX,
    rows,
    SX: tl.constexpr,
    SDY: tl.constexpr,
    BLOCK_R: tl.constexpr,
    LOW_RANK: tl.constexpr = 320,
    BLOCK_K: tl.constexpr = 512,
):
    r0 = tl.program_id(0).to(tl.int64) * BLOCK_R + tl.arange(0, BLOCK_R).to(tl.int64)
    k = tl.arange(0, BLOCK_K)
    mask = (r0[:, None] < rows.to(tl.int64)) & (k[None, :] < LOW_RANK)
    x = tl.load(X + r0[:, None] * SX + k[None, :], mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(DY + r0[:, None] * SDY + k[None, :], mask=mask, other=0.0).to(tl.float32)
    z = (x * 0.25).to(tl.bfloat16).to(tl.float32)
    sig = 1.0 / (1.0 + libdevice.exp(-z))
    grad_z = dy * sig * (1.0 + z * (1.0 - sig))
    dx = (grad_z.to(tl.bfloat16).to(tl.float32) * 0.25).to(tl.bfloat16)
    tl.store(DX + r0[:, None] * LOW_RANK + k[None, :], dx, mask=mask)


@tr.jit
def _inject_scale_fwd(X, Y, SX: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    k = tl.arange(0, 4)
    x = tl.load(X + row * SX + k).to(tl.float32)
    z = (x * 0.25).to(tl.bfloat16).to(tl.float32)
    sig = (1.0 / (1.0 + libdevice.exp(-z))).to(tl.bfloat16).to(tl.float32)
    y = (sig * 2.0).to(tl.bfloat16)
    tl.store(Y + row * 4 + k, y)


@tr.jit(do_not_specialize=["rows"])
def _inject_scale_bwd(
    X, DY, DX, rows, SX: tl.constexpr, SDY: tl.constexpr, BLOCK_R: tl.constexpr
):
    r0 = tl.program_id(0).to(tl.int64) * BLOCK_R + tl.arange(0, BLOCK_R).to(tl.int64)
    k = tl.arange(0, 4)
    mask = r0[:, None] < rows.to(tl.int64)
    x = tl.load(X + r0[:, None] * SX + k[None, :], mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(DY + r0[:, None] * SDY + k[None, :], mask=mask, other=0.0).to(tl.float32)
    z = (x * 0.25).to(tl.bfloat16).to(tl.float32)
    sig = (1.0 / (1.0 + libdevice.exp(-z))).to(tl.bfloat16).to(tl.float32)
    ds = (dy * 2.0) * sig * (1.0 - sig)
    dx = (ds.to(tl.bfloat16).to(tl.float32) * 0.25).to(tl.bfloat16)
    tl.store(DX + r0[:, None] * 4 + k[None, :], dx, mask=mask)


def combine_norm(residual, block, injection, weight=None, eps=1e-6):
    if residual.ndim != 2 or int(residual.shape[1]) not in _SUPPORTED_HYPER_SIZES:
        raise ValueError("unsupported Qwen3.8 GR glue geometry")
    m = int(residual.shape[0])
    hyper = int(residual.shape[1])
    hidden = hyper // 4
    if block.shape != (m, hidden) or injection.shape != (m, 4):
        raise ValueError("unsupported Qwen3.8 GR glue geometry")
    values = [residual, block, injection] + ([] if weight is None else [weight])
    if any(x.dtype != torch.bfloat16 or x.device != residual.device
           or x.stride(-1) != 1 for x in values):
        raise ValueError("Qwen3.8 GR glue requires unit-inner-stride CUDA BF16")
    if not residual.is_cuda or (weight is not None and weight.shape != (hyper,)):
        raise ValueError("unsupported Qwen3.8 GR norm weight/device")
    output = torch.empty_like(residual, memory_format=torch.contiguous_format)
    normalized = torch.empty_like(output) if weight is not None else output
    if m > 0:
        block_size = tr.next_power_of_2(hidden)
        _combine_norm[(m * 4,)](residual, block, injection, weight, output, normalized,
                               residual.stride(0), block.stride(0), injection.stride(0),
                               eps, weight is not None, launch_pdl=True,
                               HIDDEN=hidden, BLOCK_SIZE=block_size,
                               enable_fp_fusion=False, num_warps=4)
    return output, normalized


def silu(x):
    if x.ndim != 2 or int(x.shape[1]) not in _SUPPORTED_LOW_RANKS or x.stride(1) != 1 or x.dtype != torch.bfloat16:
        raise ValueError("unsupported Qwen3.8 GR SiLU input")
    low_rank = int(x.shape[1])
    block_k = tr.next_power_of_2(low_rank)
    out = torch.empty_like(x, memory_format=torch.contiguous_format)
    if x.shape[0] > 0:
        _silu[(x.shape[0],)](x, out, x.stride(0), launch_pdl=True,
                            LOW_RANK=low_rank, BLOCK_K=block_k,
                            enable_fp_fusion=False, num_warps=4)
    return out


def silu_and_inject_scale_from_merged(
    merged_logits: torch.Tensor,
    *,
    low_rank: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused 0-ULP SiLU/4 + inject-scale from merged ``[M, 272]`` or ``[M, 336]`` logits."""
    if merged_logits.ndim != 2 or merged_logits.stride(1) != 1 or merged_logits.dtype is not torch.bfloat16:
        raise ValueError("unsupported Qwen3.8 GR merged down+inject logits")
    width = int(merged_logits.shape[1])
    if low_rank is None:
        if width >= 324:
            low_rank = 320
        elif width >= 260:
            low_rank = 256
        else:
            raise ValueError("unsupported Qwen3.8 GR merged down+inject logits")
    if low_rank not in _SUPPORTED_LOW_RANKS or width < low_rank + 4:
        raise ValueError("unsupported Qwen3.8 GR merged down+inject logits")
    rows = merged_logits.shape[0]
    lora = torch.empty((rows, low_rank), device=merged_logits.device, dtype=torch.bfloat16)
    inj = torch.empty((rows, 4), device=merged_logits.device, dtype=torch.bfloat16)
    if rows == 0:
        return lora, inj
    block_r = 8
    block_k = tr.next_power_of_2(low_rank)
    with torch.cuda.device(merged_logits.device):
        _silu_and_inject_scale_fwd[(tr.cdiv(rows, block_r),)](
            merged_logits,
            lora,
            inj,
            rows,
            merged_logits.stride(0),
            BLOCK_R=block_r,
            launch_pdl=True,
            LOW_RANK=low_rank,
            BLOCK_K=block_k,
            enable_fp_fusion=False,
            num_warps=4,
        )
    return lora, inj


def silu_backward(x: torch.Tensor, dy: torch.Tensor) -> torch.Tensor:
    low_rank = int(x.shape[-1])
    if low_rank not in _SUPPORTED_LOW_RANKS:
        raise ValueError(f"unsupported Qwen3.8 GR SiLU backward width {low_rank}")
    dx = torch.empty(x.shape, device=x.device, dtype=torch.bfloat16)
    if x.numel() == 0:
        return dx
    x2 = x.reshape(-1, low_rank)
    dy2 = dy.reshape(-1, low_rank)
    if dy2.stride(1) != 1:
        dy2 = dy2.contiguous()
    rows = x2.shape[0]
    block_r = 8
    block_k = tr.next_power_of_2(low_rank)
    with torch.cuda.device(x2.device):
        _silu_div4_bwd[(tr.cdiv(rows, block_r),)](
            x2,
            dy2,
            dx.view(-1, low_rank),
            rows,
            x2.stride(0),
            dy2.stride(0),
            BLOCK_R=block_r,
            LOW_RANK=low_rank,
            BLOCK_K=block_k,
            enable_fp_fusion=False,
            num_warps=4,
        )
    return dx


def inject_scale(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty(x.shape, device=x.device, dtype=torch.bfloat16)
    if x.numel() == 0:
        return out
    x2 = x.reshape(-1, 4)
    with torch.cuda.device(x2.device):
        _inject_scale_fwd[(x2.shape[0],)](
            x2,
            out.view(-1, 4),
            x2.stride(0),
            enable_fp_fusion=False,
            num_warps=1,
        )
    return out


def inject_scale_backward(x: torch.Tensor, dy: torch.Tensor) -> torch.Tensor:
    dx = torch.empty(x.shape, device=x.device, dtype=torch.bfloat16)
    if x.numel() == 0:
        return dx
    x2 = x.reshape(-1, 4)
    dy2 = dy.reshape(-1, 4)
    if dy2.stride(1) != 1:
        dy2 = dy2.contiguous()
    rows = x2.shape[0]
    block_r = 64
    with torch.cuda.device(x2.device):
        _inject_scale_bwd[(tr.cdiv(rows, block_r),)](
            x2,
            dy2,
            dx.view(-1, 4),
            rows,
            x2.stride(0),
            dy2.stride(0),
            BLOCK_R=block_r,
            enable_fp_fusion=False,
            num_warps=4,
        )
    return dx
