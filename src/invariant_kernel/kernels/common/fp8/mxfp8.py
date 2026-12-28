# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Shared OCP MXFP8 / NVFP4 weight dequantization, quantization, and W13 interleave helpers.

Provides exact bit-faithful checkpoint conversion primitives shared across
VeOmni/HF loaders, vLLM weight loaders, and checkpoint tools:

- :func:`ue8m0_to_fp32`: decode unsigned 8-bit UE8M0 scale exponents (bias 127, ``255 -> NaN``).
- :func:`dequantize_mxfp8_to_bf16`: exact 0-error OCP MXFP8 ``[1, 32]`` UE8M0 -> BF16 conversion.
- :func:`dequantize_nvfp4_to_bf16`: exact NVFP4 (``E2M1`` 2-per-byte ``uint8`` + ``[1, 16]`` E4M3) -> BF16 conversion.
- :func:`quantize_bf16_to_mxfp8`: OCP MXFP8 ceil-power-of-two UE8M0 quantization.
- :func:`deinterleave_w13_weight` / :func:`interleave_w13_weight`: ``[g0, u0, g1, u1, ...] <-> [gate; up]``.
"""

from __future__ import annotations

import math
import threading

import torch

MXFP8_BLOCK_SIZE: int = 32
NVFP4_BLOCK_SIZE: int = 16
NVFP4_OUTER_SCALE_DENOMINATOR: float = 2688.0

# Exact IEEE/NVIDIA E2M1 4-bit code table (sign in bit 3; matches vLLM nvfp4._e2m1).
_NVFP4_E2M1_TABLE: tuple[float, ...] = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)
_NVFP4_PAIR_LUT_LOCK = threading.Lock()
_NVFP4_PAIR_LUT_CACHE: dict[torch.device, torch.Tensor] = {}


def deinterleave_w13_weight(tensor: torch.Tensor, dim: int = 1) -> torch.Tensor:
    """Convert interleaved ``[g0, u0, g1, u1, ...]`` along ``dim`` to contiguous ``[gate; up]``."""
    axis = dim if dim >= 0 else tensor.ndim + dim
    if not (0 <= axis < tensor.ndim):
        raise ValueError(f"dim={dim} out of range for tensor with ndim={tensor.ndim}")
    size = int(tensor.shape[axis])
    if size % 2 != 0:
        raise ValueError(f"deinterleave_w13_weight requires even size along dim={dim}, got {size}")
    half = size // 2
    # [..., I, 2, ...] -> [..., 2, I, ...] -> [..., 2*I, ...]
    unflat = tensor.unflatten(axis, (half, 2))
    return unflat.transpose(axis, axis + 1).flatten(axis, axis + 1).contiguous()


def interleave_w13_weight(tensor: torch.Tensor, dim: int = 1) -> torch.Tensor:
    """Convert contiguous ``[gate; up]`` along ``dim`` to interleaved ``[g0, u0, g1, u1, ...]``."""
    axis = dim if dim >= 0 else tensor.ndim + dim
    if not (0 <= axis < tensor.ndim):
        raise ValueError(f"dim={dim} out of range for tensor with ndim={tensor.ndim}")
    size = int(tensor.shape[axis])
    if size % 2 != 0:
        raise ValueError(f"interleave_w13_weight requires even size along dim={dim}, got {size}")
    half = size // 2
    # [..., 2, I, ...] -> [..., I, 2, ...] -> [..., 2*I, ...]
    unflat = tensor.unflatten(axis, (2, half))
    return unflat.transpose(axis, axis + 1).flatten(axis, axis + 1).contiguous()


def ue8m0_to_fp32(scale_ue8m0: torch.Tensor) -> torch.Tensor:
    """Decode unsigned 8-bit UE8M0 scale exponents (bias 127, ``255 -> NaN``) to FP32."""
    if scale_ue8m0.dtype is torch.uint8:
        scale_u8 = scale_ue8m0
    elif hasattr(torch, "float8_e8m0fnu") and scale_ue8m0.dtype is torch.float8_e8m0fnu:
        scale_u8 = scale_ue8m0.view(torch.uint8)
    elif scale_ue8m0.element_size() == 1 and not scale_ue8m0.dtype.is_signed:
        scale_u8 = scale_ue8m0.view(torch.uint8)
    else:
        raise ValueError(
            f"weight_scale must be uint8 or float8_e8m0fnu, got {scale_ue8m0.dtype}"
        )
    if hasattr(torch, "float8_e8m0fnu"):
        return scale_u8.contiguous().view(torch.float8_e8m0fnu).to(torch.float32)
    scale_f32 = torch.exp2(scale_u8.to(torch.float32) - 127.0)
    return torch.where(scale_u8 == 255, torch.full_like(scale_f32, float("nan")), scale_f32)


def _dequantize_mxfp8_chunk(
    weight_fp8: torch.Tensor,
    scale_ue8m0: torch.Tensor,
    *,
    block_size: int,
    deinterleave: bool,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    orig_shape = weight_fp8.shape
    num_groups = int(scale_ue8m0.shape[-1])
    w_blocks = weight_fp8.to(torch.float32).reshape(*orig_shape[:-1], num_groups, block_size)
    s_f32 = ue8m0_to_fp32(scale_ue8m0).unsqueeze(-1)
    out = (w_blocks * s_f32).reshape(orig_shape).to(out_dtype)
    if deinterleave:
        out = deinterleave_w13_weight(out, dim=1)
    return out


@torch.no_grad()
def dequantize_mxfp8_to_bf16(
    weight_fp8: torch.Tensor,
    weight_scale: torch.Tensor,
    *,
    deinterleave_dim1: bool = False,
    out_dtype: torch.dtype = torch.bfloat16,
    compute_device: torch.device | str | None = None,
    expert_chunk_size: int = 16,
    block_size: int = MXFP8_BLOCK_SIZE,
) -> torch.Tensor:
    """Exact 0-error OCP MXFP8 ``[1, block_size]`` UE8M0 -> BF16 dequantization.

    Maps ``weight_fp8`` (``float8_e4m3fn``, shape ``(..., K)``) and
    ``weight_scale`` (``uint8`` or ``float8_e8m0fnu``, shape ``(..., K // block_size)``)
    to ``out_dtype`` (default ``bfloat16``) via ``(w_fp8.float() * 2**(scale - 127))``.
    Every finite ``float8_e4m3fn`` mantissa (3 bits) embeds losslessly into BF16 (7 bits)
    under power-of-two UE8M0 scales.
    """
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")
    if weight_fp8.dtype is not torch.float8_e4m3fn:
        raise ValueError(
            f"dequantize_mxfp8_to_bf16 requires float8_e4m3fn weights, got {weight_fp8.dtype}"
        )
    if weight_fp8.ndim < 1:
        raise ValueError(f"weight_fp8 must have ndim >= 1, got {tuple(weight_fp8.shape)}")
    k = int(weight_fp8.shape[-1])
    if k % block_size != 0:
        raise ValueError(f"weight_fp8 last dim K={k} must be divisible by block_size={block_size}")
    expected_scale_shape = (*weight_fp8.shape[:-1], k // block_size)
    if tuple(weight_scale.shape) != expected_scale_shape:
        raise ValueError(
            f"weight_scale shape {tuple(weight_scale.shape)} != expected {expected_scale_shape}"
        )
    if weight_scale.device != weight_fp8.device:
        raise ValueError("weight_fp8 and weight_scale must be on the same device")
    # Validate scale dtype eagerly even on empty inputs.
    _ = ue8m0_to_fp32(weight_scale[:0])

    out_device = weight_fp8.device
    exec_device = out_device if compute_device is None else torch.device(compute_device)

    if weight_fp8.numel() == 0:
        return torch.empty(weight_fp8.shape, dtype=out_dtype, device=out_device)

    if (
        weight_fp8.ndim < 3
        or expert_chunk_size <= 0
        or int(weight_fp8.shape[0]) <= expert_chunk_size
    ):
        w_in = weight_fp8 if weight_fp8.device == exec_device else weight_fp8.to(exec_device)
        s_in = weight_scale if weight_scale.device == exec_device else weight_scale.to(exec_device)
        chunk_out = _dequantize_mxfp8_chunk(
            w_in,
            s_in,
            block_size=block_size,
            deinterleave=deinterleave_dim1,
            out_dtype=out_dtype,
        )
        return chunk_out if chunk_out.device == out_device else chunk_out.to(out_device)

    out = torch.empty(weight_fp8.shape, dtype=out_dtype, device=out_device)
    num_e = int(weight_fp8.shape[0])
    for start in range(0, num_e, expert_chunk_size):
        end = min(start + expert_chunk_size, num_e)
        w_sl = weight_fp8[start:end]
        s_sl = weight_scale[start:end]
        if exec_device != out_device:
            w_sl = w_sl.to(exec_device)
            s_sl = s_sl.to(exec_device)
        deq = _dequantize_mxfp8_chunk(
            w_sl,
            s_sl,
            block_size=block_size,
            deinterleave=deinterleave_dim1,
            out_dtype=out_dtype,
        )
        if deq.device != out_device:
            out[start:end].copy_(deq.to(out_device))
        else:
            out[start:end].copy_(deq)
    return out


def _get_nvfp4_pair_lut(device: torch.device) -> torch.Tensor:
    """Return cached ``[256, 2]`` FP32 E2M1 pair lookup table on ``device``."""
    with _NVFP4_PAIR_LUT_LOCK:
        cached = _NVFP4_PAIR_LUT_CACHE.get(device)
        if cached is not None:
            return cached
        with torch.inference_mode(False), torch.no_grad():
            vals = [
                (_NVFP4_E2M1_TABLE[b & 0x0F], _NVFP4_E2M1_TABLE[(b >> 4) & 0x0F])
                for b in range(256)
            ]
            lut = torch.tensor(vals, dtype=torch.float32, device=device)
        _NVFP4_PAIR_LUT_CACHE[device] = lut
        return lut


def _scale_to_fp32(scale: torch.Tensor) -> torch.Tensor:
    """Decode UE8M0 (``uint8`` / ``float8_e8m0fnu``) or floating-point scale to FP32."""
    if scale.dtype is torch.uint8 or (
        hasattr(torch, "float8_e8m0fnu") and scale.dtype is torch.float8_e8m0fnu
    ):
        return ue8m0_to_fp32(scale)
    if scale.dtype.is_floating_point:
        return scale.to(torch.float32)
    return ue8m0_to_fp32(scale)


@torch.no_grad()
def dequantize_fp8_2d_blockwise_to_bf16(
    weight_fp8: torch.Tensor,
    weight_scale: torch.Tensor,
    *,
    block_size: int | tuple[int, int] | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
    compute_device: torch.device | str | None = None,
    return_on_compute_device: bool = False,
) -> torch.Tensor:
    """Exact 2D blockwise FP8 ``[N, K]`` + UE8M0/FP32 block scale -> ``out_dtype`` dequantization.

    Supports ``(32, 32)``, ``(1, 32)``, ``(128, 128)``, custom ``(bo, bi)`` blocks, and
    scalar scales. Shared across vLLM and VeOmni DeepSeek-V4.1 loaders.
    """
    if weight_fp8.ndim != 2:
        raise ValueError(
            f"dequantize_fp8_2d_blockwise_to_bf16 expects 2D weight, got {tuple(weight_fp8.shape)}"
        )
    n, k = int(weight_fp8.shape[0]), int(weight_fp8.shape[1])
    if block_size is not None:
        if isinstance(block_size, tuple):
            bo, bi = int(block_size[0]), int(block_size[1])
        else:
            bo = bi = int(block_size)
        if bo <= 0 or bi <= 0 or n % bo != 0 or k % bi != 0:
            raise ValueError(
                f"2D FP8 weight shape ({n}, {k}) must be divisible by block_size=({bo}, {bi})"
            )
        expected_scale = (n // bo, k // bi)
        if tuple(weight_scale.shape) != expected_scale:
            raise ValueError(
                f"2D FP8 scale shape {tuple(weight_scale.shape)} != expected {expected_scale}"
            )
    elif weight_scale.numel() != 1:
        if weight_scale.ndim != 2:
            raise ValueError(
                f"Expected 2D or scalar FP8 scale, got weight={tuple(weight_fp8.shape)}, "
                f"scale={tuple(weight_scale.shape)}"
            )
        s0, s1 = int(weight_scale.shape[0]), int(weight_scale.shape[1])
        if s0 <= 0 or s1 <= 0 or n % s0 != 0 or k % s1 != 0:
            raise ValueError(
                f"Weight shape ({n}, {k}) not divisible by scale shape {tuple(weight_scale.shape)}"
            )
        bo, bi = n // s0, k // s1
    else:
        bo = bi = 0

    orig_device = weight_fp8.device
    if weight_fp8.is_meta:
        return torch.empty((n, k), dtype=out_dtype, device=orig_device)

    exec_dev = torch.device(compute_device) if compute_device is not None else orig_device
    w_src = weight_fp8 if weight_fp8.device == exec_dev else weight_fp8.to(exec_dev)
    s_src = weight_scale if weight_scale.device == exec_dev else weight_scale.to(exec_dev)
    wf = w_src.to(torch.float32)
    sf = _scale_to_fp32(s_src)
    if sf.numel() == 1:
        out = (wf * sf).to(out_dtype)
    else:
        out = (
            wf.reshape(n // bo, bo, k // bi, bi)
            * sf.reshape(n // bo, 1, k // bi, 1)
        ).reshape(n, k).to(out_dtype)
    if not return_on_compute_device and out.device != orig_device:
        out = out.to(orig_device)
    return out


@torch.no_grad()
def dequantize_mxfp4_1x32_to_bf16(
    weight_packed: torch.Tensor,
    weight_scale: torch.Tensor,
    *,
    block_size: int = MXFP8_BLOCK_SIZE,
    out_dtype: torch.dtype = torch.bfloat16,
    compute_device: torch.device | str | None = None,
    return_on_compute_device: bool = False,
) -> torch.Tensor:
    """Exact ``1xblock_size`` (default ``1x32``) UE8M0/FP32 MXFP4 packed E2M1 -> ``out_dtype``.

    Accepts packed ``int8`` or ``uint8`` E2M1 nibble pairs (low nibble first, ``[..., K // 2]``)
    with ``[..., K // block_size]`` UE8M0 or floating-point scales.
    """
    if block_size <= 0 or block_size % 2 != 0:
        raise ValueError(f"MXFP4 block_size must be a positive even integer, got {block_size}")
    if weight_packed.ndim < 1:
        raise ValueError(
            f"dequantize_mxfp4_1x32_to_bf16 expects ndim >= 1, got {tuple(weight_packed.shape)}"
        )
    if weight_packed.dtype is torch.int8:
        w_u8 = weight_packed.contiguous().view(torch.uint8)
    elif weight_packed.dtype is torch.uint8:
        w_u8 = weight_packed
    else:
        raise ValueError(
            f"MXFP4 weight must be int8 or uint8 packed E2M1, got {weight_packed.dtype}"
        )
    prefix = w_u8.shape[:-1]
    k_full = int(w_u8.shape[-1]) * 2
    if k_full % block_size != 0:
        raise ValueError(
            f"MXFP4 unpacked K={k_full} must be divisible by block_size={block_size}"
        )
    expected_scale = (*prefix, k_full // block_size)
    if tuple(weight_scale.shape) != expected_scale:
        raise ValueError(
            f"MXFP4 scale shape {tuple(weight_scale.shape)} != expected {expected_scale}"
        )
    orig_device = weight_packed.device
    if w_u8.is_meta:
        return torch.empty((*prefix, k_full), dtype=out_dtype, device=orig_device)

    exec_dev = torch.device(compute_device) if compute_device is not None else orig_device
    w_dev = w_u8 if w_u8.device == exec_dev else w_u8.to(exec_dev)
    s_dev = weight_scale if weight_scale.device == exec_dev else weight_scale.to(exec_dev)
    lut = _get_nvfp4_pair_lut(exec_dev)
    w_blocks = lut[w_dev.to(torch.int32)].reshape(*prefix, k_full // block_size, block_size)
    s_f32 = _scale_to_fp32(s_dev).unsqueeze(-1)
    out = (w_blocks * s_f32).reshape(*prefix, k_full).to(out_dtype)
    if not return_on_compute_device and out.device != orig_device:
        out = out.to(orig_device)
    return out


def _dequantize_nvfp4_chunk(
    weight_u8: torch.Tensor,
    scale_e4m3: torch.Tensor,
    global_scale: torch.Tensor,
    *,
    block_size: int,
    deinterleave: bool,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    prefix = weight_u8.shape[:-1]
    k_full = int(weight_u8.shape[-1]) * 2
    num_groups = int(scale_e4m3.shape[-1])
    lut = _get_nvfp4_pair_lut(weight_u8.device)
    w_blocks = lut[weight_u8.to(torch.int32)].reshape(*prefix, num_groups, block_size)
    s_f32 = scale_e4m3.to(torch.float32).unsqueeze(-1)
    g_f32 = global_scale
    while g_f32.ndim < w_blocks.ndim:
        g_f32 = g_f32.unsqueeze(-1)
    out = ((w_blocks * s_f32) * g_f32).reshape(*prefix, k_full).to(out_dtype)
    if deinterleave:
        out = deinterleave_w13_weight(out, dim=1)
    return out


@torch.no_grad()
def dequantize_nvfp4_to_bf16(
    weight_nvfp4: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_amax: torch.Tensor,
    outer_scale_denominator: torch.Tensor | float | None = None,
    *,
    deinterleave_dim1: bool = False,
    out_dtype: torch.dtype = torch.bfloat16,
    compute_device: torch.device | str | None = None,
    expert_chunk_size: int = 8,
    block_size: int = NVFP4_BLOCK_SIZE,
) -> torch.Tensor:
    """Exact NVFP4 (``E2M1`` 2-per-byte ``uint8`` + ``[1, 16]`` E4M3) -> BF16 dequantization.

    Streams along dim 0 in chunks of ``expert_chunk_size`` (default ``8``) so multi-rank
    concurrent loading bounds peak host scratch memory well under ``~350 MiB/rank``.
    """
    if block_size <= 0 or block_size % 2 != 0:
        raise ValueError(f"NVFP4 block_size must be a positive even integer, got {block_size}")
    if weight_nvfp4.dtype is not torch.uint8:
        raise ValueError(
            f"dequantize_nvfp4_to_bf16 requires packed uint8 weights, got {weight_nvfp4.dtype}"
        )
    if weight_scale.dtype is not torch.float8_e4m3fn:
        raise ValueError(
            f"dequantize_nvfp4_to_bf16 requires float8_e4m3fn block scales, got {weight_scale.dtype}"
        )
    if weight_nvfp4.ndim < 1:
        raise ValueError(f"weight_nvfp4 must have ndim >= 1, got {tuple(weight_nvfp4.shape)}")
    k_full = int(weight_nvfp4.shape[-1]) * 2
    if k_full % block_size != 0:
        raise ValueError(
            f"NVFP4 unpacked last dim K={k_full} must be divisible by block_size={block_size}"
        )
    expected_scale_shape = (*weight_nvfp4.shape[:-1], k_full // block_size)
    if tuple(weight_scale.shape) != expected_scale_shape:
        raise ValueError(
            f"NVFP4 weight_scale shape {tuple(weight_scale.shape)} != expected {expected_scale_shape}"
        )
    if weight_scale.device != weight_nvfp4.device:
        raise ValueError("weight_nvfp4 and weight_scale must be on the same device")

    out_device = weight_nvfp4.device
    exec_device = out_device if compute_device is None else torch.device(compute_device)

    if outer_scale_denominator is None:
        denom_val = float(NVFP4_OUTER_SCALE_DENOMINATOR)
        denom_t = torch.tensor(denom_val, dtype=torch.float32, device=out_device)
    elif isinstance(outer_scale_denominator, torch.Tensor):
        if outer_scale_denominator.numel() != 1:
            raise ValueError(
                f"outer_scale_denominator must be a 1-element tensor, got {tuple(outer_scale_denominator.shape)}"
            )
        denom_t = outer_scale_denominator.reshape(()).to(device=out_device, dtype=torch.float32)
    else:
        denom_t = torch.tensor(float(outer_scale_denominator), dtype=torch.float32, device=out_device)

    denom_scalar = float(denom_t.item())
    if not math.isfinite(denom_scalar) or denom_scalar <= 0.0:
        raise ValueError(f"outer_scale_denominator must be finite and > 0, got {denom_scalar}")

    amax_t = weight_amax.to(device=out_device, dtype=torch.float32)
    if weight_nvfp4.ndim >= 3:
        if amax_t.ndim == 0:
            amax_t = amax_t.expand(int(weight_nvfp4.shape[0]))
        elif amax_t.ndim == 1 and int(amax_t.shape[0]) == 1 and int(weight_nvfp4.shape[0]) != 1:
            amax_t = amax_t.expand(int(weight_nvfp4.shape[0]))
        elif amax_t.ndim != 1 or int(amax_t.shape[0]) != int(weight_nvfp4.shape[0]):
            raise ValueError(
                f"NVFP4 weight_amax shape {tuple(weight_amax.shape)} incompatible with "
                f"weight_nvfp4 shape {tuple(weight_nvfp4.shape)}"
            )
    elif amax_t.numel() != 1:
        raise ValueError(
            f"NVFP4 weight_amax for {weight_nvfp4.ndim}D weights must be scalar, got {tuple(weight_amax.shape)}"
        )

    global_scale = amax_t / denom_t
    out_shape = (*weight_nvfp4.shape[:-1], k_full)

    if weight_nvfp4.numel() == 0:
        return torch.empty(out_shape, dtype=out_dtype, device=out_device)

    if (
        weight_nvfp4.ndim < 3
        or expert_chunk_size <= 0
        or int(weight_nvfp4.shape[0]) <= expert_chunk_size
    ):
        w_in = weight_nvfp4 if weight_nvfp4.device == exec_device else weight_nvfp4.to(exec_device)
        s_in = weight_scale if weight_scale.device == exec_device else weight_scale.to(exec_device)
        g_in = global_scale if global_scale.device == exec_device else global_scale.to(exec_device)
        chunk_out = _dequantize_nvfp4_chunk(
            w_in,
            s_in,
            g_in,
            block_size=block_size,
            deinterleave=deinterleave_dim1,
            out_dtype=out_dtype,
        )
        return chunk_out if chunk_out.device == out_device else chunk_out.to(out_device)

    out = torch.empty(out_shape, dtype=out_dtype, device=out_device)
    num_e = int(weight_nvfp4.shape[0])
    for start in range(0, num_e, expert_chunk_size):
        end = min(start + expert_chunk_size, num_e)
        w_sl = weight_nvfp4[start:end]
        s_sl = weight_scale[start:end]
        g_sl = global_scale[start:end]
        if exec_device != out_device:
            w_sl = w_sl.to(exec_device)
            s_sl = s_sl.to(exec_device)
            g_sl = g_sl.to(exec_device)
        deq = _dequantize_nvfp4_chunk(
            w_sl,
            s_sl,
            g_sl,
            block_size=block_size,
            deinterleave=deinterleave_dim1,
            out_dtype=out_dtype,
        )
        if deq.device != out_device:
            out[start:end].copy_(deq.to(out_device))
        else:
            out[start:end].copy_(deq)
    return out


@torch.no_grad()
def quantize_bf16_to_mxfp8(
    tensor: torch.Tensor,
    *,
    block_size: int = MXFP8_BLOCK_SIZE,
    interleave_dim1_output: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize ``(..., K)`` BF16/FP32 tensor into OCP MXFP8 ``(e4m3fn, uint8_ue8m0)``."""
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")
    if tensor.ndim < 1:
        raise ValueError(f"tensor must have ndim >= 1, got {tuple(tensor.shape)}")
    k = int(tensor.shape[-1])
    if k % block_size != 0:
        raise ValueError(f"tensor last dim K={k} must be divisible by block_size={block_size}")
    src = interleave_w13_weight(tensor, dim=1) if interleave_dim1_output else tensor
    if src.numel() == 0:
        return (
            torch.empty(src.shape, dtype=torch.float8_e4m3fn, device=src.device),
            torch.empty(
                (*src.shape[:-1], k // block_size), dtype=torch.uint8, device=src.device
            ),
        )

    x_blocks = src.to(torch.float32).reshape(*src.shape[:-1], k // block_size, block_size)
    amax = x_blocks.abs().amax(dim=-1)
    # Match OCP MXFP8 / vLLM ops/mxfp8.py ceil-power-of-two UE8M0 scale selection.
    raw_scale = amax * (1.0 / 448.0)
    raw_bits = raw_scale.contiguous().view(torch.int32)
    exp_raw = ((raw_bits + 0x007FFFFF) & 0x7F800000) >> 23
    exp_clamped = exp_raw.clamp(min=0, max=254)
    exp_i32 = torch.where(raw_scale <= float(2.0**-127), torch.zeros_like(exp_clamped), exp_clamped)
    exp_i32 = torch.where(torch.isnan(amax), torch.full_like(exp_i32, 255), exp_i32)
    scale_u8 = exp_i32.to(torch.uint8)

    scale_f32 = ue8m0_to_fp32(scale_u8)
    inv_scale = torch.where(
        scale_u8 == 255,
        torch.zeros_like(scale_f32),
        torch.where(
            scale_u8 == 0,
            torch.full_like(scale_f32, float(2.0**127)),
            1.0 / scale_f32,
        ),
    )
    q_f32 = (x_blocks * inv_scale.unsqueeze(-1)).clamp(-448.0, 448.0)
    q_fp8 = q_f32.to(torch.float8_e4m3fn).reshape(src.shape).contiguous()
    return q_fp8, scale_u8.contiguous()


__all__ = [
    "MXFP8_BLOCK_SIZE",
    "NVFP4_BLOCK_SIZE",
    "NVFP4_OUTER_SCALE_DENOMINATOR",
    "deinterleave_w13_weight",
    "dequantize_fp8_2d_blockwise_to_bf16",
    "dequantize_mxfp4_1x32_to_bf16",
    "dequantize_mxfp8_to_bf16",
    "dequantize_nvfp4_to_bf16",
    "interleave_w13_weight",
    "quantize_bf16_to_mxfp8",
    "ue8m0_to_fp32",
]
