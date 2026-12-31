# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Public invariant BF16, TP row-parallel, and FP8 W8A8 linear operators."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

from invariant_kernel.kernels.common.arch import is_sm90, is_sm100
from invariant_kernel.kernels.common.fp8.linear import (
    sm100_fp8_linear_autograd,
    sm100_fp8_linear_eligible,
    sm100_fp8_linear_forward,
)
from invariant_kernel.kernels.common.fp8.quant import (
    fp8_quantize_act_1x128 as _kernel_fp8_quantize_act_1x128,
    fp8_quantize_weight_128x128 as _kernel_fp8_quantize_weight_128x128,
)
from invariant_kernel.kernels.common.linear.deep_gemm_loader import (
    DEFAULT_DEEP_GEMM_VERSION,
    make_deep_gemm_loader,
)
from invariant_kernel.kernels.common.linear.fixed_matmul import _fixed_matmul
from invariant_kernel.kernels.common.linear.sm100_core import run_deepgemm_nt_into
from invariant_kernel.kernels.common.linear.tp_tree import (
    tp_row_parallel_linear as _kernel_tp_row_parallel_linear,
)
from invariant_kernel.kernels.qwen35.linear import (
    QWEN35_BF16_LINEAR_SHAPES,
    qwen35_bf16_linear_forward,
)
from invariant_kernel.ops._validation import _require_sm100_cuda

if TYPE_CHECKING:
    from torch.distributed import ProcessGroup

_load_bf16_deep_gemm = make_deep_gemm_loader(
    required_version=DEFAULT_DEEP_GEMM_VERSION,
    consumer_label="invariant_kernel.ops.bf16_linear",
    allow_vllm_vendored=False,
    require_bf16_gemm_nt=True,
    track_sys_modules=True,
)


def bf16_linear_2d_into(
    x_2d: torch.Tensor,
    w_bf16: torch.Tensor,
    out_2d: torch.Tensor,
) -> torch.Tensor:
    """Execute 0-ULP SM100 BF16 ``x_2d @ w_bf16.T`` into ``out_2d`` (2D contiguous BF16).

    All routes (calibrated Lean/QuACK/DeepGEMM specs, general DeepGEMM ``bf16_gemm_nt``,
    and fixed-tile ``BLOCK_K=64`` Triton GEMM) share sequential ``UMMA_K=16`` BF16->FP32
    accumulation and single round-to-nearest-even BF16 output (``bs=1 == bs=N`` at 0-ULP).
    """
    m, k = int(x_2d.shape[0]), int(x_2d.shape[1])
    n = int(w_bf16.shape[0])
    if m == 0 or n == 0:
        return out_2d
    if (n, k) in QWEN35_BF16_LINEAR_SHAPES:
        if n == 1:
            res = qwen35_bf16_linear_forward(x_2d, w_bf16)
            out_2d.copy_(res)
            return out_2d
        from invariant_kernel.kernels.qwen35.linear_sm100 import run_qwen35_sm100_linear_into

        run_qwen35_sm100_linear_into(
            x_2d,
            w_bf16,
            out_2d,
            load_deep_gemm_fn=_load_bf16_deep_gemm,
        )
        return out_2d
    if n >= 64 and (n % 64 == 0) and k > 0 and (k % 64 == 0):
        run_deepgemm_nt_into(
            x_2d,
            w_bf16,
            out_2d,
            load_deep_gemm_fn=_load_bf16_deep_gemm,
            compiled_dims="nk",
        )
        return out_2d
    res = _fixed_matmul(x_2d, w_bf16, output_dtype=torch.bfloat16)
    out_2d.copy_(res)
    return out_2d


def _bf16_linear_2d_forward(
    x_2d: torch.Tensor,
    w_bf16: torch.Tensor,
    bias_bf16: torch.Tensor | None,
) -> torch.Tensor:
    m, k = int(x_2d.shape[0]), int(x_2d.shape[1])
    n = int(w_bf16.shape[0])
    if m == 0 or n == 0:
        return torch.empty((m, n), dtype=torch.bfloat16, device=x_2d.device)
    if (n, k) in QWEN35_BF16_LINEAR_SHAPES and n == 1:
        out_2d = qwen35_bf16_linear_forward(x_2d, w_bf16)
    elif n < 64 or (n % 64 != 0) or k <= 0 or (k % 64 != 0):
        if (n, k) in QWEN35_BF16_LINEAR_SHAPES:
            out_2d = torch.empty((m, n), dtype=torch.bfloat16, device=x_2d.device)
            bf16_linear_2d_into(x_2d, w_bf16, out_2d)
        else:
            out_2d = _fixed_matmul(x_2d, w_bf16, output_dtype=torch.bfloat16)
    else:
        out_2d = torch.empty((m, n), dtype=torch.bfloat16, device=x_2d.device)
        bf16_linear_2d_into(x_2d, w_bf16, out_2d)
    if bias_bf16 is not None:
        out_2d = out_2d + bias_bf16
    return out_2d


class _Bf16LinearFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
    ) -> torch.Tensor:
        input_shape = x.shape
        x_2d = x if (x.ndim == 2 and x.is_contiguous()) else x.reshape(-1, input_shape[-1]).contiguous()
        w_bf16 = (
            weight
            if (weight.dtype is torch.bfloat16 and weight.is_contiguous())
            else weight.to(dtype=torch.bfloat16).contiguous()
        )
        bias_bf16 = (
            None
            if bias is None
            else (bias if bias.dtype is torch.bfloat16 else bias.to(dtype=torch.bfloat16))
        )
        out_2d = _bf16_linear_2d_forward(x_2d, w_bf16, bias_bf16)
        ctx.save_for_backward(x_2d, weight)
        ctx.input_shape = input_shape
        ctx.has_bias = bias is not None
        ctx.bias_dtype = bias.dtype if bias is not None else None
        return out_2d if len(input_shape) == 2 else out_2d.view(*input_shape[:-1], out_2d.shape[-1])

    @staticmethod
    def backward(
        ctx: Any,
        grad_output: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        x_2d, weight = ctx.saved_tensors
        grad_2d = grad_output.reshape(-1, grad_output.shape[-1])
        if grad_2d.dtype is not torch.bfloat16 or not grad_2d.is_contiguous():
            grad_2d = grad_2d.to(dtype=torch.bfloat16).contiguous()

        grad_x: torch.Tensor | None = None
        grad_w: torch.Tensor | None = None
        grad_b: torch.Tensor | None = None

        if ctx.needs_input_grad[0]:
            w_bf16 = (
                weight
                if (weight.dtype is torch.bfloat16 and weight.is_contiguous())
                else weight.to(dtype=torch.bfloat16).contiguous()
            )
            grad_x = torch.mm(grad_2d, w_bf16).view(ctx.input_shape)
        if ctx.needs_input_grad[1]:
            grad_w = torch.mm(grad_2d.transpose(0, 1), x_2d)
            grad_w = grad_w.to(torch.bfloat16).to(weight.dtype)
        if ctx.has_bias and ctx.needs_input_grad[2]:
            grad_b = grad_2d.float().sum(dim=0).to(ctx.bias_dtype)
        return grad_x, grad_w, grad_b


def bf16_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Batch-invariant SM100 BF16 linear projection ``x @ weight.T + bias``.

    Dispatches calibrated ``(N, K)`` shapes through SM100 Lean/QuACK/DeepGEMM schedules,
    general ``N >= 64, N % 64 == 0, K % 64 == 0`` shapes through ``deep_gemm.bf16_gemm_nt``
    (``compiled_dims="nk"``), and arbitrary remaining dimensions through a fixed-tile
    ``BLOCK_K=64`` Triton GEMM. All routes execute sequential ``UMMA_K=16`` BF16->FP32
    accumulation with single FP32->BF16 rounding, guaranteeing ``0-ULP`` forward batch
    invariance (``torch.equal(bf16_linear(x[:1], w), bf16_linear(x, w)[:1])``).

    Args:
        x: Input activations ``[..., K]`` in ``torch.bfloat16`` on an SM100 CUDA device.
        weight: Projection matrix ``[N, K]`` in ``torch.bfloat16`` (or ``torch.float32``
            master parameter cast to BF16 in forward, preserving cast derivative in backward).
        bias: Optional bias vector ``[N]`` in ``torch.bfloat16`` or ``torch.float32``.

    Returns:
        Projected tensor ``[..., N]`` in ``torch.bfloat16``. Autograd is supported for
        ``x``, ``weight``, and ``bias``.
    """
    _require_sm100_cuda(x, "bf16_linear")
    if x.ndim < 1:
        raise ValueError(f"bf16_linear expects at least 1D x [..., K], got shape {tuple(x.shape)}")
    if x.dtype is not torch.bfloat16:
        raise ValueError(f"bf16_linear requires x in torch.bfloat16, got {x.dtype}")
    if not isinstance(weight, torch.Tensor) or weight.ndim != 2:
        raise ValueError(
            f"bf16_linear expects 2D weight [N, K], got {getattr(weight, 'shape', type(weight))}"
        )
    if weight.device != x.device:
        raise ValueError(f"bf16_linear device mismatch: x={x.device}, weight={weight.device}")
    if weight.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(
            f"bf16_linear requires weight in bfloat16 or float32, got {weight.dtype}"
        )
    k = int(x.shape[-1])
    n, k_w = int(weight.shape[0]), int(weight.shape[1])
    if k <= 0 or k != k_w:
        raise ValueError(
            f"bf16_linear K dimension mismatch: x={tuple(x.shape)} vs weight={tuple(weight.shape)}"
        )
    if bias is not None:
        if bias.ndim != 1 or int(bias.shape[0]) != n:
            raise ValueError(f"bf16_linear expects 1D bias [{n}], got {tuple(bias.shape)}")
        if bias.device != x.device:
            raise ValueError(f"bf16_linear device mismatch: x={x.device}, bias={bias.device}")
        if bias.dtype not in (torch.bfloat16, torch.float32):
            raise ValueError(f"bf16_linear requires bias in bfloat16 or float32, got {bias.dtype}")

    needs_grad = torch.is_grad_enabled() and (
        x.requires_grad or weight.requires_grad or (bias is not None and bias.requires_grad)
    )
    if needs_grad:
        if x.ndim == 1:
            return _Bf16LinearFn.apply(x.unsqueeze(0), weight, bias).squeeze(0)
        return _Bf16LinearFn.apply(x, weight, bias)

    shape = x.shape
    x_2d = x if (x.ndim == 2 and x.is_contiguous()) else x.reshape(-1, k).contiguous()
    w_bf16 = (
        weight
        if (weight.dtype is torch.bfloat16 and weight.is_contiguous())
        else weight.to(dtype=torch.bfloat16).contiguous()
    )
    bias_bf16 = (
        None
        if bias is None
        else (bias if bias.dtype is torch.bfloat16 else bias.to(dtype=torch.bfloat16))
    )
    out_2d = _bf16_linear_2d_forward(x_2d, w_bf16, bias_bf16)
    if len(shape) == 2:
        return out_2d
    if len(shape) == 1:
        return out_2d.squeeze(0)
    return out_2d.view(*shape[:-1], n)


def tp_row_parallel_linear(
    x_local: torch.Tensor,
    weight_local: torch.Tensor,
    *,
    group: ProcessGroup | None = None,
    num_leaves: int = 8,
    tp_size: int | None = None,
    chunk_rows: int | None = None,
) -> torch.Tensor:
    """Topology-invariant row-parallel BF16 linear over a fixed binary reduction tree.

    Decomposes the global ``K`` reduction into ``num_leaves`` fixed BF16 leaves reduced in a
    canonical binary tree. SM100 supports TP=1/2/4/8 via NVLink P2P with NCCL fallback.
    SM90 supports TP=1/2/4/8 via Triton and NCCL. Forward parity is within an architecture
    at fixed leaf count, with equal contiguous K partitions in rank order. Backward
    computes local dgrad/wgrad with zero collective communication.

    Args:
        x_local: Local activation shard ``[..., K_local]`` in ``torch.bfloat16`` on SM90 or SM100.
        weight_local: Local weight shard ``[N, K_local]`` in ``torch.bfloat16`` or ``float32``.
        group: Optional distributed tensor-parallel ``ProcessGroup`` (``None`` for ``TP=1``).
        num_leaves: Fixed binary tree leaf count in ``{2, 4, 8}`` (must be ``>= tp_size``).
        tp_size: Optional explicit TP world size override in ``{1, 2, 4, 8}``.
        chunk_rows: Optional row-chunk size cap for bounded communication scratch.

    Returns:
        All-reduced output tensor ``[..., N]`` in ``torch.bfloat16``. Autograd is supported.
    """
    if not isinstance(x_local, torch.Tensor):
        raise TypeError(f"tp_row_parallel_linear expected torch.Tensor, got {type(x_local).__name__}")
    if not x_local.is_cuda or not (is_sm100(x_local.device) or is_sm90(x_local.device)):
        raise RuntimeError("tp_row_parallel_linear requires SM90 or SM100 CUDA tensors")
    if x_local.ndim < 2 or x_local.dtype is not torch.bfloat16:
        raise ValueError(
            f"tp_row_parallel_linear requires >=2D bfloat16 x_local [..., K_local], "
            f"got shape={tuple(x_local.shape)} dtype={x_local.dtype}"
        )
    if weight_local.ndim != 2 or weight_local.device != x_local.device:
        raise ValueError(
            f"tp_row_parallel_linear requires 2D weight_local on {x_local.device}, "
            f"got shape={tuple(weight_local.shape)} device={weight_local.device}"
        )
    if weight_local.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(
            f"tp_row_parallel_linear requires weight_local in bfloat16 or float32, "
            f"got {weight_local.dtype}"
        )
    return _kernel_tp_row_parallel_linear(
        x_local,
        weight_local,
        group=group,
        num_leaves=num_leaves,
        tp_size=tp_size,
        chunk_rows=chunk_rows,
    )


def fp8_quantize_act_1x128(
    x: torch.Tensor,
    *,
    pack_ue8m0: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Row-independent SM100 ``1x128`` FP8 E4M3 activation quantization with UE8M0 scales.

    Each ``1x128`` tile is quantized independently per row, guaranteeing ``0-ULP`` batch
    invariance (``bs=1 == bs=N``). Forward-only quantizer.

    Args:
        x: 2D input activations ``[M, K]`` on SM100 CUDA (typically ``torch.bfloat16``).
        pack_ue8m0: When ``True`` (default), packs 4 ``UE8M0`` exponent bytes into MN-major
            ``torch.int32`` TMA scale words required by SM100 DeepGEMM / Lean CuTe FP8 GEMM.

    Returns:
        Tuple ``(x_fp8, x_scale)`` where ``x_fp8`` is ``[M, K]`` ``torch.float8_e4m3fn`` and
        ``x_scale`` is packed ``int32`` (``pack_ue8m0=True``) or ``float32`` power-of-two scales.
    """
    if torch.is_grad_enabled() and isinstance(x, torch.Tensor) and x.requires_grad:
        raise RuntimeError(
            "fp8_quantize_act_1x128 is a forward-only quantizer and rejects "
            "requires_grad=True inputs; pass x.detach() or use fp8_linear with "
            "BF16/FP32 weights for straight-through estimator (STE) autograd"
        )
    _require_sm100_cuda(x, "fp8_quantize_act_1x128")
    if x.ndim != 2:
        raise ValueError(f"fp8_quantize_act_1x128 expects 2D x [M, K], got {tuple(x.shape)}")
    if x.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise ValueError(
            f"fp8_quantize_act_1x128 requires bfloat16/float16/float32 x, got {x.dtype}"
        )
    return _kernel_fp8_quantize_act_1x128(x, use_ue8m0=True, pack_ue8m0=pack_ue8m0)


def fp8_quantize_weight_128x128(
    weight: torch.Tensor,
    *,
    round_bf16: bool = True,
    transform_for_deepgemm: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Block-wise SM100 ``128x128`` FP8 E4M3 weight quantization with UE8M0 scales.

     Forward-only weight quantizer (rejects ``requires_grad=True`` when grad mode is enabled).

    Args:
        weight: Unquantized 2D ``[N, K]`` or 3D ``[E, N, K]`` BF16/FP32 weight on SM100 CUDA.
        round_bf16: Round FP32 master weights to BF16 prior to ``128x128`` amax/quantization
            for exact checkpoint parity.
        transform_for_deepgemm: When ``True`` (default), emits packed MN-major ``torch.int32``
            UE8M0 scales (``[..., N, (K + 511) // 512]`` with ``stride(-2) == 1``, requiring
            ``K % 128 == 0``) required by :func:`fp8_linear` and :func:`fp8_swiglu_moe`. When
            ``False``, emits unpacked ``torch.float32`` block scales (``[..., ceil(N/128),
            ceil(K/128)]``) for offline inspection/export only.

    Returns:
        Tuple ``(w_fp8, w_scale)`` ready for :func:`fp8_linear` or :func:`fp8_swiglu_moe` when
        ``transform_for_deepgemm=True`` (or unpacked ``float32`` block scales when ``False``).
    """
    if torch.is_grad_enabled() and isinstance(weight, torch.Tensor) and weight.requires_grad:
        raise RuntimeError(
            "fp8_quantize_weight_128x128 is a forward-only quantizer and rejects "
            "requires_grad=True inputs; pass weight.detach() or use fp8_linear / "
            "fp8_swiglu_moe with BF16/FP32 weights for straight-through estimator (STE) autograd"
        )
    _require_sm100_cuda(weight, "fp8_quantize_weight_128x128")
    if weight.ndim not in (2, 3):
        raise ValueError(
            f"fp8_quantize_weight_128x128 expects 2D [N, K] or 3D [E, N, K] weight, "
            f"got {tuple(weight.shape)}"
        )
    if weight.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(
            f"fp8_quantize_weight_128x128 requires bfloat16 or float32 weight, got {weight.dtype}"
        )
    return _kernel_fp8_quantize_weight_128x128(
        weight,
        use_ue8m0=True,
        round_bf16=round_bf16,
        transform_for_deepgemm=transform_for_deepgemm,
    )


def fp8_linear(
    x: torch.Tensor,
    weight: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    *,
    w_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """Batch-invariant SM100 FP8 W8A8 linear projection ``x @ weight.T -> BF16``.

    Combines 1-CTA Lean CuTe small-``M <= 256`` block-scaled ``tcgen05`` FP8 GEMM with
    DeepGEMM ``fp8_gemm_nt`` at ``0-ULP`` forward parity across all batch sizes ``M``
    (``bs=1 == bs=N``). Requires ``K % 128 == 0`` and ``N >= 64, N % 64 == 0``.

    Args:
        x: Input activations ``[..., K]`` in ``torch.bfloat16`` on an SM100 CUDA device.
        weight: Either an unquantized ``[N, K]`` BF16/FP32 weight tensor (quantized on the fly
            with ``128x128`` UE8M0 scales and BF16 straight-through estimator backward), OR a
            pre-quantized ``(w_fp8, w_scale)`` tuple (or ``w_fp8`` tensor with ``w_scale=...``)
            for forward-only inference.
        w_scale: Packed ``int32`` UE8M0 weight scale tensor when ``weight`` is passed directly
            as a ``torch.float8_e4m3fn`` tensor rather than a ``(w_fp8, w_scale)`` tuple.

    Returns:
        Output tensor ``[..., N]`` in ``torch.bfloat16``. Autograd (BF16 STE) is supported when
        ``weight`` is BF16/FP32; pre-quantized FP8 weights are forward-only.
    """
    _require_sm100_cuda(x, "fp8_linear")
    if x.ndim < 2:
        raise ValueError(f"fp8_linear expects >=2D x [..., K], got {tuple(x.shape)}")
    if x.dtype is not torch.bfloat16:
        raise ValueError(f"fp8_linear requires x in torch.bfloat16, got {x.dtype}")

    prequant_pair: tuple[torch.Tensor, torch.Tensor] | None = None
    if isinstance(weight, tuple):
        if len(weight) != 2:
            raise ValueError("fp8_linear pre-quantized weight tuple must be (w_fp8, w_scale)")
        if w_scale is not None:
            raise ValueError("Pass w_scale either in the (w_fp8, w_scale) tuple or via w_scale=, not both")
        prequant_pair = (weight[0], weight[1])
    elif isinstance(weight, torch.Tensor) and weight.dtype is torch.float8_e4m3fn:
        if w_scale is None:
            raise ValueError("fp8_linear requires w_scale when weight is float8_e4m3fn")
        prequant_pair = (weight, w_scale)

    if prequant_pair is not None:
        w_fp8, scale_t = prequant_pair
        if not isinstance(w_fp8, torch.Tensor) or not isinstance(scale_t, torch.Tensor):
            raise TypeError("fp8_linear pre-quantized (w_fp8, w_scale) must both be torch.Tensor")
        if torch.is_grad_enabled() and (
            x.requires_grad or w_fp8.requires_grad or scale_t.requires_grad
        ):
            raise RuntimeError(
                "fp8_linear with pre-quantized (w_fp8, w_scale) weights is forward-only; "
                "pass BF16/FP32 weight for straight-through estimator (STE) autograd"
            )
        if w_fp8.ndim != 2 or w_fp8.dtype is not torch.float8_e4m3fn:
            raise ValueError(
                f"fp8_linear expects 2D float8_e4m3fn w_fp8, got shape={tuple(w_fp8.shape)} dtype={w_fp8.dtype}"
            )
        if w_fp8.device != x.device or scale_t.device != x.device:
            raise ValueError("fp8_linear x, w_fp8, and w_scale must reside on the same SM100 device")
        n, k_w = int(w_fp8.shape[0]), int(w_fp8.shape[1])
        if int(x.shape[-1]) != k_w:
            raise ValueError(
                f"fp8_linear K dimension mismatch: x={tuple(x.shape)} vs w_fp8={tuple(w_fp8.shape)}"
            )
        if not sm100_fp8_linear_eligible(in_features=k_w, out_features=n):
            raise ValueError(
                f"fp8_linear shape [N={n}, K={k_w}] is ineligible for SM100 FP8 W8A8 "
                "(requires K > 0, K % 128 == 0, N >= 64, N % 64 == 0)"
            )
        expected_scale_shape = (n, (k_w + 511) // 512)
        if (
            scale_t.dtype is not torch.int32
            or scale_t.ndim != 2
            or tuple(scale_t.shape) != expected_scale_shape
            or scale_t.stride(0) != 1
        ):
            raise ValueError(
                f"fp8_linear requires packed int32 UE8M0 w_scale of shape {expected_scale_shape} "
                f"with stride(0) == 1 (from fp8_quantize_weight_128x128(..., "
                f"transform_for_deepgemm=True)), got shape={tuple(scale_t.shape)} "
                f"dtype={scale_t.dtype} stride={scale_t.stride()}"
            )
        shape = x.shape
        is_2d = len(shape) == 2
        x_2d = x if (is_2d and x.is_contiguous()) else x.reshape(-1, shape[-1]).contiguous()
        out_2d = sm100_fp8_linear_forward(x_2d, w_fp8, scale_t, use_ue8m0=True)
        return out_2d if is_2d else out_2d.view(*shape[:-1], out_2d.shape[-1])

    if not isinstance(weight, torch.Tensor) or weight.ndim != 2:
        raise ValueError(f"fp8_linear expects 2D weight [N, K], got {getattr(weight, 'shape', type(weight))}")
    if w_scale is not None:
        raise ValueError("w_scale is only valid when weight is float8_e4m3fn")
    if weight.device != x.device:
        raise ValueError(f"fp8_linear device mismatch: x={x.device}, weight={weight.device}")
    if weight.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(
            f"fp8_linear requires weight in bfloat16, float32, or pre-quantized float8_e4m3fn, "
            f"got {weight.dtype}"
        )
    n, k_w = int(weight.shape[0]), int(weight.shape[1])
    if int(x.shape[-1]) != k_w:
        raise ValueError(
            f"fp8_linear K dimension mismatch: x={tuple(x.shape)} vs weight={tuple(weight.shape)}"
        )
    if not sm100_fp8_linear_eligible(in_features=k_w, out_features=n):
        raise ValueError(
            f"fp8_linear shape [N={n}, K={k_w}] is ineligible for SM100 FP8 W8A8 "
            "(requires K > 0, K % 128 == 0, N >= 64, N % 64 == 0)"
        )
    return sm100_fp8_linear_autograd(x, weight, use_ue8m0=True)


__all__ = [
    "bf16_linear",
    "fp8_linear",
    "fp8_quantize_act_1x128",
    "fp8_quantize_weight_128x128",
    "tp_row_parallel_linear",
]
