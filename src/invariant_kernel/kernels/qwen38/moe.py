# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Qwen3.8 shared-expert activation and explicit BF16 EP4 tree.

The complete CuTe MoE consumes these leaves with canonical checkpoint Parameters.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch._inductor.runtime.triton_helpers import libdevice

from .spec import ALL_QWEN4_SPECS, QWEN38_FLASH_NEXT_SPEC


QWEN38_MOE_HIDDEN_SIZE = QWEN38_FLASH_NEXT_SPEC.moe.hidden_size
QWEN38_MOE_INTERMEDIATE_SIZE = QWEN38_FLASH_NEXT_SPEC.moe.intermediate_size
QWEN38_MOE_NUM_EXPERTS = QWEN38_FLASH_NEXT_SPEC.moe.num_experts
QWEN38_MOE_LOCAL_EXPERTS = QWEN38_MOE_NUM_EXPERTS // QWEN38_FLASH_NEXT_SPEC.moe.default_ep_tree_leaves
QWEN38_MOE_TOP_K = QWEN38_FLASH_NEXT_SPEC.moe.top_k
QWEN38_MOE_VIRTUAL_EP_SIZE = QWEN38_FLASH_NEXT_SPEC.moe.default_ep_tree_leaves
# Qualified SM100 SwiGLU MoE envelope uses 64-bit row addressing natively across
# dynamic token counts up to 512K-524.8K (524,288 / 524,800) and beyond (no int32 element cap).
QWEN38_MOE_DEFAULT_MAX_TOKENS = 524800
QWEN38_MOE_STRUCTURAL_MAX_TOKENS = 1 << 20

@triton.jit
def _qwen38_inductor_silu_and_mul_kernel(
    gate_up_ptr,
    up_ptr,
    output_ptr,
    numel,
    intermediate: tl.constexpr,
    block: tl.constexpr,
    split_inputs: tl.constexpr,
):
    """Literal pointwise schedule emitted for vLLM's compiled native SiLU."""
    index = tl.program_id(0).to(tl.int64) * block + tl.arange(0, block).to(tl.int64)
    mask = index < numel
    row = index // intermediate
    col = index % intermediate
    gate_offset = row * (intermediate if split_inputs else 2 * intermediate) + col
    gate = tl.load(gate_up_ptr + gate_offset, mask=mask).to(tl.float32)
    if split_inputs:
        up = tl.load(up_ptr + index, mask=mask).to(tl.float32)
    else:
        up = tl.load(gate_up_ptr + gate_offset + intermediate, mask=mask).to(tl.float32)

    # Keep the generated Inductor operation order.  In particular there is no
    # BF16 SiLU intermediate between the division and the multiplication.
    negative_gate = -gate
    exponential = libdevice.exp(negative_gate)
    denominator = exponential + 1.0
    activated = (gate / denominator).to(tl.float32)
    result = activated * up
    tl.store(output_ptr + index, result, mask=mask)


_SUPPORTED_SPLIT_INTERMEDIATE_WIDTHS: tuple[int, ...] = tuple(
    sorted(
        {
            s.moe.shared_intermediate // ep
            for s in ALL_QWEN4_SPECS
            for ep in (1, 2, 4, 8)
        }
    )
)
_SUPPORTED_INDUCTOR_GATE_UP_WIDTHS: tuple[int, ...] = tuple(
    2 * w for w in _SUPPORTED_SPLIT_INTERMEDIATE_WIDTHS
)
_SUPPORTED_VIRTUAL_EP4_HIDDEN_SIZES: tuple[int, ...] = tuple(
    sorted({s.moe.hidden_size for s in ALL_QWEN4_SPECS})
)


def qwen38_inductor_silu_and_mul(
    gate_up: torch.Tensor,
    *,
    output: torch.Tensor | None = None,
) -> torch.Tensor:
    """Match the actual vLLM Inductor SiLU-times-up BF16 store boundary."""
    if (
        gate_up.ndim != 2
        or gate_up.shape[1] not in _SUPPORTED_INDUCTOR_GATE_UP_WIDTHS
        or gate_up.dtype is not torch.bfloat16
        or not gate_up.is_cuda
        or not gate_up.is_contiguous()
    ):
        raise RuntimeError(
            "Qwen3.8 shared gate/up must be contiguous BF16 CUDA [M, 128|160|256|320|512|640|1024|1280]"
        )
    m = int(gate_up.shape[0])
    inter = int(gate_up.shape[1]) // 2
    expected = (m, inter)
    if output is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "Qwen3.8 shared activation output must be prepared before graph capture"
            )
        output = torch.empty(expected, dtype=torch.bfloat16, device=gate_up.device)
    if (
        tuple(output.shape) != expected
        or output.dtype is not torch.bfloat16
        or not output.is_cuda
        or not output.is_contiguous()
        or output.device != gate_up.device
    ):
        raise RuntimeError(
            f"Qwen3.8 shared activation output must be contiguous BF16 CUDA [M, {inter}]"
        )
    numel = m * inter
    if numel:
        _qwen38_inductor_silu_and_mul_kernel[(triton.cdiv(numel, 256),)](
            gate_up,
            None,
            output,
            numel,
            intermediate=inter,
            block=256,
            split_inputs=False,
            num_warps=4,
            num_stages=1,
        )
    return output


def qwen38_split_silu_and_mul(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Same unrounded Q38/Q4 activation, reading the canonical split projections."""
    if (gate.ndim != 2 or gate.shape[1] not in _SUPPORTED_SPLIT_INTERMEDIATE_WIDTHS or gate.shape != up.shape
            or any(t.dtype != torch.bfloat16 or not t.is_cuda
                   or not t.is_contiguous() or t.device != gate.device for t in (gate, up))):
        raise ValueError(
            "Q38 split activation requires contiguous BF16 CUDA [M, 64|80|128|160|256|320|512|640]"
        )
    output = torch.empty_like(gate)
    if gate.numel():
        _qwen38_inductor_silu_and_mul_kernel[(triton.cdiv(gate.numel(), 256),)](
            gate, up, output, gate.numel(), intermediate=int(gate.shape[1]), block=256,
            split_inputs=True, num_warps=4, num_stages=1)
    return output


@triton.jit
def _qwen38_virtual_ep4_tree_kernel(
    routed_ptr,
    shared_ptr,
    output_ptr,
    m,
    hidden: tl.constexpr,
    block: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    block_idx = tl.program_id(1)
    cols = (block_idx * block + tl.arange(0, block)).to(tl.int64)
    mask = cols < hidden
    plane_stride = tl.full((), m, tl.int64) * hidden
    row_offset = row * hidden + cols

    routed_0 = tl.load(routed_ptr + row_offset, mask=mask).to(tl.float32)
    routed_1 = tl.load(
        routed_ptr + plane_stride + row_offset, mask=mask
    ).to(tl.float32)
    routed_2 = tl.load(
        routed_ptr + 2 * plane_stride + row_offset, mask=mask
    ).to(tl.float32)
    routed_3 = tl.load(
        routed_ptr + 3 * plane_stride + row_offset, mask=mask
    ).to(tl.float32)
    shared_0 = tl.load(shared_ptr + row_offset, mask=mask).to(tl.float32)
    shared_1 = tl.load(
        shared_ptr + plane_stride + row_offset, mask=mask
    ).to(tl.float32)
    shared_2 = tl.load(
        shared_ptr + 2 * plane_stride + row_offset, mask=mask
    ).to(tl.float32)
    shared_3 = tl.load(
        shared_ptr + 3 * plane_stride + row_offset, mask=mask
    ).to(tl.float32)

    # Keep every model-dtype boundary literal.  Removing one of these casts
    # changes the EP4 simulation into an FP32 sum and breaks P-D-F equality.
    leaf_0 = (routed_0 + shared_0).to(tl.bfloat16)
    leaf_1 = (routed_1 + shared_1).to(tl.bfloat16)
    leaf_2 = (routed_2 + shared_2).to(tl.bfloat16)
    leaf_3 = (routed_3 + shared_3).to(tl.bfloat16)
    pair_01 = (leaf_0.to(tl.float32) + leaf_1.to(tl.float32)).to(tl.bfloat16)
    pair_23 = (leaf_2.to(tl.float32) + leaf_3.to(tl.float32)).to(tl.bfloat16)
    result = (pair_01.to(tl.float32) + pair_23.to(tl.float32)).to(tl.bfloat16)
    tl.store(output_ptr + row_offset, result, mask=mask)


def _validate_four_leaves(name: str, tensor: torch.Tensor) -> tuple[int, int]:
    if (
        tensor.ndim != 3
        or tensor.shape[0] != QWEN38_MOE_VIRTUAL_EP_SIZE
        or tensor.shape[2] not in _SUPPORTED_VIRTUAL_EP4_HIDDEN_SIZES
    ):
        raise RuntimeError(
            f"Qwen3.8 {name} must be [4, M, 2048|2560], got {tuple(tensor.shape)}"
        )
    if tensor.dtype is not torch.bfloat16:
        raise RuntimeError(f"Qwen3.8 {name} must be BF16")
    if not tensor.is_cuda or not tensor.is_contiguous():
        raise RuntimeError(f"Qwen3.8 {name} must be contiguous CUDA storage")
    return int(tensor.shape[1]), int(tensor.shape[2])


def qwen38_virtual_ep4_tree(
    routed_outputs: torch.Tensor,
    shared_outputs: torch.Tensor,
    *,
    output: torch.Tensor | None = None,
) -> torch.Tensor:
    """Merge materialized routed/shared leaves with the fixed TP4 BF16 tree."""
    m, hidden = _validate_four_leaves("routed outputs", routed_outputs)
    if _validate_four_leaves("shared outputs", shared_outputs) != (m, hidden):
        raise RuntimeError("Qwen3.8 routed/shared virtual-EP4 dimensions differ")
    if routed_outputs.device != shared_outputs.device:
        raise RuntimeError("Qwen3.8 virtual-EP4 leaves must use one CUDA device")
    if output is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "Qwen3.8 virtual-EP4 output must be preallocated before graph capture"
            )
        output = torch.empty(
            (m, hidden),
            dtype=torch.bfloat16,
            device=routed_outputs.device,
        )
    if (
        tuple(output.shape) != (m, hidden)
        or output.dtype is not torch.bfloat16
        or not output.is_cuda
        or not output.is_contiguous()
        or output.device != routed_outputs.device
    ):
        raise RuntimeError(f"Qwen3.8 virtual-EP4 output must be contiguous BF16 [M, {hidden}]")
    if m > 0:
        _qwen38_virtual_ep4_tree_kernel[(m, triton.cdiv(hidden, 256))](
            routed_outputs,
            shared_outputs,
            output,
            m=m,
            hidden=hidden,
            block=256,
            num_warps=4,
            num_stages=1,
        )
    return output


__all__ = [
    "QWEN38_MOE_HIDDEN_SIZE",
    "QWEN38_MOE_INTERMEDIATE_SIZE",
    "QWEN38_MOE_LOCAL_EXPERTS",
    "QWEN38_MOE_NUM_EXPERTS",
    "QWEN38_MOE_TOP_K",
    "QWEN38_MOE_VIRTUAL_EP_SIZE",
    "QWEN38_MOE_DEFAULT_MAX_TOKENS",
    "QWEN38_MOE_STRUCTURAL_MAX_TOKENS",
    "qwen38_inductor_silu_and_mul",
    "qwen38_virtual_ep4_tree",
]
