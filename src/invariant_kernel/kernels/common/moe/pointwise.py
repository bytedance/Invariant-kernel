# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Elementwise MoE fusion with explicit BF16 materialization boundaries."""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit(do_not_specialize=["N"])
def _bf16_silu_mul_kernel(gate_ptr, up_ptr, output_ptr, N,
                          BLOCK: tl.constexpr):
    index = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    n64 = N.to(tl.int64)
    gate = tl.load(gate_ptr + index, index < n64, 0).to(tl.float32)
    up = tl.load(up_ptr + index, index < n64, 0).to(tl.float32)
    denominator = 1.0 + libdevice.exp(-gate)
    silu = tl.inline_asm_elementwise(
        "div.rn.f32 $0, $1, $2;", "=r,r,r", [gate, denominator],
        dtype=tl.float32, is_pure=True, pack=1,
    ).to(tl.bfloat16).to(tl.float32)
    # Preserve ATen's non-FTZ multiply, including BF16 subnormal inputs.
    output = tl.inline_asm_elementwise(
        "mul.rn.f32 $0, $1, $2;", "=r,r,r", [silu, up],
        dtype=tl.float32, is_pure=True, pack=1,
    )
    tl.store(output_ptr + index, output, index < n64)


def bf16_silu_mul(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Exactly materialize BF16 SiLU before multiplying the BF16 up branch."""
    from ..arch import is_sm100

    if (not gate.is_cuda or gate.dtype != torch.bfloat16
            or up.dtype != gate.dtype or up.device != gate.device
            or up.shape != gate.shape or not gate.is_contiguous()
            or not up.is_contiguous()):
        raise ValueError("MoE SiLU multiply requires matched contiguous BF16 CUDA tensors")
    if not is_sm100(gate.device):
        raise ValueError("MoE SiLU multiply supports B200/SM100")
    output = torch.empty_like(gate)
    if gate.numel():
        _bf16_silu_mul_kernel[(triton.cdiv(gate.numel(), 256),)](
            gate, up, output, gate.numel(), 256, num_warps=4,
        )
    return output
