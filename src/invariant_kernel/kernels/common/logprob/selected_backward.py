# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""Native selected-logprob first derivative using its private softmax buffer."""
import torch
import triton
import triton.language as tl


@triton.jit
def _selected_vjp(P, G, L, O, V: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    column = tl.program_id(1) * B + tl.arange(0, B)
    index = row * V + column
    probability = tl.load(P + index, column < V, 0)
    gradient = tl.load(G + row)
    label = tl.load(L + row)
    # A subtraction from +0 loses the sign of -0. Match native unary negation.
    negative = (probability.to(tl.uint32, bitcast=True) ^ 0x80000000).to(
        tl.float32, bitcast=True,
    )
    value = negative * gradient
    # Native CUDA scatter_add uses a global FP32 atomic add, which flushes
    # subnormal operands/results. There is one selected entry per row, so no
    # atomic scheduling is needed, but that arithmetic behavior must remain.
    selected = tl.inline_asm_elementwise(
        "add.ftz.f32 $0, $1, $2;", constraints="=f,f,f", args=[value, gradient],
        dtype=tl.float32, is_pure=True, pack=1,
    )
    tl.store(O + index, tl.where(column == label, selected, value), column < V)


def selected_logprob_first_order_vjp(probabilities, labels, grad_selected, output_dtype):
    """Consume invocation-private FP32 probabilities; reuse them for FP32 output.

    The caller retains the native differentiable expression for higher-order
    gradients. This function never mutates logits, labels or upstream gradients.
    """
    if (probabilities.ndim != 2 or probabilities.shape[1] <= 0
            or probabilities.dtype != torch.float32 or not probabilities.is_cuda
            or not probabilities.is_contiguous()):
        raise ValueError("selected VJP requires contiguous CUDA FP32 probabilities [R,V] with V > 0")
    rows = probabilities.shape[0]
    if (labels.shape != (rows,) or labels.dtype not in (torch.int32, torch.int64)
            or grad_selected.shape != (rows,) or grad_selected.dtype != torch.float32
            or labels.device != probabilities.device or grad_selected.device != probabilities.device
            or output_dtype not in (torch.float32, torch.bfloat16)):
        raise ValueError("selected VJP requires matching labels/FP32 gradients and BF16 or FP32 output")
    labels = labels.contiguous()
    grad_selected = grad_selected.contiguous()
    output = (probabilities if output_dtype == torch.float32
              else torch.empty_like(probabilities, dtype=output_dtype))
    if probabilities.numel():
        vocab_size = int(probabilities.shape[1])
        with torch.cuda.device(probabilities.device):
            _selected_vjp[(rows, triton.cdiv(vocab_size, 1024))](
                probabilities, grad_selected, labels, output,
                vocab_size, 1024, enable_fp_fusion=False,
            )
    return output
