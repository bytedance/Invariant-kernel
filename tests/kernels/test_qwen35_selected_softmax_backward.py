# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""Exact native softmax DAG, input alignment, and selected-gradient epilogue."""
import pytest
import torch

from invariant_kernel.kernels.common.logprob.softmax_backward import selected_logprob_logits_vjp
from invariant_kernel.integrations.transformers.qwen3_5.invariant_logprob import _InvariantSelectedLogprobs


V = 248320
SUPPORTED_VOCABS = (248320, 154880)
ACTIVE_VOCAB_LIMITS = {248320: 248077, 154880: 154856}
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


from _shared.numerics import assert_zero_ulp as same_bytes

def native(x, labels, gradient):
    result = -torch.softmax(x.float(), dim=-1) * gradient[:, None]
    result.scatter_add_(1, labels.long()[:, None], gradient[:, None])
    return result.to(x.dtype)


@cuda
@pytest.mark.parametrize("vocab", SUPPORTED_VOCABS)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("offset", [0, 1, 2, 3, 7])
def test_native_alignment_dependent_reduction(vocab, dtype, offset):
    torch.manual_seed(65)
    active = ACTIVE_VOCAB_LIMITS[vocab]
    storage = torch.randn(17 * vocab + offset, device="cuda", dtype=dtype)
    x = storage[offset:].view(17, vocab)
    x[:, active:] = -float("inf")
    labels = torch.randint(active, (17,), device="cuda", dtype=torch.int32)
    gradient = torch.randn(17, device="cuda")
    saved = x.clone()
    same_bytes(selected_logprob_logits_vjp(x, labels, gradient), native(x, labels, gradient))
    same_bytes(x, saved)


@cuda
@pytest.mark.parametrize("vocab", SUPPORTED_VOCABS)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("kind", ["uniform", "wide", "winner", "tiny", "zero", "strided", "broadcast"])
def test_distribution_masks_strides_and_signed_zero(vocab, dtype, kind):
    torch.manual_seed(201)
    x = torch.randn(3, vocab, device="cuda", dtype=dtype)
    gradient = torch.randn(6, device="cuda")[::2]
    labels = torch.tensor([0, 19, vocab - 1, 2, 23, 5], device="cuda")[::2]
    if kind == "uniform":
        x.zero_()
    elif kind == "wide":
        x.mul_(30)
    elif kind == "winner":
        x.fill_(-1000)
        x[torch.arange(3, device="cuda"), labels] = 1000
    elif kind == "tiny":
        x.mul_(1.e-38)
        gradient.fill_(1.e-38)
        gradient[::2].neg_()
    elif kind == "zero":
        gradient.zero_()
        gradient[::2] = -0.
    elif kind == "strided":
        x = x.t().contiguous().t()
    elif kind == "broadcast":
        gradient = torch.tensor(0.5, device="cuda").expand(3)
    x[:, 100:200] = -float("inf")
    same_bytes(selected_logprob_logits_vjp(x, labels, gradient), native(x, labels, gradient))


@cuda
@pytest.mark.parametrize("vocab", SUPPORTED_VOCABS)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("rows", [0, 1, 32, 33, 64, 65, 129])
def test_empty_and_row_tails(vocab, dtype, rows):
    torch.manual_seed(41)
    x = torch.randn(rows, vocab, device="cuda", dtype=dtype)
    labels = torch.randint(vocab, (rows,), device="cuda")
    gradient = torch.randn(rows, device="cuda")
    same_bytes(selected_logprob_logits_vjp(x, labels, gradient), native(x, labels, gradient))


@cuda
@pytest.mark.parametrize("vocab", SUPPORTED_VOCABS)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_changed_input_cuda_graph(vocab, dtype):
    torch.manual_seed(803)
    x = torch.randn(3 * vocab + 1, device="cuda", dtype=dtype)[1:].view(3, vocab)
    labels = torch.tensor([1, 123, vocab - 1], device="cuda")
    gradient = torch.randn(3, device="cuda")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        selected_logprob_logits_vjp(x, labels, gradient)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = selected_logprob_logits_vjp(x, labels, gradient)
    for _ in range(2):
        x.mul_(.5).add_(.25)
        labels.add_(7).remainder_(vocab)
        gradient.neg_()
        graph.replay()
        same_bytes(result, native(x, labels, gradient))


@cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_first_order_adapter_uses_exact_native_derivative(dtype):
    torch.manual_seed(705)
    x = torch.randn(2, 3, V, device="cuda", dtype=dtype, requires_grad=True)
    labels = torch.randint(V, (2, 3), device="cuda")
    gradient = torch.randn(2, 3, device="cuda")
    actual, = torch.autograd.grad(_InvariantSelectedLogprobs.apply(x, labels), x, gradient)
    expected = native(x.detach().view(6, V), labels.view(6), gradient.view(6)).view_as(x)
    same_bytes(actual, expected)


@cuda
@pytest.mark.parametrize("vocab", SUPPORTED_VOCABS)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_split_and_single_cta_routes_preserve_logical_rows(vocab, dtype):
    torch.manual_seed(923)
    x = torch.randn(17, vocab, device="cuda", dtype=dtype)
    labels = torch.randint(vocab, (17,), device="cuda")
    gradient = torch.randn(17, device="cuda")
    split = selected_logprob_logits_vjp(x, labels, gradient)
    order = torch.arange(65, device="cuda") % 17
    order = order[torch.randperm(65, device="cuda")]
    single = selected_logprob_logits_vjp(x[order], labels[order], gradient[order])
    same_bytes(single, split[order])


def test_rejects_cpu_inputs():
    with pytest.raises(ValueError, match="CUDA BF16/FP32"):
        selected_logprob_logits_vjp(torch.empty(1, V), torch.zeros(1, dtype=torch.long), torch.ones(1))


@cuda
def test_rejects_wrong_metadata():
    x = torch.empty(1, V, device="cuda")
    labels = torch.zeros(1, dtype=torch.long, device="cuda")
    gradient = torch.ones(1, device="cuda")
    for bad in (x[:, :-1], x.double(), x.view(1, 1, V)):
        with pytest.raises(ValueError, match="CUDA BF16/FP32"):
            selected_logprob_logits_vjp(bad, labels, gradient)
    for bad_labels, bad_gradient in ((labels.float(), gradient), (labels.cpu(), gradient),
                                     (labels, gradient.double()), (labels, gradient[:0])):
        with pytest.raises(ValueError, match="matching labels"):
            selected_logprob_logits_vjp(x, bad_labels, bad_gradient)


def test_exact_native_vjp_vocabs_satisfy_split_tail_invariants() -> None:
    from invariant_kernel.kernels.common.logprob.softmax_backward import (
        _EXACT_NATIVE_VJP_VOCABS,
    )

    assert _EXACT_NATIVE_VJP_VOCABS
    for v in _EXACT_NATIVE_VJP_VOCABS:
        assert v % 4 == 0, f"vocab {v} must preserve 16-byte row stride alignment"
        assert v % 4096 >= 1023, (
            f"vocab {v} tail ({v % 4096}) would under-cover shift > 0 in split VJP"
        )
