# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Semantic and input-contract tests for the forward-only head normalizer."""
import pytest
import torch

from invariant_kernel.kernels.gemma4.head.logsumexp import head_logsumexp


@pytest.mark.parametrize("value", [
    torch.zeros(3), torch.zeros(2, 3, 4),
    torch.zeros(2, 3, dtype=torch.bfloat16),
    torch.zeros(2, 3, dtype=torch.float64),
    torch.zeros(3, 2).t(),
])
def test_reject_invalid_layout_and_dtype(value):
    with pytest.raises(ValueError, match="contiguous FP32 rows"):
        head_logsumexp(value)


def test_reject_unimplemented_autograd():
    with pytest.raises(ValueError, match="forward/recomputation only"):
        head_logsumexp(torch.zeros(2, 3, requires_grad=True))


def test_reject_cpu():
    with pytest.raises(ValueError, match="B200/SM100"):
        head_logsumexp(torch.zeros(2, 3))


def _require_b200():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        pytest.skip("B200 required")


def _bytes_equal(left, right):
    assert left.shape == right.shape and left.dtype == right.dtype
    assert torch.equal(left.contiguous().view(torch.uint8), right.contiguous().view(torch.uint8))


@pytest.mark.parametrize("rows,width", [(0, 262144), (3, 0), (1, 1), (3, 1023),
                                      (3, 1024), (3, 1025), (7, 262144), (129, 262144)])
def test_full_output_and_input_immutability(rows, width):
    _require_b200()
    torch.manual_seed(20261016)
    value = torch.randn(rows, width, device="cuda", dtype=torch.bfloat16).float()
    before = value.clone()
    _bytes_equal(head_logsumexp(value), torch.logsumexp(value, -1))
    _bytes_equal(value, before)


@pytest.mark.parametrize("constant", [0., -0., float("inf"), -float("inf"), float("nan"), 17.])
def test_nonfinite_and_signed_zero_bits(constant):
    _require_b200()
    value = torch.full((3, 262144), constant, device="cuda")
    _bytes_equal(head_logsumexp(value), torch.logsumexp(value, -1))


def test_requires_grad_operand_in_explicit_recomputation():
    _require_b200()
    value = torch.randn(3, 1025, device="cuda", requires_grad=True)
    with torch.no_grad():
        actual = head_logsumexp(value)
        expected = torch.logsumexp(value, -1)
    _bytes_equal(actual, expected)
    assert not actual.requires_grad


def test_changed_input_graph_full_output():
    _require_b200()
    torch.manual_seed(2816)
    value = torch.randn(7, 262144, device="cuda")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            head_logsumexp(value)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        result = head_logsumexp(value)
    previous = torch.logsumexp(value, -1)
    for shift in (.5, -.25, 1.):
        value.add_(shift)
        before = value.clone()
        expected = torch.logsumexp(value, -1)
        assert not torch.equal(expected, previous)
        graph.replay()
        _bytes_equal(result, expected)
        _bytes_equal(value, before)
        previous = expected
