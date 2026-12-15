# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU API and input validation checks for gemma4_rope_cached_pair."""
import pytest
import torch

from invariant_kernel.kernels.gemma4.rope.cached_pair import gemma4_rope_cached_pair


def inputs():
    return (
        torch.empty(3, 16, 256, dtype=torch.bfloat16),
        torch.empty(3, 8, 256, dtype=torch.bfloat16),
        torch.arange(3),
        torch.empty(7, 256, dtype=torch.bfloat16),
    )


def test_cpu_never_launches_cuda():
    with pytest.raises(RuntimeError, match="B200/SM100"):
        gemma4_rope_cached_pair(*inputs())


@pytest.mark.parametrize("bad", ["heads", "positions", "dtype", "cache_width", "strided"])
def test_unsupported_inputs_fail_before_launch(bad):
    q, k, positions, cache = inputs()
    if bad == "heads":
        k = k[:, :2].contiguous()
    elif bad == "positions":
        positions = positions.to(torch.int32)
    elif bad == "dtype":
        q = q.float()
    elif bad == "cache_width":
        cache = cache[:, :128].contiguous()
    elif bad == "strided":
        q = torch.empty(3, 16, 512, dtype=torch.bfloat16)[..., ::2]
    with pytest.raises(ValueError):
        gemma4_rope_cached_pair(q, k, positions, cache)
