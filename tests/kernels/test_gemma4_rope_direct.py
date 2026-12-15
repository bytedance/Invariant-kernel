# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Fail-closed API smoke; CUDA arithmetic lives in the E-relative harness."""

import pytest
import torch

from invariant_kernel.kernels.gemma4.rope.direct import gemma4_rope_direct


@pytest.mark.parametrize("shape", [(2, 256), (1, 2, 3, 128), (1, 2, 3, 1024)])
def test_rejects_non_target_shapes_before_launch(shape):
    x = torch.empty(shape, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="batch, tokens, heads"):
        gemma4_rope_direct(x, torch.empty(1), torch.empty(1))


def test_rejects_broadcast_cache_and_mixed_dtype():
    x = torch.empty(2, 3, 16, 256, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="per-token"):
        gemma4_rope_direct(x, torch.empty(1, 3, 256), torch.empty(1, 3, 256))
    cos = torch.empty(2, 3, 256, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="matching BF16"):
        gemma4_rope_direct(x, cos, cos.float())


def test_cpu_is_explicitly_unsupported():
    x = torch.empty(1, 3, 16, 256, dtype=torch.bfloat16)
    cos = torch.empty(1, 3, 256, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="B200/SM100"):
        gemma4_rope_direct(x, cos, cos)
