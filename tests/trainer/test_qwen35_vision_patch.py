# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Qwen3.5 training patch projection must be the rollout's F.linear, bias in the accumulator."""
import unittest
from types import SimpleNamespace

import torch
import torch.nn.functional as F


class Qwen35PatchProjectionTest(unittest.TestCase):
    def setUp(self):
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
            self.skipTest('requires B200/SM100')

    def _patch(self, weight, bias):
        return SimpleNamespace(embed_dim=1152, proj=SimpleNamespace(
            weight=weight.view(1152, 3, 2, 16, 16), bias=bias))

    def test_bias_enters_before_the_single_rounding(self):
        from invariant_kernel.integrations.transformers.qwen3_5.invariant_vision import _patch_embed_forward
        from invariant_kernel.kernels.common.training_vision import linear_batch_invariant

        weight = torch.zeros(1152, 1536, device='cuda', dtype=torch.bfloat16)
        weight[:, 0] = 1
        weight[:, 1] = 2 ** -8
        bias = torch.full((1152,), 2 ** -8, device='cuda', dtype=torch.bfloat16)
        for rows in (1, 6, 129):
            with self.subTest(rows=rows):
                x = torch.zeros(rows, 1536, device='cuda', dtype=torch.bfloat16)
                x[:, :2] = 1
                # 1 + 2^-8 + bias = 1 + 2^-7, exactly representable in BF16.
                expected = torch.full((rows, 1152), 1 + 2 ** -7, device='cuda', dtype=torch.bfloat16)
                self.assertTrue(torch.equal(_patch_embed_forward(self._patch(weight, bias), x), expected))
                # Rounding the product first loses the bias (the h14b regression).
                self.assertFalse(torch.equal(linear_batch_invariant(x, weight, bias), expected))

    def test_matches_the_rollout_projection_bitwise(self):
        from invariant_kernel.integrations.transformers.qwen3_5.invariant_vision import _patch_embed_forward

        generator = torch.Generator(device='cuda').manual_seed(0)
        weight = (torch.randn(1152, 1536, device='cuda', generator=generator) * 0.02).bfloat16()
        bias = (torch.randn(1152, device='cuda', generator=generator) * 0.02).bfloat16()
        for rows in (1, 64, 2520, 16 * 2520):
            with self.subTest(rows=rows):
                x = torch.randn(rows, 1536, device='cuda', generator=generator).bfloat16()
                got = _patch_embed_forward(self._patch(weight, bias), x)
                # vLLM Conv3dLayer._forward_mulmat on the rollout.
                self.assertTrue(torch.equal(got.view(torch.int16), F.linear(x, weight, bias).view(torch.int16)))


if __name__ == '__main__':
    unittest.main()
