# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Patch bias must enter the accumulator before its single BF16 rounding."""
import unittest
from types import SimpleNamespace

import torch


class Qwen38PatchBiasTest(unittest.TestCase):
    def test_bias_rounding_across_batch_heights(self):
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
            self.skipTest('requires B200/SM100')
        from invariant_kernel.integrations.transformers.qwen3_8.vision import _patch_embed_forward
        from invariant_kernel.kernels.common.training_vision import linear_batch_invariant

        weight = torch.zeros(1152, 1536, device='cuda', dtype=torch.bfloat16)
        weight[:, 0] = 1
        weight[:, 1] = 2 ** -8
        bias = torch.full((1152,), 2 ** -8, device='cuda', dtype=torch.bfloat16)
        patch = SimpleNamespace(embed_dim=1152, proj=SimpleNamespace(
            weight=weight.view(1152, 3, 2, 16, 16), bias=bias))
        for rows in (1, 6, 129):
            with self.subTest(rows=rows):
                x = torch.zeros(rows, 1536, device='cuda', dtype=torch.bfloat16)
                x[:, :2] = 1
                # 1 + 2^-8 + bias = 1 + 2^-7, exactly representable in BF16.
                expected = torch.full((rows, 1152), 1 + 2 ** -7,
                                      device='cuda', dtype=torch.bfloat16)
                self.assertTrue(torch.equal(_patch_embed_forward(patch, x), expected))
                # The regression rounds the halfway GEMM to 1, then rounds
                # 1 + bias to 1 again. It must fail this same numeric oracle.
                broken = linear_batch_invariant(x, weight, bias)
                self.assertTrue(torch.equal(broken, torch.ones_like(broken)))
                self.assertFalse(torch.equal(broken, expected))


if __name__ == '__main__':
    unittest.main()
