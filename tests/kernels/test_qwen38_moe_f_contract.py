# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

from __future__ import annotations

import inspect
from pathlib import Path

import pytest
import torch

from invariant_kernel.kernels.qwen38 import moe as qwen38_moe


def test_qwen38_virtual_ep4_geometry_is_expert_partitioned() -> None:
    assert qwen38_moe.QWEN38_MOE_NUM_EXPERTS == 512
    assert qwen38_moe.QWEN38_MOE_LOCAL_EXPERTS == 128
    assert qwen38_moe.QWEN38_MOE_VIRTUAL_EP_SIZE == 4
    assert qwen38_moe.QWEN38_MOE_INTERMEDIATE_SIZE == 640
    assert qwen38_moe.QWEN38_MOE_HIDDEN_SIZE == 2560
    assert qwen38_moe.QWEN38_MOE_TOP_K == 10


def test_qwen38_virtual_ep4_tree_keeps_every_bf16_boundary() -> None:
    source = inspect.getsource(qwen38_moe._qwen38_virtual_ep4_tree_kernel.fn)
    assert source.count(".to(tl.bfloat16)") == 7
    assert "leaf_0 + leaf_1" not in source
    assert "leaf_0.to(tl.float32) + leaf_1.to(tl.float32)" in source
    assert "pair_01.to(tl.float32) + pair_23.to(tl.float32)" in source


def test_qwen38_shared_activation_matches_inductor_operation_order() -> None:
    source = inspect.getsource(
        qwen38_moe._qwen38_inductor_silu_and_mul_kernel.fn
    )
    assert "libdevice.exp(negative_gate)" in source
    assert "activated = (gate / denominator).to(tl.float32)" in source
    assert "result = activated * up" in source
    assert ".to(tl.bfloat16)" not in source


def test_qwen38_shared_activation_rejects_non_cuda_input() -> None:
    gate_up = torch.zeros((1, 320), dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="contiguous BF16 CUDA"):
        qwen38_moe.qwen38_inductor_silu_and_mul(gate_up)


def test_qwen38_virtual_ep4_rejects_non_cuda_leaves() -> None:
    leaves = torch.zeros((4, 1, 2560), dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="contiguous CUDA"):
        qwen38_moe.qwen38_virtual_ep4_tree(leaves, leaves)


def test_qwen38_moe_has_no_mega_or_deepgemm_patch_dependency() -> None:
    root = Path(__file__).resolve().parents[2]
    common = inspect.getsource(qwen38_moe)
    assert "deep_gemm" not in common
    assert "bf16_mega_moe" not in common
    assert "MegaRuntime" not in common
    for name in (
        "0002-Add-Qwen3.8-single-GPU-virtual-EP4-Mega-combine.patch",
        "0004-Allow-BF16-Mega-MoE-to-load-canonical-routed-L1.patch",
    ):
        assert not (root / "patches/deep_gemm" / name).exists()
