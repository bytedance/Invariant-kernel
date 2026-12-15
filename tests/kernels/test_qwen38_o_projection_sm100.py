# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU contract and SM100 GPU 0-ULP / P-D-F / CUDA-Graph tests for Qwen3.8 O-projection lean tails."""

from __future__ import annotations

import pytest
import torch

from invariant_kernel.kernels.common.arch import is_sm100
from invariant_kernel.kernels.qwen38 import o_projection_cute as op_mod
from _shared.numerics import (
    assert_cuda_graph_changed_input_0ulp,
    assert_zero_host_sync,
    diff_bits as _diff_bits,
)


_REQUIRE_SM100 = pytest.mark.skipif(
    not torch.cuda.is_available() or not is_sm100(torch.device("cuda")),
    reason="requires SM100/B200 CUDA GPU",
)


def test_qwen38_o_projection_lean_v4_dispatch_and_validation_contracts() -> None:
    """CPU contract: lean 4-leaf specs cover small-M tails (output_leaf == -1) only."""
    for m in (1, 16, 128, 257, 384, 513, 640, 1025, 4096):
        assert op_mod._lean_spec_for_m(m, output_leaf=-1) is None

    for m, expected_mn in (
        (129, (128, 80)),
        (192, (128, 80)),
        (193, (128, 80)),
        (256, (128, 80)),
        (385, (128, 144)),
        (512, (128, 144)),
        (641, (256, 144)),
        (768, (256, 144)),
        (1024, (256, 144)),
    ):
        spec = op_mod._lean_spec_for_m(m, output_leaf=-1)
        assert spec is not None and (spec.tile_m, spec.tile_n) == expected_mn
        for leaf in range(op_mod.QWEN38_O_PROJECTION_LEAVES):
            assert op_mod._lean_spec_for_m(m, output_leaf=leaf) is None

    with pytest.raises(ValueError, match="2-CTA"):
        op_mod._LeanOProjSpec(tile_m=256, tile_n=72)
    with pytest.raises(ValueError, match="num_warps >= 6"):
        op_mod._LeanOProjSpec(tile_m=256, tile_n=144, num_warps=4, acc_stage=3)


@pytest.mark.full
@pytest.mark.gpu
@pytest.mark.sm100
@_REQUIRE_SM100
def test_qwen38_o_projection_lean_v4_zero_ulp_pdf_and_cudagraph() -> None:
    """All LeanQwen38OProjectionKernel buckets match 4-leaf oracle at 0-ULP across B=1..1025 and CUDA Graph."""
    from invariant_kernel.kernels.qwen38.linear import (
        qwen38_fsdp_attention_output_projection,
        qwen38_fsdp_attention_output_projection_leaf,
        qwen38_fsdp_attention_output_projection_oracle,
    )

    device = torch.device("cuda")
    gen = torch.Generator(device="cpu").manual_seed(3810)
    w = (torch.randn((2560, 6144), generator=gen, dtype=torch.float32) * 0.02).bfloat16().to(device)
    x_pool = (torch.randn((1025, 6144), generator=gen, dtype=torch.float32) * 0.25).bfloat16().to(device)

    oracle_full, oracle_leaves = qwen38_fsdp_attention_output_projection_oracle(x_pool, w)
    ref_b1 = qwen38_fsdp_attention_output_projection(x_pool[:1].contiguous(), w)
    assert _diff_bits(ref_b1, oracle_full[:1]) == 0

    for m in (129, 192, 193, 256, 257, 384, 385, 512, 513, 640, 641, 768, 1024, 1025):
        xm = x_pool[:m].contiguous()
        cand = qwen38_fsdp_attention_output_projection(xm, w)
        torch.cuda.synchronize()
        assert torch.isfinite(cand).all()
        assert _diff_bits(cand, oracle_full[:m]) == 0, f"O-proj oracle mismatch at M={m}"
        assert _diff_bits(cand[:1], ref_b1) == 0, f"O-proj B=1 == B=N mismatch at M={m}"

    # Verify leaf diagnostics still route cleanly on lean-tail M values (256, 512, 1024).
    for m in (256, 512, 1024):
        xm = x_pool[:m].contiguous()
        for leaf in range(4):
            leaf_out = qwen38_fsdp_attention_output_projection_leaf(xm, w, leaf)
            assert _diff_bits(leaf_out, oracle_leaves[leaf][:m]) == 0, (
                f"O-proj leaf={leaf} mismatch at M={m}"
            )

    # Changed-input CUDA Graph replay + zero host sync for each lean-v4 bucket.
    op_mod.qwen38_o_projection_cute_prepare(device)
    for m in (193, 256, 512, 1024):
        xa = (torch.randn((m, 6144), generator=gen, dtype=torch.float32) * 0.25).bfloat16().to(device)
        xb = (torch.randn((m, 6144), generator=gen, dtype=torch.float32) * 0.25).bfloat16().to(device)
        out_buf = torch.empty((m, 2560), dtype=torch.bfloat16, device=device)
        assert_zero_host_sync(qwen38_fsdp_attention_output_projection, xa, w)

        def _call(x, _out=out_buf):
            qwen38_fsdp_attention_output_projection(x, w, output=_out)
            return _out

        assert_cuda_graph_changed_input_0ulp(
            _call,
            (xa,),
            (xb,),
            label=f"qwen38_o_proj_lean_v4_m{m}",
        )
