# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""Source-level migration guard; GPU arithmetic gates are separate."""
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]/"src/invariant_kernel/kernels"


def test_paged_fusion_preserves_qualified_scalar_recurrence_verbatim():
    original=(ROOT/"gemma4/swa/fused.py").read_text()
    candidate=(ROOT/"gemma4/swa/paged_fused.py").read_text()
    start="            scores = tl.zeros((BLOCK_M, 32), tl.float32)"
    stop="    output_ptr = O"
    assert original[original.index(start):original.index(stop)] == candidate[candidate.index(start):candidate.index(stop)]
    rounding="    scaled_m = tl.inline_asm_elementwise("
    assert original[original.index(rounding):original.index("\n\ndef gemma4_swa_contiguous_fused_forward")].strip() == candidate[candidate.index(rounding):candidate.index("\n\ndef gemma4_swa_paged_fused_forward")].strip()


def test_paged_offsets_widen_before_large_pointer_products():
    text=(ROOT/"gemma4/swa/paged_fused.py").read_text()
    for offset in ("physical_page[None, :].to(tl.int64) * stride_kb",
                   "physical_page[:, None].to(tl.int64) * stride_vb",
                   "q_token[:, None].to(tl.int64) * stride_qq",
                   "q_token[:, None].to(tl.int64) * stride_oq",
                   "q_token.to(tl.int64) * stride_lq"):
        assert offset in text
