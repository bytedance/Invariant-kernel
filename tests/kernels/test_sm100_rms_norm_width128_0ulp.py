# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""0-ULP regression guardrails for SM100 RMSNorm across all widths, M regimes, and FP32 trees.

Guards against the DeepSeek-V4.1 Stage-4A Gate-1 ``H=128`` (``indexer.k_norm``)
divergence where ``(block_r=8, num_warps=4)`` at ``rows > 2048`` split a 32-lane
warp across 2 rows (16 lanes/row, 4-stage butterfly + ``bar.sync``), producing a
different FP32 ``rstd`` reduction tree from ``rows <= 2048`` (``4, 4``) and
``rows == 1`` (``B=128, num_warps=1``, 32 lanes/row, 5-stage butterfly).
"""

from __future__ import annotations

import pytest
import torch
import triton

from invariant_kernel.kernels.common.arch import is_sm100
from invariant_kernel.kernels.common.rms_norm import (
    SM100_RMS_NORM_WIDTHS,
    _sm100_rms_norm_block_2d_direct,
    _sm100_rms_norm_resident_fast,
    sm100_fused_add_rms_norm_forward,
    sm100_rms_norm_forward,
)


def _require_sm100() -> torch.device:
    if not torch.cuda.is_available() or not is_sm100(torch.device("cuda:0")):
        pytest.skip("SM100 CUDA required")
    return torch.device("cuda:0")


def _diff_bits_bf16(a: torch.Tensor, b: torch.Tensor) -> int:
    return int((a.contiguous().view(torch.uint16) != b.contiguous().view(torch.uint16)).sum().item())


def _diff_bits_f32(a: torch.Tensor, b: torch.Tensor) -> int:
    return int((a.contiguous().view(torch.uint32) != b.contiguous().view(torch.uint32)).sum().item())


@pytest.mark.gpu
@pytest.mark.sm100
def test_sm100_rms_norm_width128_fp32_reduction_tree_0ulp() -> None:
    """Verify exact FP32-output (rstd reduction tree) 0-ULP parity on H=128, 256, 512 & 2048.

    BF16 rounding masks a 1-ULP FP32 ``rstd`` mismatch on ~99.999% of elements; writing
    into an FP32 output tensor exposes any warp-butterfly tree difference immediately.
    """
    dev = _require_sm100()
    torch.manual_seed(0)

    for width, ref_nw, schedules in (
        (128, 1, ((2, 2, True), (4, 4, True), (8, 8, True))),
        (256, 1, ((2, 2, True), (4, 4, True), (8, 2, True), (8, 4, True))),
        (512, 2, ((2, 4, True), (4, 4, True), (4, 2, False), (8, 4, False), (16, 8, False))),
    ):
        m = 256
        x = torch.randn(m, width, device=dev, dtype=torch.bfloat16)
        w = torch.randn(width, device=dev, dtype=torch.bfloat16)
        ref = torch.empty((m, width), device=dev, dtype=torch.float32)
        _sm100_rms_norm_resident_fast[(m,)](
            x,
            w,
            ref,
            1e-20,
            width,
            width,
            H=width,
            HAS_WEIGHT=True,
            B=width,
            ZERO_CENTERED=False,
            USE_RSQRT=True,
            USE_GEMMA_SUM=True,
            IS_CONTIG=True,
            HEADS=0,
            USE_INT32=True,
            EVICT_W=False,
            num_warps=ref_nw,
        )
        for br, nw, direct_w in schedules:
            out = torch.empty((m, width), device=dev, dtype=torch.float32)
            compiled = _sm100_rms_norm_block_2d_direct[(triton.cdiv(m, br),)](
                x,
                w,
                out,
                m,
                1e-20,
                width,
                width,
                H=width,
                HAS_WEIGHT=True,
                ZERO_CENTERED=False,
                USE_RSQRT=True,
                IS_CONTIG=True,
                HEADS=0,
                BLOCK_R=br,
                USE_INT32=True,
                ALIGNED=True,
                EVICT_W=True,
                DIRECT_W=direct_w,
                num_warps=nw,
            )
            assert _diff_bits_f32(out, ref) == 0, (
                f"FP32 reduction-tree drift for H={width} (block_r={br}, num_warps={nw}, DIRECT_W={direct_w})"
            )
            if width == 128:
                ptx = compiled.asm["ptx"]
                bfly_cnt = sum(1 for ln in ptx.splitlines() if "shfl.sync.bfly" in ln)
                bar_cnt = sum(1 for ln in ptx.splitlines() if "bar.sync" in ln)
                assert bfly_cnt == 5 and bar_cnt == 0, (
                    f"H=128 (br={br}, nw={nw}) expected 5-stage warp butterfly with 0 bar.sync, "
                    f"got bfly={bfly_cnt}, bar={bar_cnt}"
                )

    # Also verify H=2048 resident_fast num_warps=4 vs 8 exact FP32 parity.
    x2k = torch.randn(256, 2048, device=dev, dtype=torch.bfloat16)
    w2k = torch.randn(2048, device=dev, dtype=torch.bfloat16)
    o4 = torch.empty((256, 2048), device=dev, dtype=torch.float32)
    o8 = torch.empty((256, 2048), device=dev, dtype=torch.float32)
    for nw, out in ((4, o4), (8, o8)):
        _sm100_rms_norm_resident_fast[(256,)](
            x2k,
            w2k,
            out,
            1e-6,
            2048,
            2048,
            H=2048,
            HAS_WEIGHT=True,
            B=2048,
            ZERO_CENTERED=False,
            USE_RSQRT=True,
            USE_GEMMA_SUM=True,
            IS_CONTIG=True,
            HEADS=0,
            USE_INT32=True,
            EVICT_W=False,
            num_warps=nw,
        )
    assert _diff_bits_f32(o4, o8) == 0


@pytest.mark.gpu
@pytest.mark.sm100
def test_sm100_rms_norm_all_widths_m_regime_0ulp_up_to_32k() -> None:
    """Verify BF16 0-ULP across every M-regime boundary (1..32768) for all SM100_RMS_NORM_WIDTHS."""
    dev = _require_sm100()
    torch.manual_seed(0)

    for width in SM100_RMS_NORM_WIDTHS:
        m_max = 32768 if width == 128 else (8192 if width <= 512 else 4096)
        x = torch.randn(m_max, width, device=dev, dtype=torch.bfloat16)
        w = torch.randn(width, device=dev, dtype=torch.bfloat16)
        ref1 = sm100_rms_norm_forward(
            x[:1], w, 1e-20, zero_centered=False, use_rsqrt=True, use_gemma_sum=True
        )
        ref2048 = sm100_rms_norm_forward(
            x[:2048], w, 1e-20, zero_centered=False, use_rsqrt=True, use_gemma_sum=True
        )
        for m in (1, 2, 31, 32, 64, 256, 257, 2048, 2049, m_max):
            y = sm100_rms_norm_forward(
                x[:m], w, 1e-20, zero_centered=False, use_rsqrt=True, use_gemma_sum=True
            )
            assert _diff_bits_bf16(y[:1], ref1) == 0, f"H={width} M={m} drifted vs M=1"
            k = min(m, 2048)
            assert _diff_bits_bf16(y[:k], ref2048[:k]) == 0, f"H={width} M={m} drifted vs M=2048"

    # Also verify fused-add RMSNorm across key widths & M=1 vs 2048 vs 4096.
    for width in (128, 256, 512, 2048, 4608, 5120):
        x = torch.randn(4096, width, device=dev, dtype=torch.bfloat16)
        r = torch.randn(4096, width, device=dev, dtype=torch.bfloat16)
        w = torch.randn(width, device=dev, dtype=torch.bfloat16)
        y1, a1 = sm100_fused_add_rms_norm_forward(
            x[:1], r[:1], w, 1e-6, use_rsqrt=True, use_gemma_sum=True
        )
        y2k, a2k = sm100_fused_add_rms_norm_forward(
            x[:2048], r[:2048], w, 1e-6, use_rsqrt=True, use_gemma_sum=True
        )
        y4k, a4k = sm100_fused_add_rms_norm_forward(
            x, r, w, 1e-6, use_rsqrt=True, use_gemma_sum=True
        )
        assert _diff_bits_bf16(y1, y4k[:1]) == 0
        assert _diff_bits_bf16(a1, a4k[:1]) == 0
        assert _diff_bits_bf16(y2k, y4k[:2048]) == 0
        assert _diff_bits_bf16(a2k, a4k[:2048]) == 0


@pytest.mark.gpu
@pytest.mark.sm100
def test_sm100_rms_norm_width128_cudagraph_replay_0ulp() -> None:
    """Verify H=128 SM100 RMSNorm CUDA Graph capture + changed-input replay across M=64 & M=4096."""
    dev = _require_sm100()
    torch.manual_seed(17)
    w = torch.randn(128, device=dev, dtype=torch.bfloat16)

    for m in (64, 2049, 4096):
        x_buf = torch.randn(m, 128, device=dev, dtype=torch.bfloat16)
        # Warmup outside capture
        _ = sm100_rms_norm_forward(
            x_buf, w, 1e-20, zero_centered=False, use_rsqrt=True, use_gemma_sum=True
        )
        torch.cuda.synchronize()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            y_buf = sm100_rms_norm_forward(
                x_buf, w, 1e-20, zero_centered=False, use_rsqrt=True, use_gemma_sum=True
            )

        # Replay with completely new input values and check 0-ULP vs eager & M=1
        x_new = torch.randn(m, 128, device=dev, dtype=torch.bfloat16)
        x_buf.copy_(x_new)
        g.replay()
        torch.cuda.synchronize()

        y_eager = sm100_rms_norm_forward(
            x_new, w, 1e-20, zero_centered=False, use_rsqrt=True, use_gemma_sum=True
        )
        y_m1 = sm100_rms_norm_forward(
            x_new[:1], w, 1e-20, zero_centered=False, use_rsqrt=True, use_gemma_sum=True
        )
        assert _diff_bits_bf16(y_buf, y_eager) == 0, f"CUDAGraph replay mismatch at H=128 M={m}"
        assert _diff_bits_bf16(y_buf[:1], y_m1) == 0, f"CUDAGraph M={m} drifted vs eager M=1"
