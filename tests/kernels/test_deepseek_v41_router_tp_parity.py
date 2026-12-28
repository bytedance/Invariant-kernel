# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""0-ULP TP-sharded parity & CUDA Graph lock-in tests for ``dsv41_router_logits``.

Locks exact ``0-ULP`` parity between vLLM ``TP=8`` sharded indexer ``weights_proj``
(``N=4`` Triton split-K / serial schedules across ``M=1..8192``) and unsharded
FSDP ``N=32`` (SM100 CuTe ``_Dsv41RouterTcgen05Sm100``), plus CUDA Graph capture
and changed-input replay.
"""

from __future__ import annotations

import pytest
import torch

from invariant_kernel.kernels.common.arch import is_sm100
from invariant_kernel.kernels.deepseek_v41.router_rope import dsv41_router_logits


def _require_sm100() -> torch.device:
    if not torch.cuda.is_available() or not is_sm100(torch.device("cuda:0")):
        pytest.skip("SM100 CUDA required")
    return torch.device("cuda:0")


def _diff_bits_f32(a: torch.Tensor, b: torch.Tensor) -> int:
    return int((a.contiguous().view(torch.uint32) != b.contiguous().view(torch.uint32)).sum().item())


@pytest.mark.gpu
@pytest.mark.sm100
def test_dsv41_router_logits_n4_tp8_vs_n32_fsdp_all_m_regimes_0ulp() -> None:
    """Verify exact FP32 0-ULP parity for N=4 (TP=8), N=8 (TP=4), N=16 (TP=2) vs N=32 (FSDP)."""
    dev = _require_sm100()
    torch.manual_seed(0)

    k = 5120
    m_max = 4096
    x = torch.randn(m_max, k, device=dev, dtype=torch.bfloat16)
    w32 = torch.randn(32, k, device=dev, dtype=torch.bfloat16)

    ref32 = dsv41_router_logits(x, w32)
    ref32_m1 = dsv41_router_logits(x[:1], w32)
    assert _diff_bits_f32(ref32_m1, ref32[:1]) == 0

    for tp_size in (8, 4, 2):
        n_local = 32 // tp_size
        for rank in (0, tp_size - 1):
            w_local = w32[rank * n_local : (rank + 1) * n_local].contiguous()
            ref_m1 = dsv41_router_logits(x[:1], w_local)
            assert _diff_bits_f32(ref_m1, ref32[:1, rank * n_local : (rank + 1) * n_local]) == 0
            for m in (1, 16, 32, 33, 64, 65, 384, 385, 2048, 2049, m_max):
                y_local = dsv41_router_logits(x[:m], w_local)
                expected = ref32[:m, rank * n_local : (rank + 1) * n_local]
                assert _diff_bits_f32(y_local, expected) == 0, (
                    f"dsv41_router_logits TP={tp_size} (N={n_local}) rank={rank} M={m} drifted vs N=32"
                )
                assert _diff_bits_f32(y_local[:1], ref_m1) == 0


@pytest.mark.gpu
@pytest.mark.sm100
def test_dsv41_router_logits_n4_cudagraph_replay_0ulp() -> None:
    """Verify CUDA Graph capture + changed-input replay for TP=8 N=4 indexer weights_proj."""
    dev = _require_sm100()
    torch.manual_seed(11)

    w32 = torch.randn(32, 5120, device=dev, dtype=torch.bfloat16)
    w4 = w32[:4].contiguous()

    for m in (1, 64):
        x_buf = torch.randn(m, 5120, device=dev, dtype=torch.bfloat16)
        _ = dsv41_router_logits(x_buf, w4)
        torch.cuda.synchronize()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            y_buf = dsv41_router_logits(x_buf, w4)

        x_new = torch.randn(m, 5120, device=dev, dtype=torch.bfloat16)
        x_buf.copy_(x_new)
        g.replay()
        torch.cuda.synchronize()

        ref32 = dsv41_router_logits(x_new, w32)[:, :4]
        assert _diff_bits_f32(y_buf, ref32) == 0, f"CUDAGraph replay mismatch for N=4 M={m}"
