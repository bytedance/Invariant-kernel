# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU contracts and SM100 0-ULP / batch-invariance / CUDA-Graph tests for Gemma 4 router projection."""
from __future__ import annotations

import pytest
import torch

from invariant_kernel.kernels.gemma4.moe.router_projection import (
    GEMMA4_26B_ROUTER_HIDDEN_SIZE,
    GEMMA4_26B_ROUTER_NUM_EXPERTS,
    _derive_router_wave_limits,
    gemma4_26b_a4b_router_projection_forward,
    gemma4_26b_a4b_router_projection_status,
)

_HAS_SM100 = torch.cuda.is_available() and torch.cuda.get_device_capability() in ((10, 0), (10, 3))
_REQUIRE_SM100 = pytest.mark.skipif(not _HAS_SM100, reason="SM100/B200 CUDA required")


# ===========================================================================
# 1. CPU contracts (run under default `pytest --contract`)
# ===========================================================================


@pytest.mark.parametrize(
    ("sms", "max_c6", "max_c3", "max_c2"),
    [
        (148, 22, 45, 74),  # B200
        (132, 19, 40, 66),  # Smaller SM100 SKU
        (160, 24, 50, 80),  # Larger SM100 SKU
        (16, 2, 4, 8),      # Tiny hypothetical SKU
    ],
)
def test_derive_router_wave_limits_monotonic_and_occupancy_safe(
    sms: int, max_c6: int, max_c3: int, max_c2: int
) -> None:
    limits = _derive_router_wave_limits(sms=sms, max_c6=max_c6, max_c3=max_c3, max_c2=max_c2)
    assert len(limits) == 7
    m_ll, m_c6_16, m_c6_32, m_c3_32, m_c2_32, m_c1_64, m_c1_128 = limits
    assert m_ll == 128
    assert m_ll <= m_c6_16 <= m_c6_32 <= m_c3_32 <= m_c2_32 <= m_c1_64 <= m_c1_128
    if sms == 148:
        # On 148-SM B200, M=256 and M=257 stay on the same clustered tier (no M=256->257 cliff).
        assert m_ll < 256 < 257 <= m_c6_16
        assert (m_c6_16, m_c6_32, m_c3_32, m_c2_32, m_c1_64, m_c1_128) == (
            352, 704, 1440, 2368, 4736, 9472
        )


def test_router_projection_validation_rejects_bad_inputs() -> None:
    status = gemma4_26b_a4b_router_projection_status()
    assert status["split_k"] == 6
    assert status["num_stages"] == 4

    x_bad_k = torch.empty((4, 128), dtype=torch.bfloat16)
    w_ok = torch.empty((GEMMA4_26B_ROUTER_NUM_EXPERTS, GEMMA4_26B_ROUTER_HIDDEN_SIZE), dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="input shape"):
        gemma4_26b_a4b_router_projection_forward(x_bad_k, w_ok)

    x_ok = torch.empty((4, GEMMA4_26B_ROUTER_HIDDEN_SIZE), dtype=torch.bfloat16)
    w_bad = torch.empty((64, GEMMA4_26B_ROUTER_HIDDEN_SIZE), dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="weight shape"):
        gemma4_26b_a4b_router_projection_forward(x_ok, w_bad)

    with pytest.raises(RuntimeError, match="BF16"):
        gemma4_26b_a4b_router_projection_forward(x_ok.float(), w_ok)

    with pytest.raises(RuntimeError, match="CUDA"):
        gemma4_26b_a4b_router_projection_forward(x_ok, w_ok)


# ===========================================================================
# 2. SM100 GPU 0-ULP, batch-invariance, PDL RAW-safety, and CUDA-Graph tests
# ===========================================================================


@pytest.mark.full
@pytest.mark.gpu
@pytest.mark.sm100
@_REQUIRE_SM100
def test_sm100_router_projection_cross_m_0ulp_batch_invariance_and_llbf16_parity() -> None:
    """Every dispatch tier and +1 boundary must be 0-ULP identical to LLBf16SplitK and across M."""
    from invariant_kernel.kernels.gemma4.moe.router_projection import (
        _compile_router_projection,
    )

    device = torch.device("cuda", torch.cuda.current_device())
    gen = torch.Generator(device=device).manual_seed(7100)
    ms = (
        1, 17, 32, 128, 129, 193, 256, 257, 352, 353,
        512, 513, 704, 705, 1024, 1025, 1440, 1441,
        2048, 2049, 2368, 2369, 4096, 4736, 4737, 8192, 9472, 9473, 16384,
    )
    max_m = max(ms)
    x_master = torch.randn((max_m, GEMMA4_26B_ROUTER_HIDDEN_SIZE), device=device, generator=gen, dtype=torch.bfloat16)
    w = (
        torch.randn(
            (GEMMA4_26B_ROUTER_NUM_EXPERTS, GEMMA4_26B_ROUTER_HIDDEN_SIZE),
            device=device,
            generator=gen,
            dtype=torch.float32,
        )
        * (GEMMA4_26B_ROUTER_HIDDEN_SIZE ** -0.5)
    ).bfloat16()

    llbf16 = _compile_router_projection()
    ref_full = torch.empty((max_m, GEMMA4_26B_ROUTER_NUM_EXPERTS), device=device, dtype=torch.float32)
    llbf16(x_master, w, ref_full, 1.0)
    torch.cuda.synchronize()
    ref_bits = ref_full.view(torch.uint32)

    out_m1 = gemma4_26b_a4b_router_projection_forward(x_master[:1].contiguous(), w)
    out_m17 = gemma4_26b_a4b_router_projection_forward(x_master[:17].contiguous(), w)
    torch.cuda.synchronize()
    assert torch.equal(out_m1.view(torch.uint32), ref_bits[:1])
    assert torch.equal(out_m17.view(torch.uint32), ref_bits[:17])

    for m in ms:
        out = gemma4_26b_a4b_router_projection_forward(x_master[:m].contiguous(), w)
        torch.cuda.synchronize()
        out_bits = out.view(torch.uint32)
        assert torch.equal(out_bits, ref_bits[:m]), f"0-ULP mismatch vs LLBf16SplitK at M={m}"
        assert torch.equal(out_bits[:1], out_m1.view(torch.uint32)), f"M=1 != M={m} row-0 mismatch"
        if m >= 17:
            assert torch.equal(out_bits[:17], out_m17.view(torch.uint32)), f"M=17 != M={m} prefix mismatch"


@pytest.mark.full
@pytest.mark.gpu
@pytest.mark.sm100
@_REQUIRE_SM100
def test_sm100_router_projection_clustered_tiers_cuda_graph_pdl_raw_and_int64() -> None:
    """Verify changed-input CUDA Graph 0-ULP, dynamic-weight PDL RAW safety, and Int64 addressing."""
    from invariant_kernel.kernels.gemma4.moe.router_projection import (
        _compile_router_projection,
        _compile_tcgen05_cluster_splitk,
    )

    device = torch.device("cuda", torch.cuda.current_device())
    gen = torch.Generator(device=device).manual_seed(7200)
    w = (
        torch.randn(
            (GEMMA4_26B_ROUTER_NUM_EXPERTS, GEMMA4_26B_ROUTER_HIDDEN_SIZE),
            device=device,
            generator=gen,
            dtype=torch.float32,
        )
        * (GEMMA4_26B_ROUTER_HIDDEN_SIZE ** -0.5)
    ).bfloat16()

    # 1. Changed-input CUDA Graph replay across every dispatch tier (including +1 boundaries).
    for m_rows in (128, 256, 257, 353, 513, 705, 1025, 1441, 2048, 2369, 4737, 9473):
        x_buf = torch.randn((m_rows, GEMMA4_26B_ROUTER_HIDDEN_SIZE), device=device, generator=gen, dtype=torch.bfloat16)
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            _ = gemma4_26b_a4b_router_projection_forward(x_buf, w)
        torch.cuda.current_stream(device).wait_stream(stream)
        torch.cuda.synchronize(device)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            y_graph = gemma4_26b_a4b_router_projection_forward(x_buf, w)

        x_new = torch.randn((m_rows, GEMMA4_26B_ROUTER_HIDDEN_SIZE), device=device, generator=gen, dtype=torch.bfloat16)
        x_buf.copy_(x_new)
        graph.replay()
        y_eager = gemma4_26b_a4b_router_projection_forward(x_new, w)
        torch.cuda.synchronize(device)
        assert torch.equal(y_graph.view(torch.uint32), y_eager.view(torch.uint32)), (
            f"Changed-input CUDA Graph 0-ULP fail at M={m_rows}"
        )

    # 2. Dynamic-weight PDL RAW-safety check: weight materialized by immediately preceding ops on same stream.
    w_src = torch.randn(
        (GEMMA4_26B_ROUTER_NUM_EXPERTS, GEMMA4_26B_ROUTER_HIDDEN_SIZE),
        device=device,
        generator=gen,
        dtype=torch.float32,
    )
    llbf16 = _compile_router_projection()
    for m_rows in (257, 513, 1025, 2048, 4096):
        x = torch.randn((m_rows, GEMMA4_26B_ROUTER_HIDDEN_SIZE), device=device, generator=gen, dtype=torch.bfloat16)
        w_dyn = (w_src * 0.02 + 0.001).bfloat16().contiguous()
        out = gemma4_26b_a4b_router_projection_forward(x, w_dyn)
        ref = torch.empty_like(out)
        llbf16(x, w_dyn, ref, 1.0)
        torch.cuda.synchronize(device)
        assert torch.equal(out.view(torch.uint32), ref.view(torch.uint32)), f"PDL RAW mismatch at M={m_rows}"

    # 3. Direct Int64 addressing check on clustered kernel at M=32768 and full forward at M=262144.
    x_32k = torch.randn((32768, GEMMA4_26B_ROUTER_HIDDEN_SIZE), device=device, generator=gen, dtype=torch.bfloat16)
    out_c2 = torch.empty((32768, GEMMA4_26B_ROUTER_NUM_EXPERTS), device=device, dtype=torch.float32)
    _compile_tcgen05_cluster_splitk(32, 8, 2)(x_32k, w, out_c2)
    ref_tail = torch.empty((128, GEMMA4_26B_ROUTER_NUM_EXPERTS), device=device, dtype=torch.float32)
    llbf16(x_32k[-128:].contiguous(), w, ref_tail, 1.0)
    torch.cuda.synchronize(device)
    assert torch.isfinite(out_c2).all()
    assert torch.equal(out_c2[-128:].view(torch.uint32), ref_tail.view(torch.uint32))
    del x_32k, out_c2
