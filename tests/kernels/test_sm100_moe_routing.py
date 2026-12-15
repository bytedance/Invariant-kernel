# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU contract tests and SM100 0-ULP + CUDA Graph tests for MoE top-k routing."""

from __future__ import annotations

import inspect

import pytest
import torch

from invariant_kernel.kernels.common.arch import is_sm100
from invariant_kernel.kernels.common.moe import routing as common_routing
from invariant_kernel.kernels.common.moe import sm100_routing
from invariant_kernel.kernels.gemma4.moe import routing as gemma4_routing


def _bit_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    assert a.shape == b.shape and a.dtype == b.dtype
    if a.dtype == torch.float32:
        return bool(torch.equal(a.view(torch.int32), b.view(torch.int32)))
    if a.dtype == torch.bfloat16:
        return bool(torch.equal(a.view(torch.int16), b.view(torch.int16)))
    return bool(torch.equal(a, b))


# ---------------------------------------------------------------- CPU contracts
def test_routing_abi_and_launcher_contracts_cpu():
    assert list(inspect.signature(common_routing.ordered_topk).parameters) == [
        "logits",
        "top_k",
        "is_padding",
    ]
    assert list(inspect.signature(common_routing._ordered_topk_kernel.fn).parameters)[:6] == [
        "logits_ptr",
        "weights_ptr",
        "ids_ptr",
        "row_stride",
        "E",
        "K",
    ]
    assert list(inspect.signature(gemma4_routing.gemma4_26b_a4b_routing_forward).parameters) == [
        "router_logits",
        "per_expert_scale",
        "num_warps",
    ]
    assert not sm100_routing.can_use_sm100_ordered_topk(
        torch.empty((4, 256), dtype=torch.bfloat16),
        torch.empty((4, 8), dtype=torch.float32),
        torch.empty((4, 8), dtype=torch.int32),
        256,
        256,
        8,
    )
    assert not sm100_routing.can_use_sm100_gemma4_routing(
        torch.empty((4, 128), dtype=torch.float32),
        torch.empty((128,), dtype=torch.bfloat16),
        torch.empty((4, 8), dtype=torch.float32),
        torch.empty((4, 8), dtype=torch.int32),
    )
    with pytest.raises(ValueError, match="unsupported invariant MoE logits"):
        common_routing.ordered_topk(torch.empty((4, 256), dtype=torch.bfloat16)[:, ::2], 8)


def test_routing_strided_and_unaligned_eligibility_cpu() -> None:
    if not torch.cuda.is_available() or not is_sm100():
        # Verify on CPU tensors that non-contiguous / unaligned checks never crash and return False.
        x_strided = torch.empty((4, 320), dtype=torch.bfloat16)[:, :256]
        assert not sm100_routing.can_use_sm100_ordered_topk(
            x_strided,
            torch.empty((4, 8), dtype=torch.float32),
            torch.empty((4, 8), dtype=torch.int32),
            x_strided.stride(0),
            256,
            8,
        )
        return

    x_wide = torch.randn((4, 320), device="cuda", dtype=torch.bfloat16)
    x_strided = x_wide[:, :256]
    w_out = torch.empty((4, 8), device="cuda", dtype=torch.float32)
    i_out = torch.empty((4, 8), device="cuda", dtype=torch.int32)
    assert not sm100_routing.can_use_sm100_ordered_topk(
        x_strided, w_out, i_out, x_strided.stride(0), 256, 8,
    )
    x_unaligned = torch.empty((4 * 256 + 1,), device="cuda", dtype=torch.bfloat16)[1:].view(4, 256)
    assert x_unaligned.is_contiguous() and x_unaligned.data_ptr() % 16 != 0
    assert not sm100_routing.can_use_sm100_ordered_topk(
        x_unaligned, w_out, i_out, x_unaligned.stride(0), 256, 8,
    )

    xg_unaligned = torch.empty((4 * 128 + 1,), device="cuda", dtype=torch.float32)[1:].view(4, 128)
    sc_ok = torch.ones((128,), device="cuda", dtype=torch.bfloat16)
    sc_unaligned = torch.ones((129,), device="cuda", dtype=torch.bfloat16)[1:]
    assert not sm100_routing.can_use_sm100_gemma4_routing(xg_unaligned, sc_ok, w_out, i_out)
    assert not sm100_routing.can_use_sm100_gemma4_routing(
        torch.empty((4, 128), device="cuda", dtype=torch.float32), sc_unaligned, w_out, i_out,
    )


# ---------------------------------------------------------------- SM100 0-ULP + Graph
_TEST_LENGTHS = (1, 8, 128, 193, 513, 1024, 1025, 8193, 16385, 65536, 262144, 327680)


@pytest.mark.full
@pytest.mark.sm100
@pytest.mark.gate1
@pytest.mark.parametrize("M", _TEST_LENGTHS)
def test_sm100_qwen35_ordered_topk_and_route_0ulp(M: int):
    if not torch.cuda.is_available() or not is_sm100():
        pytest.skip("SM100 CUDA required")
    g = torch.Generator(device="cuda").manual_seed(1000 + M)
    x = torch.randn((M, 256), generator=g, device="cuda", dtype=torch.bfloat16)
    if M >= 8:
        x[0, :] = 0.0
        x[1, :] = -0.0
        x[1, 77] = 0.0
        x[2, 5:45] = 1.25
        x[3, :] = -float("inf")
        x[4, 10] = float("inf")
        x[4, 200] = float("inf")
    is_pad = torch.zeros((M,), device="cuda", dtype=torch.bool)
    if M >= 8:
        is_pad[0] = True
        is_pad[M - 1] = True

    # Reference Triton kernel directly (bypassing SM100 dispatcher)
    w_ref = torch.empty((M, 8), device="cuda", dtype=torch.float32)
    i_ref = torch.empty((M, 8), device="cuda", dtype=torch.int32)
    exp_ref = torch.empty((M, 256), device="cuda", dtype=torch.float32)
    common_routing._ordered_topk_triton_kernel[(M,)](
        x, w_ref, i_ref, x.stride(0), E=256, K=8, expanded_logits_ptr=exp_ref, num_warps=8, num_stages=1
    )

    # 1. ordered_topk (no expanded, no padding)
    w_got, i_got = common_routing.ordered_topk(x, 8)
    assert _bit_equal(i_got, i_ref)
    assert _bit_equal(w_got, w_ref)

    # 2. _ordered_topk_kernel[(M,)] (qwen35_route ABI with expanded_logits_ptr)
    w_r = torch.empty((M, 8), device="cuda", dtype=torch.float32)
    i_r = torch.empty((M, 8), device="cuda", dtype=torch.int32)
    exp_r = torch.empty((M, 256), device="cuda", dtype=torch.float32)
    common_routing._ordered_topk_kernel[(M,)](
        x, w_r, i_r, x.stride(0), E=256, K=8, expanded_logits_ptr=exp_r, num_warps=8, num_stages=1
    )
    assert _bit_equal(exp_r, exp_ref)
    assert _bit_equal(i_r, i_ref)
    assert _bit_equal(w_r, w_ref)

    # 3. ordered_topk with is_padding
    w_ref_p = torch.empty((M, 8), device="cuda", dtype=torch.float32)
    i_ref_p = torch.empty((M, 8), device="cuda", dtype=torch.int32)
    common_routing._ordered_topk_triton_kernel[(M,)](
        x, w_ref_p, i_ref_p, x.stride(0), E=256, K=8, is_padding_ptr=is_pad, num_warps=8, num_stages=1
    )
    w_p, i_p = common_routing.ordered_topk(x, 8, is_padding=is_pad)
    assert _bit_equal(i_p, i_ref_p)
    assert _bit_equal(w_p, w_ref_p)


@pytest.mark.full
@pytest.mark.sm100
@pytest.mark.gate1
@pytest.mark.parametrize("M", _TEST_LENGTHS)
def test_sm100_qwen38_ordered_topk_0ulp(M: int):
    if not torch.cuda.is_available() or not is_sm100():
        pytest.skip("SM100 CUDA required")
    g = torch.Generator(device="cuda").manual_seed(2000 + M)
    x = torch.randn((M, 512), generator=g, device="cuda", dtype=torch.bfloat16)
    if M >= 8:
        x[0, :] = 0.0
        x[1, :] = -0.0
        x[1, 300] = 0.0
        x[2, 100:150] = 2.0
        x[3, :] = -float("inf")
        x[4, 15] = float("inf")
        x[4, 490] = float("inf")
    is_pad = torch.zeros((M,), device="cuda", dtype=torch.bool)
    if M >= 8:
        is_pad[1] = True
        is_pad[M - 1] = True

    w_ref = torch.empty((M, 10), device="cuda", dtype=torch.float32)
    i_ref = torch.empty((M, 10), device="cuda", dtype=torch.int32)
    common_routing._ordered_topk_triton_kernel[(M,)](
        x, w_ref, i_ref, x.stride(0), E=512, K=10, num_warps=8, num_stages=1
    )
    w_got, i_got = common_routing.ordered_topk(x, 10)
    assert _bit_equal(i_got, i_ref)
    assert _bit_equal(w_got, w_ref)

    w_ref_p = torch.empty((M, 10), device="cuda", dtype=torch.float32)
    i_ref_p = torch.empty((M, 10), device="cuda", dtype=torch.int32)
    common_routing._ordered_topk_triton_kernel[(M,)](
        x, w_ref_p, i_ref_p, x.stride(0), E=512, K=10, is_padding_ptr=is_pad, num_warps=8, num_stages=1
    )
    w_p, i_p = common_routing.ordered_topk(x, 10, is_padding=is_pad)
    assert _bit_equal(i_p, i_ref_p)
    assert _bit_equal(w_p, w_ref_p)


@pytest.mark.full
@pytest.mark.sm100
@pytest.mark.gate1
@pytest.mark.parametrize("scale_dtype", (torch.bfloat16, torch.float32))
@pytest.mark.parametrize("M", (0, *_TEST_LENGTHS))
def test_sm100_gemma4_routing_0ulp(M: int, scale_dtype: torch.dtype):
    if not torch.cuda.is_available() or not is_sm100():
        pytest.skip("SM100 CUDA required")
    g = torch.Generator(device="cuda").manual_seed(3000 + M)
    x = torch.randn((M, 128), generator=g, device="cuda", dtype=torch.float32)
    sc = (1.0 + 0.1 * torch.randn((128,), generator=g, device="cuda", dtype=torch.float32)).to(scale_dtype)
    if M >= 16:
        x[0, :] = 0.0
        x[1, :] = -0.0
        x[1, 77] = 0.0
        x[2, :] = -0.0
        x[2, 10:20] = 0.0
        x[3, :] = -0.0
        x[3, 10:15] = 0.0
        x[3, 100] = 1.0
        # Intra-top-8 1-ULP mantissa collision
        base_bits = torch.tensor(5.0, dtype=torch.float32).view(torch.int32).item()
        x[4, :] = -10.0
        for j in range(8):
            x[4, 100 - j] = torch.tensor(base_bits + j, dtype=torch.int32).view(torch.float32).item()
        # Rank 8/9 boundary 1-ULP mantissa collision (triggers exact s64 fallback)
        x[5, :] = -10.0
        for j in range(12):
            x[5, 120 - j] = torch.tensor(base_bits + j, dtype=torch.int32).view(torch.float32).item()
        x[6, 5:45] = 1.25
        x[7, :] = -float("inf")
        x[8, 5] = float("inf")
        x[8, 99] = float("inf")

    w_got, i_got = gemma4_routing.gemma4_26b_a4b_routing_forward(x, sc)
    if M == 0:
        assert w_got.shape == (0, 8) and i_got.shape == (0, 8)
        return

    w_ref = torch.empty((M, 8), device="cuda", dtype=torch.float32)
    i_ref = torch.empty((M, 8), device="cuda", dtype=torch.int32)
    gemma4_routing._gemma4_routing_kernel[(M,)](
        x, sc, w_ref, i_ref, 128, 8, 128, num_warps=1
    )
    assert _bit_equal(i_got, i_ref)
    assert _bit_equal(w_got, w_ref)


@pytest.mark.full
@pytest.mark.sm100
@pytest.mark.gate1
def test_sm100_routing_cuda_graph_changed_input_0ulp():
    if not torch.cuda.is_available() or not is_sm100():
        pytest.skip("SM100 CUDA required")
    M = 1025

    # 1. Qwen3.5 topk + route CUDA Graph changed-input check
    x35 = torch.randn((M, 256), device="cuda", dtype=torch.bfloat16)
    x35_alt = torch.randn((M, 256), device="cuda", dtype=torch.bfloat16)
    exp35 = torch.empty((M, 256), device="cuda", dtype=torch.float32)
    w35 = torch.empty((M, 8), device="cuda", dtype=torch.float32)
    i35 = torch.empty((M, 8), device="cuda", dtype=torch.int32)
    common_routing._ordered_topk_kernel[(M,)](
        x35, w35, i35, x35.stride(0), E=256, K=8, expanded_logits_ptr=exp35, num_warps=8, num_stages=1
    )
    g35 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g35):
        common_routing._ordered_topk_kernel[(M,)](
            x35, w35, i35, x35.stride(0), E=256, K=8, expanded_logits_ptr=exp35, num_warps=8, num_stages=1
        )
    x35.copy_(x35_alt)
    g35.replay()
    w35_e, i35_e = common_routing.ordered_topk(x35_alt, 8)
    assert _bit_equal(i35, i35_e) and _bit_equal(w35, w35_e) and _bit_equal(exp35, x35_alt.float())

    # 2. Qwen3.8 ordered_topk with is_padding CUDA Graph changed-input check
    x38 = torch.randn((M, 512), device="cuda", dtype=torch.bfloat16)
    x38_alt = torch.randn((M, 512), device="cuda", dtype=torch.bfloat16)
    pad38 = torch.zeros((M,), device="cuda", dtype=torch.bool)
    pad38_alt = torch.zeros((M,), device="cuda", dtype=torch.bool)
    pad38_alt[3] = True
    w38, i38 = common_routing.ordered_topk(x38, 10, is_padding=pad38)
    g38 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g38):
        w38_g, i38_g = common_routing.ordered_topk(x38, 10, is_padding=pad38)
    x38.copy_(x38_alt)
    pad38.copy_(pad38_alt)
    g38.replay()
    w38_e, i38_e = common_routing.ordered_topk(x38_alt, 10, is_padding=pad38_alt)
    assert _bit_equal(i38_g, i38_e) and _bit_equal(w38_g, w38_e)

    # 3. Gemma 4 routing CUDA Graph changed-input check
    xg4 = torch.randn((M, 128), device="cuda", dtype=torch.float32)
    xg4_alt = torch.randn((M, 128), device="cuda", dtype=torch.float32)
    sc = (1.0 + 0.1 * torch.randn((128,), device="cuda", dtype=torch.float32)).to(torch.bfloat16)
    gemma4_routing.gemma4_26b_a4b_routing_forward(xg4, sc)
    gg4 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gg4):
        wg4_g, ig4_g = gemma4_routing.gemma4_26b_a4b_routing_forward(xg4, sc)
    xg4.copy_(xg4_alt)
    gg4.replay()
    wg4_e, ig4_e = gemma4_routing.gemma4_26b_a4b_routing_forward(xg4_alt, sc)
    assert _bit_equal(ig4_g, ig4_e) and _bit_equal(wg4_g, wg4_e)


@pytest.mark.full
@pytest.mark.sm100
@pytest.mark.gate1
def test_sm100_routing_forbids_triton_fallback_across_plus1_lengths(monkeypatch):
    if not torch.cuda.is_available() or not is_sm100():
        pytest.skip("SM100 CUDA required")

    class _ForbidTriton:
        def __getitem__(self, _grid):
            raise AssertionError("Triton fallback must not execute on SM100")

    monkeypatch.setattr(common_routing, "_ordered_topk_triton_kernel", _ForbidTriton())
    monkeypatch.setattr(common_routing._ordered_topk_kernel, "_triton_kernel", _ForbidTriton())
    monkeypatch.setattr(gemma4_routing, "_gemma4_routing_kernel", _ForbidTriton())

    sc = torch.ones((128,), device="cuda", dtype=torch.bfloat16)
    for M in (1, 8, 128, 193, 513, 1025, 8193, 16385, 35818, 35841):
        x35 = torch.randn((M, 256), device="cuda", dtype=torch.bfloat16)
        common_routing.ordered_topk(x35, 8)
        w35 = torch.empty((M, 8), device="cuda", dtype=torch.float32)
        i35 = torch.empty((M, 8), device="cuda", dtype=torch.int32)
        e35 = torch.empty((M, 256), device="cuda", dtype=torch.float32)
        common_routing._ordered_topk_kernel[(M,)](
            x35, w35, i35, x35.stride(0), E=256, K=8, expanded_logits_ptr=e35, num_warps=8, num_stages=1
        )
        x38 = torch.randn((M, 512), device="cuda", dtype=torch.bfloat16)
        common_routing.ordered_topk(x38, 10)
        xg4 = torch.randn((M, 128), device="cuda", dtype=torch.float32)
        gemma4_routing.gemma4_26b_a4b_routing_forward(xg4, sc)


@pytest.mark.full
@pytest.mark.sm100
@pytest.mark.gate1
def test_sm100_routing_strided_and_unaligned_logits_0ulp_and_fallback() -> None:
    if not torch.cuda.is_available() or not is_sm100():
        pytest.skip("SM100 CUDA required")

    M = 193
    for E, K in ((256, 8), (512, 10)):
        backing = torch.randn((M, E + 64), device="cuda", dtype=torch.bfloat16)
        x_strided = backing[:, :E]
        x_unaligned = torch.empty((M * E + 1,), device="cuda", dtype=torch.bfloat16)[1:].view(M, E)
        x_unaligned.copy_(x_strided)
        assert not x_strided.is_contiguous() and x_strided.stride(0) == E + 64
        assert x_unaligned.is_contiguous() and x_unaligned.data_ptr() % 16 != 0

        # ordered_topk rejects non-contiguous inputs fail-closed.
        with pytest.raises(ValueError, match="unsupported invariant MoE logits"):
            common_routing.ordered_topk(x_strided, K)

        w_ref, i_ref = common_routing.ordered_topk(x_strided.contiguous(), K)
        for x_var in (x_strided, x_unaligned):
            w_got = torch.empty((M, K), device="cuda", dtype=torch.float32)
            i_got = torch.empty((M, K), device="cuda", dtype=torch.int32)
            assert not sm100_routing.can_use_sm100_ordered_topk(
                x_var, w_got, i_got, x_var.stride(0), E, K,
            )
            common_routing._ordered_topk_kernel[(M,)](
                x_var, w_got, i_got, x_var.stride(0), E=E, K=K, num_warps=8, num_stages=1,
            )
            assert _bit_equal(i_got, i_ref)
            assert _bit_equal(w_got, w_ref)

    # Gemma 4 routing accepts strided and contiguous-unaligned logits/scales (falling back to Triton on unaligned ptr).
    xg_wide = torch.randn((M, 192), device="cuda", dtype=torch.float32)
    xg_strided = xg_wide[:, :128]
    xg_unaligned = torch.empty((M * 128 + 1,), device="cuda", dtype=torch.float32)[1:].view(M, 128)
    xg_unaligned.copy_(xg_strided)
    sc = (1.0 + 0.1 * torch.randn((128,), device="cuda", dtype=torch.float32)).bfloat16()
    sc_unaligned = torch.empty((129,), device="cuda", dtype=torch.bfloat16)[1:]
    sc_unaligned.copy_(sc)
    assert xg_unaligned.is_contiguous() and xg_unaligned.data_ptr() % 16 != 0
    assert sc_unaligned.is_contiguous() and sc_unaligned.data_ptr() % 16 != 0

    wg_ref, ig_ref = gemma4_routing.gemma4_26b_a4b_routing_forward(xg_strided.contiguous(), sc)
    for xg_var, sc_var in ((xg_strided, sc), (xg_unaligned, sc), (xg_strided.contiguous(), sc_unaligned)):
        wg_got, ig_got = gemma4_routing.gemma4_26b_a4b_routing_forward(xg_var, sc_var)
        assert _bit_equal(ig_got, ig_ref)
        assert _bit_equal(wg_got, wg_ref)

