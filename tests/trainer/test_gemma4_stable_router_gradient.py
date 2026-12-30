# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Semantic/state CPU contracts and SM100 GPU 0-ULP/parity/CUDA-Graph tests for Gemma 4 router."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from invariant_kernel.integrations.transformers.gemma4.invariant_router import _InvariantRouteWeights
from invariant_kernel.integrations.transformers.gemma4.stable_router_gradient import _StableInvariantRouteWeights

_HAS_SM100 = torch.cuda.is_available() and torch.cuda.get_device_capability() in ((10, 0), (10, 3))
_REQUIRE_SM100 = pytest.mark.skipif(not _HAS_SM100, reason="SM100/B200 CUDA required")


from _shared.numerics import cosine_f64 as _cosine_f64

@pytest.mark.parametrize("tokens", [0, 1, 17, 129, 1031])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_forward_logits_gradient_and_scale_rounding_contract(tokens, dtype):
    generator = torch.Generator().manual_seed(1510)
    logits = torch.randn((tokens, 128), generator=generator).requires_grad_()
    scale = torch.nn.Parameter(torch.randn(128, generator=generator).to(dtype))
    upstream = torch.randn((tokens, 8), generator=generator)
    before = (id(scale), scale.data_ptr(), scale.detach().clone())
    old, old_ids = _InvariantRouteWeights.apply(logits, scale, True)
    old_dx, _ = torch.autograd.grad(old, (logits, scale), upstream)
    new, ids = _StableInvariantRouteWeights.apply(logits, scale, True)
    dx, dscale = torch.autograd.grad(new, (logits, scale), upstream)
    assert torch.equal(old.view(torch.uint8), new.view(torch.uint8))
    assert torch.equal(old_ids, ids)
    assert torch.equal(old_dx, dx)
    probability = torch.softmax(logits.detach().gather(1, ids.long()), -1)
    operands = (upstream * probability).to(dtype)
    reference = torch.zeros(128, dtype=torch.float64)
    for expert in range(128):
        reference[expert] = operands[ids == expert].double().sum()
    assert torch.equal(dscale, reference.to(dtype))
    assert (id(scale), scale.data_ptr()) == before[:2]
    assert torch.equal(scale, before[2])


def test_missing_route_weight_gradient_is_absent():
    ctx = SimpleNamespace(
        saved_tensors=(torch.empty(0, 128), torch.ones(128), torch.empty(0, 8, dtype=torch.int32))
    )
    assert _StableInvariantRouteWeights.backward(ctx, None, None) == (None, None, None)


def _reference_router_backward_f64(
    logits: torch.Tensor,
    scale: torch.Tensor,
    ids: torch.Tensor,
    grad_weights: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    ids_long = ids.long()
    selected_logits = logits.gather(1, ids_long)
    selected_prob = torch.softmax(selected_logits, dim=-1)
    selected_scales = scale[ids_long].float()
    gwp = grad_weights.float() * selected_scales
    corr = (gwp * selected_prob).sum(dim=-1, keepdim=True)
    grad_selected = selected_prob * (gwp - corr)
    grad_logits = torch.zeros_like(logits)
    grad_logits.scatter_add_(1, ids_long, grad_selected)
    operands = (grad_weights.float() * selected_prob).to(scale.dtype)
    grad_scale = torch.zeros((scale.numel(),), device=scale.device, dtype=torch.float64)
    grad_scale.scatter_add_(0, ids_long.reshape(-1), operands.reshape(-1).double())
    return grad_logits, grad_scale.to(scale.dtype)


@pytest.mark.full
@pytest.mark.gpu
@pytest.mark.sm100
@_REQUIRE_SM100
@pytest.mark.parametrize(
    "m_rows",
    [0, 1, 8, 128, 193, 256, 257, 1024, 1025, 4096, 4736, 4737, 8192, 8193, 9472, 9473, 16384, 16385, 32768],
)
def test_sm100_router_projection_0ulp_vs_llbf16(m_rows: int) -> None:
    from invariant_kernel.kernels.gemma4.moe.router_projection import (
        GEMMA4_26B_ROUTER_HIDDEN_SIZE,
        GEMMA4_26B_ROUTER_NUM_EXPERTS,
        _compile_router_projection,
        gemma4_26b_a4b_router_projection_forward,
    )

    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(5100 + m_rows)
    x = torch.randn((m_rows, GEMMA4_26B_ROUTER_HIDDEN_SIZE), device=device, generator=gen, dtype=torch.bfloat16)
    w = (
        torch.randn(
            (GEMMA4_26B_ROUTER_NUM_EXPERTS, GEMMA4_26B_ROUTER_HIDDEN_SIZE),
            device=device,
            generator=gen,
            dtype=torch.float32,
        )
        * (GEMMA4_26B_ROUTER_HIDDEN_SIZE ** -0.5)
    ).bfloat16()

    out = gemma4_26b_a4b_router_projection_forward(x, w)
    assert out.shape == (m_rows, GEMMA4_26B_ROUTER_NUM_EXPERTS) and out.dtype is torch.float32
    if m_rows == 0:
        return
    ref = torch.empty_like(out)
    _compile_router_projection()(x, w, ref, 1.0)
    torch.cuda.synchronize()
    assert torch.equal(out.view(torch.uint32), ref.view(torch.uint32)), f"0-ULP mismatch at M={m_rows}"


@pytest.mark.full
@pytest.mark.gpu
@pytest.mark.sm100
@_REQUIRE_SM100
def test_sm100_router_projection_large_m_and_cuda_graph_0ulp() -> None:
    from invariant_kernel.kernels.gemma4.moe.router_projection import (
        GEMMA4_26B_ROUTER_HIDDEN_SIZE,
        GEMMA4_26B_ROUTER_NUM_EXPERTS,
        _compile_router_projection,
        gemma4_26b_a4b_router_projection_forward,
    )

    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(5200)
    w = (
        torch.randn(
            (GEMMA4_26B_ROUTER_NUM_EXPERTS, GEMMA4_26B_ROUTER_HIDDEN_SIZE),
            device=device,
            generator=gen,
            dtype=torch.float32,
        )
        * (GEMMA4_26B_ROUTER_HIDDEN_SIZE ** -0.5)
    ).bfloat16()

    # Large-M int64 addressing check at 262144 and 327680
    for m_big in (262144, 327680):
        x_big = torch.randn((m_big, GEMMA4_26B_ROUTER_HIDDEN_SIZE), device=device, generator=gen, dtype=torch.bfloat16)
        out_big = gemma4_26b_a4b_router_projection_forward(x_big, w)
        ref_tail = torch.empty((128, GEMMA4_26B_ROUTER_NUM_EXPERTS), device=device, dtype=torch.float32)
        _compile_router_projection()(x_big[-128:].contiguous(), w, ref_tail, 1.0)
        torch.cuda.synchronize()
        assert torch.isfinite(out_big).all()
        assert torch.equal(out_big[-128:].view(torch.uint32), ref_tail.view(torch.uint32))
        del x_big, out_big

    # Changed-input CUDA Graph 0-ULP across all 4 dispatch tiers
    for m_rows in (128, 1025, 8192, 8193, 16385):
        x_buf = torch.randn((m_rows, GEMMA4_26B_ROUTER_HIDDEN_SIZE), device=device, generator=gen, dtype=torch.bfloat16)
        # Warmup on capture stream
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            _ = gemma4_26b_a4b_router_projection_forward(x_buf, w)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            y_graph = gemma4_26b_a4b_router_projection_forward(x_buf, w)

        x_new = torch.randn((m_rows, GEMMA4_26B_ROUTER_HIDDEN_SIZE), device=device, generator=gen, dtype=torch.bfloat16)
        x_buf.copy_(x_new)
        graph.replay()
        y_eager = gemma4_26b_a4b_router_projection_forward(x_new, w)
        torch.cuda.synchronize()
        assert torch.equal(y_graph.view(torch.uint32), y_eager.view(torch.uint32)), f"Graph 0-ULP fail M={m_rows}"


@pytest.mark.full
@pytest.mark.gpu
@pytest.mark.sm100
@_REQUIRE_SM100
@pytest.mark.parametrize("scale_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    "m_rows",
    [0, 1, 8, 64, 65, 128, 193, 1024, 1025, 4096, 8192, 8193, 32768],
)
def test_sm100_router_backward_parity_and_determinism(m_rows: int, scale_dtype: torch.dtype) -> None:
    from invariant_kernel.kernels.gemma4.moe.routing import gemma4_26b_a4b_routing_forward

    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(6100 + m_rows)
    logits = torch.randn((m_rows, 128), device=device, generator=gen, dtype=torch.float32)
    scale = (1.0 + 0.1 * torch.randn((128,), device=device, generator=gen, dtype=torch.float32)).to(scale_dtype)
    if m_rows > 0:
        _, ids = gemma4_26b_a4b_routing_forward(logits, scale)
    else:
        ids = torch.empty((0, 8), device=device, dtype=torch.int32)
    gw = torch.randn((m_rows, 8), device=device, generator=gen, dtype=torch.float32)

    ctx = SimpleNamespace(saved_tensors=(logits, scale, ids))
    gl1, gs1, _ = _StableInvariantRouteWeights.backward(ctx, gw, None)
    gl2, gs2, _ = _StableInvariantRouteWeights.backward(ctx, gw, None)
    torch.cuda.synchronize()

    assert gl1.shape == (m_rows, 128) and gl1.dtype is torch.float32
    assert gs1.shape == (128,) and gs1.dtype is scale_dtype
    assert torch.equal(gl1.view(torch.uint32), gl2.view(torch.uint32))
    assert torch.equal(gs1.view(torch.uint8), gs2.view(torch.uint8))

    if m_rows == 0:
        assert torch.count_nonzero(gs1).item() == 0
        return

    gl_ref, gs_ref = _reference_router_backward_f64(logits, scale, ids, gw)
    assert (gl1 - gl_ref).abs().mean().item() < 1e-6
    assert _cosine_f64(gl1, gl_ref) > 0.999999
    assert (gs1.float() - gs_ref.float()).abs().mean().item() < 1e-3
    assert _cosine_f64(gs1, gs_ref) > 0.999999


@pytest.mark.full
@pytest.mark.gpu
@pytest.mark.sm100
@_REQUIRE_SM100
def test_sm100_router_backward_large_m_duplicates_dtypes_and_cuda_graph() -> None:
    from invariant_kernel.kernels.gemma4.moe.router_gradient import (
        gemma4_stable_router_backward,
        stable_router_scale_gradient,
    )
    from invariant_kernel.kernels.gemma4.moe.routing import gemma4_26b_a4b_routing_forward

    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(6200)

    # 1. Large-M int64 addressing check at 262144 and 327680
    for m_big in (262144, 327680):
        logits = torch.randn((m_big, 128), device=device, generator=gen, dtype=torch.float32)
        scale = (1.0 + 0.1 * torch.randn((128,), device=device, generator=gen, dtype=torch.float32)).bfloat16()
        _, ids = gemma4_26b_a4b_routing_forward(logits, scale)
        gw = torch.randn((m_big, 8), device=device, generator=gen, dtype=torch.float32)
        gl, gs = gemma4_stable_router_backward(logits, scale, ids, gw)
        gl_ref, gs_ref = _reference_router_backward_f64(logits, scale, ids, gw)
        torch.cuda.synchronize()
        assert torch.isfinite(gl).all() and torch.isfinite(gs).all()
        assert _cosine_f64(gl, gl_ref) > 0.999999
        assert _cosine_f64(gs, gs_ref) > 0.999999
        del logits, ids, gw, gl, gs, gl_ref, gs_ref

    # 2. Duplicate expert IDs + int64 ids + bf16 grad_weights
    logits_dup = torch.randn((37, 128), device=device, generator=gen, dtype=torch.float32)
    scale_dup = (1.0 + 0.1 * torch.randn((128,), device=device, generator=gen, dtype=torch.float32)).bfloat16()
    ids_dup = torch.randint(0, 4, (37, 8), device=device, generator=gen, dtype=torch.int64)
    gw_dup = torch.randn((37, 8), device=device, generator=gen, dtype=torch.bfloat16)
    gl_d, gs_d = gemma4_stable_router_backward(logits_dup, scale_dup, ids_dup, gw_dup)
    gl_dr, gs_dr = _reference_router_backward_f64(logits_dup, scale_dup, ids_dup, gw_dup)
    torch.cuda.synchronize()
    assert (gl_d - gl_dr).abs().max().item() < 1e-5
    assert _cosine_f64(gl_d, gl_dr) > 0.999999
    assert _cosine_f64(gs_d, gs_dr) > 0.999999

    # 3. Standalone Triton stable_router_scale_gradient int64 sanity check
    src = torch.randn((1025, 8), device=device, generator=gen, dtype=torch.bfloat16)
    eids = torch.randint(0, 128, (1025, 8), device=device, generator=gen, dtype=torch.int32)
    out_triton = stable_router_scale_gradient(src, eids, 128)
    ref_triton = torch.zeros(128, device=device, dtype=torch.float64)
    ref_triton.scatter_add_(0, eids.long().reshape(-1), src.reshape(-1).double())
    assert torch.equal(out_triton.view(torch.uint16), ref_triton.to(torch.bfloat16).view(torch.uint16))

    # 4. Changed-input CUDA Graph 0-ULP determinism (single-CTA and multi-CTA + PDL)
    for m_rows in (17, 1024, 1025, 8192, 8193):
        logits_buf = torch.randn((m_rows, 128), device=device, generator=gen, dtype=torch.float32)
        scale_buf = (1.0 + 0.1 * torch.randn((128,), device=device, generator=gen, dtype=torch.float32)).bfloat16()
        _, ids_buf = gemma4_26b_a4b_routing_forward(logits_buf, scale_buf)
        gw_buf = torch.randn((m_rows, 8), device=device, generator=gen, dtype=torch.float32)
        ctx_g = SimpleNamespace(saved_tensors=(logits_buf, scale_buf, ids_buf))

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            _ = _StableInvariantRouteWeights.backward(ctx_g, gw_buf, None)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            gl_g, gs_g, _ = _StableInvariantRouteWeights.backward(ctx_g, gw_buf, None)

        logits_new = torch.randn((m_rows, 128), device=device, generator=gen, dtype=torch.float32)
        scale_new = (1.0 + 0.1 * torch.randn((128,), device=device, generator=gen, dtype=torch.float32)).bfloat16()
        _, ids_new = gemma4_26b_a4b_routing_forward(logits_new, scale_new)
        gw_new = torch.randn((m_rows, 8), device=device, generator=gen, dtype=torch.float32)

        logits_buf.copy_(logits_new)
        scale_buf.copy_(scale_new)
        ids_buf.copy_(ids_new)
        gw_buf.copy_(gw_new)
        graph.replay()

        ctx_e = SimpleNamespace(saved_tensors=(logits_new, scale_new, ids_new))
        gl_e, gs_e, _ = _StableInvariantRouteWeights.backward(ctx_e, gw_new, None)
        torch.cuda.synchronize()
        assert torch.equal(gl_g.view(torch.uint32), gl_e.view(torch.uint32)), f"Graph dlogits mismatch M={m_rows}"
        assert torch.equal(gs_g.view(torch.uint16), gs_e.view(torch.uint16)), f"Graph dscale mismatch M={m_rows}"
