# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""Selected VJP signed zeros, native atomic FTZ, strides and higher-order path."""
import pytest
import torch
from invariant_kernel.kernels.common.logprob.selected_backward import selected_logprob_first_order_vjp
from invariant_kernel.integrations.transformers.qwen3_5.invariant_logprob import _InvariantSelectedLogprobs


from _shared.numerics import assert_zero_ulp as same_bytes

@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("kind", ["normal", "zero", "subnormal", "strided", "broadcast"])
def test_private_buffer_matches_native_scatter(dtype, kind):
    torch.manual_seed(133)
    x = torch.randn(17, 248320, device="cuda", dtype=dtype)
    x[:, 248077:] = -float("inf")
    labels = torch.randint(248077, (34,), device="cuda")[::2]
    grad = torch.randn(34, device="cuda")[::2]
    if kind == "zero":
        grad.zero_(); grad[::2] = -0.
    elif kind == "subnormal":
        grad.fill_(1.e-38); grad[::2].neg_()
    elif kind == "broadcast":
        grad = torch.tensor(0.5, device="cuda").expand(17)
    if kind != "strided":
        labels = labels.contiguous()
    probabilities = torch.softmax(x.float(), dim=-1)
    expected = -probabilities * grad[:, None]
    expected.scatter_add_(1, labels[:, None], grad[:, None])
    saved_labels, saved_grad = labels.clone(), grad.clone()
    actual = selected_logprob_first_order_vjp(probabilities, labels, grad, dtype)
    same_bytes(actual, expected.to(dtype))
    same_bytes(labels, saved_labels)
    same_bytes(grad, saved_grad)
    if dtype == torch.float32:
        assert actual.data_ptr() == probabilities.data_ptr()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_adapter_retains_native_higher_order(dtype):
    torch.manual_seed(51)
    x = torch.randn(3, 248320, device="cuda", dtype=dtype, requires_grad=True)
    labels = torch.tensor([0, 124160, 248319], device="cuda")
    grad = torch.randn(3, device="cuda", requires_grad=True)
    probe = torch.randn_like(x)
    output = _InvariantSelectedLogprobs.apply(x, labels)
    dx, = torch.autograd.grad(output, x, grad, create_graph=True)
    p = torch.softmax(x.float(), dim=-1)
    native = -p * grad[:, None]
    native.scatter_add_(1, labels[:, None], grad[:, None])
    native = native.to(dtype)
    same_bytes(dx, native)
    actual = torch.autograd.grad(dx, (x, grad), probe)
    expected = torch.autograd.grad(native, (x, grad), probe)
    for left, right in zip(actual, expected):
        same_bytes(left, right)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_compiled_adapter_preserves_compiled_native_control(dtype):
    from invariant_kernel.kernels.qwen35.log_softmax import qwen35_selected_logprobs

    class NativeControl(torch.autograd.Function):
        @staticmethod
        def forward(ctx, logits, labels):
            ctx.save_for_backward(logits, labels)
            return qwen35_selected_logprobs(logits.detach(), labels)

        @staticmethod
        def backward(ctx, gradient):
            logits, labels = ctx.saved_tensors
            value = -torch.softmax(logits.float(), -1) * gradient[:, None]
            value.scatter_add_(1, labels[:, None], gradient[:, None])
            return value.to(logits.dtype), None

    torch.manual_seed(930)
    x = torch.randn(3, 248320, device="cuda", dtype=dtype, requires_grad=True)
    labels = torch.tensor([0, 123, 248319], device="cuda")
    gradient = torch.randn(3, device="cuda")
    parent = torch.compile(NativeControl.apply, fullgraph=True)
    candidate = torch.compile(_InvariantSelectedLogprobs.apply, fullgraph=True)
    for _ in range(2):
        expected = parent(x, labels)
        actual = candidate(x, labels)
        expected_dx, = torch.autograd.grad(expected, x, gradient)
        actual_dx, = torch.autograd.grad(actual, x, gradient)
        same_bytes(actual, expected)
        same_bytes(actual_dx, expected_dx)
        with torch.no_grad():
            x.mul_(-.5)
            labels.add_(7).remainder_(248320)
            gradient.neg_()


def test_rejects_non_cuda_probabilities():
    with pytest.raises(ValueError, match="CUDA FP32"):
        selected_logprob_first_order_vjp(torch.empty(1, 248320), torch.zeros(1, dtype=torch.long),
                                       torch.ones(1), torch.float32)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_fast_online_vjp_matches_reference_and_supports_inplace_and_mask(dtype):
    from invariant_kernel.kernels.common.logprob.softmax_backward import (
        selected_logprob_logits_vjp,
        selected_logprob_logits_vjp_fast,
    )

    torch.manual_seed(2026)
    x = torch.randn(17, 248320, device="cuda", dtype=dtype)
    x[:, 248077:] = -float("inf")
    labels = torch.randint(0, 248077, (17,), device="cuda", dtype=torch.int64)
    grad = torch.randn(17, device="cuda", dtype=torch.float32)

    ref = selected_logprob_logits_vjp(x, labels, grad)
    ws = {}
    out_oop = selected_logprob_logits_vjp_fast(x, labels, grad, workspace=ws)
    x_ip = x.clone()
    out_ip = selected_logprob_logits_vjp_fast(x_ip, labels, grad, out=x_ip, workspace=ws)

    assert out_ip.data_ptr() == x_ip.data_ptr()
    assert torch.isfinite(out_oop).all() and torch.isfinite(out_ip).all()
    assert torch.count_nonzero(out_oop[:, 248077:]) == 0
    assert torch.equal(out_oop.view(torch.uint8), out_ip.view(torch.uint8))
    cos = torch.nn.functional.cosine_similarity(
        out_oop.float().flatten(), ref.float().flatten(), dim=0
    ).item()
    assert cos > 0.99999, f"fast VJP cosine={cos}"


_HAS_SM100 = torch.cuda.is_available() and torch.cuda.get_device_capability() in ((10, 0), (10, 3))


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.skipif(not _HAS_SM100, reason="CUDA required")
def test_qwen38_fused_selected_head_0ulp_gate2_and_cuda_graph() -> None:
    from invariant_kernel.integrations.transformers.qwen3_8.chunked_output import (
        qwen38_fused_selected_head_backward,
        qwen38_fused_selected_head_forward,
    )
    from invariant_kernel.kernels.common.logprob.sm100_selected import (
        _sm100_selected_logprob_kernel,
    )
    from invariant_kernel.kernels.common.logprob.softmax_backward import (
        selected_logprob_logits_vjp,
        selected_logprob_logits_vjp_fast,
    )
    from invariant_kernel.kernels.common.training_vision import matmul_persistent
    from invariant_kernel.kernels.qwen35.log_softmax import qwen35_selected_logprobs

    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(380248)
    w = (
        torch.randn((248_320, 2560), device=device, generator=gen, dtype=torch.float32)
        * (2560 ** -0.5)
    ).bfloat16().contiguous()

    # 1. Exact 0-ULP forward across small, aligned, +1, and large-M chunked shapes (incl. Q35 split check).
    for rows in (1, 8, 128, 1024, 1025, 2048, 4096):
        x = (
            torch.randn((rows, 2560), device=device, generator=gen, dtype=torch.float32) * 0.5
        ).bfloat16().contiguous()
        labels = torch.randint(0, 248_320, (rows,), device=device, generator=gen, dtype=torch.int64)
        lp_fused = qwen38_fused_selected_head_forward(x, w, labels, chunk_size=1024)

        lp_ref = torch.empty((rows,), device=device, dtype=torch.float32)
        for s in range(0, rows, 1024):
            e = min(rows, s + 1024)
            logits_ref = matmul_persistent(x[s:e], w.t(), block_k=128)
            ids_2d = labels[s:e].reshape(-1, 1).contiguous()
            out_2d = torch.empty((e - s, 1), device=device, dtype=torch.float32)
            _sm100_selected_logprob_kernel[(e - s,)](
                out_2d,
                logits_ref,
                logits_ref.stride(0),
                ids_2d,
                1,
                248_320,
                BLOCK_SIZE=1024,
                TOPK_BLOCK_SIZE=1,
                MAX_CONTIGUOUS_4=False,
                SCALAR_TOPK=False,
                num_warps=4,
            )
            lp_ref[s:e] = out_2d[:, 0]
            if rows in (8, 128, 1025):
                lp_q35_fast = qwen35_selected_logprobs(logits_ref, labels[s:e])
                lp_q35_ref = torch.empty((e - s,), device=device, dtype=torch.float32)
                _sm100_selected_logprob_kernel[(e - s,)](
                    lp_q35_ref,
                    logits_ref,
                    logits_ref.stride(0),
                    labels[s:e].contiguous(),
                    1,
                    248_320,
                    BLOCK_SIZE=1024,
                    TOPK_BLOCK_SIZE=1,
                    MAX_CONTIGUOUS_4=True,
                    SCALAR_TOPK=True,
                    num_warps=4,
                )
                assert torch.equal(lp_q35_fast.view(torch.uint32), lp_q35_ref.view(torch.uint32))
        assert torch.equal(lp_fused.view(torch.uint32), lp_ref.view(torch.uint32)), (
            f"0-ULP mismatch at rows={rows}"
        )

    # 2. Gate 2 backward parity (cos > 0.9995) including -inf vocabulary mask and in-place VJP.
    for rows in (1, 128, 1024, 1025):
        x = (
            torch.randn((rows, 2560), device=device, generator=gen, dtype=torch.float32) * 0.5
        ).bfloat16().contiguous()
        labels = torch.randint(0, 248_000, (rows,), device=device, generator=gen, dtype=torch.int64)
        dlp = torch.randn((rows,), device=device, generator=gen, dtype=torch.float32)
        mask = torch.zeros((248_320,), device=device, dtype=torch.bool)
        mask[248_077:] = True

        dx, dw = qwen38_fused_selected_head_backward(
            x, w, labels, dlp, chunk_size=1024, vocabulary_mask=mask
        )
        assert dx is not None and dw is not None
        assert torch.isfinite(dx).all() and torch.isfinite(dw).all()
        assert torch.count_nonzero(dw[mask]) == 0

        logits_ref = matmul_persistent(x, w.t(), block_k=128).masked_fill(mask, float("-inf"))
        dz_ref = selected_logprob_logits_vjp(logits_ref, labels, dlp)
        dx_ref = torch.mm(dz_ref, w)
        dw_ref = torch.addmm(
            torch.zeros((248_320, 2560), device=device, dtype=torch.float32),
            dz_ref.t(),
            x,
            out_dtype=torch.float32,
        )
        cos_dx = torch.nn.functional.cosine_similarity(
            dx.float().flatten(), dx_ref.float().flatten(), dim=0
        ).item()
        cos_dw = torch.nn.functional.cosine_similarity(
            dw.float().flatten(), dw_ref.float().flatten(), dim=0
        ).item()
        assert cos_dx > 0.9999, f"dx cos={cos_dx} at rows={rows}"
        assert cos_dw > 0.9999, f"dw cos={cos_dw} at rows={rows}"

        logits_ip = logits_ref.clone()
        dz_ip = selected_logprob_logits_vjp_fast(logits_ip, labels, dlp, out=logits_ip)
        assert dz_ip.data_ptr() == logits_ip.data_ptr()
        cos_dz = torch.nn.functional.cosine_similarity(
            dz_ip.float().flatten(), dz_ref.float().flatten(), dim=0
        ).item()
        assert cos_dz > 0.9999

    # 3. Changed-input CUDA Graph replay for aligned (1024 -> fused RowMax) and +1 (1025 -> DeepGEMM).
    for rows in (1024, 1025):
        x_s = (
            torch.randn((rows, 2560), device=device, generator=gen, dtype=torch.float32) * 0.5
        ).bfloat16().contiguous()
        y_s = torch.randint(0, 248_320, (rows,), device=device, generator=gen, dtype=torch.int64)
        g_s = torch.randn((rows,), device=device, generator=gen, dtype=torch.float32)
        _ = qwen38_fused_selected_head_forward(x_s, w, y_s, chunk_size=1024)
        _ = qwen38_fused_selected_head_backward(x_s, w, y_s, g_s, chunk_size=1024)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            lp_g = qwen38_fused_selected_head_forward(x_s, w, y_s, chunk_size=1024)
            dx_g, dw_g = qwen38_fused_selected_head_backward(x_s, w, y_s, g_s, chunk_size=1024)

        x_s.copy_(
            (torch.randn((rows, 2560), device=device, generator=gen, dtype=torch.float32) * 0.5).bfloat16()
        )
        y_s.copy_(torch.randint(0, 248_320, (rows,), device=device, generator=gen, dtype=torch.int64))
        g_s.copy_(torch.randn((rows,), device=device, generator=gen, dtype=torch.float32))
        graph.replay()
        torch.cuda.synchronize()

        lp_eager = qwen38_fused_selected_head_forward(x_s, w, y_s, chunk_size=1024)
        dx_eager, dw_eager = qwen38_fused_selected_head_backward(x_s, w, y_s, g_s, chunk_size=1024)
        assert torch.equal(lp_g.view(torch.uint32), lp_eager.view(torch.uint32))
        assert torch.equal(dx_g.view(torch.uint16), dx_eager.view(torch.uint16))
        assert torch.nn.functional.cosine_similarity(dw_g.flatten(), dw_eager.flatten(), dim=0).item() > 0.99999
