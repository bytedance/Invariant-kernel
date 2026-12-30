# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Contract, 0-ULP Gate 1 parity, P-D-F invariance, CUDA Graph, and Gate 2 tests for gemma4_linear."""

from __future__ import annotations

import threading

import pytest
import torch
import torch.nn.functional as F

from invariant_kernel.kernels.gemma4 import linear_sm100 as sm100_backend
from invariant_kernel.kernels.gemma4.linear import (
    GEMMA4_26B_DEEP_GEMM_LINEAR_SHAPES,
    gemma4_26b_a4b_deepgemm_linear_forward,
)


class _ControlledLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(x, w)
        return gemma4_26b_a4b_deepgemm_linear_forward(x, w)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, w = ctx.saved_tensors
        grad_x = torch.mm(grad_out, w)
        grad_w = torch.mm(grad_out.t(), x)
        return grad_x, grad_w


from _shared.refs import deepgemm_nk_ref as _deepgemm_nk_ref

def test_dispatch_table_covers_all_gemma4_shapes_and_sizes() -> None:
    sample_ms = (
        1, 2, 4, 7, 8, 16, 17, 24, 31, 32, 48, 63, 64, 96, 127, 128,
        129, 256, 513, 1024, 2048, 8192, 16384, 32768, 65536, 131072,
        163840, 196608, 262144,
    )
    known_keys = (
        set(sm100_backend._LEAN_SPECS)
        | set(sm100_backend._QUACK_SPECS)
        | {"dg_nk", "dg_mnk"}
    )
    for k, n in GEMMA4_26B_DEEP_GEMM_LINEAR_SHAPES:
        for m in sample_ms:
            key = sm100_backend.select_kernel_key(m, n, k)
            assert key in known_keys, f"Unexpected kernel key {key!r} for m={m}, n={n}, k={k}"


def test_gemma4_linear_validation_errors_preserved() -> None:
    x_cpu = torch.randn((4, 2816), dtype=torch.bfloat16)
    w_cpu = torch.randn((4096, 2816), dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="requires 2D input and weight"):
        gemma4_26b_a4b_deepgemm_linear_forward(x_cpu.unsqueeze(0), w_cpu)
    with pytest.raises(RuntimeError, match="requires BF16 input and weight"):
        gemma4_26b_a4b_deepgemm_linear_forward(x_cpu.float(), w_cpu)
    with pytest.raises(RuntimeError, match="requires CUDA"):
        gemma4_26b_a4b_deepgemm_linear_forward(x_cpu, w_cpu)


@pytest.mark.full
def test_gemma4_linear_zero_ulp_parity_all_shapes_and_distributions() -> None:
    assert torch.cuda.is_available() and torch.cuda.get_device_capability() in ((10, 0), (10, 3))
    torch.manual_seed(2026)

    test_ms = (
        1, 2, 7, 8, 16, 17, 24, 31, 32, 48, 63, 64, 96, 127, 128,
        129, 256, 513, 1024, 2048, 4096, 16384,
    )
    # Representative larger M values verifying >16K prefill buckets within memory bounds.
    extra_large = ((2816, 4096, 32768), (2816, 4096, 65536), (2816, 4096, 262144), (2816, 262144, 32768))

    for k, n in GEMMA4_26B_DEEP_GEMM_LINEAR_SHAPES:
        w_norm = torch.randn((n, k), dtype=torch.bfloat16, device="cuda")
        w_cancel = torch.randn((n, k), dtype=torch.bfloat16, device="cuda") * 16.0
        for m in test_ms:
            x_norm = torch.randn((m, k), dtype=torch.bfloat16, device="cuda")
            ref = _deepgemm_nk_ref(x_norm, w_norm)
            cand = gemma4_26b_a4b_deepgemm_linear_forward(x_norm, w_norm)
            assert torch.equal(cand.view(torch.uint16), ref.view(torch.uint16)), (
                f"0-ULP mismatch (norm) on m={m}, n={n}, k={k}"
            )

        # Adversarial cancellation + powers-of-2 + zeros on representative boundary M values.
        for m in (1, 7, 17, 48, 96, 128, 1024, 2048):
            x_cancel = torch.randn((m, k), dtype=torch.bfloat16, device="cuda") * 16.0
            x_cancel[:, 0::4] += 1024.0
            x_cancel[:, 2::4] -= 1024.0
            ref_c = _deepgemm_nk_ref(x_cancel, w_cancel)
            cand_c = gemma4_26b_a4b_deepgemm_linear_forward(x_cancel, w_cancel)
            assert torch.equal(cand_c.view(torch.uint16), ref_c.view(torch.uint16)), (
                f"0-ULP mismatch (cancel) on m={m}, n={n}, k={k}"
            )

            exps = torch.randint(-12, 5, (m, k), device="cuda", dtype=torch.int32)
            x_pow2 = (2.0 ** exps.float()).to(torch.bfloat16)
            w_pow2 = torch.full((n, k), 0.125, dtype=torch.bfloat16, device="cuda")
            assert torch.equal(
                gemma4_26b_a4b_deepgemm_linear_forward(x_pow2, w_pow2).view(torch.uint16),
                _deepgemm_nk_ref(x_pow2, w_pow2).view(torch.uint16),
            )

            x_zero = torch.zeros((m, k), dtype=torch.bfloat16, device="cuda")
            assert torch.equal(
                gemma4_26b_a4b_deepgemm_linear_forward(x_zero, w_norm).view(torch.uint16),
                torch.zeros((m, n), dtype=torch.bfloat16, device="cuda").view(torch.uint16),
            )

    for k, n, m in extra_large:
        x = torch.randn((m, k), dtype=torch.bfloat16, device="cuda")
        w = torch.randn((n, k), dtype=torch.bfloat16, device="cuda")
        ref = _deepgemm_nk_ref(x, w)
        cand = gemma4_26b_a4b_deepgemm_linear_forward(x, w)
        assert torch.equal(cand.view(torch.uint16), ref.view(torch.uint16))


@pytest.mark.full
def test_gemma4_linear_pdf_slice_and_concat_invariance() -> None:
    assert torch.cuda.is_available() and torch.cuda.get_device_capability() in ((10, 0), (10, 3))
    torch.manual_seed(7)
    pairs = ((1, 7), (8, 9), (16, 16), (32, 32), (64, 64), (1, 1024), (128, 1920), (128, 16256))
    for k, n in ((2816, 4096), (8192, 2816), (2112, 2816), (2816, 262144)):
        w = torch.randn((n, k), dtype=torch.bfloat16, device="cuda")
        for m1, m2 in pairs:
            x1 = torch.randn((m1, k), dtype=torch.bfloat16, device="cuda")
            x2 = torch.randn((m2, k), dtype=torch.bfloat16, device="cuda")
            x_cat = torch.cat([x1, x2], dim=0)
            y1 = gemma4_26b_a4b_deepgemm_linear_forward(x1, w)
            y2 = gemma4_26b_a4b_deepgemm_linear_forward(x2, w)
            y_cat = gemma4_26b_a4b_deepgemm_linear_forward(x_cat, w)
            assert torch.equal(y_cat.view(torch.uint16), torch.cat([y1, y2], dim=0).view(torch.uint16)), (
                f"P-D-F concat invariance violated for ({m1}+{m2}, n={n}, k={k})"
            )

        # Row-slice invariance across unaligned middle origin.
        big_x = torch.randn((2100, k), dtype=torch.bfloat16, device="cuda")
        big_y = gemma4_26b_a4b_deepgemm_linear_forward(big_x, w)
        sub_x = big_x[13:13 + 128].contiguous()
        sub_y = gemma4_26b_a4b_deepgemm_linear_forward(sub_x, w)
        assert torch.equal(sub_y.view(torch.uint16), big_y[13:13 + 128].view(torch.uint16))


@pytest.mark.full
def test_gemma4_linear_changed_input_cudagraph_replay() -> None:
    assert torch.cuda.is_available() and torch.cuda.get_device_capability() in ((10, 0), (10, 3))
    torch.manual_seed(99)
    for k, n in ((2816, 4224), (8192, 2816), (2816, 1024), (2112, 2816), (2816, 4096), (2816, 2048)):
        for m in (1, 8, 32, 128, 193, 256, 1024, 2048):
            x_buf = torch.randn((m, k), dtype=torch.bfloat16, device="cuda")
            w_buf = torch.randn((n, k), dtype=torch.bfloat16, device="cuda")
            # Warmup capture kernels once outside Graph capture.
            _ = gemma4_26b_a4b_deepgemm_linear_forward(x_buf, w_buf)
            torch.cuda.synchronize()

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                y_buf = gemma4_26b_a4b_deepgemm_linear_forward(x_buf, w_buf)

            # Replay 1 & Replay 2 with completely changed inputs.
            for scale in (1.0, 7.5):
                x_new = torch.randn((m, k), dtype=torch.bfloat16, device="cuda") * scale
                w_new = torch.randn((n, k), dtype=torch.bfloat16, device="cuda") * (1.0 / scale)
                x_buf.copy_(x_new)
                w_buf.copy_(w_new)
                graph.replay()
                torch.cuda.synchronize()
                ref = _deepgemm_nk_ref(x_new, w_new)
                assert torch.equal(y_buf.view(torch.uint16), ref.view(torch.uint16)), (
                    f"CUDAGraph replay 0-ULP mismatch for m={m}, n={n}, k={k}"
                )


@pytest.mark.full
def test_gemma4_linear_gate2_backward_and_worker_thread_device() -> None:
    assert torch.cuda.is_available() and torch.cuda.get_device_capability() in ((10, 0), (10, 3))
    torch.manual_seed(42)
    for k, n in GEMMA4_26B_DEEP_GEMM_LINEAR_SHAPES:
        if n == 262144:
            continue
        m = 1024
        x_cand = torch.randn((m, k), dtype=torch.bfloat16, device="cuda", requires_grad=True)
        w_cand = torch.randn((n, k), dtype=torch.bfloat16, device="cuda", requires_grad=True)
        x_ref = x_cand.detach().clone().requires_grad_(True)
        w_ref = w_cand.detach().clone().requires_grad_(True)
        dy = torch.randn((m, n), dtype=torch.bfloat16, device="cuda")

        y_cand = _ControlledLinearFn.apply(x_cand, w_cand)
        y_ref = F.linear(x_ref, w_ref)
        y_cand.backward(dy)
        y_ref.backward(dy)

        for name, a, b in (("y", y_cand, y_ref), ("dx", x_cand.grad, x_ref.grad), ("dw", w_cand.grad, w_ref.grad)):
            cos = F.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0).item()
            assert cos > 0.9999, f"Gate 2 {name} cosine too low ({cos}) for {(k, n)}"

    # Verify autograd worker-thread safety without pre-initialized thread CUDA context.
    errors: list[Exception] = []
    out_holder: list[torch.Tensor] = []
    x_t = torch.randn((16, 2816), dtype=torch.bfloat16, device="cuda")
    w_t = torch.randn((4096, 2816), dtype=torch.bfloat16, device="cuda")

    def _worker() -> None:
        try:
            out_holder.append(gemma4_26b_a4b_deepgemm_linear_forward(x_t, w_t))
        except Exception as exc:  # pragma: no cover - diagnostic capture
            errors.append(exc)

    th = threading.Thread(target=_worker)
    th.start()
    th.join()
    assert not errors, f"Worker thread failed: {errors[0]}"
    ref_t = _deepgemm_nk_ref(x_t, w_t)
    assert torch.equal(out_holder[0].view(torch.uint16), ref_t.view(torch.uint16))


@pytest.mark.full
def test_gemma4_linear_all_dispatch_keys_cross_bucket_zero_ulp() -> None:
    """Every unique kernel key in _DISPATCH_BY_NK matches DeepGEMM at 0-ULP across slices."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for SM100 Gemma4 linear parity")
    import deep_gemm

    torch.manual_seed(99)
    w_fp32 = torch.randn((2112, 2816), dtype=torch.float32, device="cuda") * (2816**-0.5)
    w_bf16 = w_fp32.to(torch.bfloat16).contiguous()
    x_buf = torch.randn((256, 2816), dtype=torch.bfloat16, device="cuda")
    x_buf[:13] = float("nan")
    x_buf[13 + 97 :] = float("inf")
    x_slice = x_buf[13 : 13 + 33]

    ref = _deepgemm_nk_ref(x_slice, w_bf16)
    unique_keys = sorted({k for v in sm100_backend._DISPATCH_BY_NK.values() for _, k in v})
    for key in unique_keys:
        runner = sm100_backend._get_runner(key, lambda: deep_gemm)
        out = torch.empty((33, 2112), dtype=torch.bfloat16, device="cuda")
        runner(x_slice, w_bf16, out)
        assert torch.equal(out.view(torch.uint16), ref.view(torch.uint16)), (
            f"0-ULP mismatch for dispatch key {key!r} on sliced input with NaN/Inf sentinels"
        )

