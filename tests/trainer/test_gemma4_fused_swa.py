# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU contract smoke plus real SM100 semantic/invariance/autograd gates."""

import importlib.util
import gc
from pathlib import Path
import weakref

import pytest
import torch

from invariant_kernel.integrations.transformers.gemma4 import fused_swa
from invariant_kernel.integrations.transformers.gemma4 import invariant_attention
from invariant_kernel.kernels.gemma4.swa import triton as current
from invariant_kernel.kernels.gemma4.swa import fused as candidate


def _inputs(n=17, batch=1):
    return [torch.zeros(batch, h, n, 256, dtype=torch.bfloat16) for h in (16, 8, 8)]


@pytest.mark.parametrize("case", ["decode", "workspace", "scale", "causal"])
def test_dispatch_preserves_unsupported_routes_and_supplied_buffers(monkeypatch, case):
    calls = []

    def original(*args, **kwargs):
        calls.append(("current", args, kwargs))
        return "current"

    def fused(*args, **kwargs):
        calls.append(("fused", args, kwargs))
        return "fused"

    monkeypatch.setattr(current, "gemma4_swa_contiguous_forward", original)
    monkeypatch.setattr(candidate, "gemma4_swa_contiguous_fused_forward", fused)
    q, k, v = _inputs(1 if case == "decode" else 17)
    kwargs = {"output": torch.empty_like(q), "lse": torch.empty(q.shape[:-1]), "query_start": 0}
    kwargs.update({
        "workspace": {"workspace": object()},
        "scale": {"scale": 0.5},
        "causal": {"workspace": None},
    }.get(case, {}))
    expected = "fused" if case == "causal" else "current"
    assert fused_swa.gemma4_swa_training_forward(q, k, v, **kwargs) == expected
    name, args, observed = calls[0]
    assert name == expected and all(a is b for a, b in zip(args, (q, k, v)))
    assert all(observed[key] is value for key, value in kwargs.items() if key != "workspace")
    assert ("workspace" not in observed) if case == "causal" else observed == kwargs


def test_installer_is_explicit_idempotent_and_preserves_full_and_backward(monkeypatch):
    original, full, backward = object(), object(), object()
    loader = lambda: (original, full, backward)
    monkeypatch.setattr(fused_swa, "_original_shared_attention_api", loader)
    monkeypatch.setattr(invariant_attention, "_load_shared_attention_api", loader)
    assert fused_swa.install_gemma4_fused_swa() == {"installed": 1, "already_installed": 0}
    assert fused_swa.install_gemma4_fused_swa() == {"installed": 0, "already_installed": 1}
    swa, observed_full, observed_backward = invariant_attention._load_shared_attention_api()
    assert swa is fused_swa.gemma4_swa_training_forward
    assert observed_full is full and observed_backward is backward


def test_installer_rejects_external_loader_override_atomically(monkeypatch):
    override = lambda: None
    monkeypatch.setattr(invariant_attention, "_load_shared_attention_api", override)
    with pytest.raises(RuntimeError, match="incompatible override"):
        fused_swa.install_gemma4_fused_swa()
    assert invariant_attention._load_shared_attention_api is override


@pytest.mark.parametrize("case,exception,match", [
    ("single", NotImplementedError, "single-row"),
    ("shape", ValueError, "Q "),
    ("dtype", TypeError, "BF16"),
    ("grad", NotImplementedError, "forward-only"),
    ("scale", NotImplementedError, "causal"),
    ("cpu", RuntimeError, "CUDA"),
])
def test_kernel_rejects_unsupported_inputs(case, exception, match):
    q, k, v = _inputs(1 if case == "single" else 17)
    kwargs = {}
    if case == "shape":
        q = q[:, :8]
    if case == "dtype":
        q = q.float()
    if case == "grad":
        q.requires_grad_()
    if case == "scale":
        kwargs["scale"] = 0.5
    with pytest.raises(exception, match=match):
        candidate.gemma4_swa_contiguous_fused_forward(q, k, v, **kwargs)


@pytest.mark.parametrize("case,match", [
    ("query_start", "query_start"), ("output_shape", "output must"),
    ("lse_dtype", "LSE must"), ("alias", "alias"),
    ("overlap", "overlapping"), ("output_grad", "require gradients"),
    ("batch_zero", "positive"),
])
def test_output_validation_precedes_any_launch(monkeypatch, case, match):
    monkeypatch.setattr(candidate, "require_supported_cuda_device", lambda device: None)
    q, k, v = _inputs(batch=0 if case == "batch_zero" else 1)
    kwargs = {}
    if case == "query_start":
        kwargs["query_start"] = -1
    if case == "output_shape":
        kwargs["output"] = torch.empty(1)
    if case == "lse_dtype":
        kwargs["lse"] = torch.empty(q.shape[:-1], dtype=torch.bfloat16)
    if case == "alias":
        kwargs["output"] = q
    if case == "overlap":
        kwargs["output"] = torch.zeros(1, 16, 1, 256, dtype=q.dtype).expand_as(q)
    if case == "output_grad":
        kwargs["output"] = torch.zeros_like(q, requires_grad=True)
    with pytest.raises(ValueError, match=match):
        candidate.gemma4_swa_contiguous_fused_forward(q, k, v, **kwargs)


def test_negative_control_gate_and_exact_bytes_detect_corruption():
    from tools.kernel_benchmark import _metrics as qual_common

    expected = torch.tensor([1.0, -1.0, 0.0])
    wrong = -expected
    assert not qual_common.byte_metrics(wrong, expected)["exact"]
    metrics = qual_common.numerical_metrics(wrong, expected)
    assert metrics["mae"] > 0.0 and metrics["cosine"] < 0.99
    # Signed zero matters to the byte gate even though torch.equal accepts it.
    assert not qual_common.byte_metrics(torch.tensor([0.0]), torch.tensor([-0.0]))["exact"]


@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("sliding_window", [0, 1024])
def test_frontier_discarded_forward_releases_saved_output(monkeypatch, fused, sliding_window):
    """Exercise the real autograd wrapper with a CPU arithmetic stand-in.

    Saving a view of the returned output can retain output -> grad_fn -> saved
    view -> output, even after the caller drops the forward result. The saved
    backward value must own storage without retaining that autograd history.
    """
    def provider(q, k, v, *, output, lse, **kwargs):
        output.copy_(q)
        lse.zero_()
        return output, lse, None

    monkeypatch.setattr(current, "gemma4_swa_contiguous_forward", provider)
    monkeypatch.setattr(candidate, "gemma4_swa_contiguous_fused_forward", provider)
    selected = fused_swa.gemma4_swa_training_forward if fused else provider
    monkeypatch.setattr(invariant_attention, "_load_shared_attention_api",
                        lambda: (selected, provider, None))
    ts = _inputs() if sliding_window else [
        torch.zeros(1, heads, 17, 512, dtype=torch.bfloat16) for heads in (16, 2, 2)]
    q, k, v = [t.requires_grad_() for t in ts]
    for _ in range(3):
        result = invariant_attention._InvariantFrontierAttention.apply(q, k, v, sliding_window, 1.0)
        result_ref = weakref.ref(result)
        del result
        if result_ref() is not None:
            gc.collect(0)
        if result_ref() is not None:
            gc.collect()
        assert result_ref() is None, "discarded HF attention forward retains its output/autograd cycle"


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.kernel
@pytest.mark.skipif(not torch.cuda.is_available(), reason="real SM100 runtime required")
def test_sm100_swa_backward_cute_cuda_graph_changed_input_0ulp():
    """SWA CuTe backward is 0-ULP deterministic across eager calls and CUDA Graph changed-input replays."""
    from invariant_kernel.kernels.common.arch import is_sm100
    from invariant_kernel.kernels.gemma4.swa.backward_cute import gemma4_swa_backward_cute

    if not is_sm100():
        pytest.skip("real SM100 runtime required")

    device = torch.device("cuda")
    length = 4096
    gen = torch.Generator(device="cpu").manual_seed(4096)
    q = (torch.randn((1, 16, length, 256), generator=gen, dtype=torch.float32) * (256 ** -0.5)).bfloat16().to(device)
    k = torch.randn((1, 8, length, 256), generator=gen, dtype=torch.float32).bfloat16().to(device)
    v = torch.randn((1, 8, length, 256), generator=gen, dtype=torch.float32).bfloat16().to(device)
    do = torch.randn((1, 16, length, 256), generator=gen, dtype=torch.float32).bfloat16().to(device)
    o, lse, _ = candidate.gemma4_swa_contiguous_fused_forward(q, k, v, scale=1.0)

    # Warm up on the capture stream before CUDAGraph capture so compilation completes outside capture.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        gemma4_swa_backward_cute(q, k, v, o, lse, do)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        dq_g, dk_g, dv_g = gemma4_swa_backward_cute(q, k, v, o, lse, do)
    torch.cuda.synchronize()

    # Mutate inputs (mirrors kbench changed-input Graph replay check) and compare against eager.
    q.reshape(-1)[0].add_(1)
    do.reshape(-1)[0].add_(1)
    o_new, lse_new, _ = candidate.gemma4_swa_contiguous_fused_forward(q, k, v, scale=1.0)
    o.copy_(o_new)
    lse.copy_(lse_new)

    graph.replay()
    torch.cuda.synchronize()
    graph_outs = (dq_g.clone(), dk_g.clone(), dv_g.clone())
    eager_a = gemma4_swa_backward_cute(q, k, v, o, lse, do)
    eager_b = gemma4_swa_backward_cute(q, k, v, o, lse, do)
    torch.cuda.synchronize()

    for g_t, ea_t, eb_t in zip(graph_outs, eager_a, eager_b):
        assert int((g_t.view(torch.int16) != ea_t.view(torch.int16)).sum().item()) == 0
        assert int((ea_t.view(torch.int16) != eb_t.view(torch.int16)).sum().item()) == 0
