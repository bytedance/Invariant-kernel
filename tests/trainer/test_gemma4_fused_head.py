# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

from types import MethodType, SimpleNamespace

import pytest
import torch

from invariant_kernel.integrations.transformers.gemma4 import fused_head as fused
from invariant_kernel.integrations.transformers.gemma4.chunked_output import ScoringRequest


def _model():
    class Body(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = torch.nn.Embedding(17, 3)

        def forward(self, inputs_embeds, **kwargs):
            return SimpleNamespace(last_hidden_state=inputs_embeds)

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = Body()
            self.lm_head = torch.nn.Linear(3, 17, bias=False)
            self.lm_head.weight = self.model.embed_tokens.weight
            self.config = SimpleNamespace(get_text_config=lambda: SimpleNamespace(final_logit_softcapping=30.))

        def forward(self, inputs_embeds, **kwargs):
            return self.lm_head(inputs_embeds)

    return Model()


def test_installer_preserves_tie_names_hooks_and_dense_forward(monkeypatch):
    model = _model()
    identities = {name: id(value) for name, value in model.named_parameters()}
    state = {name: value.clone() for name, value in model.state_dict().items()}
    x = torch.randn(2, 4, 3)
    expected = model(inputs_embeds=x)
    seen = []
    model.lm_head.register_forward_pre_hook(lambda *args: seen.append(1))
    monkeypatch.setattr(fused, "fused_score_hidden_rows", lambda x, w, request, **kwargs: {"log_probs": x.sum(-1)})
    assert fused.install_gemma4_fused_head(model)["installed"] == 1
    assert fused.install_gemma4_fused_head(model)["already_installed"] == 1
    assert torch.equal(model(inputs_embeds=x), expected)
    assert "gemma4_scores" in model(inputs_embeds=x, _gemma4_scoring=object())
    assert len(seen) == 2
    assert identities == {name: id(value) for name, value in model.named_parameters()}
    assert model.lm_head.weight is model.model.embed_tokens.weight
    assert state.keys() == model.state_dict().keys()
    for name, value in state.items():
        assert torch.equal(value, model.state_dict()[name])


def test_repeat_install_rejects_a_replaced_forward():
    model = _model()
    fused.install_gemma4_fused_head(model)
    replacement = MethodType(lambda self, x: x, model.lm_head)
    model.lm_head.forward = replacement
    with pytest.raises(RuntimeError, match="actual forward"):
        fused.install_gemma4_fused_head(model)
    assert model.lm_head.forward is replacement


@pytest.mark.parametrize("marker", ["_fsdp_param_group", "_fsdp_wrapped_module"])
@pytest.mark.parametrize("installed", [False, True])
def test_installer_rejects_sharded_models_before_mutation(marker, installed):
    model = _model()
    if installed:
        fused.install_gemma4_fused_head(model)
    setattr(model.model, marker, object())
    before = model.lm_head.forward
    keys = tuple(model.state_dict())
    parameters = {name: id(value) for name, value in model.named_parameters()}
    with pytest.raises(RuntimeError, match="before FSDP"):
        fused.install_gemma4_fused_head(model)
    assert model.lm_head.forward == before
    assert tuple(model.state_dict()) == keys
    assert parameters == {name: id(value) for name, value in model.named_parameters()}
    assert bool(getattr(model, "_gemma4_fused_head_installed", False)) is installed


def test_cpu_fallback_preserves_request(monkeypatch):
    x = torch.randn(2, 3)
    w = torch.randn(17, 3)
    request = ScoringRequest(torch.arange(2), torch.tensor([3, 4]), torch.tensor([.7, 1.2]), True, True)
    calls = []
    def fallback(hidden, weight, req, **kwargs):
        calls.append((hidden, weight, req, kwargs))
        return {"log_probs": hidden.sum(-1)}
    monkeypatch.setattr(fused, "score_hidden_rows", fallback)
    fused.fused_score_hidden_rows(x, w, request, softcap=30.)
    assert len(calls) == 1 and calls[0][2] is request and calls[0][3]["softcap"] == 30.


@pytest.mark.skipif(not torch.cuda.is_available(), reason="B200 CUDA required")
@pytest.mark.parametrize("rows", [1, 3, 17, 33])
def test_selected_forward_backward_full_vocabulary_and_temperature(rows):
    if torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        pytest.skip("B200 required")
    from invariant_kernel.integrations.transformers.gemma4.invariant_logprob import _InvariantSelectedLogprobs
    torch.manual_seed(831)
    logits = torch.randn(rows, 262144, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    labels = torch.arange(rows, device="cuda", dtype=torch.int64) * 769
    labels[-1] = 258881  # This third token must remain UNSUPPRESSED locally.
    temperature = torch.linspace(.61, 1.37, rows, device="cuda", dtype=torch.float32)
    actual = fused._Selected.apply(logits, labels, temperature)
    expected = _InvariantSelectedLogprobs.apply(logits.float()/temperature[:, None], labels)
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
    upstream = torch.randn_like(actual)
    a, = torch.autograd.grad(actual, logits, upstream)
    b, = torch.autograd.grad(expected, logits, upstream)
    torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)
    assert torch.count_nonzero(a[:, [258880, 258884]]) == 0
    assert torch.count_nonzero(a[:, 258881]) > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="B200 CUDA required")
def test_current_head_checkpoint_recompute_initializes_worker_cuda_context():
    """Reproduce TMA descriptor encoding from a custom-autograd unpack hook.

    A squared-linear checkpoint loss does not reproduce this lifecycle: its
    ordinary Torch backward initializes the worker context before recomputation.
    The current selected-logprob backward first unpacks checkpointed tensors.
    """
    if torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        pytest.skip("B200 required")
    from invariant_kernel.integrations.transformers.gemma4.chunked_output import score_hidden_rows
    from invariant_kernel.integrations.transformers.gemma4.invariant_linear import gemma4_controlled_linear
    torch.manual_seed(349)
    x = torch.randn(1, 2816, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = (torch.randn(262144, 2816, device="cuda", dtype=torch.bfloat16)/2816**.5).requires_grad_()
    request = ScoringRequest(torch.tensor([0], device="cuda"),
                             torch.tensor([258881], device="cuda"),
                             torch.tensor([.71], device="cuda"), False, False, 1)
    result = score_hidden_rows(x, w, request, softcap=30., linear=gemma4_controlled_linear)
    dx, dw = torch.autograd.grad(result["log_probs"].sum(), (x, w))
    assert torch.isfinite(dx).all() and torch.isfinite(dw).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="B200 CUDA required")
def test_selected_temperature_extremes_and_suppressed_labels():
    if torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        pytest.skip("B200 required")
    from invariant_kernel.integrations.transformers.gemma4.invariant_logprob import _InvariantSelectedLogprobs
    torch.manual_seed(714)
    logits = torch.randn(7, 262144, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    labels = torch.tensor([0, 262143, 258879, 258880, 258881, 258883, 258884], device="cuda")
    temperature = torch.tensor([1e-8, .125, .9999, 1., 1.0001, 8., 100.], device="cuda")
    actual = fused._Selected.apply(logits, labels, temperature)
    expected = _InvariantSelectedLogprobs.apply(logits.float()/temperature[:, None], labels)
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
    assert torch.isneginf(actual[[3, 6]]).all()
    upstream = torch.randn_like(actual)
    a, = torch.autograd.grad(actual, logits, upstream)
    b, = torch.autograd.grad(expected, logits, upstream)
    torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="B200 CUDA required")
@pytest.mark.parametrize("autocast", [False, True])
def test_complete_head_output_flags_frozen_operands_and_unused_output_gradients(autocast):
    if torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        pytest.skip("B200 required")
    from invariant_kernel.integrations.transformers.gemma4.chunked_output import score_hidden_rows
    from invariant_kernel.integrations.transformers.gemma4.invariant_linear import gemma4_controlled_linear
    torch.manual_seed(715)
    x = torch.randn(1, 7, 2816, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(262144, 2816, device="cuda", dtype=torch.bfloat16)/2816**.5
    for entropy, sum_pi_squared in ((False, False), (True, False), (False, True), (True, True)):
        request = ScoringRequest(torch.tensor([1, 3, 5], device="cuda"),
                                 torch.tensor([0, 258881, 262143], device="cuda"),
                                 torch.tensor([.75, 1., 1.25], device="cuda").view(torch.int32),
                                 entropy, sum_pi_squared, 2)
        for need_x, need_w in ((True, False), (False, True), (True, True), (False, False)):
            h, weight = x.detach().requires_grad_(need_x), w.detach().requires_grad_(need_w)
            versions = h._version, weight._version
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
                current = score_hidden_rows(h, weight, request, softcap=30., linear=gemma4_controlled_linear)
                candidate = fused.fused_score_hidden_rows(h, weight, request, softcap=30.)
            assert current.keys() == candidate.keys()
            for name in current:
                assert current[name].dtype == candidate[name].dtype
                assert torch.equal(current[name].contiguous().view(torch.uint8),
                                   candidate[name].contiguous().view(torch.uint8))
            operands = [value for value in (h, weight) if value.requires_grad]
            if operands:
                # Select only the last requested output: this leaves the
                # other custom-Function output gradients as None.
                name = next(reversed(current))
                upstream = torch.tensor([.01, -.02, .03], device="cuda", dtype=current[name].dtype)
                expected = torch.autograd.grad(current[name], operands, upstream)
                actual = torch.autograd.grad(candidate[name], operands, upstream)
                for a, b in zip(actual, expected):
                    assert torch.isfinite(a).all() and torch.isfinite(b).all()
                    torch.testing.assert_close(a, b, atol=1e-4, rtol=.02)
            assert versions == (h._version, weight._version)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="B200 CUDA required")
def test_complete_head_metadata_and_differentiable_temperature_fallback(monkeypatch):
    if torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        pytest.skip("B200 required")
    h = torch.zeros(1, 3, 2816, device="cuda", dtype=torch.bfloat16)
    w = torch.zeros(262144, 2816, device="cuda", dtype=torch.bfloat16)
    def req(indices, labels, temperatures, chunk=2):
        return ScoringRequest(torch.tensor(indices, device="cuda", dtype=torch.long),
                              torch.tensor(labels, device="cuda", dtype=torch.long),
                              torch.tensor(temperatures, device="cuda", dtype=torch.float32), False, False, chunk)
    for request in (req([], [], []), req([0], [0], [1.], 0), req([0, 1], [0], [1.])):
        with pytest.raises(ValueError):
            fused.fused_score_hidden_rows(h, w, request, softcap=30.)
    request = req([0], [17], [1.])
    request.temperatures.requires_grad_(True)
    original = fused.score_hidden_rows
    calls = []
    def spy(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)
    monkeypatch.setattr(fused, "score_hidden_rows", spy)
    output = fused.fused_score_hidden_rows(h, w, request, softcap=30.)
    gradient, = torch.autograd.grad(output["log_probs"].sum(), (request.temperatures,))
    assert calls == [1] and torch.isfinite(gradient).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="B200 CUDA required")
@pytest.mark.parametrize("autocast", [False, True])
@pytest.mark.parametrize("rows", [3, 129])
def test_streamed_scoring_vjp_against_joint_autograd_all_gradient_subsets(autocast, rows):
    """A peak-memory repair must retain the full scoring derivative contract."""
    if torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        pytest.skip("B200 required")
    torch.manual_seed(716)
    logits = torch.randn(rows, 262144, device="cuda", dtype=torch.bfloat16)
    labels = torch.arange(rows, device="cuda") * 37
    labels[-1] = 258881
    temperatures = torch.linspace(.61, 1.37, rows, device="cuda")
    for softcap in (None, 30.):
        for bits in range(1, 8):
            leaf = logits.detach().requires_grad_(True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
                outputs = fused._scores(leaf, labels, temperatures, softcap, True, True)
            gradients = tuple(torch.linspace(-.02, .03, rows, device="cuda", dtype=o.dtype)
                              if bits & (1 << i) else None for i, o in enumerate(outputs))
            active = [(o, g) for o, g in zip(outputs, gradients) if g is not None]
            expected, = torch.autograd.grad(tuple(o for o, _ in active), leaf,
                                           tuple(g for _, g in active))
            actual = fused._scoring_vjp(logits, labels, temperatures, softcap, True, True,
                                       gradients, (autocast, torch.bfloat16))
            a, b = actual.double().reshape(-1), expected.double().reshape(-1)
            assert torch.isfinite(a).all() and torch.isfinite(b).all()
            assert (a-b).abs().mean().item() <= 1e-4
            assert torch.nn.functional.cosine_similarity(a, b, dim=0, eps=1e-30).item() >= .999
    zeros = tuple(torch.zeros(rows, device="cuda", dtype=o.dtype) for o in outputs)
    actual = fused._scoring_vjp(logits, labels, temperatures, 30., True, True,
                               zeros, (autocast, torch.bfloat16))
    assert torch.count_nonzero(actual) == 0
    assert fused._scoring_vjp(logits, labels, temperatures, 30., True, True,
                              (None, None, None), (autocast, torch.bfloat16)) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="B200 CUDA required")
def test_single_chunk_head_does_not_allocate_fp32_weight_accumulator():
    """Catch the full-weight allocation regression hidden by tiny row tests."""
    import gc
    from invariant_kernel.integrations.transformers.gemma4.chunked_output import score_hidden_rows
    from invariant_kernel.integrations.transformers.gemma4.invariant_linear import gemma4_controlled_linear
    if torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        pytest.skip("B200 required")
    torch.manual_seed(717)
    hidden = torch.randn(1, 17, 2816, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    weight = (torch.randn(262144, 2816, device="cuda", dtype=torch.bfloat16)/2816**.5).requires_grad_()
    request = ScoringRequest(torch.arange(17, device="cuda"), torch.arange(17, device="cuda"),
                             torch.ones(17, device="cuda"), True, True, 1024)
    def run(candidate):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if candidate:
                output = fused.fused_score_hidden_rows(hidden, weight, request, softcap=30.)
            else:
                output = score_hidden_rows(hidden, weight, request, softcap=30., linear=gemma4_controlled_linear)
        torch.autograd.grad(tuple(output.values()), (hidden, weight),
                            tuple(torch.ones_like(value) for value in output.values()))
    peaks = []
    for candidate in (False, True):
        run(candidate)
        gc.collect()
        torch.cuda.synchronize()
        resident = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        run(candidate)
        torch.cuda.synchronize()
        peaks.append(torch.cuda.max_memory_allocated()-resident)
    # Allow small workspace differences, never another 2.75 GiB full dW.
    assert peaks[1] <= peaks[0] + 64 * 1024**2, peaks


@pytest.mark.skipif(not torch.cuda.is_available(), reason="B200 CUDA required")
def test_head_all_none_gradients_allocate_only_returned_zeros():
    if torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        pytest.skip("B200 required")
    hidden = torch.empty(1024, 2816, device="cuda", dtype=torch.bfloat16)
    weight = torch.empty(17, 2816, device="cuda", dtype=torch.bfloat16)
    ctx = SimpleNamespace(saved_tensors=(hidden, weight, None, None),
                          options=(30., 1024, True, True), needs_input_grad=(True, True))
    del_zero = fused._FusedHead.backward(ctx, None, None, None)
    del del_zero
    torch.cuda.synchronize()
    resident = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    result = fused._FusedHead.backward(ctx, None, None, None)
    torch.cuda.synchronize()
    extra = torch.cuda.max_memory_allocated()-resident
    returned = sum(value.numel()*value.element_size() for value in result if value is not None)
    assert extra <= returned + 1024
    assert all(torch.count_nonzero(value) == 0 for value in result[:2])
    assert result[2:] == (None,)*6
