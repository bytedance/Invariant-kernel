# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Chunked scoring preserves valid rows, output policy and native VJP semantics."""
import pytest
import torch

from invariant_kernel.integrations.transformers.qwen3_8 import chunked_output as q38_chunked_output
from invariant_kernel.integrations.transformers.qwen3_8.chunked_output import (
    ScoringRequest,
    _qwen38_entropy_from_logits,
    score_hidden_rows,
)
from invariant_kernel.integrations.transformers.qwen3_8 import invariant_logprob


def linear(x, weight):
    # Row-local CPU oracle; Q38's actual native LM head is tested on GPU.
    return (x[:, None, :] * weight[None, :, :]).sum(-1)


def _pure_pytorch_vocab_mask() -> torch.Tensor:
    mask = torch.zeros(248320, dtype=torch.bool)
    mask[248077:] = True
    mask[[248056, 248057]] = True
    return mask


def _pure_pytorch_masked_entropy(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    valid_logits = logits[:, ~mask]
    log_p = valid_logits.log_softmax(dim=-1)
    return -(log_p.exp() * log_p).sum(dim=-1)


@pytest.mark.parametrize('chunk', [1, 3, 16])
def test_chunked_scores_and_gradients_match_dense_policy(monkeypatch, chunk):
    monkeypatch.setattr(invariant_logprob, '_ORIGINAL_LOGPROBS',
                        lambda logits, labels, **kw: logits.log_softmax(-1).gather(-1, labels[:, None]).squeeze(-1))
    torch.manual_seed(37)
    hidden = torch.randn(2, 4, 2, requires_grad=True)
    weight = torch.randn(248320, 2, requires_grad=True)
    indices = torch.tensor([0, 1, 4, 5, 6])
    labels = torch.tensor([1, 10, 23, 17, 8])
    temperatures = torch.tensor([.7, .7, 1.1, 1.1, 1.1])
    mask = _pure_pytorch_vocab_mask()
    request = ScoringRequest(indices, labels, temperatures, mask, True, chunk_size=chunk)
    actual = score_hidden_rows(hidden, weight, request, linear=linear)
    logits = linear(hidden.reshape(-1, 2), weight).masked_fill(mask, -float('inf'))
    logits = logits.index_select(0, indices) / temperatures[:, None]
    expected = {'log_probs': logits.log_softmax(-1).gather(-1, labels[:, None]).squeeze(-1),
                'entropy': _pure_pytorch_masked_entropy(logits, mask)}
    for name in actual:
        if name == 'log_probs':
            assert torch.equal(actual[name], expected[name])
        else:
            # Native CPU entropy reductions may choose a different thread tree
            # for one-row blocks; entropy has mathematical, not rollout-bit, semantics.
            torch.testing.assert_close(actual[name], expected[name], atol=2e-6, rtol=1e-6)
    ga = torch.autograd.grad(actual['log_probs'].sum() + .1 * actual['entropy'].sum(), (hidden, weight))
    ge = torch.autograd.grad(expected['log_probs'].sum() + .1 * expected['entropy'].sum(), (hidden, weight))
    for a, e in zip(ga, ge):
        torch.testing.assert_close(a, e, atol=2e-6, rtol=2e-5)
    assert torch.count_nonzero(ga[0].reshape(-1, 2)[[2, 3, 7]]) == 0
    assert torch.count_nonzero(ga[1][mask]) == 0


def test_actual_verl_input_output_bridge_preserves_nested_label_order(monkeypatch):
    pytest.importorskip('verl')
    from types import SimpleNamespace
    from verl.utils import torch_functional as verl_functional
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead
    from invariant_kernel.integrations.verl.qwen3_8.output_policy import install_qwen38_output_policy as _patch_verl_qwen38_output_policy
    from invariant_kernel.integrations.verl.qwen3_8.worker import setup_worker
    setup_worker()
    monkeypatch.setattr(FSDPEngineWithLMHead, 'prepare_model_inputs', FSDPEngineWithLMHead.prepare_model_inputs)
    monkeypatch.setattr(FSDPEngineWithLMHead, 'prepare_model_outputs', FSDPEngineWithLMHead.prepare_model_outputs)
    monkeypatch.setattr(verl_functional, 'entropy_from_logits', verl_functional.entropy_from_logits)
    _patch_verl_qwen38_output_policy()
    class Tokenizer:
        def __len__(self): return 248077
    class Micro(dict):
        batch_size = (2,)
    engine = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type='qwen4_exp'),
            tokenizer=Tokenizer(), processor=SimpleNamespace(image_token_id=248056, video_token_id=248057)),
        use_ulysses_sp=False,
        pad_to_length=None,
    )
    ids = torch.nested.nested_tensor([torch.tensor([1, 2]), torch.tensor([3, 4, 5])], layout=torch.jagged)
    positions = torch.nested.nested_tensor([torch.arange(2), torch.arange(3)], layout=torch.jagged)
    micro = Micro(input_ids=ids, position_ids=positions, temperature=torch.tensor([.7, 1.2]),
                  use_remove_padding=False, calculate_entropy=False)
    model_inputs, output_args = FSDPEngineWithLMHead.prepare_model_inputs(engine, micro)
    req = model_inputs['_qwen38_scoring']
    assert req.indices.tolist() == [0, 1, 3, 4, 5]
    assert req.labels.tolist() == [2, 3, 4, 5, 1]
    assert req.temperatures.dtype == torch.int32
    assert torch.equal(req.temperatures.view(torch.float32), torch.tensor([.7, .7, 1.2, 1.2, 1.2]))
    assert req.vocabulary_mask.sum() == 245
    scores = {'log_probs': torch.arange(5.), 'entropy': torch.ones(5)}
    out = FSDPEngineWithLMHead.prepare_model_outputs(engine, {'qwen38_scores': scores}, output_args, micro, None)
    assert out['log_probs'].offsets().tolist() == [0, 2, 5]
    assert torch.equal(out['log_probs'].values(), scores['log_probs'])
    micro['calculate_entropy'] = True
    entropy_inputs, _ = FSDPEngineWithLMHead.prepare_model_inputs(engine, micro)
    assert entropy_inputs['_qwen38_scoring'].calculate_entropy is True
    micro['calculate_entropy'] = False
    engine._qwen38_chunked_output = False
    native_inputs, _ = FSDPEngineWithLMHead.prepare_model_inputs(engine, micro)
    assert '_qwen38_scoring' not in native_inputs


def test_scoring_enters_head_module_hooks_and_install_is_idempotent(monkeypatch):
    from types import SimpleNamespace
    from invariant_kernel.integrations.transformers.qwen3_8 import chunked_output
    class Body(torch.nn.Module):
        def forward(self, inputs_embeds, **kwargs):
            return SimpleNamespace(last_hidden_state=inputs_embeds)
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.model = Body(); self.lm_head = torch.nn.Linear(2, 3, bias=False)
        def forward(self, inputs_embeds):
            return self.lm_head(inputs_embeds)
    model = Model(); x = torch.randn(2, 4, 2)
    original = model(inputs_embeds=x).detach()
    parameter = model.lm_head.weight
    calls = []
    model.lm_head.register_forward_pre_hook(lambda module, args: calls.append('head'))
    monkeypatch.setattr(chunked_output, 'score_hidden_rows',
                        lambda hidden, weight, request, linear=None: {'log_probs': hidden.sum(-1) + weight.sum()})
    chunked_output.install_chunked_output(model)
    chunked_output.install_chunked_output(model)
    assert torch.equal(model(inputs_embeds=x), original)
    result = model(inputs_embeds=x, _qwen38_scoring=object())
    assert 'qwen38_scores' in result
    assert calls == ['head', 'head']
    assert model.lm_head.weight is parameter


def test_qwen38_entropy_from_logits_handles_suppressed_vocab_and_fallback(monkeypatch):
    torch.manual_seed(41)
    mask = _pure_pytorch_vocab_mask()
    raw = torch.randn(3, 248320, requires_grad=True)
    raw_ref = raw.detach().clone().requires_grad_(True)
    actual = _qwen38_entropy_from_logits(raw.masked_fill(mask, -float('inf')))
    expected = _pure_pytorch_masked_entropy(raw_ref.masked_fill(mask, -float('inf')), mask)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=1e-6)
    (ga,) = torch.autograd.grad(actual.sum(), (raw,))
    (ge,) = torch.autograd.grad(expected.sum(), (raw_ref,))
    assert torch.isfinite(ga).all()
    torch.testing.assert_close(ga, ge, atol=2e-6, rtol=2e-5)
    assert torch.count_nonzero(ga[:, mask]) == 0

    fallback_seen = []
    monkeypatch.setattr(
        q38_chunked_output,
        'verl_entropy_from_logits',
        lambda t: (fallback_seen.append(tuple(t.shape)), t.sum(-1))[1],
    )
    small = torch.randn(2, 16)
    assert torch.equal(_qwen38_entropy_from_logits(small), small.sum(-1))
    assert fallback_seen == [(2, 16)]


def test_qwen38_and_gemma4_default_head_linear_and_zero_sync_temperature_fastpath(monkeypatch):
    from invariant_kernel.integrations.transformers.gemma4 import (
        chunked_output as g4_co,
        invariant_logprob as g4_lp,
    )
    from invariant_kernel.kernels.common import arch

    class _FakeCudaNoSyncTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:
            return True

        def item(self):
            raise AssertionError("unexpected GPU->CPU .item() sync on Qwen3.8 chunked scoring")

    def _fake_cuda(t: torch.Tensor) -> torch.Tensor:
        return t.as_subclass(_FakeCudaNoSyncTensor)

    # 1. Both Qwen3.8 and Gemma 4 default linear=None to 0-ULP _head_linear (never F.linear).
    monkeypatch.setattr(
        torch.nn.functional,
        "linear",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("unexpected raw F.linear fallback")),
    )
    q38_head_calls, g4_head_calls = [], []
    monkeypatch.setattr(
        q38_chunked_output,
        "_head_linear",
        lambda x, w: (q38_head_calls.append(True), linear(x, w))[1],
    )
    monkeypatch.setattr(
        g4_co,
        "_head_linear",
        lambda x, w: (g4_head_calls.append(True), linear(x, w))[1],
    )
    monkeypatch.setattr(
        invariant_logprob,
        "_ORIGINAL_LOGPROBS",
        lambda logits, labels, **kw: logits.log_softmax(-1).gather(-1, labels[:, None]).squeeze(-1),
    )
    monkeypatch.setattr(
        g4_lp,
        "_ORIGINAL_LOGPROBS",
        lambda logits, labels, **kw: logits.log_softmax(-1).gather(-1, labels[:, None]).squeeze(-1),
    )

    mask = _pure_pytorch_vocab_mask()
    q38_req = ScoringRequest(
        torch.tensor([0, 1]), torch.tensor([2, 4]), 1.0, mask, False, temperature_is_one=True
    )
    assert score_hidden_rows(torch.randn(1, 2, 4), torch.randn(248320, 4), q38_req, linear=None)["log_probs"].shape == (2,)
    assert q38_head_calls == [True]

    g4_req = g4_co.ScoringRequest(torch.tensor([0, 1]), torch.tensor([1, 3]), 1.0, False, False)
    assert g4_co.score_hidden_rows(torch.randn(1, 2, 3), torch.randn(8, 3), g4_req, linear=None)["log_probs"].shape == (2,)
    assert g4_head_calls == [True]

    # 2. Zero-sync SM100 fastpath for Qwen3.8 (H=2560) and Qwen4-35B (H=2048), plus tempered fallback.
    monkeypatch.setattr(q38_chunked_output, "is_sm100", lambda _dev=None: True)
    monkeypatch.setattr(arch, "is_sm100", lambda _dev=None: True)
    fused_specs = []
    chunked_tempers = []

    def _fake_fused(valid, weight, labels, *, spec, temperatures=None, vocabulary_mask=None, chunk_size=1024):
        assert temperatures is None and vocabulary_mask is mask
        fused_specs.append((spec.vocab_size, spec.hidden_size, spec.max_contiguous_4))
        return torch.zeros((valid.shape[0],), dtype=torch.float32)

    def _fake_chunked(hidden, weight, request, *, temper_fn=None, **_kw):
        chunked_tempers.append(temper_fn)
        return {"log_probs": torch.zeros((request.labels.numel(),), dtype=torch.float32)}

    monkeypatch.setattr(q38_chunked_output, "run_fused_selected_head", _fake_fused)
    monkeypatch.setattr(q38_chunked_output, "score_chunked_lm_head_rows", _fake_chunked)

    for hidden_dim in (2560, 2048):
        h_gpu = _fake_cuda(torch.zeros((1, 2, hidden_dim), dtype=torch.bfloat16))
        w_gpu = _fake_cuda(torch.zeros((248320, hidden_dim), dtype=torch.bfloat16))
        t_gpu = _fake_cuda(torch.tensor([1.0, 1.0], dtype=torch.float32))
        # Untempered tensor with temperature_is_one=True -> zero .item() sync -> fused head.
        req_t1 = ScoringRequest(
            torch.tensor([0, 1]), torch.tensor([2, 5]), t_gpu, mask, False, temperature_is_one=True
        )
        score_hidden_rows(h_gpu, w_gpu, req_t1, linear=None)
        # Scalar greedy 0.0 -> zero .item() sync -> untempered fused head.
        req_t0 = ScoringRequest(
            torch.tensor([0, 1]), torch.tensor([2, 5]), 0.0, mask, False
        )
        score_hidden_rows(h_gpu, w_gpu, req_t0, linear=None)

    assert fused_specs == [
        (248320, 2560, False),
        (248320, 2560, False),
        (248320, 2048, False),
        (248320, 2048, False),
    ]

    # VeRL packs greedy 0.0 and per-sample {0.0, 1.0} CUDA tensors with temperature_is_one=False;
    # both must inspect values rather than assuming T not in {0, 1} so they stay on the SM100
    # BF16 fused head (never dropping to _RolloutTemperature).
    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:
            return True

    h_2560 = _fake_cuda(torch.zeros((1, 2, 2560), dtype=torch.bfloat16))
    w_2560 = _fake_cuda(torch.zeros((248320, 2560), dtype=torch.bfloat16))
    for untempered_vals in ([0.0, 0.0], [1.0, 1.0], [0.0, 1.0]):
        req_untempered = ScoringRequest(
            torch.tensor([0, 1]),
            torch.tensor([2, 5]),
            torch.tensor(untempered_vals, dtype=torch.float32).as_subclass(_FakeCudaTensor),
            mask,
            False,
            temperature_is_one=False,
        )
        assert q38_chunked_output._is_qwen38_temperature_processed(req_untempered) is False
        score_hidden_rows(h_2560, w_2560, req_untempered, linear=None)
    assert len(fused_specs) == 7
    assert chunked_tempers == []

    # Tempered tensor with temperature_is_one=False -> _RolloutTemperature.apply.
    req_temp = ScoringRequest(
        torch.tensor([0, 1]),
        torch.tensor([2, 5]),
        torch.tensor([0.7, 0.7], dtype=torch.float32).as_subclass(_FakeCudaTensor),
        mask,
        False,
        temperature_is_one=False,
    )
    assert q38_chunked_output._is_qwen38_temperature_processed(req_temp) is True
    score_hidden_rows(h_2560, w_2560, req_temp, linear=None)
    assert chunked_tempers == [q38_chunked_output._RolloutTemperature.apply]
