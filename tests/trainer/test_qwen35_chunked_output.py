# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Chunked scoring preserves valid rows, output policy and native VJP semantics."""
import pytest
import torch

from invariant_kernel.integrations.transformers.qwen3_5.chunked_output import ScoringRequest, score_hidden_rows
from invariant_kernel.integrations.transformers.qwen3_5 import invariant_logprob


def linear(x, weight):
    # Row-local CPU oracle; actual invariant DeepGEMM is tested on GPU.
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
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead
    from invariant_kernel.integrations.verl.qwen3_5.patches.output_policy import _patch_verl_qwen35_output_policy
    monkeypatch.setattr(FSDPEngineWithLMHead, 'prepare_model_inputs', FSDPEngineWithLMHead.prepare_model_inputs)
    monkeypatch.setattr(FSDPEngineWithLMHead, 'prepare_model_outputs', FSDPEngineWithLMHead.prepare_model_outputs)
    _patch_verl_qwen35_output_policy()
    class Tokenizer:
        def __len__(self): return 248077
    class Micro(dict):
        batch_size = (2,)
    engine = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type='qwen3_5_moe'),
            tokenizer=Tokenizer(), processor=SimpleNamespace(image_token_id=248056, video_token_id=248057)),
        use_ulysses_sp=False,
        pad_to_length=None,
    )
    ids = torch.nested.nested_tensor([torch.tensor([1, 2]), torch.tensor([3, 4, 5])], layout=torch.jagged)
    positions = torch.nested.nested_tensor([torch.arange(2), torch.arange(3)], layout=torch.jagged)
    micro = Micro(input_ids=ids, position_ids=positions, temperature=torch.tensor([.7, 1.2]),
                  use_remove_padding=False, calculate_entropy=True)
    model_inputs, output_args = FSDPEngineWithLMHead.prepare_model_inputs(engine, micro)
    req = model_inputs['_qwen35_scoring']
    assert req.indices.tolist() == [0, 1, 3, 4, 5]
    assert req.labels.tolist() == [2, 3, 4, 5, 1]
    assert req.temperatures.dtype == torch.int32
    assert torch.equal(req.temperatures.view(torch.float32), torch.tensor([.7, .7, 1.2, 1.2, 1.2]))
    assert req.vocabulary_mask.sum() == 245
    scores = {'log_probs': torch.arange(5.), 'entropy': torch.ones(5)}
    out = FSDPEngineWithLMHead.prepare_model_outputs(engine, {'qwen35_scores': scores}, output_args, micro, None)
    assert out['log_probs'].offsets().tolist() == [0, 2, 5]
    assert torch.equal(out['log_probs'].values(), scores['log_probs'])
    engine._qwen35_chunked_output = False
    native_inputs, _ = FSDPEngineWithLMHead.prepare_model_inputs(engine, micro)
    assert '_qwen35_scoring' not in native_inputs


def test_scoring_enters_head_module_hooks_and_install_is_idempotent(monkeypatch):
    from types import SimpleNamespace
    from invariant_kernel.integrations.transformers.qwen3_5 import chunked_output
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
    result = model(inputs_embeds=x, _qwen35_scoring=object())
    assert 'qwen35_scores' in result
    assert calls == ['head', 'head']
    assert model.lm_head.weight is parameter


def test_fp32_sampling_values_survive_fsdp_forward_input_cast():
    # FSDP2 cast_forward_inputs walks dataclass kwargs and rounds floating tensors
    # to the BF16 parameter dtype; T = 0.7 reached the scorer as 0.69921875.
    import functools
    from torch.distributed.utils import _apply_to_tensors
    from torch.distributed.fsdp._fully_shard._fsdp_common import _cast_fp_tensor
    from invariant_kernel.integrations.verl.rollout_sampling import as_fp32 as _fp32, fp32_bits

    cast = functools.partial(_apply_to_tensors, functools.partial(_cast_fp_tensor, torch.bfloat16))
    t = torch.tensor([.7, .7, 1.1])
    plain = cast(ScoringRequest(torch.arange(3), torch.arange(3), t, torch.zeros(4, dtype=torch.bool), False))
    assert plain.temperatures.dtype == torch.bfloat16
    with pytest.raises(ValueError, match='forward-input cast'):
        _fp32(plain.temperatures, 'temperatures')
    carried = cast(ScoringRequest(torch.arange(3), torch.arange(3), fp32_bits(t), torch.zeros(4, dtype=torch.bool),
                                  False))
    assert torch.equal(_fp32(carried.temperatures, 'temperatures'), t)


def test_qwen35_score_hidden_rows_zero_sync_fastpath_and_default_head_linear(monkeypatch):
    from invariant_kernel.integrations.transformers import _chunked_output_base as co_base
    from invariant_kernel.integrations.transformers.qwen3_5 import chunked_output as q35_co
    from invariant_kernel.kernels.common import arch

    class _FakeCudaNoSyncTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:
            return True

        def item(self):
            raise AssertionError("unexpected GPU->CPU .item() sync on Qwen3.5 SM100 fastpath")

    def _fake_cuda(t: torch.Tensor) -> torch.Tensor:
        return t.as_subclass(_FakeCudaNoSyncTensor)

    # 1. CPU fallback with linear=None defaults to _head_linear (never raw F.linear).
    used_head_linear = []
    monkeypatch.setattr(
        q35_co,
        "_head_linear",
        lambda x, w: (used_head_linear.append(True), linear(x, w))[1],
    )
    monkeypatch.setattr(
        invariant_logprob,
        "_ORIGINAL_LOGPROBS",
        lambda logits, labels, **kw: logits.log_softmax(-1).gather(-1, labels[:, None]).squeeze(-1),
    )
    mask = _pure_pytorch_vocab_mask()
    cpu_req = ScoringRequest(
        torch.tensor([0, 1]),
        torch.tensor([3, 7]),
        None,
        mask,
        False,
        temperature_is_one=True,
    )
    cpu_res = q35_co.score_hidden_rows(
        torch.randn(1, 2, 4), torch.randn(248320, 4), cpu_req, linear=None
    )
    assert used_head_linear == [True] and cpu_res["log_probs"].shape == (2,)

    # 2. SM100 selected-only fastpath runs with zero .item() sync for both temperature_is_one=True and False.
    monkeypatch.setattr(arch, "is_sm100", lambda _dev=None: True)
    seen_temps = []

    def _fake_fused_head(valid, weight, labels, *, spec, temperatures=None, vocabulary_mask=None, chunk_size=1024):
        assert spec.vocab_size == 248320 and spec.hidden_size == 2048 and spec.max_contiguous_4 is True
        assert vocabulary_mask is mask
        seen_temps.append(temperatures)
        return torch.zeros((valid.shape[0],), dtype=torch.float32)

    monkeypatch.setattr(co_base, "run_fused_selected_head", _fake_fused_head)
    h_gpu = _fake_cuda(torch.zeros((1, 2, 2048), dtype=torch.bfloat16))
    w_gpu = _fake_cuda(torch.zeros((248320, 2048), dtype=torch.bfloat16))
    t_gpu = _fake_cuda(torch.tensor([0.7, 0.7], dtype=torch.float32))

    req_untemp = ScoringRequest(
        torch.tensor([0, 1]),
        torch.tensor([2, 5]),
        _fake_cuda(torch.ones(2, dtype=torch.float32)),
        mask,
        False,
        temperature_is_one=True,
    )
    req_temp = ScoringRequest(
        torch.tensor([0, 1]),
        torch.tensor([2, 5]),
        t_gpu,
        mask,
        False,
        temperature_is_one=False,
    )
    assert q35_co.score_hidden_rows(h_gpu, w_gpu, req_untemp, linear=None)["log_probs"].shape == (2,)
    assert q35_co.score_hidden_rows(h_gpu, w_gpu, req_temp, linear=None)["log_probs"].shape == (2,)
    assert seen_temps[0] is None
    assert seen_temps[1] is not None and torch.allclose(torch.Tensor.clone(seen_temps[1]), torch.tensor([0.7, 0.7]))
