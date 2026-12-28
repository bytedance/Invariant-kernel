# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Output-policy gradients and the real VeRL dense-output consumer."""
from types import SimpleNamespace

import pytest
import torch

from invariant_kernel.integrations.transformers.qwen3_5.invariant_logprob import (
    _qwen35_entropy_from_logits,
)
from invariant_kernel.integrations.verl.qwen3_5.patches.output_policy import (
    mask_qwen35_output_logits,
)


def test_mask_keeps_input_and_zeroes_suppressed_gradients():
    x = torch.tensor([[1., 2., 3., 4., 5.]], requires_grad=True)
    y = mask_qwen35_output_logits(x, vocab_size=4, banned_token_ids=[1])
    assert torch.equal(x.detach(), torch.tensor([[1., 2., 3., 4., 5.]]))
    oracle = x[:, [0, 2, 3]].log_softmax(-1)[:, 1]
    actual = y.log_softmax(-1)[:, 2]
    torch.testing.assert_close(actual, oracle)
    ga, = torch.autograd.grad(actual.sum(), x, retain_graph=True)
    go, = torch.autograd.grad(oracle.sum(), x)
    torch.testing.assert_close(ga, go)
    assert torch.count_nonzero(ga[:, [1, 4]]) == 0


@pytest.mark.parametrize('checkpointed', [False, True])
def test_entropy_and_gradient_match_allowed_vocabulary(checkpointed):
    from torch.utils.checkpoint import checkpoint
    torch.manual_seed(37)
    x = torch.randn(2, 248320, requires_grad=True)
    allowed = torch.ones(248320, dtype=torch.bool)
    allowed[248077:] = False
    allowed[[248056, 248057]] = False
    y = mask_qwen35_output_logits(x, vocab_size=248077, banned_token_ids=[248056, 248057])
    actual = checkpoint(_qwen35_entropy_from_logits, y, use_reentrant=False) if checkpointed else _qwen35_entropy_from_logits(y)
    z = x[:, allowed]
    oracle = torch.logsumexp(z, -1) - (z.softmax(-1) * z).sum(-1)
    torch.testing.assert_close(actual, oracle, atol=2e-6, rtol=1e-6)
    ga, = torch.autograd.grad(actual.sum(), x, retain_graph=True)
    go, = torch.autograd.grad(oracle.sum(), x)
    assert torch.isfinite(ga).all()
    assert torch.count_nonzero(ga[:, ~allowed]) == 0
    torch.testing.assert_close(ga, go, atol=2e-8, rtol=2e-4)


@pytest.mark.parametrize('vocab,banned', [(6, []), (0, []), (4, [4]), (4, [-1])])
def test_invalid_policy_rejected(vocab, banned):
    with pytest.raises(ValueError):
        mask_qwen35_output_logits(torch.zeros(1, 5), vocab_size=vocab, banned_token_ids=banned)


def test_real_verl_dense_output_callback_masks_actor_ref_and_entropy(monkeypatch: pytest.MonkeyPatch):
    pytest.importorskip('verl')
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead
    from invariant_kernel.integrations.transformers.qwen3_5.invariant_logprob import install_qwen35_invariant_logprobs
    from invariant_kernel.integrations.verl.qwen3_5.patches.output_policy import _patch_verl_qwen35_output_policy
    monkeypatch.setattr(FSDPEngineWithLMHead, 'prepare_model_inputs', FSDPEngineWithLMHead.prepare_model_inputs)
    monkeypatch.setattr(FSDPEngineWithLMHead, 'prepare_model_outputs', FSDPEngineWithLMHead.prepare_model_outputs)
    install_qwen35_invariant_logprobs(strict=True)
    _patch_verl_qwen35_output_policy()
    class Tokenizer:
        calls = 0

        def __len__(self):
            self.calls += 1
            return 248077

    tokenizer = Tokenizer()
    proc = SimpleNamespace(image_token_id=248056, video_token_id=248057)
    engine = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type='qwen3_5_moe'), tokenizer=tokenizer, processor=proc),
        engine_config=SimpleNamespace(batch_invariant=False, entropy_checkpointing=True))
    x = torch.randn(1, 3, 248320, requires_grad=True)
    labels = torch.tensor([10, 11, 12])
    micro = {'input_ids': torch.nested.nested_tensor([labels], layout=torch.jagged),
             'use_remove_padding': False, 'calculate_entropy': True, 'calculate_sum_pi_squared': True}
    args = {'input_ids_rmpad_rolled': labels, 'temperature': torch.ones(1)}
    callback = FSDPEngineWithLMHead.prepare_model_outputs
    out = callback(engine, SimpleNamespace(logits=x), args, micro, None)
    assert torch.isfinite(x).all()
    for v in out.values():
        assert torch.isfinite(v.values()).all()
    ref = callback(engine, SimpleNamespace(logits=x.detach()), args, micro, None)
    assert torch.equal(out['log_probs'].values(), ref['log_probs'].values())
    (-out['log_probs'].values().mean() - .01*out['entropy'].values().mean()).backward()
    assert torch.isfinite(x.grad).all()
    assert torch.count_nonzero(x.grad[..., 248077:]) == 0
    assert torch.count_nonzero(x.grad[..., [248056, 248057]]) == 0
    assert tokenizer.calls == 1
    assert engine._qwen35_output_policy['vocab_size'] == 248077

    # Replacing tokenizer or processor must invalidate engine-local metadata.
    engine.model_config.tokenizer = Tokenizer()
    callback(engine, SimpleNamespace(logits=x.detach()), args, micro, None)
    assert engine.model_config.tokenizer.calls == 1
    engine.model_config.processor = SimpleNamespace(image_token_id=248055, video_token_id=248057)
    callback(engine, SimpleNamespace(logits=x.detach()), args, micro, None)
    assert engine.model_config.tokenizer.calls == 2
    assert set(engine._qwen35_output_policy['banned_token_ids']) == {248055, 248057}


def test_rollout_setup_unwraps_the_retired_mask_bypass():
    from invariant_kernel.integrations.verl.qwen3_5.patches.vllm import _patch_qwen35_colocate_model_setup
    calls = []
    def native(self, vocab_size, banned_token_ids=None):
        calls.append((vocab_size, banned_token_ids))
    def old(self, *args, **kwargs):
        raise AssertionError('retired unmasked setup executed')
    old._qwen35_model_gate_logits_patched = True
    old._original_monkey_patch_model = native
    class Extension:
        monkey_patch_model = old
        def _iter_all_models_with_config(self):
            return iter([(self.model, SimpleNamespace(model_type='qwen3_5_moe'))])
    _patch_qwen35_colocate_model_setup(Extension)
    _patch_qwen35_colocate_model_setup(Extension)
    worker = Extension()
    worker.model = SimpleNamespace()
    worker.monkey_patch_model(248077, [248056, 248057])
    assert calls == [(248077, [248056, 248057])]
    assert worker.model._qwen35_output_policy['banned_token_ids'] == [248056, 248057]


@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float32])
def test_masked_entropy_preserves_native_precision(dtype):
    torch.manual_seed(91)
    x = (torch.randn(2, 248320) * 5).to(dtype).requires_grad_(True)
    y = x.detach().clone().requires_grad_(True)
    mask = torch.arange(248320) >= 248077
    mask[[248056, 248057]] = True
    actual = _qwen35_entropy_from_logits(x.masked_fill(mask, float('-inf')))
    # Ordinary VeRL expression with a finite zero-mass sentinel. This checks
    # its original BF16/FP32 arithmetic, not an implicitly upcast oracle.
    z = y.masked_fill(mask, torch.finfo(dtype).min)
    expected = z.logsumexp(-1) - (z.softmax(-1) * z).sum(-1)
    assert torch.equal(actual, expected)
    ga, = torch.autograd.grad(actual.sum(), x)
    ge, = torch.autograd.grad(expected.sum(), y)
    # Backward is the ordinary mathematical VJP, not a bitwise-gradient gate.
    # Zero-operand masking adds an autograd branch; use dtype-specific native bounds.
    torch.testing.assert_close(ga, ge)
