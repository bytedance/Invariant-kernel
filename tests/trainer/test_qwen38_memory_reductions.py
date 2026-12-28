# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""CPU lifetime/mapping checks, not GPU/FSDP qualification."""
import inspect
import weakref
from types import SimpleNamespace

import pytest
import torch

from invariant_kernel.integrations.transformers.qwen3_8 import attention, modeling
from invariant_kernel.integrations.transformers.qwen3_8.row_metadata import install_row_metadata


@pytest.mark.parametrize('grad_enabled', [False, True])
def test_moe_auxiliaries_are_released_and_backward_keeps_own_ids(monkeypatch, grad_enabled):
    refs = []
    calls = []
    parameters = [torch.ones(1, requires_grad=True) for _ in range(7)]
    module = SimpleNamespace(_qwen38_moe_max_tokens=2)

    def provider(x, *params, max_tokens):
        logits = torch.zeros(2, 512)
        weights = torch.ones(2, 10)
        ids = torch.full((2, 10), len(refs), dtype=torch.int32)
        refs.append(tuple(weakref.ref(t) for t in (logits, weights, ids)))
        return x.clone(), logits, weights, ids

    def vjp(saved, needs, grad, ids):
        calls.append(ids.clone())
        return tuple(torch.ones_like(t) for t in saved)

    monkeypatch.setattr(modeling, 'qwen38_complete_moe_forward', provider)
    monkeypatch.setattr(modeling, '_moe_parameters', lambda m: parameters)
    monkeypatch.setattr(modeling, 'qwen38_moe_vjp', vjp)
    x = torch.zeros(2, 2560, requires_grad=True)
    with torch.set_grad_enabled(grad_enabled):
        first = modeling._moe_valid_forward(module, x)
        second = modeling._moe_valid_forward(module, x)
    assert not hasattr(module, '_qwen38_last_route')
    assert all(refs[i][j]() is None for i in range(2) for j in (0, 1))
    if grad_enabled:
        # Reverse completion order must not change the first invocation's IDs.
        second.sum().backward()
        first.sum().backward()
        assert [int(ids[0, 0]) for ids in calls] == [1, 0]
        assert torch.equal(x.grad, torch.full_like(x, 2))
    assert all(ref() is None for group in refs for ref in group)


@pytest.mark.parametrize('lengths', [(5, 3), (3, 5), (5, 5), (1, 5), (0, 5)])
@pytest.mark.parametrize('dtype', [torch.bool, torch.int64, torch.float32])
def test_compact_qsa_metadata_matches_dense_causal_mask(lengths, dtype):
    positions = torch.arange(5)
    padding = positions[None] < torch.tensor(lengths)[:, None]
    dense = ((positions[None, :] <= positions[:, None])[None] & padding[:, None])[:, None]
    expected = attention._qsa_dense_metadata(dense, 2, 5, torch.device('cpu'))
    actual = attention._qsa_dense_metadata(padding.to(dtype), 2, 5, torch.device('cpu'))
    for a, b in zip(actual, expected, strict=True):
        assert torch.equal(a, b)
    if lengths == (5, 5):
        for a, b in zip(attention._qsa_dense_metadata(None, 2, 5, torch.device('cpu')), expected):
            assert torch.equal(a, b)


@pytest.mark.parametrize('mask', [torch.tensor([[0, 1, 1]]), torch.tensor([[1, 0, 1]])])
def test_compact_qsa_rejects_non_right_padding(mask):
    with pytest.raises(RuntimeError, match='right-padded'):
        attention._qsa_dense_metadata(mask, 1, 3, torch.device('cpu'))


@pytest.mark.parametrize('padded', [False, True])
def test_native_decoder_receives_compact_masks_without_changing_dispatch(padded):
    hf = pytest.importorskip('transformers.models.qwen4_exp.modeling_qwen4_exp')
    config = hf.Qwen4ExpTextConfig()
    config._attn_implementation = 'sdpa'
    seen = []

    class StopAtDecoder(Exception):
        pass

    class Decoder(torch.nn.Module):
        def forward(self, hidden_states, *, attention_mask, conv_mask, **kwargs):
            seen.append((attention_mask, conv_mask))
            raise StopAtDecoder

    class Text(torch.nn.Module):
        forward = inspect.unwrap(hf.Qwen4ExpTextModel.forward)

        def __init__(self):
            super().__init__()
            self.config = config
            self.layers = torch.nn.ModuleList([Decoder()])
            self.rotary_emb = lambda x, positions: (None, None)

    text = Text()
    mask = torch.ones(2, 5, dtype=torch.int64)
    if padded:
        mask[0, 3:] = 0
    kwargs = dict(inputs_embeds=torch.zeros(2, 5, 1), attention_mask=mask,
                  ple_input_ids=torch.zeros_like(mask), use_cache=False)
    with pytest.raises(StopAtDecoder):
        text(**kwargs)
    install_row_metadata(text, validator=attention._gdn_right_padded_lengths, compact_masks=True)
    with pytest.raises(StopAtDecoder):
        text(**kwargs)
    dense, old_conv = seen[0]
    compact, new_conv = seen[1]
    assert dense.shape in ((2, 1, 5, 5), (2, 6))
    assert compact is mask
    assert config._attn_implementation == 'sdpa'
    if old_conv is None:
        assert new_conv is None
    else:
        assert torch.equal(old_conv, new_conv)
    for a, b in zip(attention._qsa_dense_metadata(dense, 2, 5, mask.device),
                    attention._qsa_dense_metadata(compact, 2, 5, mask.device)):
        assert torch.equal(a, b)
