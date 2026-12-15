# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

from types import SimpleNamespace

import pytest
import torch

from invariant_kernel.integrations.transformers.gemma4.gemma4_vision import vision_key_lengths, vision_attention
from transformers.masking_utils import bidirectional_mask_function


def lengths(mask, **overrides):
    arguments = dict(batch_size=mask.shape[0], q_length=mask.shape[1], kv_length=mask.shape[1],
                     q_offset=0, kv_offset=0, mask_function=bidirectional_mask_function,
                     attention_mask=mask, device=mask.device,
                     allow_is_bidirectional_skip=True, use_vmap=False)
    arguments.update(overrides)
    return vision_key_lengths(**arguments)


def test_patch_padding_translation_and_changed_lengths():
    mask = torch.tensor([[True, True, False], [True, True, True]])
    assert torch.equal(lengths(mask), torch.tensor([2, 3], dtype=torch.int32))
    mask[0, 1] = False
    assert torch.equal(lengths(mask), torch.tensor([1, 3], dtype=torch.int32))
    assert torch.equal(lengths(mask, attention_mask=None), torch.tensor([3, 3], dtype=torch.int32))


@pytest.mark.parametrize('mask', [[[False, True, True]], [[True, False, True]], [[False, False, False]]])
def test_patch_mask_rejects_left_padding_holes_and_empty_frames(mask):
    with pytest.raises(ValueError, match='right-padded'):
        lengths(torch.tensor(mask))


@pytest.mark.parametrize('extra', [dict(q_offset=1), dict(kv_length=4),
                                  dict(use_vmap=True), dict(allow_is_bidirectional_skip=False)])
def test_custom_or_cached_masks_fail_closed(extra):
    with pytest.raises(ValueError, match='noncausal self-attention'):
        lengths(torch.ones(1, 3, dtype=torch.bool), **extra)


def test_arbitrary_dense_mask_cannot_bypass_length_translation():
    module = SimpleNamespace(is_causal=False)
    with pytest.raises(ValueError, match='key-length mask'):
        vision_attention(module, None, None, None, torch.zeros(1, 1, 3, 3), scaling=1.)
    with pytest.raises(ValueError, match='dropout=0'):
        vision_attention(module, None, None, None, None, scaling=1., dropout=.1)


def test_every_engine_route_binds_the_shared_vision_provider():
    # HF/FSDP binds it unconditionally, so both vLLM model routes (repository
    # model and native provider) must too, or rollout keeps SDPA vision.
    from pathlib import Path
    root = Path(__file__).resolve().parents[2] / 'src/invariant_kernel/integrations'
    for relative in ('transformers/gemma4/invariant_vision.py', 'vllm/gemma4/mm_provider.py',
                     'vllm/gemma4/modeling.py'):
        assert 'install_vision_attention(' in (root / relative).read_text(), relative
