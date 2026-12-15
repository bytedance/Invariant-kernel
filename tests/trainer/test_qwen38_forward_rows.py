# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Invocation isolation and dense/right-padding mapping contracts."""
from types import SimpleNamespace

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from invariant_kernel.integrations.transformers.qwen3_8.attention import _gdn_right_padded_lengths as _right_padded_lengths
from invariant_kernel.integrations.transformers.qwen3_8.row_metadata import prepare_rows, install_row_metadata


def test_rows_preserve_mapping_gradients_and_validate_once():
    mask = torch.tensor([[1, 1, 0], [1, 1, 1]])
    calls = []
    def validate(*args):
        calls.append(1)
        return _right_padded_lengths(*args)
    rows = prepare_rows(mask, 2, 3, 'cpu', validator=validate)
    x = torch.arange(12.).reshape(2, 3, 2).requires_grad_()
    packed = rows.pack(x)
    assert torch.equal(packed, torch.cat([x[0, :2], x[1, :3]]))
    assert rows.cu_seqlens.tolist() == [0, 2, 5]
    for _ in range(40):
        rows.validate_mask(mask, validate)
    assert len(calls) == 1
    dense = rows.scatter(packed)
    dense.sum().backward()
    assert torch.equal(x.grad, mask[..., None].expand_as(x))
    mask[0, 1] = 0
    with pytest.raises(RuntimeError, match='differs'):
        rows.validate_mask(mask, validate)


@pytest.mark.parametrize('mask', [torch.tensor([[0, 1, 1]]), torch.tensor([[1, 0, 1]])])
def test_bad_masks_rejected(mask):
    with pytest.raises(RuntimeError):
        prepare_rows(mask, 1, 3, 'cpu', validator=_right_padded_lengths)


def test_causal_metadata_is_invocation_owned_and_mask_version_checked():
    from invariant_kernel.integrations.transformers.qwen3_8.row_metadata import _ACTIVE_ROWS
    from invariant_kernel.integrations.transformers.qwen3_8.attention import _qsa_dense_metadata
    rows = prepare_rows(torch.tensor([[1, 1, 0]]), 1, 3, 'cpu', validator=_right_padded_lengths)
    mask = (torch.ones(3, 3, dtype=torch.bool).tril() & torch.tensor([1, 1, 0], dtype=torch.bool))[None, None]
    token = _ACTIVE_ROWS.set(rows)
    try:
        first = _qsa_dense_metadata(mask, 1, 3, mask.device)
        assert _qsa_dense_metadata(mask, 1, 3, mask.device) is first
        assert len(rows.qsa_masks) == 1
        mask[0, 0, 0, 1] = True
        with pytest.raises(RuntimeError, match='causal'):
            _qsa_dense_metadata(mask, 1, 3, mask.device)
    finally:
        _ACTIVE_ROWS.reset(token)


def test_checkpoint_metadata_is_per_invocation_and_positions_fail_closed():
    seen = []
    class Text(torch.nn.Module):
        def forward(self, input_ids=None, inputs_embeds=None, **kwargs):
            rows = kwargs['_qwen38_rows']
            def layer(x):
                seen.append(tuple(rows.lengths))
                return rows.scatter(rows.pack(x).sin())
            return checkpoint(layer, inputs_embeds, use_reentrant=False)
    text = Text()
    install_row_metadata(text, validator=_right_padded_lengths)
    x = torch.randn(2, 3, 2, requires_grad=True)
    first = text(inputs_embeds=x, attention_mask=torch.tensor([[1, 1, 0], [1, 1, 1]]))
    text(inputs_embeds=x, attention_mask=torch.ones(2, 3))
    first.sum().backward()
    assert seen == [(2, 3), (3, 3), (2, 3)]
    with pytest.raises(RuntimeError, match='packed position'):
        text(inputs_embeds=x, attention_mask=torch.ones(2, 3), position_ids=torch.tensor([[0, 1, 0], [0, 1, 2]]))
    with torch.inference_mode():
        text(inputs_embeds=torch.randn(2, 3, 2), attention_mask=torch.ones(2, 3))


def test_decoder_context_survives_checkpoint_and_cloudpickle():
    import cloudpickle
    from invariant_kernel.integrations.transformers.qwen3_8.row_metadata import current_rows
    seen = []
    class Layer(torch.nn.Module):
        def forward(self, x, **kwargs):
            rows = current_rows()
            seen.append(tuple(rows.lengths))
            return rows.scatter(rows.pack(x).sin())
    class Text(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.layers = torch.nn.ModuleList([Layer()])
        def forward(self, inputs_embeds=None, **kwargs):
            return checkpoint(self.layers[0], inputs_embeds, use_reentrant=False, **kwargs)
    text = Text(); install_row_metadata(text, validator=_right_padded_lengths)
    cloudpickle.dumps(text)
    x = torch.randn(2, 3, 2, requires_grad=True)
    y = text(inputs_embeds=x, attention_mask=torch.tensor([[1, 1, 0], [1, 1, 1]]))
    assert current_rows() is None
    text(inputs_embeds=x, attention_mask=torch.ones(2, 3))
    y.sum().backward()
    assert seen == [(2, 3), (3, 3), (2, 3)]
    assert current_rows() is None
