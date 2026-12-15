# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU orchestration tests; real CUDA/HF qualification uses the bounded probe."""

from contextlib import nullcontext
from types import MethodType

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from invariant_kernel.integrations.transformers.qwen3_8 import attention as adapter


def _mask_from_ids(ids, mask):
    # Independent membership oracle, including negative padding slots.
    positions = torch.arange(mask.shape[-1], device=mask.device)
    allowed = (ids[..., None] == positions).any(-2).unsqueeze(1)
    if mask.dtype == torch.bool:
        return allowed
    return torch.where(allowed, 0.0, torch.finfo(mask.dtype).min).to(mask.dtype)


@pytest.mark.parametrize("dtype", [torch.bool, torch.float32, torch.bfloat16])
def test_saved_mask_preserves_zero_tail_and_padding(dtype):
    ids = torch.tensor([[[0, -1, -1], [1, 0, -1], [1, 0, -1]]], dtype=torch.int32)
    mask = torch.zeros(1, 1, 3, 3, dtype=dtype)
    actual = adapter._qsa_selected_mask(ids.flatten(0, 1), mask)
    torch.testing.assert_close(actual, _mask_from_ids(ids, mask), rtol=0, atol=0)


class _Indexer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.index_qk_proj = torch.nn.Linear(4, 4, bias=False)

    def forward(self, *args, **kwargs):
        raise AssertionError("slow native indexer must not execute")


class _Attention(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.indexer = _Indexer()
        self.q_proj = torch.nn.Linear(4, 4, bias=False)
        self.k_proj = torch.nn.Linear(4, 4, bias=False)
        self.v_proj = torch.nn.Linear(4, 4, bias=False)
        self.o_proj = torch.nn.Linear(4, 4, bias=False)
        for linear in (self.indexer.index_qk_proj, self.q_proj, self.k_proj, self.v_proj):
            linear._qwen38_original_projection_forward = linear.forward
        self.o_proj._qwen38_original_o_projection_forward = self.o_proj.forward
        self._qwen38_original_qsa_forward = self.forward
        self._qwen38_qsa_parameter_names = tuple(n for n, _ in self.named_parameters())
        self.forward = MethodType(adapter._qsa_attention_forward, self)

    def fixed_route_body(self, x, selected_mask, mask):
        if mask.dtype == torch.bool:
            mask = torch.where(mask, 0.0, torch.finfo(x.dtype).min)
        if selected_mask.dtype == torch.bool:
            selected_mask = torch.where(selected_mask, 0.0, torch.finfo(x.dtype).min)
        q, k, v = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        scores = q @ k.transpose(-1, -2)
        probabilities = (scores + mask[:, 0] + selected_mask[:, 0]).softmax(-1)
        return self.o_proj(probabilities @ v)

    def forward(self, hidden_states, position_embeddings, attention_mask, past_key_values=None):
        selected = self.indexer(hidden_states, position_embeddings, attention_mask, past_key_values)
        return self.fixed_route_body(hidden_states, selected, attention_mask), None


@pytest.mark.parametrize("checkpointed", [False, True])
@pytest.mark.parametrize("hooks", [False, True])
@pytest.mark.parametrize("mask_kind", ["dense", "padding", "none"])
@pytest.mark.parametrize("padded", [False, True])
def test_backward_uses_each_invocations_route_and_checkpoint_reenters_fast_forward(
    monkeypatch, checkpointed, hooks, mask_kind, padded
):
    torch.manual_seed(31)
    module = _Attention()
    x = torch.randn(1, 5, 4, requires_grad=True)
    length = 3 if padded and mask_kind != 'none' else 5
    padding = (torch.arange(5)[None] < length).to(torch.int64)
    allowed = torch.ones(5, 5, dtype=torch.bool).tril() & padding.bool()
    mask = torch.where(allowed, 0.0, torch.finfo(torch.float32).min)[None, None]
    forward_mask = mask
    if mask_kind != "dense":
        hf = pytest.importorskip('transformers.models.qwen4_exp.modeling_qwen4_exp')
        module.config = hf.Qwen4ExpTextConfig()
        module.config._attn_implementation = 'sdpa'
        forward_mask = padding if mask_kind == 'padding' else None
    # Two forwards before backward use different routes. No module-level route
    # cache may let the second invocation overwrite the first one's selection.
    ids = (
        torch.tensor([[[0], [0], [0], [0], [0]]], dtype=torch.int32),
        torch.arange(5, dtype=torch.int32).clamp_max(length - 1).reshape(1, 5, 1),
    )
    calls = []

    def fast_forward(owner, hidden, pos, attention_mask, *, return_selected=False):
        route = ids[int(pos[0].item())]
        calls.append(int(pos[0].item()))
        output = owner.fixed_route_body(hidden, _mask_from_ids(route, mask), mask)
        return (output, route.flatten(0, 1)) if return_selected else output

    monkeypatch.setattr(adapter, "_qsa_contiguous_forward", fast_forward)
    leaves = (x, *module.parameters())
    ref = sum(module.fixed_route_body(x, _mask_from_ids(route, mask), mask).square().sum() for route in ids)
    expected = torch.autograd.grad(ref, leaves, allow_unused=True)
    packed_ids = []

    def pack(tensor):
        if tensor.dtype == torch.int32:
            packed_ids.append(tensor.clone())
        return tensor.clone()

    hook_context = torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t) if hooks else nullcontext()
    with hook_context:
        outputs = []
        for i in range(2):
            def run(hidden, route_id=i):
                return module(hidden, (torch.tensor(route_id), torch.tensor(0)), forward_mask)[0]
            outputs.append(checkpoint(run, x, use_reentrant=False) if checkpointed else run(x))
        actual = torch.autograd.grad(sum(y.square().sum() for y in outputs), leaves, allow_unused=True)
    for reference, candidate in zip(expected, actual, strict=True):
        if reference is None:
            assert candidate is None
        else:
            torch.testing.assert_close(candidate, reference, rtol=0, atol=0)
    assert calls.count(0) == calls.count(1) == (2 if checkpointed else 1)
    assert "forward" not in module.indexer.__dict__
    assert actual[1] is None  # Discrete indexer Parameter remains unused.
    if hooks and not checkpointed:
        assert len(packed_ids) == 2


@pytest.mark.parametrize("instance_override", [False, True])
def test_saved_route_override_restored_after_exception(instance_override):
    module = _Attention()
    if instance_override:
        module.indexer.forward = lambda *args: "original instance override"
    original = module.indexer.forward
    with pytest.raises(RuntimeError, match="graph build failed"):
        with adapter._qsa_saved_route_indexer(
            module, torch.tensor([[0]], dtype=torch.int32), torch.zeros(1, 1, 1, 1)
        ):
            assert isinstance(module.indexer(), torch.Tensor)
            raise RuntimeError("graph build failed")
    assert module.indexer.forward == original
    assert ("forward" in module.indexer.__dict__) == instance_override
