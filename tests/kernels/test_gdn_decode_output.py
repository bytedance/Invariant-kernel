# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU rejection/dispatch checks; numerical evidence belongs to the GPU probe."""
from types import SimpleNamespace

import pytest
import torch

from invariant_kernel.kernels.gdn.output import validate_decode_output


def test_output_rejects_alias_including_differently_typed_storage():
    source = torch.empty(64, dtype=torch.float32)
    output = source.view(torch.bfloat16).view(1, 1, 128)
    with pytest.raises(ValueError, match="overlap"):
        validate_decode_output(output, output.shape, torch.empty_like(output), source)


@pytest.mark.parametrize("kind", ["shape", "dtype", "stride", "alignment", "grad"])
def test_output_rejects_invalid_destination(kind):
    reference = torch.empty(2, 4, 8, dtype=torch.bfloat16)
    output = torch.empty_like(reference)
    if kind == "shape":
        output = output.flatten()
    elif kind == "dtype":
        output = output.float()
    elif kind == "stride":
        output = torch.empty(2, 8, 4, dtype=reference.dtype).transpose(1, 2)
    elif kind == "alignment":
        output = torch.empty(65, dtype=reference.dtype)[1:].view_as(reference)
    elif kind == "grad":
        output.requires_grad_()
    with pytest.raises(ValueError, match="output requires"):
        validate_decode_output(output, reference.shape, reference)


def test_output_accepts_aligned_caller_slice_without_caching_address():
    reference = torch.empty(2, 4, 8, dtype=torch.bfloat16)
    for _ in range(2):
        output = torch.empty(4, 4, 8, dtype=reference.dtype)[1:3]
        validate_decode_output(output, reference.shape, reference)


def test_recurrent_core_forwards_pure_decode_destination():
    from invariant_kernel.integrations.vllm.qwen3_5.gdn_runtime import recurrent_core

    calls = []
    output = torch.empty(2, 4, 8)
    state = SimpleNamespace(decode=lambda *a, **kw: calls.append(kw) or kw["output"])
    md = SimpleNamespace(spec_sequence_masks=None, num_decodes=2, num_prefills=0,
                         num_decode_tokens=2, num_actual_tokens=2,
                         non_spec_state_indices_tensor=torch.tensor([3, 1]))
    result = recurrent_core(state, md, torch.empty(2, 16), torch.empty(2, 4),
                            torch.empty(2, 4), output=output)
    assert result is output and calls[0]["output"] is output


def test_mixed_output_request_fails_before_decode():
    from invariant_kernel.integrations.vllm.qwen3_5.gdn_runtime import recurrent_core

    md = SimpleNamespace(spec_sequence_masks=None, num_decodes=1, num_prefills=1,
                         num_decode_tokens=1, num_actual_tokens=3)
    with pytest.raises(ValueError, match="pure decode"):
        recurrent_core(SimpleNamespace(), md, torch.empty(3, 16), torch.empty(3, 4),
                       torch.empty(3, 4), output=torch.empty(3, 4, 8))


@pytest.mark.parametrize("prefills", [0, 1])
def test_private_pool_runtime_uses_caller_only_for_pure_decode(monkeypatch, prefills):
    import sys
    from invariant_kernel.integrations.vllm.qwen3_5 import gdn_runtime as runtime
    from invariant_kernel.integrations.vllm.qwen3_8 import gdn as q38_gdn
    from invariant_kernel.integrations.vllm.qwen3_8 import prefix_cache as q38_pc
    from invariant_kernel.kernels.gdn.chunk_synced_state import ChunkSyncedGDN

    assert not hasattr(runtime, "_isoexec_forward_core")
    assert not hasattr(runtime, "_get_layer_state")

    state = object.__new__(ChunkSyncedGDN)
    state._prefix_pages_bound = lambda: False
    md = SimpleNamespace(num_prefills=prefills, num_actual_tokens=2)
    calls = []

    def core(*args, **kwargs):
        destination = kwargs["output"]
        calls.append(destination)
        if destination is not None:
            destination.fill_(3)
            return destination
        return torch.full((2, 4, 8), 5.0)

    monkeypatch.setitem(
        sys.modules,
        "vllm.forward_context",
        SimpleNamespace(get_forward_context=lambda: SimpleNamespace(attn_metadata={"test": md})),
    )
    monkeypatch.setattr(runtime, "gdn_metadata", lambda *a, **kw: md)
    monkeypatch.setattr(runtime, "_materialized_prefix_page_plan", lambda prefix: None)
    monkeypatch.setattr(runtime, "gdn_layer_core", core)
    monkeypatch.setattr(q38_gdn, "_get_qwen38_layer_state", lambda layer: state)
    monkeypatch.setattr(q38_pc, "chunked_prefix_page_plan", lambda prefix: None)
    monkeypatch.setattr(q38_pc, "is_dummy_capture_step", lambda: False)
    output = torch.zeros(3, 4, 8)
    q38_gdn._qwen38_forward_core(
        SimpleNamespace(prefix="test"),
        torch.empty(2, 16),
        torch.empty(2, 4),
        torch.empty(2, 4),
        output,
    )
    assert calls[0] is None if prefills else calls[0].data_ptr() == output.data_ptr()
    assert torch.all(output[:2] == (5 if prefills else 3))
    assert torch.count_nonzero(output[2]) == 0
