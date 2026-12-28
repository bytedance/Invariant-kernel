# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU mapping/lifecycle tests; device arithmetic is tested by the GPU probe."""

from types import SimpleNamespace
import inspect
import sys

import pytest
import torch

from invariant_kernel.integrations.vllm.qwen3_5.native_gdn import (
    GroupRows,
    NativeGDNWorkspace,
    NativePagedGDN,
    RequestTails,
)
from invariant_kernel.kernels.gdn.chunk_synced_state import (
    CHUNK_SYNCED_LAYERS,
    entry_read,
    entry_write,
    entry_zero,
)


@pytest.mark.parametrize("limit,expected_batches", [(32, [32, 32, 1]), (16, [16, 16, 16, 16, 1]), (0, [65])])
def test_native_resync_bounds_pending_rows_only(monkeypatch, limit, expected_batches):
    from invariant_kernel.integrations.vllm.qwen3_5 import native_gdn as native

    workspace = NativeGDNWorkspace.__new__(NativeGDNWorkspace)
    workspace._resync_rows = limit
    workspace.owner = SimpleNamespace(positions={})
    state = SimpleNamespace(_entry_pos={66: 64}, num_v_heads=32)
    workspace.states = {"layer": state}
    workspace.step = {str(row): (row, 63, 1) for row in range(1, 67)}
    workspace.step["not_boundary"] = (67, 64, 1)
    mapping = SimpleNamespace(prefill_host=object())
    workspace.groups = {"group": mapping}
    plan = workspace._resync_copy_plan = object()
    batches = []

    def resync(layers, pairs, *, copy_plan):
        assert layers == [state] and copy_plan is plan
        batches.append(pairs)
        state._entry_pos.update(pairs)

    monkeypatch.setattr(native, "layer_batched_resync", resync)
    workspace.finish()
    assert [len(batch) for batch in batches] == expected_batches
    assert [pair for batch in batches for pair in batch] == [(row, 64) for row in range(1, 66)]
    assert workspace.owner.positions == {**{str(row): 64 for row in range(1, 67)}, "not_boundary": 65}
    assert not workspace.step
    assert mapping.prefill_host is None
    workspace.finish()
    assert len(batches) == len(expected_batches)


@pytest.mark.parametrize("value", [-1, 1.5, "bad", True])
def test_invalid_native_resync_limit_fails_before_allocation(monkeypatch, value):
    from invariant_kernel.integrations.vllm.qwen3_5 import native_gdn as native

    monkeypatch.setattr(native, "_DEFAULT_NATIVE_RESYNC_ROWS", value)
    with pytest.raises(ValueError):
        NativeGDNWorkspace(SimpleNamespace())


def test_native_resync_respects_unchanged_state_pass_grid(monkeypatch):
    from invariant_kernel.integrations.vllm.qwen3_5 import native_gdn as native

    workspace = NativeGDNWorkspace.__new__(NativeGDNWorkspace)
    workspace._resync_rows = 0
    workspace.owner = SimpleNamespace(positions={})
    workspace.states = {str(i): SimpleNamespace(_entry_pos={}, num_v_heads=32) for i in range(30)}
    workspace.groups = {}
    workspace.step = {str(row): (row, 63, 1) for row in range(1, 257)}
    batches = []

    def resync(layers, pairs, **kwargs):
        assert len(layers) * len(pairs) * layers[0].num_v_heads <= 65535
        batches.append(len(pairs))

    monkeypatch.setattr(native, "layer_batched_resync", resync)
    workspace.finish()
    assert batches == [68, 68, 68, 52]


class _PrefillGroup:
    """A KV group stand-in. Not a SimpleNamespace: `native_prefill` keys its per-step plan cache
    on the group, and SimpleNamespace defines __eq__ and so is unhashable."""

    def decode_indices(self, *args):
        return None

    def host_prefill(self, md):
        return None          # no host mirror: the caller builds the triple from the tensors


def _prefill_fixture(monkeypatch, decodes):
    """One GDN layer's forward context, with the engine's own conv plan deliberately unusable.

    `nums_dict` here describes all non-speculative rows, decode included, which is why the
    prefill-only convolution invocation cannot reuse it.
    """
    metadata = SimpleNamespace(
        spec_sequence_masks=None, num_decode_tokens=decodes, num_decodes=decodes,
        num_prefills=1, num_actual_tokens=3 + decodes,
        non_spec_state_indices_tensor=torch.tensor([2], dtype=torch.int32),
        prefill_state_indices=torch.tensor([5], dtype=torch.int32),
        prefill_query_start_loc=torch.tensor([0, 3], dtype=torch.int32),
        prefill_has_initial_state=torch.tensor([True]),
        nums_dict={"includes_decode": decodes}, batch_ptr=object(),
        token_chunk_offset_ptr=object(),
    )
    context = SimpleNamespace(attn_metadata={"layer": metadata})
    monkeypatch.setitem(sys.modules, "vllm.forward_context", SimpleNamespace(
        get_forward_context=lambda: context,
    ))
    return metadata


def _conv_builder(monkeypatch, metadata, plan, builds):
    from invariant_kernel.kernels.gdn import packed_meta_cache

    def build(cu, *, cu_host, include_launch_args):
        assert cu is metadata.prefill_query_start_loc
        assert cu_host == [0, 3] and include_launch_args is False
        builds.append(cu_host)
        return plan

    monkeypatch.setattr(packed_meta_cache, "causal_conv1d_metadata", build)


@pytest.mark.parametrize("decodes", [0, 1])
def test_the_prefill_fallback_builds_its_own_convolution_plan_once(monkeypatch, decodes):
    """The unplanned path: vLLM would otherwise rebuild the conv grid inside every layer.

    With the plan knob off, `native_prefill` falls back to `_prefill_native`, which must still
    receive a conv plan built from the prefill slice's host offsets exactly once per metadata
    object however many layers call it.
    """
    from invariant_kernel.integrations.vllm.qwen3_5 import native_gdn as native
    from invariant_kernel.integrations.vllm.qwen3_5.native_gdn import native_forward_core

    monkeypatch.setattr(native, "_PREFILL_PLAN_ENABLED", False)
    metadata = _prefill_fixture(monkeypatch, decodes)
    plan, builds, calls = object(), [], []
    _conv_builder(monkeypatch, metadata, plan, builds)

    def prefill(*args, **kwargs):
        assert kwargs["conv_metadata"] is plan
        assert kwargs["prefill_query_start_loc"] is metadata.prefill_query_start_loc
        assert args[1] == [5] and args[-1] == [0, 3]
        assert args[2].shape[0] == 3
        calls.append(kwargs)
        return torch.full((3, 2, 2), 7.0)

    state = SimpleNamespace(
        _prefill_native=prefill,
        group=_PrefillGroup(),
        decode=lambda *args, **kwargs: torch.full((decodes, 2, 2), 5.0),
    )
    layer = SimpleNamespace(prefix="layer", _qwen35_native_state=state)
    output = torch.zeros(3 + decodes, 2, 2)
    for _ in range(2):
        native_forward_core(layer, torch.zeros(3 + decodes, 12),
                            torch.zeros(3 + decodes, 2),
                            torch.zeros(3 + decodes, 2), output)
    assert len(builds) == 1 and len(calls) == 2
    assert torch.all(output[decodes:] == 7)
    if decodes:
        assert torch.all(output[:decodes] == 5)


@pytest.mark.parametrize("decodes", [0, 1])
def test_the_planned_prefill_carries_its_own_conv_plan_and_builds_no_other(monkeypatch, decodes):
    """The default path: `NativePrefillPlan.build` already holds the conv grid.

    The fallback's builder must therefore never run, which is what keeps the two sources of host
    conv metadata from both paying for the same step.
    """
    from invariant_kernel.integrations.vllm.qwen3_5 import native_gdn as native

    monkeypatch.setattr(native, "_PREFILL_PLAN_ENABLED", True)
    metadata = _prefill_fixture(monkeypatch, decodes)
    fallback_plan, builds = object(), []
    _conv_builder(monkeypatch, metadata, fallback_plan, builds)

    planned = SimpleNamespace(conv_metadata=object(), matches=lambda state: True)
    built, planned_calls = [], []
    monkeypatch.setattr(native.NativePrefillPlan, "build",
                        classmethod(lambda cls, *args: built.append(args) or planned))

    def refuse(*args, **kwargs):
        raise AssertionError("the planned path must not fall back")

    state = SimpleNamespace(
        _prefill_native=refuse,
        _prefill_planned=lambda plan, x, a, b, output=None: planned_calls.append(plan) or torch.full((3, 2, 2), 7.0),
        group=_PrefillGroup(),
        decode=lambda *args, **kwargs: torch.full((decodes, 2, 2), 5.0),
    )
    layer = SimpleNamespace(prefix="layer", _qwen35_native_state=state)
    output = torch.zeros(3 + decodes, 2, 2)
    for _ in range(2):
        native.native_forward_core(layer, torch.zeros(3 + decodes, 12),
                                   torch.zeros(3 + decodes, 2),
                                   torch.zeros(3 + decodes, 2), output)
    # One plan per (metadata object, group) for both layer calls, and no fallback conv plan at all.
    assert len(built) == 1 and planned_calls == [planned, planned]
    assert builds == []
    assert not hasattr(metadata, "_qwen35_native_conv")
    assert torch.all(output[decodes:] == 7)


@pytest.fixture(autouse=True)
def cpu_copy_descriptor(monkeypatch):
    import invariant_kernel.kernels.gdn.resync_copy as copies
    monkeypatch.setattr(copies, "NativeResyncCopies", lambda states: SimpleNamespace(states=states))


def make_state(group=None, capacity=2):
    # Deliberately pitched pages, with independent running and entry payloads.
    storage = torch.full((9, 96), -17.0)
    running = storage[:, 8:24].view(9, 2, 2, 4)
    entry = storage[:, 32:48].view(9, 2, 2, 4)
    conv = torch.zeros(9, 12, 3, dtype=torch.bfloat16)
    group = group or GroupRows(capacity, 9, "cpu")
    tails = (
        torch.zeros(capacity + 1, 64, 1, 4, dtype=torch.bfloat16),
        torch.zeros(capacity + 1, 64, 2, 2, dtype=torch.bfloat16),
        torch.zeros(capacity + 1, 64, 2, dtype=torch.bfloat16),
        torch.zeros(capacity + 1, 64, 2, dtype=torch.bfloat16),
        torch.zeros(capacity + 1, dtype=torch.long),
    )
    state = NativePagedGDN(
        capacity=capacity, conv_state=conv, ssm_state=running, entry_state=entry,
        group=group, tails=tails, conv_weight=torch.zeros(12, 4), conv_bias=None,
        A_log=torch.zeros(2), dt_bias=torch.zeros(2), num_k_heads=1, num_v_heads=2,
        head_k_dim=4, head_v_dim=2, device="cpu",
    )
    return state, storage


def test_native_state_aliases_engine_pages_without_registering_private_pool():
    previous = list(CHUNK_SYNCED_LAYERS)
    state, storage = make_state()
    state.group.update({1: 5, 2: 3})
    assert not state.ssm_state.is_contiguous()
    assert state.ssm_state.untyped_storage().data_ptr() == storage.untyped_storage().data_ptr()
    assert state.entry_state.untyped_storage().data_ptr() == storage.untyped_storage().data_ptr()
    assert not hasattr(state, "slot2row")
    assert not hasattr(state, "_free")
    assert state._fused_split_append
    assert CHUNK_SYNCED_LAYERS == previous
    entry_write(state, [1], torch.full((1, 2, 2, 4), 7.0))
    assert torch.all(storage[5, 32:48] == 7)
    assert torch.all(storage[5, :32] == -17)
    assert torch.all(storage[5, 48:] == -17)
    assert torch.all(entry_read(state, [1]) == 7)
    entry_zero(state, [2])
    assert torch.count_nonzero(storage[3, 32:48]) == 0


def test_native_cow_relocation_keeps_tail_and_does_not_write_source():
    state, storage = make_state()
    state.group.update({1: 5})
    state.entry_state[5] = 9
    state.ssm_state[5] = 11
    state.conv_state[5] = 3
    state.k_buf[1, :17] = 4
    state.pos[1] = 81
    # Native preprocess copies all three page payloads. Only the address map
    # changes for the active request; no tail or recurrent state is adopted.
    for tensor in (state.conv_state, state.ssm_state, state.entry_state):
        tensor[7].copy_(tensor[5])
    source = storage[5].clone()
    state.group.update({1: 7})
    entry_write(state, [1], torch.full((1, 2, 2, 4), 15.0))
    assert torch.equal(storage[5], source)
    assert torch.all(state.entry_state[7] == 15)
    assert torch.all(state.k_buf[1, :17] == 4)
    assert state.pos[1] == 81
    assert state.group.page_to_row[5] == 0
    rows, _ = state._rows_pair(torch.tensor([7, 0, -1, 99]))
    assert rows.tolist() == [1, 0, 0, 0]


def test_bad_output_fails_before_state_mutation_and_releases_decode_indices():
    state, storage = make_state()
    before = storage.clone()
    with pytest.raises(ValueError, match="output requires"):
        state.decode(torch.tensor([5]), torch.zeros(1, 12, dtype=torch.bfloat16),
                     torch.zeros(1, 2), torch.zeros(1, 2),
                     indices=(torch.tensor([1]),) * 3,
                     output=torch.empty(1, 2, 3, dtype=torch.bfloat16))
    assert torch.equal(storage, before)
    assert state._shared_decode_indices is None


def test_group_mapping_rejects_writable_alias_and_preserves_fixed_addresses():
    group = GroupRows(2, 9, "cpu")
    pointers = (group.page_to_row.data_ptr(), group.row_to_page.data_ptr())
    group.update({1: 5, 2: 3})
    with pytest.raises(RuntimeError, match="share a writable"):
        group.update({1: 5, 2: 5})
    with pytest.raises(RuntimeError, match="null/out-of-range"):
        group.update({1: 0})
    group.update({1: 7})
    assert (group.page_to_row.data_ptr(), group.row_to_page.data_ptr()) == pointers
    assert group.page_to_row.tolist() == [0, 0, 0, 0, 0, 0, 0, 1, 0, 0]
    assert group.row_to_page.tolist() == [0, 7, 0]


def test_request_tails_capacity_preemption_resume_and_reuse():
    owner = RequestTails(1)
    row, fresh = owner.acquire("a", 0)
    assert fresh
    owner.positions["a"] = 81
    assert owner.acquire("a", 81) == (row, False)
    with pytest.raises(RuntimeError, match="capacity exhausted"):
        owner.acquire("b", 128)
    with pytest.raises(RuntimeError, match="tail position"):
        owner.acquire("a", 64)
    owner.release("a")
    with pytest.raises(RuntimeError, match="CPR boundary"):
        owner.acquire("a", 81)
    assert owner.acquire("a", 64) == (row, True)
    owner.reset()
    assert owner.acquire("b", 2112) == (row, True)


def make_workspace():
    import numpy as np

    first, _ = make_state()
    second, _ = make_state()
    workspace = NativeGDNWorkspace.__new__(NativeGDNWorkspace)
    workspace.owner = RequestTails(2)
    workspace.groups = {0: first.group, 1: second.group}
    workspace.states = {"first": first, "second": second}
    workspace.modules = {
        name: SimpleNamespace(A_log=state.A_log, dt_bias=state.dt_bias, tp_size=1,
                              conv1d=SimpleNamespace(weight=state.conv_weight, bias=None))
        for name, state in workspace.states.items()
    }
    workspace.step = {}
    workspace._mamba_host_tables = {
        0: np.array([[5, 7]], dtype=np.int32),
        1: np.array([[3, 8]], dtype=np.int32),
    }
    runner = SimpleNamespace(
        kv_cache_config=SimpleNamespace(kv_cache_groups=[
            SimpleNamespace(kv_cache_spec=SimpleNamespace(mamba_cache_mode="align", block_size=2112))
            for _ in range(2)
        ]),
    )
    input_batch = SimpleNamespace(
        num_reqs=1,
        req_ids=["a"],
        idx_mapping_np=np.array([0], dtype=np.intp),
        num_computed_tokens_np=np.array([0], dtype=np.int32),
        num_scheduled_tokens=np.array([1], dtype=np.int32),
        is_prefilling_np=np.array([True], dtype=np.bool_),
    )
    return workspace, runner, input_batch


def test_workspace_one_token_cold_prompt_and_group_specific_pages():
    import numpy as np

    assert not hasattr(NativeGDNWorkspace, "prepare")
    workspace, runner, input_batch = make_workspace()
    workspace.prepare_v2(runner, input_batch)
    assert workspace.groups[0].pages == {1: 5}
    assert workspace.groups[1].pages == {1: 3}
    for name, page in (("first", 5), ("second", 3)):
        assert torch.count_nonzero(workspace.states[name].ssm_state[page]) == 0
        assert torch.count_nonzero(workspace.states[name].entry_state[page]) == 0
    workspace.finish()  # position 1 does not require a boundary pass
    assert workspace.owner.positions == {"a": 1}
    input_batch.num_computed_tokens_np = np.array([1], dtype=np.int32)
    input_batch.is_prefilling_np = np.array([False], dtype=np.bool_)
    workspace.prepare_v2(runner, input_batch)
    assert workspace.step == {"a": (1, 1, 1)}


def test_workspace_wake_reset_reinitializes_empty_mapping_storage():
    workspace, _, _ = make_workspace()
    for group in workspace.groups.values():
        group.page_to_row.fill_(123)
        group.row_to_page.fill_(456)
    workspace.reset()
    for group in workspace.groups.values():
        assert torch.count_nonzero(group.page_to_row) == 0
        assert torch.count_nonzero(group.row_to_page) == 0


def test_workspace_reset_outside_profile_inference_mode_preserves_storage():
    # The GPU worker profiles under inference_mode, then initializes the real
    # KV cache (and later wakes it) outside that context. no_grad is not enough.
    with torch.inference_mode():
        workspace, _, _ = make_workspace()
        tensors = [state.pos for state in workspace.states.values()]
        tensors += [tensor for group in workspace.groups.values()
                    for tensor in (group.page_to_row, group.row_to_page)]
        for tensor in tensors:
            tensor.fill_(17)
    pointers = [tensor.data_ptr() for tensor in tensors]
    assert all(tensor.is_inference() for tensor in tensors)
    assert not torch.is_inference_mode_enabled()
    workspace.reset()
    workspace.reset()  # Wake must initialize even already-empty host mappings.
    assert all(torch.count_nonzero(tensor) == 0 for tensor in tensors)
    assert [tensor.data_ptr() for tensor in tensors] == pointers
    assert not torch.is_inference_mode_enabled()


def test_workspace_resumed_prefix_reads_native_copy_without_adoption():
    import numpy as np

    workspace, runner, input_batch = make_workspace()
    input_batch.num_computed_tokens_np = np.array([2112], dtype=np.int32)
    input_batch.is_prefilling_np = np.array([False], dtype=np.bool_)
    # Destination page column is 1 for the first token after the hit.
    for name, page in (("first", 7), ("second", 8)):
        workspace.states[name].entry_state[page] = 13
        workspace.states[name].ssm_state[page] = 17
    workspace.prepare_v2(runner, input_batch)
    assert workspace.groups[0].pages == {1: 7}
    assert workspace.groups[1].pages == {1: 8}
    for name in workspace.states:
        assert torch.all(entry_read(workspace.states[name], [1]) == 13)
        assert workspace.states[name].pos[1] == 2112
        assert workspace.states[name]._entry_pos[1] == 2112


def test_workspace_unbind_drops_profile_pages_and_layer_references():
    workspace, _, _ = make_workspace()
    for name, module in workspace.modules.items():
        module._qwen35_native_state = workspace.states[name]
    workspace.unbind()
    assert not workspace.states
    assert not workspace.groups
    assert not any(hasattr(module, "_qwen35_native_state") for module in workspace.modules.values())


def test_group_high_sentinel_never_aliases_last_real_page():
    group = GroupRows(2, 9, "cpu")
    group.update({1: 8})
    # Same clamp expression as the inherited GPU resolver.
    slots = torch.tensor([8, 9, 100000, -1, 0])
    rows = group.page_to_row[slots.clamp(0, group.page_to_row.numel() - 1)]
    assert rows.tolist() == [1, 0, 0, 0, 0]


def test_inherited_prefill_writes_native_pages_and_request_tail(monkeypatch):
    from invariant_kernel.kernels.gdn import ops as gdn_ops

    state, storage = make_state()
    state.group.update({1: 5})
    state.ssm_state[5] = 11
    state.entry_state[5] = 13
    state._row_pos[1] = 64
    state._entry_pos[1] = 64
    state.pos[1] = 64
    before = storage.clone()

    def conv(x, weight, bias, *, conv_states, cache_indices, **kwargs):
        assert cache_indices.tolist() == [5]
        conv_states[cache_indices.long()] = 7
        return x

    monkeypatch.setitem(sys.modules, "vllm.model_executor.layers.mamba.ops.causal_conv1d",
                        SimpleNamespace(causal_conv1d_fn=conv))

    def split(y, a, b):
        q = torch.ones(3, 1, 4, dtype=torch.bfloat16)
        return q, q * 2, torch.full((3, 2, 2), 3, dtype=torch.bfloat16), a, b

    state._split_qkv_raw = split

    def core(q, k, v, a, b, alog, bias, *, ssm_state, state_indices, cu_seqlens):
        # A deterministic provider stub isolates page mapping from arithmetic.
        assert state_indices[0, 0] == 1
        assert torch.all(ssm_state[1] == 11)
        ssm_state[1] += 3
        return v

    monkeypatch.setattr(gdn_ops, "gdn_native_core_kernel", core)
    a = torch.full((3, 2), 4, dtype=torch.bfloat16)
    b = torch.full((3, 2), 5, dtype=torch.bfloat16)
    output = state._prefill_native(
        torch.tensor([5]), [5], torch.zeros(3, 12, dtype=torch.bfloat16), a, b,
        [0, 3], has_initial_state=[True],
    )
    assert torch.all(output == 3)
    assert torch.all(state.ssm_state[5] == 14)
    assert torch.all(state.entry_state[5] == 13)
    assert torch.equal(storage[:5], before[:5])
    assert torch.equal(storage[6:], before[6:])
    assert torch.all(state.conv_state[5] == 7)
    assert torch.all(state.k_buf[1, :3] == 2)
    assert torch.all(state.v_buf[1, :3] == 3)
    assert torch.all(state.g_buf[1, :3] == 4)
    assert torch.all(state.b_buf[1, :3] == 5)
    assert state.pos[1] == 67


def test_finish_resync_addresses_each_layers_actual_group(monkeypatch):
    from invariant_kernel.kernels.gdn import (
        chunk_synced as gdn_chunk_synced,
        chunk_synced_state as gdn_chunk_synced_state,
    )

    workspace, runner, input_batch = make_workspace()
    workspace.prepare_v2(runner, input_batch)
    workspace.step = {"a": (1, 0, 64)}
    workspace.states["first"].entry_state[5] = 7
    workspace.states["second"].entry_state[3] = 11

    def prep(k, a, b, alog, bias):
        return k, a, b

    def boundary(q, k, v, g, beta, cu, chunk, *, initial_state, **kwargs):
        assert torch.all(initial_state[0] == 7)
        assert torch.all(initial_state[1] == 11)
        return None, initial_state + 0.125, None

    monkeypatch.setattr(gdn_chunk_synced, "native_matched_prep", prep)
    monkeypatch.setattr(gdn_chunk_synced_state, "chunk_boundary_states", boundary)
    workspace.finish()
    assert workspace.owner.positions == {"a": 64}
    assert not workspace.step
    assert torch.all(workspace.states["first"].entry_state[5] == 7.125)
    assert torch.all(workspace.states["second"].entry_state[3] == 11.125)
    assert torch.all(workspace.states["first"].ssm_state[5] == 7.125)
    assert workspace.states["first"]._entry_pos[1] == 64


def test_weight_reference_refresh_consumes_replaced_parameters_and_views():
    workspace, _, _ = make_workspace()
    layer = workspace.modules['first']
    state = workspace.states['first']
    old_view = state.conv_weight
    layer.A_log = torch.nn.Parameter(torch.full_like(state.A_log, 0.75))
    layer.dt_bias = torch.nn.Parameter(torch.full_like(state.dt_bias, 0.25))
    layer.conv1d.weight = torch.nn.Parameter(torch.arange(48.).view(12, 1, 4))
    layer.conv1d.bias = torch.nn.Parameter(torch.ones(12))
    state.refresh_weight_refs(layer)
    assert state.A_log is layer.A_log
    assert state.dt_bias is layer.dt_bias
    assert state.conv_bias is layer.conv1d.bias
    assert state.conv_weight.data_ptr() == layer.conv1d.weight.data_ptr()
    assert state.conv_weight.shape == (12, 4)
    assert state.conv_weight.data_ptr() != old_view.data_ptr()
    with torch.no_grad():
        layer.conv1d.weight.add_(1)
    assert torch.equal(state.conv_weight, layer.conv1d.weight.view(12, 4))
    # Wake also refreshes references even with an empty request map.
    layer.dt_bias = torch.nn.Parameter(torch.full_like(state.dt_bias, 0.5))
    workspace.reset()
    assert state.dt_bias is layer.dt_bias


def test_ordinary_prepare_does_not_refresh_weights_or_issue_tensor_operations():
    import numpy as np
    from torch.utils._python_dispatch import TorchDispatchMode

    workspace, runner, input_batch = make_workspace()
    workspace.prepare_v2(runner, input_batch)
    workspace.finish()
    input_batch.num_computed_tokens_np = np.array([1], dtype=np.int32)
    input_batch.is_prefilling_np = np.array([False], dtype=np.bool_)
    workspace.prepare_v2(runner, input_batch)
    views = {name: state.conv_weight for name, state in workspace.states.items()}

    class NoTensorOperations(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            raise AssertionError(f'ordinary prepare_v2 unexpectedly dispatched {func}')

    # Idempotent replay of exactly the same live scheduler input; first/cold
    # rows, page changes and resumes are covered by the existing mapping tests.
    with NoTensorOperations():
        workspace.prepare_v2(runner, input_batch)
    assert all(state.conv_weight is views[name] for name, state in workspace.states.items())


def test_batch_resync_default_and_tp1_only(monkeypatch):
    import invariant_kernel.kernels.gdn.resync_copy as copies
    plans = []
    def descriptor(states):
        plan = SimpleNamespace(states=states)
        plans.append(plan)
        return plan
    monkeypatch.setattr(copies, "NativeResyncCopies", descriptor)
    workspace, _, _ = make_workspace()
    workspace.reset()
    assert workspace._resync_copy_plan is plans[-1]
    assert plans[-1].states == list(workspace.states.values())
    first = workspace._resync_copy_plan
    workspace.reset()
    assert workspace._resync_copy_plan is not first
    for module in workspace.modules.values():
        module.tp_size = 2
    with pytest.raises(ValueError, match="TP1"):
        workspace.reset()


def test_refit_invalidates_copy_descriptor_generation_and_unbind_releases_it():
    workspace, _, _ = make_workspace()
    state = workspace.states["first"]
    generation = getattr(state, "_resync_copy_generation", 0)
    state.refresh_weight_refs(workspace.modules["first"])
    assert state._resync_copy_generation == generation + 1
    workspace._resync_copy_plan = object()
    workspace.unbind()
    assert workspace._resync_copy_plan is None
    assert not workspace.states


def test_native_prefill_plan_shares_geometry_across_groups_without_aliasing_pages(monkeypatch):
    from invariant_kernel.integrations.vllm.qwen3_5.native_gdn import (
        GroupRows,
        NativePrefillPlan,
    )

    conv_calls = []

    def fake_conv_meta(qsl_t, device=None):
        conv_calls.append(qsl_t.tolist())
        return {}, torch.zeros(1, dtype=torch.int32), torch.zeros(1, dtype=torch.int32)

    import vllm.v1.attention.backends.utils as vllm_attn_utils

    monkeypatch.setattr(vllm_attn_utils, "compute_causal_conv1d_metadata", fake_conv_meta)

    g0 = GroupRows(capacity=4, num_pages=16, device=torch.device("cpu"))
    g1 = GroupRows(capacity=4, num_pages=16, device=torch.device("cpu"))
    g0.update({1: 3, 2: 7})
    g1.update({1: 9, 2: 11})
    shared = {}
    g0.step_shared = shared
    g1.step_shared = shared

    def make_state(group, row_pos):
        return SimpleNamespace(
            group=group,
            _row_pos=dict(row_pos),
            _assign_many=lambda slots: [group.host_page_to_row[int(p)] for p in slots],
            state_rows=lambda rows_t: group.row_to_page[rows_t],
        )

    s0 = make_state(g0, {})
    s1 = make_state(g1, {})
    qsl = [0, 64, 140]  # two fresh sequences: spans (0..64) and (64..128) -> contiguous identity slice (0, 128)
    cu = torch.tensor(qsl, dtype=torch.int32)
    p0 = NativePrefillPlan.build(s0, [3, 7], qsl, [False, False], cu, torch.device("cpu"))
    p1 = NativePrefillPlan.build(s1, [9, 11], qsl, [False, False], cu, torch.device("cpu"))

    assert len(conv_calls) == 1
    assert p0.pack_slice == (0, 128)
    assert p1.pack_slice == (0, 128)
    assert p1.idx is p0.idx and p1.cu_seg is p0.cu_seg and p1.cup is p0.cup
    assert p1.conv_metadata is p0.conv_metadata
    assert p0.state_rows.tolist() == [3, 7]
    assert p1.state_rows.tolist() == [9, 11]
    assert p0.pass_state.tolist() == [3, 7]
    assert p1.pass_state.tolist() == [9, 11]
    assert p0.fresh_state.tolist() == [3, 7]
    assert p1.fresh_state.tolist() == [9, 11]

    # Continuation with nonzero chunk offset (r=10) must NOT use identity pack_slice.
    s0_cont = make_state(g0, {1: 10})
    p_cont = NativePrefillPlan.build(s0_cont, [3], [0, 70], [True], torch.tensor([0, 70], dtype=torch.int32), torch.device("cpu"))
    assert p_cont.pack_slice is None
    assert p_cont.pack_src.numel() == 64


def test_group_rows_host_prefill_checks_first_four_steps():
    from invariant_kernel.integrations.vllm.qwen3_5.native_gdn import GroupRows

    g = GroupRows(capacity=4, num_pages=16, device=torch.device("cpu"))
    g.prefill_host = ([3], [0, 5], [False])
    reads = []

    class CountingTensor:
        def __init__(self, values):
            self._values = values

        def tolist(self):
            reads.append(self._values)
            return list(self._values)

    md = SimpleNamespace(
        num_prefills=1,
        prefill_state_indices=CountingTensor([3]),
        prefill_query_start_loc=CountingTensor([0, 5]),
        prefill_has_initial_state=CountingTensor([False]),
    )
    for _ in range(4):
        assert g.host_prefill(md) == ([3], [0, 5], [False])
    assert len(reads) == 12  # 3 fields x 4 initial checks
    assert g.host_prefill(md) == ([3], [0, 5], [False])
    assert len(reads) == 12  # step 5 skips device read-back


def test_qwen35_mamba_spec_bind_and_copy_funcs_sm100_vs_non_sm100(monkeypatch):
    """SM100 compacts Qwen3.5 MambaSpec to 2 payloads (conv, entry); non-SM100 retains 3."""
    pytest.importorskip("vllm")
    from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
    from vllm.v1.kv_cache_interface import MambaSpec
    from vllm.v1.worker.gpu.model_states.mamba_hybrid import (
        validate_mamba_state_copy_funcs,
    )

    from invariant_kernel.integrations.vllm.qwen3_5.modeling import (
        Qwen3_5MoeForCausalLM,
        Qwen3_5MoeForConditionalGeneration,
        _InvariantGDN,
    )
    from invariant_kernel.kernels.common import arch as arch_mod

    hf_text = SimpleNamespace(
        linear_num_key_heads=16,
        linear_num_value_heads=32,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
    )
    vllm_cfg = SimpleNamespace(
        parallel_config=SimpleNamespace(tensor_parallel_size=1),
        model_config=SimpleNamespace(hf_text_config=hf_text, dtype=torch.bfloat16),
        cache_config=SimpleNamespace(
            mamba_cache_dtype="auto",
            mamba_ssm_cache_dtype="float32",
            use_replayssm=False,
        ),
        speculative_config=None,
        device_config=SimpleNamespace(device=torch.device("cpu")),
    )

    page_bytes_by_mode = {}
    for sm100_flag, expected_len, block_size in ((True, 2, 1152), (False, 3, 2176)):
        monkeypatch.setattr(arch_mod, "is_sm100", lambda device=None, _f=sm100_flag: _f)
        shapes = Qwen3_5MoeForCausalLM.get_mamba_state_shape_from_config(vllm_cfg)
        dtypes = Qwen3_5MoeForCausalLM.get_mamba_state_dtype_from_config(vllm_cfg)
        copies = Qwen3_5MoeForCausalLM.get_mamba_state_copy_func()
        assert Qwen3_5MoeForConditionalGeneration.get_mamba_state_shape_from_config(vllm_cfg) == shapes
        assert Qwen3_5MoeForConditionalGeneration.get_mamba_state_dtype_from_config(vllm_cfg) == dtypes
        assert Qwen3_5MoeForConditionalGeneration.get_mamba_state_copy_func() == copies
        assert len(shapes) == len(dtypes) == len(copies) == expected_len

        gdn = _InvariantGDN.__new__(_InvariantGDN)
        torch.nn.Module.__init__(gdn)
        gdn.tp_size = 1
        gdn.num_k_heads = 16
        gdn.num_v_heads = 32
        gdn.head_k_dim = 128
        gdn.head_v_dim = 128
        gdn.conv_kernel_size = 4
        gdn.num_spec = 0
        gdn.model_config = vllm_cfg.model_config
        gdn.cache_config = vllm_cfg.cache_config
        assert tuple(gdn.get_state_shape()) == shapes
        assert gdn.get_state_dtype() == dtypes

        mamba_kw = dict(
            shapes=shapes,
            dtypes=dtypes,
            block_size=block_size,
            mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
        )
        if "mamba_cache_mode" in inspect.signature(MambaSpec.__init__).parameters:
            mamba_kw["mamba_cache_mode"] = "align"
        spec = MambaSpec(**mamba_kw)
        validate_mamba_state_copy_funcs(
            {spec: [0]}, {MambaAttentionBackendEnum.GDN_ATTN: copies}
        )
        page_bytes_by_mode[sm100_flag] = spec.page_size_bytes

        # MambaBase.bind_kv_cache unpacks exact payload count and 16B-aligned entry view.
        raw_pages = torch.zeros((2, 1, 1, block_size * 2048), dtype=torch.uint8)
        gdn.bind_kv_cache(raw_pages)
        assert len(gdn.kv_cache) == expected_len
        assert gdn.kv_cache[-1].dtype is torch.float32
        assert gdn.kv_cache[-1].shape == (2, 32, 128, 128)
        assert gdn.kv_cache[-1].stride(0) % 4 == 0

    assert page_bytes_by_mode[True] == 32 * 128 * 128 * 4 + 8192 * 3 * 2
    assert page_bytes_by_mode[False] == 2 * 32 * 128 * 128 * 4 + 8192 * 3 * 2


def test_compact_two_payload_workspace_bind_lifecycle_and_fail_closed(monkeypatch):
    """2-payload (conv, entry) binds cleanly under Causal-WY and fails closed without it."""
    pytest.importorskip("vllm")
    import numpy as np
    from vllm.v1.kv_cache_interface import MambaSpec

    from invariant_kernel.integrations.vllm.qwen3_5 import native_gdn as native
    from invariant_kernel.kernels.gdn import causal_wy_prefill as cwy_prefill

    num_pages, cap = 8, 2
    conv = torch.full((num_pages, 3, 24), 2.0, dtype=torch.bfloat16)
    entry = torch.full((num_pages, 4, 2, 4), -5.0, dtype=torch.float32)
    group = GroupRows(cap, num_pages, "cpu")
    tails = (
        torch.zeros(cap + 1, 64, 2, 4, dtype=torch.bfloat16),
        torch.zeros(cap + 1, 64, 4, 2, dtype=torch.bfloat16),
        torch.zeros(cap + 1, 64, 4, dtype=torch.bfloat16),
        torch.zeros(cap + 1, 64, 4, dtype=torch.bfloat16),
        torch.zeros(cap + 1, dtype=torch.long),
    )

    # Non-SM100 / ineligible config must fail closed on 2-payload (ssm_state=None).
    with pytest.raises(ValueError, match="Compact 2-payload"):
        NativePagedGDN(
            capacity=cap,
            conv_state=conv.transpose(-1, -2),
            ssm_state=None,
            entry_state=entry,
            group=group,
            tails=tails,
            conv_weight=torch.zeros(24, 4, dtype=torch.bfloat16),
            conv_bias=None,
            A_log=torch.zeros(4),
            dt_bias=torch.zeros(4),
            num_k_heads=2,
            num_v_heads=4,
            head_k_dim=4,
            head_v_dim=2,
            device="cpu",
        )

    # Simulate SM100 Causal-WY eligibility on CPU to verify full 2-payload bind/prepare/finish.
    monkeypatch.setattr(cwy_prefill, "causal_wy_prefill_eligible", lambda **_kw: True)
    import vllm.model_executor.layers.mamba.mamba_utils as vllm_mamba_utils

    monkeypatch.setattr(vllm_mamba_utils, "is_conv_state_dim_first", lambda: False)

    layer = SimpleNamespace(
        _qwen35_native_pages=True,
        A_log=torch.zeros(2, dtype=torch.float32),
        dt_bias=torch.zeros(2, dtype=torch.float32),
        conv1d=SimpleNamespace(weight=torch.zeros(1024, 1, 4, dtype=torch.bfloat16), bias=None),
        num_k_heads=1,
        num_v_heads=2,
        tp_size=1,
        head_k_dim=128,
        head_v_dim=128,
        activation="silu",
        kv_cache=(
            torch.full((num_pages, 3, 1024), 3.0, dtype=torch.bfloat16),
            torch.full((num_pages, 2, 128, 128), 9.0, dtype=torch.float32),
        ),
    )
    mamba_kw = dict(
        shapes=((3, 1024), (2, 128, 128)),
        dtypes=(torch.bfloat16, torch.float32),
        block_size=1152,
    )
    if "mamba_cache_mode" in inspect.signature(MambaSpec.__init__).parameters:
        mamba_kw["mamba_cache_mode"] = "align"
    spec = MambaSpec(**mamba_kw)
    runner = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=cap),
        compilation_config=SimpleNamespace(static_forward_context={"gdn0": layer}),
        kv_cache_config=SimpleNamespace(
            kv_cache_groups=[SimpleNamespace(kv_cache_spec=spec, layer_names=["gdn0"])]
        ),
    )

    ws = NativeGDNWorkspace(runner)
    ws.bind(runner)
    ws._mamba_host_tables = {0: np.array([[4, 6]], dtype=np.int32)}
    st = ws.states["gdn0"]
    assert st.ssm_state is None
    assert st._causal_wy_mode is True
    assert st._cwy_state is not None
    assert ws._resync_copy_plan is None
    assert st.decode_state_rows(torch.tensor([4, 0, -1, 99], dtype=torch.int32), None).tolist() == [
        4,
        0,
        0,
        0,
    ]

    # Cold prepare_v2 zeroes conv_state, entry_state, and H_pool without touching ssm_state.
    ib_cold = SimpleNamespace(
        num_reqs=1,
        req_ids=["r0"],
        idx_mapping_np=np.array([0], dtype=np.intp),
        num_computed_tokens_np=np.array([0], dtype=np.int32),
        num_scheduled_tokens=np.array([64], dtype=np.int32),
        is_prefilling_np=np.array([True], dtype=np.bool_),
    )
    ws.prepare_v2(runner, ib_cold)
    assert torch.count_nonzero(st.conv_state[4]) == 0
    assert torch.count_nonzero(st.entry_state[4]) == 0
    assert torch.count_nonzero(st._cwy_state.H_pool[1]) == 0

    # Finish advances _entry_pos inline without calling layer_batched_resync.
    monkeypatch.setattr(
        native,
        "layer_batched_resync",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("Causal-WY must not call resync")),
    )
    ws.finish()
    assert st._entry_pos[1] == 64

    # Prefix-cache resume populates H_pool directly from the 2nd payload (entry_state).
    ws.release("r0")
    st.entry_state[6].fill_(3.5)
    ib_resume = SimpleNamespace(
        num_reqs=1,
        req_ids=["r0"],
        idx_mapping_np=np.array([0], dtype=np.intp),
        num_computed_tokens_np=np.array([1152], dtype=np.int32),
        num_scheduled_tokens=np.array([1], dtype=np.int32),
        is_prefilling_np=np.array([False], dtype=np.bool_),
    )
    ws.prepare_v2(runner, ib_resume)
    assert torch.all(st._cwy_state.H_pool[1] == torch.tensor(3.5, dtype=torch.bfloat16))

    # Disabling _causal_wy_mode on a 2-payload state must fail closed on decode.
    st._causal_wy_mode = False
    with pytest.raises(RuntimeError, match="Compact 2-payload"):
        st.decode(
            torch.tensor([6], dtype=torch.int32),
            torch.zeros(1, 1024, dtype=torch.bfloat16),
            torch.zeros(1, 2, dtype=torch.bfloat16),
            torch.zeros(1, 2, dtype=torch.bfloat16),
        )

    # Invalid kv_cache tuple lengths must fail closed in bind().
    layer.kv_cache = (layer.kv_cache[0],)
    with pytest.raises(ValueError, match="2-payload.*3-payload"):
        ws.bind(runner)
