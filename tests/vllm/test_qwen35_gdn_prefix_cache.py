# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

from __future__ import annotations

import torch
import pytest
from types import SimpleNamespace


def _state():
    from invariant_kernel.kernels.gdn.chunk_synced_state import (
        ChunkSyncedGDN,
    )

    state = ChunkSyncedGDN.__new__(ChunkSyncedGDN)
    state._native_prefix_cache = True
    state.chunk_size = 64
    state.entry_state = torch.zeros(4, 2, 3, dtype=torch.float32)
    state.ssm_state = torch.zeros_like(state.entry_state)
    state.conv_state = torch.zeros(4, 5, 3, dtype=torch.bfloat16)
    state.pos = torch.zeros(4, dtype=torch.int64)
    state._prefix_cache_conv = None
    state._prefix_cache_running = None
    state._prefix_cache_entry = None
    state._vllm_layer_prefix = None
    state._slot2row = {7: 1}
    state._entry_pos = {1: 64}
    state._row_pos = {1: 64}
    state._assign_many = lambda slots: [2 for _ in slots]
    return state


def test_native_prefix_page_keeps_stock_running_and_extra_entry_state() -> None:
    state = _state()
    cache_conv = torch.zeros(6, 5, 3, dtype=torch.bfloat16)
    cache_running = torch.zeros(6, 2, 3, dtype=torch.float32)
    cache_entry = torch.zeros(6, 2, 3, dtype=torch.float32)
    state.bind_native_prefix_cache(
        cache_conv,
        cache_running,
        cache_entry,
        layer_prefix="model.layers.0.linear_attn",
    )

    state.conv_state[1] = 3
    state.ssm_state[1] = 5
    state.entry_state[1] = 7
    assert state.publish_native_boundary_pages([7], [4], [64]) == 1
    assert torch.equal(cache_conv[4], state.conv_state[1])
    assert torch.equal(cache_running[4], state.ssm_state[1])
    assert torch.equal(cache_entry[4], state.entry_state[1])

    rows = state.adopt_native_prefix_cache([9], [4], [64])
    assert rows == [2]
    assert torch.equal(state.conv_state[2], cache_conv[4])
    assert torch.equal(state.ssm_state[2], cache_running[4])
    assert torch.equal(state.entry_state[2], cache_entry[4])
    assert int(state.pos[2]) == 64


def test_native_prefix_page_rejects_noncanonical_hit() -> None:
    state = _state()
    state.bind_native_prefix_cache(
        torch.zeros(6, 5, 3, dtype=torch.bfloat16),
        torch.zeros(6, 2, 3, dtype=torch.float32),
        torch.zeros(6, 2, 3, dtype=torch.float32),
        layer_prefix="model.layers.0.linear_attn",
    )
    try:
        state.adopt_native_prefix_cache([9], [4], [63])
    except RuntimeError as error:
        assert "canonical C=64 boundary" in str(error)
    else:
        raise AssertionError("noncanonical prefix hit was accepted")


def test_nonchunked_prefill_materializes_reusable_and_current_pages() -> None:
    state = _state()
    state.bind_native_prefix_cache(
        torch.zeros(6, 5, 3, dtype=torch.bfloat16),
        torch.zeros(6, 2, 3, dtype=torch.float32),
        torch.zeros(6, 2, 3, dtype=torch.float32),
        layer_prefix="model.layers.0.linear_attn",
    )
    x = torch.arange(128 * 5, dtype=torch.float32).reshape(128, 5)
    final = torch.full((2, 3), 128.0, dtype=torch.float32)
    previous = torch.full((2, 3), 64.0, dtype=torch.float32)

    state._publish_native_prefill_boundaries(
        cache_state_indices=None,
        materialized_cache_state_indices=(
            torch.tensor([1], dtype=torch.int32),
            torch.tensor([2], dtype=torch.int32),
        ),
        x=x,
        conv_before=torch.zeros(1, 5, 3, dtype=torch.bfloat16),
        rows=[1],
        qsl=[0, 128],
        pos0=[0],
        lens=[128],
        pass_seqs=[0],
        finals={0: final},
        prev_finals={0: previous},
    )

    assert torch.equal(state._prefix_cache_entry[2], final)
    assert torch.equal(state._prefix_cache_entry[1], previous)
    assert torch.equal(
        state._prefix_cache_running[1], previous.to(torch.bfloat16).float()
    )
    assert torch.equal(
        state._prefix_cache_conv[1], x[61:64].T.to(torch.bfloat16)
    )
    assert torch.equal(
        state._prefix_cache_conv[2], x[125:128].T.to(torch.bfloat16)
    )


def test_nonboundary_prefill_publishes_latest_reusable_boundary_page() -> None:
    state = _state()
    state.bind_native_prefix_cache(
        torch.zeros(6, 5, 3, dtype=torch.bfloat16),
        torch.zeros(6, 2, 3, dtype=torch.float32),
        torch.zeros(6, 2, 3, dtype=torch.float32),
        layer_prefix="model.layers.0.linear_attn",
    )
    x = torch.arange(130 * 5, dtype=torch.float32).reshape(130, 5)
    final = torch.full((2, 3), 128.0, dtype=torch.float32)

    state._publish_native_prefill_boundaries(
        cache_state_indices=None,
        materialized_cache_state_indices=(
            torch.tensor([1], dtype=torch.int32),
            torch.tensor([2], dtype=torch.int32),
        ),
        x=x,
        conv_before=torch.zeros(1, 5, 3, dtype=torch.bfloat16),
        rows=[1],
        qsl=[0, 130],
        pos0=[0],
        lens=[130],
        pass_seqs=[0],
        finals={0: final},
    )

    assert torch.equal(state._prefix_cache_entry[1], final)
    assert torch.count_nonzero(state._prefix_cache_entry[2]) == 0
    assert torch.equal(
        state._prefix_cache_running[1], final.to(torch.bfloat16).float()
    )
    assert torch.equal(
        state._prefix_cache_conv[1], x[125:128].T.to(torch.bfloat16)
    )


def test_vllm_align_accepts_materialized_prefill_without_chunked_scheduler() -> None:
    pytest.importorskip("vllm")
    from invariant_kernel.integrations.vllm.qwen3_5.prefix_cache import (
        install_qwen35_materialized_prefix_cache,
        materialized_prefill_enabled,
    )
    from vllm.model_executor.models.config import MambaModelConfig

    install_qwen35_materialized_prefix_cache()
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(model_type="qwen3_5_moe_text"),
            architecture="Qwen3_5MoeForCausalLM",
            supports_mamba_prefix_caching=False,
            max_model_len=256,
        ),
        cache_config=SimpleNamespace(
            enable_prefix_caching=True,
            mamba_cache_mode="align",
            mamba_block_size=64,
            block_size=64,
        ),
        scheduler_config=SimpleNamespace(enable_chunked_prefill=False),
    )
    MambaModelConfig.verify_and_update_config(config)
    assert config.scheduler_config.enable_chunked_prefill is False
    assert materialized_prefill_enabled()


def test_materialized_mamba_allocation_keeps_boundary_and_current_pages(
    monkeypatch,
) -> None:
    pytest.importorskip("vllm")
    from invariant_kernel.integrations.vllm.qwen3_5 import (
        prefix_cache as qwen35_prefix_cache,
    )
    from invariant_kernel.integrations.vllm.qwen3_5.prefix_cache import (
        install_qwen35_materialized_prefix_cache,
    )
    from vllm.v1.core.single_type_kv_cache_manager import MambaManager

    monkeypatch.setattr(qwen35_prefix_cache, "_MATERIALIZED_PREFILL_ENABLED", True)

    install_qwen35_materialized_prefix_cache()

    class Block:
        def __init__(self, block_id: int, *, null: bool = False):
            self.block_id = block_id
            self.is_null = null

    class Pool:
        def __init__(self):
            self.next_id = 10

        def get_new_blocks(self, count: int):
            result = [Block(i) for i in range(self.next_id, self.next_id + count)]
            self.next_id += count
            return result

    manager = MambaManager.__new__(MambaManager)
    manager.mamba_cache_mode = "align"
    manager.num_speculative_blocks = 0
    manager.block_size = 64
    manager._allocated_block_reqs = set()
    manager._partial_hit_reqs = {}
    manager._null_block = Block(0, null=True)
    manager.block_pool = Pool()
    manager.req_to_blocks = {"cold": [], "hit": [Block(4)]}
    manager.last_state_block_idx = {}

    cold = manager.allocate_new_blocks("cold", 130, 130)
    assert [b.block_id for b in cold] == [0, 10, 11]
    assert [b.block_id for b in manager.req_to_blocks["cold"]] == [0, 10, 11]

    hit = manager.allocate_new_blocks("hit", 200, 200)
    assert [b.block_id for b in hit] == [0, 12, 13]
    assert [b.block_id for b in manager.req_to_blocks["hit"]] == [4, 0, 12, 13]
    assert manager.last_state_block_idx["hit"] == 0


def test_materialized_boundary_does_not_inherit_large_attention_page(
    monkeypatch,
) -> None:
    from invariant_kernel.integrations.vllm.qwen3_5 import (
        prefix_cache as qwen35_prefix_cache,
    )
    from invariant_kernel.integrations.vllm.qwen3_5.prefix_cache import (
        _restore_materialized_mamba_boundary,
    )

    monkeypatch.setattr(qwen35_prefix_cache, "_MATERIALIZED_PREFILL_ENABLED", True)

    config = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(model_type="qwen3_5_moe_text")
        ),
        cache_config=SimpleNamespace(
            block_size=2112,
            mamba_block_size=2112,
            mamba_cache_mode="align",
        ),
    )
    _restore_materialized_mamba_boundary(config)
    assert config.cache_config.block_size == 2112
    assert config.cache_config.mamba_block_size == 64


def test_materialized_hybrid_lookup_uses_64_token_hash_unit(monkeypatch) -> None:
    pytest.importorskip("vllm")
    from invariant_kernel.integrations.vllm.qwen3_5 import (
        prefix_cache as qwen35_prefix_cache,
    )
    from invariant_kernel.integrations.vllm.qwen3_5.prefix_cache import (
        _enable_materialized_fine_grained_hits,
    )
    import inspect
    import vllm.v1.kv_cache_interface as kvi
    from vllm.v1.kv_cache_interface import MambaSpec

    attn_spec_cls = getattr(kvi, "FullAttentionSpec", None) or kvi.AttentionSpec
    monkeypatch.setattr(qwen35_prefix_cache, "_MATERIALIZED_PREFILL_ENABLED", True)

    mamba_kw = dict(
        shapes=((1,), (1,), (1,)),
        dtypes=(torch.bfloat16, torch.float32, torch.float32),
        block_size=64,
    )
    if "mamba_cache_mode" in inspect.signature(MambaSpec.__init__).parameters:
        mamba_kw["mamba_cache_mode"] = "align"
    mamba = MambaSpec(**mamba_kw)
    attention = attn_spec_cls(
        block_size=2112,
        num_kv_heads=2,
        head_size=256,
        dtype=torch.bfloat16,
    )
    manager = lambda block_size: SimpleNamespace(  # noqa: E731
        block_size=block_size,
        supports_fine_grained_hash_lookup=True,
    )
    coordinator = SimpleNamespace(
        kv_cache_config=SimpleNamespace(
            kv_cache_groups=(
                SimpleNamespace(kv_cache_spec=attention),
                SimpleNamespace(kv_cache_spec=mamba),
            )
        ),
        hash_block_size=64,
        single_type_managers=(manager(2112), manager(64)),
        enable_partial_hash_hits=False,
    )
    _enable_materialized_fine_grained_hits(coordinator)
    assert coordinator.enable_partial_hash_hits


def test_shared_v2_mamba_state_spec_pair_and_materialized_plan_lookup(monkeypatch) -> None:
    from invariant_kernel.integrations.vllm.gdn_v2_common import (
        gdn_mamba_state_dtypes,
        get_gdn_mamba_state_spec_pair,
    )
    from invariant_kernel.integrations.vllm.qwen3_5 import gdn_runtime as runtime
    from invariant_kernel.kernels.common import arch as arch_mod

    # Retired V1 lazy driver helpers must not linger in gdn_runtime.
    assert not hasattr(runtime, "resolve_gdn_groups")
    assert not hasattr(runtime, "install_chunk_synced_lazy_driver")
    assert not hasattr(runtime, "chunk_consistent_core")

    monkeypatch.setattr(arch_mod, "is_sm100", lambda _dev=None: True)
    assert get_gdn_mamba_state_spec_pair((8192, 3), (32, 128, 128)) == (
        (8192, 3),
        (32, 128, 128),
    )
    assert gdn_mamba_state_dtypes(torch.bfloat16) == (torch.bfloat16, torch.float32)

    monkeypatch.setattr(arch_mod, "is_sm100", lambda _dev=None: False)
    assert get_gdn_mamba_state_spec_pair((8192, 3), (32, 128, 128)) == (
        (8192, 3),
        (32, 128, 128),
        (32, 128, 128),
    )
    assert gdn_mamba_state_dtypes(torch.bfloat16) == (
        torch.bfloat16,
        torch.float32,
        torch.float32,
    )

    plan = (torch.tensor([1], dtype=torch.int32), torch.tensor([2], dtype=torch.int32))
    monkeypatch.setattr(runtime, "_GDN_GROUP_BY_PREFIX", {"model.layers.0.linear_attn": 0})
    monkeypatch.setattr(runtime, "_DRIVER_MATERIALIZED_PAGES", {0: plan})
    assert runtime._materialized_prefix_page_plan("model.layers.0.linear_attn") is plan
    with pytest.raises(RuntimeError, match="no raw cache group"):
        runtime._materialized_prefix_page_plan("model.layers.99.linear_attn")


def test_recurrent_wrapper_dispatch_preserves_materialized_page_plan(
    monkeypatch,
) -> None:
    from invariant_kernel.integrations.vllm.qwen3_5 import gdn_runtime as runtime
    from invariant_kernel.kernels.gdn import fused_split as gdn_fused_split
    from invariant_kernel.kernels.gdn.recurrent_state import RecurrentGDN

    captured = {}

    class FakeRecurrent(RecurrentGDN):
        def prefill(self, *args, **kwargs):
            captured.update(kwargs)
            return torch.zeros(2, 1, 1)

    state = FakeRecurrent.__new__(FakeRecurrent)
    state.num_v_heads = 1
    state.head_v_dim = 1
    md = SimpleNamespace(
        spec_sequence_masks=None,
        num_decodes=0,
        num_prefills=1,
        num_decode_tokens=0,
        num_actual_tokens=2,
        prefill_state_indices=object(),
        prefill_query_start_loc=object(),
    )
    monkeypatch.setattr(
        runtime,
        "_step_cpu",
        lambda *_args: {
            "pre_slots": [1],
            "pre_has_init": [False],
            "qsl": [0, 2],
            "conv_metadata": None,
        },
    )
    monkeypatch.setattr(gdn_fused_split, "defer_ab", lambda _state: True)
    page_plan = object()

    result = runtime.gdn_layer_core(
        state,
        md=md,
        mixed_qkv=torch.zeros(2, 1),
        a=torch.zeros(2, 1),
        b=torch.zeros(2, 1),
        materialized_cache_state_indices=page_plan,
    )

    assert result.shape == (2, 1, 1)
    assert captured["materialized_cache_state_indices"] is page_plan
