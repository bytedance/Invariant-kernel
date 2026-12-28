# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Native vLLM CPU manager regressions, not a GPU runner/model gate.

Requires the native partial-prefix API (pinned vLLM 0.28.0/2cf0a). Cache
allocation, hashing, reference counts, lookup and COW decisions execute the
unmodified engine. The native copy helper executes on CPU tensors; this does
not establish GPU DMA, CUDA Graph, or runner lifecycle correctness.
"""
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("vllm")
from vllm.config import CacheConfig

if "prefix_match_unit" not in CacheConfig.__dataclass_fields__:
    pytest.skip("requires native vLLM partial-prefix API", allow_module_level=True)

import inspect
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, MambaManager
import vllm.v1.kv_cache_interface as kvi
from vllm.v1.kv_cache_interface import KVCacheConfig, MambaSpec
from vllm.v1.request import Request
from vllm.v1.worker.utils import copy_kv_cache_blocks_inplace

from invariant_kernel.integrations.vllm.qwen3_5.cache_config import (
    native_cache_options, require_native_partial_prefix_api,
)


@pytest.fixture(params=[None, "0"], autouse=True)
def native_retention_policy(monkeypatch, request):
    # Exercise both the untouched default and native semantic-only retention.
    # This pinned runtime owns the policy in envs, not KVCacheConfig.
    if request.param is None:
        monkeypatch.delenv("VLLM_PREFIX_CACHE_RETENTION_INTERVAL", raising=False)
    else:
        monkeypatch.setenv("VLLM_PREFIX_CACHE_RETENTION_INTERVAL", request.param)


@pytest.fixture(autouse=True)
def cpu_copy_index_buffers(monkeypatch):
    from vllm.utils import torch_utils

    # The native copy helper also stages its index tensor through async_tensor_h2d.
    # These fixtures hold CPU cache storage, so do not request CUDA-pinned host
    # memory just because vLLM was built for a CUDA platform. The native storage
    # copy, manager, hashing and COW implementations still execute unchanged.
    if hasattr(torch_utils, "PIN_MEMORY"):
        monkeypatch.setattr(torch_utils, "PIN_MEMORY", False)
    if hasattr(torch_utils, "is_pin_memory_available"):
        monkeypatch.setattr(torch_utils, "is_pin_memory_available", lambda: False)


def make_manager(unit, *, compact_two_payload=False):
    require_native_partial_prefix_api()
    initial = native_cache_options(enable_prefix_caching=True, prefix_match_unit=unit)["block_size"]
    min_tokens = 1048 if compact_two_payload else 2072
    physical = ((min_tokens + initial - 1) // initial) * initial
    shapes = ((12, 3), (2, 2, 4)) if compact_two_payload else ((12, 3), (2, 2, 4), (2, 2, 4))
    dtypes = (
        (torch.bfloat16, torch.float32)
        if compact_two_payload
        else (torch.bfloat16, torch.float32, torch.float32)
    )
    attn_spec_cls = getattr(kvi, "FullAttentionSpec", None) or kvi.AttentionSpec
    attn_spec = attn_spec_cls(
        block_size=physical, num_kv_heads=2, head_size=256, dtype=torch.bfloat16
    )
    mamba_kw = dict(block_size=physical, shapes=shapes, dtypes=dtypes)
    if "mamba_cache_mode" in inspect.signature(MambaSpec.__init__).parameters:
        mamba_kw["mamba_cache_mode"] = "align"
    mamba_spec = MambaSpec(**mamba_kw)
    group_spec_cls = getattr(kvi, "KVCacheGroupSpec", None)
    if group_spec_cls is not None:
        kv_cache_groups = [
            group_spec_cls(["attention"], attn_spec),
            group_spec_cls(["gdn"], mamba_spec),
        ]
    else:
        kv_cache_groups = [
            kvi.KVCacheGroup.from_layers(
                {"attention": FullAttentionManager.layer_config(attn_spec)}
            ),
            kvi.KVCacheGroup.from_layers(
                {"gdn": MambaManager.layer_config(mamba_spec, enable_prefix_caching=True)}
            ),
        ]
    config = KVCacheConfig(
        num_blocks=128, kv_cache_tensors=[], kv_cache_groups=kv_cache_groups
    )
    manager = KVCacheManager(config, max_model_len=16384, scheduler_block_size=physical,
                             hash_block_size=unit, enable_caching=True)
    assert manager.coordinator.enable_partial_hash_hits
    scheduler = SimpleNamespace(
        cache_config=SimpleNamespace(block_size=physical),
        scheduler_config=SimpleNamespace(long_prefill_token_threshold=0),
        max_num_scheduled_tokens=8192, use_eagle=False, use_eagle_block_drop=False,
        mamba_has_prefill_checkpoint_blocks=False, mamba_partial_cache_hit=True,
        mamba_shared_prefix_checkpoint=False, mamba_prefill_checkpoint_alignment=None,
        hash_block_size=unit, num_hash_lookahead_tokens=0,
    )
    # One packed CPU page image with distinct conv/(running/)entry payloads.
    pages = torch.full((128, 128), -97.0)
    return manager, scheduler, pages


@pytest.mark.parametrize("unit", [64, 128, 256])
def test_options_are_accepted_by_pinned_engine_args(unit):
    from vllm.engine.arg_utils import EngineArgs

    options = native_cache_options(enable_prefix_caching=True, prefix_match_unit=unit)
    args = EngineArgs(enable_chunked_prefill=True, **options)
    assert args.prefix_match_unit == unit
    assert args.block_size == unit
    if hasattr(args, "mamba_cache_mode"):
        assert args.mamba_cache_mode == "align"


def request(rid, length, unit, salt=None):
    params = SamplingParams(max_tokens=8192)
    params.update_from_generation_config({}, eos_token_id=99999)
    return Request(request_id=rid, prompt_token_ids=list(range(length)),
        sampling_params=params, pooling_params=None, cache_salt=salt,
        block_hasher=get_request_block_hasher(unit, sha256))


def apply_copies(manager, pages):
    copies, retained = manager.take_kv_cache_block_copies()
    copy_kv_cache_blocks_inplace([pages], pages.shape[0], copies)
    # Real scheduler fences these releases until worker completion; CPU DMA
    # above is synchronous, so the test has already reached that fence.
    manager.block_pool.free_blocks(retained)
    return copies


def test_native_copy_covers_pitched_conv_running_and_extra_entry_views():
    from vllm.model_executor.layers.mamba.mamba_utils import MambaStateCopyFuncCalculator
    from vllm.v1.core.kv_cache_utils import KVCacheBlockCopy

    storage = torch.full((8, 208), 91, dtype=torch.uint8)
    conv = storage[:, :72].view(torch.bfloat16).view(8, 3, 12)
    running = storage[:, 72:136].view(torch.float32).view(8, 2, 2, 4)
    entry = storage[:, 136:200].view(torch.float32).view(8, 2, 2, 4)
    conv[2].fill_(3)
    running[2].fill_(5)
    entry[2].fill_(7)
    before = storage[2].clone()
    conv_copy, temporal_copy = MambaStateCopyFuncCalculator.gated_delta_net_state_copy_func()
    for state, copy_fn in zip((conv, running, entry), (conv_copy, temporal_copy, temporal_copy)):
        spec = copy_fn(state, [2, 5], 0, 1)
        assert spec.start_addr == state[2].data_ptr()
        assert spec.num_elements == state[2].numel()
    copy_kv_cache_blocks_inplace([conv, running, entry, entry], 8, [KVCacheBlockCopy(2, 5)])
    assert torch.equal(storage[5], before)
    entry[5].fill_(13)
    assert torch.equal(storage[2], before)


def test_native_copy_covers_sm100_compact_two_payload_conv_and_entry_views():
    from vllm.model_executor.layers.mamba.mamba_utils import MambaStateCopyFuncCalculator
    from vllm.v1.core.kv_cache_utils import KVCacheBlockCopy

    storage = torch.full((8, 144), 91, dtype=torch.uint8)
    conv = storage[:, :72].view(torch.bfloat16).view(8, 3, 12)
    entry = storage[:, 72:136].view(torch.float32).view(8, 2, 2, 4)
    conv[2].fill_(3)
    entry[2].fill_(7)
    before = storage[2].clone()
    conv_copy, temporal_copy = MambaStateCopyFuncCalculator.gated_delta_net_state_copy_func()
    for state, copy_fn in zip((conv, entry), (conv_copy, temporal_copy)):
        spec = copy_fn(state, [2, 5], 0, 1)
        assert spec.start_addr == state[2].data_ptr()
        assert spec.num_elements == state[2].numel()
    copy_kv_cache_blocks_inplace([conv, entry], 8, [KVCacheBlockCopy(2, 5)])
    assert torch.equal(storage[5], before)
    entry[5].fill_(13)
    assert torch.equal(storage[2], before)


@pytest.mark.parametrize("compact_two_payload", [False, True])
@pytest.mark.parametrize("unit", [64, 128, 256])
@pytest.mark.parametrize("length", [383, 500, 1023, 3001])
def test_native_short_prefix_producer_cow_and_eight_branches(
    compact_two_payload, unit, length
):
    init_none_hash(sha256)
    manager, scheduler, pages = make_manager(
        unit, compact_two_payload=compact_two_payload
    )
    seed = request("seed", length, unit)
    hit, computed, _ = manager.get_computed_blocks(seed)
    assert computed == 0
    boundary = length // unit * unit
    scheduled = Scheduler._mamba_block_aligned_split(scheduler, seed, length)
    # Long prompts can stop at a physical boundary first.
    while seed.num_computed_tokens + scheduled < boundary:
        assert manager.allocate_slots(seed, scheduled) is not None
        seed.num_computed_tokens += scheduled
        manager.new_step_starts()
        scheduled = Scheduler._mamba_block_aligned_split(
            scheduler, seed, length - seed.num_computed_tokens)
    assert seed.num_computed_tokens + scheduled == boundary
    assert manager.allocate_slots(seed, scheduled) is not None
    ids = manager.get_blocks("seed").get_block_ids()
    source = ids[1][-1]
    pages[source, :36] = 3  # conv
    pages[source, 36:52] = 5  # running
    pages[source, 52:68] = 7  # exact FP32 entry, not reconstructed from running
    checkpoint = pages[source].clone()
    seed.num_computed_tokens = boundary
    manager.new_step_starts()
    assert manager.allocate_slots(seed, length - boundary) is not None
    copies = apply_copies(manager, pages)
    preserved = next(copy.dst_block_id for copy in copies if copy.src_block_id == source)
    assert manager.get_blocks("seed").get_block_ids()[1][-1] == source
    pages[source].fill_(-11)  # producer continues on its original writable page
    assert torch.equal(pages[preserved], checkpoint)
    seed.num_computed_tokens = length
    manager.new_step_starts()
    branches = []
    destinations = set()
    for i in range(8):
        branch = request(f"branch-{i}", length, unit)
        blocks, num_computed, _ = manager.get_computed_blocks(branch)
        assert num_computed == boundary
        assert blocks.get_block_ids()[1][-1] == preserved
        assert manager.allocate_slots(branch, length - boundary, num_computed, blocks) is not None
        apply_copies(manager, pages)
        dest = manager.get_blocks(branch.request_id).get_block_ids()[1][-1]
        assert dest not in destinations and dest != preserved
        assert torch.equal(pages[dest], checkpoint)
        destinations.add(dest)
        pages[dest].fill_(i + 20)
        assert torch.equal(pages[preserved], checkpoint)
        branches.append(branch)
        manager.new_step_starts()
    # Cache salt isolation and explicit reset are native, not a private hash map.
    assert manager.get_computed_blocks(request("salt", length, unit, "other"))[1] == 0
    for branch in branches:
        manager.free(branch)
    manager.free(seed)
    assert manager.reset_prefix_cache()
    assert manager.get_computed_blocks(request("reset", length, unit))[1] == 0


@pytest.mark.parametrize("length", [127, 128, 256, 512])
def test_native_exact_boundary_last_token_behavior_is_not_overridden(length):
    init_none_hash(sha256)
    manager, scheduler, pages = make_manager(128)
    seed = request("seed", length, 128)
    expected_checkpoint = (length - 1) // 128 * 128
    expected_first = expected_checkpoint if expected_checkpoint > 0 else length
    scheduled = Scheduler._mamba_block_aligned_split(scheduler, seed, length)
    assert scheduled == expected_first
    assert manager.allocate_slots(seed, scheduled) is not None
    if expected_checkpoint > 0:
        seed.num_computed_tokens = scheduled
        manager.new_step_starts()
        assert manager.allocate_slots(seed, length - scheduled) is not None
        apply_copies(manager, pages)
    manager.free(seed)
    manager.new_step_starts()
    # Native lookup always recomputes at least the last prompt token:
    # prompts <= 128 miss (0), while 256/512 hit at the preceding hash boundary (128/384).
    assert manager.get_computed_blocks(request("repeat", length, 128))[1] == expected_checkpoint
