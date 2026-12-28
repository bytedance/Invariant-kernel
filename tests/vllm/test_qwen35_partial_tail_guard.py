# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""A prompt ending on a hash boundary must COW its Mamba partial tail exactly once.

Replays the scheduler calls that the 2048-trajectory Qwen3.5 arm makes for a
128-token prompt under async scheduling (block 2176, prefix unit 128): the
prefill allocation, then the first decode allocation and the t0 delivery, both
of which pass ``cache_blocks`` a count capped back to the boundary.
"""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("vllm")

from vllm.v1.core.block_pool import BlockPool  # noqa: E402
from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id  # noqa: E402
from vllm.v1.core.single_type_kv_cache_manager import MambaManager  # noqa: E402
from vllm.v1.kv_cache_interface import MambaSpec  # noqa: E402

from invariant_kernel.integrations.vllm.qwen3_5 import partial_tail as qwen35_partial_tail  # noqa: E402

BLOCK = 2176
UNIT = 128
BOUNDARY = 128
PROMPT = 129


def _manager():
    import inspect
    import vllm.v1.kv_cache_interface as kvi

    pool = BlockPool(num_gpu_blocks=16, enable_caching=True, hash_block_size=UNIT)
    mamba_kw = dict(
        block_size=BLOCK,
        shapes=((4, 4), (2, 2), (2, 2)),
        dtypes=(torch.bfloat16, torch.float32, torch.float32),
    )
    if "mamba_cache_mode" in inspect.signature(MambaSpec.__init__).parameters:
        mamba_kw["mamba_cache_mode"] = "align"
    spec = MambaSpec(**mamba_kw)
    if hasattr(MambaManager, "layer_config") and hasattr(kvi, "KVCacheGroup"):
        group = kvi.KVCacheGroup.from_layers(
            {"gdn": MambaManager.layer_config(spec, enable_prefix_caching=True)}
        )
        manager = MambaManager(
            group, block_pool=pool, enable_caching=True, kv_cache_group_id=0, scheduler_block_size=BLOCK
        )
    else:
        manager = MambaManager(
            spec, block_pool=pool, enable_caching=True, kv_cache_group_id=0, scheduler_block_size=BLOCK
        )
    return pool, manager


def _request():
    return SimpleNamespace(
        request_id="r0",
        num_prompt_tokens=PROMPT,
        num_computed_tokens=0,
        block_hashes=[b"prompt-128"],
        all_token_ids=list(range(PROMPT)),
        lora_request=None,
        shared_prefix_boundary=0,
    )


def _cache_blocks(manager, request, num_tokens):
    try:
        return manager.cache_blocks(request, num_tokens, replay_boundaries=())
    except TypeError:
        return manager.cache_blocks(request, num_tokens)


def _replay(manager, request):
    """Prefill to the boundary, complete final prompt token, then stale boundary callbacks."""
    [page] = manager.allocate_new_blocks(request.request_id, BOUNDARY, BOUNDARY)
    _cache_blocks(manager, request, BOUNDARY)  # allocate_slots: endpoint 128
    request.num_computed_tokens = BOUNDARY  # _update_after_schedule

    # The COW destination lives off the block table; it shows up as a copy.
    assert manager.allocate_new_blocks(request.request_id, BOUNDARY + 1, BOUNDARY + 1) == []
    first = manager.take_pending_cow_copies()
    _cache_blocks(manager, request, BOUNDARY)  # capped by request.num_tokens (in flight)
    request.num_computed_tokens = BOUNDARY + 1
    _cache_blocks(manager, request, BOUNDARY)  # stale callback: num_computed - placeholders

    assert manager.allocate_new_blocks(request.request_id, BOUNDARY + 2, BOUNDARY + 2) == []
    second = manager.take_pending_cow_copies()
    return page, first, second


@pytest.fixture
def restore_manager():
    original = MambaManager._cache_partial_tail_block
    installed = qwen35_partial_tail._installed
    unwrapped = original
    while hasattr(unwrapped, "__wrapped__"):
        unwrapped = unwrapped.__wrapped__
    MambaManager._cache_partial_tail_block = unwrapped
    qwen35_partial_tail._installed = False
    try:
        yield
    finally:
        MambaManager._cache_partial_tail_block = original
        qwen35_partial_tail._installed = installed


def test_unguarded_vllm_re_registers_and_copies_the_advanced_page(restore_manager):
    pool, manager = _manager()
    page, first, second = _replay(manager, _request())
    [(src, cow)] = first
    assert src is page
    # Upstream behavior this guard exists for: a second COW of the live page,
    # taken after decode advanced it, published under the prompt's hash.
    [(src2, stale)] = second
    assert src2 is page
    key = make_block_hash_with_group_id(b"prompt-128", 0)
    assert pool.cached_block_hash_to_block.contain(key, stale.block_id)


def test_guard_keeps_the_single_boundary_copy(restore_manager):
    qwen35_partial_tail._installed = False
    qwen35_partial_tail.install_partial_tail_registration_guard()
    qwen35_partial_tail.install_partial_tail_registration_guard()  # idempotent
    pool, manager = _manager()
    page, first, second = _replay(manager, _request())
    [(src, cow)] = first
    assert src is page
    assert second == []
    key = make_block_hash_with_group_id(b"prompt-128", 0)
    assert pool.get_cached_block(b"prompt-128", [0]) == [cow]
    assert not pool.cached_block_hash_to_block.contain(key, page.block_id)
    assert request_not_producer(manager)


def request_not_producer(manager):
    return "r0" not in manager._partial_hit_reqs and "r0" not in manager._producer_partial_tail_reqs


def test_guard_keeps_the_first_registration(restore_manager):
    qwen35_partial_tail._installed = False
    qwen35_partial_tail.install_partial_tail_registration_guard()
    pool, manager = _manager()
    request = _request()
    [page] = manager.allocate_new_blocks(request.request_id, BOUNDARY, BOUNDARY)
    _cache_blocks(manager, request, BOUNDARY)
    assert pool.get_cached_block(b"prompt-128", [0]) == [page]
    assert manager._partial_hit_reqs["r0"] == (0, page)
