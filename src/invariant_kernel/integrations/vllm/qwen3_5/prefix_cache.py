# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Historical C64 snapshot adapter, no longer installed by the Qwen3.5 plugin.

Retained for the old private-state diagnostic harnesses. New Qwen3.5 rollout
uses qwen35_native_gdn and unmodified native Mamba align management. Do not
install this adapter alongside that candidate.

Decouple Qwen3.5 GDN prefix snapshots from scheduler chunked prefill.

vLLM's Mamba ``align`` implementation normally materializes a cacheable state
only at the end of a scheduler step.  It consequently requires chunked
prefill and clips a prompt at the last cache boundary.  The invariant Qwen3.5
GDN provider can materialize that boundary from its internal CPR state pass in
the original, uncut prefill.  This module installs the small scheduler/cache
ownership adaptation needed to expose that capability without changing stock
Mamba models.

The adaptation is deliberately model- and environment-gated.  It keeps at
most three live state pages while a cache-hit continuation is executing:

* the source/hit page (until vLLM's native pre-copy has consumed it),
* the last boundary reusable by another request, and
* the current mutable/running page.

The model provider fills the latter two pages.  Hashing, eviction, COW,
preemption, and block-table ownership remain in vLLM.
"""

from __future__ import annotations

from ..gdn_v2_common import (
    GDN_CHUNK_SIZE,
    target_materialized_columns as _target_columns,
)

_MATERIALIZED_PREFILL_ENABLED = False
_installed = False


def set_materialized_prefill(enabled: bool) -> None:
    global _MATERIALIZED_PREFILL_ENABLED
    _MATERIALIZED_PREFILL_ENABLED = bool(enabled)


def materialized_prefill_enabled() -> bool:
    return _MATERIALIZED_PREFILL_ENABLED


def _is_qwen35_candidate(vllm_config) -> bool:
    text = getattr(vllm_config.model_config, "hf_text_config", None)
    return getattr(text, "model_type", None) == "qwen3_5_moe_text"


def _cache_mamba_mode(cache) -> str:
    return getattr(
        cache,
        "mamba_cache_mode",
        "align" if getattr(cache, "enable_prefix_caching", False) else "none",
    )


def _materialized_prefill_requested(vllm_config) -> bool:
    """Resolve the mode from config without relying on validator side effects."""

    return bool(
        _is_qwen35_candidate(vllm_config)
        and vllm_config.cache_config.enable_prefix_caching
        and _cache_mamba_mode(vllm_config.cache_config) == "align"
        and not vllm_config.scheduler_config.enable_chunked_prefill
    )


def _restore_materialized_mamba_boundary(vllm_config) -> None:
    """Keep GDN's logical snapshot interval independent of attention pages.

    vLLM enlarges the full-attention manager block until its physical page can
    hold one GDN state and then normally copies that token count into
    ``mamba_block_size``.  The shared allocation requires equal *bytes*, not
    equal token semantics.  Our state is materialized every canonical CPR
    chunk, while the attention manager may continue to aggregate 33 such hash
    units in one physical page.
    """

    if not (_is_qwen35_candidate(vllm_config) and materialized_prefill_enabled()):
        return
    cache = vllm_config.cache_config
    if _cache_mamba_mode(cache) != "align":
        return
    cache.mamba_block_size = GDN_CHUNK_SIZE


def _enable_materialized_fine_grained_hits(coordinator) -> None:
    """Enable the existing hybrid partial-tail path for FA-page > GDN-page.

    The local vLLM implementation already teaches both full attention and
    Mamba managers to cache and find an interior hash boundary.  Its admission
    predicate only recognizes the opposite geometry (Mamba page > hash unit).
    Qwen3.5 has Mamba == hash == 64 and a larger full-attention manager page.
    """

    if not materialized_prefill_enabled():
        return
    from vllm.v1.kv_cache_interface import MambaSpec

    groups = coordinator.kv_cache_config.kv_cache_groups

    def _is_aligned_mamba_group(group) -> bool:
        spec = getattr(group, "kv_cache_spec", None)
        if spec is None:
            specs = getattr(group, "kv_cache_specs", None)
            spec = next(iter(specs.values()), None) if specs else None
        if not isinstance(spec, MambaSpec):
            return False
        if hasattr(spec, "mamba_cache_mode"):
            aligned = spec.mamba_cache_mode == "align"
        else:
            params = getattr(getattr(group, "manager_config", None), "params", None)
            if params is not None and hasattr(params, "enable_prefix_caching"):
                aligned = bool(params.enable_prefix_caching)
            else:
                aligned = True
        return aligned and spec.block_size == coordinator.hash_block_size

    has_aligned_mamba = any(_is_aligned_mamba_group(group) for group in groups)
    has_larger_group = any(
        manager.block_size > coordinator.hash_block_size
        for manager in coordinator.single_type_managers
    )
    managers_support_it = all(
        manager.block_size == coordinator.hash_block_size
        or manager.supports_fine_grained_hash_lookup
        for manager in coordinator.single_type_managers
    )
    if has_aligned_mamba and has_larger_group and managers_support_it:
        coordinator.enable_partial_hash_hits = True


def install_qwen35_materialized_prefix_cache() -> None:
    """Install the Qwen-only Mamba-align lifecycle adaptation. Idempotent."""

    global _installed
    if _installed:
        return

    from vllm.model_executor.models.config import MambaModelConfig
    from vllm.platforms.interface import Platform
    from vllm.utils.math_utils import cdiv
    from vllm.v1.core.kv_cache_coordinator import HybridKVCacheCoordinator
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.core.single_type_kv_cache_manager import MambaManager
    from vllm.v1.kv_cache_interface import MambaSpec

    original_verify = MambaModelConfig.verify_and_update_config

    def _verify_and_update_config(cls, vllm_config) -> None:
        candidate = _is_qwen35_candidate(vllm_config)
        cache = vllm_config.cache_config
        scheduler = vllm_config.scheduler_config
        materialized = bool(
            candidate
            and cache.enable_prefix_caching
            and not scheduler.enable_chunked_prefill
        )
        # The upstream validator conflates "a cache boundary is materialized"
        # with "the scheduler split the prefill there".  Satisfy only that
        # assertion while the upstream normalization runs, then restore the
        # user's real scheduler policy.  Every other upstream check remains.
        if materialized:
            scheduler.enable_chunked_prefill = True
        try:
            original_verify(vllm_config)
        finally:
            if materialized:
                scheduler.enable_chunked_prefill = False
        resolved = bool(
            materialized
            and _cache_mamba_mode(cache) == "align"
            and cache.enable_prefix_caching
        )
        set_materialized_prefill(resolved)

    MambaModelConfig.verify_and_update_config = classmethod(
        _verify_and_update_config
    )

    original_align_hybrid = Platform._align_hybrid_block_size.__func__

    def _align_hybrid_block_size(cls, vllm_config, backend_cls) -> None:
        original_align_hybrid(cls, vllm_config, backend_cls)
        # Keep the attention block/page choice made above.  Only undo the
        # unrelated inference that a recurrent-state checkpoint must share its
        # token interval with that physical attention page.
        _restore_materialized_mamba_boundary(vllm_config)

    Platform._align_hybrid_block_size = classmethod(_align_hybrid_block_size)

    original_hybrid_init = HybridKVCacheCoordinator.__init__

    def _hybrid_init(self, *args, **kwargs) -> None:
        original_hybrid_init(self, *args, **kwargs)
        _enable_materialized_fine_grained_hits(self)

    HybridKVCacheCoordinator.__init__ = _hybrid_init

    original_scheduler_init = Scheduler.__init__

    def _scheduler_init(self, *args, **kwargs) -> None:
        original_scheduler_init(self, *args, **kwargs)
        # Scheduler construction can precede MambaModelConfig's validator in
        # the engine process. Resolve from the immutable user config here;
        # consulting the validator-populated environment latch would leave the
        # upstream 64-token forced split active because of initialization
        # order.
        if _materialized_prefill_requested(self.vllm_config):
            set_materialized_prefill(True)
            # The CPR prefill publishes the boundary itself.  Do not turn that
            # boundary into a second full-model forward.
            self.need_mamba_block_aligned_split = False
            self.mamba_partial_cache_hit = False

    Scheduler.__init__ = _scheduler_init

    if hasattr(MambaSpec, "max_memory_usage_bytes"):
        original_max_memory = MambaSpec.max_memory_usage_bytes

        def _max_memory_usage_bytes(self, vllm_config) -> int:
            if (
                _is_qwen35_candidate(vllm_config)
                and materialized_prefill_enabled()
                and _cache_mamba_mode(vllm_config.cache_config) == "align"
            ):
                # A cold prefill needs boundary+current.  A prefix-hit continuation
                # briefly also owns its source until native pre-copy completes.
                return self.page_size_bytes * (3 + self.num_speculative_blocks)
            return original_max_memory(self, vllm_config)

        MambaSpec.max_memory_usage_bytes = _max_memory_usage_bytes

    original_num_blocks = MambaManager.get_num_blocks_to_allocate

    def _get_num_blocks_to_allocate(
        self,
        request_id,
        num_tokens,
        new_computed_blocks,
        total_computed_tokens,
        num_local_computed_tokens,
        num_tokens_main_model,
        *args,
        apply_admission_cap=False,
        **kwargs,
    ):
        base = original_num_blocks(
            self,
            request_id,
            num_tokens,
            new_computed_blocks,
            total_computed_tokens,
            num_local_computed_tokens,
            num_tokens_main_model,
            *args,
            apply_admission_cap=apply_admission_cap,
            **kwargs,
        )
        mode = getattr(
            self,
            "mamba_cache_mode",
            "align" if getattr(self, "prefix_caching", False) else "none",
        )
        if (
            not materialized_prefill_enabled()
            or mode != "align"
            or request_id in self._allocated_block_reqs
            or self.num_speculative_blocks != 0
            or request_id in self._partial_hit_reqs
        ):
            return base

        req_blocks = self.req_to_blocks[request_id]
        cache_col, current_col = _target_columns(
            num_tokens_main_model, self.block_size
        )

        def _block_at(col):
            if col < 0:
                return None
            if col < len(req_blocks):
                return req_blocks[col]
            j = col - len(req_blocks)
            if j < len(new_computed_blocks):
                return new_computed_blocks[j]
            return None

        current = _block_at(current_col)
        current_missing = current is None or current.is_null
        cache = _block_at(cache_col)
        cache_missing = cache_col >= 0 and (cache is None or cache.is_null)
        # Upstream align already budgets the current running page.  Add only
        # the separately materialized reusable boundary page when absent.
        if cache_col != current_col and cache_missing:
            return base + 1
        if cache_col == current_col and cache_missing and not current_missing:
            return base + 1
        return base

    MambaManager.get_num_blocks_to_allocate = _get_num_blocks_to_allocate

    original_allocate = MambaManager.allocate_new_blocks

    def _allocate_new_blocks(
        self, request_id, num_tokens, num_tokens_main_model, *args, **kwargs
    ):
        mode = getattr(
            self,
            "mamba_cache_mode",
            "align" if getattr(self, "prefix_caching", False) else "none",
        )
        if (
            not materialized_prefill_enabled()
            or mode != "align"
            or request_id in self._allocated_block_reqs
            or self.num_speculative_blocks != 0
            or request_id in self._partial_hit_reqs
        ):
            return original_allocate(
                self, request_id, num_tokens, num_tokens_main_model, *args, **kwargs
            )

        req_blocks = self.req_to_blocks[request_id]
        prev_len = len(req_blocks)
        num_required = cdiv(num_tokens_main_model, self.block_size)
        if num_required <= 0:
            return []
        cache_col, current_col = _target_columns(
            num_tokens_main_model, self.block_size
        )
        while len(req_blocks) < num_required:
            req_blocks.append(self._null_block)

        targets = sorted({c for c in (cache_col, current_col) if c >= 0})
        missing = [c for c in targets if req_blocks[c].is_null]
        new_blocks = self.block_pool.get_new_blocks(len(missing))
        for col, block in zip(missing, new_blocks, strict=True):
            req_blocks[col] = block

        if prev_len > 0:
            # A prefix hit is represented as null dummies followed by its one
            # real state page.  Native preprocess_mamba consumes that page
            # before the next scheduler pass is allowed to release it.
            self.last_state_block_idx[request_id] = prev_len - 1
        self._allocated_block_reqs.add(request_id)
        return req_blocks[prev_len:]

    MambaManager.allocate_new_blocks = _allocate_new_blocks
    _installed = True


__all__ = [
    "install_qwen35_materialized_prefix_cache",
    "materialized_prefill_enabled",
    "set_materialized_prefill",
]
