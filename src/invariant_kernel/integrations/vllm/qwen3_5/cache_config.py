# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Ordinary vLLM configuration for native Qwen3.5 partial-prefix caching.

No allocator, scheduler, hash lookup or retention implementation lives here.
C64 is the CPR arithmetic boundary; prefix_match_unit is independently chosen.
"""

from math import lcm

CPR_CHUNK = 64
DEFAULT_PREFIX_MATCH_UNIT = 128


def supports_mamba_cache_mode() -> bool:
    """Return True when the installed vLLM ``EngineArgs`` still exposes ``mamba_cache_mode``."""
    try:
        from vllm.engine.arg_utils import EngineArgs

        return "mamba_cache_mode" in getattr(EngineArgs, "__dataclass_fields__", {})
    except Exception:  # noqa: BLE001
        return False


def native_cache_options(*, enable_prefix_caching, prefix_match_unit=None, block_size=None):
    """Build engine arguments *before* vLLM resolves hybrid physical pages.

    The initial block size is an alignment floor, not the final manager page.
    vLLM rounds its physical page up using this floor. Setting only a finer
    hash unit after that rounding can violate native divisibility constraints.
    """
    block = CPR_CHUNK if block_size is None else block_size
    if type(block) is not int or block <= 0 or block % CPR_CHUNK:
        raise ValueError("Qwen3.5 block_size must be a positive multiple of CPR C64")
    options = dict(
        block_size=block,
        enable_prefix_caching=bool(enable_prefix_caching),
        mamba_block_size=None,
        mamba_ssm_cache_dtype="float32",
    )
    if supports_mamba_cache_mode():
        options["mamba_cache_mode"] = "align" if enable_prefix_caching else "none"
    if enable_prefix_caching:
        unit = DEFAULT_PREFIX_MATCH_UNIT if prefix_match_unit is None else prefix_match_unit
        if type(unit) is not int or unit <= 0 or unit % CPR_CHUNK:
            raise ValueError("Qwen3.5 prefix_match_unit must be a positive multiple of CPR C64")
        options.update(
            block_size=lcm(block, unit),
            prefix_match_unit=unit,
        )
        # Pinned vLLM 0.28 owns retention through
        # VLLM_PREFIX_CACHE_RETENTION_INTERVAL, not an EngineArgs field.
        # Preserve its default and any explicit caller policy. Finer prefix
        # matching does not require changing checkpoint retention.
    return options


def validate_native_prefix_config(cache, scheduler):
    """Fail closed on unsupported/unresolved engine configurations."""
    if not cache.enable_prefix_caching:
        return
    unit = getattr(cache, "prefix_match_unit", None)
    if type(unit) is not int or unit <= 0 or unit % CPR_CHUNK:
        raise ValueError(
            "native Qwen3.5 prefix caching requires prefix_match_unit to be a "
            "positive multiple of 64 (recommended 128); use a vLLM runtime "
            "with native partial-prefix support, or disable prefix caching"
        )
    block = cache.block_size
    if not block or block % unit or cache.mamba_block_size != block:
        raise ValueError("native Mamba/attention physical blocks must match and divide by prefix_match_unit")
    mode = getattr(
        cache,
        "mamba_cache_mode",
        "align" if cache.enable_prefix_caching else "none",
    )
    if mode != "align" or not scheduler.enable_chunked_prefill:
        raise ValueError("native partial-prefix caching requires Mamba align and chunked prefill")


def require_native_partial_prefix_api():
    """Check capabilities without installing replacements for native methods."""
    from vllm.config import CacheConfig
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, MambaManager

    if (
        "prefix_match_unit" not in getattr(CacheConfig, "__dataclass_fields__", {})
        or not callable(getattr(BlockPool, "cache_partial_block", None))
        or not getattr(FullAttentionManager, "supports_fine_grained_hash_lookup", False)
        or not getattr(MambaManager, "supports_fine_grained_hash_lookup", False)
    ):
        raise RuntimeError(
            "Qwen3.5 prefix caching requires native hybrid partial-prefix lookup/COW; "
            "this vLLM runtime is unsupported. Disable prefix caching; "
            "the plugin will not install a private cache manager."
        )
