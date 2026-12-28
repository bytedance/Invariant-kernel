# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

from types import SimpleNamespace

import pytest

from invariant_kernel.integrations.vllm.qwen3_5.cache_config import (
    native_cache_options,
    validate_native_prefix_config,
)


@pytest.mark.parametrize(
    "num_ssm_states,unit,physical",
    [
        # Non-SM100 CPR 3-payload: conv + running + entry.
        (2, 64, 2112),
        (2, 128, 2176),
        (2, 256, 2304),
        # SM100 Causal-WY compact 2-payload: conv + entry (halves FP32 state pages).
        (1, 64, 1088),
        (1, 128, 1152),
        (1, 256, 1280),
    ],
)
def test_matching_granularity_is_not_physical_page_size(num_ssm_states, unit, physical):
    options = native_cache_options(enable_prefix_caching=True, prefix_match_unit=unit)
    assert options["block_size"] == unit
    # Exact TP1 35B payload geometry: num_ssm_states FP32 32x128x128 states plus BF16 conv.
    payload = num_ssm_states * 32 * 128 * 128 * 4 + 8192 * 3 * 2
    attention_bytes_per_token = 2 * 2 * 256 * 2
    alignment = options["block_size"]
    resolved = ((payload + alignment * attention_bytes_per_token - 1)
                // (alignment * attention_bytes_per_token)) * alignment
    assert resolved == physical
    assert options["prefix_match_unit"] == unit
    assert options["mamba_block_size"] is None
    assert "prefix_cache_retention_interval" not in options
    options.update(block_size=resolved, mamba_block_size=resolved)
    validate_native_prefix_config(SimpleNamespace(**options), SimpleNamespace(enable_chunked_prefill=True))


def test_default_128_and_cache_off_does_not_require_new_engine_fields():
    assert native_cache_options(enable_prefix_caching=True)["prefix_match_unit"] == 128
    off = native_cache_options(enable_prefix_caching=False)
    assert off["block_size"] == 64
    if "mamba_cache_mode" in off:
        assert off["mamba_cache_mode"] == "none"
    assert "prefix_match_unit" not in off
    assert "prefix_cache_retention_interval" not in off
    validate_native_prefix_config(SimpleNamespace(**off), SimpleNamespace())


@pytest.mark.parametrize("unit", [0, -64, 32, 65, True, 128.0])
def test_reject_non_cpr_match_boundaries(unit):
    with pytest.raises(ValueError, match="prefix_match_unit"):
        native_cache_options(enable_prefix_caching=True, prefix_match_unit=unit)


def test_alignment_floor_preserves_explicit_block_constraint():
    options = native_cache_options(enable_prefix_caching=True, block_size=192)
    assert options["block_size"] == 384


@pytest.mark.parametrize("retention", [None, "0", "4352"])
def test_native_retention_policy_is_owned_by_vllm(monkeypatch, retention):
    import os

    name = "VLLM_PREFIX_CACHE_RETENTION_INTERVAL"
    if retention is None:
        monkeypatch.delenv(name, raising=False)
    else:
        monkeypatch.setenv(name, retention)
    options = native_cache_options(enable_prefix_caching=True)
    assert "prefix_cache_retention_interval" not in options
    assert os.environ.get(name) == retention


@pytest.mark.parametrize("change", [
    {"prefix_match_unit": None}, {"prefix_match_unit": 32},
    {"block_size": 2112, "mamba_block_size": 2112},
    {"mamba_block_size": 128}, {"mamba_cache_mode": "all"},
])
def test_resolved_config_fails_closed(change):
    options = native_cache_options(enable_prefix_caching=True)
    options.update(block_size=2176, mamba_block_size=2176)
    options.update(change)
    with pytest.raises(ValueError):
        validate_native_prefix_config(SimpleNamespace(**options), SimpleNamespace(enable_chunked_prefill=True))


def test_prefix_requires_native_chunked_scheduler():
    options = native_cache_options(enable_prefix_caching=True)
    options.update(block_size=2176, mamba_block_size=2176)
    with pytest.raises(ValueError, match="chunked prefill"):
        validate_native_prefix_config(SimpleNamespace(**options), SimpleNamespace(enable_chunked_prefill=False))
