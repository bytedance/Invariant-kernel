# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Fail-closed instantiated-graph checks for the sole initial model target."""

from __future__ import annotations

from typing import Any


def _text_config(config: Any) -> Any:
    getter = getattr(config, "get_text_config", None)
    if callable(getter):
        return getter()
    return getattr(config, "text_config", config)


def validate_config(config: Any) -> None:
    """Reject configurations outside the prepared 26B-A4B graph."""

    config = _text_config(config)
    expected = {
        "hidden_size": 2816,
        "num_hidden_layers": 30,
        "num_attention_heads": 16,
        "num_experts": 128,
        "top_k_experts": 8,
        "sliding_window": 1024,
        "hidden_size_per_layer_input": 0,
        "num_kv_shared_layers": 0,
        "attention_k_eq_v": True,
        "attention_bias": False,
    }
    mismatches = [
        f"{name}={getattr(config, name, None)!r}, expected {value!r}"
        for name, value in expected.items()
        if getattr(config, name, 0 if name in {"hidden_size_per_layer_input", "num_kv_shared_layers"} else None)
        != value
    ]
    expected_layers = tuple(
        "full_attention" if (index + 1) % 6 == 0 else "sliding_attention"
        for index in range(30)
    )
    if tuple(getattr(config, "layer_types", ())) != expected_layers:
        mismatches.append("layer_types must contain 25 sliding and 5 global layers")
    if mismatches:
        raise RuntimeError(
            "Unsupported Gemma 4 configuration:\n- " + "\n- ".join(mismatches)
        )


__all__ = ["validate_config"]
