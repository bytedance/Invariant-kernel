# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

from invariant_kernel.integrations.vllm.qwen3_8 import moe as qwen38_moe


ROOT = Path(__file__).resolve().parents[2]


def test_qwen38_moe_plugin_is_inert_until_enabled(monkeypatch) -> None:
    monkeypatch.delenv("VLLM_BATCH_INVARIANT", raising=False)
    qwen38_moe.register()
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "0")
    qwen38_moe.register()


def test_qwen38_moe_plugin_rejects_invalid_batch_invariant_flag(monkeypatch) -> None:
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "yes")
    with pytest.raises(RuntimeError, match="must be exactly 0 or 1"):
        qwen38_moe.register()


def test_qwen38_moe_plugin_installs_tp_and_moe_under_invariant_mode(monkeypatch) -> None:
    calls: list[str] = []
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    monkeypatch.setattr(
        "invariant_kernel.integrations.vllm.qwen3_8.tp.register",
        lambda: calls.append("tp"),
    )
    monkeypatch.setattr(
        "invariant_kernel.integrations.vllm.qwen3_8.moe_complete.install_qwen38_complete_moe",
        lambda: calls.append("moe"),
    )
    qwen38_moe.register()
    assert calls == ["tp", "moe"]


def test_qwen38_moe_plugin_entrypoint_is_separate() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    plugins = project["project"]["entry-points"]["vllm.general_plugins"]
    assert plugins["invariant_kernel_qwen38_moe"] == (
        "invariant_kernel.integrations.vllm.qwen3_8.moe:register"
    )
