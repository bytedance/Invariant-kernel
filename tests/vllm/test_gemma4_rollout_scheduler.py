# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Gemma's explicit OFF policy must survive the native VeRL/vLLM boundary."""
import sys
from types import ModuleType, SimpleNamespace

import pytest

from invariant_kernel.integrations.vllm.contract import validate_gemma4_rollout_scheduler


@pytest.mark.parametrize("value", [True, None, 0])
def test_final_scheduler_rejects_missing_or_enabled_policy(value):
    with pytest.raises(RuntimeError, match="no-enable-chunked-prefill"):
        validate_gemma4_rollout_scheduler(SimpleNamespace(enable_chunked_prefill=value), invariant_enabled=True)


def test_final_scheduler_accepts_explicit_off_and_leaves_default_alone():
    validate_gemma4_rollout_scheduler(SimpleNamespace(enable_chunked_prefill=False), invariant_enabled=True)
    validate_gemma4_rollout_scheduler(SimpleNamespace(enable_chunked_prefill=True), invariant_enabled=False)


def test_gemma_preprocess_emits_negative_flag_and_rejects_opt_in(monkeypatch):
    from invariant_kernel.integrations.verl.gemma4.patches.vllm import _patch_verl_vllm_gemma4_invariant_compilation

    class Server:
        def _preprocess_engine_kwargs(self, kwargs):
            kwargs.setdefault("unrelated_option", 123)

    # Exercise patch ownership without importing/starting Ray or an engine.
    package = ModuleType("verl.workers.rollout.vllm_rollout")
    package.vllm_async_server = SimpleNamespace(vLLMHttpServer=Server)
    monkeypatch.setitem(sys.modules, "verl.workers.rollout.vllm_rollout", package)
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    _patch_verl_vllm_gemma4_invariant_compilation()
    first = Server._preprocess_engine_kwargs
    _patch_verl_vllm_gemma4_invariant_compilation()
    assert Server._preprocess_engine_kwargs is first
    server = Server()
    server.model_config = SimpleNamespace(hf_config=SimpleNamespace(model_type="gemma4"))
    server.config = SimpleNamespace(enable_chunked_prefill=False)
    kwargs = {}
    server._preprocess_engine_kwargs(kwargs)
    assert kwargs["enable_chunked_prefill"] is False
    assert kwargs["no_enable_chunked_prefill"] is True
    assert kwargs["unrelated_option"] == 123
    with pytest.raises(RuntimeError, match="does not admit chunked"):
        server._preprocess_engine_kwargs({"enable_chunked_prefill": True})
    server.config.enable_chunked_prefill = True
    with pytest.raises(RuntimeError, match="does not admit chunked"):
        server._preprocess_engine_kwargs({})
    server.model_config.hf_config.model_type = "qwen3_5"
    kwargs = {}
    server._preprocess_engine_kwargs(kwargs)
    assert kwargs == {"unrelated_option": 123}
