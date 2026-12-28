# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""The real VeRL sleep policy survives Qwen installation and old Ray classes."""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from invariant_kernel.integrations.verl.qwen3_5.patches.vllm import (
    _patch_qwen35_hybrid_sleep,
)


@pytest.mark.parametrize("old_wrapper", [False, True])
@pytest.mark.parametrize("adapter,mtp,level", [(False, False, 2), (True, False, 1), (False, True, 1)])
def test_native_policy_and_encoder_reset(old_wrapper, adapter, mtp, level):
    server_module = pytest.importorskip("verl.workers.rollout.vllm_rollout.vllm_async_server")
    native = server_module.vLLMHttpServer._sleep_hybrid

    class Server:
        _sleep_hybrid = native
        _resolve_sleep_level = server_module.vLLMHttpServer._resolve_sleep_level
        _engine_sleep = server_module.vLLMHttpServer._engine_sleep
        _get_engine_kwargs_key = server_module.vLLMHttpServer._get_engine_kwargs_key

    if old_wrapper:
        async def obsolete(self):
            raise AssertionError("obsolete level1 override executed")
        obsolete._qwen35_level1_patched = True
        obsolete._original_sleep_hybrid = native
        Server._sleep_hybrid = obsolete

    _patch_qwen35_hybrid_sleep(Server)
    _patch_qwen35_hybrid_sleep(Server)
    assert Server._sleep_hybrid is native
    server = Server()
    # A prior test can install the Q38 worker's model-aware wrapper. Real VeRL
    # servers always carry this config; include it so the same fixture also
    # checks that an installed Q38 wrapper delegates the Q35 policy unchanged.
    server.model_config = SimpleNamespace(
        hf_config=SimpleNamespace(model_type="qwen3_5"),
        lora={},
    )
    server.config = SimpleNamespace(
        mtp=SimpleNamespace(enable=mtp, enable_rollout=mtp),
        external_kv_cache_invalidation="reset",
    )
    server.lora_as_adapter = adapter
    server.engine = SimpleNamespace(sleep=AsyncMock(), reset_encoder_cache=AsyncMock())
    asyncio.run(server._sleep_hybrid())
    server.engine.sleep.assert_awaited_once_with(level=level)
    server.engine.reset_encoder_cache.assert_awaited_once_with()
