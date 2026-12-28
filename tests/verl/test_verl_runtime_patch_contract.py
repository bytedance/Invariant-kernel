# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

from __future__ import annotations

import asyncio
import importlib
import sys
from types import ModuleType

import pytest
import torch


def test_media_helper_imports_resolve(monkeypatch) -> None:
    from invariant_kernel.integrations.transformers.gemma4 import processor_media
    from invariant_kernel.integrations.verl.gemma4.patches import media

    compute_fps_sample_indices, parse_optional_float = (
        media._get_video_sampling_helpers()
    )

    assert compute_fps_sample_indices(4, 4, 2.0, 1.0) == [0, 2]
    assert parse_optional_float("") is None

    processor = type("Gemma4Processor", (), {})()
    processor.video_processor = object()
    patched: list[object] = []
    monkeypatch.setattr(
        processor_media,
        "patch_video_processor_for_variable_frames",
        patched.append,
    )

    media._patch_gemma4_video_processor_for_variable_frames(processor)

    assert patched == [processor.video_processor]


def test_gemma4_vllm_client_sends_raw_placeholder_prompt(monkeypatch) -> None:
    LLMServerClient = pytest.importorskip("verl.workers.rollout.llm_server").LLMServerClient

    from invariant_kernel.integrations.verl.gemma4.patches import (
        multimodal_prompt,
    )

    received = {}

    async def fake_generate(self, request_id, *, prompt_ids, image_data=None, **kwargs):
        received["prompt_ids"] = prompt_ids
        received["image_data"] = image_data
        return "ok"

    from invariant_kernel.integrations.verl.gemma4.patches import common

    monkeypatch.setattr(LLMServerClient, "generate", fake_generate)
    monkeypatch.setitem(common._GEMMA4_ROUTE_FLAGS, "collapse_vllm_image_prompts", True)
    multimodal_prompt._patch_verl_gemma4_vllm_multimodal_prompt()

    expanded = [2, 255999, *([258880] * 256), 258882, 9]
    client = object.__new__(LLMServerClient)
    result = asyncio.run(
        client.generate(
            "request",
            prompt_ids=expanded,
            image_data=[object()],
            sampling_params={},
        )
    )

    assert result == "ok"
    assert received["prompt_ids"] == [2, 258880, 9]
    assert len(received["image_data"]) == 1


def test_external_lib_import_applies_runtime_patch(monkeypatch) -> None:
    external_lib = "invariant_kernel.integrations.verl.gemma4.verl"
    orchestrator_name = (
        "invariant_kernel.integrations.verl.gemma4.patches.orchestrator"
    )
    calls: list[str] = []

    orchestrator = ModuleType(orchestrator_name)

    def apply_gemma4_verl_patches() -> None:
        calls.append("applied")

    orchestrator.apply_gemma4_verl_patches = apply_gemma4_verl_patches
    monkeypatch.setitem(sys.modules, orchestrator_name, orchestrator)
    monkeypatch.delitem(sys.modules, external_lib, raising=False)

    module = importlib.import_module(external_lib)

    assert calls == ["applied"]
    assert module.apply_gemma4_verl_patches is apply_gemma4_verl_patches
    monkeypatch.delitem(sys.modules, external_lib)


def test_gemma4_task_runner_replays_patch_before_original_run(monkeypatch) -> None:
    from invariant_kernel.integrations.verl.gemma4 import task_runner
    from invariant_kernel.integrations.verl.gemma4.patches import orchestrator

    calls: list[str] = []

    class FakeTaskRunner:
        def run(self, config):
            calls.append(f"run:{config.name}")
            return "ok"

    monkeypatch.setattr(
        orchestrator,
        "apply_gemma4_verl_patches",
        lambda: calls.append("patch"),
    )
    # The fake patch set does not enable batch invariance; keep every-step old log-probs.
    task_runner.patch_gemma4_task_runner_bootstrap(FakeTaskRunner)

    from omegaconf import OmegaConf

    config = OmegaConf.create(
        {
            "name": "config",
            "old_logprob_every": 1,
            "actor_rollout_ref": {"rollout": {"temperature": 0.7}},
        }
    )
    assert FakeTaskRunner().run(config) == "ok"
    assert calls == ["patch", "run:config"]
    rejected = OmegaConf.create(
        {
            "old_logprob_every": 1,
            "actor_rollout_ref": {"rollout": {"temperature": 1.0, "top_p": 0.9}},
        }
    )
    with pytest.raises(RuntimeError, match="does not support rollout top_p"):
        FakeTaskRunner().run(rejected)
    assert calls == ["patch", "run:config"]


def test_qwen35_external_lib_import_applies_runtime_patch(monkeypatch) -> None:
    external_lib = "invariant_kernel.integrations.verl.qwen3_5.verl"
    orchestrator_name = (
        "invariant_kernel.integrations.verl.qwen3_5.patches.orchestrator"
    )
    calls: list[str] = []

    orchestrator = ModuleType(orchestrator_name)

    def apply_qwen35_verl_patches() -> None:
        calls.append("applied")

    orchestrator.apply_qwen35_verl_patches = apply_qwen35_verl_patches
    monkeypatch.setitem(sys.modules, orchestrator_name, orchestrator)
    monkeypatch.delitem(sys.modules, external_lib, raising=False)

    module = importlib.import_module(external_lib)

    assert calls == ["applied"]
    assert module.apply_qwen35_verl_patches is apply_qwen35_verl_patches
    monkeypatch.delitem(sys.modules, external_lib)


def test_gemma4_vllm_hf_overrides_matches_verl_0_10_dict_return(monkeypatch) -> None:
    vllm_async_server = pytest.importorskip("verl.workers.rollout.vllm_rollout.vllm_async_server")
    from types import SimpleNamespace
    from invariant_kernel.integrations.verl.gemma4.patches.vllm import (
        _patch_verl_vllm_gemma4_hf_overrides,
    )

    server_cls = vllm_async_server.vLLMHttpServer
    monkeypatch.setattr(server_cls, "_apply_quantization", server_cls._apply_quantization)
    _patch_verl_vllm_gemma4_hf_overrides()

    srv = object.__new__(server_cls)
    srv.config = SimpleNamespace(quantization=SimpleNamespace(enabled=False))
    srv.model_config = SimpleNamespace(
        hf_config=SimpleNamespace(
            model_type="gemma4",
            architectures=["Gemma4ForConditionalGenerationWithSparseSFTLoss"],
        )
    )
    overrides = srv._apply_quantization()
    assert isinstance(overrides, dict)
    assert overrides["architectures"] == ["Gemma4ForConditionalGeneration"]

    other = object.__new__(server_cls)
    other.config = SimpleNamespace(quantization=SimpleNamespace(enabled=False))
    other.model_config = SimpleNamespace(
        hf_config=SimpleNamespace(model_type="qwen3_5_moe", architectures=["Qwen3_5MoeForConditionalGeneration"])
    )
    assert other._apply_quantization() == {}
