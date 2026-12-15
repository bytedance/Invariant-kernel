# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""vLLM rollout compatibility patches for Gemma4 veRL."""

import json
import os

from invariant_kernel.integrations.verl.gemma4.patches.common import _is_gemma4_config
from invariant_kernel.integrations.vllm.compilation import (
    gemma4_invariant_compilation_config,
)


def _patch_verl_vllm_gemma4_hf_overrides() -> None:
    from verl.workers.rollout.vllm_rollout import vllm_async_server

    server_cls = vllm_async_server.vLLMHttpServer
    if getattr(server_cls._apply_quantization, "_gemma4_hf_overrides_patched", False):
        return

    original_apply_quantization = server_cls._apply_quantization

    def _wrapped_apply_quantization(self, *args, **kwargs):
        quantization, hf_overrides = original_apply_quantization(self, *args, **kwargs)
        hf_config = getattr(getattr(self, "model_config", None), "hf_config", None)
        if _is_gemma4_config(hf_config):
            architectures = getattr(hf_config, "architectures", None) or []
            if any(str(architecture).startswith("Gemma4ForConditionalGenerationWith") for architecture in architectures):
                hf_overrides = dict(hf_overrides or {})
                hf_overrides["architectures"] = ["Gemma4ForConditionalGeneration"]
        return quantization, hf_overrides

    _wrapped_apply_quantization._gemma4_hf_overrides_patched = True
    _wrapped_apply_quantization._original_apply_quantization = original_apply_quantization
    server_cls._apply_quantization = _wrapped_apply_quantization


def _patch_verl_vllm_gemma4_invariant_compilation() -> None:
    """Enable model-wide Inductor around qualified operator boundaries."""

    from verl.workers.rollout.vllm_rollout import vllm_async_server

    server_cls = vllm_async_server.vLLMHttpServer
    if getattr(
        server_cls._preprocess_engine_kwargs,
        "_gemma4_invariant_compilation_patched",
        False,
    ):
        return

    original_preprocess = server_cls._preprocess_engine_kwargs

    def _wrapped_preprocess(self, engine_kwargs):
        original_preprocess(self, engine_kwargs)
        hf_config = getattr(getattr(self, "model_config", None), "hf_config", None)
        enabled = os.environ.get("VLLM_BATCH_INVARIANT", "0").strip().lower()
        if not _is_gemma4_config(hf_config) or enabled not in {
            "1",
            "true",
            "yes",
            "on",
        }:
            return

        if engine_kwargs.get("enforce_eager", False):
            raise RuntimeError("Gemma4 invariant VeRL rollout requires CUDA Graphs")
        if (
            getattr(self.config, "enable_chunked_prefill", False)
            or engine_kwargs.get("enable_chunked_prefill", False)
        ):
            raise RuntimeError(
                "Gemma4 invariant VeRL rollout does not admit chunked prefill"
            )
        if int(engine_kwargs.get("tensor_parallel_size", 1)) != 1:
            raise RuntimeError("Gemma4 invariant VeRL rollout requires TP=1")
        if int(engine_kwargs.get("pipeline_parallel_size", 1)) != 1:
            raise RuntimeError("Gemma4 invariant VeRL rollout requires PP=1")

        compilation_config = engine_kwargs.get("compilation_config") or {}
        if isinstance(compilation_config, str):
            compilation_config = json.loads(compilation_config)
        else:
            compilation_config = dict(compilation_config)

        engine_kwargs["compilation_config"] = (
            gemma4_invariant_compilation_config(compilation_config)
        )
        engine_kwargs["enforce_eager"] = False
        engine_kwargs["enable_chunked_prefill"] = False
        # The pinned VeRL CLI builder drops boolean False. Emit vLLM's native
        # negative flag explicitly, or its parser uses None and enables chunking.
        engine_kwargs["no_enable_chunked_prefill"] = True

    _wrapped_preprocess._gemma4_invariant_compilation_patched = True
    _wrapped_preprocess._original_preprocess = original_preprocess
    server_cls._preprocess_engine_kwargs = _wrapped_preprocess

__all__ = [name for name in globals() if name.startswith("_") and not name.startswith("__")]
