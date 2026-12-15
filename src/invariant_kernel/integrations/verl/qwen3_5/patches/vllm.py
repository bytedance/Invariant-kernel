# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""vLLM rollout contract for Qwen3.5 under the pinned VeRL server."""

from __future__ import annotations

import json
import os

from invariant_kernel.integrations.vllm.compilation import (
    qwen35_invariant_compilation_config,
)

from ..._common import is_qwen35_config


def _dict_compilation_config(value) -> dict:
    if value is None:
        return {}
    if isinstance(value, str):
        return json.loads(value)
    if isinstance(value, dict):
        return dict(value)
    if hasattr(value, "model_dump"):
        return dict(value.model_dump())
    if hasattr(value, "to_dict"):
        return dict(value.to_dict())
    return dict(value)


def _patch_qwen35_hybrid_sleep(server_cls) -> None:
    """Use VeRL's native sleep policy, including on deserialized old classes.

    Full-weight publication uses level 2; native adapter/MTP exceptions retain
    level 1. CuMem preserves virtual addresses at both levels. Full publication
    and post-load buffer refresh, rather than a backup of obsolete weights,
    restore the state consumed by captured graphs.
    """
    current_sleep_hybrid = server_cls._sleep_hybrid
    if getattr(current_sleep_hybrid, "_qwen35_level1_patched", False):
        server_cls._sleep_hybrid = current_sleep_hybrid._original_sleep_hybrid


def _patch_qwen35_colocate_model_setup(extension_cls) -> None:
    """Retain native rollout suppression and publication setup together."""
    current = extension_cls.monkey_patch_model
    if getattr(current, "_qwen35_output_policy_patched", False):
        return
    # A worker may deserialize the old Qwen wrapper before loading this
    # revision. Unwrap that known bypass instead of nesting it underneath us.
    if getattr(current, "_qwen35_model_gate_logits_patched", False):
        current = current._original_monkey_patch_model

    def setup(self, vocab_size, banned_token_ids=None):
        result = current(self, vocab_size, banned_token_ids)
        for model, config in self._iter_all_models_with_config():
            if is_qwen35_config(getattr(config, "hf_config", config)):
                model._qwen35_output_policy = {
                    "vocab_size": vocab_size,
                    "banned_token_ids": list(banned_token_ids or []),
                }
        return result

    setup._qwen35_output_policy_patched = True
    setup._original_monkey_patch_model = current
    extension_cls.monkey_patch_model = setup


def _patch_verl_vllm_qwen35_invariant_runtime() -> None:
    from verl.workers.rollout.vllm_rollout import vllm_async_server
    from verl.workers.rollout.vllm_rollout import utils as vllm_rollout_utils

    server_cls = vllm_async_server.vLLMHttpServer
    # Restore native sleep even when Ray deserializes an older patched class
    # whose engine-kwargs hook already carries the installed marker.
    _patch_qwen35_hybrid_sleep(server_cls)
    _patch_qwen35_colocate_model_setup(
        vllm_rollout_utils.vLLMColocateWorkerExtension
    )
    current = server_cls._preprocess_engine_kwargs
    if getattr(current, "_qwen35_invariant_patched", False):
        return

    def _wrapped_preprocess(self, engine_kwargs):
        requested_chunked_prefill = bool(
            getattr(
                self.config,
                "enable_chunked_prefill",
                engine_kwargs.get("enable_chunked_prefill", False),
            )
        )
        requested_prefix_caching = bool(
            getattr(
                self.config,
                "enable_prefix_caching",
                engine_kwargs.get("enable_prefix_caching", False),
            )
        )
        current(self, engine_kwargs)
        hf_config = getattr(getattr(self, "model_config", None), "hf_config", None)
        if not is_qwen35_config(hf_config):
            return

        os.environ["VLLM_BATCH_INVARIANT"] = "1"
        from invariant_kernel.integrations.vllm.qwen3_5.prefix_cache import (
            set_materialized_prefill,
        )

        set_materialized_prefill(False)

        if engine_kwargs.get("enforce_eager", False):
            raise RuntimeError("Qwen3.5 invariant VeRL rollout requires CUDA Graphs")
        prefix_caching = requested_prefix_caching
        if prefix_caching and not requested_chunked_prefill:
            raise RuntimeError(
                "Qwen3.5 native Mamba align prefix caching requires enable_chunked_prefill=True; "
                "the historical materialized C64 snapshot adapter is retired"
            )
        if engine_kwargs.get("speculative_config") is not None:
            raise RuntimeError(
                "Qwen3.5 invariant VeRL rollout does not admit speculative decoding"
            )
        if int(engine_kwargs.get("tensor_parallel_size", 1)) != 1:
            raise RuntimeError("Qwen3.5 invariant VeRL rollout requires TP=1")
        if int(engine_kwargs.get("pipeline_parallel_size", 1)) != 1:
            raise RuntimeError("Qwen3.5 invariant VeRL rollout requires PP=1")
        from invariant_kernel.integrations.vllm.qwen3_5.cache_config import (
            native_cache_options,
        )

        cache_options = native_cache_options(
            enable_prefix_caching=prefix_caching,
            prefix_match_unit=engine_kwargs.get("prefix_match_unit"),
            block_size=engine_kwargs.get("block_size"),
        )

        requested = _dict_compilation_config(
            engine_kwargs.get("compilation_config")
        )
        graph_mode = str(
            requested.get("cudagraph_mode", "FULL_AND_PIECEWISE")
            if isinstance(requested, dict)
            else "FULL_AND_PIECEWISE"
        ).strip()
        engine_kwargs.update(
            {
                "dtype": "bfloat16",
                "enforce_eager": False,
                **cache_options,
                # Let native Mamba align choose its page interval and normal
                # scheduler endpoints. CPR C64 is independent of cache cadence.
                "enable_chunked_prefill": bool(
                    requested_chunked_prefill
                ),
                # The bounded RL gate consumes the same real multimodal route
                # admitted by the model handoff.  The earlier text-only VeRL
                # scaffold must not silently discard multimodal RL images.
                "language_model_only": False,
                "compilation_config": qwen35_invariant_compilation_config(
                    requested,
                    cudagraph_mode=graph_mode,
                ),
            }
        )

    _wrapped_preprocess._qwen35_invariant_patched = True
    _wrapped_preprocess._original_preprocess_engine_kwargs = current
    server_cls._preprocess_engine_kwargs = _wrapped_preprocess

    # VeRL's generic CLI serializer drops every boolean ``False``.  That is
    # not equivalent to false for vLLM's BooleanOptionalAction arguments:
    # omitting this option lets vLLM choose its model-dependent default, which
    # is chunked prefill for Qwen3.5.  Preserve the explicit rollout contract
    # at the VeRL -> vLLM serve boundary.
    current_build_cli = vllm_async_server.build_cli_args_from_config
    if not getattr(current_build_cli, "_qwen35_false_chunked_patched", False):
        def _wrapped_build_cli(config):
            cli_args = current_build_cli(config)
            if config.get("enable_chunked_prefill") is False:
                cli_args.append("--no-enable-chunked-prefill")
            return cli_args

        _wrapped_build_cli._qwen35_false_chunked_patched = True
        _wrapped_build_cli._original_build_cli_args_from_config = current_build_cli
        vllm_async_server.build_cli_args_from_config = _wrapped_build_cli



__all__ = [
    "_patch_qwen35_colocate_model_setup",
    "_patch_qwen35_hybrid_sleep",
    "_patch_verl_vllm_qwen35_invariant_runtime",
]
