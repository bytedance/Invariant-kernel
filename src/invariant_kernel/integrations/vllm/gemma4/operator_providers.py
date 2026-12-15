# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Construction-time invariant operators for native vLLM Gemma 4.

Each provider is instantiated directly by vLLM's ``PluggableLayer`` seam.
The resulting modules bind the already-qualified implementation methods;
there is no forwarding wrapper or per-token registry lookup.
"""

from __future__ import annotations

from typing import Any

from vllm import envs
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.model_executor.models.gemma4 import (
    Gemma4DecoderLayer as _NativeGemma4DecoderLayer,
    Gemma4MLP as _NativeGemma4MLP,
    Gemma4Router as _NativeGemma4Router,
)

from . import modeling_text as _invariant_model
from ..contract import register_gemma4_available_non_attention_backends


class NativeGemma4InvariantMLP(_NativeGemma4MLP):
    """Native parameter topology with the qualified invariant GEMMs."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_activation: str,
        quant_config: Any = None,
        prefix: str = "",
    ) -> None:
        super().__init__(
            hidden_size,
            intermediate_size,
            hidden_activation,
            quant_config=quant_config,
            prefix=prefix,
        )
        self.use_invariant_linears = (
            envs.VLLM_BATCH_INVARIANT
            and quant_config is None
            and get_tensor_model_parallel_world_size() == 1
            and hidden_size == 2816
            and intermediate_size == 2112
        )

    forward = _invariant_model.Gemma4MLP.forward


class NativeGemma4InvariantRouter(_NativeGemma4Router):
    """Native router state with the invariant BF16-to-FP32 projection."""

    def __init__(
        self,
        config: Any,
        quant_config: Any = None,
        prefix: str = "",
    ) -> None:
        super().__init__(config, quant_config=quant_config, prefix=prefix)
        self.use_invariant_projection = (
            envs.VLLM_BATCH_INVARIANT
            and quant_config is None
            and config.hidden_size == 2816
            and config.num_experts == 128
            and get_tensor_model_parallel_world_size() == 1
        )

    project_preprocessed = _invariant_model.Gemma4Router.project_preprocessed
    forward = _invariant_model.Gemma4Router.forward


class NativeGemma4InvariantMoE:
    """Non-Module expert view over vLLM 0.32's inlined decoder-layer experts.

    vLLM 0.32 inlined ``Gemma4MoE`` into ``Gemma4DecoderLayer`` (storing
    ``experts`` on the layer and ``per_expert_scale`` on ``router``). Keeping
    this view outside ``nn.Module`` preserves the exact native Parameter tree
    and ``state_dict`` while binding the qualified complete-MoE forward.
    """

    def __init__(
        self,
        config: Any,
        experts: Any,
        router: Any,
        quant_config: Any = None,
    ) -> None:
        self.hidden_size = config.hidden_size
        self.num_experts = config.num_experts
        self.top_k = config.top_k_experts
        self.intermediate_size = getattr(
            config,
            "moe_intermediate_size",
            getattr(config, "expert_intermediate_size", None),
        )
        self.experts = experts
        self._router = router
        self.use_invariant_experts = (
            envs.VLLM_BATCH_INVARIANT
            and quant_config is None
            and get_tensor_model_parallel_world_size() == 1
            and self.hidden_size == 2816
            and self.num_experts == 128
            and self.top_k == 8
            and self.intermediate_size == 704
        )
        if envs.VLLM_BATCH_INVARIANT and not self.use_invariant_experts:
            raise RuntimeError(
                "native Gemma 4 invariant MoE requires the exact "
                "26B-A4B BF16/TP=1 graph"
            )
        if self.use_invariant_experts:
            selected_experts_cls = (
                _invariant_model._get_gemma4_fused_moe_experts_cls(self.experts)
            )
            if selected_experts_cls is not _invariant_model.TritonExperts:
                raise RuntimeError(
                    "native Gemma 4 invariant MoE requires TritonExperts; "
                    f"selected {selected_experts_cls.__name__}"
                )

    @property
    def per_expert_scale(self) -> Any:
        return self._router.per_expert_scale

    forward = _invariant_model.Gemma4MoE.forward
    __call__ = _invariant_model.Gemma4MoE.forward


class NativeGemma4InvariantDecoderLayer(_NativeGemma4DecoderLayer):
    """Native layer construction with the invariant residual-flow DAG."""

    def __init__(
        self,
        config: Any,
        cache_config: Any = None,
        quant_config: Any = None,
        prefix: str = "",
    ) -> None:
        super().__init__(
            config,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=prefix,
        )
        if self.enable_moe_block:
            self.moe: NativeGemma4InvariantMoE | None = NativeGemma4InvariantMoE(
                config,
                experts=self.experts,
                router=self.router,
                quant_config=quant_config,
            )
        else:
            self.moe = None

    operator_graph_version = (
        _invariant_model.Gemma4DecoderLayer.operator_graph_version
    )
    operator_graph = _invariant_model.Gemma4DecoderLayer.operator_graph
    forward = _invariant_model.Gemma4DecoderLayer.forward


def register_native_gemma4_operator_providers() -> None:
    """Register all non-attention providers before model construction."""

    register_gemma4_available_non_attention_backends()
    if not hasattr(_NativeGemma4MLP, "register_oot"):
        raise RuntimeError(
            "native Gemma4MLP lacks register_oot; apply patches/vllm/0001-Add-Gemma4-plugin-compatibility-seams.patch"
        )
    _NativeGemma4MLP.register_oot(NativeGemma4InvariantMLP)
    if not hasattr(_NativeGemma4Router, "register_oot"):
        raise RuntimeError(
            "native Gemma4Router lacks register_oot; apply patches/vllm/0001-Add-Gemma4-plugin-compatibility-seams.patch"
        )
    _NativeGemma4Router.register_oot(NativeGemma4InvariantRouter)
    if not hasattr(_NativeGemma4DecoderLayer, "register_oot"):
        raise RuntimeError(
            "native Gemma4DecoderLayer lacks register_oot; apply patches/vllm/0001-Add-Gemma4-plugin-compatibility-seams.patch"
        )
    _NativeGemma4DecoderLayer.register_oot(NativeGemma4InvariantDecoderLayer)


__all__ = [
    "NativeGemma4InvariantDecoderLayer",
    "NativeGemma4InvariantMLP",
    "NativeGemma4InvariantMoE",
    "NativeGemma4InvariantRouter",
    "register_native_gemma4_operator_providers",
]
