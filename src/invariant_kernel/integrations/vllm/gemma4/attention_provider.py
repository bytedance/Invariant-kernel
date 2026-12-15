# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Construction-time Gemma 4 attention replacement for native vLLM models.

The vLLM compatibility seam instantiates this class directly through
``PluggableLayer``.  There is no forwarding wrapper and therefore no runtime
dispatch or launch overhead relative to constructing this provider in-tree.
"""

from __future__ import annotations

from typing import Any

from vllm.model_executor.models.gemma4 import (
    Gemma4Attention as _NativeGemma4Attention,
)

from ..contract import (
    activate_exact_gemma4_candidate,
    register_gemma4_available_attention_backends,
)
from .modeling_text import Gemma4Attention as _InvariantGemma4Attention


class NativeGemma4InvariantAttention(
    _NativeGemma4Attention,
    _InvariantGemma4Attention,
):
    """Native packed-QKV invariant attention instantiated by native Gemma 4."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        from vllm.config import get_current_vllm_config
        from vllm.distributed import get_tensor_model_parallel_world_size

        config = kwargs.get("config")
        if config is None and args:
            config = args[0]
        if config is None:
            raise RuntimeError("native Gemma 4 attention provider requires config")

        # Native vLLM does not expose this checkpoint topology bit in the
        # attention constructor.  Resolve it once from the layer prefix so the
        # five global layers load checkpoint K into both native K/V shards.
        prefix = kwargs.get("prefix", "")
        from vllm.model_executor.models.utils import extract_layer_index

        layer_idx = extract_layer_index(prefix)
        kwargs["use_k_eq_v"] = (
            config.layer_types[layer_idx] == "full_attention"
            and bool(getattr(config, "attention_k_eq_v", False))
        )

        vllm_config = get_current_vllm_config()
        if vllm_config.lora_config is not None:
            raise RuntimeError(
                "native Gemma 4 invariant attention does not support LoRA"
            )
        activate_exact_gemma4_candidate(
            config,
            invariant_enabled=True,
            dtype=vllm_config.model_config.dtype,
            tensor_parallel_size=get_tensor_model_parallel_world_size(),
            quant_config=vllm_config.quant_config,
            kv_sharing_fast_prefill=(
                vllm_config.cache_config.kv_sharing_fast_prefill
            ),
        )
        register_gemma4_available_attention_backends()
        # Call the provider implementation directly.  Using ``super`` here
        # would select native Gemma4Attention from this deliberate dual MRO.
        _InvariantGemma4Attention.__init__(self, *args, **kwargs)

    # Bind the implementation directly: no forwarding method or per-token
    # provider lookup survives construction.
    forward = _InvariantGemma4Attention.forward


def register_native_gemma4_attention_provider() -> None:
    """Replace native Gemma4Attention at construction time."""
    if not hasattr(_NativeGemma4Attention, "register_oot"):
        raise RuntimeError(
            "native Gemma4Attention lacks register_oot; apply patches/vllm/0001-Add-Gemma4-plugin-compatibility-seams.patch"
        )
    _NativeGemma4Attention.register_oot(NativeGemma4InvariantAttention)


__all__ = [
    "NativeGemma4InvariantAttention",
    "register_native_gemma4_attention_provider",
]
