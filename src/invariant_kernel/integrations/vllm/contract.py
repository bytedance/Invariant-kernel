# Copyright contributors to the vLLM project
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
#
# This file has been modified by ByteDance Ltd. and/or its affiliates on 2026-09-21.
#
# Original file was released under the Apache License 2.0, with the full
# license text available at https://www.apache.org/licenses/LICENSE-2.0.
#
# This modified file is released under the same license.

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Gemma 4 26B-A4B rollout P/D-invariance contract.

The shared ``VLLM_BATCH_INVARIANT`` machinery owns Gemma 4's row-local
RMSNorm, activation, and pointwise operations. RoPE and target-vocabulary
log-softmax dispatch to the shared package used by the training frontend.
This module limits the supported model envelope and records the model-specific
GEMM/MoE and attention providers that must be available before rollout. The
required slots describe the instantiated 26B-A4B graph, not every optional
Gemma 4 feature.

Kernel implementations intentionally do not live here. GEMM/MoE providers are
owned by the Gemma 4 invariant GEMM integration, and sliding/global attention
providers are owned by the invariant attention integration. Each provider must
expose an exact ABI preflight; end-to-end qualification remains a separate
acceptance gate and is never implied by registration here.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType
from typing import Any

import torch


def validate_gemma4_rollout_scheduler(scheduler_config: Any, *, invariant_enabled: bool) -> None:
    """Check the final engine policy, after CLI parsing and platform defaults."""
    if invariant_enabled and getattr(scheduler_config, "enable_chunked_prefill", None) is not False:
        raise RuntimeError(
            "Gemma4 invariant rollout requires scheduler.enable_chunked_prefill=False; "
            "pass --no-enable-chunked-prefill (VeRL drops boolean False CLI values). "
            "Chunked prefill is not admitted."
        )


class Gemma4BatchInvariantBackendSlot(StrEnum):
    """Invariant backend boundaries required by the rollout decoder."""

    GEMM_ATTENTION_PROJECTIONS = "gemm_attention_projections"
    GEMM_ATTENTION_OUTPUT = "gemm_attention_output"
    GEMM_DENSE_MLP = "gemm_dense_mlp"
    GEMM_ROUTER = "gemm_router"
    GEMM_COMPLETE_MOE = "gemm_complete_moe"
    GEMM_LM_HEAD = "gemm_lm_head"
    ATTENTION_SLIDING = "attention_sliding"
    ATTENTION_GLOBAL_PAGED = "attention_global_paged"


GEMMA4_BATCH_INVARIANT_BACKEND_REQUIREMENTS: Mapping[
    Gemma4BatchInvariantBackendSlot, str
] = MappingProxyType(
    {
        Gemma4BatchInvariantBackendSlot.GEMM_ATTENTION_PROJECTIONS: (
            "native packed QKV with HF split-key loading; global K-equals-V "
            "layers load checkpoint K into both K and V shards"
        ),
        Gemma4BatchInvariantBackendSlot.GEMM_ATTENTION_OUTPUT: (
            "sliding and global attention output projections"
        ),
        Gemma4BatchInvariantBackendSlot.GEMM_DENSE_MLP: (
            "dense packed gate/up and dense down projections"
        ),
        Gemma4BatchInvariantBackendSlot.GEMM_ROUTER: ("BF16-to-FP32 router projection"),
        Gemma4BatchInvariantBackendSlot.GEMM_COMPLETE_MOE: (
            "ordered top-k routing, expert packing/GEMMs, route weighting, "
            "and fixed-order combine"
        ),
        Gemma4BatchInvariantBackendSlot.GEMM_LM_HEAD: (
            "tied LM-head projection before Gemma 4 logit soft-capping"
        ),
        Gemma4BatchInvariantBackendSlot.ATTENTION_SLIDING: (
            "sliding-window prefill and decode, including P/D-equal output "
            "and cache writes"
        ),
        Gemma4BatchInvariantBackendSlot.ATTENTION_GLOBAL_PAGED: (
            "process-wide KV32/R256-or-R512 causal paged global-attention "
            "prefill/decode for the 512-wide head path and cache writes"
        ),
    }
)


GEMMA4_BATCH_INVARIANT_SHARED_OPERATORS = (
    "token_embedding_lookup",
    "rms_norm",
    "cached_rotary_embedding",
    "gelu_tanh_and_pointwise_epilogues",
    "residual_add_and_layer_scaling",
    "logit_softcap_and_token_suppression",
    "selected_logprob_and_sampling",
)


GEMMA4_NON_ATTENTION_PROVIDER_CANDIDATES: Mapping[
    Gemma4BatchInvariantBackendSlot, str
] = MappingProxyType(
    {
        Gemma4BatchInvariantBackendSlot.GEMM_ATTENTION_PROJECTIONS: (
            "invariant_kernel.gemma4.native_packed_qkv"
        ),
        Gemma4BatchInvariantBackendSlot.GEMM_ATTENTION_OUTPUT: (
            "gemma4.deepgemm_2_6_1"
        ),
        Gemma4BatchInvariantBackendSlot.GEMM_ROUTER: (
            "invariant_kernel.gemma4.cutedsl_fixed_split6_stages4"
        ),
        Gemma4BatchInvariantBackendSlot.GEMM_COMPLETE_MOE: (
            "invariant_kernel.gemma4.shared_routing_fixed_experts"
        ),
        Gemma4BatchInvariantBackendSlot.GEMM_DENSE_MLP: (
            "gemma4.deepgemm_gate_up_native_down"
        ),
        Gemma4BatchInvariantBackendSlot.GEMM_LM_HEAD: (
            "gemma4.native_tied_lm_head_wide_m"
        ),
    }
)


@dataclass(frozen=True)
class Gemma4BatchInvariantBackendRegistration:
    """A fail-closed provider binding for one backend slot."""

    provider: str

    def __post_init__(self) -> None:
        if not self.provider.strip():
            raise ValueError("Gemma 4 invariant backend provider must be named")


_backend_registrations: dict[
    Gemma4BatchInvariantBackendSlot,
    Gemma4BatchInvariantBackendRegistration,
] = {}

_exact_gemma4_candidate_active = False


def register_gemma4_batch_invariant_backend(
    slot: Gemma4BatchInvariantBackendSlot,
    *,
    provider: str,
) -> None:
    """Register one available Gemma 4 P/D-invariant backend boundary.

    Registration asserts only that the complete boundary named by ``slot`` is
    wired and its package ABI preflight passed. Bitwise P/D, graph replay, and
    E2E qualification are later acceptance gates, not registration side effects.
    """

    registration = Gemma4BatchInvariantBackendRegistration(provider=provider)
    previous = _backend_registrations.get(slot)
    if previous is not None and previous != registration:
        raise RuntimeError(
            f"Gemma 4 invariant backend slot {slot.value!r} is already "
            f"registered by {previous.provider!r}"
        )
    _backend_registrations[slot] = registration


def register_gemma4_available_non_attention_backends() -> None:
    """Preflight and register the 26B-A4B non-attention providers.

    Dense MLP uses DeepGEMM gate/up plus native down; the tied LM head stays on
    its migrated native route. Runtime kernel guards remain responsible for
    enforcing B200, BF16, DeepGEMM version, shape, and contiguous-layout
    requirements.  Registration is not qualification: split attention
    projections are a new operator candidate and require fresh evidence.
    """

    from invariant_kernel.kernels.gemma4.moe.moe import gemma4_26b_a4b_complete_expert_forward
    from invariant_kernel.kernels.gemma4.moe.routing import gemma4_26b_a4b_routing_forward
    from invariant_kernel.kernels.gemma4.moe.router_projection import gemma4_26b_a4b_router_projection_status
    from invariant_kernel.kernels.gemma4.head.log_softmax import gemma4_log_softmax
    from invariant_kernel.kernels.gemma4.rope.rope import gemma4_rope_forward

    del (
        gemma4_26b_a4b_complete_expert_forward,
        gemma4_26b_a4b_routing_forward,
        gemma4_log_softmax,
        gemma4_rope_forward,
    )
    router_status = gemma4_26b_a4b_router_projection_status()
    if not router_status["available"]:
        raise RuntimeError(
            "Gemma 4 shared router projection provider is unavailable: "
            f"{router_status['error']}"
        )

    for slot, provider in GEMMA4_NON_ATTENTION_PROVIDER_CANDIDATES.items():
        register_gemma4_batch_invariant_backend(slot, provider=provider)


def register_gemma4_available_attention_backends() -> None:
    """Preflight and bind the sliding and full attention providers.

    Imports are intentionally lazy so ordinary vLLM model discovery does not
    require the external kernel package. In invariant mode, engine construction
    fails before weight loading when any exact attention ABI is unavailable.
    """
    from .backends.full import (
        preflight_batch_invariant_global_paged_backend,
    )
    from .backends.swa import (
        preflight_batch_invariant_swa_backend,
    )

    providers = {
        Gemma4BatchInvariantBackendSlot.ATTENTION_SLIDING: (
            preflight_batch_invariant_swa_backend()
        ),
        Gemma4BatchInvariantBackendSlot.ATTENTION_GLOBAL_PAGED: (
            preflight_batch_invariant_global_paged_backend()
        ),
    }
    for slot, provider in providers.items():
        register_gemma4_batch_invariant_backend(slot, provider=provider)


def get_gemma4_batch_invariant_backend_registrations() -> Mapping[
    Gemma4BatchInvariantBackendSlot,
    Gemma4BatchInvariantBackendRegistration,
]:
    """Return a read-only snapshot of registered backend boundaries."""

    return MappingProxyType(dict(_backend_registrations))


def get_missing_gemma4_batch_invariant_backends(
    registrations: Mapping[
        Gemma4BatchInvariantBackendSlot,
        Gemma4BatchInvariantBackendRegistration,
    ]
    | None = None,
) -> tuple[Gemma4BatchInvariantBackendSlot, ...]:
    """Return required slots without a bound provider."""

    active = _backend_registrations if registrations is None else registrations
    return tuple(
        slot
        for slot in GEMMA4_BATCH_INVARIANT_BACKEND_REQUIREMENTS
        if slot not in active
    )


def require_gemma4_batch_invariant_backends() -> None:
    """Fail before rollout if a model-specific backend is not bound."""

    missing = get_missing_gemma4_batch_invariant_backends()
    if not missing:
        return
    details = "\n".join(
        f"- {slot.value}: {GEMMA4_BATCH_INVARIANT_BACKEND_REQUIREMENTS[slot]}"
        for slot in missing
    )
    raise RuntimeError(
        "Gemma 4 batch-invariant mode is structurally enabled, but these "
        "backend slots are not registered:\n"
        f"{details}\n"
        "The GEMM/MoE and attention integrations must bind every complete "
        "operator boundary; generic fallback is disabled."
    )


def _resolved_layer_values(config: Any, name: str) -> set[int]:
    per_layer_config = getattr(config, "per_layer_config", None)
    if per_layer_config is not None:
        values = {
            value
            for layer_config in per_layer_config
            if (value := getattr(layer_config, name, None)) is not None
        }
        if values:
            return values

    global_name = {
        "num_key_value_heads": "num_global_key_value_heads",
    }.get(name, f"global_{name}")
    values = {
        value
        for value in (
            getattr(config, name, None),
            getattr(config, global_name, None),
        )
        if value is not None
    }
    return values


def validate_gemma4_batch_invariant_support(
    config: Any,
    *,
    dtype: torch.dtype,
    tensor_parallel_size: int,
    quant_config: Any | None,
    kv_sharing_fast_prefill: bool,
) -> None:
    """Validate the exact Gemma 4 26B-A4B rollout support envelope."""

    num_hidden_layers = getattr(config, "num_hidden_layers", None)
    raw_layer_types = tuple(getattr(config, "layer_types", ()))
    # Mirror Qwen3.8's shallow-tiny contract (`vllm/qwen3_8/gdn.py`): allow ONLY
    # the exact 2-layer (1 sliding + 1 full) tiny-lifecycle topology alongside
    # production 30L (25 sliding + 5 global), keeping every other geometry and
    # arithmetic gate 100% strict.
    is_shallow_tiny = (
        num_hidden_layers == 2
        and raw_layer_types == ("sliding_attention", "full_attention")
    )

    expected_scalars = {
        "hidden_size": 2816,
        "intermediate_size": 2112,
        "moe_intermediate_size": 704,
        "num_attention_heads": 16,
        "num_experts": 128,
        "top_k_experts": 8,
        "num_kv_shared_layers": 0,
        "hidden_size_per_layer_input": 0,
        "vocab_size": 262144,
        "sliding_window": 1024,
        "tie_word_embeddings": True,
    }
    mismatches = [
        f"{name}={getattr(config, name, None)!r}, expected {expected!r}"
        for name, expected in expected_scalars.items()
        if getattr(config, name, 0 if name == "num_kv_shared_layers" else None)
        != expected
    ]
    if not is_shallow_tiny and num_hidden_layers != 30:
        mismatches.append(f"num_hidden_layers={num_hidden_layers!r}, expected 30")

    if _resolved_layer_values(config, "head_dim") != {256, 512}:
        mismatches.append("resolved head_dim values must be exactly {256, 512}")
    if _resolved_layer_values(config, "num_key_value_heads") != {2, 8}:
        mismatches.append("resolved num_key_value_heads values must be exactly {2, 8}")
    if not getattr(config, "attention_k_eq_v", False):
        mismatches.append("attention_k_eq_v must be true")
    if getattr(config, "attention_bias", None) is not False:
        mismatches.append("attention_bias must be false")
    if not getattr(config, "enable_moe_block", False):
        mismatches.append("enable_moe_block must be true")
    if getattr(config, "hidden_activation", None) != "gelu_pytorch_tanh":
        mismatches.append("hidden_activation must be gelu_pytorch_tanh")
    expected_layer_types = (
        ("sliding_attention", "full_attention")
        if is_shallow_tiny
        else tuple(
            "full_attention" if (layer_idx + 1) % 6 == 0 else "sliding_attention"
            for layer_idx in range(30)
        )
    )
    if raw_layer_types != expected_layer_types:
        mismatches.append(
            "layer_types must contain the target 25 sliding and 5 global layers"
        )
    if dtype is not torch.bfloat16:
        mismatches.append(f"dtype={dtype}, expected torch.bfloat16")
    if tensor_parallel_size != 1:
        mismatches.append(f"tensor_parallel_size={tensor_parallel_size}, expected 1")
    if quant_config is not None:
        mismatches.append("quantized Gemma 4 is outside the invariant envelope")
    if kv_sharing_fast_prefill:
        mismatches.append("kv_sharing_fast_prefill must be disabled")

    if mismatches:
        formatted = "\n".join(f"- {item}" for item in mismatches)
        raise RuntimeError(
            f"Unsupported Gemma 4 batch-invariant configuration:\n{formatted}"
        )


def activate_exact_gemma4_candidate(
    config: Any,
    *,
    invariant_enabled: bool,
    dtype: torch.dtype,
    tensor_parallel_size: int,
    quant_config: Any | None,
    kv_sharing_fast_prefill: bool,
) -> None:
    """Validate and activate the sole vLLM candidate in this process."""

    if not invariant_enabled:
        raise RuntimeError(
            "The invariant-kernel Gemma 4 plugin may construct a model only "
            "when VLLM_BATCH_INVARIANT is enabled; use an untouched vLLM "
            "process for the default control."
        )

    validate_gemma4_batch_invariant_support(
        config,
        dtype=dtype,
        tensor_parallel_size=tensor_parallel_size,
        quant_config=quant_config,
        kv_sharing_fast_prefill=kv_sharing_fast_prefill,
    )

    global _exact_gemma4_candidate_active
    _exact_gemma4_candidate_active = True


def is_exact_gemma4_candidate_active() -> bool:
    """Return whether exact config validation activated this worker candidate."""

    return _exact_gemma4_candidate_active


__all__ = [
    "GEMMA4_BATCH_INVARIANT_BACKEND_REQUIREMENTS",
    "GEMMA4_BATCH_INVARIANT_SHARED_OPERATORS",
    "GEMMA4_NON_ATTENTION_PROVIDER_CANDIDATES",
    "Gemma4BatchInvariantBackendRegistration",
    "Gemma4BatchInvariantBackendSlot",
    "activate_exact_gemma4_candidate",
    "get_gemma4_batch_invariant_backend_registrations",
    "get_missing_gemma4_batch_invariant_backends",
    "is_exact_gemma4_candidate_active",
    "register_gemma4_batch_invariant_backend",
    "register_gemma4_available_attention_backends",
    "register_gemma4_available_non_attention_backends",
    "require_gemma4_batch_invariant_backends",
    "validate_gemma4_batch_invariant_support",
]
