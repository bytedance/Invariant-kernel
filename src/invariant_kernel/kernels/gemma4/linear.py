# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Shared Gemma 4 26B-A4B invariant BF16 linear provider.

DeepGEMM owns the device implementation.  This module owns the narrow ABI
shared by rollout and training; model registration, Parameter state, and
autograd remain frontend responsibilities.  Executability is not admission:
the split-QKV shapes below are a new candidate and must not inherit evidence
from the production packed-QKV provider.
"""

from __future__ import annotations
from ..common.arch import is_sm100
from ..common.linear.deep_gemm_loader import (
    DEFAULT_DEEP_GEMM_VERSION,
    make_deep_gemm_loader,
)

from typing import Any

import torch
import torch.nn.functional as F

GEMMA4_26B_DEEP_GEMM_VERSION = DEFAULT_DEEP_GEMM_VERSION
GEMMA4_26B_MIGRATED_LINEAR_CANDIDATE_ID = (
    "gemma4_26b_a4b.sm100_cute_2_6_1.migrated_v1"
)
GEMMA4_26B_SPLIT_QKV_CANDIDATE_ID = (
    "gemma4_26b_a4b.sm100_cute_2_6_1.split_qkv_v1"
)
GEMMA4_26B_CONTROLLED_LINEAR_CANDIDATE_ID = (
    "gemma4_26b_a4b.sm100_cute_2_6_1.controlled_output_v1"
)

# These shapes have production-reference results, but reorganizing them into
# this package still creates a new public-repository candidate.
GEMMA4_26B_PRODUCTION_REFERENCE_LINEAR_SHAPES = {
    (2816, 4224): "dense_gate_up",
    (4096, 2816): "sliding_o",
    (8192, 2816): "global_o",
}

# Q, K, and V are separate calls with separate HF-layout weight pointers.  The
# old (2816, 10240) global packed-QKV shape is deliberately not executable.
# None of these split shapes existed in the production provider, so every one
# requires fresh kernel and complete-operator qualification.
GEMMA4_26B_SPLIT_QKV_CANDIDATE_SHAPES = {
    (2816, 8192): "global_q",
    (2816, 1024): "global_k",
    (2816, 4096): "sliding_q",
    (2816, 2048): "sliding_k_or_v",
}

# Shapes moved off ``torch.nn.functional.linear`` on 2026-09-17. cuBLAS selects
# its kernel by shape, including the batch height, and that selection is not
# part of any contract this repository controls, so no linear may depend on it.
# These were the last shapes routed there: the tied head and the dense down
# projection in the rollout, and the dense gate/up/down projections in the
# Hugging Face path, whose gate and up are separate calls there. Executability
# is not admission; this group carries its own candidate identity.
GEMMA4_26B_CONTROLLED_LINEAR_SHAPES = {
    (2816, 262144): "tied_lm_head",
    (2112, 2816): "dense_down",
    (2816, 2112): "dense_gate_or_up",
}

# Backward-compatible name for the executable shape envelope.  It is not a
# qualification table; use ``gemma4_26b_a4b_linear_candidate_for_shape`` when
# recording evidence or route statistics.
GEMMA4_26B_DEEP_GEMM_LINEAR_SHAPES = {
    **GEMMA4_26B_PRODUCTION_REFERENCE_LINEAR_SHAPES,
    **GEMMA4_26B_SPLIT_QKV_CANDIDATE_SHAPES,
    **GEMMA4_26B_CONTROLLED_LINEAR_SHAPES,
}


def gemma4_26b_a4b_linear_candidate_for_shape(
    shape: tuple[int, int],
) -> tuple[str, str]:
    """Return ``(candidate_id, operation)`` without merging evidence rows."""
    if shape in GEMMA4_26B_SPLIT_QKV_CANDIDATE_SHAPES:
        return (
            GEMMA4_26B_SPLIT_QKV_CANDIDATE_ID,
            GEMMA4_26B_SPLIT_QKV_CANDIDATE_SHAPES[shape],
        )
    if shape in GEMMA4_26B_PRODUCTION_REFERENCE_LINEAR_SHAPES:
        return (
            GEMMA4_26B_MIGRATED_LINEAR_CANDIDATE_ID,
            GEMMA4_26B_PRODUCTION_REFERENCE_LINEAR_SHAPES[shape],
        )
    if shape in GEMMA4_26B_CONTROLLED_LINEAR_SHAPES:
        return (
            GEMMA4_26B_CONTROLLED_LINEAR_CANDIDATE_ID,
            GEMMA4_26B_CONTROLLED_LINEAR_SHAPES[shape],
        )
    raise RuntimeError(f"unsupported Gemma 4 invariant linear shape: {shape}")


_CACHED_RUN_SM100_LINEAR_INTO: Any = None

_load_deep_gemm = make_deep_gemm_loader(
    required_version=GEMMA4_26B_DEEP_GEMM_VERSION,
    consumer_label="Gemma 4 invariant linear",
    allow_vllm_vendored=False,
    require_bf16_gemm_nt=False,
    track_sys_modules=True,
)


def gemma4_26b_a4b_deepgemm_status() -> dict[str, str | bool | None]:
    """Report whether the exact required BF16 linear runtime is importable."""
    from ..common.arch import is_sm103

    if is_sm103():
        import importlib.util

        if importlib.util.find_spec("quack") is not None:
            return {"available": True, "version": "sm103-quack", "error": None}
        return {
            "available": False,
            "version": None,
            "error": "Gemma 4 invariant linear on SM103 requires quack CuTe kernels",
        }
    try:
        deep_gemm = _load_deep_gemm()
    except RuntimeError as exc:
        return {"available": False, "version": None, "error": str(exc)}
    return {
        "available": True,
        "version": getattr(deep_gemm, "__version__", None),
        "error": None,
    }


def gemma4_26b_a4b_linear_reference(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    """PyTorch semantic reference for the target bias-free linear ABI."""
    return F.linear(hidden_states, weight)


def _validate_linear(hidden_states: torch.Tensor, weight: torch.Tensor) -> str:
    if hidden_states.ndim != 2 or weight.ndim != 2:
        raise RuntimeError("Gemma 4 invariant linear requires 2D input and weight")
    if hidden_states.dtype is not torch.bfloat16 or weight.dtype is not torch.bfloat16:
        raise RuntimeError("Gemma 4 invariant linear requires BF16 input and weight")
    if not hidden_states.is_cuda:
        raise RuntimeError("Gemma 4 invariant linear requires CUDA")
    if not is_sm100(hidden_states.device):
        raise RuntimeError("Gemma 4 invariant linear supports only B200/SM100")
    if hidden_states.device != weight.device:
        raise RuntimeError("Gemma 4 invariant linear tensors must share one device")
    if not hidden_states.is_contiguous() or not weight.is_contiguous():
        raise RuntimeError("Gemma 4 invariant linear requires contiguous tensors")
    shape = (hidden_states.shape[1], weight.shape[0])
    if weight.shape[1] != hidden_states.shape[1]:
        raise RuntimeError(
            "Gemma 4 invariant linear input/weight K dimensions must match"
        )
    _, name = gemma4_26b_a4b_linear_candidate_for_shape(shape)
    return name


def gemma4_26b_a4b_deepgemm_linear_forward(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    """Run an invariant SM100 BF16 linear program with exact 0-ULP parity."""
    global _CACHED_RUN_SM100_LINEAR_INTO
    _validate_linear(hidden_states, weight)
    # Non-reentrant checkpoint recomputation can run on an autograd worker
    # with no current CUDA driver context. A cached allocation, and even a
    # same-device ``torch.cuda.device`` guard, need not establish that context
    # before TMA descriptors or CuTe TVM-FFI launches run. Explicitly activate it
    # on this thread; every dispatched kernel preserves 0-ULP parity with fixed-N/K.
    torch.cuda.set_device(hidden_states.device)
    output = torch.empty(
        (hidden_states.shape[0], weight.shape[0]),
        dtype=torch.bfloat16,
        device=hidden_states.device,
    )
    if _CACHED_RUN_SM100_LINEAR_INTO is None:
        from .linear_sm100 import run_sm100_linear_into

        _CACHED_RUN_SM100_LINEAR_INTO = run_sm100_linear_into

    _CACHED_RUN_SM100_LINEAR_INTO(
        hidden_states,
        weight,
        output,
        load_deep_gemm_fn=_load_deep_gemm,
    )
    return output


__all__ = [
    "GEMMA4_26B_CONTROLLED_LINEAR_CANDIDATE_ID",
    "GEMMA4_26B_CONTROLLED_LINEAR_SHAPES",
    "GEMMA4_26B_DEEP_GEMM_LINEAR_SHAPES",
    "GEMMA4_26B_DEEP_GEMM_VERSION",
    "GEMMA4_26B_MIGRATED_LINEAR_CANDIDATE_ID",
    "GEMMA4_26B_PRODUCTION_REFERENCE_LINEAR_SHAPES",
    "GEMMA4_26B_SPLIT_QKV_CANDIDATE_ID",
    "GEMMA4_26B_SPLIT_QKV_CANDIDATE_SHAPES",
    "gemma4_26b_a4b_deepgemm_linear_forward",
    "gemma4_26b_a4b_deepgemm_status",
    "gemma4_26b_a4b_linear_candidate_for_shape",
    "gemma4_26b_a4b_linear_reference",
]
