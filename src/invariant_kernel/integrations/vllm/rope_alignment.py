# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Transformers-matched vLLM RoPE inverse-frequency construction.

This is the Gemma 4-relevant subset of the production vLLM training-alignment
plugin.  vLLM's upstream cache is normally initialized on the active model
device, while Transformers constructs the source inverse frequencies on CPU in
FP32 and only then transfers them.  The two routes can round differently before
the shared RoPE kernel runs.
"""

from __future__ import annotations

import importlib.metadata
import logging
from typing import Any


_SUPPORTED_VLLM_VERSION = "0.35.0"
_SUPPORTED_VLLM_VERSIONS = frozenset({"0.28.0", "0.32.0", "0.35.0rc1", "0.35.0"})
_ROPE_PATCH_MARKER = "_batch_invariant_training_aligned_inv_freq"
_LOGGED_PATHS: set[tuple[str, str]] = set()

logger = logging.getLogger(__name__)


def _target_default_device(torch_module: Any) -> Any:
    # vLLM initializes models inside ``with target_device``. Capture that
    # device before entering an explicit CPU context for the
    # Transformers-matched inverse-frequency construction.
    return torch_module.get_default_device()


def _log_first_use(path: str, target_device: Any) -> None:
    key = (path, str(target_device))
    if key in _LOGGED_PATHS:
        return
    _LOGGED_PATHS.add(key)
    logger.info(
        "Batch-invariant training-aligned RoPE active for %s: constructing "
        "inv_freq on CPU/FP32 before transfer to %s",
        path,
        target_device,
    )


def _training_aligned_base_inv_freq(self: Any, base: float):
    import torch

    target_device = _target_default_device(torch)
    _log_first_use("default RoPE", target_device)
    with torch.device("cpu"):
        inv_freq = 1.0 / (
            base
            ** (
                torch.arange(0, self.rotary_dim, 2, dtype=torch.int64).to(
                    dtype=torch.float
                )
                / self.rotary_dim
            )
        )
    return inv_freq.to(device=target_device)


def _training_aligned_gemma4_inv_freq(self: Any, base: float):
    import torch

    target_device = _target_default_device(torch)
    _log_first_use("Gemma 4 proportional RoPE", target_device)
    with torch.device("cpu"):
        inv_freq = 1.0 / (
            base
            ** (
                torch.arange(
                    0,
                    2 * self.rope_angles,
                    2,
                    dtype=torch.int64,
                ).to(dtype=torch.float)
                / self.head_size
            )
        )
        if self.nope_angles > 0:
            inv_freq = torch.cat(
                (
                    inv_freq,
                    torch.zeros(self.nope_angles, dtype=torch.float32),
                ),
                dim=0,
            )
    return inv_freq.to(device=target_device)


def get_training_aligned_rope_status() -> dict[str, Any]:
    """Return fail-closed route evidence without constructing a model."""

    try:
        from vllm.model_executor.layers.rotary_embedding.base import (
            RotaryEmbeddingBase,
        )
        from vllm.model_executor.layers.rotary_embedding.gemma4_rope import (
            Gemma4RotaryEmbedding,
        )
    except ImportError:
        return {
            "registered": False,
            "base_default_cpu_fp32": False,
            "gemma4_proportional_cpu_fp32": False,
        }
    return {
        "registered": bool(
            getattr(RotaryEmbeddingBase, _ROPE_PATCH_MARKER, False)
            and getattr(Gemma4RotaryEmbedding, _ROPE_PATCH_MARKER, False)
        ),
        "base_default_cpu_fp32": (
            RotaryEmbeddingBase._compute_inv_freq
            is _training_aligned_base_inv_freq
        ),
        "gemma4_proportional_cpu_fp32": (
            Gemma4RotaryEmbedding._compute_inv_freq
            is _training_aligned_gemma4_inv_freq
        ),
    }


def register_training_aligned_rope() -> dict[str, Any]:
    """Install the production CPU/FP32 vLLM RoPE construction contract."""

    version = importlib.metadata.version("vllm")
    release_version = version.partition("+")[0]
    if release_version not in _SUPPORTED_VLLM_VERSIONS:
        raise RuntimeError(
            "Training-aligned RoPE only supports "
            f"vLLM {sorted(_SUPPORTED_VLLM_VERSIONS)}; found {version}. "
            "Revalidate the patched contract before upgrading."
        )

    global logger
    from vllm.logger import init_logger
    from vllm.model_executor.layers.rotary_embedding.base import (
        RotaryEmbeddingBase,
    )
    from vllm.model_executor.layers.rotary_embedding.gemma4_rope import (
        Gemma4RotaryEmbedding,
    )

    logger = init_logger("vllm.invariant_kernel.rope_alignment")
    if not getattr(RotaryEmbeddingBase, _ROPE_PATCH_MARKER, False):
        RotaryEmbeddingBase._compute_inv_freq = _training_aligned_base_inv_freq
        Gemma4RotaryEmbedding._compute_inv_freq = (
            _training_aligned_gemma4_inv_freq
        )
        setattr(RotaryEmbeddingBase, _ROPE_PATCH_MARKER, True)
        setattr(Gemma4RotaryEmbedding, _ROPE_PATCH_MARKER, True)
        logger.info(
            "Enabled Transformers-matched RoPE inverse-frequency "
            "initialization (CPU FP32 -> model device)"
        )

    status = get_training_aligned_rope_status()
    if not all(status.values()):
        raise RuntimeError(f"training-aligned RoPE registration failed: {status}")
    return status


__all__ = [
    "get_training_aligned_rope_status",
    "register_training_aligned_rope",
]
