# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""VeOmni training-engine integration for batch-invariant RL.

Provides:
- ``install_veomni_verl_compat``: zero-arithmetic compatibility bridge between
  pinned ``verl==0.9.1`` and ``ByteDance-Seed/VeOmni @ 3660a324...`` (shared by
  both default and invariant ``model_engine: veomni`` arms).
- ``install_qwen35_veomni_forward`` / ``apply_qwen35_veomni_verl_patches``:
  thin Qwen3.5-MoE adapter binding VeOmni's ``Qwen3_5MoeForConditionalGeneration``
  / ``Qwen3_5MoeForCausalLM`` onto the shared SM100 invariant operator cores in
  ``invariant_kernel.integrations.transformers.qwen3_5`` and ``invariant_kernel.kernels``.
"""

from __future__ import annotations

from .compat import install_veomni_verl_compat
from .qwen3_5 import (
    apply_qwen35_veomni_verl_patches,
    build_qwen35_veomni_eager_ops_config,
    install_qwen35_veomni_forward,
)

__all__ = [
    "apply_qwen35_veomni_verl_patches",
    "build_qwen35_veomni_eager_ops_config",
    "install_qwen35_veomni_forward",
    "install_veomni_verl_compat",
]
