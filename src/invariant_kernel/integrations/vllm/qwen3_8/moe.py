# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Register the complete Qwen3.8 CuTe MoE operator."""
from __future__ import annotations

import os

_VLLM_INVARIANT_ENV = "VLLM_BATCH_INVARIANT"


def register() -> None:
    """Install the Qwen3.8 complete MoE operator when batch-invariant mode is active."""
    invariant = os.environ.get(_VLLM_INVARIANT_ENV, "0")
    if invariant not in {"0", "1"}:
        raise RuntimeError(f"{_VLLM_INVARIANT_ENV} must be exactly 0 or 1")
    if invariant == "0":
        return
    from .tp import register as register_tp
    from .moe_complete import install_qwen38_complete_moe
    register_tp()
    install_qwen38_complete_moe()



__all__ = ["register"]
