# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""Public lazy entry points for the Gemma 4 VeRL/FSDP runtime patch."""


def prepare_gemma4_model_for_training(model, **kwargs):
    from invariant_kernel.integrations.transformers.gemma4.modeling import (
        prepare_gemma4_model_for_training as prepare,
    )

    return prepare(model, **kwargs)


def apply_gemma4_verl_patches() -> None:
    from .patches.orchestrator import apply_gemma4_verl_patches as apply

    apply()


__all__ = ["apply_gemma4_verl_patches", "prepare_gemma4_model_for_training"]
