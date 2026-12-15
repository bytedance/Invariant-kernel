# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""Public lazy entry points for Gemma 4 Hugging Face model operator patches."""


def prepare_gemma4_model_for_training(model, **kwargs):
    from .modeling import prepare_gemma4_model_for_training as prepare

    return prepare(model, **kwargs)


__all__ = ["prepare_gemma4_model_for_training"]
