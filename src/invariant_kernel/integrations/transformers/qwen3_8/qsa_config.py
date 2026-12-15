# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""Validated QSA training backward and selective-checkpoint configuration (docs/implementation/knobs.md)."""

from __future__ import annotations

from typing import Any, Mapping


def qsa_training_config(
    options: Mapping[str, Any] | None = None,
    *,
    selective_checkpoint: bool = True,
    min_sequence: int = 2048,
) -> dict[str, Any]:
    """Return validated SM100 QSA sparse backward + selective-checkpoint policy."""
    backend = "cute"
    sel = selective_checkpoint
    minimum = min_sequence

    if options is not None:
        if not isinstance(options, Mapping):
            raise ValueError("QSA training options must be a mapping or None")
        if "backward" in options:
            backend = options["backward"]
        if "selective_checkpoint" in options:
            sel = options["selective_checkpoint"]
        if "min_sequence" in options:
            minimum = options["min_sequence"]

    if backend != "cute":
        raise ValueError("QSA training backward must be 'cute'")
    if not isinstance(sel, bool):
        raise ValueError("QSA selective_checkpoint must be bool")
    if isinstance(minimum, bool):
        raise ValueError("QSA min_sequence must be a positive integer")
    try:
        minimum_int = int(minimum)
        if str(minimum_int) != str(minimum).strip() and not isinstance(minimum, int):
            raise ValueError("QSA min_sequence must be a positive integer")
    except (TypeError, ValueError) as exc:
        raise ValueError("QSA min_sequence must be a positive integer") from exc
    if minimum_int < 1:
        raise ValueError("QSA min_sequence must be a positive integer")

    return {
        "backward": backend,
        "selective_checkpoint": sel,
        "min_sequence": minimum_int,
    }


def qsa_checkpoint_kwargs(config: Mapping[str, Any] | None = None) -> dict[str, Any]:
    config = qsa_training_config() if config is None else config
    kwargs: dict[str, Any] = {"use_reentrant": False}
    if config["selective_checkpoint"]:
        from functools import partial
        from .qsa_checkpoint import checkpoint_context

        kwargs["context_fn"] = partial(checkpoint_context, min_sequence=config["min_sequence"])
    return kwargs


def enable_qsa_gradient_checkpointing(
    model,
    *,
    selective_checkpoint: bool = True,
    min_sequence: int = 2048,
) -> None:
    """Use native HF checkpoints; apply SAC only to long QSA decoder layers."""
    config = qsa_training_config(
        selective_checkpoint=selective_checkpoint,
        min_sequence=min_sequence,
    )
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if not config["selective_checkpoint"]:
        return
    from functools import partial
    from .qsa_checkpoint import qsa_layer_checkpoint

    installed = 0
    for layer in model.modules():
        attention = getattr(layer, "self_attn", None)
        if getattr(attention, "_qwen38_qsa_backward", None) != "cute":
            continue
        if not getattr(layer, "gradient_checkpointing", False):
            raise RuntimeError("QSA decoder does not expose the native HF checkpoint boundary")
        layer._gradient_checkpointing_func = partial(
            qsa_layer_checkpoint, min_sequence=config["min_sequence"]
        )
        installed += 1
    if not installed:
        raise RuntimeError("QSA selective checkpoint requested but no QSA decoder layers were found")
