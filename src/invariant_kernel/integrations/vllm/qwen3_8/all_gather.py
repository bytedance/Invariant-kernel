# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Copy-only NCCL communicator binding for the pinned Qwen3.8 TP runtime.

Delegates NCCL 2.28+ 32-CTA communicator splitting, pure-copy AllGather, and
teardown to :mod:`invariant_kernel.integrations.vllm.copy_all_gather`. The
original communicator and process-wide invariant reduction settings are
untouched; no reducing operation is exposed on this secondary communicator.
"""

from __future__ import annotations

from typing import Any

from invariant_kernel.integrations.vllm.copy_all_gather import (
    install_copy_all_gather_vllm,
)


def _qwen38_enable_copy_comm(self: Any) -> bool:
    """Enable copy-only 32-CTA AllGather strictly for active Qwen3.8 TP={2,4,8} comms."""
    if not self.available or self.disabled or self.world_size not in (2, 4, 8):
        return False
    return True


def install_qwen38_all_gather() -> None:
    """Install the shared 32-CTA copy-only NCCL AllGather hook for Qwen3.8 TP."""
    install_copy_all_gather_vllm(
        enable_predicate=_qwen38_enable_copy_comm,
        supported_world_sizes=(2, 4, 8),
        strict_version=True,
    )


__all__ = ["install_qwen38_all_gather"]
