# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Portable RL dataset reward scorers used by ``configs/rl/datasets/*.yaml``."""

from __future__ import annotations

from .geo3k import compute_boxed_score, compute_score

__all__ = [
    "compute_boxed_score",
    "compute_score",
]
