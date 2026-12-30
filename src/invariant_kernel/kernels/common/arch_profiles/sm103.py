# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Blackwell Ultra SM103 (B300 / GB300) architecture profile plugin."""

from __future__ import annotations

from . import ArchProfile


def _resolve_sm103_sku(device_name_lower: str, sm_count: int) -> str:
    del device_name_lower, sm_count
    return "gb300"


PROFILE = ArchProfile(
    sm=103,
    capability=(10, 3),
    arch_tag="sm_103a",
    fallback_sm=100,
    label="Blackwell/GB300",
    sku_resolver=_resolve_sm103_sku,
)

__all__ = ["PROFILE"]
