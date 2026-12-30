# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Blackwell SM100 (B200) architecture profile plugin."""

from __future__ import annotations

from . import ArchProfile


def _resolve_sm100_sku(device_name_lower: str, sm_count: int) -> str:
    del device_name_lower, sm_count
    return "b200"


PROFILE = ArchProfile(
    sm=100,
    capability=(10, 0),
    arch_tag="sm_100a",
    fallback_sm=None,
    label="Blackwell/B200",
    sku_resolver=_resolve_sm100_sku,
)

__all__ = ["PROFILE"]
