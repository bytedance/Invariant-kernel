# Copyright (c) 2026, QuACK team.
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
#
# This file has been modified by ByteDance Ltd. and/or its affiliates on 2026-09-21.
#
# Original file was released under the Apache License 2.0, with the full
# license text available at src/invariant_kernel/kernels/qwen38/gr/virtual/LICENSE.quack.
#
# This modified file is released under the same license.

"""Qwen3.8 GR virtual split-K SM100 GEMM (delegates core implementation to common.linear.virtual_sm100)."""

from __future__ import annotations

from ....common.linear.virtual_sm100 import (
    VirtualEpilogueArguments,
    VirtualGemmSm100 as _CommonVirtualGemmSm100,
)


class VirtualGemmSm100(_CommonVirtualGemmSm100):
    """Qwen3.8 GR virtual split-K SM100 GEMM backed by :mod:`common.linear.virtual_sm100`."""


__all__ = [
    "VirtualEpilogueArguments",
    "VirtualGemmSm100",
]
