# Copyright 2024 LinkedIn Corporation
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: BSD-2-Clause AND Apache-2.0
#
# This file has been modified by ByteDance Ltd. and/or its affiliates on 2026-11-05.
#
# Original file was released under the BSD 2-Clause License and the Apache License 2.0, with the full
# license text available at LICENSES/BSD-2-Clause-Liger.txt and LICENSES/Apache-2.0.txt.
#
# This modified file is released under the same license.
# Source: https://github.com/linkedin/Liger-Kernel/blob/v0.8.0/src/liger_kernel/ops/rms_norm.py
# Includes Unsloth attribution: modifications made by Yanning Chen, 2024.

"""Gemma4-local compatibility patch for Liger RMSNorm large row indices."""

from __future__ import annotations

import inspect
from importlib import metadata

from liger_kernel.ops import rms_norm as _liger_rms_norm

from invariant_kernel.kernels.common.rms_norm import (
    _int64_block_rms_norm_forward_kernel,
)


_PATCH_MARKER = "_batch_invariant_gemma4_int64_row_index"
_SUPPORTED_VULNERABLE_VERSION = "0.8.0"
_VULNERABLE_ROW_INDEX = (
    "row_idx = tl.program_id(0) * BLOCK_ROW + tl.arange(0, BLOCK_ROW)"
)
_SAFE_ROW_INDEX_FRAGMENTS = (
    "tl.program_id(0).to(tl.int64) * BLOCK_ROW",
    "tl.program_id(0).cast(tl.int64) * BLOCK_ROW",
)

setattr(_int64_block_rms_norm_forward_kernel, _PATCH_MARKER, True)


def _kernel_source(kernel: object) -> str:
    function = getattr(kernel, "fn", kernel)
    try:
        return inspect.getsource(function)
    except (OSError, TypeError) as exc:
        raise RuntimeError(
            "Cannot inspect Liger RMSNorm block-forward kernel before applying "
            "the Gemma4 int64 compatibility patch."
        ) from exc


def _installed_liger_version() -> str:
    try:
        return metadata.version("liger-kernel")
    except metadata.PackageNotFoundError as exc:
        raise RuntimeError("Liger RMSNorm is available without package metadata.") from exc


def install_gemma4_liger_rms_norm_int64_patch() -> bool:
    """Install the guarded repo-local kernel override and report int64 safety."""

    current = _liger_rms_norm._block_rms_norm_forward_kernel
    if getattr(current, _PATCH_MARKER, False):
        return True

    source = _kernel_source(current)
    if any(fragment in source for fragment in _SAFE_ROW_INDEX_FRAGMENTS):
        return True

    version = _installed_liger_version()
    if version != _SUPPORTED_VULNERABLE_VERSION or _VULNERABLE_ROW_INDEX not in source:
        raise RuntimeError(
            "Refusing to replace an unrecognized Liger RMSNorm block-forward "
            f"kernel (liger-kernel={version!r}). Update the repo compatibility "
            "guard before using Gemma4 Liger RMSNorm."
        )

    _liger_rms_norm._block_rms_norm_forward_kernel = (
        _int64_block_rms_norm_forward_kernel
    )
    return True


__all__ = ["install_gemma4_liger_rms_norm_int64_patch"]
