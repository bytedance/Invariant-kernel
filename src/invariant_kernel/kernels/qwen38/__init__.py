# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Qwen3.8-Flash-Next & Qwen4-35B-A3B shared device arithmetic kernels."""

from .spec import (
    ALL_QWEN4_SPECS,
    GrGeometry,
    LinearGeometry,
    MoeGeometry,
    QWEN38_FLASH_NEXT_SPEC,
    QWEN4_35B_A3B_SPEC,
    QWEN4_FAMILY_ARCHITECTURES,
    QWEN4_FAMILY_MODEL_TYPES,
    QWEN4_FAMILY_TEXT_MODEL_TYPES,
    QWEN4_FAMILY_VISION_MODEL_TYPES,
    QWEN4_SPECS_BY_SLUG,
    QsaGeometry,
    Qwen4ModelSpec,
    VisionGeometry,
    is_qwen38_flash_next_config,
    is_qwen4_35b_config,
    is_qwen4_family_config,
    resolve_qwen4_spec,
    resolve_qwen4_spec_from_dims,
)

__all__ = [
    "ALL_QWEN4_SPECS",
    "GrGeometry",
    "LinearGeometry",
    "MoeGeometry",
    "QWEN38_FLASH_NEXT_SPEC",
    "QWEN4_35B_A3B_SPEC",
    "QWEN4_FAMILY_ARCHITECTURES",
    "QWEN4_FAMILY_MODEL_TYPES",
    "QWEN4_FAMILY_TEXT_MODEL_TYPES",
    "QWEN4_FAMILY_VISION_MODEL_TYPES",
    "QWEN4_SPECS_BY_SLUG",
    "QsaGeometry",
    "Qwen4ModelSpec",
    "VisionGeometry",
    "is_qwen38_flash_next_config",
    "is_qwen4_35b_config",
    "is_qwen4_family_config",
    "resolve_qwen4_spec",
    "resolve_qwen4_spec_from_dims",
]
