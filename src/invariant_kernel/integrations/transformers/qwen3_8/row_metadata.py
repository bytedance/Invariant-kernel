# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Invocation-owned dense and packed row metadata for the Qwen3.8 HF text decoder."""
from __future__ import annotations

from .._packed_row_metadata import (
    _tensor_version as _version,
    create_model_row_metadata_bundle,
)

(
    RowMetadata,
    _ACTIVE_ROWS,
    current_rows,
    _decoder_forward,
    prepare_rows,
    rows_for_layer,
    install_row_metadata,
) = create_model_row_metadata_bundle(
    model_slug="qwen38",
    error_prefix="Qwen3.8",
    module_name=__name__,
    supports_compact_masks=True,
)
