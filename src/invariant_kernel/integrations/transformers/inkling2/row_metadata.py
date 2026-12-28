# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Invocation-owned dense and packed row metadata for the Inkling-2 decoder."""

from __future__ import annotations

from .._packed_row_metadata import create_model_row_metadata_bundle

(
    RowMetadata,
    _ACTIVE_ROWS,
    current_rows,
    _decoder_forward,
    prepare_rows,
    rows_for_layer,
    install_row_metadata,
) = create_model_row_metadata_bundle(
    model_slug="inkling2",
    error_prefix="Inkling-2",
    module_name=__name__,
    supports_compact_masks=False,
)

ACTIVE_ROWS = _ACTIVE_ROWS

__all__ = [
    "ACTIVE_ROWS",
    "_ACTIVE_ROWS",
    "RowMetadata",
    "current_rows",
    "install_row_metadata",
    "prepare_rows",
    "rows_for_layer",
]
