# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Valid rows inside a dense Gemma invocation; attention keeps its dense ABI.

The already validated sequence layout supplies row lengths. Metadata follows
decoder kwargs through checkpoint replay, never mutable module/request state.
"""
from __future__ import annotations

from .._packed_row_metadata import create_dense_row_metadata_bundle

RowMetadata, _ACTIVE_ROWS, current_rows, rows_from_layout = create_dense_row_metadata_bundle(
    error_prefix="Gemma4",
    context_name="gemma4_dense_decoder_rows",
    module_name=__name__,
)
