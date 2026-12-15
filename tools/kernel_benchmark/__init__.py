# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""Kernel-only OSS benchmark harness. Importing this package never imports CUDA."""

from __future__ import annotations

from pathlib import Path
import sys

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_DIR = _REPO_ROOT / "src"
for _entry in (str(_REPO_ROOT), str(_SRC_DIR)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)
