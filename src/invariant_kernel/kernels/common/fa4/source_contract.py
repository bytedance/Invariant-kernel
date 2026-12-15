# Copyright (c) 2022, the respective contributors, as shown by the flash-attention AUTHORS file
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: BSD-3-Clause
#
# This file has been modified by ByteDance Ltd. and/or its affiliates on 2026-09-21.
#
# Original file was released under the BSD 3-Clause License, with the full
# license text available at src/invariant_kernel/kernels/common/fa4/LICENSE.flash-attention.
#
# This modified file is released under the same license.

"""Fail closed on a different optional FA4 source distribution."""
from functools import lru_cache
import hashlib
import importlib
import importlib.metadata
import json
from pathlib import Path
import sys


@lru_cache(maxsize=1)
def verify_fa4_source():
    expected_version = '4.0.0b39'
    if importlib.metadata.version('flash-attn-4') != expected_version:
        raise RuntimeError('This experimental kernel requires the pinned FA4 4.0.0b39 source')
    root = Path(importlib.import_module('flash_attn.cute.interface').__file__).resolve().parent.parent
    manifest = json.loads(Path(__file__).with_name('fa4-helper-sha256.json').read_text())
    for relative, expected in manifest.items():
        path = root / relative
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise RuntimeError(f'FA4 source identity mismatch: {relative}; requalify a different source candidate')
    for name, module in tuple(sys.modules.items()):
        if name == 'flash_attn.cute' or name.startswith('flash_attn.cute.'):
            imported = getattr(module, '__file__', None)
            if imported is not None and not Path(imported).resolve().is_relative_to(root):
                raise RuntimeError(f'Mixed FA4 import roots: {name}')
    return str(root)
