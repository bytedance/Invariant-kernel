# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Per-(device, dtype) 1-element dummy output scratch buffer helper.

Prevents disabled or runtime-predicated writable kernel pointer slots from being
aliased to read-only input tensors while staying safe under CUDA Graph capture
(allocations created inside an active stream capture are not cached globally).
"""

from __future__ import annotations

import torch

_DUMMY_OUT_BUF_CACHE: dict[tuple[str, int | None, torch.dtype], torch.Tensor] = {}


def get_dummy_out_buf(device: torch.device | str, dtype: torch.dtype) -> torch.Tensor:
    """Return a 1-element dummy writable tensor on ``device`` with ``dtype``."""
    dev = device if isinstance(device, torch.device) else torch.device(device)
    if dev.type == "cuda":
        cuda_ok = torch.cuda.is_available()
        idx = (
            dev.index
            if dev.index is not None
            else (int(torch.cuda.current_device()) if cuda_ok else 0)
        )
        key = ("cuda", idx, dtype)
        buf = _DUMMY_OUT_BUF_CACHE.get(key)
        if buf is None or buf.is_inference():
            with torch.inference_mode(False), torch.no_grad():
                if cuda_ok:
                    with torch.cuda.device(dev):
                        buf = torch.empty((1,), dtype=dtype, device=dev)
                    if not torch.cuda.is_current_stream_capturing():
                        _DUMMY_OUT_BUF_CACHE[key] = buf
                else:
                    buf = torch.empty((1,), dtype=dtype, device=dev)
        return buf

    key = (dev.type, dev.index, dtype)
    buf = _DUMMY_OUT_BUF_CACHE.get(key)
    if buf is None or buf.is_inference():
        with torch.inference_mode(False), torch.no_grad():
            buf = torch.empty((1,), dtype=dtype, device=dev)
        _DUMMY_OUT_BUF_CACHE[key] = buf
    return buf


__all__ = ["get_dummy_out_buf"]
