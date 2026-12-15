# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Caller-owned decode output contract; checks do not read device contents."""
from __future__ import annotations

import torch


def validate_decode_output(output, shape, reference, *inputs):
    """Reject unsafe destinations before any convolution or recurrent mutation.

    Decode stores every output lane, including null/padded lanes. The caller
    owns storage through Graph replay; this helper never caches its address.
    Conservative storage-overlap rejection also covers differently typed views.
    """
    if (tuple(output.shape) != tuple(shape) or output.dtype != reference.dtype
            or output.device != reference.device or not output.is_contiguous()
            or output.data_ptr() % 16 or output.requires_grad):
        raise ValueError("GDN decode output requires matching shape/dtype/device, contiguous aligned storage without gradients")
    if any(t is not None and torch._C._overlaps(output, t) for t in (reference, *inputs)):
        raise ValueError("GDN decode output must not overlap inputs or state")
