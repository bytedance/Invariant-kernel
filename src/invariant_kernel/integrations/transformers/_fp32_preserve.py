# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Shared helper to preserve FP32 Parameters and Buffers across ``module.to()``."""

from __future__ import annotations

from collections.abc import Callable
from types import MethodType

import torch


def preserve_fp32_state_across_module_to(
    model: torch.nn.Module,
    *,
    is_param: Callable[[str], bool],
    is_buffer: Callable[[str], bool],
    guard_attr: str,
) -> torch.nn.Module:
    """Wrap ``model.to`` so selected FP32 Parameters/Buffers survive dtype casts.

    Retains every ``nn.Parameter`` identity for FSDP2 and optimizers while
    leaving device-only moves (``target_dtype is None``) untouched.
    """
    if getattr(model, guard_attr, False):
        return model

    original_to = model.to

    def _to_preserving_fp32(_self: torch.nn.Module, *args, **kwargs):
        _, target_dtype, _, _ = torch._C._nn._parse_to(*args, **kwargs)
        if target_dtype is None or target_dtype is torch.float32:
            return original_to(*args, **kwargs)

        fp32_params = [
            parameter
            for name, parameter in _self.named_parameters()
            if is_param(name) and parameter.dtype is torch.float32
        ]
        param_snapshots = [
            (parameter, parameter.detach().clone())
            for parameter in fp32_params
            if not parameter.is_meta
        ]
        meta_params = [parameter for parameter in fp32_params if parameter.is_meta]

        modules = dict(_self.named_modules())
        fp32_buffers = [
            (modules[name.rpartition(".")[0]], name.rpartition(".")[2], buffer)
            for name, buffer in _self.named_buffers()
            if is_buffer(name) and buffer.dtype is torch.float32
        ]
        buffer_snapshots = [
            (owner, key, buffer.detach().clone())
            for owner, key, buffer in fp32_buffers
            if not buffer.is_meta
        ]
        meta_buffers = [
            (owner, key) for owner, key, buffer in fp32_buffers if buffer.is_meta
        ]

        result = original_to(*args, **kwargs)
        with torch.no_grad():
            for parameter, snapshot in param_snapshots:
                parameter.data = snapshot.to(device=parameter.device, dtype=torch.float32)
            for parameter in meta_params:
                parameter.data = parameter.data.to(dtype=torch.float32)
            for owner, key, snapshot in buffer_snapshots:
                buf = owner._buffers[key]
                buf.data = snapshot.to(device=buf.device, dtype=torch.float32)
            for owner, key in meta_buffers:
                buf = owner._buffers[key]
                buf.data = buf.data.to(dtype=torch.float32)
        return result

    model.to = MethodType(_to_preserving_fp32, model)
    setattr(model, guard_attr, True)
    return model


__all__ = ["preserve_fp32_state_across_module_to"]
