# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Shared preflight for Gemma operator installation, never device execution."""
from __future__ import annotations

import torch


def modules_before_fsdp(model: torch.nn.Module, operation: str) -> list[torch.nn.Module]:
    """Reject a sharded root or descendant before any installer mutation.

    FSDP2's public mixin need not expose a parameter-group attribute. FSDP1
    wrappers and older FSDP2 layouts have separate markers; even a marker set
    to None means the installer must not rebind the model. Repeated installs
    obey the same lifecycle boundary as first-time installs.
    """
    from torch.distributed.fsdp import FSDPModule

    modules = list(model.modules())
    if any(isinstance(module, FSDPModule)
           or hasattr(module, "_fsdp_param_group")
           or hasattr(module, "_fsdp_wrapped_module") for module in modules):
        raise RuntimeError(f"{operation} before FSDP wrapping")
    return modules
