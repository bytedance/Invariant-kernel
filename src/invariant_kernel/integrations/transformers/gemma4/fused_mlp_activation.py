# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Opt-in gated GELU fusion for the existing controlled Gemma MLP.

Only GELU and its following multiply are fused. Each projection still executes
through its module call, retaining FSDP/module hooks and the current forward and
gradient providers. This installer never enables whole-MLP rematerialization.
"""
from __future__ import annotations
from invariant_kernel.kernels.common.arch import is_sm100

from functools import partial
from types import MethodType

import torch
from torch.nn.modules import module as module_api

from ..controlled_linear import run_fused_multi_linears
from ._installation import modules_before_fsdp
from .invariant_linear import _controlled_dense_mlp_forward, _load_shared_linear_api


_HOOKS = ("_forward_pre_hooks", "_forward_hooks", "_backward_pre_hooks", "_backward_hooks")
_SHAPES = ((2112, 2816), (2112, 2816), (2816, 2112))


def _supported_module(module):
    original = getattr(module, "_gemma4_before_fused_activation", module.forward)
    if (type(module).__module__ != "transformers.models.gemma4.modeling_gemma4"
            or type(module).__name__ != "Gemma4TextMLP"
            or getattr(original, "__func__", None) is not type(module).forward
            or getattr(module, "_compiled_call_impl", None) is not None):
        return False
    activation = getattr(module, "act_fn", None)
    act = getattr(activation, "act", None)
    if (type(activation).__module__ != "transformers.activations"
            or type(activation).__name__ != "GELUTanh"
            or getattr(activation.forward, "__func__", None) is not type(activation).forward
            or not isinstance(act, partial) or act.func is not torch.nn.functional.gelu
            or act.args or act.keywords != {"approximate": "tanh"}
            or getattr(activation, "_compiled_call_impl", None) is not None
            or any(getattr(activation, name, None) for name in _HOOKS)
            or any(getattr(module_api, "_global" + name, None) for name in _HOOKS)):
        return False
    projections = tuple(getattr(module, name, None)
                        for name in ("gate_proj", "up_proj", "down_proj"))
    return all(type(projection) is torch.nn.Linear
               and projection.bias is None
               and tuple(projection.weight.shape) == shape
               and getattr(projection.forward, "__func__", None) is _controlled_dense_mlp_forward
               and getattr(projection, "_gemma4_controlled_dense_mlp", False)
               for projection, shape in zip(projections, _SHAPES))


def _fused_activation_forward(self, hidden_states):
    if (not _supported_module(self)
            or type(hidden_states) is not torch.Tensor
            or not hidden_states.is_cuda or hidden_states.dtype != torch.bfloat16
            or not is_sm100(hidden_states.device)):
        return self._gemma4_before_fused_activation(hidden_states)
    from invariant_kernel.kernels.gemma4.gated_gelu import gemma4_gated_gelu

    shared_linear_forward, _, _ = _load_shared_linear_api()
    gate, up = run_fused_multi_linears(
        hidden_states,
        (self.gate_proj, self.up_proj),
        forward_fn=shared_linear_forward,
        expected_forward_func=_controlled_dense_mlp_forward,
        required_attr="_gemma4_controlled_dense_mlp",
    )
    return self.down_proj(gemma4_gated_gelu(gate, up))


def install_gemma4_fused_mlp_activation(model: torch.nn.Module) -> dict[str, int]:
    """Install explicitly after controlled projections, before FSDP wrapping.

    Validate all targets before modifying any method. Activation customization
    and global module hooks fall back to the original MLP at runtime; projection
    and enclosing MLP hooks remain active because their module calls are kept.
    Parameters and checkpoint keys remain identical.
    """
    modules = modules_before_fsdp(model, "install Gemma fused activation")
    targets = [module for module in modules
               if type(module).__name__ == "Gemma4TextMLP"
               and getattr(module, "hidden_size", None) == 2816
               and getattr(getattr(module, "config", None), "hidden_activation", None)
               == "gelu_pytorch_tanh"]
    pending = []
    for module in targets:
        if getattr(module.forward, "__func__", None) is _fused_activation_forward:
            continue
        if not _supported_module(module) or hasattr(module, "_gemma4_before_fused_activation"):
            raise RuntimeError("fused Gemma activation requires original MLP/activation and controlled projections")
        pending.append(module)
    for module in pending:
        module._gemma4_before_fused_activation = module.forward
        module.forward = MethodType(_fused_activation_forward, module)
    return {"installed": len(pending), "already_installed": len(targets) - len(pending)}


__all__ = ["install_gemma4_fused_mlp_activation"]
