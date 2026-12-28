# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""Private opt-in for the 189 frozen Gemma vision-tower RMS modules.

HF and vLLM have separate original-forward contracts. This adapter changes no
Parameters, buffers, flags, module hooks or projector methods. Default model
preparation does not call either installer.
"""
from __future__ import annotations

from types import MethodType

import torch

from invariant_kernel.integrations.transformers.gemma4._installation import modules_before_fsdp

def _rms_norm_eps(module: torch.nn.Module) -> float:
    eps = getattr(module, "eps", None)
    if eps is None:
        eps = getattr(module, "variance_epsilon", None)
    if eps is None:
        raise RuntimeError("Gemma vision RMS module has neither eps nor variance_epsilon")
    return float(eps)


def _fused_hf_forward(self, hidden_states):
    if self.with_scale and self.weight.requires_grad:
        raise RuntimeError("Gemma vision RMS requires frozen HF tower scales")
    from invariant_kernel.kernels.gemma4.vision.rms_fused import gemma4_vision_rms_fused

    # HF's frozen tower can run under grad-enabled outer training; only actual
    # tensor gradient dependencies are forbidden by the forward-only kernel.
    return gemma4_vision_rms_fused(hidden_states, self.weight if self.with_scale else None, _rms_norm_eps(self))


def _fused_vllm_forward(self, hidden_states):
    if torch.is_grad_enabled():
        raise RuntimeError("Gemma vLLM vision RMS is inference/no-grad only")
    from invariant_kernel.kernels.gemma4.vision.rms_fused import gemma4_vision_rms_fused

    return gemma4_vision_rms_fused(hidden_states, self.weight if self.with_scale else None, _rms_norm_eps(self))


def _vllm_invariant_enabled():
    from vllm.model_executor.determinism import batch_invariant

    return batch_invariant._batch_invariant_MODE and batch_invariant._batch_invariant_LIB is not None


def _install(model: torch.nn.Module, target: str) -> dict[str, int]:
    modules_before_fsdp(model, "install Gemma vision RMS")
    from transformers.models.gemma4.modeling_gemma4 import Gemma4RMSNorm
    from invariant_kernel.integrations.transformers.gemma4.invariant_vision import _vllm_vision_rms_norm_forward

    core = getattr(model, "model", model)
    tower = getattr(core, "vision_tower", None)
    if not isinstance(tower, torch.nn.Module):
        raise RuntimeError("Gemma vision RMS requires the complete vision tower")
    if target == "hf":
        if any(parameter.requires_grad for parameter in tower.parameters()):
            raise RuntimeError("Gemma vision RMS requires all HF tower Parameters frozen")
        original, candidate = _vllm_vision_rms_norm_forward, _fused_hf_forward
    else:
        if not _vllm_invariant_enabled():
            raise RuntimeError("Gemma vLLM vision RMS requires the active invariant mean provider")
        original, candidate = Gemma4RMSNorm.forward, _fused_vllm_forward
    roles = {f"encoder.layers.{layer}.{suffix}": (width,weighted)
             for layer in range(27) for suffix,width,weighted in (
                 ("input_layernorm",1152,True),("self_attn.q_norm",72,True),
                 ("self_attn.k_norm",72,True),("self_attn.v_norm",72,False),
                 ("post_attention_layernorm",1152,True),("pre_feedforward_layernorm",1152,True),
                 ("post_feedforward_layernorm",1152,True))}
    modules = {name:module for name,module in tower.named_modules() if isinstance(module,Gemma4RMSNorm)}
    if set(modules) != set(roles):
        raise RuntimeError("Gemma vision RMS requires exactly the 189 official tower norm locations")
    # Preflight every module before mutating any callable.
    installed = 0
    for name,module in modules.items():
        width,weighted = roles[name]
        if type(module) is not Gemma4RMSNorm or module.with_scale is not weighted or _rms_norm_eps(module) != 1e-6:
            raise RuntimeError("Gemma vision RMS module contract differs: "+name)
        if hasattr(module,"_gemma4_vllm_identity_weight"):
            raise RuntimeError("Projector norm must remain outside the vision tower fusion")
        if weighted and (module.weight.shape != (width,) or module.weight.dtype not in (torch.bfloat16,torch.float32)):
            raise RuntimeError("Gemma vision RMS scale contract differs: "+name)
        if not weighted and hasattr(module,"weight"):
            raise RuntimeError("Weightless vision V norm must not own a learned scale")
        if target == "vllm" and getattr(module._norm,"__func__",None) is not Gemma4RMSNorm._norm:
            raise RuntimeError("Gemma vLLM vision norm arithmetic differs: "+name)
        forward = getattr(module.forward,"__func__",None)
        if forward not in (original,candidate):
            raise RuntimeError("Gemma vision RMS original provider differs: "+name)
        if forward is candidate:
            if getattr(module,"_gemma4_fused_vision_rms_target",None) != target:
                raise RuntimeError("Gemma vision RMS target identity differs")
        elif target == "hf" and not getattr(module,"_gemma4_vllm_vision_rms_norm_installed",False):
            raise RuntimeError("Install the existing invariant HF vision frontend first")
        else:
            installed += 1
    for module in modules.values():
        module.forward = MethodType(candidate,module)
        module._gemma4_fused_vision_rms_target = target
    return dict(target_norms=189,installed_norms=installed,already_installed_norms=189-installed)


def install_gemma4_frozen_hf_vision_rms(model: torch.nn.Module) -> dict[str, int]:
    """Opt in after the invariant HF vision frontend, before FSDP/capture."""
    return _install(model,"hf")


def install_gemma4_inference_vllm_vision_rms(model: torch.nn.Module) -> dict[str, int]:
    """Opt in under the existing invariant vLLM provider; preserve all flags."""
    return _install(model,"vllm")


__all__ = ["install_gemma4_frozen_hf_vision_rms", "install_gemma4_inference_vllm_vision_rms"]
