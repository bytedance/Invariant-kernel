# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU installation guards; these do not qualify a real sharded execution."""
import importlib

import pytest
import torch
from torch.distributed.fsdp import FSDPModule

from invariant_kernel.integrations.transformers.gemma4._installation import modules_before_fsdp


@pytest.mark.parametrize("location", ["root", "descendant"])
@pytest.mark.parametrize("wrapper", ["public_mixin", "_fsdp_param_group", "_fsdp_wrapped_module"])
def test_preflight_rejects_every_fsdp_representation_including_none_markers(location, wrapper):
    model = torch.nn.Module()
    model.child = torch.nn.Linear(2, 2)
    selected = model if location == "root" else model.child
    if wrapper == "public_mixin":
        selected.__class__ = type("ShardedFixture", (FSDPModule, type(selected)), {})
    else:
        setattr(selected, wrapper, None)
    with pytest.raises(RuntimeError, match="before FSDP"):
        modules_before_fsdp(model, "install fixture")


_INSTALLERS = [
    ("rms_norm_backward", "install_gemma4_rms_norm_backward"),
    ("fused_mlp_activation", "install_gemma4_fused_mlp_activation"),
    ("memory_efficient_moe", "install_gemma4_memory_efficient_moe"),
    ("gather_moe", "install_gemma4_gather_moe"),
    ("native_schedule_moe", "install_gemma4_native_schedule_moe"),
    ("fused_head", "install_gemma4_fused_head"),
    ("stable_router_install", "install_gemma4_stable_router_gradients"),
    ("cute_swa_backward", "install_gemma4_cute_swa_backward"),
    ("direct_rope", "install_gemma4_direct_rope"),
    ("fused_attention_glue", "install_gemma4_fused_attention_glue"),
]


@pytest.mark.parametrize("module_name,entry", _INSTALLERS)
@pytest.mark.parametrize("location", ["root", "descendant"])
def test_installer_rejects_sharded_model_before_binding_or_loading_provider(module_name, entry, location, monkeypatch):
    module = importlib.import_module("invariant_kernel.integrations.transformers.gemma4." + module_name)
    if module_name == "direct_rope":
        monkeypatch.setattr(module, "_load_direct_rope_api", lambda: pytest.fail("loaded before preflight"))
    model = torch.nn.Module()
    model.child = torch.nn.Linear(2, 2)
    setattr(model if location == "root" else model.child, "_fsdp_wrapped_module", None)
    before = [(item, dict(vars(item))) for item in model.modules()]
    with pytest.raises(RuntimeError, match="before FSDP"):
        getattr(module, entry)(model)
    assert all(vars(item) == original for item, original in before)
