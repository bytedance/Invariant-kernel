# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Preserve native FSDP A_log precision at VeRL's weight-export boundary."""

from __future__ import annotations

from functools import wraps

import torch
from torch.distributed.tensor import DTensor


def _patch_verl_qwen35_parameter_export() -> None:
    from verl.workers.engine.fsdp import transformer_impl

    engine_cls = transformer_impl.FSDPEngine
    original = engine_cls.get_per_tensor_param
    if getattr(original, "_qwen35_fp32_publication_patched", False):
        return

    @wraps(original)
    def export(self, *args, **kwargs):
        module = self.module
        if not getattr(module, "_qwen35_native_fsdp_precision", False):
            return original(self, *args, **kwargs)
        if transformer_impl.fsdp_version(module) != 2:
            raise RuntimeError("Qwen3.5 FP32 publication requires native FSDP2")
        if hasattr(module, "peft_config") or getattr(self, "_qat_enabled", False):
            raise RuntimeError("Qwen3.5 FP32 publication does not admit LoRA or QAT")

        # The pinned exporter casts every DTensor to BF16 but passes ordinary
        # tensors through. Materialize only the 960 FP32 scalars at its existing
        # state_dict boundary, before that lossy cast. All other tensors retain
        # upstream lazy materialization, key conversion and bucket transport.
        # This hook exists for this export call only: it neither alters live
        # Parameters nor installs a checkpoint/optimizer state-dict policy.
        calls = 0

        def preserve_fp32(_module, state, prefix, _metadata):
            nonlocal calls
            calls += 1
            selected = {name: value for name, value in state.items()
                        if name.endswith(".A_log")}
            if prefix or calls != 1 or len(selected) != 30 or sum(
                value.numel() for value in selected.values()
            ) != 960:
                raise RuntimeError("Qwen3.5 export expected exactly 30 A_log / 960 scalars")
            if any(not isinstance(value, DTensor) or value.dtype != torch.float32
                   for value in selected.values()):
                raise RuntimeError("Qwen3.5 export requires native FP32 A_log DTensors")
            device = transformer_impl.get_device_id()
            for name, value in selected.items():
                state[name] = value.detach().to(device, non_blocking=True).full_tensor()

        handle = module.register_state_dict_post_hook(preserve_fp32)
        try:
            result = original(self, *args, **kwargs)
        finally:
            handle.remove()
        if calls != 1:
            raise RuntimeError("Qwen3.5 exporter did not consume the FP32 state-dict seam")
        return result

    export._qwen35_fp32_publication_patched = True
    engine_cls.get_per_tensor_param = export

