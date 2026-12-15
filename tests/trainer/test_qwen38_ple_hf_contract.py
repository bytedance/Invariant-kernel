# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

from __future__ import annotations

import torch

from invariant_kernel.integrations.transformers.qwen3_8.ple import (
    install_qwen38_ple_hf_forward,
)


class _Norm(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.group_size = 2560
        self.eps = 1e-6
        self.weight = torch.nn.Parameter(torch.zeros(10240, dtype=torch.bfloat16))

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        grouped = value.float().reshape(*value.shape[:-1], 4, 2560)
        output = grouped * torch.rsqrt(
            grouped.pow(2).mean(dim=-1, keepdim=True) + self.eps
        )
        return (output.flatten(-2) * (1.0 + self.weight.float())).type_as(value)


class Qwen4ExpTextPLELayer(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.norm_key = _Norm()
        self.norm_query = _Norm()
        self.norm_conv = _Norm()


def test_qwen38_ple_binding_keeps_parameters_and_installs_shared_gate() -> None:
    module = Qwen4ExpTextPLELayer()
    before = {name: id(value) for name, value in module.named_parameters()}

    result = install_qwen38_ple_hf_forward(
        module, strict=True, allow_reference_on_cpu=True
    )
    second = install_qwen38_ple_hf_forward(
        module, strict=True, allow_reference_on_cpu=True
    )

    assert before == {name: id(value) for name, value in module.named_parameters()}
    assert result == second == {
        "ple_modules": 1,
        "norms": 3,
        "norm_provider": "vllm_e126687_grouped_gemma_rmsnorm_hc4",
        "module_glue": "transformers_eager_fixed_gate_sum",
        "backward_provider": "registered_grouped_rmsnorm_vjp",
        "admission": "naked_hf_only",
    }
    assert module._qwen38_ple_gate_provider == "fixed_row_sum_last_dim"
    assert set(before) == {
        "norm_key.weight",
        "norm_query.weight",
        "norm_conv.weight",
    }


def test_qwen38_ple_cpu_reference_preserves_native_autograd() -> None:
    torch.manual_seed(3801)
    module = Qwen4ExpTextPLELayer()
    value = torch.randn((2, 10240), dtype=torch.bfloat16, requires_grad=True)
    reference = module.norm_conv(value)
    reference.float().sum().backward()
    reference_grad = value.grad.detach().clone()

    value.grad = None
    install_qwen38_ple_hf_forward(
        module, strict=True, allow_reference_on_cpu=True
    )
    candidate = module.norm_conv(value)
    candidate.float().sum().backward()

    torch.testing.assert_close(candidate, reference, rtol=0, atol=0)
    torch.testing.assert_close(value.grad, reference_grad, rtol=0, atol=0)
