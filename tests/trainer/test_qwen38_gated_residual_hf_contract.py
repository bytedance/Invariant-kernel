# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

from __future__ import annotations

import inspect

import pytest
import torch
import torch.nn.functional as F

from invariant_kernel.integrations.transformers.qwen3_8.gated_residual import (
    install_qwen38_gated_residual_hf_forward,
)
from invariant_kernel.kernels.qwen38.gr import gated_residual as qwen38_gated_residual
from invariant_kernel.kernels.qwen38.linear_configs import (
    QWEN38_LINEAR_CONFIG_CANDIDATE,
    QWEN38_TP4_SM100_LINEAR_CONFIGS,
    qwen38_linear_config,
)


class _Norm(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.group_size = 2560
        self.eps = 1e-6
        self.weight = torch.nn.Parameter(
            torch.zeros((10240,), dtype=torch.bfloat16)
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return value


class Qwen4ExpTextGatedResidual(torch.nn.Module):
    """CPU fixture with the exact official Parameter and glue topology."""

    def __init__(self, *, use_combine: bool = True) -> None:
        super().__init__()
        self.hc_count = 4
        self.hidden_size = 2560
        self.hc_norm = _Norm()
        self.input_mix_weight_down = torch.nn.Linear(
            10240, 320, bias=False, dtype=torch.bfloat16
        )
        self.input_mix_weight_up = torch.nn.Linear(
            320, 10240, bias=False, dtype=torch.bfloat16
        )
        self.block_inject_weight = (
            torch.nn.Linear(10240, 4, bias=False, dtype=torch.bfloat16)
            if use_combine
            else None
        )

    def forward(self, hyper_input: torch.Tensor):
        hyper_input_normed = self.hc_norm(hyper_input)
        input_mix_weight = F.silu(
            self.input_mix_weight_down(hyper_input_normed) / self.hc_count
        )
        input_mix_weight = torch.sigmoid(
            self.input_mix_weight_up(input_mix_weight)
        ).unflatten(-1, (self.hc_count, self.hidden_size))
        mixed_input = (
            input_mix_weight
            * hyper_input_normed.unflatten(
                -1, (self.hc_count, self.hidden_size)
            )
        ).mean(dim=-2)
        if self.block_inject_weight is None:
            return mixed_input
        injection_weights = 2 * torch.sigmoid(
            self.block_inject_weight(hyper_input_normed) / self.hc_count
        )
        return mixed_input, hyper_input, injection_weights


def test_qwen38_gr_kernel_freezes_rollout_and_hf_projection_shapes() -> None:
    assert qwen38_gated_residual.QWEN38_GR_LINEAR_SHAPES == {
        (320, 10240): "input_mix_weight_down",
        (10240, 320): "input_mix_weight_up",
        (4, 10240): "block_inject_weight",
        (336, 10240): "rollout_merged_down_inject_padding",
    }
    assert qwen38_gated_residual.QWEN38_GR_LINEAR_PROVIDER.startswith(
        "qwen38_gr_cute_s10_virtual_v1_up_"
    )
    source = inspect.getsource(
        qwen38_gated_residual._qwen38_gr_persistent_matmul_kernel.fn
    )
    assert "tl.range(start_pid, num_tiles, NUM_SMS, flatten=True)" in source
    assert "accumulator = tl.dot(input_tile, weight_tile, accumulator)" in source
    assert 'BLOCK_K=config["BLOCK_SIZE_K"]' in inspect.getsource(
        qwen38_gated_residual._qwen38_gr_linear_op._init_fn
    )
    norm_source = inspect.getsource(
        qwen38_gated_residual._qwen38_gr_grouped_rms_norm_kernel.fn
    )
    assert "tl.sum(values * values)" in norm_source
    assert "normalized += normalized * weight.to(tl.float32)" in norm_source


def test_qwen38_gr_adapter_keeps_parameters_and_default_hf_glue() -> None:
    module = Qwen4ExpTextGatedResidual()
    forward_function = module.forward.__func__
    before = {name: id(value) for name, value in module.named_parameters()}

    result = install_qwen38_gated_residual_hf_forward(
        module, strict=False, allow_reference_on_cpu=True
    )
    second = install_qwen38_gated_residual_hf_forward(
        module, strict=False, allow_reference_on_cpu=True
    )
    after = {name: id(value) for name, value in module.named_parameters()}

    assert before == after
    assert module._qwen38_gr_original_module_forward.__func__ is forward_function
    assert result == second == {
        "gated_residual_modules": 1,
        "combine_modules": 1,
        "projections": 3,
        "norm_provider": "vllm_e126687_grouped_gemma_rmsnorm_hc4",
        "linear_provider": (
            "qwen38_gr_cute_s10_virtual_v1_up_"
            + QWEN38_LINEAR_CONFIG_CANDIDATE
        ),
        "glue_provider": "sm100_fused_gr_glue_v1",
        "backward_provider": "sm100_fused_gr_vjps",
        "admission": "naked_hf_only",
    }
    assert set(after) == {
        "hc_norm.weight",
        "input_mix_weight_down.weight",
        "input_mix_weight_up.weight",
        "block_inject_weight.weight",
    }
    for linear in (
        module.input_mix_weight_down,
        module.input_mix_weight_up,
        module.block_inject_weight,
    ):
        assert hasattr(linear, "_qwen38_gr_original_forward")
        assert module not in linear._modules.values()
    assert hasattr(module.hc_norm, "_qwen38_gr_original_forward")

    default_source = inspect.getsource(module._qwen38_gr_original_module_forward.__func__)
    assert ".mean(dim=-2)" in default_source


def test_qwen38_gr_cpu_reference_preserves_forward_and_native_backward() -> None:
    torch.manual_seed(1031)
    module = Qwen4ExpTextGatedResidual()
    value = torch.randn((1, 10240), dtype=torch.bfloat16, requires_grad=True)

    reference = module(value)
    reference_loss = sum(output.float().sum() for output in reference)
    reference_loss.backward()
    reference_outputs = tuple(output.detach().clone() for output in reference)
    reference_input_grad = value.grad.detach().clone()
    reference_parameter_grads = {
        name: None if parameter.grad is None else parameter.grad.detach().clone()
        for name, parameter in module.named_parameters()
    }

    value.grad = None
    for parameter in module.parameters():
        parameter.grad = None
    install_qwen38_gated_residual_hf_forward(
        module, strict=False, allow_reference_on_cpu=True
    )
    candidate = module(value)
    candidate_loss = sum(output.float().sum() for output in candidate)
    candidate_loss.backward()

    assert all(
        torch.equal(actual, expected)
        for actual, expected in zip(candidate, reference_outputs, strict=True)
    )
    assert torch.equal(value.grad, reference_input_grad)
    for name, parameter in module.named_parameters():
        expected = reference_parameter_grads[name]
        if expected is None:
            assert parameter.grad is None
        else:
            assert torch.equal(parameter.grad, expected)


def test_qwen38_gr_adapter_rejects_cpu_candidate_route() -> None:
    module = Qwen4ExpTextGatedResidual()
    install_qwen38_gated_residual_hf_forward(module, strict=False)
    with pytest.raises(RuntimeError, match="CPU reference is test-only"):
        module(torch.zeros((1, 10240), dtype=torch.bfloat16))


def test_qwen38_gr_tuned_configs_are_shared_and_shape_wide() -> None:
    assert set(QWEN38_TP4_SM100_LINEAR_CONFIGS) == {
        (336, 10240),
        (320, 10240),
        (4, 10240),
        (10240, 320),
        (4096, 2560),
        (24, 2560),
        (3584, 2560),
        (640, 2560),
        (2560, 1536),
        (10240, 2560),
        (2560, 2560),
        (62080, 2560),
    }
    assert {
        QWEN38_TP4_SM100_LINEAR_CONFIGS[key].block_k
        for key in ((336, 10240), (320, 10240), (4, 10240))
    } == {512}
    assert QWEN38_TP4_SM100_LINEAR_CONFIGS[(10240, 320)].block_k == 64
    assert qwen38_linear_config(1, 336, 10240) == {
        "BLOCK_SIZE_M": 16,
        "BLOCK_SIZE_N": 16,
        "BLOCK_SIZE_K": 512,
        "GROUP_SIZE_M": 8,
        "num_warps": 4,
        "num_stages": 4,
    }
    assert qwen38_linear_config(512, 320, 10240) == {
        "BLOCK_SIZE_M": 64,
        "BLOCK_SIZE_N": 32,
        "BLOCK_SIZE_K": 512,
        "GROUP_SIZE_M": 8,
        "num_warps": 4,
        "num_stages": 2,
    }
    assert qwen38_linear_config(8192, 4, 10240)["BLOCK_SIZE_M"] == 32
    assert qwen38_linear_config(16, 10240, 320)["num_warps"] == 4
    assert qwen38_linear_config(1, 4096, 2560)["BLOCK_SIZE_K"] == 256
    assert qwen38_linear_config(8192, 4096, 2560)["BLOCK_SIZE_M"] == 128
    assert qwen38_linear_config(1, 24, 2560)["BLOCK_SIZE_K"] == 512
    assert qwen38_linear_config(1, 10240, 2560)["BLOCK_SIZE_K"] == 128
    assert qwen38_linear_config(1, 62080, 2560)["BLOCK_SIZE_N"] == 256
    with pytest.raises(RuntimeError, match="unsupported tuned"):
        qwen38_linear_config(1, 1, 1)


def test_qwen38_gr_strict_inventory_fails_closed() -> None:
    with pytest.raises(RuntimeError, match="97 GR modules"):
        install_qwen38_gated_residual_hf_forward(
            Qwen4ExpTextGatedResidual(),
            strict=True,
            allow_reference_on_cpu=True,
        )


def test_qwen38_gr_norm_preserves_fp32_master_weight_grad(monkeypatch) -> None:
    from invariant_kernel.integrations.transformers.qwen3_8 import gated_residual as gr_adapter
    from invariant_kernel.kernels.qwen38.gr import gated_residual as gr_kernel

    class DummyFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, w, eps):
            ctx.save_for_backward(x, w)
            return x

        @staticmethod
        def backward(ctx, grad_out):
            x, w = ctx.saved_tensors
            return grad_out, torch.ones_like(w), None

    monkeypatch.setattr(gr_kernel, "_Qwen38GroupedRmsNorm", DummyFn)

    norm = torch.nn.Module()
    norm.weight = torch.nn.Parameter(torch.randn(4, 2560, dtype=torch.float32))
    norm.eps = 1e-6
    norm._qwen38_gr_allow_reference_on_cpu = False

    class FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self):  # type: ignore[override]
            return True

    x = torch.randn(2, 10240, dtype=torch.bfloat16, requires_grad=True)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    y = gr_adapter._gr_norm_forward(norm, x)
    y.float().sum().backward()
    assert norm.weight.grad is not None
    assert norm.weight.grad.dtype == torch.float32


def test_qwen38_gr_sm100_schedules_never_require_deepgemm_and_cover_320k() -> None:
    from invariant_kernel.kernels.qwen38.gr import virtual as gr_virtual

    # gr_up stays native SM100 CuTe/QuACK across every M up to 320K+ (no DeepGEMM fallback).
    for m in (1, 8, 9, 16, 17, 64, 65, 128, 192, 193, 384, 385, 1024, 1537, 2561, 12289, 32768, 262144, 327680):
        spec = qwen38_gated_residual._select_sm100_gr_up_spec(m)
        assert spec != "deep_gemm" and not spec.startswith("dg_")

    # K=10240 virtual split-10 schedule contracts across N in {4, 320, 336}.
    assert gr_virtual.selected_tile(128, 4) is None
    assert gr_virtual.selected_tile(1024, 4) is None
    assert gr_virtual.selected_tile(2048, 4) == (64, 16)
    for n in (320, 336):
        assert gr_virtual.selected_tile(64, n) is None
        assert gr_virtual.selected_tile(128, n) is None
        cfg_1k = gr_virtual._selected_virtual_config(1024, n)
        assert cfg_1k is not None and cfg_1k["tile_k"] == 128 and cfg_1k["persistent"] is False
        cfg_4k = gr_virtual._selected_virtual_config(4096, n)
        assert cfg_4k is not None and cfg_4k["cluster_m"] == 2 and cfg_4k["cluster_n"] == 2
    cfg_336_big = gr_virtual._selected_virtual_config(65536, 336)
    assert cfg_336_big is not None and (cfg_336_big["tile_m"], cfg_336_big["tile_n"]) == (256, 192)
    assert cfg_336_big["raster_order"] == "AlongM" and cfg_336_big["swizzle"] == 1

