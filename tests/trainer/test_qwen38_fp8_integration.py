# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU contracts and SM100 GPU 0-ULP + STE tests for Qwen3.8 FP8 W8A8 trainer & RL configs."""

from __future__ import annotations

import ast
import importlib
from pathlib import Path
import sys
from types import MethodType, SimpleNamespace
from typing import Any

import pytest
import torch
from torch import nn
import torch.nn.functional as F

from _shared.cuda import require_sm100
from _shared.numerics import assert_zero_ulp

REPO_ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# Lightweight Qwen3.8 mock hierarchy builders (CPU / meta, zero checkpoint I/O)
# ---------------------------------------------------------------------------


class _DummyQsaIndexer(nn.Module):
    def __init__(self, *, device: str = "meta", dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        self.index_qk_proj = nn.Linear(2560, 640, bias=False, device=device, dtype=dtype)
        self.q_layernorm = nn.Module()
        self.q_layernorm.weight = nn.Parameter(torch.ones(128, device=device, dtype=dtype))
        self.q_layernorm.eps = 1e-6
        self.k_layernorm = nn.Module()
        self.k_layernorm.weight = nn.Parameter(torch.ones(128, device=device, dtype=dtype))
        self.k_layernorm.eps = 1e-6


class Qwen4ExpTextAttention(nn.Module):
    def __init__(self, *, device: str = "meta", dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        self.indexer = _DummyQsaIndexer(device=device, dtype=dtype)
        self.q_proj = nn.Linear(2560, 12288, bias=False, device=device, dtype=dtype)
        self.k_proj = nn.Linear(2560, 512, bias=False, device=device, dtype=dtype)
        self.v_proj = nn.Linear(2560, 512, bias=False, device=device, dtype=dtype)
        self.o_proj = nn.Linear(6144, 2560, bias=False, device=device, dtype=dtype)
        self.attention_dropout = 0.0

    def forward(self, hidden_states: torch.Tensor, **kwargs):
        del kwargs
        return hidden_states, None


class Qwen4ExpTextGatedDeltaNet(nn.Module):
    def __init__(self, *, device: str = "meta", dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        self.A_log = nn.Parameter(torch.zeros(48, device=device, dtype=torch.float32))
        self.dt_bias = nn.Parameter(torch.zeros(48, device=device, dtype=dtype))
        self.in_proj_qkv = nn.Linear(2560, 10240, bias=False, device=device, dtype=dtype)
        self.in_proj_z = nn.Linear(2560, 6144, bias=False, device=device, dtype=dtype)
        self.in_proj_b = nn.Linear(2560, 48, bias=False, device=device, dtype=dtype)
        self.in_proj_a = nn.Linear(2560, 48, bias=False, device=device, dtype=dtype)
        self.out_proj = nn.Linear(6144, 2560, bias=False, device=device, dtype=dtype)
        self.norm = nn.Module()
        self.norm.weight = nn.Parameter(torch.ones(128, device=device, dtype=dtype))
        self.norm.activation = "sigmoid"
        self.norm.variance_epsilon = 1e-6

    def forward(self, hidden_states: torch.Tensor, **kwargs) -> torch.Tensor:
        del kwargs
        return hidden_states


class _DummyGate(nn.Module):
    def __init__(
        self,
        num_experts: int = 512,
        *,
        device: str = "meta",
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.top_k = 10
        self.norm_topk_prob = True
        self.weight = nn.Parameter(torch.empty((num_experts, 2560), device=device, dtype=dtype))


class _DummyExperts(nn.Module):
    def __init__(
        self, local_experts: int = 512, *, device: str = "meta", dtype: torch.dtype = torch.bfloat16
    ) -> None:
        super().__init__()
        self.gate_up_proj = nn.Parameter(
            torch.zeros((local_experts, 1280, 2560), device=device, dtype=dtype)
        )
        self.down_proj = nn.Parameter(
            torch.zeros((local_experts, 2560, 640), device=device, dtype=dtype)
        )

    def forward(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        raise AssertionError("original experts.forward must be replaced")


class Qwen4ExpTextSparseMoeBlock(nn.Module):
    def __init__(
        self,
        local_experts: int = 512,
        *,
        num_experts: int = 512,
        device: str = "meta",
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.gate = _DummyGate(num_experts, device=device, dtype=dtype)
        self.experts = _DummyExperts(local_experts, device=device, dtype=dtype)
        self.shared_expert = nn.Module()
        self.shared_expert.gate_proj = nn.Linear(2560, 640, bias=False, device=device, dtype=dtype)
        self.shared_expert.up_proj = nn.Linear(2560, 640, bias=False, device=device, dtype=dtype)
        self.shared_expert.down_proj = nn.Linear(640, 2560, bias=False, device=device, dtype=dtype)
        self.shared_expert_gate = nn.Linear(2560, 1, bias=False, device=device, dtype=dtype)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        raise AssertionError("original MoE forward must be replaced")


class _MockQwen38Model(nn.Module):
    def __init__(self, *, local_experts: int = 512, device: str = "meta") -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.language_model = nn.Module()
        gdn_layer = nn.Module()
        gdn_layer.layer_type = "linear_attention"
        gdn_layer.block_type = "linear_attention"
        gdn_layer.linear_attn = Qwen4ExpTextGatedDeltaNet(device=device)
        gdn_layer.mlp = Qwen4ExpTextSparseMoeBlock(local_experts=local_experts, device=device)
        qsa_layer = nn.Module()
        qsa_layer.layer_type = "indexed_attention"
        qsa_layer.block_type = "indexed_attention"
        qsa_layer.self_attn = Qwen4ExpTextAttention(device=device)
        qsa_layer.mlp = Qwen4ExpTextSparseMoeBlock(local_experts=local_experts, device=device)
        self.model.language_model.layers = nn.ModuleList([gdn_layer, qsa_layer])
        self.model.language_model.config = SimpleNamespace(use_cache=True)
        self.lm_head = nn.Linear(2560, 248320, bias=False, device=device, dtype=torch.bfloat16)
        self.config = SimpleNamespace(use_cache=True, text_config=self.model.language_model.config)


def _stub_qwen38_attention_backends(monkeypatch: pytest.MonkeyPatch) -> None:
    from invariant_kernel.kernels.qwen38 import (
        linear as qwen38_linear,
        o_projection_cute as qwen38_o_projection_cute,
    )

    fake_dg = SimpleNamespace(__version__="2.6.1", bf16_gemm_nt=lambda *a, **kw: None)
    monkeypatch.setitem(sys.modules, "deep_gemm", fake_dg)
    qwen38_linear._load_deep_gemm.cache_clear()
    monkeypatch.setattr(
        qwen38_o_projection_cute,
        "qwen38_o_projection_cute_status",
        lambda: {"available": True, "error": None},
    )


# ===========================================================================
# 1. RL Config Composition, Validation, and Single-Variable Isolation
# ===========================================================================


def test_qwen38_geo3k_8gpu_fp8_recipe_composition_validation_and_isolation() -> None:
    from entry.rl.main import compose_recipe
    from entry.rl.validate import (
        validate_arm_isolation,
        validate_rl_config,
        validate_verl_schema,
    )

    bf16_recipe = compose_recipe("configs/rl/recipes/qwen38_geo3k_8gpu.yaml")
    fp8_recipe = compose_recipe("configs/rl/recipes/qwen38_geo3k_8gpu_fp8.yaml")

    assert bf16_recipe.arm == "invariant_veomni"
    assert fp8_recipe.arm == "invariant_veomni_fp8"
    assert fp8_recipe.config["trainer"]["save_freq"] == -1
    assert fp8_recipe.config["trainer"]["experiment_name"] == "qwen38_geo3k_8gpu_fp8"
    assert fp8_recipe.config["trainer"]["nnodes"] == 1
    assert fp8_recipe.config["trainer"]["n_gpus_per_node"] == 8
    assert fp8_recipe.config["actor_rollout_ref"]["actor"]["veomni"]["expert_parallel_size"] == 8
    assert fp8_recipe.config["actor_rollout_ref"]["rollout"]["tensor_model_parallel_size"] == 4
    assert fp8_recipe.config["actor_rollout_ref"]["rollout"]["expert_parallel_size"] == 4
    assert (
        fp8_recipe.config["actor_rollout_ref"]["model"]["external_lib"]
        == "invariant_kernel.integrations.veomni.verl_qwen3_8_fp8"
    )
    assert (
        fp8_recipe.config["ray_kwargs"]["ray_init"]["runtime_env"]["env_vars"][
            "VERL_USE_EXTERNAL_MODULES"
        ]
        == "invariant_kernel.integrations.veomni.verl_qwen3_8_fp8"
    )
    add_cfg = fp8_recipe.config["actor_rollout_ref"]["rollout"]["engine_kwargs"]["vllm"][
        "additional_config"
    ]
    assert add_cfg["qwen38_fp8_w8a8"] is True
    assert add_cfg.get("qwen35_fp8_w8a8") is not True

    report = validate_rl_config(
        fp8_recipe.config,
        arm="invariant_veomni_fp8",
        check_paths=False,
        check_reward_exists=True,
        check_verl_schema=False,
    )
    assert report["ok"] is True, report["errors"]

    if importlib.util.find_spec("verl") is not None and importlib.util.find_spec("omegaconf") is not None:
        schema_errors = validate_verl_schema(fp8_recipe.config)
        assert not schema_errors, schema_errors

    # Strict single-variable diff between qwen38_geo3k_8gpu.yaml and qwen38_geo3k_8gpu_fp8.yaml
    # when experiment_name is matched.
    bf16_matched = compose_recipe(
        "configs/rl/recipes/qwen38_geo3k_8gpu.yaml", experiment_name="q38_shared"
    )
    fp8_matched = compose_recipe(
        "configs/rl/recipes/qwen38_geo3k_8gpu_fp8.yaml", experiment_name="q38_shared"
    )
    isolation = validate_arm_isolation(
        bf16_matched.config,
        fp8_matched.config,
        arm_a="invariant_veomni",
        arm_b="invariant_veomni_fp8",
    )
    assert isolation["ok"] is True, isolation["violations"]
    expected_diff_keys = {
        "actor_rollout_ref.model.external_lib",
        "ray_kwargs.ray_init.runtime_env.env_vars.VERL_USE_EXTERNAL_MODULES",
        "actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.qwen38_fp8_w8a8",
    }
    assert set(isolation["diff"].keys()) == expected_diff_keys
    assert isolation["diff"]["actor_rollout_ref.model.external_lib"] == {
        "a": "invariant_kernel.integrations.veomni.verl_qwen3_8",
        "b": "invariant_kernel.integrations.veomni.verl_qwen3_8_fp8",
    }
    assert isolation["diff"][
        "actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.qwen38_fp8_w8a8"
    ] == {"a": None, "b": True}

    # Same-recipe --arm override isolation must also pass cleanly.
    fp8_from_base = compose_recipe(
        "configs/rl/recipes/qwen38_geo3k_8gpu.yaml", arm="invariant_veomni_fp8"
    )
    iso_same = validate_arm_isolation(
        bf16_recipe.config,
        fp8_from_base.config,
        arm_a="invariant_veomni",
        arm_b="invariant_veomni_fp8",
    )
    assert iso_same["ok"] is True, iso_same["violations"]
    assert set(iso_same["diff"].keys()) == expected_diff_keys

    # Reject missing qwen38_fp8_w8a8 or leaked qwen35_fp8_w8a8=true on Qwen3.8 FP8 arm.
    bad_missing = compose_recipe(
        "configs/rl/recipes/qwen38_geo3k_8gpu_fp8.yaml",
        set_overrides=[
            "actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.qwen38_fp8_w8a8=false"
        ],
    )
    bad_missing_rep = validate_rl_config(bad_missing.config, arm="invariant_veomni_fp8")
    assert bad_missing_rep["ok"] is False
    assert any("qwen38_fp8_w8a8=true" in err for err in bad_missing_rep["errors"])

    bad_cross = compose_recipe(
        "configs/rl/recipes/qwen38_geo3k_8gpu_fp8.yaml",
        set_overrides=[
            "actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.qwen35_fp8_w8a8=true"
        ],
    )
    bad_cross_rep = validate_rl_config(bad_cross.config, arm="invariant_veomni_fp8")
    assert bad_cross_rep["ok"] is False
    assert any("qwen35_fp8_w8a8=true" in err for err in bad_cross_rep["errors"])


# ===========================================================================
# 2. Attention & MoE Installer Contracts (CPU / Meta, Zero Skips)
# ===========================================================================


def test_qwen38_attention_installer_bf16_vs_fp8_policy_and_param_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from invariant_kernel.integrations.transformers.qwen3_8.attention import (
        _attention_o_projection_forward,
        _attention_projection_forward,
        _can_use_multi_fp8_input_proj,
        _can_use_multi_input_proj,
        _fp8_attention_o_projection_forward,
        _fp8_attention_projection_forward,
        install_qwen38_attention_hf_forward,
    )
    from invariant_kernel.kernels.qwen38 import linear as qwen38_linear

    _stub_qwen38_attention_backends(monkeypatch)
    try:
        # 1. Default BF16 preserves 100% existing bindings and parameter identity.
        model_bf16 = _MockQwen38Model(device="meta")
        before_bf16 = tuple((n, id(p)) for n, p in model_bf16.named_parameters())
        res_bf16 = install_qwen38_attention_hf_forward(model_bf16, strict=False, fp8_w8a8=False)
        assert tuple((n, id(p)) for n, p in model_bf16.named_parameters()) == before_bf16
        assert "fp8_w8a8" not in res_bf16
        assert res_bf16["input_projection_provider"] == "deepgemm_bf16_nt_split_parameters"
        assert res_bf16["o_projection_provider"] == "cute_sm100_qwen38_four_leaf_o_projection"

        gdn_bf16 = model_bf16.model.language_model.layers[0].linear_attn
        qsa_bf16 = model_bf16.model.language_model.layers[1].self_attn
        for mod in (
            qsa_bf16.indexer.index_qk_proj,
            qsa_bf16.q_proj,
            qsa_bf16.k_proj,
            qsa_bf16.v_proj,
            gdn_bf16.in_proj_qkv,
            gdn_bf16.in_proj_z,
            gdn_bf16.in_proj_b,
            gdn_bf16.in_proj_a,
        ):
            assert mod.forward.__func__ is _attention_projection_forward
            assert mod._qwen38_fp8_w8a8 is False
        assert qsa_bf16.o_proj.forward.__func__ is _attention_o_projection_forward
        assert gdn_bf16.out_proj.forward.__func__ is _attention_o_projection_forward
        assert _can_use_multi_input_proj((qsa_bf16.q_proj, qsa_bf16.k_proj, qsa_bf16.v_proj)) is True
        assert _can_use_multi_fp8_input_proj((qsa_bf16.q_proj, qsa_bf16.k_proj, qsa_bf16.v_proj)) is False

        # 2. FP8 default (include_gdn=False): QSA binds FP8, GDN stays BF16.
        model_fp8 = _MockQwen38Model(device="meta")
        before_fp8 = tuple((n, id(p)) for n, p in model_fp8.named_parameters())
        res_fp8 = install_qwen38_attention_hf_forward(
            model_fp8, strict=False, fp8_w8a8=True, fp8_use_ue8m0=True, tp_size=4
        )
        assert tuple((n, id(p)) for n, p in model_fp8.named_parameters()) == before_fp8
        assert res_fp8["fp8_w8a8"] is True
        assert res_fp8["fp8_use_ue8m0"] is True
        assert res_fp8["fp8_include_gdn"] is False
        assert res_fp8["fp8_tp_size"] == 4
        assert res_fp8["fp8_qsa_input_projections"] == 4
        assert res_fp8["fp8_gdn_input_projections"] == 0
        assert res_fp8["fp8_qsa_o_projections"] == 1
        assert res_fp8["fp8_gdn_o_projections"] == 0

        gdn_fp8 = model_fp8.model.language_model.layers[0].linear_attn
        qsa_fp8 = model_fp8.model.language_model.layers[1].self_attn
        for mod in (
            qsa_fp8.indexer.index_qk_proj,
            qsa_fp8.q_proj,
            qsa_fp8.k_proj,
            qsa_fp8.v_proj,
        ):
            assert mod.forward.__func__ is _fp8_attention_projection_forward
            assert mod._qwen38_fp8_w8a8 is True
            assert mod._qwen38_fp8_use_ue8m0 is True
            assert mod._qwen38_direct_backward is True
        assert qsa_fp8.o_proj.forward.__func__ is _fp8_attention_o_projection_forward
        assert qsa_fp8.o_proj._qwen38_fp8_w8a8 is True
        assert qsa_fp8.o_proj._qwen38_fp8_tp_size == 4
        assert qsa_fp8.o_proj._qwen38_direct_backward is True

        for mod in (gdn_fp8.in_proj_qkv, gdn_fp8.in_proj_z, gdn_fp8.in_proj_b, gdn_fp8.in_proj_a):
            assert mod.forward.__func__ is _attention_projection_forward
            assert mod._qwen38_fp8_w8a8 is False
        assert gdn_fp8.out_proj.forward.__func__ is _attention_o_projection_forward
        assert gdn_fp8.out_proj._qwen38_fp8_w8a8 is False

        assert _can_use_multi_fp8_input_proj(
            (qsa_fp8.indexer.index_qk_proj, qsa_fp8.q_proj, qsa_fp8.k_proj, qsa_fp8.v_proj)
        ) is True
        assert _can_use_multi_input_proj((qsa_fp8.q_proj, qsa_fp8.k_proj, qsa_fp8.v_proj)) is True

        # 3. FP8 with include_gdn=True and tp_size=8: GDN qkv/z/out_proj bind FP8; b/a stay BF16.
        model_gdn = _MockQwen38Model(device="meta")
        res_gdn = install_qwen38_attention_hf_forward(
            model_gdn,
            strict=False,
            fp8_w8a8=True,
            fp8_include_gdn=True,
            tp_size=8,
        )
        assert res_gdn["fp8_gdn_input_projections"] == 2
        assert res_gdn["fp8_gdn_o_projections"] == 1
        assert res_gdn["fp8_tp_size"] == 8
        gdn_opt = model_gdn.model.language_model.layers[0].linear_attn
        assert gdn_opt.in_proj_qkv.forward.__func__ is _fp8_attention_projection_forward
        assert gdn_opt.in_proj_z.forward.__func__ is _fp8_attention_projection_forward
        assert gdn_opt.in_proj_b.forward.__func__ is _attention_projection_forward
        assert gdn_opt.in_proj_a.forward.__func__ is _attention_projection_forward
        assert gdn_opt.out_proj.forward.__func__ is _fp8_attention_o_projection_forward
        assert gdn_opt.out_proj._qwen38_fp8_tp_size == 8
        assert _can_use_multi_input_proj(
            (gdn_opt.in_proj_qkv, gdn_opt.in_proj_z, gdn_opt.in_proj_b, gdn_opt.in_proj_a)
        ) is False

        # Invalid tp_size fails closed.
        with pytest.raises(ValueError, match="tp_size"):
            install_qwen38_attention_hf_forward(model_fp8, strict=False, fp8_w8a8=True, tp_size=3)
    finally:
        qwen38_linear._load_deep_gemm.cache_clear()


def test_qwen38_moe_installer_and_ep_fp8_wiring_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dataclasses import replace

    from invariant_kernel.integrations.transformers.qwen3_8 import modeling as q38_moe
    from invariant_kernel.kernels.qwen38.spec import QWEN38_FLASH_NEXT_SPEC

    # 0. Full 512-expert default spec resolution & shape guard on meta (zero RAM).
    block_meta_512 = Qwen4ExpTextSparseMoeBlock(local_experts=512, device="meta")
    before_meta = tuple((n, id(p)) for n, p in block_meta_512.named_parameters())
    sum_meta = q38_moe.install_qwen38_moe_hf_forward(
        block_meta_512, max_tokens=256, strict=False, fp8_w8a8=True, fp8_use_ue8m0=True
    )
    assert tuple((n, id(p)) for n, p in block_meta_512.named_parameters()) == before_meta
    assert sum_meta["forward_provider"] == "sm100_fp8_w8a8_complete_virtual_ep4"

    # Use 8 global experts (with full H=2560, I=640, top_k=10) for physical CPU forward/autograd
    # wiring so EP=1 + EP=8 dense BF16 weights & VJP grads take ~150 MiB instead of ~10.65 GiB.
    cpu_num_e = 8
    cpu_spec = replace(
        QWEN38_FLASH_NEXT_SPEC,
        moe=replace(QWEN38_FLASH_NEXT_SPEC.moe, num_experts=cpu_num_e),
    )

    # 1. EP=1: BF16 default vs FP8 W8A8 forward & autograd dispatch.
    block_ep1 = Qwen4ExpTextSparseMoeBlock(
        local_experts=cpu_num_e, num_experts=cpu_num_e, device="cpu"
    )
    before = tuple((n, id(p)) for n, p in block_ep1.named_parameters())
    sum_bf16 = q38_moe.install_qwen38_moe_hf_forward(
        block_ep1, max_tokens=256, strict=False, fp8_w8a8=False, spec=cpu_spec
    )
    assert tuple((n, id(p)) for n, p in block_ep1.named_parameters()) == before
    assert "fp8_w8a8" not in sum_bf16
    assert block_ep1._qwen38_fp8_w8a8 is False
    assert block_ep1.experts._qwen38_fp8_w8a8 is False

    sum_fp8 = q38_moe.install_qwen38_moe_hf_forward(
        block_ep1,
        max_tokens=256,
        strict=False,
        fp8_w8a8=True,
        fp8_use_ue8m0=True,
        spec=cpu_spec,
    )
    assert tuple((n, id(p)) for n, p in block_ep1.named_parameters()) == before
    assert sum_fp8["fp8_w8a8"] is True
    assert sum_fp8["fp8_use_ue8m0"] is True
    assert sum_fp8["forward_provider"] == "sm100_fp8_w8a8_complete_virtual_ep4"
    assert block_ep1._qwen38_fp8_w8a8 is True
    assert block_ep1._qwen38_fp8_use_ue8m0 is True
    assert block_ep1.experts._qwen38_fp8_w8a8 is True

    fp8_ep1_calls: list[dict[str, Any]] = []

    def _fake_fp8_complete(
        x_flat, *params, max_tokens, ep_tree_leaves=4, use_ue8m0=True
    ):
        del params
        fp8_ep1_calls.append(
            {
                "m": int(x_flat.shape[0]),
                "max_tokens": max_tokens,
                "ep_tree_leaves": ep_tree_leaves,
                "use_ue8m0": use_ue8m0,
            }
        )
        m = int(x_flat.shape[0])
        ids = torch.arange(10, dtype=torch.int32).unsqueeze(0).expand(m, -1).contiguous()
        weights = torch.full((m, 10), 0.1, dtype=torch.float32)
        logits = torch.zeros((m, cpu_num_e), dtype=torch.bfloat16)
        return x_flat.clone(), logits, weights, ids

    monkeypatch.setattr(q38_moe, "qwen38_fp8_complete_moe_forward", _fake_fp8_complete)
    x_cpu = torch.randn((2, 3, 2560), dtype=torch.bfloat16)
    with torch.no_grad():
        out_nograd = block_ep1(x_cpu)
    assert out_nograd.shape == x_cpu.shape
    assert fp8_ep1_calls[-1] == {
        "m": 6,
        "max_tokens": 256,
        "ep_tree_leaves": 4,
        "use_ue8m0": True,
    }

    # Autograd call invokes _CompleteMoE -> qwen38_fp8_complete_moe_forward fallback on CPU.
    vjp_called: list[bool] = []
    monkeypatch.setattr(
        q38_moe,
        "qwen38_moe_vjp",
        lambda saved, needs, grad, ids, **kw: (
            vjp_called.append(True)
            or tuple(
                torch.ones_like(t) if n else None for t, n in zip(saved, needs, strict=True)
            )
        ),
    )
    x_grad = x_cpu.clone().requires_grad_(True)
    out_grad = block_ep1(x_grad)
    out_grad.float().sum().backward()
    assert len(fp8_ep1_calls) == 2
    assert vjp_called == [True]
    assert x_grad.grad is not None
    del block_ep1, out_grad, x_grad

    # 2. EP > 1: verify fp8_w8a8=True threads fp8 kwargs into _qwen38_ep_all2all_{forward,autograd}
    # while shared expert & router stay BF16.
    ep_size = 8
    fake_group = object()
    block_ep8 = Qwen4ExpTextSparseMoeBlock(
        local_experts=cpu_num_e // ep_size, num_experts=cpu_num_e, device="cpu"
    )
    q38_moe.install_qwen38_moe_hf_forward(
        block_ep8,
        max_tokens=256,
        strict=False,
        ep_state_fn=lambda: (ep_size, 0, fake_group),
        ep_tree_leaves=4,
        fp8_w8a8=True,
        fp8_use_ue8m0=True,
        spec=cpu_spec,
    )
    assert block_ep8._qwen38_fp8_w8a8 is True
    assert block_ep8.experts._qwen38_fp8_w8a8 is True

    ep_records: list[dict[str, Any]] = []

    def _fake_route_and_shared(x_flat, router_b, gate_b, up_b, down_b, scalar_b, *, ep_tree_leaves=4):
        assert all(t.dtype is torch.bfloat16 for t in (router_b, gate_b, up_b, down_b, scalar_b))
        m = int(x_flat.shape[0])
        ids = torch.arange(10, dtype=torch.int32).unsqueeze(0).expand(m, -1).contiguous()
        weights = torch.full((m, 10), 0.1, dtype=torch.float32)
        leaves = torch.zeros((ep_tree_leaves, m, 2560), dtype=torch.bfloat16)
        return weights, ids, leaves

    def _fake_ep_fwd(
        x_flat,
        w13_b,
        w2_b,
        topk_weights,
        topk_ids,
        *,
        ep_group,
        shared_leaves,
        ep_tree_leaves=4,
        fp8_w8a8=False,
        fp8_use_ue8m0=True,
    ):
        del w13_b, w2_b, topk_weights, topk_ids, ep_group, shared_leaves
        ep_records.append(
            {
                "mode": "forward",
                "ep_tree_leaves": ep_tree_leaves,
                "fp8_w8a8": fp8_w8a8,
                "fp8_use_ue8m0": fp8_use_ue8m0,
            }
        )
        return x_flat.clone()

    def _fake_ep_autograd(
        x_flat,
        w13_b,
        w2_b,
        topk_weights,
        topk_ids,
        *,
        ep_group,
        shared_leaves,
        ep_tree_leaves=4,
        fp8_w8a8=False,
        fp8_use_ue8m0=True,
    ):
        del w13_b, w2_b, topk_ids, ep_group
        ep_records.append(
            {
                "mode": "autograd",
                "ep_tree_leaves": ep_tree_leaves,
                "fp8_w8a8": fp8_w8a8,
                "fp8_use_ue8m0": fp8_use_ue8m0,
            }
        )
        return (x_flat * topk_weights.sum(dim=-1, keepdim=True).to(x_flat.dtype) + shared_leaves.sum(dim=0)).to(
            torch.bfloat16
        )

    monkeypatch.setattr(q38_moe, "_qwen38_ep_route_and_shared", _fake_route_and_shared)
    monkeypatch.setattr(q38_moe, "_qwen38_ep_all2all_forward", _fake_ep_fwd)
    monkeypatch.setattr(q38_moe, "_qwen38_ep_all2all_autograd", _fake_ep_autograd)

    with torch.no_grad():
        _ = block_ep8(x_cpu)
    _ = block_ep8(x_cpu.clone().requires_grad_(True))
    assert ep_records == [
        {"mode": "forward", "ep_tree_leaves": 4, "fp8_w8a8": True, "fp8_use_ue8m0": True},
        {"mode": "autograd", "ep_tree_leaves": 4, "fp8_w8a8": True, "fp8_use_ue8m0": True},
    ]


def test_qwen38_veomni_fp8_spec_patch_registration_and_tp_size_wiring(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from invariant_kernel.integrations.veomni import qwen3_8 as veomni_q38

    assert veomni_q38._QWEN38_FP8_SPEC.candidate_name == "qwen3.8-flash-next-veomni-invariant-fp8"
    assert veomni_q38._QWEN38_FP8_SPEC.log_prefix == "QWEN38_VEOMNI_INVARIANT_FP8_TRAINING_ROUTE"
    assert veomni_q38._spec_for_mode(fp8_w8a8=False) is veomni_q38._QWEN38_SPEC
    assert veomni_q38._spec_for_mode(fp8_w8a8=True) is veomni_q38._QWEN38_FP8_SPEC
    assert veomni_q38._resolve_qwen38_rollout_tp_size(None) == 4
    assert veomni_q38._resolve_qwen38_rollout_tp_size(8) == 8
    assert veomni_q38._extract_rollout_tp_size({"rollout": {"tensor_model_parallel_size": 2}}) == 2
    assert veomni_q38._extract_rollout_tp_size(
        SimpleNamespace(rollout=SimpleNamespace(tensor_model_parallel_size=8))
    ) == 8

    # Verify verl_qwen3_8_fp8 external_lib entrypoint invokes apply_qwen38_veomni_verl_patches(fp8_w8a8=True).
    recorded_apply: list[dict[str, Any]] = []
    monkeypatch.setattr(
        veomni_q38,
        "apply_qwen38_veomni_verl_patches",
        lambda **kw: recorded_apply.append(kw),
    )
    sys.modules.pop("invariant_kernel.integrations.veomni.verl_qwen3_8_fp8", None)
    try:
        mod = importlib.import_module("invariant_kernel.integrations.veomni.verl_qwen3_8_fp8")
        assert mod is not None
        assert recorded_apply == [{"fp8_w8a8": True}]
    finally:
        sys.modules.pop("invariant_kernel.integrations.veomni.verl_qwen3_8_fp8", None)

    # Verify install_qwen38_veomni_forward threads fp8_w8a8, fp8_use_ue8m0, fp8_include_gdn, tp_size.
    seen_attn: list[dict[str, Any]] = []
    seen_moe: list[dict[str, Any]] = []
    monkeypatch.setattr(
        veomni_q38,
        "install_qwen38_attention_hf_forward",
        lambda model, **kw: seen_attn.append(kw) or {"mock": "attn"},
    )
    monkeypatch.setattr(
        veomni_q38,
        "install_qwen38_gated_residual_hf_forward",
        lambda model, **kw: {"mock": "gr"},
    )
    monkeypatch.setattr(
        veomni_q38,
        "install_qwen38_moe_hf_forward",
        lambda model, **kw: seen_moe.append(kw) or {"mock": "moe"},
    )
    monkeypatch.setattr(
        veomni_q38,
        "install_qwen38_ple_hf_forward",
        lambda model, **kw: {"mock": "ple"},
    )
    monkeypatch.setattr(veomni_q38, "install_veomni_row_metadata", lambda *a, **kw: None)
    monkeypatch.setattr(veomni_q38, "install_veomni_multimodal_text_only_guard", lambda *a, **kw: None)
    monkeypatch.setattr(veomni_q38, "align_text_rope_inv_freq_cpu_fp32", lambda *a, **kw: None)
    monkeypatch.setattr(veomni_q38, "install_chunked_output", lambda *a, **kw: None)

    model = _MockQwen38Model(device="meta")
    before = tuple((n, id(p)) for n, p in model.named_parameters())
    census = veomni_q38.install_qwen38_veomni_forward(
        model,
        strict=False,
        install_vision=False,
        fp8_w8a8=True,
        fp8_use_ue8m0=True,
        fp8_include_gdn=True,
        tp_size=8,
    )
    assert tuple((n, id(p)) for n, p in model.named_parameters()) == before
    assert seen_attn == [
        {
            "strict": False,
            "fp8_w8a8": True,
            "fp8_use_ue8m0": True,
            "fp8_include_gdn": True,
            "tp_size": 8,
        }
    ]
    assert seen_moe[0]["fp8_w8a8"] is True
    assert seen_moe[0]["fp8_use_ue8m0"] is True
    assert census["fp8_w8a8"] is True
    assert census["fp8_include_gdn"] is True
    assert census["tp_size"] == 8


def test_precompile_kernels_qwen38_covers_fp8_suite_and_sort_modes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import types

    from _shared.loaders import load_tool_module

    pk = load_tool_module("precompile_kernels", REPO_ROOT / "tools" / "precompile_kernels.py")
    assert "fp8" in pk.QWEN38_SUITES
    assert ("qwen38", "fp8") in pk.resolve_selected_suites("qwen38")

    src = (REPO_ROOT / "tools" / "precompile_kernels.py").read_text(encoding="utf-8")
    tree = ast.parse(src, filename="tools/precompile_kernels.py")
    fns = {
        node.name: node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
    }
    assert "_precompile_qwen38_fp8" in fns
    fp8_src = ast.get_source_segment(src, fns["_precompile_qwen38_fp8"]) or ""
    assert "sm100_fp8_linear_forward" in fp8_src
    assert "sm100_fp8_swiglu_moe_forward" in fp8_src
    assert "(0, 1, 2)" in fp8_src
    assert "(False, True)" in fp8_src

    # Functional CPU mock check of _precompile_qwen38_fp8 runner & shape coverage.
    prep_seen: set[tuple[bool, int]] = set()
    lin_shapes_seen: set[tuple[int, int]] = set()
    lin_m_seen: set[int] = set()
    moe_seen: set[tuple[int, int, int]] = set()
    routed_seen: set[tuple[int, int]] = set()
    extra_helpers_seen: set[str] = set()

    fake_quant = types.ModuleType("invariant_kernel.kernels.common.fp8.quant")
    fake_quant._get_sm100_act_quant_packed_runner = lambda: None
    fake_quant._get_sm100_weight_quant_runner = lambda in_f32, **kw: None
    fake_quant.fp8_quantize_weight_128x128 = lambda w, use_ue8m0=True: (
        torch.empty(w.shape, dtype=torch.float8_e4m3fn),
        torch.empty((1,), dtype=torch.int32),
    )

    fake_small_m = types.ModuleType("invariant_kernel.kernels.common.fp8.small_m_cute")
    fake_small_m.sm100_fp8_small_m_cute_prepare = (
        lambda device=None: extra_helpers_seen.add("sm100_fp8_small_m_cute_prepare") or {}
    )

    fake_ep_a2a = types.ModuleType("invariant_kernel.kernels.common.moe.ep_all2all")
    fake_ep_a2a._get_sm100_fp8_ep_swiglu_quant_runner = (
        lambda: extra_helpers_seen.add("_get_sm100_fp8_ep_swiglu_quant_runner")
    )
    fake_ep_a2a._get_sm100_fp8_ep_quant_scatter_a1_runner = (
        lambda: extra_helpers_seen.add("_get_sm100_fp8_ep_quant_scatter_a1_runner")
    )
    fake_ep_a2a._get_sm100_fp8_ep_quant_pack_local_runner = (
        lambda: extra_helpers_seen.add("_get_sm100_fp8_ep_quant_pack_local_runner")
    )
    fake_ep_a2a._get_sm100_fp8_ep_gather_prequant_a1_runner = (
        lambda: extra_helpers_seen.add("_get_sm100_fp8_ep_gather_prequant_a1_runner")
    )
    fake_ep_a2a._get_sm100_ep_remote_leaf_reduce_k10_runner = (
        lambda lpr: extra_helpers_seen.add(f"_get_sm100_ep_remote_leaf_reduce_k10_runner:{int(lpr)}")
    )

    fake_lin = types.ModuleType("invariant_kernel.kernels.common.fp8.linear")
    fake_lin.sm100_fp8_linear_cute_prepare = (
        lambda device=None: extra_helpers_seen.add("sm100_fp8_linear_cute_prepare") or {}
    )
    fake_lin.sm100_fp8_linear_forward = lambda x, wq, ws, use_ue8m0=True: (
        lin_shapes_seen.add((int(wq.shape[0]), int(wq.shape[1])))
        or lin_m_seen.add(int(x.shape[0]))
        or x
    )

    fake_moe = types.ModuleType("invariant_kernel.kernels.common.fp8.moe")
    fake_moe._get_prep_a1_runner = lambda *, use_prequant, sort_mode: prep_seen.add(
        (bool(use_prequant), int(sort_mode))
    )
    fake_moe._get_swiglu_quant_runner = lambda: None
    fake_moe._get_swiglu_quant_fc1_runner = lambda: None
    fake_moe._get_combine_k10_runner = (
        lambda: extra_helpers_seen.add("_get_combine_k10_runner")
    )
    fake_moe.sm100_fp8_swiglu_moe_forward = (
        lambda x, w13q, w13s, w2q, w2s, w, ids, *, use_ue8m0=True, ep_tree_leaves=0: (
            moe_seen.add((int(w13q.shape[0]), int(x.shape[0]), int(ep_tree_leaves))) or x
        )
    )
    fake_moe.sm100_fp8_swiglu_moe_forward_routed = (
        lambda x, w13q, w13s, w2q, w2s, ids, *, use_ue8m0=True, mask_invalid=True: (
            routed_seen.add((int(w13q.shape[0]), int(x.shape[0]))) or x
        )
    )

    fake_q38_lin_fp8 = types.ModuleType("invariant_kernel.kernels.qwen38.linear_fp8")
    fake_q38_lin_fp8.qwen38_fp8_fsdp_o_projection = lambda x, w, **kw: x[:, :2560]
    fake_tp_tree_cute = types.ModuleType("invariant_kernel.kernels.common.fp8.tp_tree_cute")
    fake_tp_tree_cute.sm100_fp8_tp_tree_cute_prepare = (
        lambda device=None, **kw: extra_helpers_seen.add("sm100_fp8_tp_tree_cute_prepare") or {}
    )

    fake_common_fp8 = types.ModuleType("invariant_kernel.kernels.common.fp8")
    fake_common_fp8.moe = fake_moe
    fake_common_fp8.tp_tree_cute = fake_tp_tree_cute

    monkeypatch.setattr(
        pk, "_bf16_randn", lambda device, shape, **kw: torch.empty(shape, dtype=torch.bfloat16)
    )
    monkeypatch.setattr(pk, "_release_cuda", lambda device: None)
    for mod in (
        fake_common_fp8,
        fake_ep_a2a,
        fake_small_m,
        fake_quant,
        fake_lin,
        fake_moe,
        fake_q38_lin_fp8,
        fake_tp_tree_cute,
    ):
        monkeypatch.setitem(sys.modules, mod.__name__, mod)

    summary = pk._precompile_qwen38_fp8(torch.device("cpu"), forward_only=False)
    assert prep_seen == {(False, 0), (False, 1), (False, 2), (True, 0), (True, 1), (True, 2)}
    assert {
        "sm100_fp8_linear_cute_prepare",
        "sm100_fp8_small_m_cute_prepare",
        "_get_sm100_fp8_ep_swiglu_quant_runner",
        "_get_sm100_fp8_ep_quant_scatter_a1_runner",
        "_get_sm100_fp8_ep_quant_pack_local_runner",
        "_get_sm100_fp8_ep_gather_prequant_a1_runner",
        "_get_sm100_ep_remote_leaf_reduce_k10_runner:1",
        "_get_sm100_ep_remote_leaf_reduce_k10_runner:2",
        "_get_combine_k10_runner",
        "sm100_fp8_tp_tree_cute_prepare",
    }.issubset(extra_helpers_seen)
    assert {(12288, 2560), (512, 2560), (640, 2560), (4224, 2560), (2688, 2560), (2560, 1536), (2560, 768)}.issubset(
        lin_shapes_seen
    )
    assert 64 in lin_m_seen and 384 in lin_m_seen
    assert (512, 64, 4) in moe_seen and (64, 2048, 0) in moe_seen and (128, 512, 0) in moe_seen
    assert (64, 512) in routed_seen and (128, 2048) in routed_seen
    assert summary["moe_expert_counts"] == [64, 128, 512]


# ===========================================================================
# 3. SM100 GPU Test: Qwen3.8 QSA FP8 Input Projections (0-ULP + Shared Quant + STE)
# ===========================================================================


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.gate1
def test_qwen38_qsa_fp8_projections_shared_quant_0ulp_and_ste_backward_sm100() -> None:
    require_sm100("SM100 CUDA required")

    from invariant_kernel.integrations.transformers.qwen3_8.attention import (
        _can_use_multi_fp8_input_proj,
        _fp8_attention_projection_forward,
        _run_multi_input_projections,
    )
    from invariant_kernel.kernels.common.fp8.quant import fp8_quantize_act_1x128

    device = torch.device("cuda")
    torch.manual_seed(3808)

    index_proj = nn.Linear(2560, 640, bias=False, device=device, dtype=torch.bfloat16)
    q_proj = nn.Linear(2560, 12288, bias=False, device=device, dtype=torch.bfloat16)
    k_proj = nn.Linear(2560, 512, bias=False, device=device, dtype=torch.bfloat16)
    v_proj = nn.Linear(2560, 512, bias=False, device=device, dtype=torch.bfloat16)

    with torch.no_grad():
        for mod in (index_proj, q_proj, k_proj, v_proj):
            mod.weight.normal_(mean=0.0, std=0.02)
            mod.forward = MethodType(_fp8_attention_projection_forward, mod)
            mod._qwen38_direct_backward = True
            mod._qwen38_fp8_w8a8 = True
            mod._qwen38_fp8_use_ue8m0 = True

    projs = (index_proj, q_proj, k_proj, v_proj)
    assert _can_use_multi_fp8_input_proj(projs) is True

    x_full = torch.randn((1, 65, 2560), device=device, dtype=torch.bfloat16) * 0.5
    with torch.no_grad():
        idx1, q1, k1, v1 = _run_multi_input_projections(x_full[:, :1], projs)
        for m in (1, 7, 65):
            xm = x_full[:, :m].contiguous()
            preq = fp8_quantize_act_1x128(
                xm.reshape(-1, 2560), use_ue8m0=True, pack_ue8m0=True
            )
            idxm, qm, km, vm = _run_multi_input_projections(xm, projs, prequant_x=preq)
            # 1. Batch invariance across M in {1, 7, 65}.
            assert_zero_ulp(idxm[:, :1], idx1, label=f"q38 index_qk_proj batch inv M={m}")
            assert_zero_ulp(qm[:, :1], q1, label=f"q38 q_proj batch inv M={m}")
            assert_zero_ulp(km[:, :1], k1, label=f"q38 k_proj batch inv M={m}")
            assert_zero_ulp(vm[:, :1], v1, label=f"q38 v_proj batch inv M={m}")
            # 2. Exact 0-ULP parity between shared-1x-quant and per-projection FP8 calls.
            assert_zero_ulp(idxm, index_proj(xm), label=f"q38 index_qk_proj shared vs split M={m}")
            assert_zero_ulp(qm, q_proj(xm), label=f"q38 q_proj shared vs split M={m}")
            assert_zero_ulp(km, k_proj(xm), label=f"q38 k_proj shared vs split M={m}")
            assert_zero_ulp(vm, v_proj(xm), label=f"q38 v_proj shared vs split M={m}")

    # 3. STE BF16 autograd backward through shared-quant _run_multi_input_projections
    # matches per-projection sm100_fp8_linear_autograd backward cleanly.
    x_fused = x_full[:, :7].detach().clone().requires_grad_(True)
    qf, kf, vf = _run_multi_input_projections(x_fused, (q_proj, k_proj, v_proj))
    loss_fused = (
        qf.float().square().sum() + kf.float().square().sum() + vf.float().square().sum()
    )
    loss_fused.backward()

    dx_fused = x_fused.grad.detach().clone()
    dws_fused = tuple(m.weight.grad.detach().clone() for m in (q_proj, k_proj, v_proj))
    for label, g in (
        ("x", dx_fused),
        ("q_proj.weight", dws_fused[0]),
        ("k_proj.weight", dws_fused[1]),
        ("v_proj.weight", dws_fused[2]),
    ):
        assert torch.isfinite(g).all(), f"non-finite grad for {label}"
        assert torch.count_nonzero(g) > 0, f"zero grad for {label}"

    for m in (q_proj, k_proj, v_proj):
        m.weight.grad = None
    x_split = x_full[:, :7].detach().clone().requires_grad_(True)
    qs, ks, vs = q_proj(x_split), k_proj(x_split), v_proj(x_split)
    assert_zero_ulp(qf, qs, label="q38 q_proj grad-mode shared vs split")
    assert_zero_ulp(kf, ks, label="q38 k_proj grad-mode shared vs split")
    assert_zero_ulp(vf, vs, label="q38 v_proj grad-mode shared vs split")
    loss_split = (
        qs.float().square().sum() + ks.float().square().sum() + vs.float().square().sum()
    )
    loss_split.backward()

    assert torch.allclose(dx_fused.float(), x_split.grad.float(), rtol=1e-2, atol=1e-2)
    for dw_f, m in zip(dws_fused, (q_proj, k_proj, v_proj), strict=True):
        assert torch.allclose(dw_f.float(), m.weight.grad.float(), rtol=1e-2, atol=1e-2)


def test_qwen38_veomni_tp_ep_tree_leaves_coupling_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Auto-derived ep_tree_leaves couples to rollout tp_size (4/8) and fails closed on 1/2."""
    from invariant_kernel.integrations.veomni import qwen3_8 as veomni_q38

    model = _MockQwen38Model()

    seen_ep_tree_leaves: list[int] = []
    monkeypatch.setattr(veomni_q38, "install_qwen38_attention_hf_forward", lambda *a, **k: {})
    monkeypatch.setattr(veomni_q38, "install_qwen38_gated_residual_hf_forward", lambda *a, **k: {})

    def _fake_moe_install(*args, **kwargs):
        seen_ep_tree_leaves.append(int(kwargs["ep_tree_leaves"]))
        return {}

    monkeypatch.setattr(veomni_q38, "install_qwen38_moe_hf_forward", _fake_moe_install)
    monkeypatch.setattr(veomni_q38, "install_qwen38_ple_hf_forward", lambda *a, **k: {})
    monkeypatch.setattr(veomni_q38, "install_veomni_row_metadata", lambda *a, **k: None)
    monkeypatch.setattr(veomni_q38, "install_veomni_multimodal_text_only_guard", lambda *a, **k: None)
    monkeypatch.setattr(veomni_q38, "align_text_rope_inv_freq_cpu_fp32", lambda *a, **k: None)
    monkeypatch.setattr(veomni_q38, "install_chunked_output", lambda *a, **k: None)
    monkeypatch.setattr(veomni_q38, "_preserve_qwen38_a_log_across_module_to", lambda *a, **k: None)

    census8 = veomni_q38.install_qwen38_veomni_forward(
        model, strict=False, install_vision=False, fp8_w8a8=True, tp_size=8
    )
    assert seen_ep_tree_leaves == [8]
    assert census8["ep_tree_leaves"] == 8

    # Shallow/tiny Qwen3.8 (`strict=False`) admits single-GPU `tp_size=1` -> `ep_tree_leaves=0`.
    census1 = veomni_q38.install_qwen38_veomni_forward(
        model, strict=False, install_vision=False, fp8_w8a8=True, tp_size=1
    )
    assert seen_ep_tree_leaves[-1] == 0
    assert census1["ep_tree_leaves"] == 0

    with pytest.raises(RuntimeError, match="tp_size in \\(4, 8\\)"):
        veomni_q38.install_qwen38_veomni_forward(
            model,
            strict=False,
            install_vision=False,
            fp8_w8a8=True,
            tp_size=2,
        )

    for unsupported_strict_tp in (1, 2):
        with pytest.raises(RuntimeError, match="tp_size in \\(4, 8\\)"):
            veomni_q38.install_qwen38_veomni_forward(
                model,
                strict=True,
                install_vision=False,
                fp8_w8a8=True,
                tp_size=unsupported_strict_tp,
            )
