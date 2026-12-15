# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU integration/policy contracts and SM100 GPU 0-ULP + STE tests for Qwen3.5 FP8 W8A8."""

from __future__ import annotations

from types import MethodType, SimpleNamespace

import pytest
import torch
from torch import nn

from _shared.cuda import require_sm100
from _shared.numerics import assert_zero_ulp


def _build_mock_qwen35_hierarchy(*, on_meta: bool = True) -> nn.Module:
    """Build a minimal Qwen3.5 HF/VeOmni-shaped module tree covering all precision tiers."""

    class Qwen3_5MoeRMSNorm(nn.Module):
        def __init__(self, dim: int) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.zeros(dim))
            self.eps = 1e-6

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    class Qwen3_5MoeRMSNormGated(nn.Module):
        def __init__(self, dim: int) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.ones(dim))
            self.variance_epsilon = 1e-6

        def forward(self, x: torch.Tensor, gate: torch.Tensor | None = None) -> torch.Tensor:
            del gate
            return x

    class _FakeGDN(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.A_log = nn.Parameter(torch.zeros(32, dtype=torch.float32))
            self.dt_bias = nn.Parameter(torch.zeros(32))
            self.in_proj_qkv = nn.Linear(2048, 8192, bias=False)
            self.in_proj_z = nn.Linear(2048, 4096, bias=False)
            self.in_proj_b = nn.Linear(2048, 32, bias=False)
            self.in_proj_a = nn.Linear(2048, 32, bias=False)
            self.out_proj = nn.Linear(4096, 2048, bias=False)
            self.norm = Qwen3_5MoeRMSNormGated(128)

        def forward(self, hidden_states: torch.Tensor, **kwargs) -> torch.Tensor:
            del kwargs
            return hidden_states

    class _FakeSelfAttn(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.q_proj = nn.Linear(2048, 8192, bias=False)
            self.k_proj = nn.Linear(2048, 512, bias=False)
            self.v_proj = nn.Linear(2048, 512, bias=False)
            self.o_proj = nn.Linear(4096, 2048, bias=False)
            self.q_norm = Qwen3_5MoeRMSNorm(256)
            self.k_norm = Qwen3_5MoeRMSNorm(256)

        def forward(self, hidden_states: torch.Tensor, **kwargs):
            del kwargs
            return hidden_states, None

    class _FakeExperts(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate_up_proj = nn.Parameter(torch.empty(256, 1024, 2048))
            self.down_proj = nn.Parameter(torch.empty(256, 2048, 512))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    class _FakeMoE(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate = nn.Linear(2048, 256, bias=False)
            self.experts = _FakeExperts()
            self.shared_expert = nn.Module()
            self.shared_expert.gate_proj = nn.Linear(2048, 512, bias=False)
            self.shared_expert.up_proj = nn.Linear(2048, 512, bias=False)
            self.shared_expert.down_proj = nn.Linear(512, 2048, bias=False)
            self.shared_expert_gate = nn.Linear(2048, 1, bias=False)

        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            return hidden_states

    class _FakeLayer(nn.Module):
        def __init__(self, kind: str) -> None:
            super().__init__()
            self.layer_type = kind
            self.block_type = kind
            if kind == "linear_attention":
                self.linear_attn = _FakeGDN()
            else:
                self.self_attn = _FakeSelfAttn()
            self.mlp = _FakeMoE()
            self.input_layernorm = Qwen3_5MoeRMSNorm(2048)
            self.post_attention_layernorm = Qwen3_5MoeRMSNorm(2048)

        def forward(self, hidden_states: torch.Tensor, **kwargs) -> torch.Tensor:
            del kwargs
            return hidden_states

    class _FakeTextModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList(
                [_FakeLayer("linear_attention"), _FakeLayer("full_attention")]
            )
            self.norm = Qwen3_5MoeRMSNorm(2048)
            self.config = SimpleNamespace(use_cache=True)

        def forward(self, hidden_states: torch.Tensor, **kwargs):
            del kwargs
            return SimpleNamespace(last_hidden_state=hidden_states)

    class _FakeVisual(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            # Shape intentionally matches an eligible text linear to verify visual exclusion.
            self.proj = nn.Linear(2048, 512, bias=False)
            self.self_attn = nn.Module()
            self.self_attn.q_proj = nn.Linear(2048, 8192, bias=False)

    class _FakeInnerModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.visual = _FakeVisual()
            self.language_model = _FakeTextModel()
            self.rope_deltas = None

        def forward(self, **kwargs):
            return kwargs

    class _FakeRootModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = _FakeInnerModel()
            self.lm_head = nn.Linear(2048, 248320, bias=False)
            self.config = SimpleNamespace(
                use_cache=True,
                text_config=self.model.language_model.config,
            )

        def forward(self, **kwargs):
            return self.model(**kwargs)

    if on_meta:
        with torch.device("meta"):
            return _FakeRootModel()
    return _FakeRootModel()


def _dense_bound_func(module: nn.Module):
    """Return the underlying bound forward function, unwrapping chunked lm_head."""
    dense = getattr(module, "_qwen35_dense_head_forward", module.forward)
    return getattr(dense, "__func__", dense)


# ===========================================================================
# 1. CPU Contract Tests (run cleanly with CUDA_VISIBLE_DEVICES="")
# ===========================================================================


def test_hf_installer_bf16_default_keeps_linear_forward_and_fp8_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from invariant_kernel.integrations.transformers.qwen3_5.modeling import (
        _fp8_linear_forward,
        _is_text_linear,
        _linear_forward,
        _moe_forward,
        install_qwen35_hf_forward,
    )
    from invariant_kernel.kernels.qwen35 import moe_cute

    monkeypatch.setattr(moe_cute, "qwen35_require_cute_api", lambda: None)

    model = _build_mock_qwen35_hierarchy(on_meta=True)
    census = install_qwen35_hf_forward(model, strict=False, fp8_w8a8=False)
    assert census["layers"] == 2
    assert census["gdn_layers"] == 1
    assert census["full_attention_layers"] == 1
    assert census["moe_layers"] == 2

    for name, module in model.named_modules():
        if _is_text_linear(name, module):
            assert _dense_bound_func(module) is _linear_forward, name
            assert _dense_bound_func(module) is not _fp8_linear_forward, name
            assert getattr(module, "_qwen35_fp8_w8a8", False) is False, name

    layers = model.model.language_model.layers
    for layer in layers:
        assert layer.mlp.forward.__func__ is _moe_forward
        assert layer.mlp._qwen35_fp8_w8a8 is False
        assert _dense_bound_func(layer.mlp.gate) is not _fp8_linear_forward

    assert _dense_bound_func(model.model.visual.proj) is nn.Linear.forward
    assert _dense_bound_func(model.model.visual.self_attn.q_proj) is nn.Linear.forward

    # _is_text_linear matches structurally regardless of hidden/vocab dimensions
    # while still excluding visual.*, mtp.*, and mlp.gate routers.
    with torch.device("meta"):
        varied = nn.Linear(1024, 3072, bias=False)
    assert _is_text_linear("model.language_model.layers.0.self_attn.q_proj", varied) is True
    assert _is_text_linear("model.layers.2.linear_attn.in_proj_qkv", varied) is True
    assert _is_text_linear("model.layers.0.mlp.shared_expert.gate_proj", varied) is True
    assert _is_text_linear("model.layers.0.mlp.shared_expert_gate", varied) is True
    assert _is_text_linear("lm_head", varied) is True
    assert _is_text_linear("model.language_model.layers.0.mlp.gate", varied) is False
    assert _is_text_linear("model.visual.self_attn.q_proj", varied) is False
    assert _is_text_linear("model.visual.merger.linear_fc1", varied) is False
    assert _is_text_linear("mtp.layers.0.self_attn.q_proj", varied) is False


def test_hf_installer_fp8_w8a8_precision_policy_boundaries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from invariant_kernel.integrations.transformers.qwen3_5.modeling import (
        _fp8_linear_forward,
        _linear_forward,
        install_qwen35_hf_forward,
    )
    from invariant_kernel.kernels.qwen35 import moe_cute

    monkeypatch.setattr(moe_cute, "qwen35_require_cute_api", lambda: None)

    model = _build_mock_qwen35_hierarchy(on_meta=True)
    install_qwen35_hf_forward(model, strict=False, fp8_w8a8=True)

    gdn_layer, full_layer = model.model.language_model.layers

    # Full-attention projections and shared-expert projections must bind FP8.
    fp8_modules = [
        full_layer.self_attn.q_proj,
        full_layer.self_attn.k_proj,
        full_layer.self_attn.v_proj,
        full_layer.self_attn.o_proj,
        gdn_layer.mlp.shared_expert.gate_proj,
        gdn_layer.mlp.shared_expert.up_proj,
        gdn_layer.mlp.shared_expert.down_proj,
        full_layer.mlp.shared_expert.gate_proj,
        full_layer.mlp.shared_expert.up_proj,
        full_layer.mlp.shared_expert.down_proj,
    ]
    for mod in fp8_modules:
        assert _dense_bound_func(mod) is _fp8_linear_forward
        assert mod._qwen35_fp8_w8a8 is True
        assert mod._qwen35_fp8_use_ue8m0 is True

    # MoE layers must have FP8 enabled.
    for layer in (gdn_layer, full_layer):
        assert layer.mlp._qwen35_fp8_w8a8 is True
        assert layer.mlp._qwen35_fp8_use_ue8m0 is True

    # GDN projections, scalar gates, and lm_head must stay BF16 by default.
    bf16_bound_modules = [
        gdn_layer.linear_attn.in_proj_qkv,
        gdn_layer.linear_attn.in_proj_z,
        gdn_layer.linear_attn.in_proj_b,
        gdn_layer.linear_attn.in_proj_a,
        gdn_layer.linear_attn.out_proj,
        gdn_layer.mlp.shared_expert_gate,
        full_layer.mlp.shared_expert_gate,
        model.lm_head,
    ]
    for mod in bf16_bound_modules:
        assert _dense_bound_func(mod) is _linear_forward
        assert mod._qwen35_fp8_w8a8 is False

    # Router gate and visual tower stay untouched in BF16 (never FP8).
    for untouched in (
        gdn_layer.mlp.gate,
        full_layer.mlp.gate,
        model.model.visual.proj,
        model.model.visual.self_attn.q_proj,
    ):
        assert _dense_bound_func(untouched) is nn.Linear.forward
        assert getattr(untouched, "_qwen35_fp8_w8a8", False) is False


def test_hf_installer_fp8_include_gdn_and_ue8m0_flags(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from invariant_kernel.integrations.transformers.qwen3_5.modeling import (
        _fp8_linear_forward,
        _linear_forward,
        install_qwen35_hf_forward,
    )
    from invariant_kernel.kernels.qwen35 import moe_cute

    monkeypatch.setattr(moe_cute, "qwen35_require_cute_api", lambda: None)

    model = _build_mock_qwen35_hierarchy(on_meta=True)
    install_qwen35_hf_forward(
        model,
        strict=False,
        fp8_w8a8=True,
        fp8_use_ue8m0=False,
        fp8_include_gdn=True,
    )

    gdn = model.model.language_model.layers[0].linear_attn
    for mod in (gdn.in_proj_qkv, gdn.in_proj_z, gdn.out_proj):
        assert _dense_bound_func(mod) is _fp8_linear_forward
        assert mod._qwen35_fp8_w8a8 is True
        assert mod._qwen35_fp8_use_ue8m0 is False

    # N=32 projections (in_proj_b, in_proj_a) are ineligible for FP8 and stay BF16.
    for mod in (gdn.in_proj_b, gdn.in_proj_a):
        assert _dense_bound_func(mod) is _linear_forward
        assert mod._qwen35_fp8_w8a8 is False

    assert model.model.language_model.layers[0].mlp._qwen35_fp8_use_ue8m0 is False
    assert _dense_bound_func(model.lm_head) is _linear_forward
    assert model.lm_head._qwen35_fp8_w8a8 is False


def test_multi_shared_linear_eligibility_and_veomni_binding_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from invariant_kernel.integrations.transformers.qwen3_5.modeling import (
        _can_use_multi_shared_linear,
        _is_text_linear,
        _moe_forward,
        install_qwen35_hf_forward,
    )
    from invariant_kernel.integrations.veomni.qwen3_5 import (
        install_qwen35_veomni_forward,
    )
    from invariant_kernel.kernels.qwen35 import moe_cute

    monkeypatch.setattr(moe_cute, "qwen35_require_cute_api", lambda: None)

    hf_model = _build_mock_qwen35_hierarchy(on_meta=True)
    veomni_model = _build_mock_qwen35_hierarchy(on_meta=True)

    install_qwen35_hf_forward(hf_model, strict=False, fp8_w8a8=True)
    install_qwen35_veomni_forward(
        veomni_model, strict=False, install_vision=False, fp8_w8a8=True
    )

    # Full-attention (q_proj, k_proj, v_proj) must be eligible for packed multi-linear under FP8.
    hf_attn = hf_model.model.language_model.layers[1].self_attn
    veomni_attn = veomni_model.model.language_model.layers[1].self_attn
    assert _can_use_multi_shared_linear(
        (hf_attn.q_proj, hf_attn.k_proj, hf_attn.v_proj)
    ) is True
    assert _can_use_multi_shared_linear(
        (veomni_attn.q_proj, veomni_attn.k_proj, veomni_attn.v_proj)
    ) is True

    # GDN projections all bind _linear_forward when include_gdn=False -> also eligible.
    hf_gdn = hf_model.model.language_model.layers[0].linear_attn
    assert _can_use_multi_shared_linear(
        (hf_gdn.in_proj_qkv, hf_gdn.in_proj_z, hf_gdn.in_proj_b, hf_gdn.in_proj_a)
    ) is True

    # HF and VeOmni must bind every linear and MoE identically.
    hf_mods = dict(hf_model.named_modules())
    veomni_mods = dict(veomni_model.named_modules())
    assert set(hf_mods) == set(veomni_mods)
    for name, hf_mod in hf_mods.items():
        veomni_mod = veomni_mods[name]
        if _is_text_linear(name, hf_mod):
            assert _dense_bound_func(veomni_mod) is _dense_bound_func(hf_mod), name
            assert getattr(veomni_mod, "_qwen35_fp8_w8a8", False) is getattr(
                hf_mod, "_qwen35_fp8_w8a8", False
            ), name
            assert getattr(veomni_mod, "_qwen35_fp8_use_ue8m0", None) is getattr(
                hf_mod, "_qwen35_fp8_use_ue8m0", None
            ), name

    for hf_layer, veomni_layer in zip(
        hf_model.model.language_model.layers,
        veomni_model.model.language_model.layers,
        strict=True,
    ):
        assert veomni_layer.mlp._qwen35_fp8_w8a8 is hf_layer.mlp._qwen35_fp8_w8a8 is True
        assert (
            veomni_layer.mlp._qwen35_fp8_use_ue8m0
            is hf_layer.mlp._qwen35_fp8_use_ue8m0
            is True
        )
        assert veomni_layer.mlp.forward.__func__ is _moe_forward

    # Mixed FP8+BF16 tuple (GDN with include_gdn=True) must not claim uniform multi-linear fusion.
    gdn_fp8_model = _build_mock_qwen35_hierarchy(on_meta=True)
    install_qwen35_veomni_forward(
        gdn_fp8_model,
        strict=False,
        install_vision=False,
        fp8_w8a8=True,
        fp8_include_gdn=True,
    )
    gdn_mixed = gdn_fp8_model.model.language_model.layers[0].linear_attn
    assert _can_use_multi_shared_linear(
        (gdn_mixed.in_proj_qkv, gdn_mixed.in_proj_z, gdn_mixed.in_proj_b, gdn_mixed.in_proj_a)
    ) is False

    # EP > 1 with FP8 MoE must fail closed cleanly.
    moe = veomni_model.model.language_model.layers[0].mlp
    moe._qwen35_ep_state_fn = lambda: (2, 0, object())
    with pytest.raises(NotImplementedError, match="EP > 1"):
        moe(torch.empty((1, 2048), dtype=torch.bfloat16))


def test_rl_config_composition_and_isolation_for_invariant_veomni_fp8() -> None:
    from entry.rl.main import compose_recipe
    from entry.rl.validate import validate_arm_isolation, validate_rl_config

    bf16 = compose_recipe("configs/rl/recipes/qwen35_dapo.yaml", arm="invariant_veomni")
    fp8 = compose_recipe("configs/rl/recipes/qwen35_dapo.yaml", arm="invariant_veomni_fp8")

    report = validate_rl_config(
        fp8.config,
        arm="invariant_veomni_fp8",
        check_paths=False,
        check_reward_exists=True,
        check_verl_schema=False,
    )
    assert report["ok"] is True, report["errors"]
    assert report["errors"] == []

    isolation = validate_arm_isolation(
        bf16.config,
        fp8.config,
        arm_a="invariant_veomni",
        arm_b="invariant_veomni_fp8",
    )
    assert isolation["ok"] is True
    assert isolation["violations"] == []

    expected_diff_keys = {
        "actor_rollout_ref.model.external_lib",
        "ray_kwargs.ray_init.runtime_env.env_vars.VERL_USE_EXTERNAL_MODULES",
        "actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.qwen35_fp8_w8a8",
    }
    assert set(isolation["diff"].keys()) == expected_diff_keys
    assert isolation["diff"]["actor_rollout_ref.model.external_lib"] == {
        "a": "invariant_kernel.integrations.veomni.verl_qwen3_5",
        "b": "invariant_kernel.integrations.veomni.verl_qwen3_5_fp8",
    }
    assert isolation["diff"][
        "ray_kwargs.ray_init.runtime_env.env_vars.VERL_USE_EXTERNAL_MODULES"
    ] == {
        "a": "invariant_kernel.integrations.veomni.verl_qwen3_5",
        "b": "invariant_kernel.integrations.veomni.verl_qwen3_5_fp8",
    }
    assert isolation["diff"][
        "actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.qwen35_fp8_w8a8"
    ] == {
        "a": None,
        "b": True,
    }


# ===========================================================================
# 2. SM100 GPU Tests (0-ULP batch invariance + STE backward)
# ===========================================================================


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.gate1
def test_qwen35_fp8_attention_linears_and_moe_0ulp_and_ste_backward_sm100() -> None:
    use_ue8m0 = True
    require_sm100("SM100 CUDA required")
    from invariant_kernel.integrations.transformers.qwen3_5.modeling import (
        _can_use_multi_shared_linear,
        _fp8_linear_forward,
        _moe_forward,
        _run_multi_shared_linears,
    )

    device = torch.device("cuda")
    torch.manual_seed(3508)

    # 1. Full attention projections (q_proj, k_proj, v_proj, o_proj) + _run_multi_shared_linears.
    q_proj = nn.Linear(2048, 8192, bias=False, device=device, dtype=torch.bfloat16)
    k_proj = nn.Linear(2048, 512, bias=False, device=device, dtype=torch.bfloat16)
    v_proj = nn.Linear(2048, 512, bias=False, device=device, dtype=torch.bfloat16)
    o_proj = nn.Linear(4096, 2048, bias=False, device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        for mod in (q_proj, k_proj, v_proj, o_proj):
            mod.weight.normal_(mean=0.0, std=0.02)
            mod.forward = MethodType(_fp8_linear_forward, mod)
            mod._qwen35_invariant_linear = True
            mod._qwen35_fp8_w8a8 = True
            mod._qwen35_fp8_use_ue8m0 = use_ue8m0

    assert _can_use_multi_shared_linear((q_proj, k_proj, v_proj)) is True

    x_full = torch.randn((65, 2048), device=device, dtype=torch.bfloat16) * 0.5
    att_full = torch.randn((65, 4096), device=device, dtype=torch.bfloat16) * 0.5

    with torch.no_grad():
        q1, k1, v1 = _run_multi_shared_linears(x_full[:1], (q_proj, k_proj, v_proj))
        o1 = o_proj(att_full[:1])
        for m in (1, 7, 65):
            qm, km, vm = _run_multi_shared_linears(x_full[:m], (q_proj, k_proj, v_proj))
            assert_zero_ulp(qm[:1], q1, label=f"q_proj batch invariance M={m}")
            assert_zero_ulp(km[:1], k1, label=f"k_proj batch invariance M={m}")
            assert_zero_ulp(vm[:1], v1, label=f"v_proj batch invariance M={m}")
            assert_zero_ulp(qm, q_proj(x_full[:m]), label=f"q_proj packed vs split M={m}")
            assert_zero_ulp(km, k_proj(x_full[:m]), label=f"k_proj packed vs split M={m}")
            assert_zero_ulp(vm, v_proj(x_full[:m]), label=f"v_proj packed vs split M={m}")
            om = o_proj(att_full[:m])
            assert_zero_ulp(om[:1], o1, label=f"o_proj batch invariance M={m}")

    # STE backward through _run_multi_shared_linears + o_proj.
    x_grad = x_full[:7].detach().clone().requires_grad_(True)
    q_out, k_out, v_out = _run_multi_shared_linears(x_grad, (q_proj, k_proj, v_proj))
    o_out = o_proj(q_out[..., :4096])
    loss_attn = (
        o_out.float().square().sum()
        + k_out.float().square().sum()
        + v_out.float().square().sum()
    )
    loss_attn.backward()
    for label, tensor in (
        ("x_grad", x_grad),
        ("q_proj.weight", q_proj.weight),
        ("k_proj.weight", k_proj.weight),
        ("v_proj.weight", v_proj.weight),
        ("o_proj.weight", o_proj.weight),
    ):
        assert tensor.grad is not None, f"missing grad for {label}"
        assert torch.isfinite(tensor.grad).all(), f"non-finite grad for {label}"
        assert torch.count_nonzero(tensor.grad) > 0, f"zero grad for {label}"

    # 2. Complete Qwen3.5 MoE via _moe_forward under fp8_w8a8=True.
    moe = nn.Module()
    moe.gate = nn.Linear(2048, 256, bias=False, device=device, dtype=torch.bfloat16)
    moe.experts = nn.Module()
    moe.experts.gate_up_proj = nn.Parameter(
        torch.randn((256, 1024, 2048), device=device, dtype=torch.bfloat16) * 0.02
    )
    moe.experts.down_proj = nn.Parameter(
        torch.randn((256, 2048, 512), device=device, dtype=torch.bfloat16) * 0.02
    )
    moe.shared_expert = nn.Module()
    moe.shared_expert.gate_proj = nn.Linear(
        2048, 512, bias=False, device=device, dtype=torch.bfloat16
    )
    moe.shared_expert.up_proj = nn.Linear(
        2048, 512, bias=False, device=device, dtype=torch.bfloat16
    )
    moe.shared_expert.down_proj = nn.Linear(
        512, 2048, bias=False, device=device, dtype=torch.bfloat16
    )
    moe.shared_expert_gate = nn.Linear(
        2048, 1, bias=False, device=device, dtype=torch.bfloat16
    )
    with torch.no_grad():
        for name, param in moe.named_parameters():
            if not name.startswith("experts."):
                param.normal_(mean=0.0, std=0.02)
    moe.forward = MethodType(_moe_forward, moe)
    moe._qwen35_invariant_moe = True
    moe._qwen35_fp8_w8a8 = True
    moe._qwen35_fp8_use_ue8m0 = use_ue8m0

    with torch.no_grad():
        ref_moe = moe(x_full[:1])
        for m in (1, 7, 65):
            out_m = moe(x_full[:m])
            assert_zero_ulp(out_m[:1], ref_moe, label=f"moe_forward M={m}")

    x_moe = x_full[:7].detach().clone().requires_grad_(True)
    y_moe = moe(x_moe)
    y_moe.float().square().sum().backward()
    assert x_moe.grad is not None and torch.isfinite(x_moe.grad).all()
    assert torch.count_nonzero(x_moe.grad) > 0
    for name, param in moe.named_parameters():
        assert param.grad is not None, f"missing grad for moe.{name}"
        assert torch.isfinite(param.grad).all(), f"non-finite grad for moe.{name}"
        assert torch.count_nonzero(param.grad) > 0, f"zero grad for moe.{name}"
