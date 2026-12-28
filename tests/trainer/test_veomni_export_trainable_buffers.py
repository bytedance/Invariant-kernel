# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Generic CPU unit tests for VeOmni ``export_trainable_only`` buffer & initial-frozen sync."""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
from torch import nn

from invariant_kernel.integrations.veomni import _common as veomni_common


def _install_stubbed_veomni_engine(
    monkeypatch: pytest.MonkeyPatch,
    spec: veomni_common.VeOmniModelSpec,
) -> type:
    """Install ``spec`` against an isolated stubbed ``VeOmniEngine`` with zero external deps."""

    class _StubVeOmniEngine:
        def _build_model_optimizer(self, *args, **kwargs):
            return None

        def get_per_tensor_param(self, *args, **kwargs):
            raise AssertionError("Should be intercepted by export_trainable_only")

    stub_veomni = ModuleType("veomni")
    stub_veomni_args = ModuleType("veomni.arguments")
    stub_veomni_args.MixedPrecisionConfig = SimpleNamespace
    stub_veomni_dist = ModuleType("veomni.distributed")
    stub_veomni_tp = ModuleType("veomni.distributed.torch_parallelize")
    stub_veomni_tp.build_parallelize_model = lambda *a, **kw: None
    stub_veomni_models = ModuleType("veomni.models")
    stub_veomni_auto = ModuleType("veomni.models.auto")
    stub_veomni_auto.build_foundation_model = lambda *a, **kw: None

    stub_verl = ModuleType("verl")
    stub_verl_workers = ModuleType("verl.workers")
    stub_verl_engine = ModuleType("verl.workers.engine")
    stub_verl_veomni = ModuleType("verl.workers.engine.veomni")
    stub_veomni_ti = ModuleType("verl.workers.engine.veomni.transformer_impl")
    stub_veomni_ti.VeOmniEngine = _StubVeOmniEngine
    stub_veomni_ti.parallel_state = SimpleNamespace(
        get_parallel_state=lambda: SimpleNamespace(
            ep_enabled=False,
            ep_size=1,
            ep_rank=0,
            ep_group=None,
        )
    )
    stub_veomni_ti.get_moe_param_handler = lambda model_type, ep_enabled: (
        lambda name, t, expert_id_base=0: [(name, t)]
    )
    stub_veomni_ti.get_device_id = lambda: torch.device("cpu")
    stub_veomni_utils = ModuleType("verl.workers.engine.veomni.utils")
    stub_veomni_utils.get_moe_param_handler = stub_veomni_ti.get_moe_param_handler
    stub_veomni_utils.offload_veomni_model_to_cpu = lambda *a, **kw: None
    stub_veomni_utils.load_veomni_model_to_gpu = lambda *a, **kw: None
    stub_veomni_utils.offload_veomni_optimizer = lambda *a, **kw: None
    stub_veomni_utils.load_veomni_optimizer = lambda *a, **kw: None

    stub_veomni.arguments = stub_veomni_args
    stub_veomni.distributed = stub_veomni_dist
    stub_veomni_dist.torch_parallelize = stub_veomni_tp
    stub_veomni.models = stub_veomni_models
    stub_veomni_models.auto = stub_veomni_auto
    stub_verl.workers = stub_verl_workers
    stub_verl_workers.engine = stub_verl_engine
    stub_verl_engine.veomni = stub_verl_veomni
    stub_verl_veomni.transformer_impl = stub_veomni_ti
    stub_verl_veomni.utils = stub_veomni_utils

    for mod_name, mod_obj in (
        ("veomni", stub_veomni),
        ("veomni.arguments", stub_veomni_args),
        ("veomni.distributed", stub_veomni_dist),
        ("veomni.distributed.torch_parallelize", stub_veomni_tp),
        ("veomni.models", stub_veomni_models),
        ("veomni.models.auto", stub_veomni_auto),
        ("verl", stub_verl),
        ("verl.workers", stub_verl_workers),
        ("verl.workers.engine", stub_verl_engine),
        ("verl.workers.engine.veomni", stub_verl_veomni),
        ("verl.workers.engine.veomni.transformer_impl", stub_veomni_ti),
        ("verl.workers.engine.veomni.utils", stub_veomni_utils),
    ):
        monkeypatch.setitem(sys.modules, mod_name, mod_obj)

    monkeypatch.setattr(veomni_common, "install_veomni_verl_compat", lambda: None)
    monkeypatch.setattr(veomni_common, "_reclaim_veomni_actor_hbm", lambda _mod=None: None)
    veomni_common.install_veomni_invariant_engine(spec)
    return _StubVeOmniEngine


def _make_synthetic_spec(
    *,
    attr_prefix: str,
    export_trainable_only: bool = True,
    export_frozen_on_initial_sync: bool = False,
) -> veomni_common.VeOmniModelSpec:
    return veomni_common.VeOmniModelSpec(
        model_label="SyntheticMoE",
        attr_prefix=attr_prefix,
        candidate_name="synthetic_moe_candidate",
        log_prefix="[synthetic_moe]",
        selected_logprob_provider="synthetic.selected_logprob",
        is_target_config=lambda _cfg: True,
        text_model_fn=lambda m: m,
        active_rows_var=None,
        prepare_rows_fn=lambda *a, **kw: None,
        row_validator=lambda *a, **kw: None,
        install_forward_fn=lambda _m, **_kw: {},
        wrap_text_only_output_fn=None,
        num_experts=4,
        expected_a_log_count=0,
        expected_a_log_scalars=0,
        rows_kwarg="rows",
        publication_patch_attr=f"{attr_prefix}_pub_patched",
        export_trainable_only=export_trainable_only,
        export_frozen_on_initial_sync=export_frozen_on_initial_sync,
        is_fp32_state_name_fn=lambda name: name.endswith(".e_score_correction_bias"),
        fp32_census_count_key="",
        is_frozen_param_name=lambda name: "vision_tower." in name,
    )


class _ToyGate(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(4, 8, dtype=torch.float32))
        self.register_buffer("e_score_correction_bias", torch.linspace(-0.2, 0.2, 4))
        self.register_buffer("inv_freq", torch.ones(4), persistent=False)


class _ToyVision(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.patch_weight = nn.Parameter(
            torch.randn(4, 4, dtype=torch.float32), requires_grad=False
        )
        self.register_buffer("pos_embed", torch.ones(4))


class _ToyMultimodalMoE(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.language_model = nn.Module()
        self.model.language_model.layers = nn.ModuleList([nn.Module()])
        self.model.language_model.layers[0].mlp = nn.Module()
        self.model.language_model.layers[0].mlp.gate = _ToyGate()
        self.model.vision_tower = _ToyVision()
        self.config = SimpleNamespace(model_type="synthetic_moe")


@pytest.mark.trainer
@pytest.mark.contract
def test_export_trainable_only_exports_persistent_non_frozen_buffers_and_skips_non_persistent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``export_trainable_only=True`` exports persistent non-frozen buffers while skipping non-persistent and frozen buffers."""
    spec = _make_synthetic_spec(
        attr_prefix="_test_synth_bufs",
        export_trainable_only=True,
        export_frozen_on_initial_sync=False,
    )
    engine_cls = _install_stubbed_veomni_engine(monkeypatch, spec)

    toy = _ToyMultimodalMoE()
    toy._test_synth_bufs_veomni_invariant_installed = True
    engine = engine_cls()
    engine.module = toy
    engine.engine_config = SimpleNamespace(forward_only=False)

    stream, _ = engine.get_per_tensor_param()
    exported = dict(stream)

    assert "model.language_model.layers.0.mlp.gate.weight" in exported
    assert exported["model.language_model.layers.0.mlp.gate.weight"].dtype is torch.bfloat16
    assert "model.language_model.layers.0.mlp.gate.e_score_correction_bias" in exported
    assert (
        exported["model.language_model.layers.0.mlp.gate.e_score_correction_bias"].dtype
        is torch.float32
    )
    assert torch.equal(
        exported["model.language_model.layers.0.mlp.gate.e_score_correction_bias"],
        toy.model.language_model.layers[0].mlp.gate.e_score_correction_bias,
    )
    assert "model.language_model.layers.0.mlp.gate.inv_freq" not in exported
    assert not any("vision_tower" in k for k in exported)


@pytest.mark.trainer
@pytest.mark.contract
def test_export_frozen_on_initial_sync_aborted_retry_and_step1_skip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``export_frozen_on_initial_sync=True`` exports frozen params only on full Step-0 completion."""
    spec = _make_synthetic_spec(
        attr_prefix="_test_synth_init_frozen",
        export_trainable_only=True,
        export_frozen_on_initial_sync=True,
    )
    engine_cls = _install_stubbed_veomni_engine(monkeypatch, spec)

    toy = _ToyMultimodalMoE()
    toy._test_synth_init_frozen_veomni_invariant_installed = True
    engine = engine_cls()
    engine.module = toy
    engine.engine_config = SimpleNamespace(forward_only=False)

    # 1. Aborted Step-0 stream must NOT flip *_initial_frozen_export_done (on_complete not reached).
    aborted_stream, _ = engine.get_per_tensor_param()
    first_key, _ = next(aborted_stream)
    assert first_key == "model.language_model.layers.0.mlp.gate.weight"
    aborted_stream.close()
    assert not getattr(engine, "_test_synth_init_frozen_initial_frozen_export_done", False)

    # 2. Completed Step-0 stream exports trainable params, persistent non-frozen buffers, AND frozen params.
    step0_stream, _ = engine.get_per_tensor_param()
    step0_exported = dict(step0_stream)
    assert getattr(engine, "_test_synth_init_frozen_initial_frozen_export_done", False) is True
    assert set(step0_exported.keys()) == {
        "model.language_model.layers.0.mlp.gate.weight",
        "model.language_model.layers.0.mlp.gate.e_score_correction_bias",
        "model.vision_tower.patch_weight",
    }
    assert step0_exported["model.vision_tower.patch_weight"].dtype is torch.bfloat16
    assert torch.equal(
        step0_exported["model.vision_tower.patch_weight"],
        toy.model.vision_tower.patch_weight.detach().to(torch.bfloat16),
    )

    # 3. Step-1 stream skips frozen parameters while continuing to export trainable + persistent text buffers.
    step1_stream, _ = engine.get_per_tensor_param()
    step1_exported = dict(step1_stream)
    assert set(step1_exported.keys()) == {
        "model.language_model.layers.0.mlp.gate.weight",
        "model.language_model.layers.0.mlp.gate.e_score_correction_bias",
    }


@pytest.mark.trainer
@pytest.mark.contract
def test_export_frozen_on_initial_sync_defaults_false() -> None:
    """``VeOmniModelSpec.export_frozen_on_initial_sync`` is opt-in and defaults to ``False``."""
    spec = _make_synthetic_spec(attr_prefix="_test_synth_default")
    assert spec.export_frozen_on_initial_sync is False
