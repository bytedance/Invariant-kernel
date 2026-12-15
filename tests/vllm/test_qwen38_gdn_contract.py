# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

from __future__ import annotations

import os
import inspect
import sys
from pathlib import Path
from types import ModuleType
from types import SimpleNamespace
import tomllib

import pytest
import torch

from invariant_kernel.integrations.vllm.qwen3_8 import gdn as qwen38_gdn
from invariant_kernel.integrations.vllm.qwen3_8.gdn import (
    QWEN38_GDN_CHECKPOINT_SUFFIX_SHAPES,
    QWEN4_35B_GDN_CHECKPOINT_SUFFIX_SHAPES,
    assert_qwen38_gdn_instance,
    gdn_checkpoint_suffix_shapes,
    install_qwen38_gdn_parent,
    register,
    validate_qwen38_gdn_config,
)
from invariant_kernel.integrations.vllm.qwen3_8.model_state import (
    _rewrite_one_gdn_metadata,
    build_qwen38_invariant_model_state_cls,
)


def _config() -> dict:
    return {
        "text_config": {
            "model_type": "qwen4_exp_text",
            "hidden_size": 2560,
            "num_hidden_layers": 48,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 48,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "hidden_act": "silu",
            "output_gate_type": "sigmoid",
            "mamba_ssm_dtype": "float32",
            "layer_types": [
                kind
                for _ in range(12)
                for kind in (
                    "linear_attention",
                    "linear_attention",
                    "linear_attention",
                    "full_attention",
                )
            ],
        }
    }


def test_qwen38_gdn_contract_freezes_global_and_tp4_geometry():
    contract = validate_qwen38_gdn_config(_config())
    assert contract.num_gdn_layers == 36
    assert (contract.num_k_heads, contract.num_v_heads) == (16, 48)
    assert (contract.rollout_num_k_heads, contract.rollout_num_v_heads) == (4, 12)
    assert contract.gqa_ratio == 3
    assert contract.output_gate == "sigmoid"
    assert contract.recurrent_state_dtype == "float32"
    assert QWEN38_GDN_CHECKPOINT_SUFFIX_SHAPES["conv1d.weight"] == (10240, 1, 4)
    assert QWEN38_GDN_CHECKPOINT_SUFFIX_SHAPES["in_proj_qkv.weight"] == (
        10240,
        2560,
    )
    assert QWEN38_GDN_CHECKPOINT_SUFFIX_SHAPES["out_proj.weight"] == (2560, 6144)
    assert QWEN4_35B_GDN_CHECKPOINT_SUFFIX_SHAPES["conv1d.weight"] == (8192, 1, 4)
    assert QWEN4_35B_GDN_CHECKPOINT_SUFFIX_SHAPES["in_proj_qkv.weight"] == (8192, 2048)
    assert QWEN4_35B_GDN_CHECKPOINT_SUFFIX_SHAPES["out_proj.weight"] == (2048, 4096)

    from dataclasses import replace
    from invariant_kernel.kernels.qwen38.spec import QWEN4_35B_A3B_SPEC

    custom_spec = replace(QWEN4_35B_A3B_SPEC, gdn_key_heads=8, gdn_value_heads=24, gdn_head_dim=128)
    custom_shapes = gdn_checkpoint_suffix_shapes(custom_spec)
    assert custom_shapes["conv1d.weight"] == (2 * 8 * 128 + 24 * 128, 1, 4)
    assert custom_shapes["in_proj_qkv.weight"] == (2 * 8 * 128 + 24 * 128, custom_spec.hidden_size)


@pytest.mark.parametrize("qsa_name", ["qwen_sparse_attention", "indexed_attention"])
def test_qwen38_gdn_contract_accepts_transformers_qsa_name_only_at_same_slots(qsa_name):
    config = _config()
    config["text_config"]["layer_types"] = [
        qsa_name if kind == "full_attention" else kind
        for kind in config["text_config"]["layer_types"]
    ]
    assert validate_qwen38_gdn_config(config).num_gdn_layers == 36


@pytest.mark.parametrize(
    ("field", "bad_value"),
    [
        ("output_gate_type", "silu"),
        ("linear_num_value_heads", 32),
        ("linear_key_head_dim", 64),
        ("mamba_ssm_dtype", "bfloat16"),
    ],
)
def test_qwen38_gdn_contract_rejects_model_semantic_drift(field, bad_value):
    config = _config()
    config["text_config"][field] = bad_value
    with pytest.raises(ValueError, match=field):
        validate_qwen38_gdn_config(config)


def test_qwen38_gdn_contract_rejects_layer_pattern_and_topology_drift():
    config = _config()
    config["text_config"]["layer_types"][0] = "full_attention"
    with pytest.raises(ValueError, match="layer_types"):
        validate_qwen38_gdn_config(config)
    for tp_size, expected_hk, expected_hv in ((1, 16, 48), (2, 8, 24), (4, 4, 12), (8, 2, 6)):
        contract = validate_qwen38_gdn_config(_config(), rollout_tp=tp_size)
        assert contract.rollout_tp == tp_size
        assert (contract.rollout_num_k_heads, contract.rollout_num_v_heads) == (expected_hk, expected_hv)
    with pytest.raises(ValueError, match="rollout_tp=3"):
        validate_qwen38_gdn_config(_config(), rollout_tp=3)
    with pytest.raises(ValueError, match="rollout_tp=16"):
        validate_qwen38_gdn_config(_config(), rollout_tp=16)


@pytest.mark.parametrize("config_access", ["config", "model_config"])
def test_qwen38_gdn_instance_keeps_noninterleaved_sigmoid_module(config_access):
    config = SimpleNamespace(**_config()["text_config"])
    module_fields = dict(
        tp_size=4,
        num_k_heads=16,
        num_v_heads=48,
        head_k_dim=128,
        head_v_dim=128,
        conv_kernel_size=4,
        gqa_interleaved_layout=False,
        norm=SimpleNamespace(activation="sigmoid"),
    )
    if config_access == "config":
        module_fields["config"] = config
    else:
        module_fields["model_config"] = SimpleNamespace(hf_text_config=config)
    module = SimpleNamespace(**module_fields)
    contract = assert_qwen38_gdn_instance(module)
    assert (contract.rollout_num_k_heads, contract.rollout_num_v_heads) == (4, 12)
    module.norm.activation = "silu"
    with pytest.raises(RuntimeError, match="output_gate"):
        assert_qwen38_gdn_instance(module)


def test_qwen38_gdn_install_fails_closed_on_unqualified_features(monkeypatch):
    before = dict(os.environ)
    monkeypatch.setattr(qwen38_gdn, "_use_sm100_causal_wy", lambda: False)
    with pytest.raises(ValueError, match="chunked prefill"):
        install_qwen38_gdn_parent(_config(), enable_chunked_prefill=True)
    with pytest.raises(ValueError, match="speculative decoding"):
        install_qwen38_gdn_parent(_config(), speculative=True)
    # SM100 Causal-WY accepts chunked prefill while still rejecting speculative decoding.
    monkeypatch.setattr(qwen38_gdn, "_use_sm100_causal_wy", lambda: True)
    with pytest.raises(ValueError, match="speculative decoding"):
        install_qwen38_gdn_parent(_config(), enable_chunked_prefill=True, speculative=True)
    # Validation fails before environment or process-global vLLM mutation.
    assert dict(os.environ) == before


def test_qwen38_direct_install_accepts_native_prefix_cache(monkeypatch):
    monkeypatch.setattr(
        "invariant_kernel.integrations.vllm.qwen3_8.gdn._configure_parent_route",
        lambda: None,
    )
    monkeypatch.setattr(
        "invariant_kernel.integrations.vllm.qwen3_8.gdn._install_parent_runtime",
        lambda: True,
    )
    calls = []
    monkeypatch.setattr(
        "invariant_kernel.integrations.vllm.qwen3_8.prefix_cache.install_qwen38_prefix_cache",
        lambda: calls.append("prefix"),
    )
    monkeypatch.setattr(qwen38_gdn, "_use_sm100_causal_wy", lambda: True)
    install_qwen38_gdn_parent(_config(), enable_prefix_caching=True, enable_chunked_prefill=True)
    assert calls == ["prefix"]


def test_qwen38_gdn_plugin_is_inert_until_enabled(monkeypatch):
    before = dict(os.environ)
    monkeypatch.delenv("VLLM_BATCH_INVARIANT", raising=False)
    register()
    assert dict(os.environ) == {k: v for k, v in before.items() if k != "VLLM_BATCH_INVARIANT"}


def test_qwen38_gdn_plugin_verifies_parent_route_without_mutating_environ(monkeypatch):
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    before = dict(os.environ)
    installed = []
    monkeypatch.setattr(
        "invariant_kernel.integrations.vllm.qwen3_8.gdn._install_parent_runtime",
        lambda: installed.append("runtime") or True,
    )
    monkeypatch.setattr(
        "invariant_kernel.integrations.vllm.qwen3_8.prefix_cache.install_qwen38_prefix_cache",
        lambda: installed.append("prefix"),
    )
    register()
    assert installed == ["prefix", "runtime"]
    assert dict(os.environ) == before


def test_qwen38_gdn_plugin_rejects_conflicting_parent_route(monkeypatch):
    from invariant_kernel.kernels.gdn import ops as gdn_ops, recurrent_state

    # Retired always-True/always-False parent route switches stay removed.
    assert not hasattr(gdn_ops, "chunk_synced_mode")
    assert not hasattr(gdn_ops, "gdn_native_kernels_enabled")
    assert not hasattr(recurrent_state, "chunked_prefill_enabled")

    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    monkeypatch.setattr(
        "invariant_kernel.kernels.gdn.ops.gdn_native_prefix_cache_enabled",
        lambda: False,
    )
    with pytest.raises(RuntimeError, match="native Mamba-align prefix cache"):
        register()


def test_shared_parent_state_bv_override_is_strict():
    from invariant_kernel.kernels.gdn import batch_invariant as gdn_batch_invariant

    assert gdn_batch_invariant._fla_state_bv(None) is None
    assert gdn_batch_invariant._fla_state_bv(16) == 16
    with pytest.raises(ValueError, match="must be one of 16, 32, 64"):
        gdn_batch_invariant._fla_state_bv(8)


@pytest.mark.parametrize(
    ("field", "message"),
    [
        ("enable_chunked_prefill", "chunked prefill"),
        ("speculative_config", "speculative decoding"),
    ],
)
def test_qwen38_gdn_runtime_guard_rejects_unqualified_features(monkeypatch, field, message):
    monkeypatch.setattr(qwen38_gdn, "_use_sm100_causal_wy", lambda: False)
    cache = SimpleNamespace(enable_prefix_caching=False)
    scheduler = SimpleNamespace(enable_chunked_prefill=False)
    config = SimpleNamespace(
        cache_config=cache,
        scheduler_config=scheduler,
        speculative_config=None,
    )
    if field == "enable_prefix_caching":
        cache.enable_prefix_caching = True
    elif field == "enable_chunked_prefill":
        scheduler.enable_chunked_prefill = True
    else:
        config.speculative_config = object()
    module = SimpleNamespace(
        get_state_dtype=lambda: (torch.bfloat16, torch.float32, torch.float32)
    )
    with pytest.raises(RuntimeError, match=message):
        qwen38_gdn._assert_vllm_feature_envelope(module, config)


@pytest.mark.parametrize("prefix_cache", [False, True])
@pytest.mark.parametrize("sm100", [False, True])
def test_qwen38_gdn_runtime_guard_freezes_state_dtypes(monkeypatch, prefix_cache, sm100):
    monkeypatch.setattr(qwen38_gdn, "_use_sm100_causal_wy", lambda: sm100)
    config = SimpleNamespace(
        cache_config=SimpleNamespace(enable_prefix_caching=prefix_cache),
        scheduler_config=SimpleNamespace(enable_chunked_prefill=sm100),
        speculative_config=None,
    )
    good_dtypes = (
        (torch.bfloat16, torch.float32)
        if sm100
        else (torch.bfloat16, torch.float32, torch.float32)
    )
    good = SimpleNamespace(get_state_dtype=lambda: good_dtypes)
    qwen38_gdn._assert_vllm_feature_envelope(good, config)
    wrong_arity = SimpleNamespace(
        get_state_dtype=lambda: (
            (torch.bfloat16, torch.float32, torch.float32)
            if sm100
            else (torch.bfloat16, torch.float32)
        )
    )
    with pytest.raises(RuntimeError, match="FP32 recurrent state"):
        qwen38_gdn._assert_vllm_feature_envelope(wrong_arity, config)
    bad = SimpleNamespace(
        get_state_dtype=lambda: (torch.bfloat16, torch.bfloat16)
    )
    with pytest.raises(RuntimeError, match="FP32 recurrent state"):
        qwen38_gdn._assert_vllm_feature_envelope(bad, config)


def test_qwen38_gdn_runtime_guard_requires_model_runner_v2(monkeypatch):
    monkeypatch.setattr(qwen38_gdn, "_use_sm100_causal_wy", lambda: True)
    config = SimpleNamespace(
        cache_config=SimpleNamespace(enable_prefix_caching=False),
        scheduler_config=SimpleNamespace(enable_chunked_prefill=True),
        speculative_config=None,
        use_v2_model_runner=False,
    )
    module = SimpleNamespace(
        get_state_dtype=lambda: (torch.bfloat16, torch.float32)
    )
    with pytest.raises(RuntimeError, match="Model Runner V1"):
        qwen38_gdn._assert_vllm_feature_envelope(module, config)


def test_qwen38_model_state_rewrites_only_live_gdn_request_indices_in_place():
    state_indices = torch.tensor([91, 92, 93, 94], dtype=torch.int32)
    prefill_indices = state_indices[1:3]
    metadata = SimpleNamespace(
        num_decodes=1,
        num_prefills=2,
        spec_sequence_masks=None,
        spec_state_indices_tensor=None,
        non_spec_state_indices_tensor=state_indices,
        prefill_state_indices=prefill_indices,
    )
    pointer = state_indices.data_ptr()
    _rewrite_one_gdn_metadata(
        metadata,
        torch.tensor([3, 1, 4], dtype=torch.int32),
    )
    assert state_indices.data_ptr() == pointer
    assert state_indices.tolist() == [3, 1, 4, -1]
    assert prefill_indices.tolist() == [1, 4]


def test_qwen38_model_state_nulls_full_graph_decode_padding():
    state_indices = torch.tensor([91, 92, 93, 94], dtype=torch.int32)
    metadata = SimpleNamespace(
        num_decodes=4,
        num_prefills=0,
        spec_sequence_masks=None,
        spec_state_indices_tensor=None,
        non_spec_state_indices_tensor=state_indices,
        prefill_state_indices=None,
    )
    pointer = state_indices.data_ptr()
    _rewrite_one_gdn_metadata(
        metadata,
        torch.tensor([3, 1], dtype=torch.int32),
        allow_decode_padding=True,
    )
    assert state_indices.data_ptr() == pointer
    assert state_indices.tolist() == [3, 1, -1, -1]


def test_qwen38_model_state_rejects_speculative_or_malformed_metadata():
    metadata = SimpleNamespace(
        num_decodes=1,
        num_prefills=0,
        spec_sequence_masks=torch.ones(1, dtype=torch.bool),
        spec_state_indices_tensor=None,
        non_spec_state_indices_tensor=torch.zeros(1, dtype=torch.int32),
        prefill_state_indices=None,
    )
    with pytest.raises(RuntimeError, match="non-speculative"):
        _rewrite_one_gdn_metadata(metadata, torch.ones(1, dtype=torch.int32))

    metadata.spec_sequence_masks = None
    metadata.num_prefills = 1
    with pytest.raises(RuntimeError, match="more live rows"):
        _rewrite_one_gdn_metadata(metadata, torch.ones(1, dtype=torch.int32))


def _install_fake_qwen38_model_state_runtime(monkeypatch):
    package_names = (
        "vllm",
        "vllm.models",
        "vllm.models.qwen4_exp",
        "vllm.models.qwen4_exp.nvidia",
        "vllm.config",
        "vllm.v1",
        "vllm.v1.attention",
        "vllm.v1.attention.backends",
    )
    for name in package_names:
        module = ModuleType(name)
        module.__path__ = []
        monkeypatch.setitem(sys.modules, name, module)

    class FakeBaseModelState:
        def __init__(self, model, attn_metadata):
            self.model = model
            self.max_num_reqs = 64
            self._attn_metadata = attn_metadata

        def add_request(self, req_index, new_req_data):
            return None

        def remove_request(self, req_id):
            return None

        def preprocess_state(self, *args, **kwargs):
            return None

        def prepare_attn(self, *args, **kwargs):
            return self._attn_metadata

    class FakeGDNAttentionMetadata:
        pass

    full_mode = object()
    model_state_module = ModuleType(
        "vllm.models.qwen4_exp.nvidia.model_state"
    )
    model_state_module.Qwen4ExpModelState = FakeBaseModelState
    compilation_module = ModuleType("vllm.config.compilation")
    compilation_module.CUDAGraphMode = SimpleNamespace(FULL=full_mode)
    gdn_metadata_module = ModuleType("vllm.v1.attention.backends.gdn_attn")
    gdn_metadata_module.GDNAttentionMetadata = FakeGDNAttentionMetadata
    monkeypatch.setitem(sys.modules, model_state_module.__name__, model_state_module)
    monkeypatch.setitem(sys.modules, compilation_module.__name__, compilation_module)
    monkeypatch.setitem(sys.modules, gdn_metadata_module.__name__, gdn_metadata_module)

    runtime_module = ModuleType(
        "invariant_kernel.integrations.vllm.qwen3_5.gdn_runtime"
    )
    runtime_module.gdn_alias_active = lambda: True
    monkeypatch.setitem(sys.modules, runtime_module.__name__, runtime_module)
    return FakeGDNAttentionMetadata, full_mode, runtime_module


def _fake_gdn_metadata(metadata_type, value):
    metadata = metadata_type()
    metadata.num_decodes = 2
    metadata.num_prefills = 0
    metadata.num_actual_tokens = 2
    metadata.spec_sequence_masks = None
    metadata.spec_state_indices_tensor = None
    metadata.non_spec_state_indices_tensor = torch.tensor(
        [value, value + 1], dtype=torch.int32
    )
    metadata.prefill_state_indices = None
    metadata.prefill_has_initial_state = None
    return metadata


def test_qwen38_model_state_caches_static_layers_and_skips_disabled_capture(
    monkeypatch,
):
    metadata_type, _, _ = _install_fake_qwen38_model_state_runtime(monkeypatch)
    gdn_module_type = type("QwenGatedDeltaNetAttention", (), {})

    class FakeState:
        def __init__(self):
            self.released = []

        def release_slot(self, slot):
            self.released.append(slot)

    layers = []
    metadata = {}
    for index in range(36):
        layer = gdn_module_type()
        layer.prefix = f"layers.{index}.self_attn"
        layers.append(layer)
        metadata[layer.prefix] = _fake_gdn_metadata(metadata_type, 100 + index)

    class FakeModel:
        def __init__(self):
            self.scan_calls = 0

        def modules(self):
            self.scan_calls += 1
            return iter([self, *layers])

    model = FakeModel()
    state_cls = build_qwen38_invariant_model_state_cls()
    state = state_cls(model, metadata)
    assert model.scan_calls == 1
    assert state._gdn_states() == []
    assert model.scan_calls == 1

    layer_states = [FakeState() for _ in layers]
    for layer, layer_state in zip(layers, layer_states, strict=True):
        layer._isoexec_gdn = layer_state
    assert state._gdn_states() == layer_states
    assert state._gdn_states() is state._qwen38_gdn_states_cache
    assert model.scan_calls == 1

    def fail_snapshot(*args, **kwargs):
        raise AssertionError("disabled lifecycle capture evaluated a snapshot")

    state._state_snapshot = fail_snapshot
    state._align_mode = True
    state.cache_config = SimpleNamespace(block_size=4, mamba_block_size=64)
    state._mamba_state_idx_gpu = torch.zeros(64, dtype=torch.int32)
    state.add_request(0, SimpleNamespace(req_id="request-0", num_computed_tokens=448))
    # The resumed recurrent state is column 6, not QSA column 111.
    assert state._mamba_state_idx_gpu[0].item() == 6
    state.remove_request("request-0")
    assert all(layer_state.released == [1] for layer_state in layer_states)


def test_qwen38_model_state_rewrites_only_validated_canonical_metadata(
    monkeypatch,
):
    metadata_type, full_mode, runtime_module = (
        _install_fake_qwen38_model_state_runtime(monkeypatch)
    )
    gdn_module_type = type("QwenGatedDeltaNetAttention", (), {})
    layers = []
    metadata = {}
    for index in range(36):
        layer = gdn_module_type()
        layer.prefix = f"layers.{index}.self_attn"
        layers.append(layer)
        metadata[layer.prefix] = _fake_gdn_metadata(metadata_type, 100 + index)

    model = SimpleNamespace(modules=lambda: iter([*layers]))
    state_cls = build_qwen38_invariant_model_state_cls()
    state = state_cls(model, metadata)
    input_batch = SimpleNamespace(
        num_reqs=2,
        idx_mapping=torch.tensor([2, 0], dtype=torch.int32),
    )
    canonical = metadata[layers[0].prefix].non_spec_state_indices_tensor
    noncanonical = metadata[layers[1].prefix].non_spec_state_indices_tensor
    noncanonical_before = noncanonical.clone()

    state.prepare_attn(input_batch, full_mode)
    assert canonical.tolist() == [3, 1]
    assert torch.equal(noncanonical, noncanonical_before)
    assert state._qwen38_metadata_rewrites == 1

    canonical.copy_(torch.tensor([91, 92], dtype=torch.int32))
    metadata[layers[-1].prefix].spec_sequence_masks = torch.ones(
        1, dtype=torch.bool
    )
    with pytest.raises(RuntimeError, match="non-speculative"):
        state.prepare_attn(input_batch, full_mode)
    assert canonical.tolist() == [91, 92]

    metadata[layers[-1].prefix].spec_sequence_masks = None
    runtime_module.gdn_alias_active = lambda: False
    with pytest.raises(RuntimeError, match="canonical GDN metadata aliasing"):
        state.prepare_attn(input_batch, full_mode)
    assert canonical.tolist() == [91, 92]


def test_qwen38_model_state_install_patches_both_checkpoint_architectures():
    source = inspect.getsource(qwen38_gdn._install_qwen38_model_state)
    assert "Qwen4ExpForCausalLM" in source
    assert "Qwen4ExpForConditionalGeneration" in source
    assert "build_qwen38_invariant_model_state_cls" in source


def test_qwen38_gdn_general_plugin_entrypoint_matches_register():
    root = Path(__file__).resolve().parents[2]
    pyproject = tomllib.loads((root / "pyproject.toml").read_text())
    plugins = pyproject["project"]["entry-points"]["vllm.general_plugins"]
    assert plugins["invariant_kernel_qwen38_gdn"] == (
        "invariant_kernel.integrations.vllm.qwen3_8.gdn:register"
    )


def test_qwen38_prefix_cache_v32_short_conv_dispatch_materializes_boundary(monkeypatch):
    from invariant_kernel.integrations.vllm.qwen3_8 import prefix_cache as pc

    class FakeModel:
        @classmethod
        def get_gdn_mamba_state_shape_from_config(cls, *args, **kwargs):
            return ((1,), (2,))

        @classmethod
        def get_gdn_mamba_state_dtype_from_config(cls, *args, **kwargs):
            return (torch.bfloat16, torch.float32)

        @classmethod
        def get_mamba_state_copy_func(cls, *args, **kwargs):
            return ("a", "b")

    class FakePLELayer:
        def __init__(self):
            self.prefix = "model.layers.1.ple"
            self.conv_state_len = 3

        def _short_conv_dilated_dispatch(
            self, inputs, residual, outer_residual, metadata, conv_state, conv_weights
        ):
            # Simulate native dispatch overwriting running state slot 2.
            conv_state[2].fill_(99.0)

    shared_mod = ModuleType("invariant_kernel.integrations.vllm.qwen3_5.prefix_cache")
    shared_mod._is_qwen35_candidate = lambda cfg: False
    shared_mod.install_qwen35_materialized_prefix_cache = lambda: None
    model_mod = ModuleType("vllm.models.qwen4_exp.nvidia.model")
    model_mod.Qwen4ExpForCausalLM = FakeModel
    ple_mod = ModuleType("vllm.models.qwen4_exp.nvidia.ple_layer")
    ple_mod.Qwen4ExpPLELayer = FakePLELayer

    for name in (
        "vllm",
        "vllm.models",
        "vllm.models.qwen4_exp",
        "vllm.models.qwen4_exp.nvidia",
    ):
        mod = ModuleType(name)
        mod.__path__ = []
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setitem(sys.modules, model_mod.__name__, model_mod)
    monkeypatch.setitem(sys.modules, ple_mod.__name__, ple_mod)
    monkeypatch.setitem(sys.modules, shared_mod.__name__, shared_mod)
    import invariant_kernel.integrations.vllm.qwen3_5 as q35_pkg

    monkeypatch.setattr(q35_pkg, "prefix_cache", shared_mod, raising=False)
    monkeypatch.setattr(pc, "_INSTALLED", False)
    monkeypatch.setattr(pc, "_PLE_PLANS", {})

    pc.install_qwen38_prefix_cache()
    monkeypatch.setattr("invariant_kernel.kernels.common.arch.is_sm100", lambda _dev=None: False)
    assert FakeModel.get_gdn_mamba_state_shape_from_config() == ((1,), (2,), (2,))
    monkeypatch.setattr("invariant_kernel.kernels.common.arch.is_sm100", lambda _dev=None: True)
    assert FakeModel.get_gdn_mamba_state_shape_from_config() == ((1,), (2,))
    assert FakeModel.get_gdn_mamba_state_dtype_from_config() == (torch.bfloat16, torch.float32)
    assert FakeModel.get_mamba_state_copy_func() == ("a", "b")

    layer = FakePLELayer()
    # 1 decode token + 70 prefill tokens (boundary at 64, rel=64 >= width=3).
    inputs = torch.arange(71 * 2, dtype=torch.float32).reshape(71, 2)
    conv_state = torch.zeros((4, 2, 3), dtype=torch.float32)
    conv_state[2].fill_(7.0)
    metadata = SimpleNamespace(
        num_decodes=1,
        num_prefills=1,
        num_decode_tokens=1,
        num_prefill_tokens=70,
        spec_sequence_masks=None,
        state_indices_tensor=torch.tensor([0, 2], dtype=torch.int32),
    )
    pc._PLE_PLANS[layer.prefix] = (
        torch.tensor([1], dtype=torch.int32),  # cache page 1
        [0],
        [70],
        [0],
    )
    layer._short_conv_dilated_dispatch(
        inputs, inputs, None, metadata, conv_state, torch.zeros((2, 4))
    )
    # Tokens at positions 61, 62, 63 of x_p (indices 62, 63, 64 of inputs).
    expected_hist = inputs[62:65].T
    assert torch.equal(conv_state[1], expected_hist)

    # Speculative dispatch fails closed when a prefix-cache plan is active.
    metadata.spec_sequence_masks = torch.ones(1, dtype=torch.bool)
    with pytest.raises(RuntimeError, match="non-speculative"):
        layer._short_conv_dilated_dispatch(
            inputs, inputs, None, metadata, conv_state, torch.zeros((2, 4))
        )


def test_qwen38_whole_prefill_scheduler_handles_v32_five_tuple_and_legacy_four_tuple(
    monkeypatch,
):
    from invariant_kernel.integrations.vllm.qwen3_8.scheduler import (
        WholePrefillAsyncScheduler,
    )

    req = SimpleNamespace(mm_features=[object()])
    sched = WholePrefillAsyncScheduler.__new__(WholePrefillAsyncScheduler)

    # 5-tuple (vLLM 0.32): partial text prefix dropped to 0 while keeping 5-tuple shape.
    monkeypatch.setattr(
        WholePrefillAsyncScheduler.__mro__[1],
        "_try_schedule_encoder_inputs",
        lambda self, *args, **kwargs: ([], 5, 100, [], []),
    )
    out5 = sched._try_schedule_encoder_inputs(req, 0, 10, 100, 0)
    assert out5 == ([], 0, 100, [], [])

    # 4-tuple (legacy): partial text prefix dropped to 0 while keeping 4-tuple shape.
    monkeypatch.setattr(
        WholePrefillAsyncScheduler.__mro__[1],
        "_try_schedule_encoder_inputs",
        lambda self, *args, **kwargs: ([], 5, 100, []),
    )
    out4 = sched._try_schedule_encoder_inputs(req, 0, 10, 100, 0)
    assert out4 == ([], 0, 100, [])


def test_qwen38_prefix_cache_v32_spawned_worker_aligns_mamba_block_size_to_64(monkeypatch):
    from invariant_kernel.integrations.vllm.qwen3_8 import prefix_cache as pc

    latch = {"enabled": False}

    shared_mod = ModuleType("invariant_kernel.integrations.vllm.qwen3_5.prefix_cache")
    shared_mod._is_qwen35_candidate = lambda cfg: False
    shared_mod._materialized_prefill_requested = lambda cfg: (
        cfg.cache_config.enable_prefix_caching
        and cfg.cache_config.mamba_cache_mode == "align"
        and not cfg.scheduler_config.enable_chunked_prefill
    )
    shared_mod.set_materialized_prefill = lambda val: latch.__setitem__("enabled", bool(val))
    shared_mod.install_qwen35_materialized_prefix_cache = lambda: None

    class FakeModel:
        @classmethod
        def get_gdn_mamba_state_shape_from_config(cls, *args, **kwargs):
            return ((1,), (2,))

        @classmethod
        def get_gdn_mamba_state_dtype_from_config(cls, *args, **kwargs):
            return (torch.bfloat16, torch.float32)

        @classmethod
        def get_mamba_state_copy_func(cls, *args, **kwargs):
            return ("a", "b")

    class FakePLELayer:
        def _short_conv_dilated_dispatch(self, *args, **kwargs):
            return None

    class FakePlatform:
        @classmethod
        def _align_hybrid_block_size(cls, vllm_config, backend_cls):
            # Simulate upstream raising block_size and copying it into mamba_block_size.
            vllm_config.cache_config.block_size = vllm_config.cache_config.block_size * 25
            vllm_config.cache_config.mamba_block_size = vllm_config.cache_config.block_size

    class FakeMambaSpec:
        def max_memory_usage_bytes(self, vllm_config):
            return 123 if latch["enabled"] else 0

    for name in (
        "vllm",
        "vllm.models",
        "vllm.models.qwen4_exp",
        "vllm.models.qwen4_exp.nvidia",
        "vllm.platforms",
        "vllm.v1",
    ):
        mod = ModuleType(name)
        mod.__path__ = []
        monkeypatch.setitem(sys.modules, name, mod)
    model_mod = ModuleType("vllm.models.qwen4_exp.nvidia.model")
    model_mod.Qwen4ExpForCausalLM = FakeModel
    ple_mod = ModuleType("vllm.models.qwen4_exp.nvidia.ple_layer")
    ple_mod.Qwen4ExpPLELayer = FakePLELayer
    plat_mod = ModuleType("vllm.platforms.interface")
    plat_mod.Platform = FakePlatform
    kv_mod = ModuleType("vllm.v1.kv_cache_interface")
    kv_mod.MambaSpec = FakeMambaSpec
    monkeypatch.setitem(sys.modules, model_mod.__name__, model_mod)
    monkeypatch.setitem(sys.modules, ple_mod.__name__, ple_mod)
    monkeypatch.setitem(sys.modules, plat_mod.__name__, plat_mod)
    monkeypatch.setitem(sys.modules, kv_mod.__name__, kv_mod)
    monkeypatch.setitem(sys.modules, shared_mod.__name__, shared_mod)
    import invariant_kernel.integrations.vllm.qwen3_5 as q35_pkg

    monkeypatch.setattr(q35_pkg, "prefix_cache", shared_mod, raising=False)
    monkeypatch.setattr(pc, "_INSTALLED", False)

    pc.install_qwen38_prefix_cache()
    cfg = SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(model_type="qwen4_exp_text")),
        cache_config=SimpleNamespace(
            enable_prefix_caching=True,
            mamba_cache_mode="align",
            block_size=16,
            mamba_block_size=None,
        ),
        scheduler_config=SimpleNamespace(enable_chunked_prefill=False),
    )
    FakePlatform._align_hybrid_block_size(cfg, object)
    assert latch["enabled"] is True
    assert cfg.cache_config.block_size == 1600
    assert cfg.cache_config.mamba_block_size == 64
    latch["enabled"] = False
    assert FakeMambaSpec().max_memory_usage_bytes(cfg) == 123
    assert latch["enabled"] is True

    # Chunked prefill (enable_chunked_prefill=True): aligns block_size to a C64 multiple
    # and keeps mamba_block_size == block_size (also a C64 multiple) without enabling
    # materialized non-chunked prefill.
    latch["enabled"] = False
    cfg_cp = SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(model_type="qwen4_exp_text")),
        cache_config=SimpleNamespace(
            enable_prefix_caching=True,
            mamba_cache_mode="align",
            block_size=16,
            mamba_block_size=None,
        ),
        scheduler_config=SimpleNamespace(enable_chunked_prefill=True),
    )
    FakePlatform._align_hybrid_block_size(cfg_cp, object)
    assert latch["enabled"] is False
    assert cfg_cp.cache_config.block_size % 64 == 0
    assert cfg_cp.cache_config.mamba_block_size == cfg_cp.cache_config.block_size


def test_qwen38_bind_gdn_instance_compacts_sm100_to_two_payloads_and_keeps_non_sm100_three(
    monkeypatch,
):
    from invariant_kernel.integrations.vllm.qwen3_8 import prefix_cache as pc

    def _make_mod():
        return SimpleNamespace(
            _prefill_kernels_warmed_up=False,
            get_state_shape=lambda: ((2560, 3), (12, 128, 128)),
            get_state_dtype=lambda: (torch.bfloat16, torch.float32),
        )

    monkeypatch.setattr("invariant_kernel.kernels.common.arch.is_sm100", lambda _dev=None: True)
    mod_sm100 = _make_mod()
    pc.bind_gdn_instance(mod_sm100)
    assert mod_sm100._prefill_kernels_warmed_up is True
    assert mod_sm100.get_state_shape() == ((2560, 3), (12, 128, 128))
    assert mod_sm100.get_state_dtype() == (torch.bfloat16, torch.float32)

    monkeypatch.setattr("invariant_kernel.kernels.common.arch.is_sm100", lambda _dev=None: False)
    mod_cpr = _make_mod()
    pc.bind_gdn_instance(mod_cpr)
    assert mod_cpr._prefill_kernels_warmed_up is True
    assert mod_cpr.get_state_shape() == ((2560, 3), (12, 128, 128), (12, 128, 128))
    assert mod_cpr.get_state_dtype() == (torch.bfloat16, torch.float32, torch.float32)


def test_qwen38_chunked_prefill_prepare_and_publish_two_payload_cpu(monkeypatch):
    """Chunked-prefill prefix cache populates _CHUNKED_PREFILL_PAGES, leaves _PLE_PLANS empty,
    never writes page -1, and publishes 2-payload (conv, entry) cleanly without running_state."""
    from invariant_kernel.integrations.vllm.qwen3_8 import prefix_cache as pc

    shared_pc = ModuleType("invariant_kernel.integrations.vllm.qwen3_5.prefix_cache")
    shared_pc.materialized_prefill_enabled = lambda: False
    shared_rt = ModuleType("invariant_kernel.integrations.vllm.qwen3_5.gdn_runtime")
    shared_rt._DRIVER_MATERIALIZED_PAGES = {}
    shared_rt._GDN_GROUP_BY_PREFIX = {}
    monkeypatch.setitem(sys.modules, shared_pc.__name__, shared_pc)
    monkeypatch.setitem(sys.modules, shared_rt.__name__, shared_rt)
    import invariant_kernel.integrations.vllm.qwen3_5 as q35_pkg

    monkeypatch.setattr(q35_pkg, "prefix_cache", shared_pc, raising=False)
    monkeypatch.setattr(q35_pkg, "gdn_runtime", shared_rt, raising=False)
    monkeypatch.setattr(pc, "_CHUNKED_PREFILL_PAGES", {})
    monkeypatch.setattr(pc, "_PLE_PLANS", {})

    class _FakeMambaSpec:
        def __init__(self, block_size: int) -> None:
            self.block_size = block_size

    class _FakeUniformSpec:
        pass

    kv_mod = ModuleType("vllm.v1.kv_cache_interface")
    kv_mod.MambaSpec = _FakeMambaSpec
    kv_mod.UniformTypeKVCacheSpecs = _FakeUniformSpec
    mamba_utils_mod = ModuleType("vllm.model_executor.layers.mamba.mamba_utils")
    mamba_utils_mod.is_conv_state_dim_first = lambda: True
    for name in (
        "vllm",
        "vllm.v1",
        "vllm.model_executor",
        "vllm.model_executor.layers",
        "vllm.model_executor.layers.mamba",
    ):
        if name not in sys.modules:
            pkg = ModuleType(name)
            pkg.__path__ = []
            monkeypatch.setitem(sys.modules, name, pkg)
    monkeypatch.setitem(sys.modules, kv_mod.__name__, kv_mod)
    monkeypatch.setitem(sys.modules, mamba_utils_mod.__name__, mamba_utils_mod)

    conv_pool = torch.zeros((10, 16, 3), dtype=torch.bfloat16)
    entry_pool = torch.zeros((10, 2, 4, 4), dtype=torch.float32)

    class _FakeGDNState:
        def __init__(self) -> None:
            self._native_prefix_cache = True
            self.chunk_size = 64
            self._slot2row = {1: 1, 2: 2}
            self._entry_pos = {1: 832}
            self._published_pos = {}
            self.conv_state = torch.full((4, 16, 3), 2.0, dtype=torch.bfloat16)
            self.entry_state = torch.full((4, 2, 4, 4), 3.5, dtype=torch.float32)
            self._prefix_cache_conv = conv_pool
            self._prefix_cache_running = None
            self._prefix_cache_entry = entry_pool
            self.adopted: list[tuple[list[int], list[int], list[int]]] = []

        def bind_native_prefix_cache(self, conv, running, entry, *, layer_prefix):
            assert running is None
            self._prefix_cache_conv = conv
            self._prefix_cache_running = running
            self._prefix_cache_entry = entry

        def _prefix_pages_bound(self) -> bool:
            return self._prefix_cache_conv is not None and self._prefix_cache_entry is not None

        def adopt_native_prefix_cache(self, slots, pages, positions):
            self.adopted.append((list(slots), list(pages), list(positions)))

    gdn_state = _FakeGDNState()
    gdn_mod = SimpleNamespace(
        prefix="model.layers.0.linear_attn",
        kv_cache=(conv_pool, entry_pool),
        _isoexec_gdn=gdn_state,
    )
    owner = SimpleNamespace(
        device=torch.device("cpu"),
        cache_config=SimpleNamespace(enable_prefix_caching=True, block_size=832, mamba_block_size=832),
        _qwen38_gdn_modules=[gdn_mod],
        _qwen38_gdn_prefixes={gdn_mod.prefix},
    )
    tables = [torch.tensor([[5, 6], [7, 8]], dtype=torch.int32)]
    kv_config = SimpleNamespace(
        kv_cache_groups=[
            SimpleNamespace(
                kv_cache_spec=_FakeMambaSpec(block_size=832),
                layer_names=[gdn_mod.prefix],
            )
        ]
    )

    # Req 0: decode step that just reached block boundary 832 -> publish page 5!
    # Req 1: chunked prefill [0..512) (not ending on 832) -> publish_flag=False, pages=None.
    batch = SimpleNamespace(
        num_reqs=2,
        idx_mapping_np=[0, 1],
        num_computed_tokens_np=[832, 0],
        num_scheduled_tokens=[1, 512],
    )
    pc.prepare_prefix_pages(owner, batch, tables, kv_config, [gdn_state], publish=True)
    assert torch.equal(conv_pool[5], gdn_state.conv_state[1])
    assert torch.equal(entry_pool[5], gdn_state.entry_state[1])
    assert gdn_state._published_pos[1] == 832

    pc.prepare_prefix_pages(owner, batch, tables, kv_config, [gdn_state], publish=False)
    assert pc._PLE_PLANS == {}
    assert shared_rt._DRIVER_MATERIALIZED_PAGES == {}
    assert pc.chunked_prefix_page_plan(gdn_mod.prefix) == (None, (False,))

    # Chunk 2 for Req 1: [512..832) -> hits exact block boundary 832 -> publish target page 7!
    batch_chunk2 = SimpleNamespace(
        num_reqs=2,
        idx_mapping_np=[0, 1],
        num_computed_tokens_np=[833, 512],
        num_scheduled_tokens=[1, 320],
    )
    pc.prepare_prefix_pages(owner, batch_chunk2, tables, kv_config, [gdn_state], publish=False)
    plan_pub = pc.chunked_prefix_page_plan(gdn_mod.prefix)
    assert plan_pub is not None
    pages_t, flags = plan_pub
    assert flags == (True,)
    assert pages_t.tolist() == [7]
    # Req 1 is already mapped (slot 2 in _slot2row) so it does not adopt mid-chunk.
    assert gdn_state.adopted == []


def test_qwen38_v2_prefill_host_step_zero_sync_and_decode_zero_overhead(monkeypatch):
    """Q38 preprocess_state builds once-per-step host prefill metadata (0 GPU syncs)
    consumed by gdn_runtime._step_cpu across all 36 layers, and clears on decode/dummy/wake."""
    import numpy as np

    from invariant_kernel.integrations.vllm import gdn_v2_common as v2c
    from invariant_kernel.integrations.vllm.qwen3_5 import gdn_runtime as gdn_rt
    from invariant_kernel.integrations.vllm.qwen3_8 import prefix_cache as q38_pc

    metadata_type, full_mode, _ = _install_fake_qwen38_model_state_runtime(monkeypatch)
    # Restore real gdn_runtime so _step_cpu / gdn_alias_active exercise production logic.
    monkeypatch.setitem(
        sys.modules,
        "invariant_kernel.integrations.vllm.qwen3_5.gdn_runtime",
        gdn_rt,
    )
    conv_calls: list[list[int]] = []
    fake_conv_meta = SimpleNamespace(nums_dict={"ok": 1}, batch_ptr=None, token_chunk_offset_ptr=None)
    vllm_attn_utils = ModuleType("vllm.v1.attention.backends.utils")
    vllm_attn_utils.compute_causal_conv1d_metadata = (
        lambda qsl_t, device=None: (conv_calls.append(qsl_t.tolist()) or ({"ok": 1}, None, None))
    )
    monkeypatch.setitem(sys.modules, vllm_attn_utils.__name__, vllm_attn_utils)

    gdn_module_type = type("QwenGatedDeltaNetAttention", (), {})
    layers = []
    metadata = {}
    for index in range(36):
        layer = gdn_module_type()
        layer.prefix = f"layers.{index}.linear_attn"
        layers.append(layer)
        metadata[layer.prefix] = _fake_gdn_metadata(metadata_type, 100 + index)

    model = SimpleNamespace(modules=lambda: iter(layers))
    state_cls = build_qwen38_invariant_model_state_cls()
    ms = state_cls(model, metadata)
    ms.device = torch.device("cpu")
    ms.cache_config = SimpleNamespace(enable_prefix_caching=False)
    ms.add_request(0, SimpleNamespace(req_id="dec0", num_computed_tokens=0))
    ms.add_request(2, SimpleNamespace(req_id="pre0", num_computed_tokens=0))

    # Mixed step: req 0 = 1-tok decode (pos=10), req 1 = 128-tok cold prefill (pos=0).
    ib_mixed = SimpleNamespace(
        num_reqs=2,
        req_ids=["dec0", "pre0"],
        idx_mapping_np=np.array([0, 2], dtype=np.intp),
        num_computed_tokens_np=np.array([10, 0], dtype=np.int32),
        num_scheduled_tokens=np.array([1, 128], dtype=np.int32),
    )
    ms.preprocess_state(ib_mixed, (), SimpleNamespace(kv_cache_groups=[]), torch.zeros(2))
    fed = v2c.get_v2_gdn_host_step()
    assert fed is not None
    assert fed["key"] == (1, 1, 129)
    assert fed["dec_slots"] == [1]
    assert fed["pre_slots"] == [3]
    assert fed["pre_has_init"] == [False]
    assert fed["qsl"] == [0, 128]
    assert isinstance(fed["step_shared"], dict)
    assert conv_calls == [[0, 128]]

    # _step_cpu must consume fed metadata with ZERO device .tolist() calls across all 36 layers.
    class _ForbiddenSyncTensor:
        def __getitem__(self, _idx):
            return self

        def tolist(self):
            raise AssertionError("GPU sync .tolist() must not run when V2 host step is armed")

    md_gpu = SimpleNamespace(
        num_actual_tokens=129,
        non_spec_state_indices_tensor=_ForbiddenSyncTensor(),
        prefill_has_initial_state=_ForbiddenSyncTensor(),
        prefill_state_indices=_ForbiddenSyncTensor(),
        prefill_query_start_loc=_ForbiddenSyncTensor(),
    )
    fwd_ctx = SimpleNamespace(attn_metadata={"layers.0.linear_attn": md_gpu})
    monkeypatch.setitem(
        sys.modules,
        "vllm.forward_context",
        SimpleNamespace(get_forward_context=lambda: fwd_ctx),
    )
    step_l0 = gdn_rt._step_cpu(md_gpu, 1, 1)
    # Global handoff cleared immediately once latched onto ForwardContext.
    assert v2c.get_v2_gdn_host_step() is None
    assert step_l0["step_shared"] is fed["step_shared"]
    for _ in range(35):
        step_li = gdn_rt._step_cpu(md_gpu, 1, 1)
        assert step_li is step_l0

    # Pure steady-state decode clears V2 host step with zero conv metadata builds.
    ib_dec = SimpleNamespace(
        num_reqs=2,
        req_ids=["dec0", "pre0"],
        idx_mapping_np=np.array([0, 2], dtype=np.intp),
        num_computed_tokens_np=np.array([11, 128], dtype=np.int32),
        num_scheduled_tokens=np.array([1, 1], dtype=np.int32),
    )
    ms.preprocess_state(ib_dec, (), SimpleNamespace(kv_cache_groups=[]), torch.zeros(2))
    assert v2c.get_v2_gdn_host_step() is None
    assert len(conv_calls) == 1  # untouched on pure decode

    # Dummy capture (prepare_attn with is_real_step=False) clears any armed host step.
    v2c.set_v2_gdn_host_step({"key": (0, 1, 8)})
    ms._qwen38_in_real_step = False
    ms.prepare_attn(
        SimpleNamespace(num_reqs=2, idx_mapping=torch.tensor([0, 2], dtype=torch.int32)),
        full_mode,
    )
    assert v2c.get_v2_gdn_host_step() is None
    assert q38_pc.is_dummy_capture_step() is True


def test_causal_wy_chunk_meta_from_lens_and_step_shared_slab_guard(monkeypatch):
    """Verify build_varlen_chunk_meta_from_lens, cross-layer step_shared reuse, and T > 32768 slab guard."""
    from invariant_kernel.kernels.gdn import causal_wy_prefill as cwy_prefill
    from invariant_kernel.kernels.gdn.chunk_synced_state import ChunkSyncedGDN

    cu, cidx, co, n_chunks = cwy_prefill.build_varlen_chunk_meta_from_lens(
        [64, 0, 130], torch.device("cpu")
    )
    assert cu.tolist() == [0, 64, 64, 194]
    assert co.tolist() == [0, 1, 1, 4]
    assert cidx.tolist() == [[0, 0], [2, 0], [2, 1], [2, 2]]
    assert n_chunks == 4

    build_calls = []
    orig_build = cwy_prefill.build_varlen_chunk_meta_from_lens

    def _counting_build(lens_host, dev):
        build_calls.append(list(lens_host))
        return orig_build(lens_host, dev)

    varlen_calls = []

    def _fake_varlen(**kwargs):
        varlen_calls.append(kwargs)
        T_loc = kwargs["y"].shape[0]
        return torch.zeros((T_loc, kwargs["Hv"], 4), dtype=torch.bfloat16), None

    monkeypatch.setattr(cwy_prefill, "build_varlen_chunk_meta_from_lens", _counting_build)
    monkeypatch.setattr(cwy_prefill, "causal_wy_prefill_varlen", _fake_varlen)

    def _make_layer():
        st = ChunkSyncedGDN.__new__(ChunkSyncedGDN)
        st.chunk_size = 64
        st.num_k_heads = 2
        st.num_v_heads = 4
        st.head_v_dim = 4
        st.A_log = torch.zeros(4)
        st.dt_bias = torch.zeros(4)
        st.entry_state = torch.zeros(4, 4, 4, 4)
        st.pos = torch.zeros(4, dtype=torch.long)
        st._cwy_state = SimpleNamespace(zero_rows=lambda rows: None)
        st._row_pos = {}
        st._entry_pos = {}
        st._published_pos = {}
        return st

    # Case 1: T = 192 <= 32768 across 36 layers sharing step_shared -> build ONCE, reuse 35x!
    step_shared: dict = {}
    layers_36 = [_make_layer() for _ in range(36)]
    y = torch.zeros((192, 16), dtype=torch.bfloat16)
    a = torch.zeros((192, 4), dtype=torch.bfloat16)
    b = torch.zeros((192, 4), dtype=torch.bfloat16)
    rows_t = torch.tensor([1, 2], dtype=torch.long)
    for ly in layers_36:
        ly._prefill_causal_wy_post_conv(
            y, a, b,
            rows=[1, 2],
            rows_t=rows_t,
            state_rows_t=rows_t,
            qsl=[0, 64, 192],
            pos0=[0, 0],
            lens=[64, 128],
            is_cont=[False, False],
            fresh_rows=[1, 2],
            step_shared=step_shared,
        )
    assert build_calls == [[64, 128]]
    assert len(varlen_calls) == 36
    assert varlen_calls[0]["chunk_indices"] is not None
    assert varlen_calls[0]["chunk_offsets"] is not None
    for call in varlen_calls[1:]:
        assert call["cu_seqlens"] is varlen_calls[0]["cu_seqlens"]
        assert call["chunk_indices"] is varlen_calls[0]["chunk_indices"]
        assert call["chunk_offsets"] is varlen_calls[0]["chunk_offsets"]

    # Case 2: T > 32768 (_DEFAULT_SLAB_L) must pass chunk_indices=None, chunk_offsets=None!
    build_calls.clear()
    varlen_calls.clear()
    slab_shared: dict = {}
    t_big = cwy_prefill._DEFAULT_SLAB_L + 64
    y_big = torch.empty((t_big, 1), dtype=torch.bfloat16)
    a_big = torch.empty((t_big, 4), dtype=torch.bfloat16)
    b_big = torch.empty((t_big, 4), dtype=torch.bfloat16)
    for ly in layers_36[:2]:
        ly._prefill_causal_wy_post_conv(
            y_big, a_big, b_big,
            rows=[1],
            rows_t=torch.tensor([1], dtype=torch.long),
            state_rows_t=torch.tensor([1], dtype=torch.long),
            qsl=[0, t_big],
            pos0=[0],
            lens=[t_big],
            is_cont=[False],
            fresh_rows=[1],
            step_shared=slab_shared,
        )
    assert build_calls == []
    assert varlen_calls[0]["chunk_indices"] is None
    assert varlen_calls[0]["chunk_offsets"] is None
    assert varlen_calls[0]["lens_host"] == [t_big]
    assert varlen_calls[1]["cu_seqlens"] is varlen_calls[0]["cu_seqlens"]


def test_qwen38_model_state_reset_gdn_state_on_wake(monkeypatch):
    """reset_gdn_state_on_wake clears slots/dirty flags/non-arena tensors and respects asleep arenas."""
    from invariant_kernel.kernels.gdn import cs_sleep

    metadata_type, _, _ = _install_fake_qwen38_model_state_runtime(monkeypatch)
    gdn_module_type = type("QwenGatedDeltaNetAttention", (), {})
    layers = []
    metadata = {}
    for index in range(36):
        layer = gdn_module_type()
        layer.prefix = f"layers.{index}.linear_attn"
        layers.append(layer)
        metadata[layer.prefix] = _fake_gdn_metadata(metadata_type, 100 + index)

    class _FakeLayerState:
        def __init__(self, with_arena: bool = False):
            self._flat_arena = torch.ones(16, dtype=torch.uint8) if with_arena else None
            self.conv_state = torch.ones(4, 2, 3, dtype=torch.bfloat16)
            self.entry_state = torch.ones(4, 2, 2, 2, dtype=torch.float32)
            self.ssm_state = self.entry_state
            self._cwy_state = SimpleNamespace(H_pool=torch.ones(4, 2, 2, 2, dtype=torch.bfloat16))
            self.pos = torch.full((4,), 9, dtype=torch.long)
            self.slot2row = torch.full((8,), 3, dtype=torch.long)
            self.last_used = torch.full((4,), 7, dtype=torch.long)
            self._clock = torch.tensor(5, dtype=torch.long)
            self._slot2row = {1: 1}
            self._row2slot = {1: 1}
            self._slot_pending = {1: 1}
            self._entry_pos = {1: 64}
            self._row_pos = {1: 64}
            self._published_pos = {1: 64}
            self._free = [2, 3]
            self._free_set = {2, 3}
            self._driver_managed = True
            self._q38_bound_kv_key = ("bound",)

        def release_slot(self, slot: int) -> None:
            self._slot2row.pop(slot, None)

    layer_states = [_FakeLayerState(with_arena=(i == 0)) for i in range(36)]
    for layer, st in zip(layers, layer_states, strict=True):
        layer._isoexec_gdn = st

    model = SimpleNamespace(modules=lambda: iter(layers))
    state_cls = build_qwen38_invariant_model_state_cls()
    ms = state_cls(model, metadata)
    ms.add_request(0, SimpleNamespace(req_id="req-0", num_computed_tokens=0))
    for st in layer_states:
        st._slot2row = {1: 1}
        st._row2slot = {1: 1}
    ms._qwen38_slots_dirty = False
    ms._qwen38_driver_latched = True

    # Simulate cs_sleep arena still asleep when inner wake hook runs -> must NOT touch _flat_arena.
    monkeypatch.setattr(cs_sleep, "_asleep", True)
    ms.reset_gdn_state_on_wake()
    assert ms._qwen38_slots_by_request == {}
    assert ms._qwen38_request_by_slot == {}
    assert ms._qwen38_slots_dirty is True
    assert ms._qwen38_driver_latched is False
    # Arena layer untouched while asleep, non-arena layers zeroed completely.
    assert torch.all(layer_states[0]._flat_arena == 1)
    assert torch.count_nonzero(layer_states[1].entry_state) == 0
    assert torch.count_nonzero(layer_states[1].conv_state) == 0
    assert torch.count_nonzero(layer_states[1]._cwy_state.H_pool) == 0
    for st in layer_states:
        assert torch.count_nonzero(st.pos) == 0
        assert torch.count_nonzero(st.slot2row) == 0
        assert st._slot2row == {}
        assert st._free == [1, 2, 3]
        assert st._driver_managed is False
        assert st._q38_bound_kv_key is None

    # When awake, _flat_arena is also zeroed cleanly.
    monkeypatch.setattr(cs_sleep, "_asleep", False)
    ms.reset_gdn_state_on_wake()
    assert torch.count_nonzero(layer_states[0]._flat_arena) == 0


def test_qwen38_model_state_exception_cleanup(monkeypatch):
    """preprocess_state/prepare_attn exceptions clear _qwen38_in_real_step, host step, and plans."""
    from invariant_kernel.integrations.vllm import gdn_v2_common as v2c
    from invariant_kernel.integrations.vllm.qwen3_8 import prefix_cache as q38_pc

    metadata_type, full_mode, _ = _install_fake_qwen38_model_state_runtime(monkeypatch)
    base_state_cls = sys.modules["vllm.models.qwen4_exp.nvidia.model_state"].Qwen4ExpModelState
    gdn_module_type = type("QwenGatedDeltaNetAttention", (), {})
    layers = []
    metadata = {}
    for index in range(36):
        layer = gdn_module_type()
        layer.prefix = f"layers.{index}.linear_attn"
        layers.append(layer)
        metadata[layer.prefix] = _fake_gdn_metadata(metadata_type, 100 + index)

    def _boom_preprocess(*_args, **_kwargs):
        raise RuntimeError("injected preprocess failure")

    monkeypatch.setattr(base_state_cls, "preprocess_state", _boom_preprocess)
    model = SimpleNamespace(modules=lambda: iter(layers))
    ms = build_qwen38_invariant_model_state_cls()(model, metadata)
    ms.cache_config = SimpleNamespace(enable_prefix_caching=False)
    ms.add_request(0, SimpleNamespace(req_id="req-0", num_computed_tokens=0))
    input_batch = SimpleNamespace(
        num_reqs=1,
        req_ids=["req-0"],
        idx_mapping=torch.tensor([0], dtype=torch.int32),
        idx_mapping_np=[0],
        num_computed_tokens_np=[0],
        num_scheduled_tokens=[8],
    )
    with pytest.raises(RuntimeError, match="injected preprocess failure"):
        ms.preprocess_state(input_batch, (), SimpleNamespace(), torch.zeros(1))
    assert ms._qwen38_in_real_step is False
    assert v2c.get_v2_gdn_host_step() is None

    q38_pc._PLE_PLANS["layers.0.linear_attn"] = ("stale",)
    v2c.set_v2_gdn_host_step({"key": (0, 1, 8)})
    ms._qwen38_in_real_step = True

    def _boom_prepare_attn(*_args, **_kwargs):
        raise RuntimeError("injected prepare_attn failure")

    monkeypatch.setattr(base_state_cls, "prepare_attn", _boom_prepare_attn)
    with pytest.raises(RuntimeError, match="injected prepare_attn failure"):
        ms.prepare_attn(input_batch, full_mode)
    assert ms._qwen38_in_real_step is False
    assert v2c.get_v2_gdn_host_step() is None
    assert q38_pc._PLE_PLANS == {}


