# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch
from torch import nn

from invariant_kernel.integrations.vllm import contract, plugin, rope_alignment
from invariant_kernel.integrations.vllm.norms import (
    _promote_weight_to_nonpersistent_buffer,
)


ROOT = Path(__file__).parents[2]
VLLM_INTEGRATION = ROOT / "src/invariant_kernel/integrations/vllm"
TEXT_MODEL_PATH = VLLM_INTEGRATION / "gemma4/modeling_text.py"
MM_MODEL_PATH = VLLM_INTEGRATION / "gemma4/modeling.py"
TRITON_BASE_BACKEND_PATH = VLLM_INTEGRATION / "backends/_triton_base.py"
FULL_BACKEND_PATH = VLLM_INTEGRATION / "backends/full.py"
SWA_BACKEND_PATH = VLLM_INTEGRATION / "backends/swa.py"
ATTENTION_CONFIG_PATH = ROOT / "src/invariant_kernel/attention_config.py"
NATIVE_ATTENTION_PROVIDER_PATH = (
    VLLM_INTEGRATION / "gemma4/attention_provider.py"
)
NATIVE_OPERATOR_PROVIDERS_PATH = (
    VLLM_INTEGRATION / "gemma4/operator_providers.py"
)
NATIVE_MM_PROVIDER_PATH = VLLM_INTEGRATION / "gemma4/mm_provider.py"
VLLM_PATCH_PATH = ROOT / "patches/vllm/0001-Add-Gemma4-plugin-compatibility-seams.patch"


def _exact_text_config() -> SimpleNamespace:
    return SimpleNamespace(
        hidden_size=2816,
        intermediate_size=2112,
        moe_intermediate_size=704,
        num_hidden_layers=30,
        num_attention_heads=16,
        num_key_value_heads=8,
        num_global_key_value_heads=2,
        head_dim=256,
        global_head_dim=512,
        num_experts=128,
        top_k_experts=8,
        num_kv_shared_layers=0,
        hidden_size_per_layer_input=0,
        vocab_size=262144,
        sliding_window=1024,
        tie_word_embeddings=True,
        attention_k_eq_v=True,
        attention_bias=False,
        enable_moe_block=True,
        hidden_activation="gelu_pytorch_tanh",
        layer_types=[
            "full_attention" if (index + 1) % 6 == 0 else "sliding_attention"
            for index in range(30)
        ],
    )


def _activate(config: SimpleNamespace, *, invariant_enabled: bool = True) -> None:
    contract.activate_exact_gemma4_candidate(
        config,
        invariant_enabled=invariant_enabled,
        dtype=torch.bfloat16,
        tensor_parallel_size=1,
        quant_config=None,
        kv_sharing_fast_prefill=False,
    )


def test_candidate_activation_requires_invariant_and_exact_config(monkeypatch) -> None:
    monkeypatch.setattr(contract, "_exact_gemma4_candidate_active", False)

    with pytest.raises(RuntimeError, match="VLLM_BATCH_INVARIANT"):
        _activate(_exact_text_config(), invariant_enabled=False)
    assert not contract.is_exact_gemma4_candidate_active()

    invalid = _exact_text_config()
    invalid.hidden_size_per_layer_input = 256
    with pytest.raises(RuntimeError, match="hidden_size_per_layer_input"):
        _activate(invalid)
    assert not contract.is_exact_gemma4_candidate_active()

    _activate(_exact_text_config())
    assert contract.is_exact_gemma4_candidate_active()


def test_gemma4_shallow_tiny_2layer_contract_is_strictly_bounded(monkeypatch) -> None:
    monkeypatch.setattr(contract, "_exact_gemma4_candidate_active", False)

    # Exact 2L (1 sliding + 1 full) shallow-tiny layout activates cleanly.
    tiny_ok = _exact_text_config()
    tiny_ok.num_hidden_layers = 2
    tiny_ok.layer_types = ["sliding_attention", "full_attention"]
    _activate(tiny_ok)
    assert contract.is_exact_gemma4_candidate_active()

    # Wrong 2L layer_types (no global or reversed order) must fail closed.
    for bad_types in (
        ["sliding_attention", "sliding_attention"],
        ["full_attention", "sliding_attention"],
    ):
        monkeypatch.setattr(contract, "_exact_gemma4_candidate_active", False)
        bad_2l = _exact_text_config()
        bad_2l.num_hidden_layers = 2
        bad_2l.layer_types = bad_types
        with pytest.raises(RuntimeError, match="num_hidden_layers=2, expected 30"):
            _activate(bad_2l)
        assert not contract.is_exact_gemma4_candidate_active()

    # Non-2 / non-30 layer counts (e.g. 4L) must fail closed.
    monkeypatch.setattr(contract, "_exact_gemma4_candidate_active", False)
    bad_4l = _exact_text_config()
    bad_4l.num_hidden_layers = 4
    bad_4l.layer_types = ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"]
    with pytest.raises(RuntimeError, match="num_hidden_layers=4, expected 30"):
        _activate(bad_4l)
    assert not contract.is_exact_gemma4_candidate_active()

    # Untied 2L must still fail closed.
    monkeypatch.setattr(contract, "_exact_gemma4_candidate_active", False)
    untied_2l = _exact_text_config()
    untied_2l.num_hidden_layers = 2
    untied_2l.layer_types = ["sliding_attention", "full_attention"]
    untied_2l.tie_word_embeddings = False
    with pytest.raises(RuntimeError, match="tie_word_embeddings=False, expected True"):
        _activate(untied_2l)
    assert not contract.is_exact_gemma4_candidate_active()


@pytest.mark.parametrize(
    "invariant_enabled, expected",
    [
        (False, []),
        (
            True,
            [
                *plugin.MODELS,
                *plugin.QWEN35_MODELS,
                *plugin.GLM5_MODELS,
                *plugin.INKLING2_MODELS,
                *plugin.DEEPSEEK_V41_MODELS,
            ],
        ),
    ],
)
def test_plugin_discovery_does_not_override_default_models(
    monkeypatch,
    invariant_enabled: bool,
    expected: list[str],
) -> None:
    registered: list[str] = []
    rope_registrations: list[bool] = []

    class ModelRegistry:
        @staticmethod
        def register_model(architecture: str, model_class: str) -> None:
            del model_class
            registered.append(architecture)

    fake_vllm = ModuleType("vllm")
    fake_vllm.ModelRegistry = ModelRegistry
    fake_envs = ModuleType("vllm.envs")
    fake_envs.VLLM_BATCH_INVARIANT = invariant_enabled
    fake_vllm.envs = fake_envs
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    monkeypatch.setitem(sys.modules, "vllm.envs", fake_envs)
    monkeypatch.setattr(
        plugin,
        "register_training_aligned_rope",
        lambda: rope_registrations.append(True),
    )

    plugin.register()

    assert registered == expected
    assert rope_registrations == ([True] if invariant_enabled else [])


def test_native_attention_plugin_route_does_not_replace_model_registry(
    monkeypatch,
) -> None:
    registered_models: list[str] = []
    registered_attention: list[bool] = []
    registered_operators: list[bool] = []
    registered_mm: list[bool] = []

    class ModelRegistry:
        @staticmethod
        def register_model(architecture: str, model_class: str) -> None:
            del model_class
            registered_models.append(architecture)

    fake_vllm = ModuleType("vllm")
    fake_vllm.ModelRegistry = ModelRegistry
    fake_envs = ModuleType("vllm.envs")
    fake_envs.VLLM_BATCH_INVARIANT = True
    fake_vllm.envs = fake_envs
    fake_provider = ModuleType(
        "invariant_kernel.integrations.vllm.gemma4.attention_provider"
    )
    fake_provider.register_native_gemma4_attention_provider = (
        lambda: registered_attention.append(True)
    )
    fake_operators = ModuleType(
        "invariant_kernel.integrations.vllm.gemma4.operator_providers"
    )
    fake_operators.register_native_gemma4_operator_providers = (
        lambda: registered_operators.append(True)
    )
    fake_mm = ModuleType(
        "invariant_kernel.integrations.vllm.gemma4.mm_provider"
    )
    fake_mm.register_native_gemma4_mm_provider = (
        lambda: registered_mm.append(True)
    )
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    monkeypatch.setitem(sys.modules, "vllm.envs", fake_envs)
    monkeypatch.setitem(sys.modules, fake_provider.__name__, fake_provider)
    monkeypatch.setitem(sys.modules, fake_operators.__name__, fake_operators)
    monkeypatch.setitem(sys.modules, fake_mm.__name__, fake_mm)
    monkeypatch.setattr(plugin, "register_training_aligned_rope", lambda: None)

    plugin.register(native_model_provider=True)

    assert registered_attention == [True]
    assert registered_operators == [True]
    assert registered_mm == [True]
    assert registered_models == []


def test_native_attention_provider_has_no_forward_wrapper_or_lookup() -> None:
    source = NATIVE_ATTENTION_PROVIDER_PATH.read_text()
    tree = ast.parse(source)
    provider = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef)
        and node.name == "NativeGemma4InvariantAttention"
    )

    assert [
        base.id for base in provider.bases if isinstance(base, ast.Name)
    ] == ["_NativeGemma4Attention", "_InvariantGemma4Attention"]
    forward_assignments = [
        node
        for node in provider.body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "forward"
            for target in node.targets
        )
    ]
    assert len(forward_assignments) == 1
    assert not any(
        isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == "forward"
        for node in provider.body
    )
    assert "vllm_config.lora_config is not None" in source
    assert "register_oot(NativeGemma4InvariantAttention)" in source


def test_native_operator_providers_bind_qualified_forwards_directly() -> None:
    source = NATIVE_OPERATOR_PROVIDERS_PATH.read_text()
    tree = ast.parse(source)
    provider_names = {
        "NativeGemma4InvariantMLP",
        "NativeGemma4InvariantRouter",
        "NativeGemma4InvariantMoE",
        "NativeGemma4InvariantDecoderLayer",
    }
    providers = {
        node.name: node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name in provider_names
    }

    assert set(providers) == provider_names
    for provider in providers.values():
        assert any(
            isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Name) and target.id == "forward"
                for target in node.targets
            )
            for node in provider.body
        )
        assert not any(
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == "forward"
            for node in provider.body
        )
    assert source.count(".register_oot(") == 3


def test_native_attention_vllm_seam_is_construction_and_load_time_only() -> None:
    patch_source = VLLM_PATCH_PATH.read_text()

    assert '@PluggableLayer.register("gemma4_attention")' in patch_source
    assert '@PluggableLayer.register("gemma4_mlp")' in patch_source
    assert '@PluggableLayer.register("gemma4_router")' in patch_source
    assert '@PluggableLayer.register("gemma4_decoder_layer")' in patch_source
    assert (
        '@PluggableLayer.register("gemma4_conditional_generation")'
        in patch_source
    )
    assert "class Gemma4Attention(PluggableLayer):" in patch_source


def test_vllm_compile_cache_seam_deduplicates_only_identical_aot_keys() -> None:
    patch_source = VLLM_PATCH_PATH.read_text()

    assert 'aot_keys = artifact_info.aot_autograd_artifacts' in patch_source
    assert 'len(aot_keys) > 1 and len(set(aot_keys)) == 1' in patch_source
    assert 'artifact_info.aot_autograd_artifacts[:] = aot_keys[:1]' in patch_source


def test_vllm_compile_cache_seam_initializes_libdevice_before_cold_load() -> None:
    patch_source = VLLM_PATCH_PATH.read_text()
    added_lines = [
        line[1:]
        for line in patch_source.splitlines()
        if line.startswith("+") and not line.startswith("+++")
    ]
    added_norm = re.sub(
        r"\s+\)",
        ")",
        re.sub(r"\(\s+", "(", " ".join(" ".join(added_lines).split())),
    )

    config_apply = (
        'set_inductor_config(dict(additional_inductor_config), compile_range)'
    )
    cache_load = (
        'compiled_graph = self.load(graph, example_inputs, graph_index, '
        'compile_range)'
    )
    assert config_apply in added_norm
    assert 'set_functorch_config(' in added_norm
    assert added_norm.index(config_apply) < added_norm.index(cache_load)

    initializer = '_set_triton_libdevice_path_impl()'
    assert initializer in added_norm
    assert added_norm.index(initializer) < added_norm.index(
        cache_load
    )
    assert 'except FXGraphCacheMiss:' in patch_source
    assert 'Ignore stale standalone artifact' in patch_source
    assert 'os.environ["TORCHINDUCTOR_CACHE_DIR"] = inductor_cache' in patch_source
    assert 'os.environ["TRITON_CACHE_DIR"] = triton_cache' in patch_source
    assert 'unrelated models and compiler policies' in patch_source
    assert 'standalone-cache-scope-v2' in patch_source


def test_native_mm_provider_preserves_qualified_mm_metadata_without_wrapper() -> None:
    source = NATIVE_MM_PROVIDER_PATH.read_text()
    tree = ast.parse(source)
    provider = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef)
        and node.name == "NativeGemma4InvariantMultimodal"
    )
    assigned = {
        target.id
        for node in provider.body
        if isinstance(node, ast.Assign)
        for target in node.targets
        if isinstance(target, ast.Name)
    }
    assert assigned == {"_process_image_input", "_process_video_input"}
    assert "_process_video_input = _batched_video_input" in source
    assert "MULTIMODAL_REGISTRY.register_processor" in source
    assert (
        "_NativeGemma4ForConditionalGeneration._processor_factory = "
        "processor_factory"
    ) in source
    assert (
        "self.language_model.lm_head.quant_method = "
        "Gemma4InvariantLMHeadMethod()"
    ) in source
    assert "_native_invariant_forward" not in source
    assert "_clear_mm_prefix_for_full_attn_layers" not in source
    assert not any(
        isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == "forward"
        for node in provider.body
    )


def test_training_aligned_rope_uses_cpu_fp32_integer_construction() -> None:
    base = SimpleNamespace(rotary_dim=256)
    observed = rope_alignment._training_aligned_base_inv_freq(base, 10_000.0)
    expected = 1.0 / (
        10_000.0
        ** (
            torch.arange(0, 256, 2, dtype=torch.int64).to(torch.float32)
            / 256
        )
    )
    assert observed.device.type == "cpu"
    assert observed.dtype is torch.float32
    assert torch.equal(observed, expected)

    proportional = SimpleNamespace(
        rope_angles=64,
        nope_angles=192,
        head_size=512,
    )
    observed = rope_alignment._training_aligned_gemma4_inv_freq(
        proportional, 1_000_000.0
    )
    expected_rotary = 1.0 / (
        1_000_000.0
        ** (
            torch.arange(0, 128, 2, dtype=torch.int64).to(torch.float32)
            / 512
        )
    )
    assert torch.equal(observed[:64], expected_rotary)
    assert torch.equal(observed[64:], torch.zeros(192, dtype=torch.float32))


def test_weightless_norm_identity_is_lifecycle_buffer_not_state() -> None:
    module = nn.Module()
    module.weight = torch.ones(4, dtype=torch.float32)

    _promote_weight_to_nonpersistent_buffer(module)

    assert dict(module.named_parameters()) == {}
    assert dict(module.named_buffers()) == {"weight": module.weight}
    assert module.state_dict() == {}

    module.to(dtype=torch.float64)
    assert module.weight.dtype is torch.float64
    torch.testing.assert_close(module.weight, torch.ones(4, dtype=torch.float64))


def test_provider_inventory_requires_one_global_family() -> None:
    slot = contract.Gemma4BatchInvariantBackendSlot

    missing = contract.get_missing_gemma4_batch_invariant_backends({})
    assert len(missing) == len(set(missing))
    assert slot.ATTENTION_GLOBAL_PAGED in missing
    assert sum(s.value.startswith("attention_global") for s in missing) == 1


def test_missing_backend_diagnostic_has_one_line_per_requirement(monkeypatch) -> None:
    monkeypatch.setattr(contract, "_backend_registrations", {})

    with pytest.raises(RuntimeError) as exc_info:
        contract.require_gemma4_batch_invariant_backends()

    missing_lines = [
        line for line in str(exc_info.value).splitlines() if line.startswith("- ")
    ]
    assert len(missing_lines) == len(
        contract.GEMMA4_BATCH_INVARIANT_BACKEND_REQUIREMENTS
    )
    assert len(missing_lines) == len(set(missing_lines))


def _decoder_operator_graph() -> tuple[str, ...]:
    tree = ast.parse(TEXT_MODEL_PATH.read_text())
    assignment = next(
        node
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name)
            and target.id == "GEMMA4_DECODER_OPERATOR_GRAPH"
            for target in node.targets
        )
    )
    return ast.literal_eval(assignment.value)


def test_exact_operator_graph_has_no_ple_or_optional_moe_slot() -> None:
    graph = _decoder_operator_graph()
    assert "optional_per_layer_input" not in graph
    assert "optional_complete_moe" not in graph
    assert "complete_moe" in graph


def test_rollout_keeps_the_two_qualified_complete_regions() -> None:
    source = TEXT_MODEL_PATH.read_text()
    assert source.count("gemma4_invariant_post_attention_region(") == 1
    # One call is the invariant fast path and one preserves the prior fallback.
    assert source.count("gemma4_invariant_moe_tail(") == 2
    assert "gemma4_invariant_rms_norm_residual" not in source
    assert "gemma4_invariant_grouped_" not in source
    assert "BATCH_INVARIANT_GEMMA4_FUSED" not in source
    assert "BATCH_INVARIANT_GEMMA4_GROUPED" not in source
    assert "the exact fused MoE tail does not cover the PLE execution path" in source
    assert "apply_gemma4_rms_norm(self.input_layernorm, residual)" in source
    assert "self.pre_feedforward_layernorm, hidden_states" in source


def test_complete_moe_uses_native_tiles_with_exact_pointwise_execution() -> None:
    operators_source = (VLLM_INTEGRATION / "operators.py").read_text()

    assert 'op_name="gemma4_invariant_post_attention_region"' in operators_source
    assert "gemma4_26b_a4b_post_attention_region_forward" in operators_source
    assert "_gemma4_native_style_moe_config" in operators_source
    assert "gemma4_26b_a4b_complete_expert_forward_native_tiled" in operators_source
    assert "fused_experts(" not in operators_source
    assert "gemma4_26b_a4b_complete_expert_forward_prepared" not in (
        operators_source
    )


def test_route_telemetry_does_not_specialize_compiled_dynamic_shapes() -> None:
    operators_source = (VLLM_INTEGRATION / "operators.py").read_text()

    # Constructing these keys while Dynamo is tracing turns the symbolic token
    # count into a Python string and specializes the otherwise dynamic graph.
    # Keep both the key construction and the diagnostic state mutation outside
    # compiled regions.
    assert operators_source.count("if not torch.compiler.is_compiling():") >= 6
    assert """if not torch.compiler.is_compiling():
        key = (
            "complete_moe_native_tiled_exact_pointwise:""" in operators_source
    assert """if not torch.compiler.is_compiling():
        rows = attention_output.numel() // attention_output.shape[-1]
        key = f"post_attention_region:m{rows}""" in operators_source


def test_invariant_norm_and_rope_are_compile_visible_operator_boundaries() -> None:
    model_source = TEXT_MODEL_PATH.read_text()
    operators_source = (VLLM_INTEGRATION / "operators.py").read_text()

    assert 'op_name="gemma4_invariant_rms_norm"' in operators_source
    assert 'op_name="gemma4_invariant_rope"' in operators_source
    assert "gemma4_invariant_rope(" in model_source
    assert "from invariant_kernel.kernels import gemma4_rope_forward" not in (
        model_source
    )


def test_plugin_models_use_local_weightless_norm_and_fail_closed_activation() -> None:
    text_source = TEXT_MODEL_PATH.read_text()
    mm_source = MM_MODEL_PATH.read_text()

    assert text_source.count("make_gemma4_weightless_rms_norm(") == 2
    assert mm_source.count("make_gemma4_weightless_rms_norm(") == 1
    assert "has_weight=False" not in text_source
    assert "has_weight=False" not in mm_source
    assert "activate_exact_gemma4_candidate(" in text_source
    assert "activate_exact_gemma4_candidate(" in mm_source
    assert "partial_rotary_factor per layer type (0.25 for full" in text_source


def test_global_backend_uses_default_fa4_provider_id() -> None:
    source = FULL_BACKEND_PATH.read_text()
    assert 'f"invariant_kernel.gemma4.fa4_r{GEMMA4_FULL_ATTENTION_REGION_SIZE}_paged"' in source
    assert "preflight_batch_invariant_global_paged_backend" in source


def test_fa4_full_and_swa_backends_keep_supports_mm_prefix_and_strip_mm_ranges() -> None:
    for backend_path, backend_cls_name, builder_cls_name in (
        (FULL_BACKEND_PATH, "BatchInvariantAttentionBackend", "BatchInvariantAttentionMetadataBuilder"),
        (SWA_BACKEND_PATH, "BatchInvariantSwaBackend", "BatchInvariantSwaMetadataBuilder"),
    ):
        backend_source = backend_path.read_text()
        assert "mm_prefix_range_tensor" not in backend_source.replace(
            "# mm_prefix_range_tensor while leaving the shared object intact.", ""
        )
        assert "common_attn_metadata = common_attn_metadata.replace(" in backend_source
        assert "mm_req_doc_ranges=None" in backend_source

        tree = ast.parse(backend_source)
        backend_cls = next(
            node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == backend_cls_name
        )
        supports_mm = next(
            node
            for node in backend_cls.body
            if isinstance(node, ast.FunctionDef) and node.name == "supports_mm_prefix"
        )
        ret = next(node for node in supports_mm.body if isinstance(node, ast.Return))
        assert isinstance(ret.value, ast.Constant) and ret.value.value is True

        builder_cls = next(
            node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == builder_cls_name
        )
        build_fn = next(
            node for node in builder_cls.body if isinstance(node, ast.FunctionDef) and node.name == "build"
        )
        # Verify build() calls common_attn_metadata.replace(mm_req_doc_ranges=None) before super().build(...)
        build_src = ast.unparse(build_fn)
        assert (
            build_src.index("common_attn_metadata.replace(mm_req_doc_ranges=None)")
            < build_src.index("super().build(")
        )

    full_source = FULL_BACKEND_PATH.read_text()
    assert "attn_metadata.fa4_frontend.run" in full_source
    assert "'fa4_decode_calls'" in full_source
    assert "'fa4_prefill_calls'" in full_source
    assert "mm_prefix_clamp_sliding_window: bool = True" in MM_MODEL_PATH.read_text()


def test_full_routes_share_one_top_level_region_knob_defaulting_to_r512() -> None:
    paged_source = (VLLM_INTEGRATION / "backends/gemma4_fa4.py").read_text()
    contiguous_source = (
        ROOT / "src/invariant_kernel/integrations/transformers/gemma4/attention_fa4.py"
    ).read_text()
    hf_source = (
        ROOT
        / "src/invariant_kernel/integrations/transformers/gemma4/invariant_attention.py"
    ).read_text()

    config_source = ATTENTION_CONFIG_PATH.read_text()

    assert "GEMMA4_FULL_ATTENTION_REGION_SIZE = 512" in config_source
    assert "GEMMA4_FULL_ATTENTION_REGION_SIZE_ENV" not in config_source
    assert "os.environ" not in config_source
    assert "resolved not in (256, 512)" in config_source
    assert "GEMMA4_FULL_ATTENTION_REGION_SIZE" in paged_source
    assert "GEMMA4_FULL_ATTENTION_REGION_SIZE" in contiguous_source
    assert "gemma4_fa4_contiguous_forward" in hf_source
    assert "gemma4_global_r512_prefill_forward" not in hf_source
    assert "Config(region_size=GEMMA4_FULL_ATTENTION_REGION_SIZE)" in paged_source
    assert "Config(region_size=GEMMA4_FULL_ATTENTION_REGION_SIZE)" in contiguous_source


def test_paged_full_workspace_has_no_static_capacity_guard() -> None:
    backend_source = FULL_BACKEND_PATH.read_text()

    assert "VLLM_GEMMA4_INVARIANT_MAX_Q_REGION_TOKENS" not in backend_source
    assert "workspace contract exceeded" not in backend_source
    assert "gemma4_full_paged_workspace_capacity" not in backend_source


def test_vllm_backends_use_packed_kv_content_views() -> None:
    base_source = TRITON_BASE_BACKEND_PATH.read_text()
    assert "kv_cache.unbind(1)" not in base_source
    assert "kv_cache.transpose(1, 2).split(" in base_source
    assert "head_size, dim=-1" in base_source
    for path in (FULL_BACKEND_PATH, SWA_BACKEND_PATH):
        source = path.read_text()
        assert "kv_cache.unbind(1)" not in source
        assert "BatchInvariantTritonImpl" in source
        assert "split_nhd_kv_cache(kv_cache, self.head_size)" in source


def test_attention_backends_use_public_vllm_custom_extension_marker() -> None:
    base_source = TRITON_BASE_BACKEND_PATH.read_text()
    assert 'return "CUSTOM"' in base_source
    assert 'return "INVARIANT_GEMMA4_' not in base_source
    for path in (FULL_BACKEND_PATH, SWA_BACKEND_PATH):
        source = path.read_text()
        assert "BatchInvariantTritonBackend" in source
        assert 'return "INVARIANT_GEMMA4_' not in source


def test_vllm_general_plugin_entrypoints_import_cleanly() -> None:
    import importlib
    import tomllib

    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    plugins = pyproject["project"]["entry-points"]["vllm.general_plugins"]
    assert plugins == {
        "invariant_kernel": "invariant_kernel.integrations.vllm.plugin:register",
        "invariant_kernel_qwen38": "invariant_kernel.integrations.vllm.qwen3_8.tp:register",
        "invariant_kernel_qwen38_gdn": "invariant_kernel.integrations.vllm.qwen3_8.gdn:register",
        "invariant_kernel_qwen38_moe": "invariant_kernel.integrations.vllm.qwen3_8.moe:register",
        "invariant_kernel_qwen38_qsa": "invariant_kernel.integrations.vllm.qwen3_8.qsa:register",
    }
    for name, target in plugins.items():
        mod_path, attr = target.split(":", 1)
        mod = importlib.import_module(mod_path)
        fn = getattr(mod, attr)
        assert callable(fn), f"vllm.general_plugins entry point {name!r} ({target}) is not callable"

    vllm_dir = ROOT / "src" / "invariant_kernel" / "integrations" / "vllm"
    for retired in ("qwen38_tp", "qwen38_gdn", "qwen38_moe", "qwen38_qsa"):
        assert not (vllm_dir / f"{retired}.py").exists(), f"retired shim {retired}.py must remain deleted"
