# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

from __future__ import annotations

import types
import json

import pytest

from invariant_kernel.integrations.vllm.compilation import (
    _GLM5_PIECEWISE_SPLITTING_OPS,
    _align_emulated_precision_libdevice,
    _install_aot_cache_miss_artifact_rollback,
    _install_fx_graph_cache_extern_libs_filter,
    gemma4_invariant_compilation_config,
    glm5_invariant_compilation_config,
    install_breakable_cudagraph_guard,
    install_gemma4_inductor_compatibility,
    qwen35_invariant_compilation_config,
    qwen38_invariant_compilation_config,
)


def test_qwen35_moe_fusion_hook_is_serializable_and_resolves_pinned_api():
    config = qwen35_invariant_compilation_config({})
    encoded = json.loads(json.dumps(config))
    name = encoded["inductor_passes"]["post_grad_custom_post_pass"]
    module, function = name.rsplit(".", 1)
    # Mirror the pinned vLLM resolver (which returns the root module).
    resolved = __import__(module).__dict__[function]
    from invariant_kernel.integrations.vllm.qwen3_5.moe_fusion import (
        fuse_qwen35_moe_add_norm,
    )
    assert resolved is fuse_qwen35_moe_add_norm


def test_qwen35_moe_fusion_preserves_an_explicit_custom_pass():
    hook = "post_grad_custom_post_pass"
    config = qwen35_invariant_compilation_config({
        "inductor_passes": {hook: "caller.custom_pass"},
    })
    assert config["inductor_passes"][hook] == "caller.custom_pass"


@pytest.mark.parametrize("graph_mode", ["FULL_AND_PIECEWISE", "FULL_DECODE_ONLY", "PIECEWISE"])
def test_qwen38_compilation_policy_accepts_qualified_graph_modes(graph_mode) -> None:
    config = qwen38_invariant_compilation_config({}, cudagraph_mode=graph_mode)
    assert config["mode"] == 3
    assert config["cudagraph_mode"] == graph_mode


def test_qwen38_compilation_policy_rejects_disabled_graphs() -> None:
    with pytest.raises(RuntimeError, match="FULL_AND_PIECEWISE"):
        qwen38_invariant_compilation_config({}, cudagraph_mode="NONE")


def test_gemma4_compilation_policy_preserves_unrelated_inductor_options() -> None:
    config = gemma4_invariant_compilation_config({
        "backend": "inductor",
        "custom_ops": ("all",),
        "inductor_compile_config": {"combo_kernels": True},
    })

    assert config["custom_ops"] == ["all"]
    assert config["inductor_compile_config"] == {
        "combo_kernels": True,
        "fallback_by_default": False,
        "emulate_precision_casts": True,
        "eager_numerics.division_rounding": True,
    }


def test_gemma4_compilation_policy_retains_piecewise_gate_control() -> None:
    config = gemma4_invariant_compilation_config({}, cudagraph_mode="PIECEWISE")

    assert config["cudagraph_mode"] == "PIECEWISE"


def test_gemma4_inductor_compatibility_falls_back_only_functional_triton_hop(
    monkeypatch,
) -> None:
    import torch
    import torch._inductor.graph as inductor_graph
    import torch._inductor.utils as inductor_utils

    original_graph = inductor_graph.should_fallback_by_default
    original_utils = inductor_utils.should_fallback_by_default
    ordinary_target = object()
    ordinary_node = types.SimpleNamespace(target=ordinary_target)
    hop_node = types.SimpleNamespace(
        target=torch.ops.higher_order.triton_kernel_wrapper_functional
    )
    calls = []

    def base_decision(node):
        calls.append(node.target)
        return node.target is ordinary_target

    monkeypatch.setattr(inductor_graph, "should_fallback_by_default", base_decision)
    monkeypatch.setattr(inductor_utils, "should_fallback_by_default", base_decision)
    try:
        first = install_gemma4_inductor_compatibility()
        decision = inductor_graph.should_fallback_by_default
        assert first["installed"] is True
        assert decision(hop_node) is True
        assert calls == []
        assert decision(ordinary_node) is True
        assert calls == [ordinary_target]

        second = install_gemma4_inductor_compatibility()
        assert second == first
        assert inductor_graph.should_fallback_by_default is decision
        assert inductor_utils.should_fallback_by_default is decision
    finally:
        monkeypatch.setattr(
            inductor_graph, "should_fallback_by_default", original_graph
        )
        monkeypatch.setattr(
            inductor_utils, "should_fallback_by_default", original_utils
        )


def test_qwen35_compilation_policy_allows_piecewise_control() -> None:
    config = qwen35_invariant_compilation_config({}, cudagraph_mode="PIECEWISE")

    assert config["cudagraph_mode"] == "PIECEWISE"


def test_qwen35_compilation_policy_preserves_and_completes_split_boundaries() -> None:
    config = qwen35_invariant_compilation_config({
        "splitting_ops": ["third_party::stateful_op"],
    })

    assert config["splitting_ops"][0] == "third_party::stateful_op"
    assert "vllm::qwen_gdn_attention_core" in config["splitting_ops"]
    assert "vllm::unified_kv_cache_update" in config["splitting_ops"]
    assert "vllm::qwen35_gated_attention_core" in config["splitting_ops"]


@pytest.mark.parametrize(
    "policy_fn",
    [
        qwen35_invariant_compilation_config,
        qwen38_invariant_compilation_config,
        glm5_invariant_compilation_config,
    ],
    ids=["qwen35", "qwen38", "glm5"],
)
def test_qwen_compilation_policies_set_inductor_precision_and_split_defaults(policy_fn) -> None:
    config = policy_fn({})
    assert config["custom_ops"] == ["all"]
    inductor_cfg = config["inductor_compile_config"]
    assert inductor_cfg["fallback_by_default"] is False
    assert inductor_cfg["emulate_precision_casts"] is True
    assert inductor_cfg["eager_numerics.division_rounding"] is True

    q38_cfg = qwen38_invariant_compilation_config({"cudagraph_capture_sizes": [1, 2, 4]})
    assert q38_cfg["cudagraph_capture_sizes"] == [1, 2, 4]
    assert "vllm::qwen_gdn_attention_core" in q38_cfg["splitting_ops"]


def test_glm5_compilation_policy_enforces_full_and_piecewise_and_trimmed_ops() -> None:
    cfg = glm5_invariant_compilation_config(
        {
            "cudagraph_capture_sizes": [1, 2, 4],
            "splitting_ops": ["custom::glm5_op"],
        }
    )
    assert cfg["mode"] == 3
    assert cfg["backend"] == "inductor"
    assert cfg["custom_ops"] == ["all"]
    assert cfg["cudagraph_mode"] == "FULL_AND_PIECEWISE"
    assert cfg["cudagraph_capture_sizes"] == [1, 2, 4]
    assert cfg["splitting_ops"][0] == "custom::glm5_op"
    assert "vllm::glm5_invariant_indexer" in cfg["splitting_ops"]
    assert "vllm::glm5_invariant_sparse_mla" in cfg["splitting_ops"]
    assert "vllm::unified_kv_cache_update" in cfg["splitting_ops"]
    assert "vllm::unified_mla_kv_cache_update" in cfg["splitting_ops"]

    # _GLM5_PIECEWISE_SPLITTING_OPS must not hardcode unrelated Mamba/GDN/ROCm/DeepSeek-v4 ops.
    for unrelated in (
        "vllm::mamba_mixer2",
        "vllm::mamba_mixer",
        "vllm::short_conv",
        "vllm::linear_attention",
        "vllm::qwen_gdn_attention_core",
        "vllm::rocm_aiter_sparse_attn_indexer",
        "vllm::deepseek_v4_attention",
    ):
        assert unrelated not in _GLM5_PIECEWISE_SPLITTING_OPS


@pytest.mark.parametrize("graph_mode", ["FULL_DECODE_ONLY", "PIECEWISE", "NONE"])
def test_glm5_compilation_policy_rejects_non_full_and_piecewise_modes(graph_mode: str) -> None:
    with pytest.raises(RuntimeError, match="FULL_AND_PIECEWISE"):
        glm5_invariant_compilation_config({}, cudagraph_mode=graph_mode)


def test_install_breakable_cudagraph_guard_chains_and_is_idempotent(monkeypatch) -> None:
    from vllm.config.vllm import VllmConfig

    base_calls: list[str] = []

    def _base_default(self) -> bool:
        base_calls.append(f"default:{self.tag}")
        return True

    def _base_bi(self) -> bool:
        base_calls.append(f"bi:{self.tag}")
        return True

    monkeypatch.setattr(VllmConfig, "_uses_breakable_cudagraph_by_default", _base_default)
    monkeypatch.setattr(
        VllmConfig, "_uses_breakable_cudagraph_for_batch_invariance", _base_bi
    )

    assert install_breakable_cudagraph_guard(
        lambda cfg: cfg.tag == "model_a",
        guard_marker="_test_guard_a",
    )
    assert install_breakable_cudagraph_guard(
        lambda cfg: cfg.tag == "model_b",
        guard_marker="_test_guard_b",
    )
    wrapped_default = VllmConfig._uses_breakable_cudagraph_by_default
    wrapped_bi = VllmConfig._uses_breakable_cudagraph_for_batch_invariance

    # Re-installing either guard must be a strict no-op (no double wrapping).
    assert install_breakable_cudagraph_guard(
        lambda cfg: cfg.tag == "model_a",
        guard_marker="_test_guard_a",
    )
    assert install_breakable_cudagraph_guard(
        lambda cfg: cfg.tag == "model_b",
        guard_marker="_test_guard_b",
    )
    assert VllmConfig._uses_breakable_cudagraph_by_default is wrapped_default
    assert VllmConfig._uses_breakable_cudagraph_for_batch_invariance is wrapped_bi

    assert VllmConfig._uses_breakable_cudagraph_by_default(types.SimpleNamespace(tag="model_a")) is False
    assert VllmConfig._uses_breakable_cudagraph_for_batch_invariance(types.SimpleNamespace(tag="model_b")) is False
    assert VllmConfig._uses_breakable_cudagraph_by_default(types.SimpleNamespace(tag="other")) is True
    assert VllmConfig._uses_breakable_cudagraph_for_batch_invariance(types.SimpleNamespace(tag="other")) is True
    assert base_calls == ["default:other", "bi:other"]


@pytest.mark.parametrize("graph_mode", ["FULL_DECODE_ONLY", "NONE"])
def test_qwen35_compilation_policy_rejects_retired_graph_ablations(graph_mode) -> None:
    with pytest.raises(RuntimeError):
        qwen35_invariant_compilation_config({}, cudagraph_mode=graph_mode)


@pytest.mark.parametrize(
    "policy_fn",
    [
        gemma4_invariant_compilation_config,
        qwen35_invariant_compilation_config,
        qwen38_invariant_compilation_config,
        glm5_invariant_compilation_config,
    ],
    ids=["gemma4", "qwen35", "qwen38", "glm5"],
)
def test_qwen_compilation_cannot_disable_inductor(policy_fn) -> None:
    assert policy_fn({})["mode"] == 3
    with pytest.raises(RuntimeError, match="mode=3"):
        policy_fn({"mode": 0})


@pytest.mark.parametrize(
    "policy_fn",
    [
        gemma4_invariant_compilation_config,
        qwen35_invariant_compilation_config,
        qwen38_invariant_compilation_config,
        glm5_invariant_compilation_config,
    ],
    ids=["gemma4", "qwen35", "qwen38", "glm5"],
)
@pytest.mark.parametrize(
    "requested",
    [
        {"backend": "eager"},
        {"custom_ops": ["none"]},
        {"inductor_compile_config": {"fallback_by_default": True}},
        {"inductor_compile_config": {"emulate_precision_casts": False}},
        {
            "inductor_compile_config": {
                "eager_numerics.division_rounding": False
            }
        },
    ],
)
def test_compilation_policy_rejects_conflicting_settings(policy_fn, requested) -> None:
    with pytest.raises(RuntimeError):
        policy_fn(requested)


def test_align_emulated_precision_libdevice_noop_without_cuda(monkeypatch) -> None:
    import torch
    import torch._inductor.runtime.compile_tasks as compile_tasks

    called: list[bool] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        compile_tasks,
        "_set_triton_libdevice_path_impl",
        lambda: called.append(True),
    )

    _align_emulated_precision_libdevice()
    assert called == []


def test_align_emulated_precision_libdevice_sets_triton_libdevice_path_for_warm_cache(
    monkeypatch,
    tmp_path,
) -> None:
    import os
    import torch
    import torch.utils.cpp_extension as cpp_ext
    import triton

    fake_bc = tmp_path / "nvvm" / "libdevice" / "libdevice.10.bc"
    fake_bc.parent.mkdir(parents=True, exist_ok=True)
    fake_bc.write_bytes(b"BC\xc0\xde")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.version, "cuda", "13.0")
    monkeypatch.setattr(cpp_ext, "CUDA_HOME", str(tmp_path))
    monkeypatch.delenv("TRITON_LIBDEVICE_PATH", raising=False)
    monkeypatch.setattr(triton.knobs.nvidia, "libdevice_path", None)

    _align_emulated_precision_libdevice()

    assert triton.knobs.nvidia.libdevice_path == str(fake_bc)
    assert os.environ.get("TRITON_LIBDEVICE_PATH") == str(fake_bc)


def test_align_emulated_precision_libdevice_swallows_helper_error_and_runs_from_compat(
    monkeypatch,
) -> None:
    import torch
    import torch._inductor.runtime.compile_tasks as compile_tasks
    from invariant_kernel.integrations.vllm import compilation

    def _boom() -> None:
        raise RuntimeError("missing helper")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(compile_tasks, "_set_triton_libdevice_path_impl", _boom)
    _align_emulated_precision_libdevice()

    seen: list[bool] = []
    monkeypatch.setattr(
        compilation,
        "_align_emulated_precision_libdevice",
        lambda: seen.append(True),
    )
    install_gemma4_inductor_compatibility()
    assert seen == [True]


def test_fx_graph_cache_extern_libs_filter_skips_mismatched_entries_and_is_idempotent(
    monkeypatch,
) -> None:
    from torch._functorch._aot_autograd.autograd_cache import AOTAutogradCache
    from torch._inductor.codecache import FxGraphCache, GuardedCache
    from invariant_kernel.integrations.vllm import compilation

    stale_entry = types.SimpleNamespace(extern_libs_key="libdevice-stale", tag="stale")
    valid_entry = types.SimpleNamespace(extern_libs_key="libdevice-current", tag="valid")
    unkeyed_entry = types.SimpleNamespace(extern_libs_key=None, tag="unkeyed")

    @classmethod
    def fake_base_iterate(cls, local, remote_cache, key):
        del cls, local, remote_cache, key
        yield stale_entry, b"stale", True
        yield valid_entry, b"valid", True
        yield unkeyed_entry, b"unkeyed", True

    orig_fx_desc = FxGraphCache.__dict__.get("iterate_over_candidates")
    orig_base_desc = GuardedCache.__dict__.get("iterate_over_candidates")
    orig_aot_iter = AOTAutogradCache.iterate_over_candidates
    monkeypatch.setattr(GuardedCache, "iterate_over_candidates", fake_base_iterate)
    if "iterate_over_candidates" in FxGraphCache.__dict__:
        delattr(FxGraphCache, "iterate_over_candidates")
    monkeypatch.setattr(
        compilation,
        "_current_triton_extern_libs_key",
        lambda: "libdevice-current",
    )
    try:
        _install_fx_graph_cache_extern_libs_filter()
        installed_desc = FxGraphCache.__dict__["iterate_over_candidates"]
        _install_fx_graph_cache_extern_libs_filter()
        assert FxGraphCache.__dict__["iterate_over_candidates"] is installed_desc

        yielded = list(FxGraphCache.iterate_over_candidates(True, None, "k1"))
        assert [c.tag for c, _, _ in yielded] == ["valid", "unkeyed"]
        # GuardedCache/AOTAutogradCache remain untouched by the FxGraphCache override.
        assert AOTAutogradCache.__dict__.get("iterate_over_candidates") is None
        assert AOTAutogradCache.iterate_over_candidates.__func__ is fake_base_iterate.__func__
    finally:
        if orig_fx_desc is None:
            if "iterate_over_candidates" in FxGraphCache.__dict__:
                delattr(FxGraphCache, "iterate_over_candidates")
        else:
            setattr(FxGraphCache, "iterate_over_candidates", orig_fx_desc)
        setattr(GuardedCache, "iterate_over_candidates", orig_base_desc)
        assert AOTAutogradCache.iterate_over_candidates == orig_aot_iter


def test_aot_cache_miss_artifact_rollback_clears_leaked_entries_and_preserves_hits(
    monkeypatch,
) -> None:
    import torch
    from torch._functorch._aot_autograd.autograd_cache import (
        AOTAutogradCache,
        AOTAutogradCacheArtifact,
    )
    from torch.compiler._cache import CacheArtifactManager, CacheArtifactRecorder

    orig_try_load = AOTAutogradCache.__dict__["try_load"]

    def fake_try_load(mod, args, aot_config, *rest, **kwargs):
        del args, rest, kwargs
        CacheArtifactRecorder(AOTAutogradCacheArtifact.type(), "k_shared").record(b"stale-bytes")
        if mod == "miss":
            return None, aot_config
        if mod == "error":
            raise RuntimeError("boom")
        return (lambda *a: a), aot_config

    monkeypatch.setattr(AOTAutogradCache, "try_load", staticmethod(fake_try_load))
    try:
        _install_aot_cache_miss_artifact_rollback()
        installed_desc = AOTAutogradCache.__dict__["try_load"]
        _install_aot_cache_miss_artifact_rollback()
        assert AOTAutogradCache.__dict__["try_load"] is installed_desc

        # 1. Miss (e.g. FXGraphCacheMiss after _lookup recorded stale bytes): rolls back stale entry
        # so the fresh save yields len(aot_autograd_artifacts) == 1.
        with CacheArtifactManager.with_fresh_cache():
            fn, _ = AOTAutogradCache.try_load("miss", [], "cfg")
            assert fn is None
            CacheArtifactRecorder(AOTAutogradCacheArtifact.type(), "k_shared").record(b"fresh-bytes")
            saved = torch.compiler.save_cache_artifacts()
            assert saved is not None
            _, cache_info = saved
            assert cache_info.aot_autograd_artifacts == ["k_shared"]

        # 2. Exception during try_load also rolls back leaked entries.
        with CacheArtifactManager.with_fresh_cache():
            with pytest.raises(RuntimeError, match="boom"):
                AOTAutogradCache.try_load("error", [], "cfg")
            assert torch.compiler.save_cache_artifacts() is None

        # 3. Genuine cache hit preserves the recorded artifact.
        with CacheArtifactManager.with_fresh_cache():
            fn, _ = AOTAutogradCache.try_load("hit", [], "cfg")
            assert callable(fn)
            saved = torch.compiler.save_cache_artifacts()
            assert saved is not None
            _, cache_info = saved
            assert cache_info.aot_autograd_artifacts == ["k_shared"]
    finally:
        AOTAutogradCache.try_load = orig_try_load


@pytest.mark.parametrize(
    "model_id",
    [
        "Qwen/Qwen3.5-35B-A3B",
        "google/gemma-4-26B-A4B-it",
        "Qwen/Qwen3.8-Flash-Next",
        "Qwen/Qwen4-35B-A3B",
        "zai-org/GLM-5.3-BF16",
    ],
)
@pytest.mark.parametrize(
    "bad_eager",
    [True, 1, "true", "1", "false", 0, None, [1]],
)
def test_r2_p1_11_vllm_engine_kwargs_rejects_non_bool_and_truthy_enforce_eager(
    model_id: str,
    bad_eager: object,
) -> None:
    """R2-P1-11: vllm_engine_kwargs allows only boolean False for enforce_eager (blocking 1/'true'/etc.)."""
    from invariant_kernel.vllm import vllm_engine_kwargs, vllm_serve_args

    with pytest.raises(ValueError, match="enforce_eager"):
        vllm_engine_kwargs(model_id, configure_env=False, enforce_eager=bad_eager)

    ok_kw = vllm_engine_kwargs(model_id, configure_env=False, enforce_eager=False)
    assert ok_kw["enforce_eager"] is False
    assert ok_kw["compilation_config"]["mode"] == 3

    for bad_flag in ("--enforce-eager", "--enforce-eager=1", "--enforce_eager"):
        with pytest.raises(ValueError, match="--enforce-eager"):
            vllm_serve_args(model_id, extra_argv=[bad_flag])


def test_r2_p1_11_gemma4_rejects_non_bool_truthy_enable_chunked_prefill() -> None:
    """R2-P1-11 companion: Gemma 4 rejects non-boolean / truthy enable_chunked_prefill overrides."""
    from invariant_kernel.vllm import vllm_engine_kwargs

    for bad_chunked in (True, 1, "true", 0):
        with pytest.raises(ValueError, match="enable_chunked_prefill"):
            vllm_engine_kwargs(
                "google/gemma-4-26B-A4B-it",
                configure_env=False,
                enable_chunked_prefill=bad_chunked,
            )
    ok_kw = vllm_engine_kwargs(
        "google/gemma-4-26B-A4B-it",
        configure_env=False,
        enable_chunked_prefill=False,
    )
    assert ok_kw["enable_chunked_prefill"] is False
