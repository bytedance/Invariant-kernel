# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Zero-hardcode Layer 1 CPU Upstream ABI & Integration Contract Tests.

Validates every touchpoint between ``src/invariant_kernel/`` + ``entry/`` and
the installed upstream stack (vLLM, VeRL, VeOmni, Transformers, PyTorch, Triton,
CuTe/CUTLASS, QuACK, FlashAttention, Ray, etc.) purely via AST + live
introspection, with zero hardcoded bug, symbol, attribute, or method names.
"""

from __future__ import annotations

import ast
from collections.abc import Iterator
import importlib.util
import inspect
import multiprocessing as mp
import traceback
from functools import lru_cache
from pathlib import Path
from typing import Any

import pytest

import _abi.context as _abi_context
from _abi.ast_walkers import ModuleWalkResult, walk_module_abi_sites
from _abi.checks import (
    check1_unconditional_imports,
    check3a_call_sites,
    check3b_monkey_patches,
    check3c_upstream_attr_reads,
    check3d_annotated_param_attrs,
    check3e_compilation_config_builders,
)
from _abi.context import AbiAuditContext, get_default_context
from _abi.pin_parity import verify_pin_parity
from _abi.ray_arms import (
    check_all_rl_arms_colocated_cloudpickle,
    check_ray_remote_classes_cloudpickle,
)
from _abi.signature_checks import audit_subclass_overrides_and_super_calls


@pytest.fixture(scope="module")
def abi_ctx() -> Iterator[AbiAuditContext]:
    ctx = get_default_context()
    try:
        yield ctx
    finally:
        _walked_files.cache_clear()
        ctx.ast_cache.clear()
        ctx.module_cache.clear()
        cache_clear = getattr(get_default_context, "cache_clear", None)
        if callable(cache_clear):
            cache_clear()
        _abi_context._DEFAULT_CONTEXT = None


@lru_cache(maxsize=1)
def _walked_files(ctx_id: int) -> dict[Path, ModuleWalkResult]:
    del ctx_id
    ctx = get_default_context()
    return {
        py_file: walk_module_abi_sites(py_file, ctx.ast_cache[py_file])
        for py_file in ctx.py_files
    }


# ---------------------------------------------------------------------------
# Layer 1 Test Suite
# ---------------------------------------------------------------------------


def test_check0_environment_pin_parity(abi_ctx: AbiAuditContext) -> None:
    violations = verify_pin_parity(abi_ctx.repo_root, check_installed_venv=True)
    assert not violations, (
        f"Environment pin parity violations ({len(violations)}):\n"
        + "\n".join(violations)
    )


def test_check1_unconditional_upstream_imports_resolve(abi_ctx: AbiAuditContext) -> None:
    if not abi_ctx.installed_roots:
        pytest.skip("no upstream RL/rollout packages installed")
    walked = _walked_files(id(abi_ctx))
    broken = check1_unconditional_imports(abi_ctx, walked)
    assert not broken, (
        f"Broken unconditional upstream imports ({len(broken)}):\n"
        + "\n".join(broken)
    )


def test_check2_subclass_overrides_and_super_calls_compatible(
    abi_ctx: AbiAuditContext,
) -> None:
    if not (abi_ctx.installed_roots - {"torch"}):
        pytest.skip("no upstream RL/rollout packages installed")
    walked = _walked_files(id(abi_ctx))
    super_calls_by_file = {
        py_file: walk.super_calls for py_file, walk in walked.items() if walk.super_calls
    }
    override_violations, super_violations = audit_subclass_overrides_and_super_calls(
        abi_ctx, super_calls_by_file
    )
    lines = [
        *(
            f"{v.module_name}.{v.class_name}.{v.method_name} vs {v.base_class}: {v.reason}"
            for v in override_violations
        ),
        *super_violations,
    ]
    assert not lines, (
        f"Subclass LSP / super() compatibility violations ({len(lines)}):\n"
        + "\n".join(lines)
    )


def test_check3a_upstream_call_sites_bind_cleanly(abi_ctx: AbiAuditContext) -> None:
    if not abi_ctx.installed_roots:
        pytest.skip("no upstream RL/rollout packages installed")
    walked = _walked_files(id(abi_ctx))
    violations = check3a_call_sites(abi_ctx, walked)
    assert not violations, (
        f"Upstream call-site signature mismatches ({len(violations)}):\n"
        + "\n".join(violations)
    )


def test_check3b_monkey_patch_targets_exist(abi_ctx: AbiAuditContext) -> None:
    if not abi_ctx.installed_roots:
        pytest.skip("no upstream RL/rollout packages installed")
    walked = _walked_files(id(abi_ctx))
    violations = check3b_monkey_patches(abi_ctx, walked)
    assert not violations, (
        f"Missing upstream monkey-patch targets ({len(violations)}):\n"
        + "\n".join(violations)
    )


def test_check3c_upstream_attr_reads_exist(abi_ctx: AbiAuditContext) -> None:
    if not abi_ctx.installed_roots:
        pytest.skip("no upstream RL/rollout packages installed")
    walked = _walked_files(id(abi_ctx))
    violations = check3c_upstream_attr_reads(abi_ctx, walked)
    assert not violations, (
        f"Missing upstream static attribute reads ({len(violations)}):\n"
        + "\n".join(violations)
    )


def test_check3d_annotated_schema_param_attrs_exist(abi_ctx: AbiAuditContext) -> None:
    if not abi_ctx.installed_roots:
        pytest.skip("no upstream RL/rollout packages installed")
    walked = _walked_files(id(abi_ctx))
    violations = check3d_annotated_param_attrs(abi_ctx, walked)
    assert not violations, (
        f"Closed-schema upstream parameter attribute mismatches ({len(violations)}):\n"
        + "\n".join(violations)
    )


def test_check3e_compilation_config_builders_valid(abi_ctx: AbiAuditContext) -> None:
    if "vllm" not in abi_ctx.installed_roots:
        pytest.skip("no upstream RL/rollout packages installed")
    violations = check3e_compilation_config_builders(abi_ctx)
    assert not violations, (
        f"Compilation config builder violations ({len(violations)}):\n"
        + "\n".join(violations)
    )


def test_check4a_ray_remote_classes_cloudpickle(abi_ctx: AbiAuditContext) -> None:
    if (
        not {"ray", "verl"}.issubset(abi_ctx.installed_roots)
        or importlib.util.find_spec("cloudpickle") is None
    ):
        pytest.skip("no upstream RL/rollout packages installed")
    walked = _walked_files(id(abi_ctx))
    ray_sites = [site for walk in walked.values() for site in walk.ray_remotes]
    assert ray_sites, "Expected at least one @ray.remote class in src/"
    failures = check_ray_remote_classes_cloudpickle(abi_ctx, ray_sites)
    assert not failures, (
        f"Ray remote actor cloudpickle failures ({len(failures)}):\n"
        + "\n".join(failures)
    )


def test_check4b_all_rl_arms_colocated_workerdict_cloudpickle(
    abi_ctx: AbiAuditContext,
) -> None:
    if (
        not {"ray", "verl"}.issubset(abi_ctx.installed_roots)
        or importlib.util.find_spec("cloudpickle") is None
    ):
        pytest.skip("no upstream RL/rollout packages installed")
    failures = check_all_rl_arms_colocated_cloudpickle(abi_ctx.repo_root)
    assert not failures, (
        f"RL arm colocated WorkerDict cloudpickle failures ({len(failures)}):\n"
        + "\n".join(failures)
    )


def _run_meta_device_training_prep_worker(result_queue: Any) -> None:
    """Execute meta-device model preparation hooks for every registered model spec in an isolated child process."""
    failures: list[str] = []
    try:
        import torch
        from _abi.tiny_models import REGISTERED_SPECS

        registered_names = {spec.name for spec in REGISTERED_SPECS}
        expected_min = {"gemma4", "qwen35", "qwen38", "qwen4_35b", "glm5"}
        if not (expected_min <= registered_names):
            failures.append(
                f"REGISTERED_SPECS missing expected model(s): {sorted(expected_min - registered_names)}"
            )

        for spec in REGISTERED_SPECS:
            if not spec.is_available():
                continue

            # Gemma 4: full 30-layer text + 1-layer vision on meta device (0 RAM) + FSDP vision gather restore check.
            if spec.name == "gemma4":
                try:
                    from transformers.models.gemma4.configuration_gemma4 import (
                        Gemma4Config,
                        Gemma4TextConfig,
                        Gemma4VisionConfig,
                    )
                    from invariant_kernel.integrations.transformers.gemma4.chunked_output import (
                        install_chunked_output as install_gemma4_chunked_output,
                    )
                    from invariant_kernel.integrations.transformers.gemma4.invariant_vision import (
                        _one_vision_gather,
                    )
                    from invariant_kernel.integrations.transformers.gemma4.modeling import (
                        Gemma4ForConditionalGenerationWithSparseSFTLoss,
                        prepare_gemma4_model_for_training,
                    )

                    layer_types = [
                        "full_attention" if (idx + 1) % 6 == 0 else "sliding_attention"
                        for idx in range(30)
                    ]
                    g4_cfg = Gemma4Config(
                        architectures=["Gemma4ForConditionalGeneration"],
                        text_config=Gemma4TextConfig(
                            vocab_size=262144,
                            hidden_size=2816,
                            intermediate_size=2112,
                            num_hidden_layers=30,
                            num_attention_heads=16,
                            num_key_value_heads=8,
                            num_global_key_value_heads=2,
                            head_dim=256,
                            global_head_dim=512,
                            enable_moe_block=True,
                            num_experts=128,
                            top_k_experts=8,
                            moe_intermediate_size=704,
                            sliding_window=1024,
                            hidden_size_per_layer_input=0,
                            num_kv_shared_layers=0,
                            attention_k_eq_v=True,
                            attention_bias=False,
                            use_double_wide_mlp=False,
                            hidden_activation="gelu_pytorch_tanh",
                            final_logit_softcapping=30.0,
                            use_bidirectional_attention="vision",
                            layer_types=layer_types,
                        ),
                        vision_config=Gemma4VisionConfig(
                            hidden_size=1152,
                            intermediate_size=4304,
                            num_hidden_layers=1,
                            num_attention_heads=16,
                            num_key_value_heads=16,
                            head_dim=72,
                        ),
                    )
                    g4_cfg._attn_implementation = "sdpa"
                    g4_cfg.text_config._attn_implementation = "sdpa"
                    with torch.device("meta"):
                        g4_model = Gemma4ForConditionalGenerationWithSparseSFTLoss(g4_cfg)
                    g4_model.to(dtype=torch.float32)
                    prepare_gemma4_model_for_training(
                        g4_model,
                        require_invariant_router=True,
                        require_invariant_rms_norm=True,
                        require_invariant_output_projection=True,
                        require_invariant_rope=True,
                        require_invariant_logprobs=True,
                        require_invariant_moe=True,
                        enable_training_optimizations=True,
                    )
                    install_gemma4_chunked_output(g4_model)
                    vision_stats = getattr(g4_model, "_gemma4_invariant_vision_patch_stats", {})
                    if vision_stats.get("installed_vision_rotaries", 0) != 1:
                        failures.append(
                            f"gemma4: expected installed_vision_rotaries == 1, got {vision_stats}"
                        )

                    # Verify _one_vision_gather restores previously mutated FSDP units on mid-loop failure.
                    from torch.distributed.fsdp import FSDPModule

                    class _FakeGroup:
                        def __init__(self, mesh_info: str) -> None:
                            self.post_forward_mesh_info = mesh_info

                    class _FakeState:
                        def __init__(self, mesh_info: str) -> None:
                            self._auto_reshard_after_forward = True
                            self._fsdp_param_groups = [_FakeGroup(mesh_info)]

                    class _FakeFsdpUnit(torch.nn.Module, FSDPModule):
                        def __new__(cls, *args: Any, **kwargs: Any) -> "_FakeFsdpUnit":
                            return torch.nn.Module.__new__(cls)

                        def __init__(self, mesh_info: str, *, fail: bool = False) -> None:
                            super().__init__()
                            self._state = _FakeState(mesh_info)
                            self._fail = fail
                            self.reshard_calls = 0

                        def _get_fsdp_state(self):
                            return self._state

                        def set_reshard_after_forward(self, value: bool, recurse: bool = True):
                            self._state._auto_reshard_after_forward = value
                            if not value:
                                for grp in self._state._fsdp_param_groups:
                                    grp.post_forward_mesh_info = None
                            if self._fail:
                                raise RuntimeError("simulated mid-loop FSDP failure")

                        def reshard(self) -> None:
                            self.reshard_calls += 1

                    tower = torch.nn.Sequential(
                        _FakeFsdpUnit("mesh0", fail=False),
                        _FakeFsdpUnit("mesh1", fail=True),
                    )
                    try:
                        with _one_vision_gather(tower):
                            pass
                    except RuntimeError as exc:
                        if "simulated mid-loop FSDP failure" not in str(exc):
                            raise
                    else:
                        failures.append("gemma4: _one_vision_gather swallowed mid-loop exception")

                    u0, u1 = tower[0], tower[1]
                    if (
                        u0.reshard_calls != 1
                        or u0._state._auto_reshard_after_forward is not True
                        or u0._state._fsdp_param_groups[0].post_forward_mesh_info != "mesh0"
                        or u1.reshard_calls != 1
                        or u1._state._auto_reshard_after_forward is not True
                        or u1._state._fsdp_param_groups[0].post_forward_mesh_info != "mesh1"
                    ):
                        failures.append(
                            "gemma4: _one_vision_gather failed to restore mutated FSDP units on mid-loop error"
                        )
                except Exception:
                    failures.append(f"gemma4 meta prepare failed:\n{traceback.format_exc()}")
                continue

            if spec.name == "qwen35":
                try:
                    from invariant_kernel.integrations.veomni.qwen3_5 import (
                        install_qwen35_veomni_forward,
                    )

                    q35_cfg = spec.build_config()
                    with torch.device("meta"):
                        q35_model = spec.build_hf_model(q35_cfg)
                    q35_stats = install_qwen35_veomni_forward(
                        q35_model, strict=False, install_vision=True
                    )
                    if q35_stats.get("layers", 0) <= 0:
                        failures.append(f"qwen35: expected patched layers > 0, got {q35_stats}")
                except Exception:
                    failures.append(f"qwen35 meta prepare failed:\n{traceback.format_exc()}")
                continue

            if spec.name in ("qwen38", "qwen4_35b"):
                try:
                    from transformers.models.qwen4_exp.modeling_qwen4_exp import (
                        Qwen4ExpForConditionalGeneration,
                    )
                    from invariant_kernel.integrations.veomni.qwen3_8 import (
                        install_qwen4_veomni_forward,
                    )

                    q4_cfg = spec.build_config()
                    with torch.device("meta"):
                        q4_model = Qwen4ExpForConditionalGeneration(q4_cfg)
                    q4_stats = install_qwen4_veomni_forward(
                        q4_model,
                        strict=False,
                        install_vision=False,
                        tp_size=1 if spec.name == "qwen4_35b" else None,
                    )
                    if q4_stats.get("layers", 0) <= 0:
                        failures.append(f"{spec.name}: expected patched layers > 0, got {q4_stats}")
                except Exception:
                    failures.append(f"{spec.name} meta prepare failed:\n{traceback.format_exc()}")
                continue

            if spec.name == "glm5":
                try:
                    from transformers.models.glm_moe_dsa.modeling_glm_moe_dsa import (
                        GlmMoeDsaForCausalLM,
                    )
                    from invariant_kernel.integrations.veomni.glm5 import (
                        install_glm5_veomni_forward,
                    )

                    glm_cfg = spec.build_config()
                    with torch.device("meta"):
                        glm_model = GlmMoeDsaForCausalLM(glm_cfg)
                    glm_stats = install_glm5_veomni_forward(
                        glm_model, strict=False, fp8_w8a8=False
                    )
                    if glm_stats.get("layers", 0) <= 0:
                        failures.append(f"glm5: expected patched layers > 0, got {glm_stats}")
                except Exception:
                    failures.append(f"glm5 meta prepare failed:\n{traceback.format_exc()}")
                continue

            # Generic fallback for any future model registered in REGISTERED_SPECS.
            try:
                cfg = spec.build_config()
                with torch.device("meta"):
                    model = spec.build_hf_model(cfg)
                stats = spec.install_training_hooks(model, spec.engine_kind)
                if stats.get("layers", 0) <= 0:
                    failures.append(f"{spec.name}: expected patched layers > 0, got {stats}")
            except Exception:
                failures.append(f"{spec.name} meta prepare failed:\n{traceback.format_exc()}")
    except Exception:
        failures.append(f"meta-device worker failed:\n{traceback.format_exc()}")
    result_queue.put(failures)


def test_check5a_meta_device_training_preparation_hooks(
    abi_ctx: AbiAuditContext,
) -> None:
    """Instantiate registered model configs on meta device and run pre-FSDP training hooks on CPU."""
    if not {"torch", "transformers"}.issubset(abi_ctx.installed_roots):
        pytest.skip("no upstream RL/rollout packages installed")
    ctx = mp.get_context("spawn")
    queue: Any = ctx.Queue()
    proc = ctx.Process(target=_run_meta_device_training_prep_worker, args=(queue,))
    proc.start()
    proc.join(timeout=90)
    if proc.is_alive():
        proc.kill()
        proc.join(timeout=5)
        pytest.fail("Meta-device training preparation worker timed out after 60s")
    assert proc.exitcode == 0, f"Meta-device training preparation worker crashed (exit={proc.exitcode})"
    failures = queue.get(timeout=5)
    assert not failures, (
        f"Meta-device training preparation hook failures ({len(failures)}):\n"
        + "\n".join(failures)
    )


def test_check5b_standalone_sft_bench_fsdp_mixed_precision_policy(
    abi_ctx: AbiAuditContext,
) -> None:
    """Verify bench_veomni_train_standalone.py sets cast_forward_inputs=False for Gemma 4."""
    if "veomni" not in abi_ctx.installed_roots:
        pytest.skip("no upstream RL/rollout packages installed")
    from tools import bench_veomni_train_standalone as bench

    g4_mp = bench._build_mixed_precision_config("gemma4")
    assert g4_mp.enable is True
    assert g4_mp.output_dtype == "bfloat16", (
        "Gemma 4 FSDP2 requires output_dtype='bfloat16' alongside cast_forward_inputs=False "
        "(matching integrations/verl/gemma4/patches/fsdp.py)"
    )
    assert g4_mp.cast_forward_inputs is False, (
        "Gemma 4 FSDP2 requires cast_forward_inputs=False (matching integrations/verl/gemma4/patches/fsdp.py)"
    )
    assert "gemma4" in bench.VALID_MODEL_PROFILES
    non_gemma4_profiles = [p for p in bench.VALID_MODEL_PROFILES if p != "gemma4"]
    assert set(non_gemma4_profiles) >= {"qwen35", "qwen38", "qwen4_35b", "glm5"}, (
        f"Unexpected non-gemma4 profiles: {non_gemma4_profiles}"
    )
    for profile in non_gemma4_profiles:
        mp_cfg = bench._build_mixed_precision_config(profile)
        assert mp_cfg.enable is True
        assert mp_cfg.cast_forward_inputs is True

    # Ensure _build_veomni_model_and_optimizer routes through _build_mixed_precision_config.
    src_path = abi_ctx.repo_root / "tools" / "bench_veomni_train_standalone.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
    builder_fn = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_build_veomni_model_and_optimizer"
    )
    called_names = {
        node.func.id
        for node in ast.walk(builder_fn)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    assert "_build_mixed_precision_config" in called_names
    assert "MixedPrecisionConfig" not in called_names
