# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""Permanent CPU contract guardrails against legacy Qwen3.5 / Qwen3.8 traps.

Runs strictly on CPU in < 2 seconds with zero skips under ``pytest --contract``:
1. Shared SM100 core wiring on migrated families (RMS/AddNorm, Dense Linear + CuTe AOT,
   MoE + QuACK SM100 patch, Decode Attention SM100, GDN `@cute.jit` ref-cycle guard,
   QSA contiguous GQA-12 + 64-bit offsets).
2. Optimal fast-path defaults on clean environments (both before and after Decision 0011
   retires legacy environment knobs in favor of ``torch.cuda.get_device_capability()``).
3. Benchmark harness symmetry, thread-count ordering, NVMe mmap caching, and per-GPU
   compiler-cache isolation.
4. Decision 0011 AST env-knob guardrail: forbids any new non-filesystem-I/O ``os.environ``
   / ``os.getenv`` switch in ``src/invariant_kernel/kernels/`` or any new
   ``BATCH_INVARIANT_*`` / ``INVARIANT_RL_*`` knob across ``src/invariant_kernel/``.
5. Zero-regression ratchet across all catalogued Qwen3.5 / Qwen3.8 legacy traps
   (``REGISTERED_OPEN_DEFECT_IDS = frozenset()`` enforced in the default loop)
   and symmetry guards for ``qwen38_*.py`` benchmark adapters.
"""

from __future__ import annotations

import ast
import functools
import os
import re
import subprocess
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path

import pytest

from _shared.repo_ast_cache import (
    REPO_ROOT,
    iter_repo_python_files as _rglob_py,
    parse_ast_cached as _parse_ast,
    read_text_cached as _read_path,
)

SRC_ROOT = REPO_ROOT / "src" / "invariant_kernel"
KERNELS_ROOT = SRC_ROOT / "kernels"
KBENCH_ROOT = REPO_ROOT / "tools" / "kernel_benchmark"


def _read(rel_path: str) -> str:
    return _read_path(REPO_ROOT / rel_path)


@functools.lru_cache(maxsize=None)
def _scan_ast_env_accesses(py_path: Path) -> tuple[tuple[int, str, str], ...]:
    """Return ``(lineno, access_kind, resolved_key_or_expr)`` for every env touch in ``py_path``."""
    text = _read_path(py_path)
    if "environ" not in text and "getenv" not in text:
        return ()
    tree = _parse_ast(py_path)
    str_consts: dict[str, str] = {}
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Assign)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        ):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    str_consts[target.id] = node.value.value

    hits: list[tuple[int, str, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            if (
                isinstance(fn, ast.Attribute)
                and isinstance(fn.value, ast.Attribute)
                and isinstance(fn.value.value, ast.Name)
                and fn.value.value.id == "os"
                and fn.value.attr == "environ"
                and fn.attr in {"get", "pop", "setdefault"}
            ):
                key = _resolve_env_arg(node.args[0], str_consts) if node.args else "<none>"
                hits.append((node.lineno, f"os.environ.{fn.attr}", key))
            elif (
                isinstance(fn, ast.Attribute)
                and isinstance(fn.value, ast.Name)
                and fn.value.id == "os"
                and fn.attr == "getenv"
            ):
                key = _resolve_env_arg(node.args[0], str_consts) if node.args else "<none>"
                hits.append((node.lineno, "os.getenv", key))
        elif isinstance(node, ast.Subscript):
            val = node.value
            if (
                isinstance(val, ast.Attribute)
                and isinstance(val.value, ast.Name)
                and val.value.id == "os"
                and val.attr == "environ"
            ):
                hits.append((node.lineno, "os.environ[]", _resolve_env_arg(node.slice, str_consts)))
    return tuple(sorted(hits))


def _resolve_env_arg(node: ast.AST, str_consts: dict[str, str]) -> str:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Name) and node.id in str_consts:
        return str_consts[node.id]
    return f"<expr:{ast.unparse(node)}>"


# ============================================================================
# 1. Decision 0011 Env-Var Classification & Ownership Registry
# ============================================================================

# Pure filesystem I/O cache root (standard XDG base directory; zero repo-owned env vars).
# Zero effect on kernel arithmetic, tile schedule, split region, or capacity.
ALLOWED_PURE_FILESYSTEM_ENV_VARS: frozenset[str] = frozenset(
    {
        "XDG_CACHE_HOME",
    }
)

# Non-project system/upstream vars legitimately read inside kernels/ for nvcc or FLA import isolation.
ALLOWED_KERNEL_SYSTEM_ENV_VARS: frozenset[str] = frozenset(
    {
        "CUDA_HOME",
        "FLA_DISABLE_BACKEND_DISPATCH",
    }
)

# Upstream vLLM / distributed / toolchain env vars allowed in src/invariant_kernel/integrations/.
ALLOWED_INTEGRATION_SYSTEM_ENV_VARS: frozenset[str] = frozenset(
    {
        "VLLM_BATCH_INVARIANT",
        "VLLM_PLUGINS",
        "CUBLAS_WORKSPACE_CONFIG",
        "CUBLASLT_WORKSPACE_SIZE",
        "RANK",
        "LOCAL_RANK",
        "<expr:key>",  # verl/qwen3_8/rl_contract.py verifying composed contract["training_environment"]
    }
)

# Strictly file-scoped read-only fail-closed upstream rejection guards.
# Neither variable is allowed as a general integration switch or in configs/rl/ or tools/.
ALLOWED_FAIL_CLOSED_GUARD_ENV_ACCESSES: dict[str, frozenset[str]] = {
    "VLLM_USE_V2_MODEL_RUNNER": frozenset(
        {
            "integrations/vllm/gdn_v2_common.py",
        }
    ),
    "VLLM_CUSTOM_ALLREDUCE_ALGO": frozenset(
        {
            "integrations/vllm/qwen3_8/tp.py",
            "integrations/vllm/qwen3_8/moe_complete.py",
        }
    ),
}

# Fixed-width feature/vocab `N: tl.constexpr` kernels (where `N` is NOT a dynamic token count).
_FIXED_WIDTH_N_TRITON_KERNELS: frozenset[tuple[str, str]] = frozenset(
    {
        ("common/moe/triton_sort.py", "fused_moe_w2_fast_kernel"),
        ("common/moe/triton_sort.py", "_w2_even_tile"),
        ("common/moe/sm100_swiglu.py", "_w13_gated_even_tile"),
        ("common/moe/sm100_swiglu.py", "fused_moe_w13_gated_fast_kernel"),
        ("common/moe/sm100_swiglu.py", "_w13_swiglu_direct_kernel"),
        ("common/moe/sm100_swiglu.py", "_w2_direct_kernel"),
        ("common/linear/fixed_matmul.py", "_qwen35_fixed_matmul_kernel"),
        ("common/linear/fp32_splitk.py", "fp32_splitk_linear_kernel"),
        ("common/linear/fp32_splitk.py", "fp32_splitk_fold_splits_kernel"),
        ("common/linear/fp32_splitk.py", "fp32_serial_linear_kernel"),
    }
)

# Bounded routing/histogram/small-M (M <= 2048 or [T, top_k] <= 2.6M << 2^31) integer kernels.
_BOUNDED_INT32_SAFE_TRITON_KERNELS: frozenset[tuple[str, str]] = frozenset(
    {
        ("common/moe/triton_sort.py", "gemma4_fwd_sort_scan_experts_kernel"),
        ("common/moe/triton_sort.py", "fused_moe_w2_fast_kernel"),
        ("common/moe/sm100_swiglu.py", "fused_moe_w13_gated_fast_kernel"),
        ("common/moe/sm100_swiglu_backward.py", "_gather_droute_kernel"),
        ("gemma4/moe/router_gradient.py", "_router_scale_partials"),
        ("gemma4/moe/router_gradient.py", "_router_scale_finalize"),
    }
)

_DYNAMIC_TOKEN_PARAM_NAMES: frozenset[str] = frozenset(
    {
        "TOKENS",
        "tokens",
        "num_tokens",
        "total_tokens",
        "num_rows",
        "rows",
        "M",
        "m",
        "numel",
        "n_elements",
        "plane_stride",
        "PLANE_STRIDE",
        "seqlen",
        "seq_len",
    }
)


def _collect_non_io_kernel_env_hits() -> list[tuple[str, int, str, str]]:
    """Return ``(rel_kernel_path, lineno, kind, key)`` for non-I/O env touches in ``kernels/``."""
    allowed = ALLOWED_PURE_FILESYSTEM_ENV_VARS | ALLOWED_KERNEL_SYSTEM_ENV_VARS
    violations: list[tuple[str, int, str, str]] = []
    for py_path in _rglob_py(KERNELS_ROOT):
        rel = py_path.relative_to(KERNELS_ROOT).as_posix()
        # Vendored upstream FLA tree is read-only third-party reference code.
        if rel.startswith("gdn/fla/"):
            continue
        for lineno, kind, key in _scan_ast_env_accesses(py_path):
            if key in allowed:
                continue
            violations.append((rel, lineno, kind, key))
    return violations


def _collect_all_project_env_identifiers() -> dict[str, list[str]]:
    pat = re.compile(r"\b((?:BATCH_INVARIANT|INVARIANT_RL)_[A-Z0-9_]+)\b")
    found: dict[str, list[str]] = {}
    for py_path in _rglob_py(SRC_ROOT):
        text = _read_path(py_path)
        if "BATCH_INVARIANT_" not in text and "INVARIANT_RL_" not in text:
            continue
        rel = py_path.relative_to(SRC_ROOT).as_posix()
        for lineno, line in enumerate(text.splitlines(), 1):
            for match in pat.finditer(line):
                found.setdefault(match.group(1), []).append(f"{rel}:{lineno}")
    return found


def _ast_mentions(node: ast.AST, needle: str) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Attribute) and needle in sub.attr:
            return True
        if isinstance(sub, ast.Name) and needle in sub.id:
            return True
        if isinstance(sub, ast.Constant) and isinstance(sub.value, str) and needle in sub.value:
            return True
    return False


def _triton_fn_flags(node: ast.FunctionDef) -> tuple[bool, bool, bool]:
    """Return ``(has_program_id, has_tl_mem, has_int64)`` without slow ``ast.unparse``."""
    has_program_id = False
    has_tl_mem = False
    has_int64 = False
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            fn = sub.func
            if isinstance(fn, ast.Attribute):
                if fn.attr == "program_id":
                    has_program_id = True
                elif (
                    fn.attr in {"load", "store"}
                    and isinstance(fn.value, ast.Name)
                    and fn.value.id == "tl"
                ):
                    has_tl_mem = True
            elif isinstance(fn, ast.Name) and fn.id == "program_id":
                has_program_id = True
        elif isinstance(sub, ast.Attribute) and "int64" in sub.attr:
            has_int64 = True
        elif isinstance(sub, ast.Name) and "int64" in sub.id:
            has_int64 = True
        elif isinstance(sub, ast.Constant) and isinstance(sub.value, str) and "int64" in sub.value:
            has_int64 = True
        if has_program_id and has_tl_mem and has_int64:
            break
    return has_program_id, has_tl_mem, has_int64


@functools.lru_cache(maxsize=None)
def _iter_triton_jit_functions(py_path: Path) -> tuple[ast.FunctionDef, ...]:
    text = _read_path(py_path)
    if "jit" not in text:
        return ()
    tree = _parse_ast(py_path)
    out: list[ast.FunctionDef] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef) or not node.decorator_list:
            continue
        if any(_ast_mentions(d, "jit") for d in node.decorator_list):
            out.append(node)
    return tuple(out)


# ============================================================================
# 2. Hard Passing Invariants: Shared SM100 Core Wiring
# ============================================================================


class TestSharedSm100CoreWiring:
    def test_qwen35_rms_and_add_norm_delegate_to_shared_sm100_core(self):
        norm_src = _read("src/invariant_kernel/kernels/qwen35/norm_rope.py")
        assert "sm100_rms_norm_forward" in norm_src
        assert "sm100_fused_add_rms_norm_forward" in norm_src

        sm100_rms_src = _read("src/invariant_kernel/kernels/common/rms_norm.py")
        assert "can_use_int32_offsets" in sm100_rms_src
        assert "tl.int64" in sm100_rms_src

        q35_modeling = _read("src/invariant_kernel/integrations/transformers/qwen3_5/modeling.py")
        assert "sm100_rms_norm_backward" in q35_modeling or "qwen35_zero_centered_rms_norm_backward" in q35_modeling
        assert "from invariant_kernel.kernels.qwen35_rms_backward" not in q35_modeling

    def test_qwen35_and_qwen38_dense_linears_delegate_to_shared_sm100_core(self):
        assert "linear_sm100" in _read("src/invariant_kernel/kernels/qwen35/linear.py")
        assert "sm100_core" in _read("src/invariant_kernel/kernels/qwen35/linear_sm100.py")
        assert "linear_sm100" in _read("src/invariant_kernel/kernels/qwen38/linear.py")
        assert "sm100_core" in _read("src/invariant_kernel/kernels/qwen38/linear_sm100.py")

    def test_qwen35_and_qwen38_moe_wire_shared_sm100_moe_and_quack_patch(self):
        assert "sm100_swiglu" in _read("src/invariant_kernel/kernels/qwen35/moe_cute.py")
        assert "sm100_swiglu" in _read("src/invariant_kernel/kernels/qwen38/moe_complete.py")
        assert "sm100_swiglu_backward" in _read("src/invariant_kernel/integrations/transformers/moe_native_backward.py")
        assert "_patch_quack_sm100()" in _read("src/invariant_kernel/kernels/common/moe/sm100_swiglu.py")
        assert "_patch_quack_sm100()" in _read("src/invariant_kernel/kernels/common/moe/sm100_swiglu_backward.py")

    def test_qwen35_decode_attention_wires_sm100_kernel(self):
        runtime_src = _read("src/invariant_kernel/kernels/qwen35/fa4/runtime.py")
        assert "from .decode_sm100 import Sm100Decode" in runtime_src
        assert "is_sm100_decode_eligible" in runtime_src

    def test_cute_caches_isolated_from_module_globals_before_jit(self):
        """Prevent @cute.jit global-dict closure reference cycles that leak HBM across steps."""
        candidates = (
            "src/invariant_kernel/kernels/gdn/cute_decode_fused.py",
            "src/invariant_kernel/kernels/gdn/cute_prefill.py",
            "src/invariant_kernel/kernels/gdn/cute_recurrent.py",
            "src/invariant_kernel/kernels/gemma4/swa/decode_sm100.py",
            "src/invariant_kernel/kernels/gemma4/swa/fa4.py",
        )
        for rel in candidates:
            path = REPO_ROOT / rel
            assert path.is_file(), f"Missing CuTe cache candidate: {rel}"
            tree = _parse_ast(path)
            compiled_cache_line: int | None = None
            first_cute_jit_line: int | None = None
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef):
                    if node.name == "_compiled_cache":
                        compiled_cache_line = node.lineno
                    for dec in node.decorator_list:
                        if "cute.jit" in ast.unparse(dec):
                            if first_cute_jit_line is None or node.lineno < first_cute_jit_line:
                                first_cute_jit_line = node.lineno
            assert compiled_cache_line is not None, f"{rel}: expected _compiled_cache helper"
            assert first_cute_jit_line is not None, f"{rel}: expected @cute.jit kernel"
            assert compiled_cache_line < first_cute_jit_line, (
                f"{rel}: _compiled_cache at line {compiled_cache_line} must precede @cute.jit at "
                f"line {first_cute_jit_line} with no mutable module-global compiled-kernel dict"
            )

    def test_all_cute_compile_sites_wire_load_or_compile_cute_aot(self):
        """Every kernel module calling cute.compile(...) must wire persistent load_or_compile_cute_aot."""
        missing = [
            p.relative_to(KERNELS_ROOT).as_posix()
            for p in _rglob_py(KERNELS_ROOT)
            if "cute.compile(" in (txt := _read_path(p))
            and "load_or_compile_cute_aot" not in txt
        ]
        assert not missing, f"CuTe kernel module(s) missing load_or_compile_cute_aot: {missing}"

    def test_kernels_package_init_is_lazy_pep562(self):
        """Importing lightweight kernels submodules must not eagerly load torch/triton/cutlass."""
        env = os.environ.copy()
        env["PYTHONPATH"] = str(REPO_ROOT / "src")
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        res = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys; "
                    "from invariant_kernel.kernels.qwen35 import attention_config as c; "
                    "assert c.QWEN35_ATTENTION_REGION == 512; "
                    "bad = [m for m in ('torch', 'triton', 'cutlass') if m in sys.modules]; "
                    "assert not bad, f'eagerly imported: {bad}'"
                ),
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, res.stderr

    def test_all_triton_kernels_enforce_int64_and_runtime_token_counts_ast(self):
        """AST per-@triton.jit function check: forbid dynamic M/TOKENS constexpr and 32-bit int32 row overflows."""
        constexpr_violations: list[str] = []
        int64_violations: list[str] = []
        for py_path in _rglob_py(KERNELS_ROOT):
            rel = py_path.relative_to(KERNELS_ROOT).as_posix()
            if rel.startswith("gdn/fla/"):
                continue
            for node in _iter_triton_jit_functions(py_path):
                for arg in node.args.args:
                    if arg.annotation and _ast_mentions(arg.annotation, "constexpr"):
                        is_dyn_name = arg.arg in _DYNAMIC_TOKEN_PARAM_NAMES
                        is_dyn_n = (
                            arg.arg == "N"
                            and (rel, node.name) not in _FIXED_WIDTH_N_TRITON_KERNELS
                        )
                        if is_dyn_name or is_dyn_n:
                            constexpr_violations.append(f"{rel}:{node.lineno}:{node.name}({arg.arg})")
                if (rel, node.name) in _BOUNDED_INT32_SAFE_TRITON_KERNELS:
                    continue
                has_program_id, has_tl_mem, has_int64 = _triton_fn_flags(node)
                if has_program_id and has_tl_mem and not has_int64:
                    int64_violations.append(f"{rel}:{node.lineno}:{node.name}")
        assert not constexpr_violations, (
            f"Dynamic token/element count marked tl.constexpr in Triton kernel(s): {constexpr_violations}"
        )
        assert not int64_violations, (
            f"Triton kernel(s) missing explicit tl.int64 pointer addressing for <=262K: {int64_violations}"
        )

    def test_triton_jit_scalar_args_never_call_dot_to_int64_ast(self):
        """Guard against Triton 3.7.1 specializing 0/1 runtime ints as Python int before .to(tl.int64)."""
        unit_capable_scalars = frozenset(
            {
                "TOKENS",
                "M",
                "num_rows",
                "topk",
                "COS_COL",
                "SIN_COL",
                "CC",
                "SC",
                "COS_BATCH",
                "SIN_BATCH",
                "CB",
                "SB",
            }
        )
        violations: list[str] = []
        for py_path in _rglob_py(KERNELS_ROOT):
            rel = py_path.relative_to(KERNELS_ROOT).as_posix()
            if rel.startswith("gdn/fla/"):
                continue
            for node in _iter_triton_jit_functions(py_path):
                arg_names = {a.arg for a in node.args.args}
                watched = arg_names & unit_capable_scalars
                if not watched:
                    continue
                for sub in ast.walk(node):
                    if (
                        isinstance(sub, ast.Call)
                        and isinstance(sub.func, ast.Attribute)
                        and sub.func.attr == "to"
                        and len(sub.args) == 1
                        and ast.unparse(sub.args[0]) == "tl.int64"
                        and isinstance(sub.func.value, ast.Name)
                        and sub.func.value.id in watched
                    ):
                        violations.append(
                            f"{rel}:{sub.lineno}:{node.name} -> {ast.unparse(sub)}"
                        )
        assert not violations, (
            "Unit-capable runtime scalar arg(s) call `.to(tl.int64)` directly in @triton.jit; "
            f"use `arg + tl.zeros((), dtype=tl.int64)` instead: {violations}"
        )

    def test_qwen38_qsa_contiguous_forward_uses_gqa12_and_int64_strides(self):
        qsa_contig = _read("src/invariant_kernel/kernels/qwen38/qsa/contiguous.py")
        assert "GROUP_SIZE = 12" in qsa_contig
        assert "tl.int64" in qsa_contig

    def test_qwen38_chunked_output_preserves_tp4_matched_block_k_128(self):
        """Guard Qwen3.8 FSDP lm_head BLOCK_K=128 parity with rollout TP4 (62080, 2560)."""
        q38_chunked = _read("src/invariant_kernel/integrations/transformers/qwen3_8/chunked_output.py")
        assert "block_k=128" in q38_chunked


# ============================================================================
# 3. Hard Passing Invariants: Optimal Defaults (Pre- & Post-Decision 0011)
# ============================================================================


class TestOptimalFastPathDefaults:
    def test_attention_split_region_defaults_to_512(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.delenv("BATCH_INVARIANT_QWEN35_ATTENTION_REGION", raising=False)
        monkeypatch.delenv("BATCH_INVARIANT_GEMMA4_FULL_ATTENTION_REGION_SIZE", raising=False)

        from invariant_kernel import attention_config
        from invariant_kernel.kernels.qwen35 import attention_config as qwen35_attention_config

        assert qwen35_attention_config.QWEN35_ATTENTION_REGION == 512
        assert attention_config.get_gemma4_full_attention_region_size() == 512
        assert not hasattr(attention_config, "GEMMA4_FULL_ATTENTION_REGION_SIZE_ENV")
        assert not hasattr(attention_config, "gemma4_full_attention_region_size")

    def test_qwen35_and_qwen38_chunked_output_enabled_at_1024_by_default(self):
        for rel in (
            "src/invariant_kernel/integrations/verl/qwen3_5/patches/output_policy.py",
            "src/invariant_kernel/integrations/verl/qwen3_8/output_policy.py",
            "src/invariant_kernel/integrations/verl/gemma4/patches/output.py",
        ):
            src = _read(rel)
            assert "BATCH_INVARIANT_" not in src, f"{rel}: retired BATCH_INVARIANT_* output knob must be removed"
            assert "DEFAULT_OUTPUT_CHUNK_SIZE = 1024" in src, f"{rel}: chunk_size must default to 1024"

    def test_decision_0011_coordinator_env_knobs_retired(self):
        from invariant_kernel.integrations.verl.gemma4.patches import fsdp
        from invariant_kernel.integrations.verl.old_logprob_cadence import old_logprob_every

        assert fsdp._gemma4_training_optimizations_enabled() is True
        assert old_logprob_every({"VLLM_BATCH_INVARIANT": "1"}) == 10
        assert "INVARIANT_RL_DISABLE_CUTE_AOT" not in _read("src/invariant_kernel/kernels/common/cute_aot_cache.py")
        assert "BATCH_INVARIANT_RL_GATE1_REQUIRED" not in _read("src/invariant_kernel/integrations/verl/gate1.py")
        assert "BATCH_INVARIANT_RL_OLD_LOGPROB_EVERY" not in _read(
            "src/invariant_kernel/integrations/verl/old_logprob_cadence.py"
        )

    def test_already_clean_gdn_fast_path_predicates_default_on(self, monkeypatch: pytest.MonkeyPatch):
        for k in list(os.environ):
            if k.startswith("BATCH_INVARIANT_"):
                monkeypatch.delenv(k, raising=False)

        from invariant_kernel.kernels.gdn import chunk_synced as gdn_chunk_synced

        assert gdn_chunk_synced.prefill_state_mode() == "bf16"
        assert not hasattr(gdn_chunk_synced, "_prefill_state_mode")


# ============================================================================
# 4. Hard Passing Invariants: Benchmark Harness Symmetry & Cache Isolation
# ============================================================================


@pytest.mark.tools
class TestBenchmarkHarnessSymmetryAndCacheEnv:
    def test_worker_sets_single_cpu_thread_only_after_adapter_prepare(self):
        worker_src = _read("tools/kernel_benchmark/worker.py")
        prepare_pos = worker_src.find("prepared = prepare(")
        set_threads_pos = worker_src.find("torch.set_num_threads(1)")
        assert prepare_pos > 0 and set_threads_pos > 0
        assert prepare_pos < set_threads_pos, (
            "worker.py must keep multi-threaded CPU torch.randn during prepare() "
            "and restrict to 1 thread only before timed measurement"
        )

    def test_campaign_gpu_env_isolates_per_gpu_compiler_caches(self):
        from tools.kernel_benchmark.campaign import Campaign, Host

        dummy = object.__new__(Campaign)
        dummy.cfg = {"campaign": {"repo_root": str(REPO_ROOT)}}
        dummy.camp = {"cache_dir": "/tmp/kbench_test_cache"}
        dummy.host = Host(environ={})
        env = dummy.gpu_env(gpu=3, fam={"name": "qwen35_linear"})

        assert env["CUDA_VISIBLE_DEVICES"] == "3"
        assert env["QUACK_CACHE_AUTOTUNING"] in {"0", "1"}
        for cache_key in (
            "TRITON_CACHE_DIR",
            "CUTE_DSL_CACHE_DIR",
            "QUACK_CACHE_DIR",
            "DG_JIT_CACHE_DIR",
            "FLASHINFER_WORKSPACE_BASE",
            "TORCHINDUCTOR_CACHE_DIR",
            "TORCH_EXTENSIONS_DIR",
            "CUDA_CACHE_PATH",
            "XDG_CACHE_HOME",
        ):
            assert "gpu3" in env[cache_key], f"gpu_env missing per-GPU isolation for {cache_key}"

    def test_moe_adapter_uses_nvme_mmap_cache_and_patches_quack_symmetrically(self):
        moe_src = _read("tools/kernel_benchmark/moe.py")
        assert "_load_verified_moe_cache" in moe_src
        assert "mmap=True" in moe_src
        assert moe_src.count("_patch_quack_sm100()") >= 2

    def test_gdn_adapter_leaves_b1_fla_baseline_unpacked(self):
        gdn_src = _read("tools/kernel_benchmark/gdn.py")
        assert "cu = None" in gdn_src
        assert 'None (dense single sequence, B=1)' in gdn_src

    def test_incoming_qwen38_benchmark_adapters_have_no_asymmetric_traps(self):
        """Enforces symmetry across qwen38_*.py adapters in tools/kernel_benchmark."""
        q38_head = KBENCH_ROOT / "qwen38_head.py"
        assert q38_head.is_file(), f"Missing expected benchmark adapter: {q38_head}"
        head_src = _read_path(q38_head)
        # Candidate F+B must NOT fuse forward+backward into a single 3-GEMM loop while Liger runs 4 GEMMs.
        assert "_run_candidate_chunked(torch, mp_fn, lp_fn, bwd_cls, x, wire(), labels, dlp=dlp, want_lp=True)" not in head_src, (
            "qwen38_head.py F+B runs 3 GEMMs in candidate vs 4 GEMMs in Liger baseline; "
            "must match gemma4_head.py symmetric F then B recompute contract"
        )

        q38_qsa = KBENCH_ROOT / "qwen38_qsa.py"
        assert q38_qsa.is_file(), f"Missing expected benchmark adapter: {q38_qsa}"
        qsa_src = _read_path(q38_qsa)
        assert "for q in range(length):" not in qsa_src, (
            "qwen38_qsa.py _build_sink_window_routes uses an O(L) Python loop allocating 2*L CPU tensors; "
            "vectorize route construction on CPU"
        )
        assert "CARRIER_BWD_MAX_S" not in qsa_src
        assert "run._saved_state" in qsa_src

        q38_leaves = KBENCH_ROOT / "qwen38_leaves.py"
        assert q38_leaves.is_file(), f"Missing expected benchmark adapter: {q38_leaves}"
        leaves_src = _read_path(q38_leaves)
        assert "fn(q_raw, k_raw, cos, sin, qw, kw, eps=EPS)" in leaves_src

        q38_gr = KBENCH_ROOT / "qwen38_gr.py"
        assert q38_gr.is_file(), f"Missing expected benchmark adapter: {q38_gr}"
        gr_src = _read_path(q38_gr)
        gr_virt_src = _read("src/invariant_kernel/kernels/qwen38/gr/virtual/__init__.py")
        assert "_patch_quack_sm100" in gr_src or "_patch_quack_sm100" in gr_virt_src, (
            "qwen38_gr / kernels/qwen38/gr/virtual calls quack.gemm_interface.gemm(split_k=10) without _patch_quack_sm100()"
        )
        assert "fn(normed, up)" in gr_src
        assert "_randn_bf16((10240,), 0.25, g)" in gr_src


# ============================================================================
# 5. Decision 0011 AST Env-Knob Guardrail & Ratchet
# ============================================================================


class TestDecision0011EnvKnobGuardrail:
    def test_no_new_os_environ_switches_in_kernels_ast(self):
        """Forbid any non-filesystem-I/O os.environ/os.getenv access in src/invariant_kernel/kernels/."""
        hits = _collect_non_io_kernel_env_hits()
        assert not hits, (
            "Decision 0011 violation: non-filesystem-I/O os.environ access inside "
            f"src/invariant_kernel/kernels/: {hits}. Use kernels.common.arch.sm_capability() "
            "or auto-sized Python/tensor shapes instead."
        )

    def test_no_unauthorized_os_environ_accesses_anywhere_in_src_ast(self):
        """Enforce all-prefix Decision 0011 AST env-var allowlist across all of src/invariant_kernel/."""
        allowed = (
            ALLOWED_PURE_FILESYSTEM_ENV_VARS
            | ALLOWED_KERNEL_SYSTEM_ENV_VARS
            | ALLOWED_INTEGRATION_SYSTEM_ENV_VARS
        )
        violations: list[tuple[str, int, str, str]] = []
        observed_guarded: dict[str, set[str]] = {
            key: set() for key in ALLOWED_FAIL_CLOSED_GUARD_ENV_ACCESSES
        }
        for py_path in _rglob_py(SRC_ROOT):
            rel = py_path.relative_to(SRC_ROOT).as_posix()
            if rel.startswith("kernels/gdn/fla/"):
                continue
            for lineno, kind, key in _scan_ast_env_accesses(py_path):
                if key in allowed:
                    continue
                if (
                    kind in {"os.environ.get", "os.getenv"}
                    and rel in ALLOWED_FAIL_CLOSED_GUARD_ENV_ACCESSES.get(key, ())
                ):
                    observed_guarded[key].add(rel)
                    continue
                violations.append((rel, lineno, kind, key))
        assert not violations, (
            "Decision 0011 violation: unauthorized non-I/O os.environ/os.getenv access in src/: "
            f"{violations}"
        )
        stale_allowlist = {
            key: sorted(rels - observed_guarded[key])
            for key, rels in ALLOWED_FAIL_CLOSED_GUARD_ENV_ACCESSES.items()
            if rels - observed_guarded[key]
        }
        assert not stale_allowlist, (
            "Stale ALLOWED_FAIL_CLOSED_GUARD_ENV_ACCESSES entries no longer read in src/: "
            f"{stale_allowlist}"
        )

    def test_no_new_non_io_batch_invariant_env_vars_anywhere(self):
        """Forbid any BATCH_INVARIANT_* or INVARIANT_RL_* knob outside pure filesystem I/O."""
        actual = set(_collect_all_project_env_identifiers())
        unexpected = sorted(actual - ALLOWED_PURE_FILESYSTEM_ENV_VARS)
        assert not unexpected, (
            "Decision 0011 violation: unapproved non-filesystem-I/O env knob(s) introduced: "
            f"{unexpected}. Retain only pure filesystem I/O env vars."
        )


# ============================================================================
# 6. Programmatic Cross-Stack Legacy-Trap Detectors & Ratchet
# ============================================================================


@dataclass(frozen=True)
class LegacyDefectSpec:
    defect_id: str
    severity: str
    owner: str
    location: str
    summary: str
    gemma4_ref: str


def _detect_open_legacy_defects() -> list[LegacyDefectSpec]:
    """Run deterministic CPU AST/source detectors for all catalogued Qwen3.5/3.8 traps."""
    open_defects: list[LegacyDefectSpec] = []

    # D01: Qwen3.8 _linear_vjp re-executes forward GEMM on all 180 GDN projections + lacks FP32 master cast
    q38_attn = _read("src/invariant_kernel/integrations/transformers/qwen3_8/attention.py")
    if "ctx.original_forward(hidden_leaf)" in q38_attn and "weight.to(flat_grad.dtype)" not in q38_attn:
        open_defects.append(
            LegacyDefectSpec(
                "D01",
                "P0-SPEED/MEM",
                "qwen38-qsa-gr-lead",
                "src/invariant_kernel/integrations/transformers/qwen3_8/attention.py:94-118,903-914",
                "_linear_vjp only sets _qwen38_direct_backward on QSA under 'cute', re-running a redundant "
                "forward GEMM across all 180 GDN projections in backward and lacking FP32-master weight dtype casts.",
                "src/invariant_kernel/integrations/transformers/gemma4/invariant_linear.py:1",
            )
        )

    # D02: Qwen3.8 QSA 'replay' dense O(L^2) default + QsaDsaBridge D=576/H=16 carrier + unfused norm_rope VJP
    qsa_cfg = _read("src/invariant_kernel/integrations/transformers/qwen3_8/qsa_config.py")
    qsa_bwd_bridge = _read("src/invariant_kernel/kernels/qwen38/qsa/backward/_bridge.py")
    qsa_verl_bwd = _read("src/invariant_kernel/integrations/transformers/qwen3_8/qsa_backward.py")
    if (
        "'replay'" in qsa_cfg
        or '"replay"' in qsa_cfg
        or "(batch, seq, 16, 576)" in qsa_bwd_bridge
        or "torch.autograd.grad((qn, kn)" in qsa_verl_bwd
    ):
        open_defects.append(
            LegacyDefectSpec(
                "D02",
                "P0-SPEED/MEM",
                "qwen38-qsa-gr-lead",
                "src/invariant_kernel/integrations/transformers/qwen3_8/qsa_config.py:9, "
                "kernels/qwen38/qsa/backward/_bridge.py:67, verl/qwen3_8/qsa_backward.py:53",
                "QSA backward defaults to dense O(L^2) 'replay', 'cute' allocates D=576/H=16 DSA carriers "
                "(165.5 KB/tok, int32 cap at 65K) with HEAD_GROUPS=4 _forward_lse, and SavedQsaBody runs "
                "unfused eager FP32 norm_rope autograd.",
                "src/invariant_kernel/kernels/common/rms_norm.py & kernels/gemma4/rope/direct.py",
            )
        )

    # D03: Qwen3.8 Grouped RMSNorm unfused FP32 backward + 32-bit int32 row*10240 overflow at L>=209,716
    q38_gr = _read("src/invariant_kernel/kernels/qwen38/gr/gated_residual.py")
    q38_glue = _read("src/invariant_kernel/kernels/qwen38/gr/glue.py")
    if (
        "grad_out_f = grad_output.float().reshape(-1, _QWEN38_GR_STREAM_COUNT, _QWEN38_GR_HIDDEN_SIZE)" in q38_gr
        or ("row * 10240" in q38_gr and "tl.int64" not in q38_gr.split("def _qwen38_gr_grouped_rms_norm_kernel")[1].split("def ")[0])
        or ("row * 10240" in q38_glue and "tl.int64" not in q38_glue)
    ):
        open_defects.append(
            LegacyDefectSpec(
                "D03",
                "P0-SPEED/MEM",
                "qwen38-qsa-gr-lead",
                "src/invariant_kernel/kernels/qwen38/gr/gated_residual.py & kernels/qwen38/gr/glue.py",
                "Grouped RMSNorm (100 sites: 97 GR + 3 PLE) runs 7-tensor unfused FP32 PyTorch backward "
                "(40-70 GiB @ 262K, BF16 dw truncation) and 32-bit int32 `row * 10240` pointer math that "
                "overflows at M >= 209,716 (262K).",
                "src/invariant_kernel/kernels/common/rms_norm.py",
            )
        )

    # D04: Qwen3.8 complete MoE 4x owner Python loop + [4, T, 2560] stacks + constexpr m recompile
    q38_moe_comp = _read("src/invariant_kernel/kernels/qwen38/moe_complete.py")
    q38_moe_tree = _read("src/invariant_kernel/kernels/qwen38/moe.py")
    if "for owner in range(4):" in q38_moe_comp or "m: tl.constexpr" in q38_moe_tree:
        open_defects.append(
            LegacyDefectSpec(
                "D04",
                "P0-SPEED/MEM",
                "moe-bwd-sm100-lead",
                "src/invariant_kernel/kernels/qwen38/moe_complete.py & kernels/qwen38/moe.py",
                "qwen38_complete_moe_forward loops 4x over 128-expert slices + stacks two [4, T, 2560] tensors, "
                "and qwen38_virtual_ep4_tree marks `m: tl.constexpr` (per-M Triton recompile + int32 overflow @ 209K).",
                "src/invariant_kernel/kernels/common/moe/sm100_swiglu.py",
            )
        )

    # D05: Stateless MoE backward recomputation in verl/qwen3_5, verl/qwen3_8, moe_native_backward, and kbench/moe.py
    q35_mod = _read("src/invariant_kernel/integrations/transformers/qwen3_5/modeling.py")
    q38_mod = _read("src/invariant_kernel/integrations/transformers/qwen3_8/modeling.py")
    moe_kbench = _read("tools/kernel_benchmark/moe.py")
    if (
        "sm100_swiglu_moe_backward_from_state" not in moe_kbench
        or "sm100_swiglu_moe_forward_with_state" not in q35_mod
        or "default_moe_vjp" in q38_mod
    ):
        open_defects.append(
            LegacyDefectSpec(
                "D05",
                "P0-SPEED/MEM",
                "moe-bwd-sm100-lead",
                "tools/kernel_benchmark/moe.py:224-246, verl/qwen3_5/modeling.py:780, verl/qwen3_8/modeling.py:27-42",
                "MoE training/benchmark discards forward sorted metadata & W13 activations, re-casting FP32->BF16 "
                "weights, re-sorting routing, and recomputing W13 GEMM in backward (note verl/qwen3_8/modeling.py:_CompleteMoE "
                "still calls default_moe_vjp).",
                "tools/kernel_benchmark/gemma4_moe.py:355-383",
            )
        )

    # D06: Qwen3.5 log_softmax full FP32 [rows, 248320] copy + 1-CTA/row serial scan in Qwen3.5 & Qwen3.8
    q35_lsm = _read("src/invariant_kernel/kernels/qwen35/log_softmax.py")
    q38_lsm = _read("src/invariant_kernel/kernels/qwen38/log_softmax.py")
    dispatch_lsm = _read("src/invariant_kernel/kernels/common/logprob/dispatch.py")
    shared_lsm = _read("src/invariant_kernel/kernels/common/logprob/sm100_selected.py")
    if (
        "logits.float().contiguous()" in q35_lsm
        or "_sm100_tile_max_kernel" not in shared_lsm
        or "launch_sm100_selected_logprobs" not in dispatch_lsm
        or "sm100_selected_logprobs" not in q35_lsm
        or "sm100_token_logprobs" not in q38_lsm
    ):
        open_defects.append(
            LegacyDefectSpec(
                "D06",
                "P0-SPEED/MEM",
                "linear-attn-leaves-lead",
                "src/invariant_kernel/kernels/common/logprob/sm100_selected.py",
                "qwen35/log_softmax.py / qwen38/log_softmax.py must route through shared 81-CTA split-tile common/logprob/sm100_selected.py.",
                "src/invariant_kernel/kernels/gemma4/head/selected.py",
            )
        )

    # D07: Qwen3.8 _InvariantSelectedLogprobs.backward unfused FP32 torch.softmax + final grouped GR norm parity
    q38_inv_lp = _read("src/invariant_kernel/integrations/transformers/qwen3_8/invariant_logprob.py")
    q38_fsdp = _read("src/invariant_kernel/integrations/verl/qwen3_8/fsdp.py")
    if "torch.softmax(logits.float()" in q38_inv_lp or "install_qwen38_rms_norm_hf_forward" in q38_fsdp:
        open_defects.append(
            LegacyDefectSpec(
                "D07",
                "P0-SPEED/MEM",
                "linear-attn-leaves-lead",
                "src/invariant_kernel/integrations/transformers/qwen3_8/invariant_logprob.py & fsdp.py",
                "Qwen3.8 selected-logprob backward must use fused selected_logprob_logits_vjp and fsdp.py must not "
                "unilaterally override ungrouped Qwen4ExpTextRMSNorm with use_gemma_sum=True.",
                "src/invariant_kernel/kernels/common/logprob/softmax_backward.py",
            )
        )

    # D08: Qwen3.8 native_sigmoid_norm_vjp allocates unused [T*48, 128] forward output instead of rstd-only kernel
    q38_nat_bwd = _read("src/invariant_kernel/integrations/transformers/qwen3_8/native_backward.py")
    if "layer_norm_gated_fwd" in q38_nat_bwd and "native_gated_rms_rstd" not in q38_nat_bwd:
        open_defects.append(
            LegacyDefectSpec(
                "D08",
                "P0-SPEED/MEM",
                "gdn-sm100-lead",
                "src/invariant_kernel/integrations/transformers/qwen3_8/native_backward.py:16-18",
                "Qwen3.8 GDN gated-RMSNorm backward calls full layer_norm_gated_fwd across 36 layers, allocating "
                "unused [T*48, 128] BF16 outputs (3 GiB @ 262K) instead of activation-independent rstd.",
                "src/invariant_kernel/integrations/transformers/qwen3_5/native_backward.py:47-69",
            )
        )

    # D09: Qwen3.5 attention_backward unfused 5-op FP32 gate VJP + lse transpose copy
    q35_attn_bwd = _read("src/invariant_kernel/integrations/transformers/qwen3_5/attention_backward.py")
    if "torch.sigmoid(gate.float())" in q35_attn_bwd or "lse.transpose(0, 1).contiguous()" in q35_attn_bwd:
        open_defects.append(
            LegacyDefectSpec(
                "D09",
                "P0-SPEED/MEM",
                "linear-attn-leaves-lead",
                "src/invariant_kernel/integrations/transformers/qwen3_5/attention_backward.py:24-40",
                "gated_attention_vjp runs 5 unfused eager FP32 ops for sigmoid gate backward (16 GiB @ 262K) "
                "plus a redundant lse.transpose(0, 1).contiguous() copy on every backward pass.",
                "src/invariant_kernel/kernels/gemma4/attention/fa4/runtime.py",
            )
        )

    # D10: tools/kernel_benchmark/attention.py double LSE copy penalty (`lse.copy_(state[0].T)`)
    attn_kbench = _read("tools/kernel_benchmark/attention.py")
    if "lse.copy_(state[0].T)" in attn_kbench:
        open_defects.append(
            LegacyDefectSpec(
                "D10",
                "P1-ASYMMETRY",
                "linear-attn-leaves-lead",
                "tools/kernel_benchmark/attention.py:632",
                "Candidate train copies state[0].T into contiguous [T, 16] inside timed F_training/F+B, which then "
                "forces a second [16, T] copy in backward while FA4's lse_t.transpose(0, 1) is a zero-copy view.",
                "tools/kernel_benchmark/gemma4_attention.py:1",
            )
        )

    # D11: adapters.py liger_rms B-mode output retention + gemma4-only warmup guard + qwen35.toml duplicate variants
    adapters_src = _read("tools/kernel_benchmark/adapters.py")
    q35_fast_toml = tomllib.loads(_read("tools/kernel_benchmark/campaigns/qwen35.toml"))
    q35_fams = {f["name"]: f for f in q35_fast_toml["family"]}
    if (
        'c.get("model") == "gemma4"' in adapters_src
        or q35_fams["qwen35_gdn"].get("variants") != ["default"]
    ):
        open_defects.append(
            LegacyDefectSpec(
                "D11",
                "P1-ASYMMETRY",
                "kbench-mem-arch",
                "tools/kernel_benchmark/adapters.py:229,251-273,398 & campaigns/qwen35.toml:193-212",
                "adapters.py restricts pre-capture rotated-copy warmup to model=='gemma4' and retains r[0] in "
                "liger_rms B mode; qwen35.toml runs 30 legacy eagerbwd/pool/pc GDN cells.",
                "tools/kernel_benchmark/campaigns/gemma4.toml --tier fast",
            )
        )

    # D12: Inverted slow fallback defaults when env vars are unset outside RL preflight
    gdn_fla_bwd = _read("src/invariant_kernel/kernels/gdn/fla_backward.py")
    gdn_cs_state = _read("src/invariant_kernel/kernels/gdn/chunk_synced_state.py")
    vllm_q38_gr = _read("src/invariant_kernel/integrations/vllm/qwen3_8/gr.py")
    if (
        "os.environ.get(_FLA_BACKWARD_ENV) == \"1\"" in gdn_fla_bwd
        or '"BATCH_INVARIANT_GDN_FUSED_SPLIT_APPEND", "0"' in gdn_cs_state
        or '"BATCH_INVARIANT_QWEN38_GR_FUSED", "0"' in vllm_q38_gr
    ):
        open_defects.append(
            LegacyDefectSpec(
                "D12",
                "P2-KNOB/CACHE",
                "gdn-sm100-lead",
                "kernels/gdn/fla_backward.py, kernels/gdn/chunk_synced_state.py, integrations/vllm/qwen3_8/gr.py",
                "Fast paths default OFF when unset outside RL preflight (GDN_FLA_BACKWARD->0 106 GiB eager FP32, "
                "GDN_FUSED_SPLIT_APPEND->0, GDN_KERNEL->'chunk', GDN_NATIVE_KERNELS->0, QWEN38_GR_FUSED/PDL->0).",
                "src/invariant_kernel/kernels/common/rms_norm.py",
            )
        )

    # D13: campaign.py & worker.py missing per-GPU XDG_CACHE_HOME isolation
    campaign_src = _read("tools/kernel_benchmark/campaign.py")
    worker_src = _read("tools/kernel_benchmark/worker.py")
    if "XDG_CACHE_HOME" not in campaign_src or "XDG_CACHE_HOME" not in worker_src:
        open_defects.append(
            LegacyDefectSpec(
                "D13",
                "P2-KNOB/CACHE",
                "kbench-mem-arch",
                "tools/kernel_benchmark/campaign.py:410-430 & tools/kernel_benchmark/worker.py:95-98",
                "campaign.py gpu_env() sets GEMMA4_PHASE_BUILD_DIR per GPU but omits QWEN35_PHASE_BUILD_DIR "
                "(shared /tmp nvcc build race on kernels/qwen35/fa4/decode.py) and INVARIANT_RL_CUTE_AOT_DIR.",
                "tools/kernel_benchmark/campaign.py:425 (GEMMA4_PHASE_BUILD_DIR)",
            )
        )

    # D14: Raw cute.compile calls bypassing disk-backed common/cute_aot_cache.py (0 callers allowed in kernels/)
    raw_cute_files = [
        p.relative_to(REPO_ROOT).as_posix()
        for p in _rglob_py(KERNELS_ROOT)
        if "cute.compile(" in (txt := _read_path(p))
        and "load_or_compile_cute_aot" not in txt
    ]
    if raw_cute_files:
        open_defects.append(
            LegacyDefectSpec(
                "D14",
                "P2-KNOB/CACHE",
                "linear-attn-leaves-lead",
                f"{len(raw_cute_files)} kernel files (e.g. {raw_cute_files[0]})",
                f"{len(raw_cute_files)} CuTe kernel modules (including common/linear/sm100_core.py) call bare "
                "`cute.compile` (`no_cache=True` on TVM-FFI); `common/cute_aot_cache.load_or_compile_cute_aot` has 0 callers.",
                "src/invariant_kernel/kernels/common/cute_aot_cache.py",
            )
        )

    # D15: Uncached multi-GiB CPU input generation + single-process sha256 digest in linear.py & gdn.py
    input_cache_path = KBENCH_ROOT / "_input_cache.py"
    input_cache_src = _read_path(input_cache_path) if input_cache_path.is_file() else ""
    bases_kbench = _read("tools/kernel_benchmark/_bases.py")
    linear_kbench = _read("tools/kernel_benchmark/linear.py")
    gdn_kbench = _read("tools/kernel_benchmark/gdn.py")
    if (
        not input_cache_path.is_file()
        or "def load_or_build_cell_inputs(" not in input_cache_src
        or "def load_or_build_cached_dict(" not in input_cache_src
        or "mmap=True" not in input_cache_src
        or "load_or_build_cell_inputs(" not in bases_kbench
        or ("load_or_build_cached_dict(" not in linear_kbench and "prepare_rotated_host_inputs(" not in linear_kbench)
        or ("prepare_rotated_host_inputs(" not in gdn_kbench and "load_or_build_cell_inputs(" not in gdn_kbench)
    ):
        open_defects.append(
            LegacyDefectSpec(
                "D15",
                "P2-KNOB/CACHE",
                "kbench-mem-arch",
                "tools/kernel_benchmark/_input_cache.py, _bases.py, linear.py & gdn.py",
                "linear.py (10+ GiB lm_head) and gdn.py (4-8 GiB @ 262K) must share "
                "_input_cache.py (load_or_build_cell_inputs / load_or_build_cached_dict with mmap=True) "
                "instead of rebuilding CPU tensors and SHA-256 digests in every subprocess.",
                "tools/kernel_benchmark/_input_cache.py",
            )
        )

    return open_defects


REGISTERED_OPEN_DEFECT_IDS: frozenset[str] = frozenset()


class TestLegacyQwenTrapsAuditAndRatchet:
    def test_legacy_qwen_trap_ratchet_never_regresses(self):
        """Enforce zero regressions across D01..D15 and keep Qwen3.5 CUDA logprob VJP fused."""
        detected = _detect_open_legacy_defects()
        unexpected = [d for d in detected if d.defect_id not in REGISTERED_OPEN_DEFECT_IDS]
        assert not unexpected, (
            f"{len(unexpected)} legacy Qwen defect(s) detected:\n"
            + "\n".join(
                f"  [{d.severity}] {d.defect_id} ({d.owner}) {d.location}: {d.summary} [ref: {d.gemma4_ref}]"
                for d in unexpected
            )
        )

        q35_inv_lp = _read("src/invariant_kernel/integrations/transformers/qwen3_5/invariant_logprob.py")
        inv_lp_base = _read("src/invariant_kernel/integrations/transformers/_invariant_logprob_base.py")
        assert "build_verl_logprob_adapter" in q35_inv_lp
        assert "selected_logprob_logits_vjp" in inv_lp_base
        assert "selected_logprob_first_order_vjp" in inv_lp_base


# ============================================================================
# 7. Autograd Saved-Tensor Hygiene AST Guardrail (Rule 4c & Duplicate-Save Guard)
# ============================================================================


def _collect_autograd_fn_aliases(tree: ast.Module) -> tuple[set[str], set[str], set[str]]:
    torch_names: set[str] = {"torch"}
    autograd_mod_names: set[str] = set()
    fn_cls_names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "torch":
                    torch_names.add(alias.asname or "torch")
                elif alias.name == "torch.autograd":
                    autograd_mod_names.add(alias.asname or "torch.autograd")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            for alias in node.names:
                local = alias.asname or alias.name
                if mod == "torch" and alias.name == "autograd":
                    autograd_mod_names.add(local)
                elif mod in {"torch.autograd", "torch.autograd.function"} and alias.name == "Function":
                    fn_cls_names.add(local)
    return torch_names, autograd_mod_names, fn_cls_names


def _is_autograd_fn_subclass(
    cls: ast.ClassDef,
    torch_names: set[str],
    autograd_mod_names: set[str],
    fn_cls_names: set[str],
) -> bool:
    for base in cls.bases:
        if isinstance(base, ast.Name) and base.id in fn_cls_names:
            return True
        if isinstance(base, ast.Attribute) and base.attr == "Function":
            val = base.value
            if isinstance(val, ast.Name) and (val.id in autograd_mod_names or val.id == "autograd"):
                return True
            if (
                isinstance(val, ast.Attribute)
                and val.attr == "autograd"
                and isinstance(val.value, ast.Name)
                and val.value.id in torch_names
            ):
                return True
    return False


def _extract_assign_target_names(target: ast.AST) -> list[tuple[str, bool]]:
    """Return ``(name, is_starred)`` pairs bound by an assignment target."""
    out: list[tuple[str, bool]] = []
    if isinstance(target, ast.Name):
        out.append((target.id, False))
    elif isinstance(target, ast.Starred):
        for name, _ in _extract_assign_target_names(target.value):
            out.append((name, True))
    elif isinstance(target, (ast.Tuple, ast.List)):
        for elt in target.elts:
            out.extend(_extract_assign_target_names(elt))
    return out


def _classify_saved_tensors_rhs(
    expr: ast.AST | None,
    ctx_name: str,
    seq_aliases: set[str],
) -> tuple[bool, bool]:
    """Return ``(is_saved_tensor_binding, is_sequence_alias)`` for ``expr``."""
    if expr is None:
        return False, False
    if (
        isinstance(expr, ast.Attribute)
        and expr.attr == "saved_tensors"
        and isinstance(expr.value, ast.Name)
        and expr.value.id == ctx_name
    ):
        return True, True
    if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name):
        if (
            expr.func.id == "getattr"
            and len(expr.args) >= 2
            and isinstance(expr.args[0], ast.Name)
            and expr.args[0].id == ctx_name
            and isinstance(expr.args[1], ast.Constant)
            and expr.args[1].value == "saved_tensors"
        ):
            return True, True
        if expr.func.id == "tuple" and len(expr.args) == 1:
            is_saved, is_seq = _classify_saved_tensors_rhs(expr.args[0], ctx_name, seq_aliases)
            if is_seq:
                return is_saved, True
    if isinstance(expr, ast.Name) and expr.id in seq_aliases:
        return True, True
    if isinstance(expr, ast.Subscript):
        _, base_is_seq = _classify_saved_tensors_rhs(expr.value, ctx_name, seq_aliases)
        if base_is_seq:
            return True, isinstance(expr.slice, ast.Slice)
    return False, False


def _block_always_terminates(stmts: list[ast.stmt]) -> bool:
    if not stmts:
        return False
    last = stmts[-1]
    if isinstance(last, (ast.Return, ast.Raise, ast.Continue, ast.Break)):
        return True
    if isinstance(last, ast.If):
        return _block_always_terminates(last.body) and _block_always_terminates(last.orelse)
    return False


def _find_noop_saved_tensor_dels_in_ast(
    tree: ast.Module,
    rel_path: str,
) -> list[tuple[str, int, str, tuple[str, ...]]]:
    """Return ``(rel_path, lineno, cls_name, deleted_names)`` for no-op ``del`` of ``ctx.saved_tensors``."""
    torch_names, autograd_mod_names, fn_cls_names = _collect_autograd_fn_aliases(tree)
    autograd_classes: set[str] = set(fn_cls_names)
    changed = True
    while changed:
        changed = False
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.ClassDef)
                and node.name not in autograd_classes
                and _is_autograd_fn_subclass(node, torch_names, autograd_mod_names, autograd_classes)
            ):
                autograd_classes.add(node.name)
                changed = True

    violations: list[tuple[str, int, str, tuple[str, ...]]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef) or node.name not in autograd_classes:
            continue
        for item in node.body:
            if not isinstance(item, ast.FunctionDef) or item.name != "backward":
                continue
            pos_args = list(item.args.posonlyargs) + list(item.args.args)
            is_clsmethod = any(
                isinstance(d, ast.Name) and d.id == "classmethod" for d in item.decorator_list
            )
            ctx_idx = 1 if is_clsmethod else 0
            if len(pos_args) <= ctx_idx:
                continue
            ctx_name = pos_args[ctx_idx].arg
            cls_name = node.name

            def bind_non_saved(
                target: ast.AST,
                saved: set[str],
                aliases: set[str],
                reassigned: set[str],
            ) -> None:
                for name, _ in _extract_assign_target_names(target):
                    if name in saved:
                        reassigned.add(name)
                    aliases.discard(name)

            def bind_target_from_expr(
                target: ast.AST,
                value: ast.AST | None,
                saved: set[str],
                aliases: set[str],
                reassigned: set[str],
            ) -> None:
                if (
                    isinstance(target, (ast.Tuple, ast.List))
                    and isinstance(value, (ast.Tuple, ast.List))
                    and len(target.elts) == len(value.elts)
                    and not any(isinstance(e, ast.Starred) for e in (*target.elts, *value.elts))
                ):
                    for t_elt, v_elt in zip(target.elts, value.elts, strict=True):
                        bind_target_from_expr(t_elt, v_elt, saved, aliases, reassigned)
                    return
                is_saved, is_seq = _classify_saved_tensors_rhs(value, ctx_name, aliases)
                if is_saved:
                    is_unpack = isinstance(target, (ast.Tuple, ast.List))
                    for name, is_star in _extract_assign_target_names(target):
                        saved.add(name)
                        reassigned.discard(name)
                        if (not is_unpack and is_seq) or (is_unpack and is_star and is_seq):
                            aliases.add(name)
                        else:
                            aliases.discard(name)
                else:
                    bind_non_saved(target, saved, aliases, reassigned)

            def walk_expr_named(
                expr: ast.AST | None,
                saved: set[str],
                aliases: set[str],
                reassigned: set[str],
            ) -> None:
                if expr is None:
                    return
                for sub in ast.walk(expr):
                    if isinstance(sub, ast.NamedExpr):
                        bind_target_from_expr(sub.target, sub.value, saved, aliases, reassigned)

            def walk_block(
                stmts: list[ast.stmt],
                saved: set[str],
                aliases: set[str],
                reassigned: set[str],
            ) -> None:
                for st in stmts:
                    if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        continue
                    if isinstance(st, ast.Assign):
                        walk_expr_named(st.value, saved, aliases, reassigned)
                        for tgt in st.targets:
                            bind_target_from_expr(tgt, st.value, saved, aliases, reassigned)
                    elif isinstance(st, ast.AnnAssign):
                        walk_expr_named(st.value, saved, aliases, reassigned)
                        if st.value is not None:
                            bind_target_from_expr(st.target, st.value, saved, aliases, reassigned)
                    elif isinstance(st, ast.AugAssign):
                        walk_expr_named(st.value, saved, aliases, reassigned)
                        bind_non_saved(st.target, saved, aliases, reassigned)
                    elif isinstance(st, ast.Delete):
                        bad: list[str] = []
                        for tgt in st.targets:
                            if isinstance(tgt, ast.Name):
                                if tgt.id in saved and tgt.id not in reassigned:
                                    bad.append(tgt.id)
                                saved.discard(tgt.id)
                                aliases.discard(tgt.id)
                                reassigned.discard(tgt.id)
                        if bad:
                            violations.append((rel_path, st.lineno, cls_name, tuple(bad)))
                    elif isinstance(st, ast.If):
                        walk_expr_named(st.test, saved, aliases, reassigned)
                        s1, a1, r1 = saved.copy(), aliases.copy(), reassigned.copy()
                        walk_block(st.body, s1, a1, r1)
                        s2, a2, r2 = saved.copy(), aliases.copy(), reassigned.copy()
                        walk_block(st.orelse, s2, a2, r2)
                        b1_live = not _block_always_terminates(st.body)
                        b2_live = not _block_always_terminates(st.orelse)
                        if b1_live and b2_live:
                            saved.clear()
                            saved.update(s1 | s2)
                            aliases.clear()
                            aliases.update(a1 | a2)
                            reassigned.clear()
                            reassigned.update(r1 | r2)
                        elif b1_live:
                            saved.clear()
                            saved.update(s1)
                            aliases.clear()
                            aliases.update(a1)
                            reassigned.clear()
                            reassigned.update(r1)
                        elif b2_live:
                            saved.clear()
                            saved.update(s2)
                            aliases.clear()
                            aliases.update(a2)
                            reassigned.clear()
                            reassigned.update(r2)
                        else:
                            return
                    elif isinstance(st, (ast.For, ast.AsyncFor)):
                        walk_expr_named(st.iter, saved, aliases, reassigned)
                        bind_non_saved(st.target, saved, aliases, reassigned)
                        s1, a1, r1 = saved.copy(), aliases.copy(), reassigned.copy()
                        walk_block(st.body, s1, a1, r1)
                        s2, a2, r2 = saved.copy(), aliases.copy(), reassigned.copy()
                        walk_block(st.orelse, s2, a2, r2)
                        saved.update(s1 | s2)
                        aliases.update(a1 | a2)
                        reassigned.update(r1 | r2)
                    elif isinstance(st, ast.While):
                        walk_expr_named(st.test, saved, aliases, reassigned)
                        s1, a1, r1 = saved.copy(), aliases.copy(), reassigned.copy()
                        walk_block(st.body, s1, a1, r1)
                        s2, a2, r2 = saved.copy(), aliases.copy(), reassigned.copy()
                        walk_block(st.orelse, s2, a2, r2)
                        saved.update(s1 | s2)
                        aliases.update(a1 | a2)
                        reassigned.update(r1 | r2)
                    elif isinstance(st, (ast.With, ast.AsyncWith)):
                        for wi in st.items:
                            walk_expr_named(wi.context_expr, saved, aliases, reassigned)
                            if wi.optional_vars is not None:
                                bind_non_saved(wi.optional_vars, saved, aliases, reassigned)
                        walk_block(st.body, saved, aliases, reassigned)
                    elif isinstance(st, ast.Try):
                        s_try, a_try, r_try = saved.copy(), aliases.copy(), reassigned.copy()
                        walk_block(st.body, s_try, a_try, r_try)
                        surviving: list[tuple[set[str], set[str], set[str]]] = []
                        if not _block_always_terminates(st.body):
                            s_else, a_else, r_else = s_try.copy(), a_try.copy(), r_try.copy()
                            walk_block(st.orelse, s_else, a_else, r_else)
                            if not _block_always_terminates(st.orelse):
                                surviving.append((s_else, a_else, r_else))
                        for handler in st.handlers:
                            sh = (saved | s_try).copy()
                            ah = (aliases | a_try).copy()
                            rh = (reassigned | r_try).copy()
                            if handler.name:
                                if handler.name in sh:
                                    rh.add(handler.name)
                                ah.discard(handler.name)
                            walk_block(handler.body, sh, ah, rh)
                            if not _block_always_terminates(handler.body):
                                surviving.append((sh, ah, rh))
                        if surviving:
                            saved.clear()
                            aliases.clear()
                            reassigned.clear()
                            for sb, ab, rb in surviving:
                                saved.update(sb)
                                aliases.update(ab)
                                reassigned.update(rb)
                        walk_block(st.finalbody, saved, aliases, reassigned)
                        if not surviving or _block_always_terminates(st.finalbody):
                            return
                    elif isinstance(st, ast.Expr):
                        walk_expr_named(st.value, saved, aliases, reassigned)

            walk_block(item.body, set(), set(), set())
    return violations


def test_no_noop_del_of_ctx_saved_tensors() -> None:
    """Forbid no-op ``del`` of unreassigned ``ctx.saved_tensors`` bindings across ``src/invariant_kernel/``."""
    synthetic = (
        "import torch\n"
        "class _BadFn(torch.autograd.Function):\n"
        "    @staticmethod\n"
        "    def backward(ctx, dy):\n"
        "        saved_all = ctx.saved_tensors\n"
        "        head = saved_all[:3]\n"
        "        x, w, idx = head\n"
        "        y: torch.Tensor = saved_all[2]\n"
        "        tmp = dy + 1\n"
        "        if ctx.flag:\n"
        "            if w is None:\n"
        "                w = dequant()\n"
        "            del w, tmp, x\n"
        "        else:\n"
        "            del w, y\n"
        "        del saved_all\n"
        "        return None\n"
    )
    synth_hits = _find_noop_saved_tensor_dels_in_ast(ast.parse(synthetic), "synthetic.py")
    assert [names for _, _, _, names in synth_hits] == [
        ("x",),
        ("w", "y"),
        ("saved_all",),
    ], f"Unexpected synthetic AST saved-tensor del hits: {synth_hits}"

    violations: list[str] = []
    for py_path in _rglob_py(SRC_ROOT):
        text = _read_path(py_path)
        if "saved_tensors" not in text or "del" not in text:
            continue
        rel = py_path.relative_to(SRC_ROOT).as_posix()
        for rel_file, lineno, cls_name, names in _find_noop_saved_tensor_dels_in_ast(
            _parse_ast(py_path), rel
        ):
            violations.append(f"{rel_file}:{lineno}:{cls_name}.backward -> del {', '.join(names)}")
    assert not violations, (
        "No-op `del` of unreassigned `ctx.saved_tensors` binding(s) in autograd.Function.backward "
        "(C++ PyNode retains saved_variables_ until backward returns; only `del` reassigned locals "
        "or newly allocated intermediates):\n  " + "\n  ".join(violations)
    )


def test_qwen_complete_moe_routed_state_omits_duplicate_input_and_expert_weights(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ensure Qwen3.5/3.8 _CompleteMoE with routed_state does not pin duplicate input or 3D expert weights."""
    from types import SimpleNamespace

    import torch

    from invariant_kernel.integrations.transformers import moe_backward
    from invariant_kernel.integrations.transformers.qwen3_5 import modeling as q35_mod
    from invariant_kernel.integrations.transformers.qwen3_8 import modeling as q38_mod

    for rel, cls_name, forbidden_args in (
        (
            "src/invariant_kernel/integrations/transformers/qwen3_5/modeling.py",
            "_CompleteMoE",
            {"hidden_states", "parameters", "expert_gate_up_weight", "expert_down_weight"},
        ),
        (
            "src/invariant_kernel/integrations/transformers/qwen3_8/modeling.py",
            "_CompleteMoE",
            {"x", "x_flat", "parameters", "w13", "w2"},
        ),
    ):
        tree = _parse_ast(REPO_ROOT / rel)
        cls_node = next(
            n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls_name
        )
        fwd_node = next(
            n for n in cls_node.body if isinstance(n, ast.FunctionDef) and n.name == "forward"
        )
        state_saves = [
            sub
            for sub in ast.walk(fwd_node)
            if isinstance(sub, ast.Call)
            and isinstance(sub.func, ast.Attribute)
            and sub.func.attr == "save_for_backward"
            and any(isinstance(a, ast.Starred) and "routed_state" in ast.unparse(a) for a in sub.args)
        ]
        assert state_saves, f"{rel}:{cls_name}.forward missing routed_state save_for_backward call"
        for call in state_saves:
            arg_names = {
                (a.value.id if isinstance(a, ast.Starred) and isinstance(a.value, ast.Name) else a.id)
                for a in call.args
                if isinstance(a, ast.Name)
                or (isinstance(a, ast.Starred) and isinstance(a.value, ast.Name))
            }
            overlap = arg_names & forbidden_args
            assert not overlap, (
                f"{rel}:{call.lineno} saves duplicate input/3D expert weights alongside routed_state: {overlap}"
            )

    for mod, vjp_target, hidden in (
        (q35_mod, (moe_backward, "dispatch_qwen_moe_vjp"), 16),
        (q38_mod, (q38_mod, "qwen38_moe_vjp"), 16),
    ):
        x_flat = torch.randn((6, hidden), dtype=torch.bfloat16)
        w13_b = torch.randn((4, 8, hidden), dtype=torch.bfloat16)
        w2_b = torch.randn((4, hidden, 4), dtype=torch.bfloat16)
        router = torch.randn((4, hidden), dtype=torch.float32)
        sg = torch.randn((4, hidden), dtype=torch.float32)
        su = torch.randn((4, hidden), dtype=torch.float32)
        sd = torch.randn((hidden, 4), dtype=torch.float32)
        ss = torch.randn((1, hidden), dtype=torch.float32)
        ids = torch.zeros((6, 2), dtype=torch.int32)
        routed_tail = [torch.zeros((1,), dtype=torch.int32) for _ in range(7)]
        seen: list[tuple[tuple[torch.Tensor, ...], list[object]]] = []

        def _fake_vjp(saved, needs, grad_out, route_ids, *, routed_state=None):
            assert routed_state is not None and len(routed_state) == 11
            seen.append((saved, routed_state))
            return tuple(
                torch.ones_like(t) if n else None for t, n in zip(saved, needs, strict=True)
            )

        monkeypatch.setattr(vjp_target[0], vjp_target[1], _fake_vjp)
        ctx = SimpleNamespace(
            has_routed_state=True,
            input_shape=(2, 3, hidden),
            input_dtype=torch.bfloat16,
            w13_dtype=torch.float32,
            w2_dtype=torch.float32,
            expert_offset=0,
            needs_input_grad=(True,) * 8 + (False,),
            saved_tensors=(router, sg, su, sd, ss, ids, x_flat, w13_b, w2_b, *routed_tail),
        )
        grads = mod._CompleteMoE.backward(ctx, torch.ones((2, 3, hidden), dtype=torch.bfloat16))
        assert len(seen) == 1
        saved_arg, state_arg = seen[0]
        assert saved_arg[0].shape == (2, 3, hidden)
        assert saved_arg[0].data_ptr() == x_flat.data_ptr()
        assert saved_arg[2] is w13_b and saved_arg[3] is w2_b
        assert state_arg[0] is x_flat and state_arg[1] is w13_b and state_arg[2] is w2_b
        assert len(grads) == 9 and grads[8] is None
        assert grads[0].shape == (2, 3, hidden) and grads[0].dtype is torch.bfloat16
        assert grads[1].dtype is torch.float32
        assert grads[2].shape == w13_b.shape and grads[2].dtype is torch.float32
        assert grads[3].shape == w2_b.shape and grads[3].dtype is torch.float32
        assert all(g.dtype is torch.float32 for g in grads[4:8])


def _extract_base_class_name(node: ast.expr) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Subscript):
        return _extract_base_class_name(node.value)
    return ast.unparse(node)


def _find_decoder_layers_missing_gradient_checkpointing_base(
    tree: ast.AST, rel_path: str
) -> list[tuple[str, int, str, tuple[str, ...]]]:
    """Return violations for ``class *DecoderLayer`` missing ``GradientCheckpointingLayer``."""
    decoder_classes: dict[str, tuple[int, tuple[str, ...]]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name.endswith("DecoderLayer"):
            bases = tuple(_extract_base_class_name(b) for b in node.bases)
            decoder_classes[node.name] = (node.lineno, bases)

    def _inherits_gc(name: str, seen: set[str]) -> bool:
        if name in seen:
            return False
        seen.add(name)
        entry = decoder_classes.get(name)
        if entry is None:
            return False
        _, bases = entry
        for base in bases:
            if base == "GradientCheckpointingLayer":
                return True
            if base in decoder_classes and _inherits_gc(base, seen):
                return True
            if base not in decoder_classes and base.endswith("DecoderLayer"):
                return True
        return False

    violations: list[tuple[str, int, str, tuple[str, ...]]] = []
    for cls_name, (lineno, bases) in sorted(decoder_classes.items(), key=lambda kv: kv[1][0]):
        if not _inherits_gc(cls_name, set()):
            violations.append((rel_path, lineno, cls_name, bases))
    return violations


def test_transformer_decoder_layers_inherit_gradient_checkpointing_layer() -> None:
    """Every ``class *DecoderLayer`` under ``integrations/transformers/`` must inherit ``GradientCheckpointingLayer``.

    Prevents silent ``gradient_checkpointing_enable()`` bypass (where HF/VeOmni checks
    ``isinstance(module, GradientCheckpointingLayer)`` and skips bare ``nn.Module`` layers).
    """
    synthetic = (
        "from torch import nn\n"
        "from transformers.modeling_layers import GradientCheckpointingLayer\n"
        "class GoodDecoderLayer(GradientCheckpointingLayer):\n"
        "    pass\n"
        "class SubGoodDecoderLayer(GoodDecoderLayer):\n"
        "    pass\n"
        "class BadDecoderLayer(nn.Module):\n"
        "    pass\n"
        "class BareDecoderLayer(Module):\n"
        "    pass\n"
        "class HelperBlock(nn.Module):\n"
        "    pass\n"
    )
    synth_hits = _find_decoder_layers_missing_gradient_checkpointing_base(
        ast.parse(synthetic), "synthetic.py"
    )
    assert [cls_name for _, _, cls_name, _ in synth_hits] == [
        "BadDecoderLayer",
        "BareDecoderLayer",
    ], f"Unexpected synthetic DecoderLayer inheritance hits: {synth_hits}"

    transformers_root = SRC_ROOT / "integrations" / "transformers"
    violations: list[str] = []
    for py_path in _rglob_py(transformers_root):
        text = _read_path(py_path)
        if "DecoderLayer" not in text:
            continue
        rel = py_path.relative_to(SRC_ROOT).as_posix()
        for rel_file, lineno, cls_name, bases in _find_decoder_layers_missing_gradient_checkpointing_base(
            _parse_ast(py_path), rel
        ):
            violations.append(f"{rel_file}:{lineno}:class {cls_name}({', '.join(bases)})")
    assert not violations, (
        "Transformer `*DecoderLayer` class(es) must inherit `GradientCheckpointingLayer` "
        "so HF/VeOmni `gradient_checkpointing_enable()` activates cleanly instead of silently "
        "skipping the layer:\n  " + "\n  ".join(violations)
    )


def test_precompile_deepseek_v41_shapes_and_aot_coverage() -> None:
    """``tools/precompile_kernels.py`` DeepSeek-V4.1 suites cover exact geometry, backward, and SM100 AOT."""
    import inspect

    from invariant_kernel.kernels.common.fp8.backward import sm100_fp8_linear_backward
    from invariant_kernel.kernels.common.fp8.moe_backward import sm100_fp8_swiglu_moe_backward
    from invariant_kernel.kernels.common.fp8.shared_expert import (
        _get_pack_shared_gate_up_sm100_runner,
    )
    from invariant_kernel.kernels.deepseek_v41.compressor import dsv41_compressor_forward
    from invariant_kernel.kernels.deepseek_v41.ep_tree import (
        dsv41_bf16_row_parallel_tree_forward,
        dsv41_fp8_row_parallel_tree_forward,
    )

    precompile_path = REPO_ROOT / "tools" / "precompile_kernels.py"
    tree = _parse_ast(precompile_path)
    fns = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}

    # 1. _precompile_deepseek_v41_linear: exact DeepSeek-V4.1 shapes, FP8 backward, TP={2,4,8} tree.
    lin_src = ast.unparse(fns["_precompile_deepseek_v41_linear"])
    for required in (
        "sm100_fp8_linear_backward",
        "force_fp8=True",
        "(q_lora, h)",
        "(64 * head_dim, q_lora)",
        "(128, head_dim)",
        "(engram_out, engram_in)",
        "(spec.o_lora_rank, 4096)",
        "for leaves in (2, 4, 8):",
    ):
        assert required in lin_src, f"_precompile_deepseek_v41_linear missing `{required}`"
    for stale in ("(32768, h)", "(128, h)", "(1024, h)", "(576, h)"):
        assert stale not in lin_src, f"_precompile_deepseek_v41_linear retains stale shape `{stale}`"

    # 2. _precompile_deepseek_v41_moe: pack_shared_gate_up runner + authentic (local_e, 2*inter, h) bwd.
    moe_src = ast.unparse(fns["_precompile_deepseek_v41_moe"])
    assert "_get_pack_shared_gate_up_sm100_runner()" in moe_src
    assert "(local_e, 2 * inter, h)" in moe_src and "(local_e, h, inter)" in moe_src
    assert "(8, 2 * 512, 512)" not in moe_src

    # 3. _precompile_deepseek_v41_norm_rope_router: t=8192 (> 6144) warms bn=128 CuTe AOT kernels.
    router_src = ast.unparse(fns["_precompile_deepseek_v41_norm_rope_router"])
    assert "8192" in router_src, "_precompile_deepseek_v41_norm_rope_router must probe t > 6144 (8192)"

    # 4. _precompile_deepseek_v41_indexer: warms compressor backward for ratio=2 and ratio=1.
    idx_src = ast.unparse(fns["_precompile_deepseek_v41_indexer"])
    assert "y_c2 = dsv41_compressor_forward(" in idx_src and "y_c2.sum().backward()" in idx_src
    assert "y_c1 = dsv41_compressor_forward(" in idx_src and "y_c1.sum().backward()" in idx_src

    # 5. Live callable signature binding checks (CPU-only, zero GPU allocation).
    assert callable(_get_pack_shared_gate_up_sm100_runner)
    inspect.signature(sm100_fp8_linear_backward).bind(
        None, None, None, need_x=True, need_w=True, force_fp8=True
    )
    inspect.signature(sm100_fp8_swiglu_moe_backward).bind(
        None, None, None, None, None, None, swiglu_limit=10.0
    )
    inspect.signature(dsv41_fp8_row_parallel_tree_forward).bind(None, None, tp_tree_leaves=8)
    inspect.signature(dsv41_bf16_row_parallel_tree_forward).bind(None, None, tp_tree_leaves=8)
    inspect.signature(dsv41_compressor_forward).bind(None, None, None, None, ratio=2)


def test_deepseek_v41_triton_do_not_specialize_excludes_inner_dims_and_strides() -> None:
    """DeepSeek-V4.1 Triton ``do_not_specialize`` must never list inner feature dims or strides (LDG.128)."""
    dsv41_kernels_dir = REPO_ROOT / "src" / "invariant_kernel" / "kernels" / "deepseek_v41"
    assert dsv41_kernels_dir.is_dir()

    forbidden_inner = frozenset(
        {
            "D",
            "K",
            "INTER",
            "INTERMEDIATE",
            "NUM_CHUNKS",
            "HC_DIM",
            "d_dim",
            "n_cols",
            "k_cols",
            "bt_cols",
            "all_token_ids_cols",
            "heads",
            "head_dim",
        }
    )
    outer_m_chunk_kernels = frozenset({"_mhc_norm_linear_bwd_dw_partial_kernel"})
    sinkhorn_outer_n_kernels = frozenset(
        {
            "_mhc_split_sinkhorn_fwd_kernel",
            "_mhc_sinkhorn_replay_states_kernel",
            "_mhc_split_sinkhorn_bwd_kernel",
            "_mhc_split_sinkhorn_bwd_fused_kernel",
        }
    )

    violations: list[str] = []
    for py_path in sorted(dsv41_kernels_dir.glob("*.py")):
        rel = py_path.relative_to(REPO_ROOT).as_posix()
        tree = _parse_ast(py_path)
        for node in ast.walk(tree):
            if not isinstance(node, ast.FunctionDef):
                continue
            for dec in node.decorator_list:
                if not (
                    isinstance(dec, ast.Call)
                    and isinstance(dec.func, ast.Attribute)
                    and dec.func.attr == "jit"
                ):
                    continue
                for kw in dec.keywords:
                    if kw.arg != "do_not_specialize":
                        continue
                    dns = set(ast.literal_eval(kw.value))
                    bad: set[str] = set(dns & forbidden_inner)
                    bad.update(
                        arg
                        for arg in dns
                        if "stride" in arg.lower() or arg.startswith("s_")
                    )
                    if node.name not in outer_m_chunk_kernels and "M_CHUNK" in dns:
                        bad.add("M_CHUNK")
                    if node.name not in sinkhorn_outer_n_kernels and "N" in dns:
                        bad.add("N")
                    if bad:
                        violations.append(
                            f"{rel}:{kw.lineno} ({node.name}): forbidden inner/stride args in "
                            f"do_not_specialize: {sorted(bad)}"
                        )

    assert not violations, (
        "Triton do_not_specialize must restrict to outer dynamic row/token counts "
        "(removing inner dims & strides preserves LDG.128/STG.128 vectorization):\n  "
        + "\n  ".join(violations)
    )

