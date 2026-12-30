# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Zero-hardcode CPU model-onboarding, cache-parity, FLA-NB, and VeOmni-compat guards.

Auto-discovers models from ``configs/rl/models/*.yaml``, phase build dirs from
``src/invariant_kernel/kernels/``, unused-``NB`` Triton kernels from installed
``fla``, and ``model_engine == "veomni"`` arms from ``configs/rl/recipes/`` so
every future model or upstream upgrade is guarded without hardcoded allowlists.
"""

from __future__ import annotations

import ast
import importlib
import importlib.util
import multiprocessing
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
import tomllib
from typing import Any

import pytest
import yaml

from _abi.tiny_models import REGISTERED_SPECS
from _shared.loaders import load_test_module
from entry.rl.main import CONFIGS_RL_ROOT, compose_recipe
from entry.rl.validate import ALLOWED_PURE_IO_ENV_VARS, KNOWN_ARMS, REPO_ROOT

_TOOLS_DIR = str(REPO_ROOT / "tools")
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

import precompile_kernels as pk  # noqa: E402

DYNAMIC_BATCHING_MODEL_SPECS = load_test_module(
    "contracts/test_dynamic_batching_contracts.py"
).DYNAMIC_BATCHING_MODEL_SPECS
e2e_lifecycle = load_test_module("verl/test_e2e_tiny_model_lifecycle.py")

_PHASE_BUILD_DIR_RE = re.compile(r"^[A-Z0-9_]+_PHASE_BUILD_DIR$")


def _discover_models() -> list[str]:
    models = sorted(p.stem for p in (CONFIGS_RL_ROOT / "models").glob("*.yaml"))
    assert models, f"No model YAML profiles found under {CONFIGS_RL_ROOT / 'models'}"
    return models


def _discover_phase_build_dir_env_vars() -> set[str]:
    """AST-scan ``src/invariant_kernel/kernels/`` for ``*_PHASE_BUILD_DIR`` env keys."""
    kernels_root = REPO_ROOT / "src" / "invariant_kernel" / "kernels"
    found: set[str] = set()
    for py_path in sorted(kernels_root.rglob("*.py")):
        src = py_path.read_text(encoding="utf-8", errors="ignore")
        if "_PHASE_BUILD_DIR" not in src:
            continue
        tree = ast.parse(src, filename=str(py_path))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and _PHASE_BUILD_DIR_RE.match(node.value)
            ):
                found.add(node.value)
    return found


def _scan_installed_fla_unused_nb_kernels() -> list[tuple[str, str]]:
    """Independent AST scan of installed ``fla`` for ``@*autotune(key=[..., 'NB'])``
    kernels that have zero body references to ``NB``.
    """
    spec = importlib.util.find_spec("fla")
    if spec is None or not spec.submodule_search_locations:
        return []
    root = Path(next(iter(spec.submodule_search_locations))).resolve()
    hits: list[tuple[str, str]] = []
    for py_path in sorted(root.rglob("*.py")):
        src = py_path.read_text(encoding="utf-8", errors="ignore")
        if "'NB'" not in src and '"NB"' not in src:
            continue
        tree = ast.parse(src, filename=str(py_path))
        rel_mod = "fla." + ".".join(py_path.relative_to(root).with_suffix("").parts)
        if rel_mod.endswith(".__init__"):
            rel_mod = rel_mod[:-9]
        for node in ast.walk(tree):
            if not isinstance(node, ast.FunctionDef):
                continue
            has_nb_key = False
            for dec in node.decorator_list:
                if not isinstance(dec, ast.Call):
                    continue
                callee = (
                    dec.func.attr
                    if isinstance(dec.func, ast.Attribute)
                    else (dec.func.id if isinstance(dec.func, ast.Name) else "")
                )
                if "autotune" not in callee:
                    continue
                for kw in dec.keywords:
                    if kw.arg == "key" and isinstance(kw.value, (ast.List, ast.Tuple)):
                        if any(
                            isinstance(e, ast.Constant) and e.value == "NB"
                            for e in kw.value.elts
                        ):
                            has_nb_key = True
            if not has_nb_key:
                continue
            nb_refs = [
                n.lineno
                for n in ast.walk(ast.Module(body=node.body, type_ignores=[]))
                if isinstance(n, ast.Name) and n.id == "NB"
            ]
            if not nb_refs:
                hits.append((rel_mod, node.name))
    return hits


def test_every_model_registered_across_all_onboarding_registries() -> None:
    """Every model in ``configs/rl/models/*.yaml`` must appear in all onboarding registries."""
    from invariant_kernel.support import MODEL_SUPPORT_MATRIX

    models = _discover_models()
    tiny_names = {s.name for s in REGISTERED_SPECS}
    dyn_names = {s.name for s in DYNAMIC_BATCHING_MODEL_SPECS}
    campaigns_dir = REPO_ROOT / "tools" / "kernel_benchmark" / "campaigns"

    recipe_models: dict[str, list[str]] = {m: [] for m in models}
    for recipe_path in sorted((CONFIGS_RL_ROOT / "recipes").glob("*.yaml")):
        doc = yaml.safe_load(recipe_path.read_text(encoding="utf-8")) or {}
        defaults = [str(item) for item in (doc.get("defaults") or doc.get("extends") or ())]
        for m in models:
            if f"models/{m}" in defaults or f"models/{m}.yaml" in defaults:
                recipe_models[m].append(recipe_path.stem)

    missing: list[str] = []
    for m in models:
        if m not in MODEL_SUPPORT_MATRIX:
            missing.append(f"{m}: missing from src/invariant_kernel/support.py:MODEL_SUPPORT_MATRIX")
        if m not in tiny_names:
            missing.append(f"{m}: missing from tests/_abi/tiny_models.py:REGISTERED_SPECS")
        if m not in dyn_names:
            missing.append(
                f"{m}: missing from tests/contracts/test_dynamic_batching_contracts.py:DYNAMIC_BATCHING_MODEL_SPECS"
            )
        if m not in pk.MODEL_SUITES:
            missing.append(f"{m}: missing from tools/precompile_kernels.py:MODEL_SUITES")
        else:
            selected = pk.resolve_selected_suites(m)
            if not selected:
                missing.append(f"{m}: resolve_selected_suites({m!r}) returned empty plan")
            for pair in selected:
                if pair not in pk._SUITE_RUNNERS:
                    missing.append(f"{m}: suite {pair!r} missing from tools/precompile_kernels.py:_SUITE_RUNNERS")
        campaign_toml = campaigns_dir / f"{m}.toml"
        if not campaign_toml.is_file():
            missing.append(f"{m}: missing benchmark campaign {campaign_toml.relative_to(REPO_ROOT)}")
        else:
            parsed_camp = tomllib.loads(campaign_toml.read_text(encoding="utf-8"))
            enabled_fams = [
                fam for fam in parsed_camp.get("family", ()) if fam.get("enabled", True)
            ]
            if not enabled_fams:
                missing.append(
                    f"{m}: benchmark campaign {campaign_toml.relative_to(REPO_ROOT)} has 0 enabled families"
                )
        if not recipe_models[m]:
            missing.append(f"{m}: no recipe in configs/rl/recipes/ references models/{m}")

    assert not missing, "Model onboarding registry gaps:\n" + "\n".join(missing)


def test_cache_env_single_source_of_truth_parity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Canonical cache env vars must match across precompile_kernels, base.yaml, and E2E lifecycle."""
    canonical = pk.resolve_cache_paths(environ={}).env_vars

    # 1. Zero legacy *_PHASE_BUILD_DIR env vars remain in kernels/; XDG_CACHE_HOME is the canonical cache root.
    kernel_phase_dirs = _discover_phase_build_dir_env_vars()
    assert not kernel_phase_dirs, (
        f"Legacy *_PHASE_BUILD_DIR env var(s) still present in src/invariant_kernel/kernels/: {sorted(kernel_phase_dirs)}"
    )
    assert "XDG_CACHE_HOME" in canonical, "precompile_kernels.resolve_cache_paths must include XDG_CACHE_HOME"

    # 2. configs/rl/base.yaml must carry exact key+value parity with resolve_cache_paths().
    base_doc = yaml.safe_load((CONFIGS_RL_ROOT / "base.yaml").read_text(encoding="utf-8"))
    base_env = base_doc["ray_kwargs"]["ray_init"]["runtime_env"]["env_vars"]
    base_drift = [
        f"{k}: base.yaml={base_env.get(k)!r} vs canonical={v!r}"
        for k, v in sorted(canonical.items())
        if (
            str(Path(base_env[k]).expanduser().resolve())
            if isinstance(base_env.get(k), str) and base_env[k].startswith("~")
            else base_env.get(k)
        )
        != v
    ]
    assert not base_drift, "Cache env drift between precompile_kernels and configs/rl/base.yaml:\n" + "\n".join(
        base_drift
    )

    # 3. tests/verl/test_e2e_tiny_model_lifecycle.py must invoke _apply_lifecycle_cache_env and populate every key.
    lifecycle_path = REPO_ROOT / "tests" / "verl" / "test_e2e_tiny_model_lifecycle.py"
    lifecycle_tree = ast.parse(lifecycle_path.read_text(encoding="utf-8"), filename=str(lifecycle_path))
    test_fns = [
        n
        for n in lifecycle_tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "test_e2e_tiny_model_lifecycle"
    ]
    assert len(test_fns) == 1
    calls_helper = any(
        isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "_apply_lifecycle_cache_env"
        for n in ast.walk(test_fns[0])
    )
    assert calls_helper, "test_e2e_tiny_model_lifecycle must call _apply_lifecycle_cache_env()"

    fake_root = tmp_path / "rl_cache"
    fake_root.mkdir(parents=True)
    expected_tmp = pk.resolve_cache_paths(
        aot_dir=fake_root / "cute_aot",
        cache_root=fake_root,
        environ={},
    ).env_vars
    for key in (*expected_tmp.keys(), "VLLM_DISABLE_COMPILE_CACHE"):
        monkeypatch.delenv(key, raising=False)

    applied = e2e_lifecycle._apply_lifecycle_cache_env(monkeypatch, cache_root=fake_root)
    assert os.environ.get("VLLM_DISABLE_COMPILE_CACHE") == "1"
    lifecycle_drift = [
        f"{k}: applied={applied.get(k)!r} env={os.environ.get(k)!r} vs canonical={v!r}"
        for k, v in sorted(expected_tmp.items())
        if applied.get(k) != v or os.environ.get(k) != v
    ]
    assert not lifecycle_drift, (
        "Cache env drift in tests/verl/test_e2e_tiny_model_lifecycle.py:\n" + "\n".join(lifecycle_drift)
    )

    # 4. tools/init_rl_node.sh must define the exact same cache env vars in both
    # export_cache_env() and step_precompile's env invocation, plus matching subdirs.
    init_text = (REPO_ROOT / "tools" / "init_rl_node.sh").read_text(encoding="utf-8")
    default_root_str = str(pk.resolve_cache_paths(environ={}).cache_root)

    export_block_match = re.search(
        r"export_cache_env\(\)\s*\{(.*?)\n\}", init_text, flags=re.DOTALL
    )
    assert export_block_match is not None, "Missing export_cache_env() in tools/init_rl_node.sh"
    export_vars: dict[str, str] = {}
    for m in re.finditer(
        r'^\s*export\s+([A-Z0-9_]+)="([^"]*)"', export_block_match.group(1), flags=re.MULTILINE
    ):
        export_vars[m.group(1)] = m.group(2).replace("$cache_root", default_root_str)

    precompile_block_match = re.search(
        r"step_precompile\(\)\s*\{(.*?)\n\}", init_text, flags=re.DOTALL
    )
    assert precompile_block_match is not None, "Missing step_precompile() in tools/init_rl_node.sh"
    precompile_vars: dict[str, str] = {}
    for m in re.finditer(
        r'^\s*"([A-Z0-9_]+)=([^"]*)"', precompile_block_match.group(1), flags=re.MULTILINE
    ):
        precompile_vars[m.group(1)] = m.group(2).replace("$cache_root", default_root_str)

    for section_label, parsed in (
        ("export_cache_env()", export_vars),
        ("step_precompile() env", precompile_vars),
    ):
        init_drift = [
            f"{k}: {section_label}={parsed.get(k)!r} vs canonical={v!r}"
            for k, v in sorted(canonical.items())
            if parsed.get(k) != v
        ]
        assert not init_drift, (
            f"Cache env drift between precompile_kernels and tools/init_rl_node.sh {section_label}:\n"
            + "\n".join(init_drift)
        )

    subdirs_match = re.search(
        r"cache_subdirs=\((.*?)\)", init_text, flags=re.DOTALL
    )
    assert subdirs_match is not None, "Missing cache_subdirs array in tools/init_rl_node.sh"
    declared_subdirs = set(subdirs_match.group(1).split())
    expected_subdirs = {
        Path(v).name
        for k, v in canonical.items()
        if k.endswith(("_DIR", "_PATH", "_ROOT"))
    }
    missing_subdirs = sorted(expected_subdirs - declared_subdirs)
    assert not missing_subdirs, (
        f"tools/init_rl_node.sh cache_subdirs missing canonical cache dirs: {missing_subdirs}"
    )

    # 5. tools/run_3arm_rl_suite.sh export_runtime_env() must also match every canonical cache env var
    # plus VERL_FILE_LOGGER_ROOT.
    suite_text = (REPO_ROOT / "tools" / "run_3arm_rl_suite.sh").read_text(encoding="utf-8")
    suite_block = re.search(r"export_runtime_env\(\)\s*\{(.*?)\n\}", suite_text, flags=re.DOTALL)
    assert suite_block is not None, "Missing export_runtime_env() in tools/run_3arm_rl_suite.sh"
    suite_vars: dict[str, str] = {}
    for m in re.finditer(
        r'^\s*export\s+([A-Z0-9_]+)="([^"]*)"', suite_block.group(1), flags=re.MULTILINE
    ):
        suite_vars[m.group(1)] = m.group(2).replace("$cache_root", default_root_str)
    suite_drift = [
        f"{k}: run_3arm_rl_suite.sh={suite_vars.get(k)!r} vs canonical={v!r}"
        for k, v in sorted(canonical.items())
        if suite_vars.get(k) != v
    ]
    assert not suite_drift, (
        "Cache env drift between precompile_kernels and tools/run_3arm_rl_suite.sh export_runtime_env():\n"
        + "\n".join(suite_drift)
    )
    assert suite_vars.get("VERL_FILE_LOGGER_ROOT") == f"{default_root_str}/file_logger"


def test_all_installed_fla_unused_nb_kernels_canonicalized_without_shrinking_configs() -> None:
    """Every installed FLA @*autotune(key=[..., 'NB']) kernel with 0 body NB refs is canonicalized.

    Consolidated fresh-subprocess guard covering:
      1. Single-scan ``lru_cache`` behavior on fresh import + explicit canonicalize call.
      2. Full installed FLA AST scan parity and ``_FLA_UNUSED_NB_KERNELS`` subset parity.
      3. ``_invariant_rl_nb_canonicalized`` marker and intact native autotune config pools
         (``len(at.configs) > 1``, unpolluted by earlier Arm 2 ``pin_fla_autotune_configs()``).
    """
    if importlib.util.find_spec("fla") is None:
        return

    discovered = _scan_installed_fla_unused_nb_kernels()
    assert discovered, "Expected >=1 installed FLA autotune kernel with unused NB key"

    # Run in a single fresh subprocess so earlier Arm 2 tests calling pin_fla_autotune_configs()
    # in this pytest process cannot contaminate the native Arm 1 config-pool or cache-miss checks.
    code = (
        "import importlib\n"
        "from invariant_kernel.integrations.veomni import verl_default\n"
        f"discovered = {discovered!r}\n"
        "verl_default.canonicalize_fla_unused_nb_keys()\n"
        "info = verl_default.discover_fla_unused_nb_kernels.cache_info()\n"
        "assert info.misses == 1, f'expected 1 AST scan miss, got {info}'\n"
        "assert info.hits >= 2, f'expected >=2 cache hits, got {info}'\n"
        "actual = set(verl_default.discover_fla_unused_nb_kernels())\n"
        "assert set(discovered).issubset(actual), f'missing: {set(discovered) - actual}'\n"
        "cached_targets = set(verl_default._FLA_UNUSED_NB_KERNELS)\n"
        "assert cached_targets, 'expected non-empty _FLA_UNUSED_NB_KERNELS'\n"
        "assert cached_targets.issubset(actual), f'_FLA_UNUSED_NB_KERNELS drift: {cached_targets - actual}'\n"
        "failures = []\n"
        "for mod_name, kernel_name in sorted(set(discovered) | cached_targets):\n"
        "    mod = importlib.import_module(mod_name)\n"
        "    kernel = getattr(mod, kernel_name, None)\n"
        "    at = verl_default._unwrap_autotuner(kernel)\n"
        "    if at is None:\n"
        "        failures.append(f'{mod_name}.{kernel_name}: missing Autotuner')\n"
        "        continue\n"
        "    if not getattr(at, '_invariant_rl_nb_canonicalized', False):\n"
        "        failures.append(f'{mod_name}.{kernel_name}: unused NB key not canonicalized')\n"
        "    if len(getattr(at, 'configs', ())) <= 1:\n"
        "        failures.append(f'{mod_name}.{kernel_name}: native autotune config pool shrunk to {len(at.configs)}')\n"
        "assert not failures, 'FLA unused-NB canonicalization failures:\\n' + '\\n'.join(failures)\n"
    )
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = str(REPO_ROOT / "src") + (
        f":{env['PYTHONPATH']}" if env.get("PYTHONPATH") else ""
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def _discover_unique_veomni_arms() -> list[tuple[str, str, str | None, dict[str, str]]]:
    """Return unique ``(label, arm, external_lib, env_vars)`` across all VeOmni recipes."""
    seen: set[tuple[str, str | None]] = set()
    arms: list[tuple[str, str, str | None, dict[str, str]]] = []
    for recipe_path in sorted((CONFIGS_RL_ROOT / "recipes").glob("*.yaml")):
        for arm in KNOWN_ARMS:
            cfg = compose_recipe(recipe_path, arm=arm).config
            if cfg.get("model_engine") != "veomni":
                continue
            ext_lib = cfg.get("actor_rollout_ref", {}).get("model", {}).get("external_lib")
            key = (arm, ext_lib)
            if key in seen:
                continue
            seen.add(key)
            env_vars = {
                str(k): str(v)
                for k, v in (
                    cfg.get("ray_kwargs", {})
                    .get("ray_init", {})
                    .get("runtime_env", {})
                    .get("env_vars", {})
                ).items()
            }
            arms.append((f"{recipe_path.stem}:{arm}", arm, ext_lib, env_vars))
    return arms


def _veomni_arm_fork_worker(
    label: str,
    ext_lib: str | None,
    env_vars: dict[str, str],
    result_queue: Any,
) -> None:
    """Fork-isolated child check verifying pinned offload/load and streaming export."""
    try:
        os.environ.update(env_vars)
        with tempfile.TemporaryDirectory(prefix="veomni_arm_check_") as tmp_dir:
            dummy = Path(tmp_dir) / "dummy.json"
            dummy.write_text("{}", encoding="utf-8")
            for var in ALLOWED_PURE_IO_ENV_VARS:
                if not os.environ.get(var):
                    if var.endswith("_DIR"):
                        os.environ[var] = tmp_dir
                    elif var.endswith("_SHA256"):
                        os.environ[var] = "0" * 64
                    else:
                        os.environ[var] = str(dummy)

            if not ext_lib:
                raise AssertionError("model_engine=='veomni' arm has empty external_lib")

            # Reset any pre-existing VeOmni compat patches inherited via fork so a
            # missing install_veomni_verl_compat() call in external_lib cannot false-pass.
            for mod_name in list(sys.modules):
                if mod_name == ext_lib or mod_name.startswith("invariant_kernel.integrations.veomni"):
                    sys.modules.pop(mod_name, None)
            if "verl.workers.engine.veomni.utils" in sys.modules:
                veomni_utils_pre = importlib.reload(sys.modules["verl.workers.engine.veomni.utils"])
                veomni_ti_pre = sys.modules.get("verl.workers.engine.veomni.transformer_impl")
                if veomni_ti_pre is not None:
                    for fn_name in (
                        "offload_veomni_model_to_cpu",
                        "load_veomni_model_to_gpu",
                        "offload_veomni_optimizer",
                        "load_veomni_optimizer",
                    ):
                        setattr(veomni_ti_pre, fn_name, getattr(veomni_utils_pre, fn_name))
                    engine_cls = getattr(veomni_ti_pre, "VeOmniEngine", None)
                    if engine_cls is not None:
                        cur_fn = getattr(engine_cls, "get_per_tensor_param", None)
                        for _ in range(8):
                            orig = getattr(cur_fn, "_original_get_per_tensor_param", None)
                            if orig is None or orig is cur_fn:
                                break
                            cur_fn = orig
                        if cur_fn is not None:
                            engine_cls.get_per_tensor_param = cur_fn
                    if getattr(veomni_utils_pre.offload_veomni_model_to_cpu, "_fast_pinned_offload_patched", False):
                        raise AssertionError("Failed to reset veomni_utils before arm import")
                    if engine_cls is not None and getattr(
                        getattr(engine_cls, "get_per_tensor_param", None),
                        "_fast_fsdp2_export_patched",
                        False,
                    ):
                        raise AssertionError("Failed to reset VeOmniEngine.get_per_tensor_param before arm import")

            importlib.import_module(ext_lib)

            import verl.workers.engine.veomni.transformer_impl as veomni_ti
            import verl.workers.engine.veomni.utils as veomni_utils

            checks = (
                ("offload_veomni_model_to_cpu", "_fast_pinned_offload_patched"),
                ("load_veomni_model_to_gpu", "_fast_pinned_load_patched"),
                ("offload_veomni_optimizer", "_fast_pinned_opt_offload_patched"),
                ("load_veomni_optimizer", "_fast_pinned_opt_load_patched"),
            )
            for fn_name, marker in checks:
                u_fn = getattr(veomni_utils, fn_name, None)
                t_fn = getattr(veomni_ti, fn_name, None)
                if u_fn is None or t_fn is None:
                    raise AssertionError(f"Missing {fn_name} on veomni_utils/veomni_ti")
                if u_fn is not t_fn:
                    raise AssertionError(f"veomni_utils.{fn_name} is not veomni_ti.{fn_name}")
                if not getattr(u_fn, marker, False):
                    raise AssertionError(f"{fn_name} missing pinned offload/load marker {marker}")

            export_fn = getattr(veomni_ti.VeOmniEngine, "get_per_tensor_param", None)
            found_fast_export = False
            cur = export_fn
            for _ in range(8):
                if cur is None:
                    break
                if getattr(cur, "_fast_fsdp2_export_patched", False):
                    found_fast_export = True
                    break
                nxt = getattr(cur, "_original_get_per_tensor_param", None)
                if nxt is None:
                    nxt = getattr(cur, "__wrapped__", None)
                if nxt is cur:
                    break
                cur = nxt
            if not found_fast_export:
                raise AssertionError(
                    "VeOmniEngine.get_per_tensor_param chain missing _fast_fsdp2_export_patched"
                )
        result_queue.put((label, None))
    except Exception as exc:  # noqa: BLE001
        result_queue.put((label, f"{type(exc).__name__}: {exc}"))


def test_veomni_arms_install_pinned_offload_and_streaming_export() -> None:
    """Every VeOmni arm must install all 4 pinned offload/load patches & streaming FSDP2 export."""
    if importlib.util.find_spec("verl") is None or importlib.util.find_spec("veomni") is None:
        return

    arms = _discover_unique_veomni_arms()
    assert arms, "Expected >=1 model_engine=='veomni' arm under configs/rl/recipes/"

    methods = multiprocessing.get_all_start_methods()
    ctx = multiprocessing.get_context("fork" if "fork" in methods else "spawn")

    workers: list[tuple[str, str | None, Any, Any]] = []
    for label, _arm, ext_lib, env_vars in arms:
        q = ctx.Queue()
        proc = ctx.Process(target=_veomni_arm_fork_worker, args=(label, ext_lib, env_vars, q))
        proc.start()
        workers.append((label, ext_lib, proc, q))

    deadline = time.monotonic() + 60.0
    failures: list[str] = []
    for label, ext_lib, proc, q in workers:
        remaining = max(0.05, deadline - time.monotonic())
        proc.join(timeout=remaining)
        if proc.is_alive():
            proc.kill()
            proc.join()
            failures.append(f"{label} ({ext_lib}): timed out after 60s")
        elif proc.exitcode != 0:
            err_detail = ""
            if not q.empty():
                _, err = q.get_nowait()
                if err is not None:
                    err_detail = f" ({err})"
            failures.append(
                f"{label} ({ext_lib}): child exited with code {proc.exitcode}{err_detail}"
            )
        elif q.empty():
            failures.append(
                f"{label} ({ext_lib}): child exited with code {proc.exitcode} and no result"
            )
        else:
            _, err = q.get_nowait()
            if err is not None:
                failures.append(f"{label} ({ext_lib}): {err}")
        q.close()
        q.join_thread()

    assert not failures, "VeOmni arm offload/export compat failures:\n" + "\n".join(failures)
