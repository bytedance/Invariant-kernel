# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Pure-CPU contract tests for the public Python/CLI API (`ops`, `nn`, facades) and `examples/` suite.

Executes with 0 skips on bare CPU (`CUDA_VISIBLE_DEVICES=""`) using only stdlib + pytest.
"""

from __future__ import annotations

import ast
from collections.abc import Sequence
import importlib.util
import json
import os
from pathlib import Path
import re
import shlex
import stat
import subprocess
import sys
import tomllib

import pytest

from _shared.repo_ast_cache import REPO_ROOT

SRC_ROOT = REPO_ROOT / "src" / "invariant_kernel"
OPS_ROOT = SRC_ROOT / "ops"
NN_ROOT = SRC_ROOT / "nn"
EXAMPLES_ROOT = REPO_ROOT / "examples"
PYPROJECT_PATH = REPO_ROOT / "pyproject.toml"
INIT_RL_NODE_SCRIPT = REPO_ROOT / "tools" / "init_rl_node.sh"

_COPYRIGHT_NEEDLE = "Copyright (c) 2026 ByteDance Ltd. and/or its affiliates"
_SPDX_NEEDLE = "SPDX-License-Identifier: MIT"
_MD_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
_INLINE_CODE_RE = re.compile(r"`([^`\n]+)`")

_FORBIDDEN_OPS_NN_IMPORT_PREFIXES: tuple[str, ...] = (
    "invariant_kernel.integrations",
    "invariant_kernel.models",
    "invariant_kernel.vllm",
    "invariant_kernel.transformers",
    "invariant_kernel.veomni",
    "vllm",
    "verl",
    "veomni",
    "transformers",
    "tools",
    "entry",
    "tests",
)
_FORBIDDEN_DEVICE_KERNEL_DECORATORS: frozenset[str] = frozenset(
    {
        "triton.jit",
        "triton.autotune",
        "triton.heuristics",
        "cute.kernel",
        "cute.jit",
        "dsl_user_op",
    }
)


def _resolve_import_targets(py_path: Path, tree: ast.Module) -> list[tuple[int, str]]:
    """Resolve absolute and relative imports inside ``py_path`` to dotted module names."""
    rel_parts = py_path.relative_to(REPO_ROOT / "src").with_suffix("").parts
    pkg_parts = rel_parts[:-1] if py_path.name == "__init__.py" else rel_parts[:-1]
    if py_path.name == "__init__.py":
        pkg_parts = rel_parts[:-1]

    resolved: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                resolved.append((node.lineno, alias.name))
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0:
                if node.module:
                    resolved.append((node.lineno, node.module))
                    for alias in node.names:
                        if alias.name != "*":
                            resolved.append((node.lineno, f"{node.module}.{alias.name}"))
            else:
                up = node.level - 1
                base_parts = pkg_parts[: len(pkg_parts) - up] if up <= len(pkg_parts) else ()
                prefix = ".".join((*base_parts, *( [node.module] if node.module else [] )))
                if prefix:
                    resolved.append((node.lineno, prefix))
                for alias in node.names:
                    if alias.name != "*":
                        target = f"{prefix}.{alias.name}" if prefix else alias.name
                        resolved.append((node.lineno, target))
    return resolved


def _decorator_dotted_name(dec: ast.expr) -> str:
    if isinstance(dec, ast.Call):
        dec = dec.func
    parts: list[str] = []
    cur: ast.expr | None = dec
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        return ".".join(reversed(parts))
    return ""


def _iter_decorator_names(tree: ast.Module) -> Sequence[tuple[int, str]]:
    found: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            for dec in node.decorator_list:
                dname = _decorator_dotted_name(dec)
                if dname:
                    found.append((dec.lineno, dname))
    return found


def test_root_import_is_zero_torch_zero_vllm_and_keeps_eager_inductor_pass() -> None:
    """`import invariant_kernel` in a fresh CPU subprocess must not load torch/vllm and must keep eager `_qwen35_moe_add_norm_pass`."""
    probe = (
        "import json, sys\n"
        "import invariant_kernel\n"
        "loaded_heavy = [m for m in ('torch', 'vllm', 'triton', 'cutlass', 'transformers', 'veomni', 'verl') if m in sys.modules]\n"
        "has_eager_pass = '_qwen35_moe_add_norm_pass' in invariant_kernel.__dict__\n"
        "public_dir = set(dir(invariant_kernel))\n"
        "loaded_after_dir = [m for m in ('torch', 'vllm', 'triton', 'cutlass') if m in sys.modules]\n"
        "print(json.dumps({\n"
        "    'loaded_heavy': loaded_heavy,\n"
        "    'loaded_after_dir': loaded_after_dir,\n"
        "    'has_eager_pass': has_eager_pass,\n"
        "    'public_dir': sorted(public_dir),\n"
        "}))\n"
    )
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": str(REPO_ROOT / "src"),
    }
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    payload = json.loads(proc.stdout.strip())
    assert payload["loaded_heavy"] == [], (
        f"`import invariant_kernel` eagerly imported heavy GPU/framework stacks: {payload['loaded_heavy']}"
    )
    assert payload["loaded_after_dir"] == [], (
        f"`dir(invariant_kernel)` eagerly imported heavy GPU/framework stacks: {payload['loaded_after_dir']}"
    )
    assert payload["has_eager_pass"] is True, (
        "`invariant_kernel.__dict__['_qwen35_moe_add_norm_pass']` must remain eagerly bound for vLLM CallableInductorPass"
    )
    expected_lazy_names = {
        "ops",
        "nn",
        "vllm",
        "transformers",
        "veomni",
        "create_vllm_llm",
        "vllm_engine_kwargs",
        "verl_hydra_overrides",
        "AutoInvariantModelForCausalLM",
        "apply_invariant_kernel",
        "compute_token_logprobs",
        "apply_invariant_kernel_to_veomni",
    }
    missing = sorted(expected_lazy_names - set(payload["public_dir"]))
    assert not missing, f"Missing public lazy exports in `dir(invariant_kernel)`: {missing}"

    forbidden_legacy_names = {
        "GEMMA4_26B_A4B_CONTRACT",
        "GEMMA4_FULL_ATTENTION_REGION_SIZE",
        "QKV_STATE_CONTRACT",
        "get_gemma4_full_attention_region_size",
    }
    leaked_legacy = sorted(
        name
        for name in payload["public_dir"]
        if name in forbidden_legacy_names
        or name.startswith("GEMMA4_")
        or "QKV_STATE_CONTRACT" in name
    )
    assert not leaked_legacy, (
        f"Legacy single-model Gemma-4 symbols must not clutter root `dir(invariant_kernel)`: {leaked_legacy}"
    )


def test_ops_and_nn_layer_boundary_and_zero_device_kernels() -> None:
    """`ops/` and `nn/` must exist, stay strictly below `integrations/` & `models/`, and define zero `@triton.jit`/`@cute.kernel` kernels."""
    expected_ops_files = (
        OPS_ROOT / "__init__.py",
        OPS_ROOT / "linear.py",
        OPS_ROOT / "norm.py",
        OPS_ROOT / "gdn.py",
        OPS_ROOT / "attention.py",
        OPS_ROOT / "moe.py",
        OPS_ROOT / "logprob.py",
        OPS_ROOT / "gemma4.py",
        OPS_ROOT / "qwen38.py",
        OPS_ROOT / "glm5.py",
    )
    expected_nn_files = (
        NN_ROOT / "__init__.py",
        NN_ROOT / "modules.py",
    )
    missing_files = [
        p.relative_to(REPO_ROOT).as_posix()
        for p in (*expected_ops_files, *expected_nn_files)
        if not p.is_file()
    ]
    assert not missing_files, f"Missing expected public `ops/` or `nn/` module(s): {missing_files}"

    import_violations: list[str] = []
    decorator_violations: list[str] = []
    py_files = sorted({*OPS_ROOT.rglob("*.py"), *NN_ROOT.rglob("*.py")})
    assert py_files

    for py_path in py_files:
        rel = py_path.relative_to(REPO_ROOT).as_posix()
        source = py_path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=rel)

        for lineno, target in _resolve_import_targets(py_path, tree):
            for forbidden in _FORBIDDEN_OPS_NN_IMPORT_PREFIXES:
                if target == forbidden or target.startswith(f"{forbidden}."):
                    import_violations.append(f"{rel}:{lineno}: forbidden import `{target}`")

        for lineno, dec_name in _iter_decorator_names(tree):
            if dec_name in _FORBIDDEN_DEVICE_KERNEL_DECORATORS or dec_name.endswith(
                (".jit", ".kernel", ".autotune")
            ) and dec_name.split(".", 1)[0] in {"triton", "cute"}:
                decorator_violations.append(
                    f"{rel}:{lineno}: forbidden device-kernel decorator `@{dec_name}` in public wrapper layer"
                )

    assert not import_violations, (
        "`ops/` and `nn/` must not import `integrations/*`, `models/*`, or higher-level frameworks:\n"
        + "\n".join(f"  - {v}" for v in import_violations)
    )
    assert not decorator_violations, (
        "All Triton/CuTe device kernels must live under `src/invariant_kernel/kernels/`, not `ops/` or `nn/`:\n"
        + "\n".join(f"  - {v}" for v in decorator_violations)
    )


def test_public_facades_and_pyproject_cli_scripts() -> None:
    """Scenario 1 facades (`vllm.py`, `transformers.py`, `veomni.py`) and `invariant-vllm` script entry point must be wired cleanly."""
    for facade_name in ("vllm.py", "transformers.py", "veomni.py"):
        facade_path = SRC_ROOT / facade_name
        assert facade_path.is_file(), f"Missing Scenario 1 public facade: src/invariant_kernel/{facade_name}"
        ast.parse(facade_path.read_text(encoding="utf-8"), filename=f"src/invariant_kernel/{facade_name}")

    # Scenario 1C (`verl.py`) was deliberately omitted in favor of `examples/integrations/04_verl_dropin.sh`.
    assert not (SRC_ROOT / "verl.py").exists(), (
        "src/invariant_kernel/verl.py must not exist (VeRL drop-in lives in examples/integrations/04_verl_dropin.sh)"
    )

    pyproject = tomllib.loads(PYPROJECT_PATH.read_text(encoding="utf-8"))
    scripts = pyproject.get("project", {}).get("scripts", {})
    assert scripts.get("invariant-vllm") == "invariant_kernel.vllm:cli_main", (
        f"Expected [project.scripts] invariant-vllm = 'invariant_kernel.vllm:cli_main', got {scripts!r}"
    )
    assert "invariant-verl-ppo" not in scripts


def test_examples_suite_syntax_spdx_headers_links_and_verl_dry_run() -> None:
    """Every file in `examples/` must carry SPDX MIT headers, parse cleanly, have valid links, and pass `.sh` syntax + dry-run checks."""
    expected_examples = (
        EXAMPLES_ROOT / "README.md",
        EXAMPLES_ROOT / "kernels" / "01_linear_fp8_and_rmsnorm.py",
        EXAMPLES_ROOT / "kernels" / "02_causal_wy_gdn_p_d_f.py",
        EXAMPLES_ROOT / "kernels" / "03_fixed_region_attention_and_mla.py",
        EXAMPLES_ROOT / "kernels" / "04_moe_and_chunked_logprobs.py",
        EXAMPLES_ROOT / "integrations" / "01_vllm_deterministic_serving.py",
        EXAMPLES_ROOT / "integrations" / "02_verify_vllm_vs_trainer_0ulp.py",
        EXAMPLES_ROOT / "integrations" / "03_veomni_fsdp2_sft_minimal.py",
        EXAMPLES_ROOT / "integrations" / "04_verl_dropin.sh",
    )
    missing = [p.relative_to(REPO_ROOT).as_posix() for p in expected_examples if not p.is_file()]
    assert not missing, f"Missing expected example file(s): {missing}"

    py_files = sorted(EXAMPLES_ROOT.rglob("*.py"))
    sh_files = sorted(EXAMPLES_ROOT.rglob("*.sh"))
    assert len(py_files) >= 7
    assert len(sh_files) >= 1

    for py_path in py_files:
        rel = py_path.relative_to(REPO_ROOT).as_posix()
        text = py_path.read_text(encoding="utf-8")
        head = "\n".join(text.splitlines()[:6])
        assert _COPYRIGHT_NEEDLE in head and _SPDX_NEEDLE in head, (
            f"{rel}: missing ByteDance MIT SPDX license header"
        )
        tree = ast.parse(text, filename=rel)
        if py_path.parent.name == "kernels":
            for node in ast.walk(tree):
                mods: list[str] = []
                if isinstance(node, ast.Import):
                    mods.extend(a.name.split(".", 1)[0] for a in node.names)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    mods.append(node.module.split(".", 1)[0])
                for top_mod in mods:
                    assert top_mod not in {"vllm", "transformers", "veomni", "verl"}, (
                        f"{rel}: standalone kernel example must not import `{top_mod}`"
                    )

    for sh_path in sh_files:
        rel = sh_path.relative_to(REPO_ROOT).as_posix()
        text = sh_path.read_text(encoding="utf-8")
        head = "\n".join(text.splitlines()[:6])
        assert _COPYRIGHT_NEEDLE in head and _SPDX_NEEDLE in head, (
            f"{rel}: missing ByteDance MIT SPDX license header"
        )
        st_mode = os.stat(sh_path).st_mode
        assert bool(st_mode & (stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)), (
            f"{rel}: shell script must have executable mode (0o111)"
        )
        syntax_proc = subprocess.run(
            ["bash", "-n", str(sh_path)],
            check=False,
            capture_output=True,
            text=True,
        )
        assert syntax_proc.returncode == 0, (
            f"{rel}: `bash -n` failed: {(syntax_proc.stderr or syntax_proc.stdout).strip()}"
        )

    # Validate examples/README.md header & relative Markdown links
    readme_path = EXAMPLES_ROOT / "README.md"
    readme_text = readme_path.read_text(encoding="utf-8")
    readme_head = "\n".join(readme_text.splitlines()[:4])
    assert _COPYRIGHT_NEEDLE in readme_head and _SPDX_NEEDLE in readme_head
    in_fence = False
    for lineno, line in enumerate(readme_text.splitlines(), 1):
        if line.strip().startswith(("```", "~~~")):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        clean = _INLINE_CODE_RE.sub("", line)
        for match in _MD_LINK_RE.finditer(clean):
            raw_target = match.group(1).strip().split()[0].strip("<>")
            if not raw_target or raw_target.startswith(("http://", "https://", "mailto:")):
                continue
            path_part, _, _ = raw_target.partition("#")
            if path_part:
                resolved = Path(os.path.normpath(str(readme_path.parent / path_part)))
                assert resolved.exists(), (
                    f"examples/README.md:{lineno}: broken relative link `{raw_target}`"
                )

    # Execute 04_verl_dropin.sh --print-overrides and --dry-run on pure CPU
    verl_script = EXAMPLES_ROOT / "integrations" / "04_verl_dropin.sh"
    cpu_env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1"}
    overrides_proc = subprocess.run(
        [str(verl_script), "--print-overrides", "--model", "qwen35"],
        check=False,
        capture_output=True,
        text=True,
        env=cpu_env,
    )
    assert overrides_proc.returncode == 0, overrides_proc.stderr
    assert "actor_rollout_ref.model.external_lib=invariant_kernel.integrations.veomni.verl_qwen3_5" in (
        overrides_proc.stdout
    )

    dry_proc = subprocess.run(
        [str(verl_script), "--dry-run"],
        check=False,
        capture_output=True,
        text=True,
        env=cpu_env,
    )
    assert dry_proc.returncode == 0, f"04_verl_dropin.sh --dry-run failed:\n{dry_proc.stderr}"

    q38_dry_proc = subprocess.run(
        [str(verl_script), "--dry-run", "--model", "qwen38", "--dataset", "geo3k"],
        check=False,
        capture_output=True,
        text=True,
        env=cpu_env,
    )
    assert q38_dry_proc.returncode == 0, (
        f"04_verl_dropin.sh --dry-run --model qwen38 --dataset geo3k failed:\n{q38_dry_proc.stderr}"
    )
    assert "qwen38_geo3k_8gpu.yaml" in (q38_dry_proc.stdout + q38_dry_proc.stderr)


def test_invariant_vllm_verl_args_cli_and_python_helper() -> None:
    """`invariant-vllm verl-args <model>` and `verl_hydra_overrides()` must emit transparent VeRL Hydra overrides on pure CPU."""
    from invariant_kernel.vllm import verl_hydra_overrides

    q35_overrides = verl_hydra_overrides("qwen35")
    assert any(
        tok.lstrip("+")
        == "actor_rollout_ref.model.external_lib=invariant_kernel.integrations.veomni.verl_qwen3_5"
        for tok in q35_overrides
    )
    q35_fp8_overrides = verl_hydra_overrides("qwen35", fp8_w8a8=True)
    assert any(
        tok.lstrip("+")
        == "actor_rollout_ref.model.external_lib=invariant_kernel.integrations.veomni.verl_qwen3_5_fp8"
        for tok in q35_fp8_overrides
    )

    cpu_env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": str(REPO_ROOT / "src"),
    }
    cli_bin = Path(sys.executable).resolve().parent / "invariant-vllm"

    def _run_verl_args(*args: str) -> subprocess.CompletedProcess[str]:
        cmd = (
            [str(cli_bin), "verl-args", *args]
            if cli_bin.is_file()
            else [
                sys.executable,
                "-c",
                "import sys; from invariant_kernel.vllm import cli_main; raise SystemExit(cli_main(sys.argv[1:]))",
                "verl-args",
                *args,
            ]
        )
        return subprocess.run(cmd, check=False, capture_output=True, text=True, env=cpu_env)

    res_lines = _run_verl_args("qwen35")
    assert res_lines.returncode == 0, res_lines.stderr
    assert res_lines.stdout.strip().splitlines() == list(q35_overrides)

    res_fp8 = _run_verl_args("qwen35", "--fp8")
    assert res_fp8.returncode == 0, res_fp8.stderr
    assert res_fp8.stdout.strip().splitlines() == list(q35_fp8_overrides)

    res_shell = _run_verl_args("qwen35", "--format", "shell")
    assert res_shell.returncode == 0, res_shell.stderr
    assert shlex.split(res_shell.stdout.strip()) == list(q35_overrides)

    res_bad = _run_verl_args("gemma4", "--fp8")
    assert res_bad.returncode != 0


def test_init_rl_node_kernels_only_dry_run_exits_zero() -> None:
    """`bash tools/init_rl_node.sh --kernels-only --dry-run` must succeed on CPU without mutating disk."""
    cpu_env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1"}
    proc = subprocess.run(
        ["bash", str(INIT_RL_NODE_SCRIPT), "--kernels-only", "--dry-run"],
        check=False,
        capture_output=True,
        text=True,
        env=cpu_env,
    )
    assert proc.returncode == 0, (
        "`tools/init_rl_node.sh --kernels-only --dry-run` failed "
        f"(rc={proc.returncode}):\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )

    # Also verify non-Geo3K / non-DAPO model+dataset args do not abort `--kernels-only`.
    proc_glm5_mmr1 = subprocess.run(
        [
            "bash",
            str(INIT_RL_NODE_SCRIPT),
            "--kernels-only",
            "--model",
            "glm5",
            "--dataset",
            "mmr1",
            "--dry-run",
        ],
        check=False,
        capture_output=True,
        text=True,
        env=cpu_env,
    )
    assert proc_glm5_mmr1.returncode == 0, (
        "`tools/init_rl_node.sh --kernels-only --model glm5 --dataset mmr1 --dry-run` failed "
        f"(rc={proc_glm5_mmr1.returncode}):\nstdout:\n{proc_glm5_mmr1.stdout}\nstderr:\n{proc_glm5_mmr1.stderr}"
    )


def test_integrations_transformers_forbids_verl_and_veomni_imports() -> None:
    """`src/invariant_kernel/integrations/transformers/` must never import `verl` or `veomni`."""
    transformers_root = SRC_ROOT / "integrations" / "transformers"
    py_files = sorted(transformers_root.rglob("*.py"))
    assert py_files

    forbidden_prefixes = (
        "verl",
        "veomni",
        "invariant_kernel.integrations.verl",
        "invariant_kernel.integrations.veomni",
    )
    violations: list[str] = []
    for py_path in py_files:
        rel = py_path.relative_to(REPO_ROOT).as_posix()
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=rel)
        for lineno, target in _resolve_import_targets(py_path, tree):
            if any(target == p or target.startswith(f"{p}.") for p in forbidden_prefixes):
                violations.append(f"{rel}:{lineno}: forbidden import `{target}`")

    assert not violations, (
        "`integrations/transformers/` must remain independent of `verl` and `veomni`:\n"
        + "\n".join(f"  - {v}" for v in violations)
    )


def _iter_non_nested_nodes(fn: ast.FunctionDef) -> list[ast.AST]:
    """Walk statements/expressions of ``fn`` without descending into nested functions/classes."""
    collected: list[ast.AST] = []
    stack: list[ast.AST] = list(fn.body)
    while stack:
        node = stack.pop()
        collected.append(node)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        stack.extend(ast.iter_child_nodes(node))
    return collected


def _return_can_be_multi_tuple(expr: ast.expr | None) -> bool:
    if expr is None:
        return False
    if isinstance(expr, ast.Tuple) and len(expr.elts) >= 2:
        return True
    if isinstance(expr, ast.IfExp):
        return _return_can_be_multi_tuple(expr.body) or _return_can_be_multi_tuple(expr.orelse)
    return False


def _backward_ignores_secondary_grad_outputs(bwd_fn: ast.FunctionDef) -> bool:
    nodes = _iter_non_nested_nodes(bwd_fn)
    if bwd_fn.args.vararg is not None:
        var_name = bwd_fn.args.vararg.arg
        # Check if var_name is ever subscripted at a non-zero index or passed unpacked/sliced.
        for node in nodes:
            if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id == var_name:
                sl = node.slice
                if isinstance(sl, ast.Constant) and sl.value == 0:
                    continue
                return False
            if isinstance(node, ast.Starred) and isinstance(node.value, ast.Name) and node.value.id == var_name:
                return False
        return True

    # Positional args after (ctx, primary_grad):
    secondary_args = [arg.arg for arg in bwd_fn.args.args[2:]]
    if not secondary_args:
        return False
    loaded_names = {
        node.id
        for node in nodes
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
    }
    return any(name.startswith("_") or name not in loaded_names for name in secondary_args)


def test_ops_autograd_functions_mark_non_differentiable_and_save_for_backward() -> None:
    """Every multi-output `ops/` `autograd.Function` ignoring secondary grads must call `ctx.mark_non_differentiable(...)`, and `forward` must not stash tensors or tensor lists on `ctx.<attr>`."""
    missing_non_diff: list[str] = []
    ctx_tensor_stash: list[str] = []

    py_files = sorted(OPS_ROOT.rglob("*.py"))
    assert py_files

    for py_path in py_files:
        rel = py_path.relative_to(REPO_ROOT).as_posix()
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=rel)
        for cls in tree.body:
            if not isinstance(cls, ast.ClassDef):
                continue
            base_names = [ast.unparse(b) for b in cls.bases]
            if not any(b.endswith("Function") for b in base_names):
                continue

            methods = {
                m.name: m for m in cls.body if isinstance(m, ast.FunctionDef)
            }
            fwd = methods.get("forward")
            bwd = methods.get("backward")
            if fwd is None or bwd is None or not fwd.args.args:
                continue

            ctx_name = fwd.args.args[0].arg
            fwd_nodes = _iter_non_nested_nodes(fwd)

            returns_multi = any(
                isinstance(n, ast.Return) and _return_can_be_multi_tuple(n.value)
                for n in fwd_nodes
            )
            if returns_multi and _backward_ignores_secondary_grad_outputs(bwd):
                has_mark_non_diff = any(
                    isinstance(n, ast.Call)
                    and isinstance(n.func, ast.Attribute)
                    and isinstance(n.func.value, ast.Name)
                    and n.func.value.id == ctx_name
                    and n.func.attr == "mark_non_differentiable"
                    and len(n.args) >= 1
                    for n in fwd_nodes
                )
                if not has_mark_non_diff:
                    missing_non_diff.append(
                        f"{rel}:{cls.lineno}: `{cls.name}.forward` returns a tuple whose secondary "
                        "output gradient is ignored in `backward` without `ctx.mark_non_differentiable(...)`"
                    )

            tensor_vars: set[str] = set()
            state_vars: set[str] = set()
            for arg in fwd.args.args[1:]:
                if arg.annotation is not None and "Tensor" in ast.unparse(arg.annotation):
                    tensor_vars.add(arg.arg)

            for n in fwd_nodes:
                if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call):
                    call_src = ast.unparse(n.value.func)
                    if call_src.endswith("_with_state"):
                        for tgt in n.targets:
                            if isinstance(tgt, ast.Tuple) and len(tgt.elts) >= 2:
                                for elt in tgt.elts[1:]:
                                    if isinstance(elt, ast.Name):
                                        state_vars.add(elt.id)

            forbidden_ctx_names = tensor_vars | state_vars
            for n in fwd_nodes:
                if isinstance(n, ast.Assign):
                    targets = n.targets
                    rhs = n.value
                elif isinstance(n, ast.AnnAssign) and n.value is not None:
                    targets = [n.target]
                    rhs = n.value
                else:
                    continue

                for tgt in targets:
                    if not (
                        isinstance(tgt, ast.Attribute)
                        and isinstance(tgt.value, ast.Name)
                        and tgt.value.id == ctx_name
                    ):
                        continue
                    bad_reason: str | None = None
                    if isinstance(rhs, ast.Name) and rhs.id in forbidden_ctx_names:
                        bad_reason = f"assigns tensor/state variable `{rhs.id}`"
                    elif isinstance(rhs, ast.List) and rhs.elts:
                        bad_reason = "assigns non-empty list literal"
                    elif isinstance(rhs, ast.Tuple) and any(
                        isinstance(e, ast.Name) and e.id in forbidden_ctx_names for e in rhs.elts
                    ):
                        bad_reason = "assigns tuple containing tensor/state variable"
                    if bad_reason is not None:
                        ctx_tensor_stash.append(
                            f"{rel}:{n.lineno}: `{cls.name}.forward` sets `{ctx_name}.{tgt.attr}` ({bad_reason}); "
                            "pass tensors through `ctx.save_for_backward(...)` instead"
                        )

            if state_vars:
                saves_unpacked_state = any(
                    isinstance(n, ast.Call)
                    and isinstance(n.func, ast.Attribute)
                    and isinstance(n.func.value, ast.Name)
                    and n.func.value.id == ctx_name
                    and n.func.attr == "save_for_backward"
                    and any(
                        isinstance(a, ast.Starred)
                        or (
                            isinstance(a, ast.Subscript)
                            and isinstance(a.value, ast.Name)
                            and a.value.id in state_vars
                        )
                        for a in n.args
                    )
                    for n in fwd_nodes
                )
                if not saves_unpacked_state:
                    ctx_tensor_stash.append(
                        f"{rel}:{cls.lineno}: `{cls.name}.forward` calls `*_with_state` without "
                        "saving unpacked state tensors via `ctx.save_for_backward(...)`"
                    )

    assert not missing_non_diff, (
        "Missing `ctx.mark_non_differentiable(...)` in `src/invariant_kernel/ops/`:\n"
        + "\n".join(f"  - {m}" for m in missing_non_diff)
    )
    assert not ctx_tensor_stash, (
        "Forbidden tensor / tensor-list assignment on `ctx.<attr>` outside `ctx.save_for_backward`:\n"
        + "\n".join(f"  - {m}" for m in ctx_tensor_stash)
    )


def test_moe_trainable_only_recipes_resolve_rollout_load_format_auto() -> None:
    """Every `qwen38*` and `qwen4_35b*` recipe must resolve `actor_rollout_ref.rollout.load_format == 'auto'` so frozen PLE/ViT weights are never left on VeRL's `dummy` default."""
    from entry.rl.main import CONFIGS_RL_ROOT, compose_recipe
    from entry.rl.validate import KNOWN_ARMS

    recipe_files = sorted(
        p
        for p in (CONFIGS_RL_ROOT / "recipes").glob("*.yaml")
        if p.stem.startswith(("qwen38", "qwen4_35b"))
    )
    assert recipe_files, "Expected qwen38* and qwen4_35b* recipes under configs/rl/recipes/"

    violations: list[str] = []
    for recipe_path in recipe_files:
        for arm in KNOWN_ARMS:
            if arm == "invariant_hf" and recipe_path.stem.startswith("qwen4_35b"):
                continue
            composed = compose_recipe(recipe_path, arm=arm)
            load_fmt = composed.config.get("actor_rollout_ref", {}).get("rollout", {}).get("load_format")
            if load_fmt != "auto":
                violations.append(
                    f"{recipe_path.name} (arm={arm}): rollout.load_format={load_fmt!r} (expected 'auto')"
                )

    assert not violations, (
        "Trainable-only MoE recipes missing `actor_rollout_ref.rollout.load_format: auto`:\n"
        + "\n".join(f"  - {v}" for v in violations)
    )


def test_04_verl_dropin_rejects_unsupported_gemma4_fp8() -> None:
    """`04_verl_dropin.sh --model gemma4 --fp8` must fail closed (`rc != 0`) for both `--dry-run` and `--print-overrides` and never print `[PASS 0-ULP]`."""
    verl_script = EXAMPLES_ROOT / "integrations" / "04_verl_dropin.sh"
    cpu_env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1"}

    for mode_flag in ("--dry-run", "--print-overrides"):
        proc = subprocess.run(
            [str(verl_script), "--model", "gemma4", "--fp8", mode_flag],
            check=False,
            capture_output=True,
            text=True,
            env=cpu_env,
        )
        combined = proc.stdout + proc.stderr
        assert proc.returncode != 0, (
            f"04_verl_dropin.sh --model gemma4 --fp8 {mode_flag} unexpectedly exited 0:\n{combined}"
        )
        assert "[PASS 0-ULP]" not in combined, (
            f"04_verl_dropin.sh --model gemma4 --fp8 {mode_flag} printed false [PASS 0-ULP]:\n{combined}"
        )


def test_verl_hydra_overrides_compose_and_idempotency_across_all_models() -> None:
    """`verl_hydra_overrides(m, fp8_w8a8=fp8)` must emit idempotent overrides across all 5 models (BF16 & FP8) and compose + validate cleanly against VeRL 0.9.1 `ppo_trainer` when installed."""
    from invariant_kernel.vllm import verl_hydra_overrides

    with pytest.raises(ValueError, match="(?i)fp8"):
        verl_hydra_overrides("gemma4", fp8_w8a8=True)

    valid_cases: tuple[tuple[str, bool, str, int], ...] = (
        ("gemma4", False, "dp", 1),
        ("qwen35", False, "veomni", 1),
        ("qwen35", True, "veomni", 1),
        ("qwen38", False, "veomni", 4),
        ("qwen38", True, "veomni", 4),
        ("qwen4_35b", False, "veomni", 1),
        ("qwen4_35b", True, "veomni", 1),
        ("glm5", False, "veomni", 8),
        ("glm5", True, "veomni", 8),
    )

    for model, fp8, expected_engine, expected_tp in valid_cases:
        overrides = list(verl_hydra_overrides(model, fp8_w8a8=fp8))
        assert overrides, f"Empty overrides for ({model}, fp8={fp8})"
        assert overrides[0].lstrip("+") == f"model_engine={expected_engine}", (
            f"({model}, fp8={fp8}): first override must select model_engine={expected_engine}, "
            f"got {overrides[0]!r}"
        )
        single_plus = [tok for tok in overrides if tok.startswith("+") and not tok.startswith("++")]
        assert not single_plus, (
            f"({model}, fp8={fp8}): non-idempotent single-`+` Hydra overrides break user configs "
            f"that already define the key (use `++` or bare `key=val`): {single_plus}"
        )

        kv_map = dict(tok.lstrip("+").split("=", 1) for tok in overrides if "=" in tok)
        assert kv_map.get("actor_rollout_ref.rollout.tensor_model_parallel_size") == str(expected_tp)
        assert kv_map.get("actor_rollout_ref.rollout.enforce_eager") == "false"
        assert kv_map.get("actor_rollout_ref.rollout.logprobs_mode") == "processed_logprobs"
        assert kv_map.get("actor_rollout_ref.rollout.calculate_log_probs") == "true"
        assert (
            kv_map.get(
                "actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_mode"
            )
            == "FULL_AND_PIECEWISE"
        )
        if model in ("qwen38", "qwen4_35b"):
            assert kv_map.get("actor_rollout_ref.rollout.load_format") == "auto"

    if (
        importlib.util.find_spec("verl") is None
        or importlib.util.find_spec("hydra") is None
        or importlib.util.find_spec("omegaconf") is None
    ):
        return

    from hydra import compose as hydra_compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    from omegaconf import OmegaConf
    import verl
    from verl.trainer.ppo.utils import need_critic, need_reference_policy
    from verl.utils.config import validate_config as verl_validate_config

    verl_cfg_dir = str(Path(verl.__file__).resolve().parent / "trainer" / "config")
    base_workload = [
        "algorithm.adv_estimator=grpo",
        "trainer.nnodes=1",
        "trainer.n_gpus_per_node=8",
        "data.train_batch_size=8",
        "actor_rollout_ref.actor.ppo_mini_batch_size=8",
        "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1",
        "actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1",
        "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1",
    ]

    for model, fp8, expected_engine, expected_tp in valid_cases:
        overrides = list(verl_hydra_overrides(model, fp8_w8a8=fp8))
        GlobalHydra.instance().clear()
        try:
            with initialize_config_dir(config_dir=verl_cfg_dir, version_base=None):
                cfg = hydra_compose(config_name="ppo_trainer", overrides=[*base_workload, *overrides])
        finally:
            GlobalHydra.instance().clear()

        OmegaConf.resolve(cfg)
        verl_validate_config(
            cfg,
            use_reference_policy=need_reference_policy(cfg),
            use_critic=need_critic(cfg),
        )
        assert cfg.model_engine == expected_engine
        assert int(cfg.actor_rollout_ref.rollout.tensor_model_parallel_size) == expected_tp

        # Idempotency check when overlapping keys already exist in the caller's command.
        pre_existing = [
            f"model_engine={expected_engine}",
            "actor_rollout_ref.rollout.top_p=0.9",
            "actor_rollout_ref.rollout.top_k=50",
            "++ray_kwargs.ray_init.runtime_env.env_vars.VLLM_BATCH_INVARIANT=0",
            "++actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_mode=PIECEWISE",
        ]
        GlobalHydra.instance().clear()
        try:
            with initialize_config_dir(config_dir=verl_cfg_dir, version_base=None):
                cfg_idem = hydra_compose(
                    config_name="ppo_trainer",
                    overrides=[*base_workload, *pre_existing, *overrides, *overrides],
                )
        finally:
            GlobalHydra.instance().clear()

        assert OmegaConf.to_container(cfg_idem, resolve=True) == OmegaConf.to_container(
            cfg, resolve=True
        ), f"({model}, fp8={fp8}): duplicate/pre-existing Hydra composition was not idempotent"


def test_pure_cpu_logprobs_routing_quant_nn_and_example_contracts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pure-CPU unit checks for `compute_token_logprobs`, forward-only `ops` `requires_grad` guards, `nn` constructor validation, and `04_moe_and_chunked_logprobs.py` single-softmax routing."""
    import torch

    from invariant_kernel import compute_token_logprobs, nn, ops
    from invariant_kernel.integrations.transformers import (
        _chunked_output_base as chunked_base,
        _invariant_logprob_base as logprob_base,
    )
    from invariant_kernel.ops import gemma4 as ops_gemma4, glm5 as ops_glm5, linear as ops_linear, moe as ops_moe

    # 1. `compute_token_logprobs`: reject temperature <= 0 (float, int, and tensor),
    # handle `-100` ignore labels in Mode 1 (`indices` + `target_ids`), and support
    # `calculate_entropy=True` even when `verl` is unavailable (`sys.modules["verl"] = None`).
    class _CpuDummyInvariantModel(torch.nn.Module):
        def __init__(self, vocab_size: int = 16, hidden_size: int = 8) -> None:
            super().__init__()
            self._invariant_kernel_profile = "qwen35"
            self._qwen35_chunked_output_installed = True
            self.embed = torch.nn.Embedding(vocab_size, hidden_size)
            self.lm_head = torch.nn.Linear(hidden_size, vocab_size, bias=False)

        def forward(
            self,
            *,
            input_ids: torch.Tensor,
            position_ids: torch.Tensor | None = None,
            _qwen35_scoring: object | None = None,
            **_kwargs: object,
        ) -> dict[str, dict[str, torch.Tensor]]:
            del position_ids
            req = _qwen35_scoring
            assert req is not None
            labels = req.labels
            assert bool((labels >= 0).all().item()), (
                f"Chunked scoring hook received unfiltered negative label(s): {labels.tolist()}"
            )
            hidden = self.embed(input_ids).reshape(-1, self.embed.embedding_dim)
            selected_h = hidden.index_select(0, req.indices)
            logits = self.lm_head(selected_h).float()
            temps = req.temperatures.view(torch.float32)
            scaled = logits / temps.unsqueeze(-1)
            log_p = torch.log_softmax(scaled, dim=-1).gather(1, labels.unsqueeze(-1)).squeeze(-1)
            out: dict[str, torch.Tensor] = {"log_probs": log_p}
            if req.calculate_entropy:
                ent = logprob_base.masked_vocab_entropy_from_logits(
                    scaled,
                    vocab_size=logits.shape[-1] + 4,
                    original_entropy=None,
                )
                out["entropy"] = ent
            return {"qwen35_scores": out}

    torch.manual_seed(0)
    dummy_model = _CpuDummyInvariantModel()
    input_ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)

    # Sanity-check positive control (valid temperature > 0) before negative controls.
    lp_sanity = compute_token_logprobs(
        dummy_model,
        input_ids,
        indices=torch.tensor([0, 1, 2]),
        target_ids=torch.tensor([2, 3, 4]),
        temperature=1.0,
    )
    assert lp_sanity.shape == (3,) and bool(torch.isfinite(lp_sanity).all().item())

    for bad_temp in (
        0.0,
        0,
        -0.25,
        torch.tensor(0.0),
        torch.tensor(-1.0),
        torch.tensor([1.0, 0.0, 1.0]),
        torch.tensor([1.0, -0.5, 1.0]),
    ):
        with pytest.raises(ValueError, match="(?i)temperature"):
            compute_token_logprobs(
                dummy_model,
                input_ids,
                indices=torch.tensor([0, 1, 2]),
                target_ids=torch.tensor([2, 3, 4]),
                temperature=bad_temp,
            )

    # Mode 1 (`indices` + `target_ids`) with `-100` sentinel: must return 0.0 on `-100`
    # and match exact gradients of scoring only the valid positions.
    dummy_model.zero_grad(set_to_none=True)
    lp_with_ignore = compute_token_logprobs(
        dummy_model,
        input_ids,
        indices=torch.tensor([0, 1, 2]),
        target_ids=torch.tensor([2, -100, 4]),
        temperature=0.8,
    )
    assert lp_with_ignore.shape == (3,)
    assert float(lp_with_ignore[1].item()) == 0.0
    lp_with_ignore.sum().backward()
    grad_with_ignore = dummy_model.lm_head.weight.grad.detach().clone()

    dummy_model.zero_grad(set_to_none=True)
    lp_valid_only = compute_token_logprobs(
        dummy_model,
        input_ids,
        indices=torch.tensor([0, 2]),
        target_ids=torch.tensor([2, 4]),
        temperature=0.8,
    )
    assert torch.equal(lp_with_ignore[[0, 2]].detach(), lp_valid_only.detach())
    lp_valid_only.sum().backward()
    assert torch.allclose(grad_with_ignore, dummy_model.lm_head.weight.grad, atol=0.0, rtol=0.0)

    # Block `verl` imports and verify `calculate_entropy=True` & auxiliary metrics stay pure-PyTorch.
    with monkeypatch.context() as mp:
        for mod_name in [k for k in list(sys.modules) if k == "verl" or k.startswith("verl.")]:
            mp.delitem(sys.modules, mod_name, raising=False)
        mp.setitem(sys.modules, "verl", None)

        lp_ent, ent = compute_token_logprobs(
            dummy_model,
            input_ids,
            indices=torch.tensor([0, 1, 2]),
            target_ids=torch.tensor([2, -100, 4]),
            temperature=1.0,
            calculate_entropy=True,
        )
        assert lp_ent.shape == (3,) and ent.shape == (3,)
        assert float(ent[1].item()) == 0.0 and bool(torch.isfinite(ent).all().item())

        test_logits = torch.tensor([[1.0, 2.0, float("-inf"), -0.5]], dtype=torch.float32)
        entropy_fn = getattr(chunked_base, "entropy_from_logits", None) or getattr(
            chunked_base, "verl_entropy_from_logits"
        )
        aux_tuple = chunked_base.append_auxiliary_metrics(
            [torch.zeros(1)],
            test_logits,
            torch.ones(1),
            calculate_entropy=True,
            calculate_sum_pi_squared=True,
            entropy_fn=entropy_fn,
        )
        assert len(aux_tuple) == 3 and all(bool(torch.isfinite(t).all().item()) for t in aux_tuple)

    # 2. Forward-only discrete routing & FP8 quantization ops must fail closed on `requires_grad=True`.
    with monkeypatch.context() as mp:
        noop_sm100 = lambda *_a, **_kw: None  # noqa: E731
        for mod in (ops_moe, ops_linear, ops_gemma4, ops_glm5):
            mp.setattr(mod, "_require_sm100_cuda", noop_sm100, raising=False)
        if importlib.util.find_spec("invariant_kernel.ops._validation") is not None:
            import invariant_kernel.ops._validation as ops_val

            mp.setattr(ops_val, "_require_sm100_cuda", noop_sm100, raising=False)

        grad_err_re = r"(?i)(requires_grad|forward-only|differentiable|autograd|grad)"
        with torch.enable_grad():
            with pytest.raises(RuntimeError, match=grad_err_re):
                ops.ordered_topk(
                    torch.randn(4, 256, dtype=torch.bfloat16, requires_grad=True),
                    8,
                )
            with pytest.raises(RuntimeError, match=grad_err_re):
                ops_gemma4.expert_scaled_topk_routing(
                    torch.randn(4, 128, dtype=torch.bfloat16, requires_grad=True),
                    torch.ones(128, dtype=torch.bfloat16),
                )
            with pytest.raises(RuntimeError, match=grad_err_re):
                ops_gemma4.expert_scaled_topk_routing(
                    torch.randn(4, 128, dtype=torch.bfloat16),
                    torch.ones(128, dtype=torch.bfloat16, requires_grad=True),
                )
            with pytest.raises(RuntimeError, match=grad_err_re):
                ops_glm5.noaux_tc_topk_routing(
                    torch.randn(4, 256, dtype=torch.bfloat16, requires_grad=True),
                    torch.zeros(256, dtype=torch.float32),
                )
            with pytest.raises(RuntimeError, match=grad_err_re):
                ops.fp8_quantize_act_1x128(
                    torch.randn(4, 128, dtype=torch.bfloat16, requires_grad=True)
                )
            with pytest.raises(RuntimeError, match=grad_err_re):
                ops.fp8_quantize_weight_128x128(
                    torch.randn(64, 128, dtype=torch.bfloat16, requires_grad=True)
                )

    # 3. `nn` exports & `nn/modules.py` constructor validation (`dtype` & `ep_group` + `expert_offset != 0`).
    assert "modules" not in nn.__all__, "`nn.__all__` must not expose submodule `'modules'`"

    nn_builders = (
        lambda dt: nn.InvariantRMSNorm(2048, dtype=dt),
        lambda dt: nn.InvariantLinear(128, 128, dtype=dt),
        lambda dt: nn.InvariantTPRowParallelLinear(128, 128, dtype=dt),
        lambda dt: nn.InvariantFP8Linear(128, 128, dtype=dt),
        lambda dt: nn.InvariantCausalConv1d(128, 4, dtype=dt),
        lambda dt: nn.InvariantSwiGLUMoE(128, 128, 4, dtype=dt),
        lambda dt: nn.InvariantFP8SwiGLUMoE(128, 128, 4, dtype=dt),
        lambda dt: nn.InvariantChunkedLMHead(128, 256, dtype=dt),
    )
    for build_mod in nn_builders:
        for bad_dtype in (torch.float16, torch.float64):
            with pytest.raises((ValueError, TypeError), match="(?i)dtype"):
                build_mod(bad_dtype)

    for moe_cls in (nn.InvariantSwiGLUMoE, nn.InvariantFP8SwiGLUMoE):
        with pytest.raises(ValueError, match="(?i)(expert_offset|ep_group)"):
            moe_cls(128, 128, 4, ep_group=object(), expert_offset=4)  # type: ignore[arg-type]

    # 4. `examples/kernels/04_moe_and_chunked_logprobs.py` must not apply a second `softmax`
    # to `ops.ordered_topk` output (which already returns renormalized Top-K probabilities),
    # and `01_linear_fp8_and_rmsnorm.py` must not mutate `.weight.data.copy_(...)`.
    ex04_path = EXAMPLES_ROOT / "kernels" / "04_moe_and_chunked_logprobs.py"
    ex04_src = ex04_path.read_text(encoding="utf-8")
    ex04_tree = ast.parse(ex04_src, filename=str(ex04_path))
    softmax_calls = [
        node.lineno
        for node in ast.walk(ex04_tree)
        if isinstance(node, ast.Call)
        and (
            (isinstance(node.func, ast.Attribute) and node.func.attr == "softmax")
            or (isinstance(node.func, ast.Name) and node.func.id == "softmax")
        )
    ]
    assert not softmax_calls, (
        "examples/kernels/04_moe_and_chunked_logprobs.py must not apply `softmax` to "
        f"`ops.ordered_topk` weights (lines {softmax_calls})"
    )

    ex01_src = (EXAMPLES_ROOT / "kernels" / "01_linear_fp8_and_rmsnorm.py").read_text(
        encoding="utf-8"
    )
    assert ".data.copy_(" not in ex01_src, (
        "examples/kernels/01_linear_fp8_and_rmsnorm.py must use `with torch.no_grad(): weight.copy_(...)` "
        "rather than `.data.copy_(...)` so Parameter._version invalidates `_eval_fp8_cache`"
    )


def test_tiny_0ulp_parity_regressions_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pure-CPU anti-regression checks for the 5 cross-model `02_verify_vllm_vs_trainer_0ulp` B200 parity fixes."""
    from safetensors.torch import save_file
    import torch

    from invariant_kernel import compute_token_logprobs
    import invariant_kernel.transformers as ik_transformers
    from invariant_kernel.integrations.transformers.qwen3_8 import attention as q38_attn
    from invariant_kernel.integrations.veomni.qwen3_8 import (
        _preserve_qwen38_a_log_across_module_to,
    )
    from invariant_kernel.kernels.qwen38 import linear as q38_linear_mod, o_projection_cute as q38_oproj_mod
    from invariant_kernel.kernels.qwen38.spec import (
        QWEN4_35B_A3B_SPEC,
        QWEN38_FLASH_NEXT_SPEC,
    )

    # 1. `02_verify_vllm_vs_trainer_0ulp.py`: `SamplingParams(...)` must set `ignore_eos=True`
    # and must NOT set `min_tokens=...` (which activates vLLM V2 `LogitBiasState` `-inf` EOS
    # masking on `processed_logprobs`, shifting `logsumexp` relative to trainer scoring).
    ex02_path = EXAMPLES_ROOT / "integrations" / "02_verify_vllm_vs_trainer_0ulp.py"
    ex02_tree = ast.parse(ex02_path.read_text(encoding="utf-8"), filename=str(ex02_path))
    sampling_calls = [
        node
        for node in ast.walk(ex02_tree)
        if isinstance(node, ast.Call)
        and (
            (isinstance(node.func, ast.Name) and node.func.id == "SamplingParams")
            or (isinstance(node.func, ast.Attribute) and node.func.attr == "SamplingParams")
        )
    ]
    assert sampling_calls, "Expected SamplingParams(...) call in 02_verify_vllm_vs_trainer_0ulp.py"
    for call in sampling_calls:
        kw_map = {kw.arg: kw.value for kw in call.keywords if kw.arg is not None}
        assert "min_tokens" not in kw_map, (
            f"02_verify_vllm_vs_trainer_0ulp.py:{call.lineno}: SamplingParams must not set `min_tokens` "
            "(triggers vLLM LogitBiasState -inf EOS masking in processed_logprobs)"
        )
        ignore_eos_expr = kw_map.get("ignore_eos")
        assert isinstance(ignore_eos_expr, ast.Constant) and ignore_eos_expr.value is True, (
            f"02_verify_vllm_vs_trainer_0ulp.py:{call.lineno}: SamplingParams must set `ignore_eos=True`"
        )

    # 2. Qwen3.8 vs Qwen4-35B `tp_size=1` O-projection provider contract:
    # `(2048, 4096)` (`qwen4_35b`) uses 1-leaf direct DeepGEMM at `tp_size=1`, whereas
    # `(2560, 6144)` (`qwen38`) keeps the 4-leaf CuTe tree even at `tp_size=1` to match
    # vLLM `symm_p2p.py:436`.
    seen_o_routes: list[str] = []
    with monkeypatch.context() as mp:
        mp.setattr(
            q38_oproj_mod,
            "qwen38_o_projection_cute_status",
            lambda: {"available": True, "error": None},
        )
        mp.setattr(
            q38_linear_mod,
            "qwen38_bf16_linear_forward",
            lambda x, w: (
                seen_o_routes.append("direct_1leaf"),
                torch.zeros((x.shape[0], w.shape[0]), dtype=x.dtype),
            )[1],
        )
        mp.setattr(
            q38_linear_mod,
            "qwen38_fsdp_attention_output_projection",
            lambda x, w, **_kw: (
                seen_o_routes.append("cute_4leaf"),
                torch.zeros((*x.shape[:-1], w.shape[0]), dtype=x.dtype),
            )[1],
        )

        empty_mod = torch.nn.Module()
        sum_q4 = q38_attn.install_qwen38_attention_o_projection_hf_forward(
            empty_mod, strict=False, tp_size=1, spec=QWEN4_35B_A3B_SPEC
        )
        assert sum_q4["o_projection_provider"] == "deepgemm_bf16_nt_direct_tp1_o_projection"

        sum_q38 = q38_attn.install_qwen38_attention_o_projection_hf_forward(
            empty_mod, strict=False, tp_size=1, spec=QWEN38_FLASH_NEXT_SPEC
        )
        assert sum_q38["o_projection_provider"] == "cute_sm100_qwen38_four_leaf_o_projection"

        seen_o_routes.clear()
        q38_attn._run_bf16_o_projection(
            torch.zeros((2, 4096), dtype=torch.bfloat16),
            torch.zeros((2048, 4096), dtype=torch.bfloat16),
            tp_size=1,
        )
        assert seen_o_routes == ["direct_1leaf"]

        seen_o_routes.clear()
        q38_attn._run_bf16_o_projection(
            torch.zeros((2, 6144), dtype=torch.bfloat16),
            torch.zeros((2560, 6144), dtype=torch.bfloat16),
            tp_size=1,
        )
        assert seen_o_routes == ["cute_4leaf"]

    # 3. `_preserve_qwen38_a_log_across_module_to`: keep both `A_log` AND RoPE
    # `inv_freq` / `original_inv_freq` buffers in FP32 across `model.to(dtype=torch.bfloat16)`.
    class _DummyQ38ToModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = torch.nn.Module()
            layer0 = torch.nn.Module()
            layer0.linear_attn = torch.nn.Module()
            layer0.linear_attn.A_log = torch.nn.Parameter(
                torch.linspace(-2.5, -0.4, 8, dtype=torch.float32)
            )
            layer0.linear_attn.in_proj = torch.nn.Linear(16, 16, bias=False, dtype=torch.float32)
            self.model.layers = torch.nn.ModuleList([layer0])
            rotary = torch.nn.Module()
            rotary.register_buffer(
                "inv_freq", torch.linspace(1.0, 1e-4, 8, dtype=torch.float32)
            )
            rotary.register_buffer(
                "original_inv_freq", torch.linspace(1.0, 1e-4, 8, dtype=torch.float32)
            )
            self.model.rotary_emb = rotary
            self.lm_head = torch.nn.Linear(16, 32, bias=False, dtype=torch.float32)

    q38_to_mod = _DummyQ38ToModel()
    orig_a_log = q38_to_mod.model.layers[0].linear_attn.A_log.detach().clone()
    orig_inv_freq = q38_to_mod.model.rotary_emb.inv_freq.detach().clone()
    orig_orig_inv = q38_to_mod.model.rotary_emb.original_inv_freq.detach().clone()

    _preserve_qwen38_a_log_across_module_to(q38_to_mod)
    _preserve_qwen38_a_log_across_module_to(q38_to_mod)  # idempotent
    q38_to_mod.to(dtype=torch.bfloat16)

    assert q38_to_mod.model.layers[0].linear_attn.A_log.dtype is torch.float32
    assert torch.equal(q38_to_mod.model.layers[0].linear_attn.A_log.detach(), orig_a_log)
    assert q38_to_mod.model.rotary_emb.inv_freq.dtype is torch.float32
    assert torch.equal(q38_to_mod.model.rotary_emb.inv_freq, orig_inv_freq)
    assert q38_to_mod.model.rotary_emb.original_inv_freq.dtype is torch.float32
    assert torch.equal(q38_to_mod.model.rotary_emb.original_inv_freq, orig_orig_inv)
    assert q38_to_mod.model.layers[0].linear_attn.in_proj.weight.dtype is torch.bfloat16
    assert q38_to_mod.lm_head.weight.dtype is torch.bfloat16

    # 4a. `compute_token_logprobs` on non-VeOmni `profile="glm5"` with `attention_mask=None`
    # must auto-supply a 2D all-ones `torch.long` `attention_mask` of shape `(B, S)`.
    class _CpuDummyGlm5HfModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self._invariant_kernel_profile = "glm5"
            self._glm5_chunked_output_installed = True
            self.embed = torch.nn.Embedding(16, 8)
            self.lm_head = torch.nn.Linear(8, 16, bias=False)
            self.last_attention_mask: torch.Tensor | None = None

        def forward(
            self,
            *,
            input_ids: torch.Tensor,
            position_ids: torch.Tensor | None = None,
            attention_mask: torch.Tensor | None = None,
            _glm5_scoring: object | None = None,
            **_kwargs: object,
        ) -> dict[str, dict[str, torch.Tensor]]:
            del position_ids
            self.last_attention_mask = attention_mask
            req = _glm5_scoring
            assert req is not None
            hidden = self.embed(input_ids).reshape(-1, 8).index_select(0, req.indices)
            logits = self.lm_head(hidden).float() / req.temperatures.view(torch.float32).unsqueeze(-1)
            log_p = torch.log_softmax(logits, dim=-1).gather(1, req.labels.unsqueeze(-1)).squeeze(-1)
            return {"glm5_scores": {"log_probs": log_p}}

    glm5_dummy = _CpuDummyGlm5HfModel()
    glm5_ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    lp_glm5 = compute_token_logprobs(glm5_dummy, glm5_ids)
    assert lp_glm5.shape == (1, 3)
    assert isinstance(glm5_dummy.last_attention_mask, torch.Tensor)
    assert glm5_dummy.last_attention_mask.shape == (1, 4)
    assert glm5_dummy.last_attention_mask.dtype is torch.long
    assert torch.equal(glm5_dummy.last_attention_mask, torch.ones((1, 4), dtype=torch.long))

    # 4b. `_load_qwen4_sharded_ple_ngram_embeddings`: sequentially loads `shard_0..shard_k`
    # into HF's single `ngram_embedding.weight`, zeroes trailing padded rows, and skips `ple=None`.
    load_ple_fn = getattr(ik_transformers, "_load_qwen4_sharded_ple_ngram_embeddings", None)
    assert callable(load_ple_fn), (
        "Expected `_load_qwen4_sharded_ple_ngram_embeddings` helper in `invariant_kernel.transformers`"
    )

    shards = [
        torch.arange(i * 40, (i + 1) * 40, dtype=torch.float32).reshape(5, 8).to(torch.bfloat16)
        for i in range(4)
    ]
    ckpt_dir = tmp_path / "q4_sharded_ple_ckpt"
    ckpt_dir.mkdir()
    save_file(
        {
            f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{i}.weight": s
            for i, s in enumerate(shards)
        },
        str(ckpt_dir / "model-00001-of-00002.safetensors"),
    )
    save_file(
        {"model.language_model.layers.0.input_layernorm.weight": torch.ones(8, dtype=torch.bfloat16)},
        str(ckpt_dir / "model-00002-of-00002.safetensors"),
    )
    (ckpt_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {},
                "weight_map": {
                    **{
                        f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{i}.weight": "model-00001-of-00002.safetensors"
                        for i in range(4)
                    },
                    "model.language_model.layers.0.input_layernorm.weight": "model-00002-of-00002.safetensors",
                },
            }
        ),
        encoding="utf-8",
    )

    class _DummyHfQwen4Model(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = torch.nn.Module()
            self.model.language_model = torch.nn.Module()
            l0 = torch.nn.Module()
            l0.ple = None
            l1 = torch.nn.Module()
            l1.ple = torch.nn.Module()
            l1.ple.ple_embedding = torch.nn.Module()
            l1.ple.ple_embedding.ngram_embedding = torch.nn.Embedding(24, 8, dtype=torch.bfloat16)
            with torch.no_grad():
                l1.ple.ple_embedding.ngram_embedding.weight.fill_(7.0)
            self.model.language_model.layers = torch.nn.ModuleList([l0, l1])

    hf_q4 = _DummyHfQwen4Model()
    load_ple_fn(hf_q4, str(ckpt_dir))
    emb_w = hf_q4.model.language_model.layers[1].ple.ple_embedding.ngram_embedding.weight
    assert torch.equal(emb_w[:20], torch.cat(shards, dim=0))
    assert int(torch.count_nonzero(emb_w[20:]).item()) == 0

    # 5. Qwen3.8 QSA paged vs contiguous SM100 CuTe head-pair parity (`TP=1` `(24, 2)`):
    # Paged QSA must support every head pair supported by contiguous QSA so `TP=1` Qwen3.8
    # rollout never silently falls back to Triton while trainer runs SM100 CuTe.
    from invariant_kernel.kernels.qwen38.qsa._cute_common import (
        QWEN38_QSA_SUPPORTED_HEAD_PAIRS,
        QWEN38_QSA_SUPPORTED_PAGED_CUTE_HEAD_PAIRS,
    )

    assert (24, 2) in QWEN38_QSA_SUPPORTED_PAGED_CUTE_HEAD_PAIRS
    assert set(QWEN38_QSA_SUPPORTED_PAGED_CUTE_HEAD_PAIRS) == set(
        QWEN38_QSA_SUPPORTED_HEAD_PAIRS
    )
