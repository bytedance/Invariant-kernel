# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""Fast CPU contract tests for the unified 1-command RL node bootstrap CLI.

Verifies without touching GPUs or mutating the host environment:
1. ``bash -n tools/init_rl_node.sh`` syntax check.
2. ``--help`` exposes all canonical flags.
3. ``--dry-run`` succeeds cleanly on CPU for ``qwen35``, ``gemma4``, and ``qwen38``
   without creating directories or mutating state, and emits all four stages.
4. ``--step <env|assets|precompile|verify>`` isolates each stage cleanly.
5. ``--check`` runs read-only without mutating missing paths and exits non-zero
   with actionable remediation commands.
6. Zero private ``byted*`` package references exist in tracked bootstrap scripts.
7. ``tools/prepare_rl_assets.py`` exposes the ``qwen38`` preset matching
   ``tools/checkpoints/qwen38_verify_checkpoint.py``.
8. Relative markdown links and bootstrap docs in ``tools/README.md`` stay valid.
"""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
INIT_SCRIPT = REPO_ROOT / "tools" / "init_rl_node.sh"
ASSETS_SCRIPT = REPO_ROOT / "tools" / "prepare_rl_assets.py"
TOOLS_README = REPO_ROOT / "tools" / "README.md"

_LINK_RE = re.compile(r"(?<!!)\[[^\]]*\]\(([^)]+)\)")
_INLINE_CODE_RE = re.compile(r"`([^`\n]+)`")
_PRIVATE_PKG_RE = re.compile(r"\bbyted[-_][A-Za-z0-9_.-]+|\bbytedwandb\b", re.IGNORECASE)


from _shared.loaders import cpu_env as _cpu_env

def _run_init(*args: str, extra_env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    env = _cpu_env()
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        ["bash", str(INIT_SCRIPT), *args],
        cwd=REPO_ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )


def test_init_rl_node_bash_syntax() -> None:
    res = subprocess.run(
        ["bash", "-n", str(INIT_SCRIPT)],
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    assert res.returncode == 0, f"bash -n failed:\n{res.stderr}"


def test_init_rl_node_help_exposes_canonical_flags() -> None:
    res = _run_init("--help")
    assert res.returncode == 0, res.stderr
    for flag in (
        "--model",
        "--dataset",
        "--step",
        "--venv",
        "--cache-root",
        "--gpus",
        "--gpu",
        "--dry-run",
        "--check",
        "native_veomni_tis",
        "native_veomni_sc",
        "mmr1_rl",
        "inkling2",
        "deepseek_v41",
    ):
        assert flag in res.stdout, f"Missing {flag} in --help output"


@pytest.mark.parametrize(
    ("model", "dataset", "expected_recipe", "expected_model_dir", "expected_arm"),
    [
        ("qwen35", "geo3k", "configs/rl/recipes/qwen35_geo3k.yaml", "Qwen3.5-35B-A3B", "invariant_veomni"),
        ("qwen35", "dapo17k", "configs/rl/recipes/qwen35_dapo.yaml", "Qwen3.5-35B-A3B", "invariant_veomni"),
        ("qwen35", "mmr1_rl", "configs/rl/recipes/qwen35_mmr1_rl.yaml", "Qwen3.5-35B-A3B", "invariant_veomni"),
        ("gemma4", "geo3k", "configs/rl/recipes/gemma4_geo3k.yaml", "gemma-4-26B-A4B-it", "invariant_hf"),
        ("gemma4", "dapo17k", "configs/rl/recipes/gemma4_dapo.yaml", "gemma-4-26B-A4B-it", "invariant_hf"),
        ("qwen38", "geo3k", "configs/rl/recipes/qwen38_geo3k_8gpu.yaml", "Qwen3.8-Flash-Next", "invariant_veomni"),
        ("qwen4_35b", "geo3k", "configs/rl/recipes/qwen4_35b_geo3k.yaml", "Qwen4-35B-A3B", "invariant_veomni"),
        ("glm5", "dapo17k", "configs/rl/recipes/glm5_dapo.yaml", "GLM-5.3-BF16", "invariant_veomni"),
        ("inkling2", "geo3k", "configs/rl/recipes/inkling2_small_geo3k_fp8_32gpu.yaml", "Inkling-2-Small-MXFP8", "invariant_veomni_fp8"),
        ("inkling2", "dapo17k", "configs/rl/recipes/inkling2_small_dapo_fp8_32gpu.yaml", "Inkling-2-Small-MXFP8", "invariant_veomni_fp8"),
        ("deepseek_v41", "geo3k", "configs/rl/recipes/deepseek_v41_geo3k_fp8_32gpu.yaml", "DeepSeek-V4.1-Flash-1214", "invariant_veomni_fp8"),
        ("deepseek_v41", "dapo17k", "configs/rl/recipes/deepseek_v41_dapo_fp8_32gpu.yaml", "DeepSeek-V4.1-Flash-1214", "invariant_veomni_fp8"),
    ],
)
def test_init_rl_node_dry_run_all_models_non_mutating(
    tmp_path: Path,
    model: str,
    dataset: str,
    expected_recipe: str,
    expected_model_dir: str,
    expected_arm: str,
) -> None:
    venv = tmp_path / "venv"
    cache = tmp_path / "cache"
    models_root = tmp_path / "models"
    datasets_root = tmp_path / "datasets"
    fla_dir = tmp_path / "fla-source"

    res = _run_init(
        "--model",
        model,
        "--dataset",
        dataset,
        "--venv",
        str(venv),
        "--cache-root",
        str(cache),
        "--models-root",
        str(models_root),
        "--datasets-root",
        str(datasets_root),
        "--fla-source",
        str(fla_dir),
        "--dry-run",
    )
    assert res.returncode == 0, f"dry-run failed:\nstdout:\n{res.stdout}\nstderr:\n{res.stderr}"

    # Verify all 4 stages appear in the plan.
    out = res.stdout
    assert "Step 1/4 (env)" in out
    assert "uv sync --frozen" in out
    assert "--no-install-package deep-gemm" in out
    assert "--no-deps --no-build-isolation" in out

    assert "Step 2/4 (assets)" in out
    assert f"prepare_rl_assets.py model {model}" in out
    assert f"prepare_rl_assets.py dataset {dataset}" in out
    assert expected_model_dir in out

    assert "Step 3/4 (precompile)" in out
    assert "cute_aot" in out and "ray_tmp" in out and "gemma4_fa4_phase" in out
    if model in {"qwen35", "gemma4", "glm5", "inkling2", "deepseek_v41"}:
        assert f"precompile_kernels.py --model {model}" in out

    assert "Step 4/4 (verify)" in out
    assert f"--recipe {expected_recipe}" in out
    assert f"--arm {expected_arm} --diff-against native_veomni --check-verl-schema" in out
    assert "--arm native_veomni_tis --diff-against native_veomni" in out
    assert "--arm native_veomni" in out
    assert f"--arm {expected_arm}" in out
    assert "entry.rl.main launch" in out

    # Strictly non-mutating: none of the target directories may be created.
    for path in (venv, cache, models_root, datasets_root, fla_dir):
        assert not path.exists(), f"--dry-run unexpectedly created {path}"


@pytest.mark.parametrize("dataset", ["geo3k", "dapo17k"])
def test_init_rl_node_gemma4_selects_hf_arm_in_verify(
    tmp_path: Path, dataset: str
) -> None:
    res = _run_init(
        "--model",
        "gemma4",
        "--dataset",
        dataset,
        "--step",
        "verify",
        "--venv",
        str(tmp_path / "venv"),
        "--cache-root",
        str(tmp_path / "cache"),
        "--dry-run",
    )
    assert res.returncode == 0, res.stderr
    assert "--arm invariant_hf --diff-against native_veomni --check-verl-schema" in res.stdout
    assert "--arm invariant_veomni --diff-against native_veomni" not in res.stdout
    assert "--arm native_veomni_tis" in res.stdout


def test_init_rl_node_checks_real_vllm_patch_markers_not_version_prefix_alone() -> None:
    text = INIT_SCRIPT.read_text(encoding="utf-8")
    for marker in (
        "standalone-cache-scope-v2",
        "FXGraphCacheMiss",
        '@PluggableLayer.register("gemma4_decoder_layer")',
        '@PluggableLayer.register("gemma4_conditional_generation")',
        "preserve_float32_fields",
        "is_exact_gemma4_candidate_active",
        "verified (6/6)",
    ):
        assert marker in text, f"Missing patched vLLM seam marker {marker!r} in tools/init_rl_node.sh"
    for retired in (
        "vllm/v1/sample/ops/topk_topp_sampler.py",
        "vllm/v1/sample/sampler.py",
    ):
        assert retired not in text, f"Retired vLLM 0.32 patch marker {retired!r} still in tools/init_rl_node.sh"
    assert "verify_patched_vllm_and_packages" in text


@pytest.mark.parametrize(
    ("step", "expected_banner", "absent_banners"),
    [
        ("env", "Step 1/4 (env)", ("Step 2/4 (assets)", "Step 3/4 (precompile)", "Step 4/4 (verify)")),
        ("assets", "Step 2/4 (assets)", ("Step 1/4 (env)", "Step 3/4 (precompile)", "Step 4/4 (verify)")),
        ("precompile", "Step 3/4 (precompile)", ("Step 1/4 (env)", "Step 2/4 (assets)", "Step 4/4 (verify)")),
        ("verify", "Step 4/4 (verify)", ("Step 1/4 (env)", "Step 2/4 (assets)", "Step 3/4 (precompile)")),
    ],
)
def test_init_rl_node_step_filtering(
    tmp_path: Path,
    step: str,
    expected_banner: str,
    absent_banners: tuple[str, ...],
) -> None:
    res = _run_init(
        "--model",
        "qwen35",
        "--dataset",
        "geo3k",
        "--step",
        step,
        "--venv",
        str(tmp_path / "venv"),
        "--cache-root",
        str(tmp_path / "cache"),
        "--dry-run",
    )
    assert res.returncode == 0, res.stderr
    assert expected_banner in res.stdout
    for banner in absent_banners:
        assert banner not in res.stdout, f"Unexpected {banner!r} when --step={step}"


def test_init_rl_node_check_mode_is_read_only_and_reports_missing(tmp_path: Path) -> None:
    venv = tmp_path / "missing_venv"
    cache = tmp_path / "missing_cache"
    models_root = tmp_path / "missing_models"
    datasets_root = tmp_path / "missing_datasets"

    res = _run_init(
        "--model",
        "qwen35",
        "--dataset",
        "geo3k",
        "--venv",
        str(venv),
        "--cache-root",
        str(cache),
        "--models-root",
        str(models_root),
        "--datasets-root",
        str(datasets_root),
        "--check",
    )
    assert res.returncode == 1, f"Expected exit 1 on empty paths, got {res.returncode}\n{res.stdout}"
    assert "[MISSING]" in res.stdout
    assert "CHECK INCOMPLETE" in res.stdout
    assert "missing step(s): env assets precompile" in res.stdout
    for path in (venv, cache, models_root, datasets_root):
        assert not path.exists(), f"--check unexpectedly created {path}"


@pytest.mark.parametrize(
    "bad_args",
    [
        ("--model", "unknown_model", "--dry-run"),
        ("--dataset", "unknown_dataset", "--dry-run"),
        ("--step", "unknown_step", "--dry-run"),
        ("--dry-run", "--check"),
        ("--gpus", ""),
        ("--gpus", "gpu0"),
        ("--gpu", "abc"),
        ("--definitely-unknown-flag",),
    ],
)
def test_init_rl_node_rejects_invalid_args(bad_args: tuple[str, ...]) -> None:
    res = _run_init(*bad_args)
    assert res.returncode != 0


def test_bootstrap_scripts_contain_zero_private_byted_packages() -> None:
    for path in (INIT_SCRIPT, ASSETS_SCRIPT):
        text = path.read_text(encoding="utf-8")
        hits = _PRIVATE_PKG_RE.findall(text)
        assert not hits, f"Private package reference(s) found in {path.relative_to(REPO_ROOT)}: {hits}"


def test_prepare_rl_assets_qwen38_preset_matches_verifier() -> None:
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from tools import prepare_rl_assets as pra

    spec = importlib.util.spec_from_file_location(
        "qwen38_verify_checkpoint",
        REPO_ROOT / "tools" / "checkpoints" / "qwen38_verify_checkpoint.py",
    )
    assert spec is not None and spec.loader is not None
    verifier = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(verifier)

    assert "qwen38" in pra.MODEL_PRESETS
    preset = pra.MODEL_PRESETS["qwen38"]
    assert preset.repo_id == verifier.MODEL_ID
    assert preset.default_revision == verifier.MODEL_REVISION
    assert preset.expected_weight_shards == verifier.EXPECTED_WEIGHT_SHARDS
    assert preset.expected_architectures == (verifier.EXPECTED_ARCHITECTURE,)
    assert preset.expected_model_type == "qwen4_exp"

    assert "gemma4" in pra.MODEL_PRESETS
    gemma_preset = pra.MODEL_PRESETS["gemma4"]
    assert gemma_preset.expected_model_type == "gemma4"
    assert gemma_preset.expected_architectures == ("Gemma4ForConditionalGeneration",)

    assert "inkling2" in pra.MODEL_PRESETS
    ink_preset = pra.MODEL_PRESETS["inkling2"]
    assert ink_preset.repo_id == "thinkingmachines/Inkling-2-Small-MXFP8"
    assert ink_preset.default_dir_name == "Inkling-2-Small-MXFP8"
    assert ink_preset.expected_model_type == "inkling2"
    assert ink_preset.expected_architectures == ("Inkling2ForConditionalGeneration",)

    assert "deepseek_v41" in pra.MODEL_PRESETS
    dsv_preset = pra.MODEL_PRESETS["deepseek_v41"]
    assert dsv_preset.repo_id == "deepseek-ai/DeepSeek-V4.1-Flash-1214"
    assert dsv_preset.default_dir_name == "DeepSeek-V4.1-Flash-1214"
    assert dsv_preset.default_revision == "1589ebaad349c28fa53ee02584ff0b48c1728522"
    assert dsv_preset.expected_model_type == "deepseek_v41"
    assert dsv_preset.expected_architectures == ("DeepseekV41ForCausalLM",)
    assert dsv_preset.expected_weight_shards == 48


def test_bootstrap_docs_links_and_commands_valid() -> None:
    errors: list[str] = []
    for doc_path in (TOOLS_README,):
        assert doc_path.is_file(), f"Missing doc: {doc_path}"
        in_fence = False
        for lineno, line in enumerate(doc_path.read_text(encoding="utf-8").splitlines(), 1):
            if line.strip().startswith(("```", "~~~")):
                in_fence = not in_fence
                continue
            if in_fence:
                continue
            clean = _INLINE_CODE_RE.sub("", line)
            for match in _LINK_RE.finditer(clean):
                raw_target = match.group(1).strip().split()[0].strip("<>")
                if not raw_target or raw_target.startswith(("http://", "https://", "mailto:")):
                    continue
                path_part, _, _ = raw_target.partition("#")
                target = doc_path if not path_part else Path(os.path.normpath(str(doc_path.parent / path_part)))
                if not target.exists():
                    errors.append(
                        f"{doc_path.relative_to(REPO_ROOT)}:{lineno}: broken link ({raw_target})"
                    )
    assert not errors, "Broken markdown links:\n" + "\n".join(f"  - {e}" for e in errors)

    tools_text = TOOLS_README.read_text(encoding="utf-8")
    for required_token in ("tools/init_rl_node.sh", "--check", "--dry-run", "--step"):
        assert required_token in tools_text, f"tools/README.md missing {required_token!r}"


def _extract_precompile_shards(stdout: str) -> list[tuple[str, str]]:
    shards: list[tuple[str, str]] = []
    for line in stdout.splitlines():
        if "[dry-run]" not in line or "precompile_kernels.py" not in line:
            continue
        cmd_str = line.split("[dry-run]", 1)[1].strip()
        argv = shlex.split(cmd_str)
        cuda_vis = next((tok.split("=", 1)[1] for tok in argv if tok.startswith("CUDA_VISIBLE_DEVICES=")), "")
        suites_idx = argv.index("--suites")
        shards.append((cuda_vis, argv[suites_idx + 1]))
    return shards


def test_init_rl_node_dry_run_shows_parallel_phases_and_step1_fetches(tmp_path: Path) -> None:
    venv = tmp_path / "missing_venv"
    cache = tmp_path / "missing_cache"
    models_root = tmp_path / "missing_models"
    datasets_root = tmp_path / "missing_datasets"
    fla_dir = tmp_path / "missing_fla"

    res = _run_init(
        "--model",
        "qwen35",
        "--dataset",
        "geo3k",
        "--step",
        "all",
        "--gpus",
        "0,1,2,3",
        "--venv",
        str(venv),
        "--cache-root",
        str(cache),
        "--models-root",
        str(models_root),
        "--datasets-root",
        str(datasets_root),
        "--fla-source",
        str(fla_dir),
        "--dry-run",
    )
    assert res.returncode == 0, res.stderr
    out = res.stdout

    assert "Parallel Phase A: Step 1 (env) || Step 2 (assets)" in out
    assert "Step 1 parallel fetches: uv sync || vllm wheel prefetch || fla git clone/fetch" in out
    assert (
        "curl --fail --location" in out
        or "vLLM pinned to git source in uv.lock" in out
        or "auto-enabling --vllm-source-build" in out
    )
    assert "git clone --filter=blob:none" in out
    assert "Parallel Phase B (after Phase A barrier): Step 3 (precompile) || Step 4 (verify)" in out

    # Step 2 must still be runnable without an existing RL venv (uses uv run or host python).
    assert "prepare_rl_assets.py model qwen35" in out
    assert "prepare_rl_assets.py dataset geo3k" in out

    shards = _extract_precompile_shards(out)
    assert shards == [
        ("0", "veomni_native,gdn"),
        ("1", "linear,fa4"),
        ("2", "moe,logprob"),
        ("3", "norm_rope,vision"),
    ]

    for path in (venv, cache, models_root, datasets_root, fla_dir):
        assert not path.exists(), f"--dry-run unexpectedly created {path}"


def test_init_rl_node_gpus_sharding_and_auto_detection(tmp_path: Path) -> None:
    # 1. --gpus 0,1,2,3 shards 8 qwen35 suites cleanly across 4 GPUs.
    res_q35 = _run_init(
        "--model",
        "qwen35",
        "--step",
        "precompile",
        "--gpus",
        "0,1,2,3",
        "--venv",
        str(tmp_path / "venv"),
        "--cache-root",
        str(tmp_path / "cache"),
        "--dry-run",
    )
    assert res_q35.returncode == 0, res_q35.stderr
    assert _extract_precompile_shards(res_q35.stdout) == [
        ("0", "veomni_native,gdn"),
        ("1", "linear,fa4"),
        ("2", "moe,logprob"),
        ("3", "norm_rope,vision"),
    ]

    # 2. --gpus with more GPUs than suites caps workers at min(num_gpus, num_suites).
    res_g4 = _run_init(
        "--model",
        "gemma4",
        "--step",
        "precompile",
        "--gpus",
        "0,1,2,3,4,5,6,7",
        "--venv",
        str(tmp_path / "venv"),
        "--cache-root",
        str(tmp_path / "cache"),
        "--dry-run",
    )
    assert res_g4.returncode == 0, res_g4.stderr
    assert _extract_precompile_shards(res_g4.stdout) == [
        ("0", "linear"),
        ("1", "moe"),
        ("2", "norm_rope"),
        ("3", "attention"),
        ("4", "swa"),
        ("5", "head"),
    ]

    res_i2 = _run_init(
        "--model",
        "inkling2",
        "--step",
        "precompile",
        "--gpus",
        "0,1,2,3,4,5,6,7",
        "--venv",
        str(tmp_path / "venv"),
        "--cache-root",
        str(tmp_path / "cache"),
        "--dry-run",
    )
    assert res_i2.returncode == 0, res_i2.stderr
    assert _extract_precompile_shards(res_i2.stdout) == [
        ("0", "linear"),
        ("1", "moe"),
        ("2", "norm_attn_res"),
        ("3", "sconv"),
        ("4", "attention"),
        ("5", "vision"),
        ("6", "logprob"),
    ]

    res_dsv = _run_init(
        "--model",
        "deepseek_v41",
        "--step",
        "precompile",
        "--gpus",
        "0,1,2,3,4,5,6,7",
        "--venv",
        str(tmp_path / "venv"),
        "--cache-root",
        str(tmp_path / "cache"),
        "--dry-run",
    )
    assert res_dsv.returncode == 0, res_dsv.stderr
    assert _extract_precompile_shards(res_dsv.stdout) == [
        ("0", "linear"),
        ("1", "moe"),
        ("2", "norm_rope_router"),
        ("3", "sparse_mqa"),
        ("4", "indexer"),
        ("5", "mhc_engram_vision"),
        ("6", "logprob"),
    ]

    # 3. Legacy --gpu ID overrides --gpus to a single GPU.
    res_single = _run_init(
        "--model",
        "gemma4",
        "--step",
        "precompile",
        "--gpu",
        "2",
        "--venv",
        str(tmp_path / "venv"),
        "--cache-root",
        str(tmp_path / "cache"),
        "--dry-run",
    )
    assert res_single.returncode == 0, res_single.stderr
    assert _extract_precompile_shards(res_single.stdout) == [
        ("2", "linear,moe,norm_rope,attention,swa,head"),
    ]

    # 4. --gpus auto uses nvidia-smi --list-gpus when present and falls back to 0 when missing.
    fake_bin = tmp_path / "fake_bin"
    fake_bin.mkdir()
    fake_nvsmi = fake_bin / "nvidia-smi"
    fake_nvsmi.write_text(
        "#!/usr/bin/env bash\n"
        "if [[ \"${1:-}\" == \"--list-gpus\" ]]; then\n"
        "  printf 'GPU 0: NVIDIA B200 (UUID: GPU-0)\\n'\n"
        "  printf 'GPU 1: NVIDIA B200 (UUID: GPU-1)\\n'\n"
        "  printf 'GPU 2: NVIDIA B200 (UUID: GPU-2)\\n'\n"
        "  printf 'GPU 3: NVIDIA B200 (UUID: GPU-3)\\n'\n"
        "fi\n",
        encoding="utf-8",
    )
    fake_nvsmi.chmod(0o755)
    res_auto_4 = _run_init(
        "--model",
        "qwen35",
        "--step",
        "precompile",
        "--gpus",
        "auto",
        "--venv",
        str(tmp_path / "venv"),
        "--cache-root",
        str(tmp_path / "cache"),
        "--dry-run",
        extra_env={"PATH": f"{fake_bin}:{os.environ.get('PATH', '')}"},
    )
    assert res_auto_4.returncode == 0, res_auto_4.stderr
    assert len(_extract_precompile_shards(res_auto_4.stdout)) == 4

    # Fallback when nvidia-smi is unavailable (point PATH to dir without nvidia-smi, keeping bash/sed/python3).
    no_smi_bin = tmp_path / "no_smi_bin"
    no_smi_bin.mkdir()
    for tool in ("bash", "sed", "realpath", "dirname", "date", "grep", "head", "python3"):
        found = subprocess.run(["which", tool], text=True, capture_output=True, check=False).stdout.strip()
        if found:
            (no_smi_bin / tool).symlink_to(found)
    res_auto_fallback = _run_init(
        "--model",
        "gemma4",
        "--step",
        "precompile",
        "--gpus",
        "auto",
        "--venv",
        str(tmp_path / "venv"),
        "--cache-root",
        str(tmp_path / "cache"),
        "--dry-run",
        extra_env={"PATH": str(no_smi_bin)},
    )
    assert res_auto_fallback.returncode == 0, res_auto_fallback.stderr
    assert _extract_precompile_shards(res_auto_fallback.stdout) == [
        ("0", "linear,moe,norm_rope,attention,swa,head"),
    ]


def test_init_rl_node_parallel_precompile_reports_child_failure_log(tmp_path: Path) -> None:
    fake_venv = tmp_path / "venv"
    (fake_venv / "bin").mkdir(parents=True)
    fake_py = fake_venv / "bin" / "python"
    fake_py.write_text(
        f"#!{sys.executable}\n"
        "import json, os, pathlib, subprocess, sys\n"
        "if len(sys.argv) > 1 and sys.argv[1] == '-':\n"
        "    raise SystemExit(subprocess.call([sys.executable, *sys.argv[1:]]))\n"
        "gpu = os.environ.get('CUDA_VISIBLE_DEVICES', '')\n"
        "if gpu == '1':\n"
        "    print('simulated worker failure on gpu 1', file=sys.stderr)\n"
        "    raise SystemExit(7)\n"
        "if '--summary-json' in sys.argv:\n"
        "    out = pathlib.Path(sys.argv[sys.argv.index('--summary-json') + 1])\n"
        "    out.parent.mkdir(parents=True, exist_ok=True)\n"
        "    out.write_text(json.dumps({'ok': True, 'gpu': gpu}))\n",
        encoding="utf-8",
    )
    fake_py.chmod(0o755)

    res = _run_init(
        "--model",
        "gemma4",
        "--step",
        "precompile",
        "--gpus",
        "0,1",
        "--venv",
        str(fake_venv),
        "--cache-root",
        str(tmp_path / "cache"),
        "--artifact-dir",
        str(tmp_path / "artifacts"),
    )
    assert res.returncode != 0
    assert "failed (exit=7" in res.stderr
    assert "simulated worker failure on gpu 1" in res.stderr


def test_init_rl_node_checks_transferqueue_and_liger_kernel_and_gib_hints(tmp_path: Path) -> None:
    text = INIT_SCRIPT.read_text(encoding="utf-8")
    assert 'env.get("transferqueue"' in text
    assert 'env.get("liger_kernel"' in text
    assert '"TransferQueue":' in text
    assert '"liger-kernel":' in text

    # Single-node launch hints must unset host gIB NCCL variables.
    dry_res = _run_init(
        "--model",
        "qwen35",
        "--dataset",
        "geo3k",
        "--step",
        "verify",
        "--venv",
        str(tmp_path / "venv"),
        "--cache-root",
        str(tmp_path / "cache"),
        "--dry-run",
    )
    assert dry_res.returncode == 0, dry_res.stderr
    assert (
        "env -u NCCL_TUNER_CONFIG_PATH -u NCCL_DEBUG_SUBSYS NCCL_NET=Socket NCCL_IB_DISABLE=1"
        in dry_res.stdout
    )

    match = re.search(
        r"^verify_patched_vllm_and_packages\(\)\s*\{.*?\nPY\n\}",
        text,
        flags=re.MULTILINE | re.DOTALL,
    )
    assert match is not None, "verify_patched_vllm_and_packages() not found in tools/init_rl_node.sh"

    fake_vllm_root = tmp_path / "fake_vllm"
    seam_markers = {
        "vllm/compilation/backends.py": "FXGraphCacheMiss",
        "vllm/compilation/compiler_interface.py": "standalone-cache-scope-v2",
        "vllm/model_executor/models/gemma4.py": '@PluggableLayer.register("gemma4_decoder_layer")',
        "vllm/model_executor/models/gemma4_mm.py": '@PluggableLayer.register("gemma4_conditional_generation")',
        "vllm/multimodal/processing/context.py": "preserve_float32_fields",
        "vllm/v1/worker/gpu/sample/logprob.py": "is_exact_gemma4_candidate_active",
    }
    for rel, marker in seam_markers.items():
        fpath = fake_vllm_root / rel
        fpath.parent.mkdir(parents=True, exist_ok=True)
        fpath.write_text(marker + "\n", encoding="utf-8")

    fake_py = tmp_path / "fake_env_python"
    fake_py.write_text(
        f"#!{sys.executable}\n"
        "import importlib.metadata as md\n"
        "import os, pathlib, sys, types\n"
        "missing = set(filter(None, os.environ.get('FAKE_MISSING_PKGS', '').split(',')))\n"
        "versions = {\n"
        "    'torch': '2.13.0', 'transformers': '5.19.0', 'vllm': '0.32.0+batchinvariant1.precompiled',\n"
        "    'verl': '0.9.1', 'veomni': '0.1.12', 'TransferQueue': '0.1.12', 'liger-kernel': '0.8.5',\n"
        "    'deep-gemm': '2.6.1+local', 'invariant-kernel': '0.2.0',\n"
        "}\n"
        "def _ver(name):\n"
        "    if name in missing or name not in versions:\n"
        "        raise md.PackageNotFoundError(name)\n"
        "    return versions[name]\n"
        "class _FakeDist:\n"
        "    def locate_file(self, rel): return pathlib.Path(os.environ['FAKE_VLLM_ROOT']) / rel\n"
        "md.version = _ver\n"
        "md.distribution = lambda name: _FakeDist()\n"
        "md.entry_points = lambda group=None: [types.SimpleNamespace(name='invariant_kernel')]\n"
        "code = sys.stdin.read()\n"
        "sys.argv = ['-', *sys.argv[2:]]\n"
        "exec(compile(code, '<verify_patched_vllm_and_packages>', 'exec'), {'__name__': '__main__'})\n",
        encoding="utf-8",
    )
    fake_py.chmod(0o755)

    def _run_verify(missing_csv: str) -> subprocess.CompletedProcess[str]:
        bash_probe = (
            "set -euo pipefail\n"
            f"env_python={shlex.quote(str(fake_py))}\n"
            "pinned_torch=2.13.0\n"
            "pinned_transformers=5.19.0\n"
            "pinned_vllm=0.32.0\n"
            "pinned_verl=0.9.1\n"
            "pinned_veomni=0.1.12\n"
            "pinned_transfer_queue=0.1.12\n"
            "pinned_liger_kernel=0.8.5\n"
            f"{match.group(0)}\n"
            "verify_patched_vllm_and_packages 0\n"
        )
        env = _cpu_env()
        env["FAKE_VLLM_ROOT"] = str(fake_vllm_root)
        env["FAKE_MISSING_PKGS"] = missing_csv
        return subprocess.run(
            ["bash", "-c", bash_probe],
            cwd=REPO_ROOT,
            env=env,
            text=True,
            capture_output=True,
            check=False,
        )

    ok_res = _run_verify("")
    assert ok_res.returncode == 0, f"Expected pass when all pkgs present:\n{ok_res.stdout}\n{ok_res.stderr}"
    assert "vllm patched compatibility seams verified (6/6)" in ok_res.stdout
    assert "TransferQueue==0.1.12" in ok_res.stdout
    assert "liger-kernel==0.8.5" in ok_res.stdout

    miss_tq = _run_verify("TransferQueue")
    assert miss_tq.returncode == 1
    assert "[MISSING] package TransferQueue not installed" in miss_tq.stdout

    miss_liger = _run_verify("liger-kernel")
    assert miss_liger.returncode == 1
    assert "[MISSING] package liger-kernel not installed" in miss_liger.stdout


def test_init_rl_node_post_worker_summary_merge_executes_on_py312(tmp_path: Path) -> None:
    """Extract and run the real Step 3 summary-merge Python block on Python 3.12+.

    Guards against ``AttributeError: 'NoneType' object has no attribute '__dict__'``
    when dynamically loading ``tools/precompile_kernels.py`` (which combines
    ``from __future__ import annotations`` with ``@dataclass(frozen=True)``) without
    first registering ``sys.modules[spec.name] = pk``.
    """
    text = INIT_SCRIPT.read_text(encoding="utf-8")
    match = re.search(
        r'"\$py_exec"\s+-\s+"\$repo_root/tools/precompile_kernels\.py"\s+"\$merged_summary"\s+"\$model"\s+"\$\{worker_summaries\[@\]\}"\s+<<\'PY\'\n(.*?)\nPY\n',
        text,
        flags=re.DOTALL,
    )
    assert match is not None, "Post-worker summary-merge heredoc not found in tools/init_rl_node.sh"
    merge_code = match.group(1)
    assert "sys.modules[spec.name] = pk" in merge_code

    cache_root = tmp_path / "rl_cache"
    aot_dir = cache_root / "invariant_kernel" / "cute_aot"
    triton_dir = cache_root / "triton"
    aot_dir.mkdir(parents=True)
    triton_dir.mkdir(parents=True)
    (aot_dir / "fake_kernel.o").write_bytes(b"1234")
    (triton_dir / "fake_kernel.cubin").write_bytes(b"cubin")

    w0 = tmp_path / "worker0.json"
    w1 = tmp_path / "worker1.json"
    w0.write_text(
        json.dumps(
            {
                "dry_run": False,
                "model": "qwen35",
                "cache_root": str(cache_root),
                "device": "cuda:0",
                "total_elapsed_s": 8.25,
                "suites": {"qwen35.veomni_native": {"ok": True}, "qwen35.gdn": {"ok": True}},
            }
        ),
        encoding="utf-8",
    )
    w1.write_text(
        json.dumps(
            {
                "dry_run": False,
                "model": "qwen35",
                "cache_root": str(cache_root),
                "device": "cuda:1",
                "total_elapsed_s": 12.5,
                "suites": {"qwen35.linear": {"ok": True}, "qwen35.fa4": {"ok": True}},
            }
        ),
        encoding="utf-8",
    )
    merged_out = cache_root / "provenance" / "precompile_qwen35_summary.json"

    py_exec = sys.executable
    env = _cpu_env()
    env["XDG_CACHE_HOME"] = str(cache_root)
    res = subprocess.run(
        [
            py_exec,
            "-",
            str(REPO_ROOT / "tools" / "precompile_kernels.py"),
            str(merged_out),
            "qwen35",
            str(w0),
            str(w1),
        ],
        input=merge_code,
        cwd=REPO_ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert res.returncode == 0, f"summary merge failed:\nstdout:\n{res.stdout}\nstderr:\n{res.stderr}"
    assert f"wrote merged precompile summary: {merged_out}" in res.stdout
    assert merged_out.is_file()
    # Atomic write leaves no stray temp files in provenance dir.
    assert [p.name for p in merged_out.parent.iterdir()] == ["precompile_qwen35_summary.json"]

    merged = json.loads(merged_out.read_text(encoding="utf-8"))
    assert merged["dry_run"] is False
    assert merged["model"] == "qwen35"
    assert merged["cache_root"] == str(cache_root.resolve())
    assert merged["aot_dir"] == str(aot_dir.resolve())
    assert merged["worker_count"] == 2
    assert merged["devices"] == ["cuda:0", "cuda:1"]
    assert merged["total_elapsed_s"] == 12.5
    assert merged["aot_after"] == {"o_files": 1, "so_files": 0, "total_bytes": 4}
    assert merged["cache_file_counts"]["TRITON_CACHE_DIR"] == 1
    assert set(merged["suites"].keys()) == {
        "qwen35.veomni_native",
        "qwen35.gdn",
        "qwen35.linear",
        "qwen35.fa4",
    }


def test_init_rl_node_print_launch_commands_nccl_prefix_gating(tmp_path: Path) -> None:
    """Single-node models emit the gIB-scrubbing Socket prefix; multi-node qwen38 does not."""
    nccl_prefix = "env -u NCCL_TUNER_CONFIG_PATH -u NCCL_DEBUG_SUBSYS NCCL_NET=Socket NCCL_IB_DISABLE=1 "
    for single_node_model in ("qwen35", "gemma4"):
        res = _run_init(
            "--model",
            single_node_model,
            "--dataset",
            "geo3k",
            "--step",
            "verify",
            "--venv",
            str(tmp_path / f"venv_{single_node_model}"),
            "--cache-root",
            str(tmp_path / f"cache_{single_node_model}"),
            "--dry-run",
        )
        assert res.returncode == 0, res.stderr
        assert res.stdout.count(f"{nccl_prefix}RAY_TMPDIR=") == 3

    res_q38 = _run_init(
        "--model",
        "qwen38",
        "--dataset",
        "geo3k",
        "--step",
        "verify",
        "--venv",
        str(tmp_path / "venv_qwen38"),
        "--cache-root",
        str(tmp_path / "cache_qwen38"),
        "--dry-run",
    )
    assert res_q38.returncode == 0, res_q38.stderr
    assert "NCCL_NET=Socket" not in res_q38.stdout
    assert "NCCL_IB_DISABLE=1" not in res_q38.stdout
    assert "NCCL_TUNER_CONFIG_PATH" not in res_q38.stdout
    assert "NCCL_DEBUG_SUBSYS" not in res_q38.stdout
    assert res_q38.stdout.count("  RAY_TMPDIR=") == 3
    assert "--arm native_veomni" in res_q38.stdout
    assert "--arm invariant_veomni" in res_q38.stdout
    assert "--arm native_veomni_tis" in res_q38.stdout

    res_glm5 = _run_init(
        "--model",
        "glm5",
        "--dataset",
        "dapo17k",
        "--step",
        "verify",
        "--venv",
        str(tmp_path / "venv_glm5"),
        "--cache-root",
        str(tmp_path / "cache_glm5"),
        "--dry-run",
    )
    assert res_glm5.returncode == 0, res_glm5.stderr
    assert "NCCL_NET=Socket" not in res_glm5.stdout
    assert "NCCL_IB_DISABLE=1" not in res_glm5.stdout
    assert res_glm5.stdout.count("  RAY_TMPDIR=") == 4
    assert "--arm native_veomni" in res_glm5.stdout
    assert "--arm invariant_veomni" in res_glm5.stdout
    assert "--arm invariant_veomni_fp8" in res_glm5.stdout
    assert "--arm native_veomni_tis" in res_glm5.stdout

    res_i2 = _run_init(
        "--model",
        "inkling2",
        "--dataset",
        "geo3k",
        "--step",
        "verify",
        "--venv",
        str(tmp_path / "venv_inkling2"),
        "--cache-root",
        str(tmp_path / "cache_inkling2"),
        "--dry-run",
    )
    assert res_i2.returncode == 0, res_i2.stderr
    assert "4x8 B200 Ray cluster" in res_i2.stdout
    assert "NCCL_NET=Socket" not in res_i2.stdout
    assert "NCCL_IB_DISABLE=1" not in res_i2.stdout
    assert res_i2.stdout.count("  RAY_TMPDIR=") == 3
    assert "--arm native_veomni" in res_i2.stdout
    assert "--arm invariant_veomni_fp8" in res_i2.stdout
    assert "--arm native_veomni_tis" in res_i2.stdout

    res_dsv = _run_init(
        "--model",
        "deepseek_v41",
        "--dataset",
        "dapo17k",
        "--step",
        "verify",
        "--venv",
        str(tmp_path / "venv_dsv"),
        "--cache-root",
        str(tmp_path / "cache_dsv"),
        "--dry-run",
    )
    assert res_dsv.returncode == 0, res_dsv.stderr
    assert "4x8 B200 Ray cluster" in res_dsv.stdout
    assert "NCCL_NET=Socket" not in res_dsv.stdout
    assert "NCCL_IB_DISABLE=1" not in res_dsv.stdout
    assert res_dsv.stdout.count("  RAY_TMPDIR=") == 3
    assert "--arm native_veomni" in res_dsv.stdout
    assert "--arm invariant_veomni_fp8" in res_dsv.stdout
    assert "--arm native_veomni_tis" in res_dsv.stdout


def test_init_rl_node_mmr1_alias_normalizes_and_requires_input_check(tmp_path: Path) -> None:
    res_dry = _run_init(
        "--model",
        "qwen35",
        "--dataset",
        "mmr1",
        "--venv",
        str(tmp_path / "venv"),
        "--cache-root",
        str(tmp_path / "cache"),
        "--models-root",
        str(tmp_path / "models"),
        "--datasets-root",
        str(tmp_path / "datasets"),
        "--dry-run",
    )
    assert res_dry.returncode == 0, res_dry.stderr
    assert "prepare_rl_assets.py dataset mmr1_rl" in res_dry.stdout
    assert "--recipe configs/rl/recipes/qwen35_mmr1_rl.yaml" in res_dry.stdout
    assert not (tmp_path / "datasets").exists()

    # --check must require train.parquet and input-check.parquet under datasets/mmr1_rl.
    res_check = _run_init(
        "--model",
        "qwen35",
        "--dataset",
        "mmr1_rl",
        "--venv",
        str(tmp_path / "venv"),
        "--cache-root",
        str(tmp_path / "cache"),
        "--models-root",
        str(tmp_path / "models"),
        "--datasets-root",
        str(tmp_path / "datasets"),
        "--check",
    )
    assert res_check.returncode == 1
    assert "mmr1_rl/train.parquet" in res_check.stdout
    assert "mmr1_rl/input-check.parquet" in res_check.stdout


def test_init_rl_node_assets_runner_probes_pil_and_adds_with_pillow(tmp_path: Path) -> None:
    """Cold-node Step 2 must require PIL on host python and include --with pillow in uv run."""
    text = INIT_SCRIPT.read_text(encoding="utf-8")
    assert "import huggingface_hub, datasets, pyarrow, pandas, PIL" in text
    assert "--with pillow" in text

    # Stub python that passes stdin scripts (provenance tomllib probe) and has
    # huggingface_hub/datasets/pyarrow/pandas, but fails when PIL is imported.
    fake_bin = tmp_path / "fake_bin"
    fake_bin.mkdir()
    fake_py = fake_bin / "python3.12"
    fake_py.write_text(
        f"#!{sys.executable}\n"
        "import subprocess, sys\n"
        "if len(sys.argv) >= 3 and sys.argv[1] == '-c' and 'PIL' in sys.argv[2]:\n"
        "    raise SystemExit(1)\n"
        "raise SystemExit(subprocess.call([sys.executable, *sys.argv[1:]]))\n",
        encoding="utf-8",
    )
    fake_py.chmod(0o755)
    fake_uv = fake_bin / "uv"
    fake_uv.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    fake_uv.chmod(0o755)

    res = _run_init(
        "--model",
        "qwen35",
        "--dataset",
        "mmr1_rl",
        "--step",
        "assets",
        "--venv",
        str(tmp_path / "missing_venv"),
        "--cache-root",
        str(tmp_path / "cache"),
        "--models-root",
        str(tmp_path / "models"),
        "--datasets-root",
        str(tmp_path / "datasets"),
        "--python",
        str(fake_py),
        "--dry-run",
        extra_env={"PATH": f"{fake_bin}:{os.environ.get('PATH', '')}"},
    )
    assert res.returncode == 0, f"assets --dry-run failed:\n{res.stdout}\n{res.stderr}"
    assert "uv run --no-project --no-progress" in res.stdout
    assert "--with pillow" in res.stdout
    assert "prepare_rl_assets.py dataset mmr1_rl" in res.stdout


@pytest.mark.parametrize(
    ("model", "dataset", "expected_recipe"),
    [
        ("gemma4", "mmr1_rl", "configs/rl/recipes/gemma4_geo3k.yaml"),
        ("qwen38", "mmr1_rl", "configs/rl/recipes/qwen38_geo3k_8gpu.yaml"),
        ("qwen38", "dapo17k", "configs/rl/recipes/qwen38_geo3k_8gpu.yaml"),
        ("inkling2", "mmr1_rl", "configs/rl/recipes/inkling2_small_geo3k_fp8_32gpu.yaml"),
        ("deepseek_v41", "mmr1_rl", "configs/rl/recipes/deepseek_v41_geo3k_fp8_32gpu.yaml"),
    ],
)
def test_init_rl_node_recipe_dataset_override_sets_input_check_val_files(
    tmp_path: Path,
    model: str,
    dataset: str,
    expected_recipe: str,
) -> None:
    datasets_root = tmp_path / "datasets"
    res = _run_init(
        "--model",
        model,
        "--dataset",
        dataset,
        "--step",
        "verify",
        "--venv",
        str(tmp_path / "venv"),
        "--cache-root",
        str(tmp_path / "cache"),
        "--datasets-root",
        str(datasets_root),
        "--dry-run",
    )
    assert res.returncode == 0, f"verify --dry-run failed:\n{res.stdout}\n{res.stderr}"
    expected_val = f"data.val_files={datasets_root / dataset / 'input-check.parquet'}"
    validate_lines = [
        line for line in res.stdout.splitlines() if "entry.rl.main validate" in line
    ]
    assert len(validate_lines) == 2, f"Expected validate_cmd + tis_validate_cmd, got:\n{res.stdout}"
    for line in validate_lines:
        argv = shlex.split(line.split("[dry-run]", 1)[1].strip())
        assert expected_recipe in argv
        assert "--data-dir" in argv
        assert str(datasets_root / dataset) in argv
        assert "--set" in argv
        assert expected_val in argv


def test_init_rl_node_model_symlink_dry_run_and_validation(tmp_path: Path) -> None:
    bad = _run_init("--model", "glm5", "--dataset", "dapo17k", "--model-symlink", "--dry-run")
    assert bad.returncode != 0

    src_dir = tmp_path / "nas_glm5"
    res = _run_init(
        "--model",
        "glm5",
        "--dataset",
        "dapo17k",
        "--step",
        "assets",
        "--model-local-source",
        str(src_dir),
        "--model-symlink",
        "--models-root",
        str(tmp_path / "models"),
        "--datasets-root",
        str(tmp_path / "datasets"),
        "--dry-run",
    )
    assert res.returncode == 0, res.stderr
    assert "--symlink" in res.stdout
    assert "--offline" in res.stdout
    assert str(src_dir) in res.stdout

    src_i2 = tmp_path / "local_inkling2"
    res_i2 = _run_init(
        "--model",
        "inkling2",
        "--dataset",
        "geo3k",
        "--step",
        "assets",
        "--model-local-source",
        str(src_i2),
        "--model-symlink",
        "--models-root",
        str(tmp_path / "models"),
        "--datasets-root",
        str(tmp_path / "datasets"),
        "--dry-run",
    )
    assert res_i2.returncode == 0, res_i2.stderr
    assert "prepare_rl_assets.py model inkling2" in res_i2.stdout
    assert "--symlink" in res_i2.stdout
    assert "--offline" in res_i2.stdout
    assert str(src_i2) in res_i2.stdout

    src_dsv = tmp_path / "local_dsv41"
    res_dsv = _run_init(
        "--model",
        "deepseek_v41",
        "--dataset",
        "dapo17k",
        "--step",
        "assets",
        "--model-local-source",
        str(src_dsv),
        "--model-symlink",
        "--models-root",
        str(tmp_path / "models"),
        "--datasets-root",
        str(tmp_path / "datasets"),
        "--dry-run",
    )
    assert res_dsv.returncode == 0, res_dsv.stderr
    assert "prepare_rl_assets.py model deepseek_v41" in res_dsv.stdout
    assert "--symlink" in res_dsv.stdout
    assert "--offline" in res_dsv.stdout
    assert str(src_dsv) in res_dsv.stdout
    assert not (tmp_path / "models").exists()


def test_init_rl_node_r580_ptx92_auto_enables_vllm_source_build(tmp_path: Path) -> None:
    """R580 (< 590) / CUDA < 13.2 drivers must auto-enable --vllm-source-build; R590+ / CUDA 13.2+ keeps wheel path."""
    # 1. R580 driver (580.173.02 / CUDA 13.1) -> auto-enables --vllm-source-build!
    r580_bin = tmp_path / "r580_bin"
    r580_bin.mkdir()
    r580_smi = r580_bin / "nvidia-smi"
    r580_smi.write_text(
        "#!/usr/bin/env bash\n"
        "if [[ \"${1:-}\" == \"--query-gpu=driver_version\" ]]; then\n"
        "  printf '580.173.02\\n'\n"
        "else\n"
        "  printf '| NVIDIA-SMI 580.173.02    Driver Version: 580.173.02    CUDA Version: 13.1 |\\n'\n"
        "fi\n",
        encoding="utf-8",
    )
    r580_smi.chmod(0o755)
    res_r580 = _run_init(
        "--model",
        "deepseek_v41",
        "--step",
        "env",
        "--venv",
        str(tmp_path / "venv_r580"),
        "--cache-root",
        str(tmp_path / "cache_r580"),
        "--dry-run",
        extra_env={"PATH": f"{r580_bin}:{os.environ.get('PATH', '')}"},
    )
    assert res_r580.returncode == 0, f"R580 env dry-run failed:\n{res_r580.stdout}\n{res_r580.stderr}"
    assert "auto-enabling --vllm-source-build" in res_r580.stdout
    assert "580.173.02" in res_r580.stdout
    assert "--no-install-package vllm" in res_r580.stdout
    assert "vLLM source build mode enabled" in res_r580.stdout
    assert "--vllm-base-wheel" not in res_r580.stdout
    assert "curl --fail --location" not in res_r580.stdout

    # 2. CUDA < 13.2 header fallback (when --query-gpu=driver_version is empty) -> auto-enables!
    cu131_bin = tmp_path / "cu131_bin"
    cu131_bin.mkdir()
    cu131_smi = cu131_bin / "nvidia-smi"
    cu131_smi.write_text(
        "#!/usr/bin/env bash\n"
        "if [[ \"${1:-}\" == \"--query-gpu=driver_version\" ]]; then\n"
        "  exit 1\n"
        "else\n"
        "  printf '| NVIDIA-SMI 585.00    Driver Version: 585.00    CUDA Version: 13.1 |\\n'\n"
        "fi\n",
        encoding="utf-8",
    )
    cu131_smi.chmod(0o755)
    res_cu131 = _run_init(
        "--model",
        "qwen35",
        "--step",
        "env",
        "--venv",
        str(tmp_path / "venv_cu131"),
        "--cache-root",
        str(tmp_path / "cache_cu131"),
        "--dry-run",
        extra_env={"PATH": f"{cu131_bin}:{os.environ.get('PATH', '')}"},
    )
    assert res_cu131.returncode == 0, res_cu131.stderr
    assert "auto-enabling --vllm-source-build" in res_cu131.stdout
    assert "CUDA 13.1" in res_cu131.stdout
    assert "--no-install-package vllm" in res_cu131.stdout

    # 3. R590+ driver (590.48.01 / CUDA 13.2) -> preserves fast PyPI base wheel path!
    r590_bin = tmp_path / "r590_bin"
    r590_bin.mkdir()
    r590_smi = r590_bin / "nvidia-smi"
    r590_smi.write_text(
        "#!/usr/bin/env bash\n"
        "if [[ \"${1:-}\" == \"--query-gpu=driver_version\" ]]; then\n"
        "  printf '590.48.01\\n'\n"
        "else\n"
        "  printf '| NVIDIA-SMI 590.48.01    Driver Version: 590.48.01    CUDA Version: 13.2 |\\n'\n"
        "fi\n",
        encoding="utf-8",
    )
    r590_smi.chmod(0o755)
    res_r590 = _run_init(
        "--model",
        "deepseek_v41",
        "--step",
        "env",
        "--venv",
        str(tmp_path / "venv_r590"),
        "--cache-root",
        str(tmp_path / "cache_r590"),
        "--dry-run",
        extra_env={"PATH": f"{r590_bin}:{os.environ.get('PATH', '')}"},
    )
    assert res_r590.returncode == 0, res_r590.stderr
    assert "auto-enabling --vllm-source-build" not in res_r590.stdout
    assert "--no-install-package vllm" not in res_r590.stdout
    assert (
        "curl --fail --location" in res_r590.stdout
        or "vLLM pinned to git source in uv.lock" in res_r590.stdout
    )

    # 4. Explicit --vllm-base-wheel on R580 is respected (never overridden by auto-guard).
    custom_whl = tmp_path / "vllm-0.35.0+cu131.whl"
    res_explicit_whl = _run_init(
        "--model",
        "qwen35",
        "--step",
        "env",
        "--vllm-base-wheel",
        str(custom_whl),
        "--venv",
        str(tmp_path / "venv_whl"),
        "--cache-root",
        str(tmp_path / "cache_whl"),
        "--dry-run",
        extra_env={"PATH": f"{r580_bin}:{os.environ.get('PATH', '')}"},
    )
    assert res_explicit_whl.returncode == 0, res_explicit_whl.stderr
    assert "auto-enabling --vllm-source-build" not in res_explicit_whl.stdout
    assert f"--vllm-base-wheel {custom_whl}" in res_explicit_whl.stdout
