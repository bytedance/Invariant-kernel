# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Pure-CPU unit and contract tests for release qualification orchestration and tiny processors.

Covers:
1. ``tools/impact_test_selector.py --all-models`` complete 7-model Layer 1-4 plan.
2. ``tools/run_release_qualification.py`` 4-wave schedule, ``MISSING_CHECKPOINT``
   fail-loud inventory (never silently skipping), ``--dry-run --json --markdown``,
   single-node ``--execute``, and hard exit gates (``0-ULP``, ``degradations=[]``,
   ``allocator_oom_retries == 0``).
3. All 7 ``tests/_abi/tiny_models.py::REGISTERED_SPECS`` emitting self-contained
   processor/preprocessor/tokenizer configs under ``transformers`` with zero
   external checkpoints present on disk.
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from _shared.repo_ast_cache import REPO_ROOT

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools import impact_test_selector as its  # noqa: E402
from tools import run_release_qualification as rr  # noqa: E402


def _make_fake_checkpoints(
    models_root: Path,
    model_ids: list[str] | None = None,
    *,
    include_shards: bool = True,
    include_receipt: bool = True,
    override_layers: int | None = None,
) -> None:
    targets = list(rr.RELEASE_MODELS_BY_ID) if model_ids is None else model_ids
    for mid in targets:
        spec = rr.ALL_RELEASE_SPECS_BY_ID[mid]
        ckpt_dir = models_root / spec.checkpoint_dir_names[0]
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        n_layers = (
            override_layers
            if override_layers is not None
            else (spec.expected_num_hidden_layers or 4)
        )
        (ckpt_dir / "config.json").write_text(
            json.dumps({"model_type": "stub", "num_hidden_layers": n_layers}) + "\n",
            encoding="utf-8",
        )
        if include_shards:
            (ckpt_dir / "model-00001-of-00001.safetensors").write_bytes(b"stub-weights")
            (ckpt_dir / "model.safetensors.index.json").write_text(
                json.dumps(
                    {
                        "metadata": {"total_size": 12},
                        "weight_map": {"model.embed_tokens.weight": "model-00001-of-00001.safetensors"},
                    }
                )
                + "\n",
                encoding="utf-8",
            )
        if include_receipt:
            receipt: dict[str, Any] = {
                "ok": True,
                "model": spec.model_id,
                "local_root": str(ckpt_dir.resolve()),
                "num_hidden_layers": n_layers,
                "weight_shards": 1,
            }
            if spec.checkpoint_revision is not None:
                receipt["revision"] = spec.checkpoint_revision
            (ckpt_dir / "checkpoint_verified.json").write_text(
                json.dumps(receipt) + "\n",
                encoding="utf-8",
            )


def _make_complete_kbench_runs(
    model_id: str,
    runs_dir: Path,
    *,
    kind: str,
    ratio_by_short: dict[str, float] | None = None,
    default_ratio: float = 0.75,
    canary_ratio: float = 1.05,
) -> dict[str, Any]:
    """Emit complete campaign-TOML-matching fast_l0_summary.json or canary_plus1_report.json files."""
    spec = rr.ALL_RELEASE_SPECS_BY_ID[model_id]
    matrix = rr.resolve_expected_kernel_campaign_matrix(spec.campaign_config, repo_root=REPO_ROOT)
    ratio_map = ratio_by_short or {}
    if kind == "kernel_benchmark_fast":
        for fname in matrix["expected_families"]:
            short = rr._normalize_kernel_family_short_name(fname, model_id)
            r_val = float(ratio_map.get(short, default_ratio))
            cell_ids = matrix["expected_cells_by_family"][fname]
            fam_dir = runs_dir / fname
            fam_dir.mkdir(parents=True, exist_ok=True)
            (fam_dir / "fast_l0_summary.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "family": fname,
                        "passed": True,
                        "coverage_complete": True,
                        "expected_total_cells": len(cell_ids),
                        "total_cells": len(cell_ids),
                        "done_cells": len(cell_ids),
                        "failed_cells": 0,
                        "cells": [
                            {"cell_id": cid, "status": "diagnostic_complete", "ratio": r_val}
                            for cid in cell_ids
                        ],
                    }
                ),
                encoding="utf-8",
            )
    else:
        for fname in matrix["expected_families"]:
            pair_ids = matrix["expected_canary_pairs_by_family"][fname]
            fam_dir = runs_dir / f"{fname}_canary_plus1"
            fam_dir.mkdir(parents=True, exist_ok=True)
            (fam_dir / "canary_plus1_report.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "family": fname,
                        "threshold": 1.25,
                        "passed": True,
                        "total_pairs": len(pair_ids),
                        "checked": len(pair_ids),
                        "passed_pairs": len(pair_ids),
                        "failed_pairs": 0,
                        "max_ratio": canary_ratio,
                        "results": [
                            {"pair_id": pid, "ok": True, "ratio": canary_ratio}
                            for pid in pair_ids
                        ],
                    }
                ),
                encoding="utf-8",
            )
    return matrix


@pytest.mark.contract
def test_impact_selector_all_models_covers_all_7_models_and_layers() -> None:
    report = its.analyze_all_models(REPO_ROOT)
    assert report.status == "GPU_REGRESSION_REQUIRED"
    assert report.requires_gpu_regression is True
    assert report.affected_models == its.MODEL_FAMILIES
    assert len(report.affected_models) == 7
    assert len(report.layer2_campaigns) == 7
    assert report.layer3_vllm_models == its.MODEL_FAMILIES
    assert report.layer3_sft_models == its.MODEL_FAMILIES
    assert len(report.layer4_rl_recipes) >= 7
    assert "layer1_gpu_pytest" in report.commands
    assert "layer2_kernel_benchmark" in report.commands
    assert "layer3_standalone" in report.commands
    assert "layer4_rl_smoke" in report.commands
    # Layer 2 must run --tier fast and --canary-plus1, never --tier full.
    for cmd in report.commands["layer2_kernel_benchmark"]:
        assert "--tier full" not in cmd

    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "tools" / "impact_test_selector.py"),
            "--all-models",
            "--json",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["base"] == "<all-models>"
    assert payload["affected_models"] == list(its.MODEL_FAMILIES)
    assert payload["status"] == "GPU_REGRESSION_REQUIRED"


@pytest.mark.contract
def test_release_qualification_marks_missing_checkpoints_loudly(tmp_path: Path) -> None:
    empty_models = tmp_path / "empty_models"
    empty_models.mkdir()
    plan = rr.build_release_qualification_plan(
        repo_root=REPO_ROOT,
        models_root=empty_models,
        output_dir=tmp_path / "out",
    )
    assert len(plan["selected_models"]) == 7
    assert set(plan["missing_checkpoints"]) == set(rr.RELEASE_MODELS_BY_ID)
    for mid, info in plan["checkpoint_inventory"].items():
        assert info["status"] == rr.STATUS_MISSING_CHECKPOINT
        assert info["checkpoint_path"] is None
        assert info["searched_paths"], f"{mid} must record searched_paths"

    # Wave 1 jobs need no external checkpoint -> PLANNED; Wave 2/3/4 jobs -> MISSING_CHECKPOINT.
    w1_jobs = [j for j in plan["jobs"] if j["wave"] == 1]
    w234_jobs = [j for j in plan["jobs"] if j["wave"] in (2, 3, 4)]
    assert w1_jobs and all(j["status"] == rr.STATUS_PLANNED for j in w1_jobs)
    assert w234_jobs and all(j["status"] == rr.STATUS_MISSING_CHECKPOINT for j in w234_jobs)

    scorecard = rr.aggregate_scorecard(plan)
    assert scorecard["overall_status"] == rr.STATUS_MISSING_CHECKPOINT
    assert scorecard["counts"][rr.STATUS_MISSING_CHECKPOINT] == len(w234_jobs)


@pytest.mark.contract
def test_release_qualification_4wave_structure_and_cli_dry_run(tmp_path: Path) -> None:
    models_root = tmp_path / "models"
    _make_fake_checkpoints(models_root)
    override_dir = tmp_path / "custom_dsv41"
    override_dir.mkdir()
    (override_dir / "config.json").write_text(
        json.dumps({"model_type": "deepseek_v41", "num_hidden_layers": 40}) + "\n",
        encoding="utf-8",
    )
    (override_dir / "model-00001-of-00001.safetensors").write_bytes(b"stub-weights")
    (override_dir / "checkpoint_verified.json").write_text(
        json.dumps(
            {
                "ok": True,
                "local_root": str(override_dir.resolve()),
                "num_hidden_layers": 40,
                "weight_shards": 1,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    json_out = tmp_path / "plan.json"
    md_out = tmp_path / "plan.md"
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "tools" / "run_release_qualification.py"),
            "--models-root",
            str(models_root),
            "--model-dir",
            f"deepseek_v41={override_dir}",
            "--dataset-path",
            str(tmp_path / "dapo17k"),
            "--output-dir",
            str(tmp_path / "out"),
            "--dry-run",
            "--json",
            "--json-output",
            str(json_out),
            "--markdown-output",
            str(md_out),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    bundle = json.loads(proc.stdout)
    assert json_out.is_file() and md_out.is_file()
    plan = bundle["plan"]
    scorecard = bundle["scorecard"]

    assert plan["missing_checkpoints"] == []
    assert plan["checkpoint_inventory"]["deepseek_v41"]["checkpoint_path"] == str(override_dir)
    assert scorecard["overall_status"] == rr.STATUS_PLANNED

    jobs = plan["jobs"]
    # Wave 1: Layer 1 GPU pytest (--junitxml) + 7/7 lifecycle + 7/7 kbench (--tier fast & --canary-plus1, explicit --gpus, NO --tier full)
    w1 = [j for j in jobs if j["wave"] == 1]
    assert sum(1 for j in w1 if j["kind"] == "tiny_lifecycle") == 7
    assert sum(1 for j in w1 if j["kind"] == "kernel_benchmark_fast") == 7
    assert sum(1 for j in w1 if j["kind"] == "kernel_benchmark_canary_plus1") == 7
    for j in w1:
        assert "--tier full" not in j["command"]
        if j["kind"] in ("kernel_benchmark_fast", "kernel_benchmark_canary_plus1"):
            assert "--gpus" in j["command_argv"]
        if j["kind"] in rr.PYTEST_ARTIFACT_JOB_KINDS:
            assert any(tok.startswith("--junitxml=") for tok in j["command_argv"])

    # Wave 2: 7/7 canonical standalone vLLM + 7/7 mandatory concurrency (B=1..512) = 14 jobs
    w2 = [j for j in jobs if j["wave"] == 2]
    w2_canon = [j for j in w2 if not j["job_id"].endswith("_concurrency")]
    w2_conc = [j for j in w2 if j["job_id"].endswith("_concurrency")]
    assert len(w2_canon) == 7
    assert len(w2_conc) == 7
    for j in w2_canon:
        spec = rr.RELEASE_MODELS_BY_ID[j["model_id"]]
        assert f"--arm {spec.vllm_arm}" in j["command"]
        assert f"--suite {spec.vllm_suite}" in j["command"]
        assert "--check-zero-ulp" in j["command"]
    for j in w2_conc:
        spec = rr.RELEASE_MODELS_BY_ID[j["model_id"]]
        assert f"--arm {spec.vllm_arm}" in j["command"]
        assert "--suite concurrency" in j["command"]
        assert "--check-zero-ulp" in j["command"]
        assert len(j["vllm_cases"]) == 9
        assert j["vllm_cases"][0] == "bs1_p512_g128"
        assert j["vllm_cases"][-1] == "bs512_p512_g128"

    # Wave 3: 4 x 8-GPU models (gemma4, qwen35, qwen38, qwen4_35b), SFT 2w+18b=20 steps + RL 20 steps
    w3 = [j for j in jobs if j["wave"] == 3]
    w3_sft = [j for j in w3 if j["kind"] == "sft_standalone"]
    w3_rl = [j for j in w3 if j["kind"] == "rl_smoke"]
    assert {j["model_id"] for j in w3_sft} == {"gemma4", "qwen35", "qwen38", "qwen4_35b"}
    assert {j["model_id"] for j in w3_rl} == {"gemma4", "qwen35", "qwen38", "qwen4_35b"}
    assert all(
        j["steps"] == 20
        and j["warmup_iters"] == 2
        and j["bench_iters"] == 18
        and j["include_optimizer_step"] is True
        and j["gpus_required"] == 8
        and "--warmup-iters 2" in j["command"]
        and "--bench-iters 18" in j["command"]
        and "--include-optimizer-step" in j["command"]
        and "--nnodes 1" in j["command"]
        and "--seq-len" in j["command"]
        and "--tokens-per-gpu" in j["command"]
        for j in w3_sft
    )
    assert all(j["steps"] == 20 and j["gpus_required"] == 8 and j["depends_on"] for j in w3_rl)

    # Wave 4: 3 x 32-GPU giant models (glm5, inkling2, deepseek_v41), SFT 2w+18b=20 steps + RL 10 steps
    w4 = [j for j in jobs if j["wave"] == 4]
    w4_sft = [j for j in w4 if j["kind"] == "sft_standalone"]
    w4_rl = [j for j in w4 if j["kind"] == "rl_smoke"]
    assert {j["model_id"] for j in w4_sft} == {"glm5", "inkling2", "deepseek_v41"}
    assert {j["model_id"] for j in w4_rl} == {"glm5", "inkling2", "deepseek_v41"}
    assert all(
        j["steps"] == 20
        and j["warmup_iters"] == 2
        and j["bench_iters"] == 18
        and j["gpus_required"] == 32
        and "--nnodes=4" in j["command"]
        and "--nnodes 4" in j["command"]
        and "--include-optimizer-step" in j["command"]
        and "--fsdp-cpu-offload" in j["command"]
        and "--seq-len" in j["command"]
        and "--tokens-per-gpu" in j["command"]
        for j in w4_sft
    )
    dsv41_sft = next(j for j in w4_sft if j["model_id"] == "deepseek_v41")
    assert "--async-activation-offload" in dsv41_sft["command"]
    assert all(j["steps"] == 10 and j["gpus_required"] == 32 and j["depends_on"] for j in w4_rl)

    # Verify every referenced campaign TOML and RL recipe YAML exists in the repository.
    for spec in rr.RELEASE_MODELS:
        assert (REPO_ROOT / spec.campaign_config).is_file(), spec.campaign_config
        assert (REPO_ROOT / spec.rl_recipe).is_file(), spec.rl_recipe

    md_text = md_out.read_text(encoding="utf-8")
    assert "# Release Qualification Scorecard" in md_text
    assert "`deepseek_v41`" in md_text
    assert "allocator_oom_retries == 0" in md_text


@pytest.mark.contract
def test_release_qualification_hard_exit_gates_and_local_execute(tmp_path: Path) -> None:
    models_root = tmp_path / "models"
    _make_fake_checkpoints(models_root, ["qwen35"])
    plan = rr.build_release_qualification_plan(
        repo_root=REPO_ROOT,
        models_root=models_root,
        output_dir=tmp_path / "out",
        models=["qwen35", "gemma4"],
        waves=[2],
        gpus="0",
    )
    jobs_by_id = {j["job_id"]: j for j in plan["jobs"]}

    # 1. Hard gate evaluation checks: status=='ok', 0-ULP, degradations=[], allocator_oom_retries == 0, jitter, HBM
    def _vllm_ok_payload(case_ids: list[str]) -> dict[str, Any]:
        return {
            "status": "ok",
            "tp_size": 1,
            "cases": [
                {
                    "case_id": cid,
                    "arms": {
                        "stock": {"status": "ok"},
                        "invariant": {
                            "status": "ok",
                            "engine_init_s": 42.0,
                            "zero_ulp_parity": {
                                "passed": True,
                                "samples_checked": 4,
                                "tokens_checked": 1024 if cid.endswith("_g256") else 16384,
                                "expected_checked_tokens": 1024 if cid.endswith("_g256") else 16384,
                                "token_id_mismatches": 0,
                                "logprob_bit_mismatches": 0,
                            },
                            "degradations": [],
                            "allocator_oom_retries": 0,
                            "steady_jitter_ratio": 1.03,
                            "peak_mem_reserved_gib": 95.0,
                            "steady_state": {"gen_tok_per_s": 5000.0},
                            "ragged_mixed": {"gen_tok_per_s": 4000.0},
                        },
                    },
                }
                for cid in case_ids
            ],
        }

    q35_job = jobs_by_id["w2_vllm_qwen35"]
    ok_res = rr.evaluate_job_result(
        q35_job,
        _vllm_ok_payload(q35_job["vllm_cases"]),
        returncode=0,
    )
    assert ok_res["status"] == rr.STATUS_PASS
    assert ok_res["zero_ulp_ok"] is True
    assert ok_res["peak_mem_reserved_gib"] == pytest.approx(95.0)

    bad_ulp = rr.evaluate_job_result(
        q35_job,
        {
            "status": "ok",
            "rollout_probs_diff_max": 1e-4,
            "degradations": [],
            "allocator_oom_retries": 0,
        },
        returncode=0,
    )
    assert bad_ulp["status"] == rr.STATUS_FAIL
    assert any("0-ULP" in r for r in bad_ulp["reasons"])

    bad_deg_payload = _vllm_ok_payload(q35_job["vllm_cases"])
    bad_deg_payload["cases"][0]["arms"]["invariant"]["degradations"] = [{"kind": "gpu_l2_deferred"}]
    bad_deg = rr.evaluate_job_result(q35_job, bad_deg_payload, returncode=0)
    assert bad_deg["status"] == rr.STATUS_FAIL
    assert bad_deg["degradations_count"] == 1

    bad_oom_payload = _vllm_ok_payload(q35_job["vllm_cases"])
    bad_oom_payload["cases"][0]["arms"]["invariant"]["allocator_oom_retries"] = 3
    bad_oom = rr.evaluate_job_result(q35_job, bad_oom_payload, returncode=0)
    assert bad_oom["status"] == rr.STATUS_FAIL
    assert bad_oom["allocator_oom_retries"] == 3

    # 2. Local execution runs qwen35 (PRESENT, both quick & concurrency) and refuses gemma4 (MISSING_CHECKPOINT).
    executed_cmds: list[list[str]] = []

    def _stub_runner(argv: list[str], **_kwargs: Any) -> Any:
        executed_cmds.append(list(argv))
        out_idx = argv.index("--json") + 1
        suite = argv[argv.index("--suite") + 1]
        from tools.bench_vllm_standalone import SUITE_CASES as _SC
        cids = [str(c["case_id"]) for c in _SC[suite]]
        Path(argv[out_idx]).write_text(
            json.dumps(
                {
                    "status": "ok",
                    "tp_size": 1,
                    "cases": [
                        {
                            "case_id": cid,
                            "arms": {
                                "stock": {"status": "ok"},
                                "invariant": {
                                    "status": "ok",
                                    "engine_init_s": 45.0,
                                    "zero_ulp_parity": {
                                        "passed": True,
                                        "samples_checked": 4,
                                        "tokens_checked": 4 * int(cid.rsplit("_g", 1)[1]),
                                        "expected_checked_tokens": 4 * int(cid.rsplit("_g", 1)[1]),
                                        "token_id_mismatches": 0,
                                        "logprob_bit_mismatches": 0,
                                    },
                                    "degradations": [],
                                    "allocator_oom_retries": 0,
                                    "steady_jitter_ratio": 1.02,
                                    "peak_mem_reserved_gib": 96.0,
                                    "steady_state": {"gen_tok_per_s": 5000.0},
                                    "ragged_mixed": {"gen_tok_per_s": 4000.0},
                                },
                            },
                        }
                        for cid in cids
                    ],
                }
            ),
            encoding="utf-8",
        )
        return SimpleNamespace(returncode=0, stdout="ok\n", stderr="")

    sc = rr.execute_local_plan(
        plan, repo_root=REPO_ROOT, output_dir=tmp_path / "out", runner=_stub_runner
    )
    assert len(executed_cmds) == 2
    assert all("--model-profile" in c and "qwen35" in c for c in executed_cmds)
    by_id = {r["job_id"]: r for r in sc["results"]}
    assert by_id["w2_vllm_qwen35"]["status"] == rr.STATUS_PASS
    assert by_id["w2_vllm_qwen35"]["zero_ulp_ok"] is True
    assert by_id["w2_vllm_qwen35_concurrency"]["status"] == rr.STATUS_PASS
    assert by_id["w2_vllm_gemma4"]["status"] == rr.STATUS_MISSING_CHECKPOINT
    assert by_id["w2_vllm_gemma4_concurrency"]["status"] == rr.STATUS_MISSING_CHECKPOINT
    assert sc["overall_status"] == rr.STATUS_MISSING_CHECKPOINT


@pytest.mark.contract
def test_every_emitted_wave1_to_wave4_command_parses_against_real_cli_parsers(
    tmp_path: Path,
) -> None:
    """Every emitted Wave 1-4 command must parse cleanly under the real target CLI argparse parsers."""
    from entry.rl import main as rl_main
    from tools import bench_veomni_train_standalone as sft_bench
    from tools import bench_vllm_standalone as vllm_bench
    from tools.kernel_benchmark import __main__ as kbench_cli

    models_root = tmp_path / "models"
    _make_fake_checkpoints(models_root)
    plan = rr.build_release_qualification_plan(
        repo_root=REPO_ROOT,
        models_root=models_root,
        dataset_path=tmp_path / "dapo17k",
        output_dir=tmp_path / "out",
    )

    kb_parser = kbench_cli.build_parser()
    vllm_parser = vllm_bench.build_parser()
    sft_parser = sft_bench.build_parser()
    rl_parser = rl_main.build_parser()

    checked = {"kbench": 0, "vllm": 0, "sft": 0, "rl": 0}
    for job in plan["jobs"]:
        argv = job["command_argv"]
        kind = job["kind"]
        if kind in ("kernel_benchmark_fast", "kernel_benchmark_canary_plus1"):
            idx = argv.index("tools.kernel_benchmark") + 1
            parsed = kb_parser.parse_args(argv[idx:])
            assert parsed.command == "campaign"
            assert parsed.runs_dir and parsed.manifests_dir and parsed.results_dir
            assert parsed.gpus is not None
            assert parsed.tier != "full"
            checked["kbench"] += 1
        elif kind == "vllm_standalone":
            spec = rr.RELEASE_MODELS_BY_ID[job["model_id"]]
            idx = argv.index("tools/bench_vllm_standalone.py") + 1
            parsed = vllm_parser.parse_args(argv[idx:])
            vllm_bench.validate_args(parsed)
            assert parsed.arm == spec.vllm_arm
            assert parsed.suite == job["vllm_suite"]
            assert parsed.check_zero_ulp is True
            assert parsed.model is not None and parsed.json_output is not None
            checked["vllm"] += 1
        elif kind == "sft_standalone":
            spec = rr.RELEASE_MODELS_BY_ID[job["model_id"]]
            idx = argv.index("tools/bench_veomni_train_standalone.py") + 1
            parsed = sft_parser.parse_args(argv[idx:])
            assert parsed.model is not None and parsed.json_output is not None
            assert parsed.nnodes == spec.sft_nnodes
            assert parsed.warmup_iters == 2
            assert parsed.bench_iters == 18
            assert parsed.include_optimizer_step is True
            assert parsed.seq_len == spec.sft_seq_len
            assert parsed.tokens_per_gpu == str(spec.sft_tokens_per_gpu)
            assert parsed.profile_breakdown is True and parsed.profile_memory is True
            if spec.model_id == "deepseek_v41":
                assert parsed.async_activation_offload is True
            checked["sft"] += 1
        elif kind == "rl_smoke":
            idx = argv.index("entry.rl.main") + 1
            parsed = rl_parser.parse_args(argv[idx:])
            assert parsed.command == "launch"
            assert parsed.gate1_artifact == job["artifact_json"]
            checked["rl"] += 1

    assert checked == {"kbench": 14, "vllm": 14, "sft": 7, "rl": 7}


@pytest.mark.contract
def test_evaluate_job_result_real_nested_schemas_across_vllm_sft_and_rl_gate1() -> None:
    """Hard exit gates must parse real nested JSON schemas from vLLM, SFT, and VeRL gate1."""
    vllm_job = {"job_id": "w2_vllm_qwen35", "wave": 2, "model_id": "qwen35", "kind": "vllm_standalone", "status": rr.STATUS_PLANNED}
    sft_job = {"job_id": "w4_sft_deepseek_v41", "wave": 4, "model_id": "deepseek_v41", "kind": "sft_standalone", "status": rr.STATUS_PLANNED}
    rl_job = {"job_id": "w4_rl_deepseek_v41", "wave": 4, "model_id": "deepseek_v41", "kind": "rl_smoke", "steps": 10, "status": rr.STATUS_PLANNED}

    # 1. Real bench_vllm_standalone.py --arm both schema (pass + parity_failed)
    vllm_ok = rr.evaluate_job_result(
        vllm_job,
        {
            "status": "ok",
            "tp_size": 1,
            "cases": [
                {
                    "case_id": "c1",
                    "arms": {
                        "stock": {"status": "ok"},
                        "invariant": {
                            "status": "ok",
                            "engine_init_s": 35.0,
                            "steady_state": {"gen_tok_per_s": 5000.0},
                            "zero_ulp_parity": {
                                "passed": True,
                                "samples_checked": 4,
                                "tokens_checked": 512,
                                "expected_checked_tokens": 512,
                                "token_id_mismatches": 0,
                                "logprob_bit_mismatches": 0,
                            },
                            "degradations": [],
                            "allocator_oom_retries": 0,
                            "steady_jitter_ratio": 1.02,
                            "peak_mem_reserved_gib": 95.0,
                        },
                    },
                }
            ],
        },
        returncode=0,
    )
    assert vllm_ok["status"] == rr.STATUS_PASS and vllm_ok["zero_ulp_ok"] is True

    vllm_bad = rr.evaluate_job_result(
        vllm_job,
        {
            "status": "parity_failed",
            "cases": [
                {
                    "case_id": "c1",
                    "arms": {
                        "stock": {"status": "ok"},
                        "invariant": {
                            "status": "parity_failed",
                            "zero_ulp_parity": {"passed": False},
                            "degradations": [],
                            "allocator_oom_retries": 0,
                            "steady_jitter_ratio": 1.02,
                            "peak_mem_reserved_gib": 95.0,
                        },
                    },
                }
            ],
        },
        returncode=0,
    )
    assert vllm_bad["status"] == rr.STATUS_FAIL and vllm_bad["zero_ulp_ok"] is False

    # 2. Real bench_veomni_train_standalone.py schema (pass + cuda_allocator_retries > 0 + point oom)
    sft_ok = rr.evaluate_job_result(
        sft_job,
        {
            "status": "ok",
            "completed": True,
            "expected_points": 1,
            "completed_points": 1,
            "degradations": [],
            "points": [
                {
                    "status": "ok",
                    "seq_len": 16384,
                    "tokens_per_gpu": 65536,
                    "include_optimizer_step": True,
                    "mfu_effective_pct": 18.4,
                    "step_ms": 15000.0,
                    "step_ms_max": 15500.0,
                    "peak_mem_alloc_gib": 141.2,
                    "peak_mem_reserved_gib": 162.0,
                }
            ],
            "profile_breakdowns": [
                {"memory_profile": {"cuda_allocator_retries": 0, "cuda_ooms": 0, "peak_bwd_alloc_gib": 141.2}}
            ],
        },
        returncode=0,
    )
    assert sft_ok["status"] == rr.STATUS_PASS
    assert sft_ok["mfu_6n_2250"] == pytest.approx(18.4)
    assert sft_ok["peak_hbm_gib"] == pytest.approx(141.2)
    assert sft_ok["allocator_oom_retries"] == 0

    sft_retry = rr.evaluate_job_result(
        sft_job,
        {
            "status": "ok",
            "degradations": [],
            "points": [
                {
                    "status": "ok",
                    "mfu_effective_pct": 18.4,
                    "step_ms": 15000.0,
                    "step_ms_max": 15500.0,
                    "peak_mem_alloc_gib": 152.99,
                    "peak_mem_reserved_gib": 168.0,
                }
            ],
            "profile_breakdowns": [
                {"memory_profile": {"cuda_allocator_retries": 2, "cuda_ooms": 0}}
            ],
        },
        returncode=0,
    )
    assert sft_retry["status"] == rr.STATUS_FAIL and sft_retry["allocator_oom_retries"] == 2

    sft_oom_pt = rr.evaluate_job_result(
        sft_job,
        {
            "status": "ok",
            "degradations": [],
            "points": [{"status": "oom", "mfu_effective_pct": 0.0}],
            "profile_breakdowns": [],
        },
        returncode=0,
    )
    assert sft_oom_pt["status"] == rr.STATUS_FAIL
    assert any("points[0]" in r for r in sft_oom_pt["reasons"])

    # Stderr fallback detects CUDACachingAllocator.cpp OOM retry even without memory_profile.
    sft_stderr_oom = rr.evaluate_job_result(
        sft_job,
        {"status": "ok", "degradations": []},
        returncode=0,
        stderr_text="[W CUDACachingAllocator.cpp:1234] allocator OOM retry triggered\n",
    )
    assert sft_stderr_oom["status"] == rr.STATUS_FAIL and sft_stderr_oom["allocator_oom_retries"] == 1

    # 3. Real gate1.py + terminal receipt schema (pass + mismatch)
    rl_ok = rr.evaluate_job_result(
        rl_job,
        {
            "schema_version": 3,
            "gate1_passed": True,
            "bitwise_mismatch_token_count": 0,
            "terminal_status": "completed",
            "completed_steps": 10,
            "target_steps": 10,
            "evaluated_steps": 10,
            "total_valid_tokens": 1024,
            "trajectory_diff_max": 0.0,
            "trajectory_mismatch_steps": [],
            "trajectory_zero_ulp_ok": True,
            "qualification_ready": True,
            "has_nonfinite_diff": False,
            "med_step_s": 200.0,
            "step_jitter_ratio": 1.05,
            "peak_hbm_gib": 99.0,
            "peak_mem_reserved_gib": 120.0,
            "degradations": [],
            "allocator_oom_retries": 0,
        },
        returncode=0,
    )
    assert rl_ok["status"] == rr.STATUS_PASS and rl_ok["zero_ulp_ok"] is True

    rl_bad = rr.evaluate_job_result(
        rl_job,
        {
            "schema_version": 3,
            "gate1_passed": False,
            "bitwise_mismatch_token_count": 4,
            "terminal_status": "ok",
            "completed_steps": 10,
            "target_steps": 10,
            "trajectory_diff_max": 0.0,
            "med_step_s": 200.0,
            "step_jitter_ratio": 1.05,
            "peak_hbm_gib": 99.0,
            "peak_mem_reserved_gib": 120.0,
            "degradations": [],
            "allocator_oom_retries": 0,
        },
        returncode=0,
    )
    assert rl_bad["status"] == rr.STATUS_FAIL and rl_bad["zero_ulp_ok"] is False


@pytest.mark.contract
def test_all_7_tiny_model_specs_registry_and_pure_cpu_ple_unpadding_contracts() -> None:
    """P1-1 pure-CPU contract: tiny-model registry & PLE (512,160)->(416,160) unpadding pass with zero optional stack deps."""
    from _abi import tiny_models as tm

    assert len(tm.REGISTERED_SPECS) == 7
    assert {s.name for s in tm.REGISTERED_SPECS} == set(rr.RELEASE_MODELS_BY_ID)
    multimodal = {s.name for s in tm.REGISTERED_SPECS if s.is_multimodal}
    text_only = {s.name for s in tm.REGISTERED_SPECS if not s.is_multimodal}
    assert multimodal == {"gemma4", "qwen35", "qwen38", "qwen4_35b"}
    assert text_only == {"glm5", "inkling2", "deepseek_v41"}

    # Qwen3.8 tiny spec FP32 A_log predicate & scoring bindings are pure Python.
    assert tm.QWEN38_TINY_SPEC.fp32_param_predicate is not None
    assert tm.QWEN38_TINY_SPEC.fp32_param_predicate("model.language_model.layers.0.linear_attn.A_log")
    assert tm.QWEN38_TINY_SPEC.compute_training_logprobs is tm._qwen4_35b_training_logprobs

    # Pure-PyTorch mock of Qwen3.8 PLE embedding verifies (512, 160) -> (416, 160) unpadding + reload
    # and FP32 preservation of A_log without importing transformers or vllm.
    class _StubShard(torch.nn.Module):
        def __init__(self, idx: int) -> None:
            super().__init__()
            data = (torch.arange(512 * 160, dtype=torch.float32).view(512, 160) * 1e-3 + (idx + 1)).to(
                torch.bfloat16
            )
            self.weight = torch.nn.Parameter(data)

    class _StubNgram(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            for idx in range(4):
                setattr(self, f"shard_{idx}", _StubShard(idx))

    class _StubPleEmbedding(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.rows_per_checkpoint_shard = 416
            self.padded_rows_per_shard = 512
            self.ngram_embedding = _StubNgram()
            self.A_log = torch.nn.Parameter(torch.ones((8,), dtype=torch.float32))

    ple_emb = _StubPleEmbedding()
    clean_ple = tm._build_clean_checkpoint_state_dict(
        ple_emb, preserve_fp32_predicate=tm.QWEN38_TINY_SPEC.fp32_param_predicate
    )
    assert clean_ple["A_log"].dtype == torch.float32
    for idx in range(4):
        key = f"ngram_embedding.shard_{idx}.weight"
        assert clean_ple[key].shape == (416, 160)
        assert clean_ple[key].dtype == torch.bfloat16
        expected = getattr(ple_emb.ngram_embedding, f"shard_{idx}").weight[:416].detach().clone()
        assert torch.equal(clean_ple[key], expected)


@pytest.mark.full
@pytest.mark.stack
def test_all_7_tiny_model_specs_emit_valid_self_contained_processor_configs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Stack integration (deselected in minimal CPU tier): all 7 tiny specs emit valid transformers processors."""
    transformers = pytest.importorskip("transformers")
    from _abi import tiny_models as tm

    # Block any accidental fallback to local ./models snapshots so
    # the synthetic emitters are strictly exercised on bare CPU.
    orig_save_helper = tm._save_bf16_ckpt_with_tokenizer

    def _isolated_save_helper(*args: Any, **kwargs: Any) -> None:
        kwargs["snapshot_candidates"] = (tmp_path / "nonexistent_snapshot",)
        orig_save_helper(*args, **kwargs)

    monkeypatch.setattr(tm, "_save_bf16_ckpt_with_tokenizer", _isolated_save_helper)

    class _StubModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.stub = torch.nn.Parameter(torch.zeros((2, 2), dtype=torch.bfloat16))

        def save_pretrained(self, save_directory: Path | str, **_kwargs: Any) -> None:
            (Path(save_directory) / "model.safetensors").write_bytes(b"stub")

    assert len(tm.REGISTERED_SPECS) == 7
    checked_multimodal: list[str] = []
    checked_text: list[str] = []

    for spec in tm.REGISTERED_SPECS:
        assert spec.is_available(), f"{spec.name} should be available in test environment"
        cfg = spec.build_config()
        ckpt_dir = tmp_path / f"{spec.name}_ckpt"
        spec.save_hf_checkpoint(_StubModel(), cfg, ckpt_dir)
        assert (ckpt_dir / "config.json").is_file(), f"{spec.name}: missing config.json"

        if spec.is_multimodal:
            checked_multimodal.append(spec.name)
            assert (ckpt_dir / "preprocessor_config.json").is_file(), (
                f"{spec.name}: missing preprocessor_config.json under transformers "
                f"{transformers.__version__}"
            )
            assert (ckpt_dir / "tokenizer.json").is_file(), f"{spec.name}: missing tokenizer.json"
            assert (ckpt_dir / "tokenizer_config.json").is_file(), (
                f"{spec.name}: missing tokenizer_config.json"
            )
            proc = transformers.AutoProcessor.from_pretrained(
                ckpt_dir, trust_remote_code=(spec.name == "qwen4_35b")
            )
            assert proc is not None
            batch = spec.build_multimodal_batch(ckpt_dir, torch.device("cpu"))
            assert batch["input_ids"].ndim == 2 and batch["input_ids"].shape[1] > 0
            assert "pixel_values" in batch
            if spec.name == "gemma4":
                assert batch["pixel_values"].dtype == torch.float32
            img_tok_id = getattr(cfg, "image_token_id", None)
            if img_tok_id is not None:
                n_img = int((batch["input_ids"] == int(img_tok_id)).sum().item())
                assert n_img > 0, (
                    f"{spec.name}: synthetic processor emitted 0 tokens matching "
                    f"cfg.image_token_id={img_tok_id}"
                )
        else:
            checked_text.append(spec.name)
            batch = spec.build_multimodal_batch(ckpt_dir, torch.device("cpu"))
            assert batch["input_ids"].ndim == 2 and batch["input_ids"].shape[1] > 0

    assert set(checked_multimodal) == {"gemma4", "qwen35", "qwen38", "qwen4_35b"}
    assert set(checked_text) == {"glm5", "inkling2", "deepseek_v41"}

    # Anti-regression: Gemma 4 tiny config keeps full 27L frozen vision tower so both
    # `gemma4_vision.py` (27 FA4 layers) and `gemma4_vision_rms.py` (189 RMSNorms) remain
    # strict; Qwen3.8 tiny config emits `deepstack_visual_indexes=[]`, `ple_conv_kernel_size=4`,
    # preserves FP32 `A_log`, routes Stage D scoring via `_qwen38_scoring`, and bounds graphs.
    g4_cfg = tm.GEMMA4_TINY_SPEC.build_config()
    assert g4_cfg.vision_config.num_hidden_layers == 27
    assert g4_cfg.text_config.num_hidden_layers == 2
    assert g4_cfg.text_config.tie_word_embeddings is True
    g4_vllm_kw = tm.GEMMA4_TINY_SPEC.vllm_engine_kwargs(tmp_path / "gemma4_ckpt")
    assert g4_vllm_kw["compilation_config"]["cudagraph_capture_sizes"] == [1, 2, 4]
    assert g4_vllm_kw["mm_processor_cache_gb"] == 0
    g4_gen_cfg = json.loads((tmp_path / "gemma4_ckpt" / "generation_config.json").read_text(encoding="utf-8"))
    assert g4_gen_cfg["suppress_tokens"] == [258880, 258884]

    q38_cfg = tm.QWEN38_TINY_SPEC.build_config()
    assert q38_cfg.vision_config.deepstack_visual_indexes == []
    assert q38_cfg.vision_config.hidden_act == "gelu_pytorch_tanh"
    assert q38_cfg.text_config.ple_conv_kernel_size == 4
    assert tm.QWEN38_TINY_SPEC.fp32_param_predicate is not None
    assert tm.QWEN38_TINY_SPEC.fp32_param_predicate("model.language_model.layers.0.linear_attn.A_log")
    assert tm.QWEN38_TINY_SPEC.compute_training_logprobs is tm._qwen4_35b_training_logprobs
    q38_saved = json.loads((tmp_path / "qwen38_ckpt" / "config.json").read_text(encoding="utf-8"))
    assert q38_saved["vision_config"]["deepstack_visual_indexes"] == []
    q38_vllm_kw = tm.QWEN38_TINY_SPEC.vllm_engine_kwargs(tmp_path / "qwen38_ckpt")
    assert q38_vllm_kw["compilation_config"]["cudagraph_capture_sizes"] == [1, 2, 4]


@pytest.mark.full
@pytest.mark.stack
def test_qwen38_tiny_ple_shard_416_to_512_round_trip() -> None:
    """Stack integration: unpadded (416, 160) Qwen3.8 checkpoint PLE shards reload strictly as (512, 160)."""
    import torch

    from _abi import tiny_models as tm

    if not tm.QWEN38_TINY_SPEC.is_available():
        pytest.skip("qwen38 upstream model classes are not available")

    cfg = tm.QWEN38_TINY_SPEC.build_config()
    with torch.device("meta"):
        model = tm.QWEN38_TINY_SPEC.build_hf_model(cfg)

    ple_emb = model.model.language_model.layers[1].ple.ple_embedding
    assert int(ple_emb.rows_per_checkpoint_shard) == 416
    assert int(ple_emb.padded_rows_per_shard) == 512

    ple_emb.to_empty(device="cpu")
    with torch.no_grad():
        for idx in range(4):
            w = getattr(ple_emb.ngram_embedding, f"shard_{idx}").weight
            assert w.shape == (512, 160)
            w.copy_(
                (torch.arange(w.numel(), dtype=torch.float32).view_as(w) * 1e-3 + (idx + 1)).to(
                    w.dtype
                )
            )

    clean_ple = tm._build_clean_checkpoint_state_dict(ple_emb)
    for idx in range(4):
        assert clean_ple[f"ngram_embedding.shard_{idx}.weight"].shape == (416, 160)

    sd = dict(model.state_dict())
    ple_prefix = "model.language_model.layers.1.ple.ple_embedding."
    for key, tensor in clean_ple.items():
        sd[f"{ple_prefix}{key}"] = tensor.clone()

    with torch.no_grad():
        for idx in range(4):
            getattr(ple_emb.ngram_embedding, f"shard_{idx}").weight.fill_(-99.0)

    model.load_state_dict(sd, strict=True)
    for idx in range(4):
        w = getattr(ple_emb.ngram_embedding, f"shard_{idx}").weight
        expected = clean_ple[f"ngram_embedding.shard_{idx}.weight"]
        assert w.shape == (512, 160)
        assert torch.equal(w[:416], expected)
        assert torch.equal(w[416:], torch.zeros((96, 160), dtype=w.dtype))


@pytest.mark.contract
def test_sft_mfu_18pct_default_gate_and_explicit_allowlist() -> None:
    """Default SFT 6N MFU gate is >= 18.0% (@2250); allowlist {qwen38, qwen4_35b} enforces explicit floors."""
    assert rr.DEFAULT_SFT_MFU_MIN_PCT == pytest.approx(18.0)
    assert set(rr.SFT_MFU_ALLOWLIST) == {"qwen38", "qwen4_35b"}

    # Non-allowlisted models (registered and unseen future models) fail at 17.9% and pass at 18.0%.
    def _sft_base_ok(mfu: float | None = None) -> dict[str, Any]:
        d: dict[str, Any] = {
            "status": "ok",
            "completed": True,
            "expected_points": 1,
            "completed_points": 1,
            "world_size": 32,
            "fsdp_size": 32,
            "ep_size": 8,
            "arm": "invariant_veomni",
            "seq_len": 16384,
            "tokens_per_gpu": 65536,
            "include_optimizer_step": True,
            "degradations": [],
            "allocator_oom_retries": 0,
            "step_ms": 15000.0,
            "step_ms_max": 15500.0,
            "peak_hbm_gib": 120.0,
            "peak_mem_reserved_gib": 140.0,
        }
        if mfu is not None:
            d["mfu_6n_2250"] = mfu
        return d

    for mid in ("deepseek_v41", "gemma4", "glm5", "inkling2", "qwen35", "future_model_v9"):
        job = {
            "job_id": f"w4_sft_{mid}",
            "wave": 4,
            "model_id": mid,
            "kind": "sft_standalone",
            "status": rr.STATUS_PLANNED,
        }
        fail_low = rr.evaluate_job_result(job, _sft_base_ok(17.9), returncode=0)
        assert fail_low["status"] == rr.STATUS_FAIL
        assert fail_low["sft_mfu_min_pct"] == pytest.approx(18.0)
        assert any("18.0%" in r for r in fail_low["reasons"])

        fail_missing = rr.evaluate_job_result(job, _sft_base_ok(None), returncode=0)
        assert fail_missing["status"] == rr.STATUS_FAIL
        assert any("missing" in r for r in fail_missing["reasons"])

        pass_exact = rr.evaluate_job_result(job, _sft_base_ok(18.0), returncode=0)
        assert pass_exact["status"] == rr.STATUS_PASS

    # Allowlisted models enforce their explicit floor (still FAIL below floor!).
    for mid, floor in (("qwen38", 10.0), ("qwen4_35b", 14.5)):
        job = {
            "job_id": f"w3_sft_{mid}",
            "wave": 3,
            "model_id": mid,
            "kind": "sft_standalone",
            "status": rr.STATUS_PLANNED,
        }
        fail_below = rr.evaluate_job_result(job, _sft_base_ok(round(floor - 0.1, 2)), returncode=0)
        assert fail_below["status"] == rr.STATUS_FAIL
        assert fail_below["sft_mfu_min_pct"] == pytest.approx(floor)
        assert any("[allowlist]" in r for r in fail_below["reasons"])

        pass_at = rr.evaluate_job_result(job, _sft_base_ok(floor), returncode=0)
        assert pass_at["status"] == rr.STATUS_PASS


@pytest.mark.contract
def test_history_jsonl_prev_best_latest_filters_workload_mismatch_and_regressions(
    tmp_path: Path,
) -> None:
    """Verify append-only JSONL Prev Best selection, WORKLOAD_MISMATCH, and all 4 regression gates."""
    ledger = rr.load_history_ledger(rr.DEFAULT_HISTORY_DIR)

    # 1. Prev Best vs latest & filter selection on glm5 SFT (16.09% @ 767086c, 25.2% @ fdd79a8, 17.9% @ 2348c5c).
    glm5_w = "32gpu|fsdp=32|ep=8|arm=invariant_veomni_fp8|seq=32768|tok=65536|offload=fsdp_cpu|opt_step=true"
    rec_best, _, mm_best = rr.select_prev_best_record(
        ledger["glm5"], stage="sft", workload=glm5_w, compare_mode="best"
    )
    assert mm_best is False and rec_best is not None
    assert rec_best["commit"] == "fdd79a8" and rec_best["metrics"]["mfu_6n_2250"] == pytest.approx(25.2)

    rec_latest, _, mm_latest = rr.select_prev_best_record(
        ledger["glm5"], stage="sft", workload=glm5_w, compare_mode="latest"
    )
    assert mm_latest is False and rec_latest is not None
    assert rec_latest["commit"] == "2348c5c" and rec_latest["metrics"]["mfu_6n_2250"] == pytest.approx(17.9)

    rec_by_date, _, _ = rr.select_prev_best_record(
        ledger["glm5"], stage="sft", workload=glm5_w, compare_date="2026-12-02"
    )
    assert rec_by_date is not None and rec_by_date["commit"] == "767086c"

    rec_by_commit, _, _ = rr.select_prev_best_record(
        ledger["glm5"], stage="sft", workload=glm5_w, compare_commit="fdd7"
    )
    assert rec_by_commit is not None and rec_by_commit["commit"] == "fdd79a8"

    # 2. WORKLOAD_MISMATCH guard: different workload never silently compares apples-to-oranges.
    dsv41_sft_job = {
        "job_id": "w4_sft_deepseek_v41",
        "wave": 4,
        "model_id": "deepseek_v41",
        "kind": "sft_standalone",
        "gpus_required": 32,
        "status": rr.STATUS_PLANNED,
    }
    mismatch_res = rr.evaluate_job_result(
        dsv41_sft_job,
        {
            "status": "ok",
            "completed": True,
            "expected_points": 1,
            "completed_points": 1,
            "degradations": [],
            "allocator_oom_retries": 0,
            "points": [
                {
                    "status": "ok",
                    "world_size": 32,
                    "seq_len": 4096,
                    "tokens_per_gpu": 32768,
                    "include_optimizer_step": True,
                    "mfu_effective_pct": 19.5,
                    "step_ms": 9100.0,
                    "step_ms_max": 9500.0,
                    "peak_mem_alloc_gib": 110.0,
                    "peak_mem_reserved_gib": 130.0,
                }
            ],
        },
        returncode=0,
        history_ledger=ledger,
    )
    assert mismatch_res["status"] == rr.STATUS_PASS
    assert mismatch_res["history_verdict"] == rr.VERDICT_WORKLOAD_MISMATCH
    assert mismatch_res["history_comparison"]["available_workloads"]

    # 3. SFT MFU regression (> 1.0 pp or > 5% rel) FAILS; FLAT & IMPROVED PASS.
    dsv41_w = "32gpu|fsdp=32|ep=8|arm=invariant_veomni_fp8|seq=16384|tok=65536|offload=fsdp_cpu|opt_step=true"
    dsv41_sft_topo = {
        "completed": True,
        "expected_points": 1,
        "completed_points": 1,
        "world_size": 32,
        "fsdp_size": 32,
        "ep_size": 8,
        "arm": "invariant_veomni_fp8",
        "seq_len": 16384,
        "tokens_per_gpu": 65536,
        "fsdp_cpu_offload": True,
        "include_optimizer_step": True,
    }
    sft_reg = rr.evaluate_job_result(
        dsv41_sft_job,
        {
            "status": "ok",
            **dsv41_sft_topo,
            "degradations": [],
            "allocator_oom_retries": 0,
            "workload": dsv41_w,
            "mfu_6n_2250": 19.5,  # -1.40 pp vs Prev Best 20.90% -> REGRESSION
            "step_ms": 16500.0,
            "step_ms_max": 17000.0,
            "peak_hbm_gib": 136.5,
            "peak_mem_reserved_gib": 155.0,
        },
        returncode=0,
        history_ledger=ledger,
    )
    assert sft_reg["status"] == rr.STATUS_FAIL
    assert sft_reg["history_verdict"] == rr.VERDICT_REGRESSION
    assert "2026-12-23@6c256d4" in sft_reg["history_comparison"]["summary"]

    sft_flat = rr.evaluate_job_result(
        dsv41_sft_job,
        {
            "status": "ok",
            **dsv41_sft_topo,
            "degradations": [],
            "allocator_oom_retries": 0,
            "workload": dsv41_w,
            "mfu_6n_2250": 20.8,
            "step_ms": 15450.0,
            "step_ms_max": 15900.0,
            "peak_hbm_gib": 136.5,
            "peak_mem_reserved_gib": 155.0,
        },
        returncode=0,
        history_ledger=ledger,
    )
    assert sft_flat["status"] == rr.STATUS_PASS
    assert sft_flat["history_verdict"] == rr.VERDICT_FLAT

    sft_imp = rr.evaluate_job_result(
        dsv41_sft_job,
        {
            "status": "ok",
            **dsv41_sft_topo,
            "degradations": [],
            "allocator_oom_retries": 0,
            "workload": dsv41_w,
            "mfu_6n_2250": 22.5,  # +1.60 pp -> IMPROVED
            "step_ms": 14200.0,
            "step_ms_max": 14600.0,
            "peak_hbm_gib": 134.0,
            "peak_mem_reserved_gib": 155.0,
        },
        returncode=0,
        history_ledger=ledger,
    )
    assert sft_imp["status"] == rr.STATUS_PASS
    assert sft_imp["history_verdict"] == rr.VERDICT_IMPROVED

    # 4. Peak HBM jump > 8% FAILS gate even when MFU is flat.
    sft_hbm_reg = rr.evaluate_job_result(
        dsv41_sft_job,
        {
            "status": "ok",
            **dsv41_sft_topo,
            "degradations": [],
            "allocator_oom_retries": 0,
            "workload": dsv41_w,
            "mfu_6n_2250": 20.9,
            "step_ms": 15400.0,
            "step_ms_max": 15800.0,
            "peak_hbm_gib": 150.0,  # +10.0% vs 136.41 GiB -> REGRESSION
            "peak_mem_reserved_gib": 165.0,
        },
        returncode=0,
        history_ledger=ledger,
    )
    assert sft_hbm_reg["status"] == rr.STATUS_FAIL
    assert sft_hbm_reg["history_verdict"] == rr.VERDICT_REGRESSION
    assert any("peak_hbm_gib" in r for r in sft_hbm_reg["reasons"])

    # 5. Wave 2 vLLM tok/s drop > 5% FAILS gate; +6% IMPROVED PASSES.
    g4_vllm_job = {
        "job_id": "w2_vllm_gemma4",
        "wave": 2,
        "model_id": "gemma4",
        "kind": "vllm_standalone",
        "tp": 1,
        "status": rr.STATUS_PLANNED,
    }
    vllm_reg = rr.evaluate_job_result(
        g4_vllm_job,
        {
            "status": "ok",
            "cases": [
                {
                    "case_id": "bs64_p512_g4096",
                    "arms": {
                        "invariant": {
                            "status": "ok",
                            "zero_ulp_parity": {
                                "passed": True,
                                "samples_checked": 4,
                                "tokens_checked": 16384,
                                "expected_checked_tokens": 16384,
                            },
                            "degradations": [],
                            "allocator_oom_retries": 0,
                            "steady_jitter_ratio": 1.03,
                            "peak_mem_reserved_gib": 92.0,
                            "steady_state": {"gen_tok_per_s": 6400.0},  # -7.3% vs 6904.0
                            "ragged_mixed": {"gen_tok_per_s": 5300.0},
                        }
                    },
                }
            ],
        },
        returncode=0,
        history_ledger=ledger,
    )
    assert vllm_reg["status"] == rr.STATUS_FAIL
    assert vllm_reg["history_verdict"] == rr.VERDICT_REGRESSION
    assert any("steady_gen_tok_s" in r for r in vllm_reg["reasons"])

    vllm_imp = rr.evaluate_job_result(
        g4_vllm_job,
        {
            "status": "ok",
            "tp_size": 1,
            "cases": [
                {
                    "case_id": "bs64_p512_g4096",
                    "arms": {
                        "invariant": {
                            "status": "ok",
                            "engine_init_s": 40.0,
                            "zero_ulp_parity": {
                                "passed": True,
                                "samples_checked": 4,
                                "tokens_checked": 16384,
                                "expected_checked_tokens": 16384,
                            },
                            "degradations": [],
                            "allocator_oom_retries": 0,
                            "steady_jitter_ratio": 1.03,
                            "peak_mem_reserved_gib": 92.0,
                            "steady_state": {"gen_tok_per_s": 7350.0},  # +6.5%
                            "ragged_mixed": {"gen_tok_per_s": 5650.0},  # +6.5%
                        }
                    },
                }
            ],
        },
        returncode=0,
        history_ledger=ledger,
    )
    assert vllm_imp["status"] == rr.STATUS_PASS
    assert vllm_imp["history_verdict"] == rr.VERDICT_IMPROVED

    # 6. Wave 4 RL med_step_s slowdown > 10% FAILS gate.
    dsv41_rl_job = {
        "job_id": "w4_rl_deepseek_v41",
        "wave": 4,
        "model_id": "deepseek_v41",
        "kind": "rl_smoke",
        "gpus_required": 32,
        "steps": 10,
        "arm": "invariant_veomni_fp8",
        "recipe": "configs/rl/recipes/deepseek_v41_dapo_fp8_32gpu.yaml",
        "status": rr.STATUS_PLANNED,
    }
    rl_reg = rr.evaluate_job_result(
        dsv41_rl_job,
        {
            "gate1_passed": True,
            "bitwise_mismatch_token_count": 0,
            "terminal_status": "ok",
            "completed_steps": 10,
            "target_steps": 10,
            "trajectory_diff_max": 0.0,
            "med_step_s": 252.0,  # +28.9% vs 195.488s -> REGRESSION
            "step_jitter_ratio": 1.04,
            "peak_hbm_gib": 99.5,
            "peak_mem_reserved_gib": 120.0,
            "degradations": [],
            "allocator_oom_retries": 0,
        },
        returncode=0,
        history_ledger=ledger,
    )
    assert rl_reg["status"] == rr.STATUS_FAIL
    assert rl_reg["history_verdict"] == rr.VERDICT_REGRESSION
    assert any("med_step_s" in r for r in rl_reg["reasons"])

    # 7. Markdown rendering shows Prev Best (date@sha) -> Current (Delta / Verdict) and avoids "baseline" UI headers.
    models_root = tmp_path / "models"
    _make_fake_checkpoints(models_root, ["deepseek_v41"])
    plan = rr.build_release_qualification_plan(
        repo_root=REPO_ROOT,
        models_root=models_root,
        output_dir=tmp_path / "out",
        models=["deepseek_v41"],
        waves=[4],
    )
    sc = rr.aggregate_scorecard(
        plan,
        job_results={"w4_sft_deepseek_v41": sft_reg, "w4_rl_deepseek_v41": rl_reg},
        history_ledger=ledger,
        history_dir=rr.DEFAULT_HISTORY_DIR,
    )
    md = rr.render_markdown_scorecard(plan, sc)
    assert "Prev Best (date@sha) -> Current (Delta / Verdict)" in md
    assert "Prev Best Verdict" in md
    assert "2026-12-23@6c256d4" in md
    assert "REGRESSION" in md
    assert "Baseline" not in md and "baseline" not in md.lower()


@pytest.mark.contract
def test_append_history_records_is_strictly_append_only_and_requires_comment(
    tmp_path: Path,
) -> None:
    """append_history_records must enforce required non-empty comment and never overwrite prior lines."""
    hist_dir = tmp_path / "history"
    hist_dir.mkdir()
    seed_line = (
        '{"date":"2026-12-23","version":"v0.2.0","commit":"6c256d4","model":"deepseek_v41",'
        '"stage":"sft","workload":"32gpu|fsdp=32|ep=8|arm=invariant_veomni_fp8|seq=16384|tok=65536|offload=fsdp_cpu",'
        '"metrics":{"mfu_6n_2250":20.9,"step_ms":15409.5,"peak_hbm_gib":136.41,"oom_retries":0},'
        '"experiment_ref":"docs/benchmarks/deepseek_v41/sft.md",'
        '"comment":"Seeded R3 Lever 1B record."}\n'
    )
    dsv_file = hist_dir / "deepseek_v41.jsonl"
    dsv_file.write_text(seed_line, encoding="utf-8")

    scorecard = {
        "results": [
            {
                "job_id": "w4_sft_deepseek_v41",
                "model_id": "deepseek_v41",
                "kind": "sft_standalone",
                "status": rr.STATUS_PASS,
                "zero_ulp_ok": None,
                "degradations_count": 0,
                "allocator_oom_retries": 0,
                "workload": "32gpu|fsdp=32|ep=8|arm=invariant_veomni_fp8|seq=16384|tok=65536|offload=fsdp_cpu",
                "mfu_6n_2250": 22.1,
                "step_ms": 14550.0,
                "peak_hbm_gib": 135.2,
            },
            {
                "job_id": "w4_rl_deepseek_v41",
                "model_id": "deepseek_v41",
                "kind": "rl_smoke",
                "status": rr.STATUS_FAIL,
                "zero_ulp_ok": False,
                "degradations_count": 0,
                "allocator_oom_retries": 0,
                "workload": "32gpu|arm=invariant_veomni_fp8|recipe=deepseek_v41_dapo_fp8_32gpu",
                "med_step_s": 260.0,
                "peak_hbm_gib": 100.0,
            },
        ]
    }

    with pytest.raises(ValueError, match="comment"):
        rr.append_history_records(
            scorecard,
            history_dir=hist_dir,
            date="2026-12-28",
            version="v0.2.0",
            commit="abc1234",
            experiment_ref="docs/benchmarks/deepseek_v41/sft.md",
            comment="   ",
        )

    with pytest.raises(ValueError, match="forbidden internal path"):
        rr.append_history_records(
            scorecard,
            history_dir=hist_dir,
            date="2026-12-28",
            version="v0.2.0",
            commit="abc1234",
            experiment_ref="/opt/" + "tiger/private/report.md",
            comment="Should fail internal path check.",
        )

    appended = rr.append_history_records(
        scorecard,
        history_dir=hist_dir,
        date="2026-12-28",
        version="v0.2.0",
        commit="abc1234",
        experiment_ref="docs/benchmarks/deepseek_v41/sft.md",
        comment="v0.2.0 release qualification with fused EP scatter (+1.2 pp 6N MFU).",
    )
    assert len(appended) == 1
    lines = dsv_file.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert lines[0] + "\n" == seed_line
    parsed_new = json.loads(lines[1])
    assert parsed_new["commit"] == "abc1234"
    assert parsed_new["metrics"]["mfu_6n_2250"] == pytest.approx(22.1)
    assert parsed_new["comment"].startswith("v0.2.0 release qualification")


@pytest.mark.contract
def test_checked_in_7_model_history_jsonl_ledgers_are_valid_public_and_resolvable() -> None:
    """Every REGISTERED_SPECS model must have a valid 4-stage docs/benchmarks/history/<model>.jsonl."""
    from _abi import tiny_models as tm

    # OSS portability guard: tools/run_release_qualification.py must NEVER import internal tools/loop_driver.py.
    rr_src = (REPO_ROOT / "tools" / "run_release_qualification.py").read_text(encoding="utf-8")
    assert "loop_driver" not in rr_src, (
        "tools/run_release_qualification.py must stay OSS-portable with zero loop_driver dependency"
    )

    assert rr.DEFAULT_HISTORY_DIR.is_dir()
    ledger = rr.load_history_ledger(rr.DEFAULT_HISTORY_DIR)
    registered_names = {spec.name for spec in tm.REGISTERED_SPECS}
    assert registered_names == set(rr.RELEASE_MODELS_BY_ID)
    assert registered_names.issubset(set(ledger))

    for mid in sorted(registered_names):
        jsonl_path = rr.DEFAULT_HISTORY_DIR / f"{mid}.jsonl"
        assert jsonl_path.is_file(), f"missing history ledger {jsonl_path}"
        raw_text = jsonl_path.read_text(encoding="utf-8")
        raw_lower = raw_text.lower()
        for forbidden in rr._INTERNAL_PATH_TOKENS:
            assert forbidden not in raw_lower, f"{jsonl_path} contains internal path {forbidden!r}"

        recs = ledger[mid]
        assert recs, f"{jsonl_path} must not be empty"
        stages = {r["stage"] for r in recs}
        assert stages == {"kernel", "inference", "sft", "rl"}, (
            f"{mid} history must cover all 4 stages (kernel, inference, sft, rl); got {stages}"
        )
        for rec in recs:
            assert isinstance(rec["comment"], str) and rec["comment"].strip(), (
                f"{jsonl_path}: every line requires non-empty comment"
            )
            ref_path = REPO_ROOT / rec["experiment_ref"]
            assert ref_path.is_file(), (
                f"{jsonl_path}: experiment_ref {rec['experiment_ref']!r} does not resolve to a tracked file"
            )
            if rec["stage"] == "kernel":
                gm_keys = [k for k in rec["metrics"] if k.startswith("gm_")]
                assert gm_keys, f"{mid} kernel history must record family geomean gm_* ratios"
                assert isinstance(rec["metrics"].get("canary_plus1_max_ratio"), (int, float))
                assert 0.0 < rec["metrics"]["canary_plus1_max_ratio"] <= 1.25
            elif rec["stage"] == "sft":
                assert isinstance(rec["metrics"].get("mfu_6n_2250"), (int, float))
                assert rec["metrics"]["mfu_6n_2250"] > 0.0
            elif rec["stage"] == "inference":
                assert isinstance(rec["metrics"].get("steady_gen_tok_s"), (int, float))
                assert rec["metrics"]["steady_gen_tok_s"] > 0.0
            elif rec["stage"] == "rl":
                assert isinstance(rec["metrics"].get("med_step_s"), (int, float))
                assert rec["metrics"]["med_step_s"] > 0.0

    # Backwards-compatible stage alias: "vllm" normalizes cleanly to canonical "inference".
    vllm_alias_rec = dict(ledger["gemma4"][1])
    vllm_alias_rec["stage"] = "vllm"
    normalized = rr.validate_history_record(vllm_alias_rec)
    assert normalized["stage"] == "inference"

    # Negative check: missing or empty comment must fail validate_history_record.
    sample = dict(ledger["gemma4"][0])
    sample.pop("comment")
    with pytest.raises(ValueError, match="comment"):
        rr.validate_history_record(sample)
    sample["comment"] = "   "
    with pytest.raises(ValueError, match="comment"):
        rr.validate_history_record(sample)


@pytest.mark.contract
def test_stage_kernel_prev_best_comparison_and_regression_gates() -> None:
    """Wave 1 kernel jobs compare family geomeans + canary_plus1_max_ratio against matching-matrix Prev Best."""
    spec = rr.RELEASE_MODELS_BY_ID["deepseek_v41"]
    matrix = rr.resolve_expected_kernel_campaign_matrix(spec.campaign_config, repo_root=REPO_ROOT)
    k_workload = matrix["canonical_workload"]
    # Seed a matching-matrix synthetic Prev Best ledger for deepseek_v41 so exact matrix comparison is tested.
    base_gms = {
        f"gm_{sf}": (0.3935 if sf == "sparse_mqa" else (0.3863 if sf == "mhc" else 0.50))
        for sf in matrix["expected_short_families"]
    }
    ledger = {
        "deepseek_v41": [
            {
                "date": "2026-12-23",
                "version": "v0.2.0",
                "commit": "f95b50c",
                "model": "deepseek_v41",
                "stage": "kernel",
                "workload": k_workload,
                "metrics": {"canary_plus1_max_ratio": 1.0751, **base_gms},
                "experiment_ref": "docs/benchmarks/deepseek_v41/kernel.md",
                "comment": "Matching-matrix kernel baseline.",
                "gate_eligible": True,
            }
        ]
    }
    k_fast_job = {
        "job_id": "w1_kbench_fast_deepseek_v41",
        "wave": 1,
        "model_id": "deepseek_v41",
        "kind": "kernel_benchmark_fast",
        "campaign_config": spec.campaign_config,
        "expected_workload": k_workload,
        "status": rr.STATUS_PLANNED,
    }
    k_plus1_job = {
        "job_id": "w1_kbench_plus1_deepseek_v41",
        "wave": 1,
        "model_id": "deepseek_v41",
        "kind": "kernel_benchmark_canary_plus1",
        "campaign_config": spec.campaign_config,
        "expected_workload": k_workload,
        "status": rr.STATUS_PLANNED,
    }
    full_gms = {sf: base_gms[f"gm_{sf}"] for sf in matrix["expected_short_families"]}
    full_canary_fams = {
        fn: {"passed": True, "checked": len(matrix["expected_canary_pairs_by_family"][fn])}
        for fn in matrix["expected_families"]
    }

    # 1. Geomean regression > 5% vs Prev Best (0.3935 -> 0.4250 = +8.0%) FAILS gate.
    gm_reg = rr.evaluate_job_result(
        k_fast_job,
        {
            "status": "ok",
            "coverage_complete": True,
            "done_cells": matrix["expected_total_cells"],
            "family_geomeans": {**full_gms, "sparse_mqa": 0.4250, "mhc": 0.3860},
        },
        returncode=0,
        history_ledger=ledger,
    )
    assert gm_reg["status"] == rr.STATUS_FAIL
    assert gm_reg["history_verdict"] == rr.VERDICT_REGRESSION
    assert any("gm_sparse_mqa" in r for r in gm_reg["reasons"])

    # 2. Geomean improvement >= 5% (0.3935 -> 0.3600 = -8.5%) PASSES as IMPROVED.
    gm_imp = rr.evaluate_job_result(
        k_fast_job,
        {
            "status": "ok",
            "coverage_complete": True,
            "done_cells": matrix["expected_total_cells"],
            "family_geomeans": {**full_gms, "sparse_mqa": 0.3600, "mhc": 0.3850},
        },
        returncode=0,
        history_ledger=ledger,
    )
    assert gm_imp["status"] == rr.STATUS_PASS
    assert gm_imp["history_verdict"] == rr.VERDICT_IMPROVED

    # 3. canary_plus1_max_ratio > 1.25 FAILS hard gate AND flags REGRESSION.
    canary_fail = rr.evaluate_job_result(
        k_plus1_job,
        {
            "status": "ok",
            "coverage_complete": True,
            "passed_pairs": matrix["expected_total_canary_pairs"],
            "families": full_canary_fams,
            "canary_plus1_max_ratio": 1.27,
        },
        returncode=0,
        history_ledger=ledger,
    )
    assert canary_fail["status"] == rr.STATUS_FAIL
    assert canary_fail["history_verdict"] == rr.VERDICT_REGRESSION
    assert any("1.25x" in r for r in canary_fail["reasons"])

    # 4. canary_plus1_max_ratio <= 1.25 within band PASSES as FLAT.
    canary_ok = rr.evaluate_job_result(
        k_plus1_job,
        {
            "status": "ok",
            "coverage_complete": True,
            "passed_pairs": matrix["expected_total_canary_pairs"],
            "families": full_canary_fams,
            "canary_plus1_max_ratio": 1.08,
        },
        returncode=0,
        history_ledger=ledger,
    )
    assert canary_ok["status"] == rr.STATUS_PASS
    assert canary_ok["history_verdict"] == rr.VERDICT_FLAT


@pytest.mark.contract
def test_cli_scorecard_dir_history_comparison_and_append_history(tmp_path: Path) -> None:
    """CLI --scorecard-dir + --history-dir + --append-history enforces --record-comment and appends."""
    models_root = tmp_path / "models"
    _make_fake_checkpoints(models_root, ["deepseek_v41"])
    score_dir = tmp_path / "artifacts"
    score_dir.mkdir()
    ledger = rr.load_history_ledger(rr.DEFAULT_HISTORY_DIR)
    sft_w = "32gpu|fsdp=32|ep=8|arm=invariant_veomni_fp8|seq=16384|tok=65536|offload=fsdp_cpu|opt_step=true"
    rl_w = "32gpu|arm=invariant_veomni_fp8|recipe=deepseek_v41_dapo_fp8_32gpu"
    prev_sft, _, _ = rr.select_prev_best_record(ledger["deepseek_v41"], stage="sft", workload=sft_w)
    prev_rl, _, _ = rr.select_prev_best_record(ledger["deepseek_v41"], stage="rl", workload=rl_w)
    assert prev_sft is not None and prev_rl is not None
    (score_dir / "w4_sft_deepseek_v41.json").write_text(
        json.dumps(
            {
                "status": "ok",
                "completed": True,
                "expected_points": 1,
                "completed_points": 1,
                "world_size": 32,
                "fsdp_size": 32,
                "ep_size": 8,
                "arm": "invariant_veomni_fp8",
                "seq_len": 16384,
                "tokens_per_gpu": 65536,
                "fsdp_cpu_offload": True,
                "include_optimizer_step": True,
                "degradations": [],
                "allocator_oom_retries": 0,
                "workload": sft_w,
                "mfu_6n_2250": round(float(prev_sft["metrics"]["mfu_6n_2250"]) + 1.5, 2),
                "step_ms": round(float(prev_sft["metrics"]["step_ms"]) * 0.94, 1),
                "step_ms_max": round(float(prev_sft["metrics"]["step_ms"]) * 0.96, 1),
                "peak_hbm_gib": round(float(prev_sft["metrics"]["peak_hbm_gib"]) - 1.0, 2),
                "peak_mem_reserved_gib": 160.0,
            }
        ),
        encoding="utf-8",
    )
    (score_dir / "w4_rl_deepseek_v41.json").write_text(
        json.dumps(
            {
                "gate1_passed": True,
                "bitwise_mismatch_token_count": 0,
                "terminal_status": "completed",
                "completed_steps": 10,
                "target_steps": 10,
                "evaluated_steps": 10,
                "total_valid_tokens": 1024,
                "trajectory_diff_max": 0.0,
                "trajectory_zero_ulp_ok": True,
                "qualification_ready": True,
                "has_nonfinite_diff": False,
                "med_step_s": round(float(prev_rl["metrics"]["med_step_s"]) * 0.99, 2),
                "step_jitter_ratio": 1.03,
                "peak_hbm_gib": round(float(prev_rl["metrics"]["peak_hbm_gib"]) - 0.5, 2),
                "peak_mem_reserved_gib": 115.0,
                "degradations": [],
                "allocator_oom_retries": 0,
            }
        ),
        encoding="utf-8",
    )

    hist_dir = tmp_path / "history"
    hist_dir.mkdir()
    orig_text = (rr.DEFAULT_HISTORY_DIR / "deepseek_v41.jsonl").read_text(encoding="utf-8")
    orig_lines = orig_text.splitlines()
    (hist_dir / "deepseek_v41.jsonl").write_text(orig_text, encoding="utf-8")

    # 1. --append-history without --record-comment must fail CLI argument validation.
    bad_proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "tools" / "run_release_qualification.py"),
            "--models-root",
            str(models_root),
            "--models",
            "deepseek_v41",
            "--waves",
            "4",
            "--scorecard-dir",
            str(score_dir),
            "--history-dir",
            str(hist_dir),
            "--append-history",
            "--json",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_proc.returncode != 0
    assert "--record-comment" in bad_proc.stderr

    # 2. With non-empty --record-comment, passes gate (IMPROVED + FLAT) and appends 2 compact lines.
    ok_proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "tools" / "run_release_qualification.py"),
            "--models-root",
            str(models_root),
            "--models",
            "deepseek_v41",
            "--waves",
            "4",
            "--scorecard-dir",
            str(score_dir),
            "--history-dir",
            str(hist_dir),
            "--append-history",
            "--record-date",
            "2026-12-28",
            "--record-version",
            "v0.2.0",
            "--record-commit",
            "deadbee",
            "--experiment-ref",
            "docs/benchmarks/deepseek_v41/sft.md",
            "--record-comment",
            "v0.2.0 qualification run verifying +1.10 pp SFT MFU improvement and flat RL step.",
            "--json",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert ok_proc.returncode == 0, ok_proc.stderr
    bundle = json.loads(ok_proc.stdout)
    sc = bundle["scorecard"]
    assert sc["overall_status"] == rr.STATUS_PASS
    assert sc["history_summary"]["counts"][rr.VERDICT_IMPROVED] == 1
    assert sc["history_summary"]["counts"][rr.VERDICT_FLAT] == 1
    assert len(sc["appended_history_records"]) == 2

    new_lines = (hist_dir / "deepseek_v41.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(new_lines) == len(orig_lines) + 2
    assert new_lines[: len(orig_lines)] == orig_lines


@pytest.mark.contract
def test_emitted_wave1_to_wave4_workloads_match_history_and_missing_artifact_fails_closed(
    tmp_path: Path,
) -> None:
    """Every job kind must fail closed on missing artifact_json (including pytest) and derive exact canonical workloads."""
    models_root = tmp_path / "models"
    _make_fake_checkpoints(models_root)
    plan = rr.build_release_qualification_plan(
        repo_root=REPO_ROOT,
        models_root=models_root,
        dataset_path=tmp_path / "dapo17k",
        output_dir=tmp_path / "out",
    )
    ledger = rr.load_history_ledger(rr.DEFAULT_HISTORY_DIR)

    # 1. Fail-closed check (P1-3): payload=None with returncode=0 MUST fail for EVERY job kind
    #    (including layer1_gpu_pytest and tiny_lifecycle!).
    seen_kinds: set[str] = set()
    for job in plan["jobs"]:
        kind = job["kind"]
        seen_kinds.add(kind)
        res = rr.evaluate_job_result(job, None, returncode=0, history_ledger=ledger)
        assert res["status"] == rr.STATUS_FAIL, f"{job['job_id']} ({kind}) must fail closed without artifact_json"
        assert any("missing expected artifact_json" in r for r in res["reasons"])
    assert seen_kinds == set(rr.REQUIRED_ARTIFACT_JOB_KINDS)

    # 2. Every emitted Wave 1-4 JSON-artifact job evaluates cleanly when complete terminal + health telemetry is supplied.
    checked_jobs = 0
    for job in plan["jobs"]:
        kind = job["kind"]
        if kind not in rr.JSON_ARTIFACT_JOB_KINDS:
            continue
        mid = job["model_id"]
        spec = rr.RELEASE_MODELS_BY_ID[mid]
        recs = ledger[mid]

        if kind == "kernel_benchmark_fast":
            matrix = rr.resolve_expected_kernel_campaign_matrix(spec.campaign_config, repo_root=REPO_ROOT)
            payload = {
                "status": "ok",
                "coverage_complete": True,
                "done_cells": matrix["expected_total_cells"],
                "failed_cells": 0,
                "family_geomeans": {sf: 0.70 for sf in matrix["expected_short_families"]},
                "degradations": [],
                "allocator_oom_retries": 0,
            }
            res = rr.evaluate_job_result(job, payload, returncode=0, history_ledger=ledger)
            assert res["workload"] == matrix["canonical_workload"]
        elif kind == "kernel_benchmark_canary_plus1":
            matrix = rr.resolve_expected_kernel_campaign_matrix(spec.campaign_config, repo_root=REPO_ROOT)
            payload = {
                "status": "ok",
                "passed": True,
                "coverage_complete": True,
                "passed_pairs": matrix["expected_total_canary_pairs"],
                "failed_pairs": 0,
                "canary_plus1_max_ratio": 1.05,
                "families": {
                    fn: {"passed": True, "checked": len(matrix["expected_canary_pairs_by_family"][fn])}
                    for fn in matrix["expected_families"]
                },
                "degradations": [],
                "allocator_oom_retries": 0,
            }
            res = rr.evaluate_job_result(job, payload, returncode=0, history_ledger=ledger)
            assert res["workload"] == matrix["canonical_workload"]
        elif kind == "vllm_standalone":
            arm_key = "invariant" if spec.vllm_arm == "both" else spec.vllm_arm
            if job["vllm_suite"] in ("quick", "concurrency"):
                case_entries = []
                for cid in job["vllm_cases"]:
                    w = f"tp={spec.vllm_tp}|arm={arm_key}|case={cid}"
                    best_inf, _, inf_mm = rr.select_prev_best_record(recs, stage="inference", workload=w)
                    m_ref = (
                        best_inf["metrics"]
                        if (not inf_mm and best_inf is not None)
                        else {"steady_gen_tok_s": 5000.0, "ragged_gen_tok_s": 4000.0}
                    )
                    arms_dict: dict[str, Any] = {
                        arm_key: {
                            "status": "ok",
                            "engine_init_s": 55.0,
                            "zero_ulp_parity": {
                                "passed": True,
                                "samples_checked": 4,
                                "tokens_checked": 4 * int(cid.rsplit("_g", 1)[1]),
                                "expected_checked_tokens": 4 * int(cid.rsplit("_g", 1)[1]),
                                "token_id_mismatches": 0,
                                "logprob_bit_mismatches": 0,
                            },
                            "degradations": [],
                            "allocator_oom_retries": 0,
                            "steady_jitter_ratio": 1.03,
                            "peak_mem_reserved_gib": 110.0,
                            "steady_state": {"gen_tok_per_s": m_ref["steady_gen_tok_s"]},
                            "ragged_mixed": {"gen_tok_per_s": m_ref.get("ragged_gen_tok_s", 4000.0)},
                        }
                    }
                    if spec.vllm_arm == "both":
                        arms_dict["stock"] = {"status": "ok"}
                    case_entries.append({"case_id": cid, "arms": arms_dict})
                payload = {"status": "ok", "arm": spec.vllm_arm, "tp_size": spec.vllm_tp, "cases": case_entries}
            else:
                w = f"tp={spec.vllm_tp}|arm={arm_key}|case={job['vllm_cases'][0]}"
                best_inf, _, inf_mm = rr.select_prev_best_record(recs, stage="inference", workload=w)
                assert inf_mm is False and best_inf is not None
                m_ref = best_inf["metrics"]
                payload = {
                    "status": "ok",
                    "arm": arm_key,
                    "engine_init_s": 55.0,
                    "engine_kwargs": {"tensor_parallel_size": spec.vllm_tp},
                    "workloads": {
                        "steady_state": {"batch_size": 32, "prompt_len": 2048, "gen_len": 256}
                    },
                    "steady_state": {"gen_tok_per_s": m_ref["steady_gen_tok_s"]},
                    "ragged_mixed": {"gen_tok_per_s": m_ref["ragged_gen_tok_s"]},
                    "zero_ulp_parity": {
                        "passed": True,
                        "samples_checked": 4,
                        "tokens_checked": 1024,
                        "expected_checked_tokens": 1024,
                        "token_id_mismatches": 0,
                        "logprob_bit_mismatches": 0,
                    },
                    "degradations": [],
                    "allocator_oom_retries": 0,
                    "steady_jitter_ratio": 1.03,
                    "peak_mem_reserved_gib": 120.0,
                }
            res = rr.evaluate_job_result(job, payload, returncode=0, history_ledger=ledger)
        elif kind == "sft_standalone":
            expected_w = (
                f"{job['gpus_required']}gpu|fsdp={job['gpus_required']}|ep={spec.sft_ep_size}"
                f"|arm={spec.sft_arm}|seq={spec.sft_seq_len}|tok={spec.sft_tokens_per_gpu}"
            )
            if spec.sft_fsdp_cpu_offload:
                expected_w += "|offload=fsdp_cpu"
            expected_w += "|opt_step=true"
            prev_rec, _, is_mm = rr.select_prev_best_record(recs, stage="sft", workload=expected_w)
            min_mfu, _ = rr.resolve_sft_mfu_gate(mid)
            m_ref = (
                prev_rec["metrics"]
                if (not is_mm and prev_rec is not None)
                else {"mfu_6n_2250": max(min_mfu + 1.0, 20.0), "step_ms": 15000.0, "peak_hbm_gib": 110.0}
            )
            payload = {
                "status": "ok",
                "completed": True,
                "expected_points": 1,
                "completed_points": 1,
                "degradations": [],
                "config": {
                    "warmup_iters": 2,
                    "bench_iters": 18,
                    "include_optimizer_step": True,
                    "dataset_path": str(tmp_path / "dapo17k"),
                    "random_weights": False,
                    "peak_tflops": 2250.0,
                },
                "points": [
                    {
                        "status": "ok",
                        "iters": 18,
                        "world_size": job["gpus_required"],
                        "fsdp_size": job["gpus_required"],
                        "seq_len": spec.sft_seq_len,
                        "tokens_per_gpu": spec.sft_tokens_per_gpu,
                        "ep_size": spec.sft_ep_size,
                        "fsdp_cpu_offload": spec.sft_fsdp_cpu_offload,
                        "include_optimizer_step": True,
                        "arm": spec.sft_arm,
                        "mfu_effective_pct": m_ref["mfu_6n_2250"],
                        "step_ms": m_ref["step_ms"],
                        "step_ms_max": round(float(m_ref["step_ms"]) * 1.03, 2),
                        "peak_mem_alloc_gib": m_ref["peak_hbm_gib"],
                        "peak_mem_reserved_gib": round(float(m_ref["peak_hbm_gib"]) + 15.0, 2),
                    }
                ],
                "profile_breakdowns": [
                    {"memory_profile": {"cuda_allocator_retries": 0, "cuda_ooms": 0}}
                ],
            }
            res = rr.evaluate_job_result(job, payload, returncode=0, history_ledger=ledger)
            assert res["workload"] == expected_w
        else:  # rl_smoke: real Step-0 gate1 JSON + sibling terminal receipt + file_logger/metrics.jsonl
            rl_w = f"{job['gpus_required']}gpu|arm={spec.rl_arm}|recipe={Path(spec.rl_recipe).stem}"
            prev_rec, _, is_mm = rr.select_prev_best_record(recs, stage="rl", workload=rl_w)
            assert is_mm is False and prev_rec is not None, f"{mid}: missing RL history for {rl_w}"
            m_ref = prev_rec["metrics"]
            rl_dir = tmp_path / f"rl_dir_{mid}"
            fl_dir = rl_dir / "file_logger"
            fl_dir.mkdir(parents=True, exist_ok=True)
            n_steps = int(job["steps"])
            fl_lines = [
                json.dumps(
                    {
                        "step": 1,
                        "data": {
                            "timing_s/step": m_ref["med_step_s"] * 2.0,
                            "perf/max_memory_allocated_gb": m_ref["peak_hbm_gib"] - 1.0,
                            "perf/max_memory_reserved_gb": m_ref["peak_hbm_gib"] + 15.0,
                            "training/rollout_probs_diff_max": 0.0,
                        },
                    }
                )
            ]
            for s in range(2, n_steps + 1):
                fl_lines.append(
                    json.dumps(
                        {
                            "step": s,
                            "data": {
                                "timing_s/step": m_ref["med_step_s"],
                                "perf/max_memory_allocated_gb": m_ref["peak_hbm_gib"],
                                "perf/max_memory_reserved_gb": m_ref["peak_hbm_gib"] + 15.0,
                                "training/rollout_probs_diff_max": 0.0,
                            },
                        }
                    )
                )
            (fl_dir / "metrics.jsonl").write_text("\n".join(fl_lines) + "\n", encoding="utf-8")
            (rl_dir / "rl_terminal_receipt.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "is_terminal_receipt": True,
                        "evidence_scope": "terminal_run",
                        "model": mid,
                        "run_id": f"run-{mid}",
                        "terminal_status": "completed",
                        "exit_code": 0,
                        "step0_gate1_passed": True,
                        "completed_steps": n_steps,
                        "target_steps": n_steps,
                        "evaluated_steps": n_steps,
                        "passed_steps": n_steps,
                        "total_valid_tokens": 1024,
                        "trajectory_diff_max": 0.0,
                        "trajectory_mismatch_steps": [],
                        "trajectory_nonfinite_steps": [],
                        "trajectory_zero_ulp_ok": True,
                        "terminal_ok": True,
                        "qualification_ready": True,
                        "has_nonfinite_diff": False,
                        "degradations": [],
                        "allocator_oom_retries": 0,
                    }
                ),
                encoding="utf-8",
            )
            payload = {"schema_version": 3, "gate1_passed": True, "bitwise_mismatch_token_count": 0}
            res = rr.evaluate_job_result(
                job, payload, returncode=0, rl_out_dir=rl_dir, history_ledger=ledger
            )
            assert res["med_step_s"] == pytest.approx(m_ref["med_step_s"])
            assert res["peak_hbm_gib"] == pytest.approx(m_ref["peak_hbm_gib"])
            assert res["completed_steps"] == n_steps

        assert res["status"] == rr.STATUS_PASS, f"{job['job_id']} failed: {res['reasons']}"
        checked_jobs += 1

    assert checked_jobs == 42

    # 3. Multi-case Wave 2 catches regression in FIRST case (bs96_p256_g256) even if SECOND case is flat.
    dsv_vllm_job = next(j for j in plan["jobs"] if j["job_id"] == "w2_vllm_deepseek_v41")
    dsv_vllm_reg = rr.evaluate_job_result(
        dsv_vllm_job,
        {
            "status": "ok",
            "arm": "invariant_fp8",
            "tp_size": 8,
            "cases": [
                {
                    "case_id": "bs96_p256_g256",
                    "arms": {
                        "invariant_fp8": {
                            "status": "ok",
                            "zero_ulp_parity": {
                                "passed": True,
                                "samples_checked": 4,
                                "tokens_checked": 1024,
                                "expected_checked_tokens": 1024,
                            },
                            "degradations": [],
                            "allocator_oom_retries": 0,
                            "steady_jitter_ratio": 1.03,
                            "peak_mem_reserved_gib": 140.0,
                            "steady_state": {"gen_tok_per_s": 3900.0},  # -11.8% vs 4422.3 -> REGRESSION
                            "ragged_mixed": {"gen_tok_per_s": 3400.0},
                        }
                    },
                },
                {
                    "case_id": "bs64_p512_g4096",
                    "arms": {
                        "invariant_fp8": {
                            "status": "ok",
                            "zero_ulp_parity": {
                                "passed": True,
                                "samples_checked": 4,
                                "tokens_checked": 16384,
                                "expected_checked_tokens": 16384,
                            },
                            "degradations": [],
                            "allocator_oom_retries": 0,
                            "steady_jitter_ratio": 1.03,
                            "peak_mem_reserved_gib": 140.0,
                            "steady_state": {"gen_tok_per_s": 3413.2},  # FLAT
                            "ragged_mixed": {"gen_tok_per_s": 2743.9},
                        }
                    },
                },
            ],
        },
        returncode=0,
        history_ledger=ledger,
    )
    assert dsv_vllm_reg["status"] == rr.STATUS_FAIL
    assert dsv_vllm_reg["history_verdict"] == rr.VERDICT_REGRESSION
    assert any("bs96_p256_g256" in r and "steady_gen_tok_s" in r for r in dsv_vllm_reg["reasons"])

    # 4. Multi-point SFT sweep selects exact planned point (16K@65K, not 16K@131K) and uses its own peak HBM.
    dsv_sft_job = next(j for j in plan["jobs"] if j["job_id"] == "w4_sft_deepseek_v41")
    sft_multi = rr.evaluate_job_result(
        dsv_sft_job,
        {
            "status": "ok",
            "completed": True,
            "expected_points": 2,
            "completed_points": 2,
            "degradations": [],
            "points": [
                {
                    "status": "ok",
                    "iters": 18,
                    "world_size": 32,
                    "fsdp_size": 32,
                    "seq_len": 16384,
                    "tokens_per_gpu": 65536,
                    "ep_size": 8,
                    "fsdp_cpu_offload": True,
                    "include_optimizer_step": True,
                    "arm": "invariant_veomni_fp8",
                    "mfu_effective_pct": 21.0,
                    "step_ms": 15300.0,
                    "step_ms_max": 15700.0,
                    "peak_mem_alloc_gib": 136.4,  # planned point matches Prev Best 136.41 GiB
                    "peak_mem_reserved_gib": 160.0,
                },
                {
                    "status": "ok",
                    "iters": 18,
                    "world_size": 32,
                    "fsdp_size": 32,
                    "seq_len": 16384,
                    "tokens_per_gpu": 131072,
                    "ep_size": 8,
                    "fsdp_cpu_offload": True,
                    "include_optimizer_step": True,
                    "arm": "invariant_veomni_fp8",
                    "mfu_effective_pct": 25.0,  # higher MFU on unplanned tok/GPU must NOT be selected!
                    "step_ms": 32000.0,
                    "step_ms_max": 33000.0,
                    "peak_mem_alloc_gib": 171.0,
                    "peak_mem_reserved_gib": 176.0,
                },
            ],
            "profile_breakdowns": [
                {"memory_profile": {"cuda_allocator_retries": 0, "cuda_ooms": 0}}
            ],
        },
        returncode=0,
        history_ledger=ledger,
    )
    assert sft_multi["status"] == rr.STATUS_PASS
    assert sft_multi["mfu_6n_2250"] == pytest.approx(21.0)
    assert sft_multi["peak_hbm_gib"] == pytest.approx(136.4)
    assert sft_multi["history_verdict"] == rr.VERDICT_FLAT


@pytest.mark.contract
def test_real_wave1_kbench_synthesis_merged_append_and_strict_history_validation(
    tmp_path: Path,
) -> None:
    """Real fast_l0_summary + canary_plus1_report synthesis with 100% TOML coverage, merged append, and leak checks."""
    models_root = tmp_path / "models"
    _make_fake_checkpoints(models_root, ["deepseek_v41"])
    out_dir = tmp_path / "out"
    plan = rr.build_release_qualification_plan(
        repo_root=REPO_ROOT,
        models_root=models_root,
        output_dir=out_dir,
        models=["deepseek_v41"],
        waves=[1],
        gpus="0",
    )
    kbench_plan = {
        **plan,
        "jobs": [
            j
            for j in plan["jobs"]
            if j["kind"] in ("kernel_benchmark_fast", "kernel_benchmark_canary_plus1")
        ],
    }
    spec = rr.RELEASE_MODELS_BY_ID["deepseek_v41"]
    matrix = rr.resolve_expected_kernel_campaign_matrix(spec.campaign_config, repo_root=REPO_ROOT)
    matching_ledger = {
        "deepseek_v41": [
            {
                "date": "2026-12-23",
                "version": "v0.2.0",
                "commit": "f95b50c",
                "model": "deepseek_v41",
                "stage": "kernel",
                "workload": matrix["canonical_workload"],
                "metrics": {
                    "canary_plus1_max_ratio": 1.0751,
                    **{
                        f"gm_{sf}": (0.3935 if sf == "sparse_mqa" else (0.3863 if sf == "mhc" else 0.75))
                        for sf in matrix["expected_short_families"]
                    },
                },
                "experiment_ref": "docs/benchmarks/deepseek_v41/kernel.md",
                "comment": "Matching-matrix Prev Best seed.",
                "gate_eligible": True,
            }
        ]
    }

    # 1. Stub runner emits complete campaign TOML fast_l0_summary.json & canary_plus1_report.json
    #    under --runs-dir, NEVER writing results/summary.json directly.
    def _kbench_runner(argv: list[str], **_kwargs: Any) -> Any:
        runs_dir = Path(argv[argv.index("--runs-dir") + 1])
        if "--tier" in argv:
            _make_complete_kbench_runs(
                "deepseek_v41",
                runs_dir,
                kind="kernel_benchmark_fast",
                ratio_by_short={"sparse_mqa": 0.3795, "mhc": 0.35},
                default_ratio=0.75,
            )
        else:
            _make_complete_kbench_runs(
                "deepseek_v41",
                runs_dir,
                kind="kernel_benchmark_canary_plus1",
                canary_ratio=1.0625,
            )
        return SimpleNamespace(returncode=0, stdout="ok\n", stderr="")

    sc = rr.execute_local_plan(
        kbench_plan,
        repo_root=REPO_ROOT,
        output_dir=out_dir,
        runner=_kbench_runner,
        history_ledger=matching_ledger,
        history_dir=rr.DEFAULT_HISTORY_DIR,
    )
    assert sc["overall_status"] == rr.STATUS_PASS
    by_id = {r["job_id"]: r for r in sc["results"]}
    fast_row = by_id["w1_kbench_fast_deepseek_v41"]
    plus1_row = by_id["w1_kbench_plus1_deepseek_v41"]
    assert fast_row["kernel_metrics"]["gm_sparse_mqa"] == pytest.approx(0.3795, abs=1e-4)
    assert fast_row["kernel_metrics"]["gm_mhc"] == pytest.approx(0.35, abs=1e-4)
    assert fast_row["history_verdict"] == rr.VERDICT_IMPROVED
    assert plus1_row["kernel_metrics"]["canary_plus1_max_ratio"] == pytest.approx(1.0625, abs=1e-4)
    assert plus1_row["history_verdict"] == rr.VERDICT_FLAT

    # 2. append_history_records merges BOTH Wave 1 rows into ONE complete stage="kernel" JSONL line.
    hist_dir = tmp_path / "hist_roundtrip"
    hist_dir.mkdir()
    appended = rr.append_history_records(
        sc,
        history_dir=hist_dir,
        date="2026-12-28",
        version="v0.2.0",
        commit="cafebab",
        experiment_ref="docs/benchmarks/deepseek_v41/kernel.md",
        comment="Wave 1 merged fast+canary_plus1 kernel qualification round-trip.",
    )
    assert len(appended) == 1
    assert appended[0]["stage"] == "kernel"
    assert appended[0]["workload"] == matrix["canonical_workload"]
    assert appended[0]["metrics"]["canary_plus1_max_ratio"] == pytest.approx(1.0625)
    assert appended[0]["metrics"]["gm_sparse_mqa"] == pytest.approx(0.3795)
    assert appended[0]["metrics"]["gm_mhc"] == pytest.approx(0.35)
    reloaded = rr.load_model_history("deepseek_v41", history_dir=hist_dir)
    assert len(reloaded) == 1
    assert reloaded[0] == appended[0]

    # 3. Incomplete half-records (fast-only without canary_plus1, or Step-0-only RL without med_step_s)
    #    are skipped by append_history_records and rejected by validate_history_record.
    incomplete_sc = {
        "results": [
            fast_row,
            {
                "job_id": "w4_rl_deepseek_v41",
                "model_id": "deepseek_v41",
                "kind": "rl_smoke",
                "status": rr.STATUS_PASS,
                "zero_ulp_ok": True,
                "degradations_count": 0,
                "allocator_oom_retries": 0,
                "workload": "32gpu|arm=invariant_veomni_fp8|recipe=deepseek_v41_dapo_fp8_32gpu",
                "med_step_s": None,
                "peak_hbm_gib": None,
                "diff_max": 0.0,
            },
        ]
    }
    assert (
        rr.append_history_records(
            incomplete_sc,
            history_dir=hist_dir,
            date="2026-12-28",
            version="v0.2.0",
            commit="cafebab",
            experiment_ref="docs/benchmarks/deepseek_v41/kernel.md",
            comment="Should skip incomplete half-records.",
        )
        == []
    )

    for bad_stage, bad_metrics in (
        ("kernel", {"gm_mhc": 0.35}),
        ("kernel", {"canary_plus1_max_ratio": 1.05}),
        ("inference", {"zero_ulp_ok": True}),
        ("sft", {"step_ms": 15000.0}),
        ("rl", {"diff_max": 0.0}),
    ):
        with pytest.raises(ValueError, match="requires"):
            rr.validate_history_record(
                {
                    "date": "2026-12-28",
                    "version": "v0.2.0",
                    "commit": "cafebab",
                    "model": "deepseek_v41",
                    "stage": bad_stage,
                    "workload": "w",
                    "metrics": bad_metrics,
                    "experiment_ref": "docs/benchmarks/deepseek_v41/kernel.md",
                    "comment": "Incomplete metrics test.",
                }
            )

    # 4. Internal path & domain leak tokens are rejected (constructed dynamically for OSS hygiene).
    for leak in (
        "/home/" + "tiger/private/report.md",
        "https" + "://code." + "byted" + ".org/org/repo/commit/abc",
        "https" + "://CODE." + "BYTED" + ".ORG/upper/case",
        "host.bytedance" + ".net/logs/run",
    ):
        with pytest.raises(ValueError, match="forbidden internal path"):
            rr.validate_history_record(
                {
                    "date": "2026-12-28",
                    "version": "v0.2.0",
                    "commit": "cafebab",
                    "model": "deepseek_v41",
                    "stage": "sft",
                    "workload": "w",
                    "metrics": {"mfu_6n_2250": 20.0},
                    "experiment_ref": "docs/benchmarks/deepseek_v41/sft.md",
                    "comment": f"Leaked ref {leak}",
                }
            )

    # 5. Offline aggregate_scorecard synthesizes directly from fast_l0_summary.json & fails on failed_cells > 0.
    off_dir = tmp_path / "offline_sc"
    bad_fam = off_dir / "w1_kbench_fast_deepseek_v41" / "deepseek_v41_mhc"
    bad_fam.mkdir(parents=True, exist_ok=True)
    (bad_fam / "fast_l0_summary.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "family": "deepseek_v41_mhc",
                "passed": False,
                "total_cells": 2,
                "done_cells": 1,
                "failed_cells": 1,
                "cells": [
                    {"cell_id": "c1", "status": "diagnostic_complete", "ratio": 0.35},
                    {"cell_id": "c2", "status": "failed", "error": "oom"},
                ],
            }
        ),
        encoding="utf-8",
    )
    off_plan = {
        **kbench_plan,
        "jobs": [
            {
                **kbench_plan["jobs"][0],
                "runs_dir": str(tmp_path / "empty_runs"),
                "artifact_json": str(tmp_path / "empty_results" / "summary.json"),
            }
        ],
    }
    off_sc = rr.aggregate_scorecard(off_plan, scorecard_dir=off_dir, history_ledger=matching_ledger)
    assert off_sc["overall_status"] == rr.STATUS_FAIL
    assert any("failed_cells=1" in r for r in off_sc["results"][0]["reasons"])


@pytest.mark.contract
def test_docs_benchmarks_readme_auto_history_matches_jsonl_ledgers() -> None:
    """Byte-exact anti-drift gate: docs/benchmarks/README.md AUTO-HISTORY must match history/*.jsonl."""
    assert rr.sync_benchmark_docs(REPO_ROOT, check_only=True), (
        "docs/benchmarks/README.md AUTO-HISTORY block drifted from "
        "docs/benchmarks/history/*.jsonl; run: "
        "python tools/run_release_qualification.py --render-docs"
    )


@pytest.mark.contract
def test_render_docs_idempotency_and_check_docs_drift_detection(tmp_path: Path) -> None:
    """Verify --render-docs idempotency and non-zero --check-docs exit on simulated drift."""
    dst_bench = tmp_path / "docs" / "benchmarks"
    dst_hist = dst_bench / "history"
    dst_hist.mkdir(parents=True)
    src_readme = REPO_ROOT / "docs" / "benchmarks" / "README.md"
    dst_readme = dst_bench / "README.md"
    dst_readme.write_text(src_readme.read_text(encoding="utf-8"), encoding="utf-8")
    for src_jsonl in sorted((REPO_ROOT / "docs" / "benchmarks" / "history").glob("*.jsonl")):
        (dst_hist / src_jsonl.name).write_text(
            src_jsonl.read_text(encoding="utf-8"), encoding="utf-8"
        )

    cli_base = [
        sys.executable,
        str(REPO_ROOT / "tools" / "run_release_qualification.py"),
        "--repo-root",
        str(tmp_path),
    ]

    # 1. Clean copy passes --check-docs.
    chk_ok = subprocess.run(
        [*cli_base, "--check-docs"], cwd=str(REPO_ROOT), capture_output=True, text=True, check=False
    )
    assert chk_ok.returncode == 0, chk_ok.stderr

    # 2. Running --render-docs twice is byte-exact idempotent.
    r1 = subprocess.run(
        [*cli_base, "--render-docs"], cwd=str(REPO_ROOT), capture_output=True, text=True, check=False
    )
    assert r1.returncode == 0, r1.stderr
    snap1 = dst_readme.read_text(encoding="utf-8")
    r2 = subprocess.run(
        [*cli_base, "--render-docs"], cwd=str(REPO_ROOT), capture_output=True, text=True, check=False
    )
    assert r2.returncode == 0, r2.stderr
    assert dst_readme.read_text(encoding="utf-8") == snap1

    # 3. Simulated drift (new higher-MFU JSONL entry without re-rendering README) fails --check-docs.
    dsv_file = dst_hist / "deepseek_v41.jsonl"
    new_line = (
        '{"date":"2026-12-29","version":"v0.2.0","commit":"fedcba9","model":"deepseek_v41",'
        '"stage":"sft","workload":"32gpu|fsdp=32|ep=8|arm=invariant_veomni_fp8|seq=16384|tok=65536|offload=fsdp_cpu",'
        '"metrics":{"mfu_6n_2250":23.45,"step_ms":13730.0,"peak_hbm_gib":132.0,"oom_retries":0},'
        '"experiment_ref":"docs/benchmarks/deepseek_v41/sft.md",'
        '"comment":"Simulated SFT speedup for anti-drift test."}\n'
    )
    with dsv_file.open("a", encoding="utf-8") as fh:
        fh.write(new_line)

    assert rr.sync_benchmark_docs(tmp_path, check_only=True) is False
    chk_drift = subprocess.run(
        [*cli_base, "--check-docs"], cwd=str(REPO_ROOT), capture_output=True, text=True, check=False
    )
    assert chk_drift.returncode != 0
    assert "--render-docs" in chk_drift.stderr

    # 4. Re-running --render-docs restores sync and embeds the new Current Best value.
    r3 = subprocess.run(
        [*cli_base, "--render-docs"], cwd=str(REPO_ROOT), capture_output=True, text=True, check=False
    )
    assert r3.returncode == 0, r3.stderr
    updated_readme = dst_readme.read_text(encoding="utf-8")
    assert "23.45%" in updated_readme
    assert "2026-12-29@fedcba9" in updated_readme
    assert rr.sync_benchmark_docs(tmp_path, check_only=True) is True
    chk_restored = subprocess.run(
        [*cli_base, "--check-docs"], cwd=str(REPO_ROOT), capture_output=True, text=True, check=False
    )
    assert chk_restored.returncode == 0, chk_restored.stderr


@pytest.mark.contract
def test_dual_side_jitter_redline_hbm_headroom_and_engine_init_alerts(tmp_path: Path) -> None:
    """Verify training/inference JITTER_FAIL (>1.25x), HBM_HEADROOM_WARN (>172 GiB), and ENGINE_INIT_WARN."""
    from tools import bench_veomni_train_standalone as sft_bench

    # 1. SFT helper evaluate_point_health checks jitter redline and HBM headroom cleanly on CPU.
    ok_h = sft_bench.evaluate_point_health(
        step_ms=1000.0, step_ms_max=1240.0, peak_mem_reserved_gib=168.0
    )
    assert ok_h["step_jitter_ratio"] == pytest.approx(1.24)
    assert ok_h["jitter_fail"] is False
    assert ok_h["hbm_headroom_warn"] is False
    assert ok_h["health_alerts"] == []

    bad_h = sft_bench.evaluate_point_health(
        step_ms=1000.0, step_ms_max=1310.0, peak_mem_reserved_gib=174.5
    )
    assert bad_h["step_jitter_ratio"] == pytest.approx(1.31)
    assert bad_h["jitter_fail"] is True
    assert bad_h["hbm_headroom_warn"] is True
    assert any("JITTER_FAIL" in a for a in bad_h["health_alerts"])
    assert any("HBM_HEADROOM_WARN" in a for a in bad_h["health_alerts"])

    # 2. SFT qualification: jitter <= 1.25 PASSES; jitter > 1.25 triggers hard JITTER_FAIL;
    #    peak_mem_reserved_gib > 172.0 with oom_retries == 0 emits HBM_HEADROOM_WARN without FAIL;
    #    oom_retries > 0 remains hard FAIL.
    sft_job = {
        "job_id": "w4_sft_deepseek_v41",
        "wave": 4,
        "model_id": "deepseek_v41",
        "kind": "sft_standalone",
        "status": rr.STATUS_PLANNED,
    }
    sft_headroom_pass = rr.evaluate_job_result(
        sft_job,
        {
            "status": "ok",
            "completed": True,
            "expected_points": 1,
            "completed_points": 1,
            "degradations": [],
            "points": [
                {
                    "status": "ok",
                    "seq_len": 16384,
                    "tokens_per_gpu": 65536,
                    "include_optimizer_step": True,
                    "mfu_effective_pct": 21.0,
                    "step_ms": 15000.0,
                    "step_ms_max": 18750.0,  # exact 1.25x boundary -> PASS
                    "peak_mem_alloc_gib": 148.0,
                    "peak_mem_reserved_gib": 175.4,  # > 172.0 GiB -> HBM_HEADROOM_WARN
                }
            ],
            "profile_breakdowns": [
                {"memory_profile": {"cuda_allocator_retries": 0, "cuda_ooms": 0}}
            ],
        },
        returncode=0,
    )
    assert sft_headroom_pass["status"] == rr.STATUS_PASS
    assert sft_headroom_pass["jitter_ratio"] == pytest.approx(1.25)
    assert sft_headroom_pass["peak_mem_reserved_gib"] == pytest.approx(175.4)
    assert any(rr.ALERT_HBM_HEADROOM_WARN in w for w in sft_headroom_pass["warnings"])

    sft_jitter_fail = rr.evaluate_job_result(
        sft_job,
        {
            "status": "ok",
            "completed": True,
            "expected_points": 1,
            "completed_points": 1,
            "degradations": [],
            "points": [
                {
                    "status": "ok",
                    "seq_len": 16384,
                    "tokens_per_gpu": 65536,
                    "include_optimizer_step": True,
                    "mfu_effective_pct": 21.0,
                    "step_ms": 15000.0,
                    "step_ms_max": 18900.0,  # 1.26x > 1.25x -> hard JITTER_FAIL
                    "peak_mem_alloc_gib": 140.0,
                    "peak_mem_reserved_gib": 160.0,
                }
            ],
            "profile_breakdowns": [
                {"memory_profile": {"cuda_allocator_retries": 0, "cuda_ooms": 0}}
            ],
        },
        returncode=0,
    )
    assert sft_jitter_fail["status"] == rr.STATUS_FAIL
    assert sft_jitter_fail["jitter_ratio"] == pytest.approx(1.26)
    assert any(rr.ALERT_JITTER_FAIL in r for r in sft_jitter_fail["reasons"])

    # 3. RL qualification: step 1 warmup outlier is ignored; steady steps s2..N spike > 1.25x fails JITTER_FAIL;
    #    reserved HBM > 172 GiB emits HBM_HEADROOM_WARN.
    rl_job = {
        "job_id": "w4_rl_deepseek_v41",
        "wave": 4,
        "model_id": "deepseek_v41",
        "kind": "rl_smoke",
        "gpus_required": 32,
        "steps": 4,
        "arm": "invariant_veomni_fp8",
        "recipe": "configs/rl/recipes/deepseek_v41_dapo_fp8_32gpu.yaml",
        "status": rr.STATUS_PLANNED,
    }
    rl_ok_dir = tmp_path / "rl_smooth"
    (rl_ok_dir / "file_logger").mkdir(parents=True)
    (rl_ok_dir / "file_logger" / "metrics.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"step": 1, "data": {"timing_s/step": 500.0, "perf/max_memory_allocated_gb": 99.0, "perf/max_memory_reserved_gb": 173.2, "training/rollout_probs_diff_max": 0.0}}),
                json.dumps({"step": 2, "data": {"timing_s/step": 200.0, "perf/max_memory_allocated_gb": 99.5, "perf/max_memory_reserved_gb": 173.2, "training/rollout_probs_diff_max": 0.0}}),
                json.dumps({"step": 3, "data": {"timing_s/step": 204.0, "perf/max_memory_allocated_gb": 99.5, "training/rollout_probs_diff_max": 0.0}}),
                json.dumps({"step": 4, "data": {"timing_s/step": 210.0, "perf/max_memory_allocated_gb": 99.5, "training/rollout_probs_diff_max": 0.0}}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (rl_ok_dir / "rl_terminal_receipt.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "is_terminal_receipt": True,
                "evidence_scope": "terminal_run",
                "model": "deepseek_v41",
                "run_id": "run-dsv41-smooth",
                "terminal_status": "completed",
                "exit_code": 0,
                "step0_gate1_passed": True,
                "completed_steps": 4,
                "target_steps": 4,
                "evaluated_steps": 4,
                "passed_steps": 4,
                "total_valid_tokens": 512,
                "trajectory_diff_max": 0.0,
                "trajectory_mismatch_steps": [],
                "trajectory_nonfinite_steps": [],
                "trajectory_zero_ulp_ok": True,
                "terminal_ok": True,
                "qualification_ready": True,
                "has_nonfinite_diff": False,
                "degradations": [],
                "allocator_oom_retries": 0,
            }
        ),
        encoding="utf-8",
    )
    rl_ok = rr.evaluate_job_result(
        rl_job,
        {"schema_version": 3, "gate1_passed": True, "bitwise_mismatch_token_count": 0},
        returncode=0,
        rl_out_dir=rl_ok_dir,
    )
    assert rl_ok["status"] == rr.STATUS_PASS
    assert rl_ok["jitter_ratio"] == pytest.approx(210.0 / 204.0, abs=1e-3)
    assert rl_ok["peak_mem_reserved_gib"] == pytest.approx(173.2)
    assert any(rr.ALERT_HBM_HEADROOM_WARN in w for w in rl_ok["warnings"])

    rl_bad_dir = tmp_path / "rl_jittery"
    (rl_bad_dir / "file_logger").mkdir(parents=True)
    (rl_bad_dir / "file_logger" / "metrics.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"step": 1, "data": {"timing_s/step": 400.0, "perf/max_memory_allocated_gb": 99.0, "perf/max_memory_reserved_gb": 120.0, "training/rollout_probs_diff_max": 0.0}}),
                json.dumps({"step": 2, "data": {"timing_s/step": 200.0, "perf/max_memory_allocated_gb": 99.0, "training/rollout_probs_diff_max": 0.0}}),
                json.dumps({"step": 3, "data": {"timing_s/step": 200.0, "perf/max_memory_allocated_gb": 99.0, "training/rollout_probs_diff_max": 0.0}}),
                json.dumps({"step": 4, "data": {"timing_s/step": 270.0, "perf/max_memory_allocated_gb": 99.0, "training/rollout_probs_diff_max": 0.0}}),  # 1.35x > 1.25x
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (rl_bad_dir / "rl_terminal_receipt.json").write_text(
        json.dumps(
            {
                "terminal_status": "ok",
                "completed_steps": 4,
                "target_steps": 4,
                "trajectory_diff_max": 0.0,
                "degradations": [],
                "allocator_oom_retries": 0,
            }
        ),
        encoding="utf-8",
    )
    rl_bad = rr.evaluate_job_result(
        rl_job,
        {"schema_version": 3, "gate1_passed": True, "bitwise_mismatch_token_count": 0},
        returncode=0,
        rl_out_dir=rl_bad_dir,
    )
    assert rl_bad["status"] == rr.STATUS_FAIL
    assert rl_bad["jitter_ratio"] == pytest.approx(1.35)
    assert any(rr.ALERT_JITTER_FAIL in r for r in rl_bad["reasons"])

    # 4. vLLM Wave 2: steady_jitter_ratio > 1.25 triggers JITTER_FAIL;
    #    engine_init_s > 600s emits ENGINE_INIT_WARN; engine_init_s > +25% vs Prev Best emits ENGINE_INIT_WARN (still PASS!).
    vllm_job = {
        "job_id": "w2_vllm_qwen35",
        "wave": 2,
        "model_id": "qwen35",
        "kind": "vllm_standalone",
        "tp": 1,
        "status": rr.STATUS_PLANNED,
    }
    vllm_jitter_fail = rr.evaluate_job_result(
        vllm_job,
        {
            "status": "ok",
            "arm": "both",
            "tp_size": 1,
            "cases": [
                {
                    "case_id": "bs64_p512_g4096",
                    "arms": {
                        "invariant": {
                            "status": "ok",
                            "engine_init_s": 120.0,
                            "zero_ulp_parity": {
                                "passed": True,
                                "samples_checked": 4,
                                "tokens_checked": 16384,
                                "expected_checked_tokens": 16384,
                            },
                            "degradations": [],
                            "allocator_oom_retries": 0,
                            "peak_mem_reserved_gib": 95.0,
                            "steady_state": {
                                "gen_tok_per_s": 5000.0,
                                "latencies_s": [1.0, 1.0, 1.32],
                                "median_s": 1.0,
                                "max_s": 1.32,
                                "jitter_ratio": 1.32,
                            },
                            "steady_jitter_ratio": 1.32,
                            "ragged_mixed": {"gen_tok_per_s": 4000.0},
                        }
                    },
                }
            ],
        },
        returncode=0,
    )
    assert vllm_jitter_fail["status"] == rr.STATUS_FAIL
    assert vllm_jitter_fail["jitter_ratio"] == pytest.approx(1.32)
    assert vllm_jitter_fail["engine_init_s"] == pytest.approx(120.0)
    assert any(rr.ALERT_JITTER_FAIL in r for r in vllm_jitter_fail["reasons"])

    synthetic_ledger = {
        "qwen35": [
            {
                "date": "2026-12-20",
                "version": "v0.2.0",
                "commit": "1111111",
                "model": "qwen35",
                "stage": "inference",
                "workload": "tp=1|arm=invariant|case=bs64_p512_g4096",
                "metrics": {
                    "steady_gen_tok_s": 5000.0,
                    "ragged_gen_tok_s": 4000.0,
                    "engine_init_s": 100.0,
                    "zero_ulp_ok": True,
                },
                "experiment_ref": "docs/benchmarks/qwen35/inference.md",
                "comment": "Seeded inference Prev Best with engine_init_s.",
            }
        ]
    }
    vllm_init_warn = rr.evaluate_job_result(
        vllm_job,
        {
            "status": "ok",
            "arm": "invariant",
            "tp_size": 1,
            "cases": [
                {
                    "case_id": "bs64_p512_g4096",
                    "arms": {
                        "invariant": {
                            "status": "ok",
                            "engine_init_s": 640.0,  # > 600s AND +540% vs 100s
                            "zero_ulp_parity": {
                                "passed": True,
                                "samples_checked": 4,
                                "tokens_checked": 16384,
                                "expected_checked_tokens": 16384,
                            },
                            "degradations": [],
                            "allocator_oom_retries": 0,
                            "peak_mem_reserved_gib": 95.0,
                            "steady_state": {
                                "gen_tok_per_s": 5050.0,
                                "latencies_s": [1.0, 1.02, 1.05],
                                "median_s": 1.02,
                                "max_s": 1.05,
                                "jitter_ratio": 1.0294,
                            },
                            "steady_jitter_ratio": 1.0294,
                            "ragged_mixed": {"gen_tok_per_s": 4050.0},
                        }
                    },
                }
            ],
        },
        returncode=0,
        history_ledger=synthetic_ledger,
    )
    assert vllm_init_warn["status"] == rr.STATUS_PASS
    assert vllm_init_warn["engine_init_s"] == pytest.approx(640.0)
    assert any(rr.ALERT_ENGINE_INIT_WARN in w and "600s" in w for w in vllm_init_warn["warnings"])
    assert any(rr.ALERT_ENGINE_INIT_WARN in w and "Prev Best" in w for w in vllm_init_warn["warnings"])

    # 5. Aggregated scorecard & Markdown surface warnings in exact job rows without introducing "baseline".
    models_root = tmp_path / "models"
    _make_fake_checkpoints(models_root, ["qwen35"])
    plan = rr.build_release_qualification_plan(
        repo_root=REPO_ROOT,
        models_root=models_root,
        output_dir=tmp_path / "out",
        models=["qwen35"],
        waves=[2, 3],
    )
    q35_sft_row = {**sft_headroom_pass, "job_id": "w3_sft_qwen35", "wave": 3, "model_id": "qwen35"}
    q35_rl_row = {**rl_ok, "job_id": "w3_rl_qwen35", "wave": 3, "model_id": "qwen35"}
    q35_conc_row = {**vllm_init_warn, "job_id": "w2_vllm_qwen35_concurrency", "warnings": []}
    sc = rr.aggregate_scorecard(
        plan,
        job_results={
            "w2_vllm_qwen35": vllm_init_warn,
            "w2_vllm_qwen35_concurrency": q35_conc_row,
            "w3_sft_qwen35": q35_sft_row,
            "w3_rl_qwen35": q35_rl_row,
        },
        history_ledger=synthetic_ledger,
    )
    assert sc["overall_status"] == rr.STATUS_PASS
    assert sc["warnings_count"] >= 4
    assert len(sc["warnings"]) == 3
    md = rr.render_markdown_scorecard(plan, sc)
    assert "Jitter (max/med)" in md
    assert "Init (s)" in md
    vllm_row_line = next(ln for ln in md.splitlines() if "`w2_vllm_qwen35`" in ln)
    sft_row_line = next(ln for ln in md.splitlines() if "`w3_sft_qwen35`" in ln)
    rl_row_line = next(ln for ln in md.splitlines() if "`w3_rl_qwen35`" in ln)
    assert rr.ALERT_ENGINE_INIT_WARN in vllm_row_line
    assert rr.ALERT_HBM_HEADROOM_WARN not in vllm_row_line
    assert rr.ALERT_HBM_HEADROOM_WARN in sft_row_line
    assert rr.ALERT_HBM_HEADROOM_WARN in rl_row_line
    assert "baseline" not in md.lower()

    # 6. append_history_records preserves engine_init_s on stage="inference".
    hist_out = tmp_path / "hist_init"
    appended = rr.append_history_records(
        sc,
        history_dir=hist_out,
        date="2026-12-28",
        version="v0.2.0",
        commit="abc1234",
        experiment_ref="docs/benchmarks/qwen35/inference.md",
        comment="Record engine_init_s in inference history ledger.",
    )
    inf_records = [r for r in appended if r["stage"] == "inference"]
    assert len(inf_records) >= 1
    assert inf_records[0]["metrics"]["engine_init_s"] == pytest.approx(640.0)

    # 7. Fail-closed on dry_run=True and non-passing statuses (dry_run_ok/planned/running/incomplete),
    #    while payload=None continues to resolve to STATUS_PLANNED.
    planned_none = rr.evaluate_job_result(vllm_job, None)
    assert planned_none["status"] == rr.STATUS_PLANNED

    for bad_payload in (
        {"dry_run": True, "status": "dry_run_ok", "arm": "invariant"},
        {"status": "dry_run_ok", "arm": "invariant"},
        {"status": "running", "arm": "invariant"},
        {"status": "planned", "arm": "invariant"},
        {"status": "incomplete", "arm": "invariant"},
    ):
        rejected = rr.evaluate_job_result(
            vllm_job, bad_payload, returncode=0, history_ledger=synthetic_ledger
        )
        assert rejected["status"] == rr.STATUS_FAIL, f"Expected FAIL for {bad_payload}"
        assert rejected["reasons"]

    # 8. Wave 2 planned_cases resolves from bench_vllm_standalone.SUITE_CASES for all suites.
    from dataclasses import replace as _dc_replace
    from tools import bench_vllm_standalone as _bv

    orig_spec = rr.RELEASE_MODELS_BY_ID["qwen35"]
    try:
        for suite_name, expected_cases in (
            ("quick", [c["case_id"] for c in _bv.SUITE_CASES["quick"]]),
            ("long32k", [c["case_id"] for c in _bv.SUITE_CASES["long32k"]]),
            ("concurrency", [c["case_id"] for c in _bv.SUITE_CASES["concurrency"]]),
            ("single", ["bs96_p1024_g256"]),
        ):
            rr.RELEASE_MODELS_BY_ID["qwen35"] = _dc_replace(
                orig_spec, vllm_suite=suite_name, vllm_extra_args=()
            )
            rr.ALL_RELEASE_SPECS_BY_ID["qwen35"] = rr.RELEASE_MODELS_BY_ID["qwen35"]
            p_suite = rr.build_release_qualification_plan(
                repo_root=REPO_ROOT,
                models_root=models_root,
                output_dir=tmp_path / f"out_{suite_name}",
                models=["qwen35"],
                waves=[2],
            )
            w2_job = next(j for j in p_suite["jobs"] if j["job_id"] == "w2_vllm_qwen35")
            assert w2_job["vllm_cases"] == expected_cases
    finally:
        rr.RELEASE_MODELS_BY_ID["qwen35"] = orig_spec
        rr.ALL_RELEASE_SPECS_BY_ID["qwen35"] = orig_spec


@pytest.mark.contract
def test_codex_p0_1_p0_8_gpu_isolation_and_empty_plan_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P0-1 & P0-8: explicit --gpus propagation inside CUDA_VISIBLE_DEVICES and empty plans fail closed."""
    models_root = tmp_path / "models"
    _make_fake_checkpoints(models_root, ["qwen35"])

    # P0-1: CUDA_VISIBLE_DEVICES bounds authorized GPUs and passes explicit --gpus to kbench jobs.
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,5")
    plan = rr.build_release_qualification_plan(
        repo_root=REPO_ROOT,
        models_root=models_root,
        output_dir=tmp_path / "out_gpu",
        models=["qwen35"],
        waves=[1],
    )
    assert plan["assigned_gpus"] == [2, 5]
    for j in plan["jobs"]:
        if j["kind"] in ("kernel_benchmark_fast", "kernel_benchmark_canary_plus1"):
            argv = j["command_argv"]
            assert "--gpus" in argv
            assert argv[argv.index("--gpus") + 1] == "2,5"
            assert j["gpus_required"] == 2

    # Explicit --gpus subset inside CUDA_VISIBLE_DEVICES succeeds.
    plan_sub = rr.build_release_qualification_plan(
        repo_root=REPO_ROOT,
        models_root=models_root,
        output_dir=tmp_path / "out_gpu_sub",
        models=["qwen35"],
        waves=[1],
        gpus="5",
    )
    assert plan_sub["assigned_gpus"] == [5]
    fast_j = next(j for j in plan_sub["jobs"] if j["kind"] == "kernel_benchmark_fast")
    assert fast_j["command_argv"][fast_j["command_argv"].index("--gpus") + 1] == "5"
    assert fast_j["gpus_required"] == 1

    # Out-of-bounds --gpus outside CUDA_VISIBLE_DEVICES is rejected loudly.
    with pytest.raises(ValueError, match="exceed authorized CUDA_VISIBLE_DEVICES"):
        rr.build_release_qualification_plan(
            repo_root=REPO_ROOT,
            models_root=models_root,
            output_dir=tmp_path / "out_gpu_bad",
            models=["qwen35"],
            waves=[1],
            gpus="0,2",
        )

    # P0-8: Incompatible model/wave combo (8-GPU qwen35 with Wave 4) produces 0 jobs -> FAIL + exit 1.
    empty_plan = rr.build_release_qualification_plan(
        repo_root=REPO_ROOT,
        models_root=models_root,
        output_dir=tmp_path / "out_empty",
        models=["qwen35"],
        waves=[4],
        gpus="2",
    )
    assert empty_plan["empty_plan"] is True
    assert empty_plan["jobs"] == []
    assert empty_plan["incompatible_selections"]
    sc_empty = rr.aggregate_scorecard(empty_plan, scorecard_dir=tmp_path / "empty_sc")
    assert sc_empty["overall_status"] == rr.STATUS_FAIL
    assert sc_empty["empty_plan"] is True
    assert any("empty qualification plan" in r for r in sc_empty["plan_errors"])

    rc = rr.main(
        [
            "--models",
            "qwen35",
            "--waves",
            "4",
            "--models-root",
            str(models_root),
            "--output-dir",
            str(tmp_path / "cli_empty_out"),
            "--scorecard-dir",
            str(tmp_path / "empty_sc"),
            "--gpus",
            "2",
        ]
    )
    assert rc == 1


@pytest.mark.contract
def test_codex_p0_2_p0_3_p2_2_rl_terminal_receipt_trajectory_diff_and_jitter_dedup(
    tmp_path: Path,
) -> None:
    """P0-2, P0-3, P2-2: Step-0 alone never passes RL; nonzero/NaN/missing diff fails; no duplicate step_times."""
    rl_job = {
        "job_id": "w3_rl_qwen35",
        "wave": 3,
        "model_id": "qwen35",
        "kind": "rl_smoke",
        "status": rr.STATUS_PLANNED,
        "gpus_required": 8,
        "steps": 4,
        "arm": "invariant_veomni",
        "recipe": "configs/rl/qwen35_dapo.yaml",
    }

    # 1. Step-0-only rl_gate1_artifact.json (even with gate1_passed=True) MUST FAIL.
    step0_only = {
        "gate1_passed": True,
        "bitwise_mismatch_token_count": 0,
        "evidence_scope": "step0_only",
        "is_terminal_receipt": False,
        "run_id": "run-abc",
    }
    row_s0 = rr.evaluate_job_result(rl_job, step0_only, returncode=0)
    assert row_s0["status"] == rr.STATUS_FAIL
    assert row_s0["diff_max"] is None  # Never fabricated to 0.0!
    assert any("step0_only" in r or "terminal" in r for r in row_s0["reasons"])
    assert any("missing RL trajectory diff_max" in r for r in row_s0["reasons"])

    # 2. Empty RL payload MUST FAIL.
    row_empty = rr.evaluate_job_result(rl_job, {}, returncode=0)
    assert row_empty["status"] == rr.STATUS_FAIL

    # 3. Complete valid sibling rl_terminal_receipt.json + step0 artifact PASSES.
    rl_dir = tmp_path / "rl_ok"
    rl_dir.mkdir()
    (rl_dir / "rl_terminal_receipt.json").write_text(
        json.dumps(
            {
                "run_id": "run-abc",
                "terminal_status": "ok",
                "exit_code": 0,
                "completed_steps": 4,
                "target_steps": 4,
                "step0_gate1_passed": True,
                "trajectory_diff_max": 0.0,
                "trajectory_mismatch_steps": [],
                "trajectory_nonfinite_steps": [],
                "med_step_s": 100.0,
                "step_jitter_ratio": 1.02,
                "peak_hbm_gib": 118.0,
                "peak_mem_reserved_gib": 140.0,
                "degradations": [],
                "allocator_oom_retries": 0,
            }
        ),
        encoding="utf-8",
    )
    row_ok = rr.evaluate_job_result(rl_job, step0_only, returncode=0, rl_out_dir=rl_dir)
    assert row_ok["status"] == rr.STATUS_PASS, row_ok["reasons"]
    assert row_ok["zero_ulp_ok"] is True
    assert row_ok["diff_max"] == 0.0
    assert row_ok["completed_steps"] == 4

    # 4. Run ID mismatch between Step-0 artifact and rl_terminal_receipt.json MUST FAIL.
    step0_wrong_run = {**step0_only, "run_id": "run-other"}
    row_wrong_run = rr.evaluate_job_result(
        rl_job, step0_wrong_run, returncode=0, rl_out_dir=rl_dir
    )
    assert row_wrong_run["status"] == rr.STATUS_FAIL
    assert any("run_id" in r for r in row_wrong_run["reasons"])

    # 5. Incomplete steps (completed_steps < target_steps) and non-ok terminal_status MUST FAIL.
    base_full = {
        "status": "ok",
        "terminal_status": "ok",
        "exit_code": 0,
        "completed_steps": 4,
        "target_steps": 4,
        "gate1_passed": True,
        "bitwise_mismatch_token_count": 0,
        "trajectory_diff_max": 0.0,
        "trajectory_mismatch_steps": 0,
        "med_step_s": 100.0,
        "step_jitter_ratio": 1.02,
        "peak_hbm_gib": 118.0,
        "peak_mem_reserved_gib": 140.0,
        "degradations": [],
        "allocator_oom_retries": 0,
    }
    for label, mutation in (
        ("incomplete_steps", {"completed_steps": 2}),
        ("partial_terminal", {"terminal_status": "partial"}),
        ("nonzero_exit_code", {"exit_code": 1}),
        ("nonzero_diff", {"trajectory_diff_max": 1e-4}),
        ("nan_diff", {"trajectory_diff_max": float("nan")}),
        ("inf_diff", {"trajectory_diff_max": float("inf")}),
        ("mismatch_steps", {"trajectory_mismatch_steps": [2]}),
        ("nonfinite_steps", {"trajectory_nonfinite_steps": [3]}),
        ("mismatch_tokens", {"total_mismatch_tokens": 5}),
    ):
        bad = rr.evaluate_job_result(rl_job, {**base_full, **mutation}, returncode=0)
        assert bad["status"] == rr.STATUS_FAIL, f"Expected FAIL for {label}"
        if label in ("nonzero_diff", "nan_diff", "inf_diff", "mismatch_steps", "nonfinite_steps", "mismatch_tokens"):
            assert bad["zero_ulp_ok"] is False, f"Expected zero_ulp_ok=False for {label}"

    # 6. _RL_GATE1_STEP_MISMATCH in stdout fails even if payload claims diff_max=0.0.
    bad_log = rr.evaluate_job_result(
        rl_job,
        base_full,
        returncode=0,
        stdout_text="step 2 _RL_GATE1_STEP_MISMATCH max_abs=0.002\n",
    )
    assert bad_log["status"] == rr.STATUS_FAIL
    assert bad_log["zero_ulp_ok"] is False

    # 7. P2-2: Structured metrics.jsonl + duplicated stdout lines must NOT double-parse step_times.
    dedup_dir = tmp_path / "rl_dedup"
    dedup_dir.mkdir()
    (dedup_dir / "metrics.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"step": 1, "timing_s/step": 200.0, "perf/max_memory_allocated_gb": 110.0, "training/rollout_probs_diff_max": 0.0}),
                json.dumps({"step": 2, "timing_s/step": 100.0, "perf/max_memory_allocated_gb": 112.0, "training/rollout_probs_diff_max": 0.0}),
                json.dumps({"step": 3, "timing_s/step": 100.0, "perf/max_memory_allocated_gb": 112.0, "training/rollout_probs_diff_max": 0.0}),
                json.dumps({"step": 4, "timing_s/step": 100.0, "perf/max_memory_allocated_gb": 112.0, "training/rollout_probs_diff_max": 0.0}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    dup_stdout = (
        "step 1 timing_s/step: 200.0 perf/max_memory_reserved_gb: 138.0\n"
        "step 2 timing_s/step: 100.0\n"
        "step 3 timing_s/step: 100.0\n"
        "step 4 timing_s/step: 100.0\n"
    )
    extracted = rr._extract_rl_metrics_from_dir(dedup_dir, stdout_text=dup_stdout)
    assert extracted["med_step_s"] == pytest.approx(100.0)
    assert extracted["jitter_ratio"] == pytest.approx(1.0)
    assert extracted["peak_mem_reserved_gib"] == pytest.approx(138.0)


@pytest.mark.contract
def test_codex_p0_4_p0_5_p1_9_vllm_sft_whitelist_parity_status_and_telemetry() -> None:
    """P0-4, P0-5, P1-9: Fail-closed parity whitelist, terminal 'ok' whitelist, and required telemetry."""
    vllm_job = {
        "job_id": "w2_vllm_qwen35",
        "wave": 2,
        "model_id": "qwen35",
        "kind": "vllm_standalone",
        "status": rr.STATUS_PLANNED,
        "tp": 1,
        "arm": "both",
        "vllm_cases": ["bs32_p1024_g256", "bs96_p1024_g256"],
    }

    def _case(cid: str, *, parity: dict[str, Any] | None = None, arm_status: str = "ok") -> dict[str, Any]:
        rep: dict[str, Any] = {
            "status": arm_status,
            "engine_init_s": 50.0,
            "steady_state": {"gen_tok_per_s": 5000.0, "jitter_ratio": 1.01},
            "ragged_mixed": {"gen_tok_per_s": 4000.0},
            "peak_mem_reserved_gib": 140.0,
            "degradations": [],
            "allocator_oom_retries": 0,
        }
        if parity is not None:
            rep["zero_ulp_parity"] = parity
        return {"case_id": cid, "arms": {"invariant": rep}}

    good_parity = {
        "passed": True,
        "token_id_mismatches": 0,
        "logprob_bit_mismatches": 0,
        "samples_checked": 4,
        "tokens_checked": 1024,
        "expected_checked_tokens": 1024,
        "truncated_samples": 0,
    }
    good_payload = {
        "status": "ok",
        "tp": 1,
        "arm": "both",
        "telemetry_available": True,
        "degradations": [],
        "allocator_oom_retries": 0,
        "cases": [
            _case("bs32_p1024_g256", parity=good_parity),
            _case("bs96_p1024_g256", parity=good_parity),
        ],
    }
    assert rr.evaluate_job_result(vllm_job, good_payload, returncode=0)["status"] == rr.STATUS_PASS

    # P0-4 negative cases
    for label, bad_payload in (
        ("status_ok_only_no_parity", {"status": "ok", "tp": 1}),
        ("missing_planned_case", {**good_payload, "cases": [_case("bs32_p1024_g256", parity=good_parity)]}),
        ("parity_passed_none", {**good_payload, "cases": [_case("bs32_p1024_g256", parity={**good_parity, "passed": None}), _case("bs96_p1024_g256", parity=good_parity)]}),
        ("tokens_checked_zero", {**good_payload, "cases": [_case("bs32_p1024_g256", parity={**good_parity, "tokens_checked": 0}), _case("bs96_p1024_g256", parity=good_parity)]}),
        ("checked_lt_expected", {**good_payload, "cases": [_case("bs32_p1024_g256", parity={**good_parity, "tokens_checked": 512, "expected_checked_tokens": 1024}), _case("bs96_p1024_g256", parity=good_parity)]}),
        ("truncated_samples", {**good_payload, "cases": [_case("bs32_p1024_g256", parity={**good_parity, "truncated_samples": 1}), _case("bs96_p1024_g256", parity=good_parity)]}),
        ("arm_status_partial", {**good_payload, "cases": [_case("bs32_p1024_g256", parity=good_parity, arm_status="partial"), _case("bs96_p1024_g256", parity=good_parity)]}),
        ("arm_sweep_failed", {**good_payload, "arm_sweep_status": {"invariant": "failed"}}),
        ("telemetry_unavailable", {**good_payload, "telemetry_available": False}),
    ):
        res = rr.evaluate_job_result(vllm_job, bad_payload, returncode=0)
        assert res["status"] == rr.STATUS_FAIL, f"Expected FAIL for vLLM case {label}"

    # P1-9: missing degradations / oom_retries / peak_mem_reserved_gib / jitter fail closed
    for drop_key in ("degradations", "allocator_oom_retries"):
        p_miss = json.loads(json.dumps(good_payload))
        p_miss.pop(drop_key, None)
        for c in p_miss["cases"]:
            c["arms"]["invariant"].pop(drop_key, None)
        res = rr.evaluate_job_result(vllm_job, p_miss, returncode=0)
        assert res["status"] == rr.STATUS_FAIL
        assert any(drop_key in r for r in res["reasons"])

    p_no_hbm = json.loads(json.dumps(good_payload))
    for c in p_no_hbm["cases"]:
        c["arms"]["invariant"].pop("peak_mem_reserved_gib", None)
    assert rr.evaluate_job_result(vllm_job, p_no_hbm, returncode=0)["status"] == rr.STATUS_FAIL

    # P0-5: SFT non-ok / partial / completed=False status rejected
    sft_job = {
        "job_id": "w3_sft_qwen35",
        "wave": 3,
        "model_id": "qwen35",
        "kind": "sft_standalone",
        "status": rr.STATUS_PLANNED,
        "gpus_required": 8,
        "arm": "invariant_veomni",
        "ep_size": 1,
        "seq_len": 4096,
        "tokens_per_gpu": 32768,
        "fsdp_cpu_offload": False,
        "include_optimizer_step": True,
        "bench_iters": 18,
    }
    base_sft = {
        "status": "ok",
        "completed": True,
        "expected_points": 1,
        "completed_points": 1,
        "degradations": [],
        "allocator_oom_retries": 0,
        "config": {
            "arm": "invariant_veomni",
            "world_size": 8,
            "fsdp_size": 8,
            "dataset_path": "./data/dapo17k",
            "random_weights": False,
            "include_optimizer_step": True,
            "bench_iters": 18,
            "peak_tflops": 2250.0,
        },
        "points": [
            {
                "status": "ok",
                "arm": "invariant_veomni",
                "world_size": 8,
                "fsdp_size": 8,
                "ep_size": 1,
                "seq_len": 4096,
                "tokens_per_gpu": 32768,
                "iters": 18,
                "mfu_effective_pct": 21.0,
                "step_ms": 950.0,
                "step_jitter_ratio": 1.02,
                "peak_mem_alloc_gib": 92.0,
                "peak_mem_reserved_gib": 115.0,
            }
        ],
    }
    assert rr.evaluate_job_result(sft_job, base_sft, returncode=0)["status"] == rr.STATUS_PASS
    for bad_sft_mut in (
        {"status": "partial"},
        {"status": "unknown_status"},
        {"status": None},
        {"completed": False},
        {"non_finite_loss_count": 2},
    ):
        bad_res = rr.evaluate_job_result(sft_job, {**base_sft, **bad_sft_mut}, returncode=0)
        assert bad_res["status"] == rr.STATUS_FAIL, f"Expected FAIL for SFT {bad_sft_mut}"


@pytest.mark.contract
def test_codex_p0_6_p1_4_kernel_toml_coverage_and_stale_summary_resynthesis(
    tmp_path: Path,
) -> None:
    """P0-6 & P1-4: 100% campaign TOML family/cell/canary coverage and stale summary overwrite."""
    models_root = tmp_path / "models"
    _make_fake_checkpoints(models_root, ["deepseek_v41"])
    out_dir = tmp_path / "out_kbench"
    plan = rr.build_release_qualification_plan(
        repo_root=REPO_ROOT,
        models_root=models_root,
        output_dir=out_dir,
        models=["deepseek_v41"],
        waves=[1],
        gpus="0",
    )
    fast_job = next(j for j in plan["jobs"] if j["job_id"] == "w1_kbench_fast_deepseek_v41")
    plus1_job = next(j for j in plan["jobs"] if j["job_id"] == "w1_kbench_plus1_deepseek_v41")

    # 1. Single-family subset of 9-family deepseek_v41 MUST FAIL synthesis and evaluation.
    subset_runs = tmp_path / "subset_runs"
    _make_complete_kbench_runs("deepseek_v41", subset_runs, kind="kernel_benchmark_fast")
    # Delete 1 family directory
    fam_dirs = sorted(p for p in subset_runs.iterdir() if p.is_dir())
    assert len(fam_dirs) == 9
    shutil.rmtree(fam_dirs[-1])
    sub_payload = rr.synthesize_wave1_kernel_payload(
        fast_job, search_roots=[subset_runs], repo_root=REPO_ROOT
    )
    assert sub_payload is not None
    assert sub_payload["status"] == "fail"
    assert sub_payload["coverage_complete"] is False
    assert len(sub_payload["missing_families"]) == 1
    row_sub = rr.evaluate_job_result(fast_job, sub_payload, returncode=0)
    assert row_sub["status"] == rr.STATUS_FAIL
    assert any("missing" in r.lower() or "coverage_complete" in r for r in row_sub["reasons"])

    # 2. Missing a single cell in one family MUST FAIL.
    miss_cell_runs = tmp_path / "miss_cell_runs"
    _make_complete_kbench_runs("deepseek_v41", miss_cell_runs, kind="kernel_benchmark_fast")
    first_sum = sorted(miss_cell_runs.rglob("fast_l0_summary.json"))[0]
    d = json.loads(first_sum.read_text(encoding="utf-8"))
    d["cells"] = d["cells"][:-1]
    d["done_cells"] = len(d["cells"])
    first_sum.write_text(json.dumps(d), encoding="utf-8")
    mc_payload = rr.synthesize_wave1_kernel_payload(
        fast_job, search_roots=[miss_cell_runs], repo_root=REPO_ROOT
    )
    assert mc_payload is not None
    assert mc_payload["coverage_complete"] is False
    assert rr.evaluate_job_result(fast_job, mc_payload, returncode=0)["status"] == rr.STATUS_FAIL

    # 3. Incomplete canary_plus1 pairs MUST FAIL.
    bad_canary_runs = tmp_path / "bad_canary_runs"
    _make_complete_kbench_runs("deepseek_v41", bad_canary_runs, kind="kernel_benchmark_canary_plus1")
    first_can = sorted(bad_canary_runs.rglob("canary_plus1_report.json"))[0]
    cd = json.loads(first_can.read_text(encoding="utf-8"))
    cd["results"] = cd["results"][:-1]
    cd["checked"] = len(cd["results"])
    cd["passed_pairs"] = len(cd["results"])
    first_can.write_text(json.dumps(cd), encoding="utf-8")
    bc_payload = rr.synthesize_wave1_kernel_payload(
        plus1_job, search_roots=[bad_canary_runs], repo_root=REPO_ROOT
    )
    assert bc_payload is not None
    assert bc_payload["coverage_complete"] is False
    assert rr.evaluate_job_result(plus1_job, bc_payload, returncode=0)["status"] == rr.STATUS_FAIL

    # 4. P1-4: Stale results/summary.json is unlinked and re-synthesized fresh on execution.
    stale_art = Path(fast_job["artifact_json"])
    stale_art.parent.mkdir(parents=True, exist_ok=True)
    stale_art.write_text(
        json.dumps({"status": "ok", "family_geomeans": {"mhc": 0.9999}}),
        encoding="utf-8",
    )
    k_only_plan = {**plan, "jobs": [fast_job, plus1_job]}

    def _fresh_runner(argv: list[str], **_kwargs: Any) -> Any:
        runs_dir = Path(argv[argv.index("--runs-dir") + 1])
        if "--tier" in argv:
            _make_complete_kbench_runs(
                "deepseek_v41",
                runs_dir,
                kind="kernel_benchmark_fast",
                ratio_by_short={"mhc": 0.35},
                default_ratio=0.75,
            )
        else:
            _make_complete_kbench_runs(
                "deepseek_v41",
                runs_dir,
                kind="kernel_benchmark_canary_plus1",
                canary_ratio=1.05,
            )
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    sc = rr.execute_local_plan(
        k_only_plan, repo_root=REPO_ROOT, output_dir=out_dir, runner=_fresh_runner
    )
    assert sc["overall_status"] == rr.STATUS_PASS
    refreshed = json.loads(stale_art.read_text(encoding="utf-8"))
    assert refreshed["family_geomeans"]["mhc"] == pytest.approx(0.35, abs=1e-4)


@pytest.mark.contract
def test_codex_p0_7_checkpoint_verification_and_glm5_tierb_split(tmp_path: Path) -> None:
    """P0-7: config.json-only and Tier-B checkpoints are rejected for full models; glm5_tiny_tierb is explicit."""
    # 1. config.json-only directory -> INVALID_CHECKPOINT (missing weight shards + verification receipt).
    models_root = tmp_path / "models_bad"
    cfg_only = models_root / "Qwen3.5-35B-A3B"
    cfg_only.mkdir(parents=True)
    (cfg_only / "config.json").write_text(json.dumps({"num_hidden_layers": 40}), encoding="utf-8")
    inv = rr.scan_checkpoints(models_root, models=["qwen35"])
    assert inv["qwen35"]["status"] == rr.STATUS_INVALID_CHECKPOINT
    assert any("weight shards" in e for e in inv["qwen35"]["verification_errors"])

    # 2. GLM-5.3-tiny-tierB is NOT accepted as full glm5 (neither via auto-scan nor --model-dir override).
    models_tierb = tmp_path / "models_tierb"
    _make_fake_checkpoints(models_tierb, ["glm5_tiny_tierb"])
    tierb_dir = models_tierb / "GLM-5.3-tiny-tierB"
    inv_glm5 = rr.scan_checkpoints(models_tierb, models=["glm5"])
    assert inv_glm5["glm5"]["status"] == rr.STATUS_MISSING_CHECKPOINT

    inv_override = rr.scan_checkpoints(
        models_tierb, models=["glm5"], model_dir_overrides={"glm5": tierb_dir}
    )
    assert inv_override["glm5"]["status"] == rr.STATUS_INVALID_CHECKPOINT
    assert any("reduced-layer/Tier-B" in e or "num_hidden_layers=7" in e for e in inv_override["glm5"]["verification_errors"])

    # 3. Default 7-model schedule NEVER includes glm5_tiny_tierb.
    assert "glm5_tiny_tierb" not in rr.RELEASE_MODELS_BY_ID
    assert "glm5_tiny_tierb" in rr.TIERB_MODELS_BY_ID
    default_plan = rr.build_release_qualification_plan(
        repo_root=REPO_ROOT, models_root=models_tierb, output_dir=tmp_path / "out_default"
    )
    assert "glm5_tiny_tierb" not in default_plan["selected_models"]

    # 4. Explicit --models glm5_tiny_tierb plans an independent 8-GPU Wave 2/3 Tier-B profile with |tier=tierb_7l.
    tb_plan = rr.build_release_qualification_plan(
        repo_root=REPO_ROOT,
        models_root=models_tierb,
        output_dir=tmp_path / "out_tb",
        models=["glm5_tiny_tierb"],
        waves=[2, 3],
    )
    assert tb_plan["checkpoint_inventory"]["glm5_tiny_tierb"]["status"] == "PRESENT"
    sft_tb = next(j for j in tb_plan["jobs"] if j["kind"] == "sft_standalone")
    assert sft_tb["wave"] == 3
    assert sft_tb["gpus_required"] == 8
    w_tb = rr.derive_canonical_workload(sft_tb, {})
    assert w_tb is not None and "|tier=tierb_7l" in w_tb


@pytest.mark.contract
def test_codex_p1_2_p1_3_p1_10_p1_12_p1_14_p1_15_p2_3_scoping_pytest_sft_and_deps(
    tmp_path: Path,
) -> None:
    """P1-2, P1-3, P1-10, P1-12, P1-14, P1-15, P2-3: artifact scoping, pytest XML, SFT normalization, SFT->RL gate, concurrency & --nnodes."""
    models_root = tmp_path / "models"
    _make_fake_checkpoints(models_root, ["qwen35", "deepseek_v41"])
    orig_out = tmp_path / "orig_out"
    plan = rr.build_release_qualification_plan(
        repo_root=REPO_ROOT,
        models_root=models_root,
        output_dir=orig_out,
        models=["qwen35", "deepseek_v41"],
        waves=[1, 2, 3, 4],
        gpus="0",
    )
    by_id = {j["job_id"]: j for j in plan["jobs"]}

    # P1-14: Wave 2 has BOTH canonical and concurrency (B=1..512, 9 cases) jobs with distinct artifacts.
    assert "w2_vllm_qwen35" in by_id
    assert "w2_vllm_qwen35_concurrency" in by_id
    conc_job = by_id["w2_vllm_qwen35_concurrency"]
    assert "--suite" in conc_job["command_argv"]
    assert conc_job["command_argv"][conc_job["command_argv"].index("--suite") + 1] == "concurrency"
    assert len(conc_job["vllm_cases"]) == 9
    assert conc_job["artifact_json"] != by_id["w2_vllm_qwen35"]["artifact_json"]

    # P1-15 & P2-3 & P1-19: Wave 4 passes --nnodes 4 after script, 2w + 18b, and --include-optimizer-step.
    sft_dsv = by_id["w4_sft_deepseek_v41"]
    sft_argv = sft_dsv["command_argv"]
    script_idx = sft_argv.index("tools/bench_veomni_train_standalone.py")
    after_script = sft_argv[script_idx + 1 :]
    assert "--nnodes" in after_script
    assert after_script[after_script.index("--nnodes") + 1] == "4"
    assert after_script[after_script.index("--warmup-iters") + 1] == "2"
    assert after_script[after_script.index("--bench-iters") + 1] == "18"
    assert "--include-optimizer-step" in after_script

    # P1-2: Relocated scorecard_dir rebases relative wave paths AND never leaks sibling rl_gate1_artifact.json into SFT.
    reloc = tmp_path / "reloc_sc"
    (reloc / "wave3" / "rl_qwen35").mkdir(parents=True)
    # Put ONLY a sibling rl_gate1_artifact.json, NO sft_qwen35.json; also put stale sft in orig_out.
    (reloc / "wave3" / "rl_qwen35" / "rl_gate1_artifact.json").write_text(
        json.dumps({"gate1_passed": True, "bitwise_mismatch_token_count": 0}),
        encoding="utf-8",
    )
    (orig_out / "wave3").mkdir(parents=True)
    (orig_out / "wave3" / "sft_qwen35.json").write_text(
        json.dumps({"status": "ok"}), encoding="utf-8"
    )
    q35_w3_plan = rr.build_release_qualification_plan(
        repo_root=REPO_ROOT,
        models_root=models_root,
        output_dir=orig_out,
        models=["qwen35"],
        waves=[3],
        gpus="0,1,2,3,4,5,6,7",
    )
    sc_reloc = rr.aggregate_scorecard(q35_w3_plan, scorecard_dir=reloc)
    sft_row = next(r for r in sc_reloc["results"] if r["job_id"] == "w3_sft_qwen35")
    assert sft_row["status"] == rr.STATUS_PLANNED  # Did NOT read orig_out or sibling rl_gate1_artifact.json!

    # P1-3: Pytest job with returncode=0 & payload=None fails; all-skipped JUnit XML fails; complete lifecycle passes.
    lc_job = by_id["w1_lifecycle_qwen35"]
    assert rr.evaluate_job_result(lc_job, None, returncode=0)["status"] == rr.STATUS_FAIL

    skip_xml = tmp_path / "all_skipped.xml"
    skip_xml.write_text(
        '<testsuite tests="2" failures="0" errors="0" skipped="2">'
        '<testcase name="test_e2e_tiny_model_lifecycle[qwen35]"><skipped message="no gpu"/></testcase>'
        '<testcase name="test_tiny_model_no_silent_eager_fallback[qwen35]"><skipped message="no gpu"/></testcase>'
        "</testsuite>",
        encoding="utf-8",
    )
    parsed_skip = rr.parse_pytest_junit_xml(
        skip_xml,
        expected_min_executed=2,
        expected_tests=lc_job["expected_tests"],
        allow_skipped=False,
    )
    assert parsed_skip["status"] == "fail"
    assert rr.evaluate_job_result(lc_job, parsed_skip, returncode=0)["status"] == rr.STATUS_FAIL

    ok_xml = tmp_path / "all_ok.xml"
    ok_xml.write_text(
        '<testsuite tests="2" failures="0" errors="0" skipped="0">'
        '<testcase name="test_e2e_tiny_model_lifecycle[qwen35]"/>'
        '<testcase name="test_tiny_model_no_silent_eager_fallback[qwen35]"/>'
        "</testsuite>",
        encoding="utf-8",
    )
    parsed_ok = rr.parse_pytest_junit_xml(
        ok_xml,
        expected_min_executed=2,
        expected_tests=lc_job["expected_tests"],
        allow_skipped=False,
    )
    assert parsed_ok["status"] == "ok"
    assert rr.evaluate_job_result(lc_job, parsed_ok, returncode=0)["status"] == rr.STATUS_PASS

    # P1-10: SFT ignores native arm, re-normalizes 1800 TFLOPS -> @2250, rejects NaN/Inf, synthetic data, random_weights, iters < 18.
    sft_q35 = by_id["w3_sft_qwen35"]
    base_pt = {
        "status": "ok",
        "arm": sft_q35["arm"],
        "world_size": sft_q35["gpus_required"],
        "fsdp_size": sft_q35["gpus_required"],
        "ep_size": sft_q35["ep_size"],
        "seq_len": sft_q35["seq_len"],
        "tokens_per_gpu": sft_q35["tokens_per_gpu"],
        "fsdp_cpu_offload": sft_q35["fsdp_cpu_offload"],
        "include_optimizer_step": True,
        "iters": 18,
        "mfu_effective_pct": 20.0,
        "step_ms": 950.0,
        "step_jitter_ratio": 1.01,
        "peak_mem_alloc_gib": 95.0,
        "peak_mem_reserved_gib": 118.0,
    }
    base_cfg = {
        "arm": sft_q35["arm"],
        "world_size": sft_q35["gpus_required"],
        "fsdp_size": sft_q35["gpus_required"],
        "fsdp_cpu_offload": sft_q35["fsdp_cpu_offload"],
        "dataset_path": "./data/dapo17k",
        "random_weights": False,
        "include_optimizer_step": True,
        "bench_iters": 18,
        "peak_tflops": 2250.0,
    }
    # Native-only 25% MFU point cannot qualify invariant job.
    native_only = {
        "status": "ok",
        "degradations": [],
        "allocator_oom_retries": 0,
        "config": {**base_cfg, "arm": "native_veomni"},
        "points": [{**base_pt, "arm": "native_veomni", "mfu_effective_pct": 25.0}],
    }
    assert rr.evaluate_job_result(sft_q35, native_only, returncode=0)["status"] == rr.STATUS_FAIL

    # 20.0% at peak_tflops=1800 -> 16.0% @2250 -> fails 18.0% hard gate!
    scaled_1800 = {
        "status": "ok",
        "degradations": [],
        "allocator_oom_retries": 0,
        "config": {**base_cfg, "peak_tflops": 1800.0},
        "points": [base_pt],
    }
    row_1800 = rr.evaluate_job_result(sft_q35, scaled_1800, returncode=0)
    assert row_1800["mfu_6n_2250"] == pytest.approx(16.0)
    assert row_1800["status"] == rr.STATUS_FAIL

    # NaN MFU, synthetic dataset, random_weights, and iters < 18 all fail.
    for mut_cfg, mut_pt in (
        ({}, {"mfu_effective_pct": float("nan")}),
        ({}, {"mfu_effective_pct": float("inf")}),
        ({"random_weights": True}, {}),
        ({"dataset_path": "synthetic"}, {}),
        ({}, {"iters": 5}),
    ):
        bad_sft = {
            "status": "ok",
            "degradations": [],
            "allocator_oom_retries": 0,
            "config": {**base_cfg, **mut_cfg},
            "points": [{**base_pt, **mut_pt}],
        }
        assert rr.evaluate_job_result(sft_q35, bad_sft, returncode=0)["status"] == rr.STATUS_FAIL

    # P1-12: Failed SFT blocks RL execution (subprocess never called for RL) and marks RL FAIL.
    launched_cmds: list[list[str]] = []

    def _fail_sft_runner(argv: list[str], **_kwargs: Any) -> Any:
        launched_cmds.append(list(argv))
        return SimpleNamespace(returncode=1, stdout="", stderr="sft failed")

    sc_dep = rr.execute_local_plan(
        q35_w3_plan,
        repo_root=REPO_ROOT,
        output_dir=tmp_path / "dep_out",
        runner=_fail_sft_runner,
    )
    assert len(launched_cmds) == 1  # Only SFT ran; RL was blocked!
    rl_blocked = next(r for r in sc_dep["results"] if r["job_id"] == "w3_rl_qwen35")
    assert rl_blocked["status"] == rr.STATUS_FAIL
    assert any("w3_sft_qwen35" in b for b in rl_blocked["blocked_by"])
    assert any("BLOCKED: prerequisite" in r for r in rl_blocked["reasons"])


@pytest.mark.contract
def test_codex_p1_19_p1_20_p1_21_p2_5_p2_6_history_eligibility_partial_vllm_and_check_docs(
    tmp_path: Path,
) -> None:
    """P1-19, P1-20, P1-21, P2-5, P2-6: opt_step & kernel matrix workloads, gate_eligible, partial vLLM compare, --check-docs."""
    # P1-19: SFT opt_step=true vs opt_step=false produces WORKLOAD_MISMATCH (no false regression on qwen4_35b).
    ledger = rr.load_history_ledger()
    comp_opt, regs_opt = rr.compare_against_history(
        model_id="qwen4_35b",
        kind="sft_standalone",
        workload="8gpu|fsdp=8|ep=8|arm=invariant_veomni|seq=4096|tok=32768|opt_step=true",
        metrics={"mfu_6n_2250": 21.0, "step_ms": 1100.0, "peak_hbm_gib": 125.0},
        history_ledger=ledger,
    )
    assert comp_opt is not None
    assert comp_opt["verdict"] == rr.VERDICT_WORKLOAD_MISMATCH
    assert regs_opt == []

    # P1-20: Kernel 120-cell matrix vs historical 96-cell scope produces WORKLOAD_MISMATCH (inkling2).
    ink_matrix = rr.resolve_expected_kernel_campaign_matrix(
        rr.RELEASE_MODELS_BY_ID["inkling2"].campaign_config, repo_root=REPO_ROOT
    )
    assert f"cells={ink_matrix['expected_total_cells']}" in ink_matrix["canonical_workload"]
    assert "|fp=" in ink_matrix["canonical_workload"]
    comp_k, regs_k = rr.compare_against_history(
        model_id="inkling2",
        kind="kernel_benchmark_fast",
        workload=ink_matrix["canonical_workload"],
        metrics={"gm_rms_norm": 0.90},
        history_ledger=ledger,
    )
    assert comp_k is not None
    assert comp_k["verdict"] == rr.VERDICT_WORKLOAD_MISMATCH
    assert regs_k == []

    # P1-21: validate_history_record rejects oom_retries > 0 with gate_eligible=True,
    # and select_prev_best_record skips gate_eligible=False records.
    with pytest.raises(ValueError, match="gate_eligible=False"):
        rr.validate_history_record(
            {
                "date": "2026-12-28",
                "version": "v0.2.0",
                "commit": "abc1234",
                "model": "qwen38",
                "stage": "sft",
                "workload": "8gpu|fsdp=8|ep=4|arm=invariant_veomni|seq=4096|tok=32768|opt_step=true",
                "metrics": {"mfu_6n_2250": 20.0, "oom_retries": 1},
                "experiment_ref": "docs/benchmarks/qwen38/sft.md",
                "comment": "Should fail because oom_retries=1 cannot be gate_eligible=True.",
                "gate_eligible": True,
            }
        )
    # qwen38 checked-in oom_retries=1 SFT record is gate_eligible=False and excluded from Prev Best!
    q38_prev, _, _ = rr.select_prev_best_record(
        ledger["qwen38"],
        stage="sft",
        workload="8gpu|fsdp=8|ep=4|arm=invariant_veomni|seq=4096|tok=32768|opt_step=true",
    )
    assert q38_prev is None or q38_prev["metrics"].get("oom_retries", 0) == 0

    # P2-5: Partially matched vLLM suite retains EVERY case in case_comparisons and flags unmatched cases.
    vllm_job = {
        "job_id": "w2_vllm_qwen35",
        "wave": 2,
        "model_id": "qwen35",
        "kind": "vllm_standalone",
        "status": rr.STATUS_PLANNED,
        "tp": 1,
        "arm": "invariant",
        "vllm_cases": ["bs32_p1024_g256", "bs512_p1024_g256"],
    }
    good_p = {
        "passed": True,
        "token_id_mismatches": 0,
        "logprob_bit_mismatches": 0,
        "samples_checked": 4,
        "tokens_checked": 1024,
        "expected_checked_tokens": 1024,
    }
    vllm_partial_payload = {
        "status": "ok",
        "tp": 1,
        "arm": "invariant",
        "degradations": [],
        "allocator_oom_retries": 0,
        "cases": [
            {
                "case_id": "bs32_p1024_g256",
                "arms": {
                    "invariant": {
                        "status": "ok",
                        "engine_init_s": 45.0,
                        "steady_state": {"gen_tok_per_s": 4000.0, "jitter_ratio": 1.01},
                        "peak_mem_reserved_gib": 140.0,
                        "zero_ulp_parity": good_p,
                    }
                },
            },
            {
                "case_id": "bs512_p1024_g256",
                "arms": {
                    "invariant": {
                        "status": "ok",
                        "engine_init_s": 45.0,
                        "steady_state": {"gen_tok_per_s": 9500.0, "jitter_ratio": 1.02},
                        "peak_mem_reserved_gib": 150.0,
                        "zero_ulp_parity": good_p,
                    }
                },
            },
        ],
    }
    part_ledger = {
        "qwen35": [
            {
                "date": "2026-12-26",
                "version": "v0.2.0",
                "commit": "abc1234",
                "model": "qwen35",
                "stage": "inference",
                "workload": "tp=1|arm=invariant|case=bs32_p1024_g256",
                "metrics": {"steady_gen_tok_s": 4000.0, "zero_ulp_ok": True},
                "experiment_ref": "docs/benchmarks/qwen35/inference.md",
                "comment": "Only bs32 exists in history.",
                "gate_eligible": True,
            }
        ]
    }
    row_part = rr.evaluate_job_result(
        vllm_job, vllm_partial_payload, returncode=0, history_ledger=part_ledger
    )
    assert row_part["status"] == rr.STATUS_PASS
    hc = row_part["history_comparison"]
    assert hc is not None
    assert hc["total_cases"] == 2
    assert hc["matched_cases"] == 1
    assert hc["unmatched_cases"] == 1
    assert hc["matched_case_ids"] == ["bs32_p1024_g256"]
    assert hc["unmatched_case_ids"] == ["bs512_p1024_g256"]
    assert len(hc["case_comparisons"]) == 2
    assert rr.VERDICT_WORKLOAD_MISMATCH in hc["summary"]

    # P2-6: --check-docs is NOT silently skipped when combined with --dry-run, and --render-docs --dry-run fails.
    fake_repo = tmp_path / "fake_repo_p26"
    (fake_repo / "docs" / "benchmarks").mkdir(parents=True)
    (fake_repo / "tools").symlink_to(REPO_ROOT / "tools")
    drifted_doc = fake_repo / "docs" / "benchmarks" / "README.md"
    drifted_doc.write_text(
        f"# stale\n{rr.AUTO_HISTORY_BEGIN}\nstale content\n{rr.AUTO_HISTORY_END}\n",
        encoding="utf-8",
    )
    rc_drift = rr.main(
        [
            "--dry-run",
            "--repo-root",
            str(fake_repo),
            "--history-dir",
            str(rr.DEFAULT_HISTORY_DIR),
            "--models",
            "qwen35",
            "--waves",
            "1",
            "--output-dir",
            str(tmp_path / "p26_out"),
            "--gpus",
            "0",
            "--check-docs",
        ]
    )
    assert rc_drift == 1

    with pytest.raises(SystemExit) as exc_conflict:
        rr.main(
            [
                "--dry-run",
                "--render-docs",
                "--repo-root",
                str(fake_repo),
            ]
        )
    assert exc_conflict.value.code == 2


@pytest.mark.contract
def test_codex_round2_and_final_carbon_hardening(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End-to-end anti-regression tests for Final Carbon #454 + Codex Round 2 #455."""
    from types import ModuleType

    from entry.rl import main as rl_main
    from invariant_kernel.integrations.verl import gate1

    # 1. Final Carbon P0 + R2-P0-2: Real gate1.install_rl_gate1_capture ->
    #    gate1.run_with_rl_terminal_receipt -> rr.evaluate_job_result(kind="rl_smoke") round-trip!
    fake_verl = ModuleType("verl")
    fake_utils = ModuleType("verl.utils")
    fake_debug = ModuleType("verl.utils.debug")
    fake_metric_utils = ModuleType("verl.utils.debug.metrics")
    fake_utils.debug = fake_debug
    fake_debug.metrics = fake_metric_utils
    fake_metric_utils.calculate_debug_metrics = lambda data: {"upstream": 1}
    monkeypatch.setitem(sys.modules, "verl", fake_verl)
    monkeypatch.setitem(sys.modules, "verl.utils", fake_utils)
    monkeypatch.setitem(sys.modules, "verl.utils.debug", fake_debug)
    monkeypatch.setitem(sys.modules, "verl.utils.debug.metrics", fake_metric_utils)

    rl_dir = tmp_path / "rl_real_roundtrip"
    rl_dir.mkdir()
    art_path = rl_dir / "rl_gate1_artifact.json"
    rollout = torch.tensor([[-0.5, -1.25, -2.0], [-0.25, -0.75, -1.5]], dtype=torch.float32)
    mask = torch.ones_like(rollout)
    responses = torch.tensor([[10, 11, 12], [20, 21, 22]], dtype=torch.long)

    def _make_batch(step: int) -> Any:
        lp = rollout - (0.125 * step)
        return SimpleNamespace(
            batch={
                "rollout_log_probs": lp,
                "old_log_probs": lp.clone(),
                "response_mask": mask,
                "responses": responses,
            },
            meta_info={"global_steps": step},
        )

    gate1.install_rl_gate1_capture(
        "qwen35",
        artifact_path=art_path,
        run_id="run-e2e-roundtrip",
        target_steps=3,
        checkpoint_id=rr.RELEASE_MODELS_BY_ID["qwen35"].checkpoint_dir_names[0],
    )

    def _run_3_steps() -> str:
        for s in range(3):
            fake_metric_utils.calculate_debug_metrics(_make_batch(s))
        return "trained"

    # 1a. CPU-only uninitialized driver without explicit worker allocator stats marks
    #     allocator_oom_retries=None / allocator_telemetry_available=False and fails closed.
    assert gate1.run_with_rl_terminal_receipt("qwen35", _run_3_steps) == "trained"
    term_path = gate1.default_terminal_receipt_path(art_path)
    assert art_path.is_file() and term_path.is_file()
    cpu_term_obj = json.loads(term_path.read_text(encoding="utf-8"))
    assert cpu_term_obj["terminal_status"] == "completed"
    assert cpu_term_obj["telemetry_scope"] == "driver_process"
    assert cpu_term_obj["allocator_telemetry_available"] is False
    assert cpu_term_obj["allocator_oom_retries"] is None
    assert cpu_term_obj["qualification_ready"] is False

    (rl_dir / "file_logger").mkdir()
    (rl_dir / "file_logger" / "metrics.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"step": 1, "data": {"timing_s/step": 80.0, "perf/max_memory_allocated_gb": 92.0, "perf/max_memory_reserved_gb": 115.0, "training/rollout_probs_diff_max": 0.0}}),
                json.dumps({"step": 2, "data": {"timing_s/step": 40.0, "perf/max_memory_allocated_gb": 92.5, "perf/max_memory_reserved_gb": 115.0, "training/rollout_probs_diff_max": 0.0}}),
                json.dumps({"step": 3, "data": {"timing_s/step": 41.0, "perf/max_memory_allocated_gb": 92.5, "perf/max_memory_reserved_gb": 115.0, "training/rollout_probs_diff_max": 0.0}}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    rl_job = {
        "job_id": "w3_rl_qwen35",
        "wave": 3,
        "model_id": "qwen35",
        "kind": "rl_smoke",
        "gpus_required": 8,
        "steps": 3,
        "arm": "invariant_veomni",
        "recipe": "configs/rl/recipes/qwen35_dapo_8gpu.yaml",
        "status": rr.STATUS_PLANNED,
    }
    step0_payload = json.loads(art_path.read_text(encoding="utf-8"))
    cpu_res = rr.evaluate_job_result(rl_job, step0_payload, returncode=0, rl_out_dir=rl_dir)
    assert cpu_res["status"] == rr.STATUS_FAIL
    assert any("allocator_oom_retries" in r for r in cpu_res["reasons"])

    # 1b. Explicit worker-aggregated telemetry emits telemetry_scope="worker_aggregated" and PASSES.
    gate1.install_rl_gate1_capture(
        "qwen35",
        artifact_path=art_path,
        run_id="run-e2e-roundtrip-worker",
        target_steps=3,
        checkpoint_id=rr.RELEASE_MODELS_BY_ID["qwen35"].checkpoint_dir_names[0],
    )
    assert (
        gate1.run_with_rl_terminal_receipt(
            "qwen35", _run_3_steps, degradations=[], allocator_oom_retries=0
        )
        == "trained"
    )
    term_obj = json.loads(term_path.read_text(encoding="utf-8"))
    assert term_obj["terminal_status"] == "completed"
    assert term_obj["telemetry_scope"] == "worker_aggregated"
    assert term_obj["allocator_telemetry_available"] is True
    assert term_obj["degradations"] == []
    assert term_obj["allocator_oom_retries"] == 0
    step0_payload = json.loads(art_path.read_text(encoding="utf-8"))
    rt_res = rr.evaluate_job_result(rl_job, step0_payload, returncode=0, rl_out_dir=rl_dir)
    assert rt_res["status"] == rr.STATUS_PASS, rt_res["reasons"]
    assert rt_res["completed_steps"] == 3
    assert rt_res["zero_ulp_ok"] is True

    # R2-P0-2 negative mutations on the real receipt must all fail closed.
    for mut_label, mut_dict in (
        ("partial_eval", {"evaluated_steps": 1, "passed_steps": 1}),
        ("not_qual_ready", {"qualification_ready": False}),
        ("traj_not_zero_ulp", {"trajectory_zero_ulp_ok": False}),
        ("nonfinite_flag", {"has_nonfinite_diff": True}),
        ("zero_valid_tokens", {"total_valid_tokens": 0}),
        ("tampered_sha", {"gate1_artifact_sha256": "0" * 64}),
    ):
        bad_dir = tmp_path / f"rl_bad_{mut_label}"
        shutil.copytree(rl_dir, bad_dir)
        mut_rec = {**term_obj, **mut_dict}
        (bad_dir / "rl_terminal_receipt.json").write_text(
            json.dumps(mut_rec), encoding="utf-8"
        )
        bad_res = rr.evaluate_job_result(rl_job, step0_payload, returncode=0, rl_out_dir=bad_dir)
        assert bad_res["status"] == rr.STATUS_FAIL, f"Expected FAIL for RL mutation {mut_label}"

    # 2. R2-P0-3 + R2-P1-6: Single-case vLLM requires explicit arm, case_id, token census,
    #    nested TP match, positive steady_gen_tok_s, and engine_init_s.
    vllm_single_job = {
        "job_id": "w2_vllm_qwen35",
        "wave": 2,
        "model_id": "qwen35",
        "kind": "vllm_standalone",
        "tp": 1,
        "arm": "invariant",
        "vllm_cases": ["bs32_p2048_g256"],
        "status": rr.STATUS_PLANNED,
    }
    valid_single_vllm = {
        "status": "ok",
        "arm": "invariant",
        "engine_init_s": 40.0,
        "engine_kwargs": {"tensor_parallel_size": 1},
        "workloads": {"steady_state": {"batch_size": 32, "prompt_len": 2048, "gen_len": 256}},
        "steady_state": {"gen_tok_per_s": 5200.0},
        "ragged_mixed": {"gen_tok_per_s": 4100.0},
        "zero_ulp_parity": {
            "passed": True,
            "samples_checked": 4,
            "tokens_checked": 1024,
            "expected_checked_tokens": 1024,
            "token_id_mismatches": 0,
            "logprob_bit_mismatches": 0,
            "truncated_samples": 0,
        },
        "degradations": [],
        "allocator_oom_retries": 0,
        "steady_jitter_ratio": 1.02,
        "peak_mem_reserved_gib": 96.0,
    }
    assert rr.evaluate_job_result(vllm_single_job, valid_single_vllm, returncode=0)["status"] == rr.STATUS_PASS
    for label, bad_v in (
        ("missing_arm", {k: v for k, v in valid_single_vllm.items() if k != "arm"}),
        ("stock_arm", {**valid_single_vllm, "arm": "stock"}),
        ("missing_case_id", {k: v for k, v in valid_single_vllm.items() if k != "workloads"}),
        ("bare_parity_passed", {**valid_single_vllm, "zero_ulp_parity": {"passed": True}}),
        ("wrong_checked_tokens", {**valid_single_vllm, "zero_ulp_parity": {**valid_single_vllm["zero_ulp_parity"], "tokens_checked": 512, "expected_checked_tokens": 512}}),
        ("missing_engine_init", {k: v for k, v in valid_single_vllm.items() if k != "engine_init_s"}),
        ("missing_steady_tok", {**valid_single_vllm, "steady_state": {}}),
    ):
        res_v = rr.evaluate_job_result(vllm_single_job, bad_v, returncode=0)
        assert res_v["status"] == rr.STATUS_FAIL, f"Expected FAIL for vLLM {label}"

    # Nested TP mismatch inside suite arm fails closed.
    bad_nested_tp = {
        "status": "ok",
        "arm": "invariant",
        "cases": [
            {
                "case_id": "bs32_p2048_g256",
                "arms": {
                    "invariant": {
                        **valid_single_vllm,
                        "engine_kwargs": {"tensor_parallel_size": 4},
                    }
                },
            }
        ],
    }
    assert rr.evaluate_job_result(vllm_single_job, bad_nested_tp, returncode=0)["status"] == rr.STATUS_FAIL

    # 3. R2-P0-4 + R2-P1-7 + R2-P1-14: SFT completion counts, flat topology, include_optimizer_step,
    #    and canonical workload derivation ignoring spoofed payload["workload"].
    sft_job = {
        "job_id": "w3_sft_qwen35",
        "wave": 3,
        "model_id": "qwen35",
        "kind": "sft_standalone",
        "gpus_required": 8,
        "arm": "invariant_veomni",
        "ep_size": 1,
        "seq_len": 4096,
        "tokens_per_gpu": 32768,
        "fsdp_cpu_offload": False,
        "include_optimizer_step": True,
        "status": rr.STATUS_PLANNED,
    }
    sft_zero_completed = {
        "status": "ok",
        "expected_points": 1,
        "completed_points": 0,
        "mfu_6n_2250": 22.0,
        "step_ms": 1000.0,
        "step_ms_max": 1020.0,
        "peak_hbm_gib": 95.0,
        "peak_mem_reserved_gib": 115.0,
        "degradations": [],
        "allocator_oom_retries": 0,
    }
    assert rr.evaluate_job_result(sft_job, sft_zero_completed, returncode=0)["status"] == rr.STATUS_FAIL
    assert rr.derive_canonical_workload(sft_job, {"status": "ok", "workload": "spoofed"}) is None

    # 4. R2-P0-5 + R2-P1-2 + R2-P1-15: Kernel direct aggregate, canary, stale summary, extra cells.
    models_root = tmp_path / "models_r2"
    _make_fake_checkpoints(models_root, ["deepseek_v41", "qwen35", "glm5_tiny_tierb"])
    k_plan = rr.build_release_qualification_plan(
        repo_root=REPO_ROOT,
        models_root=models_root,
        output_dir=tmp_path / "out_r2",
        models=["deepseek_v41"],
        waves=[1],
        gpus="0",
    )
    fast_job = next(j for j in k_plan["jobs"] if j["job_id"] == "w1_kbench_fast_deepseek_v41")
    plus1_job = next(j for j in k_plan["jobs"] if j["job_id"] == "w1_kbench_plus1_deepseek_v41")
    matrix = rr.resolve_expected_kernel_campaign_matrix(fast_job["campaign_config"], repo_root=REPO_ROOT)

    # done_cells=None rejected; partial_validation=True rejected; bare canary coverage_complete=True rejected.
    assert rr.evaluate_job_result(
        fast_job,
        {
            "status": "ok",
            "coverage_complete": True,
            "done_cells": None,
            "failed_cells": 0,
            "family_geomeans": {sf: 0.7 for sf in matrix["expected_short_families"]},
            "degradations": [],
            "allocator_oom_retries": 0,
        },
        returncode=0,
    )["status"] == rr.STATUS_FAIL
    assert rr.evaluate_job_result(
        fast_job,
        {
            "status": "ok",
            "coverage_complete": True,
            "partial_validation": True,
            "done_cells": matrix["expected_total_cells"],
            "failed_cells": 0,
            "family_geomeans": {sf: 0.7 for sf in matrix["expected_short_families"]},
            "degradations": [],
            "allocator_oom_retries": 0,
        },
        returncode=0,
    )["status"] == rr.STATUS_FAIL
    assert rr.evaluate_job_result(
        plus1_job,
        {
            "status": "ok",
            "passed": True,
            "coverage_complete": True,
            "canary_plus1_max_ratio": 1.02,
            "degradations": [],
            "allocator_oom_retries": 0,
        },
        returncode=0,
    )["status"] == rr.STATUS_FAIL

    # Extra unconfigured cells are excluded from geomean, and stale matrix_fingerprint fails.
    extra_runs = tmp_path / "extra_cell_runs"
    _make_complete_kbench_runs("deepseek_v41", extra_runs, kind="kernel_benchmark_fast", default_ratio=0.80)
    first_sum = sorted(extra_runs.rglob("fast_l0_summary.json"))[0]
    first_data = json.loads(first_sum.read_text(encoding="utf-8"))
    first_data["cells"].append({"cell_id": "unconfigured_extra_cell_999", "status": "diagnostic_complete", "ratio": 0.01})
    first_sum.write_text(json.dumps(first_data), encoding="utf-8")
    synth_extra = rr.synthesize_wave1_kernel_payload(fast_job, search_roots=[extra_runs], repo_root=REPO_ROOT)
    assert synth_extra is not None
    assert synth_extra["coverage_complete"] is False
    for gm in synth_extra["family_geomeans"].values():
        assert gm == pytest.approx(0.80, abs=1e-4)

    first_data["matrix_fingerprint"] = "stale_fp_mismatch"
    first_sum.write_text(json.dumps(first_data), encoding="utf-8")
    synth_stale_fp = rr.synthesize_wave1_kernel_payload(fast_job, search_roots=[extra_runs], repo_root=REPO_ROOT)
    assert synth_stale_fp is not None and synth_stale_fp["coverage_complete"] is False

    # Offline fallback refuses stale results/summary.json when raw runs are missing.
    stale_off = tmp_path / "stale_off"
    stale_sum_path = stale_off / "wave1" / "kbench_fast_deepseek_v41" / "results" / "summary.json"
    stale_sum_path.parent.mkdir(parents=True)
    stale_sum_path.write_text(json.dumps({"status": "ok", "coverage_complete": True}), encoding="utf-8")
    sc_stale = rr.aggregate_scorecard({**k_plan, "jobs": [fast_job]}, scorecard_dir=stale_off)
    assert sc_stale["results"][0]["status"] == rr.STATUS_PLANNED

    # 5. R2-P0-6: Checkpoint receipt requires local_root/num_hidden_layers/weight_shards + shard manifest integrity.
    bad_ckpt_root = tmp_path / "bad_ckpts"
    _make_fake_checkpoints(bad_ckpt_root, ["qwen35"])
    q35_dir = bad_ckpt_root / rr.RELEASE_MODELS_BY_ID["qwen35"].checkpoint_dir_names[0]
    (q35_dir / "checkpoint_verified.json").write_text(json.dumps({"ok": True}), encoding="utf-8")
    inv_bad_rec = rr.scan_checkpoints(bad_ckpt_root, models=["qwen35"])
    assert inv_bad_rec["qwen35"]["status"] == rr.STATUS_INVALID_CHECKPOINT

    _make_fake_checkpoints(bad_ckpt_root, ["qwen35"])
    (q35_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"w": "missing-shard-00002.safetensors"}}),
        encoding="utf-8",
    )
    inv_bad_idx = rr.scan_checkpoints(bad_ckpt_root, models=["qwen35"])
    assert inv_bad_idx["qwen35"]["status"] == rr.STATUS_INVALID_CHECKPOINT

    # 6. R2-P1-1: resolve_authorized_gpus fails closed without --gpus/CUDA_VISIBLE_DEVICES;
    #    execute_local_plan refuses unassigned dry-run placeholder plans.
    with pytest.raises(ValueError, match="GPU authorization required"):
        rr.resolve_authorized_gpus(None, env={})
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    unassigned_plan = rr.build_release_qualification_plan(
        repo_root=REPO_ROOT,
        models_root=models_root,
        output_dir=tmp_path / "unassigned_out",
        models=["qwen35"],
        waves=[2],
        gpus=None,
    )
    assert unassigned_plan["gpu_authorization"] == "dry_run_placeholder"
    with pytest.raises(ValueError, match="dry-run placeholder GPU allocation"):
        rr.execute_local_plan(
            unassigned_plan,
            repo_root=REPO_ROOT,
            output_dir=tmp_path / "unassigned_out",
            runner=lambda *_a, **_kw: SimpleNamespace(returncode=0, stdout="", stderr=""),
        )

    # 7. R2-P1-2 + R2-P1-5: tiny_lifecycle requires executed_testcases; cuda_ooms=0 alone returns None.
    lc_job = {
        "job_id": "w1_lifecycle_qwen35",
        "wave": 1,
        "model_id": "qwen35",
        "kind": "tiny_lifecycle",
        "expected_tests": ["test_e2e_tiny_model_lifecycle[qwen35]"],
        "status": rr.STATUS_PLANNED,
    }
    assert rr.evaluate_job_result(
        lc_job, {"status": "ok", "tests": 1, "executed": 1, "failures": 0, "errors": 0, "skipped": 0}, returncode=0
    )["status"] == rr.STATUS_FAIL
    assert rr._extract_oom_retries({"cuda_ooms": 0}) is None

    # 8. R2-P1-8: Offline scorecard blocks RL when prerequisite SFT is PLANNED/missing.
    q35_w3_plan = rr.build_release_qualification_plan(
        repo_root=REPO_ROOT,
        models_root=models_root,
        output_dir=tmp_path / "dep_off_out",
        models=["qwen35"],
        waves=[3],
        gpus="0",
    )
    for j in q35_w3_plan["jobs"]:
        if j["job_id"] == "w3_rl_qwen35":
            j["steps"] = 3
    dep_off = tmp_path / "dep_off_sc"
    rl_only_dir = dep_off / "wave3" / "rl_qwen35"
    shutil.copytree(rl_dir, rl_only_dir)
    sc_dep_off = rr.aggregate_scorecard(q35_w3_plan, scorecard_dir=dep_off)
    rl_off_row = next(r for r in sc_dep_off["results"] if r["job_id"] == "w3_rl_qwen35")
    assert rl_off_row["status"] == rr.STATUS_FAIL
    assert any("BLOCKED: prerequisite" in r for r in rl_off_row["reasons"])

    # 9. R2-P1-10 + R2-P1-17: Wave 4 torchrun rendezvous flags + glm5_tiny_tierb 8-GPU RL overrides.
    w4_plan = rr.build_release_qualification_plan(
        repo_root=REPO_ROOT,
        models_root=models_root,
        output_dir=tmp_path / "w4_out",
        models=["deepseek_v41"],
        waves=[4],
        gpus="0",
    )
    w4_sft_cmd = next(j["command"] for j in w4_plan["jobs"] if j["kind"] == "sft_standalone")
    assert "--node_rank=" in w4_sft_cmd
    assert "--rdzv_backend=c10d" in w4_sft_cmd
    assert "--rdzv_endpoint=" in w4_sft_cmd

    tb_plan = rr.build_release_qualification_plan(
        repo_root=REPO_ROOT,
        models_root=models_root,
        output_dir=tmp_path / "tb_out",
        models=["glm5_tiny_tierb"],
        waves=[3],
        gpus="0",
    )
    tb_rl = next(j for j in tb_plan["jobs"] if j["kind"] == "rl_smoke")
    assert "trainer.nnodes=1" in tb_rl["command"]
    assert "trainer.n_gpus_per_node=8" in tb_rl["command"]
    assert "actor_rollout_ref.actor.veomni.fsdp_size=8" in tb_rl["command"]
    assert "actor_rollout_ref.actor.veomni.expert_parallel_size=8" in tb_rl["command"]
    rl_idx = tb_rl["command_argv"].index("entry.rl.main") + 1
    parsed_tb_rl = rl_main.build_parser().parse_args(tb_rl["command_argv"][rl_idx:])
    assert parsed_tb_rl.command == "launch"

    # 10. R2-P2-1: _select_stage_current_best never falls back to ineligible or |tier= records.
    assert rr._select_stage_current_best(
        [
            {"stage": "sft", "workload": "8gpu|fsdp=8|opt_step=true", "gate_eligible": False, "metrics": {"mfu_6n_2250": 25.0}},
            {"stage": "sft", "workload": "8gpu|fsdp=8|opt_step=true|tier=tierb_7l", "gate_eligible": True, "metrics": {"mfu_6n_2250": 22.0}},
        ],
        "sft",
    ) is None

    # 11. R3-P1-2 + R3-P0-6: Real qwen35/qwen38 files[*] checkpoint receipt passes and tampered sha256 fails.
    import hashlib as _hashlib

    real_ckpt_root = tmp_path / "real_files_ckpts"
    q35_real = real_ckpt_root / rr.RELEASE_MODELS_BY_ID["qwen35"].checkpoint_dir_names[0]
    q35_real.mkdir(parents=True)
    cfg_bytes = (json.dumps({"model_type": "qwen3_5_moe", "num_hidden_layers": 40}) + "\n").encode("utf-8")
    shard_bytes = b"real-qwen35-shard-bytes"
    (q35_real / "config.json").write_bytes(cfg_bytes)
    (q35_real / "model-00001-of-00001.safetensors").write_bytes(shard_bytes)
    (q35_real / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"w": "model-00001-of-00001.safetensors"}}) + "\n",
        encoding="utf-8",
    )
    q35_real_receipt = {
        "model": "Qwen/Qwen3.5-35B-A3B",
        "revision": rr.RELEASE_MODELS_BY_ID["qwen35"].checkpoint_revision,
        "ok": True,
        "local_root": str(q35_real.resolve()),
        "parameter_key_count": 1,
        "files": [
            {
                "path": "config.json",
                "size": len(cfg_bytes),
                "sha256": _hashlib.sha256(cfg_bytes).hexdigest(),
            },
            {
                "path": "model-00001-of-00001.safetensors",
                "size": len(shard_bytes),
                "sha256": _hashlib.sha256(shard_bytes).hexdigest(),
            },
        ],
    }
    (q35_real / "checkpoint_verified.json").write_text(
        json.dumps(q35_real_receipt) + "\n", encoding="utf-8"
    )
    inv_real = rr.scan_checkpoints(real_ckpt_root, models=["qwen35"])
    assert inv_real["qwen35"]["status"] == "PRESENT", inv_real["qwen35"]["verification_errors"]

    # Tampering a shard byte must fail files[*].sha256 check.
    (q35_real / "model-00001-of-00001.safetensors").write_bytes(b"TAMPERED-qwen35-bytes!!")
    inv_tampered = rr.scan_checkpoints(real_ckpt_root, models=["qwen35"])
    assert inv_tampered["qwen35"]["status"] == rr.STATUS_INVALID_CHECKPOINT
    assert any("sha256 mismatch" in e for e in inv_tampered["qwen35"]["verification_errors"])

    # 12. R3-P1-8: Wave 4 torchrun command double-quotes ${NODE_RANK}/${MASTER_ADDR} (never single-quoted).
    assert '"--node_rank=${NODE_RANK:' in w4_sft_cmd
    assert "'--node_rank=${NODE_RANK:" not in w4_sft_cmd
    assert '"--rdzv_endpoint=${MASTER_ADDR:' in w4_sft_cmd
    assert "'--rdzv_endpoint=${MASTER_ADDR:" not in w4_sft_cmd

    # 13. R3-P1-16: SFT evaluator reads producer's step_latencies_ms and rejects len < bench_iters.
    short_lat_sft = {
        "status": "ok",
        "completed": True,
        "expected_points": 1,
        "completed_points": 1,
        "degradations": [],
        "allocator_oom_retries": 0,
        "config": {
            "arm": "invariant_veomni",
            "world_size": 8,
            "fsdp_size": 8,
            "dataset_path": "./data/dapo17k",
            "random_weights": False,
            "include_optimizer_step": True,
            "bench_iters": 18,
            "peak_tflops": 2250.0,
        },
        "points": [
            {
                "status": "ok",
                "arm": "invariant_veomni",
                "world_size": 8,
                "fsdp_size": 8,
                "ep_size": 1,
                "seq_len": 4096,
                "tokens_per_gpu": 32768,
                "iters": 18,
                "step_latencies_ms": [950.0, 960.0],  # 2 < 18 planned bench_iters
                "mfu_effective_pct": 21.0,
                "step_ms": 955.0,
                "step_jitter_ratio": 1.01,
                "peak_mem_alloc_gib": 92.0,
                "peak_mem_reserved_gib": 115.0,
            }
        ],
    }
    res_short_lat = rr.evaluate_job_result(
        {**sft_job, "bench_iters": 18}, short_lat_sft, returncode=0
    )
    assert res_short_lat["status"] == rr.STATUS_FAIL
    assert any("latency series len=2 < planned bench_iters=18" in r for r in res_short_lat["reasons"])

    # 14. R3-P0-11 & R3-P0-9: Duplicate cell_id fails fast & never skews geomean;
    #     canary subprocess_returncode != 0 / timed_out=True fails synthesis.
    dup_runs = tmp_path / "dup_cell_runs"
    _make_complete_kbench_runs("deepseek_v41", dup_runs, kind="kernel_benchmark_fast", default_ratio=0.80)
    dup_sum = sorted(dup_runs.rglob("fast_l0_summary.json"))[0]
    dup_data = json.loads(dup_sum.read_text(encoding="utf-8"))
    dup_data["cells"].append(dict(dup_data["cells"][0], ratio=0.05))
    dup_sum.write_text(json.dumps(dup_data), encoding="utf-8")
    synth_dup = rr.synthesize_wave1_kernel_payload(fast_job, search_roots=[dup_runs], repo_root=REPO_ROOT)
    assert synth_dup is not None
    assert synth_dup["coverage_complete"] is False
    assert synth_dup["status"] == "fail"
    for gm in synth_dup["family_geomeans"].values():
        assert gm == pytest.approx(0.80, abs=1e-4)

    can_bad_runs = tmp_path / "canary_subproc_fail"
    _make_complete_kbench_runs("deepseek_v41", can_bad_runs, kind="kernel_benchmark_canary_plus1")
    first_can = sorted(can_bad_runs.rglob("canary_plus1_report.json"))[0]
    can_d = json.loads(first_can.read_text(encoding="utf-8"))
    can_d["subprocess_returncode"] = 1
    first_can.write_text(json.dumps(can_d), encoding="utf-8")
    synth_can_bad = rr.synthesize_wave1_kernel_payload(plus1_job, search_roots=[can_bad_runs], repo_root=REPO_ROOT)
    assert synth_can_bad is not None and synth_can_bad["status"] == "fail"


@pytest.mark.contract
def test_execute_local_plan_binds_cuda_visible_devices_and_rejects_oversubscribed_gpus(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """execute_local_plan sets CUDA_VISIBLE_DEVICES from assigned_gpus for non-campaign jobs and rejects gpus_required > len(assigned_gpus)."""
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    models_root = tmp_path / "models"
    _make_fake_checkpoints(models_root, ["qwen35"])
    out_dir = tmp_path / "out_gpu_bind"

    plan = rr.build_release_qualification_plan(
        repo_root=REPO_ROOT,
        models_root=models_root,
        output_dir=out_dir,
        models=["qwen35"],
        waves=[1, 2, 3],
        gpus="4,5,6,7",
    )
    assert plan["assigned_gpus"] == [4, 5, 6, 7]

    # Pick one pytest lifecycle job (1 GPU), one vLLM job (1 GPU), and one SFT job (8 GPUs > 4 assigned).
    by_id = {j["job_id"]: j for j in plan["jobs"]}
    selected_jobs = [
        by_id["w1_lifecycle_qwen35"],
        by_id["w2_vllm_qwen35"],
        by_id["w3_sft_qwen35"],
    ]
    sub_plan = {**plan, "jobs": selected_jobs}

    seen_calls: list[tuple[list[str], str | None]] = []

    def _capture_runner(argv: list[str], **kwargs: Any) -> Any:
        env = kwargs.get("env") or {}
        seen_calls.append((list(argv), env.get("CUDA_VISIBLE_DEVICES")))
        return SimpleNamespace(returncode=1, stdout="", stderr="stub")

    sc = rr.execute_local_plan(
        sub_plan, repo_root=REPO_ROOT, output_dir=out_dir, runner=_capture_runner
    )
    # Only the 1-GPU lifecycle and 1-GPU vLLM jobs launched; the 8-GPU SFT job was rejected pre-launch.
    assert len(seen_calls) == 2
    assert all(cvd == "4,5,6,7" for _, cvd in seen_calls)
    res_by_id = {r["job_id"]: r for r in sc["results"]}
    assert res_by_id["w3_sft_qwen35"]["status"] == rr.STATUS_FAIL
    assert any("insufficient authorized GPUs" in reason for reason in res_by_id["w3_sft_qwen35"]["reasons"])
