# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""CPU unit tests for unified kernel scorecard and standalone vLLM benchmark CLI."""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from tools import bench_vllm_standalone as bench
from tools.kernel_benchmark import campaign, contract
from tools.kernel_benchmark.__main__ import main as kbench_main
from tools.kernel_benchmark.scorecard import collect_scorecard, parse_report_markdown, render_scorecard_markdown

REPO_ROOT = Path(__file__).resolve().parents[2]


def _sample_report_md(
    *,
    fam_name: str,
    family: str,
    model: str,
    done: int,
    failed: int,
    train_ratios: list[float],
    prefill_ratios: list[float],
    decode_ratios: list[float],
    failed_rows: int = 0,
) -> str:
    req = done + failed
    lines = [
        f"# Kernel benchmark report: {fam_name}",
        "",
        f"Family `{family}`, model `{model}`. Runs: `/tmp/runs`. Baseline: Test.",
        "",
        "## Coverage summary",
        "",
        f"- required cells: {req}; done: {done}; failed: {failed}; missing: 0; complete: {failed == 0}",
        "",
    ]

    def _add_section(mode: str, phase: str, ratios: list[float], n_fail: int = 0) -> None:
        if not ratios and not n_fail:
            return
        lines.extend([
            f"### {family} / {model} / instance `hidden` (test) / {mode} / {phase}",
            "",
            f"Candidate provider: `{model}_{family}`. Baseline: Test.",
            "",
            "| M | length | conc | candidate | cand us | base us | ratio | 95% CI | resolution | pairs | cand mem MiB | base mem MiB | mem ratio | fidelity mae/cos/max | validation | status |",
            "|" + "---|" * 16,
        ])
        for idx, r in enumerate(ratios):
            ci_lo = r - 0.005
            ci_hi = r + 0.005
            res = "candidate_faster" if ci_hi < 1.0 else ("candidate_slower" if ci_lo > 1.0 else "unresolved")
            lines.append(
                f"| {1024 * (idx + 1)} | {1024 if phase == 'prefill' else 512} | {1 if phase == 'prefill' else 8} | "
                f"`{model}_{family}` | 10.00 | {10.00 / r:.2f} | {r:.4f} | [{ci_lo:.4f}, {ci_hi:.4f}] | "
                f"{res} | 1 | 4.00 | 4.00 | 1.0000 | 0.000/1.000/0.000 | full_output_round0 | diagnostic_complete |"
            )
        for idx in range(n_fail):
            lines.append(
                f"| {2048 * (idx + 1)} | 2048 | 1 | `{model}_{family}` | - | - | - | - | - | - | - | - | - | - | - | failed |"
            )
        lines.append("")

    _add_section("F+B", "prefill", train_ratios, n_fail=failed_rows)
    _add_section("F_inference", "prefill", prefill_ratios)
    _add_section("F_inference", "decode", decode_ratios)
    return "\n".join(lines) + "\n"


def test_scorecard_parses_and_aggregates_cross_model_fast_reports(tmp_path: Path, capsys) -> None:
    root = tmp_path / "results"
    q35_text = _sample_report_md(
        fam_name="qwen35_attention",
        family="attention",
        model="qwen35",
        done=5,
        failed=1,
        train_ratios=[0.50, 0.80],          # geomean = sqrt(0.4) = 0.6325
        prefill_ratios=[1.00, 1.04],        # 1.04 > 1.03 hotspot; 1.00 <= 1.015
        decode_ratios=[0.90],               # <= 1.015
        failed_rows=1,
    )
    g4_text = _sample_report_md(
        fam_name="gemma4_moe",
        family="moe",
        model="gemma4",
        done=3,
        failed=0,
        train_ratios=[0.95],
        prefill_ratios=[0.98],
        decode_ratios=[1.018],              # ci_lo = 1.013 <= 1.015 -> counts as <=1.015 pass, not >1.03 hotspot
    )
    q38_text = _sample_report_md(
        fam_name="qwen38_moe_infer",
        family="moe",
        model="qwen38",
        done=2,
        failed=0,
        train_ratios=[],
        prefill_ratios=[0.85],
        decode_ratios=[1.05],               # > 1.03 hotspot, ci_lo = 1.045 > 1.015
    )

    for model, fam, content in (
        ("qwen35", "attention", q35_text),
        ("gemma4", "moe", g4_text),
        ("qwen38", "moe_infer", q38_text),
    ):
        p = root / f"{model}_fast" / fam / "report.md"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")

    parsed_q35 = parse_report_markdown(q35_text, model_hint="qwen35", family_hint="attention")
    assert parsed_q35["measured"] == 5
    assert parsed_q35["failed"] == 1
    assert parsed_q35["hotspot_103"] == 1
    assert parsed_q35["pass_1015"] == 4
    assert parsed_q35["train"]["geomean"] == pytest.approx(math.sqrt(0.50 * 0.80))
    assert parsed_q35["infer_prefill"]["min"] == pytest.approx(1.00)
    assert parsed_q35["infer_prefill"]["max"] == pytest.approx(1.04)
    assert parsed_q35["infer_decode"]["geomean"] == pytest.approx(0.90)

    data = collect_scorecard(root, tier="fast", models=("qwen35", "gemma4", "qwen38"))
    assert len(data["rows"]) == 3
    tot = data["total"]
    assert tot["measured"] == 10
    assert tot["pass_1015"] == 8
    assert tot["hotspot_103"] == 2
    assert tot["failed"] == 1

    out_md = tmp_path / "scorecard.md"
    kbench_main([
        "scorecard",
        "--tier", "fast",
        "--models", "qwen35,gemma4,qwen38",
        "--results-root", str(root),
        "--output", str(out_md),
    ])
    captured = capsys.readouterr().out
    assert out_md.is_file()
    md_text = out_md.read_text(encoding="utf-8")
    assert md_text == captured
    assert "qwen35_attention" in md_text
    assert "gemma4_moe" in md_text
    assert "qwen38_moe_infer" in md_text
    assert "8/10 (80.0%)" in md_text
    assert "| **ALL** | **TOTAL** | **10** |" in md_text

    # Missing results root still returns cleanly with zero crash.
    empty_md = render_scorecard_markdown(
        collect_scorecard(tmp_path / "does_not_exist", tier="fast", models=("qwen35",))
    )
    assert "_no report.md found_" in empty_md

    # Decomposed memory + tail series bullets in Coverage summary aggregate into Mem OK & Tail Mem columns.
    mem_md = _sample_report_md(
        fam_name="gemma4_gated_gelu",
        family="gated_gelu",
        model="gemma4",
        done=3,
        failed=0,
        train_ratios=[0.70, 0.72],
        prefill_ratios=[0.65],
        decode_ratios=[],
    ).replace(
        "## Coverage summary\n\n- required cells: 3; done: 3; failed: 0; missing: 0; complete: True",
        "## Coverage summary\n\n- required cells: 3; done: 3; failed: 0; missing: 0; complete: True\n"
        "- peak memory acceptable (saved <= 1.015/+4 MiB, transient <= 1.05/+64 MiB or <= 1 GiB const-chunk, tail max_M <= 1.05): 3/3 (100.00%); strict (<= 1.00): 2/3 (66.67%)\n"
        "- peak memory breakdown: saved_state 3/3 (100.00%); transient 3/3 (100.00%); tail max_M series 2/2 (100.00%); legacy active<=1.015: 2/3 (66.67%)",
    )
    parsed_mem = parse_report_markdown(mem_md, model_hint="gemma4", family_hint="gated_gelu")
    assert parsed_mem["mem_ok"] == 3 and parsed_mem["mem_total"] == 3
    assert parsed_mem["tail_mem_ok"] == 2 and parsed_mem["tail_mem_total"] == 2
    mem_root = tmp_path / "mem_results"
    (mem_root / "gemma4_fast" / "gated_gelu").mkdir(parents=True)
    (mem_root / "gemma4_fast" / "gated_gelu" / "report.md").write_text(mem_md, encoding="utf-8")
    mem_sc = render_scorecard_markdown(collect_scorecard(mem_root, tier="fast", models=("gemma4",)))
    assert "| Mem OK | Tail Mem | Failed |" in mem_sc
    assert "| 3/3 (100.0%) | 2/2 | 0 |" in mem_sc


def test_fast_concurrencies_512_uniform_across_all_7_models() -> None:
    expected_16 = (1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256, 320, 384, 512)
    assert contract.CONCURRENCIES == expected_16
    assert contract.FAST_CONCURRENCIES == expected_16
    assert set(contract.FAST_CONCURRENCIES) <= set(contract.CONCURRENCIES)
    for name in ("qwen35", "gemma4", "qwen38", "qwen4_35b", "glm5", "inkling2", "deepseek_v41"):
        cfg = campaign.load_config(REPO_ROOT / "tools/kernel_benchmark/campaigns" / f"{name}.toml", tier="fast")
        full_cfg = campaign.load_config(REPO_ROOT / "tools/kernel_benchmark/campaigns" / f"{name}.toml", tier="full")
        for f_fast, f_full in zip(cfg["families"], full_cfg["families"], strict=True):
            if not f_fast["enabled"]:
                continue
            fast_decode = [
                c["concurrency"]
                for c in campaign.select_cells(f_fast)
                if c["phase"] == "decode" and c.get("support") != "not_applicable"
            ]
            if fast_decode:
                assert set(fast_decode) == set(contract.FAST_CONCURRENCIES), f"{name}/{f_fast['name']}"
            fast_ids = {c["cell_id"] for c in campaign.select_cells(f_fast)}
            full_ids = {c["cell_id"] for c in campaign.select_cells(f_full)}
            assert fast_ids <= full_ids, f"{name}/{f_fast['name']}"


@pytest.mark.parametrize("model_profile", ["qwen35", "gemma4", "qwen38"])
def test_bench_vllm_standalone_arm_both_suite_long32k_dry_run_json(
    model_profile: str, capsys: pytest.CaptureFixture[str]
) -> None:
    gpus = "6,7" if model_profile != "qwen38" else "0,1,2,3,4,5,6,7"
    capsys.readouterr()
    rc = bench.main(
        [
            "--model-profile",
            model_profile,
            "--arm",
            "both",
            "--suite",
            "long32k",
            "--gpus",
            gpus,
            "--check-zero-ulp",
            "--dry-run",
            "--json",
        ]
    )
    captured = capsys.readouterr()
    assert rc == 0, f"failed for {model_profile}:\n{captured.err}\n{captured.out}"
    payload = json.loads(captured.out)
    assert payload["status"] == "dry_run_ok"
    assert payload["dry_run"] is True
    assert payload["arm"] == "both"
    assert payload["arms"] == ["stock", "invariant"]
    assert payload["suite"] == "long32k"
    assert payload["model_profile"] == model_profile
    assert payload["execution_mode"] == "parallel"
    expected_shapes = [
        ("bs96_p256_g256", 96, 256, 256, 4096),
        ("bs64_p512_g4096", 64, 512, 4096, 8192),
        ("bs32_p512_g16384", 32, 512, 16384, 20480),
        ("bs16_p512_g32768", 16, 512, 32768, 36864),
    ]
    assert len(payload["cases"]) == 4
    for entry, (cid, bs, p, g, mml) in zip(payload["cases"], expected_shapes, strict=True):
        assert entry["case_id"] == cid
        assert (entry["batch_size"], entry["prompt_len"], entry["gen_len"], entry["max_model_len"]) == (bs, p, g, mml)
        stock_cfg = entry["arms"]["stock"]
        inv_cfg = entry["arms"]["invariant"]
        assert stock_cfg["runtime_env"] == {"VLLM_BATCH_INVARIANT": "0", "VLLM_PLUGINS": ""}
        assert stock_cfg["workloads"]["zero_ulp_parity"]["enabled"] is False
        assert inv_cfg["runtime_env"]["VLLM_BATCH_INVARIANT"] == "1"
        assert inv_cfg["workloads"]["zero_ulp_parity"]["enabled"] is True
        assert inv_cfg["engine_kwargs"]["max_model_len"] == mml
    assert "| Case | Shape (B/P/G) | Stock wall_s | Inv wall_s |" in payload["comparison_table_md"]


def test_bench_vllm_standalone_parallel_mock_and_gpu_validation(monkeypatch, capsys) -> None:
    parser = bench.build_parser()
    # Invalid GPU count for qwen38 TP=4 fails closed.
    bad_args = parser.parse_args(["--model-profile", "qwen38", "--arm", "both", "--gpus", "6,7", "--dry-run"])
    with pytest.raises(ValueError, match="tensor_parallel_size=4"):
        bench.build_benchmark_plan(bad_args)

    # Single GPU gives sequential mode; 2 GPUs gives parallel mode for TP=1.
    seq_args = parser.parse_args(["--model-profile", "qwen35", "--arm", "both", "--suite", "quick", "--gpus", "6", "--dry-run"])
    seq_plan = bench.build_benchmark_plan(seq_args)
    assert seq_plan["execution_mode"] == "sequential"
    assert seq_plan["gpu_assignments"] == {"stock": "6", "invariant": "6"}
    assert len(seq_plan["cases"]) == 2

    # Mocked parallel execution for --arm both --suite quick --gpus 6,7.
    calls = []

    def fake_sub(args, *, arm_label, case, cuda_visible_devices, check_zero_ulp):
        calls.append((arm_label, case["case_id"], cuda_visible_devices, check_zero_ulp))
        is_inv = arm_label == "invariant"
        wall = 10.5 if (is_inv and case["gen_len"] == 256) else (10.0 if not is_inv and case["gen_len"] == 256 else 42.0 if is_inv else 40.0)
        tok_s = (case["batch_size"] * case["gen_len"]) / wall
        rep = {
            "schema_version": 1,
            "status": "ok",
            "arm": arm_label,
            "steady_state": {"median_s": wall, "gen_tok_per_s": round(tok_s, 1)},
            "ragged_mixed": {"median_s": wall * 0.9, "gen_tok_per_s": round(tok_s * 1.1, 1)},
        }
        if check_zero_ulp:
            rep["zero_ulp_parity"] = {"passed": True, "token_id_mismatches": 0, "logprob_bit_mismatches": 0, "tokens_checked": 128}
        return rep

    monkeypatch.setattr(bench, "_run_arm_case_subprocess", fake_sub)
    rc = bench.main(["--model-profile", "qwen35", "--arm", "both", "--suite", "quick", "--gpus", "6,7", "--check-zero-ulp"])
    assert rc == 0
    out = capsys.readouterr().out
    assert ("stock", "bs96_p256_g256", "6", False) in calls
    assert ("invariant", "bs96_p256_g256", "7", True) in calls
    assert "| `bs96_p256_g256` | `96/256/256` | 10.000 | 10.500 |" in out
    assert "+5.00%" in out
    assert "| PASS |" in out


def test_scorecard_parses_both_legacy_nested_paren_and_decomposed_memory_bullets() -> None:
    legacy_md = "\n".join(
        [
            "# Kernel benchmark report: qwen35_rms_norm",
            "",
            "## Coverage summary",
            "",
            "- required cells: 10; done: 10; failed: 0; missing: 0",
            "- peak memory acceptable (ratio <= 1.015 or (base < 4 MiB and delta <= +4 MiB)): 9/10 (90.00%); strict (<= 1.00): 8/10 (80.00%)",
        ]
    )
    parsed_legacy = parse_report_markdown(legacy_md, model_hint="qwen35", family_hint="rms_norm")
    assert parsed_legacy["mem_ok"] == 9
    assert parsed_legacy["mem_total"] == 10

    decomposed_md = "\n".join(
        [
            "# Kernel benchmark report: qwen35_attention",
            "",
            "## Coverage summary",
            "",
            "- required cells: 12; done: 12; failed: 0; missing: 0",
            "- peak memory acceptable (saved <= 1.015/+4 MiB, transient <= 1.05/+64 MiB or <= 1 GiB const-chunk, tail max_M <= 1.05): 11/12 (91.67%); strict (<= 1.00): 10/12 (83.33%)",
            "- peak memory breakdown: saved_state 12/12 (100.00%); transient 11/12 (91.67%); tail max_M series 3/3 (100.00%); legacy active<=1.015: 9/12 (75.00%)",
        ]
    )
    parsed_decomposed = parse_report_markdown(decomposed_md, model_hint="qwen35", family_hint="attention")
    assert parsed_decomposed["mem_ok"] == 11
    assert parsed_decomposed["mem_total"] == 12
    assert parsed_decomposed["tail_mem_ok"] == 3
    assert parsed_decomposed["tail_mem_total"] == 3
