# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""python -m tools.kernel_benchmark: template, validate, matrix, probe, run, campaign."""
import argparse
import json
from pathlib import Path
import sys

from . import registry
from .contract import (MODES, TIERS, matrix, resource_estimate, validate_manifest, write_json)

# Every family/model the CLI can plan, template or generate, derived from the registry: adding an entry there
# (and a campaigns/<model>.toml) is the whole cost of a new model.
PLANNABLE = registry.FAMILIES
GENERATABLE = tuple(dict.fromkeys(f for f, _ in sorted(registry.GENERATES)))
MODELS = tuple(dict.fromkeys(m for _, m in registry.ENTRIES))
INSTANCES = tuple(dict.fromkeys(n for e in registry.ENTRIES.values() for n in registry.shapes(e)))


def skeleton(case, providers):
    """The protocol half of a manifest: one pinned arm per provider, and the measurement/fidelity defaults."""
    return {"schema_version": 1, "comparison": "same_runtime", "seed": 3511,
            "case": case,
            "arms": {arm: {"python": sys.executable, "provider": provider,
                           "revision": "REPLACE_WITH_IMMUTABLE_SOURCE_REVISION",
                           "files": {f"/REPLACE/{provider}.py": "0" * 64}}
                     for arm, provider in zip(("candidate", "baseline"), providers)},
            "measurement": {"cache_policy": "cold_l2", "rounds": 6, "samples": 31, "warmup": 7,
                            "invocations_per_sample": "auto", "target_sample_ms": 10.0,
                            "timeout_s": 600, "bootstrap_draws": 5000, "cv_limit": 0.05,
                            "drift_limit": 0.05, "l2_bytes": 0, "flush_bytes": 0},
            "fidelity": {"mae": 0.001, "cosine": 0.9999},
            "workspace_limit_bytes": 8 << 30, "max_output_bytes": 128 << 20}


def template(family, *, model="qwen35", mode="F_inference", instance="hidden"):
    """Pilot manifest of one (family, model); `instance` falls back to the family's first instance.

    Unlike `matrix()`, the default model here is explicit (`qwen35`): a template is written by hand, so it names
    the model it is for rather than taking the family's default entry.
    """
    e = registry.entry(family, model)
    build = registry.hook(e, "template")
    if build is None:
        raise ValueError(f"no template hook registered for {family}/{model}")
    return build(model=e["model"], mode=mode, instance=instance if instance in registry.shapes(e) else None)


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    make = commands.add_parser("template", help="write a small pilot manifest; replace pins before use")
    make.add_argument("--family", choices=PLANNABLE, default="rms_norm")
    make.add_argument("--model", choices=MODELS, default="qwen35")
    make.add_argument("--mode", choices=MODES, default="F_inference")
    make.add_argument("--instance", choices=INSTANCES, default="hidden",
                      help="instance of the family (default = the family's first instance when it has no `hidden`)")
    make.add_argument("--output", required=True)
    grid = commands.add_parser("matrix", help="CPU planning only; never executes a matrix")
    grid.add_argument("--family", choices=PLANNABLE, required=True)
    grid.add_argument("--model", choices=MODELS, default=None,
                      help="default: the family's declared default entry (registry.ENTRIES)")
    grid.add_argument("--mode", choices=MODES)
    grid.add_argument("--phase", choices=("prefill", "decode", "all"), required=True)
    grid.add_argument("--window", type=int, default=1024)
    grid.add_argument("--output", required=True)
    grid.add_argument("--lengths", type=int, nargs="+")
    grid.add_argument("--concurrencies", type=int, nargs="+")
    grid.add_argument("--kv-lengths", type=int, nargs="+",
                      help="attention decode KV lengths (default: the model's own axis, registry.AXES)")
    grid.add_argument("--tier", choices=TIERS, default="full",
                      help="full = the whole axis, the only tier a result may be cited at; fast = single-process "
                           "L0 sweep subset for the development loop (a subset of full)")
    cov = commands.add_parser("coverage", help="required cells vs run directories; non-zero unless all done")
    cov.add_argument("--family", choices=GENERATABLE, required=True)
    cov.add_argument("--model", choices=MODELS, required=True)
    cov.add_argument("--runs", required=True, help="directory scanned recursively for report.json + manifest.json")
    cov.add_argument("--output", help="optional JSON copy of the coverage report")
    camp = commands.add_parser("campaign", help="one-command resumable campaign from a TOML config (see runbook)")
    camp.add_argument("--config", required=True)
    camp.add_argument("--family", help="family name in the config (default: every enabled family)")
    camp.add_argument("--gpus", help="comma-separated GPU indices (default: all idle GPUs)")
    camp.add_argument("--dry-run", action="store_true", help="env check and plan only; writes nothing")
    camp.add_argument("--controls-only", action="store_true", help="run the controls and their gate, then stop")
    camp.add_argument("--report-only", action="store_true", help="regenerate the markdown report from existing runs")
    camp.add_argument("--report-output", help="report path (default: <results_dir>/report.md)")
    camp.add_argument("--accept-pin-changes", action="store_true",
                      help="overwrite manifests whose source pins changed (their completed runs become stale)")
    camp.add_argument("--tier", choices=TIERS, default=None,
                      help="override family tier across selected families (fast = representative subset + fast mode; full = full matrix; isolates output dirs when differing from config tier)")
    camp.add_argument("--phase", choices=("prefill", "decode"), default=None,
                      help="restrict campaign execution to one phase (e.g. decode for incremental concurrency expansion) "
                           "without isolating/clobbering existing runs-dir")
    camp.add_argument("--concurrencies", type=int, nargs="+", default=None,
                      help="override decode concurrencies for incremental runs (e.g. --phase decode --concurrencies 320 384 512)")
    camp.add_argument("--runs-dir", default=None,
                      help="override campaign runs root directory (rebases per-family runs_dir subdirs)")
    camp.add_argument("--manifests-dir", default=None,
                      help="override campaign manifests root directory (rebases per-family manifests_dir subdirs)")
    camp.add_argument("--results-dir", default=None,
                      help="override campaign results root directory (rebases per-family results_dir subdirs)")
    camp.add_argument("--kbench-root", default=None,
                      help="override ${KBENCH_ROOT} root across campaign TOML paths "
                           "(defaults to $KBENCH_ROOT or ~/.cache/invariant_kernel/kbench)")
    camp.add_argument("--venv", default=None,
                      help="override the unified runtime virtualenv path (e.g. .venv or ${KBENCH_ROOT}/rl_v35; "
                           "defaults to $KBENCH_VENV)")
    camp.add_argument("--python", default=None,
                      help="override the unified runtime python interpreter path (or 'auto' for current interpreter; "
                           "defaults to $KBENCH_PYTHON or $KBENCH_VENV/bin/python)")
    camp.add_argument("--fast-adaptive-rounds", type=int, default=None,
                      help="override fast_adaptive_rounds for tier='fast' cells (>=1; default 1 round in fast-probe)")
    camp.add_argument("--fast-adaptive-ci-width", type=float, default=None,
                      help="override fast_adaptive_ci_width early-stop threshold for tier='fast' cells (>0)")
    camp.add_argument("--fast-max-rounds", type=int, default=None,
                      help="override fast_max_rounds cap for tier='fast' cells and controls (>=4)")
    camp.add_argument("--no-fast-adaptive", action="store_true",
                      help="disable fast-tier adaptive round early stopping")
    camp.add_argument("--canary-plus1", action="store_true",
                      help="run lightweight +1 cliff canary pairs (prefill 1025/8193/16385 + decode B=8 KV=8193, "
                           "B=16 KV=8193, B=2 KV=35841) in isolated *_canary_plus1 dirs with t(L+1)/t(L) threshold")
    camp.add_argument("--canary-threshold", type=float, default=1.25,
                      help="maximum allowed t(L+1)/t(L) latency ratio for --canary-plus1 (default: 1.25)")
    cprobe = commands.add_parser("canary-plus1-probe",
                                 help="internal GPU worker: time +1 cliff canary pairs from a JSON spec")
    cprobe.add_argument("--spec", required=True)
    cprobe.add_argument("--output", required=True)
    fprobe = commands.add_parser("fast-probe",
                                 help="internal GPU worker: single-process-per-family L0 sweep for tier='fast'")
    fprobe.add_argument("--spec", required=True)
    fprobe.add_argument("--output", required=True)
    sc = commands.add_parser("scorecard", help="aggregate per-family report.md files into one cross-model Markdown table")
    sc.add_argument("--tier", choices=TIERS, default="fast",
                    help="campaign tier directory suffix to aggregate (fast -> <model>_fast, full -> <model>)")
    sc.add_argument("--models", default="qwen35,gemma4,qwen38",
                    help="comma-separated models to include (default: qwen35,gemma4,qwen38)")
    sc.add_argument("--results-root", default="results/kernel_benchmark",
                    help="root directory containing <model>_fast/<family>/report.md (default: results/kernel_benchmark)")
    sc.add_argument("--output", default=None,
                    help="optional Markdown output path (always prints table to stdout)")
    gen = commands.add_parser("manifests", help="write one manifest per required cell (CPU only)")
    gen.add_argument("--family", choices=GENERATABLE, required=True)
    gen.add_argument("--model", choices=MODELS, required=True)
    gen.add_argument("--python", required=True, help="interpreter used by both arms (same_runtime)")
    gen.add_argument("--site-packages", help="default: derived from --python")
    gen.add_argument("--artifact-dir", required=True, help="absolute local-disk directory for round-0 outputs")
    gen.add_argument("--output-dir", required=True)
    gen.add_argument("--revision", help="default: git HEAD (+dirty-worktree)")
    gen.add_argument("--tier", choices=TIERS, default="full",
                     help="which axis to write manifests for; `fast` writes the representative subset only")
    gen.add_argument("--controls", action="store_true", help="also write aa / known_2x harness controls")
    for command in ("validate", "probe", "run"):
        sub = commands.add_parser(command)
        sub.add_argument("--manifest", required=True)
        if command != "validate":
            sub.add_argument("--output", required=True, help="new directory; existing directories are rejected")
        if command == "run":
            sub.add_argument("--adaptive-rounds", type=int, default=None,
                             help="early-stop round count (>=3) when ratio is clearly outside --adaptive-band and clean")
            sub.add_argument("--adaptive-band", type=float, nargs=2, default=(0.97, 1.03), metavar=("LO", "HI"),
                             help="unresolved ratio band requiring full rounds (default: 0.97 1.03)")
            sub.add_argument("--adaptive-ci-width", type=float, default=None,
                             help="early-stop when clean 95%% CI width (hi - lo) <= threshold at >=4 pairs")
            sub.add_argument("--max-rounds", type=int, default=None,
                             help="cap executed process pairs (>=4) without changing manifest.json rounds")
            sub.add_argument("--inline-calibrate", action="store_true",
                             help="fold auto-K pilot calibration into Round 0 (removes 2 calibration subprocesses)")
            sub.add_argument("--stream-fidelity", action="store_true",
                             help="stream Round-0 baseline fidelity against Arm 0 artifact (skips baseline .pt write and --compare subprocess)")
            sub.add_argument("--quack-cell-cache", action="store_true",
                             help="populate per-arm cell-scoped QuACK autotune cache on Round 0 and reuse across Rounds 1..N")
            sub.add_argument("--fast-source-check", action="store_true",
                             help="full SHA-256 of non-pinned imported_sources on Round 0 only; verify stat(size, mtime_ns) + pinned SHA-256 on Rounds 1..N")
    return p


def main(argv=None):
    a = build_parser().parse_args(argv)
    if a.command == "template":
        write_json(a.output, template(a.family, model=a.model, mode=a.mode, instance=a.instance))
    elif a.command == "matrix":
        options = {k: getattr(a, k) for k in ("lengths", "concurrencies", "kv_lengths") if getattr(a, k) is not None}
        phases = ("prefill", "decode") if a.phase == "all" else (a.phase,)
        cells = [c for phase in phases for c in matrix(a.family, phase=phase, window=a.window, tier=a.tier,
                                                       model=a.model, mode=a.mode, **options)]
        write_json(a.output, {"schema_version": 1, "status": "plan_only", "tier": a.tier, "cell_count": len(cells),
                              "shape_assumption": registry.entry(a.family, a.model)["shape_note"],
                              "not_applicable": sum(c.get("support") == "not_applicable" for c in cells),
                              "cells": [{**c, "resources": resource_estimate(c)} for c in cells]})
    elif a.command == "campaign":
        from .campaign import CampaignError, campaign_main
        try:
            code = campaign_main(a)
        except CampaignError as exc:
            print(f"campaign: {exc}", file=sys.stderr)
            code = 2
        raise SystemExit(code)
    elif a.command == "canary-plus1-probe":
        from .campaign import run_canary_plus1_probe
        verdict = run_canary_plus1_probe(a.spec, a.output)
        print(json.dumps({k: verdict[k] for k in ("passed", "checked", "failed_pairs", "max_ratio", "threshold")}, indent=2))
        if not verdict["passed"]:
            raise SystemExit(1)
    elif a.command == "fast-probe":
        from .campaign import run_fast_probe
        summary = run_fast_probe(a.spec, a.output)
        print(json.dumps({k: summary[k] for k in ("passed", "total_cells", "done_cells", "failed_cells")}, indent=2))
        if not summary["passed"]:
            raise SystemExit(1)
    elif a.command == "scorecard":
        from .scorecard import run_scorecard
        _data, md = run_scorecard(
            tier=a.tier,
            models=a.models,
            output=a.output,
            results_root=a.results_root,
        )
        print(md, end="")
    elif a.command == "coverage":
        from .coverage import coverage, render
        report = coverage(a.family, a.model, a.runs)
        print(render(report))
        if a.output:
            write_json(a.output, report)
        if not report["complete"]:
            raise SystemExit(1)
    elif a.command == "manifests":
        from .manifests import generate
        index = generate(a.family, a.model, a.output_dir, python=a.python, artifact_dir=a.artifact_dir,
                         site=a.site_packages, revision=a.revision, controls=a.controls, tier=a.tier)
        print(f"wrote {len(index)} manifests to {a.output_dir}; index.json and queue.txt alongside")
        for note, key in (("resource_review", "resource_review"), ("partial_validation_expected", "partial_validation_expected")):
            names = [i["cell_id"] for i in index if i.get(key)]
            print(f"{note}: {len(names)} cells" + (f" ({', '.join(names[:5])}{' ...' if len(names) > 5 else ''})" if names else ""))
    else:
        m = validate_manifest(json.loads(Path(a.manifest).read_text()))
        if a.command == "validate":
            print("Manifest structure valid; runtime/source/shape support not checked.")
        else:
            from .runner import run
            adaptive_kw = {}
            if a.command == "run":
                adaptive_kw = {
                    "adaptive_rounds": getattr(a, "adaptive_rounds", None),
                    "adaptive_band": tuple(getattr(a, "adaptive_band", (0.97, 1.03))),
                    "adaptive_ci_width": getattr(a, "adaptive_ci_width", None),
                    "max_rounds": getattr(a, "max_rounds", None),
                    "inline_calibrate": bool(getattr(a, "inline_calibrate", False)),
                    "stream_fidelity": bool(getattr(a, "stream_fidelity", False)),
                    "quack_cell_cache": bool(getattr(a, "quack_cell_cache", False)),
                    "fast_source_check": bool(getattr(a, "fast_source_check", False)),
                }
            report = run(m, a.output, probe=a.command == "probe", **adaptive_kw)
            print(json.dumps({k: report[k] for k in ("status", "main_table_eligible")}, indent=2))
            if report["status"] not in ("shape_supported", "diagnostic_complete"):
                raise SystemExit(1)


if __name__ == "__main__":
    main()
