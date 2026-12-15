# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""Required-cell coverage: a family is complete only when every mode and shape has a valid ratio."""
from __future__ import annotations

import json
from pathlib import Path

from .contract import digest, matrix

_IGNORED = ("shape_supported", "probe_failed", "running")   # probes and unfinished runs are not results


def cell_key(case, candidate, baseline="liger_rms"):
    """Routed-MoE cells are distinct per routing distribution and SonicMoE variant; RMS keys keep their old identity."""
    return (case.get("instance"), case["mode"], case["phase"], case["length"], case["concurrency"], candidate,
            baseline, case.get("routing"), case.get("kv_length"))      # kv_length: attention decode only (None elsewhere)


def required_cells(family, model, *, tier="full", lengths=None, concurrencies=None, kv_lengths=None,
                   baselines=None):
    """Every cell of both phases. `tier` and the axis tuples are forwarded to `matrix`, which resolves an
    unset axis from the tier and the model; the coverage report below never passes a tier, so what a family
    is measured against stays the full matrix no matter which tier a run used."""
    cells = []
    for phase in ("prefill", "decode"):
        cells += list(matrix(family, phase=phase, model=model, tier=tier, lengths=lengths,
                             concurrencies=concurrencies, kv_lengths=kv_lengths, baselines=baselines))
    return cells


_ASIDE = ".aside-"   # campaign.move_aside renames a superseded cell dir to <cell_id>.aside-<stamp>-<status>


def scan_runs(root):
    """{cell key: result} from report.json + manifest.json pairs; done beats failed, newest wins ties.

    Superseded cell directories are skipped. Their report and manifest were written together, so the
    stale_manifest check below is self-referential there and never trips; combined with `rank`, a
    moved-aside `done` would outrank the live re-run's `failed` and the cell would be reported covered
    although it was never successfully measured. `campaign.aside_dirs` counts them separately.
    """
    found = {}
    root = Path(root)
    for report_path in sorted(root.rglob("report.json")):
        if any(_ASIDE in part for part in report_path.relative_to(root).parts):
            continue
        manifest_path = report_path.with_name("manifest.json")
        if not manifest_path.is_file():
            continue
        try:
            report, m = json.loads(report_path.read_text()), json.loads(manifest_path.read_text())
            key = cell_key(m["case"], m["arms"]["candidate"]["provider"], m["arms"]["baseline"]["provider"])
        except (ValueError, KeyError, OSError):
            continue
        if m.get("control", "none") != "none" or report.get("status") in _IGNORED:
            continue
        failure = (report.get("failures") or [{}])[0]
        if report.get("manifest_sha256") != digest(m):
            result = {"state": "failed", "status": "stale_manifest", "error": "report does not match manifest.json"}
        elif report.get("status") == "diagnostic_complete" and "ratio" in report:
            full = report.get("validation") == "full_output_round0"
            ratio = report["ratio"]
            result = {"state": "done" if full else "failed", "status": "diagnostic_complete" if full else "partial_validation",
                      "ratio": ratio["candidate_over_baseline"], "ci": ratio["confidence_95"],
                      "resolution": ratio["resolution"], "error": None if full else report.get("validation_reason")}
        else:
            result = {"state": "failed", "status": failure.get("status") or report.get("status"),
                      "error": failure.get("error") or report.get("error")}
        result.update(run=str(report_path.parent), mtime=report_path.stat().st_mtime)
        old = found.get(key)
        # A done result is never displaced by a failure; otherwise the newest run wins.
        rank = lambda r: (r["state"] == "done", r["mtime"])
        if old is None or rank(result) > rank(old):
            found[key] = result
    return found


def coverage(family, model, runs, **options):
    found = scan_runs(runs)
    rows = []
    for cell in required_cells(family, model, **options):
        if cell.get("support") == "not_applicable":     # covered by declaration: no run exists or is expected
            result = {"state": "not_applicable", "status": "not_applicable", "reason": cell["reason"]}
        else:
            result = found.get(cell_key(cell, cell["candidate"], cell["baseline"]), {"state": "missing", "status": "missing"})
        rows.append({k: cell.get(k) for k in ("cell_id", "instance", "mode", "phase", "length", "concurrency", "kv_length",
                                              "candidate", "baseline", "routing", "rows", "resource_review")} | result)
    counts = {s: sum(r["state"] == s for r in rows) for s in ("done", "failed", "missing", "not_applicable")}
    return {"family": family, "model": model, "required": len(rows), **counts,
            "complete": counts["done"] + counts["not_applicable"] == len(rows), "cells": rows}


def render(report):
    lines = []
    for r in report["cells"]:
        if r["state"] == "done":
            detail = f"{r['ratio']:.4f} [{r['ci'][0]:.4f}, {r['ci'][1]:.4f}] {r['resolution']}"
        elif r["state"] == "failed":
            detail = f"{r['status']}: {(r.get('error') or '')[:100]}"
        elif r["state"] == "not_applicable":
            detail = r["reason"]
        else:
            detail = ""
        flag = " resource_review" if r["resource_review"] else ""
        lines.append(f"{r['state'].upper():8s} {r['cell_id']}{flag}  {detail}".rstrip())
    lines.append(f"required={report['required']} done={report['done']} failed={report['failed']} "
                 f"missing={report['missing']} complete={report['complete']} not_applicable={report['not_applicable']}")
    return "\n".join(lines)
