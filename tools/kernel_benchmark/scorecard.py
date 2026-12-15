# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""Cross-model Markdown scorecard aggregating kernel benchmark ``report.md`` files."""
from __future__ import annotations

import math
from pathlib import Path
import re

from .contract import MODES, TIERS

DEFAULT_MODELS: tuple[str, ...] = ("qwen35", "gemma4", "qwen38")
DEFAULT_RESULTS_ROOT = Path("results/kernel_benchmark")

_REPORT_TITLE_RE = re.compile(r"^#\s+Kernel benchmark report:\s*(.+?)\s*$")
_COVERAGE_COUNTS_RE = re.compile(
    r"required cells:\s*(\d+);\s*done:\s*(\d+);\s*failed:\s*(\d+);\s*missing:\s*(\d+)"
)
_MEM_PASS_RE = re.compile(r"^- peak memory acceptable \([^:]*\):\s*(\d+)/(\d+)\s*\(")
_TAIL_MEM_RE = re.compile(r"tail max_M series\s*(\d+)/(\d+)\s*\(")
_CI_RE = re.compile(
    r"^\[\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*,\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*\]$"
)
_VALID_MODES = frozenset(MODES)
_VALID_PHASES = frozenset({"prefill", "decode"})
_TRAIN_MODES = frozenset({"F_training", "B", "F+B"})


def _parse_float(raw: str) -> float | None:
    text = raw.strip()
    if not text or text == "-":
        return None
    try:
        val = float(text)
    except ValueError:
        return None
    return val if math.isfinite(val) and val > 0 else None


def _parse_ci_lo(raw: str) -> float | None:
    m = _CI_RE.match(raw.strip())
    if not m:
        return None
    val = float(m.group(1))
    return val if math.isfinite(val) else None


def _parse_section_regime(heading: str) -> str | None:
    """Classify a ``### ...`` section heading into ``train``, ``infer_prefill``, or ``infer_decode``."""
    parts = [p.strip().strip("`") for p in heading.lstrip("#").strip().split(" / ")]
    mode = next((p for p in parts if p in _VALID_MODES), None)
    phase = next((p for p in parts if p in _VALID_PHASES), None)
    if mode is None:
        return None
    if mode in _TRAIN_MODES:
        return "train"
    if mode == "F_inference":
        if phase == "decode":
            return "infer_decode"
        return "infer_prefill"
    return None


def _ratio_stats(ratios: list[float]) -> dict[str, float | int] | None:
    if not ratios:
        return None
    geomean = math.exp(sum(math.log(r) for r in ratios) / len(ratios))
    return {
        "count": len(ratios),
        "min": min(ratios),
        "geomean": geomean,
        "max": max(ratios),
    }


def _regime_summary(
    train_r: list[float],
    prefill_r: list[float],
    decode_r: list[float],
) -> dict[str, dict[str, float | int] | None]:
    return {
        "train": _ratio_stats(train_r),
        "infer_prefill": _ratio_stats(prefill_r),
        "infer_decode": _ratio_stats(decode_r),
        "infer": _ratio_stats(prefill_r + decode_r),
    }


def _fmt_stats(stats: dict[str, float | int] | None) -> str:
    if stats is None:
        return "-"
    return f"{stats['min']:.3f} / {stats['geomean']:.3f} / {stats['max']:.3f}"


def parse_report_markdown(
    text: str,
    *,
    model_hint: str = "",
    family_hint: str = "",
) -> dict:
    """Parse one family ``report.md`` produced by ``campaign.render_report``."""
    family_name = family_hint
    summary_failed: int | None = None
    mem_ok = 0
    mem_total = 0
    tail_mem_ok = 0
    tail_mem_total = 0
    in_coverage = False
    current_regime: str | None = None

    by_regime: dict[str, list[float]] = {
        "train": [],
        "infer_prefill": [],
        "infer_decode": [],
    }
    all_ratios: list[float] = []
    pass_1015 = 0
    hotspot_103 = 0
    row_failed = 0

    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue

        title_m = _REPORT_TITLE_RE.match(stripped)
        if title_m:
            family_name = title_m.group(1).strip()
            continue

        if stripped.startswith("### "):
            in_coverage = False
            current_regime = _parse_section_regime(stripped)
            continue

        if stripped.startswith("## "):
            in_coverage = stripped == "## Coverage summary"
            current_regime = None
            continue

        if in_coverage:
            cov_m = _COVERAGE_COUNTS_RE.search(stripped)
            if cov_m:
                summary_failed = int(cov_m.group(3))
            mem_m = _MEM_PASS_RE.match(stripped)
            if mem_m:
                mem_ok = int(mem_m.group(1))
                mem_total = int(mem_m.group(2))
            tail_m = _TAIL_MEM_RE.search(stripped)
            if tail_m:
                tail_mem_ok = int(tail_m.group(1))
                tail_mem_total = int(tail_m.group(2))
            continue

        if current_regime is None or not stripped.startswith("|"):
            continue

        cells = [c.strip() for c in stripped.strip("|").split("|")]
        if len(cells) < 8:
            continue
        # Skip markdown table header (`| M | ...`) and separator (`|---|...`).
        if cells[0] == "M" or all(set(c) <= {"-", ":"} for c in cells if c):
            continue

        ratio = _parse_float(cells[6])
        ci_lo = _parse_ci_lo(cells[7])
        status = cells[-1]
        validation = cells[-2] if len(cells) >= 16 else ""

        is_complete = (
            ratio is not None
            and status.startswith("diagnostic_complete")
            and validation != "partial_validation"
        )
        if not is_complete:
            row_failed += 1
            continue

        all_ratios.append(ratio)
        by_regime[current_regime].append(ratio)
        if ratio <= 1.015 or (ci_lo is not None and ci_lo <= 1.015):
            pass_1015 += 1
        if ratio > 1.03:
            hotspot_103 += 1

    failed_count = max(summary_failed, row_failed) if summary_failed is not None else row_failed
    infer_ratios = by_regime["infer_prefill"] + by_regime["infer_decode"]
    return {
        "model": model_hint,
        "family": family_name or family_hint,
        "measured": len(all_ratios),
        "pass_1015": pass_1015,
        "pass_rate_pct": (100.0 * pass_1015 / len(all_ratios)) if all_ratios else 0.0,
        "hotspot_103": hotspot_103,
        "mem_ok": mem_ok,
        "mem_total": mem_total,
        "mem_pass_rate_pct": (100.0 * mem_ok / mem_total) if mem_total else 0.0,
        "tail_mem_ok": tail_mem_ok,
        "tail_mem_total": tail_mem_total,
        "failed": failed_count,
        "train_ratios": by_regime["train"],
        "infer_prefill_ratios": by_regime["infer_prefill"],
        "infer_decode_ratios": by_regime["infer_decode"],
        "infer_ratios": infer_ratios,
        "all_ratios": all_ratios,
        **_regime_summary(by_regime["train"], by_regime["infer_prefill"], by_regime["infer_decode"]),
    }


def _tier_model_dir(results_root: Path, model: str, tier: str) -> Path:
    if tier == "fast":
        return results_root / f"{model}_fast"
    if tier == "full":
        return results_root / model
    raise ValueError(f"unknown tier {tier!r} (expected one of {TIERS})")


def collect_scorecard(
    results_root: str | Path = DEFAULT_RESULTS_ROOT,
    *,
    tier: str = "fast",
    models: tuple[str, ...] | list[str] = DEFAULT_MODELS,
) -> dict:
    """Aggregate ``<results_root>/<model>[_fast]/*/report.md`` across models."""
    if tier not in TIERS:
        raise ValueError(f"unknown tier {tier!r} (expected one of {TIERS})")
    unique_models = tuple(dict.fromkeys(models))
    root = Path(results_root)
    rows: list[dict] = []
    missing_dirs: list[str] = []

    for model in unique_models:
        model_dir = _tier_model_dir(root, model, tier)
        if not model_dir.is_dir():
            missing_dirs.append(str(model_dir))
            continue
        report_paths = sorted(
            p for p in model_dir.glob("*/report.md") if p.is_file()
        )
        for rpath in report_paths:
            parsed = parse_report_markdown(
                rpath.read_text(encoding="utf-8"),
                model_hint=model,
                family_hint=rpath.parent.name,
            )
            parsed["report_path"] = str(rpath)
            rows.append(parsed)

    def _aggregate(subset: list[dict], *, label_model: str, label_family: str) -> dict:
        train_r = [v for r in subset for v in r["train_ratios"]]
        inf_p_r = [v for r in subset for v in r["infer_prefill_ratios"]]
        inf_d_r = [v for r in subset for v in r["infer_decode_ratios"]]
        measured = sum(r["measured"] for r in subset)
        pass_ok = sum(r["pass_1015"] for r in subset)
        hotspots = sum(r["hotspot_103"] for r in subset)
        mem_ok = sum(r.get("mem_ok", 0) for r in subset)
        mem_total = sum(r.get("mem_total", 0) for r in subset)
        tail_mem_ok = sum(r.get("tail_mem_ok", 0) for r in subset)
        tail_mem_total = sum(r.get("tail_mem_total", 0) for r in subset)
        failed = sum(r["failed"] for r in subset)
        return {
            "model": label_model,
            "family": label_family,
            "measured": measured,
            "pass_1015": pass_ok,
            "pass_rate_pct": (100.0 * pass_ok / measured) if measured else 0.0,
            "hotspot_103": hotspots,
            "mem_ok": mem_ok,
            "mem_total": mem_total,
            "mem_pass_rate_pct": (100.0 * mem_ok / mem_total) if mem_total else 0.0,
            "tail_mem_ok": tail_mem_ok,
            "tail_mem_total": tail_mem_total,
            "failed": failed,
            **_regime_summary(train_r, inf_p_r, inf_d_r),
        }

    model_summaries = [
        _aggregate(
            [r for r in rows if r["model"] == m],
            label_model=m,
            label_family="SUBTOTAL",
        )
        for m in unique_models
        if any(r["model"] == m for r in rows)
    ]
    total = _aggregate(rows, label_model="ALL", label_family="TOTAL")
    return {
        "schema_version": 1,
        "tier": tier,
        "results_root": str(root),
        "models": list(unique_models),
        "missing_dirs": missing_dirs,
        "rows": rows,
        "model_summaries": model_summaries,
        "total": total,
    }


def _fmt_pass(row: dict) -> str:
    n = row["measured"]
    if n == 0:
        return "0/0 (-)"
    return f"{row['pass_1015']}/{n} ({row['pass_rate_pct']:.1f}%)"


def _fmt_mem_pass(row: dict) -> str:
    tot = row.get("mem_total", 0)
    if tot == 0:
        return "-"
    return f"{row.get('mem_ok', 0)}/{tot} ({row.get('mem_pass_rate_pct', 0.0):.1f}%)"


def _fmt_tail_mem(row: dict) -> str:
    tot = row.get("tail_mem_total", 0)
    if tot == 0:
        return "-"
    return f"{row.get('tail_mem_ok', 0)}/{tot}"


def _format_scorecard_row(model_cell: str, family_cell: str, row: dict, *, bold: bool = False) -> str:
    w = (lambda s: f"**{s}**") if bold else (lambda s: f"{s}")
    return (
        f"| {model_cell} | {family_cell} | {w(row['measured'])} | "
        f"{w(_fmt_stats(row['train']))} | {w(_fmt_stats(row['infer_prefill']))} | "
        f"{w(_fmt_stats(row['infer_decode']))} | {w(_fmt_pass(row))} | "
        f"{w(row['hotspot_103'])} | {w(_fmt_mem_pass(row))} | {w(_fmt_tail_mem(row))} | {w(row['failed'])} |"
    )


def render_scorecard_markdown(data: dict) -> str:
    """Render one unified cross-model Markdown scorecard table."""
    tier = data["tier"]
    models_str = ", ".join(data["models"])
    lines = [
        f"# Cross-Model Kernel Benchmark Scorecard (`tier={tier}`)",
        "",
        f"Models: `{models_str}`. Source: `{data['results_root']}/<model>{'_fast' if tier == 'fast' else ''}/*/report.md`.",
        "",
        "| Model | Family | Measured | Train (Min / Geo / Max) | Infer Prefill (Min / Geo / Max) | Infer Decode (Min / Geo / Max) | <=1.015x Pass | >1.03x | Mem OK | Tail Mem | Failed |",
        "| --- | --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    rows = data["rows"]
    if not rows:
        lines.append("| - | _no report.md found_ | 0 | - | - | - | 0/0 (-) | 0 | - | - | 0 |")
    else:
        by_model: dict[str, list[dict]] = {}
        for r in rows:
            by_model.setdefault(r["model"], []).append(r)
        summaries_by_model = {s["model"]: s for s in data["model_summaries"]}
        for model in data["models"]:
            m_rows = by_model.get(model, [])
            for r in m_rows:
                lines.append(_format_scorecard_row(f"`{r['model']}`", f"`{r['family']}`", r))
            sub = summaries_by_model.get(model)
            if sub and len(m_rows) > 1:
                lines.append(_format_scorecard_row(f"**`{sub['model']}`**", "**SUBTOTAL**", sub, bold=True))
        lines.append(_format_scorecard_row("**ALL**", "**TOTAL**", data["total"], bold=True))
    if data["missing_dirs"]:
        lines += ["", f"Missing directories: {', '.join(f'`{d}`' for d in data['missing_dirs'])}"]
    return "\n".join(lines) + "\n"


def parse_models_arg(raw: str | None) -> tuple[str, ...]:
    if raw is None:
        return DEFAULT_MODELS
    models = tuple(dict.fromkeys(m.strip() for m in raw.split(",") if m.strip()))
    if not models:
        raise ValueError("--models must specify at least one model name")
    return models


def run_scorecard(
    *,
    tier: str = "fast",
    models: str | tuple[str, ...] | list[str] | None = None,
    output: str | Path | None = None,
    results_root: str | Path = DEFAULT_RESULTS_ROOT,
) -> tuple[dict, str]:
    resolved_models = parse_models_arg(models) if isinstance(models, str) or models is None else tuple(models)
    data = collect_scorecard(results_root, tier=tier, models=resolved_models)
    md = render_scorecard_markdown(data)
    if output is not None:
        out_path = Path(output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(md, encoding="utf-8")
    return data, md
