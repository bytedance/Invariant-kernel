# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""One-command, resumable benchmark campaign: env check, manifests, controls, matrix, report.

CPU-only module: importing it never imports torch. It only orchestrates `python -m tools.kernel_benchmark run`
subprocesses (one cell per GPU) and reads their `report.json`/`manifest.json`; measurement and statistics
are untouched. Nothing is ever deleted or killed except a cell's own timed-out process group.
"""
from __future__ import annotations

import copy
from collections.abc import Mapping
import datetime
import json
import math
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import tomllib
import traceback
import uuid

from . import (attention, deepseek_v41_head, deepseek_v41_moe, gemma4_attention, gemma4_leaves, gemma4_moe,
               gemma4_swa, glm5_head, leaves, qwen38_gr, qwen38_head, qwen38_leaves, qwen38_moe, qwen38_qsa,
               registry)
from .contract import (BACKWARD_VARIANT, CONCURRENCIES, FAST_CONCURRENCIES, MODES, MOE_BASELINES, MOE_INFER_BASELINES,
                       QUACK_RMS_BASELINE, RMS_BASELINES, ROUTINGS, TIERS, _MODE_SLUG, digest, output_names, write_json)
from .coverage import coverage, required_cells, scan_runs
from .gdn import GDN_BASELINES, GDN_VARIANT_PROVIDERS

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_KBENCH_ROOT = "~/.cache/invariant_kernel/kbench"
_KBENCH_ROOT_VAR_RE = re.compile(r"\$\{KBENCH_ROOT\}|\$KBENCH_ROOT\b")
RETRY_ERRORS = ("need at least three finite positive device samples",)
NOT_RESULT = ("shape_supported", "probe_failed")
FAMILY_KEYS = {"name", "family", "model", "enabled", "candidate_env", "baseline_env", "baseline", "baseline_name",
               "baseline_package", "modes", "phases", "instances", "variants", "lengths", "concurrencies", "rounds",
               "max_output_bytes", "controls", "controls_first", "runs_dir", "results_dir", "manifests_dir",
               "artifact_dir", "routings", "baselines", "prechecks", "env_vars", "pythonpath", "kv_lengths", "tier"}
# Every (family, model) with a manifest generator in the registry: what this layer can actually run.
SUPPORTED_FAMILIES = registry.GENERATES
# Pre-checks: a single GPU process that must pass before the listed modes run (resumable, result.json is the receipt).
PRECHECKS = {"moe_vjp_bytecheck": {"family": "moe", "modes": ("B", "F+B"), "module": "tools.kernel_benchmark.moe_vjp_probe",
                                   "what": "routed-only VJP replica vs native_moe_vjp (dW13/dW2 bytes)"}}
CANARY_PLUS1_THRESHOLD = 1.25
CANARY_PLUS1_PREFILL_PAIRS = ((1024, 1025), (8192, 8193), (16384, 16385))
CANARY_PLUS1_DECODE_PAIRS = (
    ((8, 8192), (8, 8193)),
    ((16, 8192), (16, 8193)),
    ((2, 35840), (2, 35841)),
)
MEM_SAVED_RATIO_LIMIT = 1.015
MEM_SAVED_ABS_SLACK_BYTES = 4 * 1024 * 1024          # 4 MiB (multiplies across N_layers)
MEM_TRANSIENT_RATIO_LIMIT = 1.05
MEM_TRANSIENT_ABS_SLACK_BYTES = 64 * 1024 * 1024     # 64 MiB (single-call, does not stack)
MEM_CHUNK_CONST_CAP_BYTES = 1024 * 1024 * 1024       # 1 GiB O(1) constant-chunk cap (when tail max_M passes)
MEM_TAIL_RATIO_LIMIT = 1.05
MEM_TAIL_ABS_SLACK_BYTES = 64 * 1024 * 1024          # 64 MiB tail asymptotic ceiling


class CampaignError(Exception):
    """Configuration or environment problem: exit 2."""


# --------------------------------------------------------------------------- config

def _suffix_dir(path_str: str, suffix: str) -> str:
    p = Path(path_str)
    if p.name.endswith(suffix):
        return str(p)
    return str(p.with_name(p.name + suffix))


def _rebase_dir(path_str: str, old_root: str | None, new_root: str, *, fallback_suffix: str | None = None) -> str:
    p = Path(path_str)
    if old_root is not None:
        old = Path(old_root)
        try:
            rel = p.relative_to(old)
            return str(Path(new_root) / rel) if str(rel) != "." else str(Path(new_root))
        except ValueError:
            pass
    if fallback_suffix is not None:
        return _suffix_dir(path_str, fallback_suffix)
    return str(Path(new_root) / p.name)


def _resolve_kbench_root(kbench_root: str | os.PathLike[str] | None = None) -> str:
    raw = (
        os.fspath(kbench_root)
        if kbench_root is not None
        else (os.environ.get("KBENCH_ROOT", "").strip() or DEFAULT_KBENCH_ROOT)
    )
    cleaned = os.path.expanduser(raw).rstrip("/")
    return cleaned or "/"


def _expand_kbench_root(value: Any, kbench_root: str) -> Any:
    if isinstance(value, str):
        expanded = _KBENCH_ROOT_VAR_RE.sub(lambda _m: kbench_root, value)
        default_expanded = os.path.expanduser(DEFAULT_KBENCH_ROOT).rstrip("/")
        if kbench_root != default_expanded and default_expanded in expanded:
            expanded = re.sub(
                re.escape(default_expanded) + r"(?=/|\s|$|[\"'])",
                lambda _m: kbench_root,
                expanded,
            )
        return expanded
    if isinstance(value, dict):
        return {k: _expand_kbench_root(v, kbench_root) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand_kbench_root(item, kbench_root) for item in value]
    return value


def _resolve_default_env_python(
    py_path: str, *, kbench_root: str, repo_root: str | os.PathLike[str]
) -> str:
    """Fall back from `${KBENCH_ROOT}/rl_v32/bin/python` to `<repo_root>/.venv/bin/python` when `rl_v32` is absent."""
    if py_path == f"{kbench_root}/rl_v32/bin/python" and not os.access(py_path, os.X_OK):
        repo_venv_python = str(Path(repo_root) / ".venv" / "bin" / "python")
        if os.access(repo_venv_python, os.X_OK):
            return repo_venv_python
    return py_path


def _resolve_kbench_python(
    kbench_python: str | os.PathLike[str] | None = None,
    kbench_venv: str | os.PathLike[str] | None = None,
) -> str | None:
    if kbench_python is not None:
        raw = os.fspath(kbench_python).strip()
        if not raw:
            return None
        return os.path.abspath(sys.executable) if raw in ("auto", "current") else raw
    if kbench_venv is not None:
        raw_venv = os.fspath(kbench_venv).strip().rstrip("/")
        return f"{raw_venv}/bin/python" if raw_venv else None
    env_py = os.environ.get("KBENCH_PYTHON", "").strip()
    if env_py:
        return os.path.abspath(sys.executable) if env_py in ("auto", "current") else env_py
    env_venv = os.environ.get("KBENCH_VENV", "").strip().rstrip("/")
    if env_venv:
        return f"{env_venv}/bin/python"
    return None


def load_config(path, *, tier=None, runs_dir=None, manifests_dir=None, results_dir=None, canary_plus1=False,
                kbench_root=None, python=None, venv=None, phase=None, concurrencies=None):
    path = Path(path)
    effective_kbench_root = _resolve_kbench_root(kbench_root)
    effective_python = _resolve_kbench_python(python, venv)
    raw = _expand_kbench_root(tomllib.loads(path.read_text()), effective_kbench_root)
    campaign = {"name": path.stem, "repo_root": str(ROOT), "cache_dir": f"{effective_kbench_root}/cache",
                "log_dir": f"{effective_kbench_root}/logs", "cell_timeout_s": 7200, "live_window_s": 1800,
                "max_retries": 1, "retry_statuses": ["gpu_contended", "timeout"], "retry_errors": list(RETRY_ERRORS),
                "gpu_wait_s": 30, "aa_expect": "unresolved", "aa_band": None, "known_2x_band": [0.49, 0.51],
                "fast_adaptive_rounds": 1, "fast_adaptive_band": [0.97, 1.03],
                "fast_adaptive_ci_width": 0.015, "fast_max_rounds": 6,
                **raw.get("campaign", {})}
    if not campaign.get("repo_root") or campaign["repo_root"] == "auto":
        campaign["repo_root"] = str(ROOT)
    orig_camp_tier = campaign.get("tier")
    orig_camp_dirs = {
        k: campaign.get(k)
        for k in ("runs_dir", "manifests_dir", "artifact_dir", "results_dir", "log_dir")
    }
    tier_isolate_suffix = None
    if tier is not None:
        if tier not in TIERS:
            raise CampaignError(f"tier {tier!r} must be one of {list(TIERS)}")
        # Isolate output directories into sibling `_{tier}` roots whenever a `--tier` override
        # differs from the config's own declared tier (e.g. `gemma4.toml --tier fast` must never
        # clobber completed `tier="full"` runs/manifests/reports or nest inside `runs/` where
        # `coverage.scan_runs` rglobs).
        if not canary_plus1 and tier != (orig_camp_tier or "full"):
            tier_isolate_suffix = f"_{tier}"
            for k in ("runs_dir", "manifests_dir", "artifact_dir", "results_dir", "log_dir"):
                if campaign.get(k):
                    campaign[k] = _suffix_dir(campaign[k], tier_isolate_suffix)
        campaign["tier"] = tier
    if canary_plus1:
        # Always isolate +1 cliff canary outputs into sibling `_canary_plus1` directories so
        # locked `tier="full"` and `tier="fast"` run/manifest/report trees are never touched.
        for k in ("runs_dir", "manifests_dir", "artifact_dir", "results_dir", "log_dir"):
            if campaign.get(k):
                campaign[k] = _suffix_dir(campaign[k], "_canary_plus1")
        campaign["canary_plus1"] = True
    far = campaign.get("fast_adaptive_rounds")
    if far is not None and (type(far) is not int or far < 1):
        raise CampaignError("fast_adaptive_rounds must be None or an integer >= 1")
    fab = campaign.get("fast_adaptive_band")
    if (not isinstance(fab, (list, tuple)) or len(fab) != 2
            or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in fab)
            or not (0.0 < float(fab[0]) <= float(fab[1]))):
        raise CampaignError("fast_adaptive_band must be a [lo, hi] pair with 0 < lo <= hi")
    facw = campaign.get("fast_adaptive_ci_width")
    if facw is not None and (isinstance(facw, bool) or not isinstance(facw, (int, float)) or not (0.0 < float(facw) < 10.0)):
        raise CampaignError("fast_adaptive_ci_width must be None or a positive number")
    fmr = campaign.get("fast_max_rounds")
    if fmr is not None and (type(fmr) is not int or fmr < 4):
        raise CampaignError("fast_max_rounds must be None or an integer >= 4")
    if campaign.get("tier") is not None and campaign["tier"] not in TIERS:
        raise CampaignError(f"campaign tier {campaign['tier']!r} must be one of {list(TIERS)}")
    envs = raw.get("env", {})
    default_unified_python = f"{effective_kbench_root}/rl_v32/bin/python"
    for name, env in envs.items():
        raw_env_py = str(env.get("python", "")).strip()
        if raw_env_py in ("auto", "current"):
            env["python"] = effective_python or os.path.abspath(sys.executable)
        elif effective_python is not None and raw_env_py == default_unified_python:
            env["python"] = effective_python
        else:
            env["python"] = _resolve_default_env_python(
                raw_env_py, kbench_root=effective_kbench_root, repo_root=campaign["repo_root"]
            )
        if not Path(env.get("python", "")).is_absolute():
            raise CampaignError(f"env.{name}.python must be an absolute path")
        env.setdefault("imports", ["torch", "triton"])
        env.setdefault("build", [])
    if phase is not None and phase not in ("prefill", "decode"):
        raise CampaignError(f"phase {phase!r} must be 'prefill' or 'decode'")
    if concurrencies is not None:
        concurrencies = list(concurrencies)
        if not concurrencies or any(type(c) is not int or c < 1 for c in concurrencies):
            raise CampaignError(f"concurrencies must be positive integers, got {concurrencies!r}")
    families = []
    for entry in raw.get("family", []):
        unknown = set(entry) - FAMILY_KEYS
        if unknown:
            raise CampaignError(f"family {entry.get('name')}: unknown keys {sorted(unknown)}")
        fam = {"enabled": True, "baseline": "liger_rms", "baseline_name": "Liger-Kernel",
               "baseline_package": "liger-kernel", "rounds": "auto", "max_output_bytes": 2 << 30,
               "controls": ["aa", "known_2x"], "controls_first": True, **entry}
        orig_fam_tier = fam.get("tier") or orig_camp_tier or "full"
        if tier is not None:
            fam["tier"] = tier
        elif fam.get("tier") is None and campaign.get("tier") is not None:
            fam["tier"] = campaign["tier"]
        for key in ("name", "family", "model", "candidate_env"):
            if key not in fam:
                raise CampaignError(f"family entry missing {key!r}")
        fam.setdefault("baseline_env", fam["candidate_env"])
        fam_isolate_suffix = (
            "_canary_plus1"
            if canary_plus1
            else (f"_{tier}" if (tier is not None and tier != orig_fam_tier) else None)
        )
        for key in ("runs_dir", "results_dir", "manifests_dir", "artifact_dir"):
            if key not in fam and key not in campaign:
                raise CampaignError(f"family {fam['name']}: {key} missing (set it on the family or in [campaign])")
            if key not in fam:
                fam[key] = campaign.get(key)
            elif fam_isolate_suffix is not None:
                new_root = campaign.get(key)
                if new_root and orig_camp_dirs.get(key):
                    fam[key] = _rebase_dir(
                        fam[key], orig_camp_dirs[key], new_root, fallback_suffix=fam_isolate_suffix
                    )
                else:
                    fam[key] = _suffix_dir(fam[key], fam_isolate_suffix)
        if fam["enabled"]:
            for key in ("candidate_env", "baseline_env"):
                if fam[key] not in envs:
                    raise CampaignError(f"family {fam['name']}: unknown env {fam[key]!r}")
            if fam["candidate_env"] != fam["baseline_env"]:
                raise CampaignError(f"family {fam['name']}: manifest generation is same_runtime only; "
                                    "candidate_env and baseline_env must match")
            if (fam["family"], fam["model"]) not in SUPPORTED_FAMILIES:
                raise CampaignError(f"family {fam['name']}: no adapter/manifest generator for "
                                    f"{fam['family']}/{fam['model']}; keep it enabled=false")
            if fam["rounds"] != "auto" and (type(fam["rounds"]) is not int or fam["rounds"] < 4):
                raise CampaignError("rounds must be 'auto' or an integer >= 4")
            if fam.get("tier") is not None and fam["tier"] not in TIERS:
                raise CampaignError(f"family {fam['name']}: unknown tier {fam['tier']!r} (expected one of "
                                    f"{list(TIERS)}); `fast` is the development loop and is never a claim")
            allowed_baselines = {
                ("rms_norm", "qwen35"): RMS_BASELINES,
                ("rms_norm", "gemma4"): RMS_BASELINES,
                ("rms_norm", "qwen38"): RMS_BASELINES,
                ("rms_norm", "glm5"): RMS_BASELINES,
                ("rms_norm", "inkling2"): RMS_BASELINES,
                ("rms_norm", "deepseek_v41"): RMS_BASELINES,
                ("fused_add_norm", "qwen35"): leaves.FUSED_ADD_NORM_BASELINES,
                ("fused_add_norm", "gemma4"): gemma4_leaves.FUSED_ADD_NORM_BASELINES,
                ("rope", "gemma4"): gemma4_leaves.ROPE_BASELINES,
                ("selected_head", "qwen38"): qwen38_head.BASELINES,
                ("selected_head", "glm5"): glm5_head.BASELINES,
                ("selected_head", "deepseek_v41"): deepseek_v41_head.BASELINES,
                ("moe", "qwen35"): MOE_INFER_BASELINES,
                ("moe", "gemma4"): gemma4_moe.ALL_BASELINES,
                ("moe", "qwen38"): qwen38_moe.ALL_BASELINES,
                ("moe", "qwen4_35b"): MOE_INFER_BASELINES,
                ("moe", "deepseek_v41"): deepseek_v41_moe.ALL_BASELINES,
                ("gdn", "qwen35"): GDN_BASELINES,
                ("gdn", "qwen38"): GDN_BASELINES,
                ("gdn", "qwen4_35b"): GDN_BASELINES,
                ("attention", "qwen35"): attention.BASELINES,
                ("sliding_attention", "gemma4"): gemma4_swa.BASELINES,
                ("attention", "gemma4"): gemma4_attention.BASELINES,
                ("qsa", "qwen38"): qwen38_qsa.BASELINES,
                ("qsa", "qwen4_35b"): qwen38_qsa.BASELINES,
                ("gated_residual", "qwen38"): qwen38_gr.BASELINES,
                ("gated_residual", "qwen4_35b"): qwen38_gr.BASELINES,
                ("moe_route", "gemma4"): gemma4_leaves.MOE_ROUTE_BASELINES,
                ("moe_route", "qwen35"): leaves.MOE_ROUTE_BASELINES,
                ("moe_route", "qwen38"): qwen38_leaves.MOE_ROUTE_BASELINES,
            }.get((fam["family"], fam["model"]))
            if allowed_baselines is None:
                default_b = registry.entry(fam["family"], fam["model"]).get("baseline")
                allowed_baselines = (default_b,) if default_b else ()
            for key, allowed in (("modes", MODES), ("phases", ("prefill", "decode")),
                                 # every instance of every registered (family, model): the registry owns the shapes
                                 ("instances", tuple(n for e in registry.ENTRIES.values() for n in registry.shapes(e))),
                                 ("variants", ("default", *GDN_VARIANT_PROVIDERS)),
                                 ("routings", ROUTINGS),
                                 ("baselines", allowed_baselines),
                                 ("prechecks", tuple(PRECHECKS))):
                bad = set(fam.get(key) or ()) - set(allowed)
                if bad:
                    raise CampaignError(f"family {fam['name']}: unsupported {key} {sorted(bad)}")
            for name in fam.get("prechecks") or ():
                if PRECHECKS[name]["family"] != fam["family"]:
                    raise CampaignError(f"family {fam['name']}: precheck {name} does not apply to {fam['family']}")
        if phase is not None or concurrencies is not None:
            fam["_unfiltered"] = copy.deepcopy(fam)
        if phase is not None:
            existing_phases = fam.get("phases")
            if existing_phases:
                matched_phases = [p for p in existing_phases if p == phase]
                fam["phases"] = matched_phases
                if not matched_phases:
                    fam["_phase_excluded"] = True
            else:
                fam["phases"] = [phase]
        if concurrencies is not None:
            fam["concurrencies"] = list(concurrencies)
            fam["_cli_concurrencies"] = tuple(concurrencies)
        families.append(fam)
    # Apply explicit caller root overrides (rebasing each family's relative subdirectory onto the override).
    for key, override in (("runs_dir", runs_dir), ("manifests_dir", manifests_dir), ("results_dir", results_dir)):
        if override is not None:
            prev_root = campaign.get(key)
            campaign[key] = str(override)
            for fam in families:
                fam[key] = _rebase_dir(fam[key], prev_root, str(override))
                if "_unfiltered" in fam:
                    fam["_unfiltered"][key] = fam[key]
    names = [f["name"] for f in families]
    if len(set(names)) != len(names):
        raise CampaignError("duplicate family names")
    return {"campaign": campaign, "env": envs, "families": families, "path": str(path)}


def pick_families(cfg, name=None):
    chosen = [f for f in cfg["families"] if (f["name"] == name if name else f["enabled"])]
    if not chosen and name:
        alias_matches = [
            f for f in cfg["families"]
            if registry.ENTRIES.get((f["family"], f["model"]), {}).get("candidate") == name
        ]
        if len(alias_matches) == 1:
            chosen = alias_matches
    if not chosen:
        raise CampaignError(f"no {'family ' + name if name else 'enabled family'} in {cfg['path']}")
    if any(not f["enabled"] for f in chosen):
        raise CampaignError(f"family {name} is a placeholder (enabled=false): not runnable yet")
    return chosen


def _unfiltered_family(fam):
    """Return the pre-CLI-filter family config (preserving full manifests/reports on incremental slices)."""
    base = fam.get("_unfiltered")
    if base is None:
        return fam
    out = dict(base)
    cli_concs = fam.get("_cli_concurrencies")
    if cli_concs:
        base_concs = base.get("concurrencies")
        if base_concs:
            if base.get("tier") == "fast" and set(FAST_CONCURRENCIES) <= set(base_concs):
                base_effective = [c for c in base_concs if c in FAST_CONCURRENCIES]
            else:
                base_effective = list(base_concs)
        elif base.get("tier") == "fast":
            base_effective = list(FAST_CONCURRENCIES)
        else:
            base_effective = list(CONCURRENCIES)
        out["concurrencies"] = sorted(set(base_effective) | set(cli_concs))
        out["_cli_concurrencies"] = tuple(cli_concs)
    elif base.get("concurrencies") and fam.get("concurrencies"):
        out["concurrencies"] = sorted(set(base["concurrencies"]) | set(fam["concurrencies"]))
    return out


def axis_kw(fam):
    """The axis selection of one family entry: its explicit tuples, plus its tier when it names one.

    An explicit tuple wins over the tier on that axis (`contract.matrix`), so a family can pin one axis and
    take the representative points on the rest. Under `tier="fast"`, a full concurrency list that includes
    `FAST_CONCURRENCIES` is narrowed to `FAST_CONCURRENCIES` (all 16 decode points 1..512), while explicitly
    requested CLI `--concurrencies` overrides are preserved so nonstandard values are never dropped.
    """
    kw = {k: tuple(fam[k]) for k in ("lengths", "concurrencies", "kv_lengths", "baselines") if fam.get(k)}
    if fam.get("tier"):
        kw["tier"] = fam["tier"]
        if fam["tier"] == "fast" and "concurrencies" in kw and set(FAST_CONCURRENCIES) <= set(kw["concurrencies"]):
            keep = set(FAST_CONCURRENCIES) | set(fam.get("_cli_concurrencies") or ())
            kw["concurrencies"] = tuple(c for c in kw["concurrencies"] if c in keep)
    return kw


def campaign_expected_matrix(cfg: Mapping[str, object]) -> dict:
    """Compute expected enabled families and runnable cells from a loaded campaign config."""
    expected_families: list[str] = []
    families_expected: dict[str, dict] = {}
    expected_total_cells = 0
    for entry in cfg.get("families") or ():
        if not entry.get("enabled", True):
            continue
        full_entry = _unfiltered_family(entry)
        fname = full_entry["name"]
        expected_families.append(fname)
        runnable = [c for c in select_cells(full_entry) if c.get("support") != "not_applicable"]
        cell_ids = [c["cell_id"] for c in runnable]
        families_expected[fname] = {
            "expected_cells": len(cell_ids),
            "expected_cell_ids": cell_ids,
        }
        expected_total_cells += len(cell_ids)
    return {
        "expected_families": expected_families,
        "expected_total_cells": expected_total_cells,
        "families_expected": families_expected,
    }


def select_cells(fam):
    """Required cells of the family, narrowed by the optional modes/phases/instances/variants filters."""
    if fam.get("_phase_excluded"):
        return []
    kw = axis_kw(fam)
    def keep(c):
        return ((not fam.get("modes") or c["mode"] in fam["modes"])
                and (not fam.get("phases") or c["phase"] in fam["phases"])
                and (not fam.get("instances") or c["instance"] in fam["instances"])
                and (c["family"] not in ("rms_norm", "sliding_attention") or c["mode"] not in ("B", "F+B") or not fam.get("variants")
                     or BACKWARD_VARIANT.get(c["candidate"]) in fam["variants"])
                and (c["family"] != "gdn" or c.get("support") == "not_applicable" or not fam.get("variants") or c["variant"] in fam["variants"])
                and (c.get("routing") is None or not fam.get("routings") or c["routing"] in fam["routings"])
                and (c.get("support") == "not_applicable" or c.get("baseline") is None or not fam.get("baselines") or c["baseline"] in fam["baselines"]))
    return [c for c in required_cells(fam["family"], fam["model"], **kw) if keep(c)]


# --------------------------------------------------------------------------- host access (injectable)

def _git_revision(repo):
    env = {**os.environ, "GIT_OPTIONAL_LOCKS": "0"}
    try:
        rev = subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
            env=env,
        ).strip()
        dirty = subprocess.check_output(
            ["git", "-C", str(repo), "status", "--porcelain"],
            text=True,
            stderr=subprocess.DEVNULL,
            env=env,
        ).strip()
        return rev + ("+dirty-worktree" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        marker = Path(repo) / ".inkling2_commit"
        if marker.is_file():
            text = marker.read_text(encoding="utf-8").strip()
            if text:
                return text
        return "archive"


def nvidia_smi():
    """{gpu index: [pids of compute apps]}; read-only."""
    query = lambda *a: subprocess.check_output(["nvidia-smi", *a, "--format=csv,noheader"], text=True)
    try:
        gpus = [l.split(",") for l in query("--query-gpu=index,uuid").splitlines() if l.strip()]
        apps = [l.split(",") for l in query("--query-compute-apps=gpu_uuid,pid").splitlines() if l.strip()]
    except (OSError, subprocess.CalledProcessError) as exc:
        raise CampaignError(f"nvidia-smi failed: {exc}") from exc
    uuid_to_index = {u.strip(): int(i) for i, u in gpus}
    busy = {i: [] for i in uuid_to_index.values()}
    for uuid, pid in apps:
        busy.setdefault(uuid_to_index.get(uuid.strip(), -1), []).append(int(pid))
    busy.pop(-1, None)
    return busy


def run_command(command, *, env=None, timeout=900):
    try:
        done = subprocess.run(command, env=env, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return 127, str(exc)
    return done.returncode, done.stdout + done.stderr


class Host:
    """Everything the campaign touches outside the filesystem; tests inject fakes."""
    def __init__(self, *, execute=None, smi=nvidia_smi, run_command=run_command, sleep=time.sleep, now=time.time,
                 revision=_git_revision, environ=None):
        if execute is None:
            from .runner import execute
        self.execute, self.smi, self.run_command, self.sleep, self.now, self.revision, self.environ = \
            execute, smi, run_command, sleep, now, revision, environ


# --------------------------------------------------------------------------- environment and manifests

def pythonpath(cfg):
    return os.pathsep.join([str(ROOT), str(Path(cfg["campaign"]["repo_root"]) / "src")])


def check_envs(cfg, families, host, log):
    """Every declared interpreter exists and imports its providers. Never builds anything."""
    wanted, extra_path = {}, {}
    for fam in families:
        modules = set()
        from .adapters import provider_modules
        for c in select_cells(fam):
            if c.get("support") == "not_applicable":
                continue
            case = {"model": c["model"], "mode": c["mode"], "family": c["family"]}
            modules.update(provider_modules(c["candidate"], case) + provider_modules(c.get("baseline") or fam["baseline"], case))
        for key in ("candidate_env", "baseline_env"):
            wanted.setdefault(fam[key], set()).update(modules)
            extra_path.setdefault(fam[key], []).extend(fam.get("pythonpath") or ())
    failures = []
    for name, modules in sorted(wanted.items()):
        env = cfg["env"][name]
        python, mods = env["python"], list(dict.fromkeys([*env["imports"], *sorted(modules)]))
        if not os.access(python, os.X_OK):
            failures.append((name, f"interpreter {python} does not exist"))
            continue
        scratch = tempfile.mkdtemp(prefix="kbench-envcheck-")
        child = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1", "TRITON_CACHE_DIR": scratch,
                 "TILELANG_CACHE_DIR": f"{scratch}/tilelang", "TILELANG_TMP_DIR": f"{scratch}/tilelang-tmp",
                 "TVM_CACHE_DIR": f"{scratch}/tvm", "TILELANG_PRINT_ON_COMPILATION": "0",
                 "PYTHONPATH": os.pathsep.join([pythonpath(cfg), *extra_path[name], os.environ.get("PYTHONPATH", "")])}
        check_script = (
            "import contextlib, importlib, sys, types\n"
            "mods = sys.argv[1:]\n"
            "ctx = contextlib.nullcontext()\n"
            "if any(m == 'tilelang' or m.startswith(('tilelang.', 'flash_qla')) for m in mods):\n"
            "    import torch\n"
            "    if not torch.cuda.is_available():\n"
            "        torch.cuda.get_device_properties = lambda *a, **k: types.SimpleNamespace("
            "multi_processor_count=148, major=10, minor=0, name='NVIDIA B200')\n"
            "        import tilelang\n"
            "        ctx = tilelang.tvm.target.Target({'kind': 'cuda', 'arch': 'sm_100'})\n"
            "with ctx:\n"
            "    [importlib.import_module(m) for m in mods]\n"
        )
        code, out = host.run_command([python, "-c", check_script, *mods], env=child)
        shutil.rmtree(scratch, ignore_errors=True)
        if code:
            failures.append((name, f"import check failed (rc={code}): {out.strip().splitlines()[-1:] or ''}"))
        else:
            log(f"env {name}: {python} ok ({len(mods)} modules imported)")
    if failures:
        for name, why in failures:
            log(f"ENV FAILED {name}: {why}")
            log(f"  recorded build commands for env {name} (run them manually; the campaign never builds):")
            for line in cfg["env"][name]["build"] or ["  (none recorded in the config)"]:
                log(f"    {line}")
        raise CampaignError("environment check failed")


def _norm_manifest(m):
    """Manifest identity ignoring what a run legitimately changes: calibrated K and the revision label."""
    m = copy.deepcopy(m)
    m.get("measurement", {}).pop("invocations_per_sample", None)
    for arm in m.get("arms", {}).values():
        arm.pop("revision", None)
    return m


def _dry_run_unpinned_index(fam, out: Path, *, modes, kw: dict) -> list[dict]:
    """Build the planned cell + control index on `--dry-run` when an optional external venv is absent."""
    from .manifests import control_cell

    e = registry.entry(fam["family"], fam["model"])
    cell_id_fn = registry.hook(e, "cell_id")
    rounds_override = None if fam["rounds"] == "auto" else fam["rounds"]
    cells_index: list[dict] = []
    for cell in required_cells(fam["family"], fam["model"], **kw):
        if cell["support"] == "not_applicable":
            continue
        if modes is not None and cell["mode"] not in modes:
            continue
        cells_index.append(
            {
                "cell_id": cell["cell_id"],
                "manifest": str(out / f"{cell['cell_id']}.json"),
                "rows": cell["rows"],
                "rounds": rounds_override or cell["rounds"],
                "resource_review": cell["resource_review"],
            }
        )
    for ctl in registry.value(e, "controls", ()):
        if modes is not None and ctl["mode"] not in modes:
            continue
        c = control_cell(e, ctl)
        cid = f"ctl-{ctl['tag']}-{cell_id_fn(c)}"
        cells_index.append(
            {
                "cell_id": cid,
                "manifest": str(out / f"{cid}.json"),
                "rows": c["rows"],
                "rounds": c["rounds"],
                "resource_review": False,
                "control": ctl["control"],
            }
        )
    return cells_index


def sync_manifests(cfg, fam, host, log, *, write, accept_changes=False):
    """Generate into staging, compare with the manifests dir. Returns {cell_id: manifest path}, index.

    Files are (re)written only when missing, or when the source pins/config changed and `accept_changes`.
    """
    from .manifests import generate
    full_fam = _unfiltered_family(fam)
    camp, out = cfg["campaign"], Path(full_fam["manifests_dir"])
    python = cfg["env"][full_fam["candidate_env"]]["python"]
    stage = Path(tempfile.mkdtemp(prefix="kbench-stage-"))
    try:
        kw = axis_kw(full_fam)
        modes = tuple(full_fam["modes"]) if full_fam.get("modes") else None
        try:
            generate(full_fam["family"], full_fam["model"], stage, python=python, artifact_dir=full_fam["artifact_dir"],
                     revision=host.revision(camp["repo_root"]), controls=True, max_output_bytes=full_fam["max_output_bytes"],
                     rounds=None if full_fam["rounds"] == "auto" else full_fam["rounds"],
                     src_roots=[Path(camp["repo_root"]) / "src"], modes=modes, **kw)
        except (ValueError, FileNotFoundError) as exc:
            if write:
                raise
            cells_index = _dry_run_unpinned_index(full_fam, out, modes=modes, kw=kw)
            missing, same, sources = [], 0, {}
            for entry in cells_index:
                old = Path(entry["manifest"])
                if old.is_file():
                    same += 1
                    sources[entry["cell_id"]] = _freeze(old)
                else:
                    missing.append(entry["cell_id"])
                    sources[entry["cell_id"]] = None
            log(f"manifests {fam['name']}: {same} unchanged, {len(missing)} missing, 0 with changed pins/config "
                f"(dir {out}; dry-run unpinned: {exc})")
            index = {"schema_version": 1, "family": fam["family"], "model": fam["model"], "cells": cells_index}
            return sources, index, {"missing": missing, "changed": [], "unchanged": same}
        staged_index = json.loads((stage / "index.json").read_text())
        missing, changed, same, sources = [], [], 0, {}
        for entry in staged_index["cells"]:
            name = Path(entry["manifest"]).name
            old = out / name
            new = json.loads((stage / name).read_text())
            if not old.is_file():
                missing.append(entry["cell_id"])
                sources[entry["cell_id"]] = stage / name
            elif _norm_manifest(json.loads(old.read_text())) != _norm_manifest(new):
                changed.append(entry["cell_id"])
                sources[entry["cell_id"]] = old if not (write and accept_changes) else stage / name
            else:
                same += 1
                sources[entry["cell_id"]] = old
        log(f"manifests {fam['name']}: {same} unchanged, {len(missing)} missing, {len(changed)} with changed pins/config "
            f"(dir {out})")
        if changed:
            log("  changed (source pins or config differ from the manifest on disk): "
                + ", ".join(changed[:6]) + (" ..." if len(changed) > 6 else ""))
        if write:
            if changed and not accept_changes:
                raise CampaignError(f"{len(changed)} manifests differ from current source pins; completed runs of those cells "
                                    "would become stale. Re-run with --accept-pin-changes to regenerate them")
            for cell_id in missing + (changed if accept_changes else []):
                src = sources[cell_id]
                write_json(out / src.name, json.loads(src.read_text()))
                sources[cell_id] = out / src.name
            index = {**staged_index, "cells": [{**e, "manifest": str(out / Path(e["manifest"]).name)}
                                               for e in staged_index["cells"]]}
            if missing or changed:
                write_json(out / "index.json", index)
                (out / "queue.txt").write_text("".join(f"{e['manifest']}\n" for e in index["cells"]))
        else:   # dry run: keep reading from staging, which is removed below, so load entries now
            index = {**staged_index, "cells": [{**e, "manifest": str(out / Path(e["manifest"]).name)}
                                               for e in staged_index["cells"]]}
            sources = {k: _freeze(v) for k, v in sources.items()}
        return sources, index, {"missing": missing, "changed": changed, "unchanged": same}
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def _freeze(path):
    """Capture a manifest before its staging directory disappears (dry run)."""
    path = Path(path)
    return {"path": str(path), "manifest": json.loads(path.read_text())}


def _source_manifest(source):
    return source["manifest"] if isinstance(source, dict) else json.loads(Path(source).read_text())


# --------------------------------------------------------------------------- run state

def _load(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def classify(run_dir, source, camp, now, *, timed_out=False, require_full_rounds=False):
    """State of one cell directory: missing | in_progress | complete | stale | retry | terminal."""
    d = Path(run_dir)
    if not d.is_dir():
        return {"kind": "missing"}
    report, m = _load(d / "report.json"), _load(d / "manifest.json")
    if report is None or report.get("status") == "running":
        age = now - max([p.stat().st_mtime for p in d.iterdir()] + [d.stat().st_mtime])
        if not timed_out and age < camp["live_window_s"]:
            return {"kind": "in_progress", "status": "running", "age_s": age}
        return {"kind": "retry", "status": "timeout", "reason": "run did not finish (timeout or killed)"}
    status = report.get("status")
    if status in NOT_RESULT:
        return {"kind": "stale", "status": status, "reason": "probe directory, not a measurement"}
    if status == "diagnostic_complete":
        if source is None:
            return {"kind": "stale", "status": status, "reason": "missing current source manifest"}
        try:
            expected_manifest = _source_manifest(source)
        except (OSError, ValueError):
            return {"kind": "stale", "status": status, "reason": "unreadable current source manifest"}
        if (m is None or report.get("manifest_sha256") != digest(m) or "ratio" not in report
                or bool(report.get("failures"))
                or _norm_manifest(m) != _norm_manifest(expected_manifest)):
            return {"kind": "stale", "status": status, "reason": "report/manifest digest or source manifest mismatch"}
        if require_full_rounds and (report.get("early_stopped_rounds") is not None or report.get("capped_rounds") is not None):
            return {"kind": "stale", "status": status, "reason": "fast-tier capped/early-stopped run; full tier requires full rounds"}
        validation = report.get("validation")
        if validation != "full_output_round0":
            reason = str(
                report.get("validation_reason")
                or f"incomplete numerical validation ({validation!r}); excluded from release-qualified coverage"
            )[:160]
            return {
                "kind": "terminal",
                "status": "partial_validation",
                "validation": validation or "partial_validation",
                "partial": True,
                "reason": reason,
            }
        return {"kind": "complete", "status": status, "validation": validation, "partial": False}
    failure = (report.get("failures") or [{}])[0]
    fstatus, error = failure.get("status") or status, failure.get("error") or report.get("error") or ""
    if fstatus in camp["retry_statuses"] or any(re.search(p, error) for p in camp["retry_errors"]):
        return {"kind": "retry", "status": fstatus, "reason": error[:160]}
    return {"kind": "terminal", "status": fstatus, "reason": error[:160]}


def aside_dirs(runs, cell_id):
    return sorted(p for p in Path(runs).glob(f"{cell_id}.aside-*") if p.is_dir())


def decide(state, asides, camp):
    kind = state["kind"]
    if kind == "retry" and asides >= camp["max_retries"]:
        return "exhausted"
    return {"missing": "run", "complete": "skip_complete", "in_progress": "skip_in_progress", "stale": "rerun",
            "retry": "retry", "terminal": "skip_terminal"}[kind]


def move_aside(runs, cell_id, status, host):
    """Rename (never delete) a cell directory and its .out log; returns the new directory."""
    stamp = datetime.datetime.fromtimestamp(host.now(), datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    target = Path(runs) / f"{cell_id}.aside-{stamp}-{re.sub(r'[^A-Za-z0-9_]+', '_', str(status))}"
    n = 1
    while target.exists():
        target = target.with_name(f"{target.name}.{n}")
        n += 1
    (Path(runs) / cell_id).rename(target)
    log = Path(runs) / f"{cell_id}.out"
    if log.exists():
        log.rename(target.with_name(target.name + ".out"))
    return target


# --------------------------------------------------------------------------- execution

def _parse_gpus_arg(raw) -> list[int] | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        raise CampaignError("--gpus must be a comma-separated list of non-negative GPU indices")
    out: list[int] = []
    for part in text.split(","):
        tok = part.strip()
        if not re.fullmatch(r"\d+", tok):
            raise CampaignError(f"invalid --gpus entry {tok!r}; expected non-negative integer index")
        val = int(tok)
        if val not in out:
            out.append(val)
    return out


def _authorized_gpus_from_env(
    env: Mapping[str, str] | None = None,
) -> list[int] | None:
    """Return authorized physical GPU indices from ``CUDA_VISIBLE_DEVICES``, or ``None`` if unset.

    Any explicitly set empty/disabled mask (``""``, ``"NoDevFiles"``, ``"none"``, ``"-1"``)
    fails closed to ``[]`` regardless of host SMI implementation.
    """
    src = os.environ if env is None else env
    if "CUDA_VISIBLE_DEVICES" not in src:
        return None
    raw = str(src.get("CUDA_VISIBLE_DEVICES", "")).strip()
    if not raw:
        return []
    if raw.lower() in ("nodevfiles", "none") or raw == "-1":
        return []
    allowed: list[int] = []
    for part in raw.split(","):
        tok = part.strip()
        if not tok:
            raise CampaignError(f"malformed CUDA_VISIBLE_DEVICES={raw!r}: empty device entry")
        if tok.lower() in ("nodevfiles", "none") or tok == "-1":
            return []
        if not re.fullmatch(r"\d+", tok):
            raise CampaignError(
                f"unsupported CUDA_VISIBLE_DEVICES token {tok!r}; "
                "set explicit integer physical GPU indices so device bounds can be enforced"
            )
        idx = int(tok)
        if idx not in allowed:
            allowed.append(idx)
    return allowed


class Campaign:
    def __init__(self, cfg, host, log):
        self.cfg, self.camp, self.host, self.log = cfg, cfg["campaign"], host, log
        self.lock = threading.Lock()
        self._authorized_gpus: set[int] | None = None

    def _env(self) -> Mapping[str, str]:
        host = getattr(self, "host", None)
        custom = getattr(host, "environ", None) if host is not None else None
        return os.environ if custom is None else custom

    # -- gpus
    def select_gpus(self, requested):
        env_allowed = _authorized_gpus_from_env(self._env())
        busy = self.host.smi()
        if requested is not None:
            wanted = list(dict.fromkeys(int(g) for g in requested))
            if env_allowed is not None:
                outside = [g for g in wanted if g not in env_allowed]
                if outside:
                    raise CampaignError(
                        f"requested GPUs {outside} outside authorized CUDA_VISIBLE_DEVICES {env_allowed}"
                    )
        elif env_allowed is not None:
            wanted = list(env_allowed)
        else:
            wanted = sorted(busy)
        unknown = [g for g in wanted if g not in busy]
        if unknown:
            raise CampaignError(f"GPUs {unknown} not reported by nvidia-smi")
        self._authorized_gpus = set(wanted)
        usable = [g for g in wanted if not busy[g]]
        for g in wanted:
            if busy[g]:
                self.log(f"gpu{g}: skipped, foreign compute apps {busy[g]}")
        self.log(f"gpus selected: {usable or 'none'}")
        return usable

    def _gpu_idle(self, gpu):
        deadline = self.host.now() + self.camp["gpu_wait_s"]
        while True:
            if not self.host.smi().get(gpu):
                return True
            if self.host.now() >= deadline:
                return False
            self.host.sleep(5)

    def gpu_env(self, gpu, fam=None):
        """Per-GPU child environment; a family may add `env_vars` and extra `pythonpath` entries (e.g. the FLA checkout)."""
        gpu_idx = int(gpu)
        auth = getattr(self, "_authorized_gpus", None)
        if auth is not None and gpu_idx not in auth:
            raise CampaignError(f"GPU {gpu_idx} outside selected/authorized GPUs {sorted(auth)}")
        base_env = self._env()
        env_allowed = _authorized_gpus_from_env(base_env)
        if env_allowed is not None and gpu_idx not in env_allowed:
            raise CampaignError(
                f"GPU {gpu_idx} outside authorized CUDA_VISIBLE_DEVICES {env_allowed}"
            )
        fam = fam or {}
        return {**base_env, **fam.get("env_vars", {}), "CUDA_VISIBLE_DEVICES": str(gpu_idx),
                "TRITON_CACHE_DIR": f"{self.camp['cache_dir']}/triton-gpu{gpu_idx}",
                "CUTE_DSL_CACHE_DIR": f"{self.camp['cache_dir']}/cute-gpu{gpu_idx}",
                # QuACK autotuning stays in-process (disk cache off) so every launch re-tunes and records its own
                # configs; the dir is per-GPU only so nothing is shared if someone enables the disk cache.
                "QUACK_CACHE_DIR": f"{self.camp['cache_dir']}/quack-gpu{gpu_idx}", "QUACK_CACHE_AUTOTUNING": "0",
                # DeepGEMM JIT cache (dense-linear candidate): per GPU so concurrent cells never share a half-written entry.
                "DG_JIT_CACHE_DIR": f"{self.camp['cache_dir']}/deepgemm-gpu{gpu_idx}",
                # FlashInfer JIT build root (attention decode baseline): per GPU so concurrent cells never share a half-built module.
                "FLASHINFER_WORKSPACE_BASE": f"{self.camp['cache_dir']}/flashinfer-gpu{gpu_idx}",
                "XDG_CACHE_HOME": f"{self.camp['cache_dir']}/xdg-gpu{gpu_idx}",
                # TileLang / TVM JIT cache & staging dirs (FlashQLA baseline): isolated per GPU so concurrent workers never collide.
                "TILELANG_CACHE_DIR": f"{self.camp['cache_dir']}/tilelang-gpu{gpu_idx}",
                "TILELANG_TMP_DIR": f"{self.camp['cache_dir']}/tilelang-gpu{gpu_idx}/tmp",
                "TVM_CACHE_DIR": f"{self.camp['cache_dir']}/tilelang-gpu{gpu_idx}/tvm",
                "TILELANG_PRINT_ON_COMPILATION": "0",
                "TORCHINDUCTOR_CACHE_DIR": f"{self.camp['cache_dir']}/inductor-gpu{gpu_idx}",
                "TORCH_EXTENSIONS_DIR": f"{self.camp['cache_dir']}/torchext-gpu{gpu_idx}",
                "CUDA_CACHE_PATH": f"{self.camp['cache_dir']}/cuda-gpu{gpu_idx}",
                "CUDA_CACHE_MAXSIZE": "4294967296",
                "PYTHONPATH": os.pathsep.join([pythonpath(self.cfg), *fam.get("pythonpath", ()),
                                               base_env.get("PYTHONPATH", "")])}

    # -- prechecks
    def precheck_state(self, fam, name):
        """missing | complete (passed) | terminal (ran and failed) | retry (no receipt) | in_progress."""
        d = Path(fam["runs_dir"]) / f"precheck-{name}"
        if not d.is_dir():
            return {"kind": "missing"}
        result = _load(d / "result.json")
        if result is None:
            age = self.host.now() - max([p.stat().st_mtime for p in d.iterdir()] + [d.stat().st_mtime])
            if age < self.camp["live_window_s"]:
                return {"kind": "in_progress", "status": "running", "age_s": age}
            return {"kind": "retry", "status": "no_receipt", "reason": "precheck produced no result.json"}
        if result.get("passed") is True:
            return {"kind": "complete", "status": "passed"}
        return {"kind": "terminal", "status": "failed", "reason": str(result.get("error") or "comparison mismatch")[:160]}

    def run_prechecks(self, fam, gpus):
        """{name: True (passed) | False (failed/not run)}. One GPU process each, resumable via result.json."""
        python, out = self.cfg["env"][fam["candidate_env"]]["python"], {}
        runs = Path(fam["runs_dir"])
        for name in fam.get("prechecks") or ():
            state = self.precheck_state(fam, name)
            action = decide(state, len(aside_dirs(runs, f"precheck-{name}")), self.camp)
            if action == "skip_complete":
                self.log(f"[{fam['name']}] precheck {name}: already passed")
                out[name] = True
                continue
            if action in ("skip_terminal", "skip_in_progress", "exhausted"):
                self.log(f"[{fam['name']}] precheck {name}: {action} ({state.get('status')}: {state.get('reason', '')})")
                out[name] = False
                continue
            if not gpus:
                self.log(f"[{fam['name']}] precheck {name}: no idle GPU, cannot run")
                out[name] = False
                continue
            gpu, cell_id = gpus[0], f"precheck-{name}"
            if action == "retry":
                move_aside(runs, cell_id, state["status"], self.host)
            runs.mkdir(parents=True, exist_ok=True)
            cmd = [python, "-m", PRECHECKS[name]["module"], "--output", str(runs / cell_id)]
            self.log(f"[{fam['name']}] precheck {name} gpu={gpu} start ({PRECHECKS[name]['what']})")
            result = self.host.execute(cmd, runs / f"{cell_id}.out", self.camp["cell_timeout_s"], env=self.gpu_env(gpu, fam))
            state = self.precheck_state(fam, name)
            out[name] = state["kind"] == "complete"
            self.log(f"[{fam['name']}] precheck {name}: {'PASS' if out[name] else 'FAIL'} "
                     f"(rc={result.get('returncode')}, {state.get('status')}: {state.get('reason', '')})")
        return out

    # -- planning
    def plan(self, fam, items, sources):
        """[(cell_id, action, state)] for (cell_id, source) items, without touching anything."""
        runs, out = Path(fam["runs_dir"]), []
        full = fam.get("tier") == "full"
        for cell_id in items:
            state = classify(runs / cell_id, sources[cell_id], self.camp, self.host.now(), require_full_rounds=full)
            out.append((cell_id, decide(state, len(aside_dirs(runs, cell_id)), self.camp), state))
        return out

    def _cell_run_cmd(self, python, fam, label, manifest_path, output_dir):
        cmd = [python, "-m", "tools.kernel_benchmark", "run", "--manifest", manifest_path, "--output", str(output_dir)]
        if fam.get("tier") == "fast":
            cmd += ["--inline-calibrate", "--stream-fidelity", "--quack-cell-cache", "--fast-source-check"]
            fmr = self.camp.get("fast_max_rounds")
            if fmr is not None:
                cmd += ["--max-rounds", str(fmr)]
            if label == "cell":
                far = self.camp.get("fast_adaptive_rounds")
                if far is not None:
                    lo, hi = self.camp.get("fast_adaptive_band", [0.97, 1.03])
                    cmd += ["--adaptive-rounds", str(max(3, far)), "--adaptive-band", str(lo), str(hi)]
                facw = self.camp.get("fast_adaptive_ci_width")
                if facw is not None:
                    cmd += ["--adaptive-ci-width", str(facw)]
        return cmd

    def _write_family_report(self, fam, controls):
        report_fam = _unfiltered_family(fam)
        effective_controls = controls
        if fam.get("_unfiltered") is not None:
            index_path = Path(report_fam["manifests_dir"]) / "index.json"
            if index_path.is_file():
                all_controls = control_entries(report_fam, json.loads(index_path.read_text()))
                if report_fam.get("tier") == "fast":
                    runs = Path(report_fam["runs_dir"])
                    all_controls = [
                        e for e in all_controls if (runs / e["cell_id"] / "report.json").is_file()
                    ]
                seen_ids = {e["cell_id"] for e in all_controls}
                effective_controls = list(all_controls) + [
                    e for e in controls if e["cell_id"] not in seen_ids
                ]
        controls_report = self.control_verdicts(report_fam, effective_controls)
        target = Path(report_fam["results_dir"])
        target = target if target.is_absolute() else Path(self.camp["repo_root"]) / target
        target.mkdir(parents=True, exist_ok=True)
        (target / "report.md").write_text(render_report(self.cfg, report_fam, controls=controls_report))
        self.log(f"[{fam['name']}] report written: {target / 'report.md'}")

    def run_items(self, fam, items, sources, gpus, label):
        """Run (resumably) the cells in `items`, one per GPU in parallel. Returns {cell_id: final summary}."""
        runs = Path(fam["runs_dir"])
        runs.mkdir(parents=True, exist_ok=True)
        pending, results = list(items), {}
        python = self.cfg["env"][fam["candidate_env"]]["python"]
        retired = []

        def pop():
            with self.lock:
                return pending.pop(0) if pending else None

        def finish(cell_id, action, state, gpu=None):
            with self.lock:
                results[cell_id] = {"action": action, **state}
            self.log(f"[{fam['name']}] {label} {cell_id} gpu={gpu if gpu is not None else '-'} -> {action}"
                     + (f" ({state['status']}: {state.get('reason', '')})" if state.get("status") not in (None, "diagnostic_complete") else ""))

        def worker(gpu):
            while True:
                cell_id = pop()
                if cell_id is None:
                    return
                d = runs / cell_id
                full = fam.get("tier") == "full"
                state = classify(d, sources[cell_id], self.camp, self.host.now(), require_full_rounds=full)
                action = decide(state, len(aside_dirs(runs, cell_id)), self.camp)
                if action.startswith("skip") or action == "exhausted":
                    finish(cell_id, action, state)
                    continue
                if not self._gpu_idle(gpu):
                    self.log(f"[{fam['name']}] gpu{gpu}: foreign compute app appeared; retiring this GPU, never killing it")
                    with self.lock:
                        pending.insert(0, cell_id)
                        retired.append(gpu)
                    return
                if action in ("retry", "rerun"):
                    target = move_aside(runs, cell_id, state["status"], self.host)
                    self.log(f"[{fam['name']}] {label} {cell_id} gpu={gpu} {action}: moved aside -> {target.name}")
                env = self.gpu_env(gpu, fam)
                manifest = sources[cell_id]
                manifest_path = manifest["path"] if isinstance(manifest, dict) else str(manifest)
                cmd = self._cell_run_cmd(python, fam, label, manifest_path, d)
                self.log(f"[{fam['name']}] {label} {cell_id} gpu={gpu} start")
                t0 = self.host.now()
                result = self.host.execute(cmd, runs / f"{cell_id}.out", self.camp["cell_timeout_s"], env=env)
                new = classify(d, sources[cell_id], self.camp, self.host.now(), timed_out=result.get("timed_out", False),
                               require_full_rounds=full)
                if new["kind"] == "missing":
                    new = {"kind": "terminal", "status": "failed",
                           "reason": f"no run directory produced (rc={result.get('returncode')}); see {cell_id}.out"}
                self.log(f"[{fam['name']}] {label} {cell_id} gpu={gpu} ended rc={result.get('returncode')} "
                         f"timed_out={result.get('timed_out', False)} in {self.host.now() - t0:.0f}s")
                if new["kind"] == "retry" and len(aside_dirs(runs, cell_id)) < self.camp["max_retries"]:
                    with self.lock:
                        pending.append(cell_id)    # picked up again, classified retry -> moved aside -> run once more
                    self.log(f"[{fam['name']}] {cell_id}: {new['status']}, will retry once")
                    continue
                finish(cell_id, "ran", new, gpu)

        threads = [threading.Thread(target=worker, args=(g,), name=f"gpu{g}") for g in gpus]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        for cell_id in pending:
            results.setdefault(cell_id, {"action": "not_run", "kind": "missing", "status": "no idle GPU"})
        return results

    def run_families_shared_pool(self, prepared_families, gpus):
        """Schedule multiple families across a shared GPU pool without inter-family LPT tail barriers."""
        cond = threading.Condition(self.lock)
        exit_code = 0
        seq_counter = 0
        in_flight_paths: set[Path] = set()
        in_flight_count = 0
        gate_queue: list[dict] = []   # {"kind": "control"|"precheck", "fstate": st, "id": str, "run_path": Path}
        cell_queue: list[dict] = []   # sorted descending by cost: {"kind": "cell", "cost": int, "seq": int, ...}

        fam_states = []
        for idx, item in enumerate(prepared_families):
            fam, sources, controls, cells = item["fam"], item["sources"], item["controls"], item["cells"]
            selected = select_cells(fam)
            mode_of = {c["cell_id"]: c["mode"] for c in selected}
            cost_of = _cell_cost_map(selected)
            runs = Path(fam["runs_dir"])
            runs.mkdir(parents=True, exist_ok=True)
            fam_states.append({
                "idx": idx,
                "fam": fam,
                "runs": runs,
                "python": self.cfg["env"][fam["candidate_env"]]["python"],
                "sources": sources,
                "controls": controls,
                "raw_cells": cells,
                "mode_of": mode_of,
                "cost_of": cost_of,
                "prechecks": list(fam.get("prechecks") or ()),
                "precheck_outcomes": {},
                "stage": "gate_pending",   # gate_pending -> controls -> prechecks -> matrix -> done
                "pending_gate": 0,
                "pending_cells": 0,
                "cell_results": {},
            })

        def _enqueue_cells(st, blocked):
            nonlocal seq_counter, exit_code
            fam = st["fam"]
            runnable = [e for e in st["raw_cells"] if st["mode_of"][e["cell_id"]] not in blocked]
            runnable.sort(key=lambda e: st["cost_of"].get(e["cell_id"], 0), reverse=True)
            st["stage"] = "matrix"
            st["pending_cells"] = len(runnable)
            if not runnable:
                _finalize_matrix(st)
                return
            full = fam.get("tier") == "full"
            for e in runnable:
                cid = e["cell_id"]
                d = (st["runs"] / cid).resolve()
                state = classify(d, st["sources"][cid], self.camp, self.host.now(), require_full_rounds=full)
                action = decide(state, len(aside_dirs(st["runs"], cid)), self.camp)
                if action.startswith("skip") or action == "exhausted":
                    st["cell_results"][cid] = {"action": action, **state}
                    self.log(f"[{fam['name']}] cell {cid} gpu=- -> {action}"
                             + (f" ({state['status']}: {state.get('reason', '')})"
                                if state.get("status") not in (None, "diagnostic_complete") else ""))
                    st["pending_cells"] -= 1
                else:
                    seq_counter += 1
                    cell_queue.append({
                        "kind": "cell",
                        "cost": st["cost_of"].get(cid, 0),
                        "fam_idx": st["idx"],
                        "seq": seq_counter,
                        "fstate": st,
                        "id": cid,
                        "run_path": d,
                    })
            cell_queue.sort(key=lambda t: (-t["cost"], t["fam_idx"], t["seq"]))
            if st["pending_cells"] == 0:
                _finalize_matrix(st)

        def _finalize_matrix(st):
            nonlocal exit_code
            if st["stage"] == "done":
                return
            st["stage"] = "done"
            fam = st["fam"]
            results = st["cell_results"]
            bad = {k: v for k, v in results.items() if v.get("kind") != "complete"}
            self.log(f"[{fam['name']}] matrix finished: {len(results) - len(bad)}/{len(results)} complete; "
                     f"not complete: {len(bad)}")
            for cell_id, v in sorted(bad.items()):
                self.log(f"[{fam['name']}]   {cell_id}: {v.get('action')} {v.get('status')} {v.get('reason', '')}")
            exit_code = max(exit_code, 1 if bad else 0)
            self._write_family_report(fam, st["controls"])

        def _start_prechecks_or_matrix(st):
            nonlocal exit_code
            fam = st["fam"]
            if not st["prechecks"]:
                _enqueue_cells(st, set())
                return
            st["stage"] = "prechecks"
            st["pending_gate"] = len(st["prechecks"])
            for name in st["prechecks"]:
                state = self.precheck_state(fam, name)
                action = decide(state, len(aside_dirs(st["runs"], f"precheck-{name}")), self.camp)
                if action == "skip_complete":
                    self.log(f"[{fam['name']}] precheck {name}: already passed")
                    st["precheck_outcomes"][name] = True
                    st["pending_gate"] -= 1
                elif action in ("skip_terminal", "skip_in_progress", "exhausted"):
                    self.log(f"[{fam['name']}] precheck {name}: {action} ({state.get('status')}: {state.get('reason', '')})")
                    st["precheck_outcomes"][name] = False
                    st["pending_gate"] -= 1
                else:
                    gate_queue.append({
                        "kind": "precheck",
                        "fstate": st,
                        "id": name,
                        "run_path": (st["runs"] / f"precheck-{name}").resolve(),
                    })
            if st["pending_gate"] == 0:
                _finish_prechecks(st)

        def _finish_prechecks(st):
            nonlocal exit_code
            fam = st["fam"]
            blocked = set()
            for name in st["prechecks"]:
                ok = bool(st["precheck_outcomes"].get(name, False))
                if not ok:
                    blocked |= set(PRECHECKS[name]["modes"])
                    self.log(f"[{fam['name']}] PRECHECK FAILED/NOT RUN: {name}; "
                             f"modes {sorted(PRECHECKS[name]['modes'])} will not start")
                    exit_code = max(exit_code, 4)
            _enqueue_cells(st, blocked)

        def _finish_controls(st):
            nonlocal exit_code
            fam = st["fam"]
            verdicts = self.control_verdicts(fam, st["controls"])
            for v in verdicts:
                self.log(f"[{fam['name']}] control {v['cell_id']}: {'PASS' if v['ok'] else 'FAIL'} {v['text']}")
            if not all(v["ok"] for v in verdicts):
                self.log(f"[{fam['name']}] CONTROL GATE FAILED: matrix not started")
                exit_code = max(exit_code, 3)
                st["stage"] = "done"
                return
            _start_prechecks_or_matrix(st)

        def _promote_family(st):
            fam = st["fam"]
            controls = st["controls"] if fam["controls_first"] else []
            if not controls:
                _start_prechecks_or_matrix(st)
                return
            st["stage"] = "controls"
            st["pending_gate"] = len(controls)
            full = fam.get("tier") == "full"
            for e in controls:
                cid = e["cell_id"]
                d = (st["runs"] / cid).resolve()
                state = classify(d, st["sources"][cid], self.camp, self.host.now(), require_full_rounds=full)
                action = decide(state, len(aside_dirs(st["runs"], cid)), self.camp)
                if action.startswith("skip") or action == "exhausted":
                    self.log(f"[{fam['name']}] control {cid} gpu=- -> {action}"
                             + (f" ({state['status']}: {state.get('reason', '')})"
                                if state.get("status") not in (None, "diagnostic_complete") else ""))
                    st["pending_gate"] -= 1
                else:
                    gate_queue.append({
                        "kind": "control",
                        "fstate": st,
                        "id": cid,
                        "run_path": d,
                    })
            if st["pending_gate"] == 0:
                _finish_controls(st)

        # Unlock any families whose controls/prechecks are already satisfied on disk at startup;
        # also promote at least the first family so GPU workers have immediate work.
        with cond:
            for st in fam_states:
                if st["stage"] == "gate_pending":
                    controls = st["controls"] if st["fam"]["controls_first"] else []
                    controls_ready = all(
                        decide(
                            classify(st["runs"] / e["cell_id"], st["sources"][e["cell_id"]], self.camp, self.host.now(),
                                     require_full_rounds=(st["fam"].get("tier") == "full")),
                            len(aside_dirs(st["runs"], e["cell_id"])),
                            self.camp,
                        ).startswith("skip")
                        for e in controls
                    )
                    if controls_ready:
                        _promote_family(st)
            if not gate_queue and not cell_queue:
                nxt = next((s for s in fam_states if s["stage"] == "gate_pending"), None)
                if nxt is not None:
                    _promote_family(nxt)

        def _pop_available(queue):
            for idx_q, item in enumerate(queue):
                if item["run_path"] not in in_flight_paths:
                    return queue.pop(idx_q)
            return None

        def pop_task():
            nonlocal in_flight_count
            with cond:
                while True:
                    task = _pop_available(gate_queue)
                    if task is None:
                        task = _pop_available(cell_queue)
                    if task is None:
                        nxt = next((s for s in fam_states if s["stage"] == "gate_pending"), None)
                        if nxt is not None:
                            _promote_family(nxt)
                            continue
                    if task is not None:
                        in_flight_paths.add(task["run_path"])
                        in_flight_count += 1
                        return task
                    if in_flight_count == 0 and all(s["stage"] == "done" for s in fam_states):
                        cond.notify_all()
                        return None
                    cond.wait()

        def worker(gpu):
            nonlocal in_flight_count, seq_counter
            while True:
                task = pop_task()
                if task is None:
                    return
                st = task["fstate"]
                fam, runs, python = st["fam"], st["runs"], st["python"]
                requeued = False
                try:
                    if not self._gpu_idle(gpu):
                        self.log(f"[{fam['name']}] gpu{gpu}: foreign compute app appeared; retiring this GPU, never killing it")
                        with cond:
                            if task["kind"] == "cell":
                                cell_queue.append(task)
                                cell_queue.sort(key=lambda t: (-t["cost"], t["fam_idx"], t["seq"]))
                            else:
                                gate_queue.insert(0, task)
                            requeued = True
                        return
                    if task["kind"] == "precheck":
                        name = task["id"]
                        cell_id = f"precheck-{name}"
                        state = self.precheck_state(fam, name)
                        action = decide(state, len(aside_dirs(runs, cell_id)), self.camp)
                        if action == "skip_complete":
                            ok = True
                        elif action in ("skip_terminal", "skip_in_progress", "exhausted"):
                            ok = False
                        else:
                            if action == "retry":
                                move_aside(runs, cell_id, state["status"], self.host)
                            cmd = [python, "-m", PRECHECKS[name]["module"], "--output", str(runs / cell_id)]
                            self.log(f"[{fam['name']}] precheck {name} gpu={gpu} start ({PRECHECKS[name]['what']})")
                            res = self.host.execute(cmd, runs / f"{cell_id}.out", self.camp["cell_timeout_s"],
                                                    env=self.gpu_env(gpu, fam))
                            nstate = self.precheck_state(fam, name)
                            ok = nstate["kind"] == "complete"
                            self.log(f"[{fam['name']}] precheck {name}: {'PASS' if ok else 'FAIL'} "
                                     f"(rc={res.get('returncode')}, {nstate.get('status')}: {nstate.get('reason', '')})")
                        with cond:
                            st["precheck_outcomes"][name] = ok
                            st["pending_gate"] -= 1
                            if st["pending_gate"] == 0:
                                _finish_prechecks(st)
                    else:
                        label = task["kind"]
                        cell_id = task["id"]
                        d = runs / cell_id
                        full = fam.get("tier") == "full"
                        state = classify(d, st["sources"][cell_id], self.camp, self.host.now(), require_full_rounds=full)
                        action = decide(state, len(aside_dirs(runs, cell_id)), self.camp)
                        if action.startswith("skip") or action == "exhausted":
                            final_action, final_state, final_gpu = action, state, None
                        else:
                            if action in ("retry", "rerun"):
                                target = move_aside(runs, cell_id, state["status"], self.host)
                                self.log(f"[{fam['name']}] {label} {cell_id} gpu={gpu} {action}: moved aside -> {target.name}")
                            env = self.gpu_env(gpu, fam)
                            manifest = st["sources"][cell_id]
                            manifest_path = manifest["path"] if isinstance(manifest, dict) else str(manifest)
                            cmd = self._cell_run_cmd(python, fam, label, manifest_path, d)
                            self.log(f"[{fam['name']}] {label} {cell_id} gpu={gpu} start")
                            t0 = self.host.now()
                            res = self.host.execute(cmd, runs / f"{cell_id}.out", self.camp["cell_timeout_s"], env=env)
                            new = classify(d, st["sources"][cell_id], self.camp, self.host.now(),
                                           timed_out=res.get("timed_out", False), require_full_rounds=full)
                            if new["kind"] == "missing":
                                new = {"kind": "terminal", "status": "failed",
                                       "reason": f"no run directory produced (rc={res.get('returncode')}); see {cell_id}.out"}
                            self.log(f"[{fam['name']}] {label} {cell_id} gpu={gpu} ended rc={res.get('returncode')} "
                                     f"timed_out={res.get('timed_out', False)} in {self.host.now() - t0:.0f}s")
                            if new["kind"] == "retry" and len(aside_dirs(runs, cell_id)) < self.camp["max_retries"]:
                                with cond:
                                    if label == "cell":
                                        seq_counter += 1
                                        task["seq"] = seq_counter
                                        cell_queue.append(task)
                                        cell_queue.sort(key=lambda t: (-t["cost"], t["fam_idx"], t["seq"]))
                                    else:
                                        gate_queue.append(task)
                                    requeued = True
                                self.log(f"[{fam['name']}] {cell_id}: {new['status']}, will retry once")
                                continue
                            final_action, final_state, final_gpu = "ran", new, gpu
                        self.log(
                            f"[{fam['name']}] {label} {cell_id} gpu={final_gpu if final_gpu is not None else '-'} -> {final_action}"
                            + (f" ({final_state['status']}: {final_state.get('reason', '')})"
                               if final_state.get("status") not in (None, "diagnostic_complete") else "")
                        )
                        with cond:
                            if label == "control":
                                st["pending_gate"] -= 1
                                if st["pending_gate"] == 0:
                                    _finish_controls(st)
                            else:
                                st["cell_results"][cell_id] = {"action": final_action, **final_state}
                                st["pending_cells"] -= 1
                                if st["pending_cells"] == 0:
                                    _finalize_matrix(st)
                finally:
                    with cond:
                        in_flight_paths.discard(task["run_path"])
                        in_flight_count -= 1
                        cond.notify_all()

        threads = [threading.Thread(target=worker, args=(g,), name=f"gpu{g}") for g in gpus]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        # Drain any remaining families if 0 GPUs were available or all GPUs retired mid-run.
        with cond:
            for st in fam_states:
                if st["stage"] == "gate_pending":
                    _promote_family(st)
            for item in gate_queue:
                st = item["fstate"]
                if item["kind"] == "precheck":
                    self.log(f"[{st['fam']['name']}] precheck {item['id']}: no idle GPU, cannot run")
                    st["precheck_outcomes"][item["id"]] = False
            gate_queue.clear()
            for item in cell_queue:
                st = item["fstate"]
                st["cell_results"].setdefault(
                    item["id"], {"action": "not_run", "kind": "missing", "status": "no idle GPU"}
                )
            cell_queue.clear()
            for st in fam_states:
                if st["stage"] == "controls":
                    _finish_controls(st)
                if st["stage"] == "prechecks":
                    _finish_prechecks(st)
                if st["stage"] == "matrix":
                    for item in list(cell_queue):
                        if item["fstate"] is st:
                            st["cell_results"].setdefault(
                                item["id"], {"action": "not_run", "kind": "missing", "status": "no idle GPU"}
                            )
                            cell_queue.remove(item)
                    _finalize_matrix(st)
        return exit_code

    def run_fast_families(self, prepared_families, gpus):
        """Run `tier='fast'` families as one persistent `fast-probe` Python process per family."""
        exit_code = 0
        exit_lock = threading.Lock()
        pending = list(prepared_families)
        # LPT order across families by total runnable cell count so multi-GPU fast runs balance tails.
        pending.sort(key=lambda item: len(item["cells"]), reverse=True)

        def pop_family():
            with self.lock:
                return pending.pop(0) if pending else None

        def _prepare_fast_spec(fam, sources, raw_cells):
            runs = Path(fam["runs_dir"])
            runs.mkdir(parents=True, exist_ok=True)
            selected = select_cells(fam)
            by_id = {c["cell_id"]: c for c in selected}
            mode_rank = {m: i for i, m in enumerate(MODES)}
            # Group by (mode, phase, rows) so Inductor/CuTe caches stay hot and donated_buffer flips at most once.
            ordered = sorted(
                raw_cells,
                key=lambda e: (
                    mode_rank.get(by_id.get(e["cell_id"], {}).get("mode"), 99),
                    by_id.get(e["cell_id"], {}).get("phase") != "prefill",
                    int(by_id.get(e["cell_id"], {}).get("rows", 1)),
                    int(by_id.get(e["cell_id"], {}).get("kv_length") or 0),
                ),
            )
            results = {}
            to_run = []
            for e in ordered:
                cid = e["cell_id"]
                d = runs / cid
                state = classify(d, sources[cid], self.camp, self.host.now(), require_full_rounds=False)
                action = decide(state, len(aside_dirs(runs, cid)), self.camp)
                if action.startswith("skip") or action == "exhausted":
                    results[cid] = {"action": action, **state}
                    self.log(
                        f"[{fam['name']}] cell {cid} gpu=- -> {action}"
                        + (f" ({state['status']}: {state.get('reason', '')})"
                           if state.get("status") not in (None, "diagnostic_complete") else "")
                    )
                    continue
                if action in ("retry", "rerun"):
                    target = move_aside(runs, cid, state["status"], self.host)
                    self.log(f"[{fam['name']}] cell {cid} {action}: moved aside -> {target.name}")
                manifest = sources[cid]
                mpath = manifest["path"] if isinstance(manifest, dict) else str(manifest)
                to_run.append({"cell_id": cid, "manifest_path": mpath})
            return runs, results, to_run

        camp_matrix = campaign_expected_matrix(self.cfg)
        prepared_sources_by_family: dict[str, Mapping[str, object]] = {
            item["fam"]["name"]: item["sources"] for item in prepared_families
        }
        sibling_sources_cache: dict[str, dict[str, object]] = {}
        finalized_family_coverage: dict[str, dict] = {}
        written_summaries: dict[Path, dict] = {}

        def _resolve_sibling_family_sources(target_fam: dict) -> dict[str, object]:
            """Resolve verified current expected manifests for an unselected sibling family.

            Generates current source-pinned manifests into an ephemeral staging dir and retains
            only cells whose on-disk manifest already exists and matches current source pins.
            Any missing, stale, or unverifiable sibling cell yields ``None`` so ``classify()``
            marks existing runs ``stale`` rather than reusing unverified sibling evidence.
            """
            fname = target_fam["name"]
            if fname in sibling_sources_cache:
                return sibling_sources_cache[fname]
            full_target = _unfiltered_family(target_fam)
            fam_mans = Path(full_target["manifests_dir"])
            if not fam_mans.is_dir():
                sibling_sources_cache[fname] = {}
                return {}
            python = self.cfg["env"][full_target["candidate_env"]]["python"]
            kw = axis_kw(full_target)
            modes = tuple(full_target["modes"]) if full_target.get("modes") else None
            stage = Path(tempfile.mkdtemp(prefix="kbench-sibling-stage-"))
            try:
                from .manifests import generate
                generate(
                    full_target["family"],
                    full_target["model"],
                    stage,
                    python=python,
                    artifact_dir=full_target["artifact_dir"],
                    revision=self.host.revision(self.camp["repo_root"]),
                    controls=True,
                    max_output_bytes=full_target["max_output_bytes"],
                    rounds=None if full_target["rounds"] == "auto" else full_target["rounds"],
                    src_roots=[Path(self.camp["repo_root"]) / "src"],
                    modes=modes,
                    **kw,
                )
                staged_index = _load(stage / "index.json") or {}
                verified: dict[str, object] = {}
                for entry in staged_index.get("cells") or ():
                    cid = entry["cell_id"]
                    name = Path(entry["manifest"]).name
                    disk_manifest = fam_mans / name
                    staged_manifest = _load(stage / name)
                    if staged_manifest is None or not disk_manifest.is_file():
                        continue
                    disk_obj = _load(disk_manifest)
                    if disk_obj is None or _norm_manifest(disk_obj) != _norm_manifest(staged_manifest):
                        continue
                    verified[cid] = {"path": str(disk_manifest), "manifest": staged_manifest}
                sibling_sources_cache[fname] = verified
                return verified
            except Exception:
                sibling_sources_cache[fname] = {}
                return {}
            finally:
                shutil.rmtree(stage, ignore_errors=True)

        def _scan_family_coverage(target_fam: dict, fam_sources: Mapping[str, object] | None = None) -> dict:
            full_target = _unfiltered_family(target_fam)
            fam_runs = Path(full_target["runs_dir"])
            runnable = [c for c in select_cells(full_target) if c.get("support") != "not_applicable"]
            resolved_sources = (
                fam_sources
                if fam_sources is not None
                else prepared_sources_by_family.get(target_fam["name"])
            )
            if resolved_sources is None:
                resolved_sources = _resolve_sibling_family_sources(target_fam)
            done_cnt = 0
            failed_cnt = 0
            missing_cnt = 0
            stale_cnt = 0
            partial_cnt = 0
            now_ts = self.host.now()
            for spec in runnable:
                cid = spec["cell_id"]
                src = resolved_sources.get(cid)
                st = classify(fam_runs / cid, src, self.camp, now_ts, require_full_rounds=False)
                if st["kind"] == "complete" and not st.get("partial"):
                    rep = _load(fam_runs / cid / "report.json") or {}
                    ratio_val = (rep.get("ratio") or {}).get("candidate_over_baseline")
                    if (
                        isinstance(ratio_val, (int, float))
                        and not isinstance(ratio_val, bool)
                        and math.isfinite(float(ratio_val))
                        and float(ratio_val) > 0.0
                    ):
                        done_cnt += 1
                    else:
                        stale_cnt += 1
                elif st.get("partial") or st.get("status") == "partial_validation":
                    partial_cnt += 1
                    failed_cnt += 1
                elif st["kind"] == "missing":
                    missing_cnt += 1
                elif st["kind"] == "stale":
                    stale_cnt += 1
                else:
                    failed_cnt += 1
            exp_cnt = len(runnable)
            return {
                "expected_cells": exp_cnt,
                "collected_cells": done_cnt,
                "done_cells": done_cnt,
                "failed_cells": failed_cnt,
                "missing_cells": missing_cnt,
                "stale_cells": stale_cnt,
                "partial_validation_cells": partial_cnt,
                "coverage_complete": bool(
                    exp_cnt > 0
                    and done_cnt == exp_cnt
                    and failed_cnt == 0
                    and missing_cnt == 0
                    and stale_cnt == 0
                    and partial_cnt == 0
                ),
            }

        def _build_campaign_family_coverage(known: Mapping[str, dict]) -> dict[str, dict]:
            out_cov: dict[str, dict] = {}
            for entry in self.cfg.get("families") or ():
                if not entry.get("enabled", True):
                    continue
                fname = entry["name"]
                if fname in known:
                    out_cov[fname] = dict(known[fname])
                else:
                    out_cov[fname] = _scan_family_coverage(entry)
            return out_cov

        def _finalize_fast_family(fam, sources, controls, results):
            nonlocal exit_code
            runs = Path(fam["runs_dir"])
            existing_controls = [
                e for e in controls if (runs / e["cell_id"] / "report.json").is_file()
            ]
            bad = {
                k: v for k, v in results.items()
                if v.get("kind") != "complete" or v.get("partial")
            }
            self.log(
                f"[{fam['name']}] fast L0 matrix finished: {len(results) - len(bad)}/{len(results)} complete; "
                f"not complete: {len(bad)}"
            )
            for cid, v in sorted(bad.items()):
                self.log(f"[{fam['name']}]   {cid}: {v.get('action')} {v.get('status')} {v.get('reason', '')}")
            if bad:
                with exit_lock:
                    exit_code = max(exit_code, 1)
            # Refresh fast_l0_summary.json strictly by classifying every expected runnable cell of the
            # unfiltered family against its current manifest and verified raw report.json. Never resurrect
            # deleted or stale cells from prior fast_l0_summary.json entries, never drop partial_validation
            # flags, and record explicit campaign expected coverage so incomplete slices cannot be mistaken
            # for full certification.
            if results:
                summary_path = runs / "fast_l0_summary.json"
                full_fam = _unfiltered_family(fam)
                expected_runnable = [
                    spec for spec in select_cells(full_fam) if spec.get("support") != "not_applicable"
                ]
                expected_cell_ids = [spec["cell_id"] for spec in expected_runnable]
                merged_cells: list[dict] = []
                merged_done = 0
                merged_failed = 0
                merged_missing = 0
                merged_stale = 0
                merged_partial = 0
                now_ts = self.host.now()
                for spec in expected_runnable:
                    cid = spec["cell_id"]
                    src = sources.get(cid)
                    state = classify(runs / cid, src, self.camp, now_ts, require_full_rounds=False)
                    if state["kind"] == "complete" and not state.get("partial"):
                        rep = _load(runs / cid / "report.json") or {}
                        ratio_val = (rep.get("ratio") or {}).get("candidate_over_baseline")
                        if (
                            isinstance(ratio_val, (int, float))
                            and not isinstance(ratio_val, bool)
                            and math.isfinite(float(ratio_val))
                            and float(ratio_val) > 0.0
                        ):
                            merged_done += 1
                            merged_cells.append({
                                "cell_id": cid,
                                "status": "diagnostic_complete",
                                "validation": state.get("validation") or "full_output_round0",
                                "partial_validation": False,
                                "ratio": float(ratio_val),
                            })
                        else:
                            merged_stale += 1
                            merged_failed += 1
                            merged_cells.append({
                                "cell_id": cid,
                                "status": "stale",
                                "error": "missing or non-positive candidate_over_baseline ratio",
                            })
                    elif state.get("partial") or state.get("status") == "partial_validation":
                        rep = _load(runs / cid / "report.json") or {}
                        ratio_val = (rep.get("ratio") or {}).get("candidate_over_baseline")
                        valid_ratio = (
                            isinstance(ratio_val, (int, float))
                            and not isinstance(ratio_val, bool)
                            and math.isfinite(float(ratio_val))
                            and float(ratio_val) > 0.0
                        )
                        merged_partial += 1
                        merged_failed += 1
                        cell_rec: dict[str, object] = {
                            "cell_id": cid,
                            "status": "partial_validation",
                            "validation": state.get("validation") or rep.get("validation") or "partial_validation",
                            "partial_validation": True,
                            "error": state.get("reason") or rep.get("validation_reason") or "partial validation",
                        }
                        if valid_ratio:
                            cell_rec["ratio"] = float(ratio_val)
                        merged_cells.append(cell_rec)
                    elif cid in results and (results[cid].get("kind") != "complete" or results[cid].get("partial")):
                        res_state = results[cid]
                        if state["kind"] == "stale":
                            merged_stale += 1
                        merged_failed += 1
                        merged_cells.append({
                            "cell_id": cid,
                            "status": res_state.get("status") or state.get("status") or "failed",
                            "error": res_state.get("reason") or state.get("reason") or "",
                        })
                    elif state["kind"] == "missing":
                        merged_missing += 1
                    elif state["kind"] == "stale":
                        merged_stale += 1
                    else:
                        merged_failed += 1
                        merged_cells.append({
                            "cell_id": cid,
                            "status": state.get("status") or state["kind"],
                            "error": state.get("reason") or "",
                        })
                fam_expected_count = len(expected_runnable)
                fam_coverage_complete = bool(
                    fam_expected_count > 0
                    and merged_done == fam_expected_count
                    and merged_failed == 0
                    and merged_missing == 0
                    and merged_stale == 0
                    and merged_partial == 0
                )
                fam_cov_entry = {
                    "expected_cells": fam_expected_count,
                    "collected_cells": merged_done,
                    "done_cells": merged_done,
                    "failed_cells": merged_failed,
                    "missing_cells": merged_missing,
                    "stale_cells": merged_stale,
                    "partial_validation_cells": merged_partial,
                    "coverage_complete": fam_coverage_complete,
                }
                with self.lock:
                    finalized_family_coverage[fam["name"]] = fam_cov_entry
                    camp_cov_snapshot = _build_campaign_family_coverage(finalized_family_coverage)
                camp_complete = bool(camp_cov_snapshot) and all(
                    e["coverage_complete"] for e in camp_cov_snapshot.values()
                )
                collected_total = sum(e["collected_cells"] for e in camp_cov_snapshot.values())
                payload = {
                    "schema_version": 1,
                    "family": fam["name"],
                    "passed": fam_coverage_complete,
                    "coverage_complete": fam_coverage_complete,
                    "campaign_coverage_complete": camp_complete,
                    "total_cells": fam_expected_count,
                    "expected_cells": fam_expected_count,
                    "collected_cells": merged_done,
                    "done_cells": merged_done,
                    "failed_cells": merged_failed,
                    "missing_cells": merged_missing,
                    "stale_cells": merged_stale,
                    "partial_validation_cells": merged_partial,
                    "expected_cell_ids": expected_cell_ids,
                    "expected_total_cells": camp_matrix["expected_total_cells"],
                    "collected_total_cells": collected_total,
                    "expected_families": list(camp_matrix["expected_families"]),
                    "families": camp_cov_snapshot,
                    "cells": merged_cells,
                }
                write_json(summary_path, payload)
                with self.lock:
                    written_summaries[summary_path] = payload
            self._write_family_report(fam, existing_controls)

        if not gpus:
            for item in pending:
                fam, sources, controls, cells = item["fam"], item["sources"], item["controls"], item["cells"]
                _, results, to_run = _prepare_fast_spec(fam, sources, cells)
                for entry in to_run:
                    results[entry["cell_id"]] = {
                        "action": "not_run", "kind": "missing", "status": "no idle GPU",
                    }
                _finalize_fast_family(fam, sources, controls, results)
            return exit_code

        worker_errors = []

        def worker(gpu):
            nonlocal exit_code
            try:
                while True:
                    item = pop_family()
                    if item is None:
                        return
                    fam, sources, controls, cells = item["fam"], item["sources"], item["controls"], item["cells"]
                    runs, results, to_run = _prepare_fast_spec(fam, sources, cells)
                    if not to_run:
                        _finalize_fast_family(fam, sources, controls, results)
                        continue
                    if not self._gpu_idle(gpu):
                        self.log(f"[{fam['name']}] gpu{gpu}: foreign compute app appeared; retiring this GPU, never killing it")
                        with self.lock:
                            pending.insert(0, item)
                        return
                    python = self.cfg["env"][fam["candidate_env"]]["python"]
                    manifests_dir = Path(fam["manifests_dir"])
                    manifests_dir.mkdir(parents=True, exist_ok=True)
                    attempt = 0
                    current_batch = to_run
                    while current_batch:
                        spec_path = manifests_dir / "fast_probe_spec.json"
                        out_path = manifests_dir / "fast_probe_batch_summary.json"
                        write_json(spec_path, {
                            "schema_version": 1,
                            "family": fam["name"],
                            "runs_dir": str(runs),
                            "artifact_dir": str(fam["artifact_dir"]),
                            "rounds": int(self.camp.get("fast_adaptive_rounds") or 1),
                            "cells": current_batch,
                        })
                        cmd = [
                            python, "-m", "tools.kernel_benchmark", "fast-probe",
                            "--spec", str(spec_path), "--output", str(out_path),
                        ]
                        timeout_s = max(self.camp["cell_timeout_s"], 120 * len(current_batch))
                        self.log(f"[{fam['name']}] fast-probe gpu={gpu} start ({len(current_batch)} cells in 1 process)")
                        t0 = self.host.now()
                        res = self.host.execute(cmd, runs / "fast_probe.out", timeout_s, env=self.gpu_env(gpu, fam))
                        self.log(
                            f"[{fam['name']}] fast-probe gpu={gpu} ended rc={res.get('returncode')} "
                            f"timed_out={res.get('timed_out', False)} in {self.host.now() - t0:.1f}s"
                        )
                        retry_batch = []
                        for entry in current_batch:
                            cid = entry["cell_id"]
                            d = runs / cid
                            new = classify(
                                d, sources[cid], self.camp, self.host.now(),
                                timed_out=res.get("timed_out", False), require_full_rounds=False,
                            )
                            if new["kind"] == "missing":
                                new = {
                                    "kind": "terminal",
                                    "status": "failed",
                                    "reason": f"no run directory produced (rc={res.get('returncode')}); see fast_probe.out",
                                }
                            if (
                                new["kind"] == "retry"
                                and attempt < self.camp["max_retries"]
                                and len(aside_dirs(runs, cid)) < self.camp["max_retries"]
                            ):
                                target = move_aside(runs, cid, new["status"], self.host)
                                self.log(f"[{fam['name']}] {cid}: {new['status']}, moved aside -> {target.name} for retry")
                                retry_batch.append(entry)
                                continue
                            results[cid] = {"action": "ran", **new}
                        attempt += 1
                        current_batch = retry_batch
                    _finalize_fast_family(fam, sources, controls, results)
            except Exception as exc:
                self.log(f"[fast-gpu{gpu}] unhandled worker exception: {exc!r}\n{traceback.format_exc()}")
                with exit_lock:
                    exit_code = max(exit_code, 1)
                    worker_errors.append((gpu, exc))

        threads = [threading.Thread(target=worker, args=(g,), name=f"fast-gpu{g}") for g in gpus]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        if worker_errors:
            _, first_exc = worker_errors[0]
            raise first_exc
        for item in pending:
            fam, sources, controls, cells = item["fam"], item["sources"], item["controls"], item["cells"]
            _, results, to_run = _prepare_fast_spec(fam, sources, cells)
            for entry in to_run:
                results[entry["cell_id"]] = {"action": "not_run", "kind": "missing", "status": "no idle GPU"}
            _finalize_fast_family(fam, sources, controls, results)
        if len(written_summaries) > 1:
            final_camp_cov = _build_campaign_family_coverage(finalized_family_coverage)
            final_camp_complete = bool(final_camp_cov) and all(
                e["coverage_complete"] for e in final_camp_cov.values()
            )
            final_collected_total = sum(e["collected_cells"] for e in final_camp_cov.values())
            for spath, payload in written_summaries.items():
                payload["families"] = final_camp_cov
                payload["collected_total_cells"] = final_collected_total
                payload["campaign_coverage_complete"] = final_camp_complete
                write_json(spath, payload)
        return exit_code

    # -- controls
    def control_verdicts(self, fam, entries):
        runs, camp, out = Path(fam["runs_dir"]), self.camp, []
        for e in entries:
            report = _load(runs / e["cell_id"] / "report.json") or {}
            ratio = report.get("ratio")
            if report.get("status") != "diagnostic_complete" or not ratio:
                out.append({"cell_id": e["cell_id"], "control": e["control"], "ok": False,
                            "text": f"not resolved: status {report.get('status', 'missing')}"})
                continue
            lo, hi = ratio["confidence_95"]
            if e["control"] == "aa":
                if camp.get("aa_band") is not None:
                    a, b = camp["aa_band"]
                    ok = ratio["resolution"] == camp["aa_expect"] or (a <= lo and hi <= b)
                    want = f"resolution {camp['aa_expect']} or CI within [{a}, {b}]"
                else:
                    ok = ratio["resolution"] == camp["aa_expect"]
                    want = f"resolution must be {camp['aa_expect']}"
            else:
                a, b = camp["known_2x_band"]
                ok, want = a <= lo and hi <= b, f"CI within [{a}, {b}]"
            out.append({"cell_id": e["cell_id"], "control": e["control"], "ok": ok, "ratio": ratio["candidate_over_baseline"],
                        "ci": [lo, hi], "resolution": ratio["resolution"],
                        "text": f"{ratio['candidate_over_baseline']:.4f} [{lo:.4f}, {hi:.4f}] {ratio['resolution']}; {want}"})
        return out


def describe_plan(fam):
    """Log lines: runnable cells per mode/phase/routing/baseline, and the declared not_applicable cells."""
    cells = select_cells(fam)
    run = [c for c in cells if c.get("support") != "not_applicable"]
    tally = {}
    for c in run:
        key = (c["mode"], c["phase"], c.get("routing") or (c["variant"] if c["family"] == "gdn" else "-"), c.get("baseline") or c["candidate"])
        tally[key] = tally.get(key, 0) + 1
    lines = [f"[{fam['name']}] cells by mode/phase/routing/baseline: "
             + ", ".join(f"{'/'.join(k)}={v}" for k, v in sorted(tally.items()))]
    na = [c for c in cells if c.get("support") == "not_applicable"]
    describe = registry.hook(registry.entry(fam["family"], fam["model"]), "describe_not_applicable")
    if na and describe is not None:
        lines += describe(fam, na)
    elif na:
        lines.append(f"[{fam['name']}] not_applicable (declared, counted as covered, never run): {len(na)} "
                     f"({', '.join(sorted({str(c['length']) if c.get('axis') != 'all' else 'all lengths/concurrencies' for c in na}, key=lambda t: int(t) if t.isdigit() else -1))} x "
                     f"{', '.join(sorted({c['mode'] for c in na}))}): {na[0]['reason']}")
    return lines


def control_entries(fam, index):
    # A phase or mode filter drops controls for excluded phases/modes.
    if fam.get("_phase_excluded"):
        return []
    dropped_phases = [ph for ph in ("prefill", "decode") if fam.get("phases") and ph not in fam["phases"]]
    dropped_modes = [_MODE_SLUG[m] for m in MODES if fam.get("modes") and m not in fam["modes"]]
    return [e for e in index["cells"] if e.get("control") in fam["controls"]
            and not any(f"-{ph}-" in e["cell_id"] for ph in dropped_phases)
            and not any(f"-{ms}-" in e["cell_id"] for ms in dropped_modes)]


def cell_entries(fam, index):
    chosen = {c["cell_id"] for c in select_cells(fam)}
    return [e for e in index["cells"] if e["cell_id"] in chosen]


# --------------------------------------------------------------------------- report

def _fmt_fidelity(case, report):
    pairs = report.get("pairs") or []
    checks = ((pairs[0].get("fidelity") or {}).get("checks") if pairs else None) or []
    return "; ".join(f"{n}: {c['mae']:.1e}/{c['cosine']:.6f}/{c['max_abs']:.1e}"
                     for n, c in zip(output_names(case), checks)) or "-"


def _baseline_version(fam, runs, found):
    for r in found.values():
        if r["state"] == "done":
            rec = _load(Path(r["run"]) / "round-000-baseline.json") or {}
            v = rec.get("runtime", {}).get("versions", {}).get(fam["baseline_package"])
            if v:
                return v
    return "version unknown"


def _runtime_versions(found, packages):
    """'name version' for the packages recorded in the first completed cell's baseline round (report header evidence)."""
    for r in found.values():
        if r["state"] == "done":
            versions = (_load(Path(r["run"]) / "round-000-baseline.json") or {}).get("runtime", {}).get("versions", {})
            return ", ".join(f"{p} {versions[p]}" for p in packages if versions.get(p))
    return ""


REUSE_NOTE = ("`reuse`: in B and F+B both arms call QuACK grouped GEMMs for the large matmuls (gemm / varlen-K gemm), "
              "so ratios near 1 mostly measure the surrounding glue (permute, pointwise, combine, allocation), "
              "not a different GEMM kernel.")
BASELINE_VARIANT = {"sonic_moe": "fixed-K composition (TC_topk_router_metadata_triton + _UpProjection + _DownProjection)",
                    "sonic_moe_public": "public moe_general_routing_inputs (flat COO routing, varlen-K reduction path)",
                    "trtllm_moe": "FlashInfer TRTLLM-Gen BF16 fused MoE (trtllm_bf16_moe)"}


def _cell_cost_map(selected):
    return {
        c["cell_id"]: (
            (3 if c.get("mode") == "F+B" else (2 if c.get("mode") == "B" else 1))
            * int(c.get("rows", 1))
            * int(c.get("kv_length") or c.get("length", 1))
        )
        for c in selected
    }


def _summarize_acceptance_gates(rows, runs):
    """Count completed runnable cells across latency, decomposed peak-memory, and dual-gate criteria."""
    done_ratio_count = non_inf_ok = strict_ok = lat_ok = 0
    mem_count = mem_ok = mem_strict_ok = mem_legacy_ok = 0
    mem_detailed_count = mem_saved_ok = mem_transient_ok = 0
    dual_count = dual_ok = 0
    four_mib = 4 * 1024 * 1024

    records = []
    tail_by_series = {}
    for r in rows:
        if r.get("state") != "done":
            continue
        run_dir = Path(r["run"]) if r.get("run") else (runs / r["cell_id"])
        rep = _load(run_dir / "report.json") or _load(runs / r["cell_id"] / "report.json") or {}
        ratio_dict = rep.get("ratio") if isinstance(rep.get("ratio"), dict) else None
        if ratio_dict is None:
            if isinstance(r.get("ratio"), (int, float)) and isinstance(r.get("ci"), (list, tuple)) and r["ci"]:
                ratio_dict = {"candidate_over_baseline": r["ratio"], "confidence_95": r["ci"]}
            else:
                continue
        val = ratio_dict.get("candidate_over_baseline", r.get("ratio"))
        ci = ratio_dict.get("confidence_95", r.get("ci"))
        lo = ci[0] if isinstance(ci, (list, tuple)) and ci else None
        has_computed = ("non_inferior_1p5" in ratio_dict and ratio_dict["non_inferior_1p5"] is not None
                        and "strict_non_slower" in ratio_dict and ratio_dict["strict_non_slower"] is not None)
        if not has_computed and (val is None or lo is None):
            continue
        done_ratio_count += 1
        non_inf = ratio_dict.get("non_inferior_1p5")
        if non_inf is None:
            non_inf = bool(val < 1.015 or lo <= 1.015)
        if non_inf:
            non_inf_ok += 1
        strict = ratio_dict.get("strict_non_slower")
        if strict is None:
            strict = bool(val <= 1.0 or lo <= 1.0)
        if strict:
            strict_ok += 1
        cand_ms = ratio_dict.get("candidate_process_medians_ms")
        base_ms = ratio_dict.get("baseline_process_medians_ms")
        delta_us = (
            (statistics.median(cand_ms) - statistics.median(base_ms)) * 1e3
            if isinstance(cand_ms, list) and cand_ms and isinstance(base_ms, list) and base_ms
            else None
        )
        lat_pass = bool(
            (val is not None and val <= 1.015)
            or (lo is not None and lo <= 1.015)
            or (delta_us is not None and delta_us <= 0.3)
        )
        if lat_pass:
            lat_ok += 1

        mem = rep.get("memory")
        if isinstance(mem, dict) and "candidate_active_peak_bytes" in mem and "baseline_active_peak_bytes" in mem:
            cand_b = int(mem["candidate_active_peak_bytes"])
            base_b = int(mem["baseline_active_peak_bytes"])
            has_detailed = all(
                k in mem
                for k in (
                    "candidate_saved_state_bytes",
                    "baseline_saved_state_bytes",
                    "candidate_transient_bytes",
                    "baseline_transient_bytes",
                )
            )
            base_saved = int(mem.get("baseline_saved_state_bytes", 0))
            base_out = int(mem.get("baseline_output_bytes", 0))
            cand_pw = int(mem.get("candidate_persistent_workspace_bytes", 0))
            base_pw = int(mem.get("baseline_persistent_workspace_bytes", 0))
            cand_eff_active = (cand_b + cand_pw) if has_detailed else cand_b
            base_eff_active = (max(base_b, base_saved + base_out) + base_pw) if has_detailed else base_b
            series_key = (
                r.get("instance") or "",
                r.get("mode") or "",
                r.get("phase") or "",
                r.get("routing") or "",
                r.get("baseline") or "",
            )
            order_key = (int(r.get("rows") or 0), int(r.get("kv_length") or r.get("length") or 0))
            if has_detailed:
                prev = tail_by_series.get(series_key)
                if prev is None or order_key > prev[0]:
                    tail_by_series[series_key] = (order_key, cand_eff_active, base_eff_active)
            records.append((lat_pass, mem, cand_b, base_b, has_detailed, series_key))

    def _within(cand: int, base: int, ratio: float, slack: int) -> bool:
        return bool((cand <= base * ratio) or ((cand - base) <= slack))

    series_tail_verdict = {
        skey: _within(tail_cand_b, tail_base_eff, MEM_TAIL_RATIO_LIMIT, MEM_TAIL_ABS_SLACK_BYTES)
        for skey, (_order_key, tail_cand_b, tail_base_eff) in tail_by_series.items()
    }
    mem_tail_series_count = len(series_tail_verdict)
    mem_tail_series_ok = sum(1 for ok in series_tail_verdict.values() if ok)

    for lat_pass, mem, cand_b, base_b, has_detailed, series_key in records:
        mem_count += 1
        delta_b = int(mem.get("active_peak_delta_bytes", cand_b - base_b))
        mratio = mem.get("active_peak_ratio")
        if mratio is None and base_b > 0:
            mratio = cand_b / base_b
        elif mratio is None and base_b == 0 and cand_b == 0:
            mratio = 1.0
        mem_strict = bool((mratio is not None and mratio <= 1.0) or cand_b <= base_b)
        if mem_strict:
            mem_strict_ok += 1
        mem_legacy = bool(
            (mratio is not None and mratio <= 1.015)
            or (base_b < four_mib and delta_b <= four_mib)
        )
        if mem_legacy:
            mem_legacy_ok += 1

        if has_detailed:
            mem_detailed_count += 1
            cand_saved = int(mem["candidate_saved_state_bytes"])
            base_saved = int(mem["baseline_saved_state_bytes"])
            saved_ok = _within(cand_saved, base_saved, MEM_SAVED_RATIO_LIMIT, MEM_SAVED_ABS_SLACK_BYTES)
            if saved_ok:
                mem_saved_ok += 1
            cand_work = int(mem["candidate_transient_bytes"]) + int(mem.get("candidate_persistent_workspace_bytes", 0))
            base_work = int(mem["baseline_transient_bytes"]) + int(mem.get("baseline_persistent_workspace_bytes", 0))
            series_tail_ok = series_tail_verdict.get(series_key, True)
            trans_direct_ok = _within(cand_work, base_work, MEM_TRANSIENT_RATIO_LIMIT, MEM_TRANSIENT_ABS_SLACK_BYTES)
            trans_const_chunk_ok = bool((cand_work <= MEM_CHUNK_CONST_CAP_BYTES) and series_tail_ok)
            trans_ok = trans_direct_ok or trans_const_chunk_ok
            if trans_ok:
                mem_transient_ok += 1
            mem_pass = bool(saved_ok and trans_ok and series_tail_ok)
        else:
            mem_pass = mem_legacy

        if mem_pass:
            mem_ok += 1
        dual_count += 1
        if lat_pass and mem_pass:
            dual_ok += 1

    return {
        "done_ratio_count": done_ratio_count,
        "non_inf_ok": non_inf_ok,
        "strict_ok": strict_ok,
        "lat_ok": lat_ok,
        "mem_count": mem_count,
        "mem_ok": mem_ok,
        "mem_strict_ok": mem_strict_ok,
        "mem_legacy_ok": mem_legacy_ok,
        "mem_detailed_count": mem_detailed_count,
        "mem_saved_ok": mem_saved_ok,
        "mem_transient_ok": mem_transient_ok,
        "mem_tail_series_count": mem_tail_series_count,
        "mem_tail_series_ok": mem_tail_series_ok,
        "dual_count": dual_count,
        "dual_ok": dual_ok,
    }


def _summarize_ratio_passes(rows, runs):
    """Count completed runnable cells meeting non-inferiority (<= 1.015) and strict non-slower (<= 1.00)."""
    g = _summarize_acceptance_gates(rows, runs)
    return g["done_ratio_count"], g["non_inf_ok"], g["strict_ok"]


def render_report(cfg, fam, *, controls=None):
    runs = Path(fam["runs_dir"])
    selected = {c["cell_id"] for c in select_cells(fam)}
    kw = {k: tuple(fam[k]) for k in ("lengths", "concurrencies", "kv_lengths", "baselines") if fam.get(k)}
    cov = coverage(fam["family"], fam["model"], runs, **kw)
    rows = [r for r in cov["cells"] if r["cell_id"] in selected]
    found = scan_runs(runs)
    version = _baseline_version(fam, runs, found)
    extra = _runtime_versions(found, ("nvidia-cublas", "deep-gemm")) if fam["family"] == "linear" else ""
    counts = {s: sum(r["state"] == s for r in rows) for s in ("done", "failed", "missing", "not_applicable")}
    partial = [r["cell_id"] for r in rows if r.get("status") == "partial_validation"]
    asides = sum(len(aside_dirs(runs, r["cell_id"])) for r in rows)
    gates = _summarize_acceptance_gates(rows, runs)
    done_ratio_count = gates["done_ratio_count"]
    non_inf_ok, strict_ok, lat_ok = gates["non_inf_ok"], gates["strict_ok"], gates["lat_ok"]
    mem_count, mem_ok, mem_strict_ok = gates["mem_count"], gates["mem_ok"], gates["mem_strict_ok"]
    mem_legacy_ok = gates["mem_legacy_ok"]
    mem_det = gates["mem_detailed_count"]
    mem_saved_ok, mem_trans_ok = gates["mem_saved_ok"], gates["mem_transient_ok"]
    tail_cnt, tail_ok = gates["mem_tail_series_count"], gates["mem_tail_series_ok"]
    dual_count, dual_ok = gates["dual_count"], gates["dual_ok"]
    non_inf_pct = (100.0 * non_inf_ok / done_ratio_count) if done_ratio_count else 0.0
    strict_pct = (100.0 * strict_ok / done_ratio_count) if done_ratio_count else 0.0
    lat_pct = (100.0 * lat_ok / done_ratio_count) if done_ratio_count else 0.0
    mem_pct = (100.0 * mem_ok / mem_count) if mem_count else 0.0
    mem_strict_pct = (100.0 * mem_strict_ok / mem_count) if mem_count else 0.0
    dual_pct = (100.0 * dual_ok / dual_count) if dual_count else 0.0
    is_moe = fam["family"] == "moe"
    is_linear = fam["family"] == "linear"
    is_gdn = fam["family"] == "gdn"
    has_sonic_pub = is_moe and (not fam.get("baselines") or "sonic_moe_public" in fam["baselines"])
    if mem_det > 0:
        saved_pct = 100.0 * mem_saved_ok / mem_det
        trans_pct = 100.0 * mem_trans_ok / mem_det
        tail_pct = (100.0 * tail_ok / tail_cnt) if tail_cnt else 0.0
        legacy_pct = (100.0 * mem_legacy_ok / mem_count) if mem_count else 0.0
        mem_bullets = [
            f"- peak memory acceptable (saved <= 1.015/+4 MiB, transient <= 1.05/+64 MiB or <= 1 GiB const-chunk, tail max_M <= 1.05): "
            f"{mem_ok}/{mem_count} ({mem_pct:.2f}%); strict (<= 1.00): {mem_strict_ok}/{mem_count} ({mem_strict_pct:.2f}%)",
            f"- peak memory breakdown: saved_state {mem_saved_ok}/{mem_det} ({saved_pct:.2f}%); "
            f"transient {mem_trans_ok}/{mem_det} ({trans_pct:.2f}%); "
            f"tail max_M series {tail_ok}/{tail_cnt} ({tail_pct:.2f}%); "
            f"legacy active<=1.015: {mem_legacy_ok}/{mem_count} ({legacy_pct:.2f}%)",
        ]
    elif mem_count:
        mem_bullets = [
            f"- peak memory acceptable (ratio <= 1.015 or (base < 4 MiB and delta <= +4 MiB)): "
            f"{mem_ok}/{mem_count} ({mem_pct:.2f}%); strict (<= 1.00): {mem_strict_ok}/{mem_count} ({mem_strict_pct:.2f}%)"
        ]
    else:
        mem_bullets = [
            "- peak memory acceptable (ratio <= 1.015 or (base < 4 MiB and delta <= +4 MiB)): - (no memory receipts)"
        ]
    dual_bullet = (
        f"- dual-gate acceptable (latency acceptable and peak memory acceptable): "
        f"{dual_ok}/{dual_count} ({dual_pct:.2f}%)"
        if dual_count
        else "- dual-gate acceptable (latency acceptable and peak memory acceptable): - (no memory receipts)"
    )
    out = [f"# Kernel benchmark report: {fam['name']}", "",
           f"Family `{fam['family']}`, model `{fam['model']}`. Runs: `{runs}`. Baseline: {fam['baseline_name']} "
           f"{version} (`{fam['baseline']}`{' and `sonic_moe_public`' if has_sonic_pub else ''}). "
           "Synthetic kernel diagnostics, not E2E or Gate 1/2 evidence.", "",
           "## Coverage summary", "",
           f"- required cells: {len(rows)}; done: {counts['done']}; failed: {counts['failed']}; missing: {counts['missing']}; "
           + (f"not_applicable (declared): {counts['not_applicable']}; " if counts['not_applicable'] else "")
           + f"complete: {counts['done'] + counts['not_applicable'] == len(rows)}",
           f"- done with partial validation counted as failed (round-0 output over `max_output_bytes`): {len(partial)}",
           f"- moved-aside (retried) run directories: {asides}",
           f"- non-inferiority (<= 1.015 band: ratio < 1.015 or 95% CI lo <= 1.015): "
           f"{non_inf_ok}/{done_ratio_count} ({non_inf_pct:.2f}%)",
           f"- strict non-slower (<= 1.00: ratio <= 1.00 or 95% CI lo <= 1.00): "
           f"{strict_ok}/{done_ratio_count} ({strict_pct:.2f}%)",
           f"- latency acceptable (ratio <= 1.015 or 95% CI lo <= 1.015 or delta <= +0.30 us): "
           f"{lat_ok}/{done_ratio_count} ({lat_pct:.2f}%)",
           *mem_bullets,
           dual_bullet]
    distinct_baselines = sorted({r.get("baseline") for r in rows if r["state"] != "not_applicable" and r.get("baseline")})
    if len(distinct_baselines) > 1:
        for b_name in distinct_baselines:
            b_rows = [r for r in rows if r.get("baseline") == b_name]
            b_done = sum(r["state"] == "done" for r in b_rows)
            b_gates = _summarize_acceptance_gates(b_rows, runs)
            b_rc, b_mc, b_dc = b_gates["done_ratio_count"], b_gates["mem_count"], b_gates["dual_count"]
            b_lat = f"{b_gates['lat_ok']}/{b_rc} ({100.0 * b_gates['lat_ok'] / b_rc:.2f}%)" if b_rc else "-"
            b_mem = f"{b_gates['mem_ok']}/{b_mc} ({100.0 * b_gates['mem_ok'] / b_mc:.2f}%)" if b_mc else "-"
            b_dual = f"{b_gates['dual_ok']}/{b_dc} ({100.0 * b_gates['dual_ok'] / b_dc:.2f}%)" if b_dc else "-"
            out.append(
                f"- baseline `{b_name}`: done {b_done}/{len(b_rows)}; latency acceptable: {b_lat}; "
                f"peak memory acceptable: {b_mem}; dual-gate acceptable: {b_dual}"
            )
    for r in rows:
        if r["state"] == "failed":
            out.append(f"- failed `{r['cell_id']}`: {r['status']}: {(r.get('error') or '')[:120]}")
    na = [r for r in rows if r["state"] == "not_applicable"]
    if na:
        out += ["", "## Not applicable (declared; counted as covered, never run)", "",
                "| cell | mode | length | reason |", "|---|---|---|---|"]
        out += [f"| `{r['cell_id']}` | {r['mode']} | {r['length']} | {r['reason']} |" for r in na]
    out += ["", "## Controls", ""]
    if controls:
        out += ["| control | cell | result | verdict |", "|---|---|---|---|"]
        out += [f"| {c['control']} | `{c['cell_id']}` | {c['text']} | {'PASS' if c['ok'] else 'FAIL'} |" for c in controls]
    else:
        out.append("No controls configured or run.")
    prechecks = fam.get("prechecks") or ()
    if prechecks:
        out += ["", "## Pre-checks", ""]
        for name in prechecks:
            result = _load(runs / f"precheck-{name}" / "result.json")
            verdict = "not run" if result is None else "PASS" if result.get("passed") is True else "FAIL"
            out.append(f"- `{name}` ({PRECHECKS[name]['what']}): {verdict}")
    groups = {}
    for r in rows:
        if r["state"] != "not_applicable":
            groups.setdefault((r["instance"], r["mode"], r["phase"], r.get("routing") or "", r.get("baseline") or ""), []).append(r)
    order, entry = {m: i for i, m in enumerate(MODES)}, registry.entry(fam["family"], fam["model"])
    for (instance, mode, phase, routing, baseline), cells in sorted(
            groups.items(), key=lambda kv: (kv[0][0], order[kv[0][1]], kv[0][2] != "prefill", kv[0][3], kv[0][4])):
        providers = sorted({c["candidate"] for c in cells})
        reuse_text = None
        report_hook = registry.hook(entry, "report_info")
        describe = registry.hook(entry, "report_describe", lambda instance: None)(instance)
        if report_hook is not None:
            info = report_hook(fam=fam, instance=instance, mode=mode, phase=phase,
                               routing=routing, baseline=baseline, version=version, extra=extra,
                               runs=runs, found=found)
            describe = info.get("describe") or describe
            blurb = info["blurb"]
            reuse_text = info.get("reuse")
            variants = ", ".join(
                f"`{p}`" + (f" ({BACKWARD_VARIANT[p]} backward)" if mode in ("B", "F+B") and p in BACKWARD_VARIANT else "")
                for p in providers)
            title = info.get("title") or (f"baseline `{baseline}`" if fam["family"] == "sliding_attention" and baseline else None)
        elif is_gdn:
            from .gdn import baseline_blurb
            variants = ", ".join(f"`{p}`" for p in providers)
            title = f"baseline `{baseline}`"
            blurb = baseline_blurb(baseline, runs, found, fam)
        elif is_linear:
            variants = f"`{providers[0]}`"
            title = None
            blurb = (f"Baseline: {fam['baseline_name']} (`{fam['baseline']}`, torch.nn.functional.linear) torch {version}"
                     + (f"; {extra}" if extra else "") + ".")
        elif fam["family"] == "attention":
            describe, blurb, reuse_text = attention.report_info(instance, mode, phase, baseline)
            variants, title = f"`{providers[0]}`", f"baseline `{baseline}`"
        elif fam["family"] in leaves.LEAF_FAMILIES:
            describe, blurb, reuse_text = leaves.report_info(fam["family"], instance, mode, baseline=baseline)
            variants = f"`{providers[0]}`"
            title = (
                f"baseline `{baseline}`"
                if baseline and (fam["family"] == "moe_route" or len(distinct_baselines) > 1)
                else None
            )
        elif is_moe:
            variants = f"`{providers[0]}`"
            title = f"routing `{routing}` / baseline `{baseline}`"
            blurb = f"Baseline: {fam['baseline_name']} {version}, {BASELINE_VARIANT[baseline]}."
        else:
            variants = ", ".join(
                f"`{p}`" + (f" ({BACKWARD_VARIANT[p]} backward)" if mode in ("B", "F+B") and p in BACKWARD_VARIANT else "")
                for p in providers)
            title = f"baseline `{baseline}`" if baseline and len(distinct_baselines) > 1 else None
            if baseline == QUACK_RMS_BASELINE:
                quack_ver = _runtime_versions(found, ("quack-kernels",)) or "quack-kernels version unknown"
                blurb = (
                    f"Baseline: Dao-AILab QuACK ({quack_ver}) (`quack_rms`: `quack.rmsnorm.rmsnorm_fwd`"
                    + (" / `rmsnorm_bwd`" if mode in ("B", "F+B") else "")
                    + ")."
                )
            else:
                blurb = f"Baseline: {fam['baseline_name']} {version} (`{fam['baseline']}`)."
            if leaves.is_heads({"family": "rms_norm", "instance": instance}):
                if baseline == QUACK_RMS_BASELINE:
                    blurb += (" Real strided HEADS layout (leaves.RMS_HEADS_SHAPES): the candidate gets the 3-D view; QuACK gets "
                              "`x.reshape(-1, 256).contiguous()` (a free view if dense, else a packing copy counted in its timed body).")
                else:
                    blurb += (" Real strided HEADS layout (leaves.RMS_HEADS_SHAPES): the candidate gets the 3-D view; Liger gets "
                              "`x.reshape(-1, 256)` (a free view where torch can merge the strides, else a packing copy counted in "
                              "its timed body).")
        out += ["", f"### {fam['family']} / {fam['model']} / instance `{instance}` ({describe}) / {mode} / {phase}"
                + (f" / {title}" if title else ""), "",
                f"Candidate provider: {variants}. {blurb}"]
        reuse = (is_moe and report_hook is None and mode in ("B", "F+B")) or reuse_text is not None
        if reuse:
            out += ["", reuse_text if reuse_text is not None else REUSE_NOTE]
        if is_linear and fam["model"] == "qwen35" and mode == "F+B":
            from .linear import FB_NOTE
            out += ["", FB_NOTE]
        if is_gdn and report_hook is None and mode in ("B", "F+B") and baseline == "fla_gdn":
            from .gdn import GDN_BWD_NOTE
            out += ["", GDN_BWD_NOTE]
        out += ["", "| M | length | conc | candidate | cand us | base us | ratio | 95% CI | resolution | pairs | "
                "cand mem MiB | base mem MiB | mem ratio | fidelity mae/cos/max | validation | status |",
                "|" + "---|" * 16]
        for c in sorted(cells, key=lambda c: (c["rows"], c.get("kv_length") or 0, c["candidate"])):
            # attention decode: the `length` column carries the KV length (the query length is 1)
            head = f"| {c['rows']} | {c.get('kv_length') or c['length']} | {c['concurrency']} | `{c['candidate']}` |"
            if "run" not in c:
                out.append(f"{head} - | - | - | - | - | - | - | - | - | - | - | {c['status']} |")
                continue
            rep, man = _load(Path(c["run"]) / "report.json") or {}, _load(Path(c["run"]) / "manifest.json") or {}
            x = rep.get("ratio")
            if not x:
                out.append(f"{head} - | - | - | - | - | - | - | - | - | {rep.get('validation', '-')} | "
                           f"{c['status']}: {(c.get('error') or '')[:80]} |")
                continue
            mem = rep.get("memory")
            if isinstance(mem, dict) and "candidate_active_peak_bytes" in mem and "baseline_active_peak_bytes" in mem:
                cand_mib = f"{mem['candidate_active_peak_bytes'] / (1024 * 1024):.2f}"
                base_mib = f"{mem['baseline_active_peak_bytes'] / (1024 * 1024):.2f}"
                mratio = mem.get("active_peak_ratio")
                mem_ratio = f"{mratio:.4f}" if isinstance(mratio, (int, float)) else "-"
            else:
                cand_mib = base_mib = mem_ratio = "-"
            us = lambda v: statistics.median(v) * 1e3
            out.append(f"{head} {us(x['candidate_process_medians_ms']):.2f} | {us(x['baseline_process_medians_ms']):.2f} | "
                       f"{x['candidate_over_baseline']:.4f} | [{x['confidence_95'][0]:.4f}, {x['confidence_95'][1]:.4f}] | "
                       f"{x['resolution']} | {x['process_pairs']} | {cand_mib} | {base_mib} | {mem_ratio} | "
                       f"{_fmt_fidelity(man.get('case', c), rep)} | "
                       f"{rep.get('validation')} | {c['status']}{' reuse' if reuse else ''} |")
    return "\n".join(out) + "\n"


# --------------------------------------------------------------------------- +1 cliff canary

def _canary_shape_label(spec: dict) -> str:
    if spec.get("kv_length") is not None:
        return f"B={spec['concurrency']},KV={spec['kv_length']}"
    return f"L={spec['length']}"


def canary_plus1_pairs(
    fam: dict,
    *,
    prefill_pairs: tuple[tuple[int, int], ...] = CANARY_PLUS1_PREFILL_PAIRS,
    decode_pairs: tuple[tuple[tuple[int, int], tuple[int, int]], ...] = CANARY_PLUS1_DECODE_PAIRS,
) -> list[dict]:
    """Build lightweight paired ``(L, L+1)`` prefill and ``(B, KV->KV+1)`` decode canary specs.

    Isolated from locked ``tier="full"`` and ``tier="fast"`` grids so ``coverage`` and
    canonical campaign manifests remain unchanged.
    """
    family, model = fam["family"], fam["model"]
    entry = registry.entry(family, model)
    axes = entry["axes"]
    allowed_modes = set(fam["modes"]) if fam.get("modes") else None
    allowed_phases = set(fam["phases"]) if fam.get("phases") else None
    allowed_instances = set(fam["instances"]) if fam.get("instances") else None

    fast_cells = [
        c for c in required_cells(family, model, tier="fast")
        if c.get("support") != "not_applicable"
        and (allowed_modes is None or c["mode"] in allowed_modes)
        and (allowed_phases is None or c["phase"] in allowed_phases)
        and (allowed_instances is None or c.get("instance") in allowed_instances)
    ]

    pairs: list[dict] = []
    if (allowed_phases is None or "prefill" in allowed_phases) and "lengths" in axes:
        prefill_by_mode: dict[str, str | None] = {}
        for c in fast_cells:
            if c["phase"] == "prefill" and c["mode"] not in prefill_by_mode:
                prefill_by_mode[c["mode"]] = c.get("instance")
        chosen_modes: list[str] = []
        if "F_inference" in prefill_by_mode:
            chosen_modes.append("F_inference")
        if "B" in prefill_by_mode:
            chosen_modes.append("B")
        elif "F+B" in prefill_by_mode:
            chosen_modes.append("F+B")
        elif not chosen_modes and "F_training" in prefill_by_mode:
            chosen_modes.append("F_training")
        for mode in chosen_modes:
            inst = prefill_by_mode[mode]
            mslug = _MODE_SLUG[mode]
            for base_len, plus1_len in prefill_pairs:
                pairs.append({
                    "pair_id": f"{fam['name']}-prefill-{mslug}-{base_len}_vs_{plus1_len}",
                    "family": family,
                    "model": model,
                    "phase": "prefill",
                    "mode": mode,
                    "instance": inst,
                    "base": {"length": int(base_len), "concurrency": 1, "kv_length": None},
                    "plus1": {"length": int(plus1_len), "concurrency": 1, "kv_length": None},
                })

    if (
        (allowed_phases is None or "decode" in allowed_phases)
        and "kv_lengths" in axes
        and (allowed_modes is None or "F_inference" in allowed_modes)
    ):
        decode_inst = next(
            (c.get("instance") for c in fast_cells if c["phase"] == "decode" and c["mode"] == "F_inference"),
            None,
        )
        if decode_inst is not None or any(c["phase"] == "decode" for c in fast_cells):
            for (b_base, kv_base), (b_p1, kv_p1) in decode_pairs:
                pairs.append({
                    "pair_id": f"{fam['name']}-decode-b{b_base}-kv{kv_base}_vs_{kv_p1}",
                    "family": family,
                    "model": model,
                    "phase": "decode",
                    "mode": "F_inference",
                    "instance": decode_inst,
                    "base": {"length": 1, "concurrency": int(b_base), "kv_length": int(kv_base)},
                    "plus1": {"length": 1, "concurrency": int(b_p1), "kv_length": int(kv_p1)},
                })
    return pairs


def evaluate_canary_plus1(
    pairs: list[dict],
    measurements: dict[str, dict],
    *,
    threshold: float = CANARY_PLUS1_THRESHOLD,
) -> dict:
    """Evaluate ``t(L+1) / t(L) <= threshold`` across paired ``+1`` cliff canary cells."""
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not math.isfinite(threshold) or threshold <= 0:
        raise CampaignError(f"canary threshold must be a finite positive number, got {threshold!r}")
    limit = float(threshold)
    rows: list[dict] = []
    passed_count = 0
    failed_count = 0
    max_ratio: float | None = None
    for pair in pairs:
        pid = pair["pair_id"]
        rec = measurements.get(pid)
        if not isinstance(rec, dict):
            failed_count += 1
            rows.append({**pair, "base_ms": None, "plus1_ms": None, "ratio": None,
                         "threshold": limit, "ok": False, "reason": "missing measurement"})
            continue
        if rec.get("error"):
            failed_count += 1
            rows.append({**pair, "base_ms": rec.get("base_ms"), "plus1_ms": rec.get("plus1_ms"),
                         "ratio": None, "threshold": limit, "ok": False, "reason": str(rec["error"])[:160]})
            continue
        base_ms = rec.get("base_ms")
        plus1_ms = rec.get("plus1_ms")
        if (
            isinstance(base_ms, bool) or isinstance(plus1_ms, bool)
            or not isinstance(base_ms, (int, float)) or not isinstance(plus1_ms, (int, float))
            or not math.isfinite(base_ms) or not math.isfinite(plus1_ms)
            or base_ms <= 0.0 or plus1_ms <= 0.0
        ):
            failed_count += 1
            rows.append({**pair, "base_ms": base_ms, "plus1_ms": plus1_ms, "ratio": None,
                         "threshold": limit, "ok": False, "reason": "non-finite or non-positive latency"})
            continue
        ratio = float(plus1_ms) / float(base_ms)
        max_ratio = ratio if max_ratio is None else max(max_ratio, ratio)
        ok = ratio <= limit
        if ok:
            passed_count += 1
            reason = ""
        else:
            failed_count += 1
            reason = f"t(L+1)/t(L)={ratio:.4f} exceeds {limit:.4f}"
        rows.append({
            **pair,
            "base_ms": float(base_ms),
            "plus1_ms": float(plus1_ms),
            "ratio": ratio,
            "threshold": limit,
            "ok": ok,
            "reason": reason,
        })
    checked = len(rows)
    return {
        "schema_version": 1,
        "threshold": limit,
        "passed": bool(checked > 0 and failed_count == 0),
        "total_pairs": len(pairs),
        "checked": checked,
        "passed_pairs": passed_count,
        "failed_pairs": failed_count,
        "max_ratio": max_ratio,
        "results": rows,
    }


def _canary_probe_subprocess_failure(probe_json: Mapping[str, object]) -> tuple[bool, str | None]:
    """Return ``(failed, error_message)`` if a saved canary probe receipt records subprocess failure."""
    saved_rc = probe_json.get("subprocess_returncode")
    saved_timed_out = bool(
        probe_json.get("subprocess_timed_out", False)
        or probe_json.get("timed_out", False)
    )
    saved_err = probe_json.get("subprocess_error")
    has_rc_failure = (
        saved_rc is not None
        and (isinstance(saved_rc, bool) or not isinstance(saved_rc, int) or saved_rc != 0)
    )
    if not (saved_timed_out or has_rc_failure or bool(saved_err)):
        return False, None
    err_parts: list[str] = []
    if saved_err:
        err_parts.append(str(saved_err))
    else:
        if saved_timed_out:
            err_parts.append("canary probe timed out")
        if has_rc_failure:
            err_parts.append(f"canary probe exited with rc={saved_rc}")
    return True, "; ".join(err_parts)


def evaluate_canary_plus1_runs(
    fam: dict,
    runs_dir: str | Path,
    *,
    threshold: float = CANARY_PLUS1_THRESHOLD,
) -> dict:
    """Evaluate ``t(L+1)/t(L) <= threshold`` from either a canary probe JSON or cell ``report.json`` dirs."""
    runs = Path(runs_dir)
    pairs = canary_plus1_pairs(fam)
    probe_path = runs / "canary_plus1_report.json"
    if probe_path.exists():
        probe_json = _load(probe_path)
        if not isinstance(probe_json, dict):
            verdict = evaluate_canary_plus1(pairs, {}, threshold=threshold)
            verdict["passed"] = False
            verdict["subprocess_error"] = "corrupt or unreadable canary_plus1_report.json"
            return verdict
        subproc_failed, subproc_err = _canary_probe_subprocess_failure(probe_json)
        meas = probe_json.get("measurements")
        if isinstance(meas, dict):
            verdict = evaluate_canary_plus1(pairs, meas, threshold=threshold)
        else:
            verdict = evaluate_canary_plus1(pairs, {}, threshold=threshold)
            verdict["passed"] = False
            subproc_failed = True
            subproc_err = subproc_err or "canary_plus1_report.json missing measurements"
        if probe_json.get("family") is not None:
            verdict["family"] = probe_json["family"]
        if probe_json.get("run_id") is not None:
            verdict["run_id"] = probe_json["run_id"]
        if "subprocess_returncode" in probe_json:
            verdict["subprocess_returncode"] = probe_json["subprocess_returncode"]
        if "subprocess_timed_out" in probe_json:
            verdict["subprocess_timed_out"] = bool(probe_json["subprocess_timed_out"])
        if subproc_failed:
            verdict["passed"] = False
            verdict["subprocess_error"] = subproc_err
        return verdict

    by_key: dict[tuple, float] = {}
    if runs.is_dir():
        for rep_path in sorted(runs.rglob("report.json")):
            rep = _load(rep_path)
            man = _load(rep_path.with_name("manifest.json"))
            if not isinstance(rep, dict) or not isinstance(man, dict):
                continue
            if rep.get("status") != "diagnostic_complete":
                continue
            ratio_obj = rep.get("ratio") or {}
            cand_ms = ratio_obj.get("candidate_process_medians_ms")
            if not isinstance(cand_ms, list) or not cand_ms:
                continue
            case = man.get("case") or {}
            key = (
                case.get("phase"),
                case.get("mode"),
                case.get("instance"),
                case.get("length"),
                case.get("concurrency"),
                case.get("kv_length"),
            )
            by_key[key] = float(statistics.median(cand_ms))

    measurements: dict[str, dict] = {}
    for pair in pairs:
        b, p1 = pair["base"], pair["plus1"]
        b_key = (pair["phase"], pair["mode"], pair["instance"], b["length"], b["concurrency"], b["kv_length"])
        p_key = (pair["phase"], pair["mode"], pair["instance"], p1["length"], p1["concurrency"], p1["kv_length"])
        if b_key in by_key and p_key in by_key:
            measurements[pair["pair_id"]] = {"base_ms": by_key[b_key], "plus1_ms": by_key[p_key]}
    return evaluate_canary_plus1(pairs, measurements, threshold=threshold)


def render_canary_plus1_report(fam_name: str, verdict: dict) -> str:
    """Render a concise Markdown summary for ``--canary-plus1`` cliff checks."""
    max_r = f"{verdict['max_ratio']:.4f}" if isinstance(verdict.get("max_ratio"), (int, float)) else "-"
    lines = [
        f"# Plus-1 Cliff Canary Report: {fam_name}",
        "",
        f"- threshold: `t(L+1) / t(L) <= {verdict['threshold']:.2f}`",
        f"- pairs passed: {verdict['passed_pairs']}/{verdict['checked']} (failed: {verdict['failed_pairs']})",
        f"- max ratio: `{max_r}`",
        f"- verdict: **{'PASS' if verdict['passed'] else 'FAIL'}**",
    ]
    if verdict.get("subprocess_error"):
        lines.append(f"- subprocess error: `{verdict['subprocess_error']}`")
    lines.extend([
        "",
        "| pair | phase | mode | base | plus1 | base us | plus1 us | t(L+1)/t(L) | verdict | note |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ])
    for row in verdict["results"]:
        b_us = f"{row['base_ms'] * 1e3:.2f}" if isinstance(row.get("base_ms"), (int, float)) else "-"
        p_us = f"{row['plus1_ms'] * 1e3:.2f}" if isinstance(row.get("plus1_ms"), (int, float)) else "-"
        r_str = f"{row['ratio']:.4f}" if isinstance(row.get("ratio"), (int, float)) else "-"
        lines.append(
            f"| `{row['pair_id']}` | {row['phase']} | {row['mode']} | "
            f"`{_canary_shape_label(row['base'])}` | `{_canary_shape_label(row['plus1'])}` | "
            f"{b_us} | {p_us} | {r_str} | {'PASS' if row['ok'] else 'FAIL'} | {row.get('reason', '')} |"
        )
    return "\n".join(lines) + "\n"


_CANARY_PAGED_ATTN_FAMILIES = frozenset({
    ("attention", "qwen35"),
    ("attention", "gemma4"),
    ("sliding_attention", "gemma4"),
    ("qsa", "qwen38"),
    ("qsa", "qwen4_35b"),
})


def has_canary_builder(pair: dict) -> bool:
    """Static check (CPU-only) that `_build_canary_callable` supports `(family, model, phase, mode)`."""
    family = pair.get("family")
    model = pair.get("model")
    phase = pair.get("phase")
    mode = pair.get("mode")
    inst = pair.get("instance")
    if phase not in ("prefill", "decode") or mode not in MODES:
        return False
    if phase == "decode" and mode != "F_inference":
        return False
    entry = registry.ENTRIES.get((family, model))
    if entry is None:
        return False
    if (family, model) in _CANARY_PAGED_ATTN_FAMILIES and (phase == "decode" or mode == "F_inference"):
        return True
    if registry.hook(entry, "prepare") is None or registry.hook(entry, "template") is None:
        return False
    from .__main__ import template
    from .adapters import provider_modules

    prep_mode = "F+B" if (family in ("linear", "o_projection") and mode == "B") else mode
    try:
        m = template(family, model=model, mode=prep_mode, instance=inst or "hidden")
        cand = m["arms"]["candidate"]["provider"].removesuffix("_twice")
        return bool(provider_modules(cand, m["case"]))
    except (KeyError, ValueError, NotImplementedError):
        return False


def validate_canary_plus1_pairs(fam: dict, pairs: list[dict]) -> None:
    """Fail closed (including under `--dry-run`) if any emitted `+1` canary pair lacks a builder."""
    if (fam["family"], fam["model"]) not in registry.ENTRIES:
        raise CampaignError(f"family {fam['name']}: unregistered ({fam['family']}, {fam['model']})")
    for pair in pairs:
        if not has_canary_builder(pair):
            raise CampaignError(
                f"family {fam['name']}: missing +1 canary builder for "
                f"({pair.get('family')}, {pair.get('model')}, {pair.get('phase')}, {pair.get('mode')})"
            )


def validate_fast_cells(fam: dict) -> None:
    """Statically verify every runnable `tier='fast'` cell resolves both candidate and baseline builders."""
    entry = registry.ENTRIES.get((fam["family"], fam["model"]))
    if entry is None or registry.hook(entry, "prepare") is None or registry.hook(entry, "template") is None:
        raise CampaignError(
            f"family {fam['name']}: missing fast L0 adapter builder for ({fam['family']}, {fam['model']})"
        )
    from .adapters import provider_modules

    for c in select_cells(fam):
        if c.get("support") == "not_applicable":
            continue
        case = {
            "model": c["model"],
            "mode": c["mode"],
            "family": c["family"],
            "phase": c["phase"],
            "instance": c.get("instance"),
        }
        base_prov = c.get("baseline") or fam["baseline"]
        try:
            cand_mods = provider_modules(c["candidate"].removesuffix("_twice"), case)
            base_mods = provider_modules(base_prov.removesuffix("_twice"), case)
        except (KeyError, ValueError, NotImplementedError) as exc:
            raise CampaignError(
                f"family {fam['name']}: missing provider modules for cell {c.get('cell_id')}: {exc}"
            ) from exc
        if not cand_mods or not base_mods:
            raise CampaignError(f"family {fam['name']}: empty provider_modules for cell {c.get('cell_id')}")


def _build_canary_callable(torch_mod, pair: dict, shape_spec: dict, device):
    """Return a zero-arg callable executing the candidate kernel for one canary shape."""
    family, model, phase, mode = pair["family"], pair["model"], pair["phase"], pair["mode"]
    length = int(shape_spec["length"])
    batch = int(shape_spec["concurrency"])
    kv_len = shape_spec.get("kv_length")

    if (family, model) == ("attention", "qwen35") and (phase == "decode" or mode == "F_inference"):
        from invariant_kernel.kernels.qwen35.fa4.runtime import Attention, Config, workspace_size_bytes

        cfg = Config()
        page_size = 64
        if phase == "decode":
            pages_per_req = (kv_len + page_size - 1) // page_size
            phys_cap = pages_per_req * page_size
            q = torch_mod.randn((batch, 1, 16, 256), device=device, dtype=torch_mod.bfloat16) * 0.5
            g = torch_mod.randn_like(q)
            k = torch_mod.randn((batch * pages_per_req, page_size, 2, 256), device=device, dtype=torch_mod.bfloat16) * 0.5
            v = torch_mod.randn_like(k)
            pt = torch_mod.arange(batch * pages_per_req, device=device, dtype=torch_mod.int32).view(batch, pages_per_req).contiguous()
            uk = torch_mod.full((batch,), kv_len, device=device, dtype=torch_mod.int32)
            ws_bytes = workspace_size_bytes(batch, 1, phys_cap, cfg.region_size)
            ws = torch_mod.empty(ws_bytes, device=device, dtype=torch_mod.uint8)
            out = torch_mod.empty_like(q)
            plan = Attention(
                q, k, v, gate=g, output=out, config=cfg,
                page_table=pt, seqused_k=uk, kv_capacity=phys_cap,
                workspace=ws, workspace_limit_bytes=max(1, ws_bytes),
            )
            return lambda: plan.run()
        pages = (length + page_size - 1) // page_size
        phys_cap = pages * page_size
        q = torch_mod.randn((1, length, 16, 256), device=device, dtype=torch_mod.bfloat16) * 0.5
        g = torch_mod.randn_like(q)
        k = torch_mod.randn((pages, page_size, 2, 256), device=device, dtype=torch_mod.bfloat16) * 0.5
        v = torch_mod.randn_like(k)
        pt = torch_mod.arange(pages, device=device, dtype=torch_mod.int32).unsqueeze(0).contiguous()
        uk = torch_mod.tensor([length], device=device, dtype=torch_mod.int32)
        out = torch_mod.empty_like(q)
        plan = Attention(
            q, k, v, gate=g, output=out, config=cfg,
            page_table=pt, seqused_k=uk, kv_capacity=phys_cap,
            workspace=None, workspace_limit_bytes=1 << 20,
        )
        return lambda: plan.run()

    if (family, model) == ("attention", "gemma4") and (phase == "decode" or mode == "F_inference"):
        from invariant_kernel.attention_config import GEMMA4_FULL_ATTENTION_REGION_SIZE
        from invariant_kernel.kernels.gemma4.attention.fa4.runtime import Attention, Config, workspace_size_bytes

        cfg = Config(region_size=GEMMA4_FULL_ATTENTION_REGION_SIZE, tile_n=32)
        page_size = 32
        if phase == "decode":
            pages_per_req = (kv_len + page_size - 1) // page_size
            phys_cap = pages_per_req * page_size
            q = torch_mod.randn((batch, 1, 16, 512), device=device, dtype=torch_mod.bfloat16) * 0.25
            k = torch_mod.randn((batch * pages_per_req, page_size, 2, 512), device=device, dtype=torch_mod.bfloat16) * 0.25
            v = torch_mod.randn_like(k)
            pt = torch_mod.arange(batch * pages_per_req, device=device, dtype=torch_mod.int32).view(batch, pages_per_req).contiguous()
            uq = torch_mod.ones((batch,), device=device, dtype=torch_mod.int32)
            uk = torch_mod.full((batch,), kv_len, device=device, dtype=torch_mod.int32)
            ws_bytes = workspace_size_bytes(batch, 1, phys_cap, cfg.region_size)
            ws = torch_mod.empty(ws_bytes, device=device, dtype=torch_mod.uint8)
            out = torch_mod.empty_like(q)
            plan = Attention(
                q, k, v, output=out, config=cfg,
                page_table=pt, seqused_q=uq, seqused_k=uk, kv_capacity=phys_cap,
                workspace=ws, workspace_limit_bytes=max(1, ws_bytes), validate_metadata=False,
            )
            return lambda: plan.run()
        pages = (length + page_size - 1) // page_size
        phys_cap = pages * page_size
        q = torch_mod.randn((1, length, 16, 512), device=device, dtype=torch_mod.bfloat16) * 0.25
        k = torch_mod.randn((pages, page_size, 2, 512), device=device, dtype=torch_mod.bfloat16) * 0.25
        v = torch_mod.randn_like(k)
        pt = torch_mod.arange(pages, device=device, dtype=torch_mod.int32).unsqueeze(0).contiguous()
        uk = torch_mod.tensor([length], device=device, dtype=torch_mod.int32)
        out = torch_mod.empty_like(q)
        plan = Attention(
            q, k, v, output=out, config=cfg,
            page_table=pt, seqused_k=uk, kv_capacity=phys_cap,
            route="virtual", workspace=None, validate_metadata=False,
        )
        return lambda: plan.run()

    if (family, model) == ("sliding_attention", "gemma4") and (phase == "decode" or mode == "F_inference"):
        page_size = 16
        if phase == "decode":
            from invariant_kernel.kernels.gemma4.swa.triton import (
                allocate_gemma4_swa_workspace,
                gemma4_swa_paged_forward,
            )

            pages_per_req = (kv_len + page_size - 1) // page_size
            q = torch_mod.randn((batch, 16, 256), device=device, dtype=torch_mod.bfloat16) * (256 ** -0.5)
            k = torch_mod.randn((batch * pages_per_req, page_size, 8, 256), device=device, dtype=torch_mod.bfloat16)
            v = torch_mod.randn_like(k)
            pt = torch_mod.arange(batch * pages_per_req, device=device, dtype=torch_mod.int32).view(batch, pages_per_req).contiguous()
            cu_q = torch_mod.arange(batch + 1, device=device, dtype=torch_mod.int32)
            seq_lens = torch_mod.full((batch,), kv_len, device=device, dtype=torch_mod.int32)
            ws = allocate_gemma4_swa_workspace(
                num_query_tokens=batch, max_query_len=1, max_seq_len=kv_len, device=device,
            )
            return lambda: gemma4_swa_paged_forward(
                q, k, v,
                query_start_loc=cu_q, seq_lens=seq_lens, block_table=pt,
                max_query_len=1, max_seq_len=kv_len, workspace=ws,
            )
        from invariant_kernel.kernels.gemma4.swa.paged_fused import gemma4_swa_paged_fused_forward

        pages = (length + page_size - 1) // page_size
        q = torch_mod.randn((length, 16, 256), device=device, dtype=torch_mod.bfloat16) * (256 ** -0.5)
        kc = torch_mod.randn((pages, page_size, 8, 256), device=device, dtype=torch_mod.bfloat16)
        vc = torch_mod.randn_like(kc)
        qsl = torch_mod.tensor([0, length], device=device, dtype=torch_mod.int32)
        sl = torch_mod.tensor([length], device=device, dtype=torch_mod.int32)
        bt = torch_mod.arange(pages, device=device, dtype=torch_mod.int32).unsqueeze(0).contiguous()
        return lambda: gemma4_swa_paged_fused_forward(
            q, kc, vc,
            query_start_loc=qsl, seq_lens=sl, block_table=bt,
            max_query_len=length, max_seq_len=length, scale=1.0,
        )

    if family == "qsa" and model in ("qwen38", "qwen4_35b") and (phase == "decode" or mode == "F_inference"):
        from invariant_kernel.kernels.qwen38.qsa.qsa import qwen38_qsa_fixed_sparse_paged_attention

        page_size = 64
        hq, hkv = (16, 2) if model == "qwen4_35b" else (6, 1)
        if phase == "decode":
            pages_per_req = (kv_len + page_size - 1) // page_size
            q = torch_mod.randn((batch, hq, 256), device=device, dtype=torch_mod.bfloat16) * (256 ** -0.5)
            gate = torch_mod.randn_like(q)
            kc = torch_mod.randn((batch * pages_per_req, page_size, hkv, 256), device=device, dtype=torch_mod.bfloat16)
            vc = torch_mod.randn_like(kc)
            if kv_len <= qwen38_qsa.TOKEN_TOPK:
                tok = torch_mod.arange(kv_len, dtype=torch_mod.int32)
            else:
                win_start = kv_len - qwen38_qsa.WINDOW_TOKENS
                tok = torch_mod.cat([
                    torch_mod.arange(qwen38_qsa.SINK_TOKENS, dtype=torch_mod.int32),
                    torch_mod.arange(win_start, kv_len, dtype=torch_mod.int32),
                ])
            row = torch_mod.full((qwen38_qsa.OUTPUT_WIDTH,), -1, dtype=torch_mod.int32)
            row[:tok.numel()] = tok
            routes = row.unsqueeze(0).expand(batch, -1).contiguous().to(device)
            bt = torch_mod.arange(batch * pages_per_req, device=device, dtype=torch_mod.int32).view(batch, pages_per_req).contiguous()
            t2r = torch_mod.arange(batch, device=device, dtype=torch_mod.int32)
            return lambda: qwen38_qsa_fixed_sparse_paged_attention(q, kc, vc, routes, bt, t2r) * torch_mod.sigmoid(gate)
        pages = (length + page_size - 1) // page_size
        q = torch_mod.randn((length, hq, 256), device=device, dtype=torch_mod.bfloat16) * (256 ** -0.5)
        gate = torch_mod.randn_like(q)
        kc = torch_mod.randn((pages, page_size, hkv, 256), device=device, dtype=torch_mod.bfloat16)
        vc = torch_mod.randn_like(kc)
        routes, _ = qwen38_qsa._build_heterogeneous_routes(torch_mod, length, device)
        bt = torch_mod.arange(pages, device=device, dtype=torch_mod.int32).unsqueeze(0).contiguous()
        t2r = torch_mod.zeros((length,), device=device, dtype=torch_mod.int32)
        return lambda: qwen38_qsa_fixed_sparse_paged_attention(q, kc, vc, routes, bt, t2r) * torch_mod.sigmoid(gate)

    if not has_canary_builder(pair):
        raise NotImplementedError(f"no direct +1 canary builder for ({family}, {model}, {phase}, {mode})")

    import importlib
    from . import adapters, gdn as gdn_adapter
    from .__main__ import template
    from ._bases import LinearCtx

    inst = pair.get("instance")
    linear_b_only = family in ("linear", "o_projection") and mode == "B"
    prep_mode = "F+B" if linear_b_only else mode
    m = template(family, model=model, mode=prep_mode, instance=inst or "hidden")
    if inst is not None:
        m["case"]["instance"] = inst
        shape_tbl = registry.shapes(registry.entry(family, model))
        if inst in shape_tbl:
            sh = shape_tbl[inst]
            if "width" in sh:
                m["case"]["width"] = sh["width"]
            elif "k" in sh:
                m["case"]["width"] = sh["k"]
            if "rows_per_token" in sh:
                m["case"]["rows_per_token"] = sh["rows_per_token"]
    m["case"].update(phase=phase, length=length, concurrency=batch)
    if kv_len is not None:
        m["case"]["kv_length"] = kv_len
    cand_prov = m["arms"]["candidate"]["provider"].removesuffix("_twice")
    gdn_adapter.ensure_paths(m["case"], provider=cand_prov)
    leaves.ensure_paths(m["case"])
    mod_names = adapters.provider_modules(cand_prov, m["case"])
    m["arms"]["candidate"]["files"] = {
        str(Path(importlib.import_module(mn).__file__).resolve()): "0" * 64
        for mn in mod_names
    }
    prepared = adapters.prepare(m, "candidate", copies=1, rotation_bytes=1 << 20)
    if linear_b_only:
        from invariant_kernel.integrations.transformers.controlled_linear import ControlledLinear

        x = prepared.inputs["x"]
        weight = prepared.inputs["weight"]
        dy = prepared.inputs["dy"]
        ctx0 = LinearCtx()
        flat = x.reshape(-1, x.shape[-1]).contiguous()
        ctx0.save_for_backward(flat, weight)
        ctx0.input_shape = x.shape
        fn = lambda: ControlledLinear.backward(ctx0, dy)[:2]
        fn._prepared = prepared
        return fn
    return prepared.run


def _time_canary_pair_cuda(torch_mod, fn_base, fn_plus1, *, warmup: int = 5, samples: int = 15) -> dict[str, float]:
    """Interleaved AB/BA CUDA-event timing of ``fn_base`` vs ``fn_plus1``."""
    for _ in range(warmup):
        fn_base()
        fn_plus1()
    torch_mod.cuda.synchronize()
    base_times: list[float] = []
    plus1_times: list[float] = []
    for idx in range(samples):
        order = (("base", fn_base, base_times), ("plus1", fn_plus1, plus1_times))
        if idx % 2 == 1:
            order = (order[1], order[0])
        for _, fn, bucket in order:
            ev0 = torch_mod.cuda.Event(enable_timing=True)
            ev1 = torch_mod.cuda.Event(enable_timing=True)
            ev0.record()
            fn()
            ev1.record()
            ev1.synchronize()
            bucket.append(float(ev0.elapsed_time(ev1)))
    return {
        "base_ms": float(statistics.median(base_times)),
        "plus1_ms": float(statistics.median(plus1_times)),
    }


def run_canary_plus1_probe(spec_path: str | Path, output_path: str | Path) -> dict:
    """GPU worker: time every ``(L, L+1)`` pair in ``spec_path`` and write the verdict JSON."""
    import gc
    import torch

    spec = json.loads(Path(spec_path).read_text())
    pairs = spec["pairs"]
    threshold = float(spec.get("threshold", CANARY_PLUS1_THRESHOLD))
    warmup = int(spec.get("warmup", 5))
    samples = int(spec.get("samples", 15))
    device = torch.device("cuda")
    measurements: dict[str, dict] = {}
    for pair in pairs:
        pid = pair["pair_id"]
        fn_base = fn_plus1 = None
        try:
            fn_base = _build_canary_callable(torch, pair, pair["base"], device)
            fn_plus1 = _build_canary_callable(torch, pair, pair["plus1"], device)
            measurements[pid] = _time_canary_pair_cuda(torch, fn_base, fn_plus1, warmup=warmup, samples=samples)
        except Exception as exc:
            measurements[pid] = {"error": f"{type(exc).__name__}: {exc}"}
        finally:
            del fn_base, fn_plus1
            gc.collect()
            torch.cuda.empty_cache()
    verdict = evaluate_canary_plus1(pairs, measurements, threshold=threshold)
    if spec.get("family") is not None:
        verdict["family"] = spec["family"]
    if spec.get("run_id") is not None:
        verdict["run_id"] = spec["run_id"]
    verdict["measurements"] = measurements
    write_json(output_path, verdict)
    return verdict


# --------------------------------------------------------------------------- single-process fast L0 probe

def _measure_fast_arm(
    torch_mod,
    prepared,
    meas_cfg: dict,
    *,
    arm: str,
    case: dict,
    stream,
    flush_fn,
    l2_bytes: int,
    pre_prep_allocated: int,
    max_output_bytes: int,
    capture_cpu_outputs: bool,
    on_eager_outputs=None,
    n_blocks: int = 3,
):
    from ._metrics import byte_metrics
    from ._input_cache import fast_output_digest
    from .measurement import cache_sizes, capture_body, choose_invocations, difference_samples, probe_call_memory, replay_ms
    from .runner import graph_exact_required
    from .stats import checked_difference_samples

    policy = meas_cfg["cache_policy"]
    cache_sizes(policy, l2_bytes, meas_cfg.get("l2_bytes", 0), meas_cfg.get("flush_bytes", 0))
    arm_flush = flush_fn if policy == "cold_l2" else (lambda: None)
    reset = lambda: None
    resets = getattr(prepared, "resets", None)

    n_warmup = 3
    stream.wait_stream(torch_mod.cuda.current_stream())
    w_begin = w_end = None
    with torch_mod.cuda.stream(stream), torch_mod.inference_mode():
        for i in range(n_warmup):
            arm_flush()
            if i == n_warmup - 1:
                w_begin = torch_mod.cuda.Event(enable_timing=True)
                w_end = torch_mod.cuda.Event(enable_timing=True)
                w_begin.record(stream)
                prepared.run()
                w_end.record(stream)
            else:
                prepared.run()
    torch_mod.cuda.current_stream().wait_stream(stream)
    torch_mod.cuda.synchronize()
    est_ms = float(w_begin.elapsed_time(w_end)) if (w_begin is not None and w_end is not None) else 0.1
    if not math.isfinite(est_ms) or est_ms <= 0.0:
        est_ms = 0.1

    mem_probe, probe_extra = probe_call_memory(
        torch_mod,
        stream,
        prepared,
        pre_prepare_allocated=pre_prep_allocated,
        capture_cpu_outputs=capture_cpu_outputs,
        max_output_bytes=max_output_bytes,
        digest_fn=fast_output_digest,
        on_eager_outputs=on_eager_outputs,
    )
    out_bytes = probe_extra["output_bytes"]
    out_contract = probe_extra["out_contract"]
    out_digest = probe_extra["out_digest"]
    cpu_outputs = probe_extra["cpu_outputs"]
    mem_rec = {
        k: mem_probe[k]
        for k in (
            "active_peak_bytes",
            "transient_bytes",
            "working_set_peak_bytes",
            "persistent_workspace_bytes",
            "single_input_bytes",
            "output_bytes",
            "saved_state_bytes",
        )
    }

    k = choose_invocations([max(est_ms, 1e-4)], 2.0, limit=128)
    full = torch_mod.cuda.CUDAGraph()
    graph_outs = capture_body(torch_mod, full, stream, prepared.runs, k, arm_flush, reset, prepared.repeat, resets)
    control = None
    if policy == "cold_l2" or resets:
        control = torch_mod.cuda.CUDAGraph()
        capture_body(torch_mod, control, stream, [lambda: ()], k, arm_flush, reset, prepared.repeat, resets)
    torch_mod.cuda.synchronize()

    if arm == "candidate":
        require_exact = graph_exact_required(case)
        flats = [t.reshape(-1) for t in prepared.mutable_inputs]
        saved0 = flats[0][0].clone()
        for x in flats:
            x[0].add_(1)
        full.replay()
        torch_mod.cuda.synchronize()
        copied = tuple(o.clone() for o in graph_outs)
        last = (k * prepared.repeat - 1) % len(prepared.runs)
        with torch_mod.inference_mode():
            if resets:
                resets[last]()
            eager = prepared.runs[last]()
        checks = [byte_metrics(a, b) for a, b in zip(copied, eager)]
        for x in flats:
            x[0].copy_(saved0)
        del copied, eager, saved0, flats
        torch_mod.cuda.synchronize()
        if require_exact and (len(checks) != len(graph_outs) or not all(c["exact"] for c in checks)):
            raise AssertionError(f"changed-input Graph mismatch: {checks}")
        if not require_exact and case.get("mode") == "F+B":
            if not (checks and checks[0].get("exact") and checks[0].get("equal") == checks[0].get("total")):
                raise RuntimeError(f"changed-input forward Graph mismatch in F+B: {checks[:1]}")

    time_ctrl = (lambda: replay_ms(torch_mod, control, stream)) if control is not None else (lambda: 0.0)
    time_full = lambda: replay_ms(torch_mod, full, stream)
    difference_samples(time_full, time_ctrl, 1, k)
    samples_per_block = 3 if est_ms >= 5.0 else 5
    blocks = []
    for _ in range(n_blocks):
        s, _, _ = difference_samples(time_full, time_ctrl, samples_per_block, k)
        if statistics.median(s) <= 0:
            k2 = min(512, max(k * 4, 64))
            del full, control, graph_outs
            full = torch_mod.cuda.CUDAGraph()
            graph_outs = capture_body(torch_mod, full, stream, prepared.runs, k2, arm_flush, reset, prepared.repeat, resets)
            control = None
            if policy == "cold_l2" or resets:
                control = torch_mod.cuda.CUDAGraph()
                capture_body(torch_mod, control, stream, [lambda: ()], k2, arm_flush, reset, prepared.repeat, resets)
            torch_mod.cuda.synchronize()
            k = k2
            time_ctrl = (lambda: replay_ms(torch_mod, control, stream)) if control is not None else (lambda: 0.0)
            time_full = lambda: replay_ms(torch_mod, full, stream)
            s, _, _ = difference_samples(time_full, time_ctrl, samples_per_block, k)
        checked_difference_samples(s)
        blocks.append(s)
    del full, control, graph_outs
    torch_mod.cuda.synchronize()
    return {
        "blocks": blocks,
        "k": k,
        "memory": mem_rec,
        "output_bytes": out_bytes,
        "output_contract": out_contract,
        "output_digest": out_digest,
        "cpu_outputs": cpu_outputs,
        "input_digest": prepared.input_digest,
        "route": prepared.route,
    }


def _verify_pins_memoized(pins_map: dict[str, str], verified_cache: dict[str, str]) -> None:
    from .contract import sha256

    for path_str, expected in pins_map.items():
        actual = verified_cache.get(path_str)
        if actual is None:
            p = Path(path_str)
            if not p.is_file():
                raise FileNotFoundError(f"pinned source missing: {path_str}")
            actual = sha256(p)
            verified_cache[path_str] = actual
        if actual != expected:
            raise ValueError(f"pinned source digest mismatch for {path_str}")


def _fast_probe_ratio_summary(
    cand_blocks: list[list[float]],
    base_blocks: list[list[float]],
    *,
    draws: int = 1000,
    seed: int = 0,
    cv_limit: float = 0.05,
    drift_limit: float = 0.05,
) -> dict:
    """Summarize paired L0 blocks for `fast-probe` (supports 1-round default as well as >=3 rounds)."""
    import random
    from .stats import checked_difference_samples, ratio_summary, stability, t_quantile_975

    pairs = list(zip(cand_blocks, base_blocks))
    if len(pairs) >= 3:
        return ratio_summary(
            pairs,
            draws=draws,
            seed=seed,
            cv_limit=cv_limit,
            drift_limit=drift_limit,
            min_pairs=3,
        )
    if not pairs:
        raise ValueError("fast-probe requires at least one paired block")
    cand_meds, base_meds, reasons = [], [], set()
    sample_logs: list[float] = []
    for a, b in pairs:
        ca = checked_difference_samples(a)
        cb = checked_difference_samples(b)
        cand_meds.append(statistics.median(ca))
        base_meds.append(statistics.median(cb))
        reasons.update(stability(ca, cv_limit=cv_limit, drift_limit=drift_limit)["retest_reasons"])
        reasons.update(stability(cb, cv_limit=cv_limit, drift_limit=drift_limit)["retest_reasons"])
        for va, vb in zip(ca, cb):
            if va > 0 and vb > 0:
                sample_logs.append(math.log(va / vb))
    mean_log = statistics.mean(math.log(a / b) for a, b in zip(cand_meds, base_meds))
    ratio_val = math.exp(mean_log)
    if len(sample_logs) >= 2:
        sd = statistics.stdev(sample_logs)
        half = t_quantile_975(len(sample_logs) - 1) * sd / math.sqrt(len(sample_logs))
    else:
        half = 0.0
    lo, hi = math.exp(mean_log - half), math.exp(mean_log + half)
    boot_src = sample_logs if sample_logs else [mean_log]
    rng = random.Random(seed)
    n_draws = max(100, int(draws))
    boot = sorted(math.exp(statistics.mean(rng.choices(boot_src, k=len(boot_src)))) for _ in range(n_draws))
    return {
        "candidate_over_baseline": ratio_val,
        "slowdown_percent": 100.0 * (ratio_val - 1.0),
        "confidence_95": [lo, hi],
        "interval": "within-round paired Student-t on log sample ratios (L0 fast-probe)",
        "resolution": "unresolved" if lo <= 1.0 <= hi else ("candidate_slower" if lo > 1.0 else "candidate_faster"),
        "non_inferior_1p5": bool(ratio_val < 1.015 or lo <= 1.015),
        "strict_non_slower": bool(ratio_val <= 1.0 or lo <= 1.0),
        "bootstrap_confidence_95_diagnostic": [
            boot[int(0.025 * (n_draws - 1))],
            boot[int(0.975 * (n_draws - 1))],
        ],
        "estimator": "geometric mean of paired L0 block-median ratios",
        "interval_unit": "within-round paired graph-difference sample",
        "bootstrap_draws": n_draws,
        "process_pairs": len(pairs),
        "candidate_process_medians_ms": cand_meds,
        "baseline_process_medians_ms": base_meds,
        "retest_reasons": sorted(reasons),
    }


def run_fast_probe(spec_path: str | Path, output_path: str | Path) -> dict:
    """Single-process-per-family GPU L0 sweep for `tier='fast'`."""
    import gc
    import traceback
    import torch
    from ._bases import Unsupported
    from ._input_cache import compare_tensor_sequences
    from .adapters import prepare
    from .contract import case_rows, fidelity_thresholds, validate_manifest
    from .measurement import device_l2, make_flush
    from .runner import expected_outputs, memory_summary, validate_fidelity
    from .worker import GpuContended, foreign_compute_apps, runtime_receipt

    spec = json.loads(Path(spec_path).read_text())
    runs_dir = Path(spec["runs_dir"])
    runs_dir.mkdir(parents=True, exist_ok=True)
    cells = spec.get("cells") or []
    n_rounds = max(1, int(spec.get("rounds") or 1))

    if not torch.cuda.is_available() or tuple(torch.cuda.get_device_capability()) not in ((10, 0), (10, 3)):
        raise Unsupported("fast-probe requires an available Blackwell SM100/SM103 device")

    if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "config"):
        torch._dynamo.config.cache_size_limit = max(128, getattr(torch._dynamo.config, "cache_size_limit", 8))
        if hasattr(torch._dynamo.config, "accumulated_cache_size_limit"):
            torch._dynamo.config.accumulated_cache_size_limit = max(
                256, getattr(torch._dynamo.config, "accumulated_cache_size_limit", 64)
            )

    runtime_rec = runtime_receipt(torch)
    l2_bytes = device_l2(torch)
    flush_fn, _flush_state = make_flush(torch, 2 * l2_bytes if l2_bytes > 0 else 0)
    stream = torch.cuda.Stream()
    verified_pins: dict[str, str] = {}
    prev_b_mode: bool | None = None

    done_cells = 0
    failed_cells = 0
    partial_validation_cells = 0
    cell_summaries: list[dict] = []

    for entry in cells:
        cid = entry["cell_id"]
        mpath = Path(entry["manifest_path"])
        cell_dir = runs_dir / cid
        cell_dir.mkdir(parents=True, exist_ok=True)
        m = validate_manifest(json.loads(mpath.read_text()))
        case = m["case"]
        mode = case.get("mode", "F_inference")
        is_b_mode = mode == "B"

        # Reset Dynamo / donated_buffer cleanly when entering or leaving standalone B-mode (flex_attention).
        if prev_b_mode is not None and prev_b_mode != is_b_mode:
            if hasattr(torch, "_dynamo"):
                torch._dynamo.reset()
        if hasattr(torch, "_functorch") and hasattr(torch._functorch, "config"):
            torch._functorch.config.donated_buffer = not is_b_mode
        prev_b_mode = is_b_mode
        if hasattr(torch.autograd, "graph") and hasattr(torch.autograd.graph, "set_override_stale_capture_stream"):
            torch.autograd.graph.set_override_stale_capture_stream(False)

        tmp_input_dir = Path(tempfile.mkdtemp(prefix="kbench-fast-in-"))
        prev_input_env = os.environ.get("KBENCH_CELL_INPUT_CACHE_DIR")
        os.environ["KBENCH_CELL_INPUT_CACHE_DIR"] = str(tmp_input_dir)

        write_json(cell_dir / "manifest.json", m)
        running_rep = {
            "schema_version": 1,
            "manifest_sha256": digest(m),
            "status": "running",
            "execution_mode": "fast_l0_single_process",
            "scope": "kernel synthetic L0 fast sweep; not E2E or tier='full' release certification",
            "comparison": m["comparison"],
            "cache_policy": m["measurement"]["cache_policy"],
            "main_table_eligible": False,
            "capped_rounds": n_rounds,
            "records": [],
            "pairs": [],
            "failures": [],
            "validation": "not_run",
            "control": m.get("control", "none"),
        }
        write_json(cell_dir / "report.json", running_rep)

        cand_prep = base_prep = None
        cand_res = None
        try:
            foreign = foreign_compute_apps(torch)
            if foreign:
                raise GpuContended(f"other compute processes on this GPU: {foreign}")
            for arm in ("candidate", "baseline"):
                _verify_pins_memoized(m["arms"][arm]["files"], verified_pins)

            policy = m["measurement"]["cache_policy"]
            rows = case_rows(case)
            if policy == "hot":
                copies = min(4, int(m["measurement"].get("input_copies", 1)))
                rot_bytes = min(1 << 30, int(m["measurement"].get("rotation_bytes", 1 << 30)))
            else:
                copies = 1 if rows >= 65536 else 2
                rot_bytes = 512 << 20

            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            pre_cand = int(torch.cuda.memory_allocated())
            torch.set_num_threads(min(16, os.cpu_count() or 16))
            cand_prep = prepare(m, "candidate", copies=copies, rotation_bytes=rot_bytes)
            torch.set_num_threads(1)
            cand_res = _measure_fast_arm(
                torch,
                cand_prep,
                m["measurement"],
                arm="candidate",
                case=case,
                stream=stream,
                flush_fn=flush_fn,
                l2_bytes=l2_bytes,
                pre_prep_allocated=pre_cand,
                max_output_bytes=m["max_output_bytes"],
                capture_cpu_outputs=True,
                n_blocks=n_rounds,
            )
            cand_cpu = cand_res["cpu_outputs"]
            cand_res["cpu_outputs"] = None
            del cand_prep
            cand_prep = None
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize()

            fidelity_holder: dict[str, object] = {"fidelity": None, "validation": "partial_validation"}

            def _check_fidelity_inline(base_outs, _out_b, base_contract, _out_dig):
                if [o["shape"] for o in cand_res["output_contract"]] != [o["shape"] for o in base_contract]:
                    raise ValueError("different visible output ABI between candidate and baseline")
                if cand_cpu is None:
                    fidelity_holder["validation"] = "partial_validation"
                    return
                declared = [
                    [{"shape": o["shape"], "dtype": o["dtype"]} for o in expected_outputs(case, m["arms"][a_name]["provider"])]
                    for a_name in ("candidate", "baseline")
                ]
                fid = compare_tensor_sequences(
                    cand_cpu,
                    base_outs,
                    m["fidelity"],
                    per_output=fidelity_thresholds(case, m["fidelity"]),
                    declared=declared,
                    expected_left_digest=cand_res["output_digest"],
                )
                validate_fidelity(m, fid)
                fidelity_holder["fidelity"] = fid
                fidelity_holder["validation"] = "full_output_round0"

            pre_base = int(torch.cuda.memory_allocated())
            torch.set_num_threads(min(16, os.cpu_count() or 16))
            base_prep = prepare(m, "baseline", copies=copies, rotation_bytes=rot_bytes)
            torch.set_num_threads(1)
            if base_prep.input_digest != cand_res["input_digest"]:
                raise ValueError("arms did not consume identical tensor bytes")
            base_res = _measure_fast_arm(
                torch,
                base_prep,
                m["measurement"],
                arm="baseline",
                case=case,
                stream=stream,
                flush_fn=flush_fn,
                l2_bytes=l2_bytes,
                pre_prep_allocated=pre_base,
                max_output_bytes=m["max_output_bytes"],
                capture_cpu_outputs=False,
                on_eager_outputs=_check_fidelity_inline,
                n_blocks=n_rounds,
            )
            del cand_cpu, base_prep
            base_prep = None

            foreign_after = foreign_compute_apps(torch)
            if foreign_after:
                raise GpuContended(f"other compute processes appeared during timing: {foreign_after}")

            m_written = {**m, "measurement": {**m["measurement"], "invocations_per_sample": cand_res["k"]}}
            write_json(cell_dir / "manifest.json", m_written)
            write_json(
                cell_dir / "round-000-baseline.json",
                {
                    "schema_version": 1,
                    "arm": "baseline",
                    "round": 0,
                    "status": "measured",
                    "runtime": runtime_rec,
                    "route": base_res["route"],
                },
            )
            t = m_written["measurement"]
            ratio = _fast_probe_ratio_summary(
                cand_res["blocks"],
                base_res["blocks"],
                draws=min(1000, int(t["bootstrap_draws"])),
                seed=m_written["seed"],
                cv_limit=t["cv_limit"],
                drift_limit=t["drift_limit"],
            )
            mem_sum = memory_summary([(cand_res["memory"], base_res["memory"])] * n_rounds)
            final_rep = {
                **running_rep,
                "manifest_sha256": digest(m_written),
                "status": "diagnostic_complete",
                "validation": fidelity_holder["validation"],
                "pairs": [{"round": 0, "fidelity": fidelity_holder["fidelity"]}] + [
                    {"round": r_idx, "fidelity": "in_memory_l0_sweep"}
                    for r_idx in range(1, n_rounds)
                ],
                "ratio": ratio,
            }
            if fidelity_holder["validation"] != "full_output_round0":
                final_rep["validation_reason"] = "round-0 outputs exceed max_output_bytes; timing kept"
            if mem_sum is not None:
                final_rep["memory"] = mem_sum
            write_json(cell_dir / "report.json", final_rep)
            if fidelity_holder["validation"] == "full_output_round0":
                done_cells += 1
                cell_summaries.append({
                    "cell_id": cid,
                    "status": "diagnostic_complete",
                    "validation": "full_output_round0",
                    "partial_validation": False,
                    "ratio": ratio["candidate_over_baseline"],
                })
            else:
                failed_cells += 1
                partial_validation_cells += 1
                cell_summaries.append({
                    "cell_id": cid,
                    "status": "partial_validation",
                    "validation": str(fidelity_holder["validation"]),
                    "partial_validation": True,
                    "ratio": ratio["candidate_over_baseline"],
                    "error": final_rep["validation_reason"],
                })
        except GpuContended as exc:
            failed_cells += 1
            err_rep = {
                **running_rep,
                "status": "incomplete",
                "error": str(exc),
                "failures": [{"round": 0, "arm": "worker", "status": "gpu_contended", "error": str(exc)}],
            }
            write_json(cell_dir / "report.json", err_rep)
            cell_summaries.append({"cell_id": cid, "status": "gpu_contended", "error": str(exc)})
            break
        except (Unsupported, NotImplementedError) as exc:
            failed_cells += 1
            err_rep = {
                **running_rep,
                "status": "incomplete",
                "error": str(exc),
                "failures": [{"round": 0, "arm": "worker", "status": "unsupported", "error": str(exc)}],
            }
            write_json(cell_dir / "report.json", err_rep)
            cell_summaries.append({"cell_id": cid, "status": "unsupported", "error": str(exc)})
        except Exception as exc:
            failed_cells += 1
            fstatus = "oom" if type(exc).__name__ == "OutOfMemoryError" else "failed"
            err_rep = {
                **running_rep,
                "status": "incomplete",
                "error": str(exc),
                "traceback": traceback.format_exc(),
                "failures": [{"round": 0, "arm": "worker", "status": fstatus, "error": str(exc)}],
            }
            write_json(cell_dir / "report.json", err_rep)
            cell_summaries.append({"cell_id": cid, "status": fstatus, "error": str(exc)})
        finally:
            if hasattr(torch.autograd, "graph") and hasattr(torch.autograd.graph, "set_override_stale_capture_stream"):
                torch.autograd.graph.set_override_stale_capture_stream(False)
            del cand_prep, base_prep, cand_res
            if prev_input_env is None:
                os.environ.pop("KBENCH_CELL_INPUT_CACHE_DIR", None)
            else:
                os.environ["KBENCH_CELL_INPUT_CACHE_DIR"] = prev_input_env
            shutil.rmtree(tmp_input_dir, ignore_errors=True)
            gc.collect()
            torch.cuda.empty_cache()

    summary = {
        "schema_version": 1,
        "family": spec.get("family"),
        "passed": failed_cells == 0 and partial_validation_cells == 0 and done_cells == len(cells),
        "total_cells": len(cells),
        "done_cells": done_cells,
        "failed_cells": failed_cells,
        "partial_validation_cells": partial_validation_cells,
        "cells": cell_summaries,
    }
    write_json(output_path, summary)
    return summary


def _campaign_canary_plus1(cfg, families, args, host, log) -> int:
    """Execute or dry-run ``campaign --canary-plus1`` in isolated ``*_canary_plus1`` directories."""
    threshold = getattr(args, "canary_threshold", CANARY_PLUS1_THRESHOLD)
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not math.isfinite(threshold)
        or threshold <= 0
    ):
        raise CampaignError(f"--canary-threshold must be a finite positive number, got {threshold!r}")
    threshold = float(threshold)
    camp = cfg["campaign"]
    exit_code = 0

    if args.report_only:
        for fam in families:
            verdict = evaluate_canary_plus1_runs(fam, fam["runs_dir"], threshold=threshold)
            target = (
                Path(args.report_output)
                if args.report_output
                else Path(fam["results_dir"]) / "canary_plus1_report.md"
            )
            if not target.is_absolute() and not args.report_output:
                target = Path(camp["repo_root"]) / target
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(render_canary_plus1_report(fam["name"], verdict))
            log(f"[{fam['name']}] canary-plus1 report written: {target} "
                f"({'PASS' if verdict['passed'] else 'FAIL'} {verdict['passed_pairs']}/{verdict['checked']})")
            if not verdict["passed"]:
                exit_code = 1
        return exit_code

    family_pairs: list[tuple[dict, list[dict]]] = []
    for fam in families:
        pairs = canary_plus1_pairs(fam)
        validate_canary_plus1_pairs(fam, pairs)
        family_pairs.append((fam, pairs))

    if args.dry_run:
        for fam, pairs in family_pairs:
            log(f"[{fam['name']}] canary-plus1 plan: {len(pairs)} pairs, threshold={threshold:.2f}, "
                f"runs_dir={fam['runs_dir']}, results_dir={fam['results_dir']}")
            for p in pairs:
                log(f"[{fam['name']}]   {p['pair_id']}: {_canary_shape_label(p['base'])} -> "
                    f"{_canary_shape_label(p['plus1'])} ({p['phase']}/{p['mode']})")
        return 0

    check_envs(cfg, families, host, log)

    gpus_arg = _parse_gpus_arg(args.gpus)
    engine = Campaign(cfg, host, log)
    gpus = engine.select_gpus(gpus_arg)
    if not gpus:
        raise CampaignError("no idle GPU available for --canary-plus1")

    pending_fams: list[tuple[dict, list[dict]]] = []
    for fam, pairs in family_pairs:
        if not pairs:
            log(f"[{fam['name']}] canary-plus1: 0 applicable pairs (skipped)")
        else:
            pending_fams.append((fam, pairs))

    if not pending_fams:
        return exit_code

    import queue as _queue

    q_work: _queue.Queue[tuple[dict, list[dict]]] = _queue.Queue()
    for item in pending_fams:
        q_work.put(item)

    lock = threading.Lock()
    active_gpus = gpus[: len(pending_fams)]
    worker_errors: list[tuple[int, Exception]] = []
    completed_families: set[str] = set()

    def _run_canary_worker(gpu: int) -> None:
        nonlocal exit_code
        try:
            while True:
                try:
                    fam, pairs = q_work.get_nowait()
                except _queue.Empty:
                    return
                runs = Path(fam["runs_dir"])
                manifests_dir = Path(fam["manifests_dir"])
                runs.mkdir(parents=True, exist_ok=True)
                manifests_dir.mkdir(parents=True, exist_ok=True)
                spec_path = manifests_dir / "canary_plus1_spec.json"
                out_path = runs / "canary_plus1_report.json"
                run_id = uuid.uuid4().hex
                # Remove any stale report before executing so a failed/timed-out probe cannot
                # pass on a prior run's canary_plus1_report.json.
                out_path.unlink(missing_ok=True)
                write_json(
                    spec_path,
                    {
                        "schema_version": 1,
                        "family": fam["name"],
                        "run_id": run_id,
                        "threshold": threshold,
                        "pairs": pairs,
                    },
                )
                python = cfg["env"][fam["candidate_env"]]["python"]
                cmd = [python, "-m", "tools.kernel_benchmark", "canary-plus1-probe",
                       "--spec", str(spec_path), "--output", str(out_path)]
                with lock:
                    log(f"[{fam['name']}] canary-plus1 gpu={gpu} start ({len(pairs)} pairs, threshold={threshold:.2f})")
                res = host.execute(cmd, runs / "canary_plus1.out", camp["cell_timeout_s"], env=engine.gpu_env(gpu, fam))
                rc = res.get("returncode") if isinstance(res, Mapping) else 1
                timed_out = bool(res.get("timed_out", False)) if isinstance(res, Mapping) else False
                probe_json = _load(out_path) if out_path.is_file() else None
                stale_reason: str | None = None
                if not isinstance(probe_json, dict) or not isinstance(probe_json.get("measurements"), dict):
                    stale_reason = "canary probe did not produce a fresh canary_plus1_report.json"
                    verdict = evaluate_canary_plus1(pairs, {}, threshold=threshold)
                elif probe_json.get("run_id") != run_id:
                    stale_reason = (
                        f"missing or stale canary_plus1_report.json run_id={probe_json.get('run_id')!r} "
                        f"!= expected {run_id!r}"
                    )
                    verdict = evaluate_canary_plus1(pairs, {}, threshold=threshold)
                else:
                    verdict = evaluate_canary_plus1(pairs, probe_json["measurements"], threshold=threshold)
                subproc_failed = timed_out or (rc is None) or (int(rc) != 0)
                if stale_reason is not None or subproc_failed:
                    verdict["passed"] = False
                    verdict["family"] = fam["name"]
                    verdict["run_id"] = run_id
                    verdict["subprocess_returncode"] = rc
                    verdict["subprocess_timed_out"] = timed_out
                    err_parts = []
                    if timed_out:
                        err_parts.append("canary probe timed out")
                    if rc is None or int(rc) != 0:
                        err_parts.append(f"canary probe exited with rc={rc}")
                    if stale_reason is not None:
                        err_parts.append(stale_reason)
                    verdict["subprocess_error"] = "; ".join(err_parts)
                    if isinstance(probe_json, dict) and isinstance(probe_json.get("measurements"), dict) and stale_reason is None:
                        verdict["measurements"] = probe_json["measurements"]
                    else:
                        verdict["measurements"] = {}
                    write_json(out_path, verdict)
                else:
                    verdict["family"] = fam["name"]
                    verdict["run_id"] = run_id
                    verdict["subprocess_returncode"] = 0
                    verdict["subprocess_timed_out"] = False
                    verdict["measurements"] = probe_json["measurements"]
                    write_json(out_path, verdict)
                target = Path(fam["results_dir"])
                target = target if target.is_absolute() else Path(camp["repo_root"]) / target
                target.mkdir(parents=True, exist_ok=True)
                (target / "canary_plus1_report.md").write_text(render_canary_plus1_report(fam["name"], verdict))
                with lock:
                    completed_families.add(fam["name"])
                    log(f"[{fam['name']}] canary-plus1 finished rc={rc} timed_out={timed_out} -> "
                        f"{'PASS' if verdict['passed'] else 'FAIL'} ({verdict['passed_pairs']}/{verdict['checked']}, "
                        f"max_ratio={verdict['max_ratio']})")
                    if not verdict["passed"] or subproc_failed or stale_reason is not None:
                        exit_code = max(exit_code, 1)
        except Exception as exc:
            with lock:
                log(f"[canary-gpu{gpu}] unhandled worker exception: {exc!r}\n{traceback.format_exc()}")
                exit_code = max(exit_code, 1)
                worker_errors.append((gpu, exc))

    if len(active_gpus) == 1:
        _run_canary_worker(active_gpus[0])
    else:
        threads = [
            threading.Thread(target=_run_canary_worker, args=(g,), name=f"canary-gpu{g}")
            for g in active_gpus
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    if worker_errors:
        _, first_exc = worker_errors[0]
        raise first_exc
    if len(completed_families) != len(pending_fams):
        exit_code = max(exit_code, 1)
    return exit_code


# --------------------------------------------------------------------------- command

def campaign_main(args, host=None, stdout=print):
    host = host or Host()
    canary_plus1 = bool(getattr(args, "canary_plus1", False))
    tier_override = getattr(args, "tier", None)
    if tier_override is not None and tier_override not in TIERS:
        raise CampaignError(f"--tier must be one of {list(TIERS)}")
    cfg = load_config(
        args.config,
        tier=tier_override,
        runs_dir=getattr(args, "runs_dir", None),
        manifests_dir=getattr(args, "manifests_dir", None),
        results_dir=getattr(args, "results_dir", None),
        canary_plus1=canary_plus1,
        kbench_root=getattr(args, "kbench_root", None),
        python=getattr(args, "python", None),
        venv=getattr(args, "venv", None),
        phase=getattr(args, "phase", None),
        concurrencies=getattr(args, "concurrencies", None),
    )
    camp = cfg["campaign"]
    if getattr(args, "no_fast_adaptive", False):
        camp["fast_adaptive_rounds"] = None
        camp["fast_adaptive_ci_width"] = None
    else:
        if getattr(args, "fast_adaptive_rounds", None) is not None:
            far = args.fast_adaptive_rounds
            if type(far) is not int or far < 1:
                raise CampaignError("--fast-adaptive-rounds must be an integer >= 1")
            camp["fast_adaptive_rounds"] = far
        if getattr(args, "fast_adaptive_ci_width", None) is not None:
            facw = args.fast_adaptive_ci_width
            if isinstance(facw, bool) or not isinstance(facw, (int, float)) or not (0.0 < float(facw) < 10.0):
                raise CampaignError("--fast-adaptive-ci-width must be a positive number")
            camp["fast_adaptive_ci_width"] = float(facw)
    if getattr(args, "fast_max_rounds", None) is not None:
        fmr = args.fast_max_rounds
        if type(fmr) is not int or fmr < 4:
            raise CampaignError("--fast-max-rounds must be an integer >= 4")
        camp["fast_max_rounds"] = fmr
    families = pick_families(cfg, args.family)
    log_path = None

    def log(msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        stdout(line)
        if log_path:
            with open(log_path, "a") as stream:
                stream.write(line + "\n")

    if not (args.report_only or args.dry_run):
        Path(camp["log_dir"]).mkdir(parents=True, exist_ok=True)
        log_path = Path(camp["log_dir"]) / f"campaign-{camp['name']}-{time.strftime('%Y%m%dT%H%M%S', time.gmtime(host.now()))}.log"
        log(f"log file: {log_path}")
    if canary_plus1:
        return _campaign_canary_plus1(cfg, families, args, host, log)
    gpus_arg = _parse_gpus_arg(args.gpus)
    engine, exit_code = Campaign(cfg, host, log), 0
    if args.report_only:
        for fam in families:
            report_fam = fam if args.report_output else _unfiltered_family(fam)
            controls = []
            index_path = Path(report_fam["manifests_dir"]) / "index.json"
            if index_path.is_file():
                cand_controls = control_entries(report_fam, json.loads(index_path.read_text()))
                if report_fam.get("tier") == "fast":
                    cand_controls = [
                        e for e in cand_controls
                        if (Path(report_fam["runs_dir"]) / e["cell_id"] / "report.json").is_file()
                    ]
                controls = engine.control_verdicts(report_fam, cand_controls)
            target = Path(args.report_output) if args.report_output else Path(report_fam["results_dir"]) / "report.md"
            if not target.is_absolute() and not args.report_output:
                target = Path(camp["repo_root"]) / target
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(render_report(cfg, report_fam, controls=controls))
            log(f"[{fam['name']}] report written: {target}")
        return 0
    for fam in families:
        if fam.get("tier") == "fast":
            validate_fast_cells(fam)
    if not args.dry_run:
        check_envs(cfg, families, host, log)
    from .manifests import pin_cache
    prepared_families = []
    total_planned_cells = 0
    explicit_cli_filter = (
        getattr(args, "phase", None) is not None or getattr(args, "concurrencies", None) is not None
    )
    with pin_cache():
        for fam in families:
            write = not args.dry_run
            sources, index, delta = sync_manifests(cfg, fam, host, log, write=write, accept_changes=args.accept_pin_changes)
            controls = control_entries(fam, index)
            cells = cell_entries(fam, index)
            runnable_selected = [c for c in select_cells(fam) if c.get("support") != "not_applicable"]
            if runnable_selected and not cells:
                raise CampaignError(
                    f"family {fam['name']}: selected {len(runnable_selected)} runnable cell(s) "
                    "but manifest index resolved 0 executable cells"
                )
            total_planned_cells += len(cells)
            for line in describe_plan(fam):
                log(line)
            if args.dry_run:
                if fam.get("tier") == "fast":
                    ids = [e["cell_id"] for e in cells]
                    plan = engine.plan(fam, ids, sources)
                    tally = {}
                    for cell_id, action, state in plan:
                        tally[action] = tally.get(action, 0) + 1
                        if action not in ("skip_complete",):
                            log(f"[{fam['name']}] plan cell {cell_id}: {action}"
                                + (f" ({state.get('status')}: {state.get('reason', '')})" if state.get("status") else ""))
                    log(f"[{fam['name']}] plan fast-probe L0 sweep: {len(ids)} cells in 1 process, {dict(sorted(tally.items()))}")
                    continue
                for name in fam.get("prechecks") or ():
                    state = engine.precheck_state(fam, name)
                    log(f"[{fam['name']}] plan precheck {name}: {decide(state, 0, camp)} before modes "
                        f"{'/'.join(PRECHECKS[name]['modes'])} ({PRECHECKS[name]['what']})")
                for label, entries in (("control", controls), ("cell", cells)):
                    ids = [e["cell_id"] for e in entries]
                    plan = engine.plan(fam, ids, sources)
                    tally = {}
                    for cell_id, action, state in plan:
                        tally[action] = tally.get(action, 0) + 1
                        if action not in ("skip_complete",):
                            log(f"[{fam['name']}] plan {label} {cell_id}: {action}" + (f" ({state.get('status')}: {state.get('reason', '')})"
                                                                                        if state.get("status") else ""))
                    log(f"[{fam['name']}] plan {label}s: {len(ids)} total, {dict(sorted(tally.items()))}")
                for v in engine.control_verdicts(fam, controls):
                    log(f"[{fam['name']}] existing control {v['cell_id']}: {'PASS' if v['ok'] else 'NOT PASSING'} {v['text']}")
                continue
            prepared_families.append({"fam": fam, "sources": sources, "controls": controls, "cells": cells})

    if explicit_cli_filter and not args.controls_only and total_planned_cells == 0:
        raise CampaignError(
            "explicit CLI filter (--phase/--concurrencies) resolved 0 executable cells across selected families"
        )

    if args.dry_run:
        return 0
    gpus = engine.select_gpus(gpus_arg)
    if not args.controls_only:
        fast_prepared = [item for item in prepared_families if item["fam"].get("tier") == "fast"]
        full_prepared = [item for item in prepared_families if item["fam"].get("tier") != "fast"]
        if fast_prepared:
            exit_code = max(exit_code, engine.run_fast_families(fast_prepared, gpus))
        if not full_prepared:
            return exit_code
        prepared_families = full_prepared
    if not args.controls_only and len(prepared_families) > 1:
        return max(exit_code, engine.run_families_shared_pool(prepared_families, gpus))

    for item in prepared_families:
        fam, sources, controls, cells = item["fam"], item["sources"], item["controls"], item["cells"]
        if fam["controls_first"] and controls:
            engine.run_items(fam, [e["cell_id"] for e in controls], sources, gpus, "control")
            verdicts = engine.control_verdicts(fam, controls)
            for v in verdicts:
                log(f"[{fam['name']}] control {v['cell_id']}: {'PASS' if v['ok'] else 'FAIL'} {v['text']}")
            if not all(v["ok"] for v in verdicts):
                log(f"[{fam['name']}] CONTROL GATE FAILED: matrix not started")
                exit_code = max(exit_code, 3)
                continue
        blocked = set()
        for name, ok in engine.run_prechecks(fam, gpus).items():
            if not ok:
                blocked |= set(PRECHECKS[name]["modes"])
                log(f"[{fam['name']}] PRECHECK FAILED/NOT RUN: {name}; modes {sorted(PRECHECKS[name]['modes'])} will not start")
                exit_code = max(exit_code, 4)
        if args.controls_only:
            continue
        selected = select_cells(fam)
        mode_of = {c["cell_id"]: c["mode"] for c in selected}
        cost_of = _cell_cost_map(selected)
        cells = [e for e in cells if mode_of[e["cell_id"]] not in blocked]
        cells.sort(key=lambda e: cost_of.get(e["cell_id"], 0), reverse=True)
        results = engine.run_items(fam, [e["cell_id"] for e in cells], sources, gpus, "cell")
        bad = {k: v for k, v in results.items() if v.get("kind") != "complete"}
        log(f"[{fam['name']}] matrix finished: {len(results) - len(bad)}/{len(results)} complete; "
            f"not complete: {len(bad)}")
        for cell_id, v in sorted(bad.items()):
            log(f"[{fam['name']}]   {cell_id}: {v.get('action')} {v.get('status')} {v.get('reason', '')}")
        exit_code = max(exit_code, 1 if bad else 0)
        engine._write_family_report(fam, controls)
    return exit_code
