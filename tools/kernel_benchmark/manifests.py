# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""One manifest per required cell, with real source pins. Local execution files, not evidence."""
from __future__ import annotations

import contextlib
import contextvars
import glob
import json
import math
from pathlib import Path
import subprocess

from . import contract, leaves, registry
from .adapters import provider_modules
from .contract import (DECODE_CACHE_POLICY, MOE_BASELINES, MOE_DECODE_INPUT_COPIES, MOE_ROTATION_BYTES,
                       QWEN35_MOE_SHAPES, moe_fidelity, rounds_for, sha256, validate_manifest, write_json)

ROOT = Path(__file__).resolve().parents[2]
MAX_OUTPUT_BYTES = 2 << 30
_DTYPE_BYTES = {"torch.bfloat16": 2, "torch.float32": 4, "torch.int32": 4}
_PIN_CACHE: contextvars.ContextVar[dict | None] = contextvars.ContextVar("kbench_pin_cache", default=None)


@contextlib.contextmanager
def pin_cache():
    """Scoped memoization for module_file()/sha256()/pins() across one generate() or manifest sync pass."""
    existing = _PIN_CACHE.get()
    if existing is not None:
        yield existing
        return
    cache = {"module_file": {}, "file_sha": {}, "pins": {}}
    token = _PIN_CACHE.set(cache)
    try:
        yield cache
    finally:
        _PIN_CACHE.reset(token)


def site_packages(python):
    found = sorted(glob.glob(str(Path(python).parent.parent / "lib/python3*/site-packages")))
    if found:
        return Path(found[0])
    # Virtual environments usually follow the glob above, but distro Python
    # can place packages under /usr/local or a dist-packages directory. Ask the
    # exact interpreter that will run the arms instead of inferring from its
    # executable path (notably ``/usr/bin/python`` may be a symlink).
    query = (
        "import json, site, sysconfig; "
        "print(json.dumps({"
        "'purelib': sysconfig.get_paths().get('purelib'), "
        "'platlib': sysconfig.get_paths().get('platlib'), "
        "'site': site.getsitepackages(), "
        "'user': site.getusersitepackages()"
        "}))"
    )
    try:
        receipt = json.loads(subprocess.check_output([str(python), "-c", query], text=True))
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        raise ValueError(f"cannot query site-packages for {python}; pass --site-packages") from exc
    candidates = [receipt.get("purelib"), receipt.get("platlib"), *(receipt.get("site") or [])]
    user = receipt.get("user")
    if isinstance(user, str):
        candidates.append(user)
    existing = [Path(value) for value in candidates if value and Path(value).is_dir()]
    if not existing:
        raise ValueError(f"cannot locate site-packages for {python}; pass --site-packages")
    return existing[0]


def module_file(name, site, src_roots=()):
    """Provider module source: this checkout's src/, any extra `src_roots` (campaign `repo_root`), then site-packages."""
    cache = _PIN_CACHE.get()
    key = (str(ROOT), name, str(site), tuple(str(r) for r in src_roots)) if cache is not None else None
    if key is not None and key in cache["module_file"]:
        return cache["module_file"][key]
    parts = name.split(".")
    relative = Path(*parts).with_suffix(".py")
    pkg_init = Path(*parts) / "__init__.py"
    for base in (ROOT / "src", *map(Path, src_roots), Path(site)):
        for candidate in (base / relative, base / pkg_init):   # module or package
            if candidate.is_file():
                if key is not None:
                    cache["module_file"][key] = candidate
                return candidate
    raise FileNotFoundError(f"{name} not found under {ROOT / 'src'} or {site}")


def _cached_resolved_sha256(path, cache):
    if cache is None:
        return str(Path(path).resolve()), sha256(path)
    raw = str(path)
    hit = cache["file_sha"].get(raw)
    if hit is None:
        resolved = str(Path(path).resolve())
        hit = cache["file_sha"].get(resolved)
        if hit is None:
            hit = (resolved, sha256(path))
            cache["file_sha"][resolved] = hit
        cache["file_sha"][raw] = hit
    return hit


def pins(provider, case, site, src_roots=()):
    """Absolute path -> SHA256 of every provider module the adapter imports, plus torch and triton."""
    from .gdn import extra_roots as gdn_extra_roots
    # e.g. the pinned FLA checkout (leaf families and GDN); deduplicated, order kept
    src_roots = tuple(dict.fromkeys((*src_roots, *leaves.extra_roots(case), *gdn_extra_roots(case))))
    mod_names = tuple(provider_modules(provider.removesuffix("_twice"), case))
    cache = _PIN_CACHE.get()
    pins_key = (str(ROOT), mod_names, str(site), tuple(str(r) for r in src_roots)) if cache is not None else None
    if pins_key is not None and pins_key in cache["pins"]:
        return dict(cache["pins"][pins_key])
    site_path = Path(site)
    files = [module_file(n, site_path, src_roots) for n in mod_names]
    files += [site_path / "torch/__init__.py", site_path / "triton/__init__.py"]
    # Resolved paths: the worker checks the resolved imported file, so a symlinked src/ must not change pins.
    out = dict(_cached_resolved_sha256(p, cache) for p in files)
    if pins_key is not None:
        cache["pins"][pins_key] = out
        return dict(out)
    return out


def git_revision():
    rev = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "-C", str(ROOT), "status", "--porcelain"], text=True).strip()
    return rev + ("+dirty-worktree" if dirty else "")


def expected_output_bytes(m):
    from .runner import expected_outputs
    return sum(math.prod(o["shape"]) * _DTYPE_BYTES[o["dtype"]]
               for o in expected_outputs(m["case"], m["arms"]["candidate"]["provider"]))


# Harness self-checks: (tag, control, mode, axis n, phase) plus the cell fields that differ from the entry's
# defaults. Candidate vs itself, one per mode family, on the hidden-state shape. Decode controls (M = 1 row) cover
# the regime where kernel time is near the eviction jitter; they gate the decode cells as the prefill ones gate prefill.
RMS_CONTROLS = (
    {"tag": "aa", "control": "aa", "mode": "F_inference", "n": 1024, "phase": "prefill", "instance": "hidden"},
    {"tag": "aa", "control": "aa", "mode": "F_training", "n": 1024, "phase": "prefill", "instance": "hidden"},
    {"tag": "aa", "control": "aa", "mode": "B", "n": 1024, "phase": "prefill", "instance": "hidden"},
    {"tag": "aa", "control": "aa", "mode": "F+B", "n": 1024, "phase": "prefill", "instance": "hidden"},
    {"tag": "2x", "control": "known_2x", "mode": "F_inference", "n": 65536, "phase": "prefill", "instance": "hidden"},
    {"tag": "2x", "control": "known_2x", "mode": "F+B", "n": 65536, "phase": "prefill", "instance": "hidden"},
    {"tag": "aa", "control": "aa", "mode": "F_inference", "n": 1, "phase": "decode", "instance": "hidden"},
    {"tag": "2x", "control": "known_2x", "mode": "F_inference", "n": 16384, "phase": "prefill", "instance": "hidden"},
    # ... and on the real strided q/k HEADS layouts (rollout packed QKV, HF training views): same family, same
    # builder, same ids, so they are rows here rather than a second generator.
    {"tag": "aa", "control": "aa", "mode": "F_inference", "n": 1024, "phase": "prefill", "instance": "q_norm_rollout"},
    {"tag": "2x", "control": "known_2x", "mode": "F_inference", "n": 65536, "phase": "prefill", "instance": "k_norm_rollout"},
    {"tag": "aa", "control": "aa", "mode": "F_inference", "n": 1, "phase": "decode", "instance": "q_norm_rollout"},
    {"tag": "2x", "control": "known_2x", "mode": "F_inference", "n": 16384, "phase": "prefill", "instance": "q_norm_rollout"},
    {"tag": "aa", "control": "aa", "mode": "F+B", "n": 1024, "phase": "prefill", "instance": "q_norm_train"},
    {"tag": "2x", "control": "known_2x", "mode": "F_training", "n": 65536, "phase": "prefill", "instance": "k_norm_train"})
# Gemma 4 RMSNorm: weighted + weightless instances across inference and training (fused SM100 Triton VJP default).
GEMMA4_RMS_CONTROLS = (
    {"tag": "aa", "control": "aa", "mode": "F_inference", "n": 1024, "phase": "prefill", "instance": "hidden"},
    {"tag": "2x", "control": "known_2x", "mode": "F_inference", "n": 65536, "phase": "prefill", "instance": "hidden"},
    {"tag": "aa", "control": "aa", "mode": "F_inference", "n": 1, "phase": "decode", "instance": "hidden"},
    {"tag": "2x", "control": "known_2x", "mode": "F_inference", "n": 16384, "phase": "prefill", "instance": "hidden"},
    {"tag": "aa", "control": "aa", "mode": "F+B", "n": 1024, "phase": "prefill", "instance": "hidden"},
    {"tag": "2x", "control": "known_2x", "mode": "F+B", "n": 65536, "phase": "prefill", "instance": "hidden"},
    {"tag": "aa", "control": "aa", "mode": "F+B", "n": 1024, "phase": "prefill", "instance": "router_norm_weightless"},
    {"tag": "2x", "control": "known_2x", "mode": "F_inference", "n": 65536, "phase": "prefill", "instance": "router_norm_weightless"})
# Qwen3.8-Flash-Next zero-centered SM100 RMSNorm (hidden width 2560, QSA q_norm/k_norm width 256).
QWEN38_RMS_CONTROLS = (
    {"tag": "aa", "control": "aa", "mode": "F_inference", "n": 1024, "phase": "prefill", "instance": "hidden"},
    {"tag": "2x", "control": "known_2x", "mode": "F_inference", "n": 65536, "phase": "prefill", "instance": "hidden"},
    {"tag": "aa", "control": "aa", "mode": "F_inference", "n": 1, "phase": "decode", "instance": "hidden"},
    {"tag": "2x", "control": "known_2x", "mode": "F_inference", "n": 16384, "phase": "prefill", "instance": "hidden"},
    {"tag": "aa", "control": "aa", "mode": "F+B", "n": 1024, "phase": "prefill", "instance": "hidden"},
    {"tag": "2x", "control": "known_2x", "mode": "F+B", "n": 65536, "phase": "prefill", "instance": "hidden"},
    {"tag": "aa", "control": "aa", "mode": "F+B", "n": 1024, "phase": "prefill", "instance": "q_norm"},
    {"tag": "2x", "control": "known_2x", "mode": "F_inference", "n": 65536, "phase": "prefill", "instance": "k_norm"})
# GLM-5.3 standard SM100 RMSNorm (hidden width 6144, MLA q_a_layernorm 2048, kv_a_layernorm 512).
GLM5_RMS_CONTROLS = (
    {"tag": "aa", "control": "aa", "mode": "F_inference", "n": 1024, "phase": "prefill", "instance": "hidden"},
    {"tag": "2x", "control": "known_2x", "mode": "F_inference", "n": 65536, "phase": "prefill", "instance": "hidden"},
    {"tag": "aa", "control": "aa", "mode": "F_inference", "n": 1, "phase": "decode", "instance": "hidden"},
    {"tag": "2x", "control": "known_2x", "mode": "F_inference", "n": 16384, "phase": "prefill", "instance": "hidden"},
    {"tag": "aa", "control": "aa", "mode": "F+B", "n": 1024, "phase": "prefill", "instance": "hidden"},
    {"tag": "2x", "control": "known_2x", "mode": "F+B", "n": 65536, "phase": "prefill", "instance": "hidden"},
    {"tag": "aa", "control": "aa", "mode": "F+B", "n": 1024, "phase": "prefill", "instance": "q_a_layernorm"},
    {"tag": "2x", "control": "known_2x", "mode": "F_inference", "n": 65536, "phase": "prefill", "instance": "kv_a_layernorm"})
# Inkling-2-Small standard SM100 RMSNorm (hidden width 4608, eps=1e-6).
INKLING2_RMS_CONTROLS = (
    {"tag": "aa", "control": "aa", "mode": "F_inference", "n": 1024, "phase": "prefill", "instance": "hidden"},
    {"tag": "2x", "control": "known_2x", "mode": "F_inference", "n": 65536, "phase": "prefill", "instance": "hidden"},
    {"tag": "aa", "control": "aa", "mode": "F_inference", "n": 1, "phase": "decode", "instance": "hidden"},
    {"tag": "2x", "control": "known_2x", "mode": "F_inference", "n": 16384, "phase": "prefill", "instance": "hidden"},
    {"tag": "aa", "control": "aa", "mode": "F+B", "n": 1024, "phase": "prefill", "instance": "hidden"},
    {"tag": "2x", "control": "known_2x", "mode": "F+B", "n": 65536, "phase": "prefill", "instance": "hidden"})
# DeepSeek-V4.1-Flash standard SM100 RMSNorm (widths 5120, 1280, 512, 128; eps=1e-20).
DSV41_RMS_CONTROLS = (
    {"tag": "aa", "control": "aa", "mode": "F_inference", "n": 1024, "phase": "prefill", "instance": "hidden"},
    {"tag": "2x", "control": "known_2x", "mode": "F_inference", "n": 65536, "phase": "prefill", "instance": "hidden"},
    {"tag": "aa", "control": "aa", "mode": "F_inference", "n": 1, "phase": "decode", "instance": "hidden"},
    {"tag": "2x", "control": "known_2x", "mode": "F_inference", "n": 16384, "phase": "prefill", "instance": "hidden"},
    {"tag": "aa", "control": "aa", "mode": "F+B", "n": 1024, "phase": "prefill", "instance": "hidden"},
    {"tag": "2x", "control": "known_2x", "mode": "F+B", "n": 65536, "phase": "prefill", "instance": "hidden"},
    {"tag": "aa", "control": "aa", "mode": "F+B", "n": 1024, "phase": "prefill", "instance": "q_norm"},
    {"tag": "2x", "control": "known_2x", "mode": "F_inference", "n": 65536, "phase": "prefill", "instance": "kv_norm"})


def rms_template(*, model, mode, instance):
    """Pilot manifest of one RMSNorm instance of one model (registry shapes; replace the pins before use)."""
    from .__main__ import skeleton
    e = registry.entry("rms_norm", model)
    table = registry.shapes(e)
    instance = instance or next(iter(table))
    shape = table[instance]
    return skeleton({"model": model, "family": "rms_norm", "phase": "prefill", "mode": mode, "length": 1024,
                     "concurrency": 1, "width": shape["width"], "rows_per_token": shape["rows_per_token"],
                     "instance": instance, "priority": e["priority"]}, (e["candidate"], e["baseline"]))


def rms_fidelity(cell, m):
    if cell["mode"] in ("B", "F+B") and "dw" in contract.output_names(m["case"]):
        # dW sums `rows` terms in a different tree per arm; its MAE limit grows with sqrt(rows).
        scale = 5e-3 if cell.get("model") in ("gemma4", "qwen38", "glm5", "inkling2", "deepseek_v41") else 1e-5
        m["fidelity"]["dw_mae"] = max(m["fidelity"]["mae"], scale * math.sqrt(cell["rows"]))


def make_manifest(cell, *, python, site, artifact_dir, revision, control="none",
                  max_output_bytes=MAX_OUTPUT_BYTES, src_roots=()):
    """The manifest of one cell. The same shape for every (family, model): the entry's template, its
    `measurement` tuning and its declared `fidelity` are the only differences, and a control replaces the
    baseline arm with the candidate (`aa`) or the candidate run twice (`known_2x`).
    """
    from .__main__ import template
    e = registry.entry(cell["family"], cell["model"])
    m = template(cell["family"], model=cell["model"], mode=cell["mode"], instance=cell.get("instance"))
    m["case"].update(phase=cell["phase"], length=cell["length"], concurrency=cell["concurrency"])
    for key in ("routing", "kv_length"):        # axes only some families have; None means "not this family"
        if cell.get(key) is not None:
            m["case"][key] = cell[key]
    m["control"] = control
    m["artifact_dir"] = str(artifact_dir)
    m["measurement"]["rounds"] = cell["rounds"]
    if cell["phase"] == "decode":
        m["measurement"]["cache_policy"] = DECODE_CACHE_POLICY
    tune = registry.hook(e, "measurement")
    if tune is not None:
        tune(cell, m["measurement"])
    m["max_output_bytes"] = max_output_bytes
    declare = registry.hook(e, "fidelity")
    if declare is not None:
        declare(cell, m)                        # reads m["case"], so it runs after the case is complete
    candidate = cell.get("candidate") or e["candidate"]
    baseline = cell.get("baseline") or e.get("baseline") or candidate
    providers = {"none": (candidate, baseline), "aa": (candidate, candidate),
                 "known_2x": (candidate, candidate + "_twice")}[control]
    for arm, provider in zip(("candidate", "baseline"), providers):
        m["arms"][arm] = {"python": str(python), "provider": provider, "revision": revision,
                          "files": pins(provider, m["case"], site, src_roots)}
    return validate_manifest(m)


# Routed-MoE harness self-checks: mid-length, uniform routing, candidate vs itself.
MOE_CONTROLS = (
    {"tag": "aa", "control": "aa", "mode": "F_inference", "n": 16384, "phase": "prefill", "cell": {"routing": "uniform"}},
    {"tag": "aa", "control": "aa", "mode": "F+B", "n": 16384, "phase": "prefill", "cell": {"routing": "uniform"}},
    {"tag": "2x", "control": "known_2x", "mode": "F_inference", "n": 16384, "phase": "prefill", "cell": {"routing": "uniform"}},
    {"tag": "2x", "control": "known_2x", "mode": "F+B", "n": 16384, "phase": "prefill", "cell": {"routing": "uniform"}},
    {"tag": "aa", "control": "aa", "mode": "F_inference", "n": 1, "phase": "decode", "cell": {"routing": "uniform"}},
    {"tag": "2x", "control": "known_2x", "mode": "F_inference", "n": 1, "phase": "decode", "cell": {"routing": "uniform"}})


def moe_template(*, model, mode, instance=None):
    from .__main__ import skeleton
    e = registry.entry("moe", model)
    m = skeleton({"model": model, "family": "moe", "phase": "prefill", "mode": mode, "length": 1024, "concurrency": 1,
                  "width": QWEN35_MOE_SHAPES["routed"]["width"], "instance": "routed", "routing": "uniform",
                  "priority": e["priority"]}, (e["candidate"], MOE_BASELINES[0]))
    m["measurement"]["rotation_bytes"] = MOE_ROTATION_BYTES
    m["fidelity"] = moe_fidelity(1024, mode)
    return m


def rms_report_describe(model, instance):
    """Campaign report header for one RMSNorm instance of one model."""
    shape = registry.shapes(registry.entry("rms_norm", model))[instance]
    return f"width {shape['width']}, rows/token {shape['rows_per_token']}"


def moe_report_describe(instance):
    shape = QWEN35_MOE_SHAPES[instance]
    return (f"{shape['hidden']} hidden, {shape['experts']} experts, top-{shape['top_k']}, "
            f"intermediate {shape['intermediate']}")


def moe_measurement(cell, measurement):
    """Expert weights are rotated over separately allocated copies, so a decode step never re-hits L2."""
    measurement["rotation_bytes"] = MOE_ROTATION_BYTES
    if cell["phase"] == "decode":
        measurement["input_copies"] = MOE_DECODE_INPUT_COPIES


def moe_manifest_fidelity(cell, m):
    m["fidelity"] = moe_fidelity(cell["rows"], cell["mode"])


# --------------------------------------------------------------------------- one generator for every family
def control_cell(e, ctl):
    """The cell a harness control measures, built from the entry's declaration: mid shape, candidate vs itself.

    `rows` follows the one rule every family shares: n x the instance's rows-per-token (1 where an instance has
    no row multiplicity, and for the families whose cells have no instance axis).
    """
    n, phase = ctl["n"], ctl["phase"]
    instance = ctl.get("instance")
    rows_per_token = registry.shapes(e).get(instance, {}).get("rows_per_token", 1)
    cell = {"family": e["family"], "model": e["model"], "mode": ctl["mode"], "phase": phase,
            "length": n if phase == "prefill" else 1, "concurrency": 1 if phase == "prefill" else n,
            "rows": n * rows_per_token, "rounds": rounds_for(n * rows_per_token),
            "candidate": e["candidate"], "baseline": e["candidate"]}      # self: the controls are candidate vs itself
    if instance is not None:
        cell["instance"] = instance
    if rows_per_token != 1:
        cell["rows_per_token"] = rows_per_token
    return {**cell, **ctl.get("cell", {})}


def generate_cells(family, model, out, *, python, site, revision, artifact_dir, controls, lengths, concurrencies,
                   max_output_bytes, rounds, src_roots, kv_lengths=None, tier="full",
                   baselines=None, modes=None):
    """One manifest per required runnable cell, then the family's harness controls.

    The same loop for every (family, model): only the entry's `cell_id` and `controls` differ.
    A `not_applicable` cell is declared, never run, and gets no manifest (coverage counts it as covered).
    """
    from .coverage import required_cells
    e = registry.entry(family, model)
    cell_id = registry.hook(e, "cell_id")
    index = []
    for cell in required_cells(family, model, tier=tier, lengths=lengths, concurrencies=concurrencies,
                               kv_lengths=kv_lengths, baselines=baselines):
        if cell["support"] == "not_applicable":
            continue
        if modes is not None and cell["mode"] not in modes:
            continue
        cell = {**cell, "rounds": rounds or cell["rounds"]}
        m = make_manifest(cell, python=python, site=site, artifact_dir=artifact_dir, revision=revision,
                          max_output_bytes=max_output_bytes, src_roots=src_roots)
        out_bytes = expected_output_bytes(m)
        index.append({"cell_id": cell["cell_id"], "manifest": str(out / f"{cell['cell_id']}.json"),
                      "rows": cell["rows"], "rounds": cell["rounds"], "resource_review": cell["resource_review"],
                      "expected_output_bytes": out_bytes,
                      "partial_validation_expected": out_bytes > max_output_bytes})
        write_json(index[-1]["manifest"], m)
    if controls:
        for ctl in registry.value(e, "controls", ()):
            if modes is not None and ctl["mode"] not in modes:
                continue
            cell = control_cell(e, ctl)
            m = make_manifest(cell, python=python, site=site, artifact_dir=artifact_dir, revision=revision,
                              control=ctl["control"], max_output_bytes=max_output_bytes, src_roots=src_roots)
            path = out / f"ctl-{ctl['tag']}-{cell_id(cell)}.json"
            write_json(path, m)
            index.append({"cell_id": path.stem, "manifest": str(path), "rows": cell["rows"],
                          "rounds": cell["rounds"], "resource_review": False, "control": ctl["control"]})
    return index


def describe_not_applicable(fam, na):
    """Log lines for the declared cells: counts by kind, with the cells named and one reason each."""
    label = registry.hook(registry.entry(fam["family"], fam["model"]), "na_label", lambda c: c["instance"])
    kinds = {}
    for c in na:
        kinds.setdefault(c["na_kind"], []).append(c)
    return [f"[{fam['name']}] not_applicable (declared, counted as covered, never run): {len(na)}"] + [
        f"[{fam['name']}]   {kind}: {len(cells)} ({', '.join(sorted({label(c) for c in cells}))}): {cells[0]['reason'][:140]}"
        for kind, cells in sorted(kinds.items())]


def generate(family, model, out_dir, *, python, artifact_dir, site=None, revision=None, controls=False,
             lengths=None, concurrencies=None, max_output_bytes=MAX_OUTPUT_BYTES,
             rounds=None, src_roots=(), kv_lengths=None, tier="full",
             baselines=None, modes=None):
    """`rounds` (int) overrides the plan rule (16 pairs when M <= 2048, else 6); controls keep the rule.

    An unset axis is resolved by `contract.matrix` from `tier` and the model, so a `fast` manifest set is the
    same manifests as the full set at the representative points, not a differently generated one.
    """
    if (family, model) not in registry.GENERATES:
        raise ValueError(f"manifest generation is not implemented for {family}/{model}; it is implemented for "
                         + ", ".join(f"{f}/{m}" for f, m in sorted(registry.GENERATES)))
    site, revision, out = Path(site) if site else site_packages(python), revision or git_revision(), Path(out_dir)
    with pin_cache():
        index = registry.hook(registry.entry(family, model), "generate")(
            family, model, out, python=python, site=site, revision=revision, artifact_dir=artifact_dir,
            controls=controls, lengths=lengths, concurrencies=concurrencies, kv_lengths=kv_lengths, tier=tier,
            max_output_bytes=max_output_bytes, rounds=rounds, src_roots=src_roots,
            baselines=baselines, modes=modes)
    write_json(out / "index.json", {"schema_version": 1, "family": family, "model": model, "cells": index})
    (out / "queue.txt").write_text("".join(f"{i['manifest']}\n" for i in index))
    return index
