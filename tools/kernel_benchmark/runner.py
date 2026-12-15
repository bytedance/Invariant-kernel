# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""Sequential isolated arms with durable failures; importing this module is CPU-only."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import shutil
import signal
import statistics
import subprocess

from ._input_cache import snapshot_cell_input_cache, verify_cell_input_cache
from .contract import (DROUTE_DTYPE, DW_DTYPE, case_rows, digest, fidelity_thresholds, output_names, process_schedule,
                       sha256, validate_manifest, validate_record, write_json)
from . import registry
from .stats import checked_difference_samples, checked_samples, ratio_summary
from .measurement import INLINE_CALIBRATE_MAX_K, INLINE_CALIBRATE_TARGET_MS, choose_invocations

ROOT = Path(__file__).resolve().parents[2]


DTYPE_BYTES = {"torch.bfloat16": 2, "torch.float32": 4, "torch.int32": 4}


def rms_expected_outputs(case, provider=None):
    rows, width = case_rows(case), case["width"]
    shapes = {"y": ([rows, width], "torch.bfloat16"), "dx": ([rows, width], "torch.bfloat16"),
              "dw": ([width], DW_DTYPE.get((provider or "").removesuffix("_twice"), "torch.float32"))}
    return [{"shape": shapes[n][0], "dtype": shapes[n][1]} for n in output_names(case)]


def moe_expected_outputs(case, provider=None):
    t = case_rows(case)
    shapes = {"y": ([t, 2048], "torch.bfloat16"), "dx": ([t, 2048], "torch.bfloat16"),
              "dw13": ([256, 1024, 2048], "torch.bfloat16"), "dw2": ([256, 2048, 512], "torch.bfloat16"),
              "droute": ([t, 8], DROUTE_DTYPE[(provider or "qwen35_moe").removesuffix("_twice")])}
    return [{"shape": shapes[n][0], "dtype": shapes[n][1]} for n in output_names(case)]


def expected_outputs(case, provider=None):
    """Declared output ABI, per the cell's (family, model) entry. dW's dtype is per provider (never silently cast)."""
    hook = registry.hook(registry.entry(case["family"], case.get("model")), "expected_outputs")
    if hook is None:
        raise ValueError(f"no expected_outputs hook registered for {case['family']}/{case.get('model')}")
    return hook(case, provider)


def graph_exact_required(case):
    """Whether every output of the candidate must be Graph/eager byte-exact."""
    hook = registry.hook(registry.entry(case["family"], case.get("model")), "graph_exact_required", lambda _case: True)
    return hook(case)


def validate_fidelity(m, result):
    outputs = expected_outputs(m["case"], m["arms"]["candidate"]["provider"])
    limits = fidelity_thresholds(m["case"], m["fidelity"])
    checks = result.get("checks", [])
    if result.get("passed") is not True or len(checks) != len(outputs):
        raise ValueError("full-output fidelity failed or population missing")
    for check, output, limit in zip(checks, outputs, limits):
        if (check.get("passed") is not True or check.get("finite") is not True
                or check.get("count") != math.prod(output["shape"])
                or check.get("thresholds") != limit
                or not isinstance(check.get("mae"), (float, int))
                or not isinstance(check.get("cosine"), (float, int))
                or not 0 <= check["mae"] <= limit["mae"]
                or not limit["cosine"] <= check["cosine"] <= 1):
            raise ValueError("fidelity metrics/population do not satisfy manifest")


def execute(command, log, timeout, *, env=None):
    with open(log, "w") as stream:
        try:
            proc = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT,
                                    cwd=ROOT, env=env, start_new_session=True)
        except OSError as exc:
            stream.write(str(exc))
            return {"returncode": 127, "timed_out": False, "error": str(exc)}
        try:
            return {"returncode": proc.wait(timeout=timeout), "timed_out": False}
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
            return {"returncode": proc.returncode, "timed_out": True}


def validate_pair(m, a, b, round_index):
    declared = {arm: expected_outputs(m["case"], m["arms"][arm]["provider"]) for arm in ("candidate", "baseline")}
    for arm, r in (("candidate", a), ("baseline", b)):
        expected = declared[arm]   # each arm is held to its own declared dtypes
        if (r.get("status") != "measured" or r.get("manifest_sha256") != digest(m)
                or r.get("arm") != arm or r.get("round") != round_index
                or r.get("cache_policy") != m["measurement"]["cache_policy"]):
            raise ValueError("failed/stale/mismatched arm receipt")
        samples = r["measurement"]["samples_ms"]
        checked_difference_samples(samples)
        if len(samples) != m["measurement"]["samples"]:
            raise ValueError("incomplete sample vector")
        if not r["measurement"]["kernel_names"]:
            raise ValueError("missing executed route")
        checks = r["measurement"]["changed_input_graph"]
        if len(checks) != len(expected) or r["output_contract"] != expected:
            raise ValueError("missing or incorrect output population")
        totals = [math.prod(o["shape"]) * DTYPE_BYTES[o["dtype"]] for o in expected]
        if not all(c.get("total") == n for c, n in zip(checks, totals)):
            raise ValueError("Graph validation population incomplete")
        # Only the candidate must be Graph/eager byte-exact; baselines need not be
        # invariant and their result is a recorded diagnostic. When backward uses
        # small-grid BF16 atomics, F+B still requires forward output 0 to be exact.
        if arm == "candidate":
            if graph_exact_required(m["case"]):
                if not all(c["exact"] and c.get("equal") == c.get("total") for c in checks):
                    raise ValueError("candidate Graph validation failed")
            elif m["case"].get("mode") == "F+B":
                if not (checks[0]["exact"] and checks[0].get("equal") == checks[0].get("total")):
                    raise ValueError("candidate forward Graph validation failed in F+B")
        if r["measurement"].get("invocations_per_sample") != m["measurement"]["invocations_per_sample"]:
            raise ValueError("arm did not use the common invocations_per_sample")
        if not r.get("output_digest"):
            raise ValueError("missing output digest")
        if r.get("verified_files") != m["arms"][arm]["files"] or r.get("provider_file") not in r["verified_files"]:
            raise ValueError("missing executed-provider source pins")
        cache = r["measurement"]["cache"]
        if cache["policy"] != r["cache_policy"]:
            raise ValueError("cache policy mismatch")
        if cache["policy"] == "cold_l2" and not cache["flush_bytes"] > cache["l2_bytes"] > 0:
            raise ValueError("invalid eviction footprint")
        if r.get("output_validation") == "saved_for_fidelity" and sha256(r["output_path"]) != r["output_sha256"]:
            raise ValueError("output artifact hash mismatch")
    if not a.get("input_sha256") or a["input_sha256"] != b.get("input_sha256"):
        raise ValueError("arms did not consume identical tensor bytes")
    if [o["shape"] for o in a["output_contract"]] != [o["shape"] for o in b["output_contract"]]:
        raise ValueError("different visible output ABI")
    if a.get("harness_sources") != b.get("harness_sources"):
        raise ValueError("harness source changed between arms")
    if m["comparison"] == "same_runtime":
        for key in ("python", "versions", "torch_path", "torch_sha256", "cuda", "device", "capability", "visible_devices"):
            if a["runtime"][key] != b["runtime"][key]:
                raise ValueError(f"same_runtime disagrees on {key}")
        for path in a.get("loaded_sources", {}).keys() & b.get("loaded_sources", {}).keys():
            if a["loaded_sources"][path] != b["loaded_sources"][path]:
                raise ValueError("same_runtime loaded different bytes from a common module")
    elif (a["runtime"]["device"], a["runtime"]["visible_devices"]) != (b["runtime"]["device"], b["runtime"]["visible_devices"]):
        raise ValueError("cross_runtime device mismatch")


def calibrate(m, root, env, executor):
    """Run a one-invocation pilot per arm and resolve a common K from the slower arm."""
    path = root / "manifest.calibration.json"
    write_json(path, m)
    pilots, receipts = {}, {}
    for arm in ("candidate", "baseline"):
        out = root / f"calibration-{arm}.json"
        cmd = [m["arms"][arm]["python"], "-m", "tools.kernel_benchmark.worker", "--calibrate",
               "--manifest", str(path), "--arm", arm, "--output", str(out)]
        result = executor(cmd, out.with_suffix(".log"), m["measurement"]["timeout_s"], env=env)
        r = json.loads(out.read_text()) if out.exists() else {}
        receipts[arm] = {**r, "process_result": result}
        if result["timed_out"] or result["returncode"] or r.get("status") != "calibrated":
            return None, receipts
        pilots[arm] = sorted(checked_samples(r["pilot_ms"]))[len(r["pilot_ms"]) // 2]
    t = m["measurement"]
    k = choose_invocations(list(pilots.values()), t.get("target_sample_ms", 10.0))
    return k, {"pilot_median_ms": pilots, "target_sample_ms": t.get("target_sample_ms", 10.0),
               "invocations_per_sample": k, "rule": "ceil(target / slower arm pilot), clamped to [1, 4000]",
               "receipts": receipts}


def _safe_ratio(cand, base):
    """Return cand/base when base > 0, 1.0 when both are 0, and None when base == 0 and cand > 0."""
    if base > 0:
        return float(cand) / float(base)
    if cand == 0:
        return 1.0
    return None


def _median_int(values):
    return int(round(statistics.median(values)))


def memory_summary(memory_pairs):
    """Aggregate paired round memory receipts when every pair exposes `active_peak_bytes`; None for legacy receipts."""
    if not memory_pairs or not all(
        isinstance(ma, dict) and isinstance(mb, dict)
        and "active_peak_bytes" in ma and "active_peak_bytes" in mb
        for ma, mb in memory_pairs
    ):
        return None
    cand_active = _median_int([ma["active_peak_bytes"] for ma, _ in memory_pairs])
    base_active = _median_int([mb["active_peak_bytes"] for _, mb in memory_pairs])
    cand_trans = _median_int([ma.get("transient_bytes", 0) for ma, _ in memory_pairs])
    base_trans = _median_int([mb.get("transient_bytes", 0) for _, mb in memory_pairs])
    cand_ws = _median_int([ma.get("working_set_peak_bytes", cand_active) for ma, _ in memory_pairs])
    base_ws = _median_int([mb.get("working_set_peak_bytes", base_active) for _, mb in memory_pairs])
    cand_pws = _median_int([ma.get("persistent_workspace_bytes", 0) for ma, _ in memory_pairs])
    base_pws = _median_int([mb.get("persistent_workspace_bytes", 0) for _, mb in memory_pairs])
    cand_in = _median_int([ma.get("single_input_bytes", 0) for ma, _ in memory_pairs])
    base_in = _median_int([mb.get("single_input_bytes", 0) for _, mb in memory_pairs])
    cand_out = _median_int([ma.get("output_bytes", 0) for ma, _ in memory_pairs])
    base_out = _median_int([mb.get("output_bytes", 0) for _, mb in memory_pairs])
    cand_saved = _median_int([ma.get("saved_state_bytes", 0) for ma, _ in memory_pairs])
    base_saved = _median_int([mb.get("saved_state_bytes", 0) for _, mb in memory_pairs])
    return {
        "candidate_active_peak_bytes": cand_active,
        "baseline_active_peak_bytes": base_active,
        "active_peak_ratio": _safe_ratio(cand_active, base_active),
        "active_peak_delta_bytes": cand_active - base_active,
        "candidate_transient_bytes": cand_trans,
        "baseline_transient_bytes": base_trans,
        "candidate_working_set_peak_bytes": cand_ws,
        "baseline_working_set_peak_bytes": base_ws,
        "working_set_ratio": _safe_ratio(cand_ws, base_ws),
        "candidate_persistent_workspace_bytes": cand_pws,
        "baseline_persistent_workspace_bytes": base_pws,
        "candidate_single_input_bytes": cand_in,
        "baseline_single_input_bytes": base_in,
        "candidate_output_bytes": cand_out,
        "baseline_output_bytes": base_out,
        "candidate_saved_state_bytes": cand_saved,
        "baseline_saved_state_bytes": base_saved,
        "process_pairs": len(memory_pairs),
    }


def run(manifest, output, *, probe=False, executor=execute, adaptive_rounds=None, adaptive_band=(0.97, 1.03),
        adaptive_ci_width=None, max_rounds=None, inline_calibrate=False, stream_fidelity=False,
        quack_cell_cache=False, fast_source_check=False):
    if adaptive_rounds is not None and (type(adaptive_rounds) is not int or adaptive_rounds < 3):
        raise ValueError("adaptive_rounds must be an integer >= 3")
    if len(adaptive_band) != 2 or not (0.0 < float(adaptive_band[0]) <= float(adaptive_band[1])):
        raise ValueError("adaptive_band must be a (lo, hi) pair with 0 < lo <= hi")
    if adaptive_ci_width is not None and (isinstance(adaptive_ci_width, bool)
                                          or not isinstance(adaptive_ci_width, (int, float))
                                          or not math.isfinite(adaptive_ci_width) or adaptive_ci_width <= 0):
        raise ValueError("adaptive_ci_width must be None or a positive finite number")
    if max_rounds is not None and (type(max_rounds) is not int or max_rounds < 4):
        raise ValueError("max_rounds must be None or an integer >= 4")
    lo_band, hi_band = float(adaptive_band[0]), float(adaptive_band[1])
    ci_width_limit = float(adaptive_ci_width) if adaptive_ci_width is not None else None
    m = validate_manifest(manifest)
    root = Path(output).resolve()
    root.mkdir(parents=True, exist_ok=False)  # Never mix runs or reuse stale records.
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT), str(ROOT / "src"), env.get("PYTHONPATH", "")])
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    gpu_tag = (env.get("CUDA_VISIBLE_DEVICES") or "default").split(",")[0].strip() or "default"
    raw_cache_base = (env.get("KBENCH_STANDALONE_CACHE_DIR") or "").strip()
    if raw_cache_base:
        cache_base = Path(raw_cache_base).expanduser()
    else:
        xdg_cache = (env.get("XDG_CACHE_HOME") or "").strip()
        cache_home = Path(xdg_cache).expanduser() if xdg_cache else Path.home() / ".cache"
        cache_base = cache_home / "invariant_kernel" / "kbench_standalone_cache"
    for key, sub in (
        ("TRITON_CACHE_DIR", f"triton-gpu{gpu_tag}"),
        ("CUTE_DSL_CACHE_DIR", f"cute-gpu{gpu_tag}"),
        ("QUACK_CACHE_DIR", f"quack-gpu{gpu_tag}"),
        ("DG_JIT_CACHE_DIR", f"deepgemm-gpu{gpu_tag}"),
        ("FLASHINFER_WORKSPACE_BASE", f"flashinfer-gpu{gpu_tag}"),
        ("XDG_CACHE_HOME", f"xdg-gpu{gpu_tag}"),
        ("TORCHINDUCTOR_CACHE_DIR", f"inductor-gpu{gpu_tag}"),
        ("TORCH_EXTENSIONS_DIR", f"torchext-gpu{gpu_tag}"),
        ("CUDA_CACHE_PATH", f"cuda-gpu{gpu_tag}"),
        ("TILELANG_CACHE_DIR", f"tilelang-gpu{gpu_tag}"),
        ("TILELANG_TMP_DIR", f"tilelang-gpu{gpu_tag}/tmp"),
        ("TVM_CACHE_DIR", f"tilelang-gpu{gpu_tag}/tvm"),
    ):
        env.setdefault(key, str(cache_base / sub))
    env.setdefault("TILELANG_PRINT_ON_COMPILATION", "0")
    env.setdefault("QUACK_CACHE_AUTOTUNING", "0")
    env.setdefault("CUDA_CACHE_MAXSIZE", "4294967296")
    artifact_dir = Path(m["artifact_dir"]) / root.name if m.get("artifact_dir") else root
    cell_input_dir = artifact_dir / "_inputs"
    owns_input_dir = False
    if not probe and "KBENCH_CELL_INPUT_CACHE_DIR" not in env:
        env["KBENCH_CELL_INPUT_CACHE_DIR"] = str(cell_input_dir)
        owns_input_dir = True
    cell_quack_dir = (artifact_dir / "_quack_cache") if (not probe and quack_cell_cache) else None
    round0_sources_path = (root / "_round0_sources.json") if (not probe and fast_source_check) else None
    try:
        calibration = None
        inline_auto = (
            not probe
            and inline_calibrate
            and m["measurement"].get("invocations_per_sample", "auto") == "auto"
        )
        if not probe and not inline_auto and m["measurement"].get("invocations_per_sample", "auto") == "auto":
            k, calibration = calibrate(m, root, env, executor)
            if k is None:
                report = {"schema_version": 1, "status": "incomplete", "main_table_eligible": False,
                          "error": "calibration failed", "calibration": calibration,
                          "failures": [{"stage": "calibration", "arm": arm, "status": r.get("status"),
                                        "error": r.get("error")} for arm, r in calibration.items()
                                       if r.get("status") != "calibrated"]}
                write_json(root / "report.json", report)
                return report
            m = {**m, "measurement": {**m["measurement"], "invocations_per_sample": k}}
        manifest_path = root / "manifest.json"
        write_json(manifest_path, m)
        planned_rounds = m["measurement"]["rounds"]
        effective_rounds = min(planned_rounds, max_rounds) if (not probe and max_rounds is not None) else planned_rounds
        report = {"schema_version": 1, "manifest_sha256": digest(m), "status": "running",
                  "scope": "kernel synthetic diagnostic; not E2E, complete Gate 1/2 or golden runtime admission",
                  "process_policy": "fresh arm process per round, exact-shape warmup/autotune on every launch; AB then BA",
                  "comparison": m["comparison"], "cache_policy": m["measurement"]["cache_policy"],
                  "main_table_eligible": False, "records": [], "pairs": [], "failures": [],
                  "calibration": calibration, "validation": "not_run", "baseline_output_digest_varies": False,
                  "control": m.get("control", "none")}
        if effective_rounds < planned_rounds:
            report["capped_rounds"] = effective_rounds
        write_json(root / "report.json", report)
        records, pairs, memory_pairs = {}, [], []
        early_stopped = None
        input_cache_snapshot = {}
        min_adapt_rounds = adaptive_rounds if adaptive_rounds is not None else 4
        can_adapt = (
            not probe
            and m.get("control", "none") == "none"
            and (adaptive_rounds is not None or ci_width_limit is not None)
            and min_adapt_rounds < effective_rounds
        )
        schedule = [(0, "baseline"), (0, "candidate")] if probe else process_schedule(effective_rounds)
        for round_index, arm in schedule:
            output_path = root / f"round-{round_index:03d}-{arm}.json"
            cmd = [m["arms"][arm]["python"], "-m", "tools.kernel_benchmark.worker",
                   "--manifest", str(manifest_path), "--arm", arm, "--round", str(round_index),
                   "--output", str(output_path), "--artifact-dir", str(artifact_dir)] + (["--probe"] if probe else [])
            if not probe and stream_fidelity and round_index == 0:
                if arm == "candidate":
                    cmd.append("--stream-fidelity")
                elif arm == "baseline":
                    a0 = records.get((0, "candidate"))
                    if (a0 and a0.get("output_validation") == "streamed_for_fidelity"
                            and a0.get("output_path") and a0.get("output_digest")):
                        cmd += ["--compare-against", a0["output_path"],
                                "--compare-digest", a0["output_digest"],
                                "--fidelity-output", str(root / "fidelity-000.json")]
            if not probe and round0_sources_path is not None and round_index > 0 and round0_sources_path.is_file():
                cmd += ["--round0-sources", str(round0_sources_path)]
            arm_env = env
            if cell_quack_dir is not None:
                arm_env = dict(env)
                arm_env["QUACK_CACHE_DIR"] = str(cell_quack_dir / arm)
                # Keep disk autotune cache enabled across all rounds inside the cell-private
                # per-arm dir so cache_results=False QuACK Autotuners read Round 0's cache on Rounds 1..N.
                arm_env["QUACK_CACHE_AUTOTUNING"] = "1"
            result = executor(cmd, output_path.with_suffix(".log"), m["measurement"]["timeout_s"], env=arm_env)
            r = json.loads(output_path.read_text()) if output_path.exists() else {}
            if result["timed_out"] or result["returncode"] or not r:
                if not r:
                    r = {"schema_version": 1, "manifest_sha256": digest(m), "arm": arm,
                         "round": round_index, "stage": "worker_start", "case": m["case"],
                         "cache_policy": m["measurement"]["cache_policy"], "scope": "kernel diagnostic only"}
                r.update(status="timeout" if result["timed_out"] else
                         (r.get("status") if r.get("status") in ("unsupported", "oom", "budget_exceeded", "failed", "gpu_contended") else "failed"),
                         process_result=result, command=cmd)
                write_json(output_path, r)
            try:
                validate_record(r)
            except ValueError as exc:
                r.update(status="failed", error=f"invalid worker record: {exc}")
                write_json(output_path, r)
            # Folded Round-0 inline calibration: promote resolved K from Round-0 candidate into manifest.json
            # before Round-0 baseline launches so both arms run at the identical integer K and manifest_sha256.
            if (inline_auto and round_index == 0 and arm == "candidate"
                    and r.get("status") == "measured"
                    and m["measurement"].get("invocations_per_sample") == "auto"):
                resolved_k = (r.get("measurement") or {}).get("invocations_per_sample")
                inline_cap = min(4000, max(1, int(m["measurement"].get("inline_max_invocations", INLINE_CALIBRATE_MAX_K))))
                if type(resolved_k) is not int or resolved_k < 1 or resolved_k > inline_cap:
                    r.update(
                        status="failed",
                        error=f"inline calibration produced invalid invocations_per_sample={resolved_k!r} (allowed [1, {inline_cap}])",
                    )
                    write_json(output_path, r)
                else:
                    m = {**m, "measurement": {**m["measurement"], "invocations_per_sample": resolved_k}}
                    write_json(manifest_path, m)
                    report["manifest_sha256"] = digest(m)
                    pilot = (r.get("measurement") or {}).get("calibration_pilot") or {}
                    inline_target = min(
                        float(m["measurement"].get("target_sample_ms", 10.0)),
                        float(m["measurement"].get("inline_target_sample_ms", INLINE_CALIBRATE_TARGET_MS)),
                    )
                    report["calibration"] = {
                        "mode": "inline_round0",
                        "pilot_median_ms": {arm: pilot.get("pilot_median_ms")},
                        "target_sample_ms": pilot.get("target_sample_ms", inline_target),
                        "max_invocations": pilot.get("max_invocations", inline_cap),
                        "invocations_per_sample": resolved_k,
                        "rule": (
                            f"folded into round-0 candidate pilot; ceil(min(target, {inline_target:g} ms) / pilot), "
                            f"clamped to [1, {inline_cap}]"
                        ),
                    }
            records[(round_index, arm)] = r
            report["records"].append(str(output_path))
            if r.get("status") not in ("supported" if probe else "measured",):
                report["failures"].append({"round": round_index, "arm": arm, "status": r.get("status"),
                                           "stage": r.get("stage"), "error": r.get("error")})
            write_json(root / "report.json", report)
            # On an unsupported/OOM/error shape, finish neither the grid nor retests.
            # The explicit probe command is the cheap first shape-support boundary.
            if report["failures"]:
                break
            if not probe and all((round_index, x) in records for x in ("candidate", "baseline")):
                try:
                    a, b = (records[(round_index, x)] for x in ("candidate", "baseline"))
                    validate_pair(m, a, b, round_index)
                    if owns_input_dir:
                        if round_index == 0:
                            input_cache_snapshot = snapshot_cell_input_cache(cell_input_dir)
                        elif input_cache_snapshot:
                            verify_cell_input_cache(input_cache_snapshot)
                    if round_index:
                        for name, record in (("candidate", a), ("baseline", b)):
                            previous = records[(round_index - 1, name)]
                            if previous.get("harness_sources") != record.get("harness_sources"):
                                raise ValueError("harness source changed between rounds")
                            for path in previous.get("loaded_sources", {}).keys() & record.get("loaded_sources", {}).keys():
                                if previous["loaded_sources"][path] != record["loaded_sources"][path]:
                                    raise ValueError("loaded source changed between rounds")
                    if round_index == 0:
                        if round0_sources_path is not None:
                            r0_index = {}
                            for name, rec in (("candidate", a), ("baseline", b)):
                                stats = rec.get("loaded_source_stats") or {}
                                hashes = rec.get("loaded_sources") or {}
                                r0_index[name] = {
                                    p: {"sha256": hashes[p], "stat": stats[p]}
                                    for p in hashes.keys() & stats.keys()
                                }
                            write_json(round0_sources_path, r0_index)
                        if (a.get("output_validation") == "streamed_for_fidelity"
                                and b.get("output_validation") == "inline_fidelity"):
                            check = Path(b.get("fidelity_path") or (root / "fidelity-000.json"))
                            if not check.exists():
                                raise ValueError("inline round-0 fidelity receipt missing")
                            fidelity = json.loads(check.read_text())
                            report["pairs"].append({"round": 0, "fidelity": fidelity})
                            validate_fidelity(m, fidelity)
                            report["validation"] = "full_output_round0"
                            Path(a["output_path"]).unlink(missing_ok=True)
                        elif all(rec.get("output_validation") == "saved_for_fidelity" for rec in (a, b)):
                            check = root / "fidelity-000.json"
                            cmd = [m["arms"]["candidate"]["python"], "-m", "tools.kernel_benchmark.worker",
                                   "--manifest", str(manifest_path), "--output", str(check),
                                   "--compare", a["output_path"], b["output_path"]]
                            result = executor(cmd, check.with_suffix(".log"), m["measurement"]["timeout_s"], env=env)
                            if result["returncode"] or result["timed_out"] or not check.exists():
                                raise ValueError("full-output fidelity process failed in round 0")
                            fidelity = json.loads(check.read_text())
                            report["pairs"].append({"round": 0, "fidelity": fidelity})
                            validate_fidelity(m, fidelity)
                            report["validation"] = "full_output_round0"
                            # Passed: drop the large artifacts, keep their hashes in the receipts.
                            for rec in (a, b):
                                Path(rec["output_path"]).unlink(missing_ok=True)
                        else:
                            report["validation"] = "partial_validation"
                            report["validation_reason"] = "round-0 outputs exceed max_output_bytes; timing kept, no fidelity ratio support"
                            report["pairs"].append({"round": 0, "fidelity": None})
                    else:
                        first = records[(0, "candidate")]["output_digest"]
                        if b["output_digest"] != records[(0, "baseline")]["output_digest"]:
                            report["baseline_output_digest_varies"] = True
                        if a["output_digest"] != first:
                            if graph_exact_required(m["case"]):
                                raise ValueError(f"candidate output changed between rounds 0 and {round_index}")
                            report["candidate_output_digest_varies"] = True
                            round_fidelity = "backward_atomic_digest_varies_after_round0_fidelity"
                        else:
                            round_fidelity = "tied_to_round0_by_candidate_digest"
                        report["pairs"].append({"round": round_index, "fidelity": round_fidelity})
                    pairs.append((a["measurement"]["samples_ms"], b["measurement"]["samples_ms"]))
                    memory_pairs.append((a["measurement"].get("memory") or {}, b["measurement"].get("memory") or {}))
                    if can_adapt and len(pairs) >= min_adapt_rounds and len(pairs) < effective_rounds:
                        t = m["measurement"]
                        prelim = ratio_summary(
                            pairs,
                            draws=t["bootstrap_draws"],
                            seed=m["seed"],
                            cv_limit=t["cv_limit"],
                            drift_limit=t["drift_limit"],
                            min_pairs=min(4, len(pairs)),
                        )
                        rval = prelim["candidate_over_baseline"]
                        ci_lo, ci_hi = prelim["confidence_95"]
                        if not prelim["retest_reasons"]:
                            out_of_band = adaptive_rounds is not None and (rval < lo_band or rval > hi_band)
                            tight_ci = (
                                ci_width_limit is not None
                                and len(pairs) >= 4
                                and (ci_hi - ci_lo) <= ci_width_limit
                            )
                            if out_of_band or tight_ci:
                                early_stopped = len(pairs)
                                report["early_stopped_rounds"] = len(pairs)
                                report["early_stopped_reason"] = "outside_band" if out_of_band else "ci_width"
                                write_json(root / "report.json", report)
                                break
                except (ValueError, KeyError, OSError) as exc:
                    report.update(status="invalid_comparison", error=str(exc))
                    break
                write_json(root / "report.json", report)
        if probe:
            report["status"] = "probe_failed" if report["failures"] else "shape_supported"
        elif report["failures"]:
            report["status"] = "incomplete"
        elif report["status"] != "invalid_comparison":
            try:
                t = m["measurement"]
                expected_pairs = early_stopped if early_stopped is not None else effective_rounds
                if len(pairs) != expected_pairs:
                    raise ValueError("incomplete process pairs")
                min_p = min(4, expected_pairs)
                report["ratio"] = ratio_summary(pairs, draws=t["bootstrap_draws"], seed=m["seed"],
                                                cv_limit=t["cv_limit"], drift_limit=t["drift_limit"],
                                                min_pairs=min_p)
                mem = memory_summary(memory_pairs)
                if mem is not None:
                    report["memory"] = mem
                report["status"] = "diagnostic_complete"
            except (ValueError, KeyError, OSError) as exc:
                report.update(status="invalid_comparison", error=str(exc))
        write_json(root / "report.json", report)
        return report
    finally:
        if owns_input_dir and cell_input_dir.exists():
            shutil.rmtree(cell_input_dir, ignore_errors=True)
        if cell_quack_dir is not None and cell_quack_dir.exists():
            shutil.rmtree(cell_quack_dir, ignore_errors=True)
        if round0_sources_path is not None:
            round0_sources_path.unlink(missing_ok=True)
