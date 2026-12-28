# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""CPU negative controls for the OSS pilot protocol; no CUDA launches."""
import json
import re
import math
from pathlib import Path
import subprocess
import sys

import pytest

from _kbench_helpers import manifest, qwen_manifest, receipt, sizes
from tools.kernel_benchmark.__main__ import main as kbench_main, template
from tools.kernel_benchmark import registry
from tools.kernel_benchmark.contract import (
    CONCURRENCIES, FAST_CONCURRENCIES, FAST_KV_LENGTHS, FAST_MOE_PREFILL_LENGTHS, FAST_PREFILL_LENGTHS,
    KV_LENGTHS, MOE_PREFILL_LENGTHS, PREFILL_LENGTHS, TIERS, digest, fast_subset, matrix, process_schedule,
    resource_estimate, sha256, tier_axes, validate_manifest, validate_record, verify_files, write_json,
)
from tools.kernel_benchmark.measurement import (
    cache_sizes, capture_body, choose_invocations, difference_samples, timed_body,
)
from tools.kernel_benchmark.runner import DTYPE_BYTES, execute, expected_outputs, run, validate_fidelity, validate_pair
from tools.kernel_benchmark.stats import checked_difference_samples, ratio_summary, stability


def test_import_has_no_torch_or_gpu_side_effects():
    result = subprocess.run([sys.executable, "-c", "import sys; import tools.kernel_benchmark.runner; assert 'torch' not in sys.modules"],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_confirmed_matrix_and_swa_reduction():
    assert PREFILL_LENGTHS == (1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 163840, 196608, 262144, 327680, 393216, 458752, 524288)
    assert CONCURRENCIES == (1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256, 320, 384, 512)
    prefill = [c for c in matrix("attention", phase="prefill", model="gemma4", mode="F_inference")
               if c["support"] != "not_applicable"]
    assert len(prefill) == len(PREFILL_LENGTHS) and all(c["concurrency"] == 1 for c in prefill)
    swa = [c for c in matrix("sliding_attention", phase="decode", model="gemma4", window=1024)
           if c["support"] != "not_applicable"]
    assert {c["kv_length"] for c in swa} == {512, 1024, 2048, 8192, 131072}
    # Window >= 2K: the just-past-window bucket becomes 2 x window.
    swa_4k = [c for c in matrix("sliding_attention", phase="decode", model="gemma4", window=4096)
              if c["support"] != "not_applicable"]
    assert {c["kv_length"] for c in swa_4k} == {512, 2048, 4096, 8192, 131072}
    gdn_decode = [c for c in matrix("gdn", phase="decode") if c["support"] != "not_applicable"]
    assert len(gdn_decode) == 2 * len(CONCURRENCIES) and {c["concurrency"] for c in gdn_decode} == set(CONCURRENCIES)
    assert list(matrix("rms_norm", phase="prefill", lengths=[4096]))[0]["length"] == 4096


def test_fast_tier_is_a_pinned_subset_of_the_full_axis():
    """The representative points are pinned, and asserted against what `fast_subset` derives, so changing an
    axis moves the representative set instead of leaving a stale literal behind."""
    assert TIERS == ("fast", "full")
    assert FAST_PREFILL_LENGTHS == (1024, 4096, 8192, 16384, 32768, 65536, 131072, 262144, 327680, 393216, 524288)
    assert FAST_CONCURRENCIES == (1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256, 320, 384, 512)
    assert FAST_KV_LENGTHS == (512, 4096, 8192, 16384, 32768, 65536, 131072, 262144)
    assert FAST_MOE_PREFILL_LENGTHS == (1024, 4096, 8192, 16384, 32768, 65536, 98304)  # the single-call cap excludes >=131072
    for fast, full in ((FAST_PREFILL_LENGTHS, PREFILL_LENGTHS),
                       (FAST_KV_LENGTHS, KV_LENGTHS), (FAST_MOE_PREFILL_LENGTHS, MOE_PREFILL_LENGTHS)):
        assert fast == fast_subset(full) and 3 <= len(fast) < len(full)
        assert set(fast) <= set(full)                           # never a point the full matrix does not require
        assert fast[0] == min(full) and fast[-1] == max(full)   # both extremes, so the minimum is tier-invariant
    assert len(FAST_CONCURRENCIES) == 16
    assert 3 <= len(FAST_CONCURRENCIES) <= len(CONCURRENCIES)
    assert FAST_CONCURRENCIES == CONCURRENCIES
    assert set(FAST_CONCURRENCIES) <= set(CONCURRENCIES)
    assert FAST_CONCURRENCIES[0] == min(CONCURRENCIES) and FAST_CONCURRENCIES[-1] == max(CONCURRENCIES)
    assert tier_axes("rms_norm", tier="fast")["concurrencies"] == FAST_CONCURRENCIES
    assert fast_subset((1, 2)) == (1, 2) and fast_subset((4, 1, 1)) == (1, 4)
    with pytest.raises(ValueError, match="unknown tier"):
        tier_axes("rms_norm", tier="quick")


def test_the_kv_axis_belongs_to_the_model_and_the_length_axis_to_the_family():
    assert registry.axes("qwen35") == registry.axes("gemma4") == registry.AXES_INHERITED   # no deviation declared
    assert registry.axes("qwen35")["kv_lengths"] == KV_LENGTHS
    with pytest.raises(ValueError, match="no registered axes for model"):
        registry.axes("qwen40")
    assert tier_axes("attention", model="qwen35")["kv_lengths"] == registry.axes("qwen35")["kv_lengths"]
    # MoE restricts its own length axis structurally; that is the family's, not the model's, so its KV axis
    # is the inherited one and `rms_norm` on the same model keeps the unrestricted lengths.
    assert tier_axes("moe")["lengths"] == MOE_PREFILL_LENGTHS
    assert tier_axes("rms_norm")["lengths"] == PREFILL_LENGTHS
    assert tier_axes("moe")["kv_lengths"] == KV_LENGTHS
    assert tier_axes("moe", tier="fast")["lengths"] == FAST_MOE_PREFILL_LENGTHS


def test_a_fast_run_is_partial_progress_on_the_full_matrix():
    """Coverage derives what a family owes from the full axis, never from a run, so a fast cell that the full
    matrix does not require would be measured and then counted against nothing."""
    whole_axis = 0
    for family, model in sorted(registry.GENERATES):
        for phase in ("prefill", "decode"):
            full = list(matrix(family, phase=phase, model=model))
            fast = list(matrix(family, phase=phase, model=model, tier="fast"))
            where = f"{family}/{model} {phase}"
            assert {c["cell_id"] for c in fast} <= {c["cell_id"] for c in full}, where
            if phase == "prefill":
                assert 0 < len(fast) < len(full), where
            else:
                # Decode runs the full 16-point concurrency axis (1..512) under fast; KV-swept families still narrow KV.
                assert 0 < len(fast) <= len(full), where
            # A declaration covering a whole axis states something about the family, not about one point, and
            # fast keeps every axis's minimum, so those are identical at both tiers. A per-point declaration
            # (a resource ceiling, the MoE cap) only exists where it is visited, so fast carries fewer.
            scoped = [sorted(c["cell_id"] for c in cells if c.get("scope") == "all") for cells in (full, fast)]
            assert scoped[0] == scoped[1], where
            whole_axis += len(scoped[0])
    assert whole_axis == 238


def test_coverage_is_owed_the_full_matrix_whatever_tier_ran():
    from tools.kernel_benchmark.coverage import required_cells
    assert required_cells("rms_norm", "qwen35") == required_cells("rms_norm", "qwen35", tier="full")
    assert len(required_cells("rms_norm", "qwen35", tier="fast")) < len(required_cells("rms_norm", "qwen35"))
    # An explicit tuple wins over the tier on that axis, so one axis can be pinned while the rest stay fast.
    fixed = [c for c in required_cells("rms_norm", "qwen35", tier="fast", lengths=[4096])
             if c["support"] != "not_applicable"]
    assert {c["length"] for c in fixed if c["phase"] == "prefill"} == {4096}
    assert {c["concurrency"] for c in fixed if c["phase"] == "decode"} == set(FAST_CONCURRENCIES)
    # A declaration that covers a whole axis names `PREFILL_LENGTHS[0]` as its representative point, not a
    # point of the axis it was handed, so it reads the same at either tier and under either length tuple.
    def declared(**kw):
        return sorted(c["cell_id"] for c in required_cells("rms_norm", "qwen35", **kw)
                      if c["support"] == "not_applicable")
    assert declared() == declared(tier="fast") == declared(tier="fast", lengths=[4096]) != []


def test_priority_follows_family_not_shape():
    # Plan v3: main-table families are P0 across the whole matrix; leaves are P1.
    assert {c["priority"] for c in matrix("attention", phase="prefill", model="gemma4")} == {"P0"}
    assert {c["priority"] for c in matrix("moe", phase="decode")} == {"P0"}
    assert {c["priority"] for c in matrix("rms_norm", phase="prefill")} == {"P1"}
    assert template("rms_norm")["case"]["priority"] == "P1"
    assert template("attention", model="gemma4")["case"]["priority"] == "P0"


def test_resources_do_not_assume_workspace_or_ring_cache():
    cell = next(c for c in matrix("attention", phase="decode", model="gemma4", concurrencies=[128], kv_lengths=[131072])
                if c["instance"] == "rollout")
    r = resource_estimate(cell)
    assert r["known_bytes"]["kv"] == 2 * 128 * 131072 * 2 * 512 * 2
    assert r["fits"] == "unknown" and r["workspace_bytes"] is None
    swa_cell = next(c for c in matrix("sliding_attention", phase="decode", model="gemma4",
                                      concurrencies=[128], kv_lengths=[131072], window=1024)
                    if c["instance"] == "rollout" and c["kv_length"] == 131072)
    assert resource_estimate(swa_cell)["known_bytes"]["kv"] == 2 * 128 * 131072 * 8 * 256 * 2


def test_templates_validate():
    for family, model in (("rms_norm", "qwen35"), ("rms_norm", "gemma4"), ("attention", "gemma4")):
        assert validate_manifest(template(family, model=model)), (family, model)


def test_manifest_rejects_invalid_protocol():
    cases = (
        ("case", "concurrency", 2), ("case", "mode", "F_inference_x"), ("case", "model", "gemma4"),
        ("case", "rows_per_token", 3), ("case", "instance", "nope"), ("case", "length", True),
        ("case", "width", 123), ("case", "unknown", 1),
        ("measurement", "cache_policy", "mixed"), ("measurement", "samples", 0),
        ("measurement", "rounds", 3), ("measurement", "bootstrap_draws", 3),
        ("measurement", "flush_bytes", -1), ("measurement", "cv_limit", float("nan")),
        ("measurement", "invocations_per_sample", 0), ("measurement", "invocations_per_sample", 4001),
        ("measurement", "invocations_per_sample", "many"), ("measurement", "target_sample_ms", 0),
        ("fidelity", "mae", float("inf")), ("fidelity", "cosine", 1.1),
    )
    failures = []
    for section, key, value in cases:
        m = manifest()
        m[section][key] = value
        try:
            validate_manifest(m)
        except ValueError:
            continue
        failures.append(f"({section!r}, {key!r}, {value!r}) did not raise ValueError")
    assert not failures, "\n".join(failures)


def test_harness_controls_reuse_candidate_only():
    m = manifest()
    m["control"] = "aa"
    m["arms"]["baseline"]["provider"] = "qwen35_rms"
    assert validate_manifest(m)
    m["control"] = "known_2x"
    with pytest.raises(ValueError):
        validate_manifest(m)
    m["arms"]["baseline"]["provider"] = "qwen35_rms_twice"
    assert validate_manifest(m)
    m["comparison"] = "cross_runtime"
    with pytest.raises(ValueError, match="same_runtime"):
        validate_manifest(m)
    m = manifest()
    m["arms"]["baseline"]["provider"] = "qwen35_rms_twice"  # No silent control without the flag.
    with pytest.raises(ValueError):
        validate_manifest(m)


def test_missing_and_wrong_runtime():
    m = manifest()
    del m["seed"]
    with pytest.raises(ValueError):
        validate_manifest(m)
    m = manifest()
    m["arms"]["baseline"]["python"] = "/other/python"
    with pytest.raises(ValueError, match="same_runtime"):
        validate_manifest(m)
    m["comparison"] = "cross_runtime"
    assert validate_manifest(m)


def test_process_schedule_is_abba_without_shared_process():
    assert process_schedule(4) == [(0, "candidate"), (0, "baseline"), (1, "baseline"), (1, "candidate"),
                                   (2, "candidate"), (2, "baseline"), (3, "baseline"), (3, "candidate")]


def test_every_timing_has_reset_flush_and_one_invocation():
    events = []
    def mark(name):
        return lambda: events.append(name)
    for _ in range(3):
        timed_body(mark("kernel"), reset=mark("reset"), flush=mark("flush"))
    assert events == ["reset", "flush", "kernel"] * 3


class FakeTorch:
    """Just enough of torch.cuda to observe what a Graph capture records."""
    def __init__(self):
        class Ctx:
            def __enter__(self): return self
            def __exit__(self, *a): return False
        class Cuda:
            pass
        self.cuda = Cuda()
        self.cuda.graph = lambda graph, stream=None: Ctx()
        self.inference_mode = Ctx


def test_batched_capture_keeps_one_eviction_per_invocation():
    log = []
    bodies = [lambda i=i: log.append(f"kernel{i}") or (i,) for i in range(2)]
    outputs = capture_body(FakeTorch(), None, None, bodies, 3,
                           flush=lambda: log.append("flush"), reset=lambda: log.append("reset"))
    # Rotation over input copies; outputs are those of the last invocation.
    assert outputs == (0,) and log == ["reset", "flush", "kernel0", "reset", "flush", "kernel1",
                                       "reset", "flush", "kernel0"]
    log.clear()
    capture_body(FakeTorch(), None, None, [lambda: ()], 3,
                 flush=lambda: log.append("flush"), reset=lambda: log.append("reset"))
    assert log == ["reset", "flush"] * 3  # Eviction-only control graph: same structure, no kernel.


def test_difference_samples_cancel_eviction_and_alternate_order():
    order = []
    full = iter([110., 111., 109., 110.])
    control = iter([100., 100., 99., 100.])
    samples, f, c = difference_samples(lambda: order.append("F") or next(full),
                                       lambda: order.append("C") or next(control), 4, 10)
    assert order == ["C", "F", "F", "C", "C", "F", "F", "C"]
    assert samples == pytest.approx([1.0, 1.1, 1.0, 1.0])


def test_common_invocations_come_from_the_slower_arm():
    assert choose_invocations([0.002, 0.004], 10.0) == 2500
    assert choose_invocations([0.0001, 0.0004], 10.0) == 4000  # clamped
    assert choose_invocations([0.5, 2.0], 10.0) == 5
    assert choose_invocations([150.0, 120.0], 10.0) == 1
    with pytest.raises(ValueError):
        choose_invocations([0.0, 0.0], 10.0)


def test_l2_size_and_cache_policy_fail_closed():
    assert cache_sizes("cold_l2", 100)["flush_bytes"] == 200
    assert cache_sizes("hot", 100)["flush_bytes"] == 0
    assert cache_sizes("cold_l2", 0, 100)["l2_source"] == "manifest_override"
    for args in [("cold_l2", 0), ("cold_l2", 100, 200), ("cold_l2", 100, 0, 99), ("cold_l2", 100, 0, 100)]:
        with pytest.raises(ValueError):
            cache_sizes(*args)


def test_parity_does_not_trigger_retest_and_interval_can_be_unresolved():
    r = ratio_summary([([1.] * 3, [1.] * 3)] * 6, draws=200)
    assert r["resolution"] == "unresolved" and r["retest_reasons"] == []
    assert r["non_inferior_1p5"] is True and r["strict_non_slower"] is True
    r = ratio_summary([([1.01] * 3, [1.] * 3)] * 6, draws=200)
    assert r["resolution"] == "candidate_slower" and r["retest_reasons"] == []
    assert r["candidate_over_baseline"] == pytest.approx(1.01)
    assert r["non_inferior_1p5"] is True and r["strict_non_slower"] is False


def test_ratio_summary_non_inferior_and_strict_non_slower_boundaries():
    # Tightly slower beyond 1.5%: both False.
    r_slow = ratio_summary([([1.03] * 3, [1.] * 3)] * 6, draws=200)
    assert r_slow["non_inferior_1p5"] is False and r_slow["strict_non_slower"] is False
    # Mean above 1.015 but 95% CI lower bound crosses into [1.0, 1.015]: non_inferior_1p5 True, strict False.
    r_ci_band = ratio_summary([([c] * 3, [1.] * 3) for c in (1.01, 1.03, 1.01, 1.03, 1.01, 1.03)], draws=200)
    assert r_ci_band["candidate_over_baseline"] > 1.015
    assert 1.0 < r_ci_band["confidence_95"][0] <= 1.015
    assert r_ci_band["non_inferior_1p5"] is True and r_ci_band["strict_non_slower"] is False
    # Wide CI whose lower bound <= 1.0 even though point estimate > 1.015: both True.
    r_ci_one = ratio_summary([([c] * 3, [1.] * 3) for c in (0.98, 1.06, 0.98, 1.06, 0.98, 1.06)], draws=200)
    assert r_ci_one["candidate_over_baseline"] > 1.015 and r_ci_one["confidence_95"][0] <= 1.0
    assert r_ci_one["non_inferior_1p5"] is True and r_ci_one["strict_non_slower"] is True


def test_aa_bimodal_processes_are_unresolved():
    # Observed A/A RMS32K process medians (us): two fast-placement candidate processes.
    cand = [53.65, 53.509, 52.807, 53.516, 52.796, 53.644]
    base = [53.637, 53.653, 53.624, 53.632, 53.663, 53.607]
    r = ratio_summary([([c] * 3, [b] * 3) for c, b in zip(cand, base)], draws=2000)
    assert r["resolution"] == "unresolved"
    lo, hi = r["bootstrap_confidence_95_diagnostic"]
    assert hi < 1  # The percentile bootstrap alone would have claimed a difference.


def test_process_variation_is_not_hidden_by_many_inner_samples():
    pairs = [([v] * 1000, [1.] * 1000) for v in (0.8, 1.2, 0.8, 1.2)]
    r = ratio_summary(pairs, draws=1000)
    assert r["confidence_95"][0] < 1 < r["confidence_95"][1]
    assert r["process_pairs"] == 4 and r["retest_reasons"]


def test_invalid_samples_rejected():
    for bad in (float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            stability([1., bad, 1.], cv_limit=.05, drift_limit=.05)


def test_process_level_samples_must_be_positive():
    # Pilots and process medians stay strictly positive; only raw differences may dip.
    from tools.kernel_benchmark.stats import checked_samples
    for bad in (0, -1):
        with pytest.raises(ValueError):
            checked_samples([1., bad, 1.])


def test_atomic_json_and_source_pin_mismatch(tmp_path):
    p = tmp_path / "test.json"
    write_json(p, {"a": 1})
    expected = {str(p): sha256(p)}
    assert verify_files(expected) == expected
    with pytest.raises(ValueError):
        write_json(p, {"bad": float("nan")})
    assert json.loads(p.read_text()) == {"a": 1}
    p.write_text("changed")
    with pytest.raises(ValueError):
        verify_files(expected)


def test_pair_rejects_false_ratios(tmp_path):
    mutations = ("inputs", "status", "cache", "round", "nan", "graph", "artifact", "runtime",
                 "candidate_inexact", "invocations", "digest")
    failures = []
    for mutation in mutations:
        case_dir = tmp_path / mutation
        case_dir.mkdir()
        m = manifest()
        a, b = [receipt(m, arm, 0, case_dir) for arm in ("candidate", "baseline")]
        if mutation == "inputs": b["input_sha256"] = "different"
        if mutation == "status": b["status"] = "unsupported"
        if mutation == "cache": b["cache_policy"] = "hot"
        if mutation == "round": b["round"] = 2
        if mutation == "nan": b["measurement"]["samples_ms"][0] = float("nan")
        if mutation == "graph": b["measurement"]["changed_input_graph"] = []
        if mutation == "artifact": Path(b["output_path"]).write_bytes(b"modified")
        if mutation == "runtime": b["runtime"]["torch_sha256"] = "different"
        if mutation == "candidate_inexact": a["measurement"]["changed_input_graph"][0].update(exact=False, equal=0)
        if mutation == "invocations": b["measurement"]["invocations_per_sample"] = 2
        if mutation == "digest": del a["output_digest"]
        try:
            validate_pair(m, a, b, 0)
        except ValueError:
            continue
        failures.append(f"mutation={mutation!r} did not raise ValueError")
    assert not failures, "\n".join(failures)


def test_baseline_need_not_be_graph_exact(tmp_path):
    m = manifest()
    a, b = [receipt(m, arm, 0, tmp_path) for arm in ("candidate", "baseline")]
    b["measurement"]["changed_input_graph"][0].update(exact=False, equal=0)
    validate_pair(m, a, b, 0)


def fake_executor(m, calls, tmp_path, *, failure=None, pilots=None, saved=True):
    def execute(command, log, timeout, env=None):
        output = Path(command[command.index("--output") + 1])
        if "--calibrate" in command:
            arm = command[command.index("--arm") + 1]
            calls.append(("calibrate", arm))
            write_json(output, {"arm": arm, "status": "calibrated", "pilot_ms": [pilots[arm]] * 5})
            return {"returncode": 0, "timed_out": False}
        if "--compare" in command:
            calls.append(("compare",))
            write_json(output, {"passed": failure != "fidelity", "checks": [{
                "passed": True, "finite": True, "count": 1024 * 2048, "mae": 0., "cosine": 1.,
                "thresholds": m["fidelity"]}]})
        else:
            arm = command[command.index("--arm") + 1]
            i = int(command[command.index("--round") + 1])
            calls.append((i, arm))
            manifest_k = json.loads(Path(command[command.index("--manifest") + 1]).read_text())
            r = receipt(manifest_k, arm, i, tmp_path, saved=saved)
            if failure == "candidate_digest" and arm == "candidate" and i == 2:
                r["output_digest"] = "d" * 64
            if failure == "unsupported":
                r["status"] = "unsupported"
            if failure == "timeout":
                return {"returncode": -9, "timed_out": True}
            write_json(output, r)
            if failure == "unsupported":
                return {"returncode": 1, "timed_out": False}
        return {"returncode": 0, "timed_out": False}
    return execute


def test_controller_end_to_end_without_gpu(tmp_path):
    m, calls = manifest(), []
    r = run(m, tmp_path / "run", executor=fake_executor(m, calls, tmp_path))
    assert [c for c in calls if c != ("compare",)] == process_schedule(4)
    assert calls.count(("compare",)) == 1  # Full-output fidelity once, on round 0.
    assert r["status"] == "diagnostic_complete" and r["validation"] == "full_output_round0"
    assert r["ratio"]["candidate_over_baseline"] == 2
    assert r["main_table_eligible"] is False
    assert len(r["pairs"]) == 4
    assert not (tmp_path / "0-candidate.pt").exists()  # Passed artifacts are dropped.
    with pytest.raises(FileExistsError):
        run(m, tmp_path / "run", executor=fake_executor(m, calls, tmp_path))


def test_controller_retains_failure_without_ratio(tmp_path):
    for failure in ("unsupported", "timeout", "fidelity", "candidate_digest"):
        case_dir = tmp_path / failure
        case_dir.mkdir()
        m, calls = manifest(), []
        r = run(m, case_dir / "run", executor=fake_executor(m, calls, case_dir, failure=failure))
        assert r["status"] in ("incomplete", "invalid_comparison"), failure
        assert "ratio" not in r, failure
        assert json.loads((case_dir / "run/report.json").read_text()) == r, failure
        arms = [c for c in calls if c != ("compare",)]
        if failure in ("unsupported", "timeout"):
            assert len(arms) == 1, failure
        elif failure == "fidelity":
            assert len(arms) == 2, failure  # Do not spend more rounds after a failed first pair.
            assert (case_dir / "0-candidate.pt").exists(), failure  # Failed artifacts are retained.
        else:
            assert len(arms) == 6 and "changed between rounds" in r["error"], failure


def test_output_budget_keeps_timing_and_marks_partial_validation(tmp_path):
    m, calls = manifest(), []
    r = run(m, tmp_path / "run", executor=fake_executor(m, calls, tmp_path, saved=False))
    assert r["status"] == "diagnostic_complete" and r["validation"] == "partial_validation"
    assert ("compare",) not in calls and r["ratio"]["candidate_over_baseline"] == 2


def test_auto_invocations_resolve_from_slower_arm(tmp_path):
    m, calls = manifest(), []
    m["measurement"]["invocations_per_sample"] = "auto"
    r = run(m, tmp_path / "run", executor=fake_executor(
        m, calls, tmp_path, pilots={"candidate": 0.5, "baseline": 2.0}))
    assert calls[:2] == [("calibrate", "candidate"), ("calibrate", "baseline")]
    assert r["calibration"]["invocations_per_sample"] == 5
    resolved = json.loads((tmp_path / "run/manifest.json").read_text())
    assert resolved["measurement"]["invocations_per_sample"] == 5
    assert r["manifest_sha256"] == digest(resolved) and r["status"] == "diagnostic_complete"


def test_fidelity_cannot_skip_population():
    for checks in ([], [{"passed": True}], [{"passed": True, "finite": True, "count": 1}]):
        with pytest.raises(ValueError):
            validate_fidelity(manifest(), {"passed": True, "checks": checks})


def test_missing_interpreter_is_a_durable_failure(tmp_path):
    result = execute(["/nonexistent/kernel-benchmark-python"], tmp_path / "error.log", 1)
    assert result["returncode"] == 127 and not result["timed_out"]


def test_record_schema_measured_requires_provenance(tmp_path):
    r = receipt(manifest(), "candidate", 0, tmp_path)
    assert validate_record(r)
    del r["runtime"]
    with pytest.raises(ValueError):
        validate_record(r)
    r["status"] = "failed"
    assert validate_record(r)


def test_cpu_full_population_fidelity(tmp_path):
    import torch
    from tools.kernel_benchmark.worker import compare_outputs
    a, b = tmp_path / "a.pt", tmp_path / "b.pt"
    torch.save((torch.arange(100, dtype=torch.float32),), a)
    torch.save((torch.arange(100, dtype=torch.float32),), b)
    assert compare_outputs(a, b, {"mae": 0, "cosine": .9999})["passed"]
    torch.save((torch.zeros(100),), b)
    assert not compare_outputs(a, b, {"mae": 0, "cosine": .9999})["passed"]
    torch.save((torch.full((100,), float("nan")),), b)
    r = compare_outputs(a, b, {"mae": 1, "cosine": .9})
    assert not r["passed"]
    json.dumps(r, allow_nan=False)


# ---- Qwen3.5 RMSNorm family -------------------------------------------------------------------

from tools.kernel_benchmark import coverage as coverage_module  # noqa: E402
from tools.kernel_benchmark.contract import (  # noqa: E402
    MODES, QWEN35_SHAPES, TRAINING_MODES, case_rows, fidelity_thresholds, rounds_for)


def test_qwen35_shapes_are_sourced_and_cover_all_101_norms():
    assert {k: (v["width"], v["rows_per_token"]) for k, v in QWEN35_SHAPES.items()} == {
        "hidden": (2048, 1), "q_norm": (256, 16), "k_norm": (256, 2), "q_norm_rollout": (256, 16),
        "k_norm_rollout": (256, 2), "q_norm_train": (256, 16), "k_norm_train": (256, 2)}
    # verl/qwen3_5/modeling.py census; the HEADS-layout instances re-measure the same q/k modules (`layout_of`)
    assert sum(v["count"] for v in QWEN35_SHAPES.values() if "layout_of" not in v) == 101
    assert {k: v["layout_of"] for k, v in QWEN35_SHAPES.items() if "layout_of" in v} == {
        "q_norm_rollout": "q_norm", "k_norm_rollout": "k_norm", "q_norm_train": "q_norm", "k_norm_train": "k_norm"}
    assert all(v["eps"] == 1e-6 and v["sources"] and all(".py:" in s for s in v["sources"])
               for v in QWEN35_SHAPES.values())


def test_template_defaults_to_qwen35():
    t = template("rms_norm")
    assert t["case"]["model"] == "qwen35" and t["arms"]["candidate"]["provider"] == "qwen35_rms"
    assert t["arms"]["baseline"]["provider"] == "liger_rms"
    assert {c["model"] for c in matrix("rms_norm", phase="prefill")} == {"qwen35"}


def test_qwen35_matrix_counts_per_mode():
    everything = list(matrix("rms_norm", phase="prefill")) + list(matrix("rms_norm", phase="decode"))
    na = [c for c in everything if c["support"] == "not_applicable"]
    cells = [c for c in everything if c["support"] != "not_applicable"]
    count = lambda mode, phase: sum(c["mode"] == mode and c["phase"] == phase for c in cells)
    # 3 rows-path + 2 rollout HEADS instances run F_inference; 3 + 2 train HEADS instances run the training modes
    n_pref = len(PREFILL_LENGTHS)
    n_conc = len(CONCURRENCIES)
    assert count("F_inference", "prefill") == 5 * n_pref and count("F_inference", "decode") == 5 * n_conc
    assert count("F_training", "prefill") == 5 * n_pref
    assert count("B", "prefill") == 5 * n_pref and count("F+B", "prefill") == 5 * n_pref
    assert not any(c["phase"] == "decode" and c["mode"] in TRAINING_MODES for c in everything)
    assert len(cells) + len(na) == len({c["cell_id"] for c in everything}) == len(everything)
    # 10 explicit declarations: the HEADS instances exist in one regime only
    assert len(na) == 10 and all(c["cell_id"].endswith("-na") and c["reason"] for c in na)
    assert {(c["instance"], c["mode"], c["phase"]) for c in na} == (
        {(i, m, "prefill") for i in ("q_norm_rollout", "k_norm_rollout") for m in TRAINING_MODES}
        | {(i, "F_inference", p) for i in ("q_norm_train", "k_norm_train") for p in ("prefill", "decode")})
    q = [c for c in cells if c["instance"] == "q_norm" and c["mode"] == "F_inference"]
    assert {c["rows"] for c in q if c["phase"] == "prefill"} == {16 * n for n in PREFILL_LENGTHS}
    assert {c["rows"] for c in q if c["phase"] == "decode"} == {16 * b for b in CONCURRENCIES}
    assert {c["candidate"] for c in cells if c["mode"] in ("B", "F+B")} == {"qwen35_rms"}
    assert not any(c["resource_review"] for c in cells)
    heads = {c["instance"] for c in cells} - {"hidden", "q_norm", "k_norm"}
    assert heads == {"q_norm_rollout", "k_norm_rollout", "q_norm_train", "k_norm_train"}


def test_resource_review_marks_cells_above_150_gib():
    cell = next(matrix("rms_norm", phase="prefill", mode="F+B", lengths=[262144]))
    assert resource_estimate(cell)["lower_bound_bytes"] < 150 << 30
    big = {**cell, "concurrency": 1, "length": 262144 * 64}
    assert resource_estimate(big)["lower_bound_bytes"] > 150 << 30


def test_rounds_rule():
    assert rounds_for(2048) == 16 and rounds_for(2049) == 6
    by_id = {c["cell_id"]: c for c in matrix("rms_norm", phase="prefill")}
    assert by_id["qwen35-rms-hidden-finf-prefill-2048"]["rounds"] == 16
    assert by_id["qwen35-rms-hidden-finf-prefill-8192"]["rounds"] == 6
    assert by_id["qwen35-rms-q_norm-finf-prefill-1024"]["rounds"] == 6


def test_decode_rejected_for_training_modes():
    for mode in sorted(TRAINING_MODES):
        with pytest.raises(ValueError, match="no decode"):
            list(matrix("rms_norm", phase="decode", mode=mode))
        with pytest.raises(ValueError, match="no decode"):
            validate_manifest(qwen_manifest(mode=mode, phase="decode", length=1, concurrency=8))
    assert validate_manifest(qwen_manifest(mode="F_inference", phase="decode", length=1, concurrency=8))


def test_manifest_validates_candidate_providers_per_mode():
    for provider in ("qwen35_rms", "qwen35_rms_fused"):
        for mode in MODES:
            if provider == "qwen35_rms_fused":
                with pytest.raises(ValueError):
                    validate_manifest(qwen_manifest(mode=mode, provider=provider))
            else:
                assert validate_manifest(qwen_manifest(mode=mode, provider=provider)), (mode, provider)


def test_qwen35_controls_and_shape_checks():
    for control in ("aa", "known_2x"):
        assert validate_manifest(qwen_manifest(control=control))
        assert validate_manifest(qwen_manifest(mode="F_training", control=control))
    m = qwen_manifest(instance="q_norm")
    m["case"]["width"] = 2048
    with pytest.raises(ValueError, match="QWEN35_SHAPES"):
        validate_manifest(m)
    m = qwen_manifest()
    m["arms"]["baseline"]["provider"] = "gemma_rms"
    with pytest.raises(ValueError):
        validate_manifest(m)


def test_output_contract_is_per_arm_and_mode_dependent(monkeypatch):
    m = qwen_manifest(mode="F+B")
    c = m["case"]
    assert [o["shape"] for o in expected_outputs(c, "qwen35_rms")] == [[1024, 2048], [1024, 2048], [2048]]
    assert [o["dtype"] for o in expected_outputs(c, "qwen35_rms")] == ["torch.bfloat16", "torch.bfloat16", "torch.float32"]
    assert len(expected_outputs(qwen_manifest(mode="B")["case"], "liger_rms")) == 2
    assert len(expected_outputs(qwen_manifest(mode="F_training")["case"], "liger_rms")) == 1
    assert case_rows(qwen_manifest(instance="q_norm", length=1024)["case"]) == 16 * 1024


def test_validate_pair_holds_each_arm_to_its_own_dw_dtype(tmp_path, monkeypatch):
    import tools.kernel_benchmark.contract as contract
    monkeypatch.setitem(contract.DW_DTYPE, "liger_rms", "torch.bfloat16")   # e.g. BF16 W given to Liger
    m = qwen_manifest(mode="B")
    a, b = [receipt(m, arm, 0, tmp_path) for arm in ("candidate", "baseline")]
    assert b["output_contract"][1]["dtype"] == "torch.bfloat16" and a["output_contract"][1]["dtype"] == "torch.float32"
    validate_pair(m, a, b, 0)
    b["output_contract"][1]["dtype"] = "torch.float32"     # arm claims a dtype it was not declared to have
    with pytest.raises(ValueError):
        validate_pair(m, a, b, 0)


def test_fidelity_compares_mixed_dtypes_and_per_output_thresholds(tmp_path, monkeypatch):
    import torch
    import tools.kernel_benchmark.contract as contract
    from tools.kernel_benchmark.worker import compare_outputs
    monkeypatch.setitem(contract.DW_DTYPE, "liger_rms", "torch.bfloat16")
    m = qwen_manifest(mode="B")
    m["fidelity"]["dw_mae"] = 0.5
    case, arms = m["case"], m["arms"]
    limits = fidelity_thresholds(case, m["fidelity"])
    assert [l["mae"] for l in limits] == [0.001, 0.5]
    dx, dw = torch.zeros(1024, 2048, dtype=torch.bfloat16), torch.ones(2048)
    left, right = tmp_path / "a.pt", tmp_path / "b.pt"
    torch.save((dx, dw), left)
    torch.save((dx.clone(), (dw + 0.25).to(torch.bfloat16)), right)
    declared = [expected_outputs(case, arms[arm]["provider"]) for arm in ("candidate", "baseline")]
    result = compare_outputs(left, right, m["fidelity"], per_output=limits, declared=declared)
    assert result["passed"] and result["checks"][1]["mixed_dtype"]
    assert result["checks"][1]["dtypes"] == ["torch.float32", "torch.bfloat16"]
    validate_fidelity(m, {"passed": True, "checks": [{**c, "finite": True} for c in result["checks"]]})
    torch.save((dx, dw.to(torch.bfloat16)), left)         # candidate dtype deviates from its declaration
    with pytest.raises(ValueError, match="declared"):
        compare_outputs(left, right, m["fidelity"], per_output=limits, declared=declared)


def test_torch_math_backward_matches_float64_reference():
    """The exact default-training backward body (verl modeling.py), on CPU in FP32 autograd."""
    import torch
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    from invariant_kernel.integrations.transformers.qwen3_5.modeling import _ZeroCenteredNorm
    from tools.kernel_benchmark.rms_norm import _Ctx
    g = torch.Generator().manual_seed(0)
    x = torch.randn(64, 256, generator=g).bfloat16()
    w = torch.randn(256, generator=g).bfloat16().float()
    dy = torch.randn(64, 256, generator=g).bfloat16()
    ctx = _Ctx()
    ctx.saved_tensors, ctx.eps = (x, w), 1e-6
    with torch.inference_mode(False):
        dx, dw, _ = _ZeroCenteredNorm.backward(ctx, dy)
        dx2, dw2, _ = _ZeroCenteredNorm.backward(ctx, dy)   # replay-idempotent: no accumulation
    xd, wd, gd = x.double(), w.double(), dy.double()
    inv = torch.rsqrt(xd.square().mean(-1, keepdim=True) + 1e-6)
    u = gd * (1 + wd)
    ref_dx = u * inv - xd * (u * xd).mean(-1, keepdim=True) * inv ** 3
    ref_dw = (gd * xd * inv).sum(0)
    assert dx.dtype == torch.bfloat16 and dw.dtype == torch.float32
    assert torch.allclose(dx.double(), ref_dx, rtol=2e-2, atol=2e-2) and torch.allclose(dw.double(), ref_dw, rtol=1e-4, atol=1e-4)
    assert torch.equal(dx, dx2) and torch.equal(dw, dw2)


def test_provider_pins_cover_every_imported_module():
    from tools.kernel_benchmark.adapters import provider_modules
    from tools.kernel_benchmark.rms_norm import gemma4_rms_provider_modules
    case = qwen_manifest(mode="F_inference")["case"]
    assert provider_modules("qwen35_rms", case) == (
        "invariant_kernel.kernels.qwen35.norm_rope",
        "invariant_kernel.kernels.common.rms_norm",
    )
    for mode in ("F_training", "B", "F+B"):
        case = {**case, "mode": mode}
        rms_mods = provider_modules("qwen35_rms", case)
        assert rms_mods[0].endswith("qwen3_5.modeling") and rms_mods[-1].endswith("common.rms_norm")
        with pytest.raises(ValueError, match="unknown qwen35 RMSNorm provider"):
            provider_modules("qwen35_rms_fused", case)
        assert provider_modules("liger_rms", case) == ("liger_kernel.ops.rms_norm",)
    assert "invariant_kernel.kernels.common.rms_norm" in gemma4_rms_provider_modules("gemma_rms", {"mode": "F_inference"})
    g4_fb = gemma4_rms_provider_modules("gemma_rms", {"mode": "F+B"})
    assert "invariant_kernel.kernels.common.rms_norm" in g4_fb
    assert not any("gemma4_rms_backward" in m for m in g4_fb)


def fake_run(root, name, cell, *, state, seed=1):
    run = root / name
    m = qwen_manifest(mode=cell["mode"], instance=cell["instance"], provider=cell["candidate"],
                      phase=cell["phase"], length=cell["length"], concurrency=cell["concurrency"])
    write_json(run / "manifest.json", m)
    report = {"manifest_sha256": digest(m), "status": "diagnostic_complete", "validation": "full_output_round0",
              "failures": [], "ratio": {"candidate_over_baseline": 1.0 + seed / 100, "confidence_95": [0.9, 1.1],
                                        "resolution": "unresolved"}}
    if state == "failed":
        report = {"manifest_sha256": digest(m), "status": "incomplete", "failures": [
            {"round": 0, "arm": "baseline", "status": "oom", "error": "out of memory"}]}
    if state == "partial":
        report["validation"] = "partial_validation"
    write_json(run / "report.json", report)


def test_coverage_reports_done_failed_missing_and_exit_code(tmp_path, capsys):
    cells = [c for c in coverage_module.required_cells("rms_norm", "qwen35") if c["support"] != "not_applicable"]
    assert len(cells) > 200
    fake_run(tmp_path, "a", cells[0], state="done")
    fake_run(tmp_path, "b", cells[1], state="failed")
    fake_run(tmp_path, "c", cells[2], state="partial")
    fake_run(tmp_path, "d", cells[1], state="done", seed=2)      # a later good run supersedes the failure
    fake_run(tmp_path, "e", cells[3], state="failed")
    stale = tmp_path / "stale"
    write_json(stale / "manifest.json", qwen_manifest(length=32768))
    write_json(stale / "report.json", {"manifest_sha256": "0" * 64, "status": "diagnostic_complete"})
    report = coverage_module.coverage("rms_norm", "qwen35", tmp_path)
    by_id = {c["cell_id"]: c for c in report["cells"]}
    assert by_id[cells[0]["cell_id"]]["state"] == "done" and by_id[cells[0]["cell_id"]]["ci"] == [0.9, 1.1]
    assert by_id[cells[1]["cell_id"]]["state"] == "done" and by_id[cells[1]["cell_id"]]["ratio"] == pytest.approx(1.02)
    assert by_id[cells[2]["cell_id"]]["status"] == "partial_validation"
    assert by_id[cells[3]["cell_id"]]["state"] == "failed" and by_id[cells[3]["cell_id"]]["status"] == "oom"
    assert by_id["qwen35-rms-hidden-finf-prefill-32768"]["status"] == "stale_manifest"
    assert (report["done"], report["failed"], report["missing"], report["not_applicable"], report["complete"]) == (
        2, 3, len(cells) - 5, 10, False)
    from tools.kernel_benchmark.__main__ import main
    with pytest.raises(SystemExit) as exit_info:
        main(["coverage", "--family", "rms_norm", "--model", "qwen35", "--runs", str(tmp_path)])
    assert exit_info.value.code == 1
    out = capsys.readouterr().out
    assert "DONE" in out and "FAILED" in out and "MISSING" in out and "oom: out of memory" in out


def test_coverage_ignores_moved_aside_runs(tmp_path):
    """A cell that was measured, moved aside, then re-ran as a failure is reported failed, not done.

    The aside's report and manifest were written together, so the stale_manifest check is
    self-referential there; without skipping asides, `rank` lets the superseded `done` outrank the
    live `failed` and the cell is reported covered although the live run never succeeded.
    """
    import os

    cell = next(c for c in coverage_module.required_cells("rms_norm", "qwen35") if c["support"] != "not_applicable")
    cid = cell["cell_id"]
    aside = f"{cid}.aside-20261108T000000Z-pinned"
    fake_run(tmp_path, aside, cell, state="done")
    fake_run(tmp_path, cid, cell, state="failed")
    os.utime(tmp_path / aside / "report.json", (2 ** 31, 2 ** 31))   # newest too: not an mtime tie-break
    report = coverage_module.coverage("rms_norm", "qwen35", tmp_path)
    row = {c["cell_id"]: c for c in report["cells"]}[cid]
    assert (row["state"], row["status"]) == ("failed", "oom")
    assert report["done"] == 0 and report["complete"] is False
    assert (tmp_path / aside / "report.json").is_file()             # skipped, never deleted


def test_coverage_cli_and_matrix_cli_run(tmp_path, capsys):
    req = coverage_module.required_cells("rms_norm", "qwen35")
    n_run = sum(c["support"] != "not_applicable" for c in req)
    n_na = sum(c["support"] == "not_applicable" for c in req)
    for args in (["matrix", "--family", "rms_norm", "--model", "qwen35", "--phase", "all", "--output", str(tmp_path / "m.json")],
                 ["template", "--output", str(tmp_path / "t.json")]):
        kbench_main(args)
    plan = json.loads((tmp_path / "m.json").read_text())
    assert plan["cell_count"] == len(req) and plan["not_applicable"] == n_na and json.loads((tmp_path / "t.json").read_text())["case"]["model"] == "qwen35"
    capsys.readouterr()
    with pytest.raises(SystemExit) as exit_info:
        kbench_main(["coverage", "--family", "rms_norm", "--model", "qwen35", "--runs", str(tmp_path)])
    assert exit_info.value.code == 1
    assert f"required={len(req)} done=0 failed=0 missing={n_run}" in capsys.readouterr().out


def test_manifest_generation_writes_valid_manifests_with_pins(tmp_path):
    import torch, triton
    from tools.kernel_benchmark.manifests import generate, MAX_OUTPUT_BYTES
    site = Path(torch.__file__).resolve().parents[1]
    assert Path(triton.__file__).resolve().parents[1] == site
    liger = site / "liger_kernel/ops/rms_norm.py"
    if not liger.is_file():
        pytest.skip("liger_kernel is not installed in this interpreter")
    n_run = sum(c["support"] != "not_applicable" for c in coverage_module.required_cells("rms_norm", "qwen35"))
    index = generate("rms_norm", "qwen35", tmp_path / "out", python=sys.executable, site=site,
                     artifact_dir="/tmp/artifacts", revision="test", controls=True)
    assert len(index) == n_run + 8 + 6  # 6 prefill + 2 decode controls, plus 6 on the strided HEADS layouts
    m = json.loads(Path(index[0]["manifest"]).read_text())
    assert validate_manifest(m) and m["max_output_bytes"] == MAX_OUTPUT_BYTES == 2 << 30
    assert m["artifact_dir"] == "/tmp/artifacts"


# ---------------------------------------------------------------- campaign launcher (CPU only: fake executor and nvidia-smi)
import argparse  # noqa: E402
import threading  # noqa: E402

from _kbench_helpers import BENCH_DIR, write_synthetic_qwen35_toml  # noqa: E402
from tools.kernel_benchmark import campaign as camp  # noqa: E402


def campaign_toml(tmp_path, *, family_extra="", campaign_extra=""):
    """A tiny campaign: F_inference prefill hidden at L=1024 and 2048 (2 cells) plus aa and known_2x controls."""
    path = tmp_path / "c.toml"
    path.write_text(f"""
[campaign]
name = "t"
repo_root = "{tmp_path}"
runs_dir = "{tmp_path}/runs"
manifests_dir = "{tmp_path}/manifests"
artifact_dir = "{tmp_path}/art"
results_dir = "{tmp_path}/results"
cache_dir = "{tmp_path}/cache"
log_dir = "{tmp_path}/logs"
gpu_wait_s = 0
{campaign_extra}
[env.e]
python = "{sys.executable}"
build = ["uv sync --frozen BUILD-MARKER"]
[[family]]
name = "f"
family = "rms_norm"
model = "qwen35"
candidate_env = "e"
modes = ["F_inference"]
phases = ["prefill"]
instances = ["hidden"]
lengths = [1024, 2048]
{family_extra}
""")
    return path


def world(tmp_path, script=None, busy=None, **extra):
    """Config, fake manifests (sync_manifests replaced), fake executor driven by `script[cell] = [outcome, ...]`."""
    cfg = camp.load_config(campaign_toml(tmp_path, **extra))
    fam = camp.pick_families(cfg)[0]
    cells = camp.select_cells(fam)
    manifests, entries = {}, []
    for c in cells:
        manifests[c["cell_id"]] = qwen_manifest(length=c["length"])
        entries.append({"cell_id": c["cell_id"]})
    for kind, name in (("aa", "ctl-aa-x"), ("known_2x", "ctl-2x-x")):
        manifests[name] = qwen_manifest(control=kind)
        entries.append({"cell_id": name, "control": kind})
    calls, lock, script = [], threading.Lock(), dict(script or {})
    clock = [1_800_000_000.0]

    def execute(cmd, log, timeout, env=None):
        out = Path(cmd[cmd.index("--output") + 1])
        cell = out.name
        with lock:
            calls.append({"cell": cell, "gpu": env["CUDA_VISIBLE_DEVICES"], "env": env, "timeout": timeout})
            plan = script.get(cell, ["ok"])
            outcome = plan.pop(0) if len(plan) > 1 else plan[0]
            clock[0] += 10
        Path(log).write_text(f"log of {cell}: {outcome}\n")
        m = json.loads(Path(cmd[cmd.index("--manifest") + 1]).read_text())
        m["measurement"]["invocations_per_sample"] = 3
        out.mkdir()
        write_json(out / "manifest.json", m)
        control = m.get("control", "none")
        ratio = {"aa": (1.0, [0.99, 1.01], "unresolved"), "known_2x": (0.5, [0.495, 0.505], "candidate_faster"),
                 "none": (0.97, [0.96, 0.98], "candidate_faster"), "bad_aa": (0.9, [0.89, 0.91], "candidate_faster")}
        fail = {"samples": ("failed", "need at least three finite positive device samples"),
                "contended": ("gpu_contended", "other compute processes"), "unsupported": ("unsupported", "no kernel"),
                "oom": ("oom", "out of memory"), "worker_timeout": ("timeout", "process timeout")}
        if outcome in fail:
            write_json(out / "report.json", {"manifest_sha256": digest(m), "status": "incomplete", "failures": [
                {"round": 0, "arm": "baseline", "status": fail[outcome][0], "error": fail[outcome][1]}]})
        elif outcome == "outer_timeout":
            write_json(out / "report.json", {"manifest_sha256": digest(m), "status": "running"})
            return {"returncode": -9, "timed_out": True}
        else:
            r, ci, res = ratio["bad_aa" if outcome == "bad_aa" else control]
            write_json(out / "report.json", {
                "manifest_sha256": digest(m), "status": "diagnostic_complete", "validation": "full_output_round0",
                "failures": [], "pairs": [{"fidelity": {"checks": [{"mae": 0.0, "cosine": 1.0, "max_abs": 0.0}]}}],
                "ratio": {"candidate_over_baseline": r, "confidence_95": ci, "resolution": res, "process_pairs": 4,
                          "candidate_process_medians_ms": [0.0043] * 4, "baseline_process_medians_ms": [0.0045] * 4}})
        return {"returncode": 0 if outcome not in fail else 1, "timed_out": False}

    smi = lambda: {g: list(p) for g, p in (busy or {0: [], 1: [], 2: []}).items()}
    host = camp.Host(execute=execute, smi=smi, sleep=lambda s: None, now=lambda: clock[0], revision=lambda repo: "rev",
                     run_command=lambda *a, **k: (0, ""), environ={})

    def fake_sync(cfg_, fam_, host_, log, *, write, accept_changes=False):
        out = Path(fam_["manifests_dir"])
        for name, m in manifests.items():
            write_json(out / f"{name}.json", m)
        return ({n: out / f"{n}.json" for n in manifests}, {"cells": entries}, {"missing": [], "changed": [], "unchanged": len(entries)})

    return cfg, fam, host, calls, fake_sync, clock


def run_campaign(monkeypatch, tmp_path, cfg_args=None, **kw):
    cfg, fam, host, calls, fake_sync, clock = world(tmp_path, **kw)
    monkeypatch.setattr(camp, "sync_manifests", fake_sync)
    monkeypatch.setattr(camp, "check_envs", lambda *a, **k: None)
    lines = []
    args = argparse.Namespace(config=str(tmp_path / "c.toml"), family=None, gpus=None, dry_run=False, controls_only=False,
                              report_only=False, report_output=None, accept_pin_changes=False)
    for k, v in (cfg_args or {}).items():
        setattr(args, k, v)
    code = camp.campaign_main(args, host=host, stdout=lines.append)
    return code, calls, lines, host


def test_campaign_config_parsing_and_seeded_qwen35_entry(tmp_path):
    cfg = camp.load_config(write_synthetic_qwen35_toml(tmp_path))
    assert cfg["campaign"]["cell_timeout_s"] == 7200 and cfg["campaign"]["known_2x_band"] == [0.49, 0.51]
    fam, moe_fam, *_others = camp.pick_families(cfg)   # the other entries are asserted by their own seeded tests
    assert moe_fam["name"] == "qwen35_moe"      # asserted in detail by test_seeded_moe_family_entry
    assert [f["name"] for f in _others] == ["qwen35_linear", "qwen35_gdn_gated_norm", "qwen35_moe_route", "qwen35_fused_add_norm",
                                            "qwen35_gdn", "qwen35_attention"]
    assert fam["name"] == "qwen35_rms_norm" and fam["max_output_bytes"] == 16 << 30
    assert fam["runs_dir"].endswith("q35-rms") and fam["results_dir"].endswith("q35-rms")
    assert len(camp.select_cells(fam)) == len(coverage_module.required_cells("rms_norm", "qwen35"))
    assert cfg["env"]["liger"]["python"] == f"{camp._resolve_kbench_root()}/liger/bin/python"
    assert any("uv sync --frozen --extra kernels --extra test --no-install-project --no-install-package deep-gemm"
               in c for c in cfg["env"]["golden"]["build"])
    assert any("liger-kernel==0.8.5" in c for c in cfg["env"]["liger"]["build"])
    real_cfg = camp.load_config(BENCH_DIR / "campaigns" / "qwen35.toml")
    assert real_cfg["campaign"]["tier"] == "full" and len(camp.pick_families(real_cfg)) == 9


def test_campaign_config_filters_and_validation(tmp_path):
    fam = camp.pick_families(camp.load_config(campaign_toml(tmp_path)))[0]
    assert len(camp.select_cells(fam)) == 2
    bad = [('variants = ["bogus"]', "unsupported variants"), ("nonsense = 1", "unknown keys"), ('baseline_env = "other"', "unknown env"),
           ('rounds = 2', "rounds must be"), ('tier = "quick"', "unknown tier")]
    for extra, message in bad:
        with pytest.raises(camp.CampaignError, match=message):
            camp.load_config(campaign_toml(tmp_path, family_extra=extra))
    path = campaign_toml(tmp_path)
    path.write_text(path.read_text() + '\n[[family]]\nname = "swa"\nfamily = "swa"\nmodel = "qwen35"\ncandidate_env = "e"\n')
    with pytest.raises(camp.CampaignError, match="no adapter"):    # enabled by default: must not pretend to be runnable
        camp.load_config(path)


def test_campaign_family_takes_a_tier_without_losing_its_pinned_axis(tmp_path):
    """`tier` selects the axis the family runs; an axis the entry pins explicitly still wins over it."""
    full = camp.pick_families(camp.load_config(campaign_toml(tmp_path)))[0]
    fast = camp.pick_families(camp.load_config(campaign_toml(tmp_path, family_extra='tier = "fast"')))[0]
    assert "tier" not in camp.axis_kw(full) and camp.axis_kw(fast)["tier"] == "fast"
    # the entry pins lengths = [1024, 2048], so both tiers plan exactly those two cells
    assert len(camp.select_cells(fast)) == len(camp.select_cells(full)) == 2
    unpinned = camp.load_config(campaign_toml(tmp_path, family_extra='tier = "fast"')).copy()
    entry = {**unpinned["families"][0], "lengths": None, "phases": [], "modes": [], "instances": []}
    assert len(camp.select_cells(entry)) < len(camp.select_cells({**entry, "tier": None}))


def test_disabled_family_is_a_placeholder(tmp_path):
    path = campaign_toml(tmp_path)
    path.write_text(path.read_text() + '\n[[family]]\nname = "gdn"\nfamily = "gdn"\nmodel = "qwen35"\nenabled = false\ncandidate_env = "e"\n')
    cfg = camp.load_config(path)
    assert [f["name"] for f in camp.pick_families(cfg)] == ["f"]
    with pytest.raises(camp.CampaignError, match="placeholder"):
        camp.pick_families(cfg, "gdn")


def test_env_check_failure_prints_recorded_build_commands(tmp_path):
    cfg = camp.load_config(campaign_toml(tmp_path))
    fam = camp.pick_families(cfg)[0]
    lines = []
    host = camp.Host(execute=None, run_command=lambda *a, **k: (1, "ImportError: no liger"))
    with pytest.raises(camp.CampaignError, match="environment check failed"):
        camp.check_envs(cfg, [fam], host, lines.append)
    assert any("BUILD-MARKER" in l for l in lines) and any("no liger" in l for l in lines)
    cfg["env"]["e"]["python"] = str(tmp_path / "missing/bin/python")
    with pytest.raises(camp.CampaignError):
        camp.check_envs(cfg, [fam], host, lines.append)
    assert any("does not exist" in l for l in lines)


def test_dry_run_plans_without_executing_or_writing(monkeypatch, tmp_path):
    code, calls, lines, _ = run_campaign(monkeypatch, tmp_path, {"dry_run": True})
    assert code == 0 and calls == []
    assert any("plan controls: 2 total, {'run': 2}" in l for l in lines)
    assert any("plan cells: 2 total, {'run': 2}" in l for l in lines)
    assert not (tmp_path / "runs").exists() and not (tmp_path / "logs").exists()


def test_resume_skips_completed_cells_and_dry_run_reports_it(monkeypatch, tmp_path):
    first, calls, _, _ = run_campaign(monkeypatch, tmp_path)
    assert first == 0 and len(calls) == 4
    code, calls, lines, _ = run_campaign(monkeypatch, tmp_path)
    assert code == 0 and calls == []
    code, calls, lines, _ = run_campaign(monkeypatch, tmp_path, {"dry_run": True})
    assert any("plan cells: 2 total, {'skip_complete': 2}" in l for l in lines)
    # a completed run whose source manifest changed is stale, not skipped
    cell = camp.select_cells(camp.pick_families(camp.load_config(tmp_path / "c.toml"))[0])[0]["cell_id"]
    m = json.loads((tmp_path / "runs" / cell / "manifest.json").read_text())
    m["seed"] += 1
    write_json(tmp_path / "runs" / cell / "manifest.json", m)
    state = camp.classify(tmp_path / "runs" / cell, tmp_path / "manifests" / f"{cell}.json", camp.load_config(tmp_path / "c.toml")["campaign"], 0)
    assert state["kind"] == "stale"


def test_retry_once_moves_aside_never_deletes(monkeypatch, tmp_path):
    cell = "qwen35-rms-hidden-finf-prefill-1024"
    code, calls, lines, _ = run_campaign(monkeypatch, tmp_path, script={cell: ["samples", "ok"]})
    assert code == 0 and [c["cell"] for c in calls].count(cell) == 2
    asides = sorted(p.name for p in (tmp_path / "runs").glob(f"{cell}.aside-*") if p.is_dir())
    assert len(asides) == 1 and re.fullmatch(cell + r"\.aside-\d{8}T\d{6}Z-failed", asides[0])
    assert (tmp_path / "runs" / f"{asides[0]}.out").read_text().startswith("log of")   # old log moved with it
    assert (tmp_path / "runs" / asides[0] / "report.json").is_file()                    # failed evidence kept
    assert (tmp_path / "runs" / cell / "report.json").is_file()


def test_retry_policy_by_failure_kind(monkeypatch, tmp_path):
    c1, c2 = "qwen35-rms-hidden-finf-prefill-1024", "qwen35-rms-hidden-finf-prefill-2048"
    code, calls, lines, _ = run_campaign(monkeypatch, tmp_path, script={c1: ["contended"], c2: ["unsupported"]})
    names = [c["cell"] for c in calls]
    assert code == 1 and names.count(c1) == 2 and names.count(c2) == 1       # contended retried once, unsupported never
    assert len(list((tmp_path / "runs").glob(f"{c1}.aside-*"))) == 2          # dir + its .out
    code, calls, lines, _ = run_campaign(monkeypatch, tmp_path, script={c1: ["contended"]})
    assert [c["cell"] for c in calls] == [] and code == 1                     # retry budget exhausted: not run again
    assert any("exhausted" in l for l in lines)
    for outcome, kind in (("oom", "terminal"), ("worker_timeout", "retry"), ("contended", "retry"), ("samples", "retry")):
        d = tmp_path / f"d-{outcome}"
        write_json(d / "report.json", {"status": "incomplete", "failures": [
            {"status": {"samples": "failed", "worker_timeout": "timeout", "contended": "gpu_contended"}.get(outcome, outcome),
             "error": "need at least three finite positive device samples" if outcome == "samples" else ""}]})
        assert camp.classify(d, None, camp.load_config(tmp_path / "c.toml")["campaign"], 0)["kind"] == kind


def test_outer_timeout_is_retried_and_live_runs_are_left_alone(monkeypatch, tmp_path):
    cell = "qwen35-rms-hidden-finf-prefill-1024"
    code, calls, lines, _ = run_campaign(monkeypatch, tmp_path, script={cell: ["outer_timeout", "ok"]})
    assert code == 0 and [c["cell"] for c in calls].count(cell) == 2
    assert list((tmp_path / "runs").glob(f"{cell}.aside-*-timeout"))
    # a fresh `running` report belongs to somebody else's live run: skipped, not moved
    live = tmp_path / "live"
    write_json(live / "report.json", {"status": "running"})
    campaign_cfg = camp.load_config(tmp_path / "c.toml")["campaign"]
    now = (live / "report.json").stat().st_mtime + 5
    assert camp.classify(live, None, campaign_cfg, now)["kind"] == "in_progress"
    assert camp.classify(live, None, campaign_cfg, now + 10_000)["kind"] == "retry"


def test_control_gate_stops_the_matrix(monkeypatch, tmp_path):
    code, calls, lines, _ = run_campaign(monkeypatch, tmp_path, script={"ctl-aa-x": ["bad_aa"]})
    assert code == 3 and {c["cell"] for c in calls} == {"ctl-aa-x", "ctl-2x-x"}
    assert any("CONTROL GATE FAILED" in l for l in lines)
    (tmp_path / "second").mkdir()
    code, calls, lines, _ = run_campaign(monkeypatch, tmp_path / "second", cfg_args={"controls_only": True})
    assert code == 0 and {c["cell"] for c in calls} == {"ctl-aa-x", "ctl-2x-x"}


def test_control_verdict_bands(tmp_path):
    cfg = camp.load_config(campaign_toml(tmp_path))
    fam = camp.pick_families(cfg)[0]
    engine = camp.Campaign(cfg, camp.Host(execute=None), lambda m: None)
    for name, control, ratio, ok in (("a", "aa", (1.0, [0.99, 1.01], "unresolved"), True),
                                     ("b", "aa", (1.1, [1.05, 1.15], "candidate_slower"), False),
                                     ("c", "known_2x", (0.5, [0.495, 0.505], "candidate_faster"), True),
                                     ("d", "known_2x", (0.5, [0.48, 0.505], "candidate_faster"), False)):
        write_json(tmp_path / "runs" / name / "report.json", {"status": "diagnostic_complete", "ratio": {
            "candidate_over_baseline": ratio[0], "confidence_95": ratio[1], "resolution": ratio[2]}})
        assert engine.control_verdicts(fam, [{"cell_id": name, "control": control}])[0]["ok"] is ok
    assert not engine.control_verdicts(fam, [{"cell_id": "missing", "control": "aa"}])[0]["ok"]


def test_gpu_selection_skips_busy_gpus_and_sets_per_gpu_cache_env(monkeypatch, tmp_path):
    code, calls, lines, _ = run_campaign(monkeypatch, tmp_path, busy={0: [], 1: [4242], 2: []}, cfg_args={"gpus": "0,1"})
    assert code == 0 and {c["gpu"] for c in calls} == {"0"}
    assert any("gpu1: skipped" in l for l in lines)
    env = calls[0]["env"]
    assert env["TRITON_CACHE_DIR"] == f"{tmp_path}/cache/triton-gpu0" and env["CUTE_DSL_CACHE_DIR"] == f"{tmp_path}/cache/cute-gpu0"
    assert calls[0]["timeout"] == 7200
    engine = camp.Campaign(camp.load_config(tmp_path / "c.toml"), camp.Host(smi=lambda: {0: [], 1: [9]}, environ={}), lambda m: None)
    assert engine.select_gpus(None) == [0]
    with pytest.raises(camp.CampaignError):
        engine.select_gpus([5])


def test_gpu_that_becomes_busy_is_retired_not_killed(monkeypatch, tmp_path):
    cfg, fam, host, calls, fake_sync, clock = world(tmp_path)
    host.smi = lambda: {0: [77]}
    engine = camp.Campaign(cfg, host, lambda m: None)
    sources = {"x": tmp_path / "x.json"}
    result = engine.run_items(fam, ["x"], sources, [0], "cell")
    assert calls == [] and result["x"]["action"] == "not_run"


def test_log_file_and_progress_lines_name_family_cell_gpu(monkeypatch, tmp_path):
    code, calls, lines, _ = run_campaign(monkeypatch, tmp_path)
    logs = list((tmp_path / "logs").glob("campaign-t-*.log"))
    assert len(logs) == 1
    text = logs[0].read_text()
    assert "[f] cell qwen35-rms-hidden-finf-prefill-1024 gpu=" in text and "start" in text
    assert (tmp_path / "results/report.md").is_file()


def test_report_rendering_has_headers_columns_and_coverage(monkeypatch, tmp_path):
    code, *_ = run_campaign(monkeypatch, tmp_path)
    cfg = camp.load_config(tmp_path / "c.toml")
    fam = camp.pick_families(cfg)[0]
    text = camp.render_report(cfg, fam, controls=[{"control": "aa", "cell_id": "ctl-aa-x", "ok": True, "text": "1.0 [0.99, 1.01]"}])
    assert "### rms_norm / qwen35 / instance `hidden` (width 2048, rows/token 1) / F_inference / prefill" in text
    assert "Candidate provider: `qwen35_rms`. Baseline: Liger-Kernel version unknown (`liger_rms`)" in text
    assert "| M | length | conc | candidate | cand us | base us | ratio | 95% CI | resolution | pairs | cand mem MiB | base mem MiB | mem ratio | fidelity mae/cos/max | validation | status |" in text
    assert "| 1024 | 1024 | 1 | `qwen35_rms` | 4.30 | 4.50 | 0.9700 | [0.9600, 0.9800] | candidate_faster | 4 | - | - | - | y: 0.0e+00/1.000000/0.0e+00 | full_output_round0 | diagnostic_complete |" in text
    assert "required cells: 2; done: 2; failed: 0; missing: 0; complete: True" in text
    assert "- non-inferiority (<= 1.015 band: ratio < 1.015 or 95% CI lo <= 1.015): 2/2 (100.00%)" in text
    assert "- strict non-slower (<= 1.00: ratio <= 1.00 or 95% CI lo <= 1.00): 2/2 (100.00%)" in text
    assert "| aa | `ctl-aa-x` | 1.0 [0.99, 1.01] | PASS |" in text
    # versions come from the baseline round record when present
    write_json(tmp_path / "runs/qwen35-rms-hidden-finf-prefill-1024/round-000-baseline.json",
               {"runtime": {"versions": {"liger-kernel": "0.8.5"}}})
    assert "Liger-Kernel 0.8.5 (`liger_rms`)" in camp.render_report(cfg, fam)


def test_report_rendering_ratio_summary_bullets_zero_and_mixed(tmp_path):
    cfg = camp.load_config(campaign_toml(tmp_path))
    fam = camp.pick_families(cfg)[0]
    empty_report = camp.render_report(cfg, fam)
    assert "- non-inferiority (<= 1.015 band: ratio < 1.015 or 95% CI lo <= 1.015): 0/0 (0.00%)" in empty_report
    assert "- strict non-slower (<= 1.00: ratio <= 1.00 or 95% CI lo <= 1.00): 0/0 (0.00%)" in empty_report

    # Create two completed cells: one within 1.5% band (without precomputed flags, testing fallback computation)
    # and one slower beyond 1.5% with explicit precomputed flags set to False/False.
    cells = camp.select_cells(fam)
    runs_dir = Path(fam["runs_dir"])
    for idx, (cell, ratio_payload) in enumerate(zip(
        cells,
        [
            {"candidate_over_baseline": 1.010, "confidence_95": [1.005, 1.015], "resolution": "candidate_slower",
             "process_pairs": 4, "candidate_process_medians_ms": [1.0] * 4, "baseline_process_medians_ms": [0.99] * 4},
            {"candidate_over_baseline": 1.020, "confidence_95": [1.016, 1.024], "resolution": "candidate_slower",
             "non_inferior_1p5": False, "strict_non_slower": False,
             "process_pairs": 4, "candidate_process_medians_ms": [1.0] * 4, "baseline_process_medians_ms": [0.98] * 4},
        ],
    )):
        m = qwen_manifest(length=cell["length"])
        run_dir = runs_dir / cell["cell_id"]
        write_json(run_dir / "manifest.json", m)
        write_json(run_dir / "report.json", {
            "manifest_sha256": digest(m),
            "status": "diagnostic_complete",
            "validation": "full_output_round0",
            "failures": [],
            "ratio": ratio_payload,
        })
    mixed_report = camp.render_report(cfg, fam)
    assert "- non-inferiority (<= 1.015 band: ratio < 1.015 or 95% CI lo <= 1.015): 1/2 (50.00%)" in mixed_report
    assert "- strict non-slower (<= 1.00: ratio <= 1.00 or 95% CI lo <= 1.00): 0/2 (0.00%)" in mixed_report


def test_report_only_writes_to_requested_path_and_runs_nothing(monkeypatch, tmp_path):
    run_campaign(monkeypatch, tmp_path)
    target = tmp_path / "preview.md"
    code, calls, lines, _ = run_campaign(monkeypatch, tmp_path, {"report_only": True, "report_output": str(target)})
    assert code == 0 and calls == [] and "required cells: 2" in target.read_text()


def test_manifest_sync_reports_missing_changed_and_requires_acceptance(tmp_path):
    import torch
    site = Path(torch.__file__).resolve().parents[1]
    if not (site / "liger_kernel/ops/rms_norm.py").is_file():
        pytest.skip("liger_kernel is not installed in this interpreter")
    cfg = camp.load_config(campaign_toml(tmp_path))
    cfg["env"]["e"]["python"] = sys.executable
    import invariant_kernel
    cfg["campaign"]["repo_root"] = str(Path(invariant_kernel.__file__).resolve().parents[2])   # src/ of the providers
    fam = camp.pick_families(cfg)[0]
    host = camp.Host(revision=lambda repo: "rev1")
    lines = []
    sources, index, delta = camp.sync_manifests(cfg, fam, host, lines.append, write=False)
    assert len(delta["missing"]) == len(index["cells"]) > 6 and not (tmp_path / "manifests").exists()          # dry run writes nothing
    sources, index, delta = camp.sync_manifests(cfg, fam, host, lines.append, write=True)
    assert delta["missing"] and (tmp_path / "manifests/index.json").is_file()
    again = camp.sync_manifests(cfg, fam, camp.Host(revision=lambda repo: "rev2"), lines.append, write=True)[2]
    assert again["missing"] == [] and again["changed"] == [] and again["unchanged"] == len(index["cells"])     # revision label alone is not a change
    name = next(iter(sources))
    stored = json.loads(sources[name].read_text())
    stored["arms"]["candidate"]["files"] = {k: "0" * 64 for k in stored["arms"]["candidate"]["files"]}
    write_json(sources[name], stored)
    with pytest.raises(camp.CampaignError, match="--accept-pin-changes"):
        camp.sync_manifests(cfg, fam, host, lines.append, write=True)
    assert camp.sync_manifests(cfg, fam, host, lines.append, write=True, accept_changes=True)[2]["changed"] == [name]


# ---------------------------------------------------------------- Qwen3.5 routed-MoE family (CPU only; no CUDA, no SonicMoE needed)
import importlib.util  # noqa: E402
import types  # noqa: E402

from tools.kernel_benchmark import manifests as manifests_module, moe as moe_adapter  # noqa: E402
from tools.kernel_benchmark.adapters import provider_modules  # noqa: E402
from tools.kernel_benchmark.contract import (  # noqa: E402
    DROUTE_DTYPE, MOE_BASELINES, MOE_CALL_CAP, MOE_NOT_APPLICABLE_LENGTHS, MOE_NOT_APPLICABLE_REASON, MOE_PREFILL_LENGTHS,
    QWEN35_MOE_SHAPES, ROUTINGS, moe_fidelity, output_names)


def moe_manifest(mode="F_inference", routing="uniform", baseline="sonic_moe", phase="prefill", length=1024,
                 concurrency=1, control="none"):
    m = template("moe", mode=mode)
    m["measurement"].update(rounds=4, samples=3, warmup=3, bootstrap_draws=200, invocations_per_sample=1)
    m["case"].update(phase=phase, length=length, concurrency=concurrency, routing=routing)
    m["fidelity"] = moe_fidelity(length * concurrency, mode)
    m["arms"]["baseline"]["provider"] = {"none": baseline, "aa": "qwen35_moe", "known_2x": "qwen35_moe_twice"}[control]
    if control != "none":
        m["control"] = control
    return m


def test_moe_shapes_are_sourced():
    s = QWEN35_MOE_SHAPES["routed"]
    assert (s["hidden"], s["experts"], s["top_k"], s["intermediate"]) == (2048, 256, 8, 512)
    assert s["w13"] == [256, 1024, 2048] and s["w2"] == [256, 2048, 512] and s["count"] == 40
    assert s["sources"] and all(".py:" in x for x in s["sources"])


# -- routing generator
def test_routing_is_deterministic_distinct_descending_and_normalised():
    import torch
    for kind in ROUTINGS:
        ids, w = moe_adapter.make_routing(kind, 4096, 7)
        ids2, w2 = moe_adapter.make_routing(kind, 4096, 7)
        assert ids.dtype == torch.int32 and w.dtype == torch.float32 and ids.shape == w.shape == (4096, 8), kind
        assert torch.equal(ids, ids2) and torch.equal(w, w2), kind
        assert not torch.equal(ids, moe_adapter.make_routing(kind, 4096, 8)[0]), kind
        assert int(ids.min()) >= 0 and int(ids.max()) < 256, kind
        assert (ids.sort(dim=1).values[:, 1:] != ids.sort(dim=1).values[:, :-1]).all(), kind          # 8 distinct experts per token
        assert (w[:, 1:] <= w[:, :-1]).all() and (w > 0).all(), kind                                 # descending, positive
        assert torch.allclose(w.sum(1), torch.ones(4096), atol=1e-6), kind                           # Qwen top-k renormalisation


def test_routing_chunking_covers_non_multiples_of_the_chunk():
    ids, w = moe_adapter.make_routing("uniform", moe_adapter.ROUTING_CHUNK + 5, 3)
    assert ids.shape == (moe_adapter.ROUTING_CHUNK + 5, 8) and int(ids[-1].min()) >= 0
    with pytest.raises(ValueError):
        moe_adapter.make_routing("real", 8, 0)       # real routing needs a frozen trace: TODO, not silently approximated


def test_skewed_routing_is_more_imbalanced_than_uniform():
    u = moe_adapter.routing_stats(moe_adapter.make_routing("uniform", 16384, 1)[0])
    z = moe_adapter.routing_stats(moe_adapter.make_routing("skewed", 16384, 1)[0])
    assert u["max_expert_share"] < 0.05 and u["empty_experts"] == 0 and u["expert_count_cv"] < 0.2
    assert z["max_expert_share"] > 2 * u["max_expert_share"] and z["expert_count_cv"] > 3 * u["expert_count_cv"]
    assert z["padded_rows_64"] >= 0 and len(z["sha256_ids"]) == 64 and z["max_group"] > u["max_group"]


def test_moe_inputs_follow_the_mode_and_are_reproducible(monkeypatch):
    import torch
    monkeypatch.setattr(moe_adapter, "E", 16); monkeypatch.setattr(moe_adapter, "I", 8); monkeypatch.setattr(moe_adapter, "H", 32)
    case = moe_manifest("B", length=64)["case"]
    a, b = moe_adapter.make_moe_inputs(case, 5), moe_adapter.make_moe_inputs(case, 5)
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert a["w13"].dtype == torch.float32 and a["w13"].shape == (16, 16, 32) and a["w2"].shape == (16, 32, 8)   # FP32 masters
    assert torch.equal(a["w13"], a["w13"].to(torch.bfloat16).float())          # BF16-representable: the wire cast loses nothing
    assert a["dy"].shape == a["x"].shape == (64, 32) and a["ids"].dtype == torch.int32
    assert "dy" not in moe_adapter.make_moe_inputs(moe_manifest("F_training", length=64)["case"], 5)
    inference = moe_adapter.make_moe_inputs(moe_manifest("F_inference", length=64)["case"], 5)
    assert inference["w13"].dtype == torch.bfloat16 and "dy" not in inference


def test_moe_input_cache_is_bit_identical_and_reused(tmp_path, monkeypatch):
    import torch
    from tools.kernel_benchmark.adapters import tensor_digest
    monkeypatch.setattr(moe_adapter, "E", 8)
    monkeypatch.setattr(moe_adapter, "I", 4)
    monkeypatch.setattr(moe_adapter, "H", 16)
    monkeypatch.setenv("KBENCH_CELL_INPUT_CACHE_DIR", str(tmp_path))
    case_b = moe_manifest("B", length=32)["case"]
    case_inf = moe_manifest("F_inference", length=32)["case"]
    miss_b = moe_adapter.make_moe_inputs(case_b, 9)
    cache_pt = next(tmp_path.glob("moe_inputs_v1_*.pt"))
    assert (tmp_path / f"{cache_pt.stem}.meta.json").is_file()
    assert (cache_pt.stat().st_mode & 0o222) == 0
    hit_b = moe_adapter.make_moe_inputs(case_b, 9)
    hit_inf = moe_adapter.make_moe_inputs(case_inf, 9)
    assert all(torch.equal(miss_b[k], hit_b[k]) for k in miss_b)
    assert torch.equal(hit_inf["w13"].float(), hit_b["w13"]) and "dy" not in hit_inf
    monkeypatch.setenv("KBENCH_CELL_INPUT_CACHE_DIR", "off")
    uncached = moe_adapter.make_moe_inputs(case_b, 9)
    assert tensor_digest(hit_b) == tensor_digest(uncached)


# -- matrix, not_applicable, resources
def test_moe_matrix_counts_and_not_applicable_declarations():
    prefill, decode = list(matrix("moe", phase="prefill")), list(matrix("moe", phase="decode"))
    assert MOE_PREFILL_LENGTHS == (1024, 2048, 4096, 8192, 16384, 32768, 65536, 98304)
    assert MOE_NOT_APPLICABLE_LENGTHS == (131072, 163840, 196608, 262144, 327680, 393216, 458752, 524288) and MOE_CALL_CAP == 131071
    na = [c for c in prefill if c["support"] == "not_applicable"]
    run = [c for c in prefill if c["support"] != "not_applicable"]
    n_na = len(MOE_NOT_APPLICABLE_LENGTHS) * len(MODES)
    n_run_prefill = len(MOE_PREFILL_LENGTHS) * len(MODES) * len(ROUTINGS) * len(MOE_BASELINES)
    assert len(na) == n_na and len(run) == n_run_prefill and len(prefill) == len(run) + len(na)
    assert len(decode) == len(ROUTINGS) * len(MOE_BASELINES) * len(CONCURRENCIES)
    assert {c["length"] for c in na} == set(MOE_NOT_APPLICABLE_LENGTHS) and {c["mode"] for c in na} == set(MODES)
    assert all(c["reason"] == MOE_NOT_APPLICABLE_REASON == "candidate single-call cap 131071 tokens; rollout "
               "max_num_batched_tokens <= 64K; TODO" and c["routing"] is None and c["baseline"] is None for c in na)
    assert {c["length"] for c in run} == set(MOE_PREFILL_LENGTHS)
    for mode in MODES:       # per mode: 8 lengths x 2 routings x 2 baselines
        assert sum(c["mode"] == mode for c in run) == len(MOE_PREFILL_LENGTHS) * len(ROUTINGS) * len(MOE_BASELINES)
    assert {c["routing"] for c in run + decode} == set(ROUTINGS) and {c["baseline"] for c in run + decode} == set(MOE_BASELINES)
    assert all(c["mode"] == "F_inference" for c in decode) and {c["concurrency"] for c in decode} == set(CONCURRENCIES)
    assert {c["rows"] for c in decode} == set(CONCURRENCIES)                         # M = concurrency tokens
    ids = [c["cell_id"] for c in prefill + decode]
    assert len(ids) == len(set(ids)) == len(prefill) + len(decode) and all(c["priority"] == "P0" and c["candidate"] == "qwen35_moe" for c in prefill)
    assert "qwen35-moe-routed-fb-prefill-98304-skewed-sonicpub" in ids and "qwen35-moe-routed-finf-prefill-524288-na" in ids
    assert not any(c["resource_review"] for c in prefill + decode)
    with pytest.raises(ValueError, match="no decode"):
        list(matrix("moe", phase="decode", mode="B"))
    assert [c["length"] for c in matrix("moe", phase="prefill", mode="B", lengths=[4096], routings=["skewed"], baselines=["sonic_moe"])] == [4096]


def test_moe_resource_estimate_and_review_flag():
    cell = next(c for c in matrix("moe", phase="prefill", mode="F+B", lengths=[98304], routings=["uniform"], baselines=["sonic_moe"]))
    r = resource_estimate(cell)["known_bytes"]
    assert r["fp32_masters"] == 3 << 30 and r["weights_bf16"] == 3 << 29 and r["routed_or_y"] == 98304 * 8 * 2048 * 2
    assert {"preact_h", "fc1", "dfc1", "dx_sorted"} <= set(r)
    assert resource_estimate({**cell, "mode": "F_inference"})["known_bytes"].keys().isdisjoint({"fp32_masters", "preact_h"})
    assert resource_estimate(cell)["lower_bound_bytes"] < 150 << 30
    assert resource_estimate({**cell, "length": 98304 * 12})["lower_bound_bytes"] > 150 << 30   # would flag resource_review


# -- manifests, dtype contract, fidelity thresholds
def test_moe_manifest_validation():
    for mode in MODES:
        for baseline in MOE_BASELINES:
            assert validate_manifest(moe_manifest(mode, baseline=baseline))
        for control in ("aa", "known_2x"):
            assert validate_manifest(moe_manifest(mode, control=control))
    assert validate_manifest(moe_manifest("F_inference", phase="decode", length=1, concurrency=128))
    for mutate, message in ((lambda m: m["case"].update(length=131072), "single-call cap"),
                            (lambda m: m["case"].pop("routing"), "routing"),
                            (lambda m: m["case"].update(routing="real"), "unsupported value|routing"),
                            (lambda m: m["case"].update(instance="hidden"), "QWEN35_MOE_SHAPES"),
                            (lambda m: m["case"].update(rows_per_token=1), "unknown field|QWEN35_MOE_SHAPES"),
                            (lambda m: m["arms"]["candidate"].update(provider="qwen35_rms"), "not valid for the routed-MoE"),
                            (lambda m: m["arms"]["baseline"].update(provider="liger_rms"), "provider"),
                            (lambda m: m["fidelity"].update(output_mae={"nope": 1.0}), "unknown output")):
        m = moe_manifest()
        mutate(m)
        with pytest.raises(ValueError, match=message):
            validate_manifest(m)
    with pytest.raises(ValueError, match="no decode"):
        validate_manifest(moe_manifest("F_training", phase="decode", length=1, concurrency=8))
    m = moe_manifest(control="aa")
    m["comparison"] = "cross_runtime"
    with pytest.raises(ValueError, match="same_runtime"):
        validate_manifest(m)


def test_moe_output_contract_is_per_arm_and_mode_dependent():
    t = 1024
    assert [output_names(moe_manifest(mode)["case"]) for mode in MODES] == [
        ("y",), ("y",), ("dx", "dw13", "dw2", "droute"), ("y", "dx", "dw13", "dw2", "droute")]
    case = moe_manifest("F+B")["case"]
    shapes = [o["shape"] for o in expected_outputs(case, "qwen35_moe")]
    assert shapes == [[t, 2048], [t, 2048], [256, 1024, 2048], [256, 2048, 512], [t, 8]]
    assert [o["dtype"] for o in expected_outputs(case, "qwen35_moe")] == ["torch.bfloat16"] * 5
    assert expected_outputs(case, "sonic_moe")[-1]["dtype"] == "torch.float32" == DROUTE_DTYPE["sonic_moe_public"]
    assert expected_outputs(case, "qwen35_moe_twice")[-1]["dtype"] == "torch.bfloat16"
    assert len(expected_outputs(moe_manifest("F_training")["case"], "sonic_moe")) == 1


def test_moe_validate_pair_holds_each_arm_to_its_own_droute_dtype(tmp_path):
    m = moe_manifest("F+B")
    a, b = [receipt(m, arm, 0, tmp_path) for arm in ("candidate", "baseline")]
    assert a["output_contract"][-1]["dtype"] == "torch.bfloat16" and b["output_contract"][-1]["dtype"] == "torch.float32"
    validate_pair(m, a, b, 0)
    b["output_contract"][-1]["dtype"] = "torch.bfloat16"
    with pytest.raises(ValueError):
        validate_pair(m, a, b, 0)


def test_moe_fidelity_thresholds_per_output():
    assert moe_fidelity(1024, "F_inference") == {"mae": 2e-3, "cosine": 0.9999}
    f = moe_fidelity(65536, "F+B")
    m = moe_manifest("F+B", length=65536)
    limits = fidelity_thresholds(m["case"], m["fidelity"])
    assert [l["mae"] for l in limits] == [2e-3, 2e-3, 5e-3 * math.sqrt(2048), 2e-3 * math.sqrt(2048), 0.1]
    assert [l["cosine"] for l in limits] == [0.9999, 0.9999, 0.999, 0.999, 0.9999]
    assert f["output_mae"]["dw13"] > moe_fidelity(1024, "B")["output_mae"]["dw13"]      # grows with rows per expert
    assert validate_manifest(m)


def test_moe_mixed_dtype_droute_compare(tmp_path, monkeypatch):
    import torch
    from tools.kernel_benchmark import runner as runner_mod
    from tools.kernel_benchmark.worker import compare_outputs
    m = moe_manifest("F+B", length=2)
    limits = fidelity_thresholds(m["case"], m["fidelity"])
    t = 2
    real_declared = [expected_outputs(m["case"], m["arms"][arm]["provider"]) for arm in ("candidate", "baseline")]
    assert [o["shape"] for o in real_declared[0]] == [[t, 2048], [t, 2048], [256, 1024, 2048], [256, 2048, 512], [t, 8]]
    assert real_declared[0][4]["dtype"] == "torch.bfloat16" and real_declared[1][4]["dtype"] == "torch.float32"
    # Use tiny shapes for the disk-backed compare_outputs/validate_fidelity check (same 5-output mixed-dtype contract).
    small_shapes = [[t, 16], [t, 16], [2, 4, 16], [2, 16, 4], [t, 8]]
    declared = [
        [{"shape": shp, "dtype": o["dtype"]} for shp, o in zip(small_shapes, arm_decl)]
        for arm_decl in real_declared
    ]
    left = (torch.zeros(t, 16, dtype=torch.bfloat16), torch.zeros(t, 16, dtype=torch.bfloat16),
            torch.zeros(2, 4, 16, dtype=torch.bfloat16), torch.zeros(2, 16, 4, dtype=torch.bfloat16),
            torch.full((t, 8), 4.0, dtype=torch.bfloat16))
    right = left[:4] + ((left[4].float() + 0.05),)          # |d| = 0.05 < droute limit 0.1
    torch.save(left, tmp_path / "a.pt"); torch.save(right, tmp_path / "b.pt")
    result = compare_outputs(tmp_path / "a.pt", tmp_path / "b.pt", m["fidelity"], per_output=limits, declared=declared)
    assert result["passed"] and result["checks"][4]["mixed_dtype"] and len(result["checks"]) == 5
    monkeypatch.setattr(runner_mod, "expected_outputs", lambda _case, prov=None: declared[0] if prov == m["arms"]["candidate"]["provider"] else declared[1])
    validate_fidelity(m, {"passed": True, "checks": [{**c, "finite": True} for c in result["checks"]]})
    torch.save(left[:4] + (left[4].float() + 0.5,), tmp_path / "c.pt")
    assert not compare_outputs(tmp_path / "a.pt", tmp_path / "c.pt", m["fidelity"], per_output=limits, declared=declared)["passed"]


# -- provider pins and manifest generation (a stub site-packages stands in for SonicMoE's environment)
from _kbench_helpers import repo_src, stub_site  # noqa: E402


def test_moe_provider_pins_follow_mode():
    forward = provider_modules("qwen35_moe", {"model": "qwen35", "family": "moe", "mode": "F_inference"})
    both = provider_modules("qwen35_moe", {"model": "qwen35", "family": "moe", "mode": "F+B"})
    assert forward == (
        "invariant_kernel.kernels.qwen35.moe_cute",
        "invariant_kernel.kernels.common.moe.sm100_swiglu",
        "invariant_kernel.kernels.common.moe.sm100_cute_small_m",
        "invariant_kernel.kernels.common.moe.triton_sort",
        "invariant_kernel.kernels.qwen35.moe",
    )
    assert not any("native_backward" in m or "quack" in m for m in forward)
    assert set(both) - set(forward) == {
        "invariant_kernel.integrations.transformers.moe_native_backward",
        "invariant_kernel.kernels.common.moe.sm100_swiglu_backward",
        "quack.gemm_interface",
    }
    for provider in ("sonic_moe", "sonic_moe_public"):
        assert provider_modules(provider, {"model": "qwen35", "family": "moe", "mode": "B"})[0] == "sonicmoe.functional"


def test_moe_manifest_generation_writes_valid_manifests_with_pins(tmp_path):
    src = repo_src()
    if src is None:
        pytest.skip("invariant_kernel is not importable")
    n_run = sum(c["support"] != "not_applicable" for c in coverage_module.required_cells("moe", "qwen35"))
    index = manifests_module.generate("moe", "qwen35", tmp_path / "out", python=sys.executable, site=stub_site(tmp_path),
                                      artifact_dir="/tmp/artifacts", revision="test", controls=True, src_roots=[src])
    cells = [i for i in index if "control" not in i]
    assert len(cells) == n_run and len(index) == n_run + 6        # the 20 not_applicable declarations have no manifest
    assert not any(i["cell_id"].endswith("-na") for i in index)
    m = json.loads(Path(next(i for i in cells if i["cell_id"] == "qwen35-moe-routed-fb-prefill-98304-skewed-sonicpub")["manifest"]).read_text())
    assert validate_manifest(m) and m["case"]["routing"] == "skewed" and m["arms"]["baseline"]["provider"] == "sonic_moe_public"
    assert m["measurement"]["rotation_bytes"] == 12 << 30 and m["comparison"] == "same_runtime"
    assert m["arms"]["candidate"]["python"] == m["arms"]["baseline"]["python"] == sys.executable
    d = json.loads(Path(next(i for i in cells if i["cell_id"] == "qwen35-moe-routed-finf-decode-24-uniform-sonic")["manifest"]).read_text())
    assert d["measurement"]["cache_policy"] == "hot" and d["measurement"]["input_copies"] == 16
    assert m["measurement"]["cache_policy"] == "cold_l2"
    assert any(p.endswith("moe_native_backward.py") for p in m["arms"]["candidate"]["files"])
    assert any(p.endswith("sonicmoe/functional/__init__.py") for p in m["arms"]["baseline"]["files"])
    assert m["fidelity"]["output_mae"]["droute"] == 0.1
    big = {i["cell_id"]: i for i in cells}["qwen35-moe-routed-fb-prefill-98304-uniform-sonic"]
    assert big["expected_output_bytes"] == 98304 * 2048 * 2 * 2 + (256 * 1024 * 2048 + 256 * 2048 * 512) * 2 + 98304 * 8 * 2
    controls = {i["cell_id"]: i for i in index if "control" in i}
    assert sorted(controls) == ["ctl-2x-qwen35-moe-routed-fb-prefill-16384-uniform-self",
                                "ctl-2x-qwen35-moe-routed-finf-decode-1-uniform-self",
                                "ctl-2x-qwen35-moe-routed-finf-prefill-16384-uniform-self",
                                "ctl-aa-qwen35-moe-routed-fb-prefill-16384-uniform-self",
                                "ctl-aa-qwen35-moe-routed-finf-decode-1-uniform-self",
                                "ctl-aa-qwen35-moe-routed-finf-prefill-16384-uniform-self"]
    ctl = json.loads(Path(controls["ctl-2x-qwen35-moe-routed-fb-prefill-16384-uniform-self"]["manifest"]).read_text())
    assert ctl["control"] == "known_2x" and ctl["arms"]["baseline"]["provider"] == "qwen35_moe_twice"
    assert not any("sonicmoe" in p for p in ctl["arms"]["baseline"]["files"])           # candidate vs itself: no OSS baseline
    idx = json.loads((tmp_path / "out/index.json").read_text())
    assert len(idx["cells"]) == len(index) and len((tmp_path / "out/queue.txt").read_text().splitlines()) == len(index)


# -- coverage: not_applicable cells are covered by declaration and listed
def moe_fake_run(root, name, cell, *, state="done"):
    run = root / name
    m = moe_manifest(cell["mode"], cell["routing"], cell["baseline"], cell["phase"], cell["length"], cell["concurrency"])
    write_json(run / "manifest.json", m)
    report = {"manifest_sha256": digest(m), "status": "diagnostic_complete", "validation": "full_output_round0", "failures": [],
              "ratio": {"candidate_over_baseline": 1.0, "confidence_95": [0.9, 1.1], "resolution": "unresolved"}}
    write_json(run / "report.json", report)


def test_moe_coverage_counts_not_applicable_as_covered(tmp_path, capsys):
    req = coverage_module.required_cells("moe", "qwen35")
    n_run = sum(c["support"] != "not_applicable" for c in req)
    n_na = len(MOE_NOT_APPLICABLE_LENGTHS) * len(MODES)
    report = coverage_module.coverage("moe", "qwen35", tmp_path)
    assert (report["required"], report["done"], report["missing"], report["not_applicable"], report["complete"]) == (len(req), 0, n_run, n_na, False)
    cells = [c for c in req if c["support"] != "not_applicable"]
    for i, cell in enumerate(cells):
        moe_fake_run(tmp_path, f"r{i}", cell)
    full = coverage_module.coverage("moe", "qwen35", tmp_path)
    assert (full["done"], full["missing"], full["not_applicable"], full["complete"]) == (n_run, 0, n_na, True)
    # the same cell under the other routing / SonicMoE variant is a different cell
    other = {**cells[0], "routing": "skewed" if cells[0]["routing"] == "uniform" else "uniform"}
    assert coverage_module.cell_key(cells[0], "qwen35_moe", cells[0]["baseline"]) != coverage_module.cell_key(other, "qwen35_moe", other["baseline"])
    text = coverage_module.render(full)
    assert text.count("NOT_APPLICABLE") == n_na and MOE_NOT_APPLICABLE_REASON in text and f"not_applicable={n_na}" in text
    from tools.kernel_benchmark.__main__ import main
    main(["coverage", "--family", "moe", "--model", "qwen35", "--runs", str(tmp_path)])      # complete: exit 0, no SystemExit


def test_moe_matrix_cli_reports_not_applicable(tmp_path):
    kbench_main(["matrix", "--family", "moe", "--phase", "all", "--output", str(tmp_path / "m.json")])
    plan = json.loads((tmp_path / "m.json").read_text())
    n_na = len(MOE_NOT_APPLICABLE_LENGTHS) * len(MODES)
    assert plan["cell_count"] == len(coverage_module.required_cells("moe", "qwen35")) and plan["not_applicable"] == n_na and "QWEN35_MOE_SHAPES" in plan["shape_assumption"]


# -- controller with a fake executor on a MoE F+B manifest (5 outputs, per-arm droute dtype)
def test_moe_controller_end_to_end_without_gpu(tmp_path):
    m, calls = moe_manifest("F+B"), []
    base = fake_executor(m, calls, tmp_path, pilots={"candidate": 1., "baseline": 1.})

    def execute(command, log, timeout, env=None):
        result = base(command, log, timeout, env=env)
        if "--compare" in command:
            out = Path(command[command.index("--output") + 1])
            limits = fidelity_thresholds(m["case"], m["fidelity"])
            counts = [math.prod(o["shape"]) for o in expected_outputs(m["case"], "qwen35_moe")]
            write_json(out, {"passed": True, "checks": [{"passed": True, "finite": True, "count": n, "mae": 0., "cosine": 1.,
                                                         "thresholds": l} for n, l in zip(counts, limits)]})
        return result
    r = run(m, tmp_path / "run", executor=execute)
    assert r["status"] == "diagnostic_complete" and r["validation"] == "full_output_round0" and len(r["pairs"]) == 4


# -- adapters with recording fakes (the call contract, on CPU)
class FakeGemm:
    def __init__(self):
        self.calls = []

    def __call__(self, a, b, *, out=None, cu_seqlens_m=None, cu_seqlens_k=None, A_idx=None, tuned=True, **kw):
        import torch
        self.calls.append({"m": cu_seqlens_m is not None, "k": cu_seqlens_k is not None, "A_idx": A_idx is not None,
                           "out": out is not None, "tuned": tuned})
        if cu_seqlens_m is not None:
            return torch.zeros((A_idx.numel() if A_idx is not None else a.shape[0], b.shape[-1]), dtype=torch.bfloat16)
        if out is not None:
            return out
        return torch.zeros((256, a.shape[0], b.shape[-1]), dtype=torch.bfloat16)


def test_candidate_routed_vjp_follows_native_moe_vjp_call_structure():
    import torch
    for tokens in (64, 8192):
        recorded = []

        def fake_fwd_state(x, w13, w2, weights, ids, _t=tokens):
            state = [x, w13, w2, weights, torch.zeros((_t * 8, 1024), dtype=torch.bfloat16)]
            recorded.append(("fwd_state", x, w13, w2, weights, ids))
            return torch.zeros_like(x), state

        def fake_bwd_state(state, dy, *, needs, dw_dtype, droute_dtype, release_state=False):
            x, w13, w2, weights = state[:4]
            recorded.append(("bwd_state", {"state": state, "dy": dy, "needs": needs, "dw_dtype": dw_dtype,
                                           "droute_dtype": droute_dtype, "release_state": release_state}))
            return (torch.zeros_like(x), torch.zeros_like(w13, dtype=dw_dtype),
                    torch.zeros_like(w2, dtype=dw_dtype), torch.zeros_like(weights, dtype=droute_dtype))

        ids = torch.stack([torch.randperm(256)[:8] for _ in range(tokens)]).to(torch.int32)
        w13, w2 = torch.empty((256, 1024, 2048), dtype=torch.bfloat16), torch.empty((256, 2048, 512), dtype=torch.bfloat16)
        x, dy, wts = torch.zeros(tokens, 2048, dtype=torch.bfloat16), torch.zeros(tokens, 2048, dtype=torch.bfloat16), torch.rand(tokens, 8)
        dx, dw13, dw2, droute = moe_adapter.candidate_routed_vjp(
            {"sm100_swiglu": types.SimpleNamespace(sm100_swiglu_moe_forward_with_state=fake_fwd_state),
             "sm100_swiglu_backward": types.SimpleNamespace(sm100_swiglu_moe_backward_from_state=fake_bwd_state)},
            x, w13, w2, ids, wts, dy,
        )
        assert dx.shape == (tokens, 2048) and dw2.shape == (256, 2048, 512) and droute.shape == (tokens, 8), tokens
        assert dw13.shape == (256, 1024, 2048) and droute.dtype == torch.bfloat16, tokens
        assert [r[0] for r in recorded] == ["fwd_state", "bwd_state"], tokens
        assert recorded[1][1]["needs"] == (True, True, True, True), tokens
        assert recorded[1][1]["dw_dtype"] == torch.bfloat16 and recorded[1][1]["droute_dtype"] == torch.bfloat16, tokens
        assert recorded[1][1]["release_state"] is True, tokens


class FakeFunction:
    """Records forward/backward calls of SonicMoE's autograd Functions (bodies are not run)."""
    def __init__(self, name, log, tokens):
        self.name, self.log, self.tokens = name, log, tokens

    def forward(self, ctx, *args):
        import torch
        self.log.append((self.name, "forward", args))
        if self.name == "up":
            return torch.zeros(1), None if args[-3] else torch.zeros(1)
        return torch.zeros(self.tokens, 2048, dtype=torch.bfloat16)

    def backward(self, ctx, *args):
        import torch
        self.log.append((self.name, "backward", args))
        t = self.tokens
        if self.name == "down":
            return None, torch.zeros(1), torch.empty(256, 2048, 512, dtype=torch.bfloat16).permute(1, 2, 0), None, torch.zeros(t * 8)
        return torch.zeros(t, 2048), torch.empty(256, 1024, 2048, dtype=torch.bfloat16).permute(1, 2, 0)


def fake_sonic_modules(tokens):
    import torch
    log = []
    noop = lambda name: (lambda *a, **k: log.append((name, "call", a)))
    functional = types.SimpleNamespace(
        TC_topk_router_metadata_triton=noop("fixedk_metadata"), general_routing_router_metadata_triton=noop("general_metadata"),
        moe_general_routing_inputs=lambda *a, **k: (log.append(("public", "call", a, k)), (torch.zeros(tokens, 2048), None))[1],
        _UpProjection=FakeFunction("up", log, tokens), _DownProjection=FakeFunction("down", log, tokens))
    enums = types.SimpleNamespace(ActivationType=types.SimpleNamespace(SWIGLU="swiglu"))
    return {"functional": functional, "enums": enums}, log


def sonic_inputs(tokens):
    import torch
    return {"x": torch.zeros(tokens, 2048, dtype=torch.bfloat16), "w13": torch.empty((256, 1024, 2048), dtype=torch.bfloat16),
            "w2": torch.empty((256, 2048, 512), dtype=torch.bfloat16), "ids": torch.zeros(tokens, 8, dtype=torch.int32),
            "weights": torch.zeros(tokens, 8), "dy": torch.zeros(tokens, 2048, dtype=torch.bfloat16)}


def test_sonic_adapter_wires_variant_and_mode():
    tokens = 8
    inputs = sonic_inputs(tokens)
    for public in (False, True):
        for mode in MODES:
            modules, log = fake_sonic_modules(tokens)
            route = {}
            run = moe_adapter.bind_sonic(mode, public, modules, inputs, route, lambda: (inputs["w13"], inputs["w2"]))
            outside = len(log)
            if mode == "B":
                assert [(n, k) for n, k, *_ in log] == (
                    [("general_metadata", "call") if public else ("fixedk_metadata", "call")]
                    + [("up", "forward"), ("down", "forward")]
                ), (mode, public)   # saved state built outside
            outputs = run()
            names = [(n, k) for n, k, *_ in log[outside:]]
            forward_ran = mode != "B"
            literal_public = public and mode == "F_inference"
            assert (("public", "call") in names) == literal_public, (mode, public)
            assert (("up", "forward") in names) == (forward_ran and not literal_public), (mode, public)
            assert (("down", "backward") in names) == (mode in ("B", "F+B")), (mode, public)
            metadata = ("general_metadata" if public else "fixedk_metadata", "call")
            assert (metadata in names) == (forward_ran and not literal_public), (mode, public)
            up = next((a for n, k, *a in log if (n, k) == ("up", "forward")), None)
            if up and not literal_public:
                args = up[0]
                assert args[12] == (mode == "F_inference"), (mode, public)           # is_inference_mode_enabled only for F_inference
                assert args[10] is public and args[-1] is True, (mode, public)       # variable-K flag only for the public path; concat_layout
            assert len(outputs) == len(output_names({"family": "moe", "mode": mode})), (mode, public)
            if mode in ("B", "F+B"):
                assert outputs[-1].shape == (tokens, 8) and outputs[-3].shape == (256, 1024, 2048) and outputs[-2].shape == (256, 2048, 512), (mode, public)
            assert route["configuration"]["variant"].startswith("public" if public else "fixed-K"), (mode, public)


def test_sonic_adapter_rejects_non_canonical_weights():
    tokens = 8
    modules, _ = fake_sonic_modules(tokens)
    inputs = sonic_inputs(tokens)
    bad = inputs["w13"].transpose(1, 2)
    with pytest.raises(moe_adapter.Unsupported):
        moe_adapter.bind_sonic("F_inference", False, modules, inputs, {}, lambda: (bad, inputs["w2"]))


def test_training_wire_cast_placement(monkeypatch):
    import torch
    inputs = {"w13": torch.empty((1, 1, 1), dtype=torch.float32), "w2": torch.empty((1, 1, 1), dtype=torch.float32)}
    # Both candidate and SonicMoE save the forward's BF16 wire tensors outside B and cast once per training forward.
    for provider, mode, fixed, dtype in (
            ("qwen35_moe", "F_inference", True, torch.float32), ("qwen35_moe", "B", True, torch.bfloat16),
            ("qwen35_moe", "F_training", False, torch.bfloat16), ("qwen35_moe", "F+B", False, torch.bfloat16),
            ("sonic_moe", "F_inference", True, torch.float32), ("sonic_moe", "B", True, torch.bfloat16),
            ("sonic_moe", "F_training", False, torch.bfloat16), ("sonic_moe", "F+B", False, torch.bfloat16)):
        captured, route = [], {}
        stub = lambda *args: (captured.append(args[-1]), None)[1]
        monkeypatch.setattr(moe_adapter, "bind_candidate", stub)
        monkeypatch.setattr(moe_adapter, "bind_sonic", stub)
        moe_adapter.bind_moe(provider, {"mode": mode}, {}, inputs, route)
        first, second = captured[0](), captured[0]()
        assert (first[0] is second[0]) == fixed and first[0].dtype == dtype, (provider, mode)
        assert (route["wire_cast"] or "").startswith("inside") == (mode != "F_inference" and not fixed), (provider, mode)


# -- VJP byte-check pre-check (CPU-checkable structure)
def test_vjp_probe_case_and_comparator():
    import torch
    from tools.kernel_benchmark import moe_vjp_probe as probe
    case = probe.make_case(16, 1, "random", with_weights=False)
    assert case["ids"].dtype == torch.int32 and case["ids"].shape == (16, 8) and case["weights"].dtype == torch.float32
    assert torch.equal(case["weights"], case["weights"].to(torch.bfloat16).float())    # exact BF16 values, as native recomputes
    assert (case["weights"][:, 1:] <= case["weights"][:, :-1]).all() and torch.allclose(case["weights"].sum(1), torch.ones(16), atol=1e-2)
    assert all(float(t.abs().sum()) == 0 for t in case["shared"])
    zero = probe.make_case(16, 1, "zero", with_weights=False)
    assert float(zero["router"].abs().sum()) == 0 and torch.allclose(zero["weights"], torch.full((16, 8), 0.125))
    a = torch.randn(4, 4).to(torch.bfloat16)
    same = probe.compare_exact({"dw13": a, "dx": a}, {"dw13": a.clone(), "dx": a.clone()})
    assert all(c["bit_equal"] and c["mismatched"] == 0 for c in same.values()) and probe.verdict(same, {"dw13"})
    b = a.clone(); b[0, 0] += 1
    diff = probe.compare_exact({"dw13": a}, {"dw13": b})
    assert diff["dw13"]["mismatched"] == 1 and not probe.verdict(diff, {"dw13"})
    zero_sign = probe.compare_exact({"dx": torch.zeros(2, dtype=torch.bfloat16)}, {"dx": -torch.zeros(2, dtype=torch.bfloat16)})
    assert zero_sign["dx"]["value_equal"] and not zero_sign["dx"]["bit_equal"] and probe.verdict(zero_sign, {"dw13"})
    assert not probe.verdict(zero_sign, {"dx"})        # a required tensor must match to the bit
    wrong = probe.compare_exact({"dw13": a}, {"dw13": a.float()})
    assert not wrong["dw13"]["bit_equal"] and "error" in wrong["dw13"]


def test_vjp_probe_refuses_without_cuda(tmp_path, monkeypatch, capsys):
    import torch
    from tools.kernel_benchmark import moe_vjp_probe
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(SystemExit) as exc:
        moe_vjp_probe.main(["--output", str(tmp_path / "p")])
    assert exc.value.code == 2 and "no CUDA device" in capsys.readouterr().err and not (tmp_path / "p").exists()


# ---------------------------------------------------------------- MoE campaign (fake executor and nvidia-smi; stub site-packages)
def moe_campaign_toml(tmp_path, family_extra="", prechecks=True):
    src = repo_src()
    path = tmp_path / "moe.toml"
    path.write_text(f"""
[campaign]
name = "m"
repo_root = "{src.parent if src else tmp_path}"
runs_dir = "{tmp_path}/runs"
manifests_dir = "{tmp_path}/manifests"
artifact_dir = "{tmp_path}/art"
results_dir = "{tmp_path}/results"
cache_dir = "{tmp_path}/cache"
log_dir = "{tmp_path}/logs"
gpu_wait_s = 0
[env.e]
python = "{sys.executable}"
[[family]]
name = "qwen35_moe"
family = "moe"
model = "qwen35"
candidate_env = "e"
baseline = "sonic_moe"
baseline_name = "SonicMoE"
baseline_package = "sonic-moe"
{'prechecks = ["moe_vjp_bytecheck"]' if prechecks else ''}
{family_extra}
""")
    return path


def moe_world(monkeypatch, tmp_path, *, precheck_passes=True, **toml):
    """Real manifest sync (stub site), fake executor: cells report ratio 0.97, controls their expected ratios."""
    monkeypatch.setattr(manifests_module, "site_packages", lambda python: stub_site(tmp_path))
    monkeypatch.setattr(camp, "check_envs", lambda *a, **k: None)
    calls, clock = [], [1_800_000_000.0]

    def execute(cmd, log, timeout, env=None):
        out = Path(cmd[cmd.index("--output") + 1])
        calls.append({"cmd": cmd, "env": env, "name": out.name})
        clock[0] += 10
        Path(log).write_text("log\n")
        if "tools.kernel_benchmark.moe_vjp_probe" in cmd:
            out.mkdir()
            write_json(out / "result.json", {"passed": precheck_passes})
            return {"returncode": 0 if precheck_passes else 1, "timed_out": False}
        m = json.loads(Path(cmd[cmd.index("--manifest") + 1]).read_text())
        m["measurement"]["invocations_per_sample"] = 3
        out.mkdir()
        write_json(out / "manifest.json", m)
        r, ci, res = {"aa": (1.0, [0.99, 1.01], "unresolved"), "known_2x": (0.5, [0.495, 0.505], "candidate_faster"),
                      "none": (0.97, [0.96, 0.98], "candidate_faster")}[m.get("control", "none")]
        write_json(out / "report.json", {"manifest_sha256": digest(m), "status": "diagnostic_complete", "validation": "full_output_round0",
                                         "failures": [], "pairs": [{"fidelity": {"checks": [{"mae": 0.0, "cosine": 1.0, "max_abs": 0.0}] * 5}}],
                                         "ratio": {"candidate_over_baseline": r, "confidence_95": ci, "resolution": res, "process_pairs": 4,
                                                   "candidate_process_medians_ms": [1.0] * 4, "baseline_process_medians_ms": [1.03] * 4}})
        return {"returncode": 0, "timed_out": False}

    host = camp.Host(execute=execute, smi=lambda: {0: [], 1: []}, sleep=lambda s: None, now=lambda: clock[0],
                     revision=lambda repo: "rev", run_command=lambda *a, **k: (0, ""), environ={})
    return moe_campaign_toml(tmp_path, **toml), host, calls


def moe_args(path, **kw):
    return argparse.Namespace(**{**dict(config=str(path), family=None, gpus=None, dry_run=False, controls_only=False, report_only=False,
                                         report_output=None, accept_pin_changes=False), **kw})


def test_seeded_moe_family_entry(tmp_path):
    cfg = camp.load_config(write_synthetic_qwen35_toml(tmp_path))
    moe_fam = next(f for f in camp.pick_families(cfg) if f["name"] == "qwen35_moe")
    assert (moe_fam["family"], moe_fam["model"], moe_fam["enabled"]) == ("moe", "qwen35", True)
    assert moe_fam["candidate_env"] == moe_fam["baseline_env"] == "sonicmoe" and moe_fam["prechecks"] == ["moe_vjp_bytecheck"]
    assert cfg["env"]["sonicmoe"]["python"] == f"{camp._resolve_kbench_root()}/sonicmoe/bin/python"
    assert cfg["env"]["sonicmoe"]["build"] == [f"bash {camp._resolve_kbench_root()}/moe/env-build.sh"]
    assert moe_fam["runs_dir"].endswith("q35-moe") and moe_fam["controls"] == ["aa", "known_2x"]
    cells = camp.select_cells(moe_fam)
    n_na = len(MOE_NOT_APPLICABLE_LENGTHS) * len(MODES)
    assert len(cells) == len(coverage_module.required_cells("moe", "qwen35")) and sum(c["support"] == "not_applicable" for c in cells) == n_na
    assert moe_fam["baseline"] == "sonic_moe" and moe_fam["baseline_package"] == "sonic-moe"


def test_moe_config_validation(tmp_path):
    for extra, message in (('prechecks = ["nope"]', "unsupported prechecks"), ('routings = ["real"]', "unsupported routings"),
                           ('baselines = ["liger_rms"]', "unsupported baselines")):
        with pytest.raises(camp.CampaignError, match=message):
            camp.load_config(moe_campaign_toml(tmp_path, extra, prechecks=not extra.startswith("prechecks")))
    path = tmp_path / "x.toml"
    path.write_text(moe_campaign_toml(tmp_path).read_text().replace('family = "moe"', 'family = "rms_norm"'))
    with pytest.raises(camp.CampaignError, match="does not apply"):
        camp.load_config(path)
    fam = camp.pick_families(camp.load_config(moe_campaign_toml(tmp_path, 'routings = ["skewed"]\nbaselines = ["sonic_moe"]\nlengths = [1024, 131072]')))[0]
    cells = camp.select_cells(fam)
    prefill = [c for c in cells if c["phase"] == "prefill"]
    assert sum(c["support"] == "not_applicable" for c in prefill) == 4 and sum(c["support"] != "not_applicable" for c in prefill) == 4
    assert len(cells) == 4 + 4 + len(CONCURRENCIES)       # decode keeps all concurrencies for the one routing/baseline
    assert {c["routing"] for c in cells if c["support"] != "not_applicable"} == {"skewed"}
    assert {c["baseline"] for c in cells if c["support"] != "not_applicable"} == {"sonic_moe"}


@pytest.mark.skipif(repo_src() is None, reason="invariant_kernel is not importable")
def test_moe_dry_run_summarises_cells_and_not_applicable(monkeypatch, tmp_path):
    path, host, calls = moe_world(monkeypatch, tmp_path)
    lines = []
    assert camp.campaign_main(moe_args(path, dry_run=True), host=host, stdout=lines.append) == 0
    text = "\n".join(lines)
    assert calls == [] and not (tmp_path / "manifests").exists() and not (tmp_path / "runs").exists()   # dry run writes nothing
    n_run = sum(c["support"] != "not_applicable" for c in coverage_module.required_cells("moe", "qwen35"))
    n_conc = len(CONCURRENCIES)
    assert f"manifests qwen35_moe: 0 unchanged, {n_run + 6} missing" in text
    assert "B/prefill/skewed/sonic_moe=8" in text and f"F_inference/decode/uniform/sonic_moe_public={n_conc}" in text
    assert "F+B/prefill/uniform/sonic_moe=8" in text and "F_training/prefill/skewed/sonic_moe_public=8" in text
    n_na = len(MOE_NOT_APPLICABLE_LENGTHS) * len(MODES)
    assert f"not_applicable (declared, counted as covered, never run): {n_na}" in text and MOE_NOT_APPLICABLE_REASON in text
    assert "plan precheck moe_vjp_bytecheck: run before modes B/F+B" in text
    assert "plan controls: 6 total" in text and f"plan cells: {n_run} total, {{'run': {n_run}}}" in text


@pytest.mark.skipif(repo_src() is None, reason="invariant_kernel is not importable")
def test_moe_precheck_gates_backward_modes(monkeypatch, tmp_path):
    for passes in (True, False):
        case_dir = tmp_path / ("pass" if passes else "fail")
        case_dir.mkdir()
        with monkeypatch.context() as mp:
            path, host, calls = moe_world(
                mp, case_dir, precheck_passes=passes,
                family_extra='modes = ["F_inference", "B", "F+B"]\nphases = ["prefill"]\nlengths = [1024, 131072]\n'
                             'routings = ["uniform"]\nbaselines = ["sonic_moe"]',
            )
            lines = []
            code = camp.campaign_main(moe_args(path), host=host, stdout=lines.append)
            names = [c["name"] for c in calls]
            probe = next(i for i, c in enumerate(calls) if "tools.kernel_benchmark.moe_vjp_probe" in c["cmd"])
            first_cell = next(i for i, n in enumerate(names) if n.startswith("qwen35-moe-routed-"))
            assert names[:4] and all(n.startswith("ctl-") for n in names[:4]) and probe == 4 < first_cell, passes      # controls, pre-check, matrix
            assert calls[probe]["env"]["QUACK_CACHE_AUTOTUNING"] == "0" and calls[probe]["env"]["QUACK_CACHE_DIR"].endswith("quack-gpu0"), passes
            cell_names = {n for n in names if n.startswith("qwen35-moe-routed-")}
            assert "qwen35-moe-routed-finf-prefill-1024-uniform-sonic" in cell_names, passes
            assert ("qwen35-moe-routed-b-prefill-1024-uniform-sonic" in cell_names) == passes, passes
            assert ("qwen35-moe-routed-fb-prefill-1024-uniform-sonic" in cell_names) == passes, passes
            assert not any(n.endswith("-na") for n in names), passes                      # declarations are never run
            assert code == (0 if passes else 4), passes
            assert (f"precheck moe_vjp_bytecheck: {'PASS' if passes else 'FAIL'}" in "\n".join(lines)), passes
            report = (case_dir / "results/report.md").read_text()
            assert "## Not applicable (declared; counted as covered, never run)" in report and "-na`" in report, passes
            assert "`moe_vjp_bytecheck`" in report and ("PASS" if passes else "FAIL") in report, passes
            assert "### moe / qwen35 / instance `routed` (2048 hidden, 256 experts, top-8, intermediate 512) / F_inference / prefill / routing `uniform` / baseline `sonic_moe`" in report, passes
            assert "`reuse`: in B and F+B both arms call QuACK grouped GEMMs" in report, passes          # annotation on every B / F+B group
            assert (" diagnostic_complete reuse |" in report) == passes and ("| missing |" in report) == (not passes), passes
            assert "not_applicable (declared): 3;" in report, passes
            # resumable: a second invocation reruns nothing
            n = len(calls)
            camp.campaign_main(moe_args(path), host=host, stdout=lambda l: None)
            assert (len(calls) == n if passes else len(calls) >= n), passes


def test_moe_prechecks_run_in_controls_only_mode_and_resume(monkeypatch, tmp_path):
    path, host, calls = moe_world(monkeypatch, tmp_path, family_extra='modes = ["B"]\nphases = ["prefill"]\nlengths = [1024]')
    assert camp.campaign_main(moe_args(path, controls_only=True), host=host, stdout=lambda l: None) == 0
    assert sum("tools.kernel_benchmark.moe_vjp_probe" in c["cmd"] for c in calls) == 1
    assert not any(c["name"].startswith("qwen35-moe-routed-") for c in calls)
    lines = []
    camp.campaign_main(moe_args(path, controls_only=True), host=host, stdout=lines.append)
    assert sum("tools.kernel_benchmark.moe_vjp_probe" in c["cmd"] for c in calls) == 1 and "precheck moe_vjp_bytecheck: already passed" in "\n".join(lines)


# ---------------------------------------------------------------- ABI guards for the pinned third-party / candidate entry points
def test_sonicmoe_abi_matches_the_adapter():
    import inspect
    try:
        import sonicmoe.functional as F
    except ImportError:
        pytest.skip("sonicmoe is not installed in this interpreter")
    names = lambda fn: list(inspect.signature(getattr(fn, "_init_fn", fn)).parameters)   # custom_op keeps the Python body here
    assert names(F._UpProjection.forward) == ["ctx", "x", "w1", "b1", "expert_frequency_offset", "total_expert_freq", "K",
                                              "x_gather_idx", "s_scatter_idx", "s_reverse_scatter_idx",
                                              "num_activated_expert_per_token_offset",
                                              "is_each_token_has_variable_activated_experts", "activation_type",
                                              "is_inference_mode_enabled", "concat_layout"]
    assert names(F._DownProjection.forward) == ["ctx", "a", "h", "w2", "b2", "topk_scores", "expert_frequency_offset", "T", "K",
                                                "x_gather_idx", "s_scatter_idx", "s_reverse_scatter_idx",
                                                "num_activated_expert_per_token_offset", "is_varlen_K", "activation_type"]
    assert names(F._UpProjection.backward) == ["ctx", "_", "dh"] and names(F._DownProjection.backward) == ["ctx", "dout"]
    assert names(F.TC_topk_router_metadata_triton) == ["topk_router_indices", "E", "expert_frequency", "expert_frequency_offset",
                                                       "x_gather_idx", "s_scatter_idx", "s_reverse_scatter_idx"]
    assert names(F.moe_general_routing_inputs)[:13] == ["x", "router_scores", "token_indices", "expert_indices", "w1", "b1", "w2", "b2",
                                                        "E", "stream_id", "activation_type", "is_inference_mode_enabled", "concat_layout"]


def test_candidate_abi_matches_the_adapter():
    import inspect
    try:
        from invariant_kernel.kernels.common.moe import (
            sm100_swiglu as _sm100_moe,
            sm100_swiglu_backward as _sm100_moe_backward,
        )
        from invariant_kernel.integrations.transformers import moe_native_backward
    except ImportError as exc:
        pytest.skip(f"candidate modules are not importable here: {exc.name}")
    names = lambda fn: list(inspect.signature(fn).parameters)
    assert names(_sm100_moe.sm100_swiglu_moe_forward)[:5] == ["hidden_states", "gate_up_weight", "down_weight", "topk_weights", "topk_ids"]
    assert names(_sm100_moe.sm100_swiglu_moe_forward_with_state)[:5] == ["hidden_states", "gate_up_weight", "down_weight", "topk_weights", "topk_ids"]
    assert names(_sm100_moe.sm100_cast_expert_weights_bf16) == ["gate_up_weight", "down_weight"]
    assert names(_sm100_moe_backward.sm100_swiglu_moe_backward)[:6] == ["hidden", "w13", "w2", "weights", "grad_output", "ids"]
    assert names(_sm100_moe_backward.sm100_swiglu_moe_backward_from_state)[:2] == ["state", "grad_output"]
    assert {"needs", "dw13_dtype", "dw2_dtype"} <= set(names(_sm100_moe_backward.sm100_swiglu_moe_backward))
    assert {"needs", "dw_dtype", "droute_dtype", "release_state"} <= set(names(_sm100_moe_backward.sm100_swiglu_moe_backward_from_state))
    assert names(moe_native_backward.native_moe_vjp) == ["saved", "needs", "grad_output", "ids", "routed_state"]


def test_difference_samples_tolerate_individual_noise_but_not_nonpositive_median():
    # Decode-scale kernels sit near the eviction jitter: a few samples may be <= 0.
    assert checked_difference_samples([0.002, -0.0005, 0.003, 0.0025, 0.0, 0.002])
    for bad in ([-0.001, -0.002, 0.001], [0.0, 0.0, 0.0], [0.001, float("nan"), 0.002], [0.001, True, 0.002]):
        with pytest.raises(ValueError):
            checked_difference_samples(bad)


def test_invocation_cap_is_4000():
    assert choose_invocations([0.0001, 0.0002], 10.0) == 4000


def test_decode_cells_use_hot_l2_and_moe_decode_rotates_weights(tmp_path):
    """Decode follows the vLLM kernel-benchmark convention: hot L2; MoE decode still rotates weight copies."""
    from tools.kernel_benchmark.manifests import generate, site_packages
    site = site_packages(sys.executable)
    if not (Path(site) / "liger_kernel/ops/rms_norm.py").is_file():
        pytest.skip("liger_kernel is not installed in this interpreter")
    rms = generate("rms_norm", "qwen35", tmp_path / "rms", python=sys.executable, site=site,
                   artifact_dir="/tmp/artifacts", revision="test", controls=True)
    for item in rms:
        m = json.loads(Path(item["manifest"]).read_text())
        want = "hot" if m["case"]["phase"] == "decode" else "cold_l2"
        assert m["measurement"]["cache_policy"] == want, item["cell_id"]
        assert "input_copies" not in m["measurement"]
    assert sum("decode" in i["cell_id"] for i in rms) == 5 * len(CONCURRENCIES) + 1 + 1   # 5 instances x CONCURRENCIES + hidden + HEADS aa decode controls
    from tools.kernel_benchmark.worker import rotation
    assert rotation({"measurement": {"cache_policy": "hot"}})["copies"] == 1
    assert rotation({"measurement": {"cache_policy": "hot", "input_copies": 16}})["copies"] == 16
    assert rotation({"measurement": {"cache_policy": "cold_l2"}})["copies"] == 16


# ---------------------------------------------------------------- Qwen3.5 dense BF16 linear family (CPU only; no CUDA, no DeepGEMM needed)
from tools.kernel_benchmark import linear as linear_mod  # noqa: E402
from tools.kernel_benchmark.linear import (  # noqa: E402
    LINEAR_BASELINE, LINEAR_CANDIDATE, LINEAR_CONTROLS, LINEAR_OUTPUT_CAP_BYTES, LINEAR_SHAPES, REUSE_REASON, TRAINING_INSTANCES,
    linear_fidelity, output_bytes)


def linear_manifest(mode="F_inference", instance="n12352k2048", phase="prefill", length=1024, concurrency=1, control="none"):
    m = template("linear", mode=mode, instance=instance)
    m["measurement"].update(rounds=4, samples=3, warmup=3, bootstrap_draws=200, invocations_per_sample=1)
    m["case"].update(phase=phase, length=length, concurrency=concurrency)
    m["fidelity"] = linear_fidelity(instance, length * concurrency, mode)
    m["arms"]["baseline"]["provider"] = {"none": LINEAR_BASELINE, "aa": LINEAR_CANDIDATE, "known_2x": LINEAR_CANDIDATE + "_twice"}[control]
    if control != "none":
        m["control"] = control
    return m


def test_linear_shapes_are_sourced_and_match_the_candidate_table():
    assert len(LINEAR_SHAPES) == 11 and set(TRAINING_INSTANCES) == {
        "n8192k2048", "n4096k2048", "n32k2048", "n512k2048", "n2048k4096", "n248320k2048"}
    for name, shape in LINEAR_SHAPES.items():
        assert name == f"n{shape['n']}k{shape['k']}" and shape["sources"] and shape["role"]
        assert all(re.search(r"\.py:\d", s) for s in shape["sources"]), name
        assert shape["training"] or shape["training_reason"]
    assert not LINEAR_SHAPES["n9216k2048"]["candidate_site"] and "default_unquantized_gemm" in LINEAR_SHAPES["n9216k2048"]["reason"]
    assert "NOT a wired call site" in LINEAR_SHAPES["n1k2048"]["flag"]
    if repo_src() is None:
        pytest.skip("invariant_kernel is not importable")
    table = pytest.importorskip("invariant_kernel.kernels.qwen35.linear").QWEN35_BF16_LINEAR_SHAPES
    assert set(table) == linear_mod.SHAPE_TABLE == {(v["n"], v["k"]) for v in LINEAR_SHAPES.values() if v["candidate_site"]}
    assert (9216, 2048) not in table                      # the candidate rejects the packed rollout QKV


def test_linear_matrix_counts_and_not_applicable_declarations():
    prefill, decode = list(matrix("linear", phase="prefill")), list(matrix("linear", phase="decode"))
    cells = prefill + decode
    n_conc = len(CONCURRENCIES)
    n_pref = len(PREFILL_LENGTHS)
    run = [c for c in cells if c["support"] != "not_applicable"]
    na = [c for c in cells if c["support"] == "not_applicable"]
    assert len(run) + len(na) == len(cells)
    assert len(decode) == 10 * n_conc + 1
    kinds = {}
    for c in na:
        kinds.setdefault(c["na_kind"], []).append(c)
    expected_cap = (
        {(m, n) for m in ("F_inference", "F_training") for n in PREFILL_LENGTHS if output_bytes("n248320k2048", n, m) > LINEAR_OUTPUT_CAP_BYTES}
        | {("F+B", n) for n in PREFILL_LENGTHS if output_bytes("n248320k2048", n, "F+B") > LINEAR_OUTPUT_CAP_BYTES}
    )
    assert {k: len(v) for k, v in kinds.items()} == {
        "not_a_candidate_site": 5, "no_training_site": 12, "reuse": 6, "output_cap": len(expected_cap),
    }
    tally = {}
    for c in run:
        tally[(c["mode"], c["phase"])] = tally.get((c["mode"], c["phase"]), 0) + 1
    cap_finf = sum(m == "F_inference" for m, _ in expected_cap)
    cap_ftrain = sum(m == "F_training" for m, _ in expected_cap)
    cap_fb = sum(m == "F+B" for m, _ in expected_cap)
    assert tally == {
        ("F_inference", "prefill"): 10 * n_pref - cap_finf,
        ("F_inference", "decode"): 10 * n_conc,
        ("F_training", "prefill"): 6 * n_pref - cap_ftrain,
        ("F+B", "prefill"): 6 * n_pref - cap_fb,
    }
    assert {c["instance"] for c in kinds["not_a_candidate_site"]} == {"n9216k2048"}            # every mode / phase of the packed QKV
    assert {c["mode"] for c in kinds["reuse"]} == {"B"} and {c["instance"] for c in kinds["reuse"]} == set(TRAINING_INSTANCES)
    assert all(c["reason"].endswith(REUSE_REASON) for c in kinds["reuse"])
    assert {c["instance"] for c in kinds["no_training_site"]} == {"n12352k2048", "n256k2048", "n2048k512", "n1k2048"}
    assert {c["instance"] for c in kinds["output_cap"]} == {"n248320k2048"}
    assert {(c["mode"], c["length"]) for c in kinds["output_cap"]} == expected_cap
    assert all(c["scope"] == "all" for k in ("not_a_candidate_site", "no_training_site", "reuse") for c in kinds[k])
    assert all(c["baseline"] is None and c["resource_review"] is False for c in na)
    assert all(c["baseline"] == LINEAR_BASELINE and c["candidate"] == LINEAR_CANDIDATE and c["priority"] == "P0" for c in run)
    ids = [c["cell_id"] for c in cells]
    assert len(set(ids)) == len(cells) and all(i.startswith("qwen35-linear-") for i in ids)
    assert "qwen35-linear-n12352k2048-fb-prefill-524288-na" not in ids and "qwen35-linear-n8192k2048-fb-prefill-524288" in ids
    assert "qwen35-linear-n248320k2048-fb-prefill-32768-na" in ids and "qwen35-linear-n248320k2048-fb-prefill-16384" in ids
    assert "qwen35-linear-n9216k2048-finf-decode-all-na" in ids and "qwen35-linear-n8192k2048-b-prefill-all-na" in ids
    assert {c["rows"] for c in decode if c["support"] != "not_applicable"} == set(CONCURRENCIES)         # M = concurrency
    assert all(c["rounds"] == (16 if c["rows"] <= 2048 else 6) for c in run)
    assert not any(c["resource_review"] for c in cells)
    with pytest.raises(ValueError, match="no decode"):
        list(matrix("linear", phase="decode", mode="B"))
    assert [c["length"] for c in matrix("linear", phase="prefill", mode="F_inference", lengths=[4096])
            if c["support"] != "not_applicable"] == [4096] * 10          # kwargs reach the generator; lm_head 4096 is within the cap


def test_linear_output_cap_boundary_and_bytes():
    assert LINEAR_OUTPUT_CAP_BYTES == 16 << 30
    assert output_bytes("n248320k2048", 32768, "F_inference") == 32768 * 248320 * 2 < LINEAR_OUTPUT_CAP_BYTES
    assert output_bytes("n248320k2048", 65536, "F_inference") > LINEAR_OUTPUT_CAP_BYTES
    assert output_bytes("n248320k2048", 32768, "F+B") == 32768 * 248320 * 2 + 32768 * 2048 * 2 + 248320 * 2048 * 4 > LINEAR_OUTPUT_CAP_BYTES
    assert output_bytes("n12352k2048", 262144, "F_inference") == 262144 * 12352 * 2 < LINEAR_OUTPUT_CAP_BYTES


def test_linear_resource_estimate_and_review_flag():
    cell = next(c for c in matrix("linear", phase="prefill", mode="F+B", lengths=[16384]) if c["instance"] == "n8192k2048")
    r = resource_estimate(cell)["known_bytes"]
    assert r["x"] == 16384 * 2048 * 2 and r["y"] == r["dy"] == 16384 * 8192 * 2 and r["dw_fp32"] == 8192 * 2048 * 4
    assert r["fp32_master"] == 8192 * 2048 * 4 and {"dx", "weight_bf16"} <= set(r)
    fwd = resource_estimate({**cell, "mode": "F_inference"})["known_bytes"]
    assert fwd.keys() == {"x", "weight_bf16", "y"}
    assert resource_estimate({**cell, "length": 16384 * 600})["lower_bound_bytes"] > 150 << 30


def test_linear_manifest_validation():
    for mode, instance in (("F_inference", "n12352k2048"), ("F_inference", "n1k2048"), ("F_inference", "n248320k2048"),
                           ("F_training", "n8192k2048"), ("F+B", "n2048k4096"), ("F+B", "n32k2048")):
        assert validate_manifest(linear_manifest(mode, instance))
        for control in ("aa", "known_2x"):
            assert validate_manifest(linear_manifest(mode, instance, control=control))
    assert validate_manifest(linear_manifest("F_inference", phase="decode", length=1, concurrency=128))
    for mutate, message in ((lambda m: m["case"].update(instance="n9216k2048"), "declaration"),
                            (lambda m: m["case"].update(instance="hidden"), "LINEAR_SHAPES"),
                            (lambda m: m["case"].update(width=4096), "LINEAR_SHAPES"),
                            (lambda m: m["case"].update(rows_per_token=1), "unknown field|LINEAR_SHAPES"),
                            (lambda m: m["case"].update(routing="uniform"), "LINEAR_SHAPES"),
                            (lambda m: m["case"].update(instance="n248320k2048", length=65536), "single-call cap"),
                            (lambda m: m["arms"]["candidate"].update(provider="qwen35_rms"), "not valid for the dense-linear"),
                            (lambda m: m["arms"]["baseline"].update(provider="liger_rms"), "provider"),
                            (lambda m: m["fidelity"].update(output_mae={"nope": 1.0}), "unknown output")):
        m = linear_manifest()
        mutate(m)
        with pytest.raises(ValueError, match=message):
            validate_manifest(m)
    for mode, instance in (("B", "n8192k2048"), ("F_training", "n12352k2048"), ("F+B", "n256k2048"), ("F_training", "n2048k512")):
        with pytest.raises(ValueError, match="declaration"):
            validate_manifest(linear_manifest(mode, instance))
    with pytest.raises(ValueError, match="training mode"):
        validate_manifest(linear_manifest("F_training", "n8192k2048", phase="decode", length=1, concurrency=4))


def test_linear_output_contract_is_mode_dependent_and_dw_is_the_fp32_master():
    case = linear_manifest("F+B", "n4096k2048", length=2048)["case"]
    assert expected_outputs(case, LINEAR_CANDIDATE) == [{"shape": [2048, 4096], "dtype": "torch.bfloat16"},
                                                        {"shape": [2048, 2048], "dtype": "torch.bfloat16"},
                                                        {"shape": [4096, 2048], "dtype": "torch.float32"}]
    assert expected_outputs({**case, "mode": "F_training"}, LINEAR_BASELINE) == [{"shape": [2048, 4096], "dtype": "torch.bfloat16"}]
    assert output_names(case) == ("y", "dx", "dw")
    decode = linear_manifest("F_inference", "n32k2048", phase="decode", length=1, concurrency=7)["case"]
    assert expected_outputs(decode) == [{"shape": [7, 32], "dtype": "torch.bfloat16"}]


def test_linear_fidelity_thresholds_scale_with_the_output_magnitude():
    f = linear_fidelity("n12352k2048", 4096, "F_inference")
    assert f == {"mae": 1e-4, "cosine": 0.99999}
    fb = linear_fidelity("n8192k2048", 16384, "F+B")
    assert fb["output_mae"] == {"y": 1e-4, "dx": 1e-4 * math.sqrt(4.0), "dw": 1e-4 * math.sqrt(16384)}
    limits = fidelity_thresholds(linear_manifest("F+B", "n8192k2048", length=16384)["case"], fb)
    assert [l["mae"] for l in limits] == [1e-4, 2e-4, 1e-4 * 128] and all(l["cosine"] == 0.99999 for l in limits)


def test_linear_provider_pins_follow_mode_and_shape():
    case = lambda mode, instance=None: {"model": "qwen35", "family": "linear", "mode": mode, **({"instance": instance} if instance else {})}
    assert provider_modules(LINEAR_CANDIDATE, case("F_inference", "n8192k2048")) == (
        "invariant_kernel.kernels.qwen35.linear",
        "invariant_kernel.kernels.qwen35.linear_sm100",
        "invariant_kernel.kernels.common.linear.sm100_core",
        "deep_gemm",
    )
    assert provider_modules(LINEAR_CANDIDATE, case("F_inference", "n1k2048")) == ("invariant_kernel.kernels.qwen35.linear",)   # Triton, no DeepGEMM
    assert provider_modules(LINEAR_CANDIDATE, case("F+B", "n8192k2048")) == (
        "invariant_kernel.kernels.qwen35.linear",
        "invariant_kernel.kernels.qwen35.linear_sm100",
        "invariant_kernel.kernels.common.linear.sm100_core",
        "invariant_kernel.integrations.transformers.controlled_linear",
        "deep_gemm",
    )
    assert provider_modules(LINEAR_BASELINE, case("F_inference", "n8192k2048")) == ("torch.nn.functional",)
    assert provider_modules(LINEAR_BASELINE, case("F_training", "n8192k2048")) == (
        "torch.nn.functional", "invariant_kernel.integrations.transformers.controlled_linear")
    assert "deep_gemm" in provider_modules(LINEAR_CANDIDATE, case("F_inference"))          # campaign env check: instance unknown -> union


def linear_stub_site(tmp_path):
    site = stub_site(tmp_path)
    for rel in ("torch/nn/functional.py", "deep_gemm/__init__.py"):
        (site / rel).parent.mkdir(parents=True, exist_ok=True)
        (site / rel).write_text(f"# stub {rel}\n")
    return site


def test_linear_manifest_generation_writes_valid_manifests_with_pins(tmp_path):
    src = repo_src()
    if src is None:
        pytest.skip("invariant_kernel is not importable")
    n_run = sum(c["support"] != "not_applicable" for c in coverage_module.required_cells("linear", "qwen35"))
    index = manifests_module.generate("linear", "qwen35", tmp_path / "out", python=sys.executable, site=linear_stub_site(tmp_path),
                                      artifact_dir="/tmp/artifacts", revision="test", controls=True, src_roots=[src])
    cells = [i for i in index if "control" not in i]
    assert len(cells) == n_run and len(index) == n_run + 6        # the 42 not_applicable declarations have no manifest
    assert not any(i["cell_id"].endswith("-na") for i in index)
    by_id = {i["cell_id"]: i for i in cells}
    load = lambda cell_id: json.loads(Path(by_id[cell_id]["manifest"]).read_text())
    fb = load("qwen35-linear-n8192k2048-fb-prefill-262144")
    assert validate_manifest(fb) and fb["case"]["family"] == "linear" and fb["case"]["width"] == 2048 and fb["comparison"] == "same_runtime"
    assert fb["measurement"]["cache_policy"] == "cold_l2" and "input_copies" not in fb["measurement"] and fb["max_output_bytes"] == 2 << 30
    assert fb["arms"]["candidate"]["python"] == fb["arms"]["baseline"]["python"] == sys.executable
    assert fb["arms"]["candidate"]["provider"] == LINEAR_CANDIDATE and fb["arms"]["baseline"]["provider"] == LINEAR_BASELINE
    assert fb["fidelity"]["output_mae"]["dw"] == pytest.approx(1e-4 * math.sqrt(262144))
    assert any(p.endswith("qwen35/linear.py") for p in fb["arms"]["candidate"]["files"])
    assert all(any(p.endswith("controlled_linear.py") for p in fb["arms"][arm]["files"]) for arm in ("candidate", "baseline"))   # shared wrapper
    assert any(p.endswith("deep_gemm/__init__.py") for p in fb["arms"]["candidate"]["files"])
    assert not any("deep_gemm" in p or "qwen35/linear" in p for p in fb["arms"]["baseline"]["files"])
    assert any(p.endswith("torch/nn/functional.py") for p in fb["arms"]["baseline"]["files"])
    assert by_id["qwen35-linear-n8192k2048-fb-prefill-262144"]["expected_output_bytes"] == 262144 * 8192 * 2 + 262144 * 2048 * 2 + 8192 * 2048 * 4
    d = load("qwen35-linear-n12352k2048-finf-decode-24")
    assert d["measurement"]["cache_policy"] == "hot" and d["measurement"]["input_copies"] == 16 and d["measurement"]["rotation_bytes"] == 8 << 30
    assert d["case"]["phase"] == "decode" and d["case"]["length"] == 1 and d["case"]["concurrency"] == 24
    p = load("qwen35-linear-n12352k2048-finf-prefill-1024")
    assert p["measurement"]["cache_policy"] == "cold_l2" and "input_copies" not in p["measurement"]
    n1 = load("qwen35-linear-n1k2048-finf-decode-1")
    assert not any("deep_gemm" in f for f in n1["arms"]["candidate"]["files"])                 # N == 1 runs the fixed Triton matmul
    assert sum("-decode-" in i["cell_id"] for i in cells) == 10 * len(CONCURRENCIES)
    assert all(json.loads(Path(i["manifest"]).read_text())["measurement"]["cache_policy"] == "hot" for i in cells if "-decode-" in i["cell_id"])
    controls = {i["cell_id"]: i for i in index if "control" in i}
    assert sorted(controls) == ["ctl-2x-qwen35-linear-n12352k2048-finf-decode-1", "ctl-2x-qwen35-linear-n8192k2048-fb-prefill-16384",
                                "ctl-2x-qwen35-linear-n8192k2048-finf-prefill-16384", "ctl-aa-qwen35-linear-n12352k2048-finf-decode-1",
                                "ctl-aa-qwen35-linear-n8192k2048-fb-prefill-16384", "ctl-aa-qwen35-linear-n8192k2048-finf-prefill-16384"]
    assert len(LINEAR_CONTROLS) == 6
    ctl = json.loads(Path(controls["ctl-2x-qwen35-linear-n8192k2048-fb-prefill-16384"]["manifest"]).read_text())
    assert ctl["control"] == "known_2x" and ctl["arms"]["baseline"]["provider"] == "qwen35_linear_twice"
    assert not any("torch/nn/functional" in p for p in ctl["arms"]["baseline"]["files"])        # candidate vs itself: no cuBLAS arm
    dctl = json.loads(Path(controls["ctl-aa-qwen35-linear-n12352k2048-finf-decode-1"]["manifest"]).read_text())
    assert dctl["measurement"]["cache_policy"] == "hot" and dctl["control"] == "aa" and dctl["measurement"]["input_copies"] == 16
    idx = json.loads((tmp_path / "out/index.json").read_text())
    assert len(idx["cells"]) == len(index) and len((tmp_path / "out/queue.txt").read_text().splitlines()) == len(index)


def linear_fake_run(root, name, cell):
    run = root / name
    m = linear_manifest(cell["mode"], cell["instance"], cell["phase"], cell["length"], cell["concurrency"])
    write_json(run / "manifest.json", m)
    write_json(run / "report.json", {"manifest_sha256": digest(m), "status": "diagnostic_complete", "validation": "full_output_round0", "failures": [],
                                     "ratio": {"candidate_over_baseline": 1.0, "confidence_95": [0.9, 1.1], "resolution": "unresolved"}})


def test_linear_coverage_counts_not_applicable_as_covered(tmp_path, capsys):
    req = coverage_module.required_cells("linear", "qwen35")
    n_run = sum(c["support"] != "not_applicable" for c in req)
    n_na = sum(c["support"] == "not_applicable" for c in req)
    assert n_run + n_na == len(req)
    report = coverage_module.coverage("linear", "qwen35", tmp_path)
    assert (report["required"], report["done"], report["missing"], report["not_applicable"], report["complete"]) == (len(req), 0, n_run, n_na, False)
    cells = [c for c in req if c["support"] != "not_applicable"]
    for i, cell in enumerate(cells):
        linear_fake_run(tmp_path, f"r{i}", cell)
    full = coverage_module.coverage("linear", "qwen35", tmp_path)
    assert (full["done"], full["missing"], full["not_applicable"], full["complete"]) == (n_run, 0, n_na, True)
    # the same shape under another instance / mode is a different cell
    other = {**cells[0], "instance": "n8192k2048"}
    assert coverage_module.cell_key(cells[0], LINEAR_CANDIDATE, LINEAR_BASELINE) != coverage_module.cell_key(other, LINEAR_CANDIDATE, LINEAR_BASELINE)
    text = coverage_module.render(full)
    assert text.count("NOT_APPLICABLE") == n_na and f"not_applicable={n_na}" in text and "reuse: backward is two cuBLAS" in text
    from tools.kernel_benchmark.__main__ import main
    main(["coverage", "--family", "linear", "--model", "qwen35", "--runs", str(tmp_path)])      # complete: exit 0, no SystemExit


def test_linear_matrix_cli_reports_not_applicable(tmp_path):
    kbench_main(["matrix", "--family", "linear", "--phase", "all", "--output", str(tmp_path / "m.json")])
    plan = json.loads((tmp_path / "m.json").read_text())
    req = coverage_module.required_cells("linear", "qwen35")
    n_na = sum(c["support"] == "not_applicable" for c in req)
    assert plan["cell_count"] == len(req) and plan["not_applicable"] == n_na and "LINEAR_SHAPES" in plan["shape_assumption"]
    kbench_main(["template", "--family", "linear", "--instance", "n4096k2048", "--mode", "F+B", "--output", str(tmp_path / "t.json")])
    assert json.loads((tmp_path / "t.json").read_text())["case"]["instance"] == "n4096k2048"


# -- adapter with recording fakes (the call contract, on CPU)
class FakeControlled:
    calls = []

    class ControlledLinear:
        @staticmethod
        def forward(ctx, x, weight, kernel, allow_cpu):
            FakeControlled.calls.append(("forward", kernel, allow_cpu, weight.dtype))
            import torch
            ctx.save_for_backward(x, weight)
            return kernel(x, weight.to(torch.bfloat16))

        @staticmethod
        def backward(ctx, dy):
            FakeControlled.calls.append(("backward", ctx.needs_input_grad))
            x, weight = ctx.saved_tensors
            return dy @ weight.to(dy.dtype), (dy.T @ x).float(), None, None


def fake_linear_modules():
    import torch
    cand = types.ModuleType("invariant_kernel.kernels.qwen35.linear")
    cand.qwen35_bf16_linear_forward = lambda x, w: torch.nn.functional.linear(x, w)
    wrapper = types.ModuleType("invariant_kernel.integrations.transformers.controlled_linear")
    wrapper.ControlledLinear = FakeControlled.ControlledLinear
    return [cand, wrapper]


def test_linear_inputs_are_deterministic_and_follow_the_mode():
    torch = pytest.importorskip("torch")
    case = linear_manifest("F+B", "n32k2048", length=40)["case"]
    a, b = linear_mod.make_linear_inputs(case, 7), linear_mod.make_linear_inputs(case, 7)
    assert all(torch.equal(a[k], b[k]) for k in a) and set(a) == {"x", "weight", "dy"}
    assert (a["x"].dtype, a["weight"].dtype, a["dy"].dtype) == (torch.bfloat16, torch.float32, torch.bfloat16)      # FP32 master of BF16 values
    assert torch.equal(a["weight"].to(torch.bfloat16).float(), a["weight"]) and a["dy"].shape == (40, 32)
    inference = linear_mod.make_linear_inputs({**case, "mode": "F_inference"}, 7)
    assert set(inference) == {"x", "weight"} and inference["weight"].dtype == torch.bfloat16
    assert torch.equal(inference["weight"].float(), a["weight"])
    assert 0.9 < a["x"].float().std() < 1.1 and abs(a["weight"].std() - 2048 ** -0.5) < 0.1 * 2048 ** -0.5


def test_linear_adapter_wires_arm_kernel_and_mode(monkeypatch):
    torch = pytest.importorskip("torch")
    modules = fake_linear_modules()
    sentinel = []
    case = linear_manifest("F+B", "n32k2048", length=8)["case"]
    inputs = linear_mod.make_linear_inputs(case, 1)
    FakeControlled.calls.clear()
    route = {}
    y, dx, dw = linear_mod.bind_linear(LINEAR_CANDIDATE, case, modules, inputs, route)()
    assert y.shape == (8, 32) and dx.shape == (8, 2048) and dw.shape == (32, 2048) and dw.dtype == torch.float32
    assert FakeControlled.calls[0][0] == "forward" and FakeControlled.calls[0][1] is modules[0].qwen35_bf16_linear_forward
    assert FakeControlled.calls[0][2:] == (False, torch.float32) and FakeControlled.calls[1][0] == "backward"
    assert route["call"] == "qwen35_bf16_linear_forward" and "wire_cast" in route["configuration"]
    FakeControlled.calls.clear()
    route = {}
    linear_mod.bind_linear(LINEAR_BASELINE, case, modules, inputs, route)()
    assert FakeControlled.calls[0][1] is torch.nn.functional.linear and route["call"].startswith("torch.nn.functional.linear")
    inference = linear_mod.make_linear_inputs({**case, "mode": "F_inference"}, 1)
    (out,) = linear_mod.bind_linear(LINEAR_BASELINE, {**case, "mode": "F_inference"}, modules, inference, {})()
    assert torch.equal(out, torch.nn.functional.linear(inference["x"], inference["weight"]))
    (train,) = linear_mod.bind_linear(LINEAR_CANDIDATE, {**case, "mode": "F_training"}, modules, inputs, {})()
    assert train.shape == (8, 32)
    with pytest.raises(moe_adapter.Unsupported, match="reuse declaration"):
        linear_mod.bind_linear(LINEAR_CANDIDATE, {**case, "mode": "B"}, modules, inputs, {})


def test_candidate_abi_matches_the_linear_adapter():
    import inspect
    if repo_src() is None:
        pytest.skip("invariant_kernel is not importable")
    mod = pytest.importorskip("invariant_kernel.kernels.qwen35.linear")
    assert list(inspect.signature(mod.qwen35_bf16_linear_forward).parameters) == ["hidden_states", "weight"]
    assert mod.QWEN35_DEEP_GEMM_VERSION == "2.6.1"
    wrapper = pytest.importorskip("invariant_kernel.integrations.transformers.controlled_linear").ControlledLinear
    assert list(inspect.signature(wrapper.forward).parameters) == ["ctx", "hidden_states", "weight", "forward", "allow_cpu_reference"]
    assert list(inspect.signature(wrapper.backward).parameters) == ["ctx", "grad_output"]


# -- campaign: seeded entry, config validation, dry run, report
def test_seeded_linear_family_entry(tmp_path):
    cfg = camp.load_config(write_synthetic_qwen35_toml(tmp_path))
    fam = next(f for f in camp.pick_families(cfg) if f["name"] == "qwen35_linear")
    assert (fam["family"], fam["model"], fam["enabled"]) == ("linear", "qwen35", True)
    assert fam["candidate_env"] == fam["baseline_env"] == "deepgemm" and fam["baseline"] == "cublas_linear"
    assert fam["runs_dir"].endswith("q35-linear") and fam["manifests_dir"].endswith("q35-linear")
    assert fam["results_dir"].endswith("q35-linear") and fam["max_output_bytes"] == LINEAR_OUTPUT_CAP_BYTES
    assert fam["controls"] == ["aa", "known_2x"] and fam["baseline_package"] == "torch"
    env = cfg["env"]["deepgemm"]
    assert env["python"] == f"{camp._resolve_kbench_root()}/deepgemm/bin/python" and "deep_gemm" in env["imports"]
    assert any("deepgemm-env-build.sh" in c for c in env["build"])
    cells = camp.select_cells(fam)
    req = coverage_module.required_cells("linear", "qwen35")
    n_na = sum(c["support"] == "not_applicable" for c in req)
    assert len(cells) == len(req) and sum(c["support"] == "not_applicable" for c in cells) == n_na
    assert [f["name"] for f in camp.pick_families(cfg)] == ["qwen35_rms_norm", "qwen35_moe", "qwen35_linear", "qwen35_gdn_gated_norm",
                                                         "qwen35_moe_route", "qwen35_fused_add_norm", "qwen35_gdn", "qwen35_attention"]


def linear_campaign_toml(tmp_path, family_extra=""):
    src = repo_src()
    path = tmp_path / "lin.toml"
    path.write_text(f"""
[campaign]
name = "l"
repo_root = "{src.parent if src else tmp_path}"
runs_dir = "{tmp_path}/runs"
manifests_dir = "{tmp_path}/manifests"
artifact_dir = "{tmp_path}/art"
results_dir = "{tmp_path}/results"
cache_dir = "{tmp_path}/cache"
log_dir = "{tmp_path}/logs"
gpu_wait_s = 0
[env.e]
python = "{sys.executable}"
[[family]]
name = "qwen35_linear"
family = "linear"
model = "qwen35"
candidate_env = "e"
baseline = "cublas_linear"
baseline_name = "cuBLAS"
baseline_package = "torch"
{family_extra}
""")
    return path


def linear_world(monkeypatch, tmp_path, **toml):
    """Real manifest sync (stub site), fake executor: cells report ratio 0.97, controls their expected ratios."""
    monkeypatch.setattr(manifests_module, "site_packages", lambda python: linear_stub_site(tmp_path))
    monkeypatch.setattr(camp, "check_envs", lambda *a, **k: None)
    calls, clock = [], [1_800_000_000.0]

    def execute(cmd, log, timeout, env=None):
        out = Path(cmd[cmd.index("--output") + 1])
        calls.append({"cmd": cmd, "env": env, "name": out.name})
        clock[0] += 10
        Path(log).write_text("log\n")
        m = json.loads(Path(cmd[cmd.index("--manifest") + 1]).read_text())
        m["measurement"]["invocations_per_sample"] = 3
        out.mkdir()
        write_json(out / "manifest.json", m)
        r, ci, res = {"aa": (1.0, [0.99, 1.01], "unresolved"), "known_2x": (0.5, [0.495, 0.505], "candidate_faster"),
                      "none": (0.97, [0.96, 0.98], "candidate_faster")}[m.get("control", "none")]
        checks = [{"mae": 0.0, "cosine": 1.0, "max_abs": 0.0}] * 3
        write_json(out / "report.json", {"manifest_sha256": digest(m), "status": "diagnostic_complete", "validation": "full_output_round0",
                                         "failures": [], "pairs": [{"fidelity": {"checks": checks}}],
                                         "ratio": {"candidate_over_baseline": r, "confidence_95": ci, "resolution": res, "process_pairs": 4,
                                                   "candidate_process_medians_ms": [1.0] * 4, "baseline_process_medians_ms": [1.03] * 4}})
        write_json(out / "round-000-baseline.json", {"runtime": {"versions": {"torch": "2.13.0", "nvidia-cublas": "13.1.1.3",
                                                                              "deep-gemm": "2.6.1+local"}}})
        return {"returncode": 0, "timed_out": False}

    host = camp.Host(execute=execute, smi=lambda: {0: [], 1: []}, sleep=lambda s: None, now=lambda: clock[0],
                     revision=lambda repo: "rev", run_command=lambda *a, **k: (0, ""), environ={})
    return linear_campaign_toml(tmp_path, **toml), host, calls


def test_linear_config_validation(tmp_path):
    with pytest.raises(camp.CampaignError, match="unsupported instances"):
        camp.load_config(linear_campaign_toml(tmp_path, 'instances = ["n7k7"]'))
    with pytest.raises(camp.CampaignError, match="unsupported modes"):
        camp.load_config(linear_campaign_toml(tmp_path, 'modes = ["C"]'))
    fam = camp.pick_families(camp.load_config(linear_campaign_toml(
        tmp_path, 'modes = ["F+B"]\ninstances = ["n248320k2048", "n8192k2048"]\nlengths = [1024, 32768]')))[0]
    cells = camp.select_cells(fam)
    assert sorted((c["instance"], c["length"], c["support"]) for c in cells) == [
        ("n248320k2048", 1024, "runtime_probe_required"), ("n248320k2048", 32768, "not_applicable"),
        ("n8192k2048", 1024, "runtime_probe_required"), ("n8192k2048", 32768, "runtime_probe_required")]


@pytest.mark.skipif(repo_src() is None, reason="invariant_kernel is not importable")
def test_linear_dry_run_summarises_cells_and_not_applicable(monkeypatch, tmp_path):
    path, host, calls = linear_world(monkeypatch, tmp_path)
    lines = []
    assert camp.campaign_main(moe_args(path, dry_run=True), host=host, stdout=lines.append) == 0
    text = "\n".join(lines)
    assert calls == [] and not (tmp_path / "manifests").exists() and not (tmp_path / "runs").exists()   # dry run writes nothing
    req = coverage_module.required_cells("linear", "qwen35")
    run_cells = [c for c in req if c["support"] != "not_applicable"]
    na_cells = [c for c in req if c["support"] == "not_applicable"]
    n_run = len(run_cells)
    n_dec = 10 * len(CONCURRENCIES)
    n_finf_pref = sum(c["mode"] == "F_inference" and c["phase"] == "prefill" for c in run_cells)
    n_ftrain_pref = sum(c["mode"] == "F_training" and c["phase"] == "prefill" for c in run_cells)
    n_fb_pref = sum(c["mode"] == "F+B" and c["phase"] == "prefill" for c in run_cells)
    n_cap = sum(c["na_kind"] == "output_cap" for c in na_cells)
    assert f"manifests qwen35_linear: 0 unchanged, {n_run + 6} missing" in text
    assert f"F_inference/prefill/-/cublas_linear={n_finf_pref}" in text and f"F_inference/decode/-/cublas_linear={n_dec}" in text
    assert f"F_training/prefill/-/cublas_linear={n_ftrain_pref}" in text and f"F+B/prefill/-/cublas_linear={n_fb_pref}" in text
    assert f"not_applicable (declared, counted as covered, never run): {len(na_cells)}" in text
    for kind in ("not_a_candidate_site: 5", "no_training_site: 12", "reuse: 6", f"output_cap: {n_cap}"):
        assert kind in text
    assert "plan controls: 6 total" in text and f"plan cells: {n_run} total, {{'run': {n_run}}}" in text


@pytest.mark.skipif(repo_src() is None, reason="invariant_kernel is not importable")
def test_linear_campaign_runs_controls_first_sets_deepgemm_cache_and_reports(monkeypatch, tmp_path):
    path, host, calls = linear_world(monkeypatch, tmp_path, family_extra='modes = ["F_inference", "B", "F+B"]\nphases = ["prefill"]\n'
                                     'lengths = [1024, 65536]\ninstances = ["n248320k2048", "n8192k2048", "n9216k2048"]')
    lines = []
    assert camp.campaign_main(moe_args(path), host=host, stdout=lines.append) == 0
    names = [c["name"] for c in calls]
    assert all(n.startswith("ctl-") for n in names[:4]) and "ctl-aa-qwen35-linear-n12352k2048-finf-decode-1" not in names   # decode ctl dropped by phases
    assert re.search(r"cache/deepgemm-gpu\d$", calls[0]["env"]["DG_JIT_CACHE_DIR"])
    cell_names = {n for n in names if n.startswith("qwen35-linear-")}
    assert "qwen35-linear-n248320k2048-finf-prefill-1024" in cell_names and "qwen35-linear-n8192k2048-fb-prefill-65536" in cell_names
    assert not any(n.endswith("-na") for n in names)                                  # declarations are never run
    assert not any("-b-prefill" in n for n in cell_names)                              # B is a reuse declaration
    report = (tmp_path / "results/report.md").read_text()
    assert "## Not applicable (declared; counted as covered, never run)" in report and "reuse: backward is two cuBLAS" in report
    assert "qwen35-linear-n9216k2048-finf-prefill-all-na" in report and "default_unquantized_gemm" in report
    assert "### linear / qwen35 / instance `n8192k2048` (N=8192, K=2048; GDN in_proj_qkv / attention q_proj (q + output gate)) / F+B / prefill" in report
    assert "Baseline: cuBLAS (`cublas_linear`, torch.nn.functional.linear) torch 2.13.0; nvidia-cublas 13.1.1.3, deep-gemm 2.6.1+local." in report
    assert "F+B: both arms run the same ControlledLinear" in report
    assert "complete: True" in report
    n = len(calls)
    camp.campaign_main(moe_args(path), host=host, stdout=lambda l: None)
    assert len(calls) == n                                                              # resumable: nothing reruns


def test_linear_runtime_receipt_records_deepgemm_and_cublas_versions():
    src = (Path(__file__).resolve().parents[2] / "tools/kernel_benchmark/worker.py").read_text()
    assert '"deep-gemm"' in src and '"nvidia-cublas"' in src and "DG_JIT_CACHE_DIR" in src and '"deep_gemm"' in src


# ======================================================================================================================
# Qwen3.5 GDN family (tools/kernel_benchmark/gdn.py): scan vs FLA ebf3a0cf / vLLM Triton decode kernel
# ======================================================================================================================
import os  # noqa: E402
from tools.kernel_benchmark import gdn as gdn_mod  # noqa: E402
from tools.kernel_benchmark.gdn import (  # noqa: E402
    GDN_BASELINES, GDN_CANDIDATE, GDN_CONTROLS, GDN_SHAPES, GDN_VARIANT_PROVIDERS, gdn_cell_id, gdn_fidelity)

GDN_FLA_FILES = ("fla/ops/gated_delta_rule/chunk.py", "fla/ops/gated_delta_rule/chunk_fwd.py", "fla/ops/gated_delta_rule/gate.py",
                 "fla/ops/gated_delta_rule/wy_fast.py", "fla/ops/gated_delta_rule/fused_recurrent.py", "fla/ops/common/chunk_delta_h.py",
                 "fla/ops/common/chunk_o.py", "fla/ops/common/gate.py", "fla/ops/utils/cumsum.py", "fla/modules/l2norm.py")
GDN_FLASH_QLA_FILES = (
    "tilelang/__init__.py",
    "flash_qla/__init__.py",
    "flash_qla/ops/gated_delta_rule/chunk/__init__.py",
    "flash_qla/ops/gated_delta_rule/chunk/blackwell/fused_fwd.py",
    "flash_qla/ops/gated_delta_rule/chunk/blackwell/fused_bwd.py",
    "flash_qla/ops/gated_delta_rule/chunk/blackwell/kkt_solve.py",
    "flash_qla/ops/gated_delta_rule/chunk/blackwell/prepare_h.py",
    "flash_qla/utils/math.py",
)


def gdn_manifest(mode="F_inference", phase="prefill", length=1024, concurrency=1, provider=GDN_CANDIDATE, baseline="fla_gdn", control="none"):
    m = template("gdn", mode=mode)
    m["measurement"].update(rounds=4, samples=3, warmup=3, bootstrap_draws=200, invocations_per_sample=1)
    m["case"].update(phase=phase, length=length, concurrency=concurrency)
    m["fidelity"] = gdn_fidelity(mode, phase, length * concurrency, provider)
    m["arms"]["candidate"]["provider"] = provider
    m["arms"]["baseline"]["provider"] = {"none": baseline, "aa": provider, "known_2x": provider + "_twice"}[control]
    if control != "none":
        m["control"] = control
    return m


def gdn_stub_site(tmp_path, monkeypatch):
    site = stub_site(tmp_path)
    for rel in GDN_FLASH_QLA_FILES:
        (site / rel).parent.mkdir(parents=True, exist_ok=True)
        (site / rel).write_text(f"# stub {rel}\n")
    fla = tmp_path / "fla-source"
    for rel in GDN_FLA_FILES:
        (fla / rel).parent.mkdir(parents=True, exist_ok=True)
        (fla / rel).write_text(f"# stub {rel}\n")
    monkeypatch.setenv("KBENCH_FLA_SOURCE", str(fla))
    return site


def test_gdn_shapes_are_sourced_and_declarations_are_reasoned():
    assert set(GDN_SHAPES) == {"scan", "conv", "resync"} and gdn_mod.RUNNABLE_INSTANCES == ("scan",)
    assert (gdn_mod.HQ, gdn_mod.HV, gdn_mod.HD, gdn_mod.CONV_D, gdn_mod.CHUNK) == (16, 32, 128, 8192, 64)
    assert gdn_mod.STATE_BYTES == 2 << 20 and gdn_mod.QKV_SPLIT == (2048, 2048, 4096)
    for name, shape in GDN_SHAPES.items():
        assert shape["count"] == 30 and shape["sources"] and all(":" in s for s in shape["sources"]), name
        if not shape["runnable"]:
            kind, reason = shape["declaration"]
            assert kind in ("reuse", "no_baseline") and len(reason) > 150
    sources = " ".join(GDN_SHAPES["scan"]["sources"])
    for cited in ("chunk_synced_state.py:1127", "ops.py:682", "orchestrator.py:39", "fla_backward.py:230", "modeling.py:432"):
        assert cited in sources
    assert "reuse: the candidate's conv" in GDN_SHAPES["conv"]["declaration"][1] and "no OSS counterpart" in GDN_SHAPES["resync"]["declaration"][1]


def test_gdn_matrix_counts_variants_baselines_and_declarations():
    cells = [c for phase in ("prefill", "decode") for c in matrix("gdn", phase=phase, model="qwen35")]
    run = [c for c in cells if c["support"] != "not_applicable"]
    na = [c for c in cells if c["support"] == "not_applicable"]
    n_pref = len(PREFILL_LENGTHS)
    n_conc = len(CONCURRENCIES)
    assert (len(cells), len(run), len(na)) == (len(run) + 6, 16 * n_pref + 2 * n_conc, 6)
    tally = {}
    for c in run:
        tally[(c["mode"], c["phase"], c["variant"], c["baseline"])] = tally.get((c["mode"], c["phase"], c["variant"], c["baseline"]), 0) + 1
    assert tally == {
        ("F_inference", "prefill", "default", "fla_gdn"): n_pref,
        ("F_inference", "prefill", "default", "flash_qla_gdn"): n_pref,
        ("F_inference", "decode", "default", "fla_gdn"): n_conc,
        ("F_inference", "decode", "default", "vllm_gdn"): n_conc,
        ("F_training", "prefill", "default", "fla_gdn"): n_pref,
        ("F_training", "prefill", "default", "flash_qla_gdn"): n_pref,
        ("F_training", "prefill", "pool", "fla_gdn"): n_pref,
        ("F_training", "prefill", "pool", "flash_qla_gdn"): n_pref,
        ("B", "prefill", "default", "fla_gdn"): n_pref,
        ("B", "prefill", "default", "flash_qla_gdn"): n_pref,
        ("B", "prefill", "eagerbwd", "fla_gdn"): n_pref,
        ("B", "prefill", "eagerbwd", "flash_qla_gdn"): n_pref,
        ("F+B", "prefill", "default", "fla_gdn"): n_pref,
        ("F+B", "prefill", "default", "flash_qla_gdn"): n_pref,
        ("F+B", "prefill", "pool", "fla_gdn"): n_pref,
        ("F+B", "prefill", "pool", "flash_qla_gdn"): n_pref,
        ("F+B", "prefill", "eagerbwd", "fla_gdn"): n_pref,
        ("F+B", "prefill", "eagerbwd", "flash_qla_gdn"): n_pref,
    }
    assert {c["length"] for c in run if c["phase"] == "prefill"} == set(PREFILL_LENGTHS)
    assert {c["concurrency"] for c in run if c["phase"] == "decode"} == set(CONCURRENCIES)
    assert all(c["concurrency"] == 1 for c in run if c["phase"] == "prefill") and all(c["length"] == 1 for c in run if c["phase"] == "decode")
    assert all(c["candidate"] == GDN_VARIANT_PROVIDERS[c["variant"]] and c["instance"] == "scan" and c["width"] == 8192 for c in run)
    assert len({c["cell_id"] for c in cells}) == len(cells)
    assert sorted((c["cell_id"], c["na_kind"]) for c in na) == [
        ("qwen35-gdn-conv-b-prefill-all-na", "reuse"), ("qwen35-gdn-conv-fb-prefill-all-na", "reuse"),
        ("qwen35-gdn-conv-finf-decode-all-na", "reuse"), ("qwen35-gdn-conv-finf-prefill-all-na", "reuse"),
        ("qwen35-gdn-conv-ftrain-prefill-all-na", "reuse"), ("qwen35-gdn-resync-finf-decode-all-na", "no_baseline")]
    assert all(c["baseline"] is None and c["reason"].startswith("all ") for c in na)
    # F_inference is the rollout program only; training forwards add pool; only the backward has an eager opt-in
    assert {c["variant"] for c in run if c["mode"] == "F_inference"} == {"default"}
    assert {c["variant"] for c in run if c["mode"] == "B"} == {"default", "eagerbwd"}
    with pytest.raises(ValueError, match="no decode phase"):
        list(matrix("gdn", phase="decode", model="qwen35", mode="B"))
    assert [c["variant"] for c in matrix("gdn", phase="prefill", model="qwen35", mode="F_training", lengths=(1024,), baselines=("fla_gdn",))
            if c["instance"] == "scan"] == ["default", "pool"]
    assert {c["baseline"] for c in matrix("gdn", phase="prefill", model="qwen35", mode="F_training", lengths=(1024,))
            if c["instance"] == "scan"} == {"fla_gdn", "flash_qla_gdn"}
    assert next(iter(matrix("gdn", phase="prefill")))["model"] == "qwen35"


def test_gdn_cell_ids_are_stable_and_distinct_per_path():
    ids = {c["cell_id"] for c in matrix("gdn", phase="prefill", model="qwen35")}
    for expected in ("qwen35-gdn-scan-finf-prefill-1024-fla", "qwen35-gdn-scan-finf-prefill-1024-flashqla",
                     "qwen35-gdn-scan-ftrain-prefill-8192-pool-fla", "qwen35-gdn-scan-ftrain-prefill-8192-pool-flashqla",
                     "qwen35-gdn-scan-b-prefill-262144-flabwd-fla", "qwen35-gdn-scan-b-prefill-262144-flabwd-flashqla",
                     "qwen35-gdn-scan-b-prefill-262144-eagerbwd-fla",
                     "qwen35-gdn-scan-fb-prefill-16384-pool-flabwd-fla", "qwen35-gdn-scan-fb-prefill-16384-flabwd-flashqla",
                     "qwen35-gdn-scan-fb-prefill-16384-eagerbwd-fla"):
        assert expected in ids
    decode = {c["cell_id"] for c in matrix("gdn", phase="decode", model="qwen35")}
    assert {"qwen35-gdn-scan-finf-decode-24-fla", "qwen35-gdn-scan-finf-decode-24-vllm"} <= decode
    # same shape under another provider / baseline is a different coverage key
    keys = {coverage_module.cell_key(c, c["candidate"], c["baseline"]) for c in matrix("gdn", phase="decode", model="qwen35")
            if c["support"] != "not_applicable"}
    assert len(keys) == 2 * len(CONCURRENCIES)


def test_gdn_manifest_validation():
    assert validate_manifest(gdn_manifest()) and validate_manifest(gdn_manifest("F_inference", "decode", 1, 24, baseline="vllm_gdn"))
    assert validate_manifest(gdn_manifest("F_inference", "prefill", baseline="flash_qla_gdn"))
    assert validate_manifest(gdn_manifest("F+B", "prefill", baseline="flash_qla_gdn"))
    assert validate_manifest(gdn_manifest("F+B", provider="qwen35_gdn_pool")) and validate_manifest(gdn_manifest("B", provider="qwen35_gdn_eagerbwd"))
    for control in ("aa", "known_2x"):
        assert validate_manifest(gdn_manifest("F+B", control=control))
    with pytest.raises(ValueError, match="not valid for the GDN family"):
        validate_manifest(gdn_manifest("F_inference", provider="qwen35_gdn_pool"))        # pool changes only the training forward
    with pytest.raises(ValueError):
        validate_manifest(gdn_manifest("F+B", provider="qwen35_gdn_pc"))                  # retired pc variant rejected
    with pytest.raises(ValueError):
        validate_manifest(gdn_manifest("B", provider="qwen35_gdn_pc"))
    with pytest.raises(ValueError, match="baseline provider"):
        validate_manifest(gdn_manifest("F_inference", "prefill", baseline="vllm_gdn"))     # the vLLM decode kernel has no prefill program
    with pytest.raises(ValueError, match="baseline provider"):
        validate_manifest(gdn_manifest("F_inference", "decode", 1, 24, baseline="flash_qla_gdn"))  # FlashQLA covers chunked prefill F/B only
    with pytest.raises(ValueError, match="training mode"):
        validate_manifest(gdn_manifest("F_training", "decode", 1, 4))
    for bad in ({"instance": "conv"}, {"instance": "resync"}, {"width": 4096}):
        m = gdn_manifest()
        m["case"].update(bad)
        with pytest.raises(ValueError, match="GDN instance"):
            validate_manifest(m)
    m = gdn_manifest()
    m["arms"]["candidate"]["provider"] = "qwen35_linear"
    with pytest.raises(ValueError):
        validate_manifest(m)


def test_gdn_output_contract_fidelity_and_resources():
    f32, bf = "torch.float32", "torch.bfloat16"
    case = lambda mode, phase="prefill", length=1024, conc=1: gdn_manifest(mode, phase, length, conc)["case"]
    assert expected_outputs(case("F_inference")) == [{"shape": [1024, 32, 128], "dtype": bf}, {"shape": [1, 32, 128, 128], "dtype": f32}]
    assert expected_outputs(case("F_inference", "decode", 1, 24)) == [{"shape": [24, 32, 128], "dtype": bf}]
    assert expected_outputs(case("F_training")) == [{"shape": [1, 1024, 32, 128], "dtype": bf}]
    b = expected_outputs(case("B"))
    assert [o["shape"] for o in b] == [[1, 1024, 16, 128], [1, 1024, 16, 128], [1, 1024, 32, 128], [1024, 32], [1024, 32], [32], [32]]
    assert [o["dtype"] for o in b] == [bf] * 5 + [f32] * 2                                # FP32 master parameter gradients
    assert [o["shape"] for o in expected_outputs(case("F+B"))][0] == [1, 1024, 32, 128] and len(expected_outputs(case("F+B"))) == 8
    for mode, phase in (("F_inference", "prefill"), ("F_inference", "decode"), ("F_training", "prefill"), ("B", "prefill"), ("F+B", "prefill")):
        for provider in ("qwen35_gdn", "qwen35_gdn_eagerbwd"):
            if provider.endswith("eagerbwd") and mode not in ("B", "F+B"):
                continue
            m = gdn_manifest(mode, phase, 1 if phase == "decode" else 4096, 8 if phase == "decode" else 1, provider)
            assert validate_manifest(m) and len(contract_fidelity(m)) == len(expected_outputs(m["case"]))
    # tolerances scale: parameter gradients with sqrt(tokens), the eager (FP32 reference) backward x3
    small, large = gdn_fidelity("B", "prefill", 1024), gdn_fidelity("B", "prefill", 262144)
    assert large["output_mae"]["dalog"] == pytest.approx(small["output_mae"]["dalog"] * 16) and large["output_mae"]["dq"] == small["output_mae"]["dq"]
    assert gdn_fidelity("B", "prefill", 1024, "qwen35_gdn_eagerbwd")["output_mae"]["dq"] == pytest.approx(3 * small["output_mae"]["dq"])
    assert "y" not in small["output_mae"] and "y" in gdn_fidelity("F+B", "prefill", 1024)["output_mae"]
    assert gdn_fidelity("F_inference", "decode", 8)["output_mae"] == {"y": 5e-5}
    assert "state" in gdn_fidelity("F_inference", "prefill", 8)["output_mae"]
    # resources: a runnable cell carries the lower bound, a declaration none
    cells = {c["cell_id"]: c for c in matrix("gdn", phase="prefill", model="qwen35")}
    fb = resource_estimate(cells["qwen35-gdn-scan-fb-prefill-262144-flabwd-fla"])
    assert 20 << 30 < fb["lower_bound_bytes"] < 150 << 30 and not cells["qwen35-gdn-scan-fb-prefill-262144-flabwd-fla"]["resource_review"]
    assert resource_estimate(cells["qwen35-gdn-conv-b-prefill-all-na"])["lower_bound_bytes"] == 0
    decode = {c["cell_id"]: c for c in matrix("gdn", phase="decode", model="qwen35")}
    assert resource_estimate(decode["qwen35-gdn-scan-finf-decode-128-fla"])["known_bytes"]["state_inputs_and_work"] == 2 * 128 * (2 << 20)


def contract_fidelity(m):
    from tools.kernel_benchmark.contract import fidelity_thresholds
    return fidelity_thresholds(m["case"], m["fidelity"])


def test_gdn_provider_pins_follow_mode_phase_and_variant():
    case = lambda mode, phase=None: {"model": "qwen35", "family": "gdn", "mode": mode, **({"phase": phase} if phase else {})}
    P = "invariant_kernel.kernels.gdn."
    decode = provider_modules(GDN_CANDIDATE, case("F_inference", "decode"))
    assert decode[0] == P + "cute_recurrent" and P + "fused_split_append" in decode and not any("chunk_synced" in m for m in decode)
    prefill = provider_modules(GDN_CANDIDATE, case("F_inference", "prefill"))
    assert prefill[0] == P + "chunk_synced" and P + "cute_prefill" in prefill and P + "fla.chunk_delta_h" in prefill
    assert set(decode + prefill) <= set(provider_modules(GDN_CANDIDATE, case("F_inference")))            # campaign env check: phase unknown -> union
    default_fb = provider_modules(GDN_CANDIDATE, case("F+B", "prefill"))
    assert P + "cute_prefill" in default_fb and P + "fla_backward" in default_fb and "fla.ops.gated_delta_rule.chunk" in default_fb
    assert not any("gdn_cute_pc" in m or "gdn_cute_prefill_bf16_state" in m for m in default_fb)
    with pytest.raises(KeyError):
        provider_modules("qwen35_gdn_pc", case("F_training", "prefill"))
    pool = provider_modules("qwen35_gdn_pool", case("F_training", "prefill"))
    assert P + "cute_prefill" in pool and not any("gdn_cute_prefill_bf16_state" in m for m in pool)
    eager = provider_modules("qwen35_gdn_eagerbwd", case("B", "prefill"))
    assert not any("fla_backward" in m or m.startswith("fla.") for m in eager)                       # the eager composition never loads FLA
    assert provider_modules("fla_gdn", case("F_inference", "decode")) == ("fla.ops.gated_delta_rule.fused_recurrent",)
    assert "fla.ops.gated_delta_rule.chunk" in provider_modules("fla_gdn", case("F_inference", "prefill"))
    assert provider_modules("fla_gdn", case("B", "prefill")) == provider_modules("fla_gdn", case("F+B", "prefill"))
    assert provider_modules("vllm_gdn", case("F_inference", "decode")) == (P + "fla.fused_sigmoid_gating",)
    assert len(provider_modules("fla_gdn", case("F_inference"))) == len(provider_modules("fla_gdn", case("F_inference", "prefill"))) + 1
    qla_f = provider_modules("flash_qla_gdn", case("F_inference", "prefill"))
    qla_b = provider_modules("flash_qla_gdn", case("B", "prefill"))
    assert qla_f[0] == "flash_qla" and "fla.ops.gated_delta_rule.gate" in qla_f and "fla.ops.common.gate" in qla_f and "tilelang" in qla_f
    assert "flash_qla.ops.gated_delta_rule.chunk.blackwell.fused_bwd" in qla_b and set(qla_f) < set(qla_b)
    assert provider_modules("flash_qla_gdn", case("F_inference")) == qla_b


@pytest.mark.skipif(repo_src() is None, reason="invariant_kernel is not importable")
def test_gdn_manifest_generation_writes_valid_manifests_with_pins(tmp_path, monkeypatch):
    site = gdn_stub_site(tmp_path, monkeypatch)
    n_run = sum(c["support"] != "not_applicable" for c in coverage_module.required_cells("gdn", "qwen35"))
    index = manifests_module.generate("gdn", "qwen35", tmp_path / "out", python=sys.executable, site=site, artifact_dir="/tmp/artifacts",
                                      revision="test", controls=True, src_roots=[repo_src()])
    cells = [i for i in index if "control" not in i]
    assert len(cells) == n_run and len(index) == n_run + 6 and not any(i["cell_id"].endswith("-na") for i in index)
    by_id = {i["cell_id"]: i for i in cells}
    load = lambda cell_id: json.loads(Path(by_id[cell_id]["manifest"]).read_text())
    assert "qwen35-gdn-scan-ftrain-prefill-262144-pool-fla" in by_id
    assert "qwen35-gdn-scan-fb-prefill-262144-flabwd-flashqla" in by_id
    fb_qla = load("qwen35-gdn-scan-fb-prefill-262144-flabwd-flashqla")
    assert validate_manifest(fb_qla) and fb_qla["arms"]["baseline"]["provider"] == "flash_qla_gdn"
    assert any(p.endswith("flash_qla/__init__.py") for p in fb_qla["arms"]["baseline"]["files"])
    assert any(p.endswith("blackwell/fused_bwd.py") for p in fb_qla["arms"]["baseline"]["files"])
    assert any(p.endswith("fla/ops/gated_delta_rule/gate.py") for p in fb_qla["arms"]["baseline"]["files"])
    assert any(p.endswith("tilelang/__init__.py") for p in fb_qla["arms"]["baseline"]["files"])
    fb = load("qwen35-gdn-scan-fb-prefill-262144-flabwd-fla")
    assert validate_manifest(fb) and fb["case"]["family"] == "gdn" and fb["case"]["width"] == 8192 and fb["comparison"] == "same_runtime"
    assert fb["measurement"]["cache_policy"] == "cold_l2" and "input_copies" not in fb["measurement"]
    assert fb["measurement"]["rotation_bytes"] == 8 << 30 and fb["measurement"]["timeout_s"] == 3600
    assert fb["arms"]["candidate"]["provider"] == "qwen35_gdn" and fb["arms"]["baseline"]["provider"] == "fla_gdn"
    assert any(p.endswith("gdn/fla_backward.py") for p in fb["arms"]["candidate"]["files"])
    assert any(p.endswith("fla/ops/gated_delta_rule/chunk.py") for p in fb["arms"]["candidate"]["files"])          # the FLA backward the candidate loads
    assert all(any(p.endswith("fla/ops/gated_delta_rule/chunk.py") and str(tmp_path / "fla-source") in p for p in fb["arms"][arm]["files"])
               for arm in ("candidate", "baseline"))
    assert not any("kernels/gdn/" in p for p in fb["arms"]["baseline"]["files"])
    assert by_id["qwen35-gdn-scan-fb-prefill-262144-flabwd-fla"]["expected_output_bytes"] == sum(
        math.prod(o["shape"]) * DTYPE_BYTES[o["dtype"]] for o in expected_outputs(fb["case"]))
    eager = load("qwen35-gdn-scan-b-prefill-8192-eagerbwd-fla")
    assert eager["arms"]["candidate"]["provider"] == "qwen35_gdn_eagerbwd" and not any("fla_backward" in p for p in eager["arms"]["candidate"]["files"])
    assert eager["fidelity"]["output_mae"]["dq"] == pytest.approx(3 * fb["fidelity"]["output_mae"]["dq"])
    d = load("qwen35-gdn-scan-finf-decode-24-vllm")
    assert d["measurement"]["cache_policy"] == "hot" and d["measurement"]["input_copies"] == 64 and d["measurement"]["rotation_bytes"] == 8 << 30
    assert d["case"]["phase"] == "decode" and d["case"]["length"] == 1 and d["case"]["concurrency"] == 24
    assert d["arms"]["baseline"]["provider"] == "vllm_gdn" and any("fused_sigmoid_gating" in p for p in d["arms"]["baseline"]["files"])
    assert not any("/fla/ops/" in p and str(tmp_path) in p for p in d["arms"]["baseline"]["files"])               # no FLA checkout for the vLLM kernel
    p = load("qwen35-gdn-scan-finf-prefill-1024-fla")
    assert p["measurement"]["cache_policy"] == "cold_l2" and p["measurement"]["timeout_s"] == 1800
    assert sum("-decode-" in i["cell_id"] for i in cells) == 2 * len(CONCURRENCIES)
    assert all(json.loads(Path(i["manifest"]).read_text())["measurement"]["cache_policy"] == "hot" for i in cells if "-decode-" in i["cell_id"])
    controls = {i["cell_id"]: i for i in index if "control" in i}
    assert sorted(controls) == ["ctl-2x-qwen35-gdn-scan-fb-prefill-16384-flabwd-self", "ctl-2x-qwen35-gdn-scan-finf-decode-1-self",
                                "ctl-2x-qwen35-gdn-scan-finf-prefill-16384-self", "ctl-aa-qwen35-gdn-scan-fb-prefill-16384-flabwd-self",
                                "ctl-aa-qwen35-gdn-scan-finf-decode-1-self", "ctl-aa-qwen35-gdn-scan-finf-prefill-16384-self"]
    assert len(GDN_CONTROLS) == 6
    ctl = json.loads(Path(controls["ctl-2x-qwen35-gdn-scan-fb-prefill-16384-flabwd-self"]["manifest"]).read_text())
    assert ctl["control"] == "known_2x" and ctl["arms"]["baseline"]["provider"] == "qwen35_gdn_twice"
    assert ctl["arms"]["baseline"]["files"] == ctl["arms"]["candidate"]["files"]          # candidate vs itself: the same pins, no FLA baseline arm
    dctl = json.loads(Path(controls["ctl-aa-qwen35-gdn-scan-finf-decode-1-self"]["manifest"]).read_text())
    assert dctl["measurement"]["cache_policy"] == "hot" and dctl["control"] == "aa" and dctl["measurement"]["input_copies"] == 64
    idx = json.loads((tmp_path / "out/index.json").read_text())
    assert len(idx["cells"]) == len(index) and len((tmp_path / "out/queue.txt").read_text().splitlines()) == len(index)


def gdn_fake_run(root, name, cell):
    run = root / name
    m = gdn_manifest(cell["mode"], cell["phase"], cell["length"], cell["concurrency"], cell["candidate"], cell["baseline"])
    write_json(run / "manifest.json", m)
    write_json(run / "report.json", {"manifest_sha256": digest(m), "status": "diagnostic_complete", "validation": "full_output_round0", "failures": [],
                                     "ratio": {"candidate_over_baseline": 1.0, "confidence_95": [0.9, 1.1], "resolution": "unresolved"}})


def test_gdn_coverage_counts_declarations_as_covered(tmp_path, capsys):
    req = coverage_module.required_cells("gdn", "qwen35")
    n_run = sum(c["support"] != "not_applicable" for c in req)
    report = coverage_module.coverage("gdn", "qwen35", tmp_path)
    assert (report["required"], report["done"], report["missing"], report["not_applicable"], report["complete"]) == (len(req), 0, n_run, 6, False)
    for i, cell in enumerate(c for c in req if c["support"] != "not_applicable"):
        gdn_fake_run(tmp_path, f"r{i}", cell)
    full = coverage_module.coverage("gdn", "qwen35", tmp_path)
    assert (full["done"], full["missing"], full["not_applicable"], full["complete"]) == (n_run, 0, 6, True)
    text = coverage_module.render(full)
    assert text.count("NOT_APPLICABLE") == 6 and "reuse: the candidate's conv" in text and "no OSS counterpart" in text
    from tools.kernel_benchmark.__main__ import main
    main(["coverage", "--family", "gdn", "--model", "qwen35", "--runs", str(tmp_path)])      # complete: exit 0


def test_gdn_matrix_and_template_cli(tmp_path):
    kbench_main(["matrix", "--family", "gdn", "--model", "qwen35", "--phase", "all", "--output", str(tmp_path / "m.json")])
    plan = json.loads((tmp_path / "m.json").read_text())
    assert plan["cell_count"] == len(coverage_module.required_cells("gdn", "qwen35")) and plan["not_applicable"] == 6 and "GDN_SHAPES" in plan["shape_assumption"]
    kbench_main(["template", "--family", "gdn", "--mode", "F+B", "--output", str(tmp_path / "t.json")])
    tm = json.loads((tmp_path / "t.json").read_text())
    assert tm["case"]["family"] == "gdn" and tm["arms"]["baseline"]["provider"] == "fla_gdn" and tm["case"]["instance"] == "scan"


def test_gdn_inputs_are_deterministic_and_follow_the_mode_and_phase():
    torch = pytest.importorskip("torch")
    case = lambda mode, phase="prefill", length=70, conc=1: gdn_manifest(mode, phase, length, conc)["case"]
    a, b = gdn_mod.make_gdn_inputs(case("F+B"), 7), gdn_mod.make_gdn_inputs(case("F+B"), 7)
    assert all(torch.equal(a[k], b[k]) for k in a) and set(a) == {"y", "a", "b", "A_log", "dt_bias", "do"}
    assert (a["y"].shape, a["a"].shape, a["do"].shape) == ((70, 8192), (70, 32), (70, 32, 128))
    assert (a["y"].dtype, a["A_log"].dtype, a["dt_bias"].dtype, a["do"].dtype) == (torch.bfloat16, torch.float32, torch.float32, torch.bfloat16)
    assert 0.9 < a["y"].float().std() < 1.1 and (a["A_log"].exp() >= 1).all() and (a["A_log"].exp() <= 16).all()
    inference = gdn_mod.make_gdn_inputs(case("F_inference"), 7)
    assert set(inference) == {"y", "a", "b", "A_log", "dt_bias"} and inference["dt_bias"].dtype == torch.bfloat16
    assert torch.equal(inference["y"], a["y"]) and torch.equal(inference["dt_bias"].float(), a["dt_bias"].to(torch.bfloat16).float())
    decode = gdn_mod.make_gdn_inputs(case("F_inference", "decode", 1, 3), 7)
    assert decode["state"].shape == (3, 32, 128, 128) and decode["state"].dtype == torch.float32 and decode["y"].shape == (3, 8192)
    assert 0.09 < decode["state"].std() < 0.11
    assert gdn_mod.make_gdn_inputs(case("F_inference"), 8)["y"].equal(a["y"]) is False
    # the decode state is rotated: the rotation budget sees the work copy + pool + tails of every copy
    assert gdn_mod.extra_copy_bytes(case("F_inference", "decode", 1, 128)) > 2 * 128 * (2 << 20)
    assert gdn_mod.extra_copy_bytes(case("F+B")) == 0 and gdn_mod.mutable_key(case("B")) == "do" and gdn_mod.mutable_key(case("F+B")) == "y"


# -- adapter wiring with fake modules (CPU): what each arm calls, with which flags, and what it returns
class GdnFakes:
    def __init__(self):
        import torch
        self.torch, self.calls = torch, []

    def module(self, name, **attrs):
        mod = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(mod, k, v)
        return mod


def fake_fla_modules(fakes):
    torch = fakes.torch
    bf = torch.bfloat16

    def chunk_gated_delta_rule(q, k, v, **kw):
        fakes.calls.append(("chunk", q.shape, k.shape, v.shape, kw))
        return torch.zeros(1, q.shape[1], 32, 128, dtype=bf), torch.zeros(1, 32, 128, 128)

    class Function:
        @staticmethod
        def forward(ctx, q, k, v, g, beta, scale, initial_state, output_final_state, state_v_first, cu_seqlens, cu_seqlens_cpu,
                    use_qk_l2norm_in_kernel, use_gate_in_kernel, A_log, dt_bias, use_beta_sigmoid_in_kernel, allow_neg_eigval, cp_context, chunk_size):
            fakes.calls.append(("fn_forward", q.shape, g.shape, scale, use_qk_l2norm_in_kernel, use_gate_in_kernel, use_beta_sigmoid_in_kernel,
                                state_v_first, cu_seqlens.tolist() if cu_seqlens is not None else None, chunk_size))
            ctx.save_for_backward(q, k)
            return torch.zeros(q.shape[0], q.shape[1], 32, 128, dtype=bf), None

        @staticmethod
        def backward(ctx, do, dht):
            fakes.calls.append(("fn_backward", do.shape, dht))
            q, k = ctx.saved_tensors
            t = q.shape[1]
            return (torch.ones(1, t, 32, 128, dtype=bf), torch.ones(1, t, 32, 128, dtype=bf) * 2, torch.zeros(1, t, 32, 128, dtype=bf),
                    torch.zeros(1, t, 32, dtype=bf), torch.zeros(1, t, 32, dtype=bf), None, None, None, None, None, None, None, None,
                    torch.zeros(32), torch.zeros(32), None, None, None, None)

    def fused(q, k, v, **kw):
        fakes.calls.append(("fused", q.shape, kw))
        return torch.zeros(q.shape[0], 1, 32, 128, dtype=bf), torch.zeros(q.shape[0], 32, 128, 128)

    return [fakes.module("fla.ops.gated_delta_rule.chunk", chunk_gated_delta_rule=chunk_gated_delta_rule, ChunkGatedDeltaRuleFunction=Function),
            fakes.module("fla.ops.gated_delta_rule.fused_recurrent", fused_recurrent_gated_delta_rule=fused)]


def gdn_case(mode, phase="prefill", length=128, conc=1):
    return gdn_manifest(mode, phase, length, conc)["case"]


def test_gdn_fla_baseline_wiring(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(gdn_mod, "_fla_revision", lambda: "ebf3a0cff2be3e6f2b2f99820b8fe4e28855ced0")
    # Save original env before delenv + ensure_paths: monkeypatch.delenv does not record absent keys,
    # so ensure_paths' os.environ.setdefault(...) would otherwise leak into subsequent xdist tests.
    saved_env = {k: os.environ.get(k) for k in ("FLA_DISABLE_BACKEND_DISPATCH",)}
    monkeypatch.delenv("FLA_DISABLE_BACKEND_DISPATCH", raising=False)
    monkeypatch.setattr(sys, "path", list(sys.path))                       # ensure_paths puts the FLA checkout on sys.path
    try:
        gdn_mod.ensure_paths({"family": "gdn"})                            # what adapters.prepare does before importing the modules
        assert gdn_mod.fla_source() in sys.path
        fakes = GdnFakes()
        modules = fake_fla_modules(fakes)
        # prefill: native GVA, FLA-fused gate / beta / L2norm, final state in the candidate's [V, K] layout, one int32 sequence
        case = gdn_case("F_inference")
        inputs = gdn_mod.make_gdn_inputs(case, 1)
        route = {}
        o, state = gdn_mod.bind_gdn("fla_gdn", case, modules, inputs, route)()
        assert o.shape == (128, 32, 128) and state.shape == (1, 32, 128, 128)
        kind, q, k, v, kw = fakes.calls[-1]
        assert (q, k, v) == ((1, 128, 16, 128), (1, 128, 16, 128), (1, 128, 32, 128))
        assert kw["use_gate_in_kernel"] and kw["use_beta_sigmoid_in_kernel"] and kw["use_qk_l2norm_in_kernel"] and kw["output_final_state"]
        assert kw["state_v_first"] is True and kw["cu_seqlens"] is None
        assert kw["g"].shape == (1, 128, 32) and kw["scale"] == 128 ** -0.5 and route["call"] == "chunk_gated_delta_rule" and route["fla_revision"]
        assert os.environ["FLA_DISABLE_BACKEND_DISPATCH"] == "1" and route["fla_backend_dispatch_disabled"] == "1"
        # decode: batch form B=N, T=1; the state it reads is a work copy that run.reset restores
        case = gdn_case("F_inference", "decode", 1, 3)
        inputs = gdn_mod.make_gdn_inputs(case, 1)
        run = gdn_mod.bind_gdn("fla_gdn", case, modules, inputs, {})
        (o,) = run()
        assert o.shape == (3, 32, 128)
        kind, q, kw = fakes.calls[-1]
        assert q == (3, 1, 16, 128) and kw["state_v_first"] and kw["output_final_state"] and kw["initial_state"] is not inputs["state"]
        assert torch.equal(kw["initial_state"], inputs["state"])
        kw["initial_state"].add_(1)
        run.reset()
        assert torch.equal(kw["initial_state"], inputs["state"])
        # training: HF-style expansion of q/k before the FLA Function; the repeat_interleave VJP folds the gradients back to 16 heads
        for mode, n_out in (("F_training", 1), ("B", 7), ("F+B", 8)):
            fakes.calls.clear()
            case = gdn_case(mode)
            inputs = gdn_mod.make_gdn_inputs(case, 1)
            outs = gdn_mod.bind_gdn("fla_gdn", case, modules, inputs, {})()
            assert len(outs) == n_out
            forward = next(c for c in fakes.calls if c[0] == "fn_forward")
            assert forward[1] == (1, 128, 32, 128) and forward[2] == (1, 128, 32) and forward[4:8] == (True, True, True, False)
            if mode != "F_training":
                assert outs[-7].shape == (1, 128, 16, 128) and outs[-6].shape == (1, 128, 16, 128)             # dq, dk
                assert torch.all(outs[-7] == 2) and torch.all(outs[-6] == 4)                                      # sum of the two repeats
                assert outs[-5].shape == (1, 128, 32, 128) and outs[-4].shape == (128, 32) and outs[-1].shape == (32,)
        # B prepares the forward once, outside the timed body
        fakes.calls.clear()
        run = gdn_mod.bind_gdn("fla_gdn", gdn_case("B"), modules, gdn_mod.make_gdn_inputs(gdn_case("B"), 1), {})
        assert [c[0] for c in fakes.calls] == ["fn_forward"]
        run(); run()
        assert [c[0] for c in fakes.calls] == ["fn_forward", "fn_backward", "fn_backward"]
    finally:
        for k, prev in saved_env.items():
            if prev is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prev


def test_gdn_vllm_decode_baseline_wiring():
    torch = pytest.importorskip("torch")
    seen = {}

    def kernel(**kw):
        seen.update(kw)
        n = kw["q"].shape[1]
        return torch.zeros(1, n, 32, 128, dtype=torch.bfloat16), torch.zeros(n, 32, 128, 128)

    mod = types.ModuleType("invariant_kernel.kernels.gdn.fla.fused_sigmoid_gating")
    mod.fused_sigmoid_gating_delta_rule_update = kernel
    case = gdn_case("F_inference", "decode", 1, 4)
    inputs = gdn_mod.make_gdn_inputs(case, 1)
    run = gdn_mod.bind_gdn("vllm_gdn", case, [mod], inputs, route := {})
    (o,) = run()
    assert o.shape == (4, 32, 128)
    assert seen["inplace_final_state"] is False and seen["use_qk_l2norm_in_kernel"] and seen["q"].shape == (1, 4, 16, 128)
    assert seen["cu_seqlens"].tolist() == [0, 1, 2, 3, 4] and seen["ssm_state_indices"].tolist() == [1, 2, 3, 4]
    assert seen["initial_state"].shape == (5, 32, 128, 128) and torch.equal(seen["initial_state"][1:], inputs["state"])
    assert not seen["initial_state"][0].any() and "vendored" in route["configuration"]["origin"]
    seen["initial_state"].add_(1)
    run.reset()
    assert torch.equal(seen["initial_state"][1:], inputs["state"])


def fake_flash_qla_modules(fakes, *, hq=16, hv=32):
    torch = fakes.torch
    bf = torch.bfloat16

    def gdn_gate_fwd(g, A_log, dt_bias=None, output_dtype=torch.float32):
        fakes.calls.append(("gate_fwd", g.shape, g.dtype, A_log.dtype, dt_bias.dtype, output_dtype, torch.is_inference_mode_enabled()))
        return torch.zeros(g.shape, dtype=output_dtype)

    def gdn_gate_bwd(g, A_log, dt_bias, dyg):
        fakes.calls.append(("gate_bwd", g.shape, g.dtype, dyg.shape, dyg.dtype, torch.is_inference_mode_enabled()))
        return torch.full(g.shape, 3.0, dtype=g.dtype), torch.ones_like(A_log), torch.ones_like(dt_bias)

    def fused_beta_sigmoid_fwd(x, scale=1.0):
        fakes.calls.append(("beta_fwd", x.shape, x.dtype))
        return torch.zeros(x.shape, dtype=torch.float32)

    def fused_beta_sigmoid_bwd(x, dy, scale=1.0):
        fakes.calls.append(("beta_bwd", x.shape, x.dtype, dy.shape, dy.dtype))
        return torch.full(x.shape, 5.0, dtype=x.dtype)

    def chunk_gated_delta_rule(q, k, v, **kw):
        fakes.calls.append(("qla_chunk", q.shape, k.shape, v.shape, kw, torch.is_inference_mode_enabled(), torch.is_grad_enabled()))
        return torch.zeros(1, q.shape[1], hv, 128, dtype=bf), torch.zeros(1, hv, 128, 128, dtype=torch.float32)

    class Function:
        @staticmethod
        def forward(ctx, q, k, v, g, beta, scale, initial_state, output_final_state, cu_seqlens,
                    use_qk_l2norm_in_kernel, state_v_first, auto_cp, enable_fwd_cp_cache, cp_context, force_intra_cp, is_train):
            fakes.calls.append(("qla_fn_fwd", q.shape, k.shape, v.shape, g.dtype, beta.dtype, scale, output_final_state,
                                use_qk_l2norm_in_kernel, state_v_first, auto_cp, enable_fwd_cp_cache, is_train,
                                torch.is_inference_mode_enabled()))
            ctx.save_for_backward(q, k, v, g, beta)
            ctx.cp_cache = types.SimpleNamespace(h0=torch.zeros(2, hv, 128, 128, dtype=torch.float32))
            return torch.zeros(1, q.shape[1], hv, 128, dtype=bf), None

        @staticmethod
        def backward(ctx, do, dht):
            fakes.calls.append(("qla_fn_bwd", do.shape, dht, torch.is_inference_mode_enabled()))
            t = do.shape[1]
            return (
                torch.ones(1, t, hq, 128, dtype=bf),
                torch.ones(1, t, hq, 128, dtype=bf) * 2,
                torch.zeros(1, t, hv, 128, dtype=bf),
                torch.zeros(1, t, hv, dtype=torch.float32),
                torch.zeros(1, t, hv, dtype=torch.float32),
                *(None,) * 11,
            )

    return [
        fakes.module("flash_qla", __version__="0.1.3+a14dbf3"),
        fakes.module("flash_qla.ops.gated_delta_rule.chunk", chunk_gated_delta_rule=chunk_gated_delta_rule,
                     ChunkGatedDeltaRuleFunction=Function),
        fakes.module("fla.ops.gated_delta_rule.gate", gdn_gate_fwd=gdn_gate_fwd, gdn_gate_bwd=gdn_gate_bwd),
        fakes.module("fla.ops.common.gate", fused_beta_sigmoid_fwd=fused_beta_sigmoid_fwd, fused_beta_sigmoid_bwd=fused_beta_sigmoid_bwd),
    ]


def test_gdn_flash_qla_baseline_wiring_and_dispatch_scoping(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(gdn_mod, "_fla_revision", lambda: "ebf3a0cff2be3e6f2b2f99820b8fe4e28855ced0")
    monkeypatch.setattr(sys, "path", list(sys.path))
    saved_env = {k: os.environ.get(k) for k in ("FLA_DISABLE_BACKEND_DISPATCH",)}
    monkeypatch.delenv("FLA_DISABLE_BACKEND_DISPATCH", raising=False)
    try:
        gdn_mod.ensure_paths({"family": "gdn"}, provider="flash_qla_gdn")
        assert "FLA_DISABLE_BACKEND_DISPATCH" not in os.environ
        gdn_mod.ensure_paths({"family": "gdn"}, provider="fla_gdn")
        assert os.environ["FLA_DISABLE_BACKEND_DISPATCH"] == "1"
    finally:
        for k, prev in saved_env.items():
            if prev is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prev
    monkeypatch.delenv("FLA_DISABLE_BACKEND_DISPATCH", raising=False)

    fakes = GdnFakes()
    modules = fake_flash_qla_modules(fakes)

    with pytest.raises(moe_adapter.Unsupported, match="chunked prefill F/B only"):
        gdn_mod.bind_gdn("flash_qla_gdn", gdn_case("F_inference", "decode", 1, 4), modules, {}, {})

    # F_inference prefill: native GVA (16/32), FP32 gate & beta via FLA Triton, state_v_first=True, auto_cp=True.
    case = gdn_case("F_inference")
    inputs = gdn_mod.make_gdn_inputs(case, 1)
    route = {}
    with torch.inference_mode():
        o, state = gdn_mod.bind_gdn("flash_qla_gdn", case, modules, inputs, route)()
    assert o.shape == (128, 32, 128) and state.shape == (1, 32, 128, 128) and state.dtype == torch.float32
    assert [c[0] for c in fakes.calls] == ["gate_fwd", "beta_fwd", "qla_chunk"]
    _, q_sh, k_sh, v_sh, kw, inf_mode, grad_on = fakes.calls[-1]
    assert (q_sh, k_sh, v_sh) == ((1, 128, 16, 128), (1, 128, 16, 128), (1, 128, 32, 128))
    assert kw["g"].dtype == torch.float32 and kw["beta"].dtype == torch.float32
    assert kw["use_qk_l2norm_in_kernel"] and kw["state_v_first"] and kw["output_final_state"] and kw["auto_cp"]
    assert inf_mode is False and grad_on is False
    assert route["flash_qla_version"] == "0.1.3+a14dbf3" and route["fla_backend_dispatch_disabled"] is None

    # Training F_training, B (stateful forward outside timed body + _saved_state), and F+B.
    for mode, n_out in (("F_training", 1), ("B", 7), ("F+B", 8)):
        fakes.calls.clear()
        case = gdn_case(mode)
        inputs = gdn_mod.make_gdn_inputs(case, 1)
        run = gdn_mod.bind_gdn("flash_qla_gdn", case, modules, inputs, {})
        if mode == "B":
            assert [c[0] for c in fakes.calls] == ["gate_fwd", "beta_fwd", "qla_fn_fwd"]
            assert run._saved_state is not None
            fakes.calls.clear()
        with torch.inference_mode():
            outs = run()
        assert len(outs) == n_out
        expected = expected_outputs(case, "flash_qla_gdn")
        for out_t, spec in zip(outs, expected, strict=True):
            assert list(out_t.shape) == spec["shape"] and str(out_t.dtype) == spec["dtype"]
        if mode == "B":
            assert [c[0] for c in fakes.calls] == ["qla_fn_bwd", "gate_bwd", "beta_bwd"]
        elif mode == "F+B":
            assert [c[0] for c in fakes.calls] == ["gate_fwd", "beta_fwd", "qla_fn_fwd", "qla_fn_bwd", "gate_bwd", "beta_bwd"]
            fwd_call = next(c for c in fakes.calls if c[0] == "qla_fn_fwd")
            assert fwd_call[1:4] == ((1, 128, 16, 128), (1, 128, 16, 128), (1, 128, 32, 128))
            assert fwd_call[8:13] == (True, False, True, True, True) and fwd_call[13] is False


def test_gdn_candidate_decode_wiring_updates_in_place_and_resets():
    torch = pytest.importorskip("torch")
    seen = {}

    def split_append(y, a, b, rows, pos, k_buf, v_buf, g_buf, b_buf):
        seen["split"] = (rows.tolist(), rows.dtype, pos.shape, k_buf.shape, v_buf.shape, g_buf.shape)
        n = y.shape[0]
        return (y[:, :2048].reshape(n, 16, 128).contiguous(), y[:, 2048:4096].reshape(n, 16, 128).contiguous(),
                y[:, 4096:].reshape(n, 32, 128).contiguous(), a.contiguous(), b.contiguous())

    def core(q, k, v, a, b, A_log, dt_bias, *, ssm_state, state_indices, cu_seqlens, output=None):
        seen.update(core=(q.shape, state_indices.dtype, state_indices.tolist(), cu_seqlens), pool=ssm_state)
        ssm_state[1:].add_(1.0)                  # the real kernel updates the live pages in place (page 0 is the null page)
        return torch.zeros(q.shape[0], 1, 32, 128, dtype=torch.bfloat16)

    P = "invariant_kernel.kernels.gdn."
    modules = [types.ModuleType(P + "fused_split_append"), types.ModuleType(P + "ops")]
    modules[0].split_append, modules[1].gdn_native_core_kernel = split_append, core
    case = gdn_case("F_inference", "decode", 1, 3)
    inputs = gdn_mod.make_gdn_inputs(case, 1)
    route = {}
    run = gdn_mod.bind_gdn(GDN_CANDIDATE, case, modules, inputs, route)
    (o,) = run()
    state = seen["pool"][1:]
    assert o.shape == (3, 32, 128) and state.shape == (3, 32, 128, 128)
    assert seen["split"][:2] == ([1, 2, 3], torch.int64) and seen["split"][3] == (4, 64, 16, 128)
    assert seen["core"] == ((3, 1, 16, 128), torch.int32, [1, 2, 3], None)
    assert route["call"].startswith("split_append")
    assert torch.equal(state, inputs["state"] + 1)                                                          # in-place update ...
    run.reset()
    assert torch.equal(state, inputs["state"])                                                              # ... restored by the harness hook
    assert not seen["pool"][0].any() and "conv" in route["configuration"]["excluded"]


def test_gdn_candidate_prefill_replica_builds_the_segment_grid_and_state_writeback():
    torch = pytest.importorskip("torch")
    P = "invariant_kernel.kernels.gdn."
    seen = {"boundary": 0}

    def fused_split_qkvab(y, kd, vd, a, b):
        return (y[:, :kd].contiguous(), y[:, kd:2 * kd].contiguous(), y[:, 2 * kd:].contiguous(), a.contiguous(), b.contiguous())

    def native_matched_prep(k, a, b, A_log, dt_bias):
        return k, torch.zeros(a.shape, dtype=torch.float32), b

    def chunk_boundary_states(q, k, v, g, beta, cu, chunk, initial_state=None, output_final_state=False, lens=None, cu_fla=None):
        seen["boundary"] += 1
        seen["boundary_args"] = (k.shape, g.shape, cu.tolist(), chunk, initial_state.shape, lens)
        nt = k.shape[1] // 64
        return torch.zeros(1, nt, 32, 128, 128, dtype=torch.bfloat16), torch.full((1, 32, 128, 128), 0.1), None

    def core(q, k, v, a, b, A_log, dt_bias, *, ssm_state, state_indices, cu_seqlens, output=None):
        seen["core"] = (ssm_state.shape, state_indices.clone(), cu_seqlens.tolist())
        return torch.zeros(1, q.shape[1], 32, 128, dtype=torch.bfloat16)

    split = types.ModuleType(P + "fused_split"); split.fused_split_qkvab = fused_split_qkvab
    sync = types.ModuleType(P + "chunk_synced"); sync.native_matched_prep, sync.chunk_boundary_states = native_matched_prep, chunk_boundary_states
    ops = types.ModuleType(P + "ops"); ops.gdn_native_core_kernel = core
    modules = [sync, split, ops]
    bf16_of_tenth = torch.tensor(0.1).to(torch.bfloat16).float()

    # 130 tokens: two full chunks + a 2-token tail. pool = null, running(0), 2 snapshots, bf16(final); segments start from running, snap1, final
    case = gdn_case("F_inference", length=130)
    run = gdn_mod.bind_gdn(GDN_CANDIDATE, case, modules, gdn_mod.make_gdn_inputs(case, 1), route := {})
    o, state = run()
    pool_shape, idx, cu = seen["core"]
    assert pool_shape == (5, 32, 128, 128) and cu == [0, 64, 128, 130]
    assert idx[:, 0].tolist() == [1, 3, 4] and idx[2, 1].item() == 4 and idx[0, 63].item() == 1 and idx.shape == (3, 64)
    assert seen["boundary_args"][2:] == ([0, 128], 64, (1, 32, 128, 128), [128]) and seen["boundary_args"][0] == (1, 128, 16, 128)
    assert o.shape == (130, 32, 128) and state.shape == (1, 32, 128, 128)
    assert torch.all(state == bf16_of_tenth)           # exit of the last (partial) segment = the pool's bf16(final) row (the fake kernel is a no-op)
    # exactly on a boundary: the running state is the widened BF16 snapshot of the FP32 chain, never the chain itself
    case = gdn_case("F_inference", length=128)
    seen["boundary"] = 0
    o, state = gdn_mod.bind_gdn(GDN_CANDIDATE, case, modules, gdn_mod.make_gdn_inputs(case, 1), {})()
    assert seen["core"][2] == [0, 64, 128] and torch.all(state == bf16_of_tenth) and seen["boundary"] == 1
    # shorter than a chunk: no boundary pass at all, one segment from the running state
    case = gdn_case("F_inference", length=40)
    seen["boundary"] = 0
    o, state = gdn_mod.bind_gdn(GDN_CANDIDATE, case, modules, gdn_mod.make_gdn_inputs(case, 1), {})()
    assert seen["boundary"] == 0 and seen["core"][0] == (2, 32, 128, 128) and seen["core"][2] == [0, 40] and not state.any()
    assert "write-back" in route["configuration"]["chain"] and "host_metadata" in route["configuration"]


def test_gdn_candidate_prefill_glue_wiring():
    torch = pytest.importorskip("torch")
    P = "invariant_kernel.kernels.gdn."
    seen = []

    def fused_split_qkvab(y, kd, vd, a, b):
        return (y[:, :kd].contiguous(), y[:, kd:2 * kd].contiguous(), y[:, 2 * kd:].contiguous(), a.contiguous(), b.contiguous())

    def chunk_boundary_states(q, k, v, g, beta, cu, chunk, initial_state=None, output_final_state=False, lens=None, cu_fla=None):
        seen.append(("boundary", k.shape, None if cu_fla is None else cu_fla.tolist()))
        nt = k.shape[1] // 64
        return torch.zeros(1, nt, 32, 128, 128, dtype=torch.bfloat16), torch.full((1, 32, 128, 128), 0.1), None

    def zero_rows(state, rows):
        seen.append(("zero_rows", rows.tolist()))

    def l2_normalize(x):
        seen.append(("l2", tuple(x.shape)))
        return x

    def maybe_gate(a, b, al, db):
        seen.append(("gate", tuple(a.shape)))
        return torch.zeros(a.shape, dtype=torch.float32), b

    def build_pool(state, rows, h, final, N, n_snap, P_cnt):
        seen.append(("build_pool", N, n_snap, P_cnt))
        return torch.zeros(1 + N + n_snap + P_cnt, 32, 128, 128, dtype=torch.float32)

    def cute_prefill_direct(q, k, v, a, b, A_log, dt_bias, pool, idx, cu_seg):
        seen.append(("direct", tuple(pool.shape), cu_seg.tolist()))
        return torch.ones(1, q.shape[1], 32, 128, dtype=torch.bfloat16)

    def handoff(state, pool, final, state_rows, seg_last, pass_of, bnd, N, *, pos=None, rows=None, pos_new=None):
        seen.append(("handoff", pass_of.tolist(), bnd.tolist(), pos_new.tolist()))
        state.ssm_state[state_rows] = 0.25

    split = types.ModuleType(P + "fused_split"); split.fused_split_qkvab = fused_split_qkvab
    sync = types.ModuleType(P + "chunk_synced"); sync.chunk_boundary_states = chunk_boundary_states
    ops = types.ModuleType(P + "ops")
    glue = types.ModuleType(P + "native_prefill_glue")
    glue.zero_rows, glue.l2_normalize, glue.build_pool = zero_rows, l2_normalize, build_pool
    glue.cute_prefill_direct, glue.handoff = cute_prefill_direct, handoff
    gate_mod = types.ModuleType(P + "matched_prep_gate"); gate_mod.maybe_matched_prep_fused_gate = maybe_gate

    case = gdn_case("F_inference", length=128)
    o, state = gdn_mod.bind_gdn(GDN_CANDIDATE, case, [sync, split, ops, glue, gate_mod], gdn_mod.make_gdn_inputs(case, 1), route := {})()
    assert o.shape == (128, 32, 128) and torch.all(o == 1) and torch.all(state == 0.25)
    assert seen == [("zero_rows", [1]), ("l2", (1, 128, 16, 128)), ("gate", (128, 32)),
                    ("boundary", (1, 128, 16, 128), [0, 128]), ("build_pool", 1, 2, 1),
                    ("direct", (5, 32, 128, 128), [0, 64, 128]), ("handoff", [0], [True], [128])]
    assert "NativePagedGDN._prefill_planned" in route["call"]


def test_gdn_candidate_training_wiring_sets_the_selected_paths():
    torch = pytest.importorskip("torch")
    seen = []

    class Autograd:
        @staticmethod
        def forward(ctx, mixed, a, b, A_log, dt_bias, Hk, Hv, cu, chunk):
            seen.append(("forward", ctx.state_mode, ctx.backward_mode,
                         mixed.shape, mixed.is_contiguous(), (Hk, Hv), a.shape, cu.tolist(), chunk, torch.is_inference_mode_enabled()))
            ctx.save_for_backward(mixed, a, b, A_log, dt_bias)
            return torch.zeros(1, mixed.shape[0], Hv, 128, dtype=torch.bfloat16)

        @staticmethod
        def backward(ctx, do):
            seen.append(("backward", ctx.backward_mode, do.shape, torch.is_inference_mode_enabled()))
            t = do.shape[1]
            z = lambda *s: torch.zeros(*s, dtype=torch.bfloat16)
            return (z(t, 8192), z(t, 32), z(t, 32), torch.zeros(32), torch.zeros(32), None, None, None, None)

    ops = types.ModuleType("invariant_kernel.kernels.gdn.ops")
    ops._GdnNativeChunkSyncedMixedAutograd = Autograd
    for provider, state, bwd in ((GDN_CANDIDATE, "bf16", "fla"), ("qwen35_gdn_pool", "pool", "fla"),
                                 ("qwen35_gdn_eagerbwd", "bf16", "eager")):
        seen.clear()
        mode = "F+B" if provider != "qwen35_gdn_pool" else "F_training"
        case = gdn_case(mode)
        with torch.inference_mode():             # the harness runs bodies under inference mode; training bodies must leave it
            outs = gdn_mod.bind_gdn(provider, case, [ops], gdn_mod.make_gdn_inputs(case, 1), route := {})()
        assert len(outs) == (8 if mode == "F+B" else 1)
        assert seen[0][:6] == ("forward", state, bwd, (128, 8192), True, (16, 32)) and seen[0][7:] == ([0, 128], 64, False)
        if mode == "F+B":
            assert seen[1] == ("backward", bwd, (1, 128, 32, 128), False) and outs[-1].shape == (32,)
            assert outs[1].untyped_storage().data_ptr() == outs[2].untyped_storage().data_ptr() == outs[3].untyped_storage().data_ptr()
            assert "sm100_gdn_native_mixed_vjp" in route["configuration"]["backward"] or "eager" in route["configuration"]["backward"]
    # B: the forward is prepared once, outside the body; the body is the backward only
    seen.clear()
    case = gdn_case("B")
    inp_b = gdn_mod.make_gdn_inputs(case, 1)
    run = gdn_mod.bind_gdn(GDN_CANDIDATE, case, [ops], inp_b, {})
    assert [s[0] for s in seen] == ["forward"] and run._saved_state is not None
    assert run._saved_state[0] is inp_b["y"]
    with torch.inference_mode():
        outs = run()
    assert [s[0] for s in seen] == ["forward", "backward"] and len(outs) == 7 and seen[1][3] is False
    assert outs[0].untyped_storage().data_ptr() == outs[1].untyped_storage().data_ptr() == outs[2].untyped_storage().data_ptr()
    with pytest.raises(moe_adapter.Unsupported, match="declaration"):
        gdn_mod.bind_gdn(GDN_CANDIDATE, {**case, "instance": "conv"}, [ops], {}, {})


def test_measurement_resets_run_per_copy_inside_both_graphs():
    log = []
    bodies = [lambda i=i: log.append(f"kernel{i}") or (i,) for i in range(2)]
    resets = [lambda i=i: log.append(f"reset{i}") for i in range(2)]
    outputs = capture_body(FakeTorch(), None, None, bodies, 3, flush=lambda: log.append("flush"), reset=lambda: log.append("generic"), resets=resets)
    assert outputs == (0,) and log == ["reset0", "flush", "kernel0", "reset1", "flush", "kernel1", "reset0", "flush", "kernel0"]
    log.clear()
    capture_body(FakeTorch(), None, None, [lambda: ()], 3, flush=lambda: log.append("flush"), reset=lambda: log.append("generic"), resets=resets)
    assert log == ["reset0", "flush", "reset1", "flush", "reset0", "flush"]        # the control graph carries the same resets: they cancel
    src = (Path(__file__).resolve().parents[2] / "tools/kernel_benchmark/measurement.py").read_text()
    assert "prepared.resets[last]()" in src and "profile_includes_state_reset" in src


# -- campaign: seeded entry, config validation, dry run, report
def test_seeded_gdn_family_entry(tmp_path):
    cfg = camp.load_config(write_synthetic_qwen35_toml(tmp_path))
    fam = next(f for f in camp.pick_families(cfg) if f["name"] == "qwen35_gdn")
    assert (fam["family"], fam["model"], fam["enabled"]) == ("gdn", "qwen35", True)
    assert fam["candidate_env"] == fam["baseline_env"] == "fla" and fam["baseline"] == "fla_gdn"
    assert fam["runs_dir"].endswith("q35-gdn") and fam["manifests_dir"].endswith("q35-gdn")
    assert fam["results_dir"].endswith("q35-gdn") and fam["controls"] == ["aa", "known_2x"]
    assert fam["pythonpath"] == [f"{tmp_path}/fla-source"]
    env = cfg["env"]["fla"]
    assert env["python"] == f"{camp._resolve_kbench_root()}/fla/bin/python" and "ebf3a0cff2be3e6f2b2f99820b8fe4e28855ced0" in "\n".join(env["build"])
    cells = camp.select_cells(fam)
    assert len(cells) == len(coverage_module.required_cells("gdn", "qwen35")) and sum(c["support"] == "not_applicable" for c in cells) == 6


def gdn_campaign_toml(tmp_path, family_extra=""):
    src = repo_src()
    path = tmp_path / "gdn.toml"
    path.write_text(f"""
[campaign]
name = "g"
repo_root = "{src.parent if src else tmp_path}"
runs_dir = "{tmp_path}/runs"
manifests_dir = "{tmp_path}/manifests"
artifact_dir = "{tmp_path}/art"
results_dir = "{tmp_path}/results"
cache_dir = "{tmp_path}/cache"
log_dir = "{tmp_path}/logs"
gpu_wait_s = 0
[env.e]
python = "{sys.executable}"
[[family]]
name = "qwen35_gdn"
family = "gdn"
model = "qwen35"
candidate_env = "e"
baseline = "fla_gdn"
baseline_name = "FLA"
baseline_package = "flash-linear-attention"
pythonpath = ["{tmp_path}/fla-source"]
{family_extra}
""")
    return path


def gdn_world(monkeypatch, tmp_path, **toml):
    """Real manifest sync (stub site + stub FLA tree), fake executor: cells report ratio 0.97, controls their expected ratios."""
    site = gdn_stub_site(tmp_path, monkeypatch)
    monkeypatch.setattr(manifests_module, "site_packages", lambda python: site)
    monkeypatch.setattr(camp, "check_envs", lambda *a, **k: None)
    calls, clock = [], [1_800_000_000.0]

    def execute(cmd, log, timeout, env=None):
        out = Path(cmd[cmd.index("--output") + 1])
        calls.append({"cmd": cmd, "env": env, "name": out.name})
        clock[0] += 10
        Path(log).write_text("log\n")
        m = json.loads(Path(cmd[cmd.index("--manifest") + 1]).read_text())
        m["measurement"]["invocations_per_sample"] = 3
        out.mkdir()
        write_json(out / "manifest.json", m)
        r, ci, res = {"aa": (1.0, [0.99, 1.01], "unresolved"), "known_2x": (0.5, [0.495, 0.505], "candidate_faster"),
                      "none": (0.97, [0.96, 0.98], "candidate_faster")}[m.get("control", "none")]
        checks = [{"mae": 0.0, "cosine": 1.0, "max_abs": 0.0}] * 8
        write_json(out / "report.json", {"manifest_sha256": digest(m), "status": "diagnostic_complete", "validation": "full_output_round0",
                                         "failures": [], "pairs": [{"fidelity": {"checks": checks}}],
                                         "ratio": {"candidate_over_baseline": r, "confidence_95": ci, "resolution": res, "process_pairs": 4,
                                                   "candidate_process_medians_ms": [1.0] * 4, "baseline_process_medians_ms": [1.03] * 4}})
        bprov = m["arms"]["baseline"]["provider"]
        broute = (
            {"flash_qla_version": "0.1.3+a14dbf3", "flash_qla_revision": "a14dbf3474514e1674526431e960325f72081e9f", "tilelang_version": "0.1.15"}
            if bprov == "flash_qla_gdn"
            else {"fla_version": "0.5.2", "fla_revision": "ebf3a0cff2be3e6f2b2f99820b8fe4e28855ced0"}
        )
        write_json(out / "round-000-baseline.json", {"runtime": {"versions": {"torch": "2.13.0"}}, "route": broute})
        return {"returncode": 0, "timed_out": False}

    host = camp.Host(execute=execute, smi=lambda: {0: [], 1: []}, sleep=lambda s: None, now=lambda: clock[0],
                     revision=lambda repo: "rev", run_command=lambda *a, **k: (0, ""), environ={})
    return gdn_campaign_toml(tmp_path, **toml), host, calls


def test_gdn_config_validation(tmp_path):
    with pytest.raises(camp.CampaignError, match="unsupported instances"):
        camp.load_config(gdn_campaign_toml(tmp_path, 'instances = ["n7k7"]'))
    with pytest.raises(camp.CampaignError, match="unsupported variants"):
        camp.load_config(gdn_campaign_toml(tmp_path, 'variants = ["bogus"]'))
    with pytest.raises(camp.CampaignError, match="unsupported baselines"):
        camp.load_config(gdn_campaign_toml(tmp_path, 'baselines = ["liger_rms"]'))
    fam = camp.pick_families(camp.load_config(gdn_campaign_toml(
        tmp_path, 'modes = ["F+B"]\nbaselines = ["fla_gdn"]\nvariants = ["default", "eagerbwd"]\nlengths = [1024, 32768]')))[0]
    cells = camp.select_cells(fam)
    assert sorted((c["variant"], c["length"], c["support"]) for c in cells if c["instance"] == "scan") == [
        ("default", 1024, "runtime_probe_required"), ("default", 32768, "runtime_probe_required"),
        ("eagerbwd", 1024, "runtime_probe_required"), ("eagerbwd", 32768, "runtime_probe_required")]
    decode = camp.pick_families(camp.load_config(gdn_campaign_toml(tmp_path, 'phases = ["decode"]\nbaselines = ["vllm_gdn"]\nconcurrencies = [1, 8]')))[0]
    assert sorted((c["baseline"], c["concurrency"]) for c in camp.select_cells(decode) if c["support"] != "not_applicable") == [("vllm_gdn", 1), ("vllm_gdn", 8)]


@pytest.mark.skipif(repo_src() is None, reason="invariant_kernel is not importable")
def test_gdn_dry_run_summarises_cells_and_declarations(monkeypatch, tmp_path):
    path, host, calls = gdn_world(monkeypatch, tmp_path)
    lines = []
    assert camp.campaign_main(moe_args(path, dry_run=True), host=host, stdout=lines.append) == 0
    text = "\n".join(lines)
    assert calls == [] and not (tmp_path / "manifests").exists() and not (tmp_path / "runs").exists()      # dry run writes nothing, executes nothing
    n_run = sum(c["support"] != "not_applicable" for c in coverage_module.required_cells("gdn", "qwen35"))
    n_pref = len(PREFILL_LENGTHS)
    n_conc = len(CONCURRENCIES)
    assert f"manifests qwen35_gdn: 0 unchanged, {n_run + 6} missing" in text
    for tally in (f"F_inference/prefill/default/fla_gdn={n_pref}", f"F_inference/prefill/default/flash_qla_gdn={n_pref}",
                  f"F_inference/decode/default/fla_gdn={n_conc}", f"F_inference/decode/default/vllm_gdn={n_conc}",
                  f"F_training/prefill/pool/fla_gdn={n_pref}",
                  f"B/prefill/eagerbwd/fla_gdn={n_pref}", f"B/prefill/default/flash_qla_gdn={n_pref}",
                  f"F+B/prefill/default/fla_gdn={n_pref}", f"F+B/prefill/default/flash_qla_gdn={n_pref}"):
        assert tally in text
    assert "not_applicable (declared, counted as covered, never run): 6" in text and "reuse: 5" in text and "no_baseline: 1" in text
    assert "plan controls: 6 total" in text and f"plan cells: {n_run} total, {{'run': {n_run}}}" in text


@pytest.mark.skipif(repo_src() is None, reason="invariant_kernel is not importable")
def test_gdn_campaign_runs_controls_first_sets_fla_env_and_reports(monkeypatch, tmp_path):
    path, host, calls = gdn_world(monkeypatch, tmp_path, family_extra='modes = ["F_inference", "B"]\nlengths = [1024, 65536]\n'
                                  'concurrencies = [1, 8]\nvariants = ["default", "eagerbwd"]')
    lines = []
    assert camp.campaign_main(moe_args(path), host=host, stdout=lines.append) == 0
    names = [c["name"] for c in calls]
    assert all(n.startswith("ctl-") for n in names[:4]) and "ctl-aa-qwen35-gdn-scan-finf-decode-1-self" in names
    assert f"{tmp_path}/fla-source" in calls[0]["env"]["PYTHONPATH"]
    assert re.search(r"cache/tilelang-gpu\d$", calls[0]["env"]["TILELANG_CACHE_DIR"])
    cell_names = {n for n in names if n.startswith("qwen35-gdn-")}
    assert {"qwen35-gdn-scan-finf-prefill-1024-fla", "qwen35-gdn-scan-finf-prefill-1024-flashqla",
            "qwen35-gdn-scan-b-prefill-65536-eagerbwd-fla", "qwen35-gdn-scan-finf-decode-8-vllm",
            "qwen35-gdn-scan-finf-decode-8-fla", "qwen35-gdn-scan-b-prefill-1024-flabwd-fla",
            "qwen35-gdn-scan-b-prefill-1024-flabwd-flashqla"} <= cell_names
    assert not any(n.endswith("-na") for n in names)                                  # declarations are never run
    report = (tmp_path / "results/report.md").read_text()
    assert "## Not applicable (declared; counted as covered, never run)" in report and "qwen35-gdn-conv-finf-prefill-all-na" in report
    assert "qwen35-gdn-resync-finf-decode-all-na" in report and "reuse: the candidate's conv" in report
    assert "flash-linear-attention 0.5.2 (git ebf3a0cf)" in report and "vLLM Triton `fused_sigmoid_gating_delta_rule_update`" in report
    assert "QwenLM/FlashQLA 0.1.3+a14dbf3 (git a14dbf34), tilelang 0.1.15" in report
    from tools.kernel_benchmark.gdn import GDN_BWD_NOTE
    assert GDN_BWD_NOTE in report and "baseline `vllm_gdn`" in report and "baseline `flash_qla_gdn`" in report
    assert report.count(GDN_BWD_NOTE) == 1        # emitted for fla_gdn only, never flash_qla_gdn
    assert "complete: True" in report
    n = len(calls)
    camp.campaign_main(moe_args(path), host=host, stdout=lambda l: None)
    assert len(calls) == n                                                              # resumable: nothing reruns
    # the worker records the FLA + FlashQLA package versions and loads both checkouts' modules into the same-bytes check
    src = (Path(__file__).resolve().parents[2] / "tools/kernel_benchmark/worker.py").read_text()
    roots_line = next(l for l in src.splitlines() if l.strip().startswith("roots = {"))
    assert '"flash-linear-attention"' in src and '"flash-qla"' in src and '"fla"' in roots_line and '"flash_qla"' in roots_line


def test_candidate_abi_matches_the_gdn_adapter():
    import inspect
    if repo_src() is None:
        pytest.skip("invariant_kernel is not importable")
    P = "invariant_kernel.kernels.gdn."
    sync = pytest.importorskip(P + "chunk_synced")
    assert list(inspect.signature(sync.native_matched_prep).parameters) == ["k_raw", "a", "b", "A_log", "dt_bias"]
    assert list(inspect.signature(sync.chunk_boundary_states).parameters) == [
        "q", "k", "v", "g", "beta", "cu_seqlens", "chunk_size", "initial_state", "output_final_state", "lens", "cu_fla"]
    assert list(inspect.signature(pytest.importorskip(P + "fused_split").fused_split_qkvab).parameters) == ["y", "kd", "vd", "a", "b"]
    assert list(inspect.signature(pytest.importorskip(P + "fused_split_append").split_append).parameters)[:9] == [
        "y", "a", "b", "rows", "pos", "k_buf", "v_buf", "a_buf", "b_buf"]
    ops = pytest.importorskip(P + "ops")
    assert list(inspect.signature(ops.gdn_native_core_kernel).parameters) == [
        "q", "k", "v", "a", "b", "A_log", "dt_bias", "ssm_state", "state_indices", "cu_seqlens", "output"]
    assert list(inspect.signature(ops._GdnNativeChunkSyncedAutograd.forward).parameters) == [
        "ctx", "q", "k", "v", "a", "b", "A_log", "dt_bias", "cu_seqlens", "chunk_size"]
    assert list(inspect.signature(ops._GdnNativeCoreAutograd.backward).parameters) == ["ctx", "do"]
    assert list(inspect.signature(sync.prefill_state_mode).parameters)[:1] == ["state_mode"]
    fla = Path(gdn_mod.GDN_FLA_SOURCE_DEFAULT)
    if (fla / "fla/ops/gated_delta_rule/chunk.py").is_file():                      # the pinned FLA checkout, when present on this host
        text = (fla / "fla/ops/gated_delta_rule/chunk.py").read_text()
        for needle in ("use_gate_in_kernel", "use_beta_sigmoid_in_kernel", "state_v_first", "class ChunkGatedDeltaRuleFunction",
                       "def chunk_gated_delta_rule("):
            assert needle in text
        sig = re.search(r"class ChunkGatedDeltaRuleFunction.*?def forward\(\s*ctx,(.*?)\):", text, re.S).group(1)
        assert [x.split(":")[0].strip() for x in sig.split(",") if x.strip()] == [
            "q", "k", "v", "g", "beta", "scale", "initial_state", "output_final_state", "state_v_first", "cu_seqlens", "cu_seqlens_cpu",
            "use_qk_l2norm_in_kernel", "use_gate_in_kernel", "A_log", "dt_bias", "use_beta_sigmoid_in_kernel", "allow_neg_eigval", "cp_context",
            "chunk_size"]


# --------------------------------------------------------------------------- peak memory, adaptive rounds, shared pool, dual-gate

def test_prepared_memory_footprint_deduplicates_views_rotations_workspaces_and_b_saved_state():
    import types
    import torch
    from tools.kernel_benchmark.adapters import Prepared, prepared_memory_footprint
    from tools.kernel_benchmark.rms_norm import _Ctx, bind_qwen35

    # 1. Views sharing storage + multi-copy rotation + shared workspace exclusion
    ws = torch.empty(65536, dtype=torch.uint8)
    copies_in = []
    runs = []
    for _ in range(3):
        backing = torch.zeros((16, 64), dtype=torch.bfloat16)  # 2048 B
        v_left = backing[:, :32]
        v_right = backing[:, 32:]
        w = torch.ones((64,), dtype=torch.float32)             # 256 B
        copies_in.append({"x": v_left, "x2": v_right, "weight": w})

        def make_run(a, b, weight, workspace):
            return lambda: (a + b + weight[:32].to(torch.bfloat16) + workspace[0].to(torch.bfloat16),)

        runs.append(make_run(v_left, v_right, w, ws))

    p = Prepared(
        runs[0],
        copies_in[0],
        copies_in[0]["x"],
        {},
        "src.py",
        "d",
        runs=runs,
        mutable_inputs=[d["x"] for d in copies_in],
        all_inputs=copies_in,
        workspaces=ws,
    )
    foot = prepared_memory_footprint(p)
    assert p.single_input_bytes == foot["single_input_bytes"] == 2048 + 256
    assert p.saved_state_bytes == 0
    assert foot["prepared_tensors_bytes"] == 3 * (2048 + 256)  # 65536 B workspace excluded

    # 2. B-mode _Ctx.saved_tensors deduplicates saved inputs against single_input_bytes (explicit saved_state, no closure scraping)
    x0 = torch.randn((8, 32), dtype=torch.bfloat16)   # 512 B
    dy0 = torch.randn((8, 32), dtype=torch.bfloat16)  # 512 B
    rstd0 = torch.ones((8,), dtype=torch.float32)     # 32 B (forward-saved intermediate)
    hidden_closure_buf = torch.ones((128,), dtype=torch.float32)  # must NOT be scraped from closure
    ctx0 = _Ctx()
    ctx0.save_for_backward(x0, rstd0)
    b_run = (lambda c, h: (lambda: (c.saved_tensors[0] * dy0 + h[0].to(torch.bfloat16),)))(ctx0, hidden_closure_buf)
    pb = Prepared(
        b_run, {"x": x0, "dy": dy0}, dy0, {}, "src.py", "d",
        runs=[b_run], mutable_inputs=[dy0], all_inputs=[{"x": x0, "dy": dy0}], saved_state=ctx0,
    )
    assert pb.single_input_bytes == 1024
    assert pb.saved_state_bytes == 32
    assert prepared_memory_footprint(pb)["prepared_tensors_bytes"] == 1024 + 32

    # 3. B-mode Liger RMS adapter drops unused forward output Y and exposes saved_state_bytes (RSTD + wire W)
    def fake_liger_fwd(X, W, eps, offset, casting_mode, row_mode):
        y = torch.zeros_like(X)
        rstd = torch.ones((X.shape[0],), dtype=torch.float32)
        return y, X, rstd, 256, 4, casting_mode

    def fake_liger_bwd(dY, X, W, RSTD, offset, casting_mode, BLOCK_SIZE, num_warps, in_place, row_mode):
        return torch.zeros_like(X), torch.zeros_like(W)

    liger_mod = types.SimpleNamespace(rms_norm_forward=fake_liger_fwd, rms_norm_backward=fake_liger_bwd)
    lx = torch.randn((16, 64), dtype=torch.bfloat16)   # 2048 B
    lw = torch.randn((64,), dtype=torch.float32)       # 256 B
    ldy = torch.randn((16, 64), dtype=torch.bfloat16)  # 2048 B
    lrun = bind_qwen35("liger_rms", "B", [liger_mod], {"x": lx, "weight": lw, "dy": ldy}, {})
    pl = Prepared(lrun, {"x": lx, "weight": lw, "dy": ldy}, ldy, {}, "src.py", "d", runs=[lrun], mutable_inputs=[ldy])
    assert pl.single_input_bytes == 2048 + 256 + 2048
    assert pl.saved_state_bytes == 16 * 4  # RSTD [16] FP32 only; forward output Y [16, 64] was dropped

    # 4. B-mode autograd grad_fn introspection (SDPA via explicit saved_state)
    q = torch.randn((1, 4, 16, 32), dtype=torch.float32, requires_grad=True)
    k = torch.randn((1, 4, 16, 32), dtype=torch.float32, requires_grad=True)
    v = torch.randn((1, 4, 16, 32), dtype=torch.float32, requires_grad=True)
    do = torch.randn((1, 4, 16, 32), dtype=torch.float32)
    out0 = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
    sdpa_run = lambda: torch.autograd.grad(out0, (q, k, v), do, retain_graph=True)
    ps = Prepared(
        sdpa_run,
        {"q": q.detach(), "k": k.detach(), "v": v.detach(), "do": do},
        do,
        {},
        "src.py",
        "d",
        runs=[sdpa_run],
        mutable_inputs=[do],
        saved_state=out0,
    )
    assert ps.saved_state_bytes >= out0.numel() * out0.element_size()

    # 5. Mocked non-PyTorch CUDA tensor fallback on CPU
    class MockCudaTensor:
        def __init__(self, ptr, nbytes):
            self._ptr = ptr
            self.nbytes = nbytes
            self.device = "cuda:0"
            self.is_cuda = True

        def data_ptr(self):
            return self._ptr

    m_in = MockCudaTensor(0x1000, 4096)
    m_view = MockCudaTensor(0x1000, 4096)
    m_cpu = types.SimpleNamespace(data_ptr=lambda: 0x9000, nbytes=999, device="cpu", is_cuda=False)
    pm = Prepared(lambda: (m_in,), {"x": m_in, "view": m_view, "host": m_cpu}, m_in, {}, "src.py", "d")
    assert pm.single_input_bytes == 4096


def test_record_schema_validates_legacy_and_peak_memory_fields(tmp_path):
    m = manifest()
    legacy = receipt(m, "candidate", 0, tmp_path)
    assert validate_record(legacy)

    modern = receipt(m, "candidate", 0, tmp_path)
    modern["measurement"]["memory"].update(
        pre_prepare_allocated=1024,
        post_warmup_allocated=65536,
        prepared_tensors_bytes=32768,
        flush_buffer_bytes=16384,
        pre_call_allocated=65536,
        single_call_peak=81920,
        single_input_bytes=8192,
        output_bytes=4096,
        saved_state_bytes=2048,
        persistent_workspace_bytes=15360,
        call_peak_delta_bytes=16384,
        transient_bytes=12288,
        active_peak_bytes=18432,
        working_set_peak_bytes=41984,
    )
    assert validate_record(modern)

    bad = json.loads(json.dumps(modern))
    bad["measurement"]["memory"]["active_peak_bytes"] = -1
    with pytest.raises(ValueError):
        validate_record(bad)


def test_measure_single_call_peak_memory_and_round0_profiler_gate_on_cpu(monkeypatch, tmp_path):
    import contextlib
    import sys
    import types
    from tools.kernel_benchmark.adapters import Prepared
    from tools.kernel_benchmark.measurement import measure

    class FakeAlloc:
        def __init__(self, initial=1000):
            self.current = initial
            self.peak = initial
            self.reserved = 262144
            self._next_ptr = 0x10000

        def alloc(self, nbytes):
            ptr = self._next_ptr
            self._next_ptr += max(256, nbytes)
            self.current += nbytes
            if self.current > self.peak:
                self.peak = self.current
            return ptr

        def free(self, nbytes):
            self.current = max(0, self.current - nbytes)

        def reset_peak(self):
            self.peak = self.current

    alloc = FakeAlloc(initial=1000)
    events_log = []

    class FakeCudaBuf:
        def __init__(self, nbytes, val=1.0):
            self.nbytes = nbytes
            self.val = val
            self.device = "cuda:0"
            self.is_cuda = True
            self._ptr = alloc.alloc(nbytes)
            self._freed = False

        def data_ptr(self):
            return self._ptr

        def numel(self):
            return self.nbytes // 2

        def element_size(self):
            return 2

        def reshape(self, *_):
            return self

        def __getitem__(self, _):
            return self

        def add_(self, v):
            self.val += v
            return self

        def copy_(self, other):
            self.val = other.val if isinstance(other, FakeCudaBuf) else float(other)
            return self

        def clone(self):
            return FakeCudaBuf(self.nbytes, self.val)

        def detach(self):
            return self

        def contiguous(self):
            return self

        def __del__(self):
            if not getattr(self, "_freed", True):
                self._freed = True
                alloc.free(self.nbytes)

    class FakeGraph:
        def __init__(self):
            self.fns = []
            self._capturing = False

        def replay(self):
            events_log.append("graph_replay")
            for fn in self.fns:
                fn()

    active_graph = [None]
    profiler_calls = [0]

    class FakeGraphCtx:
        def __init__(self, g, stream=None):
            self.g = g

        def __enter__(self):
            events_log.append("graph_capture_enter")
            active_graph[0] = self.g
            return self.g

        def __exit__(self, *exc):
            active_graph[0] = None
            events_log.append("graph_capture_exit")

    class FakeEvent:
        def __init__(self, enable_timing=False):
            pass

        def record(self, stream=None):
            pass

        def synchronize(self):
            pass

        def elapsed_time(self, other):
            # full graph has K bodies -> return 5.0 ms; control has empty bodies -> 1.0 ms
            return 5.0

    class FakeProfiler:
        def __init__(self, activities=None):
            profiler_calls[0] += 1

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def events(self):
            return [types.SimpleNamespace(name="fake_sm100_kernel", device_type=types.SimpleNamespace(name="CUDA"))]

    fake_cuda = types.SimpleNamespace(
        current_device=lambda: 0,
        get_device_properties=lambda _: types.SimpleNamespace(l2_cache_size=4096),
        Stream=lambda: types.SimpleNamespace(wait_stream=lambda _s: None),
        current_stream=lambda: types.SimpleNamespace(wait_stream=lambda _s: None),
        stream=lambda _s: contextlib.nullcontext(),
        synchronize=lambda: None,
        memory_allocated=lambda: alloc.current,
        max_memory_allocated=lambda: alloc.peak,
        memory_reserved=lambda: alloc.reserved,
        reset_peak_memory_stats=alloc.reset_peak,
        CUDAGraph=FakeGraph,
        graph=FakeGraphCtx,
        Event=FakeEvent,
    )
    fake_torch = types.ModuleType("torch")
    fake_torch.float32 = "float32"
    fake_torch.cuda = fake_cuda
    fake_torch.inference_mode = lambda *a, **k: contextlib.nullcontext()
    fake_torch.randn = lambda shape, device=None, dtype=None: FakeCudaBuf(int(shape[0]) * 4)
    fake_torch.zeros = lambda shape, device=None, dtype=None: FakeCudaBuf(max(4, (int(shape[0]) if shape else 1) * 4))
    fake_torch.sum = lambda buf, dim=0, out=None: out
    fake_torch.profiler = types.SimpleNamespace(
        profile=FakeProfiler,
        ProfilerActivity=types.SimpleNamespace(CPU="CPU", CUDA="CUDA"),
    )

    pre_prepare = alloc.current  # 1000
    in0 = FakeCudaBuf(4096)      # copy 0 input
    in1 = FakeCudaBuf(4096)      # copy 1 input (rotated)
    persistent_ws = FakeCudaBuf(16384)  # persistent workspace allocated during prepare (not in inputs)
    assert persistent_ws.nbytes == 16384

    reset_Scratch = []

    def reset0():
        events_log.append("reset0")
        # Transient spike during reset must NOT pollute single_call_peak!
        tmp = FakeCudaBuf(32768)
        del tmp

    def make_body(inp):
        def body():
            events_log.append("body")
            scratch = FakeCudaBuf(6144)   # transient workspace inside kernel
            out = FakeCudaBuf(2048, inp.val)  # output tensor
            if active_graph[0] is not None:
                active_graph[0].fns.append(lambda out=out, inp=inp: setattr(out, "val", inp.val))
            del scratch
            return (out,)
        return body

    r0, r1 = make_body(in0), make_body(in1)
    prepared = Prepared(
        r0,
        {"x": in0, "workspace": persistent_ws},
        in0,
        {},
        "src.py",
        "dig",
        runs=[r0, r1],
        mutable_inputs=[in0, in1],
        resets=[reset0, lambda: None],
        all_inputs=[{"x": in0}, {"x": in1}],
        workspaces=persistent_ws,
        saved_state_bytes=1024,
    )

    import tools.kernel_benchmark._metrics as qual_common
    monkeypatch.setattr(qual_common, "byte_metrics", lambda a, b: {"exact": a.val == b.val, "equal": 2048, "total": 2048})
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    # Give difference_samples positive samples by alternating full=6ms, control=2ms via replay_ms patch
    import tools.kernel_benchmark.measurement as meas_mod
    monkeypatch.setattr(meas_mod, "replay_ms", lambda _t, g, _s: 6.0 if g.fns else 2.0)

    cfg = {"cache_policy": "cold_l2", "flush_bytes": 8192, "warmup": 2, "samples": 3, "invocations_per_sample": 2}
    res_r0, outs = measure(prepared, cfg, pre_prepare_allocated=pre_prepare, collect_route=True)
    del outs

    # Single-call probe happened strictly BEFORE first graph_capture_enter!
    first_capture = events_log.index("graph_capture_enter")
    assert "reset0" in events_log[:first_capture] and events_log[:first_capture].count("body") == 3  # 2 warmup + 1 single probe

    mem = res_r0["memory"]
    assert mem["single_input_bytes"] == 4096
    assert mem["prepared_tensors_bytes"] == 8192
    assert mem["flush_buffer_bytes"] == 8192 + 4
    assert mem["persistent_workspace_bytes"] == 16384
    assert mem["output_bytes"] == 2048
    assert mem["call_peak_delta_bytes"] == 6144 + 2048  # reset0's 32768 spike was excluded!
    assert mem["transient_bytes"] == 6144
    assert mem["saved_state_bytes"] == 1024
    assert mem["active_peak_bytes"] == 1024 + 6144 + 2048
    assert mem["working_set_peak_bytes"] == 4096 + 16384 + (1024 + 6144 + 2048)
    assert res_r0["kernel_names"] == ["fake_sm100_kernel"] and profiler_calls[0] == 1

    # Round > 0 (`collect_route=False`): skips profiler entirely and emits schema-valid placeholder
    res_r1, outs1 = measure(prepared, cfg, pre_prepare_allocated=pre_prepare, collect_route=False)
    del outs1
    assert profiler_calls[0] == 1
    assert res_r1["kernel_names"] == ["(verified_in_round_0)"]
    rec = receipt(manifest(), "candidate", 1, tmp_path)
    rec["measurement"] = {**rec["measurement"], "kernel_names": res_r1["kernel_names"], "memory": res_r1["memory"]}
    assert validate_record(rec)

    # Folded Round-0 inline calibration (`invocations_per_sample="auto"`): resolves integer k inline & preserves peak memory.
    cfg_auto = {**cfg, "invocations_per_sample": "auto", "target_sample_ms": 10.0}
    res_auto, outs_auto = measure(prepared, cfg_auto, pre_prepare_allocated=pre_prepare, collect_route=True)
    del outs_auto
    assert isinstance(res_auto["invocations_per_sample"], int) and res_auto["invocations_per_sample"] >= 1
    assert "calibration_pilot" in res_auto
    assert res_auto["calibration_pilot"]["invocations_per_sample"] == res_auto["invocations_per_sample"]
    assert res_auto["memory"]["call_peak_delta_bytes"] == 6144 + 2048


def test_runner_memory_aggregation_zero_guards_and_adaptive_fast_rounds(tmp_path):
    from tools.kernel_benchmark.coverage import scan_runs
    from tools.kernel_benchmark.runner import memory_summary

    # Zero-denominator guards
    both_zero = memory_summary([
        ({"active_peak_bytes": 0, "working_set_peak_bytes": 0}, {"active_peak_bytes": 0, "working_set_peak_bytes": 0})
    ])
    assert both_zero["active_peak_ratio"] == 1.0 and both_zero["working_set_ratio"] == 1.0

    base_zero = memory_summary([
        ({"active_peak_bytes": 4096, "working_set_peak_bytes": 8192}, {"active_peak_bytes": 0, "working_set_peak_bytes": 0})
    ])
    assert base_zero["active_peak_ratio"] is None and base_zero["working_set_ratio"] is None
    assert base_zero["active_peak_delta_bytes"] == 4096
    write_json(tmp_path / "zero.json", base_zero)  # allow_nan=False succeeds

    # Legacy receipts return None -> omitted from report
    assert memory_summary([({"pre_capture_allocated": 0}, {"pre_capture_allocated": 0})]) is None

    def make_adaptive_exec(m, calls, *, cand_ms, base_ms, cand_mem=None, base_mem=None):
        def ex(command, log, timeout, env=None):
            output = Path(command[command.index("--output") + 1])
            if "--compare" in command:
                calls.append(("compare",))
                write_json(output, {"passed": True, "checks": [{
                    "passed": True, "finite": True, "count": 1024 * 2048, "mae": 0.0, "cosine": 1.0,
                    "thresholds": m["fidelity"]}]})
                return {"returncode": 0, "timed_out": False}
            arm = command[command.index("--arm") + 1]
            i = int(command[command.index("--round") + 1])
            calls.append((i, arm))
            mk = json.loads(Path(command[command.index("--manifest") + 1]).read_text())
            r = receipt(mk, arm, i, tmp_path)
            r["measurement"]["samples_ms"] = list(cand_ms[i] if arm == "candidate" else base_ms[i])
            if cand_mem is not None and base_mem is not None:
                val_mem = cand_mem[i] if arm == "candidate" else base_mem[i]
                r["measurement"]["memory"].update(
                    active_peak_bytes=val_mem,
                    transient_bytes=val_mem // 2,
                    working_set_peak_bytes=val_mem * 2,
                    persistent_workspace_bytes=1024,
                )
            write_json(output, r)
            return {"returncode": 0, "timed_out": False}
        return ex

    # 1. Clear fast win (ratio ~ 0.80 < 0.97) with clean CV/drift -> early stops at 3 rounds, manifest untouched
    m1, calls1 = manifest(), []
    rep1 = run(
        m1,
        tmp_path / "runs/fast_win",
        executor=make_adaptive_exec(
            m1, calls1,
            cand_ms=[[0.80, 0.80, 0.80]] * 4,
            base_ms=[[1.00, 1.00, 1.00]] * 4,
            cand_mem=[2 * 1024 * 1024] * 4,
            base_mem=[4 * 1024 * 1024] * 4,
        ),
        adaptive_rounds=3,
    )
    assert rep1["status"] == "diagnostic_complete" and rep1["early_stopped_rounds"] == 3
    assert rep1["ratio"]["process_pairs"] == 3 and [c for c in calls1 if c != ("compare",)] == process_schedule(3)
    assert json.loads((tmp_path / "runs/fast_win/manifest.json").read_text())["measurement"]["rounds"] == 4
    assert rep1["memory"]["candidate_active_peak_bytes"] == 2 * 1024 * 1024
    assert rep1["memory"]["baseline_active_peak_bytes"] == 4 * 1024 * 1024
    assert rep1["memory"]["active_peak_ratio"] == pytest.approx(0.5)
    assert rep1["memory"]["active_peak_delta_bytes"] == -2 * 1024 * 1024
    assert camp.classify(tmp_path / "runs/fast_win", {"manifest": m1}, {"live_window_s": 60}, 0)["kind"] == "complete"
    assert camp.classify(tmp_path / "runs/fast_win", None, {"live_window_s": 60}, 0)["kind"] == "stale"
    assert len(scan_runs(tmp_path / "runs")) == 1

    # 2. Close ratio inside [0.97, 1.03] (1.01) -> runs full 4 rounds
    m2, calls2 = manifest(), []
    rep2 = run(
        m2,
        tmp_path / "runs_close/cell",
        executor=make_adaptive_exec(m2, calls2, cand_ms=[[1.01, 1.01, 1.01]] * 4, base_ms=[[1.00, 1.00, 1.00]] * 4),
        adaptive_rounds=3,
    )
    assert "early_stopped_rounds" not in rep2 and rep2["ratio"]["process_pairs"] == 4

    # 3. Outside band (0.80) but high sample CV -> retest_reasons non-empty -> runs full 4 rounds
    m3, calls3 = manifest(), []
    rep3 = run(
        m3,
        tmp_path / "runs_noisy/cell",
        executor=make_adaptive_exec(m3, calls3, cand_ms=[[0.50, 0.80, 1.20]] * 4, base_ms=[[1.00, 1.00, 1.00]] * 4),
        adaptive_rounds=3,
    )
    assert "early_stopped_rounds" not in rep3 and rep3["ratio"]["process_pairs"] == 4

    # 4. Control cell (`control = "aa"`) -> NEVER early stops even when ratio=0.50 < 0.97
    m4 = manifest()
    m4["control"] = "aa"
    m4["arms"]["baseline"] = dict(m4["arms"]["candidate"])
    calls4 = []
    rep4 = run(
        m4,
        tmp_path / "runs_ctl/cell",
        executor=make_adaptive_exec(m4, calls4, cand_ms=[[0.50, 0.50, 0.50]] * 4, base_ms=[[1.00, 1.00, 1.00]] * 4),
        adaptive_rounds=3,
    )
    assert "early_stopped_rounds" not in rep4 and rep4["ratio"]["process_pairs"] == 4


def test_render_report_memory_columns_and_dual_gate_acceptance_summary(tmp_path):
    toml = campaign_toml(tmp_path)
    toml.write_text(toml.read_text().replace("lengths = [1024, 2048]", "lengths = [1024, 2048, 4096]"))
    cfg = camp.load_config(toml)
    fam = camp.pick_families(cfg)[0]
    cells = camp.select_cells(fam)
    runs_dir = Path(fam["runs_dir"])

    mib = 1024 * 1024
    # Cell 0 (1024): cand=4.20us vs base=4.00us -> ratio=1.05 (>1.015), delta=+0.20us (<=0.30us launch guard -> lat PASS!)
    #                mem: base=1 MiB (<4 MiB), cand=3 MiB (ratio=3.0, delta=+2 MiB <= +4 MiB -> mem PASS!) -> dual PASS!
    # Cell 1 (2048): cand=10.00us vs base=10.00us -> ratio=1.00 (lat PASS!)
    #                mem: base=10 MiB (>=4 MiB), cand=12 MiB (ratio=1.20 > 1.015 -> mem FAIL!) -> dual FAIL!
    # Cell 2 (4096): cand=20.00us vs base=10.00us -> ratio=2.00, delta=+10us (lat FAIL!)
    #                mem: base=10 MiB, cand=9 MiB (ratio=0.90 <= 1.00 -> mem strict & PASS!) -> dual FAIL!
    specs = [
        (1.05, [1.04, 1.06], "candidate_slower", [0.0042] * 4, [0.0040] * 4, 3 * mib, 1 * mib, 3.0),
        (1.00, [0.99, 1.01], "unresolved", [0.0100] * 4, [0.0100] * 4, 12 * mib, 10 * mib, 1.2),
        (2.00, [1.95, 2.05], "candidate_slower", [0.0200] * 4, [0.0100] * 4, 9 * mib, 10 * mib, 0.9),
    ]
    for cell, (rval, ci, res, cms, bms, cmem, bmem, mrat) in zip(cells, specs):
        m = qwen_manifest(length=cell["length"])
        rd = runs_dir / cell["cell_id"]
        write_json(rd / "manifest.json", m)
        write_json(rd / "report.json", {
            "manifest_sha256": digest(m),
            "status": "diagnostic_complete",
            "validation": "full_output_round0",
            "failures": [],
            "pairs": [{"fidelity": {"checks": [{"mae": 0.0, "cosine": 1.0, "max_abs": 0.0}]}}],
            "ratio": {
                "candidate_over_baseline": rval,
                "confidence_95": ci,
                "resolution": res,
                "process_pairs": 4,
                "candidate_process_medians_ms": cms,
                "baseline_process_medians_ms": bms,
            },
            "memory": {
                "candidate_active_peak_bytes": cmem,
                "baseline_active_peak_bytes": bmem,
                "active_peak_ratio": mrat,
                "active_peak_delta_bytes": cmem - bmem,
            },
        })

    report = camp.render_report(cfg, fam)
    assert "| 3.00 | 1.00 | 3.0000 |" in report
    assert "| 12.00 | 10.00 | 1.2000 |" in report
    assert "| 9.00 | 10.00 | 0.9000 |" in report
    assert "- non-inferiority (<= 1.015 band: ratio < 1.015 or 95% CI lo <= 1.015): 1/3 (33.33%)" in report
    assert "- strict non-slower (<= 1.00: ratio <= 1.00 or 95% CI lo <= 1.00): 1/3 (33.33%)" in report
    assert "- latency acceptable (ratio <= 1.015 or 95% CI lo <= 1.015 or delta <= +0.30 us): 2/3 (66.67%)" in report
    assert "- peak memory acceptable (ratio <= 1.015 or (base < 4 MiB and delta <= +4 MiB)): 2/3 (66.67%); strict (<= 1.00): 1/3 (33.33%)" in report
    assert "- dual-gate acceptable (latency acceptable and peak memory acceptable): 1/3 (33.33%)" in report


def test_campaign_fast_adaptive_flags_and_shared_multi_family_gpu_pool(monkeypatch, tmp_path):
    # Two full-tier families sharing a 2-GPU pool, plus a tier="fast" family running via single-process fast-probe.
    toml = tmp_path / "multi.toml"
    py = sys.executable
    toml.write_text(f"""
[campaign]
name = "multi"
repo_root = "{tmp_path}"
cache_dir = "{tmp_path}/cache"
log_dir = "{tmp_path}/logs"
artifact_dir = "{tmp_path}/art"

[env.e]
python = "{py}"

[[family]]
name = "f_fast"
family = "rms_norm"
model = "qwen35"
candidate_env = "e"
tier = "fast"
phases = ["prefill"]
modes = ["F_inference"]
instances = ["hidden"]
lengths = [1024, 4096]
runs_dir = "{tmp_path}/runs_fast"
manifests_dir = "{tmp_path}/man_fast"
results_dir = "{tmp_path}/res_fast"
env_vars = {{FAM_TAG = "FAST"}}

[[family]]
name = "f_full_a"
family = "rms_norm"
model = "qwen35"
candidate_env = "e"
phases = ["prefill"]
modes = ["F_inference"]
instances = ["hidden"]
lengths = [1024]
runs_dir = "{tmp_path}/runs_full_a"
manifests_dir = "{tmp_path}/man_full_a"
results_dir = "{tmp_path}/res_full_a"
env_vars = {{FAM_TAG = "FULL_A"}}

[[family]]
name = "f_full"
family = "rms_norm"
model = "qwen35"
candidate_env = "e"
phases = ["prefill"]
modes = ["F_inference"]
instances = ["hidden"]
lengths = [2048, 8192]
runs_dir = "{tmp_path}/runs_full"
manifests_dir = "{tmp_path}/man_full"
results_dir = "{tmp_path}/res_full"
env_vars = {{FAM_TAG = "FULL"}}
""")
    cfg = camp.load_config(toml)
    calls, lock = [], threading.Lock()
    barrier = threading.Barrier(2, timeout=5.0)
    used_barrier = [False]

    def fake_sync(cfg_, fam_, host_, log, *, write, accept_changes=False):
        out = Path(fam_["manifests_dir"])
        out.mkdir(parents=True, exist_ok=True)
        manifests, entries = {}, []
        for c in camp.select_cells(fam_):
            manifests[c["cell_id"]] = qwen_manifest(length=c["length"])
            entries.append({"cell_id": c["cell_id"]})
        ctl_name = f"ctl-aa-{fam_['name']}"
        manifests[ctl_name] = qwen_manifest(control="aa")
        entries.append({"cell_id": ctl_name, "control": "aa"})
        for n, m in manifests.items():
            write_json(out / f"{n}.json", m)
        return ({n: out / f"{n}.json" for n in manifests}, {"cells": entries}, {"missing": [], "changed": [], "unchanged": len(entries)})

    def execute(cmd, log, timeout, env=None):
        if "fast-probe" in cmd:
            spec_path = Path(cmd[cmd.index("--spec") + 1])
            out_path = Path(cmd[cmd.index("--output") + 1])
            spec = json.loads(spec_path.read_text())
            with lock:
                calls.append({"cell": "fast-probe", "cmd": list(cmd), "tag": env.get("FAM_TAG"), "gpu": env["CUDA_VISIBLE_DEVICES"]})
            Path(log).write_text("ok\n")
            runs_dir = Path(spec["runs_dir"])
            for entry in spec["cells"]:
                cid = entry["cell_id"]
                m = json.loads(Path(entry["manifest_path"]).read_text())
                m["measurement"]["invocations_per_sample"] = 4
                cdir = runs_dir / cid
                cdir.mkdir(parents=True, exist_ok=True)
                write_json(cdir / "manifest.json", m)
                write_json(cdir / "report.json", {
                    "manifest_sha256": digest(m),
                    "status": "diagnostic_complete",
                    "execution_mode": "fast_l0_single_process",
                    "capped_rounds": 3,
                    "validation": "full_output_round0",
                    "failures": [],
                    "pairs": [{"fidelity": {"checks": [{"mae": 0.0, "cosine": 1.0, "max_abs": 0.0}]}}],
                    "ratio": {
                        "candidate_over_baseline": 0.95,
                        "confidence_95": [0.94, 0.96],
                        "resolution": "candidate_faster",
                        "process_pairs": 3,
                        "candidate_process_medians_ms": [0.004] * 3,
                        "baseline_process_medians_ms": [0.0042] * 3,
                    },
                })
            write_json(out_path, {
                "schema_version": 1, "family": spec["family"], "passed": True,
                "total_cells": len(spec["cells"]), "done_cells": len(spec["cells"]), "failed_cells": 0,
            })
            return {"returncode": 0, "timed_out": False}
        out = Path(cmd[cmd.index("--output") + 1])
        cell = out.name
        with lock:
            calls.append({"cell": cell, "cmd": list(cmd), "tag": env.get("FAM_TAG"), "gpu": env["CUDA_VISIBLE_DEVICES"]})
        Path(log).write_text("ok\n")
        m = json.loads(Path(cmd[cmd.index("--manifest") + 1]).read_text())
        m["measurement"]["invocations_per_sample"] = 3
        out.mkdir(parents=True, exist_ok=True)
        write_json(out / "manifest.json", m)
        is_ctl = m.get("control", "none") != "none"
        write_json(out / "report.json", {
            "manifest_sha256": digest(m),
            "status": "diagnostic_complete",
            "validation": "full_output_round0",
            "failures": [],
            "pairs": [{"fidelity": {"checks": [{"mae": 0.0, "cosine": 1.0, "max_abs": 0.0}]}}],
            "ratio": {
                "candidate_over_baseline": 1.0 if is_ctl else 0.95,
                "confidence_95": [0.99, 1.01] if is_ctl else [0.94, 0.96],
                "resolution": "unresolved" if is_ctl else "candidate_faster",
                "process_pairs": 4 if is_ctl else 3,
                "candidate_process_medians_ms": [0.004] * (4 if is_ctl else 3),
                "baseline_process_medians_ms": [0.0042] * (4 if is_ctl else 3),
            },
        })
        # Prove both GPUs concurrently execute controls across the two full families with zero inter-family barrier!
        if cell.startswith("ctl-aa-"):
            try:
                barrier.wait()
                used_barrier[0] = True
            except threading.BrokenBarrierError:
                pass
            if env.get("FAM_TAG") == "FULL_A":
                import time as _time
                _time.sleep(0.02)
        return {"returncode": 0, "timed_out": False}

    monkeypatch.setattr(camp, "sync_manifests", fake_sync)
    monkeypatch.setattr(camp, "check_envs", lambda *a, **k: None)
    host = camp.Host(execute=execute, smi=lambda: {0: [], 1: []}, sleep=lambda s: None, now=lambda: 1_800_000_000.0,
                     revision=lambda repo: "rev", run_command=lambda *a, **k: (0, ""), environ={})
    args = argparse.Namespace(config=str(toml), family=None, gpus=None, dry_run=False, controls_only=False,
                              report_only=False, report_output=None, accept_pin_changes=False)
    lines = []
    code = camp.campaign_main(args, host=host, stdout=lines.append)
    assert code == 0 and used_barrier[0] is True
    assert (tmp_path / "res_fast/report.md").is_file()
    assert (tmp_path / "res_full_a/report.md").is_file() and (tmp_path / "res_full/report.md").is_file()

    # tier="fast" ran as a single fast-probe subprocess (no separate control subprocess storm)
    fast_calls = [c for c in calls if c["tag"] == "FAST"]
    assert len(fast_calls) == 1 and fast_calls[0]["cell"] == "fast-probe"

    by_cell = {c["cell"]: c for c in calls if c["cell"] != "fast-probe"}
    assert "--adaptive-rounds" not in by_cell["ctl-aa-f_full"]["cmd"]
    assert "--adaptive-rounds" not in by_cell["qwen35-rms-hidden-finf-prefill-8192"]["cmd"]
    assert by_cell["qwen35-rms-hidden-finf-prefill-8192"]["tag"] == "FULL"

    # Global LPT ordering across unlocked full families: 8192 (cost 8192^2) starts before 1024 (cost 1024^2)
    cell_order = [c["cell"] for c in calls if c["cell"] != "fast-probe" and not c["cell"].startswith("ctl-")]
    assert cell_order.index("qwen35-rms-hidden-finf-prefill-8192") < cell_order.index("qwen35-rms-hidden-finf-prefill-1024")


def test_shared_pool_control_failure_isolation_precheck_gating_and_cli_overrides(monkeypatch, tmp_path):
    toml = tmp_path / "iso.toml"
    py = sys.executable
    toml.write_text(f"""
[campaign]
name = "iso"
repo_root = "{tmp_path}"
cache_dir = "{tmp_path}/cache"
log_dir = "{tmp_path}/logs"
artifact_dir = "{tmp_path}/art"

[env.e]
python = "{py}"

[[family]]
name = "f_bad_ctl"
family = "rms_norm"
model = "qwen35"
candidate_env = "e"
tier = "full"
phases = ["prefill"]
modes = ["F_inference"]
instances = ["hidden"]
lengths = [1024]
runs_dir = "{tmp_path}/runs_bad"
manifests_dir = "{tmp_path}/man_bad"
results_dir = "{tmp_path}/res_bad"

[[family]]
name = "f_moe"
family = "moe"
model = "qwen35"
candidate_env = "e"
tier = "full"
phases = ["prefill"]
modes = ["F_inference", "B"]
routings = ["uniform"]
baselines = ["sonic_moe"]
lengths = [1024]
prechecks = ["moe_vjp_bytecheck"]
runs_dir = "{tmp_path}/runs_moe"
manifests_dir = "{tmp_path}/man_moe"
results_dir = "{tmp_path}/res_moe"
""")
    calls, lock = [], threading.Lock()

    def fake_sync(cfg_, fam_, host_, log, *, write, accept_changes=False):
        out = Path(fam_["manifests_dir"])
        out.mkdir(parents=True, exist_ok=True)
        manifests, entries = {}, []
        for c in camp.select_cells(fam_):
            if c.get("support") == "not_applicable":
                continue
            manifests[c["cell_id"]] = qwen_manifest(length=c["length"])
            entries.append({"cell_id": c["cell_id"]})
        ctl_name = f"ctl-aa-{fam_['name']}"
        manifests[ctl_name] = qwen_manifest(control="aa")
        entries.append({"cell_id": ctl_name, "control": "aa"})
        for n, m in manifests.items():
            write_json(out / f"{n}.json", m)
        return ({n: out / f"{n}.json" for n in manifests}, {"cells": entries}, {"missing": [], "changed": [], "unchanged": len(entries)})

    def execute(cmd, log, timeout, env=None):
        out = Path(cmd[cmd.index("--output") + 1])
        name = out.name
        with lock:
            calls.append({"cell": name, "cmd": list(cmd)})
        Path(log).write_text("ok\n")
        if "moe_vjp_probe" in " ".join(cmd):
            out.mkdir(parents=True, exist_ok=True)
            write_json(out / "result.json", {"passed": False, "error": "byte mismatch"})
            return {"returncode": 1, "timed_out": False}
        m = json.loads(Path(cmd[cmd.index("--manifest") + 1]).read_text())
        m["measurement"]["invocations_per_sample"] = 3
        out.mkdir(parents=True, exist_ok=True)
        write_json(out / "manifest.json", m)
        bad_aa = name == "ctl-aa-f_bad_ctl"
        write_json(out / "report.json", {
            "manifest_sha256": digest(m),
            "status": "diagnostic_complete",
            "validation": "full_output_round0",
            "failures": [],
            "pairs": [{"fidelity": {"checks": [{"mae": 0.0, "cosine": 1.0, "max_abs": 0.0}]}}],
            "ratio": {
                "candidate_over_baseline": 1.2 if bad_aa else 1.0,
                "confidence_95": [1.1, 1.3] if bad_aa else [0.99, 1.01],
                "resolution": "candidate_slower" if bad_aa else "unresolved",
                "process_pairs": 4,
                "candidate_process_medians_ms": [0.004] * 4,
                "baseline_process_medians_ms": [0.004] * 4,
            },
        })
        return {"returncode": 0, "timed_out": False}

    monkeypatch.setattr(camp, "sync_manifests", fake_sync)
    monkeypatch.setattr(camp, "check_envs", lambda *a, **k: None)
    host = camp.Host(execute=execute, smi=lambda: {0: [], 1: []}, sleep=lambda s: None, now=lambda: 1_800_000_000.0,
                     revision=lambda repo: "rev", run_command=lambda *a, **k: (0, ""), environ={})
    args = argparse.Namespace(config=str(toml), family=None, gpus=None, dry_run=False, controls_only=False,
                              report_only=False, report_output=None, accept_pin_changes=False,
                              no_fast_adaptive=True, fast_adaptive_rounds=None)
    lines = []
    code = camp.campaign_main(args, host=host, stdout=lines.append)
    # Control failure (3) + precheck failure (4) -> max exit_code == 4
    assert code == 4
    ran = {c["cell"]: c for c in calls}
    # f_bad_ctl stopped at control gate: its matrix cell never ran and no report.md written
    assert "qwen35-rms-hidden-finf-prefill-1024" not in ran
    assert not (tmp_path / "res_bad/report.md").exists()
    # f_moe ran precheck (failed -> B mode gated out), ran F_inference cell (with --no-fast-adaptive respected), wrote report.md
    assert "precheck-moe_vjp_bytecheck" in ran
    assert "qwen35-moe-routed-finf-prefill-1024-uniform-sonic" in ran
    assert "qwen35-moe-routed-b-prefill-1024-uniform-sonic" not in ran
    assert "--adaptive-rounds" not in ran["qwen35-moe-routed-finf-prefill-1024-uniform-sonic"]["cmd"]
    assert (tmp_path / "res_moe/report.md").is_file()


def test_d11_d13_d15_cache_env_isolation_and_linear_gdn_mmap_digest_parity(monkeypatch, tmp_path):
    from tools.kernel_benchmark import gdn as gdn_kb, linear as linear_kb, worker as worker_kb
    from tools.kernel_benchmark.adapters import tensor_digest

    # 1. D13: per-GPU phase/AOT build dirs in Campaign.gpu_env and worker.py cache_environment
    dummy = object.__new__(camp.Campaign)
    dummy.cfg = {"campaign": {"repo_root": str(Path(__file__).resolve().parents[2])}}
    dummy.camp = {"cache_dir": "/tmp/kbench_test_cache"}
    dummy.host = camp.Host(environ={})
    env = dummy.gpu_env(gpu=5, fam={"name": "qwen35_attention"})
    for key in (
        "FLASHINFER_WORKSPACE_BASE",
        "XDG_CACHE_HOME",
        "TILELANG_CACHE_DIR",
        "TILELANG_TMP_DIR",
        "TVM_CACHE_DIR",
    ):
        assert "gpu5" in env[key]
    worker_src = Path(worker_kb.__file__).read_text()
    for key in (
        "FLASHINFER_WORKSPACE_BASE",
        "XDG_CACHE_HOME",
        "TILELANG_CACHE_DIR",
        "TILELANG_TMP_DIR",
        "TVM_CACHE_DIR",
    ):
        assert key in worker_src

    # 2. D11: RMSNorm prepare routes all models uniformly through prepare_rotated_host_inputs (zero model=="gemma4" warmup guard);
    #    qwen35.toml sets variants=["default"] on qwen35_gdn & qwen35_rms_norm
    adapters_src = (Path(__file__).resolve().parents[2] / "tools/kernel_benchmark/adapters.py").read_text()
    rms_src = (Path(__file__).resolve().parents[2] / "tools/kernel_benchmark/rms_norm.py").read_text()
    assert 'c.get("model") == "gemma4"' not in adapters_src
    assert "prepare_rotated_host_inputs" in rms_src
    q35_cfg = camp.load_config(BENCH_DIR / "campaigns" / "qwen35.toml")
    by_name = {f["name"]: f for f in q35_cfg["families"]}
    assert by_name["qwen35_gdn"].get("variants") == ["default"]
    assert by_name["qwen35_rms_norm"].get("variants") == ["default"]
    assert "variants" not in by_name["qwen35_moe_route"]

    # 3. D15: Unified _input_cache.py NVMe mmap=True cache preserves exact tensor_digest SHA-256 on linear.py & gdn.py
    lin_cache = tmp_path / "lin_cache"
    for mode in ("F_inference", "F_training", "F+B"):
        case = {"instance": "n8192k2048", "length": 16, "concurrency": 1, "mode": mode}
        monkeypatch.setenv("KBENCH_CELL_INPUT_CACHE_DIR", "0")
        uncached_dig = tensor_digest(linear_kb.make_linear_inputs(case, 42))
        monkeypatch.setenv("KBENCH_CELL_INPUT_CACHE_DIR", str(lin_cache))
        first_dig = tensor_digest(linear_kb.make_linear_inputs(case, 42))   # builds 0o444 .pt + .meta.json
        hit_dig = tensor_digest(linear_kb.make_linear_inputs(case, 42))     # mmap=True hit (zero per-round re-hash)
        assert uncached_dig == first_dig == hit_dig
    assert list(lin_cache.glob("*.pt")) and list(lin_cache.glob("*.meta.json"))
    # Corrupting .meta.json cleanly rebuilds and preserves exact digest
    for mp in lin_cache.glob("*.meta.json"):
        mp.chmod(0o644)
        mp.write_text('{"size": 1, "mtime_ns": 0}\n')
    assert tensor_digest(linear_kb.make_linear_inputs({"instance": "n8192k2048", "length": 16, "concurrency": 1, "mode": "F+B"}, 42)) == hit_dig

    gdn_cache = tmp_path / "gdn_cache"
    for phase, mode in (("prefill", "F_inference"), ("decode", "F_inference"), ("prefill", "B"), ("prefill", "F+B")):
        case = {"length": 16 if phase == "prefill" else 1, "concurrency": 1 if phase == "prefill" else 4, "mode": mode, "phase": phase}
        monkeypatch.setenv("KBENCH_CELL_INPUT_CACHE_DIR", "0")
        uncached_dig = tensor_digest(gdn_kb.make_gdn_inputs(case, 77))
        monkeypatch.setenv("KBENCH_CELL_INPUT_CACHE_DIR", str(gdn_cache))
        first_dig = tensor_digest(gdn_kb.make_gdn_inputs(case, 77))
        hit_dig = tensor_digest(gdn_kb.make_gdn_inputs(case, 77))
        assert uncached_dig == first_dig == hit_dig
    assert list(gdn_cache.glob("*.pt")) and list(gdn_cache.glob("*.meta.json"))


def test_campaign_load_config_kbench_root_env_and_cli_override(monkeypatch, tmp_path):
    from tools.kernel_benchmark.__main__ import build_parser

    toml_path = BENCH_DIR / "campaigns" / "gemma4.toml"
    monkeypatch.delenv("KBENCH_ROOT", raising=False)
    default_cfg = camp.load_config(toml_path)
    default_root = camp._resolve_kbench_root()
    assert default_cfg["campaign"]["runs_dir"] == f"{default_root}/gemma4/runs"
    assert default_cfg["campaign"]["cache_dir"] == f"{default_root}/gemma4/cache"
    assert default_cfg["env"]["liger"]["python"] == camp._resolve_default_env_python(
        f"{default_root}/rl_v32/bin/python", kbench_root=default_root, repo_root=camp.ROOT
    )

    env_root = tmp_path / "env_kbench"
    monkeypatch.setenv("KBENCH_ROOT", str(env_root))
    env_cfg = camp.load_config(toml_path)
    expected_env_py = camp._resolve_default_env_python(
        f"{env_root}/rl_v32/bin/python", kbench_root=str(env_root), repo_root=camp.ROOT
    )
    assert env_cfg["campaign"]["runs_dir"] == f"{env_root}/gemma4/runs"
    assert env_cfg["campaign"]["cache_dir"] == f"{env_root}/gemma4/cache"
    assert env_cfg["env"]["liger"]["python"] == expected_env_py
    assert env_cfg["env"]["vllm"]["python"] == expected_env_py
    assert env_cfg["families"][0]["runs_dir"].startswith(f"{env_root}/gemma4/runs/")

    cli_root = tmp_path / "cli_kbench"
    args = build_parser().parse_args(
        ["campaign", "--config", str(toml_path), "--kbench-root", str(cli_root)]
    )
    assert args.kbench_root == str(cli_root)
    cli_cfg = camp.load_config(toml_path, kbench_root=args.kbench_root)
    assert cli_cfg["campaign"]["runs_dir"] == f"{cli_root}/gemma4/runs"
    assert cli_cfg["env"]["liger"]["python"] == camp._resolve_default_env_python(
        f"{cli_root}/rl_v32/bin/python", kbench_root=str(cli_root), repo_root=camp.ROOT
    )
    assert cli_cfg["families"][0]["manifests_dir"].startswith(f"{cli_root}/gemma4/manifests/")

    # Verify automatic fallback to <repo_root>/.venv/bin/python when ${KBENCH_ROOT}/rl_v32/bin/python is absent.
    fake_repo = tmp_path / "fake_repo"
    fake_venv_py = fake_repo / ".venv" / "bin" / "python"
    fake_venv_py.parent.mkdir(parents=True)
    fake_venv_py.write_text("#!/bin/sh\n", encoding="utf-8")
    fake_venv_py.chmod(0o755)
    fallback_toml = tmp_path / "fallback.toml"
    fallback_toml.write_text(
        f'[campaign]\nrepo_root = "{fake_repo}"\n'
        + toml_path.read_text().split("[campaign]\n", 1)[1],
        encoding="utf-8",
    )
    fb_root = tmp_path / "missing_rl_v32_root"
    fb_cfg = camp.load_config(fallback_toml, kbench_root=str(fb_root))
    assert fb_cfg["env"]["liger"]["python"] == str(fake_venv_py)
    assert fb_cfg["env"]["vllm"]["python"] == str(fake_venv_py)
    # Isolated external baseline envs (e.g. sonicmoe) keep their dedicated venv path.
    assert fb_cfg["env"]["sonicmoe"]["python"] == f"{fb_root}/sonicmoe/bin/python"

    # When ${KBENCH_ROOT}/rl_v32/bin/python exists, it takes precedence over .venv.
    rl_v32_py = fb_root / "rl_v32" / "bin" / "python"
    rl_v32_py.parent.mkdir(parents=True)
    rl_v32_py.write_text("#!/bin/sh\n", encoding="utf-8")
    rl_v32_py.chmod(0o755)
    prefer_cfg = camp.load_config(fallback_toml, kbench_root=str(fb_root))
    assert prefer_cfg["env"]["liger"]["python"] == str(rl_v32_py)

    # --venv / --python and $KBENCH_VENV / $KBENCH_PYTHON redirect unified envs while leaving isolated envs intact.
    venv_path = tmp_path / "venv_unified"
    monkeypatch.setenv("KBENCH_VENV", str(venv_path))
    monkeypatch.delenv("KBENCH_ROOT", raising=False)
    monkeypatch.delenv("KBENCH_PYTHON", raising=False)
    venv_cfg = camp.load_config(toml_path)
    assert venv_cfg["env"]["liger"]["python"] == f"{venv_path}/bin/python"
    assert venv_cfg["env"]["vllm"]["python"] == f"{venv_path}/bin/python"
    assert venv_cfg["env"]["sonicmoe"]["python"] == f"{camp._resolve_kbench_root()}/sonicmoe/bin/python"

    cli_py = tmp_path / "custom_v35" / "bin" / "python"
    args_py = build_parser().parse_args(
        ["campaign", "--config", str(toml_path), "--python", str(cli_py)]
    )
    assert args_py.python == str(cli_py)
    py_cfg = camp.load_config(toml_path, python=args_py.python)
    assert py_cfg["env"]["liger"]["python"] == str(cli_py)
    assert py_cfg["env"]["sonicmoe"]["python"] == f"{camp._resolve_kbench_root()}/sonicmoe/bin/python"

    # deepseek_v41.toml uses `python = "auto"`, resolving to the active venv python without
    # dereferencing uv symlinks, while still honoring explicit --python / --venv overrides.
    monkeypatch.delenv("KBENCH_VENV", raising=False)
    monkeypatch.delenv("KBENCH_PYTHON", raising=False)
    dsv41_toml = BENCH_DIR / "campaigns" / "deepseek_v41.toml"
    dsv41_cfg = camp.load_config(dsv41_toml)
    assert dsv41_cfg["env"]["rl_v32"]["python"] == os.path.abspath(sys.executable)
    dsv41_override = camp.load_config(dsv41_toml, python=str(cli_py))
    assert dsv41_override["env"]["rl_v32"]["python"] == str(cli_py)


def test_decomposed_memory_gate_saved_transient_const_chunk_inplace_and_tail_blowup(tmp_path):
    """Decomposed Peak Memory gate enforces saved_state, allows <=+64 MiB transient & O(1) chunks, normalizes in-place baselines, and blocks tail blowup."""
    toml = campaign_toml(tmp_path)
    toml.write_text(toml.read_text().replace("lengths = [1024, 2048]", "lengths = [1024, 262144]"))
    cfg = camp.load_config(toml)
    fam = camp.pick_families(cfg)[0]
    cells = camp.select_cells(fam)
    runs_dir = Path(fam["runs_dir"])
    mib = 1024 * 1024

    def _write_cell(
        cell_id,
        length,
        *,
        cand_saved,
        base_saved,
        cand_trans,
        base_trans,
        cand_out,
        base_out,
        cand_pw=0,
        base_pw=0,
        cand_act=None,
        base_act=None,
    ):
        m = qwen_manifest(length=length)
        rd = runs_dir / cell_id
        cand_active = (cand_saved + cand_out + cand_trans) if cand_act is None else cand_act
        base_active = (base_saved + base_out + base_trans) if base_act is None else base_act
        write_json(rd / "manifest.json", m)
        write_json(rd / "report.json", {
            "manifest_sha256": digest(m),
            "status": "diagnostic_complete",
            "validation": "full_output_round0",
            "failures": [],
            "pairs": [{"fidelity": {"checks": [{"mae": 0.0, "cosine": 1.0, "max_abs": 0.0}]}}],
            "ratio": {
                "candidate_over_baseline": 0.90,
                "confidence_95": [0.89, 0.91],
                "resolution": "candidate_faster",
                "process_pairs": 4,
                "candidate_process_medians_ms": [0.90] * 4,
                "baseline_process_medians_ms": [1.00] * 4,
            },
            "memory": {
                "candidate_active_peak_bytes": cand_active,
                "baseline_active_peak_bytes": base_active,
                "active_peak_ratio": (cand_active / base_active) if base_active > 0 else None,
                "active_peak_delta_bytes": cand_active - base_active,
                "candidate_saved_state_bytes": cand_saved,
                "baseline_saved_state_bytes": base_saved,
                "candidate_persistent_workspace_bytes": cand_pw,
                "baseline_persistent_workspace_bytes": base_pw,
                "candidate_transient_bytes": cand_trans,
                "baseline_transient_bytes": base_trans,
                "candidate_output_bytes": cand_out,
                "baseline_output_bytes": base_out,
            },
        })

    # Case 1: Extra +20 MiB saved_state (>1.015x and >+4 MiB) -> saved_ok=False, mem_pass=False;
    #         tail max_M also passes (base=1024 MiB, cand=1044 MiB -> 1.0195 <= 1.05).
    _write_cell(cells[0]["cell_id"], 1024,
                cand_saved=60 * mib, base_saved=40 * mib,
                cand_trans=4 * mib, base_trans=4 * mib,
                cand_out=4 * mib, base_out=4 * mib)
    _write_cell(cells[1]["cell_id"], 262144,
                cand_saved=532 * mib, base_saved=512 * mib,
                cand_trans=4 * mib, base_trans=4 * mib,
                cand_out=512 * mib, base_out=512 * mib)
    rep1 = camp.render_report(cfg, fam)
    assert "- peak memory acceptable (saved <= 1.015/+4 MiB, transient <= 1.05/+64 MiB or <= 1 GiB const-chunk, tail max_M <= 1.05): 0/2 (0.00%); strict (<= 1.00): 0/2 (0.00%)" in rep1
    assert "saved_state 0/2 (0.00%); transient 2/2 (100.00%); tail max_M series 1/1 (100.00%)" in rep1

    # Case 2: Extra +32 MiB transient (<=64 MiB) even when ratio >> 1.05 -> PASS;
    #         selected_head-style O(1) constant chunk at M=1024 (512 MiB <= 1 GiB vs base 8 MiB)
    #         paired with tail M=262144 saving 50% memory -> PASS!
    _write_cell(cells[0]["cell_id"], 1024,
                cand_saved=0, base_saved=0,
                cand_trans=512 * mib, base_trans=4 * mib,
                cand_out=4 * mib, base_out=4 * mib)
    _write_cell(cells[1]["cell_id"], 262144,
                cand_saved=0, base_saved=0,
                cand_trans=36 * mib, base_trans=4 * mib,
                cand_out=2000 * mib, base_out=4000 * mib)
    rep2 = camp.render_report(cfg, fam)
    assert "peak memory acceptable (saved <= 1.015/+4 MiB, transient <= 1.05/+64 MiB or <= 1 GiB const-chunk, tail max_M <= 1.05): 2/2 (100.00%)" in rep2
    assert "saved_state 2/2 (100.00%); transient 2/2 (100.00%); tail max_M series 1/1 (100.00%)" in rep2

    # Case 3: Asymptotic blowup at tail M=262144 (4096 MiB vs 2048 MiB = 2.0x) -> tail FAIL -> whole series FAIL!
    _write_cell(cells[0]["cell_id"], 1024,
                cand_saved=0, base_saved=0,
                cand_trans=512 * mib, base_trans=4 * mib,
                cand_out=4 * mib, base_out=4 * mib)
    _write_cell(cells[1]["cell_id"], 262144,
                cand_saved=0, base_saved=0,
                cand_trans=2048 * mib, base_trans=0,
                cand_out=2048 * mib, base_out=2048 * mib)
    rep3 = camp.render_report(cfg, fam)
    assert "peak memory acceptable (saved <= 1.015/+4 MiB, transient <= 1.05/+64 MiB or <= 1 GiB const-chunk, tail max_M <= 1.05): 0/2 (0.00%)" in rep3
    assert "tail max_M series 0/1 (0.00%)" in rep3

    # Case 4: In-place baseline (base_active=0, base_output=2112 MiB, cand_active=2112 MiB, cand_transient=0) -> PASS!
    _write_cell(cells[0]["cell_id"], 1024,
                cand_saved=0, base_saved=0,
                cand_trans=0, base_trans=0,
                cand_out=8 * mib, base_out=8 * mib,
                cand_act=8 * mib, base_act=0)
    _write_cell(cells[1]["cell_id"], 262144,
                cand_saved=0, base_saved=0,
                cand_trans=0, base_trans=0,
                cand_out=2112 * mib, base_out=2112 * mib,
                cand_act=2112 * mib, base_act=0)
    rep4 = camp.render_report(cfg, fam)
    assert "peak memory acceptable (saved <= 1.015/+4 MiB, transient <= 1.05/+64 MiB or <= 1 GiB const-chunk, tail max_M <= 1.05): 2/2 (100.00%)" in rep4
    assert "tail max_M series 1/1 (100.00%)" in rep4

    # Case 5: Shared persistent_workspace (32 MiB) with saved_state=0 and smaller transient (10 GiB vs 18 GiB) -> PASS!
    _write_cell(cells[0]["cell_id"], 1024,
                cand_saved=0, base_saved=0, cand_pw=8 * mib, base_pw=0,
                cand_trans=16 * mib, base_trans=32 * mib,
                cand_out=4 * mib, base_out=4 * mib)
    _write_cell(cells[1]["cell_id"], 262144,
                cand_saved=0, base_saved=0, cand_pw=32 * mib, base_pw=0,
                cand_trans=10240 * mib, base_trans=18432 * mib,
                cand_out=2048 * mib, base_out=2048 * mib)
    rep5 = camp.render_report(cfg, fam)
    assert "peak memory acceptable (saved <= 1.015/+4 MiB, transient <= 1.05/+64 MiB or <= 1 GiB const-chunk, tail max_M <= 1.05): 2/2 (100.00%)" in rep5
    assert "saved_state 2/2 (100.00%); transient 2/2 (100.00%); tail max_M series 1/1 (100.00%)" in rep5

    # Case 6: Per-layer saved_state regression (32 MiB vs 0) -> strictly FAIL saved_state!
    _write_cell(cells[0]["cell_id"], 1024,
                cand_saved=32 * mib, base_saved=0, cand_pw=0, base_pw=0,
                cand_trans=4 * mib, base_trans=4 * mib,
                cand_out=4 * mib, base_out=4 * mib)
    _write_cell(cells[1]["cell_id"], 262144,
                cand_saved=32 * mib, base_saved=0, cand_pw=0, base_pw=0,
                cand_trans=4 * mib, base_trans=4 * mib,
                cand_out=512 * mib, base_out=512 * mib)
    rep6 = camp.render_report(cfg, fam)
    assert "saved_state 0/2 (0.00%)" in rep6

    # Case 7: Oversized persistent_workspace (1.5 GiB > 1 GiB cap vs 16 MiB transient) -> FAIL transient & tail!
    _write_cell(cells[0]["cell_id"], 1024,
                cand_saved=0, base_saved=0, cand_pw=1536 * mib, base_pw=0,
                cand_trans=4 * mib, base_trans=16 * mib,
                cand_out=4 * mib, base_out=4 * mib)
    _write_cell(cells[1]["cell_id"], 262144,
                cand_saved=0, base_saved=0, cand_pw=1536 * mib, base_pw=0,
                cand_trans=4 * mib, base_trans=16 * mib,
                cand_out=512 * mib, base_out=512 * mib)
    rep7 = camp.render_report(cfg, fam)
    assert "saved_state 2/2 (100.00%); transient 0/2 (0.00%); tail max_M series 0/1 (0.00%)" in rep7


def test_decode_concurrency_512_adapters_and_expected_outputs_across_all_families():
    """All registered (family, model) decode adapters accept concurrencies 320/384/512 with valid outputs/measurements."""
    assert CONCURRENCIES == (1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256, 320, 384, 512)
    assert FAST_CONCURRENCIES == CONCURRENCIES
    for fam, mod in sorted(registry.GENERATES):
        entry = registry.entry(fam, mod)
        cells = list(matrix(fam, phase="decode", model=mod, concurrencies=(320, 384, 512)))
        runnable = [c for c in cells if c.get("support") != "not_applicable"]
        assert runnable, f"{mod}/{fam} has no runnable decode cells at 320/384/512"
        assert {c["concurrency"] for c in runnable} == {320, 384, 512}, f"{mod}/{fam}"
        mhook = registry.hook(entry, "measurement")
        for cell in runnable:
            outs = expected_outputs(cell, cell["candidate"])
            assert outs, f"{mod}/{fam}/{cell['cell_id']} returned empty expected_outputs"
            meas = {
                "cache_policy": "hot", "rounds": cell["rounds"], "samples": 31, "warmup": 7,
                "invocations_per_sample": "auto", "target_sample_ms": 10.0, "timeout_s": 600,
                "bootstrap_draws": 5000, "cv_limit": 0.05, "drift_limit": 0.05, "l2_bytes": 0, "flush_bytes": 0,
            }
            if mhook is not None:
                mhook(cell, meas)
            assert 1 <= meas.get("input_copies", 1) <= 1024, (mod, fam, cell["cell_id"], meas)


def test_campaign_incremental_phase_decode_and_resumed_fast_l0_summary(tmp_path, monkeypatch):
    """Incremental `--phase decode --concurrencies` preserves manifests, report.md, fast_l0_summary, and Wave 1 payload."""
    from _kbench_helpers import stub_full_site_and_fla
    import tools.kernel_benchmark.__main__ as kb_main
    from tools.kernel_benchmark import scorecard as kb_scorecard
    from tools import run_release_qualification as rr

    stub_full_site_and_fla(tmp_path, monkeypatch)

    toml = tmp_path / "inc.toml"
    toml.write_text(f"""
[campaign]
name = "inc"
repo_root = "{camp.ROOT}"
runs_dir = "{tmp_path}/runs"
manifests_dir = "{tmp_path}/manifests"
artifact_dir = "{tmp_path}/art"
results_dir = "{tmp_path}/results"
cache_dir = "{tmp_path}/cache"
log_dir = "{tmp_path}/logs"
gpu_wait_s = 0
[env.e]
python = "{sys.executable}"
[[family]]
name = "qwen35_rms"
family = "rms_norm"
model = "qwen35"
candidate_env = "e"
modes = ["F_inference"]
instances = ["hidden"]
lengths = [1024]
concurrencies = [1, 256, 320, 384, 512]
tier = "fast"
""")

    # 1. CLI parses --phase decode and --concurrencies cleanly, filtering without directory isolation.
    parsed = kb_main.build_parser().parse_args([
        "campaign", "--config", str(toml), "--tier", "fast", "--phase", "decode",
        "--concurrencies", "320", "384", "512", "--dry-run",
    ])
    assert parsed.phase == "decode"
    assert parsed.concurrencies == [320, 384, 512]

    cfg_dec = camp.load_config(toml, tier="fast", phase="decode", concurrencies=[320, 384, 512])
    fam_dec = cfg_dec["families"][0]
    assert fam_dec["phases"] == ["decode"]
    dec_cells = camp.select_cells(fam_dec)
    assert all(c["phase"] == "decode" for c in dec_cells)
    assert {c["concurrency"] for c in dec_cells} == {320, 384, 512}
    # Does NOT clobber/suffix runs_dir when --phase decode is used.
    cfg_base = camp.load_config(toml, tier="fast")
    assert fam_dec["runs_dir"] == cfg_base["families"][0]["runs_dir"]

    # 2. End-to-end campaign_main incremental `--tier fast --phase decode --concurrencies 320 384 512`:
    #    First sync real manifests via dry-run=False and pre-populate completed prefill-1024 +
    #    decode-1 + decode-256 cells WITHOUT a pre-existing fast_l0_summary.json (testing legacy
    #    runs_dir seeding as well!).
    fam_base = cfg_base["families"][0]
    runs_dir = Path(fam_base["runs_dir"])
    manifests_dir = Path(fam_base["manifests_dir"])
    results_dir = Path(fam_base["results_dir"])
    runs_dir.mkdir(parents=True, exist_ok=True)

    def _valid_ratio(val: float) -> dict:
        return {
            "candidate_over_baseline": val,
            "confidence_95": [round(val - 0.01, 4), round(val + 0.01, 4)],
            "resolution": "candidate_faster",
            "candidate_process_medians_ms": [val * 0.1],
            "baseline_process_medians_ms": [0.1],
            "process_pairs": 1,
        }

    executed_cell_ids = []

    def _fake_fast_probe_exec(cmd, log, timeout, env=None):
        del log, timeout, env
        spec = json.loads(Path(cmd[cmd.index("--spec") + 1]).read_text())
        out_path = Path(cmd[cmd.index("--output") + 1])
        # fast-probe writes to batch summary, never clobbering runs_dir/fast_l0_summary.json.
        assert out_path != runs_dir / "fast_l0_summary.json"
        batch_summaries = []
        for item in spec["cells"]:
            cid = item["cell_id"]
            executed_cell_ids.append(cid)
            m = json.loads(Path(item["manifest_path"]).read_text())
            cdir = runs_dir / cid
            cdir.mkdir(parents=True, exist_ok=True)
            write_json(cdir / "manifest.json", m)
            write_json(cdir / "report.json", {
                "schema_version": 1,
                "manifest_sha256": digest(m),
                "status": "diagnostic_complete",
                "validation": "full_output_round0",
                "failures": [],
                "pairs": [{"round": 0, "fidelity": None}],
                "ratio": _valid_ratio(0.80),
            })
            batch_summaries.append({"cell_id": cid, "status": "diagnostic_complete", "ratio": 0.80})
        write_json(out_path, {
            "schema_version": 1, "family": fam_base["name"], "passed": True,
            "total_cells": len(batch_summaries), "done_cells": len(batch_summaries),
            "failed_cells": 0, "cells": batch_summaries,
        })
        return {"returncode": 0, "timed_out": False}

    def _fake_run_command(cmd, env=None, timeout=60):
        del env, timeout
        if "import torch" in " ".join(cmd):
            return 0, json.dumps({"ok": True, "torch": "2.10", "cuda": "12.8", "gpu": "B200"})
        return 0, "ok"

    host = camp.Host(
        execute=_fake_fast_probe_exec,
        smi=lambda: {0: []},
        run_command=_fake_run_command,
        sleep=lambda _s: None,
        now=lambda: 1000.0,
        revision=lambda _r: "test-rev",
        environ={},
    )

    # Generate canonical manifests first and pre-populate prior passing prefill-1024 + decode-1/256.
    sources_init, index_init, _ = camp.sync_manifests(cfg_base, fam_base, host, lambda _m: None, write=True)
    prior_ids = {
        "qwen35-rms-hidden-finf-prefill-1024",
        "qwen35-rms-hidden-finf-decode-1",
        "qwen35-rms-hidden-finf-decode-256",
    }
    for cid in prior_ids:
        m = json.loads(Path(sources_init[cid]).read_text())
        cdir = runs_dir / cid
        cdir.mkdir(parents=True, exist_ok=True)
        write_json(cdir / "manifest.json", m)
        write_json(cdir / "report.json", {
            "schema_version": 1,
            "manifest_sha256": digest(m),
            "status": "diagnostic_complete",
            "validation": "full_output_round0",
            "failures": [],
            "pairs": [{"round": 0, "fidelity": None}],
            "ratio": _valid_ratio(0.75),
        })
    assert not (runs_dir / "fast_l0_summary.json").exists()

    # Run incremental `--tier fast --phase decode --concurrencies 320 384 512` via campaign_main!
    dec_args = kb_main.build_parser().parse_args([
        "campaign", "--config", str(toml), "--tier", "fast",
        "--phase", "decode", "--concurrencies", "320", "384", "512", "--gpus", "0",
    ])
    logs: list[str] = []
    rc_dec = camp.campaign_main(dec_args, host=host, stdout=logs.append)
    assert rc_dec == 0
    # Only the 3 NEW decode concurrencies (320, 384, 512) ran; prior passing cells were NOT re-run!
    assert sorted(executed_cell_ids) == [
        "qwen35-rms-hidden-finf-decode-320",
        "qwen35-rms-hidden-finf-decode-384",
        "qwen35-rms-hidden-finf-decode-512",
    ]

    # (a) manifests_dir/index.json and queue.txt preserve ALL unfiltered cells (identical to index_init, not truncated)!
    idx_after = json.loads((manifests_dir / "index.json").read_text())
    init_ids = {e["cell_id"] for e in index_init["cells"]}
    after_ids = {e["cell_id"] for e in idx_after["cells"]}
    assert after_ids == init_ids
    assert {
        "qwen35-rms-hidden-finf-prefill-1024",
        "qwen35-rms-hidden-finf-decode-1",
        "qwen35-rms-hidden-finf-decode-256",
        "qwen35-rms-hidden-finf-decode-320",
        "qwen35-rms-hidden-finf-decode-384",
        "qwen35-rms-hidden-finf-decode-512",
    }.issubset(after_ids)
    queue_lines = [ln.strip() for ln in (manifests_dir / "queue.txt").read_text().splitlines() if ln.strip()]
    assert len(queue_lines) == len(idx_after["cells"])

    # (b) results_dir/report.md retains BOTH infer_prefill AND all 5 infer_decode cells!
    report_md = (results_dir / "report.md").read_text()
    parsed_rep = kb_scorecard.parse_report_markdown(report_md, model_hint="qwen35", family_hint="rms_norm")
    assert len(parsed_rep["infer_prefill_ratios"]) == 1
    assert len(parsed_rep["infer_decode_ratios"]) == 5
    assert parsed_rep["measured"] == 6
    assert parsed_rep["failed"] == 0

    # (c) Merged fast_l0_summary.json retains ALL 6 cells (3 prior seeded from report.json + 3 new)!
    merged = json.loads((runs_dir / "fast_l0_summary.json").read_text())
    assert merged["passed"] is True
    assert merged["total_cells"] == 6
    assert merged["done_cells"] == 6
    assert merged["failed_cells"] == 0
    by_id = {c["cell_id"]: c for c in merged["cells"]}
    assert by_id["qwen35-rms-hidden-finf-prefill-1024"]["ratio"] == pytest.approx(0.75)
    assert by_id["qwen35-rms-hidden-finf-decode-256"]["ratio"] == pytest.approx(0.75)
    assert by_id["qwen35-rms-hidden-finf-decode-512"]["ratio"] == pytest.approx(0.80)

    # (d) synthesize_wave1_kernel_payload sees all 6 cells with 0 failures and valid geomean!
    synth = rr.synthesize_wave1_kernel_payload(
        {
            "kind": "kernel_benchmark_fast",
            "model_id": "qwen35",
            "campaign_config": str(toml),
            "runs_dir": str(runs_dir.parent),
            "results_dir": str(results_dir.parent),
        }
    )
    assert synth is not None
    assert synth["passed"] is True
    assert synth["failed_cells"] == 0
    assert synth["total_cells"] == 6
    assert synth["done_cells"] == 6
    assert synth["family_geomeans"]
    expected_gm = round((0.75**3 * 0.80**3) ** (1.0 / 6.0), 4)
    assert next(iter(synth["family_geomeans"].values())) == pytest.approx(expected_gm, abs=1e-3)

    # (e) Re-running the full family via campaign_main now skips all 6 cells!
    executed_cell_ids.clear()
    full_args = kb_main.build_parser().parse_args([
        "campaign", "--config", str(toml), "--tier", "fast", "--gpus", "0",
    ])
    rc_full = camp.campaign_main(full_args, host=host, stdout=logs.append)
    assert rc_full == 0
    assert executed_cell_ids == []
    merged_full = json.loads((runs_dir / "fast_l0_summary.json").read_text())
    assert merged_full["passed"] is True
    assert merged_full["total_cells"] == 6
    assert merged_full["done_cells"] == 6


def test_run_fast_families_propagates_worker_thread_exception(tmp_path):
    """Unhandled exceptions inside run_fast_families worker threads propagate cleanly (no silent rc=0)."""
    toml = tmp_path / "boom.toml"
    toml.write_text(f"""
[campaign]
name = "boom"
repo_root = "{camp.ROOT}"
runs_dir = "{tmp_path}/runs"
manifests_dir = "{tmp_path}/manifests"
artifact_dir = "{tmp_path}/art"
results_dir = "{tmp_path}/results"
cache_dir = "{tmp_path}/cache"
log_dir = "{tmp_path}/logs"
gpu_wait_s = 0
[env.e]
python = "{sys.executable}"
[[family]]
name = "qwen35_rms"
family = "rms_norm"
model = "qwen35"
candidate_env = "e"
modes = ["F_inference"]
instances = ["hidden"]
lengths = [1024]
concurrencies = [512]
tier = "fast"
""")
    cfg = camp.load_config(toml, tier="fast")
    fam = cfg["families"][0]
    manifests_dir = Path(fam["manifests_dir"])
    manifests_dir.mkdir(parents=True, exist_ok=True)
    m = qwen_manifest(
        mode="F_inference", instance="hidden", provider="qwen35_rms",
        phase="decode", length=1, concurrency=512,
    )
    cid = "qwen35-rms-hidden-finf-decode-512"
    mpath = manifests_dir / f"{cid}.json"
    write_json(mpath, m)

    def _boom_exec(cmd, log, timeout, env=None):
        del cmd, log, timeout, env
        raise RuntimeError("simulated worker boom")

    host = camp.Host(
        execute=_boom_exec,
        smi=lambda: {0: []},
        run_command=lambda *a, **k: (0, ""),
        sleep=lambda _s: None,
        now=lambda: 1000.0,
        revision=lambda _r: "test-rev",
        environ={},
    )
    engine = camp.Campaign(cfg, host, lambda _msg: None)
    with pytest.raises(RuntimeError, match="simulated worker boom"):
        engine.run_fast_families(
            [{
                "fam": fam,
                "sources": {cid: mpath},
                "controls": [],
                "cells": [{"cell_id": cid, "manifest": str(mpath), "rows": 512, "rounds": 1}],
            }],
            gpus=[0],
        )


def test_p0_1_campaign_select_gpus_and_gpu_env_enforce_cuda_visible_devices_bounds(tmp_path):
    """P0-1: select_gpus() and gpu_env() strictly respect --gpus and outer CUDA_VISIBLE_DEVICES."""
    cfg = camp.load_config(campaign_toml(tmp_path))
    all_idle = lambda: {g: [] for g in range(8)}

    # 1. Outer CUDA_VISIBLE_DEVICES="2,5" bounds gpus=None to [2, 5] even when 0..7 are idle.
    host_restricted = camp.Host(smi=all_idle, environ={"CUDA_VISIBLE_DEVICES": "2,5"})
    eng = camp.Campaign(cfg, host_restricted, lambda _m: None)
    assert eng.select_gpus(None) == [2, 5]
    assert eng.gpu_env(2)["CUDA_VISIBLE_DEVICES"] == "2"
    assert eng.gpu_env(5)["CUDA_VISIBLE_DEVICES"] == "5"
    with pytest.raises(camp.CampaignError, match="outside"):
        eng.gpu_env(0)

    # 2. Requesting --gpus outside CUDA_VISIBLE_DEVICES fails closed.
    with pytest.raises(camp.CampaignError, match="outside authorized CUDA_VISIBLE_DEVICES"):
        eng.select_gpus([0, 2])

    # 3. Narrowing via --gpus 5 further restricts gpu_env() to {5}.
    assert eng.select_gpus([5]) == [5]
    assert eng.gpu_env(5)["CUDA_VISIBLE_DEVICES"] == "5"
    with pytest.raises(camp.CampaignError, match="outside selected/authorized GPUs"):
        eng.gpu_env(2)

    # 4. Empty CUDA_VISIBLE_DEVICES="" (strict host) and NoDevFiles/-1 authorize 0 GPUs.
    for empty_val in ("", "NoDevFiles", "-1"):
        eng_empty = camp.Campaign(cfg, camp.Host(smi=all_idle, environ={"CUDA_VISIBLE_DEVICES": empty_val}), lambda _m: None)
        with pytest.raises(camp.CampaignError, match="outside authorized CUDA_VISIBLE_DEVICES"):
            eng_empty.gpu_env(0)
        assert eng_empty.select_gpus(None) == []
        with pytest.raises(camp.CampaignError, match="outside authorized CUDA_VISIBLE_DEVICES"):
            eng_empty.select_gpus([0])
        with pytest.raises(camp.CampaignError, match="outside selected/authorized GPUs"):
            eng_empty.gpu_env(0)

    # 5. Unparseable CUDA_VISIBLE_DEVICES token fails closed rather than silently falling back.
    eng_bad = camp.Campaign(cfg, camp.Host(smi=all_idle, environ={"CUDA_VISIBLE_DEVICES": "GPU-deadbeef"}), lambda _m: None)
    with pytest.raises(camp.CampaignError, match="unsupported CUDA_VISIBLE_DEVICES"):
        eng_bad.select_gpus(None)

    # 6. End-to-end campaign_main with gpus=None under CUDA_VISIBLE_DEVICES="3" touches ONLY GPU 3.
    used_gpus: list[str] = []
    e2e_dir = tmp_path / "e2e"
    e2e_dir.mkdir()
    cfg2, fam2, host2, calls2, fake_sync2, _ = world(e2e_dir, busy={0: [], 1: [], 2: [], 3: []})
    host2.environ = {"CUDA_VISIBLE_DEVICES": "3"}
    orig_exec = host2.execute

    def _spy_exec(cmd, log, timeout, env=None):
        used_gpus.append(str((env or {}).get("CUDA_VISIBLE_DEVICES")))
        return orig_exec(cmd, log, timeout, env=env)

    host2.execute = _spy_exec
    orig_sync = camp.sync_manifests
    orig_check = camp.check_envs
    camp.sync_manifests = fake_sync2
    camp.check_envs = lambda *a, **k: None
    try:
        args = argparse.Namespace(
            config=str(tmp_path / "e2e/c.toml"), family=None, gpus=None, dry_run=False,
            controls_only=False, report_only=False, report_output=None, accept_pin_changes=False,
        )
        assert camp.campaign_main(args, host=host2, stdout=lambda _m: None) == 0
    finally:
        camp.sync_manifests = orig_sync
        camp.check_envs = orig_check
    assert used_gpus and set(used_gpus) == {"3"}


def test_p0_6_and_p1_5_fast_l0_summary_expected_coverage_manifest_validation_and_no_resurrection(tmp_path, monkeypatch):
    """P0-6 & P1-5: fast_l0_summary records TOML expected coverage, classifies against manifests, and never resurrects deleted cells."""
    import shutil
    from _kbench_helpers import stub_full_site_and_fla
    import tools.kernel_benchmark.__main__ as kb_main

    stub_full_site_and_fla(tmp_path, monkeypatch)

    toml = tmp_path / "two_fam.toml"
    toml.write_text(f"""
[campaign]
name = "two_fam"
repo_root = "{camp.ROOT}"
runs_dir = "{tmp_path}/runs"
manifests_dir = "{tmp_path}/manifests"
artifact_dir = "{tmp_path}/art"
results_dir = "{tmp_path}/results"
cache_dir = "{tmp_path}/cache"
log_dir = "{tmp_path}/logs"
gpu_wait_s = 0
[env.e]
python = "{sys.executable}"
[[family]]
name = "fam_a"
family = "rms_norm"
model = "qwen35"
candidate_env = "e"
modes = ["F_inference"]
instances = ["hidden"]
lengths = [1024]
concurrencies = [1, 2, 4]
tier = "fast"
runs_dir = "{tmp_path}/runs/fam_a"
manifests_dir = "{tmp_path}/manifests/fam_a"
results_dir = "{tmp_path}/results/fam_a"
[[family]]
name = "fam_b"
family = "rms_norm"
model = "qwen35"
candidate_env = "e"
modes = ["F_inference"]
instances = ["q_norm_rollout"]
lengths = [1024]
concurrencies = [1]
tier = "fast"
runs_dir = "{tmp_path}/runs/fam_b"
manifests_dir = "{tmp_path}/manifests/fam_b"
results_dir = "{tmp_path}/results/fam_b"
""")

    def _ratio_obj(val: float) -> dict:
        return {
            "candidate_over_baseline": val,
            "confidence_95": [val - 0.01, val + 0.01],
            "resolution": "candidate_faster",
            "candidate_process_medians_ms": [val],
            "baseline_process_medians_ms": [1.0],
            "process_pairs": 1,
        }

    def _fake_exec(cmd, log, timeout, env=None):
        del log, timeout, env
        spec = json.loads(Path(cmd[cmd.index("--spec") + 1]).read_text())
        out_path = Path(cmd[cmd.index("--output") + 1])
        runs_dir = Path(spec["runs_dir"])
        for item in spec["cells"]:
            cid = item["cell_id"]
            m = json.loads(Path(item["manifest_path"]).read_text())
            cdir = runs_dir / cid
            cdir.mkdir(parents=True, exist_ok=True)
            write_json(cdir / "manifest.json", m)
            write_json(cdir / "report.json", {
                "schema_version": 1,
                "manifest_sha256": digest(m),
                "status": "diagnostic_complete",
                "validation": "full_output_round0",
                "failures": [],
                "pairs": [{"round": 0, "fidelity": None}],
                "ratio": _ratio_obj(0.85),
            })
        write_json(out_path, {"schema_version": 1, "passed": True})
        return {"returncode": 0, "timed_out": False}

    host = camp.Host(
        execute=_fake_exec,
        smi=lambda: {0: []},
        run_command=lambda *a, **k: (0, "ok"),
        sleep=lambda _s: None,
        now=lambda: 1000.0,
        revision=lambda _r: "rev1",
        environ={},
    )

    # 1. Partial decode-only slice of fam_a (3 of 4 cells in fam_a; 0 of 2 in fam_b; expected_total_cells=6).
    args_dec = kb_main.build_parser().parse_args([
        "campaign", "--config", str(toml), "--family", "fam_a", "--tier", "fast",
        "--phase", "decode", "--gpus", "0",
    ])
    assert camp.campaign_main(args_dec, host=host, stdout=lambda _m: None) == 0
    s_a_path = tmp_path / "runs/fam_a/fast_l0_summary.json"
    s_a = json.loads(s_a_path.read_text())
    assert s_a["expected_total_cells"] == 6
    assert s_a["expected_families"] == ["fam_a", "fam_b"]
    assert s_a["total_cells"] == 4
    assert s_a["expected_cells"] == 4
    assert s_a["collected_cells"] == 3
    assert s_a["done_cells"] == 3
    assert s_a["missing_cells"] == 1
    assert s_a["coverage_complete"] is False
    assert s_a["passed"] is False
    assert s_a["campaign_coverage_complete"] is False
    assert s_a["families"]["fam_a"]["expected_cells"] == 4
    assert s_a["families"]["fam_a"]["collected_cells"] == 3
    assert s_a["families"]["fam_b"]["expected_cells"] == 2
    assert s_a["families"]["fam_b"]["collected_cells"] == 0

    # 2. Complete fam_a prefill cell too -> fam_a becomes 4/4 complete, campaign still incomplete (fam_b 0/2).
    args_a_all = kb_main.build_parser().parse_args([
        "campaign", "--config", str(toml), "--family", "fam_a", "--tier", "fast", "--gpus", "0",
    ])
    assert camp.campaign_main(args_a_all, host=host, stdout=lambda _m: None) == 0
    s_a_full = json.loads(s_a_path.read_text())
    assert s_a_full["total_cells"] == 4
    assert s_a_full["collected_cells"] == 4
    assert s_a_full["coverage_complete"] is True
    assert s_a_full["passed"] is True
    assert s_a_full["campaign_coverage_complete"] is False

    # 3. P1-5: Tamper with prefill raw manifest.json (simulating stale run after --accept-pin-changes)
    #    and re-run --phase decode -> stale prefill cell MUST NOT count as complete!
    prefill_cid = "qwen35-rms-hidden-finf-prefill-1024"
    prefill_dir = tmp_path / "runs/fam_a" / prefill_cid
    stale_m = json.loads((prefill_dir / "manifest.json").read_text())
    stale_m["seed"] += 99
    write_json(prefill_dir / "manifest.json", stale_m)
    stale_rep = json.loads((prefill_dir / "report.json").read_text())
    stale_rep["manifest_sha256"] = digest(stale_m)
    write_json(prefill_dir / "report.json", stale_rep)
    assert camp.campaign_main(args_dec, host=host, stdout=lambda _m: None) == 0
    s_a_stale = json.loads(s_a_path.read_text())
    assert s_a_stale["collected_cells"] == 3
    assert s_a_stale["stale_cells"] == 1
    assert s_a_stale["coverage_complete"] is False
    assert s_a_stale["passed"] is False
    assert prefill_cid not in {c["cell_id"] for c in s_a_stale["cells"]}

    # 4. P1-5: Delete raw report.json of decode-4 (and remove decode-2 dir entirely) while
    #    fast_l0_summary.json still references them, then run --phase decode --concurrencies 1:
    #    NEITHER deleted cell may be resurrected as diagnostic_complete!
    del_rep_cid = "qwen35-rms-hidden-finf-decode-4"
    del_dir_cid = "qwen35-rms-hidden-finf-decode-2"
    (tmp_path / "runs/fam_a" / del_rep_cid / "report.json").unlink()
    shutil.rmtree(tmp_path / "runs/fam_a" / del_dir_cid)
    args_dec1 = kb_main.build_parser().parse_args([
        "campaign", "--config", str(toml), "--family", "fam_a", "--tier", "fast",
        "--phase", "decode", "--concurrencies", "1", "--gpus", "0",
    ])
    assert camp.campaign_main(args_dec1, host=host, stdout=lambda _m: None) == 0
    s_a_del = json.loads(s_a_path.read_text())
    assert s_a_del["collected_cells"] == 1
    assert s_a_del["done_cells"] == 1
    assert s_a_del["missing_cells"] == 1
    complete_ids = {c["cell_id"] for c in s_a_del["cells"] if c.get("status") == "diagnostic_complete"}
    assert complete_ids == {"qwen35-rms-hidden-finf-decode-1"}
    assert del_dir_cid not in {c["cell_id"] for c in s_a_del["cells"]}
    assert s_a_del["coverage_complete"] is False
    assert s_a_del["passed"] is False

    # Also remove the reportless orphan dir before running full healing sweep (since age < live_window_s
    # marks an orphan dir without report.json as in_progress to avoid racing live workers).
    shutil.rmtree(tmp_path / "runs/fam_a" / del_rep_cid)

    # 5. Run full two-family campaign -> heals stale & missing cells and marks campaign_coverage_complete=True!
    args_both = kb_main.build_parser().parse_args([
        "campaign", "--config", str(toml), "--tier", "fast", "--gpus", "0",
    ])
    assert camp.campaign_main(args_both, host=host, stdout=lambda _m: None) == 0
    s_a_done = json.loads(s_a_path.read_text())
    s_b_done = json.loads((tmp_path / "runs/fam_b/fast_l0_summary.json").read_text())
    for s in (s_a_done, s_b_done):
        assert s["coverage_complete"] is True
        assert s["campaign_coverage_complete"] is True
        assert s["passed"] is True
        assert s["expected_total_cells"] == 6
        assert s["collected_total_cells"] == 6
        assert s["families"]["fam_a"]["collected_cells"] == 4
        assert s["families"]["fam_b"]["collected_cells"] == 2


def test_p1_6_canary_plus1_propagates_worker_exceptions_checks_rc_timeout_and_rejects_stale_report(tmp_path):
    """P1-6: multi-GPU canary workers propagate exceptions, reject nonzero rc/timeout, and unlink stale reports."""
    toml = tmp_path / "canary2.toml"
    toml.write_text(f"""
[campaign]
name = "canary2"
repo_root = "{camp.ROOT}"
runs_dir = "{tmp_path}/runs"
manifests_dir = "{tmp_path}/manifests"
artifact_dir = "{tmp_path}/art"
results_dir = "{tmp_path}/results"
cache_dir = "{tmp_path}/cache"
log_dir = "{tmp_path}/logs"
gpu_wait_s = 0
[env.e]
python = "{sys.executable}"
imports = ["math"]
[[family]]
name = "fam_one"
family = "rms_norm"
model = "qwen35"
candidate_env = "e"
modes = ["F_inference"]
runs_dir = "{tmp_path}/runs/fam_one"
manifests_dir = "{tmp_path}/manifests/fam_one"
results_dir = "{tmp_path}/results/fam_one"
[[family]]
name = "fam_two"
family = "rms_norm"
model = "qwen35"
candidate_env = "e"
modes = ["F_inference"]
runs_dir = "{tmp_path}/runs/fam_two"
manifests_dir = "{tmp_path}/manifests/fam_two"
results_dir = "{tmp_path}/results/fam_two"
""")

    def _canary_args(gpus="0,1", family=None):
        return argparse.Namespace(
            config=str(toml), family=family, gpus=gpus, dry_run=False, controls_only=False,
            report_only=False, report_output=None, accept_pin_changes=False, tier=None,
            runs_dir=None, manifests_dir=None, results_dir=None,
            canary_plus1=True, canary_threshold=1.25,
        )

    # 1. Multi-GPU worker exception propagates out of campaign_main (never swallowed by daemon thread).
    gpu1_crashed = threading.Event()

    def _boom_exec(cmd, out_log, timeout, env=None):
        del out_log, timeout
        if (env or {}).get("CUDA_VISIBLE_DEVICES") == "1":
            gpu1_crashed.set()
            raise RuntimeError("simulated canary gpu1 crash")
        # Hold gpu0 until gpu1 claims the second family and raises, preventing gpu0 from
        # draining both fast mocked families before gpu1 starts under CPU contention.
        gpu1_crashed.wait(timeout=10.0)
        spec = json.loads(Path(cmd[cmd.index("--spec") + 1]).read_text())
        meas = {p["pair_id"]: {"base_ms": 0.2, "plus1_ms": 0.21} for p in spec["pairs"]}
        v = camp.evaluate_canary_plus1(spec["pairs"], meas, threshold=spec["threshold"])
        v["run_id"] = spec["run_id"]
        v["measurements"] = meas
        write_json(cmd[cmd.index("--output") + 1], v)
        return {"returncode": 0, "timed_out": False}

    host_boom = camp.Host(
        execute=_boom_exec, smi=lambda: {0: [], 1: []},
        run_command=lambda *a, **k: (0, ""), revision=lambda _r: "rev", environ={},
    )
    with pytest.raises(RuntimeError, match="simulated canary gpu1 crash"):
        camp.campaign_main(_canary_args(), host=host_boom, stdout=lambda _m: None)

    # 2. Stale passing canary_plus1_report.json on disk MUST be cleaned before execution so a
    #    failing probe that writes nothing returns exit_code=1 and fails the report.
    cfg_c = camp.load_config(toml, canary_plus1=True)
    fam1 = cfg_c["families"][0]
    fam1_runs = Path(fam1["runs_dir"])
    fam1_runs.mkdir(parents=True, exist_ok=True)
    stale_pairs = camp.canary_plus1_pairs(fam1)
    stale_meas = {p["pair_id"]: {"base_ms": 0.2, "plus1_ms": 0.2} for p in stale_pairs}
    stale_verdict = camp.evaluate_canary_plus1(stale_pairs, stale_meas, threshold=1.25)
    stale_verdict["measurements"] = stale_meas
    write_json(fam1_runs / "canary_plus1_report.json", stale_verdict)
    assert stale_verdict["passed"] is True

    host_fail_no_out = camp.Host(
        execute=lambda cmd, log, timeout, env=None: {"returncode": 1, "timed_out": False},
        smi=lambda: {0: []}, run_command=lambda *a, **k: (0, ""), revision=lambda _r: "rev", environ={},
    )
    assert camp.campaign_main(_canary_args(gpus="0", family="fam_one"), host=host_fail_no_out, stdout=lambda _m: None) == 1
    rep_after_fail = json.loads((fam1_runs / "canary_plus1_report.json").read_text())
    assert rep_after_fail["passed"] is False
    assert rep_after_fail["subprocess_returncode"] == 1

    # 3. Probe writes passing JSON and then exits with nonzero rc OR timed_out=True -> FAIL!
    for res_override in ({"returncode": -11, "timed_out": False}, {"returncode": 0, "timed_out": True}):
        def _exec_post_crash(cmd, out_log, timeout, env=None, _ov=res_override):
            del out_log, timeout, env
            spec = json.loads(Path(cmd[cmd.index("--spec") + 1]).read_text())
            meas = {p["pair_id"]: {"base_ms": 0.2, "plus1_ms": 0.2} for p in spec["pairs"]}
            v = camp.evaluate_canary_plus1(spec["pairs"], meas, threshold=spec["threshold"])
            v["run_id"] = spec["run_id"]
            v["measurements"] = meas
            write_json(cmd[cmd.index("--output") + 1], v)
            return dict(_ov)

        host_crash = camp.Host(
            execute=_exec_post_crash, smi=lambda: {0: []},
            run_command=lambda *a, **k: (0, ""), revision=lambda _r: "rev", environ={},
        )
        assert camp.campaign_main(_canary_args(gpus="0", family="fam_one"), host=host_crash, stdout=lambda _m: None) == 1
        rep_crash = json.loads((fam1_runs / "canary_plus1_report.json").read_text())
        assert rep_crash["passed"] is False

    # 4. Probe writes mismatched run_id -> rejected as stale!
    def _exec_wrong_run_id(cmd, out_log, timeout, env=None):
        del out_log, timeout, env
        spec = json.loads(Path(cmd[cmd.index("--spec") + 1]).read_text())
        meas = {p["pair_id"]: {"base_ms": 0.2, "plus1_ms": 0.2} for p in spec["pairs"]}
        v = camp.evaluate_canary_plus1(spec["pairs"], meas, threshold=spec["threshold"])
        v["run_id"] = "stale-prior-run-id"
        v["measurements"] = meas
        write_json(cmd[cmd.index("--output") + 1], v)
        return {"returncode": 0, "timed_out": False}

    host_stale_id = camp.Host(
        execute=_exec_wrong_run_id, smi=lambda: {0: []},
        run_command=lambda *a, **k: (0, ""), revision=lambda _r: "rev", environ={},
    )
    assert camp.campaign_main(_canary_args(gpus="0", family="fam_one"), host=host_stale_id, stdout=lambda _m: None) == 1
    assert json.loads((fam1_runs / "canary_plus1_report.json").read_text())["passed"] is False


def test_p2_1_explicit_nonstandard_decode_concurrency_planned_and_zero_cell_filter_rejected(tmp_path):
    """P2-1: explicit --concurrencies 3 is preserved through _unfiltered_family/axis_kw; empty filters fail closed."""
    import tools.kernel_benchmark.__main__ as kb_main

    # 1. Exact Codex reproduction against qwen35.toml: --tier fast --phase decode --concurrencies 3 --dry-run
    q35_toml = BENCH_DIR / "campaigns" / "qwen35.toml"
    args_c3 = kb_main.build_parser().parse_args([
        "campaign", "--config", str(q35_toml), "--family", "qwen35_rms_norm",
        "--tier", "fast", "--phase", "decode", "--concurrencies", "3", "--dry-run",
    ])
    lines: list[str] = []
    rc = camp.campaign_main(args_c3, host=camp.Host(revision=lambda _r: "rev"), stdout=lines.append)
    assert rc == 0
    text = "\n".join(lines)
    assert "[qwen35_rms_norm] plan fast-probe L0 sweep: 10 cells in 1 process, {'run': 10}" in text
    assert "qwen35-rms-hidden-finf-decode-3" in text

    # 2. Family with explicit superset concurrencies in TOML + --tier fast --concurrencies 3
    toml_sup = tmp_path / "sup.toml"
    all_concs = list(camp.FAST_CONCURRENCIES)
    toml_sup.write_text(f"""
[campaign]
name = "sup"
repo_root = "{camp.ROOT}"
runs_dir = "{tmp_path}/runs"
manifests_dir = "{tmp_path}/manifests"
artifact_dir = "{tmp_path}/art"
results_dir = "{tmp_path}/results"
cache_dir = "{tmp_path}/cache"
log_dir = "{tmp_path}/logs"
[env.e]
python = "{sys.executable}"
[[family]]
name = "q35_rms"
family = "rms_norm"
model = "qwen35"
candidate_env = "e"
modes = ["F_inference"]
instances = ["hidden"]
lengths = [1024]
concurrencies = {all_concs}
tier = "fast"
""")
    cfg_sup = camp.load_config(toml_sup, tier="fast", phase="decode", concurrencies=[3])
    fam_sup = cfg_sup["families"][0]
    unfilt_sup = camp._unfiltered_family(fam_sup)
    assert 3 in camp.axis_kw(unfilt_sup)["concurrencies"]
    args_sup = kb_main.build_parser().parse_args([
        "campaign", "--config", str(toml_sup), "--tier", "fast",
        "--phase", "decode", "--concurrencies", "3", "--dry-run",
    ])
    lines_sup: list[str] = []
    assert camp.campaign_main(args_sup, host=camp.Host(revision=lambda _r: "rev"), stdout=lines_sup.append) == 0
    assert any("plan fast-probe L0 sweep: 1 cells in 1 process, {'run': 1}" in ln for ln in lines_sup)
    assert any("qwen35-rms-hidden-finf-decode-3" in ln for ln in lines_sup)

    # 3. Explicit --phase decode on a prefill-only family fails closed instead of silently planning 0 cells.
    po_dir = tmp_path / "po"
    po_dir.mkdir()
    toml_prefill_only = campaign_toml(po_dir)
    args_empty = kb_main.build_parser().parse_args([
        "campaign", "--config", str(toml_prefill_only), "--phase", "decode", "--dry-run",
    ])
    with pytest.raises(camp.CampaignError, match="resolved 0 executable cells"):
        camp.campaign_main(args_empty, host=camp.Host(revision=lambda _r: "rev"), stdout=lambda _m: None)


def test_r2_p0_5_p1_4_source_none_stale_sibling_pin_drift_and_partial_validation_preserved(tmp_path, monkeypatch):
    """R2-P0-5 & R2-P1-4: classify(source=None) is stale, sibling pin drift stays stale, partial_validation never qualifies."""
    from _kbench_helpers import stub_full_site_and_fla
    import tools.kernel_benchmark.__main__ as kb_main

    stub_full_site_and_fla(tmp_path, monkeypatch)

    toml = tmp_path / "r2_two_fam.toml"
    toml.write_text(f"""
[campaign]
name = "r2_two_fam"
repo_root = "{camp.ROOT}"
runs_dir = "{tmp_path}/runs"
manifests_dir = "{tmp_path}/manifests"
artifact_dir = "{tmp_path}/art"
results_dir = "{tmp_path}/results"
cache_dir = "{tmp_path}/cache"
log_dir = "{tmp_path}/logs"
gpu_wait_s = 0
[env.e]
python = "{sys.executable}"
[[family]]
name = "fam_a"
family = "rms_norm"
model = "qwen35"
candidate_env = "e"
modes = ["F_inference"]
instances = ["hidden"]
lengths = [1024]
concurrencies = [1]
tier = "fast"
runs_dir = "{tmp_path}/runs/fam_a"
manifests_dir = "{tmp_path}/manifests/fam_a"
results_dir = "{tmp_path}/results/fam_a"
[[family]]
name = "fam_b"
family = "rms_norm"
model = "qwen35"
candidate_env = "e"
modes = ["F_inference"]
instances = ["q_norm_rollout"]
lengths = [1024]
concurrencies = [1]
tier = "fast"
runs_dir = "{tmp_path}/runs/fam_b"
manifests_dir = "{tmp_path}/manifests/fam_b"
results_dir = "{tmp_path}/results/fam_b"
""")

    validation_by_cid: dict[str, str] = {}

    def _ratio_obj(val: float) -> dict:
        return {
            "candidate_over_baseline": val,
            "confidence_95": [val - 0.01, val + 0.01],
            "resolution": "candidate_faster",
            "candidate_process_medians_ms": [val],
            "baseline_process_medians_ms": [1.0],
            "process_pairs": 1,
        }

    def _fake_exec(cmd, log, timeout, env=None):
        del log, timeout, env
        spec = json.loads(Path(cmd[cmd.index("--spec") + 1]).read_text())
        out_path = Path(cmd[cmd.index("--output") + 1])
        runs_dir = Path(spec["runs_dir"])
        for item in spec["cells"]:
            cid = item["cell_id"]
            m = json.loads(Path(item["manifest_path"]).read_text())
            cdir = runs_dir / cid
            cdir.mkdir(parents=True, exist_ok=True)
            write_json(cdir / "manifest.json", m)
            val_mode = validation_by_cid.get(cid, "full_output_round0")
            rep = {
                "schema_version": 1,
                "manifest_sha256": digest(m),
                "status": "diagnostic_complete",
                "validation": val_mode,
                "failures": [],
                "pairs": [{"round": 0, "fidelity": None}],
                "ratio": _ratio_obj(0.85),
            }
            if val_mode != "full_output_round0":
                rep["validation_reason"] = "round-0 outputs exceed max_output_bytes; timing kept"
            write_json(cdir / "report.json", rep)
        write_json(out_path, {"schema_version": 1, "passed": True})
        return {"returncode": 0, "timed_out": False}

    host = camp.Host(
        execute=_fake_exec,
        smi=lambda: {0: []},
        run_command=lambda *a, **k: (0, "ok"),
        sleep=lambda _s: None,
        now=lambda: 1000.0,
        revision=lambda _r: "rev1",
        environ={},
    )

    # 1. Run full campaign first -> both fam_a and fam_b complete cleanly.
    args_all = kb_main.build_parser().parse_args([
        "campaign", "--config", str(toml), "--tier", "fast", "--gpus", "0",
    ])
    assert camp.campaign_main(args_all, host=host, stdout=lambda _m: None) == 0
    s_a_path = tmp_path / "runs/fam_a/fast_l0_summary.json"
    assert json.loads(s_a_path.read_text())["campaign_coverage_complete"] is True

    # 2. Direct classify(source=None) MUST classify a completed cell as stale, never complete!
    cid_a = "qwen35-rms-hidden-finf-prefill-1024"
    st_none = camp.classify(tmp_path / "runs/fam_a" / cid_a, None, {"live_window_s": 1800, "retry_statuses": [], "retry_errors": []}, 1000.0)
    assert st_none["kind"] == "stale"
    assert "missing current source manifest" in st_none["reason"]

    # 3. R2-P1-4: Simulate stale sibling-family manifest after pin change (fam_b manifest + run both carry
    #    an outdated pin SHA-256 while current source differs), then resume ONLY --family fam_a!
    cid_b = "qwen35-rms-q_norm_rollout-finf-prefill-1024"
    for p_json in (
        tmp_path / "manifests/fam_b" / f"{cid_b}.json",
        tmp_path / "runs/fam_b" / cid_b / "manifest.json",
    ):
        obj = json.loads(p_json.read_text())
        first_pin_key = next(iter(obj["arms"]["candidate"]["files"]))
        obj["arms"]["candidate"]["files"][first_pin_key] = "0" * 64
        write_json(p_json, obj)
    rep_b_path = tmp_path / "runs/fam_b" / cid_b / "report.json"
    rep_b = json.loads(rep_b_path.read_text())
    rep_b["manifest_sha256"] = digest(json.loads((tmp_path / "runs/fam_b" / cid_b / "manifest.json").read_text()))
    write_json(rep_b_path, rep_b)

    args_a_only = kb_main.build_parser().parse_args([
        "campaign", "--config", str(toml), "--family", "fam_a", "--tier", "fast", "--gpus", "0",
    ])
    assert camp.campaign_main(args_a_only, host=host, stdout=lambda _m: None) == 0
    s_a_after_pin = json.loads(s_a_path.read_text())
    assert s_a_after_pin["coverage_complete"] is True
    assert s_a_after_pin["families"]["fam_b"]["coverage_complete"] is False
    assert s_a_after_pin["families"]["fam_b"]["stale_cells"] >= 1
    assert s_a_after_pin["campaign_coverage_complete"] is False

    # Also test deleting sibling manifest completely -> still stale, never complete!
    (tmp_path / "manifests/fam_b" / f"{cid_b}.json").unlink()
    assert camp.campaign_main(args_a_only, host=host, stdout=lambda _m: None) == 0
    s_a_after_del = json.loads(s_a_path.read_text())
    assert s_a_after_del["families"]["fam_b"]["coverage_complete"] is False
    assert s_a_after_del["families"]["fam_b"]["stale_cells"] >= 1
    assert s_a_after_del["campaign_coverage_complete"] is False

    # 4. R2-P0-5: partial_validation cell MUST NOT classify as complete, MUST preserve partial_validation
    #    in fast_l0_summary.json, and MUST fail coverage_complete / passed / campaign exit code!
    import shutil
    shutil.rmtree(tmp_path / "runs/fam_a" / cid_a)
    validation_by_cid[cid_a] = "partial_validation"
    rc_partial = camp.campaign_main(args_a_only, host=host, stdout=lambda _m: None)
    assert rc_partial == 1
    st_partial = camp.classify(
        tmp_path / "runs/fam_a" / cid_a,
        tmp_path / "manifests/fam_a" / f"{cid_a}.json",
        {"live_window_s": 1800, "retry_statuses": [], "retry_errors": []},
        1000.0,
    )
    assert st_partial["kind"] == "terminal"
    assert st_partial["status"] == "partial_validation"
    assert st_partial["partial"] is True

    s_a_partial = json.loads(s_a_path.read_text())
    assert s_a_partial["passed"] is False
    assert s_a_partial["coverage_complete"] is False
    assert s_a_partial["partial_validation_cells"] == 1
    assert s_a_partial["done_cells"] == 1
    assert s_a_partial["failed_cells"] == 1
    by_cid = {c["cell_id"]: c for c in s_a_partial["cells"]}
    assert by_cid[cid_a]["status"] == "partial_validation"
    assert by_cid[cid_a]["validation"] == "partial_validation"
    assert by_cid[cid_a]["partial_validation"] is True


def test_r2_p1_1_empty_cuda_visible_devices_fail_closed_independent_of_smi_identity(monkeypatch, tmp_path):
    """R2-P1-1: explicit empty CUDA_VISIBLE_DEVICES='' fails closed even with a custom non-nvidia_smi callback."""
    cfg = camp.load_config(campaign_toml(tmp_path))
    custom_smi = lambda: {0: [], 1: []}
    assert custom_smi is not camp.nvidia_smi

    # Host inherits os.environ (environ=None) while CUDA_VISIBLE_DEVICES="" is explicitly set.
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert camp._authorized_gpus_from_env() == []
    eng = camp.Campaign(cfg, camp.Host(smi=custom_smi, environ=None), lambda _m: None)
    assert eng.select_gpus(None) == []
    with pytest.raises(camp.CampaignError, match="outside authorized CUDA_VISIBLE_DEVICES"):
        eng.select_gpus([0])
    with pytest.raises(camp.CampaignError, match="outside"):
        eng.gpu_env(0)


def test_r2_p1_5_canary_report_only_preserves_subprocess_failure_and_requires_run_id(tmp_path):
    """R2-P1-5: --report-only never rehabilitates nonzero rc/timeout canary receipts, and missing run_id fails."""
    toml = tmp_path / "canary_r2.toml"
    toml.write_text(f"""
[campaign]
name = "canary_r2"
repo_root = "{camp.ROOT}"
runs_dir = "{tmp_path}/runs"
manifests_dir = "{tmp_path}/manifests"
artifact_dir = "{tmp_path}/art"
results_dir = "{tmp_path}/results"
cache_dir = "{tmp_path}/cache"
log_dir = "{tmp_path}/logs"
gpu_wait_s = 0
[env.e]
python = "{sys.executable}"
imports = ["math"]
[[family]]
name = "fam_one"
family = "rms_norm"
model = "qwen35"
candidate_env = "e"
modes = ["F_inference"]
runs_dir = "{tmp_path}/runs/fam_one"
manifests_dir = "{tmp_path}/manifests/fam_one"
results_dir = "{tmp_path}/results/fam_one"
""")

    def _args(*, report_only: bool = False):
        return argparse.Namespace(
            config=str(toml), family="fam_one", gpus="0", dry_run=False, controls_only=False,
            report_only=report_only, report_output=None, accept_pin_changes=False, tier=None,
            runs_dir=None, manifests_dir=None, results_dir=None,
            canary_plus1=True, canary_threshold=1.25,
        )

    # 1. Probe writes valid measurements (ratio=1.02 <= 1.25) but exits rc=-11 or times out ->
    #    subsequent --report-only MUST keep verdict=FAIL and return rc=1!
    for res_override in ({"returncode": -11, "timed_out": False}, {"returncode": 0, "timed_out": True}):
        def _exec_subproc_fail(cmd, out_log, timeout, env=None, _ov=res_override):
            del out_log, timeout, env
            spec = json.loads(Path(cmd[cmd.index("--spec") + 1]).read_text())
            meas = {p["pair_id"]: {"base_ms": 0.2, "plus1_ms": 0.204} for p in spec["pairs"]}
            v = camp.evaluate_canary_plus1(spec["pairs"], meas, threshold=spec["threshold"])
            v["run_id"] = spec["run_id"]
            v["measurements"] = meas
            write_json(cmd[cmd.index("--output") + 1], v)
            return dict(_ov)

        host_fail = camp.Host(
            execute=_exec_subproc_fail, smi=lambda: {0: []},
            run_command=lambda *a, **k: (0, ""), revision=lambda _r: "rev", environ={},
        )
        assert camp.campaign_main(_args(report_only=False), host=host_fail, stdout=lambda _m: None) == 1
        # Re-evaluating with --report-only MUST NOT erase the subprocess failure!
        assert camp.campaign_main(_args(report_only=True), host=host_fail, stdout=lambda _m: None) == 1
        cfg_c = camp.load_config(toml, canary_plus1=True)
        fam1 = cfg_c["families"][0]
        verdict_ro = camp.evaluate_canary_plus1_runs(fam1, fam1["runs_dir"], threshold=1.25)
        assert verdict_ro["passed"] is False
        assert verdict_ro.get("subprocess_error")
        md_ro = (Path(fam1["results_dir"]) / "canary_plus1_report.md").read_text()
        assert "**FAIL**" in md_ro
        assert "subprocess error:" in md_ro

    # 2. Probe writes valid measurements WITHOUT run_id -> rejected as missing/stale run_id!
    def _exec_missing_run_id(cmd, out_log, timeout, env=None):
        del out_log, timeout, env
        spec = json.loads(Path(cmd[cmd.index("--spec") + 1]).read_text())
        meas = {p["pair_id"]: {"base_ms": 0.2, "plus1_ms": 0.204} for p in spec["pairs"]}
        v = camp.evaluate_canary_plus1(spec["pairs"], meas, threshold=spec["threshold"])
        v["measurements"] = meas
        # Deliberately omit v["run_id"]
        write_json(cmd[cmd.index("--output") + 1], v)
        return {"returncode": 0, "timed_out": False}

    host_no_id = camp.Host(
        execute=_exec_missing_run_id, smi=lambda: {0: []},
        run_command=lambda *a, **k: (0, ""), revision=lambda _r: "rev", environ={},
    )
    assert camp.campaign_main(_args(report_only=False), host=host_no_id, stdout=lambda _m: None) == 1
    assert camp.campaign_main(_args(report_only=True), host=host_no_id, stdout=lambda _m: None) == 1
