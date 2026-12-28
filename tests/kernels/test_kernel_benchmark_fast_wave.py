# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""CPU unit tests for Wave F kernel benchmark fast-tier speedups, caching, and consolidation."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import sys
import types

import pytest

from _kbench_helpers import BENCH_DIR, REPO_ROOT, repo_src, stub_full_site_and_fla
from tools.kernel_benchmark import (
    _input_cache,
    campaign,
    contract,
    manifests,
    measurement,
    runner,
    worker,
)
from tools.kernel_benchmark.__main__ import build_parser, template
from tools.kernel_benchmark.contract import digest, write_json


def _base_manifest(*, rounds=6, invocations_per_sample=1, control="none"):
    m = template("rms_norm")
    m["measurement"].update(
        rounds=rounds,
        samples=3,
        warmup=3,
        bootstrap_draws=200,
        invocations_per_sample=invocations_per_sample,
    )
    if control != "none":
        m["control"] = control
        cand = m["arms"]["candidate"]["provider"]
        m["arms"]["baseline"]["provider"] = cand if control == "aa" else cand + "_twice"
    return m


def _make_receipt(
    m,
    arm,
    round_index,
    samples_ms,
    *,
    output_validation="saved_for_fidelity",
    output_path=None,
    fidelity_path=None,
    invocations_per_sample=None,
    calibration_pilot=None,
    loaded_sources=None,
    loaded_source_stats=None,
    manifest_sha=None,
):
    if invocations_per_sample is None:
        invocations_per_sample = m["measurement"]["invocations_per_sample"]
    if not isinstance(invocations_per_sample, int):
        invocations_per_sample = 4
    c = m["case"]
    contract_out = runner.expected_outputs(c, m["arms"][arm]["provider"])
    out_bytes = [math.prod(o["shape"]) * runner.DTYPE_BYTES[o["dtype"]] for o in contract_out]
    rec = {
        "schema_version": 1,
        "manifest_sha256": manifest_sha or digest(m),
        "arm": arm,
        "round": round_index,
        "status": "measured",
        "stage": "complete",
        "case": c,
        "scope": "CPU fixture",
        "route": {"provider": m["arms"][arm]["provider"], "call": "fake", "configuration": {}, "workspace_bytes": 0},
        "cache_policy": m["measurement"]["cache_policy"],
        "input_sha256": "11" * 32,
        "output_digest": ("cc" if arm == "candidate" else "bb") * 32,
        "output_validation": output_validation,
        "output_contract": contract_out,
        "verified_files": m["arms"][arm]["files"],
        "provider_file": next(iter(m["arms"][arm]["files"])),
        "harness_sources": {"worker.py": "33" * 32},
        "loaded_sources": loaded_sources if loaded_sources is not None else {"/fake/pkg.py": "44" * 32},
        "runtime": {
            k: "same"
            for k in ("python", "versions", "torch_path", "torch_sha256", "cuda", "device", "capability", "visible_devices")
        },
        "measurement": {
            "samples_ms": list(samples_ms),
            "invocations_per_sample": invocations_per_sample,
            "graph_exact_required": arm == "candidate",
            "timing_scope": "test",
            "kernel_names": [arm],
            "changed_input_graph": [{"exact": True, "equal": nb, "total": nb} for nb in out_bytes],
            "cache": {"policy": m["measurement"]["cache_policy"], "flush_bytes": 200, "l2_bytes": 100},
            "memory": {
                k: 0
                for k in (
                    "pre_capture_allocated",
                    "capture_peak_allocated",
                    "post_capture_allocated",
                    "reserved_bytes",
                    "scope",
                )
            },
        },
    }
    if output_path is not None:
        rec["output_path"] = str(output_path)
        rec["output_sha256"] = contract.sha256(output_path)
    if fidelity_path is not None:
        rec["fidelity_path"] = str(fidelity_path)
    if calibration_pilot is not None:
        rec["calibration_pilot"] = calibration_pilot
    if loaded_source_stats is not None:
        rec["loaded_source_stats"] = loaded_source_stats
    return rec


# --------------------------------------------------------------------------- 1. Hot-path caching
def test_manifest_pin_cache_memoizes_and_invalidates_between_generates(tmp_path, monkeypatch):
    src = repo_src()
    if src is None:
        pytest.skip("invariant_kernel is not importable")
    site, _ = stub_full_site_and_fla(tmp_path, monkeypatch)
    target_stub = site / "liger_kernel/ops/rms_norm.py"

    real_sha = manifests.sha256
    calls = []

    def counting_sha(path):
        calls.append(Path(path).resolve())
        return real_sha(path)

    monkeypatch.setattr(manifests, "sha256", counting_sha)
    out1 = tmp_path / "m1"
    idx1 = manifests.generate(
        "rms_norm", "qwen35", out1, python=sys.executable, site=site,
        artifact_dir="/tmp/artifacts", revision="rev1", controls=True, src_roots=[src], tier="fast",
    )
    assert len(idx1) > 10
    # Every unique pinned file is hashed AT MOST ONCE across all generated cells in one generate() call.
    assert len(calls) == len(set(calls))

    # Mutating a pinned file between two separate generate() calls produces the fresh digest.
    first_m = json.loads(Path(idx1[0]["manifest"]).read_text())
    old_hash = first_m["arms"]["baseline"]["files"][str(target_stub.resolve())]
    target_stub.write_text("# modified stub content\n")

    out2 = tmp_path / "m2"
    idx2 = manifests.generate(
        "rms_norm", "qwen35", out2, python=sys.executable, site=site,
        artifact_dir="/tmp/artifacts", revision="rev1", controls=True, src_roots=[src], tier="fast",
    )
    second_m = json.loads(Path(idx2[0]["manifest"]).read_text())
    new_hash = second_m["arms"]["baseline"]["files"][str(target_stub.resolve())]
    assert new_hash != old_hash
    assert new_hash == hashlib.sha256(b"# modified stub content\n").hexdigest()


def test_contract_schema_loader_is_memoized():
    s1 = contract._load_schema("manifest.schema.json")
    s2 = contract._load_schema("manifest.schema.json")
    r1 = contract._load_schema("record.schema.json")
    r2 = contract._load_schema("record.schema.json")
    assert s1 is s2 and r1 is r2
    assert "streamed_for_fidelity" in r1["properties"]["output_validation"]["enum"]
    assert "inline_fidelity" in r1["properties"]["output_validation"]["enum"]


# --------------------------------------------------------------------------- 2. Universal cell input cache
def test_cell_input_cache_mmap_hit_digest_and_tamper_check(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    cache_dir = tmp_path / "cell_inputs"
    monkeypatch.setenv("KBENCH_CELL_INPUT_CACHE_DIR", str(cache_dir))

    case = {"model": "qwen35", "family": "rms_norm", "phase": "prefill", "mode": "F_inference",
            "instance": "hidden", "length": 64, "concurrency": 1, "width": 128}
    builds = []

    def builder():
        builds.append(1)
        g = torch.Generator(device="cpu").manual_seed(17)
        return {
            "x": torch.randn((64, 128), generator=g, dtype=torch.float32).to(torch.bfloat16),
            "weight": torch.randn((128,), generator=g, dtype=torch.float32).to(torch.bfloat16),
        }

    d0, dig0 = _input_cache.load_or_build_cell_inputs(case, 17, builder, tag="unit_rms", min_bytes=0)
    assert len(builds) == 1
    d1, dig1 = _input_cache.load_or_build_cell_inputs(case, 17, builder, tag="unit_rms", min_bytes=0)
    assert len(builds) == 1, "second call must hit mmap cache without rebuilding"
    assert dig1 == dig0
    assert all(torch.equal(d0[k], d1[k]) for k in d0)

    # Cache files must be read-only (0o444) and pass snapshot verification until tampered.
    pt_files = list(cache_dir.glob("*.pt"))
    assert len(pt_files) == 1
    assert (pt_files[0].stat().st_mode & 0o222) == 0
    snap = _input_cache.snapshot_cell_input_cache(cache_dir)
    _input_cache.verify_cell_input_cache(snap)

    # Tamper with file -> verify_cell_input_cache raises ValueError.
    os.chmod(pt_files[0], 0o644)
    with pt_files[0].open("ab") as f:
        f.write(b"tamper")
    with pytest.raises(ValueError, match="modified during run"):
        _input_cache.verify_cell_input_cache(snap)


def test_cell_kv_pages_cache_matches_uncached_stream(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    cache_dir = tmp_path / "kv_cache"
    monkeypatch.setenv("KBENCH_CELL_INPUT_CACHE_DIR", str(cache_dir))

    # Build + cache once, then hit cache on second call.
    res0 = _input_cache.load_or_build_cell_kv_pages(
        torch, kv_tokens=64, page_size=16, kv_heads=2, head_dim=32, seed=11, chunk=32, tag="unit_kv", min_bytes=0
    )
    res1 = _input_cache.load_or_build_cell_kv_pages(
        torch, kv_tokens=64, page_size=16, kv_heads=2, head_dim=32, seed=11, chunk=32, tag="unit_kv", min_bytes=0
    )
    assert res0 is not None and res1 is not None
    k0, v0, hex0 = res0
    k1, v1, hex1 = res1
    assert hex0 == hex1 and torch.equal(k0, k1) and torch.equal(v0, v1)

    # Compare bit-exact against uncached streaming generator.
    g = torch.Generator(device="cpu").manual_seed(11)
    h = hashlib.sha256()
    ks, vs = [], []
    for _ in range(2):
        kc = torch.randn((32, 2, 32), generator=g, dtype=torch.float32).to(torch.bfloat16)
        vc = torch.randn((32, 2, 32), generator=g, dtype=torch.float32).to(torch.bfloat16)
        h.update(kc.view(torch.uint8).numpy().tobytes())
        h.update(vc.view(torch.uint8).numpy().tobytes())
        ks.append(kc.view(2, 16, 2, 32))
        vs.append(vc.view(2, 16, 2, 32))
    assert hex0 == h.hexdigest()
    assert torch.equal(k0, torch.cat(ks, dim=0))
    assert torch.equal(v0, torch.cat(vs, dim=0))


# --------------------------------------------------------------------------- 3. Fast output digest & streaming fidelity
def test_fast_output_digest_bit_sensitivity_and_streaming_metrics_parity(tmp_path):
    torch = pytest.importorskip("torch")
    g = torch.Generator(device="cpu").manual_seed(42)
    a = torch.randn((17, 131), generator=g, dtype=torch.float32).to(torch.bfloat16)
    b = torch.randn((19,), generator=g, dtype=torch.float32)

    base = _input_cache.fast_output_digest((a, b))
    assert len(base) == 64 and base == _input_cache.fast_output_digest((a.clone(), b.clone()))

    # 1-bit LSB flip in BF16 changes digest.
    a_lsb = a.clone()
    bits = a_lsb.view(torch.uint16)
    bits[0, 0] = bits[0, 0] ^ 1
    assert _input_cache.fast_output_digest((a_lsb, b)) != base

    # +0.0 vs -0.0 bit flip changes digest.
    z_pos = torch.zeros((4, 4), dtype=torch.float32)
    z_neg = -z_pos
    assert _input_cache.fast_output_digest((z_pos,)) != _input_cache.fast_output_digest((z_neg,))

    # Element swap, shape change, dtype change, odd-byte uint8, empty tensor.
    swapped = torch.tensor([1.0, 2.0], dtype=torch.float32)
    assert _input_cache.fast_output_digest((swapped,)) != _input_cache.fast_output_digest((swapped.flip(0),))
    assert _input_cache.fast_output_digest((a.reshape(-1), b)) != base
    assert _input_cache.fast_output_digest((a.float(), b)) != base
    odd = torch.arange(7, dtype=torch.uint8)
    odd2 = odd.clone()
    odd2[6] ^= 1
    assert _input_cache.fast_output_digest((odd,)) != _input_cache.fast_output_digest((odd2,))
    assert len(_input_cache.fast_output_digest((torch.empty((0, 4), dtype=torch.bfloat16),))) == 64

    # Streaming numerical metrics match _metrics.numerical_metrics to FP64 machine epsilon.
    from tools.kernel_benchmark import _metrics as common
    a_noisy = (a.float() + 1e-3 * torch.randn(a.shape, generator=g)).to(torch.bfloat16)
    b_noisy = b + 1e-4 * torch.randn(b.shape, generator=g)
    ref_a = common.numerical_metrics(a, a_noisy)
    got_a = _input_cache.streaming_numerical_metrics(a, a_noisy, chunk_elems=128)
    for key in ("max_abs", "mae", "cosine", "actual_l2", "expected_l2"):
        assert got_a[key] == pytest.approx(ref_a[key], rel=1e-12, abs=1e-14), key
    assert got_a["finite"] == ref_a["finite"]
    assert got_a["count"] == ref_a["count"]
    assert got_a["max_abs_index"] == ref_a["max_abs_index"]

    # compare_tensor_sequences verifies expected_left_digest when provided.
    res = _input_cache.compare_tensor_sequences(
        (a, b), (a_noisy, b_noisy),
        {"mae": 1e-2, "cosine": 0.999},
        expected_left_digest=base,
    )
    assert res["passed"] and len(res["checks"]) == 2
    with pytest.raises(ValueError, match="candidate output digest mismatch"):
        _input_cache.compare_tensor_sequences(
            (a, b), (a_noisy, b_noisy),
            {"mae": 1e-2, "cosine": 0.999},
            expected_left_digest="00" * 32,
        )


def test_runner_stream_fidelity_pass_and_fail_skip_compare_subprocess(tmp_path):
    m = _base_manifest(rounds=4, invocations_per_sample=1)
    calls = []

    def exec_pass(cmd, log, timeout, env=None):
        calls.append(list(cmd))
        out = Path(cmd[cmd.index("--output") + 1])
        arm = cmd[cmd.index("--arm") + 1]
        r = int(cmd[cmd.index("--round") + 1])
        m_disk = json.loads(Path(cmd[cmd.index("--manifest") + 1]).read_text())
        if r == 0 and arm == "candidate":
            assert "--stream-fidelity" in cmd
            pt = out.parent / "cand-000.pt"
            pt.write_bytes(b"cand-bytes")
            rec = _make_receipt(m_disk, arm, r, [1.0, 1.0, 1.0], output_validation="streamed_for_fidelity", output_path=str(pt))
        elif r == 0 and arm == "baseline":
            assert "--compare-against" in cmd and "--fidelity-output" in cmd
            fid_path = Path(cmd[cmd.index("--fidelity-output") + 1])
            exp_out = runner.expected_outputs(m_disk["case"], m_disk["arms"]["candidate"]["provider"])
            limits = contract.fidelity_thresholds(m_disk["case"], m_disk["fidelity"])
            write_json(fid_path, {
                "passed": True,
                "checks": [
                    {"index": idx, "mae": 0.0, "cosine": 1.0, "finite": True,
                     "count": math.prod(o["shape"]), "thresholds": lim, "passed": True}
                    for idx, (o, lim) in enumerate(zip(exp_out, limits))
                ],
            })
            rec = _make_receipt(m_disk, arm, r, [1.0, 1.0, 1.0], output_validation="inline_fidelity", fidelity_path=fid_path)
        else:
            rec = _make_receipt(m_disk, arm, r, [1.0, 1.0, 1.0], output_validation="digest_only")
        write_json(out, rec)
        return {"returncode": 0, "timed_out": False}

    rep = runner.run(m, tmp_path / "run_pass", executor=exec_pass, stream_fidelity=True)
    assert rep["status"] == "diagnostic_complete", rep
    assert rep["validation"] == "full_output_round0"
    assert not any("--compare" in c for c in calls), "stream_fidelity must not spawn a --compare subprocess"
    assert not (tmp_path / "run_pass" / "cand-000.pt").exists(), "candidate .pt must be unlinked after passing fidelity"
    assert not (tmp_path / "run_pass" / "_inputs").exists(), "cell input cache must be cleaned up on exit"

    # Fail path retains candidate .pt and marks invalid_comparison.
    def exec_fail(cmd, log, timeout, env=None):
        out = Path(cmd[cmd.index("--output") + 1])
        arm = cmd[cmd.index("--arm") + 1]
        r = int(cmd[cmd.index("--round") + 1])
        m_disk = json.loads(Path(cmd[cmd.index("--manifest") + 1]).read_text())
        if r == 0 and arm == "candidate":
            pt = out.parent / "cand-000.pt"
            pt.write_bytes(b"cand-bytes")
            rec = _make_receipt(m_disk, arm, r, [1.0, 1.0, 1.0], output_validation="streamed_for_fidelity", output_path=str(pt))
        elif r == 0 and arm == "baseline":
            fid_path = Path(cmd[cmd.index("--fidelity-output") + 1])
            write_json(fid_path, {"passed": False, "checks": [{"index": 0, "mae": 0.5, "cosine": 0.1, "finite": True, "passed": False}]})
            rec = _make_receipt(m_disk, arm, r, [1.0, 1.0, 1.0], output_validation="inline_fidelity", fidelity_path=fid_path)
        else:
            rec = _make_receipt(m_disk, arm, r, [1.0, 1.0, 1.0], output_validation="digest_only")
        write_json(out, rec)
        return {"returncode": 0, "timed_out": False}

    rep_fail = runner.run(m, tmp_path / "run_fail", executor=exec_fail, stream_fidelity=True)
    assert rep_fail["status"] == "invalid_comparison"
    assert (tmp_path / "run_fail" / "cand-000.pt").exists(), "candidate .pt must be retained when fidelity fails"


# --------------------------------------------------------------------------- 4. Folded Round-0 inline calibration
def test_runner_inline_calibrate_skips_calibrate_subprocesses_and_promotes_k(tmp_path):
    m = _base_manifest(rounds=4, invocations_per_sample="auto")
    calls = []

    def exec_inline(cmd, log, timeout, env=None):
        calls.append(list(cmd))
        out = Path(cmd[cmd.index("--output") + 1])
        arm = cmd[cmd.index("--arm") + 1]
        r = int(cmd[cmd.index("--round") + 1])
        m_disk = json.loads(Path(cmd[cmd.index("--manifest") + 1]).read_text())
        ov = "output_budget_exceeded" if r == 0 else "digest_only"
        if r == 0 and arm == "candidate":
            assert m_disk["measurement"]["invocations_per_sample"] == "auto"
            m_resolved = {**m_disk, "measurement": {**m_disk["measurement"], "invocations_per_sample": 12}}
            rec = _make_receipt(
                m_resolved, arm, r, [2.0, 2.0, 2.0],
                output_validation=ov,
                invocations_per_sample=12,
                calibration_pilot={"median_ms": 0.85, "invocations_per_sample": 12, "pilot_k": 16},
                manifest_sha=digest(m_resolved),
            )
        else:
            assert m_disk["measurement"]["invocations_per_sample"] == 12
            rec = _make_receipt(m_disk, arm, r, [2.0, 2.0, 2.0], output_validation=ov, invocations_per_sample=12)
        write_json(out, rec)
        return {"returncode": 0, "timed_out": False}

    rep = runner.run(m, tmp_path / "inline_cal", executor=exec_inline, inline_calibrate=True)
    assert rep["status"] == "diagnostic_complete", rep
    assert not any("--calibrate" in c for c in calls), "inline_calibrate must eliminate --calibrate subprocesses"
    assert len(calls) == 8  # 4 pairs x 2 arms, zero calibrate/compare subprocesses
    saved_m = json.loads((tmp_path / "inline_cal" / "manifest.json").read_text())
    assert saved_m["measurement"]["invocations_per_sample"] == 12
    assert rep["manifest_sha256"] == digest(saved_m)
    assert rep["calibration"]["mode"] == "inline_round0"
    assert rep["calibration"]["invocations_per_sample"] == 12


# --------------------------------------------------------------------------- 5. fast max_rounds cap & adaptive CI early-stop
def test_runner_max_rounds_cap_and_adaptive_ci_width_early_stop(tmp_path):
    # (a) M<=2048 cell has planned rounds=16; fast caps at 6 without modifying manifest.json,
    #     and clean parity (CI width <= 0.015) early-stops at 4 pairs (never 3).
    m = _base_manifest(rounds=16, invocations_per_sample=1)
    calls_clean = []

    def exec_clean(cmd, log, timeout, env=None):
        calls_clean.append(list(cmd))
        out = Path(cmd[cmd.index("--output") + 1])
        arm = cmd[cmd.index("--arm") + 1]
        r = int(cmd[cmd.index("--round") + 1])
        m_disk = json.loads(Path(cmd[cmd.index("--manifest") + 1]).read_text())
        s = [1.000, 1.001, 1.000] if arm == "candidate" else [1.000, 1.000, 1.001]
        write_json(out, _make_receipt(m_disk, arm, r, s, output_validation="output_budget_exceeded" if r == 0 else "digest_only"))
        return {"returncode": 0, "timed_out": False}

    rep_clean = runner.run(
        m, tmp_path / "clean", executor=exec_clean,
        adaptive_rounds=3, adaptive_band=(0.97, 1.03), adaptive_ci_width=0.015, max_rounds=6,
    )
    assert rep_clean["status"] == "diagnostic_complete", rep_clean
    assert rep_clean["capped_rounds"] == 6
    assert rep_clean["early_stopped_rounds"] == 4
    assert rep_clean["early_stopped_reason"] == "ci_width"
    assert len(rep_clean["pairs"]) == 4
    # Manifest rounds stayed 16 (zero manifest digest drift!).
    assert json.loads((tmp_path / "clean" / "manifest.json").read_text())["measurement"]["rounds"] == 16

    # (b) Noisy parity cell (CI width > 0.015) must NOT early-stop at 4, runs all max_rounds=6.
    noisy_cand = [[0.96, 0.96, 0.96], [1.04, 1.04, 1.04], [0.97, 0.97, 0.97],
                  [1.03, 1.03, 1.03], [0.98, 0.98, 0.98], [1.02, 1.02, 1.02]]

    def exec_noisy(cmd, log, timeout, env=None):
        out = Path(cmd[cmd.index("--output") + 1])
        arm = cmd[cmd.index("--arm") + 1]
        r = int(cmd[cmd.index("--round") + 1])
        m_disk = json.loads(Path(cmd[cmd.index("--manifest") + 1]).read_text())
        s = noisy_cand[r] if arm == "candidate" else [1.0, 1.0, 1.0]
        write_json(out, _make_receipt(m_disk, arm, r, s, output_validation="output_budget_exceeded" if r == 0 else "digest_only"))
        return {"returncode": 0, "timed_out": False}

    rep_noisy = runner.run(
        m, tmp_path / "noisy", executor=exec_noisy,
        adaptive_rounds=3, adaptive_band=(0.97, 1.03), adaptive_ci_width=0.015, max_rounds=6,
    )
    assert rep_noisy["status"] == "diagnostic_complete", rep_noisy
    assert rep_noisy["capped_rounds"] == 6
    assert "early_stopped_rounds" not in rep_noisy
    assert len(rep_noisy["pairs"]) == 6

    # (c) Controls NEVER early-stop on adaptive_ci_width, only respect max_rounds=6.
    m_aa = _base_manifest(rounds=16, invocations_per_sample=1, control="aa")
    rep_aa = runner.run(
        m_aa, tmp_path / "aa_ctrl", executor=exec_clean,
        adaptive_rounds=3, adaptive_band=(0.97, 1.03), adaptive_ci_width=0.015, max_rounds=6,
    )
    assert rep_aa["status"] == "diagnostic_complete", rep_aa
    assert "early_stopped_rounds" not in rep_aa
    assert len(rep_aa["pairs"]) == 6

    # (d) campaign.classify rejects partial_validation as terminal, and for full_output_round0
    #     accepts capped/early-stopped run for fast tier while rejecting it for full tier.
    camp_cfg = {"live_window_s": 1800, "retry_statuses": [], "retry_errors": []}
    src_m = {"manifest": m}
    st_partial = campaign.classify(tmp_path / "clean", src_m, camp_cfg, 1000.0, require_full_rounds=False)
    assert st_partial["kind"] == "terminal" and st_partial["status"] == "partial_validation" and st_partial["partial"] is True
    clean_rep_path = tmp_path / "clean" / "report.json"
    clean_rep = json.loads(clean_rep_path.read_text())
    clean_rep["validation"] = "full_output_round0"
    write_json(clean_rep_path, clean_rep)
    assert campaign.classify(tmp_path / "clean", src_m, camp_cfg, 1000.0, require_full_rounds=False)["kind"] == "complete"
    st_full = campaign.classify(tmp_path / "clean", src_m, camp_cfg, 1000.0, require_full_rounds=True)
    assert st_full["kind"] == "stale" and "full tier requires full rounds" in st_full["reason"]


# --------------------------------------------------------------------------- 6. QuACK cell cache, fast source check, make_flush
def test_runner_quack_cell_cache_and_fast_source_check(tmp_path):
    m = _base_manifest(rounds=4, invocations_per_sample=1)
    seen = []

    def exec_track(cmd, log, timeout, env=None):
        out = Path(cmd[cmd.index("--output") + 1])
        arm = cmd[cmd.index("--arm") + 1]
        r = int(cmd[cmd.index("--round") + 1])
        m_disk = json.loads(Path(cmd[cmd.index("--manifest") + 1]).read_text())
        seen.append({
            "round": r,
            "arm": arm,
            "quack_dir": env.get("QUACK_CACHE_DIR"),
            "quack_auto": env.get("QUACK_CACHE_AUTOTUNING"),
            "has_r0_sources": "--round0-sources" in cmd,
        })
        rec = _make_receipt(
            m_disk, arm, r, [1.0, 1.0, 1.0],
            output_validation="output_budget_exceeded" if r == 0 else "digest_only",
            loaded_sources={"/fake/mod.py": "55" * 32},
            loaded_source_stats={"/fake/mod.py": [128, 123456789]},
        )
        write_json(out, rec)
        return {"returncode": 0, "timed_out": False}

    run_dir = tmp_path / "quack_src"
    rep = runner.run(m, run_dir, executor=exec_track, quack_cell_cache=True, fast_source_check=True)
    assert rep["status"] == "diagnostic_complete", rep
    r0 = [s for s in seen if s["round"] == 0]
    r1plus = [s for s in seen if s["round"] > 0]
    assert all(s["quack_auto"] == "1" and s["quack_dir"].endswith(f"/_quack_cache/{s['arm']}") for s in r0)
    assert all(s["quack_auto"] == "1" and s["quack_dir"].endswith(f"/_quack_cache/{s['arm']}") for s in r1plus)
    assert all(not s["has_r0_sources"] for s in r0)
    assert all(s["has_r0_sources"] for s in r1plus)
    assert not (run_dir / "_quack_cache").exists()
    assert not (run_dir / "_round0_sources.json").exists()

    # With quack_cell_cache=False, autotune caching stays disabled across all rounds.
    seen_off = []

    def exec_off(cmd, log, timeout, env=None):
        out = Path(cmd[cmd.index("--output") + 1])
        arm = cmd[cmd.index("--arm") + 1]
        r = int(cmd[cmd.index("--round") + 1])
        m_disk = json.loads(Path(cmd[cmd.index("--manifest") + 1]).read_text())
        seen_off.append({"round": r, "quack_auto": env.get("QUACK_CACHE_AUTOTUNING"), "quack_dir": env.get("QUACK_CACHE_DIR")})
        write_json(out, _make_receipt(m_disk, arm, r, [1.0, 1.0, 1.0], output_validation="output_budget_exceeded" if r == 0 else "digest_only"))
        return {"returncode": 0, "timed_out": False}

    rep_off = runner.run(m, tmp_path / "quack_off", executor=exec_off, quack_cell_cache=False)
    assert rep_off["status"] == "diagnostic_complete"
    assert all(s["quack_auto"] == "0" for s in seen_off)
    assert all(not (s["quack_dir"] or "").endswith(("/candidate", "/baseline")) for s in seen_off)


def test_worker_imported_sources_reuses_round0_stat_and_catches_edit(tmp_path, monkeypatch):
    mod_file = tmp_path / "fake_triton_mod.py"
    mod_file.write_text("x = 1\n")
    fake_mod = types.ModuleType("triton._unit_wave_f_fake")
    fake_mod.__file__ = str(mod_file)
    monkeypatch.setitem(sys.modules, "triton._unit_wave_f_fake", fake_mod)

    # Round 0: hashes all files and returns stats.
    h0, s0 = worker.imported_sources(return_stats=True)
    key = str(mod_file.resolve())
    assert key in h0 and key in s0
    r0_cache = {p: {"sha256": h0[p], "stat": s0[p]} for p in h0.keys() & s0.keys()}

    # Round 1 with unchanged file: sha256 must NOT be called for key.
    hashed = []
    real_sha = worker.sha256

    def spy_sha(path):
        hashed.append(str(Path(path).resolve()))
        return real_sha(path)

    monkeypatch.setattr(worker, "sha256", spy_sha)
    h1, _ = worker.imported_sources(r0_cache, return_stats=True)
    assert h1[key] == h0[key]
    assert key not in hashed

    # Mutate file -> stat changes -> sha256 IS called and detects the new digest.
    mod_file.write_text("x = 2000\n")
    h2, _ = worker.imported_sources(r0_cache, return_stats=True)
    assert key in hashed and h2[key] != h0[key]


def test_make_flush_is_cheap_deterministic_and_non_constant():
    torch = pytest.importorskip("torch")

    class _CpuTorch:
        float32 = torch.float32
        int64 = torch.int64

        @staticmethod
        def arange(*args, device=None, **kw):
            del device
            return torch.arange(*args, device="cpu", **kw)

        @staticmethod
        def empty(*args, device=None, **kw):
            del device
            return torch.empty(*args, device="cpu", **kw)

        @staticmethod
        def zeros(*args, device=None, **kw):
            del device
            return torch.zeros(*args, device="cpu", **kw)

        @staticmethod
        def sum(t, dim=0, out=None):
            return torch.sum(t, dim=dim, out=out)

    # Test both multi-tile + remainder (10000 words = 2*4096 + 1808) and sub-tile (128 words).
    fn1, (b1, sink1) = measurement.make_flush(_CpuTorch, 40000)
    fn2, (b2, sink2) = measurement.make_flush(_CpuTorch, 40000)
    assert b1.dtype == torch.float32 and b1.numel() == 10000
    assert torch.equal(b1, b2)
    assert float(b1.min()) >= 0.5 and float(b1.max()) < 1.5
    assert not torch.equal(b1[:64], b1[64:128])
    fn1()
    fn2()
    assert torch.equal(sink1, sink2) and float(sink1) > 0.0
    _, (small, _) = measurement.make_flush(_CpuTorch, 512)
    assert small.numel() == 128 and torch.equal(small, b1[:128])


# --------------------------------------------------------------------------- 7. Consolidated TOMLs & --tier CLI
def test_consolidated_campaign_tomls_dynamic_repo_root_and_tier_cli():
    camp_dir = BENCH_DIR / "campaigns"
    tomls = sorted(p.name for p in camp_dir.glob("*.toml"))
    assert tomls == ["deepseek_v41.toml", "gemma4.toml", "glm5.toml", "inkling2.toml", "qwen35.toml", "qwen38.toml", "qwen4_35b.toml"]

    for name in tomls:
        text = (camp_dir / name).read_text()
        assert "/mnt/bn/" not in text, f"{name} must not hardcode host repo_root"
        cfg = campaign.load_config(camp_dir / name)
        assert cfg["campaign"]["repo_root"] == str(REPO_ROOT.resolve())

    # CLI parses --tier fast|full and fast-tier knobs cleanly.
    a_fast = build_parser().parse_args(["campaign", "--config", str(camp_dir / "qwen38.toml"), "--tier", "fast", "--fast-max-rounds", "6"])
    assert a_fast.tier == "fast" and a_fast.fast_max_rounds == 6

    # _cell_run_cmd emits fast flags ONLY on tier="fast", and adaptive flags ONLY on regular cells (never controls).
    cfg_fast = campaign.load_config(camp_dir / "qwen38.toml", tier="fast")
    cfg_full = campaign.load_config(camp_dir / "qwen38.toml", tier="full")
    eng_fast = campaign.Campaign(cfg_fast, campaign.Host(), lambda _m: None)
    eng_full = campaign.Campaign(cfg_full, campaign.Host(), lambda _m: None)

    cmd_fast_cell = eng_fast._cell_run_cmd("/py", cfg_fast["families"][0], "cell", "/m.json", "/out")
    cmd_fast_ctrl = eng_fast._cell_run_cmd("/py", cfg_fast["families"][0], "control", "/m.json", "/out")
    cmd_full_cell = eng_full._cell_run_cmd("/py", cfg_full["families"][0], "cell", "/m.json", "/out")

    for flag in ("--inline-calibrate", "--stream-fidelity", "--quack-cell-cache", "--fast-source-check", "--max-rounds"):
        assert flag in cmd_fast_cell
        assert flag in cmd_fast_ctrl
        assert flag not in cmd_full_cell
    assert "--adaptive-rounds" in cmd_fast_cell and "--adaptive-ci-width" in cmd_fast_cell
    assert "--adaptive-rounds" not in cmd_fast_ctrl and "--adaptive-ci-width" not in cmd_fast_ctrl
    assert "--adaptive-rounds" not in cmd_full_cell and "--adaptive-ci-width" not in cmd_full_cell


# --------------------------------------------------------------------------- 8. Wave-H polish: inline calibration, reuse, tier isolation
def test_inline_calibration_uses_final_warmup_and_guards_k_cap(tmp_path, monkeypatch):
    import contextlib
    from tools.kernel_benchmark.adapters import Prepared

    state = {"warmup_ms": 0.05, "full_ms": 0.05, "ctrl_ms": 0.0, "mono_step": 0}

    class _FakeBuf:
        def __init__(self, nbytes=1024, val=1.0):
            self.nbytes = nbytes
            self.val = val
            self.device = "cuda:0"
            self.is_cuda = True

        def data_ptr(self):
            return id(self)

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
            self.val = other.val if isinstance(other, _FakeBuf) else float(other)
            return self

        def clone(self):
            return _FakeBuf(self.nbytes, self.val)

        def detach(self):
            return self

        def contiguous(self):
            return self

    class _FakeGraph:
        def __init__(self):
            self.fns = []
            self.invocations = 0

        def replay(self):
            for fn in self.fns:
                fn()

    active_graph = [None]

    class _FakeGraphCtx:
        def __init__(self, g, stream=None):
            self.g = g

        def __enter__(self):
            active_graph[0] = self.g
            return self.g

        def __exit__(self, *exc):
            active_graph[0] = None

    class _FakeEvent:
        def __init__(self, enable_timing=False):
            pass

        def record(self, stream=None):
            pass

        def synchronize(self):
            pass

        def elapsed_time(self, other):
            return state["warmup_ms"]

    fake_cuda = types.SimpleNamespace(
        current_device=lambda: 0,
        get_device_properties=lambda _: types.SimpleNamespace(l2_cache_size=4096),
        Stream=lambda: types.SimpleNamespace(wait_stream=lambda _s: None),
        current_stream=lambda: types.SimpleNamespace(wait_stream=lambda _s: None),
        stream=lambda _s: contextlib.nullcontext(),
        synchronize=lambda: None,
        memory_allocated=lambda: 4096,
        max_memory_allocated=lambda: 4096,
        memory_reserved=lambda: 8192,
        reset_peak_memory_stats=lambda: None,
        CUDAGraph=_FakeGraph,
        graph=_FakeGraphCtx,
        Event=_FakeEvent,
    )
    fake_torch = types.ModuleType("torch")
    fake_torch.float32 = "float32"
    fake_torch.cuda = fake_cuda
    fake_torch.inference_mode = lambda *a, **k: contextlib.nullcontext()
    fake_torch.randn = lambda shape, device=None, dtype=None: _FakeBuf(int(shape[0]) * 4)
    fake_torch.zeros = lambda shape, device=None, dtype=None: _FakeBuf(max(4, (int(shape[0]) if shape else 1) * 4))
    fake_torch.sum = lambda buf, dim=0, out=None: out

    in0 = _FakeBuf(4096, 1.0)

    def body():
        out = _FakeBuf(2048, in0.val)
        if active_graph[0] is not None:
            active_graph[0].invocations += 1
            active_graph[0].fns.append(lambda out=out: setattr(out, "val", in0.val))
        return (out,)

    prepared = Prepared(body, {"x": in0}, in0, {}, "src.py", "dig", runs=[body], mutable_inputs=[in0], all_inputs=[{"x": in0}])

    import tools.kernel_benchmark._metrics as qual_common
    monkeypatch.setattr(qual_common, "byte_metrics", lambda a, b: {"exact": a.val == b.val, "equal": 2048, "total": 2048})
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(
        measurement, "replay_ms",
        lambda _t, g, _s: (state["full_ms"] * max(1, g.invocations)) if g.fns else (state["ctrl_ms"] * max(1, g.invocations)),
    )
    # Simulate a huge 30s JIT/AOT compile spike in warmup_s while final warmup call is fast (0.05 ms).
    mono_vals = iter([0.0, 30.0] * 10)
    monkeypatch.setattr(measurement.time, "monotonic", lambda: next(mono_vals))

    # (a) JIT compile spike in warmup_s must NOT force pilot_k=1 when last_warmup_ms is fast (0.05 ms).
    cfg = {"cache_policy": "hot", "warmup": 3, "samples": 3, "invocations_per_sample": "auto", "target_sample_ms": 10.0}
    res_fast, _ = measurement.measure(prepared, cfg, collect_route=False)
    cal = res_fast["calibration_pilot"]
    assert res_fast["warmup_s"] == pytest.approx(30.0)
    assert cal["last_warmup_ms"] == pytest.approx(0.05)
    assert cal["pilot_invocations"] == 16
    assert cal["target_sample_ms"] == pytest.approx(measurement.INLINE_CALIBRATE_TARGET_MS)
    assert cal["max_invocations"] == measurement.INLINE_CALIBRATE_MAX_K
    # ceil(3.0 / 0.05) == 60 (bounded by inline_target_ms=3.0, not 10.0 -> 200)
    assert res_fast["invocations_per_sample"] == 60

    # (b) Ultra-fast candidate (0.002 ms) must be capped at INLINE_CALIBRATE_MAX_K (256) so slower baseline isn't oversized.
    state.update(warmup_ms=0.002, full_ms=0.002, ctrl_ms=0.0)
    res_cap, _ = measurement.measure(prepared, cfg, collect_route=False)
    assert res_cap["calibration_pilot"]["pilot_invocations"] == 16
    assert res_cap["invocations_per_sample"] == measurement.INLINE_CALIBRATE_MAX_K

    # (c) Slow steady-state final warmup (5.0 ms >= 2.0 ms) picks pilot_k=1 and k=1.
    state.update(warmup_ms=5.0, full_ms=5.0, ctrl_ms=0.0)
    res_slow, _ = measurement.measure(prepared, cfg, collect_route=False)
    assert res_slow["calibration_pilot"]["pilot_invocations"] == 1
    assert res_slow["invocations_per_sample"] == 1

    # (d) Non-positive pilot difference (f - c <= 0) falls back to last_warmup_ms instead of exploding to max K.
    state.update(warmup_ms=0.5, full_ms=0.4, ctrl_ms=10.0)
    res_neg, _ = measurement.measure(prepared, {**cfg, "cache_policy": "cold_l2", "flush_bytes": 8192}, collect_route=False)
    assert res_neg["calibration_pilot"]["pilot_median_ms"] == pytest.approx(0.5)
    assert res_neg["invocations_per_sample"] == 6  # ceil(3.0 / 0.5)

    # (e) runner.run(..., inline_calibrate=True) rejects candidate K exceeding INLINE_CALIBRATE_MAX_K.
    m = _base_manifest(rounds=4, invocations_per_sample="auto")

    def exec_oversized(cmd, log, timeout, env=None):
        out = Path(cmd[cmd.index("--output") + 1])
        arm = cmd[cmd.index("--arm") + 1]
        r = int(cmd[cmd.index("--round") + 1])
        m_disk = json.loads(Path(cmd[cmd.index("--manifest") + 1]).read_text())
        k_bad = measurement.INLINE_CALIBRATE_MAX_K + 1
        m_res = {**m_disk, "measurement": {**m_disk["measurement"], "invocations_per_sample": k_bad}}
        rec = _make_receipt(
            m_res, arm, r, [1.0, 1.0, 1.0],
            output_validation="output_budget_exceeded",
            invocations_per_sample=k_bad,
            manifest_sha=digest(m_res),
        )
        write_json(out, rec)
        return {"returncode": 0, "timed_out": False}

    rep_bad = runner.run(m, tmp_path / "inline_bad_k", executor=exec_oversized, inline_calibrate=True)
    assert rep_bad["status"] == "incomplete"
    assert rep_bad["failures"]
    assert "inline calibration produced invalid invocations_per_sample" in rep_bad["failures"][0]["error"]


def test_attention_leaves_rms_norm_reuse_and_explicit_memory_accounting(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from tools.kernel_benchmark import adapters, attention, leaves, registry, rms_norm

    # 1. attention.build_arm_inputs uses _input_cache.py across both arms and preserves exact digest parity.
    cache_dir = tmp_path / "attn_cache"
    case_attn = {
        "family": "attention", "model": "qwen35", "phase": "prefill", "mode": "F+B",
        "instance": "train", "length": 32, "concurrency": 1, "width": 256,
    }
    monkeypatch.setenv("KBENCH_CELL_INPUT_CACHE_MIN_BYTES", "0")
    monkeypatch.setenv("KBENCH_CELL_INPUT_CACHE_DIR", "0")
    uncached_d, uncached_dig = attention.build_arm_inputs(torch, case_attn, attention.CANDIDATE, 19, "cpu")
    monkeypatch.setenv("KBENCH_CELL_INPUT_CACHE_DIR", str(cache_dir))
    first_d, first_dig = attention.build_arm_inputs(torch, case_attn, attention.CANDIDATE, 19, "cpu")
    calls = []
    real_build = attention._build_logical_host

    def spy_build(*a, **kw):
        calls.append(1)
        return real_build(*a, **kw)

    monkeypatch.setattr(attention, "_build_logical_host", spy_build)
    hit_d, hit_dig = attention.build_arm_inputs(torch, case_attn, attention.FA4_GATED, 19, "cpu")
    assert calls == [], "second attention arm must hit _input_cache without rebuilding logical host"
    assert uncached_dig == first_dig == hit_dig
    assert all(torch.equal(uncached_d[k], hit_d[k]) for k in ("q", "gate", "do", "k", "v"))
    pts = list(cache_dir.glob("*.pt"))
    assert len(pts) == 1 and (pts[0].stat().st_mode & 0o222) == 0

    # 2. leaves.make_inputs & rms_norm.make_rms_inputs round-trip through _input_cache.py with exact digest parity.
    leaf_cache = tmp_path / "leaf_cache"
    leaf_case = {
        "family": "fused_add_norm", "model": "qwen35", "phase": "prefill", "mode": "F_inference",
        "instance": "add_norm", "length": 32, "concurrency": 1, "width": 2048, "rows_per_token": 1,
    }
    monkeypatch.setenv("KBENCH_CELL_INPUT_CACHE_DIR", str(leaf_cache))
    l0, ldig0 = _input_cache.load_or_build_cell_inputs(leaf_case, 5, lambda: leaves.make_inputs(leaf_case, 5), tag="qwen35_fused_add_norm", min_bytes=0)
    l1, ldig1 = _input_cache.load_or_build_cell_inputs(leaf_case, 5, lambda: leaves.make_inputs(leaf_case, 5), tag="qwen35_fused_add_norm", min_bytes=0)
    assert ldig0 == ldig1 and all(torch.equal(l0[k], l1[k]) for k in l0)

    rms_case = {
        "family": "rms_norm", "model": "gemma4", "phase": "prefill", "mode": "F+B",
        "instance": "hidden", "length": 32, "concurrency": 1, "width": 256, "rows_per_token": 1,
    }
    r0, rdig0 = _input_cache.load_or_build_cell_inputs(rms_case, 7, lambda: rms_norm.make_rms_inputs(rms_case, 7), tag="gemma4_rms_norm", min_bytes=0)
    r1, rdig1 = _input_cache.load_or_build_cell_inputs(rms_case, 7, lambda: rms_norm.make_rms_inputs(rms_case, 7), tag="gemma4_rms_norm", min_bytes=0)
    assert rdig0 == rdig1 and all(torch.equal(r0[k], r1[k]) for k in r0)

    # 3. rms_norm.py / moe.py own their symbols cleanly (zero legacy re-exports or pilot fallback in adapters.py).
    for sym in (
        "QWEN35_EPS", "_Ctx", "bind_qwen35", "bind_rms", "bind_gemma4_rms", "bind_qwen38_rms",
        "qwen35_rms_provider_modules", "gemma4_rms_provider_modules", "qwen38_rms_provider_modules",
    ):
        assert hasattr(rms_norm, sym) and not hasattr(adapters, sym)
    for dead_sym in ("MODULES", "bind_moe", "moe_provider_modules"):
        assert not hasattr(adapters, dead_sym)
    for model in ("qwen35", "gemma4", "qwen38", "glm5", "inkling2"):
        e = registry.ENTRIES[("rms_norm", model)]
        assert e["prepare"] == "rms_norm:prepare"
        assert e["provider_modules"].startswith("rms_norm:")
    assert registry.ENTRIES[("moe", "qwen35")]["provider_modules"] == "moe:provider_modules"
    assert registry.ENTRIES[("moe", "qwen35")]["bind"] == "moe:bind_moe"
    for key, e in registry.ENTRIES.items():
        assert "prepare" in e and "provider_modules" in e, f"{key} missing prepare/provider_modules hook"

    # 4. Zero closure scraping in adapters.py and zero legacy KBENCH_*_INPUT_CACHE_DIR in tools/kernel_benchmark/.
    adapters_src = (BENCH_DIR / "adapters.py").read_text()
    assert "__closure__" not in adapters_src and "co_freevars" not in adapters_src
    for py_path in sorted(BENCH_DIR.glob("*.py")):
        src = py_path.read_text()
        for legacy_env in ("KBENCH_MOE_INPUT_CACHE_DIR", "KBENCH_LINEAR_INPUT_CACHE_DIR", "KBENCH_GDN_INPUT_CACHE_DIR"):
            assert legacy_env not in src, f"{py_path.name} still references legacy {legacy_env}"

    # 5. Explicit Prepared fields (reset_buffers / prepared_buffers / saved_states / workspaces) account accurately.
    x0 = torch.zeros((8, 16), dtype=torch.bfloat16)     # 256 B
    x1 = torch.zeros((8, 16), dtype=torch.bfloat16)     # 256 B
    rst0 = torch.zeros((4, 16), dtype=torch.bfloat16)   # 128 B
    rst1 = torch.zeros((4, 16), dtype=torch.bfloat16)   # 128 B
    buf0 = torch.zeros((2, 16), dtype=torch.bfloat16)   # 64 B
    buf1 = torch.zeros((2, 16), dtype=torch.bfloat16)   # 64 B
    sav0 = torch.zeros((8,), dtype=torch.float32)       # 32 B
    sav1 = torch.zeros((8,), dtype=torch.float32)       # 32 B
    ws = torch.zeros((1024,), dtype=torch.uint8)        # 1024 B (excluded)
    secret = torch.zeros((512,), dtype=torch.float32)   # 2048 B (closed over only -> must NOT be scraped)
    r_fn = lambda: (x0, secret)
    p = adapters.Prepared(
        r_fn, {"x": x0}, x0, {}, "src.py", "dig",
        runs=[r_fn, r_fn],
        mutable_inputs=[x0, x1],
        all_inputs=[{"x": x0}, {"x": x1}],
        saved_states=[sav0, sav1],
        reset_buffers=[rst0, rst1],
        prepared_buffers=[buf0, buf1],
        workspaces=ws,
    )
    foot = adapters.prepared_memory_footprint(p)
    assert foot["single_input_bytes"] == 256
    assert foot["saved_state_bytes"] == 32
    assert foot["prepared_tensors_bytes"] == 2 * (256 + 128 + 64 + 32)


def test_tier_override_isolates_gemma4_and_qwen38_from_full_results_and_cli_dir_overrides(tmp_path):
    from tools.kernel_benchmark import coverage

    camp_dir = BENCH_DIR / "campaigns"
    # 1. gemma4.toml --tier fast NEVER touches ${KBENCH_ROOT}/gemma4/{runs,manifests} or results/kernel_benchmark/gemma4/.
    g4_full = campaign.load_config(camp_dir / "gemma4.toml")
    g4_fast = campaign.load_config(camp_dir / "gemma4.toml", tier="fast")
    for ff, fl in zip(g4_fast["families"], g4_full["families"], strict=True):
        assert "/runs_fast/" in ff["runs_dir"] and "/runs/" in fl["runs_dir"]
        assert "/manifests_fast/" in ff["manifests_dir"] and "/manifests/" in fl["manifests_dir"]
        assert ff["artifact_dir"].endswith("/artifacts_fast") and fl["artifact_dir"].endswith("/artifacts")
        assert "gemma4_fast/" in ff["results_dir"] and "gemma4/" in fl["results_dir"]
        for key in ("runs_dir", "manifests_dir", "artifact_dir", "results_dir"):
            p_fast, p_full = Path(ff[key]).resolve(), Path(fl[key]).resolve()
            assert p_fast != p_full and not p_fast.is_relative_to(p_full) and not p_full.is_relative_to(p_fast)
    assert g4_fast["campaign"]["log_dir"].endswith("/logs_fast")
    assert g4_full["campaign"]["log_dir"].endswith("/logs")

    # 2. qwen38.toml --tier fast and qwen35.toml --tier fast also isolate sibling tier roots.
    q38_full = campaign.load_config(camp_dir / "qwen38.toml")
    q38_fast = campaign.load_config(camp_dir / "qwen38.toml", tier="fast")
    assert q38_fast["families"][0]["runs_dir"] != q38_full["families"][0]["runs_dir"]
    assert q38_fast["families"][0]["results_dir"] != q38_full["families"][0]["results_dir"]
    assert q38_fast["families"][0]["runs_dir"].startswith(f"{campaign._resolve_kbench_root()}/qwen38/")
    assert q38_fast["campaign"]["log_dir"].startswith(f"{campaign._resolve_kbench_root()}/qwen38/")

    q35_full_native = campaign.load_config(camp_dir / "qwen35.toml")
    q35_full_same = campaign.load_config(camp_dir / "qwen35.toml", tier="full")
    q35_fast_ov = campaign.load_config(camp_dir / "qwen35.toml", tier="fast")
    # Passing the same tier as already configured keeps native paths unchanged; switching isolates them.
    assert q35_full_native["campaign"]["tier"] == "full"
    assert q35_full_same["families"][0]["runs_dir"] == q35_full_native["families"][0]["runs_dir"]
    assert q35_fast_ov["families"][0]["runs_dir"] != q35_full_native["families"][0]["runs_dir"]
    assert "/runs_fast/" in q35_fast_ov["families"][0]["runs_dir"]
    assert q35_fast_ov["campaign"]["log_dir"].endswith("/logs_fast")

    # 3. coverage.scan_runs on full runs root NEVER picks up a fast run in sibling runs_fast root.
    full_root = tmp_path / "gemma4" / "runs"
    fast_root = tmp_path / "gemma4" / "runs_fast"
    (full_root / "rms_norm").mkdir(parents=True)
    (fast_root / "rms_norm" / "cell-fast").mkdir(parents=True)
    write_json(fast_root / "rms_norm" / "cell-fast" / "report.json", {"status": "diagnostic_complete", "case": {"cell_id": "x"}})
    assert coverage.scan_runs(full_root) == {}

    # 4. Explicit CLI --runs-dir / --manifests-dir / --results-dir rebase all family output dirs cleanly.
    parsed = build_parser().parse_args([
        "campaign", "--config", str(camp_dir / "gemma4.toml"), "--tier", "fast",
        "--runs-dir", str(tmp_path / "custom_runs"),
        "--manifests-dir", str(tmp_path / "custom_manifests"),
        "--results-dir", str(tmp_path / "custom_results"),
    ])
    rebased = campaign.load_config(
        camp_dir / "gemma4.toml",
        tier=parsed.tier,
        runs_dir=parsed.runs_dir,
        manifests_dir=parsed.manifests_dir,
        results_dir=parsed.results_dir,
    )
    for fam in rebased["families"]:
        assert Path(fam["runs_dir"]).is_relative_to(tmp_path / "custom_runs")
        assert Path(fam["manifests_dir"]).is_relative_to(tmp_path / "custom_manifests")
        assert Path(fam["results_dir"]).is_relative_to(tmp_path / "custom_results")
        assert not fam["runs_dir"].startswith(f"{campaign._resolve_kbench_root()}/gemma4/runs/")
    # Distinct families remain separated under the custom roots (e.g. moe_infer keeps its leaf subdir name).
    assert len({f["runs_dir"] for f in rebased["families"]}) == len(rebased["families"])
    assert len({f["results_dir"] for f in rebased["families"]}) == len(rebased["families"])


def test_all_registered_entries_generate_valid_fast_manifests_and_qwen35_dry_run(tmp_path, monkeypatch):
    import sys
    from tools.kernel_benchmark import attention, contract, manifests, registry
    from _kbench_helpers import dry_run_args, dry_run_host, stub_full_site_and_fla

    site, _fla = stub_full_site_and_fla(tmp_path, monkeypatch)

    # Every registered (family, model) entry generates valid fast-tier manifests (zero dead pilot stubs).
    assert set(registry.ENTRIES) == set(registry.GENERATES)
    assert len(registry.ENTRIES) >= 30
    assert ("rms_norm", "glm5") in registry.ENTRIES
    assert ("rms_norm", "inkling2") in registry.ENTRIES
    assert ("selected_head", "glm5") in registry.ENTRIES
    for fam, mod in sorted(registry.GENERATES):
        idx = manifests.generate(
            fam, mod, tmp_path / "all_fast" / f"{fam}_{mod}",
            python=sys.executable, site=site, artifact_dir="/tmp/art",
            revision="test_rev", controls=True, tier="fast",
        )
        assert idx, f"{fam}/{mod} generated zero manifests"
        sample = json.loads(Path(idx[0]["manifest"]).read_text())
        assert contract.validate_manifest(sample)

    # Qwen3.5 attention pins point at _fa4_common instead of deleted qwen35_fa4 shims.
    q35_attn_mods = attention.provider_modules(attention.CANDIDATE, {"family": "attention", "mode": "F_inference"})
    assert "invariant_kernel.kernels.common.fa4.merge" in q35_attn_mods
    assert not any(".qwen35_fa4." in m for m in q35_attn_mods)
    assert not any(m.endswith(("qwen35_fa4_phase.block_info", "qwen35_fa4_phase.role_barrier")) for m in q35_attn_mods)

    # Unified qwen35.toml --tier fast dry-runs cleanly on CPU with zero filesystem writes.
    import re

    sandbox_out = tmp_path / "qwen35_fast_sandbox"
    toml_text = (BENCH_DIR / "campaigns" / "qwen35.toml").read_text()
    toml_text = toml_text.replace("${KBENCH_ROOT}/qwen35", str(sandbox_out))
    toml_text = re.sub(
        r"\$\{KBENCH_ROOT\}/[^/\"]+/bin/python",
        str(Path(sys.executable).resolve()),
        toml_text,
    )
    sandbox_toml = tmp_path / "qwen35_fast_sandbox.toml"
    sandbox_toml.write_text(toml_text)

    lines = []
    assert campaign.campaign_main(dry_run_args(sandbox_toml, tier="fast"), host=dry_run_host(), stdout=lines.append) == 0
    assert not sandbox_out.exists()
    text = "\n".join(lines)
    for fam_name in (
        "qwen35_rms_norm", "qwen35_moe", "qwen35_linear", "qwen35_gdn_gated_norm",
        "qwen35_moe_route", "qwen35_fused_add_norm", "qwen35_gdn", "qwen35_attention",
    ):
        assert f"[{fam_name}] plan fast-probe L0 sweep:" in text


def test_fast_probe_cli_alias_resumability_and_full_tier_staleness_guard(tmp_path, monkeypatch):
    from _kbench_helpers import stub_full_site_and_fla

    # 1. `fast-probe` CLI parser & `--family gemma4_swa` candidate provider alias resolution.
    parsed = build_parser().parse_args(["fast-probe", "--spec", "/tmp/s.json", "--output", "/tmp/o.json"])
    assert parsed.command == "fast-probe" and parsed.spec == "/tmp/s.json" and parsed.output == "/tmp/o.json"

    g4_cfg = campaign.load_config(BENCH_DIR / "campaigns" / "gemma4.toml", tier="fast")
    picked = campaign.pick_families(g4_cfg, "gemma4_swa")
    assert len(picked) == 1 and picked[0]["name"] == "gemma4_sliding_attention"

    # 2. Single-process `tier="fast"` execution, incremental resumability, and `tier="full"` staleness guard.
    site, _ = stub_full_site_and_fla(tmp_path, monkeypatch)
    sandbox = tmp_path / "fast_l0"
    toml_path = tmp_path / "fast_l0.toml"
    toml_path.write_text(
        f'[campaign]\nname = "fast_l0"\nrepo_root = "{REPO_ROOT}"\n'
        f'runs_dir = "{sandbox}/runs"\nmanifests_dir = "{sandbox}/manifests"\n'
        f'artifact_dir = "{sandbox}/art"\nresults_dir = "{sandbox}/results"\n'
        f'cache_dir = "{sandbox}/cache"\nlog_dir = "{sandbox}/logs"\n\n'
        f'[env.e]\npython = "{sys.executable}"\nimports = ["math"]\n\n'
        f'[[family]]\nname = "qwen35_rms_norm"\nfamily = "rms_norm"\nmodel = "qwen35"\n'
        f'candidate_env = "e"\nbaseline = "liger_rms"\nphases = ["prefill"]\n'
        f'modes = ["F_inference"]\ninstances = ["hidden"]\nlengths = [1024, 4096]\n'
    )

    executed_specs = []

    def fake_execute(cmd, out_log, timeout, env=None):
        assert "fast-probe" in cmd
        spec = json.loads(Path(cmd[cmd.index("--spec") + 1]).read_text())
        out_path = Path(cmd[cmd.index("--output") + 1])
        executed_specs.append(spec)
        Path(out_log).write_text("fast-probe ok\n")
        runs_dir = Path(spec["runs_dir"])
        for entry in spec["cells"]:
            cid = entry["cell_id"]
            m = json.loads(Path(entry["manifest_path"]).read_text())
            m["measurement"]["invocations_per_sample"] = 4
            cdir = runs_dir / cid
            cdir.mkdir(parents=True, exist_ok=True)
            write_json(cdir / "manifest.json", m)
            write_json(cdir / "round-000-baseline.json", {
                "schema_version": 1, "arm": "baseline", "round": 0, "status": "measured",
                "runtime": {"versions": {"liger-kernel": "0.8.5"}}, "route": {},
            })
            r_cnt = int(spec.get("rounds", 1))
            r_sum = campaign._fast_probe_ratio_summary(
                [[0.010, 0.0101, 0.0099, 0.010, 0.010]] * r_cnt,
                [[0.012, 0.0121, 0.0119, 0.012, 0.012]] * r_cnt,
            )
            write_json(cdir / "report.json", {
                "schema_version": 1,
                "manifest_sha256": digest(m),
                "status": "diagnostic_complete",
                "execution_mode": "fast_l0_single_process",
                "capped_rounds": r_cnt,
                "validation": "full_output_round0",
                "failures": [],
                "pairs": [{"round": 0, "fidelity": {"checks": [{"mae": 0.0, "cosine": 1.0, "max_abs": 0.0}]}}],
                "ratio": r_sum,
                "memory": {
                    "candidate_active_peak_bytes": 4 << 20,
                    "baseline_active_peak_bytes": 4 << 20,
                    "active_peak_ratio": 1.0,
                    "active_peak_delta_bytes": 0,
                },
            })
        write_json(out_path, {
            "schema_version": 1, "family": spec["family"], "passed": True,
            "total_cells": len(spec["cells"]), "done_cells": len(spec["cells"]), "failed_cells": 0,
        })
        return {"returncode": 0, "timed_out": False}

    host = campaign.Host(
        execute=fake_execute,
        smi=lambda: {0: []},
        run_command=lambda *_a, **_kw: (0, ""),
        revision=lambda _repo: "rev_fast",
        environ={},
    )
    args = types.SimpleNamespace(
        config=str(toml_path), family=None, gpus="0", dry_run=False, controls_only=False,
        report_only=False, report_output=None, accept_pin_changes=False, tier="fast",
        runs_dir=None, manifests_dir=None, results_dir=None,
    )
    assert campaign.campaign_main(args, host=host, stdout=lambda _m: None) == 0
    assert len(executed_specs) == 1 and len(executed_specs[0]["cells"]) == 2
    assert executed_specs[0]["rounds"] == 1
    rep_md = (sandbox / "results_fast/report.md").read_text()
    assert "Liger-Kernel 0.8.5" in rep_md and "done: 2" in rep_md

    # Second `--tier fast` invocation skips completed cells without spawning another GPU process.
    assert campaign.campaign_main(args, host=host, stdout=lambda _m: None) == 0
    assert len(executed_specs) == 1

    # `tier="full"` classify(require_full_rounds=True) rejects `fast_l0_single_process` receipts as stale.
    cdir = sandbox / "runs_fast/qwen35-rms-hidden-finf-prefill-1024"
    st_fast = campaign.classify(cdir, cdir / "manifest.json", {"live_window_s": 1800, "retry_statuses": [], "retry_errors": []}, 1000.0, require_full_rounds=False)
    st_full = campaign.classify(cdir, cdir / "manifest.json", {"live_window_s": 1800, "retry_statuses": [], "retry_errors": []}, 1000.0, require_full_rounds=True)
    assert st_fast["kind"] == "complete"
    assert st_full["kind"] == "stale"

    # All 3 production TOMLs default to `fast_adaptive_rounds == 1`, and `< 1` is rejected.
    for cfg_name in ("gemma4", "qwen35", "qwen38"):
        cfg_loaded = campaign.load_config(BENCH_DIR / "campaigns" / f"{cfg_name}.toml", tier="fast")
        assert cfg_loaded["campaign"]["fast_adaptive_rounds"] == 1
    bad_toml = tmp_path / "bad_far.toml"
    bad_toml.write_text('[campaign]\nname = "bad"\nfast_adaptive_rounds = 0\n')
    with pytest.raises(campaign.CampaignError, match=">= 1"):
        campaign.load_config(bad_toml)
    r3 = campaign._fast_probe_ratio_summary(
        [[0.010, 0.010, 0.010]] * 3,
        [[0.012, 0.012, 0.012]] * 3,
    )
    assert r3["process_pairs"] == 3 and r3["candidate_over_baseline"] == pytest.approx(0.010 / 0.012)


