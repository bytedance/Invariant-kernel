# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""CPU contract tests for the Gemma 4 26B-A4B kernel-vs-OSS benchmark suite."""
from __future__ import annotations

from pathlib import Path
import pytest

from _kbench_helpers import (
    BENCH_DIR,
    REPO_ROOT,
    assert_no_module_level_imports,
    dry_run_args,
    dry_run_host,
    stub_full_site_and_fla,
)
from tools.kernel_benchmark import (
    campaign,
    contract,
    gemma4_attention,
    gemma4_head,
    gemma4_leaves,
    gemma4_linear,
    gemma4_moe,
    gemma4_swa,
    manifests,
    registry,
    runner,
)

GEMMA4_FAMILIES = (
    "rms_norm",
    "fused_add_norm",
    "sliding_attention",
    "attention",
    "moe",
    "linear",
    "selected_head",
    "gated_gelu",
    "rope",
    "moe_route",
)


def test_gemma4_modules_have_no_module_level_torch_imports():
    assert_no_module_level_imports(
        [
            BENCH_DIR / name
            for name in (
                "gemma4_attention.py",
                "gemma4_head.py",
                "gemma4_leaves.py",
                "gemma4_linear.py",
                "gemma4_moe.py",
                "gemma4_swa.py",
            )
        ],
        ("torch",),
    )


def test_gemma4_registry_and_retired_pilot_stubs():
    for fam in GEMMA4_FAMILIES:
        assert (fam, "gemma4") in registry.ENTRIES
        assert (fam, "gemma4") in registry.GENERATES

    # Default model entries remain Qwen3.5 where Qwen3.5 exists.
    for fam in ("rms_norm", "moe", "linear", "gdn", "attention", "fused_add_norm", "moe_route"):
        assert registry.entry(fam)["model"] == "qwen35"

    # Legacy Gemma pilot stubs are deleted; every registered entry has a generator and prepare hook.
    for fam in ("global_attention", "swa", "gdn", "gemm"):
        assert (fam, "gemma4") not in registry.ENTRIES
    assert set(registry.ENTRIES) == set(registry.GENERATES)


@pytest.mark.parametrize("family", GEMMA4_FAMILIES)
def test_gemma4_matrix_counts_and_fast_subsets(family):
    full = [c for ph in ("prefill", "decode") for c in contract.matrix(family, phase=ph, model="gemma4")]
    fast = [c for ph in ("prefill", "decode") for c in contract.matrix(family, phase=ph, model="gemma4", tier="fast")]
    runnable = [c for c in full if c.get("support") != "not_applicable"]
    not_app = [c for c in full if c.get("support") == "not_applicable"]
    fast_runnable = [c for c in fast if c.get("support") != "not_applicable"]
    assert len(runnable) > 0
    assert len(runnable) + len(not_app) == len(full)
    assert 0 < len(fast_runnable) <= len(runnable)
    assert {c["cell_id"] for c in fast} <= {c["cell_id"] for c in full}
    assert len({c["cell_id"] for c in runnable}) == len(runnable)
    assert len({c["cell_id"] for c in full}) == len(full)


def test_gemma4_rms_weightless_contracts_and_fidelity():
    for inst in ("router_norm_weightless", "v_norm_sliding_weightless", "v_norm_global_weightless"):
        for mode in ("B", "F+B"):
            case = {"family": "rms_norm", "model": "gemma4", "instance": inst, "mode": mode, "width": 2816 if "router" in inst else (256 if "sliding" in inst else 512), "length": 1024, "concurrency": 1}
            names = contract.output_names(case)
            assert "dw" not in names
            m = {"case": case, "fidelity": {"mae": 1e-3, "cosine": 0.9999}}
            manifests.rms_fidelity({**case, "rows": 1024}, m)
            assert "dw_mae" not in m["fidelity"]

    weighted_case = {"family": "rms_norm", "model": "gemma4", "instance": "hidden", "mode": "F+B", "width": 2816, "length": 1024, "concurrency": 1}
    assert "dw" in contract.output_names(weighted_case)
    assert [o["shape"] for o in runner.expected_outputs(weighted_case, "gemma_rms")][-1] == [2816]
    m_w = {"case": weighted_case, "fidelity": {"mae": 1e-3, "cosine": 0.9999}}
    manifests.rms_fidelity({**weighted_case, "rows": 1024}, m_w)
    assert "dw_mae" in m_w["fidelity"]


def test_gemma4_selected_head_fidelity_and_report_info():
    assert "output_mae" not in gemma4_head.head_fidelity(1024, "F_inference")
    b_fid = gemma4_head.head_fidelity(1024, "B")
    assert set(b_fid["output_mae"]) == {"dx", "dw"}
    assert set(b_fid["output_cosine"]) == {"dx", "dw"}
    fb_fid = gemma4_head.head_fidelity(1024, "F+B")
    assert set(fb_fid["output_mae"]) == {"lp", "dx", "dw"}
    info = gemma4_head.report_info(fam={"baseline_name": "Liger-Kernel"}, instance="lm_head", mode="B", phase="prefill", version="0.8.5")
    assert "Liger-Kernel 0.8.5" in info["blurb"] and info["reuse"]


def test_gemma4_submodule_contracts_and_report_infos():
    assert gemma4_swa.output_names({"mode": "F_inference"}) == ("o",)
    assert gemma4_swa.output_names({"mode": "F_training"}) == ("o", "lse")
    assert gemma4_swa.output_names({"mode": "F+B"}) == ("o", "dq", "dk", "dv")
    assert gemma4_attention.output_names({"mode": "F_inference"}) == ("o",)
    assert gemma4_attention.output_names({"mode": "F_training"}) == ("o",)
    assert gemma4_attention.output_names({"mode": "B"}) == ("dq", "dk", "dv")
    assert gemma4_attention.output_names({"mode": "F+B"}) == ("o", "dq", "dk", "dv")
    assert gemma4_attention.baseline_of({"phase": "decode", "mode": "F_inference"}, {"arms": {"baseline": {"provider": "flashinfer_gemma4_decode"}}}) == "flashinfer_gemma4_decode"
    assert gemma4_attention.baseline_of({"phase": "prefill", "mode": "F+B"}, {"arms": {"baseline": {"provider": "sdpa_gemma4_attn"}}}) == "sdpa_gemma4_attn"
    assert gemma4_moe.output_names({"mode": "B"}) == ("dx", "dw13", "dw2", "droute")
    assert [o["dtype"] for o in gemma4_moe.expected_outputs({"mode": "B", "length": 1024, "concurrency": 1}, "sonic_moe")][-1] == "torch.float32"
    assert gemma4_moe.baseline_of({"mode": "F_inference"}, {"arms": {"baseline": {"provider": "flashinfer_cutlass_moe"}}}) == "flashinfer_cutlass_moe"
    assert gemma4_moe.baseline_of({"mode": "F+B"}, {"arms": {"baseline": {"provider": "flashinfer_cutlass_moe"}}}) is None
    fi_cells = list(gemma4_moe.gemma4_moe_cells(phase="prefill", baselines=("flashinfer_cutlass_moe",)))
    fi_run = [c for c in fi_cells if c.get("support") != "not_applicable"]
    fi_na = [c for c in fi_cells if c.get("support") == "not_applicable"]
    assert len(fi_run) > 0 and len(fi_run) + len(fi_na) == len(fi_cells)
    assert all(c["baseline"] == "flashinfer_cutlass_moe" for c in fi_run)
    assert gemma4_linear.report_info(fam={"baseline_name": "cuBLAS", "baseline": "cublas_linear"}, instance="n2816k4096", mode="F+B", phase="prefill", version="2.13")["reuse"]
    assert gemma4_leaves.output_names({"family": "moe_route", "instance": "topk", "mode": "B"}) == ("dlogits", "dscale")
    assert gemma4_leaves.output_names({"family": "rope", "instance": "global_train", "mode": "F+B"}) == ("oq", "ok", "dq", "dk")


def test_gemma4_campaign_config_loads_cleanly():
    cfg = campaign.load_config(BENCH_DIR / "campaigns" / "gemma4.toml")
    enabled = [f for f in cfg["families"] if f["enabled"]]
    disabled = [f for f in cfg["families"] if not f["enabled"]]
    assert [(f["name"], f["family"]) for f in enabled] == [
        ("gemma4_fused_add_norm", "fused_add_norm"),
        ("gemma4_gated_gelu", "gated_gelu"),
        ("gemma4_rope", "rope"),
        ("gemma4_moe_route", "moe_route"),
        ("gemma4_selected_head", "selected_head"),
        ("gemma4_rms_norm", "rms_norm"),
        ("gemma4_sliding_attention", "sliding_attention"),
        ("gemma4_linear", "linear"),
        ("gemma4_moe", "moe"),
        ("gemma4_moe_infer", "moe"),
        ("gemma4_attention", "attention"),
    ]
    assert disabled == []
    for f in enabled:
        assert (f["family"], f["model"]) in campaign.SUPPORTED_FAMILIES


def test_gemma4_fast_campaign_config_and_dry_run_isolation(tmp_path, monkeypatch):
    import sys
    import types
    from tools.kernel_benchmark import adapters

    full_cfg = campaign.load_config(BENCH_DIR / "campaigns" / "gemma4.toml")
    fast_cfg = campaign.load_config(BENCH_DIR / "campaigns" / "gemma4.toml", tier="fast")

    camp_full = full_cfg["campaign"]
    camp_fast = fast_cfg["campaign"]
    assert camp_full["repo_root"] == str(REPO_ROOT.resolve())
    assert camp_fast["repo_root"] == str(REPO_ROOT.resolve())
    assert camp_fast["aa_band"] == [0.985, 1.015]
    assert camp_fast["known_2x_band"] == [0.475, 0.525]
    assert camp_fast["fast_adaptive_rounds"] == 1
    assert camp_fast["fast_adaptive_band"] == [0.97, 1.03]
    assert camp_fast["fast_adaptive_ci_width"] == pytest.approx(0.015)
    assert camp_fast["fast_max_rounds"] == 6

    import re

    enabled_full = [f for f in full_cfg["families"] if f["enabled"]]
    enabled_fast = [f for f in fast_cfg["families"] if f["enabled"]]
    assert [f for f in fast_cfg["families"] if not f["enabled"]] == []
    assert len(enabled_fast) > 0
    assert [(f["name"], f["family"]) for f in enabled_fast] == [
        (f["name"], f["family"]) for f in enabled_full
    ]

    fast_runnable_by_name: dict[str, int] = {}
    for f_fast, f_full in zip(enabled_fast, enabled_full, strict=True):
        name = f_fast["name"]
        assert f_fast["model"] == "gemma4"
        assert f_fast["tier"] == "fast" and f_full["tier"] == "full"
        assert f_fast["rounds"] == "auto"
        assert f_fast["controls"] == ["aa", "known_2x"]
        assert f_fast["controls_first"] is True
        assert f_fast["candidate_env"] == f_full["candidate_env"]
        assert f_fast["baseline_env"] == f_full["baseline_env"]
        assert f_fast["baseline"] == f_full["baseline"]
        assert f_fast.get("baselines") == f_full.get("baselines")
        assert f_fast.get("modes") == f_full.get("modes")
        assert {192, 256}.issubset(set(f_full.get("concurrencies") or ()))
        assert (f_fast["family"], f_fast["model"]) in campaign.SUPPORTED_FAMILIES
        # Fast tier override MUST isolate all output directories from full tier (never clobber full runs/manifests/results).
        for key in ("runs_dir", "manifests_dir", "artifact_dir", "results_dir"):
            p_fast = Path(f_fast[key]).resolve()
            p_full = Path(f_full[key]).resolve()
            assert p_fast != p_full, f"{name}.{key} collided with full tier: {p_fast}"
            assert not p_fast.is_relative_to(p_full), f"{name}.{key} nested inside full tier: {p_fast} under {p_full}"
            assert not p_full.is_relative_to(p_fast), f"{name}.{key} full nested inside fast: {p_full} under {p_fast}"

        fast_cells = [c for c in campaign.select_cells(f_fast) if c.get("support") != "not_applicable"]
        full_cells = [c for c in campaign.select_cells(f_full) if c.get("support") != "not_applicable"]
        assert 0 < len(fast_cells) <= len(full_cells)
        assert len({c["cell_id"] for c in fast_cells}) == len(fast_cells)
        assert {c["cell_id"] for c in fast_cells} <= {c["cell_id"] for c in full_cells}
        fast_runnable_by_name[name] = len(fast_cells)
    assert Path(camp_fast["log_dir"]).resolve() != Path(camp_full["log_dir"]).resolve()
    assert sum(fast_runnable_by_name.values()) > 0

    # Dry-run on CPU with stubbed site-packages/interpreters and --tier fast: zero filesystem writes.
    stub_full_site_and_fla(tmp_path, monkeypatch)

    sandbox_out = tmp_path / "gemma4_fast_sandbox"
    toml_text = (BENCH_DIR / "campaigns" / "gemma4.toml").read_text()
    toml_text = toml_text.replace("${KBENCH_ROOT}/gemma4", str(sandbox_out))
    for env_name in ("rl_v32", "liger", "deepgemm", "flashinfer", "sonicmoe"):
        toml_text = toml_text.replace(
            f"${{KBENCH_ROOT}}/{env_name}/bin/python", str(Path(sys.executable).resolve())
        )
    sandbox_toml = tmp_path / "gemma4_fast_sandbox.toml"
    sandbox_toml.write_text(toml_text)

    host = dry_run_host()
    args = dry_run_args(sandbox_toml, tier="fast")
    lines = []
    assert campaign.campaign_main(args, host=host, stdout=lines.append) == 0
    assert not sandbox_out.exists()
    text = "\n".join(lines)
    for name, n_cell in fast_runnable_by_name.items():
        match = re.search(rf"manifests {re.escape(name)}: 0 unchanged, (\d+) missing, 0 with changed pins/config", text)
        assert match is not None, f"missing manifest summary for {name}"
        assert int(match.group(1)) >= n_cell
        assert f"[{name}] plan fast-probe L0 sweep: {n_cell} cells in 1 process, {{'run': {n_cell}}}" in text
    assert len(adapters.provider_modules("gemma_rms", {"family": "rms_norm", "model": "gemma4", "mode": "F_inference"})) >= 2


def test_aa_band_control_verdicts(tmp_path):
    import json

    cfg = campaign.load_config(BENCH_DIR / "campaigns" / "gemma4.toml")
    assert cfg["campaign"]["aa_band"] == [0.985, 1.015]
    fam = {**campaign.pick_families(cfg)[0], "runs_dir": str(tmp_path / "runs")}
    engine = campaign.Campaign(cfg, campaign.Host(execute=None), lambda _m: None)
    cases = (
        ("unresolved_ok", 1.001, [0.980, 1.022], "unresolved", True),
        ("slower_in_band_ok", 1.006, [0.998, 1.014], "candidate_slower", True),
        ("slower_out_band_fail", 1.020, [1.010, 1.030], "candidate_slower", False),
        ("faster_out_band_fail", 0.980, [0.970, 0.990], "candidate_faster", False),
    )
    for name, ratio, ci, resolution, want_ok in cases:
        out_dir = tmp_path / "runs" / name
        out_dir.mkdir(parents=True)
        (out_dir / "report.json").write_text(json.dumps({
            "status": "diagnostic_complete",
            "ratio": {"candidate_over_baseline": ratio, "confidence_95": ci, "resolution": resolution},
        }))
        verdict = engine.control_verdicts(fam, [{"cell_id": name, "control": "aa"}])[0]
        assert verdict["ok"] is want_ok, f"{name}: {verdict}"


def test_gemma4_attention_graph_exact_required():
    base = {"family": "attention", "model": "gemma4", "instance": "train", "phase": "prefill", "concurrency": 1}
    assert gemma4_attention.graph_exact_required({**base, "mode": "F", "length": 1024}) is True
    assert gemma4_attention.graph_exact_required({**base, "mode": "B", "length": 1024}) is False
    assert gemma4_attention.graph_exact_required({**base, "mode": "F+B", "length": 1024}) is False
    assert gemma4_attention.graph_exact_required({**base, "mode": "F+B", "length": 4096}) is True
    assert gemma4_attention.graph_exact_required({**base, "mode": "B", "length": 8192}) is True


def _gemma4_attn_receipt(m, arm, tmp_path):
    import math

    output = tmp_path / f"{arm}-{m['case']['length']}.pt"
    output.write_bytes(b"test output")
    expected = runner.expected_outputs(m["case"], m["arms"][arm]["provider"])
    totals = [math.prod(o["shape"]) * runner.DTYPE_BYTES[o["dtype"]] for o in expected]
    n_samples = m["measurement"]["samples"]
    return {
        "schema_version": 1,
        "status": "measured",
        "manifest_sha256": contract.digest(m),
        "arm": arm,
        "round": 0,
        "stage": "complete",
        "case": m["case"],
        "scope": "CPU fixture",
        "route": {},
        "loaded_sources": {},
        "cache_policy": "cold_l2",
        "input_sha256": "1" * 64,
        "output_path": str(output),
        "output_sha256": contract.sha256(output),
        "output_validation": "saved_for_fidelity",
        "output_digest": ("c" if arm == "candidate" else "b") * 64,
        "output_contract": expected,
        "verified_files": m["arms"][arm]["files"],
        "provider_file": next(iter(m["arms"][arm]["files"])),
        "runtime": {k: "same" for k in ("python", "versions", "torch_path", "torch_sha256", "cuda", "device", "capability", "visible_devices")},
        "measurement": {
            "samples_ms": [2.0 if arm == "candidate" else 1.0] * n_samples,
            "invocations_per_sample": m["measurement"]["invocations_per_sample"],
            "graph_exact_required": runner.graph_exact_required(m["case"]) if arm == "candidate" else False,
            "timing_scope": "test",
            "memory": {k: 0 for k in ("pre_capture_allocated", "capture_peak_allocated", "post_capture_allocated", "reserved_bytes", "scope")},
            "kernel_names": [arm],
            "changed_input_graph": [{"exact": True, "equal": n, "total": n} for n in totals],
            "cache": {"policy": "cold_l2", "flush_bytes": 200, "l2_bytes": 100},
        },
    }


def test_validate_pair_gemma4_attention_atomic_backward(tmp_path):
    import pytest

    m = gemma4_attention.template(mode="F+B")
    m["arms"]["candidate"]["files"] = {"dummy.py": "0" * 64}
    m["arms"]["baseline"]["files"] = {"dummy.py": "0" * 64}
    m["measurement"]["invocations_per_sample"] = 1
    assert runner.graph_exact_required(m["case"]) is False

    # Small grid (L=1024): backward outputs may use BF16 atomics if forward output 0 stays byte-exact.
    a = _gemma4_attn_receipt(m, "candidate", tmp_path)
    b = _gemma4_attn_receipt(m, "baseline", tmp_path)
    for chk in a["measurement"]["changed_input_graph"][1:]:
        chk.update(exact=False, equal=0)
    runner.validate_pair(m, a, b, 0)

    # Forward output 0 in F+B must still remain byte-exact.
    bad_fwd = _gemma4_attn_receipt(m, "candidate", tmp_path)
    bad_fwd["measurement"]["changed_input_graph"][0].update(exact=False, equal=0)
    with pytest.raises(ValueError, match="candidate forward Graph validation failed in F\\+B"):
        runner.validate_pair(m, bad_fwd, b, 0)

    # Large grid (L=8192): graph_exact_required is True so all outputs must be byte-exact.
    m_big = gemma4_attention.template(mode="F+B")
    m_big["case"]["length"] = 8192
    m_big["arms"]["candidate"]["files"] = {"dummy.py": "0" * 64}
    m_big["arms"]["baseline"]["files"] = {"dummy.py": "0" * 64}
    m_big["measurement"]["invocations_per_sample"] = 1
    assert runner.graph_exact_required(m_big["case"]) is True
    a_big = _gemma4_attn_receipt(m_big, "candidate", tmp_path)
    b_big = _gemma4_attn_receipt(m_big, "baseline", tmp_path)
    a_big["measurement"]["changed_input_graph"][1].update(exact=False, equal=0)
    with pytest.raises(ValueError, match="candidate Graph validation failed"):
        runner.validate_pair(m_big, a_big, b_big, 0)


def test_gemma4_moe_route_dscale_fidelity_scaling():
    import pytest

    base = {"family": "moe_route", "instance": "topk", "mode": "F+B", "phase": "prefill", "concurrency": 1, "rows_per_token": 1}
    f_low = gemma4_leaves.fidelity({**base, "length": 1024})
    assert f_low["output_mae"]["dscale"] < 0.1
    assert f_low["output_cosine"]["dscale"] == 0.999

    f_256k = gemma4_leaves.fidelity({**base, "length": 262144})
    assert f_256k["output_mae"]["dscale"] == pytest.approx(1.5e-5 * 262144)
    assert f_256k["output_cosine"]["dscale"] == pytest.approx(1.0 - 1e-7 * 262144)
    assert f_256k["output_mae"]["dlogits"] == pytest.approx(1e-3)
    assert f_256k["output_cosine"]["dlogits"] == pytest.approx(0.9999)


def test_gemma4_rope_direct_binding_and_pins():
    import types
    import torch

    for mode in ("F_training", "B", "F+B"):
        mods = gemma4_leaves.provider_modules("gemma4_rope", {"family": "rope", "mode": mode})
        assert mods == (
            "invariant_kernel.kernels.gemma4.rope.direct",
            "invariant_kernel.kernels.gemma4.rope.rope",
        )

    calls = []

    class _FakeDirectRoPE:
        @staticmethod
        def forward(ctx, val, cos, sin, block):
            calls.append(("fwd", tuple(val.shape), block, ctx.needs_input_grad))
            ctx.save_for_backward(cos, sin)
            return val + 1.0

        @staticmethod
        def backward(ctx, grad):
            calls.append(("bwd", tuple(grad.shape), len(ctx.saved_tensors)))
            return grad * 2.0, None, None, None

    fake_mod = types.SimpleNamespace(
        __name__="invariant_kernel.kernels.gemma4.rope.direct",
        _DirectRoPE=_FakeDirectRoPE,
    )
    for mode in ("F_training", "B", "F+B"):
        calls.clear()
        case = {
            "family": "rope",
            "model": "gemma4",
            "instance": "sliding_train",
            "mode": mode,
            "phase": "prefill",
            "length": 4,
            "concurrency": 1,
            "width": 256,
            "rows_per_token": 1,
        }
        inputs = {
            "q": torch.zeros((1, 4, 16, 256), dtype=torch.bfloat16),
            "k": torch.zeros((1, 4, 8, 256), dtype=torch.bfloat16),
            "cos": torch.ones((1, 4, 256), dtype=torch.bfloat16),
            "sin": torch.zeros((1, 4, 256), dtype=torch.bfloat16),
            "dq": torch.ones((1, 4, 16, 256), dtype=torch.bfloat16),
            "dk": torch.ones((1, 4, 8, 256), dtype=torch.bfloat16),
        }
        route = {}
        run = gemma4_leaves.bind("gemma4_rope", case, [fake_mod], inputs, route)
        assert route["call"] == f"_DirectRoPE.{mode}" and route["configuration"]["block"] == 1024
        if mode == "B":
            assert len(calls) == 2 and hasattr(run, "_saved_state") and len(run._saved_state) == 2
            calls.clear()
        outs = run()
        if mode == "F_training":
            assert len(outs) == 2 and [c[0] for c in calls] == ["fwd", "fwd"]
        elif mode == "B":
            assert len(outs) == 2 and [c[0] for c in calls] == ["bwd", "bwd"]
        else:
            assert len(outs) == 4 and [c[0] for c in calls] == ["fwd", "fwd", "bwd", "bwd"]


def test_gemma4_moe_and_attention_pins_drop_deleted_modules():
    import types

    for mode in ("F_inference", "F_training", "B", "F+B"):
        mods = gemma4_moe.provider_modules("gemma4_moe", {"mode": mode})
        assert "invariant_kernel.kernels.gemma4.moe.moe" in mods
        assert "invariant_kernel.kernels.gemma4_moe_native_schedule" not in mods
        assert "invariant_kernel.kernels.gemma4_pointwise" not in mods

    seen = []
    fake_base = types.SimpleNamespace(
        gemma4_moe_native_schedule_forward=lambda *a: seen.append(len(a)) or "ok",
    )
    run = gemma4_moe.bind_candidate(
        "F_inference",
        {"moe": fake_base},
        {"x": 1, "w13": 2, "w2": 3, "weights": 4, "ids": 5},
        {},
    )
    assert run() == ("ok",) and seen == [5]

    attn_mods = gemma4_attention.provider_modules("gemma4_attention", {"phase": "prefill", "mode": "F_inference"})
    assert "invariant_kernel.kernels.common.fa4.merge" in attn_mods
    assert "invariant_kernel.kernels.gemma4.attention.fa4.merge" not in attn_mods


def test_gemma4_attention_sdpa_head_to_batch_fold_guard(monkeypatch):
    import contextlib
    import types
    import torch

    assert gemma4_attention._sdpa_needs_head_to_batch_fold("F_inference", 327680) is False
    assert gemma4_attention._sdpa_needs_head_to_batch_fold("F_training", 327680) is False
    for mode in ("B", "F+B"):
        assert gemma4_attention._sdpa_needs_head_to_batch_fold(mode, 1024) is False
        assert gemma4_attention._sdpa_needs_head_to_batch_fold(mode, 262144) is False
        assert gemma4_attention._sdpa_needs_head_to_batch_fold(mode, 279620) is False
        assert gemma4_attention._sdpa_needs_head_to_batch_fold(mode, 279621) is True
        assert gemma4_attention._sdpa_needs_head_to_batch_fold(mode, 327680) is True

    # Verify _bind_train keeps [1, Hq, L, D] untouched when below the int32 threshold and uses
    # zero-copy [Hq, 1, L, D] while returning [1, Hq/Hkv, L, D] when above it.
    length = 4
    q = torch.randn((1, 16, length, 512), dtype=torch.float32)
    k = torch.randn((1, 2, length, 512), dtype=torch.float32)
    v = torch.randn((1, 2, length, 512), dtype=torch.float32)
    do = torch.randn((1, 16, length, 512), dtype=torch.float32)

    fake_attn = types.SimpleNamespace(
        sdpa_kernel=lambda _b: contextlib.nullcontext(),
        SDPBackend=types.SimpleNamespace(EFFICIENT_ATTENTION="eff"),
    )

    for fold_expected, limit in ((False, gemma4_attention._INT32_MAX), (True, 1)):
        monkeypatch.setattr(gemma4_attention, "_INT32_MAX", limit)
        for mode in ("B", "F+B"):
            seen_shapes = []
            seen_ptrs = []

            def fake_sdpa(qi, ki, vi, *, is_causal, scale):
                assert is_causal is True and scale == gemma4_attention.SM_SCALE
                seen_shapes.append((tuple(qi.shape), tuple(ki.shape), tuple(vi.shape)))
                seen_ptrs.append(qi.data_ptr())
                return (qi * ki).sum(dim=-1, keepdim=True) * vi

            named = {
                "functional": types.SimpleNamespace(scaled_dot_product_attention=fake_sdpa),
                "attention": fake_attn,
            }
            route = {}
            run = gemma4_attention._bind_train(
                torch, gemma4_attention.TRAIN_BASELINE, mode, named,
                {"q": q, "k": k, "v": v, "do": do}, {}, route,
            )
            outs = run()
            expected_in = (16, 1, length, 512) if fold_expected else (1, 16, length, 512)
            assert seen_shapes and all(s == (expected_in, expected_in, expected_in) for s in seen_shapes)
            assert all(ptr == q.data_ptr() for ptr in seen_ptrs)
            assert route["configuration"].get("head_to_batch_view", False) is fold_expected
            if mode == "B":
                dq, dk, dv = outs
            else:
                o, dq, dk, dv = outs
                assert tuple(o.shape) == (1, 16, length, 512)
            assert tuple(dq.shape) == (1, 16, length, 512)
            assert tuple(dk.shape) == (1, 2, length, 512)
            assert tuple(dv.shape) == (1, 2, length, 512)


