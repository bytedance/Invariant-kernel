# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""CPU tests of the leaf families (tools/kernel_benchmark/leaves.py): strided q/k HEADS RMSNorm instances, GDN gated RMSNorm,
MoE ordered top-8 routing, fused-add RMSNorm. No GPU: adapters run against recording fakes, inputs and the torch baselines on CPU.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
import types

import pytest

from _kbench_helpers import (  # noqa: E402
    BENCH_DIR,
    camp,
    qwen_manifest,
    receipt,
    repo_src,
    stub_site,
    write_synthetic_qwen35_toml,
)
from tools.kernel_benchmark import coverage as coverage_module, leaves, manifests as manifests_module
from tools.kernel_benchmark.adapters import provider_modules
from tools.kernel_benchmark.contract import (CONCURRENCIES, DECODE_CACHE_POLICY, MODES, PREFILL_LENGTHS, QWEN35_SHAPES,
                                             TRAINING_MODES, case_rows, digest, fidelity_thresholds, matrix, output_names,
                                             resource_estimate, validate_manifest, write_json)
from tools.kernel_benchmark.runner import expected_outputs, validate_pair

HEADS = ("q_norm_rollout", "k_norm_rollout", "q_norm_train", "k_norm_train")


def cells(family, phase, **kw):
    return list(matrix(family, phase=phase, **kw))


def leaf_manifest(family, mode="F_inference", instance=None, phase="prefill", length=1024, concurrency=1, control="none"):
    m = leaves.template(family, mode=mode, instance=instance)
    m["measurement"].update(rounds=4, samples=3, warmup=3, bootstrap_draws=200, invocations_per_sample=1)
    spec = leaves.FAMILIES[family]
    m["case"].update(phase=phase, length=length, concurrency=concurrency)
    m["fidelity"] = leaves.fidelity({**m["case"], "rows": case_rows(m["case"])})
    m["arms"]["baseline"]["provider"] = {"none": spec["baseline"], "aa": spec["candidate"],
                                         "known_2x": spec["candidate"] + "_twice"}[control]
    if control != "none":
        m["control"] = control
    return m


def test_leaves_import_has_no_torch_side_effects():
    r = subprocess.run([sys.executable, "-c", "import sys; import tools.kernel_benchmark.leaves, "
                        "tools.kernel_benchmark.campaign; assert 'torch' not in sys.modules"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert leaves._TRAINING == TRAINING_MODES           # leaves keeps a literal copy so it needs no contract import


def test_leaf_shapes_are_sourced_and_counted():
    for family, spec in leaves.FAMILIES.items():
        for name, shape in spec["shapes"].items():
            assert shape["sources"] and all(".py:" in s for s in shape["sources"]), (family, name)
            assert set(shape["modes"]) | set(shape["na"]) == set(MODES) and not set(shape["modes"]) & set(shape["na"])
            assert all(shape["na"][m] for m in shape["na"])
    assert {k: (v["width"], v["rows_per_token"]) for k, v in leaves.GATED_SHAPES.items()} == {"rollout": (128, 32), "train": (128, 32)}
    assert sum(v["count"] for v in leaves.GATED_SHAPES.values()) == 60       # the 30 GDN modules, once per regime
    assert all(v["layout_of"] in ("q_norm", "k_norm") and v["count"] == 10 for v in leaves.RMS_HEADS_SHAPES.values())
    assert [QWEN35_SHAPES[n]["modes"] for n in HEADS] == [("F_inference",)] * 2 + [("F_training", "B", "F+B")] * 2


# ---------------------------------------------------------------- RMSNorm HEADS layouts
@pytest.mark.parametrize("name,token_stride,row_stride,mergeable", [
    ("q_norm_rollout", 9216, 512, False), ("k_norm_rollout", 9216, 256, False),
    ("q_norm_train", 8192, 512, True), ("k_norm_train", 512, 256, True)])
def test_heads_layouts_match_the_callers(name, token_stride, row_stride, mergeable):
    import torch
    shape = QWEN35_SHAPES[name]
    case = {"family": "rms_norm", "instance": name, "length": 5, "concurrency": 1, "width": 256,
            "rows_per_token": shape["rows_per_token"], "mode": "B" if "train" in name else "F_inference"}
    inputs = leaves.make_heads_inputs(case, 7)
    lay = shape["layout"]
    view = leaves.strided_view(inputs["x"], 5, lay["heads"], 256, lay["head_stride"], lay["offset"])
    assert tuple(view.shape) == (5, shape["rows_per_token"], 256) and view.stride() == (token_stride, row_stride, 1)
    assert (view.reshape(-1, 256).data_ptr() == view.data_ptr()) is mergeable        # Liger's X.view(-1, 256) works iff mergeable
    flat = inputs["x"].reshape(-1)
    assert flat[lay["offset"]:].data_ptr() == view.data_ptr() and leaves.mutable(case, {"x": inputs["x"]})[0] == view[0, 0, 0]
    gap = inputs["x"].clone()
    for h in range(lay["heads"]):                                  # columns the kernel never reads are zero
        gap[:, lay["offset"] + h * lay["head_stride"]: lay["offset"] + h * lay["head_stride"] + 256] = 0
    assert not gap.any()
    assert view.float().abs().sum() > 0 and tuple(inputs["x"].shape) == (5, lay["backing_cols"])
    again = leaves.make_heads_inputs(case, 7)
    assert all(torch.equal(inputs[k], again[k]) for k in inputs)
    assert ("dy" in inputs) == (case["mode"] == "B") and (inputs["weight"].dtype == torch.float32) == (case["mode"] == "B")
    # the packed-QKV facts the layouts are built on
    assert 8192 + 512 + 512 == 9216 and lay["offset"] + lay["heads"] * lay["head_stride"] <= lay["backing_cols"]


def test_heads_kernel_path_is_the_3d_branch():
    import inspect
    from invariant_kernel.kernels.qwen35 import norm_rope as nr
    src = inspect.getsource(nr.qwen35_zero_centered_rms_norm_forward)
    assert "hidden_states.ndim == 3 and hidden_states.stride(-1) == 1" in src            # any dense-last 3-D input -> HEADS
    assert "row_stride = x.stride(1)" in src and "heads, token_stride = x.shape[1], x.stride(0)" in src


def test_heads_matrix_counts_modes_and_declarations():
    everything = cells("rms_norm", "prefill") + cells("rms_norm", "decode")
    heads = [c for c in everything if c["instance"] in HEADS]
    run = [c for c in heads if c["support"] != "not_applicable"]
    na = [c for c in heads if c["support"] == "not_applicable"]
    count = lambda mode, phase, inst: sum(c["mode"] == mode and c["phase"] == phase and c["instance"] in inst for c in run)
    for inst in (("q_norm_rollout",), ("k_norm_rollout",)):
        assert count("F_inference", "prefill", inst) == len(PREFILL_LENGTHS) and count("F_inference", "decode", inst) == len(CONCURRENCIES)
        assert all(count(m, "prefill", inst) == 0 for m in TRAINING_MODES)
    for inst in (("q_norm_train",), ("k_norm_train",)):
        assert count("F_training", "prefill", inst) == len(PREFILL_LENGTHS) and count("B", "prefill", inst) == len(PREFILL_LENGTHS) and count("F+B", "prefill", inst) == len(PREFILL_LENGTHS)
        assert count("F_inference", "prefill", inst) == count("F_inference", "decode", inst) == 0
    assert len(run) + len(na) == len(heads) and len(na) == 10
    assert {c["rows"] for c in run if c["instance"] == "q_norm_rollout" and c["phase"] == "prefill"} == {16 * n for n in PREFILL_LENGTHS}
    assert {c["rows"] for c in run if c["instance"] == "k_norm_train" and c["phase"] == "prefill"} == {2 * n for n in PREFILL_LENGTHS}
    assert {c["rows"] for c in run if c["instance"] == "q_norm_rollout" and c["phase"] == "decode"} == {16 * b for b in CONCURRENCIES}
    assert {c["candidate"] for c in run if c["mode"] in ("B", "F+B")} == {"qwen35_rms"}
    assert len({c["cell_id"] for c in everything}) == len(everything) and not any(c["resource_review"] for c in run)
    # the 262144-token q_norm rollout cell packs a 4.8 GB buffer: counted in the resource lower bound
    big = next(c for c in run if c["instance"] == "q_norm_rollout" and c["length"] == 262144)
    assert resource_estimate(big)["known_bytes"]["packed_backing_buffer"] == 262144 * 9216 * 2
    for c in na:
        assert c["reason"] and c["axis"] == "all" and c["cell_id"].endswith("-na")


def test_heads_manifests_validate_and_reject_the_other_regime():
    assert validate_manifest(qwen_manifest(instance="q_norm_rollout", mode="F_inference"))
    assert validate_manifest(qwen_manifest(instance="k_norm_train", mode="F+B"))
    assert validate_manifest(qwen_manifest(instance="k_norm_train", mode="B", provider="qwen35_rms"))
    with pytest.raises(ValueError):
        validate_manifest(qwen_manifest(instance="k_norm_train", mode="B", provider="qwen35_rms_fused"))
    with pytest.raises(ValueError, match="not_applicable"):
        validate_manifest(qwen_manifest(instance="q_norm_rollout", mode="F_training"))
    with pytest.raises(ValueError, match="not_applicable"):
        validate_manifest(qwen_manifest(instance="q_norm_train", mode="F_inference"))
    for control in ("aa", "known_2x"):
        assert validate_manifest(qwen_manifest(instance="k_norm_rollout", control=control))
    assert expected_outputs(qwen_manifest(instance="q_norm_rollout")["case"], "qwen35_rms")[0]["shape"] == [16 * 1024, 256]


class FakeLiger:
    """Records what the Liger entry points receive; mirrors the pinned ABI (X.view(-1, dim) would fail on unmergeable views)."""
    def __init__(self):
        self.calls = []

    def rms_norm_forward(self, X, W, eps, offset, casting_mode, row_mode):
        import torch
        X2 = X.view(-1, X.shape[-1])
        self.calls.append(("fwd", tuple(X.shape), X2.data_ptr()))
        return torch.zeros_like(X2), X2, torch.zeros(X2.shape[0]), 256, 4, 1

    def rms_norm_backward(self, dY, X, W, RSTD, offset, casting_mode, BLOCK_SIZE, num_warps, in_place, row_mode):
        import torch
        self.calls.append(("bwd", tuple(dY.shape), tuple(X.shape)))
        return torch.zeros_like(X), torch.zeros(X.shape[1])


@pytest.mark.parametrize("name", HEADS)
def test_liger_baseline_sees_reshaped_rows_and_candidate_the_strided_view(name):
    import torch
    shape = QWEN35_SHAPES[name]
    mode = "F+B" if "train" in name else "F_inference"
    case = {"family": "rms_norm", "model": "qwen35", "instance": name, "length": 3, "concurrency": 1, "width": 256,
            "rows_per_token": shape["rows_per_token"], "mode": mode}
    inputs = leaves.make_heads_inputs(case, 1)
    liger = FakeLiger()
    liger_module = types.SimpleNamespace(rms_norm_forward=liger.rms_norm_forward, rms_norm_backward=liger.rms_norm_backward)
    route = {}
    run = leaves.bind_rms_heads("liger_rms", case, [liger_module], inputs, route)
    out = run()
    rows = 3 * shape["rows_per_token"]
    assert [o.shape for o in out][0] == (rows, 256) and liger.calls[0][1] == (rows, 256)
    assert route["configuration"]["layout"]["is_view_mergeable"] is ("train" in name)
    if mode == "F+B":
        assert liger.calls[-1] == ("bwd", (rows, 256), (rows, 256))
    # the candidate: the 3-D strided view reaches the kernel and the visible output is the free [rows, 256] view
    seen = []

    def fwd(x, w, eps):
        seen.append((tuple(x.shape), x.stride()))
        return torch.zeros(x.shape, dtype=x.dtype)
    nr = types.SimpleNamespace(qwen35_zero_centered_rms_norm_forward=fwd)
    if mode == "F_inference":
        out = leaves.bind_rms_heads("qwen35_rms", case, [nr], inputs, {})()
        assert seen == [((3, shape["rows_per_token"], 256), (QWEN35_SHAPES[name]["layout"]["backing_cols"],
                                                             shape["layout"]["head_stride"], 1))]
        assert out[0].shape == (rows, 256)


# ---------------------------------------------------------------- GDN gated RMSNorm
def test_gated_matrix_counts_declarations_and_ids():
    prefill, decode = cells("gdn_gated_norm", "prefill"), cells("gdn_gated_norm", "decode")
    run = lambda cs: [c for c in cs if c["support"] != "not_applicable"]
    na = [c for c in prefill + decode if c["support"] == "not_applicable"]
    count = lambda mode, phase, inst: sum(c["mode"] == mode and c["phase"] == phase and c["instance"] == inst for c in run(prefill + decode))
    assert count("F_inference", "prefill", "rollout") == len(PREFILL_LENGTHS) and count("F_inference", "decode", "rollout") == len(CONCURRENCIES)
    for mode in TRAINING_MODES:
        assert count(mode, "prefill", "train") == len(PREFILL_LENGTHS) and count(mode, "prefill", "rollout") == 0
    assert count("F_inference", "prefill", "train") == count("F_inference", "decode", "train") == 0
    assert len(na) == 5 and len(run(prefill + decode)) + len(na) == len(prefill) + len(decode)
    assert {(c["instance"], c["mode"], c["phase"]) for c in na} == (
        {("rollout", m, "prefill") for m in TRAINING_MODES} | {("train", "F_inference", p) for p in ("prefill", "decode")})
    assert all(c["candidate"] == "qwen35_gated_norm" and c["baseline"] == "fla_gated_norm" for c in prefill + decode)
    assert {c["rows"] for c in run(prefill) if c["instance"] == "rollout"} == {32 * n for n in PREFILL_LENGTHS}
    assert {c["rows"] for c in run(decode)} == {32 * b for b in CONCURRENCIES}
    ids = [c["cell_id"] for c in prefill + decode]
    assert len(set(ids)) == len(ids) and "qwen35-gnorm-train-fb-prefill-327680" in ids and "qwen35-gnorm-rollout-finf-decode-128" in ids
    assert not any(c["resource_review"] for c in run(prefill + decode))
    with pytest.raises(ValueError, match="no decode"):
        cells("gdn_gated_norm", "decode", mode="B")


def test_gated_outputs_and_dw_dtype_per_arm():
    case = leaf_manifest("gdn_gated_norm", "F+B", "train")["case"]
    assert output_names(case) == ("y", "dx", "dg", "dw") and output_names({**case, "mode": "B"}) == ("dx", "dg", "dw")
    cand, base = expected_outputs(case, "qwen35_gated_norm"), expected_outputs(case, "fla_gated_norm")
    assert [o["shape"] for o in cand] == [[1024 * 32, 128]] * 3 + [[128]] == [o["shape"] for o in base]
    assert cand[3]["dtype"] == "torch.float32" and base[3]["dtype"] == "torch.bfloat16"        # native dW dtype per arm
    assert expected_outputs(case, "qwen35_gated_norm_twice") == cand
    assert [o["dtype"] for o in cand[:3]] == ["torch.bfloat16"] * 3


def test_gated_manifest_validation_fidelity_and_controls():
    for mode, instance in (("F_inference", "rollout"), ("F_training", "train"), ("B", "train"), ("F+B", "train")):
        assert validate_manifest(leaf_manifest("gdn_gated_norm", mode, instance))
        for control in ("aa", "known_2x"):
            assert validate_manifest(leaf_manifest("gdn_gated_norm", mode, instance, control=control))
    assert validate_manifest(leaf_manifest("gdn_gated_norm", "F_inference", "rollout", phase="decode", length=1, concurrency=128))
    for mutate, message in ((lambda m: m["case"].update(instance="hidden"), "leaves.FAMILIES shapes"),
                             (lambda m: m["case"].update(width=256), "leaves.FAMILIES shapes"),
                             (lambda m: m["case"].update(mode="F_training"), "not_applicable"),
                             (lambda m: m["arms"]["candidate"].update(provider="qwen35_rms"), "not valid for the gdn_gated_norm"),
                             (lambda m: m["arms"]["baseline"].update(provider="liger_rms"), "provider"),
                             (lambda m: m["fidelity"].update(output_mae={"nope": 1.0}), "unknown output")):
        m = leaf_manifest("gdn_gated_norm", "F_inference", "rollout")
        mutate(m)
        with pytest.raises(ValueError, match=message):
            validate_manifest(m)
    with pytest.raises(ValueError, match="no decode"):
        validate_manifest(leaf_manifest("gdn_gated_norm", "B", "train", phase="decode", length=1, concurrency=8))
    f = leaf_manifest("gdn_gated_norm", "F+B", "train", length=65536)["fidelity"]
    assert f["mae"] == 3e-3 and f["dw_mae"] == pytest.approx(3e-3 * math.sqrt(65536 * 32))
    limits = fidelity_thresholds(leaf_manifest("gdn_gated_norm", "F+B", "train", length=65536)["case"], f)
    assert [l["mae"] for l in limits[:3]] == [3e-3] * 3 and limits[3]["mae"] == f["dw_mae"]
    assert "dw_mae" not in leaf_manifest("gdn_gated_norm", "F_training", "train")["fidelity"]


def test_gated_validate_pair_holds_each_arm_to_its_dw_dtype(tmp_path):
    m = leaf_manifest("gdn_gated_norm", "B", "train")
    a, b = (receipt(m, arm, 0, tmp_path, saved=False) for arm in ("candidate", "baseline"))
    declared = {arm: expected_outputs(m["case"], m["arms"][arm]["provider"]) for arm in ("candidate", "baseline")}
    for r, arm in ((a, "candidate"), (b, "baseline")):
        r["output_contract"] = declared[arm]
        r["measurement"]["changed_input_graph"] = [{"exact": True, "equal": n, "total": n} for n in (
            math.prod(o["shape"]) * (4 if o["dtype"] == "torch.float32" else 2) for o in declared[arm])]
    validate_pair(m, a, b, 0)           # candidate FP32 dW and FLA BF16 dW: each arm is held to its own declared dtype
    a["output_contract"] = declared["baseline"]
    with pytest.raises(ValueError):
        validate_pair(m, a, b, 0)


class FakeFLA:
    """FLA LayerNormGatedFunction stand-in with the pinned signature; records the tensors it is handed."""
    calls = []

    class LayerNormGatedFunction:
        @staticmethod
        def forward(ctx, x, g, weight, bias, activation, residual=None, eps=1e-6, prenorm=False, residual_in_fp32=False,
                    is_rms_norm=False):
            FakeFLA.calls.append(("fwd", tuple(x.shape), tuple(g.shape), g.stride(), weight.dtype, activation, is_rms_norm, eps))
            ctx.save_for_backward(x, g, weight)
            ctx.shape = x.shape
            import torch
            return torch.zeros_like(x)

        @staticmethod
        def backward(ctx, dy, *args):
            import torch
            x, g, weight = ctx.saved_tensors
            FakeFLA.calls.append(("bwd", tuple(dy.shape)))
            return torch.zeros_like(x), torch.zeros_like(g), torch.zeros(128, dtype=weight.dtype), None, None, None, None, None, None, None


@pytest.mark.parametrize("instance,mode", [("rollout", "F_inference"), ("train", "F_training"), ("train", "B"), ("train", "F+B")])
def test_fla_baseline_adapter_call_contract(instance, mode):
    import torch
    FakeFLA.calls = []
    case = {"family": "gdn_gated_norm", "model": "qwen35", "instance": instance, "mode": mode, "length": 3, "concurrency": 1,
            "width": 128, "rows_per_token": 32}
    inputs = leaves.make_gated_inputs(case, 3)
    assert inputs["x"].shape == (3, 32, 128) and inputs["gate"].shape == ((3, 12352) if instance == "rollout" else (3, 32, 128))
    module = types.SimpleNamespace(LayerNormGatedFunction=FakeFLA.LayerNormGatedFunction)
    route = {}
    run = leaves.bind_gated("fla_gated_norm", case, [module], inputs, route)
    built_outside = list(FakeFLA.calls)
    assert (built_outside == []) is (mode != "B")            # B builds FLA's own saved state outside the timed body
    out = run()
    assert all(o.shape[0] == 96 for o in out[:-1] if o.ndim == 2)
    names = [c[0] for c in FakeFLA.calls]
    assert names == {"F_inference": ["fwd"], "F_training": ["fwd"], "B": ["fwd", "bwd"], "F+B": ["fwd", "bwd"]}[mode]
    fwd = next(c for c in FakeFLA.calls if c[0] == "fwd")
    gate_shape, gate_stride = fwd[2], fwd[3]
    assert fwd[5] == "swish" and fwd[6] is True and fwd[7] == 1e-6
    if instance == "rollout":
        assert gate_shape == (3, 32, 128) and gate_stride == (12352, 128, 1)       # the strided view, as the model holds it
        assert fwd[4] == torch.bfloat16
    else:
        assert fwd[4] == torch.bfloat16                      # FP32 master cast to the BF16 wire weight for FLA
    assert route["configuration"]["entry"].startswith("LayerNormGatedFunction") and "fla_revision" in route["configuration"]


class FakeGatedNorm:
    calls = []

    @staticmethod
    def forward(ctx, x, gate, weight, eps):
        FakeGatedNorm.calls.append(("fwd", weight.dtype, ctx.needs_input_grad))
        ctx.save_for_backward(x, gate, weight)
        return x.clone()

    @staticmethod
    def backward(ctx, dy):
        import torch
        FakeGatedNorm.calls.append(("bwd", ctx.needs_input_grad[:3]))
        x, gate, weight = ctx.saved_tensors
        return x.clone(), x.clone(), torch.zeros(128, dtype=weight.dtype), None


@pytest.mark.parametrize("mode", ["F_training", "B", "F+B"])
def test_candidate_gated_adapter_runs_the_hf_function_bodies(mode):
    import torch
    FakeGatedNorm.calls = []
    case = {"family": "gdn_gated_norm", "model": "qwen35", "instance": "train", "mode": mode, "length": 2, "concurrency": 1,
            "width": 128, "rows_per_token": 32}
    inputs = leaves.make_gated_inputs(case, 3)
    assert inputs["weight"].dtype == torch.float32 and ("dy" in inputs) == (mode != "F_training")
    hf = types.ModuleType(leaves._HF)
    hf._GatedNorm = FakeGatedNorm
    route = {}
    run = leaves.bind_gated("qwen35_gated_norm", case, [hf], inputs, route)
    # B: forward once outside (saved state); the warm-up run adds one backward. F+B: one fwd+bwd per run.
    outside = [c[0] for c in FakeGatedNorm.calls]
    assert outside == {"F_training": [], "B": ["fwd", "bwd"], "F+B": ["fwd", "bwd"]}[mode]
    FakeGatedNorm.calls = []
    out = run()
    assert [c[0] for c in FakeGatedNorm.calls] == {"F_training": ["fwd"], "B": ["bwd"], "F+B": ["fwd", "bwd"]}[mode]
    assert all(c[2] == (True, True, True, False) for c in FakeGatedNorm.calls if c[0] == "fwd")
    assert out[0].shape == (64, 128) and (out[-1].shape == (128,)) is (mode != "F_training")
    assert (out[-1].dtype == torch.float32) is (mode != "F_training")           # dW in the master dtype
    assert ("reuse" in route["configuration"]) is (mode != "F_training")


def test_gated_provider_pins_follow_mode_and_fla_source(tmp_path, monkeypatch):
    base = {"model": "qwen35", "family": "gdn_gated_norm"}
    f = provider_modules("qwen35_gated_norm", {**base, "mode": "F_inference"})
    assert f == ("invariant_kernel.kernels.qwen35.norm_rope",)
    train = provider_modules("qwen35_gated_norm", {**base, "mode": "F_training"})
    assert train[0].endswith("qwen3_5.modeling") and not any("native_backward" in n for n in train)
    both = provider_modules("qwen35_gated_norm", {**base, "mode": "F+B"})
    assert set(both) - set(train) == {"invariant_kernel.integrations.transformers.qwen3_5.native_backward",
                                      "invariant_kernel.kernels.gdn.gated_norm_stats", "fla.modules.fused_norm_gate"}
    assert provider_modules("fla_gated_norm", {**base, "mode": "B"}) == ("fla.modules.fused_norm_gate",)
    monkeypatch.setenv(leaves.FLA_SOURCE_ENV, str(tmp_path / "fla-src"))
    assert leaves.extra_roots(base) == (tmp_path / "fla-src",) and leaves.extra_roots({"family": "moe_route"}) == ()
    assert leaves.FLA_REVISION == "ebf3a0cff2be3e6f2b2f99820b8fe4e28855ced0"


def test_fla_revision_matches_the_repo_pin():
    pin = (Path(repo_src()) / "invariant_kernel/kernels/gdn/fla_backward.py").read_text()
    assert f'_QUALIFIED_FLA_REVISION = "{leaves.FLA_REVISION}"' in pin
    assert "_FLA_SOURCE_ENV" not in pin


# ---------------------------------------------------------------- MoE routing
def test_route_matrix_counts_declarations_and_ids():
    prefill, decode = cells("moe_route", "prefill"), cells("moe_route", "decode")
    run = [c for c in prefill + decode if c["support"] != "not_applicable"]
    na = [c for c in prefill + decode if c["support"] == "not_applicable"]
    for inst in ("route", "topk"):
        mine = [c for c in run if c["instance"] == inst]
        assert (sum(c["phase"] == "prefill" and c["mode"] == "F_inference" for c in mine), sum(c["phase"] == "decode" for c in mine),
                sum(c["mode"] == "F_training" for c in mine)) == (len(PREFILL_LENGTHS), len(CONCURRENCIES), len(PREFILL_LENGTHS))
    assert len(run) + len(na) == len(prefill) + len(decode) and len(na) == 4 and {(c["mode"], c["phase"]) for c in na} == {("B", "prefill"), ("F+B", "prefill")}
    assert all("native torch autograd" in c["reason"] for c in na)
    assert {c["rows"] for c in run if c["phase"] == "decode"} == set(CONCURRENCIES)             # M = concurrency tokens
    assert {c["rows"] for c in run if c["phase"] == "prefill"} == set(PREFILL_LENGTHS)          # no 131071 cap for routing
    ids = [c["cell_id"] for c in prefill + decode]
    assert len(set(ids)) == len(ids) and "qwen35-route-topk-ftrain-prefill-327680" in ids and "qwen35-route-route-b-prefill-1024-na" in ids


def test_route_outputs_and_manifests():
    case = leaf_manifest("moe_route", "F_inference", "route")["case"]
    assert output_names(case) == ("logits", "weights", "ids") and output_names({**case, "instance": "topk"}) == ("weights", "ids")
    exp = expected_outputs(case, "qwen35_route")
    assert [(o["shape"], o["dtype"]) for o in exp] == [([1024, 256], "torch.float32"), ([1024, 8], "torch.float32"), ([1024, 8], "torch.int32")]
    assert expected_outputs(case, "torch_route") == exp
    for instance in ("route", "topk"):
        for mode in ("F_inference", "F_training"):
            assert validate_manifest(leaf_manifest("moe_route", mode, instance))
            for control in ("aa", "known_2x"):
                assert validate_manifest(leaf_manifest("moe_route", mode, instance, control=control))
        assert validate_manifest(leaf_manifest("moe_route", "F_inference", instance, phase="decode", length=1, concurrency=1))
    for mode in ("B", "F+B"):
        with pytest.raises(ValueError, match="not_applicable"):
            validate_manifest(leaf_manifest("moe_route", mode, "route"))
    f = leaf_manifest("moe_route", "F_inference", "route")["fidelity"]
    assert f == {"mae": 1e-6, "cosine": 0.999999, "output_mae": {"ids": 0.0, "logits": 0.0}}
    assert leaf_manifest("moe_route", "F_inference", "topk")["fidelity"]["output_mae"] == {"ids": 0.0}
    assert [l["mae"] for l in fidelity_thresholds(case, f)] == [0.0, 1e-6, 0.0]


def test_route_logits_are_tie_free_deterministic_and_chunk_invariant():
    import torch
    a = leaves.make_route_logits(300, 5, chunk=128)
    assert a.dtype == torch.bfloat16 and a.shape == (300, 256) and torch.isfinite(a.float()).all()
    assert torch.equal(a, leaves.make_route_logits(300, 5, chunk=128)) and not torch.equal(a, leaves.make_route_logits(300, 6, chunk=128))
    s = a.float().sort(dim=1).values
    assert bool((s[:, 1:] != s[:, :-1]).all())                      # every row is tie-free
    raw = torch.randn((64, 256), generator=torch.Generator().manual_seed(0)).to(torch.bfloat16)
    assert bool((raw.float().sort(1).values[:, 1:] == raw.float().sort(1).values[:, :-1]).any())   # plain randn does tie
    fixed = leaves.make_distinct_bf16(torch, raw.clone())
    assert bool((fixed.float().sort(1).values[:, 1:] != fixed.float().sort(1).values[:, :-1]).all())
    assert float((fixed.float() - raw.float()).abs().max()) < 0.2   # bumps are a few BF16 ulps at most


def candidate_semantics(logits):
    """Pure-torch statement of moe_routing._ordered_topk_kernel: descending by value, ties by increasing expert id,
    FP32 softmax of the selected logits."""
    import torch
    x = logits.float()
    values, ids = torch.sort(x, dim=1, descending=True, stable=True)
    values, ids = values[:, :8], ids[:, :8]
    raw = torch.exp(values - values[:, :1])
    return raw / raw.sum(1, keepdim=True), ids.to(torch.int32)


def test_torch_route_baseline_matches_hf_semantics_and_the_candidate_within_the_declared_tolerance():
    import torch
    import torch.nn.functional as F
    logits = leaves.make_route_logits(2000, 11)
    for instance in ("route", "topk"):
        case = {"family": "moe_route", "instance": instance, "mode": "F_inference", "length": 2000, "concurrency": 1, "width": 256}
        route = {}
        out = leaves.bind_route("torch_route", case, [None], {"logits": logits}, route)()
        names = output_names(case)
        got = dict(zip(names, out))
        probs = F.softmax(logits, dim=-1, dtype=torch.float)             # HF Qwen3_5MoeTopKRouter, line for line
        top, idx = torch.topk(probs, 8, dim=-1)
        top /= top.sum(dim=-1, keepdim=True)
        assert torch.equal(got["weights"], top) and torch.equal(got["ids"], idx.to(torch.int32)) and got["ids"].dtype == torch.int32
        assert ("logits" in got) is (instance == "route") and (instance == "topk" or torch.equal(got["logits"], logits.float()))
        w, i = candidate_semantics(logits)
        assert torch.equal(i, got["ids"])                                 # exact membership AND order on tie-free input
        assert float((w - got["weights"]).abs().mean()) < 1e-6 and float((w - got["weights"]).abs().max()) < 1e-6
        assert "HF Qwen3_5MoeTopKRouter" in route["configuration"]["semantics"] and "omitted" in route["configuration"]


class FakeRouting:
    def __init__(self):
        self.launches = []
        self._ordered_topk_kernel = self

    def __getitem__(self, grid):
        def launch(logits, weights, ids, stride, **kw):
            self.launches.append((grid, stride, kw, tuple(weights.shape), ids.dtype, kw["expanded_logits_ptr"].shape))
        return launch

    def ordered_topk(self, logits, k):
        import torch
        self.launches.append(("wrapper", k))
        return torch.zeros((logits.shape[0], k)), torch.zeros((logits.shape[0], k), dtype=torch.int32)


def test_candidate_route_adapter_reproduces_the_qwen35_route_launch():
    import inspect
    import torch
    fake = FakeRouting()
    logits = leaves.make_route_logits(8, 1)
    case = {"family": "moe_route", "instance": "route", "mode": "F_training", "length": 8, "concurrency": 1, "width": 256}
    run = leaves.bind_route("qwen35_route", case, [fake], {"logits": logits}, {})
    with torch.inference_mode():
        weights = run()
    (grid, stride, kw, wshape, idtype, eshape), = fake.launches
    assert grid == (8,) and stride == 256 and wshape == (8, 8) and idtype == torch.int32 and eshape == (8, 256)
    assert {k: kw[k] for k in ("E", "K", "num_warps", "num_stages")} == {"E": 256, "K": 8, "num_warps": 8, "num_stages": 1}
    topk = leaves.bind_route("qwen35_route", {**case, "instance": "topk"}, [fake], {"logits": logits}, {})()
    assert fake.launches[-1] == ("wrapper", 8) and len(topk) == 2
    # the adapter copies the production launch: guard against drift
    from invariant_kernel.kernels.qwen35 import moe as qwen35_moe
    src = inspect.getsource(qwen35_moe.qwen35_route)
    for needle in ("E=256,", "K=8,", "expanded_logits_ptr=logits,", "num_warps=8,", "num_stages=1,", "rounded_logits.stride(0)"):
        assert needle in src, needle
    assert "torch.empty_like(rounded_logits, dtype=torch.float32)" in src


# ---------------------------------------------------------------- fused add + norm
def test_add_norm_matrix_manifests_and_adapter():
    import torch
    prefill, decode = cells("fused_add_norm", "prefill"), cells("fused_add_norm", "decode")
    run = [c for c in prefill + decode if c["support"] != "not_applicable"]
    na = [c for c in prefill + decode if c["support"] == "not_applicable"]
    assert len(run) == 2 * (len(PREFILL_LENGTHS) + len(CONCURRENCIES)) and len(na) == 6 and {c["mode"] for c in run} == {"F_inference"}
    assert {(c["instance"], c["mode"]) for c in na} == {(i, m) for i in ("add_norm", "moe_add_norm") for m in TRAINING_MODES}
    assert {c["rows"] for c in run if c["phase"] == "decode"} == set(CONCURRENCIES)
    case = leaf_manifest("fused_add_norm", "F_inference", "moe_add_norm")["case"]
    assert [o["shape"] for o in expected_outputs(case, "qwen35_add_norm")] == [[1024, 2048]] * 2
    assert validate_manifest(leaf_manifest("fused_add_norm", "F_inference", "add_norm", control="known_2x"))
    with pytest.raises(ValueError, match="not_applicable"):
        validate_manifest(leaf_manifest("fused_add_norm", "B", "add_norm"))
    case = {"family": "fused_add_norm", "instance": "moe_add_norm", "mode": "F_inference", "length": 4, "concurrency": 1, "width": 2048}
    inputs = leaves.make_inputs(case, 2)
    assert set(inputs) == {"x", "residual", "extra", "weight"} and "extra" not in leaves.make_inputs({**case, "instance": "add_norm"}, 2)
    calls = []

    def fused(X, R, W, eps, offset, casting_mode):
        calls.append((X.shape, offset, casting_mode, X.dtype))
        return torch.zeros_like(X), torch.zeros_like(X), None, 0, 0, 0, 0
    liger = types.SimpleNamespace(fused_add_rms_norm_forward=fused)
    out = leaves.bind_add_norm("liger_add_norm", case, [liger], inputs, {})()
    assert len(out) == 2 and calls == [(torch.Size([4, 2048]), 1.0, "gemma", torch.bfloat16)]


def test_add_norm_baseline_abi_matches_the_installed_liger():
    import inspect
    try:
        from liger_kernel.ops import fused_add_rms_norm as m
    except ImportError:
        pytest.skip("liger_kernel is not installed in this interpreter")
    assert list(inspect.signature(m.fused_add_rms_norm_forward).parameters) == ["X", "R", "W", "eps", "offset", "casting_mode"]


# ---------------------------------------------------------------- manifests, controls, cache policy
def fla_stub(tmp_path):
    root = tmp_path / "fla-source"
    (root / "fla/modules").mkdir(parents=True)
    (root / "fla/__init__.py").write_text("")
    (root / "fla/modules/__init__.py").write_text("")
    (root / "fla/modules/fused_norm_gate.py").write_text("# stub\n")
    return root


def leaf_site(tmp_path):
    site = stub_site(tmp_path)
    for rel in ("liger_kernel/ops/rms_norm.py", "liger_kernel/ops/fused_add_rms_norm.py"):
        (site / rel).parent.mkdir(parents=True, exist_ok=True)
        (site / rel).write_text(f"# stub {rel}\n")
    return site


@pytest.mark.skipif(repo_src() is None, reason="invariant_kernel is not importable")
@pytest.mark.parametrize("family,controls", [("gdn_gated_norm", 6), ("moe_route", 5), ("fused_add_norm", 4)])
def test_leaf_manifest_generation(tmp_path, monkeypatch, family, controls):
    monkeypatch.setenv(leaves.FLA_SOURCE_ENV, str(fla_stub(tmp_path)))
    runnable = sum(c["support"] != "not_applicable" for c in coverage_module.required_cells(family, "qwen35"))
    index = manifests_module.generate(family, "qwen35", tmp_path / "out", python=sys.executable, site=leaf_site(tmp_path),
                                      artifact_dir="/tmp/artifacts", revision="test", controls=True, src_roots=[repo_src()])
    cells_ = [i for i in index if "control" not in i]
    assert len(cells_) == runnable and len(index) == runnable + controls and not any(i["cell_id"].endswith("-na") for i in index)
    spec = leaves.FAMILIES[family]
    for item in index:
        m = json.loads(Path(item["manifest"]).read_text())
        assert validate_manifest(m) and m["comparison"] == "same_runtime"
        assert m["arms"]["candidate"]["python"] == m["arms"]["baseline"]["python"] == sys.executable
        assert m["measurement"]["cache_policy"] == (DECODE_CACHE_POLICY if m["case"]["phase"] == "decode" else "cold_l2") == (
            "hot" if m["case"]["phase"] == "decode" else "cold_l2")                      # per-phase cache policy
        assert "input_copies" not in m["measurement"] and m["artifact_dir"] == "/tmp/artifacts"
        if "control" in item:
            assert m["control"] in ("aa", "known_2x") and m["case"]["family"] == family
            assert m["arms"]["baseline"]["provider"] == (spec["candidate"] if m["control"] == "aa" else spec["candidate"] + "_twice")
        else:
            assert m["arms"]["baseline"]["provider"] == spec["baseline"] and m["control"] == "none"
            assert item["expected_output_bytes"] > 0
    ctl = [i["cell_id"] for i in index if "control" in i]
    assert any("-decode-1" in c for c in ctl) and any("-prefill-" in c for c in ctl)           # M=1 hot controls exist
    assert sum(c.startswith("ctl-aa") for c in ctl) and sum(c.startswith("ctl-2x") for c in ctl)
    if family == "fused_add_norm":
        assert "ctl-2x-qwen35-addnorm-add_norm-finf-prefill-16384" in ctl
        assert not any(c.startswith("ctl-2x") and "-decode-1" in c for c in ctl)
    idx = json.loads((tmp_path / "out/index.json").read_text())
    assert len(idx["cells"]) == len(index) and len((tmp_path / "out/queue.txt").read_text().splitlines()) == len(index)


@pytest.mark.skipif(repo_src() is None, reason="invariant_kernel is not importable")
def test_gated_pins_include_the_fla_checkout_and_the_candidate_backward(tmp_path, monkeypatch):
    root = fla_stub(tmp_path)
    monkeypatch.setenv(leaves.FLA_SOURCE_ENV, str(root))
    index = manifests_module.generate("gdn_gated_norm", "qwen35", tmp_path / "out", python=sys.executable, site=leaf_site(tmp_path),
                                      artifact_dir="/tmp/a", revision="t", lengths=(1024,), concurrencies=(1,), src_roots=[repo_src()])
    by_id = {i["cell_id"]: json.loads(Path(i["manifest"]).read_text()) for i in index}
    fb = by_id["qwen35-gnorm-train-fb-prefill-1024"]
    assert str((root / "fla/modules/fused_norm_gate.py").resolve()) in fb["arms"]["baseline"]["files"]
    assert any(p.endswith("native_backward.py") for p in fb["arms"]["candidate"]["files"])
    assert any(p.endswith("fused_norm_gate.py") for p in fb["arms"]["candidate"]["files"])        # candidate B loads FLA too
    rollout = by_id["qwen35-gnorm-rollout-finf-prefill-1024"]
    assert not any("native_backward" in p for p in rollout["arms"]["candidate"]["files"])


@pytest.mark.skipif(repo_src() is None, reason="invariant_kernel is not importable")
def test_rms_heads_controls_are_generated_with_the_rms_family(tmp_path):
    site = leaf_site(tmp_path)
    index = manifests_module.generate("rms_norm", "qwen35", tmp_path / "out", python=sys.executable, site=site, artifact_dir="/tmp/a",
                                      revision="t", controls=True, lengths=(1024,), concurrencies=(1,), src_roots=[repo_src()])
    ctl = sorted(i["cell_id"] for i in index if "control" in i)
    heads = [c for c in ctl if any(n in c for n in ("q_norm_rollout", "k_norm_rollout", "q_norm_train", "k_norm_train"))]
    assert len(heads) == 6 and len(ctl) == 14
    assert "ctl-2x-qwen35-rms-hidden-finf-prefill-16384" in ctl
    assert "ctl-2x-qwen35-rms-q_norm_rollout-finf-prefill-16384" in heads and "ctl-aa-qwen35-rms-q_norm_train-fb-prefill-1024-defaultbwd" in heads
    assert not any(c.startswith("ctl-2x") and "-decode-1" in c for c in ctl)
    m = json.loads(Path(next(i for i in index if i["cell_id"] == "ctl-aa-qwen35-rms-q_norm_rollout-finf-decode-1")["manifest"]).read_text())
    assert m["measurement"]["cache_policy"] == "hot" and m["control"] == "aa"


# ---------------------------------------------------------------- coverage and CLI
def fake_leaf_run(root, name, cell):
    run = root / name
    m = leaf_manifest(cell["family"], cell["mode"], cell["instance"], cell["phase"], cell["length"], cell["concurrency"])
    write_json(run / "manifest.json", m)
    write_json(run / "report.json", {"manifest_sha256": digest(m), "status": "diagnostic_complete", "validation": "full_output_round0",
                                     "failures": [], "ratio": {"candidate_over_baseline": 1.0, "confidence_95": [0.9, 1.1],
                                                               "resolution": "unresolved"}})


@pytest.mark.parametrize("family,declared", [("gdn_gated_norm", 5), ("moe_route", 4), ("fused_add_norm", 6)])
def test_leaf_coverage_counts_not_applicable_as_covered(tmp_path, capsys, family, declared):
    req = coverage_module.required_cells(family, "qwen35")
    runnable = sum(c["support"] != "not_applicable" for c in req)
    report = coverage_module.coverage(family, "qwen35", tmp_path)
    assert (report["required"], report["done"], report["missing"], report["not_applicable"], report["complete"]) == (
        runnable + declared, 0, runnable, declared, False)
    for i, cell in enumerate(c for c in req if c["support"] != "not_applicable"):
        fake_leaf_run(tmp_path, f"r{i}", cell)
    full = coverage_module.coverage(family, "qwen35", tmp_path)
    assert (full["done"], full["missing"], full["not_applicable"], full["complete"]) == (runnable, 0, declared, True)
    assert coverage_module.render(full).count("NOT_APPLICABLE") == declared
    from tools.kernel_benchmark.__main__ import main
    main(["coverage", "--family", family, "--model", "qwen35", "--runs", str(tmp_path)])      # complete: exit 0


def test_leaf_cli_matrix_and_template(tmp_path):
    for family, na in (("gdn_gated_norm", 5), ("moe_route", 4), ("fused_add_norm", 6)):
        count = len(coverage_module.required_cells(family, "qwen35"))
        r = subprocess.run([sys.executable, "-m", "tools.kernel_benchmark", "matrix", "--family", family, "--phase", "all",
                            "--output", str(tmp_path / "m.json")], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        plan = json.loads((tmp_path / "m.json").read_text())
        assert plan["cell_count"] == count and plan["not_applicable"] == na and "leaves.FAMILIES" in plan["shape_assumption"]
        r = subprocess.run([sys.executable, "-m", "tools.kernel_benchmark", "template", "--family", family,
                            "--output", str(tmp_path / "t.json")], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        t = json.loads((tmp_path / "t.json").read_text())
        assert t["case"]["family"] == family and t["arms"]["baseline"]["provider"] == leaves.FAMILIES[family]["baseline"]


# ---------------------------------------------------------------- campaign config and dry run
def test_seeded_leaf_family_entries_and_fla_env(tmp_path):
    cfg = camp.load_config(write_synthetic_qwen35_toml(tmp_path))
    fams = {f["name"]: f for f in camp.pick_families(cfg)}
    assert set(fams) == {"qwen35_rms_norm", "qwen35_moe", "qwen35_linear", "qwen35_gdn_gated_norm", "qwen35_moe_route", "qwen35_fused_add_norm", "qwen35_gdn", "qwen35_attention"}
    assert len(camp.select_cells(fams["qwen35_rms_norm"])) == len(coverage_module.required_cells("rms_norm", "qwen35"))
    expected = {"qwen35_gdn_gated_norm": ("gdn_gated_norm", "fla", "q35-gnorm"),
                "qwen35_moe_route": ("moe_route", "golden", "q35-route"),
                "qwen35_fused_add_norm": ("fused_add_norm", "liger", "q35-addnorm")}
    for name, (fam_key, env, slug) in expected.items():
        f = fams[name]
        assert len(camp.select_cells(f)) == len(coverage_module.required_cells(fam_key, "qwen35"))
        assert f["candidate_env"] == f["baseline_env"] == env
        assert f["runs_dir"].endswith(slug) and f["manifests_dir"].endswith(slug) and f["results_dir"].endswith(slug)
        assert f["controls"] == ["aa", "known_2x"] and f["max_output_bytes"] == 16 << 30
    fla = cfg["env"]["fla"]
    assert fla["python"] == f"{camp._resolve_kbench_root()}/fla/bin/python" and "fla.modules.fused_norm_gate" in fla["imports"]
    assert any(leaves.FLA_REVISION in c for c in fla["build"])
    gated = fams["qwen35_gdn_gated_norm"]
    assert gated["pythonpath"] == [f"{tmp_path}/fla-source"] and "env_vars" not in gated


def leaf_toml(tmp_path, family, extra=""):
    path = tmp_path / "leaf.toml"
    src = repo_src()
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
name = "f"
family = "{family}"
model = "qwen35"
candidate_env = "e"
baseline = "{leaves.FAMILIES[family]['baseline']}"
pythonpath = ["{tmp_path}/fla-source"]
env_vars = {{ {leaves.FLA_SOURCE_ENV} = "{tmp_path}/fla-source" }}
{extra}
""")
    return path


@pytest.mark.skipif(repo_src() is None, reason="invariant_kernel is not importable")
@pytest.mark.parametrize("family,controls", [("gdn_gated_norm", 6), ("moe_route", 5), ("fused_add_norm", 4)])
def test_leaf_campaign_dry_run_and_run(monkeypatch, tmp_path, family, controls):
    total = sum(c["support"] != "not_applicable" for c in coverage_module.required_cells(family, "qwen35"))
    monkeypatch.setattr(manifests_module, "site_packages", lambda python: leaf_site(tmp_path))
    monkeypatch.setattr(camp, "check_envs", lambda *a, **k: None)
    monkeypatch.setenv(leaves.FLA_SOURCE_ENV, str(fla_stub(tmp_path)))
    calls, clock = [], [1_800_000_000.0]

    def execute(cmd, log, timeout, env=None):
        out = Path(cmd[cmd.index("--output") + 1])
        calls.append({"name": out.name, "env": env})
        clock[0] += 10
        Path(log).write_text("log\n")
        m = json.loads(Path(cmd[cmd.index("--manifest") + 1]).read_text())
        m["measurement"]["invocations_per_sample"] = 3
        out.mkdir()
        write_json(out / "manifest.json", m)
        r, ci, res = {"aa": (1.0, [0.99, 1.01], "unresolved"), "known_2x": (0.5, [0.495, 0.505], "candidate_faster"),
                      "none": (0.97, [0.96, 0.98], "candidate_faster")}[m.get("control", "none")]
        write_json(out / "report.json", {"manifest_sha256": digest(m), "status": "diagnostic_complete", "validation": "full_output_round0",
                                         "failures": [], "pairs": [{"fidelity": {"checks": [{"mae": 0.0, "cosine": 1.0, "max_abs": 0.0}] * 4}}],
                                         "ratio": {"candidate_over_baseline": r, "confidence_95": ci, "resolution": res, "process_pairs": 4,
                                                   "candidate_process_medians_ms": [1.0] * 4, "baseline_process_medians_ms": [1.03] * 4}})
        return {"returncode": 0, "timed_out": False}

    host = camp.Host(execute=execute, smi=lambda: {0: [], 1: []}, sleep=lambda s: None, now=lambda: clock[0],
                     revision=lambda repo: "rev", run_command=lambda *a, **k: (0, ""), environ={})
    path = leaf_toml(tmp_path, family)
    args = lambda **kw: argparse.Namespace(**{**dict(config=str(path), family=None, gpus=None, dry_run=False, controls_only=False,
                                                    report_only=False, report_output=None, accept_pin_changes=False), **kw})
    lines = []
    assert camp.campaign_main(args(dry_run=True), host=host, stdout=lines.append) == 0
    text = "\n".join(lines)
    assert calls == [] and not (tmp_path / "manifests").exists() and not (tmp_path / "runs").exists()
    assert f"plan controls: {controls} total" in text and f"plan cells: {total} total, {{'run': {total}}}" in text
    assert "not_applicable (declared, counted as covered, never run)" in text and "all lengths/concurrencies" in text
    assert camp.campaign_main(args(), host=host, stdout=lambda l: None) == 0
    assert len(calls) == total + controls and all(c["env"][leaves.FLA_SOURCE_ENV].endswith("fla-source") for c in calls)
    assert all(str(tmp_path / "fla-source") in c["env"]["PYTHONPATH"] for c in calls)
    assert all(c["name"].startswith("ctl-") for c in calls[:controls])                  # control gate first
    report = (tmp_path / "results/report.md").read_text()
    assert f"required cells: {total + len([c for c in camp.select_cells(camp.pick_families(camp.load_config(path))[0]) if c['support'] == 'not_applicable'])}" in report
    assert "## Not applicable (declared; counted as covered, never run)" in report and "complete: True" in report
    info = leaves.report_info(family, next(iter(leaves.FAMILIES[family]["shapes"])), "F_inference")
    assert info[1] in report
    n = len(calls)
    camp.campaign_main(args(), host=host, stdout=lambda l: None)
    assert len(calls) == n                                                              # resumable: nothing reruns


def test_gated_report_annotates_reuse_for_backward_modes(monkeypatch, tmp_path):
    describe, blurb, reuse = leaves.report_info("gdn_gated_norm", "train", "B")
    assert "layer_norm_gated_bwd" in reuse and "fused_norm_gate" in blurb and "30 modules" in describe
    assert leaves.report_info("gdn_gated_norm", "train", "F_training")[2] is None
    assert "reuse" in leaves.report_info("moe_route", "route", "F_training")[2]


def test_leaf_campaign_config_validation(tmp_path):
    fam = camp.pick_families(camp.load_config(leaf_toml(tmp_path, "moe_route", 'instances = ["topk"]\nmodes = ["F_inference"]\nphases = ["decode"]')))[0]
    assert {c["instance"] for c in camp.select_cells(fam)} == {"topk"} and len(camp.select_cells(fam)) == len(CONCURRENCIES)
    with pytest.raises(camp.CampaignError, match="unsupported instances"):
        camp.load_config(leaf_toml(tmp_path, "moe_route", 'instances = ["nope"]'))


# ---------------------------------------------------------------- ABI guards for the entry points the adapters call
def test_candidate_entry_point_abis_match_the_leaf_adapters():
    import inspect
    from invariant_kernel.kernels.common.moe import routing as moe_routing
    from invariant_kernel.kernels.qwen35 import norm_rope as nr
    assert list(inspect.signature(nr.qwen35_gdn_gated_rms_norm_forward).parameters) == ["hidden_states", "gate", "weight", "eps"]
    assert list(inspect.signature(nr.qwen35_fused_add_zero_centered_rms_norm_forward).parameters) == [
        "hidden_states", "residual", "weight", "eps", "extra"]
    assert list(inspect.signature(nr.qwen35_zero_centered_rms_norm_forward).parameters) == ["hidden_states", "weight", "eps"]
    assert list(inspect.signature(moe_routing.ordered_topk).parameters) == ["logits", "top_k", "is_padding"]
    assert list(inspect.signature(moe_routing._ordered_topk_kernel.fn).parameters)[:6] == [
        "logits_ptr", "weights_ptr", "ids_ptr", "row_stride", "E", "K"]
    from invariant_kernel.integrations.transformers.qwen3_5 import modeling, native_backward
    assert list(inspect.signature(modeling._GatedNorm.forward).parameters) == ["ctx", "x", "gate", "weight", "eps"]
    assert list(inspect.signature(modeling._GatedNorm.backward).parameters) == ["ctx", "grad_output"]
    assert list(inspect.signature(native_backward.native_gated_norm_vjp).parameters) == [
        "x", "gate", "weight", "grad_output", "eps", "needs"]
    src = inspect.getsource(modeling._GatedNorm.backward)
    assert "ctx.needs_input_grad[:3]" in src and "native_gated_norm_vjp" in src       # _TrainCtx.needs_input_grad has 4 entries


def test_fla_entry_point_abi_matches_the_gated_adapter():
    import inspect
    root = Path(leaves.fla_source())
    if not (root / "fla/modules/fused_norm_gate.py").is_file():
        pytest.skip("the FLA checkout is not present")
    text = (root / "fla/modules/fused_norm_gate.py").read_text()
    # forward(ctx, x, g, weight, bias, activation, residual, eps, prenorm, residual_in_fp32, is_rms_norm) and backward(ctx, dy, *args)
    assert ("    def forward(\n        ctx,\n        x: torch.Tensor,\n        g: torch.Tensor,\n        weight: torch.Tensor,\n"
            "        bias: torch.Tensor,\n        activation: str,\n        residual: torch.Tensor | None = None,\n"
            "        eps: float = 1e-6,\n        prenorm: bool = False,\n        residual_in_fp32: bool = False,\n"
            "        is_rms_norm: bool = False,") in text
    assert "def backward(ctx, dy, *args):" in text and "x_dtype=ctx.x_dtype" in text
    git = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True)
    if git.returncode == 0:
        assert git.stdout.strip() == leaves.FLA_REVISION


# ================================================================ Qwen3.5 full attention (tools/kernel_benchmark/attention.py)
import dataclasses  # noqa: E402
import re  # noqa: E402

from tools.kernel_benchmark import attention as attn  # noqa: E402
from tools.kernel_benchmark.__main__ import main as cli_main, template as make_template  # noqa: E402
from tools.kernel_benchmark.adapters import Prepared  # noqa: E402
from tools.kernel_benchmark.contract import KV_LENGTHS  # noqa: E402


def attn_cells(phase, **kw):
    return list(matrix("attention", phase=phase, **kw))


def attn_manifest(mode="F_inference", phase="prefill", length=1024, concurrency=1, kv=None, control="none", baseline=None):
    instance = "train" if mode in TRAINING_MODES else "rollout"
    baseline = baseline or (attn.FLASHINFER if phase == "decode" else attn.FA4_GATED)
    m = attn.template(mode=mode, instance=instance, baseline=baseline)
    m["measurement"].update(rounds=4, samples=3, warmup=3, bootstrap_draws=200, invocations_per_sample=1)
    m["case"].update(phase=phase, length=length, concurrency=concurrency)
    if kv is not None:
        m["case"]["kv_length"] = kv
    m["fidelity"] = attn.attention_fidelity(m["case"])
    if phase == "decode":
        m["measurement"]["cache_policy"] = DECODE_CACHE_POLICY
    m["arms"]["baseline"]["provider"] = {"none": baseline, "aa": attn.CANDIDATE, "known_2x": attn.CANDIDATE + "_twice"}[control]
    if control != "none":
        m["control"] = control
    return m


def test_attention_import_has_no_torch_side_effects():
    r = subprocess.run([sys.executable, "-c", "import sys; import tools.kernel_benchmark.attention, tools.kernel_benchmark.campaign; "
                        "assert 'torch' not in sys.modules"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


@pytest.mark.skipif(repo_src() is None, reason="invariant_kernel is not importable")
def test_attention_shapes_are_sourced_with_existing_lines():
    root = repo_src().parent
    for name, shape in attn.ATTENTION_SHAPES.items():
        assert shape["sources"] and set(shape["modes"]) | set(shape["na"]) == set(MODES) and not set(shape["modes"]) & set(shape["na"])
        for source in shape["sources"]:
            path, first = re.match(r"([\w/.]+\.py):(\d+)", source).groups()
            assert int(first) <= len((root / path).read_text().splitlines()), source       # the cited line exists
    # the constants the family is built on, checked against the repository sources they come from
    text = lambda rel: (root / "src/invariant_kernel" / rel).read_text()
    assert "num_heads=16" in text("integrations/vllm/qwen3_5/modeling.py") and "head_size=256" in text("integrations/vllm/qwen3_5/modeling.py")
    assert "page_size != 64" in text("integrations/vllm/backends/qwen35_fa4.py")
    assert "softmax_scale=1 / 16" in text("integrations/transformers/qwen3_5/attention_backward.py")
    assert "sigmoid" in text("kernels/qwen35/fa4/gate.py")
    assert (attn.Q_HEADS, attn.KV_HEADS, attn.HEAD_DIM, attn.PAGE_SIZE) == (16, 2, 256, 64) and attn.SCALE == 256 ** -0.5
    assert attn.KV_BYTES_PER_TOKEN_LAYER == 2048 and attn.KV_BYTES_PER_TOKEN == 20 * 1024


def test_attention_head_dim_256_is_accepted_by_installed_fa4():
    interface = pytest.importorskip("flash_attn.cute.interface")
    # SM100 hd256 kernels (unified FlashAttentionForwardSm100/BackwardSm100 in 4.0.0b39).
    interface._validate_head_dims(256, 256, 10, 8)
    has_unified = hasattr(interface, "FlashAttentionForwardSm100") and hasattr(interface, "FlashAttentionBackwardSm100")
    has_legacy = hasattr(interface, "BlackwellFusedMultiHeadAttentionForward") and hasattr(interface, "BlackwellFusedMultiHeadAttentionBackward")
    assert has_unified or has_legacy


def test_attention_matrix_counts_declarations_and_ids():
    prefill, decode = attn_cells("prefill"), attn_cells("decode")
    run = lambda cells: [c for c in cells if c["support"] != "not_applicable"]
    na = lambda cells: [c for c in cells if c["support"] == "not_applicable"]
    count = lambda cells, **kw: sum(all(c[k] == v for k, v in kw.items()) for c in cells)
    assert (len(run(prefill)), len(na(prefill))) == (3 * len(PREFILL_LENGTHS), 5)
    assert len(run(decode)) > 0 and len(na(decode)) > 0 and len(run(decode)) + len(na(decode)) == len(decode)
    assert count(run(prefill), instance="rollout", mode="F_inference") == len(PREFILL_LENGTHS) == count(run(prefill), instance="train", mode="F_training")
    assert count(run(prefill), instance="train", mode="F+B") == len(PREFILL_LENGTHS) and count(run(prefill), mode="B") == 0
    assert {c["length"] for c in run(prefill)} == set(PREFILL_LENGTHS) and all(c["concurrency"] == 1 for c in prefill)
    assert count(run(decode), baseline=attn.FLASHINFER) == len(run(decode)) // 2 == count(run(decode), baseline=attn.FA4_DECODE)
    assert {c["concurrency"] for c in run(decode)} == set(CONCURRENCIES) and {c["kv_length"] for c in run(decode)} == set(KV_LENGTHS)
    assert all(c["length"] == 1 and c["rows"] == c["concurrency"] for c in decode)
    ids = [c["cell_id"] for c in prefill + decode]
    assert len(set(ids)) == len(ids) == len(prefill) + len(decode) and all(i.startswith("qwen35-attn-") for i in ids)
    assert "qwen35-attn-rollout-finf-prefill-327680-fa4" in ids and "qwen35-attn-train-fb-prefill-327680-fa4" in ids
    assert "qwen35-attn-rollout-finf-decode-1-kv512-fi" in ids and "qwen35-attn-rollout-finf-decode-32-kv131072-fa4pg" in ids
    # declarations, each with a reason and no baseline
    reasons = {c["cell_id"]: c for c in na(prefill) + na(decode)}
    assert reasons["qwen35-attn-train-b-prefill-all-na"]["na_kind"] == "reuse" and "_flash_attn_bwd" in reasons["qwen35-attn-train-b-prefill-all-na"]["reason"]
    assert {k for k, c in reasons.items() if c["na_kind"] == "no_call_site"} == {
        "qwen35-attn-rollout-ftrain-prefill-all-na", "qwen35-attn-rollout-b-prefill-all-na", "qwen35-attn-rollout-fb-prefill-all-na",
        "qwen35-attn-train-finf-prefill-all-na", "qwen35-attn-train-finf-decode-all-na"}
    assert all(c["baseline"] is None and c["reason"] for c in reasons.values())
    budget = sorted((c["concurrency"], c["kv_length"]) for c in reasons.values() if c["na_kind"] == "kv_budget")
    assert budget == sorted((b, kv) for b in CONCURRENCIES for kv in KV_LENGTHS if not attn.decode_fits(b, kv))
    assert "GiB" in reasons["qwen35-attn-rollout-finf-decode-96-kv65536-na"]["reason"] and "KV budget" in reasons["qwen35-attn-rollout-finf-decode-96-kv65536-na"]["reason"]
    # the feasibility boundary is exactly where the engine bytes cross the budget
    assert attn.decode_fits(128, 32768) and attn.decode_fits(64, 65536) and attn.decode_fits(32, 131072)
    assert attn.decode_fits(38, 131072) and not attn.decode_fits(39, 131072)                  # ~40 requests at 128K (plan)
    assert attn.decode_fits(64, 65536) and not attn.decode_fits(80, 65536) and not attn.decode_fits(136, 32768)


def test_attention_matrix_filters_modes_and_contract_errors():
    assert [c["length"] for c in attn.attention_cells(phase="prefill", mode="F_inference", lengths=[4096], instances=["rollout"])] == [4096]
    only = list(attn.attention_cells(phase="decode", concurrencies=[1, 8], kv_lengths=[512, 8192], baselines=[attn.FLASHINFER]))
    assert len([c for c in only if c["support"] != "not_applicable"]) == 4 and {c["baseline"] for c in only if c["baseline"]} == {attn.FLASHINFER}
    with pytest.raises(ValueError, match="no decode phase"):
        attn_cells("decode", mode="F+B")
    with pytest.raises(ValueError, match="unknown attention instance"):
        list(attn.attention_cells(phase="prefill", instances=["nope"]))
    with pytest.raises(ValueError, match="unknown attention baseline"):
        list(attn.attention_cells(phase="decode", baselines=["nope"]))


def test_attention_decode_rotation_keeps_the_kv_out_of_l2():
    for c in attn_cells("decode"):
        if c["support"] == "not_applicable":
            continue
        kv, copies = attn.kv_cache_bytes(c["concurrency"], c["kv_length"]), attn.decode_copies(c["concurrency"], c["kv_length"])
        assert 1 <= copies <= attn.DECODE_COPY_CAP
        assert copies * kv >= attn.DECODE_ROTATION_TARGET_BYTES or copies == 1 and kv >= attn.DECODE_ROTATION_TARGET_BYTES
        assert copies * kv < 2 * attn.DECODE_ROTATION_TARGET_BYTES + kv and copies * kv <= attn.DECODE_ROTATION_BYTES - (64 << 20) or copies == 1
    assert attn.DECODE_ROTATION_TARGET_BYTES == 4 * attn.L2_REFERENCE_BYTES >= 4 * 126_000_000
    assert attn.decode_copies(1, 512) == 512 and attn.decode_copies(128, 32768) == 1 and attn.decode_copies(8, 8192) == 4
    assert DECODE_CACHE_POLICY == "hot"


def test_attention_outputs_resources_and_review_flags():
    case = lambda **kw: {"family": "attention", "phase": "prefill", "length": 4096, "concurrency": 1, "mode": "F_inference", "instance": "rollout", **kw}
    assert output_names(case()) == ("o",) and output_names(case(mode="F_training")) == ("o", "lse")
    assert output_names(case(mode="F+B")) == ("o", "dq", "dk", "dv", "dgate")
    assert output_names({"phase": "decode", "concurrency": 4, "kv_length": 512, "mode": "F_inference", "family": "attention"}) == ("o",)
    got = expected_outputs(case(mode="F+B"), attn.CANDIDATE)
    assert [(o["shape"], o["dtype"]) for o in got] == [([4096, 16, 256], "torch.bfloat16")] * 2 + [
        ([4096, 2, 256], "torch.bfloat16")] * 2 + [([4096, 16, 256], "torch.bfloat16")]
    assert expected_outputs(case(mode="F_training"))[1] == {"shape": [4096, 16], "dtype": "torch.float32"}
    decode = expected_outputs({"phase": "decode", "concurrency": 7, "kv_length": 512, "family": "attention", "mode": "F_inference"})
    assert decode == [{"shape": [7, 16, 256], "dtype": "torch.bfloat16"}]
    big = next(c for c in attn_cells("prefill", mode="F+B", lengths=[262144]) if c["instance"] == "train")
    parts = resource_estimate(big)["known_bytes"]
    assert parts["q_gate_out"] == 3 * 262144 * 16 * 256 * 2 and resource_estimate(big)["lower_bound_bytes"] < (150 << 30) and not big["resource_review"]
    d = next(c for c in attn_cells("decode", concurrencies=[128], kv_lengths=[32768]))
    assert resource_estimate(d)["known_bytes"]["kv_cache"] == 128 * 32768 * 2048


def test_attention_fidelity_thresholds_scale_and_validate():
    f = attn.attention_fidelity({"phase": "prefill", "mode": "F_inference", "length": 1024, "concurrency": 1})
    big = attn.attention_fidelity({"phase": "prefill", "mode": "F_inference", "length": 262144, "concurrency": 1})
    assert f["cosine"] == 0.99999 and 0 < big["mae"] < f["mae"] and abs(f["mae"] / big["mae"] - 16) < 1e-9       # 1/sqrt(L)
    d = attn.attention_fidelity({"phase": "decode", "mode": "F_inference", "length": 1, "concurrency": 8, "kv_length": 8192})
    assert d["mae"] == pytest.approx(8e-3 * 0.5 * 0.8 * 1.65 / math.sqrt(8192)) and "output_mae" not in d
    case = attn_manifest("F+B", length=4096)["case"]
    limits = fidelity_thresholds(case, attn.attention_fidelity(case))
    assert [x["mae"] for x in limits][1] > [x["mae"] for x in limits][0] and len(limits) == 5          # o, dq, dk, dv, dgate
    assert all(x["cosine"] == 0.9999 for x in limits[1:]) and limits[0]["cosine"] == 0.99999
    train = attn_manifest("F_training", length=4096)["case"]
    lse = fidelity_thresholds(train, attn.attention_fidelity(train))[1]
    assert lse == {"mae": 1e-4, "cosine": 0.999999}
    for m in (attn_manifest("F_training", length=2048), attn_manifest("F+B", length=2048)):
        assert validate_manifest(m)
    bad = attn_manifest("F_inference")
    bad["fidelity"]["output_mae"] = {"lse": 1e-4}
    with pytest.raises(ValueError, match="unknown output"):
        validate_manifest(bad)


def without_kv(m):
    m["case"].pop("kv_length")
    return m


def test_attention_manifest_validation_and_rejections():
    for kwargs in (dict(), dict(mode="F_training", length=2048), dict(mode="F+B", length=2048),
                   dict(phase="decode", length=1, concurrency=64, kv=65536),
                   dict(phase="decode", length=1, concurrency=8, kv=512, baseline=attn.FA4_DECODE)):
        assert validate_manifest(attn_manifest(**kwargs))
        for control in ("aa", "known_2x"):
            assert validate_manifest(attn_manifest(control=control, **kwargs))
    cases = [(lambda: attn_manifest("B", length=2048), "reuse declaration"),
             (lambda: attn_manifest("F_inference", phase="decode", length=1, concurrency=96, kv=65536), "KV budget"),
             (lambda: without_kv(attn_manifest("F_inference", phase="decode", length=1, concurrency=2, kv=512)), "kv_length"),
             (lambda: attn_manifest("F_inference", phase="decode", length=1, concurrency=2, kv=500), "multiple of 128"),
             (lambda: attn_manifest("F_inference", kv=1024), "no kv_length"),
             (lambda: attn_manifest("F_inference", length=1000), "multiple of 128"),
             (lambda: attn_manifest("F_training", phase="decode", length=1, concurrency=2, kv=512), "no decode phase")]
    for build, message in cases:
        with pytest.raises(ValueError, match=message):
            validate_manifest(build())
    wrong = attn_manifest()
    wrong["arms"]["baseline"]["provider"] = attn.FLASHINFER
    with pytest.raises(ValueError, match="not valid for attention prefill"):
        validate_manifest(wrong)
    wrong = attn_manifest(phase="decode", length=1, concurrency=2, kv=512)
    wrong["arms"]["baseline"]["provider"] = attn.FA4_GATED
    with pytest.raises(ValueError, match="not valid for attention decode"):
        validate_manifest(wrong)
    wrong = attn_manifest()
    wrong["arms"]["candidate"]["provider"] = "qwen35_rms"
    with pytest.raises(ValueError, match="not valid for the attention family"):
        validate_manifest(wrong)
    wrong = attn_manifest(mode="F_training", length=2048)
    wrong["case"]["instance"] = "rollout"
    with pytest.raises(ValueError, match="not_applicable"):
        validate_manifest(wrong)
    ok = attn_manifest(control="aa")
    ok["arms"]["baseline"]["provider"] = attn.FA4_GATED
    with pytest.raises(ValueError, match="provider, interpreter"):
        validate_manifest(ok)            # an aa control must run the candidate in both arms


def test_attention_provider_pins_follow_phase_and_mode():
    case = lambda mode, **kw: {"model": "qwen35", "family": "attention", "mode": mode, **kw}
    rollout = provider_modules(attn.CANDIDATE, case("F_inference", instance="rollout", phase="decode"))
    assert rollout[0].endswith("qwen35.fa4.runtime") and attn._CONFIG in rollout and not any("attention_backward" in m or "attention_fa4" in m for m in rollout)
    train = provider_modules(attn.CANDIDATE, case("F_training", instance="train"))
    assert attn._RAGGED in train and attn._BACKWARD not in train
    fb = provider_modules(attn.CANDIDATE, case("F+B", instance="train"))
    assert attn._BACKWARD in fb and attn._RAGGED in fb
    assert provider_modules(attn.CANDIDATE + "_twice", case("F+B", instance="train")) == fb
    assert provider_modules(attn.FA4_GATED, case("F_inference")) == ("flash_attn.cute.interface",)
    assert provider_modules(attn.FA4_GATED, case("F+B")) == ("flash_attn.cute.interface", attn._BACKWARD)        # the shared gated VJP
    assert provider_modules(attn.FLASHINFER, case("F_inference")) == ("flashinfer.decode",)
    assert provider_modules(attn.FA4_DECODE, case("F_inference")) == ("flash_attn.cute.interface",)


def attention_site(tmp_path):
    site = stub_site(tmp_path)
    for rel in ("flash_attn/cute/interface.py", "flashinfer/decode.py"):
        (site / rel).parent.mkdir(parents=True, exist_ok=True)
        (site / rel).write_text(f"# stub {rel}\n")
    return site


@pytest.mark.skipif(repo_src() is None, reason="invariant_kernel is not importable")
def test_attention_manifest_generation_writes_valid_manifests_with_pins(tmp_path):
    n_runnable = sum(c["support"] != "not_applicable" for c in coverage_module.required_cells("attention", "qwen35"))
    index = manifests_module.generate("attention", "qwen35", tmp_path / "out", python=sys.executable, site=attention_site(tmp_path),
                                      artifact_dir="/tmp/a", revision="t", controls=True, src_roots=[repo_src()])
    cells_ = [i for i in index if "control" not in i]
    assert len(cells_) == n_runnable and len(index) == n_runnable + 6 and not any(i["cell_id"].endswith("-na") for i in index)
    by_id = {i["cell_id"]: json.loads(Path(i["manifest"]).read_text()) for i in index}
    for item in index:
        m = by_id[item["cell_id"]]
        assert validate_manifest(m) and m["comparison"] == "same_runtime" and m["case"]["family"] == "attention" and m["case"]["width"] == 256
        assert m["measurement"]["cache_policy"] == ("hot" if m["case"]["phase"] == "decode" else "cold_l2")        # per-phase cache policy
        assert m["measurement"]["timeout_s"] >= 600
        if m["case"]["phase"] == "decode":
            assert m["case"]["kv_length"] in KV_LENGTHS or "control" in item
            assert m["measurement"]["input_copies"] == attn.decode_copies(m["case"]["concurrency"], m["case"]["kv_length"])
            assert m["measurement"]["rotation_bytes"] == attn.DECODE_ROTATION_BYTES and m["measurement"]["input_copies"] <= 1024
        else:
            assert "kv_length" not in m["case"] and "input_copies" not in m["measurement"]
    d = by_id["qwen35-attn-rollout-finf-decode-1-kv512-fi"]
    assert d["measurement"]["input_copies"] == 512 and d["arms"]["baseline"]["provider"] == attn.FLASHINFER
    assert any(p.endswith("flashinfer/decode.py") for p in d["arms"]["baseline"]["files"])
    assert any(p.endswith("qwen35/fa4/runtime.py") for p in d["arms"]["candidate"]["files"])
    assert not any("flashinfer" in p or "flash_attn" in p for p in d["arms"]["candidate"]["files"])
    big = by_id["qwen35-attn-rollout-finf-decode-128-kv32768-fa4pg"]
    assert big["measurement"]["input_copies"] == 1 and big["arms"]["baseline"]["provider"] == attn.FA4_DECODE
    fb = by_id["qwen35-attn-train-fb-prefill-262144-fa4"]
    assert fb["measurement"]["timeout_s"] == 3600 and fb["case"]["instance"] == "train" and fb["measurement"]["rounds"] == 6
    assert any(p.endswith("attention_backward.py") for p in fb["arms"]["candidate"]["files"] if True)
    assert all(any(p.endswith("attention_backward.py") for p in fb["arms"][arm]["files"]) for arm in ("candidate", "baseline"))    # shared VJP
    by_item = {i["cell_id"]: i for i in index}
    assert by_item["qwen35-attn-train-fb-prefill-262144-fa4"]["expected_output_bytes"] == (
        3 * 262144 * 16 * 256 * 2 + 2 * 262144 * 2 * 256 * 2)
    assert sorted(i for i in by_id if i.startswith("ctl-")) == [
        "ctl-2x-qwen35-attn-rollout-finf-decode-1-kv8192-self", "ctl-2x-qwen35-attn-rollout-finf-prefill-16384-self",
        "ctl-2x-qwen35-attn-train-fb-prefill-16384-self", "ctl-aa-qwen35-attn-rollout-finf-decode-1-kv8192-self",
        "ctl-aa-qwen35-attn-rollout-finf-prefill-16384-self", "ctl-aa-qwen35-attn-train-fb-prefill-16384-self"]
    ctl = by_id["ctl-2x-qwen35-attn-rollout-finf-decode-1-kv8192-self"]
    assert ctl["control"] == "known_2x" and ctl["arms"]["baseline"]["provider"] == attn.CANDIDATE + "_twice" and ctl["measurement"]["cache_policy"] == "hot"
    assert ctl["measurement"]["input_copies"] == attn.decode_copies(1, 8192) == 32
    idx = json.loads((tmp_path / "out/index.json").read_text())
    assert len(idx["cells"]) == len(index)


def test_attention_cli_matrix_template_and_coverage_key(tmp_path):
    out = tmp_path / "m.json"
    cli_main(["matrix", "--family", "attention", "--phase", "decode", "--concurrencies", "1", "128", "--kv-lengths", "512", "131072",
              "--output", str(out)])
    plan = json.loads(out.read_text())
    # 3 feasible points x 2 baselines + the (128, 131072) budget declaration + the train x F_inference declaration
    assert plan["cell_count"] == 8 and plan["not_applicable"] == 2 and "attention.ATTENTION_SHAPES" in plan["shape_assumption"]
    t = tmp_path / "t.json"
    cli_main(["template", "--family", "attention", "--mode", "F+B", "--output", str(t)])
    tm = json.loads(t.read_text())
    assert tm["case"]["instance"] == "train" and tm["case"]["family"] == "attention" and tm["arms"]["candidate"]["provider"] == attn.CANDIDATE
    # coverage keys distinguish KV lengths (the decode points differ only in kv_length)
    base = {"instance": "rollout", "mode": "F_inference", "phase": "decode", "length": 1, "concurrency": 4}
    assert coverage_module.cell_key({**base, "kv_length": 512}, attn.CANDIDATE, attn.FLASHINFER) != coverage_module.cell_key(
        {**base, "kv_length": 2048}, attn.CANDIDATE, attn.FLASHINFER)
    assert coverage_module.cell_key({k: v for k, v in base.items()}, "qwen35_rms", "liger_rms")[-1] is None             # other families unchanged


# ---------------------------------------------------------------- inputs and adapters on CPU (recording fakes, no GPU)
@pytest.fixture
def small_chunks(monkeypatch):
    monkeypatch.setattr(attn, "GEN_CHUNK_TOKENS", 256)          # several chunks even for the small cases below
    monkeypatch.setattr(attn, "FLASHINFER_WORKSPACE_BYTES", 1 << 16)


def attn_case(phase="prefill", mode="F_inference", length=1024, concurrency=1, kv=None, instance=None):
    c = {"model": "qwen35", "family": "attention", "phase": phase, "mode": mode, "length": length, "concurrency": concurrency,
         "width": 256, "instance": instance or ("train" if mode in TRAINING_MODES else "rollout"), "priority": "P0"}
    if kv:
        c["kv_length"] = kv
    return c


def test_attention_inputs_are_deterministic_and_identical_across_arm_layouts(small_chunks):
    import torch
    case = attn_case("decode", length=1, concurrency=3, kv=512)
    built = {p: attn.build_arm_inputs(torch, case, p, 7, "cpu") for p in (attn.CANDIDATE, attn.FLASHINFER, attn.FA4_DECODE)}
    digests = {d for _, d in built.values()}
    assert len(digests) == 1                                                    # both arms consume the same logical stream
    again = attn.build_arm_inputs(torch, case, attn.CANDIDATE, 7, "cpu")
    assert again[1] == built[attn.CANDIDATE][1] and torch.equal(again[0]["cache"], built[attn.CANDIDATE][0]["cache"])
    assert attn.build_arm_inputs(torch, case, attn.CANDIDATE, 8, "cpu")[1] != built[attn.CANDIDATE][1]
    cand, fi, fa = (built[p][0] for p in (attn.CANDIDATE, attn.FLASHINFER, attn.FA4_DECODE))
    for name in ("q", "gate"):
        assert torch.equal(cand[name], fi[name]) and torch.equal(cand[name], fa[name])
    # same logical K/V in the three physical layouts: candidate [blocks, 2, 64, K|V], FlashInfer [P,64,2,256], FA4 [P,128,2,256]
    key_cache, value_cache = cand["cache"].transpose(1, 2).split(256, dim=-1)
    assert tuple(key_cache.shape) == (24, 64, 2, 256) and key_cache.stride() == (2 * 64 * 512, 512, 64 * 512, 1)
    assert torch.equal(key_cache.reshape(-1, 2, 256), fi["k_cache"].reshape(-1, 2, 256))
    assert torch.equal(value_cache.reshape(-1, 2, 256), fi["v_cache"].reshape(-1, 2, 256))
    assert torch.equal(fa["k_cache"].reshape(-1, 2, 256), fi["k_cache"].reshape(-1, 2, 256)) and tuple(fa["k_cache"].shape) == (12, 128, 2, 256)
    assert cand["table"].tolist() == [list(range(i * 8, i * 8 + 8)) for i in range(3)] and cand["used"].tolist() == [512] * 3
    assert tuple(fa["table"].shape) == (3, 4) and fi["table"].shape == (3, 8)
    train = attn.build_arm_inputs(torch, attn_case(mode="F+B", length=1024), attn.FA4_GATED, 7, "cpu")[0]
    assert set(train) == {"q", "gate", "do", "k", "v", "indptr"} and train["indptr"].tolist() == [0, 1024]
    rollout = attn.build_arm_inputs(torch, attn_case(length=1024), attn.CANDIDATE, 7, "cpu")[0]
    assert tuple(rollout["cache"].shape) == (16, 2, 64, 512) and rollout["table"].tolist() == [list(range(16))] and rollout["used"].tolist() == [1024]
    assert torch.equal(rollout["cache"].transpose(1, 2).split(256, dim=-1)[0].reshape(-1, 2, 256), train["k"])
    dq = attn.build_arm_inputs(torch, attn_case(mode="F+B", length=1024), attn.CANDIDATE, 7, "cpu")[0]
    assert torch.equal(dq["k"], train["k"]) and torch.equal(dq["do"], train["do"])


def test_attention_kv_digest_is_sampled_only_above_the_limit(small_chunks, monkeypatch):
    import torch
    case = attn_case(length=1024)
    full = attn.build_arm_inputs(torch, case, attn.FA4_GATED, 3, "cpu")[1]
    monkeypatch.setattr(attn, "DIGEST_SAMPLE_BYTES", 256 * 2048)
    sampled = attn.build_arm_inputs(torch, case, attn.FA4_GATED, 3, "cpu")[1]
    assert sampled != full                                                       # the label records the stride


class FakeAttentionPlan:
    plans = []

    def __init__(self, q, k, v, *, config=None, gate=None, page_table=None, seqused_q=None, seqused_k=None, kv_capacity=None,
                 debug=False, workspace_limit_bytes=8 << 30, workspace=None, output=None, route=None, ungated=None):
        self.args = dict(q=q, k=k, v=v, gate=gate, page_table=page_table, seqused_k=seqused_k, kv_capacity=kv_capacity,
                         workspace=workspace, workspace_limit_bytes=workspace_limit_bytes, output=output, route=route, ungated=ungated)
        self.route = route or ("decode" if q.shape[1] == 1 else "virtual")
        self.output, self.workspace_bytes, self.runs = output, 0, 0
        FakeAttentionPlan.plans.append(self)

    def run(self):
        import torch
        self.runs += 1
        self.output.fill_(self.runs)
        return self.output, torch.full((self.output.shape[0], 16, self.output.shape[1]), float(self.runs))


def fake_runtime():
    import types
    FakeAttentionPlan.plans = []
    rt = types.ModuleType(attn._RUNTIME)
    rt.Attention = FakeAttentionPlan
    rt.Config = dataclasses.make_dataclass("Config", [("region_size", int, 512), ("tile_m", int, 128), ("tile_n", int, 64)])
    rt.workspace_size_bytes = lambda batch, queries, capacity, region: -(-capacity // region) * batch * queries * 16 * 257 * 4
    cfg = types.ModuleType(attn._CONFIG)
    cfg.QWEN35_ATTENTION_REGION = 512
    return rt, cfg


def fake_backward():
    import types
    mod = types.ModuleType(attn._BACKWARD)
    mod.calls = []

    def gated_attention_vjp(q, k, v, gate, indptr, ungated, lse, grad_output, *, max_seqlen, needs=(True,) * 4):
        import torch
        mod.calls.append(dict(q=q, ungated=ungated, lse=lse, indptr=indptr, max_seqlen=max_seqlen, needs=needs, grad_output=grad_output))
        return torch.ones_like(q), torch.ones_like(k), torch.ones_like(v), torch.ones_like(gate)
    mod.gated_attention_vjp = gated_attention_vjp
    return mod


def fake_fa4():
    import types
    mod = types.ModuleType(attn._FA4)
    mod.calls = []

    def _flash_attn_fwd(q, k, v, qv=None, cu_seqlens_q=None, cu_seqlens_k=None, seqused_q=None, seqused_k=None, max_seqlen_q=None,
                        max_seqlen_k=None, min_seqlen_k=None, page_table=None, softmax_scale=None, causal=False, return_lse=False):
        import torch
        mod.calls.append(dict(q=q, k=k, v=v, cu_seqlens_q=cu_seqlens_q, cu_seqlens_k=cu_seqlens_k, max_seqlen_q=max_seqlen_q,
                              max_seqlen_k=max_seqlen_k, page_table=page_table, softmax_scale=softmax_scale, causal=causal,
                              return_lse=return_lse))
        out = torch.full(q.shape, 2.0, dtype=q.dtype)
        lse = torch.arange(q.shape[0] * 16 if cu_seqlens_q is not None else 0, dtype=torch.float32).view(16, -1) if return_lse and cu_seqlens_q is not None else None
        return out, lse
    mod._flash_attn_fwd = _flash_attn_fwd
    return mod


def fake_flashinfer():
    import types
    mod = types.ModuleType(attn._FLASHINFER)

    class Wrapper:
        instances = []

        def __init__(self, workspace, kv_layout="NHD", use_tensor_cores=False):
            self.init = dict(workspace=workspace, kv_layout=kv_layout, use_tensor_cores=use_tensor_cores)
            self.plan_args, self.run_args, self._backend = None, [], "fa2"
            Wrapper.instances.append(self)

        def plan(self, *args, **kwargs):
            self.plan_args = (args, kwargs)

        def run(self, q, kv):
            import torch
            self.run_args.append((q, kv))
            return torch.full(q.shape, 4.0, dtype=q.dtype)
    mod.BatchDecodeWithPagedKVCacheWrapper = Wrapper
    return mod


def prep(provider, case, modules, copies=1, repeat=1):
    manifest = {"case": case, "seed": 5, "arms": {"candidate": {"provider": provider}, "baseline": {"provider": provider}}}
    return attn.prepare(manifest, "candidate", provider=provider, repeat=repeat, modules=modules, source="src.py", copies=copies,
                        rotation_bytes=1 << 40, Prepared=Prepared, device="cpu")


def test_candidate_rollout_prefill_builds_the_paged_virtual_plan_the_frontend_builds(small_chunks):
    import torch
    rt, cfg = fake_runtime()
    p = prep(attn.CANDIDATE, attn_case(length=1024), [rt, cfg], copies=3)
    assert isinstance(p, Prepared) and len(p.runs) == 3 and len(FakeAttentionPlan.plans) == 3
    plan = FakeAttentionPlan.plans[0].args
    assert plan["q"].shape == (1, 1024, 16, 256) and plan["gate"].shape == (1, 1024, 16, 256) and plan["output"].shape == (1, 1024, 16, 256)
    assert plan["k"].shape == (16, 64, 2, 256) and plan["k"].stride() == (65536, 512, 32768, 1) and plan["v"].data_ptr() - plan["k"].data_ptr() == 512
    assert plan["page_table"].tolist() == [list(range(16))] and plan["seqused_k"].tolist() == [1024] and plan["kv_capacity"] == 1024
    assert plan["route"] is None and plan["ungated"] is None and FakeAttentionPlan.plans[0].route == "virtual"
    out = p.run()
    assert len(out) == 1 and out[0].shape == (1024, 16, 256) and FakeAttentionPlan.plans[0].runs == 2     # one eager touch + this run
    assert p.route["provider"] == attn.CANDIDATE and p.route["input_copies"] == 3 and "virtual-split" in p.route["call"]
    assert p.route["configuration"]["region_size"] == 512 and p.route["configuration"]["page_size"] == 64
    assert len(p.mutable_inputs) == 3 and len({t.data_ptr() for t in p.mutable_inputs}) == 3         # one distinct mutable q per copy
    assert all(torch.equal(p.mutable_inputs[0], t) for t in p.mutable_inputs)
    assert p.input_digest and p.provider_file == "src.py"


def test_candidate_decode_plan_rotates_byte_identical_kv_copies(small_chunks):
    import torch
    rt, cfg = fake_runtime()
    p = prep(attn.CANDIDATE, attn_case("decode", length=1, concurrency=3, kv=512), [rt, cfg], copies=4)
    first = FakeAttentionPlan.plans[0].args
    assert first["q"].shape == (3, 1, 16, 256) and first["page_table"].shape == (3, 8) and first["seqused_k"].tolist() == [512] * 3
    assert first["workspace"].numel() >= rt.workspace_size_bytes(3, 1, 512, 512) and first["workspace_limit_bytes"] == first["workspace"].numel()
    assert all(pl.args["workspace"].data_ptr() == first["workspace"].data_ptr() for pl in FakeAttentionPlan.plans)        # one shared scratch
    caches = [pl.args["k"].untyped_storage().data_ptr() for pl in FakeAttentionPlan.plans]
    assert len(set(caches)) == 4                                                           # separately allocated KV per copy
    assert all(torch.equal(FakeAttentionPlan.plans[0].args["k"], pl.args["k"]) for pl in FakeAttentionPlan.plans)
    assert p.route["kv_rotation"]["copies"] == 4 and p.route["kv_rotation"]["kv_bytes_per_copy"] == 3 * 512 * 2048
    assert p.route["kv_rotation"]["reuse_distance_bytes_min"] == 3 * 3 * 512 * 2048 and p.run()[0].shape == (3, 16, 256)


def test_copies_are_limited_by_the_rotation_budget(small_chunks):
    rt, cfg = fake_runtime()
    manifest = {"case": attn_case(length=1024), "seed": 5, "arms": {"candidate": {"provider": attn.CANDIDATE}}}
    p = attn.prepare(manifest, "candidate", provider=attn.CANDIDATE, repeat=1, modules=[rt, cfg], source="s", copies=16,
                     rotation_bytes=1 << 20, Prepared=Prepared, device="cpu")
    assert len(p.runs) == p.route["input_copies"] == max(1, (1 << 20) // p.route["copy_bytes"])
    q = prep(attn.CANDIDATE, attn_case(length=1024), [rt, cfg], copies=2, repeat=2)
    assert q.repeat == 2 and q.route["control_repeat"] == 2


def test_candidate_training_adapters_run_the_frontend_kernel_sequence_then_the_shared_vjp(small_chunks):
    import torch
    rt, cfg = fake_runtime()
    bwd = fake_backward()
    p = prep(attn.CANDIDATE, attn_case(mode="F_training", length=1024), [rt, cfg, bwd])
    plan = FakeAttentionPlan.plans[0]
    assert plan.args["route"] == "virtual" and plan.args["ungated"].shape == (1, 1024, 16, 256) and plan.args["page_table"] is None
    assert plan.args["k"].shape == (1, 1024, 2, 256)
    o, lse = p.run()
    assert o.shape == (1024, 16, 256) and lse.shape == (1024, 16) and float(lse[0, 0]) == plan.runs        # LSE copied from the plan's state
    assert bwd.calls == []
    FakeAttentionPlan.plans.clear()
    fb = prep(attn.CANDIDATE, attn_case(mode="F+B", length=1024), [rt, cfg, bwd])
    outs = fb.run()
    assert [tuple(t.shape) for t in outs] == [(1024, 16, 256), (1024, 16, 256), (1024, 2, 256), (1024, 2, 256), (1024, 16, 256)]
    call = bwd.calls[-1]
    assert call["max_seqlen"] == 1024 and call["indptr"].tolist() == [0, 1024] and call["needs"] == (True,) * 4
    assert call["ungated"].data_ptr() == FakeAttentionPlan.plans[0].args["ungated"].data_ptr()           # the producer's primal feeds the VJP
    assert call["lse"].shape == (1024, 16)


def test_fa4_baseline_applies_the_gate_in_torch_and_shares_the_vjp(small_chunks):
    import torch
    fa, bwd = fake_fa4(), fake_backward()
    p = prep(attn.FA4_GATED, attn_case(length=1024), [fa])
    out = p.run()
    call = fa.calls[-1]
    assert call["softmax_scale"] == 1 / 16 and call["causal"] is True and call["return_lse"] is False
    assert call["cu_seqlens_q"].tolist() == [0, 1024] and call["max_seqlen_q"] == call["max_seqlen_k"] == 1024 and call["page_table"] is None
    assert call["q"].shape == (1024, 16, 256) and call["k"].shape == (1024, 2, 256)
    gate = p.inputs["gate"]
    expected = torch.full((1024, 16, 256), 2.0, dtype=torch.bfloat16) * torch.sigmoid(gate)           # the library user's gate, in the timed body
    assert torch.equal(out[0], expected) and out[0].dtype == torch.bfloat16
    t = prep(attn.FA4_GATED, attn_case(mode="F_training", length=1024), [fa])
    o, lse = t.run()
    assert fa.calls[-1]["return_lse"] is True and lse.shape == (1024, 16) and lse.stride() == (1, 1024)       # a view of FA4's [H, T] lse
    fb = prep(attn.FA4_GATED, attn_case(mode="F+B", length=1024), [fa, bwd])
    outs = fb.run()
    assert len(outs) == 5 and bwd.calls[-1]["lse"].shape == (1024, 16) and bwd.calls[-1]["ungated"].dtype == torch.bfloat16
    assert bwd.calls[-1]["max_seqlen"] == 1024 and torch.equal(outs[0], expected)
    assert fb.route["configuration"]["backward"].startswith("the same gated_attention_vjp")


def test_fa4_paged_decode_baseline_uses_page_128_without_seqused_k(small_chunks):
    import torch
    fa = fake_fa4()
    p = prep(attn.FA4_DECODE, attn_case("decode", length=1, concurrency=3, kv=512), [fa])
    out = p.run()
    call = fa.calls[-1]
    assert call["q"].shape == (3, 1, 16, 256) and call["k"].shape == (12, 128, 2, 256) and call["page_table"].shape == (3, 4)
    assert call["page_table"].is_contiguous() and call["max_seqlen_k"] == 512 and call["causal"] and call["softmax_scale"] == 1 / 16
    assert call["cu_seqlens_q"] is None and out[0].shape == (3, 16, 256)
    assert torch.equal(out[0], torch.full((3, 16, 256), 2.0, dtype=torch.bfloat16) * torch.sigmoid(p.inputs["gate"]))


def test_flashinfer_baseline_plans_once_outside_the_timed_body(small_chunks):
    import torch
    fi = fake_flashinfer()
    p = prep(attn.FLASHINFER, attn_case("decode", length=1, concurrency=3, kv=512), [fi], copies=4)
    wrapper = fi.BatchDecodeWithPagedKVCacheWrapper.instances[-1]
    assert len(fi.BatchDecodeWithPagedKVCacheWrapper.instances) == 1 and len(wrapper.run_args) == 4          # eager touch of 4 copies
    args, kwargs = wrapper.plan_args
    indptr, indices, last_page, qo, kv, dim, page = args
    assert indptr.tolist() == [0, 8, 16, 24] and indices.tolist() == list(range(24)) and last_page.tolist() == [64] * 3
    assert (qo, kv, dim, page) == (16, 2, 256, 64) and kwargs["sm_scale"] == 1 / 16 and kwargs["q_data_type"] == torch.bfloat16
    assert wrapper.init["kv_layout"] == "NHD" and wrapper.init["use_tensor_cores"] is True              # GQA 8 > 4, as vLLM
    n = len(wrapper.run_args)
    out = p.run()
    assert len(wrapper.run_args) == n + 1 and wrapper.plan_args is not None
    q, (k_cache, v_cache) = wrapper.run_args[-1]
    assert k_cache.shape == (24, 64, 2, 256) and k_cache.is_contiguous() and q.shape == (3, 16, 256)
    assert torch.equal(out[0], torch.full((3, 16, 256), 4.0, dtype=torch.bfloat16) * torch.sigmoid(p.inputs["gate"]))
    assert len({wr[1][0].data_ptr() for wr in wrapper.run_args}) == 4                                    # each copy has its own KV


def test_worker_receipt_and_harness_know_the_attention_packages():
    from tools.kernel_benchmark import worker
    import inspect
    src = inspect.getsource(worker.runtime_receipt) + inspect.getsource(worker.imported_sources)
    assert "flashinfer-python" in src and "flash-attn-4" in src and '"flashinfer"' in src


def test_candidate_entry_point_abis_match_the_attention_adapter():
    import inspect
    backward = pytest.importorskip("invariant_kernel.integrations.transformers.qwen3_5.attention_backward")
    assert list(inspect.signature(backward.gated_attention_vjp).parameters) == [
        "q", "k", "v", "gate", "indptr", "ungated", "lse", "grad_output", "max_seqlen", "needs"]
    interface = pytest.importorskip("flash_attn.cute.interface")
    params = set(inspect.signature(interface._flash_attn_fwd).parameters)
    assert {"cu_seqlens_q", "cu_seqlens_k", "max_seqlen_q", "max_seqlen_k", "page_table", "softmax_scale", "causal", "return_lse"} <= params
    runtime = pytest.importorskip("invariant_kernel.kernels.qwen35.fa4.runtime")
    assert {"gate", "page_table", "seqused_k", "kv_capacity", "workspace", "workspace_limit_bytes", "output", "route", "ungated",
            "config"} <= set(inspect.signature(runtime.Attention.__init__).parameters)
    assert list(inspect.signature(runtime.workspace_size_bytes).parameters)[:4] == ["batch", "queries", "kv_capacity", "region_size"]
    text = inspect.getsource(runtime.Attention.run)
    assert "self.gate_fn" in text and "self.reducer" in text                                              # gate epilogue / merge launches
    wrapper = pytest.importorskip("flashinfer.decode")
    assert {"indptr", "indices", "last_page_len", "num_qo_heads", "num_kv_heads", "head_dim", "page_size"} <= set(
        inspect.signature(wrapper.BatchDecodeWithPagedKVCacheWrapper.plan).parameters)


# ---------------------------------------------------------------- campaign
def test_seeded_attention_family_entry_and_flashinfer_env(tmp_path):
    cfg = camp.load_config(write_synthetic_qwen35_toml(tmp_path))
    fam = next(f for f in camp.pick_families(cfg) if f["name"] == "qwen35_attention")
    assert fam["family"] == "attention" and fam["candidate_env"] == fam["baseline_env"] == "flashinfer"
    assert fam["runs_dir"].endswith("q35-attn") and fam["manifests_dir"].endswith("q35-attn")
    assert fam["results_dir"].endswith("q35-attn") and fam["controls"] == ["aa", "known_2x"]
    cells = camp.select_cells(fam)
    expected_attn = coverage_module.required_cells("attention", "qwen35")
    assert len(cells) == len(expected_attn)
    assert sum(c["support"] == "not_applicable" for c in cells) == sum(c["support"] == "not_applicable" for c in expected_attn)
    env = cfg["env"]["flashinfer"]
    assert env["python"] == f"{camp._resolve_kbench_root()}/flashinfer/bin/python" and "flashinfer.decode" in env["imports"]
    assert any("flashinfer-python[cu13]==0.6.16.post3" in c for c in env["build"])
    real_toml = (BENCH_DIR / "campaigns" / "qwen35.toml").read_text()
    assert 'python = "${KBENCH_ROOT}/rl_v32/bin/python"' in real_toml
    assert '"flashinfer.decode"' in real_toml


def attention_toml(tmp_path, extra=""):
    path = tmp_path / "attn.toml"
    src = repo_src()
    path.write_text(f"""
[campaign]
name = "a"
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
name = "f"
family = "attention"
model = "qwen35"
candidate_env = "e"
baseline = "fa4_gated_attention"
{extra}
""")
    return path


def test_attention_campaign_config_filters_and_validation(tmp_path):
    fam = camp.pick_families(camp.load_config(attention_toml(tmp_path, 'phases = ["decode"]\nconcurrencies = [1, 2]\n'
                                                              'kv_lengths = [512, 2048]\nbaselines = ["flashinfer_decode_gated"]')))[0]
    cells = camp.select_cells(fam)
    run = [c for c in cells if c["support"] != "not_applicable"]
    assert len(run) == 2 * 2 and {c["baseline"] for c in run} == {"flashinfer_decode_gated"} and {c["kv_length"] for c in run} == {512, 2048}
    only = camp.pick_families(camp.load_config(attention_toml(tmp_path, 'instances = ["train"]\nmodes = ["F+B"]')))[0]
    assert {(c["instance"], c["mode"]) for c in camp.select_cells(only)} == {("train", "F+B")} and len(camp.select_cells(only)) == len(PREFILL_LENGTHS)
    with pytest.raises(camp.CampaignError, match="unsupported baselines"):
        camp.load_config(attention_toml(tmp_path, 'baselines = ["nope"]'))
    with pytest.raises(camp.CampaignError, match="unsupported instances"):
        camp.load_config(attention_toml(tmp_path, 'instances = ["nope"]'))


@pytest.mark.skipif(repo_src() is None, reason="invariant_kernel is not importable")
def test_attention_campaign_dry_run_without_gpu_and_run(monkeypatch, tmp_path):
    monkeypatch.setattr(manifests_module, "site_packages", lambda python: attention_site(tmp_path))
    monkeypatch.setattr(camp, "check_envs", lambda *a, **k: None)
    calls, clock = [], [1_800_000_000.0]

    def execute(cmd, log, timeout, env=None):
        out = Path(cmd[cmd.index("--output") + 1])
        calls.append({"name": out.name, "env": env})
        clock[0] += 10
        Path(log).write_text("log\n")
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
    path = attention_toml(tmp_path, 'lengths = [1024, 16384]\nconcurrencies = [1, 128]\nkv_lengths = [512, 131072]')
    args = lambda **kw: argparse.Namespace(**{**dict(config=str(path), family=None, gpus=None, dry_run=False, controls_only=False,
                                                    report_only=False, report_output=None, accept_pin_changes=False), **kw})
    lines = []
    assert camp.campaign_main(args(dry_run=True), host=host, stdout=lines.append) == 0
    text = "\n".join(lines)
    assert calls == [] and not (tmp_path / "manifests").exists() and not (tmp_path / "runs").exists()          # nothing written, no GPU used
    # runnable: prefill 2 lengths x 3 (rollout F_inference, train F_training, train F+B) + decode 3 feasible points x 2 baselines
    total = 6 + 6
    assert f"plan cells: {total} total, {{'run': {total}}}" in text and "plan controls: 6 total" in text
    assert "not_applicable (declared, counted as covered, never run)" in text and "kv_budget: 1" in text and "reuse: 1" in text
    assert camp.campaign_main(args(), host=host, stdout=lambda l: None) == 0
    assert len(calls) == total + 6 and all(c["name"].startswith("ctl-") for c in calls[:6])                    # control gate first
    assert all(c["env"]["FLASHINFER_WORKSPACE_BASE"].startswith(str(tmp_path / "cache" / "flashinfer-gpu")) for c in calls)
    report = (tmp_path / "results/report.md").read_text()
    assert "complete: True" in report and "## Not applicable (declared; counted as covered, never run)" in report
    assert "baseline `flashinfer_decode_gated`" in report and "baseline `fa4_decode_gated`" in report and "baseline `fa4_gated_attention`" in report
    assert "| 131072 |" in report and attn.FB_NOTE in report                                                    # KV length shown in the `length` column
    n = len(calls)
    camp.campaign_main(args(), host=host, stdout=lambda l: None)
    assert len(calls) == n                                                                                  # resumable: nothing reruns
