# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""CPU contract tests for Dao-AILab QuACK SM100 OSS baselines (`quack_hc_norm`, `quack_topk`, `quack_rms`, `quack_add_norm`, `quack_fused_ce`, `quack_rope`)."""
from __future__ import annotations

import types

import pytest

from _kbench_helpers import BENCH_DIR, assert_no_module_level_imports
from tools.kernel_benchmark import (
    campaign,
    contract,
    gemma4_head,
    gemma4_leaves,
    leaves,
    qwen38_gr,
    qwen38_head,
    rms_norm,
    runner,
)


def test_quack_baseline_modules_keep_cpu_only_imports():
    assert_no_module_level_imports(
        [
            BENCH_DIR / "qwen38_gr.py",
            BENCH_DIR / "gemma4_leaves.py",
            BENCH_DIR / "leaves.py",
            BENCH_DIR / "rms_norm.py",
            BENCH_DIR / "qwen38_head.py",
            BENCH_DIR / "_bases.py",
        ],
        ("torch", "quack", "vllm"),
    )


def test_qwen38_gr_quack_hc_norm_matrix_pins_and_report_info():
    assert qwen38_gr.QUACK_HC_NORM_BASELINE == "quack_hc_norm"
    assert qwen38_gr.BASELINES == ("pytorch_gr", "quack_hc_norm")
    assert qwen38_gr.allowed_baselines("hc_norm") == ("pytorch_gr", "quack_hc_norm")
    assert qwen38_gr.allowed_baselines("gr_down_n320k10240") == ("pytorch_gr",)

    # Default matrix (baselines=None) runs quack_hc_norm on hc_norm and pytorch_gr on non-hc_norm instances.
    default_prefill = list(qwen38_gr.gr_cells(phase="prefill", instances=("hc_norm",), lengths=(1024,)))
    assert {c["baseline"] for c in default_prefill} == {"quack_hc_norm"}
    assert all(c["cell_id"].endswith("-quack") for c in default_prefill)
    default_linear = [
        c
        for c in qwen38_gr.gr_cells(phase="prefill", instances=("gr_down_n320k10240",), lengths=(1024,))
        if c.get("support") != "not_applicable"
    ]
    assert {c["baseline"] for c in default_linear} == {"pytorch_gr"}
    assert all(not c["cell_id"].endswith("-quack") for c in default_linear)
    # Legacy pytorch_gr remains selectable on hc_norm with legacy IDs.
    legacy_hc = list(qwen38_gr.gr_cells(phase="prefill", instances=("hc_norm",), lengths=(1024,), baselines=("pytorch_gr",)))
    assert {c["baseline"] for c in legacy_hc} == {"pytorch_gr"}
    assert all(not c["cell_id"].endswith("-quack") for c in legacy_hc)

    # Explicit quack_hc_norm selection emits only hc_norm cells with -quack cell_id suffix.
    quack_prefill = [
        c
        for c in qwen38_gr.gr_cells(phase="prefill", lengths=(1024, 262144), baselines=("quack_hc_norm",))
        if c.get("support") != "not_applicable"
    ]
    assert {c["instance"] for c in quack_prefill} == {"hc_norm"}
    assert {c["baseline"] for c in quack_prefill} == {"quack_hc_norm"}
    assert {c["mode"] for c in quack_prefill} == {"F_inference", "F_training", "B", "F+B"}
    assert all(c["cell_id"].endswith("-quack") for c in quack_prefill)
    assert len(quack_prefill) == 8

    quack_decode = [
        c
        for c in qwen38_gr.gr_cells(phase="decode", concurrencies=(1, 128), baselines=("quack_hc_norm",))
        if c.get("support") != "not_applicable"
    ]
    assert len(quack_decode) == 2
    assert {c["cell_id"] for c in quack_decode} == {
        "qwen38-gr-hc_norm-finf-decode-1-quack",
        "qwen38-gr-hc_norm-finf-decode-128-quack",
    }

    # Both baselines together have collision-free cell_ids.
    both = list(
        qwen38_gr.gr_cells(phase="prefill", instances=("hc_norm",), lengths=(1024,), baselines=("pytorch_gr", "quack_hc_norm"))
    )
    assert len(both) == 8 and len({c["cell_id"] for c in both}) == 8

    with pytest.raises(ValueError, match="unknown gated_residual baseline"):
        list(qwen38_gr.gr_cells(phase="prefill", baselines=("bogus_baseline",)))

    # baseline_of validates per-instance applicability.
    assert qwen38_gr.baseline_of({"instance": "hc_norm"}, {"arms": {"baseline": {"provider": "quack_hc_norm"}}}) == "quack_hc_norm"
    assert qwen38_gr.baseline_of({"instance": "hc_norm"}, {"arms": {"baseline": {"provider": "pytorch_gr"}}}) == "pytorch_gr"
    assert qwen38_gr.baseline_of({"instance": "gr_down_n320k10240"}, {"arms": {"baseline": {"provider": "quack_hc_norm"}}}) is None

    # provider_modules pins quack.rmsnorm.
    for mode in ("F_inference", "F_training", "B", "F+B"):
        assert qwen38_gr.provider_modules("quack_hc_norm", {"instance": "hc_norm", "mode": mode}) == ("quack.rmsnorm",)

    # report_info distinguishes quack_hc_norm vs pytorch_gr.
    fam = {"baseline_name": "QuACK"}
    info_q = qwen38_gr.report_info(fam=fam, instance="hc_norm", mode="F+B", phase="prefill", baseline="quack_hc_norm", version="0.6.4")
    info_p = qwen38_gr.report_info(fam=fam, instance="hc_norm", mode="F+B", phase="prefill", baseline="pytorch_gr", version="2.13")
    assert "quack.rmsnorm.rmsnorm_fwd" in info_q["blurb"] and "0.6.4" in info_q["blurb"]
    assert "F.rms_norm" in info_p["blurb"]


@pytest.mark.parametrize("mode", ("F_inference", "F_training", "B", "F+B"))
def test_qwen38_gr_quack_hc_norm_binding_contract(mode):
    torch = pytest.importorskip("torch")
    calls = []

    def fake_fwd(x, w, *, eps=1e-6, store_rstd=False, weight_offset=0.0):
        assert x.shape == (4, 4, 2560) and w.shape == (4, 2560)
        assert x.dtype is torch.bfloat16 and w.dtype is torch.bfloat16
        assert eps == pytest.approx(1e-6) and weight_offset == pytest.approx(1.0)
        calls.append(("fwd", store_rstd, tuple(x.shape), w.dtype))
        rstd = torch.ones((4, 4), dtype=torch.float32) if store_rstd else None
        return torch.zeros_like(x), x, rstd

    def fake_bwd(x, w, dout, rstd, *, weight_offset=0.0):
        assert x.shape == (4, 4, 2560) and w.shape == (4, 2560)
        assert dout.shape == (4, 4, 2560) and rstd.shape == (4, 4)
        assert w.dtype is torch.bfloat16 and weight_offset == pytest.approx(1.0)
        calls.append(("bwd", tuple(dout.shape), tuple(rstd.shape)))
        return torch.zeros_like(x), torch.zeros_like(w), None, None

    fake_mod = types.ModuleType("quack.rmsnorm")
    fake_mod.rmsnorm_fwd = fake_fwd
    fake_mod.rmsnorm_bwd = fake_bwd

    case = {"family": "gated_residual", "model": "qwen38", "instance": "hc_norm", "length": 4, "concurrency": 1, "mode": mode}
    inputs = qwen38_gr.make_inputs(case, seed=7)
    route = {}
    run = qwen38_gr.bind_gr("quack_hc_norm", case, [fake_mod], inputs, route)

    if mode == "B":
        assert calls == [("fwd", True, (4, 4, 2560), torch.bfloat16)]
        assert hasattr(run, "_saved_state") and len(run._saved_state) == 2
        calls.clear()
    else:
        assert calls == []

    outs = run()
    expected = qwen38_gr.expected_outputs(case, "quack_hc_norm")
    assert len(outs) == len(expected)
    for out_t, spec in zip(outs, expected, strict=True):
        assert list(out_t.shape) == spec["shape"]
        assert str(out_t.dtype) == spec["dtype"]

    expected_seq = {
        "F_inference": [("fwd", False)],
        "F_training": [("fwd", True)],
        "B": [("bwd", (4, 4, 2560))],
        "F+B": [("fwd", True), ("bwd", (4, 4, 2560))],
    }[mode]
    assert [(c[0], c[1]) for c in calls] == expected_seq
    assert route["configuration"]["weight_offset"] == 1.0

    # Non-hc_norm instance must reject quack_hc_norm cleanly.
    bad_case = {"family": "gated_residual", "model": "qwen38", "instance": "gr_down_n320k10240", "length": 4, "concurrency": 1, "mode": "F_inference"}
    with pytest.raises(qwen38_gr.Unsupported, match="only supports hc_norm"):
        qwen38_gr.bind_gr("quack_hc_norm", bad_case, [fake_mod], {}, {})


def test_gemma4_moe_route_quack_topk_matrix_pins_and_report_info():
    assert gemma4_leaves.QUACK_TOPK_BASELINE == "quack_topk"
    assert gemma4_leaves.MOE_ROUTE_BASELINES == ("torch_gemma4_route", "quack_topk")
    assert gemma4_leaves.allowed_moe_route_baselines("topk") == ("torch_gemma4_route", "quack_topk")
    assert gemma4_leaves.allowed_moe_route_baselines("projection") == ("torch_gemma4_route",)

    default_cells = list(gemma4_leaves.leaf_cells("moe_route", phase="prefill", lengths=(1024,)))
    default_run = [c for c in default_cells if c.get("support") != "not_applicable"]
    assert {c["baseline"] for c in default_run if c["instance"] == "projection"} == {"torch_gemma4_route"}
    assert {c["baseline"] for c in default_run if c["instance"] == "topk"} == {"quack_topk"}
    legacy_cells = [
        c
        for c in gemma4_leaves.leaf_cells("moe_route", phase="prefill", lengths=(1024,), baselines=("torch_gemma4_route",))
        if c.get("support") != "not_applicable"
    ]
    assert {c["baseline"] for c in legacy_cells} == {"torch_gemma4_route"}

    quack_cells = [
        c
        for c in gemma4_leaves.leaf_cells("moe_route", phase="prefill", lengths=(1024, 262144), baselines=("quack_topk",))
        if c.get("support") != "not_applicable"
    ]
    assert {c["instance"] for c in quack_cells} == {"topk"}
    assert {c["baseline"] for c in quack_cells} == {"quack_topk"}
    assert {c["mode"] for c in quack_cells} == {"F_inference", "F_training", "B", "F+B"}
    assert len(quack_cells) == 8
    assert all(c["cell_id"].endswith("-quack") for c in quack_cells)

    both = [
        c
        for c in gemma4_leaves.leaf_cells("moe_route", phase="prefill", lengths=(1024,), baselines=("torch_gemma4_route", "quack_topk"))
        if c.get("support") != "not_applicable"
    ]
    assert len({c["cell_id"] for c in both}) == len(both)

    assert gemma4_leaves.baseline_of(
        {"family": "moe_route", "instance": "topk"},
        {"arms": {"baseline": {"provider": "quack_topk"}}},
    ) == "quack_topk"
    assert gemma4_leaves.baseline_of(
        {"family": "moe_route", "instance": "projection"},
        {"arms": {"baseline": {"provider": "quack_topk"}}},
    ) is None

    for mode in ("F_inference", "F_training", "B", "F+B"):
        assert gemma4_leaves.provider_modules("quack_topk", {"family": "moe_route", "instance": "topk", "mode": mode}) == (
            "quack.topk",
        )

    info = gemma4_leaves.report_info(
        fam={"family": "moe_route", "baseline_name": "QuACK"},
        instance="topk", mode="F+B", phase="prefill", baseline="quack_topk", version="0.6.4",
    )
    assert "quack.topk.topk_fwd" in info["blurb"] and "topk_bwd" in info["blurb"]


@pytest.mark.parametrize("mode", ("F_inference", "F_training", "B", "F+B"))
def test_gemma4_moe_route_quack_topk_binding_and_numeric_parity(mode):
    torch = pytest.importorskip("torch")
    calls = []

    def fake_topk_fwd(x, k, softmax=False):
        assert x.dtype is torch.float32 and k == 8 and softmax is True
        calls.append(("fwd", tuple(x.shape), k, softmax))
        top_v, idx = torch.topk(x, k, dim=-1)
        sel = torch.softmax(top_v, dim=-1)
        return sel, idx.to(torch.int32)

    def fake_topk_bwd(dvalues, values, indices, N, softmax=False):
        assert dvalues.dtype is torch.float32 and values.dtype is torch.float32
        assert indices.dtype is torch.int32 and N == 128 and softmax is True
        calls.append(("bwd", tuple(dvalues.shape), N, softmax))
        dot = (dvalues * values).sum(dim=-1, keepdim=True)
        grads = values * (dvalues - dot)
        dx = torch.zeros((dvalues.shape[0], N), dtype=torch.float32)
        dx.scatter_(1, indices.long(), grads)
        return dx

    fake_mod = types.ModuleType("quack.topk")
    fake_mod.topk_fwd = fake_topk_fwd
    fake_mod.topk_bwd = fake_topk_bwd

    case = {
        "family": "moe_route", "model": "gemma4", "instance": "topk", "mode": mode,
        "phase": "prefill", "length": 16, "concurrency": 1, "width": 128, "rows_per_token": 1,
    }
    inputs = gemma4_leaves.make_inputs(case, seed=13)
    route = {}
    run_q = gemma4_leaves.bind("quack_topk", case, [fake_mod], inputs, route)
    if mode == "B":
        assert calls == [("fwd", (16, 128), 8, True)]
        assert hasattr(run_q, "_saved_state")
        calls.clear()
    outs_q = run_q()
    expected = gemma4_leaves.expected_outputs(case, "quack_topk")
    assert len(outs_q) == len(expected)
    for out_t, spec in zip(outs_q, expected, strict=True):
        assert list(out_t.shape) == spec["shape"]
        assert str(out_t.dtype) == spec["dtype"]

    # Cross-check exact mathematical equivalence against torch_gemma4_route on CPU.
    run_t = gemma4_leaves.bind("torch_gemma4_route", case, [torch], inputs, {})
    outs_t = run_t()
    for name, oq, ot in zip(gemma4_leaves.output_names(case), outs_q, outs_t, strict=True):
        if name == "ids":
            assert torch.equal(oq, ot)
        elif name == "dscale":
            assert torch.allclose(oq.float(), ot.float(), atol=5e-2, rtol=1e-2)
        else:
            assert torch.allclose(oq.float(), ot.float(), atol=1e-5, rtol=1e-5), name

    # Projection instance must reject quack_topk cleanly.
    proj_case = {**case, "instance": "projection", "width": gemma4_leaves.GEMMA4_H, "mode": "F_inference"}
    with pytest.raises(gemma4_leaves.Unsupported, match="only supports the topk instance"):
        gemma4_leaves.bind("quack_topk", proj_case, [fake_mod], {}, {})


def test_qwen35_moe_route_quack_topk_matrix_pins_and_binding():
    torch = pytest.importorskip("torch")
    assert leaves.QUACK_TOPK_BASELINE == "quack_topk"
    assert leaves.QUACK_TOPK_BASELINE in leaves.LEAF_PROVIDERS
    assert leaves.MOE_ROUTE_BASELINES == ("torch_route", "quack_topk")

    default_cells = list(leaves.leaf_cells("moe_route", phase="prefill", lengths=(1024,)))
    assert all(c["baseline"] == "torch_route" for c in default_cells)
    assert all(not c["cell_id"].endswith("-quack") for c in default_cells)

    quack_cells = [
        c
        for c in leaves.leaf_cells("moe_route", phase="prefill", lengths=(1024, 262144), baselines=("quack_topk",))
        if c.get("support") != "not_applicable"
    ]
    assert len(quack_cells) == 8  # 2 instances x 2 modes x 2 lengths
    assert {c["baseline"] for c in quack_cells} == {"quack_topk"}
    assert {c["mode"] for c in quack_cells} == {"F_inference", "F_training"}
    assert all(c["cell_id"].endswith("-quack") for c in quack_cells)

    assert leaves.baseline_of({"family": "moe_route"}, {"arms": {"baseline": {"provider": "quack_topk"}}}) == "quack_topk"
    assert leaves.baseline_of({"family": "moe_route"}, {"arms": {"baseline": {"provider": "torch_route"}}}) == "torch_route"
    assert leaves.provider_modules("quack_topk", {"family": "moe_route", "instance": "route", "mode": "F_inference"}) == (
        "quack.topk",
    )

    _, blurb_q, reuse_q = leaves.report_info("moe_route", "route", "F_training", baseline="quack_topk")
    assert "quack.topk.topk_fwd" in blurb_q and reuse_q is not None
    _, blurb_t, _ = leaves.report_info("moe_route", "route", "F_inference")
    assert "Qwen3_5MoeTopKRouter" in blurb_t

    calls = []

    def fake_topk_fwd(x, k, softmax=False):
        assert x.dtype is torch.float32 and k == 8 and softmax is True
        calls.append((tuple(x.shape), x.dtype, k, softmax))
        top_v, idx = torch.topk(x, k, dim=-1)
        return torch.softmax(top_v, dim=-1), idx.to(torch.int32)

    fake_mod = types.ModuleType("quack.topk")
    fake_mod.topk_fwd = fake_topk_fwd

    for inst in ("route", "topk"):
        for mode in ("F_inference", "F_training"):
            calls.clear()
            case = {
                "family": "moe_route", "model": "qwen35", "instance": inst, "mode": mode,
                "phase": "prefill", "length": 16, "concurrency": 1, "width": 256, "rows_per_token": 1,
            }
            inputs = leaves.make_inputs(case, seed=19)
            route = {}
            outs_q = leaves.bind_route("quack_topk", case, [fake_mod], inputs, route)()
            outs_t = leaves.bind_route("torch_route", case, [torch], inputs, {})()
            assert calls == [((16, 256), torch.float32, 8, True)]
            expected = leaves.expected_outputs(case, "quack_topk")
            assert len(outs_q) == len(expected)
            for out_t, spec in zip(outs_q, expected, strict=True):
                assert list(out_t.shape) == spec["shape"]
                assert str(out_t.dtype) == spec["dtype"]
            for name, oq, ot in zip(leaves.output_names(case), outs_q, outs_t, strict=True):
                if name in ("ids", "logits"):
                    assert torch.equal(oq, ot), (inst, name)
                else:
                    assert torch.allclose(oq, ot, atol=1e-6, rtol=1e-6), (inst, name)


def _make_fake_quack_rmsnorm(torch, calls):
    """Exact FP32-math CPU reference mock matching `quack.rmsnorm.{rmsnorm_fwd,rmsnorm_bwd}` ABI."""
    def rmsnorm_fwd(x, weight=None, bias=None, residual=None, out_dtype=None, residual_dtype=None,
                    eps=1e-6, store_rstd=False, weight_offset=0.0):
        del bias
        calls.append(("fwd", tuple(x.shape), None if weight is None else weight.dtype,
                      residual is not None, store_rstd, weight_offset, x.is_contiguous()))
        x_f = x.float()
        if residual is not None:
            x_f = x_f + residual.float()
        rstd = torch.rsqrt(x_f.square().mean(dim=-1, keepdim=True) + eps)
        x_hat = x_f * rstd
        y = x_hat * (weight.float() + weight_offset) if weight is not None else x_hat
        out = y.to(out_dtype or x.dtype)
        res_out = x_f.to(residual_dtype or residual.dtype) if residual is not None else x
        return out, res_out, (rstd.squeeze(-1) if store_rstd else None)

    def rmsnorm_bwd(x, weight, dout, rstd, dresidual_out=None, has_bias=False, has_residual=False,
                    weight_offset=0.0):
        del dresidual_out, has_bias, has_residual
        calls.append(("bwd", tuple(x.shape), None if weight is None else weight.dtype,
                      tuple(dout.shape), tuple(rstd.shape), weight_offset, x.is_contiguous()))
        x_f = x.float()
        x_hat = x_f * rstd.unsqueeze(-1)
        dout_f = dout.float()
        wdy = dout_f * (weight.float() + weight_offset) if weight is not None else dout_f
        c1 = (x_hat * wdy).mean(dim=-1, keepdim=True)
        dx = ((wdy - x_hat * c1) * rstd.unsqueeze(-1)).to(x.dtype)
        dw = (dout_f * x_hat).sum(dim=0).to(weight.dtype) if weight is not None else None
        return dx, dw, None, None

    mod = types.ModuleType("quack.rmsnorm")
    mod.rmsnorm_fwd = rmsnorm_fwd
    mod.rmsnorm_bwd = rmsnorm_bwd
    return mod


@pytest.mark.parametrize("model", ("qwen35", "gemma4", "qwen38"))
def test_rms_norm_quack_rms_matrix_pins_and_defaults(model):
    assert contract.QUACK_RMS_BASELINE == "quack_rms"
    assert contract.RMS_BASELINES == ("liger_rms", "quack_rms")
    assert contract.DW_DTYPE["quack_rms"] == "torch.float32"

    # Default baselines=None keeps legacy Liger-only IDs (zero regression).
    default_cells = list(contract.matrix("rms_norm", phase="prefill", model=model, lengths=(1024,)))
    default_run = [c for c in default_cells if c.get("support") != "not_applicable"]
    assert {c["baseline"] for c in default_run} == {"liger_rms"}
    assert all(not c["cell_id"].endswith("-quack") for c in default_run)

    # Both Liger and QuACK together: exact 2x runnable cells, identical -na count, collision-free IDs.
    both_cells = list(
        contract.matrix("rms_norm", phase="prefill", model=model, lengths=(1024,), baselines=("liger_rms", "quack_rms"))
    )
    both_run = [c for c in both_cells if c.get("support") != "not_applicable"]
    both_na = [c for c in both_cells if c.get("support") == "not_applicable"]
    default_na = [c for c in default_cells if c.get("support") == "not_applicable"]
    assert len(both_run) == 2 * len(default_run)
    assert len(both_na) == len(default_na)
    assert len({c["cell_id"] for c in both_cells}) == len(both_cells)
    quack_run = [c for c in both_run if c["baseline"] == "quack_rms"]
    assert len(quack_run) == len(default_run)
    assert all(c["cell_id"].endswith("-quack") for c in quack_run)

    assert contract.rms_baseline_of({}, {"arms": {"baseline": {"provider": "liger_rms"}}}) == "liger_rms"
    assert contract.rms_baseline_of({}, {"arms": {"baseline": {"provider": "quack_rms"}}}) == "quack_rms"
    assert contract.rms_baseline_of({}, {"arms": {"baseline": {"provider": "bogus"}}}) is None

    prov_fn = {
        "qwen35": rms_norm.qwen35_rms_provider_modules,
        "gemma4": rms_norm.gemma4_rms_provider_modules,
        "qwen38": rms_norm.qwen38_rms_provider_modules,
    }[model]
    for mode in contract.MODES:
        assert prov_fn("quack_rms", {"model": model, "mode": mode}) == ("quack.rmsnorm",)

    with pytest.raises(ValueError, match="unknown rms_norm baseline"):
        list(contract.matrix("rms_norm", phase="prefill", model=model, lengths=(1024,), baselines=("bogus",)))


@pytest.mark.parametrize("mode", ("F_inference", "F_training", "B", "F+B"))
@pytest.mark.parametrize(
    ("model", "instance", "width", "weight_offset", "weightless"),
    [
        ("qwen35", "hidden", 2048, 1.0, False),
        ("qwen38", "hidden", 2560, 1.0, False),
        ("gemma4", "hidden", 2816, 0.0, False),
        ("gemma4", "router_norm_weightless", 2816, 0.0, True),
    ],
)
def test_rms_norm_quack_rms_binding_and_numeric_parity(model, instance, width, weight_offset, weightless, mode):
    torch = pytest.importorskip("torch")
    calls = []
    fake_mod = _make_fake_quack_rmsnorm(torch, calls)

    case = {
        "family": "rms_norm", "model": model, "instance": instance, "mode": mode,
        "phase": "prefill", "length": 8, "concurrency": 1, "width": width, "rows_per_token": 1,
    }
    inputs = rms_norm.make_rms_inputs(case, seed=11)
    binder = {"gemma4": rms_norm.bind_gemma4_rms, "qwen38": rms_norm.bind_qwen38_rms}.get(model, rms_norm.bind_rms)
    route = {}
    run = binder("quack_rms", case, [fake_mod], inputs, route)

    if mode == "B":
        assert len(calls) == 1 and calls[0][0] == "fwd" and calls[0][4] is True
        assert hasattr(run, "_saved_state") and len(run._saved_state) == 1
        calls.clear()
    else:
        assert calls == []

    outs = run()
    expected = runner.rms_expected_outputs(case, "quack_rms")
    assert len(outs) == len(expected)
    for out_t, spec in zip(outs, expected, strict=True):
        assert list(out_t.shape) == spec["shape"]
        assert str(out_t.dtype) == spec["dtype"]

    # Verify FP32 master weight is passed to backward so dw stays FP32 (no BF16 quantization).
    if mode in ("B", "F+B") and not weightless:
        bwd_call = next(c for c in calls if c[0] == "bwd")
        assert bwd_call[2] is torch.float32
        assert bwd_call[5] == pytest.approx(weight_offset)
    assert route["configuration"]["weight_offset"] == pytest.approx(weight_offset)
    assert route["configuration"]["weightless"] is weightless

    # Cross-check exact numerical parity against PyTorch autograd reference.
    xr = inputs["x"].float().detach().requires_grad_(True)
    wr = None if weightless else inputs["weight"].float().detach().requires_grad_(True)
    rstd_ref = torch.rsqrt(xr.square().mean(dim=-1, keepdim=True) + 1e-6)
    y_ref = xr * rstd_ref if weightless else (xr * rstd_ref) * (wr + weight_offset)
    if mode in ("F_inference", "F_training"):
        assert (outs[0].float() - y_ref).abs().mean().item() < 2e-3
        assert torch.allclose(outs[0].float(), y_ref, atol=2e-2, rtol=2e-2)
    else:
        grad_targets = (xr,) if weightless else (xr, wr)
        grads_ref = torch.autograd.grad(y_ref, grad_targets, inputs["dy"].float())
        if mode == "B":
            assert (outs[0].float() - grads_ref[0]).abs().mean().item() < 2e-3
            assert torch.allclose(outs[0].float(), grads_ref[0], atol=2e-2, rtol=2e-2)
            if not weightless:
                assert outs[1].dtype is torch.float32
                assert torch.allclose(outs[1], grads_ref[1], atol=1e-4, rtol=1e-4)
        else:
            assert (outs[0].float() - y_ref).abs().mean().item() < 2e-3
            assert torch.allclose(outs[0].float(), y_ref, atol=2e-2, rtol=2e-2)
            assert (outs[1].float() - grads_ref[0]).abs().mean().item() < 2e-3
            assert torch.allclose(outs[1].float(), grads_ref[0], atol=2e-2, rtol=2e-2)
            if not weightless:
                assert outs[2].dtype is torch.float32
                assert torch.allclose(outs[2], grads_ref[1], atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize(
    ("instance", "mode"),
    [("q_norm_rollout", "F_inference"), ("q_norm_train", "F_training"), ("q_norm_train", "B"), ("q_norm_train", "F+B")],
)
def test_qwen35_rms_heads_quack_rms_packing_and_changed_input(instance, mode):
    torch = pytest.importorskip("torch")
    calls = []
    fake_mod = _make_fake_quack_rmsnorm(torch, calls)

    case = {
        "family": "rms_norm", "model": "qwen35", "instance": instance, "mode": mode,
        "phase": "prefill", "length": 4, "concurrency": 1, "width": 256, "rows_per_token": 16,
    }
    inputs = rms_norm.make_rms_inputs(case, seed=23)
    route = {}
    run = rms_norm.bind_rms("quack_rms", case, [fake_mod], inputs, route)
    calls.clear()
    outs1 = run()
    assert len(outs1) == len(runner.rms_expected_outputs(case, "quack_rms"))
    assert all(c[-1] is True for c in calls), "quack_rms on HEADS must pack strided view to contiguous 2-D"

    # Mutating the backing buffer in place must change run() output (including mode B).
    mut = leaves.mutable(case, inputs)
    mut[0] = mut[0] + 3.0
    outs2 = run()
    assert not torch.equal(outs1[0], outs2[0])


def test_fused_add_norm_quack_add_norm_qwen35_and_gemma4():
    torch = pytest.importorskip("torch")
    calls = []
    fake_mod = _make_fake_quack_rmsnorm(torch, calls)

    # Qwen3.5 fused_add_norm matrix + pins + binding (add_norm and moe_add_norm)
    assert leaves.FUSED_ADD_NORM_BASELINES == ("liger_add_norm", "quack_add_norm")
    assert leaves.QUACK_ADD_NORM_BASELINE in leaves.LEAF_PROVIDERS
    assert leaves.baseline_of({"family": "fused_add_norm"}, {"arms": {"baseline": {"provider": "quack_add_norm"}}}) == "quack_add_norm"
    assert leaves.provider_modules("quack_add_norm", {"family": "fused_add_norm", "mode": "F_inference"}) == ("quack.rmsnorm",)

    q35_both = [
        c for c in leaves.leaf_cells("fused_add_norm", phase="prefill", lengths=(1024,), baselines=("liger_add_norm", "quack_add_norm"))
        if c.get("support") != "not_applicable"
    ]
    assert {c["baseline"] for c in q35_both} == {"liger_add_norm", "quack_add_norm"}
    assert len({c["cell_id"] for c in q35_both}) == len(q35_both) == 4

    for inst in ("add_norm", "moe_add_norm"):
        calls.clear()
        case = {
            "family": "fused_add_norm", "model": "qwen35", "instance": inst, "mode": "F_inference",
            "phase": "prefill", "length": 8, "concurrency": 1, "width": 2048, "rows_per_token": 1,
        }
        inputs = leaves.make_inputs(case, seed=5)
        y, added = leaves.bind("quack_add_norm", case, [fake_mod], inputs, {})()
        assert y.shape == (8, 2048) and added.shape == (8, 2048)
        assert len(calls) == 1 and calls[0][3] is True and calls[0][5] == pytest.approx(1.0)
        summand = inputs["x"] if inst == "add_norm" else torch.add(inputs["x"], inputs["extra"])
        s_ref = summand.float() + inputs["residual"].float()
        y_ref = (s_ref * torch.rsqrt(s_ref.square().mean(dim=-1, keepdim=True) + 1e-6)) * (inputs["weight"].float() + 1.0)
        assert torch.allclose(added.float(), s_ref.to(torch.bfloat16).float(), atol=1e-3, rtol=1e-3)
        assert torch.allclose(y.float(), y_ref.to(torch.bfloat16).float(), atol=1e-3, rtol=1e-3)

    # Gemma 4 fused_add_norm matrix + pins + binding (post_attention and moe_tail)
    assert gemma4_leaves.FUSED_ADD_NORM_BASELINES == ("liger_add_norm", "quack_add_norm")
    assert gemma4_leaves.baseline_of({"family": "fused_add_norm"}, {"arms": {"baseline": {"provider": "quack_add_norm"}}}) == "quack_add_norm"
    assert gemma4_leaves.provider_modules("quack_add_norm", {"family": "fused_add_norm", "mode": "F_inference"}) == ("quack.rmsnorm",)

    g4_both = [
        c for c in gemma4_leaves.leaf_cells("fused_add_norm", phase="prefill", lengths=(1024,), baselines=("liger_add_norm", "quack_add_norm"))
        if c.get("support") != "not_applicable"
    ]
    assert {c["baseline"] for c in g4_both} == {"liger_add_norm", "quack_add_norm"}
    assert len({c["cell_id"] for c in g4_both}) == len(g4_both) == 4

    for inst, want_n in (("post_attention", 4), ("moe_tail", 1)):
        calls.clear()
        case = {
            "family": "fused_add_norm", "model": "gemma4", "instance": inst, "mode": "F_inference",
            "phase": "prefill", "length": 8, "concurrency": 1, "width": gemma4_leaves.GEMMA4_H, "rows_per_token": 1,
        }
        inputs = gemma4_leaves.make_inputs(case, seed=9)
        outs = gemma4_leaves.bind("quack_add_norm", case, [fake_mod], inputs, {})()
        assert len(outs) == want_n
        assert all(t.shape == (8, gemma4_leaves.GEMMA4_H) and t.dtype is torch.bfloat16 for t in outs)
        assert all(c[5] == pytest.approx(0.0) for c in calls)


def test_qwen38_selected_head_quack_fused_ce_and_gemma4_rejection():
    torch = pytest.importorskip("torch")
    assert qwen38_head.BASELINES == ("liger_fused_ce", "quack_fused_ce")
    assert qwen38_head.baseline_of({}, {"arms": {"baseline": {"provider": "quack_fused_ce"}}}) == "quack_fused_ce"
    assert qwen38_head.provider_modules("quack_fused_ce", {"mode": "F+B"}) == ("quack.cross_entropy",)

    # Gemma 4 selected_head has softcap=30.0 (unsupported by QuACK) and must reject quack_fused_ce.
    with pytest.raises(ValueError, match="unknown gemma4 selected_head baseline"):
        list(gemma4_head.head_cells(phase="prefill", lengths=(1024,), baselines=("quack_fused_ce",)))
    with pytest.raises(ValueError, match="unknown gemma4 selected_head provider"):
        gemma4_head.provider_modules("quack_fused_ce", {"mode": "F_inference"})

    # Qwen3.8 matrix collision-freedom and -quack cell_id suffix.
    both = list(qwen38_head.head_cells(phase="prefill", lengths=(1024,), baselines=("liger_fused_ce", "quack_fused_ce")))
    assert len(both) == 8 and len({c["cell_id"] for c in both}) == 8
    quack_cells = [c for c in both if c["baseline"] == "quack_fused_ce"]
    assert len(quack_cells) == 4 and all(c["cell_id"].endswith("-quack") for c in quack_cells)

    # Exact CPU math check on small V/H across F_inference, F_training, B, F+B.
    v_small, h_small, rows = 64, 16, 12
    events = []

    def fake_ce_fwd_out(x, target, target_logit, loss, lse, dx, weight, ignore_index=-100):
        del target_logit, dx, weight, ignore_index
        events.append(("ce_fwd", tuple(x.shape), lse is not None))
        xf = x.float()
        lse_v = torch.logsumexp(xf, dim=-1)
        tgt = xf.gather(1, target.unsqueeze(1)).squeeze(1)
        loss.copy_(lse_v - tgt)
        if lse is not None:
            lse.copy_(lse_v)

    def fake_ce_bwd(x, target, dloss, lse, weight=None, ignore_index=-100, inplace_backward=False):
        del weight, ignore_index
        assert inplace_backward is True
        events.append(("ce_bwd", tuple(x.shape)))
        probs = torch.exp(x.float() - lse.unsqueeze(-1))
        probs.scatter_add_(1, target.unsqueeze(1), torch.full((x.shape[0], 1), -1.0))
        grad = (probs * dloss.unsqueeze(-1)).to(x.dtype)
        x.copy_(grad)
        return x

    def mock_addmm(inp, mat1, mat2, *, out_dtype=None, out=None):
        del out_dtype
        res = inp + (mat1.float() @ mat2.float())
        if out is not None:
            out.copy_(res)
            return out
        return res

    torch_proxy = types.SimpleNamespace(
        bfloat16=torch.bfloat16, float32=torch.float32,
        empty=torch.empty, empty_like=torch.empty_like, zeros=torch.zeros,
        mm=torch.mm, addmm=mock_addmm,
    )
    fake_ce_mod = types.ModuleType("quack.cross_entropy")
    fake_ce_mod.cross_entropy_fwd_out = fake_ce_fwd_out
    fake_ce_mod.cross_entropy_bwd = fake_ce_bwd

    small_base = qwen38_head.HeadFamilyBase(
        model="qwen38", candidate=qwen38_head.CANDIDATE, hidden=h_small, vocab=v_small,
        shape_label="test", baseline="liger_fused_ce", extra_baselines=("quack_fused_ce",),
        softcap=None, quack_chunk=5,
    )
    g = torch.Generator(device="cpu").manual_seed(31)
    x = torch.randn((rows, h_small), generator=g).to(torch.bfloat16)
    w_bf16 = (torch.randn((v_small, h_small), generator=g) * (h_small ** -0.5)).to(torch.bfloat16)
    labels = torch.randint(0, v_small, (rows,), generator=g, dtype=torch.int64)
    dlp = torch.randn((rows,), generator=g, dtype=torch.float32)

    xr = x.float().detach().requires_grad_(True)
    wr = w_bf16.float().detach().requires_grad_(True)
    lsm = torch.log_softmax(xr @ wr.t(), dim=-1)
    lp_ref = lsm.gather(1, labels.unsqueeze(1)).squeeze(1)
    dx_ref, dw_ref = torch.autograd.grad(lp_ref, (xr, wr), dlp)

    for mode in ("F_inference", "F_training", "B", "F+B"):
        events.clear()
        d = {"x": x, "weight": w_bf16 if mode == "F_inference" else w_bf16.float(), "labels": labels}
        if mode in ("B", "F+B"):
            d["dlp"] = dlp
        route = {}
        run = small_base.bind_quack(torch_proxy, mode, {"cross_entropy": fake_ce_mod}, d, route)
        if mode == "B":
            assert hasattr(run, "_saved_state") and run._saved_state.dtype is torch.bfloat16
        outs = run()
        if mode in ("F_inference", "F_training"):
            assert len(outs) == 1
            assert torch.allclose(outs[0], lp_ref.detach(), atol=2e-2, rtol=1e-2)
        elif mode == "B":
            assert len(outs) == 2
            assert torch.allclose(outs[0].float(), dx_ref, atol=2e-2, rtol=1e-2)
            assert torch.allclose(outs[1], dw_ref, atol=2e-2, rtol=1e-2)
        else:
            assert len(outs) == 3
            assert torch.allclose(outs[0], lp_ref.detach(), atol=2e-2, rtol=1e-2)
            assert torch.allclose(outs[1].float(), dx_ref, atol=2e-2, rtol=1e-2)
            assert torch.allclose(outs[2], dw_ref, atol=2e-2, rtol=1e-2)

    info_q = qwen38_head.report_info(
        fam={"baseline_name": "Liger / QuACK"}, instance="lm_head", mode="F+B",
        phase="prefill", baseline="quack_fused_ce", version="0.8.5",
    )
    assert "quack.cross_entropy" in info_q["blurb"] and info_q["title"] == "baseline `quack_fused_ce`"


@pytest.mark.parametrize(
    ("instance", "mode"),
    [
        ("sliding_rollout", "F_inference"),
        ("global_rollout", "F_inference"),
        ("sliding_train", "F_training"),
        ("sliding_train", "B"),
        ("global_train", "F+B"),
    ],
)
def test_gemma4_rope_quack_rope_binding_and_numeric_parity(instance, mode):
    torch = pytest.importorskip("torch")
    assert gemma4_leaves.ROPE_BASELINES == ("liger_rope", "quack_rope")
    assert gemma4_leaves.baseline_of({"family": "rope"}, {"arms": {"baseline": {"provider": "quack_rope"}}}) == "quack_rope"
    assert gemma4_leaves.provider_modules("quack_rope", {"family": "rope", "mode": mode}) == ("quack.rotary",)

    calls = []

    def fake_apply_rotary(x, cos, sin, seqlen_offsets=None, cu_seqlens=None, max_seqlen=None,
                          interleaved=False, inplace=False, conjugate=False):
        assert interleaved is False and inplace is False
        calls.append((tuple(x.shape), tuple(cos.shape), cu_seqlens is not None, conjugate))
        half = cos.shape[1]
        if cu_seqlens is None:
            # x is (B, S, H, D)
            c = cos[: x.shape[1]].float().unsqueeze(0).unsqueeze(2)
            s = sin[: x.shape[1]].float().unsqueeze(0).unsqueeze(2)
        else:
            # x is (total_S, H, D)
            c = cos[: x.shape[0]].float().unsqueeze(1)
            s = sin[: x.shape[0]].float().unsqueeze(1)
        if conjugate:
            s = -s
        x0, x1 = x[..., :half].float(), x[..., half:].float()
        o0 = x0 * c - x1 * s
        o1 = x0 * s + x1 * c
        return torch.cat((o0, o1), dim=-1).to(x.dtype)

    fake_mod = types.ModuleType("quack.rotary")
    fake_mod.apply_rotary = fake_apply_rotary

    shape = gemma4_leaves.ROPE_SHAPES[instance]
    case = {
        "family": "rope", "model": "gemma4", "instance": instance, "mode": mode,
        "phase": "prefill", "length": 8, "concurrency": 1, "width": shape["width"], "rows_per_token": 1,
    }
    inputs = gemma4_leaves.make_inputs(case, seed=41)
    route = {}
    run = gemma4_leaves.bind("quack_rope", case, [fake_mod], inputs, route)
    outs = run()
    expected = gemma4_leaves.expected_outputs(case, "quack_rope")
    assert len(outs) == len(expected)
    for out_t, spec in zip(outs, expected, strict=True):
        assert list(out_t.shape) == spec["shape"] and str(out_t.dtype) == spec["dtype"]
    assert route["configuration"]["varlen_grid_split"] is False

    # Reference Neox half-split proportional RoPE check.
    half = shape["width"] // 2
    if mode == "F_inference":
        c = inputs["cache"][inputs["positions"], :half].float().unsqueeze(1)
        s = inputs["cache"][inputs["positions"], half:].float().unsqueeze(1)
    else:
        c = inputs["cos"][:, :, :half].float().unsqueeze(2)
        s = inputs["sin"][:, :, :half].float().unsqueeze(2)

    def ref_rot(t, inv=False):
        ss = -s if inv else s
        a, b = t[..., :half].float(), t[..., half:].float()
        return torch.cat((a * c - b * ss, b * c + a * ss), dim=-1).to(t.dtype)

    if mode in ("F_inference", "F_training"):
        assert torch.allclose(outs[0].float(), ref_rot(inputs["q"]).float(), atol=1e-3, rtol=1e-3)
        assert torch.allclose(outs[1].float(), ref_rot(inputs["k"]).float(), atol=1e-3, rtol=1e-3)
    elif mode == "B":
        assert torch.allclose(outs[0].float(), ref_rot(inputs["dq"], inv=True).float(), atol=1e-3, rtol=1e-3)
        assert torch.allclose(outs[1].float(), ref_rot(inputs["dk"], inv=True).float(), atol=1e-3, rtol=1e-3)
    else:
        assert torch.allclose(outs[0].float(), ref_rot(inputs["q"]).float(), atol=1e-3, rtol=1e-3)
        assert torch.allclose(outs[1].float(), ref_rot(inputs["k"]).float(), atol=1e-3, rtol=1e-3)
        assert torch.allclose(outs[2].float(), ref_rot(inputs["dq"], inv=True).float(), atol=1e-3, rtol=1e-3)
        assert torch.allclose(outs[3].float(), ref_rot(inputs["dk"], inv=True).float(), atol=1e-3, rtol=1e-3)


def test_gemma4_rope_quack_varlen_split_above_grid_limit(monkeypatch):
    """Above _QUACK_ROPE_MAX_DENSE_SEQLEN (e.g. L=524288), quack_rope splits via cu_seqlens+seqlen_offsets so gridDim.y <= 65535."""
    torch = pytest.importorskip("torch")
    seen = []

    def fake_apply_rotary(x, cos, sin, seqlen_offsets=None, cu_seqlens=None, max_seqlen=None,
                          interleaved=False, inplace=False, conjugate=False):
        seen.append((tuple(x.shape), cu_seqlens.tolist(), seqlen_offsets.tolist(), max_seqlen, conjugate))
        return torch.empty_like(x)

    fake_mod = types.ModuleType("quack.rotary")
    fake_mod.apply_rotary = fake_apply_rotary
    monkeypatch.setattr(gemma4_leaves, "_QUACK_ROPE_MAX_DENSE_SEQLEN", 12)
    monkeypatch.setattr(gemma4_leaves, "_QUACK_ROPE_VARLEN_SEG", 8)

    case = {
        "family": "rope", "model": "gemma4", "instance": "sliding_train", "mode": "F_training",
        "phase": "prefill", "length": 20, "concurrency": 1, "width": 256, "rows_per_token": 1,
    }
    inputs = gemma4_leaves.make_inputs(case, seed=5)
    route = {}
    outs = gemma4_leaves.bind("quack_rope", case, [fake_mod], inputs, route)()
    assert route["configuration"]["varlen_grid_split"] is True
    assert outs[0].shape == (1, 20, 16, 256) and outs[1].shape == (1, 20, 8, 256)
    assert seen == [
        ((20, 16, 256), [0, 8, 16, 20], [0, 8, 16], 8, False),
        ((20, 8, 256), [0, 8, 16, 20], [0, 8, 16], 8, False),
    ]


def test_campaign_tomls_wire_quack_alongside_liger_and_enforce_per_family_baselines(tmp_path):
    expected_multi = {
        "qwen35.toml": {
            "qwen35_rms_norm": ["liger_rms", "quack_rms"],
            "qwen35_fused_add_norm": ["liger_add_norm", "quack_add_norm"],
        },
        "gemma4.toml": {
            "gemma4_rms_norm": ["liger_rms", "quack_rms"],
            "gemma4_fused_add_norm": ["liger_add_norm", "quack_add_norm"],
            "gemma4_rope": ["liger_rope", "quack_rope"],
        },
        "qwen38.toml": {
            "qwen38_rms_norm": ["liger_rms", "quack_rms"],
            "qwen38_selected_head": ["liger_fused_ce", "quack_fused_ce"],
        },
    }
    for filename, wanted in expected_multi.items():
        cfg = campaign.load_config(BENCH_DIR / "campaigns" / filename)
        by_name = {f["name"]: f for f in cfg["families"]}
        for fam_name, want_baselines in wanted.items():
            fam = by_name[fam_name]
            assert fam["baselines"] == want_baselines
            assert fam["baseline"] == want_baselines[0]  # Liger stays primary/intact
            cells = [c for c in campaign.select_cells(fam) if c.get("support") != "not_applicable"]
            assert {c["baseline"] for c in cells} == set(want_baselines)
            assert len({c["cell_id"] for c in cells}) == len(cells)

    # Unsupported QuACK ops on Gemma 4 stay Liger-only and reject quack_fused_ce in campaign config.
    g4_text = (BENCH_DIR / "campaigns" / "gemma4.toml").read_text()
    g4_cfg = campaign.load_config(BENCH_DIR / "campaigns" / "gemma4.toml")
    g4_by = {f["name"]: f for f in g4_cfg["families"]}
    assert g4_by["gemma4_gated_gelu"].get("baselines") is None and g4_by["gemma4_gated_gelu"]["baseline"] == "liger_geglu"
    assert g4_by["gemma4_selected_head"].get("baselines") is None and g4_by["gemma4_selected_head"]["baseline"] == "liger_fused_ce"

    bad_toml = tmp_path / "bad_gemma4_head.toml"
    bad_toml.write_text(
        g4_text.replace('baseline = "liger_fused_ce"', 'baseline = "liger_fused_ce"\nbaselines = ["liger_fused_ce", "quack_fused_ce"]')
    )
    with pytest.raises(campaign.CampaignError, match="unsupported baselines"):
        campaign.load_config(bad_toml)
