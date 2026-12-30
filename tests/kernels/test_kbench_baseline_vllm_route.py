# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""CPU contract tests for the vLLM `topk_softmax` MoE route baseline (`vllm_route`) and `[env.vllm]`."""
from __future__ import annotations

import copy
import os
import types

import pytest

from _kbench_helpers import BENCH_DIR, assert_no_module_level_imports
from tools.kernel_benchmark import campaign, qwen38_leaves


def test_qwen38_leaves_keeps_cpu_only_imports():
    assert_no_module_level_imports([BENCH_DIR / "qwen38_leaves.py"], ("torch", "vllm"))


def test_vllm_route_matrix_cells_and_cell_ids():
    assert qwen38_leaves.MOE_ROUTE_BASELINES == ("vllm_route", "torch_qwen38_route")
    assert qwen38_leaves.FAMILIES["moe_route"]["baseline"] == "torch_qwen38_route"

    # Default selection stays backward-compatible (torch_qwen38_route).
    default_cells = [
        c for ph in ("prefill", "decode") for c in qwen38_leaves.leaf_cells("moe_route", phase=ph)
    ]
    default_run = [c for c in default_cells if c["support"] != "not_applicable"]
    default_na = [c for c in default_cells if c["support"] == "not_applicable"]
    assert len(default_run) > 0 and len(default_na) > 0
    assert len(default_run) + len(default_na) == len(default_cells)
    assert all(c["baseline"] == "torch_qwen38_route" for c in default_run)
    assert all(not c["cell_id"].endswith("-vllm") for c in default_run)

    # Selecting vllm_route emits runnable cells (F_inference prefill+decode, F_training prefill) + -na.
    vllm_cells = [
        c
        for ph in ("prefill", "decode")
        for c in qwen38_leaves.leaf_cells("moe_route", phase=ph, baselines=("vllm_route",))
    ]
    vllm_run = [c for c in vllm_cells if c["support"] != "not_applicable"]
    vllm_na = [c for c in vllm_cells if c["support"] == "not_applicable"]
    assert (len(vllm_run), len(vllm_na)) == (len(default_run), len(default_na))
    assert all(c["baseline"] == "vllm_route" for c in vllm_run)
    assert all(c["cell_id"].endswith("-vllm") for c in vllm_run)
    assert {c["mode"] for c in vllm_run} == {"F_inference", "F_training"}
    assert {c["mode"] for c in vllm_na} == {"B", "F+B"}

    # Co-selecting both baselines yields collision-free runnable cell IDs + shared -na declarations.
    both_cells = [
        c
        for ph in ("prefill", "decode")
        for c in qwen38_leaves.leaf_cells(
            "moe_route", phase=ph, baselines=("vllm_route", "torch_qwen38_route")
        )
    ]
    both_run = [c for c in both_cells if c["support"] != "not_applicable"]
    assert len(both_run) == len(default_run) + len(vllm_run)
    assert len({c["cell_id"] for c in both_cells}) == len(both_cells)

    with pytest.raises(ValueError, match="unknown qwen38 moe_route baseline"):
        list(qwen38_leaves.leaf_cells("moe_route", phase="prefill", baselines=("bogus_route",)))


def test_vllm_route_provider_modules_validate_template_and_report_info():
    case = {"family": "moe_route", "model": "qwen38", "mode": "F_inference", "phase": "prefill"}
    assert qwen38_leaves.provider_modules("vllm_route", case) == ("vllm._custom_ops",)
    assert qwen38_leaves.provider_modules("torch_qwen38_route", case) == ("torch",)
    assert qwen38_leaves.provider_modules("qwen38_route", case) == (
        "invariant_kernel.kernels.common.moe.routing",
    )
    assert qwen38_leaves.provider_modules("qwen38_route_twice", case) == (
        "invariant_kernel.kernels.common.moe.routing",
    )
    with pytest.raises(ValueError, match="unknown qwen38 moe_route provider"):
        qwen38_leaves.provider_modules("bad_route", case)

    m = qwen38_leaves.template("moe_route", mode="F_inference", baseline="vllm_route")
    assert m["arms"]["candidate"]["provider"] == "qwen38_route"
    assert m["arms"]["baseline"]["provider"] == "vllm_route"
    qwen38_leaves.validate_case(m["case"], m)
    assert qwen38_leaves.baseline_of(m["case"], m) == "vllm_route"

    # Controls reuse candidate provider in baseline arm and must remain valid.
    m_ctl = copy.deepcopy(m)
    m_ctl["control"] = "known_2x"
    m_ctl["arms"]["baseline"]["provider"] = "qwen38_route_twice"
    qwen38_leaves.validate_case(m_ctl["case"], m_ctl)

    # Unknown baseline provider in a non-control manifest is rejected.
    m_bad = copy.deepcopy(m)
    m_bad["arms"]["baseline"]["provider"] = "bogus_route"
    assert qwen38_leaves.baseline_of(m_bad["case"], m_bad) is None
    with pytest.raises(ValueError, match="baseline provider"):
        qwen38_leaves.validate_case(m_bad["case"], m_bad)

    expected = qwen38_leaves.expected_outputs(
        {"family": "moe_route", "length": 16, "concurrency": 1, "rows_per_token": 1},
        provider="vllm_route",
    )
    assert expected == [
        {"shape": [16, 10], "dtype": "torch.float32"},
        {"shape": [16, 10], "dtype": "torch.int32"},
    ]

    fam = {"baseline": "vllm_route", "baseline_name": "vLLM topk_softmax"}
    info_vllm = qwen38_leaves.report_info(
        fam=fam, instance="topk", mode="F_training", phase="prefill", baseline="vllm_route", version="0.32.0"
    )
    assert "vllm._custom_ops.topk_softmax" in info_vllm["blurb"]
    assert info_vllm["title"] == "baseline `vllm_route`"
    assert info_vllm["reuse"] is not None

    info_torch = qwen38_leaves.report_info(
        fam={"baseline": "torch_qwen38_route", "baseline_name": "PyTorch"},
        instance="topk",
        mode="F_inference",
        phase="prefill",
        baseline="torch_qwen38_route",
        version="2.13.0",
    )
    assert "torch.softmax(fp32)" in info_torch["blurb"]
    assert info_torch["reuse"] is None


def test_vllm_route_bind_leaf_abi_parity_and_in_place_input_update():
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F

    recorded = []

    def fake_topk_softmax(topk_weights, topk_ids, token_expert_indices, gating_output, renormalize=False):
        assert renormalize is True
        assert gating_output.dtype is torch.bfloat16
        assert gating_output.shape[1] == qwen38_leaves.QWEN38_E
        rows = gating_output.shape[0]
        assert topk_weights.shape == (rows, qwen38_leaves.QWEN38_K) and topk_weights.dtype is torch.float32
        assert topk_ids.shape == (rows, qwen38_leaves.QWEN38_K) and topk_ids.dtype is torch.int32
        assert token_expert_indices.shape == (rows, qwen38_leaves.QWEN38_K)
        assert token_expert_indices.dtype is torch.int32
        recorded.append((rows, renormalize, str(gating_output.dtype)))
        probs = torch.softmax(gating_output, dim=-1, dtype=torch.float32)
        vals, idx = torch.topk(probs, qwen38_leaves.QWEN38_K, dim=-1)
        vals = vals / vals.sum(dim=-1, keepdim=True)
        topk_weights.copy_(vals)
        topk_ids.copy_(idx.to(torch.int32))
        token_expert_indices.copy_(idx.to(torch.int32))

    fake_ops = types.ModuleType("vllm._custom_ops")
    fake_ops.topk_softmax = fake_topk_softmax

    case = {
        "family": "moe_route",
        "model": "qwen38",
        "instance": "topk",
        "mode": "F_inference",
        "phase": "prefill",
        "length": 16,
        "concurrency": 1,
        "rows_per_token": 1,
        "width": 512,
    }
    inputs = qwen38_leaves.make_inputs(case, seed=17)
    route_vllm = {}
    run_vllm = qwen38_leaves.bind_leaf("vllm_route", case, [fake_ops], inputs, route_vllm)
    run_torch = qwen38_leaves.bind_leaf("torch_qwen38_route", case, [torch], inputs, {})

    w_vllm, id_vllm = run_vllm()
    w_torch, id_torch = run_torch()

    assert recorded == [(16, True, "torch.bfloat16")]
    assert w_vllm.shape == (16, 10) and w_vllm.dtype is torch.float32
    assert id_vllm.shape == (16, 10) and id_vllm.dtype is torch.int32
    assert torch.equal(id_vllm, id_torch)
    assert float((w_vllm - w_torch).abs().max().item()) <= 1e-6
    assert float(F.cosine_similarity(w_vllm.reshape(-1), w_torch.reshape(-1), dim=0).item()) >= 0.999999
    assert route_vllm["workspace_bytes"] == 16 * 10 * 4
    assert route_vllm["configuration"]["renormalize"] is True
    assert "topk_softmax" in route_vllm["call"]

    # Mutating bound input in place changes outputs (CUDA Graph changed-input check invariant).
    inputs["x"][0, 0] = inputs["x"][0, 0] + 10.0
    w_vllm2, id_vllm2 = run_vllm()
    w_torch2, id_torch2 = run_torch()
    assert torch.equal(id_vllm2, id_torch2)
    assert not torch.equal(id_vllm, id_vllm2) or not torch.equal(w_vllm, w_vllm2)


@pytest.mark.parametrize("toml_name", ("qwen38.toml", "qwen35.toml", "gemma4.toml", "glm5.toml"))
def test_campaigns_declare_vllm_env_cleanly(toml_name):
    cfg_path = BENCH_DIR / "campaigns" / toml_name
    for tier in ("full", "fast"):
        cfg = campaign.load_config(cfg_path, tier=tier)
        assert "vllm" in cfg["env"]
        vllm_env = cfg["env"]["vllm"]
        assert vllm_env["python"] == campaign._resolve_default_env_python(
            f"{campaign._resolve_kbench_root()}/rl_v32/bin/python",
            kbench_root=campaign._resolve_kbench_root(),
            repo_root=campaign.ROOT,
        )
        assert vllm_env["imports"] == ["torch", "triton", "vllm._custom_ops"]


def test_check_envs_exercises_vllm_env_and_vllm_route_modules(monkeypatch):
    cfg = campaign.load_config(BENCH_DIR / "campaigns" / "qwen38.toml", tier="fast")
    fam = copy.deepcopy(next(f for f in cfg["families"] if f["name"] == "qwen38_moe_route"))
    fam["candidate_env"] = "vllm"
    fam["baseline_env"] = "vllm"
    fam["baseline"] = "vllm_route"

    # Point select_cells to vllm_route so check_envs resolves both candidate + vllm_route provider modules.
    monkeypatch.setattr(
        campaign,
        "select_cells",
        lambda _fam: list(qwen38_leaves.leaf_cells("moe_route", phase="prefill", lengths=(1024,), baselines=("vllm_route",))),
    )
    expected_py = cfg["env"]["vllm"]["python"]
    monkeypatch.setattr(os, "access", lambda path, mode: True if path == expected_py else os.path.exists(path))

    seen = []

    def fake_run_command(cmd, *, env=None, timeout=900):
        seen.append((cmd[0], cmd[3:], env.get("CUDA_VISIBLE_DEVICES")))
        return 0, ""

    host = campaign.Host(run_command=fake_run_command)
    logs = []
    campaign.check_envs(cfg, [fam], host, logs.append)

    assert len(seen) == 1
    py, mods, visible = seen[0]
    assert py == expected_py
    assert visible == ""
    assert "vllm._custom_ops" in mods
    assert "invariant_kernel.kernels.common.moe.routing" in mods
    assert "torch" in mods and "triton" in mods
    assert any(f"env vllm: {expected_py} ok" in line for line in logs)


def test_stage3_shared_wiring_for_all_four_oss_baselines(tmp_path, monkeypatch):
    from _kbench_helpers import stub_full_site_and_fla
    from tools.kernel_benchmark import contract, manifests, registry

    # 1. All 4 newly probed baselines are registered in PROVIDERS and manifest.schema.json (both arms).
    new_providers = {"cudnn_swa", "quack_hc_norm", "quack_topk", "vllm_route"}
    assert new_providers <= contract.PROVIDERS
    schema = contract._load_schema("manifest.schema.json")
    for arm in ("candidate", "baseline"):
        assert new_providers <= set(schema["properties"]["arms"]["properties"][arm]["properties"]["provider"]["enum"])

    # 2. All 5 (family, model) registry entries expose "baselines" axis and a baseline_of hook.
    for key in (
        ("sliding_attention", "gemma4"),
        ("gated_residual", "qwen38"),
        ("moe_route", "gemma4"),
        ("moe_route", "qwen35"),
        ("moe_route", "qwen38"),
    ):
        e = registry.ENTRIES[key]
        assert "baselines" in e["axes"], key
        assert "baseline_of" in e, key

    # 3. Campaign TOMLs select exact strong baselines per mode/instance without duplicate or broken cells.
    g4_cfg = campaign.load_config(BENCH_DIR / "campaigns" / "gemma4.toml", tier="fast")
    g4_by = {f["name"]: f for f in g4_cfg["families"]}
    swa_cells = campaign.select_cells(g4_by["gemma4_sliding_attention"])
    swa_run = [c for c in swa_cells if c["support"] != "not_applicable"]
    swa_na = [c for c in swa_cells if c["support"] == "not_applicable"]
    assert len(swa_run) > 0 and len(swa_run) + len(swa_na) == len(swa_cells)
    assert len({c["cell_id"] for c in swa_cells}) == len(swa_cells)
    assert {c["baseline"] for c in swa_run if c["mode"] == "F_training"} == {"cudnn_swa"}
    assert {c["baseline"] for c in swa_run if c["mode"] in ("B", "F+B")} == {"flex_swa"}
    assert {c["baseline"] for c in swa_run if c["mode"] == "F_inference" and c["phase"] == "prefill"} == {"flashinfer_swa_prefill"}
    assert {c["baseline"] for c in swa_run if c["mode"] == "F_inference" and c["phase"] == "decode"} == {"flashinfer_swa_decode"}

    g4_route_cells = campaign.select_cells(g4_by["gemma4_moe_route"])
    g4_route_run = [c for c in g4_route_cells if c["support"] != "not_applicable"]
    g4_route_na = [c for c in g4_route_cells if c["support"] == "not_applicable"]
    assert len(g4_route_run) > 0 and len(g4_route_run) + len(g4_route_na) == len(g4_route_cells)
    assert len({c["cell_id"] for c in g4_route_cells}) == len(g4_route_cells)
    assert {c["baseline"] for c in g4_route_run if c["instance"] == "projection"} == {"torch_gemma4_route"}
    assert {c["baseline"] for c in g4_route_run if c["instance"] == "topk"} == {"quack_topk"}

    q35_cfg = campaign.load_config(BENCH_DIR / "campaigns" / "qwen35.toml", tier="fast")
    q35_by = {f["name"]: f for f in q35_cfg["families"]}
    q35_route = q35_by["qwen35_moe_route"]
    assert q35_route["candidate_env"] == q35_route["baseline_env"] == "golden"
    assert q35_route["baseline"] == "quack_topk" and q35_route["baselines"] == ["quack_topk"]
    q35_route_cells = campaign.select_cells(q35_route)
    q35_route_run = [c for c in q35_route_cells if c["support"] != "not_applicable"]
    q35_route_na = [c for c in q35_route_cells if c["support"] == "not_applicable"]
    assert len(q35_route_run) > 0 and len(q35_route_na) > 0
    assert len(q35_route_run) + len(q35_route_na) == len(q35_route_cells)
    assert len({c["cell_id"] for c in q35_route_cells}) == len(q35_route_cells)
    assert {c["baseline"] for c in q35_route_run} == {"quack_topk"}

    q38_cfg = campaign.load_config(BENCH_DIR / "campaigns" / "qwen38.toml", tier="fast")
    q38_by = {f["name"]: f for f in q38_cfg["families"]}
    q38_gr = q38_by["qwen38_gated_residual"]
    assert q38_gr["candidate_env"] == q38_gr["baseline_env"] == "golden"
    assert q38_gr["baseline"] == "quack_hc_norm"
    q38_gr_cells = campaign.select_cells(q38_gr)
    q38_gr_run = [c for c in q38_gr_cells if c["support"] != "not_applicable"]
    q38_gr_na = [c for c in q38_gr_cells if c["support"] == "not_applicable"]
    assert len(q38_gr_run) > 0 and len(q38_gr_run) + len(q38_gr_na) == len(q38_gr_cells)
    assert len({c["cell_id"] for c in q38_gr_cells}) == len(q38_gr_cells)
    assert {c["baseline"] for c in q38_gr_run if c["instance"] == "hc_norm"} == {"quack_hc_norm"}
    assert {c["baseline"] for c in q38_gr_run if c["instance"] != "hc_norm"} == {"pytorch_gr"}

    q38_route = q38_by["qwen38_moe_route"]
    assert q38_route["candidate_env"] == q38_route["baseline_env"] == "vllm"
    assert q38_route["baseline"] == "vllm_route" and q38_route["baselines"] == ["vllm_route"]
    q38_route_cells = campaign.select_cells(q38_route)
    q38_route_run = [c for c in q38_route_cells if c["support"] != "not_applicable"]
    q38_route_na = [c for c in q38_route_cells if c["support"] == "not_applicable"]
    assert len(q38_route_run) > 0 and len(q38_route_run) + len(q38_route_na) == len(q38_route_cells)
    assert len({c["cell_id"] for c in q38_route_cells}) == len(q38_route_cells)
    assert {c["baseline"] for c in q38_route_run} == {"vllm_route"}

    # 4. Manifest generation + strict validate_manifest succeed for every new baseline offline.
    site, _ = stub_full_site_and_fla(tmp_path, monkeypatch)
    for fam, mod, bls in (
        ("sliding_attention", "gemma4", None),
        ("moe_route", "gemma4", None),
        ("moe_route", "qwen35", ("quack_topk",)),
        ("gated_residual", "qwen38", None),
        ("moe_route", "qwen38", ("vllm_route",)),
    ):
        idx = manifests.generate(
            fam, mod, tmp_path / f"m_{fam}_{mod}",
            python="/tmp/kbench/golden/bin/python", site=site, artifact_dir="/tmp/art",
            revision="deadbeef", controls=True, tier="fast", baselines=bls,
        )
        assert idx, (fam, mod)
