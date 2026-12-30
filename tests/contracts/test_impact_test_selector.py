# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU contract tests for ``tools/impact_test_selector.py``."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

from tools.impact_test_selector import MODEL_FAMILIES, analyze_impact, format_text_report

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.contract
def test_impact_vit_fa4_selects_exact_deepseek_v41_and_inkling2() -> None:
    """Editing kernels/common/vit_fa4.py selects exact {deepseek_v41, inkling2} with zero hub leak."""
    report = analyze_impact(REPO_ROOT, ["src/invariant_kernel/kernels/common/vit_fa4.py"])
    assert report.requires_gpu_regression is True
    assert report.status == "GPU_REGRESSION_REQUIRED"
    assert report.touched_kernels is True
    assert set(report.affected_models) == {"deepseek_v41", "inkling2"}

    kernel_gpu_tests = set(report.layer1_gpu_tests.get("kernels", ()))
    assert "tests/kernels/test_inkling2_vision.py" in kernel_gpu_tests
    assert "tests/kernels/test_deepseek_v41_mhc_engram_vision.py" in kernel_gpu_tests
    assert set(report.layer2_campaigns) == {
        "tools/kernel_benchmark/campaigns/deepseek_v41.toml",
        "tools/kernel_benchmark/campaigns/inkling2.toml",
    }
    assert any('pytest -m "gpu and not full and not e2e"' in c for c in report.commands["layer1_gpu_pytest"])


@pytest.mark.contract
def test_impact_fa4_producer_selects_exact_gemma4_and_qwen35() -> None:
    """Editing kernels/common/fa4/producer.py selects exact {gemma4, qwen35} without cross-model leaks."""
    report = analyze_impact(REPO_ROOT, ["src/invariant_kernel/kernels/common/fa4/producer.py"])
    assert report.requires_gpu_regression is True
    assert report.touched_kernels is True
    assert set(report.affected_models) == {"gemma4", "qwen35"}
    assert set(report.layer2_campaigns) == {
        "tools/kernel_benchmark/campaigns/gemma4.toml",
        "tools/kernel_benchmark/campaigns/qwen35.toml",
    }


@pytest.mark.contract
def test_impact_vllm_symm_p2p_selects_exact_symm_p2p_models() -> None:
    """Editing integrations/vllm/symm_p2p.py selects exact vLLM SymmP2P consumers (no gemma4/qwen35 leak)."""
    report = analyze_impact(REPO_ROOT, ["src/invariant_kernel/integrations/vllm/symm_p2p.py"])
    assert report.requires_gpu_regression is True
    assert report.status == "GPU_REGRESSION_REQUIRED"
    assert report.touched_integrations is True
    assert report.touched_vllm is True
    # Direct importers: deepseek_v41, glm5, inkling2 (ModelTPCommState) + qwen3_8 (SymmP2PAllReduce).
    assert set(report.affected_models) == {"deepseek_v41", "glm5", "inkling2", "qwen38"}
    assert set(report.layer3_vllm_models) == {"deepseek_v41", "glm5", "inkling2", "qwen38"}
    vllm_gpu_tests = set(report.layer1_gpu_tests.get("vllm", ()))
    assert "tests/vllm/test_deepseek_v41_vllm_invariant.py" in vllm_gpu_tests
    assert "tests/vllm/test_glm5_vllm_invariant.py" in vllm_gpu_tests


@pytest.mark.contract
def test_impact_sm100_linear_core_selects_all_seven_models() -> None:
    """Editing kernels/common/linear/sm100_core.py reaches all 7 supported model families."""
    report = analyze_impact(REPO_ROOT, ["src/invariant_kernel/kernels/common/linear/sm100_core.py"])
    assert report.requires_gpu_regression is True
    assert set(report.affected_models) == set(MODEL_FAMILIES)


@pytest.mark.contract
def test_impact_subpackage_init_barrels_propagate_gdn_and_qwen38_qwen4() -> None:
    """Single-family subpackage __init__.py barrels must propagate reverse imports normally."""
    gdn_report = analyze_impact(REPO_ROOT, ["src/invariant_kernel/kernels/gdn/cute_bwd/fused_bwd.py"])
    assert gdn_report.requires_gpu_regression is True
    assert set(gdn_report.affected_models) == {"qwen35", "qwen38", "qwen4"}
    assert sum(len(v) for v in gdn_report.layer1_gpu_tests.values()) >= 20

    qsa_report = analyze_impact(REPO_ROOT, ["src/invariant_kernel/kernels/qwen38/qsa/backward/_bridge.py"])
    assert qsa_report.requires_gpu_regression is True
    assert set(qsa_report.affected_models) == {"qwen38", "qwen4"}
    assert "tools/kernel_benchmark/campaigns/qwen4_35b.toml" in qsa_report.layer2_campaigns
    assert sum(len(v) for v in qsa_report.layer1_gpu_tests.values()) >= 10


@pytest.mark.contract
def test_impact_public_facades_and_direct_hub_edits_require_gpu_regression() -> None:
    """Public facades (ops/, vllm.py) and direct hub edits (plugin.py, gate1.py) require GPU regression."""
    if (REPO_ROOT / "src" / "invariant_kernel" / "ops" / "gemma4.py").is_file():
        ops_g4 = analyze_impact(REPO_ROOT, ["src/invariant_kernel/ops/gemma4.py"])
        assert ops_g4.requires_gpu_regression is True
        assert ops_g4.status == "GPU_REGRESSION_REQUIRED"
        assert "gemma4" in ops_g4.affected_models
        assert "tools/kernel_benchmark/campaigns/gemma4.toml" in ops_g4.layer2_campaigns

    if (REPO_ROOT / "src" / "invariant_kernel" / "vllm.py").is_file():
        vllm_facade = analyze_impact(REPO_ROOT, ["src/invariant_kernel/vllm.py"])
        assert vllm_facade.requires_gpu_regression is True
        assert vllm_facade.touched_vllm is True
        assert set(vllm_facade.affected_models) == set(MODEL_FAMILIES)
        assert len(vllm_facade.layer1_gpu_tests.get("vllm", ())) >= 5

    plugin_report = analyze_impact(REPO_ROOT, ["src/invariant_kernel/integrations/vllm/plugin.py"])
    assert plugin_report.requires_gpu_regression is True
    assert set(plugin_report.affected_models) == set(MODEL_FAMILIES)
    assert len(plugin_report.layer1_gpu_tests.get("vllm", ())) >= 5

    gate1_report = analyze_impact(REPO_ROOT, ["src/invariant_kernel/integrations/verl/gate1.py"])
    assert gate1_report.requires_gpu_regression is True
    assert set(gate1_report.affected_models) == set(MODEL_FAMILIES)
    assert len(gate1_report.layer4_rl_recipes) >= 20


@pytest.mark.contract
def test_impact_rl_model_config_selects_verl_tests_and_recipes() -> None:
    """Editing configs/rl/models/deepseek_v41.yaml selects verl tests and deepseek_v41 RL recipes."""
    report = analyze_impact(REPO_ROOT, ["configs/rl/models/deepseek_v41.yaml"])
    assert report.touched_rl is True
    assert report.affected_models == ("deepseek_v41",)
    all_verl = set(report.layer1_gpu_tests.get("verl", ())) | set(report.cpu_impacted_tests.get("verl", ()))
    assert "tests/verl/test_rl_entry_and_configs.py" in all_verl
    assert "tests/verl/test_deepseek_v41_cross_stack_0ulp.py" in set(report.layer1_gpu_tests.get("verl", ()))
    assert any("deepseek_v41" in r for r in report.layer4_rl_recipes)
    assert report.requires_gpu_regression is True


@pytest.mark.contract
def test_impact_docs_only_requires_no_gpu_regression() -> None:
    """Docs-only changes report CPU_ONLY_SUFFICIENT with requires_gpu_regression=False."""
    report = analyze_impact(
        REPO_ROOT,
        ["docs/testing.md", "tools/README.md", "./.github/CODEOWNERS", ".gitignore"],
    )
    assert ".github/CODEOWNERS" in report.changed_files
    assert ".gitignore" in report.changed_files
    assert report.requires_gpu_regression is False
    assert report.status == "CPU_ONLY_SUFFICIENT"
    assert report.layer1_gpu_tests == {}
    assert report.layer2_campaigns == ()
    assert report.layer3_vllm_models == ()
    assert report.layer3_sft_models == ()
    assert report.layer4_rl_recipes == ()
    assert "CPU_ONLY_SUFFICIENT" in format_text_report(report, commands_only=True)


@pytest.mark.contract
def test_impact_cli_standalone_json_without_tests_pythonpath() -> None:
    """CLI runs standalone without PYTHONPATH=tests and emits valid JSON schema."""
    has_parent = (
        subprocess.run(
            ["git", "rev-parse", "--verify", "HEAD~1"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        ).returncode
        == 0
    )
    base_ref = "HEAD~1" if has_parent else "HEAD"
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "tools" / "impact_test_selector.py"),
            "--base",
            base_ref,
            "--head",
            "HEAD",
            "--json",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["status"] in ("GPU_REGRESSION_REQUIRED", "CPU_ONLY_SUFFICIENT")
    assert isinstance(payload["requires_gpu_regression"], bool)
    assert isinstance(payload["commands"], dict)

    all_proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "tools" / "impact_test_selector.py"),
            "--all-models",
            "--json",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert all_proc.returncode == 0, all_proc.stderr
    all_payload = json.loads(all_proc.stdout)
    assert all_payload["status"] == "GPU_REGRESSION_REQUIRED"
    assert all_payload["requires_gpu_regression"] is True
    assert set(all_payload["affected_models"]) == set(MODEL_FAMILIES)


@pytest.mark.contract
def test_p2_7_impact_selector_all_models_uses_exact_arms_32g_topology_and_real_rl_smoke() -> None:
    """P2-7 anti-regression: Layer 3 respects model arm/topology and Layer 4 separates validate vs launch smoke."""
    from tools import impact_test_selector as its
    from tools import run_release_qualification as rr

    report = its.analyze_all_models(REPO_ROOT)

    # 1. _MODEL_STANDALONE_SPECS stays 1:1 in sync with RELEASE_MODELS.
    for spec in rr.RELEASE_MODELS:
        fam_key = spec.impact_family
        st = its._MODEL_STANDALONE_SPECS[fam_key]
        assert st["vllm_arm"] == spec.vllm_arm
        assert st["vllm_tp"] == spec.vllm_tp
        assert st["sft_nnodes"] == spec.sft_nnodes
        assert st["sft_nproc_per_node"] == spec.sft_nproc_per_node
        assert st["sft_arm"] == spec.sft_arm
        assert st["sft_fsdp_cpu_offload"] == spec.sft_fsdp_cpu_offload
        assert st["rl_recipe"] == spec.rl_recipe
        assert st["rl_arm"] == spec.rl_arm
        assert st["rl_steps"] == spec.rl_steps

    # 2. Layer 3 commands: deepseek_v41/glm5/inkling2 never request --arm both and use 4-node 32G SFT.
    l3_cmds = report.commands["layer3_standalone"]
    dsv_vllm = [c for c in l3_cmds if "bench_vllm_standalone.py" in c and "--model-profile deepseek_v41" in c]
    assert len(dsv_vllm) == 1
    assert "--arm invariant_fp8" in dsv_vllm[0]
    assert "--arm both" not in dsv_vllm[0]
    assert "--tp 8" in dsv_vllm[0]

    for giant_prof in ("deepseek_v41", "inkling2", "glm5"):
        sft_cmds = [
            c
            for c in l3_cmds
            if "bench_veomni_train_standalone.py" in c and f"--model-profile {giant_prof}" in c
        ]
        assert len(sft_cmds) == 1
        assert "--nnodes=4" in sft_cmds[0]
        assert "--nnodes 4" in sft_cmds[0]
        assert "--fsdp-cpu-offload" in sft_cmds[0]
        assert "--include-optimizer-step" in sft_cmds[0]

    # 3. Layer 4 separates config validation (layer4_rl_validate) from actual training launch smoke (layer4_rl_smoke).
    assert "layer4_rl_validate" in report.commands
    assert "layer4_rl_smoke" in report.commands
    assert all("entry.rl.main validate" in c for c in report.commands["layer4_rl_validate"])
    assert len(report.commands["layer4_rl_smoke"]) == 7
    assert all("entry.rl.main launch" in c for c in report.commands["layer4_rl_smoke"])
    assert all("entry.rl.main validate" not in c for c in report.commands["layer4_rl_smoke"])


@pytest.mark.contract
def test_impact_selector_multi_arch_target_backends_guards_and_gb300_4gpu_topology(
    tmp_path: Path,
) -> None:
    """Multi-arch triggers isolate sm90 vs Blackwell, avoid string-literal false positives, and scale 4-GPU/node."""
    from tools import impact_test_selector as its

    # 1. AST-based GPU marker/guard detector catches real decorators/calls and ignores string literals.
    assert its._inspect_test_gpu_flags("import pytest\n@pytest.mark.sm103\ndef test_x(): pass\n") == (True, False)
    assert its._inspect_test_gpu_flags("def test_x(): require_supported_gpu()\n") == (False, True)
    assert its._inspect_test_gpu_flags('def test_x(): s = "@pytest.mark.sm90 require_sm103()"\n') == (False, False)

    # Pure-CPU contract files mentioning GPU markers in strings must never trigger GPU regression.
    for cpu_contract in (
        "tests/contracts/test_arch_support_contracts.py",
        "tests/contracts/test_impact_test_selector.py",
        "tests/contracts/test_sm103_base_contracts.py",
    ):
        rep_cpu = analyze_impact(REPO_ROOT, [cpu_contract])
        assert rep_cpu.requires_gpu_regression is False, cpu_contract
        assert rep_cpu.layer1_gpu_tests == {}, cpu_contract

    # 2. Target backend inference: narrowed by active MODEL_SUPPORT_MATRIX (no phantom sm90 in PR-1),
    # while explicit sm90 paths still trigger ('sm90',) for Hopper bringup.
    bw_report = analyze_impact(REPO_ROOT, ["src/invariant_kernel/kernels/common/moe/sm100_ep_ce.py"])
    assert bw_report.target_backends == ("sm100", "sm103")

    assert its.infer_target_backends(
        ["src/invariant_kernel/kernels/common/moe/sm90_ep_all2all.py"],
        requires_gpu_regression=True,
    ) == ("sm90",)

    shared_report = analyze_impact(REPO_ROOT, ["src/invariant_kernel/kernels/common/arch.py"])
    assert shared_report.target_backends == ("sm100", "sm103")

    docs_report = analyze_impact(REPO_ROOT, ["docs/testing.md"])
    assert docs_report.target_backends == ()

    # 3. Tools & _shared helpers trigger GPU regression surgically (no silent CPU_ONLY_SUFFICIENT).
    precomp_report = analyze_impact(REPO_ROOT, ["tools/precompile_kernels.py"])
    assert precomp_report.requires_gpu_regression is True
    assert "layer2_precompile" in precomp_report.commands

    kb_report = analyze_impact(REPO_ROOT, ["tools/kernel_benchmark/deepseek_v41_head.py"])
    assert kb_report.requires_gpu_regression is True
    assert kb_report.affected_models == ("deepseek_v41",)
    assert kb_report.layer2_campaigns == ("tools/kernel_benchmark/campaigns/deepseek_v41.toml",)

    shared_refs_report = analyze_impact(REPO_ROOT, ["tests/_shared/refs.py"])
    assert shared_refs_report.requires_gpu_regression is True
    assert len(shared_refs_report.layer1_gpu_tests.get("kernels", ())) >= 3

    # 4. Private `_sm90_<op>.py` dynamic backend & `sm100_*.py` with SM90 branches both route cleanly.
    for sub in ("src/invariant_kernel/kernels/common/demo", "src/invariant_kernel/kernels/qwen35", "tests/kernels"):
        (tmp_path / sub).mkdir(parents=True)
    (tmp_path / "src/invariant_kernel/__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "src/invariant_kernel/kernels/common/demo/__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "src/invariant_kernel/kernels/common/demo/p2p.py").write_text(
        "from invariant_kernel.kernels.common.arch import resolve_backend\ndef run(): return resolve_backend(__package__, 'p2p')\n",
        encoding="utf-8",
    )
    (tmp_path / "src/invariant_kernel/kernels/common/demo/_sm90_p2p.py").write_text("def run(): return 90\n", encoding="utf-8")
    (tmp_path / "src/invariant_kernel/kernels/common/demo/sm100_shared.py").write_text(
        "def run():\n    if is_sm90():\n        return 90\n    return 100\n", encoding="utf-8"
    )
    (tmp_path / "src/invariant_kernel/kernels/qwen35/blk.py").write_text(
        "from invariant_kernel.kernels.common.demo import p2p\n", encoding="utf-8"
    )
    (tmp_path / "tests/kernels/test_qwen35_p2p.py").write_text(
        "import pytest\nfrom invariant_kernel.kernels.qwen35 import blk\n@pytest.mark.sm90\ndef test_p2p(): assert blk\n",
        encoding="utf-8",
    )
    priv_rep = analyze_impact(tmp_path, ["src/invariant_kernel/kernels/common/demo/_sm90_p2p.py"])
    assert "invariant_kernel.kernels.common.demo.p2p" in priv_rep.reachable_src_modules
    assert priv_rep.affected_models == ("qwen35",)
    assert priv_rep.target_backends == ("sm90",)
    assert its.infer_target_backends(
        ["src/invariant_kernel/kernels/common/demo/sm100_shared.py"],
        requires_gpu_regression=True,
        repo_root=tmp_path,
    ) == ("sm100", "sm103", "sm90")

    # 5. GB300 NVL72 (--gpus-per-node 4) converts 1x8 SFT to 2x4 and 4x8 to 8x4.
    gb300_all = its.analyze_all_models(REPO_ROOT, gpus_per_node=4)
    assert gb300_all.target_backends == ("sm100", "sm103")
    l3_gb300 = gb300_all.commands["layer3_standalone"]
    q35_sft = [c for c in l3_gb300 if "bench_veomni_train_standalone.py" in c and "--model-profile qwen35" in c]
    assert len(q35_sft) == 1
    assert "--nnodes=2 --nproc_per_node=4" in q35_sft[0]
    assert "--nnodes 2" in q35_sft[0]

    dsv_sft = [c for c in l3_gb300 if "bench_veomni_train_standalone.py" in c and "--model-profile deepseek_v41" in c]
    assert len(dsv_sft) == 1
    assert "--nnodes=8 --nproc_per_node=4" in dsv_sft[0]
    assert "--nnodes 8" in dsv_sft[0]
