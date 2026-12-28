# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""CPU unit & calibration validation tests for ``tools/proofline/fsdp_offload_roofline.py``."""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys

import pytest

from tools.proofline.fsdp_offload_roofline import (
    ACTIVE_PLANNING_OFFLOAD_MODES,
    FAST_OPT_VALIDATION_POINTS,
    HARDWARE_PRESETS,
    MODEL_PRESETS,
    OFFLOAD_MODES,
    PINNED_NON_POW2_ROUNDING_FACTOR,
    VALIDATION_POINTS,
    HardwareProfile,
    ModelProfile,
    _expected_active_weight_params,
    calibrate_from_shallow_sft,
    calibrate_from_shallow_sft_json,
    evaluate_training_plan_candidate,
    flops_per_token,
    format_inference_plan_markdown,
    format_training_plan_markdown,
    format_validation_table,
    is_legal_training_topology,
    main,
    plan_inference_configs,
    plan_training_configs,
    predict_sft_step,
    run_validation,
    sweep_configs,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "tools" / "proofline" / "fsdp_offload_roofline.py"
REAL_GLM5_CONFIG_PATH = Path("./models/GLM-5.3-BF16/config.json")


class TestGlm5CalibrationAndFlops:
    def test_exact_flops_per_token_glm5_744b(self) -> None:
        glm5 = MODEL_PRESETS["glm5_744b"]
        gflops_2048 = flops_per_token(glm5, 2048) / 1.0e9
        gflops_17182 = flops_per_token(glm5, 17182) / 1.0e9
        assert gflops_2048 == pytest.approx(262.5885, rel=1e-4)
        assert gflops_17182 == pytest.approx(277.7219, rel=1e-4)
        # Verify exact agreement with VeRL FlopsCounter helper in integrations/veomni/glm5.py.
        from types import SimpleNamespace

        from invariant_kernel.integrations.veomni.glm5 import _estimate_glm5_flops

        cfg_ns = SimpleNamespace(
            hidden_size=6144,
            vocab_size=154880,
            num_hidden_layers=78,
            num_attention_heads=64,
            intermediate_size=12288,
            moe_intermediate_size=2048,
            n_routed_experts=256,
            n_shared_experts=1,
            num_experts_per_tok=8,
            first_k_dense_replace=3,
            q_lora_rank=2048,
            kv_lora_rank=512,
            qk_nope_head_dim=192,
            qk_rope_head_dim=64,
            v_head_dim=256,
            index_topk=2048,
            index_n_heads=32,
            index_head_dim=128,
            indexer_types=["full"] * 21 + ["shared"] * 57,
        )
        for seq_len in (2048, 3805, 17182):
            verl_gflops_per_tok = (
                _estimate_glm5_flops(cfg_ns, seq_len, [seq_len], delta_time=1.0)
                * 1e3
                / float(seq_len)
            )
            assert flops_per_token(glm5, seq_len) / 1.0e9 == pytest.approx(
                verl_gflops_per_tok, rel=1e-12
            )

    def test_five_measured_744b_validation_points_within_tolerance(self) -> None:
        report = run_validation()
        assert len(report["points"]) == 5
        assert len(VALIDATION_POINTS) == 5
        summary = report["summary"]
        assert summary["passed"] is True
        assert summary["max_steady_state_rel_err_pct"] < 3.0
        assert summary["max_rl_v1_v2_rel_err_pct"] < 2.0
        assert summary["max_run_v3_s1_rel_err_pct"] < 12.0
        assert summary["max_hbm_alloc_err_gib"] < 6.0
        assert summary["max_hbm_alloc_err_gib"] < 5.0

        by_label = {row["label"]: row for row in report["points"]}
        for label in ("Run v3 s2", "Run v3 s3"):
            assert abs(by_label[label]["time_err_pct"]) < 3.0
        for label in ("RL v1 s1", "RL v2 s1"):
            assert abs(by_label[label]["time_err_pct"]) < 2.0
        assert abs(by_label["Run v3 s1"]["time_err_pct"]) < 12.0
        for row in report["points"]:
            assert abs(row["hbm_alloc_err_gib"]) < 6.0

        table = format_validation_table(report)
        assert "PASS" in table
        assert "RL v2 s1" in table
        assert "RL v3 s2 (fast_opt)" in table
        assert len(FAST_OPT_VALIDATION_POINTS) == 3
        assert len(report["fast_opt_points"]) == 3
        assert summary["max_fast_opt_rel_err_pct"] < 3.0
        for row in report["fast_opt_points"]:
            assert abs(row["time_err_pct"]) < 3.0


class TestNonObviousRooflinePhysics:
    def test_raising_t_mb_cap_without_reducing_k_gives_zero_speedup(self) -> None:
        """Assertion (a): raising t_mb_cap 69632 -> 100000 on T_mini=138K keeps K=2 (0% speedup)."""
        glm5 = MODEL_PRESETS["glm5_744b"]
        b200 = HARDWARE_PRESETS["b200_8gpu_node"]
        t_gpu = 276_000  # m_mini=2 -> T_mini = 138,000

        pred_69k = predict_sft_step(
            model=glm5,
            hw=b200,
            n_gpus=32,
            t_gpu=t_gpu,
            m_mini=2,
            t_mb_cap=69_632,
            seq_len=17_182,
            offload_mode="fsdp_offload_stock",
        )
        pred_100k = predict_sft_step(
            model=glm5,
            hw=b200,
            n_gpus=32,
            t_gpu=t_gpu,
            m_mini=2,
            t_mb_cap=100_000,
            seq_len=17_182,
            offload_mode="fsdp_offload_stock",
        )
        assert pred_69k.k_mb == 2
        assert pred_100k.k_mb == 2
        assert pred_69k.t_total == pytest.approx(pred_100k.t_total, rel=0.0, abs=1e-12)
        assert pred_69k.t_mb == pytest.approx(pred_100k.t_mb, rel=0.0, abs=1e-12)

    def test_m1_k4_vs_m2_k2_sign_flip_between_stock_and_fast_opt(self) -> None:
        """Assertion (b): M=1,K=4 is strictly SLOWER than M=2,K=2 under stock, FASTER under fast_opt."""
        glm5 = MODEL_PRESETS["glm5_744b"]
        b200 = HARDWARE_PRESETS["b200_8gpu_node"]
        t_gpu = 276_000  # Both (M=1, K=4) and (M=2, K=2) run 4 micro-batches of 69,000 tokens.

        stock_m1_k4 = predict_sft_step(
            model=glm5,
            hw=b200,
            n_gpus=32,
            t_gpu=t_gpu,
            m_mini=1,
            t_mb_cap=69_632,
            seq_len=17_182,
            offload_mode="fsdp_offload_stock",
        )
        stock_m2_k2 = predict_sft_step(
            model=glm5,
            hw=b200,
            n_gpus=32,
            t_gpu=t_gpu,
            m_mini=2,
            t_mb_cap=69_632,
            seq_len=17_182,
            offload_mode="fsdp_offload_stock",
        )
        assert (stock_m1_k4.m_mini, stock_m1_k4.k_mb) == (1, 4)
        assert (stock_m2_k2.m_mini, stock_m2_k2.k_mb) == (2, 2)
        assert stock_m1_k4.t_total > stock_m2_k2.t_total

        fast_m1_k4 = predict_sft_step(
            model=glm5,
            hw=b200,
            n_gpus=32,
            t_gpu=t_gpu,
            m_mini=1,
            t_mb_cap=69_632,
            seq_len=17_182,
            offload_mode="fsdp_offload_fast_opt",
        )
        fast_m2_k2 = predict_sft_step(
            model=glm5,
            hw=b200,
            n_gpus=32,
            t_gpu=t_gpu,
            m_mini=2,
            t_mb_cap=69_632,
            seq_len=17_182,
            offload_mode="fsdp_offload_fast_opt",
        )
        assert (fast_m1_k4.m_mini, fast_m1_k4.k_mb) == (1, 4)
        assert (fast_m2_k2.m_mini, fast_m2_k2.k_mb) == (2, 2)
        assert fast_m1_k4.t_total < fast_m2_k2.t_total

    def test_swap_adamw_fits_on_64_gpus_and_ooms_on_32_gpus(self) -> None:
        """Assertion (c): 64-GPU swap_adamw fits (86.6 GiB static), 32-GPU swap_adamw OOMs (173.2 GiB)."""
        glm5 = MODEL_PRESETS["glm5_744b"]
        b200 = HARDWARE_PRESETS["b200_8gpu_node"]

        pred_32g = predict_sft_step(
            model=glm5,
            hw=b200,
            n_gpus=32,
            t_gpu=30_434,
            m_mini=1,
            t_mb_cap=32_768,
            seq_len=3_805,
            offload_mode="swap_adamw",
        )
        assert pred_32g.static_hbm_gib == pytest.approx(173.226, abs=0.2)
        assert pred_32g.hbm_fits is False
        assert pred_32g.t_mb_max_hbm == 0

        pred_64g = predict_sft_step(
            model=glm5,
            hw=b200,
            n_gpus=64,
            t_gpu=30_434,
            m_mini=1,
            t_mb_cap=32_768,
            seq_len=3_805,
            offload_mode="swap_adamw",
        )
        assert pred_64g.static_hbm_gib == pytest.approx(86.613, abs=0.2)
        assert pred_64g.hbm_fits is True
        assert pred_64g.t_mb_max_hbm > 30_434

    def test_non_pow2_hidden_pinned_rounding_warning_and_overhead(self) -> None:
        b200 = HARDWARE_PRESETS["b200_8gpu_node"]
        glm5 = MODEL_PRESETS["glm5_744b"]
        q35 = MODEL_PRESETS["qwen35_35b"]

        assert glm5.non_pow2_hidden is True  # 6144 = 3 * 2048
        assert q35.non_pow2_hidden is False  # 2048 = 2^11

        pred_glm5 = predict_sft_step(
            model=glm5,
            hw=b200,
            n_gpus=32,
            t_gpu=30_434,
            m_mini=1,
            t_mb_cap=32_768,
            seq_len=3_805,
            offload_mode="fsdp_offload_stock",
        )
        expected_overhead = 8.0 * (pred_glm5.master_gib + pred_glm5.grad_gib) * (
            PINNED_NON_POW2_ROUNDING_FACTOR - 1.0
        )
        assert pred_glm5.pinned_rounding_overhead_gib_per_node == pytest.approx(
            expected_overhead, rel=1e-6
        )
        assert any("4/3x" in w for w in pred_glm5.warnings)

        pred_q35 = predict_sft_step(
            model=q35,
            hw=b200,
            n_gpus=8,
            t_gpu=32_768,
            m_mini=1,
            t_mb_cap=32_768,
            seq_len=4_096,
            offload_mode="fsdp_offload_stock",
        )
        assert pred_q35.pinned_rounding_overhead_gib_per_node == 0.0
        assert not any("4/3x" in w for w in pred_q35.warnings)


class TestModelPresetsAndHfConfigParsing:
    def test_all_five_model_presets_and_four_hw_presets_produce_finite_positive_outputs(
        self,
    ) -> None:
        expected_models = {
            "glm5_744b",
            "qwen35_35b",
            "qwen35_122b",
            "qwen38_flash_next",
            "qwen4_35b",
            "gemma4_26b",
            "deepseek_v41",
            "deepseek_v41_tierb_6l",
        }
        assert set(MODEL_PRESETS.keys()) == expected_models
        expected_hws = {
            "b200_8gpu_node",
            "h100_8gpu_node",
            "h200_8gpu_node",
            "gb200_4gpu_node",
        }
        assert set(HARDWARE_PRESETS.keys()) == expected_hws

        for model_name, model in MODEL_PRESETS.items():
            for hw_name, hw in HARDWARE_PRESETS.items():
                n_gpus = 32 if model_name in {"glm5_744b", "deepseek_v41"} else 8
                pred = predict_sft_step(
                    model=model,
                    hw=hw,
                    n_gpus=n_gpus,
                    t_gpu=32_768,
                    m_mini=1,
                    t_mb_cap=32_768,
                    seq_len=4_096,
                    offload_mode="fsdp_offload_stock",
                )
                for val in (
                    pred.flops_per_tok,
                    pred.t_gpu_fb,
                    pred.t_cpu_opt,
                    pred.t_total,
                    pred.mfu_pct,
                    pred.tok_per_s_per_gpu,
                    pred.peak_alloc_gib,
                    pred.peak_resv_gib,
                    pred.host_ram_est_gib_per_node,
                ):
                    assert math.isfinite(val) and val > 0.0, f"{model_name}@{hw_name} bad {val}"
                assert pred.t_mb_pcie_inflection > 0
                assert pred.t_opt_50pct_inflection > 0
                assert pred.t_mb_max_hbm > 0

    def test_from_hf_config_all_architectures_and_real_glm5_if_present(self) -> None:
        # 1. glm_moe_dsa (synthetic + real ./models/GLM-5.3-BF16/config.json if present).
        synth_glm5_cfg = {
            "architectures": ["GlmMoeDsaForCausalLM"],
            "model_type": "glm_moe_dsa",
            "hidden_size": 6144,
            "vocab_size": 154880,
            "num_hidden_layers": 78,
            "num_attention_heads": 64,
            "intermediate_size": 12288,
            "moe_intermediate_size": 2048,
            "n_routed_experts": 256,
            "n_shared_experts": 1,
            "num_experts_per_tok": 8,
            "first_k_dense_replace": 3,
            "q_lora_rank": 2048,
            "kv_lora_rank": 512,
            "qk_nope_head_dim": 192,
            "qk_rope_head_dim": 64,
            "v_head_dim": 256,
            "index_topk": 2048,
            "index_n_heads": 32,
            "index_head_dim": 128,
            "indexer_types": ["full"] * 21 + ["shared"] * 57,
        }
        p_glm5 = ModelProfile.from_hf_config(synth_glm5_cfg)
        assert p_glm5.active_trainable_params == 41_052_536_832.0
        assert p_glm5.active_fwd_only_params == 196_804_608.0
        assert p_glm5.indexer_full_layers == 21
        assert p_glm5.non_pow2_hidden is True
        assert 740e9 < p_glm5.total_params < 746e9
        assert flops_per_token(p_glm5, 17182) / 1.0e9 == pytest.approx(277.7219, rel=1e-4)

        if REAL_GLM5_CONFIG_PATH.is_file():
            p_real = ModelProfile.from_config_json(REAL_GLM5_CONFIG_PATH)
            assert p_real.active_trainable_params == 41_052_536_832.0
            assert p_real.active_fwd_only_params == 196_804_608.0
            assert p_real.indexer_full_layers == 21
            assert p_real.sparse_topk == 2048
            assert p_real.non_pow2_hidden is True
            assert flops_per_token(p_real, 2048) / 1.0e9 == pytest.approx(262.5885, rel=1e-4)
            assert flops_per_token(p_real, 17182) / 1.0e9 == pytest.approx(277.7219, rel=1e-4)

        # 2. deepseek_v3 (MLA without DSA indexer)
        ds_cfg = {
            "model_type": "deepseek_v3",
            "hidden_size": 7168,
            "vocab_size": 129280,
            "num_hidden_layers": 61,
            "num_attention_heads": 128,
            "intermediate_size": 18432,
            "moe_intermediate_size": 2048,
            "n_routed_experts": 256,
            "n_shared_experts": 1,
            "num_experts_per_tok": 8,
            "first_k_dense_replace": 3,
            "q_lora_rank": 1536,
            "kv_lora_rank": 512,
            "qk_nope_head_dim": 128,
            "qk_rope_head_dim": 64,
            "v_head_dim": 128,
        }
        p_ds = ModelProfile.from_hf_config(ds_cfg)
        assert p_ds.active_fwd_only_params == 0.0
        assert p_ds.indexer_full_layers == 0
        assert p_ds.non_pow2_hidden is True  # 7168 = 7 * 1024
        assert 650e9 < p_ds.total_params < 700e9
        assert 35e9 < p_ds.active_trainable_params < 42e9

        # 3. qwen3_5_moe (nested text_config + hybrid GDN / full_attention)
        q35_cfg = {
            "model_type": "qwen3_5_moe",
            "text_config": {
                "model_type": "qwen3_5_moe_text",
                "hidden_size": 2048,
                "vocab_size": 248320,
                "num_hidden_layers": 40,
                "num_attention_heads": 16,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 32,
                "linear_key_head_dim": 128,
                "linear_value_head_dim": 128,
                "num_experts": 256,
                "num_experts_per_tok": 8,
                "moe_intermediate_size": 512,
                "shared_expert_intermediate_size": 512,
                "layer_types": (["linear_attention"] * 3 + ["full_attention"]) * 10,
            },
        }
        p_q35 = ModelProfile.from_hf_config(q35_cfg)
        assert p_q35.attn_layers == 10
        assert p_q35.non_pow2_hidden is False
        assert 30e9 < p_q35.total_params < 40e9
        assert 2.5e9 < p_q35.active_trainable_params < 4.5e9

        # 4. qwen3_moe
        q3_cfg = {
            "model_type": "qwen3_moe",
            "hidden_size": 2048,
            "vocab_size": 151936,
            "num_hidden_layers": 48,
            "num_attention_heads": 32,
            "num_key_value_heads": 4,
            "head_dim": 128,
            "num_experts": 128,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 768,
        }
        p_q3 = ModelProfile.from_hf_config(q3_cfg)
        assert p_q3.total_params > p_q3.active_trainable_params > 2e9

        # 5. gemma4 (nested text_config + SWA + parallel dense+MoE)
        g4_cfg = {
            "model_type": "gemma4",
            "text_config": {
                "model_type": "gemma4_text",
                "hidden_size": 2816,
                "vocab_size": 262144,
                "num_hidden_layers": 30,
                "num_attention_heads": 16,
                "num_key_value_heads": 8,
                "head_dim": 256,
                "global_head_dim": 512,
                "sliding_window": 1024,
                "intermediate_size": 2112,
                "moe_intermediate_size": 704,
                "num_experts": 128,
                "top_k_experts": 8,
                "enable_moe_block": True,
                "tie_word_embeddings": True,
                "layer_types": (["sliding_attention"] * 5 + ["full_attention"]) * 5,
            },
        }
        p_g4 = ModelProfile.from_hf_config(g4_cfg)
        assert p_g4.attn_layers == 5
        assert p_g4.swa_layers == 25
        assert p_g4.sliding_window == 1024
        assert p_g4.non_pow2_hidden is True
        assert 20e9 < p_g4.total_params < 30e9

        # 6. Generic dense transformer (e.g. Llama-style 8B)
        dense_cfg = {
            "model_type": "llama",
            "hidden_size": 4096,
            "vocab_size": 128256,
            "num_hidden_layers": 32,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "intermediate_size": 14336,
        }
        p_dense = ModelProfile.from_hf_config(dense_cfg)
        assert p_dense.total_params == p_dense.active_trainable_params
        assert p_dense.non_pow2_hidden is False
        assert 7.5e9 < p_dense.total_params < 8.6e9

        # Verify every parsed profile produces a valid finite prediction.
        b200 = HARDWARE_PRESETS["b200_8gpu_node"]
        for profile in (p_glm5, p_ds, p_q35, p_q3, p_g4, p_dense):
            pred = predict_sft_step(
                model=profile,
                hw=b200,
                n_gpus=32,
                t_gpu=32_768,
                m_mini=1,
                t_mb_cap=32_768,
                seq_len=4_096,
                offload_mode="fsdp_offload_stock",
            )
            assert math.isfinite(pred.t_total) and pred.t_total > 0.0
            assert pred.t_mb_pcie_inflection > 0
            assert pred.t_opt_50pct_inflection > 0


class TestCliAndSweep:
    def test_cli_validate_and_sweep_json_exit_zero(self) -> None:
        env = {"PYTHONDONTWRITEBYTECODE": "1", "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": str(REPO_ROOT)}

        # 1. --validate text mode
        proc_val = subprocess.run(
            [sys.executable, str(SCRIPT_PATH), "--validate"],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_val.returncode == 0, proc_val.stderr
        assert "PASS" in proc_val.stdout
        assert "Run v3 s2" in proc_val.stdout
        assert "RL v2 s1" in proc_val.stdout

        # 2. --validate --json via python -m tools.proofline.fsdp_offload_roofline
        proc_val_json = subprocess.run(
            [sys.executable, "-m", "tools.proofline.fsdp_offload_roofline", "--validate", "--json"],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_val_json.returncode == 0, proc_val_json.stderr
        val_payload = json.loads(proc_val_json.stdout)
        assert val_payload["summary"]["passed"] is True
        assert len(val_payload["points"]) == 5

        # 3. --sweep --json
        proc_sweep = subprocess.run(
            [
                sys.executable,
                str(SCRIPT_PATH),
                "--model",
                "glm5_744b",
                "--hw",
                "b200_8gpu_node",
                "--n-gpus",
                "32",
                "--t-gpu",
                "275050",
                "--m-mini",
                "2",
                "--t-mb-cap",
                "69632",
                "--seq-len",
                "17191",
                "--sweep",
                "--sweep-n-gpus",
                "32,64",
                "--scale-t-gpu-with-gpus",
                "--json",
            ],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_sweep.returncode == 0, proc_sweep.stderr
        sweep_payload = json.loads(proc_sweep.stdout)
        assert sweep_payload["model"] == "glm5_744b"
        assert len(sweep_payload["predictions"]) == 2 * len(OFFLOAD_MODES)
        assert len(sweep_payload["recommendations"]) >= 1

    def test_sweep_helper_and_inprocess_main(self, capsys: pytest.CaptureFixture[str]) -> None:
        preds = sweep_configs(
            model=MODEL_PRESETS["qwen35_122b"],
            hw=HARDWARE_PRESETS["h200_8gpu_node"],
            n_gpus_list=[8, 16],
            t_gpu=32_768,
            m_mini=1,
            t_mb_caps=[16_384, 32_768],
            seq_len=4_096,
        )
        assert len(preds) == 2 * 2 * len(OFFLOAD_MODES)
        rc = main(["--model", "gemma4_26b", "--hw", "gb200_4gpu_node", "--n-gpus", "4", "--json"])
        assert rc == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["model_name"] == "gemma4_26b"
        assert payload["hw_name"] == "gb200_4gpu_node"
        assert payload["t_total"] > 0.0
        # Sanity-check custom HardwareProfile override works cleanly.
        custom_hw = HardwareProfile(name="custom_gpu", peak_bf16_tflops=1500.0, hbm_gib=128.0)
        custom_pred = predict_sft_step(
            model=MODEL_PRESETS["qwen35_35b"],
            hw=custom_hw,
            n_gpus=8,
            t_gpu=16_384,
            m_mini=1,
            t_mb_cap=16_384,
            seq_len=4_096,
            offload_mode="none",
        )
        assert custom_pred.hbm_fits is True
        assert custom_pred.t_sync_acc == 0.0


class TestMultiDimParallelismPreFlightPlanner:
    def test_topology_divisibility_checks(self) -> None:
        glm5 = MODEL_PRESETS["glm5_744b"]
        assert is_legal_training_topology(
            model=glm5, n_gpus=32, fsdp_size=32, ep_size=8, tp_size=1, cp_size=1
        ) == (True, None)
        legal, reason = is_legal_training_topology(
            model=glm5, n_gpus=32, fsdp_size=32, ep_size=6, tp_size=1, cp_size=1
        )
        assert not legal and reason is not None
        dense = ModelProfile(
            name="dense_7b",
            total_params=7.0e9,
            active_trainable_params=7.0e9,
            num_layers=32,
            hidden_size=4096,
            num_attention_heads=32,
            num_experts=0,
        )
        legal_dense_ep, _ = is_legal_training_topology(
            model=dense, n_gpus=8, fsdp_size=8, ep_size=2, tp_size=1, cp_size=1
        )
        assert not legal_dense_ep

    def test_fsdp_comm_knee_and_ep_intra_vs_cross_node(self) -> None:
        glm5 = MODEL_PRESETS["glm5_744b"]
        b200 = HARDWARE_PRESETS["b200_8gpu_node"]

        c_ep1 = evaluate_training_plan_candidate(
            model=glm5,
            hw=b200,
            n_gpus=32,
            fsdp_size=32,
            ep_size=1,
            tp_size=1,
            cp_size=1,
            offload_mode="fsdp_offload_fast_opt",
            t_gpu=131_072,
            m_mini=1,
            t_mb_cap=32_768,
            seq_len=8_192,
        )
        c_ep8_16k = evaluate_training_plan_candidate(
            model=glm5,
            hw=b200,
            n_gpus=32,
            fsdp_size=32,
            ep_size=8,
            tp_size=1,
            cp_size=1,
            offload_mode="fsdp_offload_fast_opt",
            t_gpu=131_072,
            m_mini=1,
            t_mb_cap=16_384,
            seq_len=8_192,
        )
        c_ep8_32k = evaluate_training_plan_candidate(
            model=glm5,
            hw=b200,
            n_gpus=32,
            fsdp_size=32,
            ep_size=8,
            tp_size=1,
            cp_size=1,
            offload_mode="fsdp_offload_fast_opt",
            t_gpu=131_072,
            m_mini=1,
            t_mb_cap=32_768,
            seq_len=8_192,
        )
        c_ep16_32k = evaluate_training_plan_candidate(
            model=glm5,
            hw=b200,
            n_gpus=32,
            fsdp_size=32,
            ep_size=16,
            tp_size=1,
            cp_size=1,
            offload_mode="fsdp_offload_fast_opt",
            t_gpu=131_072,
            m_mini=1,
            t_mb_cap=32_768,
            seq_len=8_192,
        )

        # Higher EP shrinks FSDP unsharded expert collective volume and FSDP comm hiding knee.
        assert c_ep8_32k.t_mb_fsdp_comm_knee < c_ep1.t_mb_fsdp_comm_knee
        # Below FSDP hiding knee -> FSDP-COMM-BOUND; above knee -> cleared.
        assert "FSDP-COMM-BOUND" in c_ep8_16k.tags
        assert "FSDP-COMM-BOUND" not in c_ep8_32k.tags
        # Intra-node NVLink5 EP=8 beats cross-node RoCEv2 IB EP=16.
        assert c_ep8_32k.ep_regime == "intra-nvlink"
        assert c_ep16_32k.ep_regime == "cross-node-ib"
        assert "CROSS-NODE-EP" in c_ep16_32k.tags
        assert c_ep8_32k.t_total_est < c_ep16_32k.t_total_est

    def test_two_tier_screening_never_prunes_by_predicted_mfu(self) -> None:
        glm5 = MODEL_PRESETS["glm5_744b"]
        # Deliberately tiny eff_gpu_mfu_floor (5%) -> low advisory MFU, yet feasible configs stay visible.
        pessimistic_hw = HardwareProfile(
            name="pessimistic_b200",
            eff_gpu_mfu_floor=0.05,
        )
        plan = plan_training_configs(
            model=glm5,
            hw=pessimistic_hw,
            n_gpus=32,
            t_gpu=131_072,
            m_mini=1,
            seq_len=8_192,
            t_mb_caps=[32_768, 65_536],
            fsdp_sizes=[32],
            ep_sizes=[8],
            offload_modes=ACTIVE_PLANNING_OFFLOAD_MODES,
        )
        assert len(plan["feasible_or_tight"]) >= 2
        assert all(c.mfu_est_pct < 10.0 for c in plan["feasible_or_tight"])
        # Blatant HBM OOM modes ("none", "swap_adamw" on 32 GPUs) are filtered into infeasible.
        infeasible_modes = {c.offload_mode for c in plan["infeasible"]}
        assert "none" in infeasible_modes
        assert "swap_adamw" in infeasible_modes
        md = format_training_plan_markdown(plan)
        assert "Never hard-pruned on predicted MFU" in md

    def test_stage3a_to_stage3b_calibration_bridge(self, tmp_path: Path) -> None:
        glm5 = MODEL_PRESETS["glm5_744b"]
        b200 = HARDWARE_PRESETS["b200_8gpu_node"]
        cal_model, cal_hw, info = calibrate_from_shallow_sft(
            full_model=glm5,
            hw=b200,
            shallow_layers=7,
            shallow_mfu_pct=28.5,
            shallow_alloc_gib=60.6,
            shallow_t_mb=16_384,
            shallow_base_gib=30.0,
        )
        assert cal_hw.eff_gpu_mfu_floor == pytest.approx(0.285, abs=1e-4)
        assert cal_model.hbm_gib_per_1k_tok is not None and cal_model.hbm_gib_per_1k_tok > 1.0
        assert info["shallow_layers"] == 7

        sft_json = tmp_path / "stage3a_shallow.json"
        sft_json.write_text(
            json.dumps(
                {
                    "num_hidden_layers": 7,
                    "points": [
                        {"status": "ok", "tokens_per_gpu": 8192, "mfu_effective_pct": 21.0, "peak_alloc_gib": 45.0},
                        {"status": "ok", "tokens_per_gpu": 16384, "mfu_effective_pct": 29.4, "peak_alloc_gib": 60.6},
                    ],
                }
            ),
            encoding="utf-8",
        )
        cal_model2, cal_hw2, info2 = calibrate_from_shallow_sft_json(
            sft_json, full_model=glm5, hw=b200
        )
        assert cal_hw2.eff_gpu_mfu_floor == pytest.approx(0.294, abs=1e-4)
        assert info2["shallow_layers"] == 7
        assert cal_model2.num_layers == glm5.num_layers

    def test_inference_planner_mla_vs_gqa_and_cli(
        self, capsys: pytest.CaptureFixture[str], tmp_path: Path
    ) -> None:
        b200 = HARDWARE_PRESETS["b200_8gpu_node"]
        glm5_cands = plan_inference_configs(
            model=MODEL_PRESETS["glm5_744b"],
            hw=b200,
            tp_sizes=[1, 2, 4, 8],
            weight_dtype_bytes=1,
            kv_dtype_bytes=2,
            batch_size=64,
            seq_len=4096,
        )
        by_tp = {c.tp_size: c for c in glm5_cands}
        assert by_tp[1].status == "INFEASIBLE"
        assert by_tp[4].status == "INFEASIBLE"
        assert by_tp[8].status == "FEASIBLE"
        assert by_tp[8].kv_headroom_gib_per_gpu > 20.0

        q35_cands = plan_inference_configs(
            model=MODEL_PRESETS["qwen35_35b"],
            hw=b200,
            tp_sizes=[1, 2],
            weight_dtype_bytes=2,
            kv_dtype_bytes=2,
            batch_size=64,
            seq_len=4096,
        )
        assert q35_cands[0].tp_size == 1 and q35_cands[0].status == "FEASIBLE"
        assert "Pre-Flight Inference Roofline Plan" in format_inference_plan_markdown(q35_cands)

        # In-process CLI smoke for --plan --json and --plan-inference --json.
        rc1 = main(
            [
                "--model",
                "qwen38_flash_next",
                "--n-gpus",
                "32",
                "--t-gpu",
                "65536",
                "--m-mini",
                "1",
                "--seq-len",
                "8192",
                "--plan",
                "--plan-fsdp-sizes",
                "32",
                "--plan-ep-sizes",
                "2,8",
                "--plan-t-mb-caps",
                "32768,65536",
                "--shallow-layers",
                "6",
                "--shallow-mfu-pct",
                "26.0",
                "--json",
            ]
        )
        assert rc1 == 0
        out1 = json.loads(capsys.readouterr().out)
        assert out1["calibration"]["calibrated_eff_gpu_mfu_floor"] == pytest.approx(0.26, abs=1e-4)
        assert len(out1["feasible_or_tight"]) >= 1

        rc2 = main(
            [
                "--model",
                "glm5_744b",
                "--seq-len",
                "4096",
                "--plan-inference",
                "--infer-weight-bytes",
                "1",
                "--json",
            ]
        )
        assert rc2 == 0
        out2 = json.loads(capsys.readouterr().out)
        assert any(c["tp_size"] == 8 and c["status"] == "FEASIBLE" for c in out2["candidates"])

    def test_inference_planner_exact_moe_active_weights_and_colocated_rl_wakeup_guard(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        glm5 = MODEL_PRESETS["glm5_744b"]
        b200 = HARDWARE_PRESETS["b200_8gpu_node"]

        # Exact expected active MoE weights strictly increase with batch_size and stay well below total_params at bs=32.
        w_bs1 = _expected_active_weight_params(glm5, 1)
        w_bs32 = _expected_active_weight_params(glm5, 32)
        w_bs256 = _expected_active_weight_params(glm5, 256)
        assert 35e9 < w_bs1 < 50e9
        assert 450e9 < w_bs32 < 520e9  # ~63.8% of 724.8B routed experts + 19.2B non-routed = ~481.6B
        assert w_bs32 < w_bs256 <= glm5.total_params

        # Colocated RL wake_up guard catches gmu=0.90 (tight ~9.3 GiB margin) and gmu=0.93 (OOM),
        # while admitting gmu=0.88 (~12.9 GiB margin) on 178.35 GiB B200.
        c_88 = plan_inference_configs(
            model=glm5, hw=b200, tp_sizes=[8], weight_dtype_bytes=1, kv_dtype_bytes=2,
            batch_size=32, seq_len=16384, gpu_memory_utilization=0.88, colocated_rl_actor_gib=5.5,
        )[0]
        c_90 = plan_inference_configs(
            model=glm5, hw=b200, tp_sizes=[8], weight_dtype_bytes=1, kv_dtype_bytes=2,
            batch_size=32, seq_len=16384, gpu_memory_utilization=0.90, colocated_rl_actor_gib=5.5,
        )[0]
        c_93 = plan_inference_configs(
            model=glm5, hw=b200, tp_sizes=[8], weight_dtype_bytes=1, kv_dtype_bytes=2,
            batch_size=32, seq_len=16384, gpu_memory_utilization=0.93, colocated_rl_actor_gib=5.5,
        )[0]
        assert c_88.status == "FEASIBLE" and c_88.colocated_wake_margin_gib >= 12.0
        assert c_90.status == "TIGHT" and "TIGHT-COLOCATED-WAKEUP" in c_90.tags
        assert c_93.status == "INFEASIBLE" and "COLOCATED-WAKEUP-OOM" in c_93.tags
        assert "colocated_rl=5.5 GiB" in format_inference_plan_markdown([c_88])

        rc = main(
            [
                "--model", "glm5_744b", "--seq-len", "16384", "--plan-inference",
                "--infer-tp-sizes", "8", "--infer-batch-size", "32",
                "--infer-weight-bytes", "1", "--infer-gmu", "0.88",
                "--infer-colocated-rl-gib", "5.5", "--json",
            ]
        )
        assert rc == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["candidates"][0]["status"] == "FEASIBLE"
        assert payload["candidates"][0]["colocated_wake_margin_gib"] >= 12.0
