# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU-only unit tests for ``tools/bench_veomni_train_standalone.py``."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import pytest

from _shared.loaders import REPO_ROOT
from tools import bench_veomni_train_standalone as bench


# ---------------------------------------------------------------------------
# Synthetic Config Factories (Zero Hardcoded External Checkpoint Dependencies)
# ---------------------------------------------------------------------------


def _synthetic_dense_config() -> dict[str, Any]:
    return {
        "model_type": "llama",
        "hidden_size": 1024,
        "intermediate_size": 4096,
        "num_hidden_layers": 8,
        "num_attention_heads": 16,
        "num_key_value_heads": 4,
        "head_dim": 64,
        "vocab_size": 32000,
    }


def _synthetic_qwen35_config() -> dict[str, Any]:
    return {
        "model_type": "qwen3_5_moe",
        "text_config": {
            "model_type": "qwen3_5_moe_text",
            "hidden_size": 2048,
            "num_hidden_layers": 4,
            "layer_types": [
                "linear_attention",
                "linear_attention",
                "linear_attention",
                "full_attention",
            ],
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "attn_output_gate": True,
            "linear_num_key_heads": 16,
            "linear_key_head_dim": 128,
            "linear_num_value_heads": 32,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512,
            "vocab_size": 248320,
        },
    }


def _synthetic_gemma4_config() -> dict[str, Any]:
    return {
        "model_type": "gemma4",
        "text_config": {
            "model_type": "gemma4_text",
            "hidden_size": 2816,
            "intermediate_size": 2112,
            "num_hidden_layers": 6,
            "layer_types": [
                "sliding_attention",
                "sliding_attention",
                "sliding_attention",
                "sliding_attention",
                "sliding_attention",
                "full_attention",
            ],
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "head_dim": 256,
            "global_head_dim": 512,
            "num_global_key_value_heads": 2,
            "attention_k_eq_v": True,
            "sliding_window": 1024,
            "enable_moe_block": True,
            "num_experts": 128,
            "top_k_experts": 8,
            "moe_intermediate_size": 704,
            "vocab_size": 262144,
        },
    }


def _synthetic_qwen38_config() -> dict[str, Any]:
    return {
        "model_type": "qwen4_exp",
        "text_config": {
            "model_type": "qwen4_exp_text",
            "hidden_size": 2560,
            "num_hidden_layers": 4,
            "layer_types": [
                "linear_attention",
                "linear_attention",
                "linear_attention",
                "full_attention",
            ],
            "num_attention_heads": 24,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "output_gate_type": "sigmoid",
            "linear_num_key_heads": 16,
            "linear_key_head_dim": 128,
            "linear_num_value_heads": 48,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "indexer_budget": 2048,
            "indexer_compress_ratio": 4,
            "indexer_n_heads": 4,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 128,
            "hc_count": 4,
            "hc_lowrank": 320,
            "ple_layer_ids": [2],
            "ple_embed_dim": 2560,
            "ple_conv_kernel_size": 4,
            "ngram_vocab_size_base": 20_000_000,
            "split_ngram_parts": 128,
            "num_experts": 512,
            "num_experts_per_tok": 10,
            "moe_intermediate_size": 640,
            "shared_expert_intermediate_size": 640,
            "vocab_size": 248320,
        },
    }


def _synthetic_glm5_config() -> dict[str, Any]:
    """Synthetic GLM-5.3 (GlmMoeDsaForCausalLM) config matching GLM-5.3-BF16 geometry."""
    # Real GLM-5.3 has 21 full + 57 shared indexer layers (78 total: 3 dense + 75 sparse).
    return {
        "model_type": "glm_moe_dsa",
        "architectures": ["GlmMoeDsaForCausalLM"],
        "hidden_size": 6144,
        "intermediate_size": 12288,
        "moe_intermediate_size": 2048,
        "num_hidden_layers": 78,
        "first_k_dense_replace": 3,
        "mlp_layer_types": ["dense"] * 3 + ["sparse"] * 75,
        "n_routed_experts": 256,
        "n_shared_experts": 1,
        "num_experts_per_tok": 8,
        "n_group": 1,
        "topk_group": 1,
        "routed_scaling_factor": 2.5,
        "num_attention_heads": 64,
        "num_key_value_heads": 64,
        "kv_lora_rank": 512,
        "q_lora_rank": 2048,
        "qk_nope_head_dim": 192,
        "qk_rope_head_dim": 64,
        "v_head_dim": 256,
        "index_n_heads": 32,
        "index_head_dim": 128,
        "index_topk": 2048,
        "indexer_types": ["full"] * 21 + ["shared"] * 57,
        "vocab_size": 154880,
    }


def _write_synthetic_checkpoint(tmp_path: Path, profile: str) -> Path:
    factories = {
        "qwen35": _synthetic_qwen35_config,
        "gemma4": _synthetic_gemma4_config,
        "qwen38": _synthetic_qwen38_config,
        "glm5": _synthetic_glm5_config,
    }
    ckpt_dir = tmp_path / f"ckpt_{profile}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (ckpt_dir / "config.json").write_text(json.dumps(factories[profile]()), encoding="utf-8")
    return ckpt_dir


# ---------------------------------------------------------------------------
# 1. Exact Active FLOPs/Token & MFU Formula Tests
# ---------------------------------------------------------------------------


class TestActiveFlopsAndMfu:
    def test_dense_transformer_exact_active_params_6n_vs_8n_and_mfu(self) -> None:
        cfg = _synthetic_dense_config()
        H, I, L, V = 1024, 4096, 8, 32000
        Hq, Hkv, D = 16, 4, 64
        seq_len = 2048

        est_ckpt = bench.compute_active_flops_per_token(cfg, seq_len=seq_len, grad_ckpt=True)
        est_nockpt = bench.compute_active_flops_per_token(cfg, seq_len=seq_len, grad_ckpt=False)

        expected_attn_proj = L * H * (Hq * D + 2 * Hkv * D + Hq * D)
        expected_mlp = L * 3 * H * I
        expected_lm_head = H * V
        expected_active = expected_attn_proj + expected_mlp + expected_lm_head

        assert est_ckpt["active_params"] == expected_active
        assert est_ckpt["param_breakdown"]["attention_proj"] == expected_attn_proj
        assert est_ckpt["param_breakdown"]["dense_mlp"] == expected_mlp
        assert est_ckpt["param_breakdown"]["lm_head"] == expected_lm_head

        expected_linear_6n = 6.0 * expected_active
        expected_linear_8n = 8.0 * expected_active
        avg_causal_kv = (seq_len + 1) / 2.0
        expected_attn_eff = float(L) * 12.0 * Hq * D * avg_causal_kv
        expected_attn_hw = (4.0 / 3.0) * expected_attn_eff

        assert est_ckpt["effective_linear_flops_per_token"] == pytest.approx(expected_linear_6n)
        assert est_ckpt["hardware_linear_flops_per_token"] == pytest.approx(expected_linear_8n)
        assert est_ckpt["effective_attention_flops_per_token"] == pytest.approx(expected_attn_eff)
        assert est_ckpt["hardware_attention_flops_per_token"] == pytest.approx(expected_attn_hw)
        assert est_ckpt["recompute_multiplier"] == pytest.approx(4.0 / 3.0, rel=1e-3)

        # Without grad_ckpt, hardware FLOPs == effective FLOPs (6N).
        assert est_nockpt["effective_flops_per_token"] == pytest.approx(
            est_ckpt["effective_flops_per_token"]
        )
        assert est_nockpt["hardware_flops_per_token"] == pytest.approx(
            est_nockpt["effective_flops_per_token"]
        )
        assert est_nockpt["recompute_multiplier"] == pytest.approx(1.0)

        # MFU calculation against primary 2250 and reference 1800 TFLOPS
        mfu = bench.compute_mfu(
            tokens_per_gpu_per_sec=100_000.0,
            effective_flops_per_token=est_ckpt["effective_flops_per_token"],
            hardware_flops_per_token=est_ckpt["hardware_flops_per_token"],
            peak_tflops=2250.0,
            reference_peak_tflops=1800.0,
        )
        expected_eff_tflops = 100_000.0 * est_ckpt["effective_flops_per_token"] / 1e12
        expected_hw_tflops = 100_000.0 * est_ckpt["hardware_flops_per_token"] / 1e12
        assert mfu["achieved_effective_tflops_per_gpu"] == pytest.approx(expected_eff_tflops, abs=1e-2)
        assert mfu["achieved_hardware_tflops_per_gpu"] == pytest.approx(expected_hw_tflops, abs=1e-2)
        assert mfu["mfu_effective_pct"] == pytest.approx(100.0 * expected_eff_tflops / 2250.0, abs=0.02)
        assert mfu["mfu_effective_ref_pct"] == pytest.approx(100.0 * expected_eff_tflops / 1800.0, abs=0.02)
        assert mfu["mfu_hardware_pct"] == pytest.approx(100.0 * expected_hw_tflops / 2250.0, abs=0.02)
        assert mfu["mfu_hardware_pct"] > mfu["mfu_effective_pct"]

    def test_gdn_is_o1_in_seq_len_and_qsa_caps_at_indexer_budget(self) -> None:
        cfg = _synthetic_qwen38_config()
        est_4k = bench.compute_active_flops_per_token(cfg, seq_len=4096, grad_ckpt=True)
        est_32k = bench.compute_active_flops_per_token(cfg, seq_len=32768, grad_ckpt=True)

        # Frozen PLE 51.2B lookup table MUST NOT inflate active params (only dense PLE projections).
        assert est_4k["active_params"] < 2_000_000_000
        assert est_4k["param_breakdown"]["ple_proj"] == (
            2560 * (4 * 2560 + 2560) + (4 * 2560) * 4
        )
        assert est_4k["param_breakdown"]["gated_residual"] > 0
        assert est_4k["param_breakdown"]["qsa_indexer_proj"] == 2560 * (4 + 1) * 128

        # GDN recurrence FLOPs/token is strictly O(1) independent of seq_len.
        expected_gdn_flops = 3 * 15 * 128 * 128 * 48
        assert est_4k["effective_gdn_flops_per_token"] == pytest.approx(expected_gdn_flops)
        assert est_32k["effective_gdn_flops_per_token"] == pytest.approx(expected_gdn_flops)

        # QSA attention FLOPs/token is capped by indexer_budget=2048 (sublinear growth 4K -> 32K
        # instead of 8x full-attention growth).
        ratio_32k_vs_4k = (
            est_32k["effective_attention_flops_per_token"]
            / est_4k["effective_attention_flops_per_token"]
        )
        assert 1.0 < ratio_32k_vs_4k < 2.0

        # Without QSA budget cap, full attention grows ~8x from 4K to 32K.
        q35_cfg = _synthetic_qwen35_config()
        q35_4k = bench.compute_active_flops_per_token(q35_cfg, seq_len=4096, grad_ckpt=True)
        q35_32k = bench.compute_active_flops_per_token(q35_cfg, seq_len=32768, grad_ckpt=True)
        assert (
            q35_32k["effective_attention_flops_per_token"]
            / q35_4k["effective_attention_flops_per_token"]
        ) == pytest.approx(8.0, rel=1e-2)

    def test_gemma4_counts_parallel_dense_mlp_moe_sliding_and_k_eq_v_global_attn(self) -> None:
        cfg = _synthetic_gemma4_config()
        est_4k = bench.compute_active_flops_per_token(cfg, seq_len=4096, grad_ckpt=True)
        est_16k = bench.compute_active_flops_per_token(cfg, seq_len=16384, grad_ckpt=True)

        assert est_4k["param_breakdown"]["dense_mlp"] == 6 * 3 * 2816 * 2112
        assert est_4k["param_breakdown"]["moe_routed_active"] == 6 * 8 * 3 * 2816 * 704
        assert est_4k["param_breakdown"]["moe_router"] == 6 * 2816 * 128
        # 5 sliding layers (head_dim=256, kv=8, both K & V) + 1 global layer (head_dim=512, kv=2, K=V)
        expected_attn_proj = (
            5 * 2816 * (16 * 256 + 2 * 8 * 256 + 16 * 256)
            + 1 * 2816 * (16 * 512 + 2 * 512 + 16 * 512)
        )
        assert est_4k["param_breakdown"]["attention_proj"] == expected_attn_proj
        assert est_4k["effective_gdn_flops_per_token"] == 0.0
        # 5 sliding layers stay capped at window=1024 while 1 global layer grows 4x -> < 3x overall.
        attn_ratio = (
            est_16k["effective_attention_flops_per_token"]
            / est_4k["effective_attention_flops_per_token"]
        )
        assert 1.5 < attn_ratio < 3.0

    def test_real_local_checkpoint_configs_if_present(self) -> None:
        """Sanity-check active param counts against local NVMe checkpoints when available."""
        expected_ranges = {
            "qwen35": (2.7, 3.2),  # ~2.95B active
            "gemma4": (3.5, 4.1),  # ~3.82B active
            "qwen38": (6.3, 7.0),  # ~6.67B active (excluding 51.2B frozen PLE lookup)
        }
        for profile, (lo_b, hi_b) in expected_ranges.items():
            ckpt = Path(bench.PROFILE_DEFAULT_MODELS[profile])
            if not (ckpt / "config.json").is_file():
                continue
            est = bench.compute_active_flops_per_token(ckpt, seq_len=4096, grad_ckpt=True)
            assert lo_b <= est["active_params_b"] <= hi_b, (profile, est["active_params_b"])


# ---------------------------------------------------------------------------
# 2. Dry-Run CLI Matrix Across All 3 Profiles & All 3 Arms
# ---------------------------------------------------------------------------


class TestDryRunMatrix:
    @pytest.mark.parametrize("profile", ["qwen35", "gemma4", "qwen38"])
    @pytest.mark.parametrize("arm", ["native_veomni", "invariant_veomni", "both"])
    def test_dry_run_all_profiles_and_arms(
        self,
        tmp_path: Path,
        profile: str,
        arm: str,
    ) -> None:
        ckpt_dir = _write_synthetic_checkpoint(tmp_path, profile)
        ep_sizes = "1,4,8" if profile in ("qwen38", "qwen35") else "1"
        json_out = tmp_path / f"report_{profile}_{arm}.json"
        md_out = tmp_path / f"report_{profile}_{arm}.md"

        argv = [
            "--model",
            str(ckpt_dir),
            "--model-profile",
            profile,
            "--arm",
            arm,
            "--ep-sizes",
            ep_sizes,
            "--tokens-per-gpu",
            "4096,8192,16384",
            "--seq-len",
            "4096",
            "--gpus",
            "0,1,2,3,4,5,6,7",
            "--json",
            str(json_out),
            "--markdown",
            str(md_out),
            "--dry-run",
        ]
        rc = bench.main(argv)
        assert rc == 0
        assert json_out.is_file()
        assert md_out.is_file()

        payload = json.loads(json_out.read_text(encoding="utf-8"))
        assert payload["status"] == "dry_run_ok"
        assert payload["dry_run"] is True
        assert payload["config"]["model_profile"] == profile
        assert payload["config"]["world_size"] == 8
        assert payload["config"]["ple_cpu_offload"] is (profile == "qwen38")

        expected_arms = ["native_veomni", "invariant_veomni"] if arm == "both" else [arm]
        expected_eps = [1, 4, 8] if profile in ("qwen38", "qwen35") else [1]
        assert len(payload["points"]) == len(expected_arms) * len(expected_eps) * 3
        assert payload["flops"]["effective_flops_per_token"] > 0
        assert payload["flops"]["hardware_flops_per_token"] > payload["flops"]["effective_flops_per_token"]

        md = md_out.read_text(encoding="utf-8")
        assert "## Active Parameters & FLOPs/Token" in md
        assert "## Sweep Results" in md
        assert "## FSDP/EP Communication-Hiding Saturation Knee" in md
        if arm == "both":
            assert "## Native vs Invariant Arm Comparison" in md
            assert len(payload["arm_comparisons"]) == len(expected_eps) * 3

    def test_dry_run_subprocess_cli_json_stdout(self, tmp_path: Path) -> None:
        ckpt_dir = _write_synthetic_checkpoint(tmp_path, "qwen38")
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONPATH"] = f"{REPO_ROOT}:{REPO_ROOT / 'src'}"
        proc = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "tools" / "bench_veomni_train_standalone.py"),
                "--model",
                str(ckpt_dir),
                "--model-profile",
                "qwen38",
                "--arm",
                "both",
                "--ep-sizes",
                "1,8",
                "--tokens-per-gpu",
                "4096,16384,65536",
                "--seq-len",
                "4096",
                "--async-activation-offload",
                "--include-optimizer-step",
                "--gpus",
                "0,1,2,3,4,5,6,7",
                "--dry-run",
                "--json",
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        payload = json.loads(proc.stdout)
        assert payload["status"] == "dry_run_ok"
        assert payload["config"]["async_activation_offload"] is True
        assert payload["config"]["include_optimizer_step"] is True
        assert payload["config"]["use_swap_adamw"] is True
        assert len(payload["points"]) == 2 * 2 * 3

    def test_validation_rejects_invalid_ep_and_topology(self, tmp_path: Path) -> None:
        ckpt_q35 = _write_synthetic_checkpoint(tmp_path, "qwen35")
        ckpt_g4 = _write_synthetic_checkpoint(tmp_path, "gemma4")
        ckpt_q38 = _write_synthetic_checkpoint(tmp_path, "qwen38")
        parser = bench.build_parser()

        # Qwen3.5 supports EP=1,2,4,8 and filters valid (fsdp_size, ep_size) pairs cleanly.
        args = parser.parse_args(
            [
                "--model", str(ckpt_q35), "--model-profile", "qwen35",
                "--arm", "both", "--fsdp-sizes", "8,4,2", "--ep-sizes", "1,2,4,8",
                "--gpus", "0,1,2,3,4,5,6,7", "--dry-run",
            ]
        )
        cfg = bench.validate_args(args)
        assert cfg["topology_pairs"] == [
            (8, 1), (8, 2), (8, 4), (8, 8),
            (4, 1), (4, 2), (4, 4),
            (2, 1), (2, 2),
        ]

        # Single fsdp_size not divisible by ep_size fails closed.
        args = parser.parse_args(
            [
                "--model", str(ckpt_q35), "--model-profile", "qwen35",
                "--arm", "invariant_veomni", "--fsdp-size", "4", "--ep-sizes", "8",
                "--gpus", "0,1,2,3,4,5,6,7", "--dry-run",
            ]
        )
        with pytest.raises(ValueError, match="divisible by ep_size=8"):
            bench.validate_args(args)

        # Gemma4 does not admit EP > 1
        args = parser.parse_args(
            [
                "--model", str(ckpt_g4), "--model-profile", "gemma4",
                "--arm", "native_veomni", "--ep-sizes", "4",
                "--gpus", "0,1,2,3", "--dry-run",
            ]
        )
        with pytest.raises(ValueError, match="does not support ep_size=4"):
            bench.validate_args(args)

        # EP must divide world_size
        args = parser.parse_args(
            [
                "--model", str(ckpt_q38), "--model-profile", "qwen38",
                "--arm", "invariant_veomni", "--ep-sizes", "8",
                "--gpus", "0,1,2,3", "--dry-run",
            ]
        )
        with pytest.raises(ValueError, match="divisible by ep_size=8"):
            bench.validate_args(args)


# ---------------------------------------------------------------------------
# 3. Knee Detection & Markdown/JSON Summary Formatting
# ---------------------------------------------------------------------------


class TestKneeDetectionAndFormatting:
    def test_detect_saturation_knee_and_markdown_rendering(self) -> None:
        flops = bench.compute_active_flops_per_token(
            _synthetic_qwen38_config(), seq_len=4096, grad_ckpt=True
        )
        # Simulated sweep showing comm-bound regime at 4K/8K, knee at 16K (>=90% of peak),
        # saturated plateau at 32K/64K, plus an OOM at 131K.
        raw_curve = [
            # (arm, ep, tpg, tok_s_gpu, step_ms, mem_gib, status)
            ("native_veomni", 8, 4096, 6000.0, 682.7, 52.0, "ok"),
            ("native_veomni", 8, 8192, 8200.0, 999.0, 64.0, "ok"),
            ("native_veomni", 8, 16384, 9600.0, 1706.7, 88.0, "ok"),
            ("native_veomni", 8, 32768, 10000.0, 3276.8, 132.0, "ok"),
            ("native_veomni", 8, 65536, 10100.0, 6488.7, 168.0, "ok"),
            ("native_veomni", 8, 131072, None, None, None, "oom"),
            ("invariant_veomni", 8, 4096, 5800.0, 706.2, 51.5, "ok"),
            ("invariant_veomni", 8, 8192, 7900.0, 1037.0, 63.2, "ok"),
            ("invariant_veomni", 8, 16384, 9300.0, 1761.7, 87.0, "ok"),
            ("invariant_veomni", 8, 32768, 9750.0, 3360.8, 130.5, "ok"),
            ("invariant_veomni", 8, 65536, 9850.0, 6653.4, 165.0, "ok"),
            ("invariant_veomni", 8, 131072, None, None, None, "oom"),
        ]

        points: list[dict[str, Any]] = []
        for arm, ep, tpg, tps, step_ms, mem, status in raw_curve:
            pt: dict[str, Any] = {
                "arm": arm,
                "ep_size": ep,
                "fsdp_size": 8,
                "world_size": 8,
                "tokens_per_gpu": tpg,
                "seq_len": 4096,
                "num_packed_seqs": tpg // 4096,
                "status": status,
            }
            if status == "ok" and tps is not None and step_ms is not None:
                mfu = bench.compute_mfu(
                    tokens_per_gpu_per_sec=tps,
                    effective_flops_per_token=flops["effective_flops_per_token"],
                    hardware_flops_per_token=flops["hardware_flops_per_token"],
                    peak_tflops=2250.0,
                    reference_peak_tflops=1800.0,
                )
                pt.update(
                    {
                        "fwd_ms": round(step_ms * 0.32, 2),
                        "bwd_ms": round(step_ms * 0.68, 2),
                        "opt_ms": 0.0,
                        "step_ms": step_ms,
                        "tok_per_s_per_gpu": tps,
                        "total_tok_per_s": tps * 8.0,
                        "peak_mem_alloc_gib": mem,
                        **mfu,
                    }
                )
            points.append(pt)

        knees = bench.detect_saturation_knee(points, threshold=0.90)
        assert len(knees) == 2
        by_arm = {k["arm"]: k for k in knees}

        # Peak is 10100 -> 90% = 9090 -> first point >= 9090 is 16384 (9600 tok/s/GPU, 95.05%)
        nat_knee = by_arm["native_veomni"]
        assert nat_knee["status"] == "ok"
        assert nat_knee["knee_tokens_per_gpu"] == 16384
        assert nat_knee["peak_tokens_per_gpu"] == 65536
        assert nat_knee["saturated"] is True
        assert nat_knee["knee_pct_of_peak"] == pytest.approx(95.05, abs=0.05)
        assert nat_knee["scaling_gain_x"] == pytest.approx(10100.0 / 6000.0, abs=0.01)

        inv_knee = by_arm["invariant_veomni"]
        assert inv_knee["knee_tokens_per_gpu"] == 16384
        assert inv_knee["saturated"] is True

        comparisons = bench.build_arm_comparisons(points)
        assert len(comparisons) == 6
        c16k = next(c for c in comparisons if c["tokens_per_gpu"] == 16384)
        assert c16k["overhead_pct"] == pytest.approx(((1761.7 / 1706.7) - 1.0) * 100.0, abs=0.05)
        c131k = next(c for c in comparisons if c["tokens_per_gpu"] == 131072)
        assert c131k["overhead_pct"] is None

        report = {
            "schema_version": bench.SCHEMA_VERSION,
            "status": "ok",
            "dry_run": False,
            "config": {
                "model": "./models/Qwen3.8-Flash-Next",
                "model_profile": "qwen38",
                "world_size": 8,
                "fsdp_size": 8,
                "dp_replicate_size": 1,
                "ep_sizes": [8],
                "arms": ["native_veomni", "invariant_veomni"],
                "seq_len": 4096,
                "tokens_per_gpu": [4096, 8192, 16384, 32768, 65536, 131072],
                "grad_ckpt": True,
                "async_activation_offload": True,
                "ple_cpu_offload": True,
                "include_optimizer_step": False,
                "use_swap_adamw": False,
                "peak_tflops": 2250.0,
                "reference_peak_tflops": 1800.0,
                "knee_threshold": 0.90,
            },
            "flops": flops,
            "points": points,
            "arm_comparisons": comparisons,
            "knees": knees,
        }
        md = bench.render_markdown_report(report)
        assert "MFU 6N (@2250/@1800)" in md
        assert "HFU 8N (@2250/@1800)" in md
        assert "**16384**" in md
        assert "`oom`" in md
        assert "Native vs Invariant Arm Comparison" in md
        assert "yes" in md

    def test_detect_saturation_knee_flags_unsatisfied_steep_scaling(self) -> None:
        pts = [
            {"arm": "invariant_veomni", "ep_size": 8, "tokens_per_gpu": 4096, "tok_per_s_per_gpu": 4000.0, "status": "ok"},
            {"arm": "invariant_veomni", "ep_size": 8, "tokens_per_gpu": 8192, "tok_per_s_per_gpu": 7000.0, "status": "ok"},
            {"arm": "invariant_veomni", "ep_size": 8, "tokens_per_gpu": 16384, "tok_per_s_per_gpu": 10000.0, "status": "ok"},
        ]
        knees = bench.detect_saturation_knee(pts, threshold=0.90)
        assert len(knees) == 1
        assert knees[0]["knee_tokens_per_gpu"] == 16384
        assert knees[0]["saturated"] is False

    def test_packed_seq_lengths_profile_resolution_and_mocked_launcher(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        assert bench.build_packed_seq_lengths(16384, 4096) == [4096, 4096, 4096, 4096]
        assert bench.build_packed_seq_lengths(10000, 4096) == [4096, 4096, 1808]
        assert bench.resolve_model_profile("./models/Qwen3.8-Flash-Next", "auto") == "qwen38"
        assert bench.resolve_model_profile("./models/Qwen3.5-35B-A3B", "auto") == "qwen35"
        assert bench.resolve_model_profile("./models/gemma-4-26B-A4B-it", "auto") == "gemma4"

        ckpt_dir = _write_synthetic_checkpoint(tmp_path, "qwen38")
        flops = bench.compute_active_flops_per_token(ckpt_dir, seq_len=4096, grad_ckpt=True)
        launched: list[tuple[str, int]] = []

        def _fake_launch(args, cfg, *, arm: str, ep_size: int) -> dict[str, Any]:
            launched.append((arm, ep_size))
            base_tps = 7000.0 if arm == "native_veomni" else 6800.0
            scale = (1.0, 1.25, 1.30)
            pts = []
            for idx, tpg in enumerate(cfg["tokens_per_gpu"]):
                tps = base_tps * scale[min(idx, len(scale) - 1)]
                step_ms = 1000.0 * tpg / tps
                mfu = bench.compute_mfu(
                    tokens_per_gpu_per_sec=tps,
                    effective_flops_per_token=flops["effective_flops_per_token"],
                    hardware_flops_per_token=flops["hardware_flops_per_token"],
                    peak_tflops=cfg["peak_tflops"],
                    reference_peak_tflops=cfg["reference_peak_tflops"],
                )
                pts.append(
                    {
                        "arm": arm,
                        "ep_size": ep_size,
                        "fsdp_size": cfg["fsdp_size"],
                        "world_size": cfg["world_size"],
                        "tokens_per_gpu": tpg,
                        "seq_len": cfg["seq_len"],
                        "num_packed_seqs": tpg // cfg["seq_len"],
                        "status": "ok",
                        "fwd_ms": round(step_ms * 0.35, 2),
                        "bwd_ms": round(step_ms * 0.65, 2),
                        "opt_ms": 0.0,
                        "step_ms": round(step_ms, 2),
                        "tok_per_s_per_gpu": round(tps, 2),
                        "total_tok_per_s": round(tps * cfg["world_size"], 2),
                        "peak_mem_alloc_gib": 60.0 + 10.0 * idx,
                        **mfu,
                    }
                )
            return {"schema_version": bench.SCHEMA_VERSION, "status": "ok", "points": pts}

        monkeypatch.setattr(bench, "_launch_torchrun_slice", _fake_launch)
        monkeypatch.delenv("RANK", raising=False)
        monkeypatch.delenv("LOCAL_RANK", raising=False)
        monkeypatch.delenv("WORLD_SIZE", raising=False)

        parser = bench.build_parser()
        args = parser.parse_args(
            [
                "--model", str(ckpt_dir), "--model-profile", "qwen38",
                "--arm", "both", "--ep-sizes", "1,8",
                "--tokens-per-gpu", "4096,8192,16384",
                "--seq-len", "4096", "--gpus", "0,1,2,3,4,5,6,7",
            ]
        )
        report = bench.run_benchmark(args)
        assert report["status"] == "ok"
        assert launched == [
            ("native_veomni", 1),
            ("native_veomni", 8),
            ("invariant_veomni", 1),
            ("invariant_veomni", 8),
        ]
        assert len(report["points"]) == 12
        assert len(report["arm_comparisons"]) == 6
        assert len(report["knees"]) == 4
        assert all(k["status"] == "ok" for k in report["knees"])
        assert "**8192**" in report["markdown"]


# ---------------------------------------------------------------------------
# 4. --profile-breakdown Pure-GPU Aggregation, Anomaly Warnings & Defaults
# ---------------------------------------------------------------------------


class TestProfileBreakdownAndNativeDefaults:
    def test_profile_breakdown_flag_schema_and_markdown_rendering(self, tmp_path: Path) -> None:
        ckpt_dir = _write_synthetic_checkpoint(tmp_path, "qwen35")
        parser = bench.build_parser()
        args = parser.parse_args(
            [
                "--model", str(ckpt_dir), "--model-profile", "qwen35",
                "--arm", "both", "--ep-sizes", "1",
                "--tokens-per-gpu", "4096,8192", "--seq-len", "4096",
                "--gpus", "0,1,2,3,4,5,6,7", "--profile-breakdown", "--dry-run",
            ]
        )
        plan = bench.run_benchmark(args)
        assert plan["status"] == "dry_run_ok"
        assert plan["config"]["profile_breakdown"] is True
        assert plan["config"]["async_activation_offload"] is False
        assert plan["profile_breakdowns"] == []

        # Inject a pure-GPU profile breakdown with synthetic anomalies and render Markdown.
        events = [
            {"key": "_EPAllToAllSwiGLUMoEFunction", "device_type": "CPU", "self_device_time_total": 900_000.0, "count": 48},
            {"key": "kernel_cutlass_qsa_QsaForwardSm100D256", "device_type": "CUDA", "self_device_time_total": 1_200_000.0, "count": 12},
            {"key": "nvjet_sm100_gemm_bf16", "device_type": "CUDA", "self_device_time_total": 3_000_000.0, "count": 500},
            {"key": "causal_conv1d_bwd_kernel", "device_type": "CUDA", "self_device_time_total": 200_000.0, "count": 30},
            {"key": "flash_fwd_sm100_fa4", "device_type": "CUDA", "self_device_time_total": 250_000.0, "count": 10},
            {"key": "sm100_selected_logprob_fwd", "device_type": "CUDA", "self_device_time_total": 50_000.0, "count": 4},
            {"key": "triton_moe_radix_sort", "device_type": "CUDA", "self_device_time_total": 100_000.0, "count": 40},
        ]
        bd = bench.aggregate_gpu_kernel_breakdown(
            events, wall_ms=5000.0, arm="invariant_veomni", ep_size=1, tokens_per_gpu=8192
        )
        assert bd["pure_gpu_only"] is True
        assert bd["excluded_cpu_events"] == 1
        assert bd["total_gpu_kernel_ms"] == pytest.approx(4800.0)
        assert [a["bucket"] for a in bd["anomalies"]] == ["QSA"]
        assert bd["anomalies"][0]["severity"] == "critical"  # 24% >= 2 * 10%

        plan["profile_breakdowns"] = [bd]
        md = bench.render_markdown_report(plan)
        assert "## GPU Kernel Breakdown & Anomaly Audit" in md
        assert "**[CRITICAL]** `QSA`" in md
        assert "`GEMM`" in md
        assert "`GDN`" in md
        assert "`FA4/SWA`" in md
        assert "`LM Head`" in md
        assert "`MoE non-GEMM`" in md

    def test_resolve_torchrun_bin_stays_in_active_venv(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        fake_bin = tmp_path / "venv" / "bin"
        fake_bin.mkdir(parents=True)
        fake_py = fake_bin / "python"
        fake_py.write_text("", encoding="utf-8")
        fake_torchrun = fake_bin / "torchrun"
        fake_torchrun.write_text("", encoding="utf-8")
        monkeypatch.setattr(sys, "executable", str(fake_py))
        assert bench._resolve_torchrun_bin() == [str(fake_torchrun)]

        fake_torchrun.unlink()
        assert bench._resolve_torchrun_bin() == [str(fake_py), "-m", "torch.distributed.run"]


class TestTokensScalingFit:
    def test_fit_tokens_scaling_recovers_roofline_and_hill_curves(self) -> None:
        flops = bench.compute_active_flops_per_token(
            _synthetic_qwen35_config(), seq_len=4096, grad_ckpt=True
        )
        tpgs = [4096, 8192, 12288, 16384, 24576, 32768, 49152, 65536, 98304, 131072]

        # 1. Exact Roofline T(N) = 250 + 0.08 * N -> R_inf = 12500 tok/s, N_half = 3125, N_90 = 28125.
        roofline_pts: list[dict[str, Any]] = []
        for n in tpgs:
            step_ms = 250.0 + 0.08 * n
            tps = 1000.0 * n / step_ms
            mfu = bench.compute_mfu(
                tokens_per_gpu_per_sec=tps,
                effective_flops_per_token=flops["effective_flops_per_token"],
                hardware_flops_per_token=flops["hardware_flops_per_token"],
            )
            roofline_pts.append(
                {
                    "arm": "invariant_veomni",
                    "fsdp_size": 8,
                    "ep_size": 8,
                    "seq_len": 4096,
                    "tokens_per_gpu": n,
                    "step_ms": step_ms,
                    "tok_per_s_per_gpu": tps,
                    "status": "ok",
                    **mfu,
                }
            )

        # 2. Generalized Hill curve with alpha=1.6, MFU_inf=40.0%, N_half=12000.
        eff_flops = flops["effective_flops_per_token"]
        hill_pts: list[dict[str, Any]] = []
        for n in tpgs:
            mfu_val = 40.0 * (n ** 1.6) / ((n ** 1.6) + (12000.0 ** 1.6))
            tps = (mfu_val / 100.0) * 2250.0e12 / eff_flops
            step_ms = 1000.0 * n / tps
            mfu = bench.compute_mfu(
                tokens_per_gpu_per_sec=tps,
                effective_flops_per_token=eff_flops,
                hardware_flops_per_token=flops["hardware_flops_per_token"],
            )
            hill_pts.append(
                {
                    "arm": "native_veomni",
                    "fsdp_size": 4,
                    "ep_size": 2,
                    "seq_len": 4096,
                    "tokens_per_gpu": n,
                    "step_ms": step_ms,
                    "tok_per_s_per_gpu": tps,
                    "status": "ok",
                    **mfu,
                }
            )

        fits = bench.fit_tokens_scaling(roofline_pts + hill_pts)
        assert len(fits) == 2
        by_key = {(f["arm"], f["fsdp_size"], f["ep_size"]): f for f in fits}

        r_fit = by_key[("invariant_veomni", 8, 8)]
        assert r_fit["status"] == "ok"
        assert r_fit["t0_ms"] == pytest.approx(250.0, abs=0.5)
        assert r_fit["asym_tok_per_s_per_gpu"] == pytest.approx(12500.0, rel=1e-3)
        assert r_fit["n_half"] == pytest.approx(3125, rel=0.02)
        assert r_fit["n_90"] == pytest.approx(28125, rel=0.02)
        assert r_fit["r2_step_ms"] > 0.99999
        assert r_fit["hill_alpha"] == pytest.approx(1.0, abs=0.03)
        assert r_fit["hill_r2_mfu"] > 0.9999

        h_fit = by_key[("native_veomni", 4, 2)]
        assert h_fit["status"] == "ok"
        assert h_fit["hill_alpha"] == pytest.approx(1.6, abs=0.02)
        assert h_fit["hill_asym_mfu_effective_pct"] == pytest.approx(40.0, abs=0.15)
        assert h_fit["hill_n_half"] == pytest.approx(12000, rel=0.02)
        assert h_fit["hill_r2_mfu"] > 0.99999
        assert h_fit["hill_mape_mfu_pct"] < 0.1


class TestResolveTorchrunBin:
    def test_resolve_torchrun_bin_ignores_symlink_escape(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Symlinked uv python interpreters must still spawn workers inside the active venv."""
        real_dir = tmp_path / "uv_python" / "bin"
        real_dir.mkdir(parents=True)
        real_python = real_dir / "python3.12"
        real_python.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")

        venv_bin = tmp_path / "rl_v32" / "bin"
        venv_bin.mkdir(parents=True)
        venv_python = venv_bin / "python"
        venv_python.symlink_to(real_python)

        other_bin = tmp_path / "other-venv" / "bin"
        other_bin.mkdir(parents=True)
        other_torchrun = other_bin / "torchrun"
        other_torchrun.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        other_torchrun.chmod(0o755)

        monkeypatch.setattr(sys, "executable", str(venv_python))
        monkeypatch.setenv("PATH", str(other_bin))

        cmd = bench._resolve_torchrun_bin()
        assert cmd == [str(venv_python), "-m", "torch.distributed.run"]


class TestZeroGradOptimizerHelper:
    def test_zero_grad_optimizer_handles_regular_no_kwarg_and_multi_optimizer(self) -> None:
        import torch
        from veomni.optim.optimizer import MultiOptimizer

        # 1. Regular optimizer accepting set_to_none keyword
        regular_calls: list[bool] = []

        class _RegularOpt:
            def zero_grad(self, set_to_none: bool = True) -> None:
                regular_calls.append(set_to_none)

        bench._zero_grad_optimizer(_RegularOpt(), set_to_none=True)
        bench._zero_grad_optimizer(_RegularOpt(), set_to_none=False)
        assert regular_calls == [True, False]

        # 2. MultiOptimizer-like wrapper exposing only zero_grad(self) (no set_to_none, no optimizers_dict)
        no_kwarg_calls = 0

        class _NoKwargOpt:
            def zero_grad(self) -> None:
                nonlocal no_kwarg_calls
                no_kwarg_calls += 1

        bench._zero_grad_optimizer(_NoKwargOpt(), set_to_none=True)
        assert no_kwarg_calls == 1

        # 3. Container with optimizers_dict holding mixed regular + no-kwarg sub-optimizers
        leaf_regular_calls: list[bool] = []
        leaf_no_kwarg_calls = 0

        class _LeafRegular:
            def zero_grad(self, set_to_none: bool = True) -> None:
                leaf_regular_calls.append(set_to_none)

        class _LeafNoKwarg:
            def zero_grad(self) -> None:
                nonlocal leaf_no_kwarg_calls
                leaf_no_kwarg_calls += 1

        class _FakeMultiOpt:
            def __init__(self) -> None:
                self.optimizers_dict = {"ep": _LeafRegular(), "non_ep": _LeafNoKwarg()}

            def zero_grad(self) -> None:
                raise AssertionError("Container should dispatch through optimizers_dict leaves")

        bench._zero_grad_optimizer(_FakeMultiOpt(), set_to_none=True)
        assert leaf_regular_calls == [True]
        assert leaf_no_kwarg_calls == 1

        # 4. Real VeOmni MultiOptimizer wrapping real torch.optim.AdamW leaves clears grads to None
        mod = torch.nn.Sequential(torch.nn.Linear(4, 4, bias=False), torch.nn.Linear(4, 2, bias=False))
        opt_ep = torch.optim.AdamW([mod[0].weight], lr=1e-3)
        opt_non_ep = torch.optim.AdamW([mod[1].weight], lr=1e-3)
        multi_opt = MultiOptimizer(
            mod,
            {"ep": opt_ep, "non_extra_parallel": opt_non_ep},
            key_names=["ep", "non_extra_parallel"],
        )

        # Direct call with set_to_none=True reproduces the upstream MultiOptimizer TypeError.
        with pytest.raises(TypeError, match="set_to_none"):
            multi_opt.zero_grad(set_to_none=True)  # type: ignore[call-arg]

        loss = mod(torch.randn(2, 4)).sum()
        loss.backward()
        assert mod[0].weight.grad is not None
        assert mod[1].weight.grad is not None

        bench._zero_grad_optimizer(multi_opt, set_to_none=True)
        assert mod[0].weight.grad is None
        assert mod[1].weight.grad is None

        # Verify set_to_none=False zeroes tensors in place across all MultiOptimizer leaves.
        loss = mod(torch.randn(2, 4)).sum()
        loss.backward()
        bench._zero_grad_optimizer(multi_opt, set_to_none=False)
        assert mod[0].weight.grad is not None and torch.equal(
            mod[0].weight.grad, torch.zeros_like(mod[0].weight)
        )
        assert mod[1].weight.grad is not None and torch.equal(
            mod[1].weight.grad, torch.zeros_like(mod[1].weight)
        )


# ---------------------------------------------------------------------------
# 5. Standardized Multi-Length --suite custom|quick|long Contract Tests
# ---------------------------------------------------------------------------


class TestMultiLengthSuites:
    @pytest.mark.parametrize(
        "profile,suite,expected_pairs,expected_default_ep",
        [
            ("qwen35", "quick", [(4096, 65536), (32768, 65536)], [1]),
            (
                "qwen35",
                "long",
                [
                    (4096, 65536),
                    (32768, 65536),
                    (65536, 262144),
                    (131072, 262144),
                    (262144, 262144),
                ],
                [1],
            ),
            ("qwen38", "quick", [(4096, 16384), (4096, 32768)], [8]),
            (
                "qwen38",
                "long",
                [(4096, 16384), (4096, 32768), (4096, 65536), (32768, 65536)],
                [8],
            ),
            ("gemma4", "quick", [(4096, 32768), (4096, 65536)], [1]),
            ("gemma4", "long", [(4096, 65536), (32768, 65536), (65536, 131072)], [1]),
        ],
    )
    def test_suite_dry_run_matrices_flops_and_schema(
        self,
        tmp_path: Path,
        profile: str,
        suite: str,
        expected_pairs: list[tuple[int, int]],
        expected_default_ep: list[int],
    ) -> None:
        ckpt_dir = _write_synthetic_checkpoint(tmp_path, profile)
        json_out = tmp_path / f"suite_{profile}_{suite}.json"
        md_out = tmp_path / f"suite_{profile}_{suite}.md"

        rc = bench.main(
            [
                "--model",
                str(ckpt_dir),
                "--model-profile",
                profile,
                "--arm",
                "both",
                "--suite",
                suite,
                "--seed",
                "123",
                "--gpus",
                "0,1,2,3,4,5,6,7",
                "--json",
                str(json_out),
                "--markdown",
                str(md_out),
                "--dry-run",
            ]
        )
        assert rc == 0
        payload = json.loads(json_out.read_text(encoding="utf-8"))
        assert payload["status"] == "dry_run_ok"
        assert payload["config"]["suite"] == suite
        assert payload["config"]["seed"] == 123
        assert payload["config"]["ep_sizes"] == expected_default_ep
        assert [
            (int(sp["seq_len"]), int(sp["tokens_per_gpu"]))
            for sp in payload["config"]["sweep_points"]
        ] == expected_pairs

        # 2 arms x len(expected_pairs) points, each carrying its own seq_len, seed & GFLOPs/tok.
        assert len(payload["points"]) == 2 * len(expected_pairs)
        assert len(payload["arm_comparisons"]) == len(expected_pairs)
        unique_seq_lens = sorted({s for s, _ in expected_pairs})
        assert sorted(int(k) for k in payload["flops_by_seq_len"]) == unique_seq_lens

        for pt in payload["points"]:
            expected_fl = bench.compute_active_flops_per_token(
                ckpt_dir,
                seq_len=int(pt["seq_len"]),
                grad_ckpt=True,
                packed_seq_lengths=pt["packed_seq_lengths"],
            )
            assert pt["seed"] == 123
            assert pt["effective_flops_per_token"] == pytest.approx(
                expected_fl["effective_flops_per_token"]
            )
            assert pt["hardware_flops_per_token"] == pytest.approx(
                expected_fl["hardware_flops_per_token"]
            )
            assert pt["effective_gflops_per_token"] == pytest.approx(
                expected_fl["effective_gflops_per_token"]
            )
            assert pt["hardware_gflops_per_token"] == pytest.approx(
                expected_fl["hardware_gflops_per_token"]
            )

        md = md_out.read_text(encoding="utf-8")
        assert f"`suite={suite}`" in md
        assert "`seed=123`" in md
        assert "| Arm | FSDP | EP | ep_fsdp | seq_len | tok/GPU | Seqs | GFLOPs/tok (6N/8N) |" in md
        assert "| EP | seq_len | tok/GPU |" in md
        if len(unique_seq_lens) > 1:
            assert "### Per-`seq_len` FLOPs/Token Matrix" in md
        if profile == "qwen38" and suite == "long":
            assert "--async-activation-offload" in md

    def test_suite_respects_explicit_ep_sizes_and_custom_default_backward_compat(
        self,
        tmp_path: Path,
    ) -> None:
        ckpt_q38 = _write_synthetic_checkpoint(tmp_path, "qwen38")
        parser = bench.build_parser()

        # Default --suite is custom and respects explicit --ep-sizes 1 on qwen38.
        args_custom = parser.parse_args(
            [
                "--model", str(ckpt_q38), "--model-profile", "qwen38",
                "--ep-sizes", "1", "--seq-len", "8192", "--tokens-per-gpu", "8192,16384",
                "--gpus", "0,1,2,3,4,5,6,7", "--dry-run",
            ]
        )
        cfg_custom = bench.validate_args(args_custom)
        assert cfg_custom["suite"] == "custom"
        assert cfg_custom["ep_sizes"] == [1]
        assert cfg_custom["sweep_points"] == [
            {"seq_len": 8192, "tokens_per_gpu": 8192},
            {"seq_len": 8192, "tokens_per_gpu": 16384},
        ]

        # Explicit --ep-sizes 1,8 overrides profile default on --suite quick.
        args_quick = parser.parse_args(
            [
                "--model", str(ckpt_q38), "--model-profile", "qwen38",
                "--suite", "quick", "--ep-sizes", "1,8",
                "--gpus", "0,1,2,3,4,5,6,7", "--dry-run",
            ]
        )
        cfg_quick = bench.validate_args(args_quick)
        assert cfg_quick["ep_sizes"] == [1, 8]
        assert cfg_quick["sweep_points"] == [
            {"seq_len": 4096, "tokens_per_gpu": 16384},
            {"seq_len": 4096, "tokens_per_gpu": 32768},
        ]

        # On 4 GPUs without --ep-sizes, qwen38 falls back safely to EP=1 (8 does not divide 4).
        args_4gpu = parser.parse_args(
            [
                "--model", str(ckpt_q38), "--model-profile", "qwen38",
                "--suite", "quick", "--gpus", "0,1,2,3", "--dry-run",
            ]
        )
        cfg_4gpu = bench.validate_args(args_4gpu)
        assert cfg_4gpu["ep_sizes"] == [1]

    def test_multi_seq_len_per_point_mfu_knee_grouping_and_breakdown_seq_len(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        ckpt_q35 = _write_synthetic_checkpoint(tmp_path, "qwen35")
        raw_cfg = bench.load_model_config_dict(ckpt_q35)
        fl_4k = bench.compute_active_flops_per_token(raw_cfg, seq_len=4096, grad_ckpt=True)
        fl_32k = bench.compute_active_flops_per_token(raw_cfg, seq_len=32768, grad_ckpt=True)
        fl_256k = bench.compute_active_flops_per_token(raw_cfg, seq_len=262144, grad_ckpt=True)
        assert fl_256k["effective_flops_per_token"] > fl_32k["effective_flops_per_token"] > fl_4k["effective_flops_per_token"]

        # Simulated multi-seq_len measured sweep where 4K@64K and 32K@64K share tpg=65536,
        # and 256K@256K has lower tok/s/GPU due to quadratic attention yet HIGHER MFU!
        sim_points: list[dict[str, Any]] = []
        sim_specs = [
            ("native_veomni", 4096, 65536, 15000.0, fl_4k),
            ("native_veomni", 32768, 65536, 13000.0, fl_32k),
            ("native_veomni", 262144, 262144, 10000.0, fl_256k),
            ("invariant_veomni", 4096, 65536, 21000.0, fl_4k),
            ("invariant_veomni", 32768, 65536, 17000.0, fl_32k),
            ("invariant_veomni", 262144, 262144, 11000.0, fl_256k),
        ]
        for arm, seq_len, tpg, tps, fl in sim_specs:
            step_ms = 1000.0 * tpg / tps
            mfu = bench.compute_mfu(
                tokens_per_gpu_per_sec=tps,
                effective_flops_per_token=fl["effective_flops_per_token"],
                hardware_flops_per_token=fl["hardware_flops_per_token"],
            )
            sim_points.append(
                {
                    "arm": arm,
                    "ep_size": 1,
                    "fsdp_size": 8,
                    "world_size": 8,
                    "seq_len": seq_len,
                    "tokens_per_gpu": tpg,
                    "seed": 42,
                    "num_packed_seqs": tpg // seq_len,
                    "effective_flops_per_token": fl["effective_flops_per_token"],
                    "effective_gflops_per_token": fl["effective_gflops_per_token"],
                    "hardware_flops_per_token": fl["hardware_flops_per_token"],
                    "hardware_gflops_per_token": fl["hardware_gflops_per_token"],
                    "status": "ok",
                    "fwd_ms": round(step_ms * 0.3, 2),
                    "bwd_ms": round(step_ms * 0.7, 2),
                    "opt_ms": 0.0,
                    "step_ms": round(step_ms, 2),
                    "tok_per_s_per_gpu": tps,
                    "total_tok_per_s": tps * 8.0,
                    "peak_mem_alloc_gib": 50.0,
                    **mfu,
                }
            )

        # Verify 256K@256K MFU uses 256K FLOPs (strictly higher than stale 4K-FLOPs MFU AND
        # strictly higher than 4K@64K MFU despite lower tok/s/GPU).
        inv_4k = next(p for p in sim_points if p["arm"] == "invariant_veomni" and p["seq_len"] == 4096)
        inv_256k = next(p for p in sim_points if p["arm"] == "invariant_veomni" and p["seq_len"] == 262144)
        stale_4k_mfu = bench.compute_mfu(
            tokens_per_gpu_per_sec=inv_256k["tok_per_s_per_gpu"],
            effective_flops_per_token=fl_4k["effective_flops_per_token"],
            hardware_flops_per_token=fl_4k["hardware_flops_per_token"],
        )
        assert inv_256k["mfu_effective_pct"] > stale_4k_mfu["mfu_effective_pct"] * 2.0
        assert inv_256k["mfu_effective_pct"] > inv_4k["mfu_effective_pct"]
        assert inv_256k["mfu_hardware_pct"] > inv_4k["mfu_hardware_pct"]

        # Arm comparisons must NOT collide on (ep=1, tpg=65536) across seq_len=4096 vs 32768.
        comps = bench.build_arm_comparisons(sim_points)
        assert len(comps) == 3
        assert [(c["seq_len"], c["tokens_per_gpu"]) for c in comps] == [
            (4096, 65536),
            (32768, 65536),
            (262144, 262144),
        ]

        # Saturation knees must be grouped per (arm, ep_size, seq_len) -> 6 distinct entries,
        # never comparing 256K throughput against 4K throughput.
        knees = bench.detect_saturation_knee(sim_points, threshold=0.90)
        assert len(knees) == 6
        assert all(k["measured_points"] == 1 and k["saturated"] is False for k in knees)
        assert sorted({(k["arm"], k["seq_len"]) for k in knees}) == [
            ("invariant_veomni", 4096),
            ("invariant_veomni", 32768),
            ("invariant_veomni", 262144),
            ("native_veomni", 4096),
            ("native_veomni", 32768),
            ("native_veomni", 262144),
        ]

        bd = bench.aggregate_gpu_kernel_breakdown(
            [
                {
                    "key": "flash_bwd_sm100_fa4",
                    "device_type": "CUDA",
                    "self_device_time_total": 24_000_000.0,
                    "count": 10,
                }
            ],
            wall_ms=36_000.0,
            arm="invariant_veomni",
            ep_size=1,
            seq_len=262144,
            tokens_per_gpu=262144,
        )
        assert bd["seq_len"] == 262144
        assert bd["tokens_per_gpu"] == 262144

        plan = bench.build_benchmark_plan(
            bench.build_parser().parse_args(
                [
                    "--model", str(ckpt_q35), "--model-profile", "qwen35",
                    "--arm", "both", "--suite", "long", "--gpus", "0,1,2,3,4,5,6,7", "--dry-run",
                ]
            )
        )
        plan["status"] = "ok"
        plan["dry_run"] = False
        plan["points"] = sim_points
        plan["arm_comparisons"] = comps
        plan["knees"] = knees
        plan["profile_breakdowns"] = [bd]
        md = bench.render_markdown_report(plan)
        assert "seq_len=`262144`, tok/GPU=`262144`" in md
        assert "n/a (1 pt)" in md

        # Verify _launch_torchrun_slice forwards --suite to the worker subprocess.
        captured_cmds: list[list[str]] = []

        def _fake_run(cmd, **kwargs):
            captured_cmds.append(list(cmd))
            out_idx = cmd.index("--json") + 1
            Path(cmd[out_idx]).write_text(
                json.dumps({"schema_version": 1, "status": "ok", "points": [], "profile_breakdowns": []}),
                encoding="utf-8",
            )
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        monkeypatch.setattr(bench.subprocess, "run", _fake_run)
        args = bench.build_parser().parse_args(
            [
                "--model", str(ckpt_q35), "--model-profile", "qwen35",
                "--suite", "long", "--gpus", "0,1,2,3,4,5,6,7",
            ]
        )
        cfg = bench.validate_args(args)
        bench._launch_torchrun_slice(args, cfg, arm="invariant_veomni", ep_size=1)
        assert len(captured_cmds) == 1
        assert "--suite" in captured_cmds[0]
        assert captured_cmds[0][captured_cmds[0].index("--suite") + 1] == "long"


class TestMultiNodePlanAndBreakdownMetadata:
    def test_nnodes_4_dry_run_32gpu_fsdp_x_ep_plan(self, tmp_path: Path) -> None:
        ckpt_dir = _write_synthetic_checkpoint(tmp_path, "qwen38")
        parser = bench.build_parser()
        args = parser.parse_args(
            [
                "--model", str(ckpt_dir),
                "--model-profile", "qwen38",
                "--arm", "both",
                "--nnodes", "4",
                "--gpus", "0,1,2,3,4,5,6,7",
                "--fsdp-sizes", "32,16,8",
                "--ep-sizes", "1,2,4,8,16",
                "--tokens-per-gpu", "4096,8192",
                "--seq-len", "4096",
                "--dry-run",
            ]
        )
        plan = bench.run_benchmark(args)
        assert plan["status"] == "dry_run_ok"
        assert plan["config"]["nnodes"] == 4
        assert plan["config"]["world_size"] == 32
        # FSDP=32 pairs w/ all 5 EPs; FSDP=16 pairs w/ EP=1,2,4,8,16; FSDP=8 pairs w/ EP=1,2,4,8 -> 14 per arm * 2 arms = 28 slices.
        assert len(plan["slices"]) == 28
        slice_keys = {(s["arm"], s["fsdp_size"], s["ep_size"], s["ep_fsdp_size"], s["dp_replicate_size"]) for s in plan["slices"]}
        assert ("invariant_veomni", 32, 8, 4, 1) in slice_keys
        assert ("invariant_veomni", 16, 16, 1, 2) in slice_keys
        assert ("invariant_veomni", 8, 8, 1, 4) in slice_keys
        assert all(s["ep_size"] <= s["fsdp_size"] for s in plan["slices"])

    def test_breakdown_metadata_renders_world_and_fsdp_headers(self, tmp_path: Path) -> None:
        ckpt_dir = _write_synthetic_checkpoint(tmp_path, "qwen38")
        parser = bench.build_parser()
        args = parser.parse_args(
            [
                "--model", str(ckpt_dir),
                "--model-profile", "qwen38",
                "--arm", "invariant_veomni",
                "--nnodes", "4",
                "--gpus", "0,1,2,3,4,5,6,7",
                "--fsdp-sizes", "32,8",
                "--ep-sizes", "8",
                "--tokens-per-gpu", "4096",
                "--dry-run",
            ]
        )
        plan = bench.run_benchmark(args)
        events = [
            {"key": "nvjet_sm100_gemm_bf16", "device_type": "CUDA", "self_device_time_total": 1_000_000.0, "count": 100}
        ]
        bd32 = bench.aggregate_gpu_kernel_breakdown(
            events, wall_ms=1200.0, arm="invariant_veomni", ep_size=8, fsdp_size=32, world_size=32, tokens_per_gpu=4096
        )
        bd8 = bench.aggregate_gpu_kernel_breakdown(
            events, wall_ms=1300.0, arm="invariant_veomni", ep_size=8, fsdp_size=8, world_size=32, tokens_per_gpu=4096
        )
        assert bd32["fsdp_size"] == 32 and bd32["world_size"] == 32
        plan["profile_breakdowns"] = [bd32, bd8]
        md = bench.render_markdown_report(plan)
        assert "### arm=`invariant_veomni`, world=`32`, FSDP=`32`, EP=`8`, tok/GPU=`4096`" in md
        assert "### arm=`invariant_veomni`, world=`32`, FSDP=`8`, EP=`8`, tok/GPU=`4096`" in md

    def test_nnodes_below_1_rejected(self, tmp_path: Path) -> None:
        ckpt_dir = _write_synthetic_checkpoint(tmp_path, "qwen38")
        parser = bench.build_parser()
        args = parser.parse_args(
            ["--model", str(ckpt_dir), "--nnodes", "0", "--gpus", "0,1,2,3,4,5,6,7", "--dry-run"]
        )
        with pytest.raises(ValueError, match="--nnodes"):
            bench.validate_args(args)


class TestProjectedOomGuard:
    def test_qwen38_ep8_16k_to_32k_not_false_skipped_with_steady_base_alloc(self) -> None:
        """Post-step-1 steady_base_alloc_gib separates fixed pools/AdamW from per-token slope."""
        total_gpu_gib = 178.35
        # Real B200 Qwen3.8 EP=8 16K peak is 137.92 GiB alloc / 167.06 GiB reserved,
        # while 32K fits comfortably at 145.00 GiB alloc / 175.66 GiB reserved.
        history = {4096: [(16384, 137.92, 167.06)]}
        assert (
            bench._check_projected_oom(
                tpg=32768,
                seq_len=4096,
                history_by_seq_len=history,
                steady_base_alloc_gib=121.0,
                total_gpu_gib=total_gpu_gib,
            )
            is None
        )

        # Genuine single-point OOM (e.g. 16K hits 155 GiB above 121 GiB base -> 189 GiB at 32K) is caught.
        oom_msg = bench._check_projected_oom(
            tpg=32768,
            seq_len=4096,
            history_by_seq_len={4096: [(16384, 155.0, 170.0)]},
            steady_base_alloc_gib=121.0,
            total_gpu_gib=total_gpu_gib,
        )
        assert oom_msg is not None and "projected_oom" in oom_msg

    def test_slope_history_isolated_per_seq_len_and_two_point_oom_caught(self) -> None:
        """Distinct seq_len buckets never bleed slopes, while real 2-point OOMs are still gated."""
        total_gpu_gib = 178.35
        history = {
            4096: [
                (32768, 144.97, 155.97),
                (65536, 157.96, 170.73),
            ]
        }
        # Same seq_len=4096 extrapolating 32K->64K->128K predicts 183.94 GiB > cap -> skipped.
        oom_128k = bench._check_projected_oom(
            tpg=131072,
            seq_len=4096,
            history_by_seq_len=history,
            steady_base_alloc_gib=120.0,
            total_gpu_gib=total_gpu_gib,
        )
        assert oom_128k is not None and "seq_len=4096" in oom_128k

        # Switching to a new seq_len=32768 has no history in its bucket -> never blocked by 4096 slope.
        assert (
            bench._check_projected_oom(
                tpg=131072,
                seq_len=32768,
                history_by_seq_len=history,
                steady_base_alloc_gib=120.0,
                total_gpu_gib=total_gpu_gib,
            )
            is None
        )

        # Two-point 8K->16K Qwen3.8 EP=8 (128.94 -> 137.92) predicting 32K (155.88 GiB) is allowed.
        assert (
            bench._check_projected_oom(
                tpg=32768,
                seq_len=4096,
                history_by_seq_len={4096: [(8192, 128.94, 150.97), (16384, 137.92, 167.14)]},
                steady_base_alloc_gib=120.0,
                total_gpu_gib=total_gpu_gib,
            )
            is None
        )

        # Two-point high-reservation runaway (r1=175.44 -> est_resv=192.04) at 64K without offload is caught.
        oom_resv = bench._check_projected_oom(
            tpg=65536,
            seq_len=4096,
            history_by_seq_len={4096: [(16384, 137.92, 167.14), (32768, 145.00, 175.44)]},
            steady_base_alloc_gib=120.0,
            total_gpu_gib=total_gpu_gib,
        )
        assert oom_resv is not None and "projected_oom" in oom_resv

    def test_measure_module_cuda_grad_gib_deduplicates_storages_and_dtensor(self) -> None:
        """_measure_module_cuda_grad_gib unwraps DTensor locals and counts shared storages once."""
        import torch

        class _FakeDTensor:
            def __init__(self, local: torch.Tensor) -> None:
                self._local = local

            def to_local(self) -> torch.Tensor:
                return self._local

        class _FakeParam:
            def __init__(self, grad: object) -> None:
                self.grad = grad

        class _FakeModule:
            def __init__(self, params: list[_FakeParam]) -> None:
                self._params = params

            def parameters(self) -> list[_FakeParam]:
                return self._params

        # 2 MiB + 4 MiB unique storages; aliased view and None grad must not inflate total.
        base_buf = torch.empty(1024 * 1024, dtype=torch.bfloat16)  # 2 MiB
        alias_view = base_buf[: 512 * 1024]
        dtensor_buf = torch.empty(1024 * 1024, dtype=torch.float32)  # 4 MiB
        mod = _FakeModule(
            [
                _FakeParam(base_buf),
                _FakeParam(alias_view),
                _FakeParam(_FakeDTensor(dtensor_buf)),
                _FakeParam(None),
            ]
        )
        expected_gib = float(base_buf.untyped_storage().nbytes() + dtensor_buf.untyped_storage().nbytes()) / float(
            1024**3
        )
        measured_gib = bench._measure_module_cuda_grad_gib(mod, _require_cuda=False)
        assert abs(measured_gib - expected_gib) < 1e-12

    def test_real_b200_backtest_single_point_and_threshold_split(self) -> None:
        """Verify 1-point (1.00x) vs 2-point (0.94x) gates across real B200 Q38/Q35/G4 data."""
        total_gpu_gib = 178.35

        # 1. Qwen3.8 EP=8 16K (137.96 GiB) with post-bwd steady base ~118.0 GiB (weights 58.91 + grads 59.09):
        #    32K extrapolates 157.92 GiB <= 178.35 -> allowed (real 32K = 145.08 GiB);
        #    64K extrapolates 197.84 GiB > 178.35 -> blocked (real 64K OOMs without offload).
        q38_h = {4096: [(16384, 137.96, 167.94)]}
        assert (
            bench._check_projected_oom(
                tpg=32768,
                seq_len=4096,
                history_by_seq_len=q38_h,
                steady_base_alloc_gib=118.0,
                total_gpu_gib=total_gpu_gib,
            )
            is None
        )
        q38_64k = bench._check_projected_oom(
            tpg=65536,
            seq_len=4096,
            history_by_seq_len=q38_h,
            steady_base_alloc_gib=118.0,
            total_gpu_gib=total_gpu_gib,
        )
        assert q38_64k is not None and "projected_oom" in q38_64k

        # 2. Qwen3.5 EP=1 4K@64K (49.81 GiB, steady base ~37.0 GiB): 128K/256K allowed;
        #    --no-grad-ckpt 32K (132.43 GiB, steady base 37.0 GiB) -> 49K (180.15 > 178.35) blocked (real OOM).
        q35_h = {4096: [(65536, 49.81, 71.01)]}
        for target_tpg in (131072, 262144):
            assert (
                bench._check_projected_oom(
                    tpg=target_tpg,
                    seq_len=4096,
                    history_by_seq_len=q35_h,
                    steady_base_alloc_gib=37.0,
                    total_gpu_gib=total_gpu_gib,
                )
                is None
            )
        q35_nogc_49k = bench._check_projected_oom(
            tpg=49152,
            seq_len=8192,
            history_by_seq_len={8192: [(32768, 132.43, 160.68)]},
            steady_base_alloc_gib=37.0,
            total_gpu_gib=total_gpu_gib,
        )
        assert q35_nogc_49k is not None and "projected_oom" in q35_nogc_49k

        # 3. Gemma 4 EP=1 4K@32K (41.07 GiB, steady base ~34.9 GiB) -> 64K (47.24 GiB, real 47.22 GiB) allowed.
        assert (
            bench._check_projected_oom(
                tpg=65536,
                seq_len=4096,
                history_by_seq_len={4096: [(32768, 41.07, 57.72)]},
                steady_base_alloc_gib=34.9,
                total_gpu_gib=total_gpu_gib,
            )
            is None
        )

        # 4. Verify 1-point 1.00x (178.35 GiB) vs 2-point 0.94x (167.65 GiB) cap for est_alloc=172.0 GiB:
        #    1-point: 120 -> 146 @ 16K => 32K est = 172.0 GiB (<= 178.35 -> allowed).
        assert (
            bench._check_projected_oom(
                tpg=32768,
                seq_len=4096,
                history_by_seq_len={4096: [(16384, 146.0, 165.0)]},
                steady_base_alloc_gib=120.0,
                total_gpu_gib=total_gpu_gib,
            )
            is None
        )
        #    2-point: (8K, 133) -> (16K, 146) => 32K est = 172.0 GiB (> 167.65 -> caught).
        two_pt_msg = bench._check_projected_oom(
            tpg=32768,
            seq_len=4096,
            history_by_seq_len={4096: [(8192, 133.0, 150.0), (16384, 146.0, 165.0)]},
            steady_base_alloc_gib=120.0,
            total_gpu_gib=total_gpu_gib,
        )
        assert two_pt_msg is not None and "projected_oom" in two_pt_msg


class TestReshardAfterForwardPolicy:
    def test_cli_and_plan_reshard_after_forward_modes(self, tmp_path: Path) -> None:
        model_dir = tmp_path / "q38"
        model_dir.mkdir()
        (model_dir / "config.json").write_text(json.dumps(_synthetic_qwen38_config()), encoding="utf-8")

        for mode in ("all", "experts_only", "none"):
            args = bench.build_parser().parse_args(
                [
                    "--model",
                    str(model_dir),
                    "--model-profile",
                    "qwen38",
                    "--reshard-after-forward",
                    mode,
                    "--dry-run",
                ]
            )
            plan = bench.build_benchmark_plan(args)
            assert plan["config"]["reshard_after_forward"] == mode
            assert f"`reshard_after_forward={mode}`" in plan["markdown"]

    def test_apply_reshard_after_forward_policy_preserves_root_and_separates_experts(self) -> None:
        import torch
        import torch.nn as nn

        class _FakeFSDPModule(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.reshard_calls: list[bool] = []

            def set_reshard_after_forward(self, flag: bool) -> None:
                self.reshard_calls.append(bool(flag))

        root = _FakeFSDPModule()
        layer0 = _FakeFSDPModule()
        experts0 = _FakeFSDPModule()
        experts0.gate_up_proj = nn.Parameter(torch.empty((4, 8, 8)))
        layer0.mlp = nn.Module()
        layer0.mlp.experts = experts0
        root.layers = nn.ModuleList([layer0])

        # 'all' is a no-op
        res_all = bench._apply_reshard_after_forward_policy(root, "all")
        assert res_all == {"policy": "all", "reshard_true": 0, "reshard_false": 0}
        assert root.reshard_calls == []
        assert layer0.reshard_calls == []
        assert experts0.reshard_calls == []

        # 'experts_only' keeps experts True, disables dense decoder layer, leaves root untouched
        res_exp = bench._apply_reshard_after_forward_policy(root, "experts_only")
        assert res_exp == {"policy": "experts_only", "reshard_true": 1, "reshard_false": 1}
        assert root.reshard_calls == []
        assert layer0.reshard_calls == [False]
        assert experts0.reshard_calls == [True]

        # 'none' disables reshard on both dense decoder layer and experts, leaves root untouched
        res_none = bench._apply_reshard_after_forward_policy(root, "none")
        assert res_none == {"policy": "none", "reshard_true": 0, "reshard_false": 2}
        assert root.reshard_calls == []
        assert layer0.reshard_calls == [False, False]
        assert experts0.reshard_calls == [True, False]


# ---------------------------------------------------------------------------
# 6. Gemma 4 Invariant Meta-Init & VeOmni _dispatch_buffer Compatibility
# ---------------------------------------------------------------------------


def _make_tiny_gemma4_hf_config() -> Any:
    import torch
    from transformers.models.gemma4.configuration_gemma4 import (
        Gemma4Config,
        Gemma4TextConfig,
        Gemma4VisionConfig,
    )

    text_cfg = Gemma4TextConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_global_key_value_heads=2,
        head_dim=16,
        global_head_dim=32,
        enable_moe_block=True,
        num_experts=4,
        top_k_experts=2,
        moe_intermediate_size=32,
        sliding_window=32,
        hidden_size_per_layer_input=0,
        num_kv_shared_layers=0,
        attention_k_eq_v=True,
        attention_bias=False,
        use_double_wide_mlp=False,
        hidden_activation="gelu_pytorch_tanh",
        final_logit_softcapping=30.0,
        use_bidirectional_attention="vision",
        layer_types=["sliding_attention", "full_attention"],
        dtype=torch.bfloat16,
    )
    vision_cfg = Gemma4VisionConfig(
        hidden_size=1152,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=16,
        num_key_value_heads=16,
        head_dim=72,
        dtype=torch.bfloat16,
    )
    return Gemma4Config(
        architectures=["Gemma4ForConditionalGeneration"],
        text_config=text_cfg,
        vision_config=vision_cfg,
        dtype=torch.bfloat16,
    )


def _make_full_geometry_gemma4_hf_config() -> Any:
    """Full 30-layer Gemma 4 26B-A4B config for fast meta-parameter-only hook verification."""
    import torch
    from transformers.models.gemma4.configuration_gemma4 import (
        Gemma4Config,
        Gemma4TextConfig,
        Gemma4VisionConfig,
    )

    # 25 sliding + 5 global layers (every 6th layer is full_attention).
    layer_types = [
        "full_attention" if (idx + 1) % 6 == 0 else "sliding_attention"
        for idx in range(30)
    ]
    text_cfg = Gemma4TextConfig(
        vocab_size=262144,
        hidden_size=2816,
        intermediate_size=2112,
        num_hidden_layers=30,
        num_attention_heads=16,
        num_key_value_heads=8,
        num_global_key_value_heads=2,
        head_dim=256,
        global_head_dim=512,
        enable_moe_block=True,
        num_experts=128,
        top_k_experts=8,
        moe_intermediate_size=704,
        sliding_window=1024,
        hidden_size_per_layer_input=0,
        num_kv_shared_layers=0,
        attention_k_eq_v=True,
        attention_bias=False,
        use_double_wide_mlp=False,
        hidden_activation="gelu_pytorch_tanh",
        final_logit_softcapping=30.0,
        use_bidirectional_attention="vision",
        layer_types=layer_types,
        dtype=torch.bfloat16,
    )
    vision_cfg = Gemma4VisionConfig(
        hidden_size=1152,
        intermediate_size=4304,
        num_hidden_layers=27,
        num_attention_heads=16,
        num_key_value_heads=16,
        head_dim=72,
        dtype=torch.bfloat16,
    )
    return Gemma4Config(
        architectures=["Gemma4ForConditionalGeneration"],
        text_config=text_cfg,
        vision_config=vision_cfg,
        dtype=torch.bfloat16,
    )


class TestGemma4InvariantMetaInit:
    def test_gemma4_invariant_meta_init_zero_meta_buffers_and_veomni_dispatch(self) -> None:
        import torch
        from veomni.models.checkpoint.weights import (
            _dispatch_buffer,
            post_process_after_weight_loading,
        )

        from invariant_kernel.integrations.transformers.gemma4.invariant_vision import (
            install_gemma4_vllm_vision_frontend,
        )

        tiny_cfg = _make_tiny_gemma4_hf_config()
        module = bench._build_gemma4_invariant_meta_module(tiny_cfg, prepare_training=False)

        # 1. All parameters stay on meta; zero buffers on meta; tied word embeddings preserved.
        params = list(module.named_parameters())
        buffers = list(module.named_buffers())
        assert len(params) > 0
        assert len(buffers) > 0
        assert all(p.is_meta for _, p in params)
        assert all(not b.is_meta for _, b in buffers)
        assert module.get_input_embeddings().weight is module.get_output_embeddings().weight

        # 2. Text and vision RoPE inv_freq buffers are materialized exact CPU FP32.
        inv_freq_buffers = {
            name: buf.clone()
            for name, buf in module.named_buffers()
            if "inv_freq" in name
        }
        assert {
            "model.language_model.rotary_emb.full_attention_inv_freq",
            "model.language_model.rotary_emb.full_attention_original_inv_freq",
            "model.language_model.rotary_emb.sliding_attention_inv_freq",
            "model.language_model.rotary_emb.sliding_attention_original_inv_freq",
            "model.vision_tower.encoder.rotary_emb.inv_freq",
            "model.vision_tower.encoder.rotary_emb.original_inv_freq",
        }.issubset(inv_freq_buffers.keys())
        for name, buf in inv_freq_buffers.items():
            assert buf.device.type == "cpu", name
            assert buf.dtype == torch.float32, (name, buf.dtype)
            assert torch.isfinite(buf).all(), name

        # 3. Verify install_gemma4_vllm_vision_frontend's meta _gemma4_vllm_identity_weight
        #    buffer is caught & materialized by _materialize_gemma4_meta_buffers.
        install_gemma4_vllm_vision_frontend(module, strict=False)
        pre_meta = [n for n, b in module.named_buffers() if b.is_meta]
        assert any(n.endswith("_gemma4_vllm_identity_weight") for n in pre_meta)
        materialized = bench._materialize_gemma4_meta_buffers(module)
        assert any(n.endswith("_gemma4_vllm_identity_weight") for n in materialized)
        assert all(not b.is_meta for _, b in module.named_buffers())

        # Also simulate invariant router registering BF16 _gemma4_root_size_bf16.
        routers = [
            m for m in module.modules() if m.__class__.__name__ == "Gemma4TextRouter"
        ]
        assert len(routers) == 2
        for router in routers:
            router.register_buffer(
                "_gemma4_root_size_bf16",
                torch.tensor(router.scalar_root_size, dtype=torch.float32).to(torch.bfloat16),
                persistent=False,
            )

        # 4. Simulate VeOmni build_parallelize_model's model.float() + rank0_load_and_broadcast_weights
        #    buffer snapshot + to_empty() + post_process_after_weight_loading / _dispatch_buffer.
        module = module.float()
        assert all(r._gemma4_root_size_bf16.dtype == torch.float32 for r in routers)
        buffer_dict = {name: buf.clone() for name, buf in module.named_buffers()}
        module.to_empty(device="cpu")
        post_process_after_weight_loading(
            module,
            buffer_dict,
            parameter_names_left=set(),
        )
        # Direct _dispatch_buffer round-trip must also succeed for every buffer.
        for name, buf in buffer_dict.items():
            _dispatch_buffer(module, name, buf)

        # 5. Post-parallelize restore resets router._gemma4_root_size_bf16 back to BF16
        #    while keeping exact FP32 inv_freq buffers and materialized identity weights.
        restore_stats = bench._restore_gemma4_invariant_buffers(module)
        assert restore_stats["restored_router_root_size_bf16"] == 2
        assert all(not b.is_meta for _, b in module.named_buffers())
        assert all(not p.is_meta for _, p in module.named_parameters())
        assert module.get_input_embeddings().weight is module.get_output_embeddings().weight

        live_bufs = dict(module.named_buffers())
        for name, expected in inv_freq_buffers.items():
            assert live_bufs[name].dtype == torch.float32, name
            assert torch.equal(live_bufs[name], expected), name
        for router in routers:
            expected_root = torch.tensor(router.scalar_root_size, dtype=torch.float32).to(
                torch.bfloat16
            )
            assert router._gemma4_root_size_bf16.dtype == torch.bfloat16
            assert torch.equal(router._gemma4_root_size_bf16, expected_root)
        id_buf = next(
            b for n, b in module.named_buffers() if n.endswith("_gemma4_vllm_identity_weight")
        )
        assert torch.equal(id_buf, torch.ones_like(id_buf))

    def test_gemma4_invariant_random_weights_path_preserves_buffers(self) -> None:
        import torch
        from veomni.distributed.torch_parallelize import (
            _to_empty_preserving_nonpersistent_buffers,
        )

        tiny_cfg = _make_tiny_gemma4_hf_config()
        module = bench._build_gemma4_invariant_meta_module(tiny_cfg, prepare_training=False)
        inv_freq_before = {
            name: buf.clone()
            for name, buf in module.named_buffers()
            if "inv_freq" in name
        }

        module = module.float()
        _to_empty_preserving_nonpersistent_buffers(
            module,
            "cpu",
            preserve_persistent_buffers=False,
        )
        bench._reinit_gemma4_random_persistent_buffers(module)
        bench._restore_gemma4_invariant_buffers(module)

        live_bufs = dict(module.named_buffers())
        for name, expected in inv_freq_before.items():
            assert live_bufs[name].dtype == torch.float32
            assert torch.equal(live_bufs[name], expected)
        for submod in module.modules():
            if submod.__class__.__name__ == "Gemma4TextDecoderLayer":
                assert torch.equal(submod.layer_scalar, torch.ones_like(submod.layer_scalar))

    def test_gemma4_invariant_full_prepare_helper_zero_meta_buffers_and_dispatch(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import torch
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
        from transformers.models.gemma4 import modeling_gemma4
        from veomni.models.checkpoint.weights import _dispatch_buffer

        from invariant_kernel.integrations.transformers.gemma4 import (
            direct_rope,
            invariant_attention,
            modeling as gemma4_modeling,
        )

        # Preserve process-wide hooks so sibling CPU tests in the same pytest run stay isolated.
        monkeypatch.setattr(
            modeling_gemma4, "apply_rotary_pos_emb", modeling_gemma4.apply_rotary_pos_emb
        )
        monkeypatch.setattr(
            direct_rope, "_DIRECT_ROPE_SELECTED", direct_rope._DIRECT_ROPE_SELECTED
        )
        monkeypatch.setattr(
            invariant_attention,
            "_load_shared_attention_api",
            invariant_attention._load_shared_attention_api,
        )
        monkeypatch.setattr(
            invariant_attention._InvariantFrontierAttention,
            "backward",
            invariant_attention._InvariantFrontierAttention.backward,
        )
        monkeypatch.setattr(
            gemma4_modeling.Gemma4ModelWithDummyMediaZeroDependency,
            "forward",
            gemma4_modeling.Gemma4ModelWithDummyMediaZeroDependency.forward,
        )
        monkeypatch.setattr(
            modeling_gemma4.Gemma4TextModel,
            "forward",
            modeling_gemma4.Gemma4TextModel.forward,
        )
        had_triton_gqa = "triton_gqa" in ALL_ATTENTION_FUNCTIONS
        prev_triton_gqa = ALL_ATTENTION_FUNCTIONS.get("triton_gqa")
        try:
            full_cfg = _make_full_geometry_gemma4_hf_config()
            module = bench._build_gemma4_invariant_meta_module(full_cfg, prepare_training=True)

            assert all(p.is_meta for _, p in module.named_parameters())
            assert all(not b.is_meta for _, b in module.named_buffers())
            assert module.get_input_embeddings().weight is module.get_output_embeddings().weight

            inv_freq_before = {
                name: buf.clone()
                for name, buf in module.named_buffers()
                if "inv_freq" in name
            }
            assert len(inv_freq_before) == 6

            # Simulate VeOmni build_parallelize_model's model.float() + buffer snapshot/dispatch
            # without materializing 26B parameters on CPU.
            module = module.float()
            buffer_dict = {name: buf.clone() for name, buf in module.named_buffers()}
            for name, buf in buffer_dict.items():
                _dispatch_buffer(module, name, buf)

            restore_stats = bench._restore_gemma4_invariant_buffers(module)
            assert restore_stats["restored_router_root_size_bf16"] == 30

            live_bufs = dict(module.named_buffers())
            for name, expected in inv_freq_before.items():
                assert live_bufs[name].dtype == torch.float32
                assert torch.equal(live_bufs[name], expected)
            router_bufs = [
                buf
                for name, buf in live_bufs.items()
                if name.endswith("._gemma4_root_size_bf16")
            ]
            assert len(router_bufs) == 30
            assert all(buf.dtype == torch.bfloat16 for buf in router_bufs)
        finally:
            if had_triton_gqa:
                ALL_ATTENTION_FUNCTIONS["triton_gqa"] = prev_triton_gqa
            else:
                ALL_ATTENTION_FUNCTIONS.pop("triton_gqa", None)


# ---------------------------------------------------------------------------
# 7. Gemma 4 Varlen Packing Plan/Batch & --fail-on-anomalies CLI Contract
# ---------------------------------------------------------------------------


class TestGemma4VarlenAndFailOnAnomalies:
    def test_gemma4_invariant_uses_varlen_remove_padding_and_native_stays_dense(
        self,
        tmp_path: Path,
    ) -> None:
        import torch

        ckpt_dir = _write_synthetic_checkpoint(tmp_path, "gemma4")
        parser = bench.build_parser()

        # 1. invariant_veomni admits non-divisible packed lengths and marks use_remove_padding=True.
        args_inv = parser.parse_args(
            [
                "--model", str(ckpt_dir),
                "--model-profile", "gemma4",
                "--arm", "invariant_veomni",
                "--seq-len", "4096",
                "--tokens-per-gpu", "6000",
                "--gpus", "0,1,2,3",
                "--dry-run",
            ]
        )
        plan_inv = bench.run_benchmark(args_inv)
        assert plan_inv["status"] == "dry_run_ok"
        assert len(plan_inv["points"]) == 1
        assert plan_inv["points"][0]["use_remove_padding"] is True
        assert plan_inv["points"][0]["packed_seq_lengths"] == [4096, 1904]

        # 2. both arms: invariant_veomni uses varlen, native_veomni stays dense [B, seq_len].
        args_both = parser.parse_args(
            [
                "--model", str(ckpt_dir),
                "--model-profile", "gemma4",
                "--arm", "both",
                "--suite", "quick",
                "--gpus", "0,1,2,3",
                "--dry-run",
            ]
        )
        plan_both = bench.run_benchmark(args_both)
        by_arm = {}
        for pt in plan_both["points"]:
            by_arm.setdefault(pt["arm"], []).append(pt)
        assert all(pt["use_remove_padding"] is True for pt in by_arm["invariant_veomni"])
        assert all(pt["use_remove_padding"] is False for pt in by_arm["native_veomni"])

        # 3. native_veomni still rejects non-divisible (seq_len, tokens_per_gpu).
        args_bad_nat = parser.parse_args(
            [
                "--model", str(ckpt_dir),
                "--model-profile", "gemma4",
                "--arm", "native_veomni",
                "--seq-len", "4096",
                "--tokens-per-gpu", "6000",
                "--gpus", "0,1,2,3",
                "--dry-run",
            ]
        )
        with pytest.raises(ValueError, match="divisible by seq_len"):
            bench.validate_args(args_bad_nat)

        # 4. Synthetic batch builder emits packed [1, T] + cu_seq_lens + _gemma4_scoring for invariant_veomni,
        #    and dense [B, S] + attention_mask + labels for native_veomni.
        batch_inv, loss_key_inv = bench._build_synthetic_sft_batch(
            tokens_per_gpu=600,
            seq_len=256,
            vocab_size=262144,
            model_profile="gemma4",
            arm="invariant_veomni",
            device=torch.device("cpu"),
            seed=42,
        )
        assert loss_key_inv == "gemma4_scores"
        assert tuple(batch_inv["input_ids"].shape) == (1, 600)
        assert tuple(batch_inv["position_ids"].shape) == (1, 600)
        assert "attention_mask" not in batch_inv
        assert batch_inv["cu_seq_lens_q"].tolist() == [0, 256, 512, 600]
        assert batch_inv["cu_seq_lens_k"].tolist() == [0, 256, 512, 600]
        assert batch_inv["max_length_q"] == 256
        assert batch_inv["max_length_k"] == 256
        scoring = batch_inv["_gemma4_scoring"]
        assert int(scoring.indices.numel()) == 600 - 3  # omits final token of each packed seq

        batch_nat, loss_key_nat = bench._build_synthetic_sft_batch(
            tokens_per_gpu=512,
            seq_len=256,
            vocab_size=262144,
            model_profile="gemma4",
            arm="native_veomni",
            device=torch.device("cpu"),
            seed=42,
        )
        assert loss_key_nat == "loss"
        assert tuple(batch_nat["input_ids"].shape) == (2, 256)
        assert tuple(batch_nat["attention_mask"].shape) == (2, 256)
        assert "cu_seq_lens_q" not in batch_nat

    def test_fail_on_anomalies_cli_exit_code_contract(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        ckpt_dir = _write_synthetic_checkpoint(tmp_path, "gemma4")
        monkeypatch.delenv("RANK", raising=False)
        monkeypatch.delenv("LOCAL_RANK", raising=False)
        monkeypatch.delenv("WORLD_SIZE", raising=False)

        def _make_fake_report(anomalies: list[dict[str, Any]]) -> dict[str, Any]:
            return {
                "schema_version": bench.SCHEMA_VERSION,
                "status": "ok",
                "dry_run": False,
                "config": {"fail_on_anomalies": True},
                "points": [{"status": "ok"}],
                "profile_breakdowns": [{"arm": "invariant_veomni", "anomalies": anomalies}],
                "markdown": "# fake report\n",
            }

        # 1. Default (--fail-on-anomalies omitted): returns 0 even with anomalies present.
        monkeypatch.setattr(
            bench,
            "run_benchmark",
            lambda _args: _make_fake_report([{"bucket": "FA4/SWA", "severity": "warning"}]),
        )
        rc_default = bench.main(
            [
                "--model", str(ckpt_dir), "--model-profile", "gemma4",
                "--arm", "invariant_veomni", "--gpus", "0,1,2,3",
            ]
        )
        assert rc_default == 0

        # 2. --fail-on-anomalies with 0 anomalies: returns 0.
        monkeypatch.setattr(bench, "run_benchmark", lambda _args: _make_fake_report([]))
        rc_clean = bench.main(
            [
                "--model", str(ckpt_dir), "--model-profile", "gemma4",
                "--arm", "invariant_veomni", "--gpus", "0,1,2,3", "--fail-on-anomalies",
            ]
        )
        assert rc_clean == 0

        # 3. --fail-on-anomalies with >=1 anomaly: returns exit code 2 and still writes outputs.
        json_out = tmp_path / "anom_report.json"
        md_out = tmp_path / "anom_report.md"
        monkeypatch.setattr(
            bench,
            "run_benchmark",
            lambda _args: _make_fake_report([{"bucket": "FA4/SWA", "severity": "critical"}]),
        )
        rc_fail = bench.main(
            [
                "--model", str(ckpt_dir), "--model-profile", "gemma4",
                "--arm", "invariant_veomni", "--gpus", "0,1,2,3",
                "--fail-on-anomalies", "--json", str(json_out), "--markdown", str(md_out),
            ]
        )
        assert rc_fail == 2
        assert json_out.is_file() and md_out.is_file()
        assert bench.count_profile_anomalies(json.loads(json_out.read_text(encoding="utf-8"))) == 1


# ---------------------------------------------------------------------------
# 8. Qwen3.5 FP8 W8A8 Arm Validation, Dry-Run, Batching & Patch Wiring
# ---------------------------------------------------------------------------


class TestQwen35Fp8VeOmniArm:
    def test_valid_arms_and_fail_closed_validation(self, tmp_path: Path) -> None:
        assert bench.VALID_ARMS == (
            "native_veomni",
            "invariant_veomni",
            "invariant_veomni_fp8",
            "both",
        )
        assert bench._resolve_arms("both") == ["native_veomni", "invariant_veomni"]
        assert bench._resolve_arms("invariant_veomni_fp8") == ["invariant_veomni_fp8"]
        assert bench._uses_remove_padding("qwen35", "invariant_veomni_fp8") is True
        assert bench._supports_ep("qwen35", "invariant_veomni_fp8") is False
        assert bench._supports_ep("qwen38", "invariant_veomni_fp8") is True
        assert bench._supports_ep("qwen35", "invariant_veomni") is True

        ckpt_q35 = _write_synthetic_checkpoint(tmp_path, "qwen35")
        ckpt_g4 = _write_synthetic_checkpoint(tmp_path, "gemma4")
        ckpt_q38 = _write_synthetic_checkpoint(tmp_path, "qwen38")
        parser = bench.build_parser()

        # Non-FP8 profiles (gemma4) fail closed; qwen38 invariant_veomni_fp8 + EP>1 succeeds.
        args_bad_prof = parser.parse_args(
            [
                "--model",
                str(ckpt_g4),
                "--model-profile",
                "gemma4",
                "--arm",
                "invariant_veomni_fp8",
                "--gpus",
                "0,1,2,3,4,5,6,7",
                "--dry-run",
            ]
        )
        with pytest.raises(ValueError, match="invariant_veomni_fp8.*qwen35.*qwen38"):
            bench.validate_args(args_bad_prof)

        args_q38_fp8 = parser.parse_args(
            [
                "--model",
                str(ckpt_q38),
                "--model-profile",
                "qwen38",
                "--arm",
                "invariant_veomni_fp8",
                "--ep-sizes",
                "4",
                "--gpus",
                "0,1,2,3,4,5,6,7",
                "--dry-run",
            ]
        )
        cfg_q38_fp8 = bench.validate_args(args_q38_fp8)
        assert cfg_q38_fp8["arms"] == ["invariant_veomni_fp8"]
        assert cfg_q38_fp8["ep_sizes"] == [4]

        # EP > 1 fails closed for both single fsdp_size and multi --fsdp-sizes.
        for extra in (
            ["--ep-sizes", "2"],
            ["--ep-sizes", "1,4"],
            ["--fsdp-sizes", "8,4", "--ep-sizes", "1,4"],
        ):
            args_bad_ep = parser.parse_args(
                [
                    "--model",
                    str(ckpt_q35),
                    "--model-profile",
                    "qwen35",
                    "--arm",
                    "invariant_veomni_fp8",
                    "--gpus",
                    "0,1,2,3,4,5,6,7",
                    *extra,
                    "--dry-run",
                ]
            )
            with pytest.raises(ValueError, match="does not support ep_size="):
                bench.validate_args(args_bad_ep)

    def test_dry_run_quick_suite_and_comparisons(self, tmp_path: Path) -> None:
        ckpt_q35 = _write_synthetic_checkpoint(tmp_path, "qwen35")
        json_out = tmp_path / "q35_fp8_quick.json"
        md_out = tmp_path / "q35_fp8_quick.md"

        rc = bench.main(
            [
                "--model",
                str(ckpt_q35),
                "--model-profile",
                "qwen35",
                "--arm",
                "invariant_veomni_fp8",
                "--suite",
                "quick",
                "--gpus",
                "0,1,2,3,4,5,6,7",
                "--json",
                str(json_out),
                "--markdown",
                str(md_out),
                "--dry-run",
            ]
        )
        assert rc == 0
        payload = json.loads(json_out.read_text(encoding="utf-8"))
        assert payload["status"] == "dry_run_ok"
        assert payload["config"]["arms"] == ["invariant_veomni_fp8"]
        assert payload["config"]["ep_sizes"] == [1]
        assert payload["arm_comparisons"] == []
        assert len(payload["points"]) == 2
        assert all(pt["arm"] == "invariant_veomni_fp8" for pt in payload["points"])
        assert all(pt["use_remove_padding"] is True for pt in payload["points"])
        md = md_out.read_text(encoding="utf-8")
        assert "`invariant_veomni_fp8`" in md
        assert "## Native vs Invariant Arm Comparison" not in md

        # Combining native_veomni and invariant_veomni_fp8 points produces clean comparisons.
        combined_points = [
            {
                "arm": "native_veomni",
                "fsdp_size": 8,
                "ep_size": 1,
                "seq_len": 4096,
                "tokens_per_gpu": 65536,
                "num_packed_seqs": 16,
                "status": "ok",
                "step_ms": 2000.0,
                "tok_per_s_per_gpu": 32768.0,
                "mfu_effective_pct": 25.0,
                "peak_mem_alloc_gib": 90.0,
            },
            {
                "arm": "invariant_veomni_fp8",
                "fsdp_size": 8,
                "ep_size": 1,
                "seq_len": 4096,
                "tokens_per_gpu": 65536,
                "num_packed_seqs": 16,
                "status": "ok",
                "step_ms": 1800.0,
                "tok_per_s_per_gpu": 36408.9,
                "mfu_effective_pct": 27.8,
                "peak_mem_alloc_gib": 88.0,
            },
        ]
        comps = bench.build_arm_comparisons(combined_points)
        assert len(comps) == 1
        assert comps[0]["invariant_arm"] == "invariant_veomni_fp8"
        assert comps[0]["overhead_pct"] == pytest.approx(-10.0)
        payload["points"] = combined_points
        payload["arm_comparisons"] = comps
        md_cmp = bench.render_markdown_report(payload)
        assert "## Native vs Invariant Arm Comparison" in md_cmp
        assert "-10.00%" in md_cmp

    def test_synthetic_sft_batch_and_forward_installer_wire_fp8_w8a8(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import torch
        from invariant_kernel.integrations.veomni import qwen3_5 as veomni_q35

        batch, loss_key = bench._build_synthetic_sft_batch(
            tokens_per_gpu=512,
            seq_len=256,
            vocab_size=248320,
            model_profile="qwen35",
            arm="invariant_veomni_fp8",
            device=torch.device("cpu"),
            seed=42,
        )
        assert loss_key == "qwen35_scores"
        assert tuple(batch["input_ids"].shape) == (1, 512)
        assert batch["cu_seq_lens_q"].tolist() == [0, 256, 512]
        assert "_qwen35_scoring" in batch
        assert int(batch["_qwen35_scoring"].indices.numel()) == 510

        install_calls: list[dict[str, Any]] = []

        def _fake_install(module: Any, **kwargs: Any) -> dict[str, int]:
            install_calls.append({"module": module, **kwargs})
            return {}

        monkeypatch.setattr(veomni_q35, "install_qwen35_veomni_forward", _fake_install)

        sentinel = object()
        bench._install_invariant_veomni_forward(
            sentinel, model_profile="qwen35", arm="invariant_veomni", strict_census=True
        )
        bench._install_invariant_veomni_forward(
            sentinel, model_profile="qwen35", arm="invariant_veomni_fp8", strict_census=False
        )
        assert install_calls == [
            {"module": sentinel, "strict": True, "install_vision": False, "fp8_w8a8": False},
            {"module": sentinel, "strict": False, "install_vision": False, "fp8_w8a8": True},
        ]

        from invariant_kernel.integrations.veomni import qwen3_8 as veomni_q38

        q38_install_calls: list[dict[str, Any]] = []
        monkeypatch.setattr(
            veomni_q38,
            "install_qwen38_veomni_forward",
            lambda module, **kwargs: q38_install_calls.append({"module": module, **kwargs}) or {},
        )
        bench._install_invariant_veomni_forward(
            sentinel, model_profile="qwen38", arm="invariant_veomni_fp8", strict_census=True
        )
        assert q38_install_calls == [
            {"module": sentinel, "strict": True, "install_vision": False, "fp8_w8a8": True}
        ]

        # Verify end-to-end _build_veomni_model_and_optimizer routes invariant_veomni_fp8
        # through eager ops, fp8_w8a8=True, a_log FP32 protection, and RoPE CPU FP32 align.
        import veomni.distributed.parallel_state as ps
        import veomni.distributed.torch_parallelize as tp
        import veomni.models.auto as veomni_auto
        from invariant_kernel.integrations.veomni import _common as veomni_common
        from invariant_kernel.integrations.veomni import compat as veomni_compat

        ckpt_q35 = _write_synthetic_checkpoint(tmp_path, "qwen35")
        install_calls.clear()
        trace: dict[str, Any] = {
            "eager_ops_called": False,
            "a_log_called": False,
            "rope_aligned": False,
        }

        class _DummyModel(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.weight = torch.nn.Parameter(torch.zeros(2, 2))
                self.layers = [object()]
                self.config = type("Cfg", (), {"use_cache": True})()

        dummy = _DummyModel()

        monkeypatch.setattr(veomni_compat, "install_veomni_verl_compat", lambda: None)
        monkeypatch.setattr(ps, "init_parallel_state", lambda **kw: None, raising=False)
        monkeypatch.setattr(
            ps,
            "get_parallel_state",
            lambda: type("PS", (), {"fsdp_enabled": True})(),
        )

        def _fake_eager_ops() -> str:
            trace["eager_ops_called"] = True
            return "EAGER_OPS"

        def _fake_build_model(**kw: Any) -> Any:
            trace["build_kwargs"] = kw
            return dummy

        def _fake_a_logs(mod: Any) -> list[Any]:
            del mod
            trace["a_log_called"] = True
            return []

        def _fake_align_rope(mod: Any) -> None:
            del mod
            trace["rope_aligned"] = True

        monkeypatch.setattr(veomni_common, "build_veomni_eager_ops_config", _fake_eager_ops)
        monkeypatch.setattr(veomni_common, "ensure_meta_a_log_fp32", lambda mod: None)
        monkeypatch.setattr(veomni_common, "text_model", lambda mod: mod)
        monkeypatch.setattr(veomni_common, "a_log_parameters", _fake_a_logs)
        monkeypatch.setattr(veomni_auto, "build_foundation_model", _fake_build_model)
        monkeypatch.setattr(tp, "build_parallelize_model", lambda mod, **kw: mod)
        monkeypatch.setattr(bench, "_freeze_non_text_modules_symmetrically", lambda mod, **kw: None)
        monkeypatch.setattr(bench, "_align_text_rope_fp32_cpu", _fake_align_rope)

        cfg = bench.validate_args(
            bench.build_parser().parse_args(
                [
                    "--model",
                    str(ckpt_q35),
                    "--model-profile",
                    "qwen35",
                    "--arm",
                    "invariant_veomni_fp8",
                    "--gpus",
                    "0,1,2,3,4,5,6,7",
                    "--random-weights",
                    "--dry-run",
                ]
            )
        )
        mod, opt = bench._build_veomni_model_and_optimizer(
            cfg, arm="invariant_veomni_fp8", ep_size=1
        )
        assert mod is dummy and opt is None
        assert trace["eager_ops_called"] is True
        assert trace["build_kwargs"]["attn_implementation"] == "sdpa"
        assert trace["build_kwargs"]["ops_implementation"] == "EAGER_OPS"
        assert trace["a_log_called"] is True
        assert trace["rope_aligned"] is True
        assert install_calls == [
            {"module": dummy, "strict": False, "install_vision": False, "fp8_w8a8": True}
        ]


class TestGlm5StandaloneTrainContract:
    def test_glm5_mla_dsa_flops_matches_proofline_roofline_within_1pct(self) -> None:
        from tools.proofline.fsdp_offload_roofline import ModelProfile, flops_per_token

        cfg = _synthetic_glm5_config()
        profile = ModelProfile.from_hf_config(cfg, name="glm5_test")
        for seq_len in (4096, 32768):
            est = bench.compute_active_flops_per_token(cfg, seq_len=seq_len, grad_ckpt=True)
            est_nockpt = bench.compute_active_flops_per_token(cfg, seq_len=seq_len, grad_ckpt=False)
            ref_eff = flops_per_token(profile, seq_len)
            assert est["active_params_b"] == pytest.approx(41.2493, abs=0.05)
            assert est["effective_flops_per_token"] == pytest.approx(ref_eff, rel=0.01)
            assert est_nockpt["hardware_flops_per_token"] == pytest.approx(ref_eff, rel=0.01)
            assert est["hardware_flops_per_token"] > est["effective_flops_per_token"]
            # Attention FLOPs at 32K must stay sparse-bounded (DSA topk=2048 + 21 full indexers),
            # NOT quadratic 64-head full attention (+57.7% overcount regression).
            assert est["effective_attention_flops_per_token"] / est["effective_flops_per_token"] < 0.15

    def test_glm5_default_model_native_ops_and_mla_dsa_kernel_bucket(self) -> None:
        assert bench.PROFILE_DEFAULT_MODELS["glm5"] == "./models/GLM-5.3-BF16"
        assert bench.resolve_model_profile("./models/GLM-5.3-BF16", "auto") == "glm5"

        ops_cfg, attn_impl = bench._build_native_veomni_ops_config("glm5")
        assert attn_impl == "sdpa"
        assert ops_cfg.cross_entropy_loss_implementation == "chunk_loss"
        assert ops_cfg.dsa_attention_implementation == "flashmla_cudnn"
        assert ops_cfg.dsa_indexer_implementation == "cudnn"

        assert "MLA/DSA" in bench.GPU_KERNEL_BUCKETS
        for name in (
            "glm5_sparse_mla_fwd_sm100",
            "glm5_absorb_q_cute_kernel",
            "glm5_project_v_cute_kernel",
            "glm5_indexer_score_sm100",
            "Glm5RadixTopkSm100",
            "flashmla_sparse_fwd",
        ):
            assert bench.classify_gpu_kernel_bucket(name) == "MLA/DSA", name
        assert bench.classify_gpu_kernel_bucket("kernel_cutlass_qsa_QsaForwardSm100D256") == "QSA"

    def test_fsdp_cpu_offload_cli_validation_and_wiring(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ckpt_glm5 = tmp_path / "GLM-5.3-BF16"
        ckpt_glm5.mkdir()
        (ckpt_glm5 / "config.json").write_text(
            json.dumps(_synthetic_glm5_config()), encoding="utf-8"
        )

        # Mutual exclusion with SwapAdamW (--optimizer-state-offload cpu)
        with pytest.raises(ValueError, match="mutually exclusive"):
            bench.validate_args(
                bench.build_parser().parse_args(
                    [
                        "--model",
                        str(ckpt_glm5),
                        "--model-profile",
                        "glm5",
                        "--arm",
                        "invariant_veomni_fp8",
                        "--gpus",
                        "0,1,2,3,4,5,6,7",
                        "--nnodes",
                        "4",
                        "--fsdp-cpu-offload",
                        "--include-optimizer-step",
                        "--optimizer-state-offload",
                        "cpu",
                        "--dry-run",
                    ]
                )
            )

        args = bench.build_parser().parse_args(
            [
                "--model",
                str(ckpt_glm5),
                "--model-profile",
                "glm5",
                "--arm",
                "invariant_veomni_fp8",
                "--gpus",
                "0,1,2,3,4,5,6,7",
                "--nnodes",
                "4",
                "--ep-sizes",
                "8",
                "--fsdp-size",
                "32",
                "--seq-len",
                "32768",
                "--tokens-per-gpu",
                "65536",
                "--fsdp-cpu-offload",
                "--include-optimizer-step",
                "--dry-run",
            ]
        )
        cfg = bench.validate_args(args)
        assert cfg["fsdp_cpu_offload"] is True
        assert cfg["use_swap_adamw"] is False
        assert cfg["world_size"] == 32
        assert cfg["fsdp_size"] == 32
        plan = bench.build_benchmark_plan(args)
        assert "fsdp_cpu_offload=True" in plan["markdown"]
        assert "FSDP2-CPU-AdamW" in plan["markdown"]

        # Verify _build_veomni_model_and_optimizer wires FSDP2 CPU offload, fast EP stream load,
        # and configure_cpu_offload_adamw without SwapAdamW.
        import types

        trace: dict[str, Any] = {}

        class _DummyModule:
            _no_split_modules = ["GlmMoeDsaDecoderLayer"]
            layers: tuple[Any, ...] = ()
            config = types.SimpleNamespace(use_cache=True)

            def train(self) -> None:
                trace["train_called"] = True

            def named_modules(self):
                return []

        dummy = _DummyModule()
        fake_opt = object()

        fake_veomni_args = types.ModuleType("veomni.arguments")

        class _MixedPrecisionConfig:
            def __init__(self, **kw: Any) -> None:
                self.enable = kw.get("enable", True)
                self.kw = kw

        class _OptimizerConfig:
            def __init__(self, **kw: Any) -> None:
                self.__dict__.update(kw)

        fake_veomni_args.MixedPrecisionConfig = _MixedPrecisionConfig  # type: ignore[attr-defined]
        fake_veomni_args.OptimizerConfig = _OptimizerConfig  # type: ignore[attr-defined]

        fake_ps = types.ModuleType("veomni.distributed.parallel_state")
        fake_ps.init_parallel_state = lambda **kw: trace.setdefault("parallel_state", kw)  # type: ignore[attr-defined]
        fake_ps.get_parallel_state = lambda: types.SimpleNamespace(fsdp_enabled=True)  # type: ignore[attr-defined]

        fake_tp = types.ModuleType("veomni.distributed.torch_parallelize")

        def _fake_parallelize(mod: Any, **kw: Any) -> Any:
            trace["parallelize_kwargs"] = kw
            return mod

        fake_tp.build_parallelize_model = _fake_parallelize  # type: ignore[attr-defined]
        fake_tp.parallelize_model_fsdp2 = _fake_parallelize  # type: ignore[attr-defined]

        fake_auto = types.ModuleType("veomni.models.auto")
        fake_auto.build_foundation_model = lambda **kw: dummy  # type: ignore[attr-defined]

        fake_opt_mod = types.ModuleType("veomni.optim.optimizer")

        def _fake_build_opt(mod: Any, **kw: Any) -> Any:
            trace["opt_kwargs"] = kw
            return fake_opt

        fake_opt_mod.build_optimizer = _fake_build_opt  # type: ignore[attr-defined]

        for mod_name, mod_obj in (
            ("veomni", types.ModuleType("veomni")),
            ("veomni.arguments", fake_veomni_args),
            ("veomni.distributed", types.ModuleType("veomni.distributed")),
            ("veomni.distributed.parallel_state", fake_ps),
            ("veomni.distributed.torch_parallelize", fake_tp),
            ("veomni.models", types.ModuleType("veomni.models")),
            ("veomni.models.auto", fake_auto),
            ("veomni.optim", types.ModuleType("veomni.optim")),
            ("veomni.optim.optimizer", fake_opt_mod),
        ):
            monkeypatch.setitem(sys.modules, mod_name, mod_obj)
        sys.modules["veomni.distributed"].parallel_state = fake_ps  # type: ignore[attr-defined]

        import invariant_kernel.integrations.transformers.glm5.modeling as glm5_modeling
        import invariant_kernel.integrations.veomni._common as veomni_common
        import invariant_kernel.integrations.veomni.compat as veomni_compat
        import invariant_kernel.integrations.veomni.fast_stream_load as fast_stream_load
        import invariant_kernel.integrations.veomni.fsdp2_cpu_offload_opt as cpu_offload_opt
        import invariant_kernel.integrations.veomni.glm5 as veomni_glm5

        monkeypatch.setattr(veomni_compat, "install_veomni_verl_compat", lambda: None)
        monkeypatch.setattr(veomni_glm5, "build_glm5_veomni_eager_ops_config", lambda: "EAGER")
        monkeypatch.setattr(veomni_glm5, "install_glm5_veomni_forward", lambda *a, **kw: {})
        monkeypatch.setattr(glm5_modeling, "glm5_fp32_parameters", lambda mod: [])
        monkeypatch.setattr(veomni_common, "ensure_meta_a_log_fp32", lambda mod: None)
        monkeypatch.setattr(veomni_common, "text_model", lambda mod: mod)
        monkeypatch.setattr(bench, "_freeze_non_text_modules_symmetrically", lambda mod, **kw: None)
        monkeypatch.setattr(bench, "_load_safetensors_index", lambda path: {"w": 0})
        monkeypatch.setattr(
            cpu_offload_opt,
            "install_fsdp2_cpu_offload_opt",
            lambda: trace.__setitem__("cpu_offload_opt_installed", True) or {},
        )
        monkeypatch.setattr(
            cpu_offload_opt,
            "configure_cpu_offload_adamw",
            lambda opt: trace.__setitem__("cpu_adamw_configured_opt", opt) or {},
        )
        monkeypatch.setattr(
            fast_stream_load,
            "install_veomni_fast_ep_stream_load",
            lambda: trace.__setitem__("fast_ep_stream_load_installed", True) or True,
        )

        mod, opt = bench._build_veomni_model_and_optimizer(
            cfg, arm="invariant_veomni_fp8", ep_size=8
        )
        assert mod is dummy
        assert opt is fake_opt
        assert trace["cpu_offload_opt_installed"] is True
        assert trace["fast_ep_stream_load_installed"] is True
        assert trace["parallelize_kwargs"]["enable_fsdp_offload"] is True
        assert trace["parallelize_kwargs"]["ep_sharded_stream_load"] is True
        assert trace["parallelize_kwargs"]["broadcast_model_weights_from_rank0"] is False
        assert trace["opt_kwargs"]["optimizer_config"].state_offload == "none"
        assert trace["cpu_adamw_configured_opt"] is fake_opt


class TestRealDatasetTokenPoolAndBatching:
    """CPU unit tests for --dataset-path real text loading, tokenization, and packed slicing."""

    def test_resolve_dataset_file_and_extract_text_formats(self, tmp_path: Path) -> None:
        ds_dir = tmp_path / "dapo17k"
        ds_dir.mkdir()
        (ds_dir / "train.parquet").write_bytes(b"placeholder")
        assert bench._resolve_dataset_file(str(ds_dir)) == ds_dir / "train.parquet"
        (ds_dir / "deduplicated-mirror.parquet").write_bytes(b"placeholder")
        assert bench._resolve_dataset_file(str(ds_dir)) == ds_dir / "deduplicated-mirror.parquet"
        assert bench._resolve_dataset_file(str(ds_dir / "train.parquet")) == ds_dir / "train.parquet"

        with pytest.raises(FileNotFoundError, match="prepare_rl_assets.py dataset dapo17k"):
            bench._resolve_dataset_file(str(tmp_path / "does_not_exist.parquet"))

        # DAPO-Math chat prompt + reward_model.ground_truth
        dapo_txt = bench._extract_text_from_record(
            {
                "prompt": [{"role": "user", "content": "Solve 2 + 2."}],
                "reward_model": {"ground_truth": "4"},
            }
        )
        assert "Solve 2 + 2." in dapo_txt
        assert "\\boxed{4}" in dapo_txt

        # Standard chat messages SFT
        chat_txt = bench._extract_text_from_record(
            {
                "messages": [
                    {"role": "user", "content": "Hi"},
                    {"role": "assistant", "content": "Hello"},
                ]
            }
        )
        assert chat_txt == "Hi\nHello"

        # Plain text / prompt+response
        assert bench._extract_text_from_record({"text": "plain doc"}) == "plain doc"
        assert bench._extract_text_from_record({"prompt": "Q?", "response": "A!"}) == "Q?\nA!"

    def test_load_real_text_token_pool_parquet_and_packed_slicing(self, tmp_path: Path) -> None:
        pq = pytest.importorskip("pyarrow.parquet")
        pa = pytest.importorskip("pyarrow")
        import torch

        parquet_path = tmp_path / "dapo_mini.parquet"
        table = pa.table(
            {
                "prompt": [
                    [{"role": "user", "content": "Find x if 2x = 6."}],
                    [{"role": "user", "content": "Compute 7 * 8."}],
                ],
                "reward_model": [
                    {"ground_truth": "3"},
                    {"ground_truth": "56"},
                ],
            }
        )
        pq.write_table(table, parquet_path)

        class _FakeTokenizer:
            eos_token_id = 999

            def __call__(self, texts: list[str], add_special_tokens: bool = False) -> dict[str, list[list[int]]]:
                assert add_special_tokens is False
                return {
                    "input_ids": [[10 + (ord(ch) % 200) for ch in t] for t in texts]
                }

        meta = bench._load_real_text_token_pool(
            dataset_path=str(parquet_path),
            model_path="unused",
            vocab_size=1024,
            tokenizer=_FakeTokenizer(),
        )
        pool = meta["token_pool"]
        assert meta["num_docs"] == 2
        assert meta["num_tokens"] == int(pool.numel())
        assert meta["resolved_path"] == str(parquet_path)
        assert int((pool == 999).sum().item()) == 2

        # Slice real packed sequences (including wrap-around when seq_len > len(pool))
        batch_a, key_a = bench._build_synthetic_sft_batch(
            tokens_per_gpu=256,
            seq_len=128,
            vocab_size=1024,
            model_profile="glm5",
            arm="invariant_veomni_fp8",
            device="cpu",
            seed=42,
            token_pool=pool,
        )
        batch_b, _ = bench._build_synthetic_sft_batch(
            tokens_per_gpu=256,
            seq_len=128,
            vocab_size=1024,
            model_profile="glm5",
            arm="invariant_veomni_fp8",
            device="cpu",
            seed=42,
            token_pool=pool,
        )
        batch_c, _ = bench._build_synthetic_sft_batch(
            tokens_per_gpu=256,
            seq_len=128,
            vocab_size=1024,
            model_profile="glm5",
            arm="invariant_veomni_fp8",
            device="cpu",
            seed=43,
            token_pool=pool,
        )
        assert key_a == "glm5_scores"
        assert tuple(batch_a["input_ids"].shape) == (1, 256)
        assert batch_a["cu_seq_lens_q"].tolist() == [0, 128, 256]
        assert torch.equal(batch_a["input_ids"], batch_b["input_ids"])
        assert not torch.equal(batch_a["input_ids"], batch_c["input_ids"])
        # Every token drawn must belong to the real token pool (no synthetic random IDs).
        pool_set = set(pool.tolist())
        assert set(batch_a["input_ids"].squeeze(0).tolist()).issubset(pool_set)

    def test_dataset_path_cli_dry_run_and_markdown(self, tmp_path: Path) -> None:
        model_dir = tmp_path / "glm5_model"
        model_dir.mkdir()
        (model_dir / "config.json").write_text(
            json.dumps(_synthetic_glm5_config()), encoding="utf-8"
        )
        ds_file = tmp_path / "real.parquet"
        ds_file.write_bytes(b"placeholder")
        parser = bench.build_parser()
        args = parser.parse_args(
            [
                "--model",
                str(model_dir),
                "--model-profile",
                "glm5",
                "--arm",
                "invariant_veomni_fp8",
                "--gpus",
                "0,1,2,3,4,5,6,7",
                "--seq-len",
                "32768",
                "--tokens-per-gpu",
                "65536",
                "--dataset-path",
                str(ds_file),
                "--dry-run",
            ]
        )
        report = bench.run_benchmark(args)
        assert report["config"]["dataset_path"] == str(ds_file)
        md = bench.render_markdown_report(report)
        assert str(ds_file) in md
        assert "real tokenized text" in md

        # Omitting --dataset-path defaults to DAPO-Math-17k (./data/dapo17k),
        # never silently falling back to synthetic random token IDs.
        args_default = parser.parse_args(
            [
                "--model",
                str(model_dir),
                "--model-profile",
                "glm5",
                "--gpus",
                "0,1,2,3,4,5,6,7",
                "--dry-run",
            ]
        )
        default_report = bench.run_benchmark(args_default)
        assert default_report["config"]["dataset_path"] == bench.DEFAULT_SFT_DATASET_PATH
        default_md = bench.render_markdown_report(default_report)
        assert bench.DEFAULT_SFT_DATASET_PATH in default_md
        assert "real tokenized text" in default_md

        # Passing 'synthetic' explicitly normalizes dataset_path to None (debug-only opt-out).
        args_syn = parser.parse_args(
            [
                "--model",
                str(model_dir),
                "--model-profile",
                "glm5",
                "--gpus",
                "0,1,2,3,4,5,6,7",
                "--dataset-path",
                "synthetic",
                "--dry-run",
            ]
        )
        syn_report = bench.run_benchmark(args_syn)
        assert syn_report["config"]["dataset_path"] is None
        assert "`synthetic`" in bench.render_markdown_report(syn_report)


class TestInitRandomWeightsLocalShards:
    def test_init_random_weights_local_shards_synthetic_moe_and_large_cpu_tiled(self) -> None:
        """--random-weights local shard init prevents zero-page NaN loss and EP Rank-0 router collapse."""
        import torch
        from torch import nn

        class _ToyLayer(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.input_layernorm = nn.Module()
                self.input_layernorm.weight = nn.Parameter(torch.zeros(128))
                self.q_norm = nn.Module()
                self.q_norm.scale = nn.Parameter(torch.zeros(32))
                self.attn_proj = nn.Linear(128, 128, bias=True)
                self.mlp = nn.Module()
                self.mlp.gate = nn.Module()
                self.mlp.gate.weight = nn.Parameter(torch.zeros(16, 128))
                self.mlp.gate.e_score_correction_bias = nn.Parameter(torch.ones(16))
                self.attention_input = nn.Module()
                self.attention_input.query = nn.Parameter(torch.ones(4, 128))
                self.lambda_1 = nn.Parameter(torch.zeros(4))

        class _ToyModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.model = nn.Module()
                self.model.embed = nn.Embedding(256, 128)
                self.model.layers = nn.ModuleList([_ToyLayer(), _ToyLayer()])
                self.model.norm = nn.Module()
                self.model.norm.weight = nn.Parameter(torch.zeros(128))

        model = _ToyModel()
        with torch.no_grad():
            for p in model.parameters():
                p.zero_()

        info = bench._init_random_weights_local_shards(model, seed=1234, initializer_range=0.02)
        assert info["inited_params"] > 0
        assert info["inited_elems"] > 0

        for name, p in model.named_parameters():
            assert torch.isfinite(p).all(), f"Non-finite param {name}"
            if name.endswith(("layernorm.weight", "q_norm.scale", ".norm.weight")):
                assert torch.equal(p, torch.ones_like(p)), f"{name} expected 1.0"
            elif name.endswith((".bias", ".e_score_correction_bias", ".query")):
                assert torch.equal(p, torch.zeros_like(p)), f"{name} expected 0.0"
            elif name.endswith(".lambda_1"):
                assert torch.allclose(p, torch.full_like(p, 0.1)), f"{name} expected 0.1"
            elif name.endswith("mlp.gate.weight"):
                assert float(p.std().item()) > 0.01, f"{name} must not stay zero"

        # Balanced Top-K routing across all 16 experts (no tie-break collapse onto Experts 0..K-1).
        torch.manual_seed(0)
        h = torch.randn(256, 128)
        for layer in model.model.layers:
            top_idx = torch.topk(h @ layer.mlp.gate.weight.T, k=4, dim=-1).indices.reshape(-1)
            counts = torch.bincount(top_idx, minlength=16)
            assert int((counts > 0).sum().item()) == 16

        # Large CPU tiled path (> 2M elems) must be deterministic and preserve N(0, std).
        m1 = torch.nn.Module()
        m1.big = torch.nn.Parameter(torch.empty((2_400_000,), dtype=torch.float32))
        m2 = torch.nn.Module()
        m2.big = torch.nn.Parameter(torch.empty((2_400_000,), dtype=torch.float32))
        bench._init_random_weights_local_shards(m1, seed=77, initializer_range=0.02)
        bench._init_random_weights_local_shards(m2, seed=77, initializer_range=0.02)
        assert torch.equal(m1.big, m2.big)
        assert 0.018 <= float(m1.big.std().item()) <= 0.022


class TestProfileMemoryAndSnapshotAttribution:
    """CPU unit tests for rank-0 HBM phase timeline, --profile-memory, and _snapshot() attribution."""

    def test_profile_memory_cli_default_and_dry_run_config(self, tmp_path: Path) -> None:
        ckpt_dir = _write_synthetic_checkpoint(tmp_path, "qwen35")
        parser = bench.build_parser()
        args_default = parser.parse_args(
            [
                "--model", str(ckpt_dir), "--model-profile", "qwen35",
                "--gpus", "0,1,2,3,4,5,6,7", "--dry-run",
            ]
        )
        plan_default = bench.run_benchmark(args_default)
        assert plan_default["config"]["profile_memory"] is False
        assert plan_default["config"]["profile_breakdown"] is False

        args_mem = parser.parse_args(
            [
                "--model", str(ckpt_dir), "--model-profile", "qwen35",
                "--gpus", "0,1,2,3,4,5,6,7", "--profile-memory", "--dry-run",
            ]
        )
        plan_mem = bench.run_benchmark(args_mem)
        assert plan_mem["status"] == "dry_run_ok"
        assert plan_mem["config"]["profile_memory"] is True
        assert plan_mem["config"]["profile_breakdown"] is False

    def test_summarize_cuda_memory_snapshot_reconstructs_exact_peak_and_frames(self) -> None:
        gib = 1024**3
        snapshot: dict[str, Any] = {
            "segments": [
                {
                    "device": 0,
                    "address": 0x1000,
                    "total_size": int(4.0 * gib),
                    "blocks": [
                        {
                            "address": 0x1000,
                            "size": int(2.0 * gib),
                            "requested_size": int(2.0 * gib),
                            "state": "active_allocated",
                            "frames": [],
                        },
                        {
                            "address": 0x9000,
                            "size": int(2.0 * gib),
                            "requested_size": int(2.0 * gib),
                            "state": "inactive",
                            "frames": [],
                        },
                    ],
                }
            ],
            "device_traces": [
                [
                    {
                        "action": "free_completed",
                        "addr": 0x2000,
                        "size": int(0.5 * gib),
                        "frames": [],
                    },
                    {
                        "action": "alloc",
                        "addr": 0x3000,
                        "size": int(1.5 * gib),
                        "frames": [
                            {"filename": "core/boxing/impl.cpp", "line": 10, "name": "PyEval_EvalFrame"},
                            {
                                "filename": "/workspace/src/invariant_kernel/integrations/transformers/qwen3_5/attention.py",
                                "line": 225,
                                "name": "qwen35_attention_forward",
                            },
                        ],
                    },
                    {
                        "action": "alloc",
                        "addr": 0x4000,
                        "size": int(3.0 * gib),
                        "frames": [
                            {"filename": "unwind.cpp", "line": 1, "name": "unwind::unwind"},
                            {
                                "filename": "/workspace/src/invariant_kernel/kernels/qwen35/fa4/runtime.py",
                                "line": 412,
                                "name": "qwen35_attention_backward",
                            },
                        ],
                    },
                    {
                        "action": "alloc",
                        "addr": 0x2000,
                        "size": int(1.0 * gib),
                        "frames": [
                            {
                                "filename": "/workspace/src/invariant_kernel/kernels/qwen35/fa4/runtime.py",
                                "line": 412,
                                "name": "qwen35_attention_backward",
                            },
                        ],
                    },
                    {"action": "free_completed", "addr": 0x4000, "size": int(3.0 * gib), "frames": []},
                    {"action": "free_completed", "addr": 0x2000, "size": int(1.0 * gib), "frames": []},
                    {"action": "free_completed", "addr": 0x3000, "size": int(1.5 * gib), "frames": []},
                ]
            ],
        }

        summary = bench.summarize_cuda_memory_snapshot(snapshot, device_index=0, top_n=15)
        assert summary["peak_snapshot_alloc_gib"] == pytest.approx(7.5, abs=1e-4)
        assert summary["peak_snapshot_live_blocks"] == 4
        assert summary["peak_snapshot_trace_events"] == 7

        top = summary["peak_snapshot_top_allocs"]
        assert len(top) == 3
        assert top[0] == {
            "frame": "invariant_kernel/kernels/qwen35/fa4/runtime.py:412:qwen35_attention_backward",
            "total_gib": pytest.approx(4.0, abs=1e-4),
            "block_count": 2,
            "max_block_gib": pytest.approx(3.0, abs=1e-4),
        }
        assert top[1] == {
            "frame": "<pre-existing / unattributed>",
            "total_gib": pytest.approx(2.0, abs=1e-4),
            "block_count": 1,
            "max_block_gib": pytest.approx(2.0, abs=1e-4),
        }
        assert top[2] == {
            "frame": "invariant_kernel/integrations/transformers/qwen3_5/attention.py:225:qwen35_attention_forward",
            "total_gib": pytest.approx(1.5, abs=1e-4),
            "block_count": 1,
            "max_block_gib": pytest.approx(1.5, abs=1e-4),
        }

        capped = bench.summarize_cuda_memory_snapshot(snapshot, device_index=0, top_n=2)
        assert len(capped["peak_snapshot_top_allocs"]) == 2

    def test_memory_profile_summary_and_markdown_rendering_both_modes(self, tmp_path: Path) -> None:
        ckpt_dir = _write_synthetic_checkpoint(tmp_path, "qwen35")
        parser = bench.build_parser()
        args = parser.parse_args(
            [
                "--model", str(ckpt_dir), "--model-profile", "qwen35",
                "--gpus", "0,1,2,3,4,5,6,7", "--profile-breakdown", "--profile-memory", "--dry-run",
            ]
        )
        plan = bench.run_benchmark(args)

        snap_pickle = tmp_path / "run_mem_snapshot_rank0.pickle"
        saved_path = bench._write_pickle_atomic(snap_pickle, {"segments": [], "device_traces": [[]]})
        assert saved_path.is_file()

        mem_profile = bench.build_memory_profile_summary(
            pre_fwd_alloc_gib=30.0,
            pre_fwd_reserved_gib=34.0,
            post_fwd_alloc_gib=48.5,
            peak_fwd_alloc_gib=55.25,
            peak_fwd_reserved_gib=60.0,
            peak_bwd_alloc_gib=82.75,
            peak_bwd_reserved_gib=90.0,
            post_bwd_alloc_gib=35.0,
            post_opt_alloc_gib=30.1,
            post_opt_reserved_gib=90.0,
            cuda_allocator_retries=1,
            cuda_ooms=0,
            snapshot_summary={
                "peak_snapshot_alloc_gib": 82.75,
                "peak_snapshot_live_blocks": 420,
                "peak_snapshot_trace_events": 12345,
                "peak_snapshot_top_allocs": [
                    {
                        "frame": "invariant_kernel/kernels/qwen35/fa4/runtime.py:412:qwen35_attention_backward",
                        "total_gib": 0.75,
                        "block_count": 3,
                        "max_block_gib": 0.375,
                    }
                ],
            },
            snapshot_pickle_path=str(saved_path),
        )
        assert mem_profile["fwd_delta_gib"] == pytest.approx(18.5)
        assert mem_profile["bwd_transient_gib"] == pytest.approx(34.25)
        assert mem_profile["peak_step_alloc_gib"] == pytest.approx(82.75)
        assert mem_profile["peak_step_reserved_gib"] == pytest.approx(90.0)
        assert mem_profile["cuda_allocator_retries"] == 1
        assert mem_profile["cuda_ooms"] == 0
        assert mem_profile["snapshot_recorded"] is True

        # 1. Combined --profile-breakdown + --profile-memory
        bd_combo = bench.aggregate_gpu_kernel_breakdown(
            [{"key": "nvjet_sm100_gemm_bf16", "device_type": "CUDA", "self_device_time_total": 1000.0, "count": 10}],
            wall_ms=10.0,
            arm="invariant_veomni_fp8",
            ep_size=8,
            tokens_per_gpu=65536,
        )
        bd_combo["memory_profile"] = mem_profile
        plan["profile_breakdowns"] = [bd_combo]
        md_combo = bench.render_markdown_report(plan)
        assert "## GPU Kernel Breakdown & Anomaly Audit" in md_combo
        assert "#### Rank-0 HBM Phase Timeline" in md_combo
        assert "#### Top Peak HBM Allocation Callsites (Rank 0 Snapshot)" in md_combo
        assert "qwen35_attention_backward" in md_combo
        assert str(saved_path) in md_combo

        # 2. Standalone --profile-memory (memory_only=True)
        plan["profile_breakdowns"] = [
            {
                "arm": "invariant_veomni_fp8",
                "world_size": 8,
                "fsdp_size": 8,
                "ep_size": 8,
                "seq_len": 32768,
                "tokens_per_gpu": 65536,
                "pure_gpu_only": True,
                "memory_only": True,
                "wall_ms": 1234.5,
                "total_gpu_kernel_ms": 0.0,
                "gpu_busy_pct": 0.0,
                "excluded_cpu_events": 0,
                "buckets": [],
                "anomalies": [],
                "top_kernels": [],
                "memory_profile": mem_profile,
            }
        ]
        md_mem_only = bench.render_markdown_report(plan)
        assert "## Rank-0 HBM Memory Profile" in md_mem_only
        assert "#### Rank-0 HBM Phase Timeline" in md_mem_only
        assert "fwd_delta = +18.500 GiB" in md_mem_only
        assert "bwd_transient = +34.250 GiB" in md_mem_only

    def test_snapshot_path_resolution_and_worker_hygiene_guards(self, tmp_path: Path) -> None:
        import ast
        import inspect

        single = bench._resolve_memory_snapshot_path(
            str(tmp_path / "sft_run.json"), arm="invariant_veomni_fp8", fsdp_size=32, ep_size=8, multi_slice=False
        )
        assert single == (tmp_path / "sft_run_mem_snapshot_rank0.pickle").resolve()
        multi = bench._resolve_memory_snapshot_path(
            str(tmp_path / "sft_run.json"), arm="invariant_veomni_fp8", fsdp_size=32, ep_size=8, multi_slice=True
        )
        assert multi == (tmp_path / "sft_run_invariant_veomni_fp8_fsdp32_ep8_mem_snapshot_rank0.pickle").resolve()
        assert bench._resolve_memory_snapshot_path(None, arm="a", fsdp_size=8, ep_size=1) is None
        assert bench._resolve_memory_snapshot_path("-", arm="a", fsdp_size=8, ep_size=1) is None

        # Verify _record_memory_history(enabled=None) is unconditionally executed in a finally: block,
        # and pin_local_rank_ib_hca runs before dist.init_process_group inside _run_worker_slice.
        src = (REPO_ROOT / "tools" / "bench_veomni_train_standalone.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        found_finally_disable = False
        for node in ast.walk(tree):
            if isinstance(node, ast.Try) and node.finalbody:
                for sub in ast.walk(ast.Module(body=node.finalbody, type_ignores=[])):
                    if (
                        isinstance(sub, ast.Call)
                        and isinstance(sub.func, ast.Attribute)
                        and sub.func.attr == "_record_memory_history"
                        and any(
                            kw.arg == "enabled"
                            and isinstance(kw.value, ast.Constant)
                            and kw.value.value is None
                            for kw in sub.keywords
                        )
                    ):
                        found_finally_disable = True
        assert found_finally_disable, (
            "torch.cuda.memory._record_memory_history(enabled=None) must be inside a finally: block"
        )
        worker_src = inspect.getsource(bench._run_worker_slice)
        assert worker_src.index("pin_local_rank_ib_hca(") < worker_src.index("dist.init_process_group(")
        assert "gc.disable()" in worker_src and "gc.enable()" in worker_src
        assert "FATAL OOM rank=" in worker_src
