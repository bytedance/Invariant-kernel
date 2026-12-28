# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU unit tests for tools/release/eval_checkpoint.py and math eval presets in prepare_rl_assets.py.

Runs strictly on CPU with zero GPU usage.
"""

from __future__ import annotations

import io
import json
import math
from pathlib import Path
import sys
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools import prepare_rl_assets as pra
from tools.release import eval_checkpoint as ec


# =============================================================================
# Helpers
# =============================================================================


def _simple_boxed_grader(
    data_source: str,
    solution_str: str,
    ground_truth: Any,
    **kwargs: Any,
) -> dict[str, float]:
    """Fast deterministic grader matching entry/rl/datasets/geo3k.py::compute_boxed_score signature."""
    del data_source, kwargs
    extracted = ec.extract_boxed_answer(str(solution_str))
    fmt = 1.0 if extracted is not None else 0.0
    acc = 1.0 if (extracted is not None and extracted.strip() == str(ground_truth).strip()) else 0.0
    return {"score": 0.9 * acc + 0.1 * fmt, "acc": acc, "format": fmt}


def _make_fake_hf_dir(path: Path, *, model_type: str = "qwen3_5_moe") -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(
        json.dumps({"model_type": model_type, "architectures": ["FakeForCausalLM"]}),
        encoding="utf-8",
    )
    (path / "model.safetensors").write_bytes(b"fake-weights")
    return path


def _make_fake_verl_fsdp_actor_dir(
    actor_dir: Path,
    *,
    model_type: str = "qwen3_5_moe",
    world_size: int = 8,
) -> Path:
    actor_dir.mkdir(parents=True, exist_ok=True)
    (actor_dir / "fsdp_config.json").write_text(
        json.dumps({"world_size": world_size, "fsdp_strategy": "fsdp2"}),
        encoding="utf-8",
    )
    (actor_dir / f"model_world_size_{world_size}_rank_0.pt").write_bytes(b"shard0")
    hf_cfg_dir = actor_dir / "huggingface"
    hf_cfg_dir.mkdir(parents=True, exist_ok=True)
    # Typical VeRL checkpoint: huggingface/ holds config + tokenizer only (no weights).
    (hf_cfg_dir / "config.json").write_text(
        json.dumps({"model_type": model_type}),
        encoding="utf-8",
    )
    return actor_dir


def _make_png_bytes(width: int = 16, height: int = 16) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (width, height), (30, 140, 210)).save(buf, format="PNG")
    return buf.getvalue()


# =============================================================================
# 1. Exact Math: avg@K, unbiased pass@K, cons@K, extraction, percentile
# =============================================================================


class TestEvalMetricsMath:
    def test_unbiased_pass_at_k_exact_combinatorial_values(self) -> None:
        assert ec.unbiased_pass_at_k(32, 0, 1) == 0.0
        assert ec.unbiased_pass_at_k(32, 0, 32) == 0.0
        assert ec.unbiased_pass_at_k(32, 32, 1) == 1.0
        assert ec.unbiased_pass_at_k(32, 1, 32) == 1.0
        assert ec.unbiased_pass_at_k(32, 1, 1) == pytest.approx(1.0 / 32.0)
        assert ec.unbiased_pass_at_k(32, 1, 16) == pytest.approx(16.0 / 32.0)
        assert ec.unbiased_pass_at_k(10, 3, 4) == pytest.approx(
            1.0 - math.comb(7, 4) / math.comb(10, 4)
        )
        # n - c < k => guaranteed pass (1.0)
        assert ec.unbiased_pass_at_k(8, 5, 4) == 1.0

        with pytest.raises(ValueError):
            ec.unbiased_pass_at_k(4, 5, 1)
        with pytest.raises(ValueError):
            ec.unbiased_pass_at_k(4, 2, 5)

    def test_pass_k_values_subset(self) -> None:
        assert ec.pass_k_values(1) == (1,)
        assert ec.pass_k_values(4) == (1, 4)
        assert ec.pass_k_values(8) == (1, 4, 8)
        assert ec.pass_k_values(16) == (1, 4, 8, 16)
        assert ec.pass_k_values(32) == (1, 4, 8, 16, 32)
        assert ec.pass_k_values(6) == (1, 4, 6)

    def test_extract_boxed_answer_nested_multiple_and_missing(self) -> None:
        assert ec.extract_boxed_answer(r"So the answer is \boxed{42}.") == "42"
        assert ec.extract_boxed_answer(r"Answer: \boxed{\frac{1}{2}}") == r"\frac{1}{2}"
        # Multiple boxed -> takes the last one (matches mathruler.grader.extract_boxed_content).
        assert ec.extract_boxed_answer(r"First \boxed{7}, final \boxed{204}") == "204"
        # Missing, unclosed, or empty boxed -> None (never literal "None").
        assert ec.extract_boxed_answer("No boxed answer here") is None
        assert ec.extract_boxed_answer(r"Unclosed \boxed{42") is None
        assert ec.extract_boxed_answer(r"Empty \boxed{   }") is None

    def test_majority_vote_ignores_missing_and_normalizes(self) -> None:
        # 5 clipped/unboxed (None) rollouts must NOT beat 2 boxed "42" rollouts.
        winner, votes = ec.majority_vote_answer(
            [None, None, None, None, None, "42", " 42 ", "99"],
            canonicalizer=lambda s: s.strip(),
        )
        assert winner == "42"
        assert votes == 2

        # All missing -> (None, 0).
        assert ec.majority_vote_answer([None, "", "   "]) == (None, 0)

        # Tie breaks deterministically by first-seen order.
        winner_tie, votes_tie = ec.majority_vote_answer(
            ["17", "42", "42", "17"],
            canonicalizer=lambda s: s.strip(),
        )
        assert winner_tie == "17"
        assert votes_tie == 2

    def test_percentile_matches_linear_interpolation(self) -> None:
        vals = list(range(1, 101))
        assert ec.percentile(vals, 50.0) == pytest.approx(50.5)
        assert ec.percentile(vals, 95.0) == pytest.approx(95.05)
        assert ec.percentile([42], 95.0) == 42.0
        assert ec.percentile([], 95.0) == 0.0

    def test_aggregate_benchmark_metrics_exact_values_and_mathruler_integration(self) -> None:
        # 3 problems, K=4 samples each:
        #   Row 0 (gt="42"): 3 correct ("42","42","42"), 1 wrong ("7") -> c=3, cons="42" (hit)
        #   Row 1 (gt="10"): 1 correct ("10"), 2 wrong ("5","5"), 1 clipped (None) -> c=1, cons="5" (miss)
        #   Row 2 (gt="1/2"): 2 correct (r"\frac{1}{2}", r"\dfrac{1}{2}"), 2 clipped (None, None) -> c=2, cons=hit
        records = [
            {
                "row_index": 0,
                "data_source": "test_math",
                "ground_truth": "42",
                "samples": [
                    {"acc": 1.0, "extracted_answer": "42", "response_len": 100, "finish_reason": "stop"},
                    {"acc": 1.0, "extracted_answer": "42", "response_len": 200, "finish_reason": "stop"},
                    {"acc": 1.0, "extracted_answer": "42", "response_len": 300, "finish_reason": "stop"},
                    {"acc": 0.0, "extracted_answer": "7", "response_len": 400, "finish_reason": "stop"},
                ],
            },
            {
                "row_index": 1,
                "data_source": "test_math",
                "ground_truth": "10",
                "samples": [
                    {"acc": 1.0, "extracted_answer": "10", "response_len": 500, "finish_reason": "stop"},
                    {"acc": 0.0, "extracted_answer": "5", "response_len": 600, "finish_reason": "stop"},
                    {"acc": 0.0, "extracted_answer": "5", "response_len": 700, "finish_reason": "stop"},
                    {"acc": 0.0, "extracted_answer": None, "response_len": 2048, "finish_reason": "length"},
                ],
            },
            {
                "row_index": 2,
                "data_source": "test_math",
                "ground_truth": r"\frac{1}{2}",
                "samples": [
                    {"acc": 1.0, "extracted_answer": r"\frac{1}{2}", "response_len": 800, "finish_reason": "stop"},
                    {"acc": 1.0, "extracted_answer": r"\dfrac{1}{2}", "response_len": 900, "finish_reason": "stop"},
                    {"acc": 0.0, "extracted_answer": None, "response_len": 2048, "finish_reason": "length"},
                    {"acc": 0.0, "extracted_answer": None, "response_len": 2048, "finish_reason": "stop"},
                ],
            },
        ]

        # Uses real entry/rl/datasets/geo3k.py::compute_boxed_score (mathruler) end-to-end!
        metrics = ec.aggregate_benchmark_metrics(
            records, n_samples=4, max_tokens=2048, benchmark="math_unit"
        )
        assert metrics["num_problems"] == 3
        assert metrics["total_rollouts"] == 12
        # Total correct = 3 + 1 + 2 = 6 out of 12 -> 0.5
        assert metrics["avg_at_k"] == pytest.approx(0.5)
        # Unbiased pass@1 MUST equal avg@K identically!
        assert metrics["pass_at_k"]["1"] == pytest.approx(metrics["avg_at_k"])
        # All 3 problems have c_i >= 1 and n_i=4 => pass@4 = 1.0!
        assert set(metrics["pass_at_k"].keys()) == {"1", "4"}
        assert metrics["pass_at_k"]["4"] == pytest.approx(1.0)
        # Problem-level SE over [0.75, 0.25, 0.50]: stdev=0.25, SE=0.25/sqrt(3)
        assert metrics["avg_at_k_se"] == pytest.approx(0.25 / math.sqrt(3))
        # cons@4: row0 hit, row1 miss, row2 hit => 2/3
        assert metrics["cons_at_k"] == pytest.approx(2.0 / 3.0)
        # Lengths: [100,200,300,400,500,600,700,800,900,2048,2048,2048]
        expected_lens = [100, 200, 300, 400, 500, 600, 700, 800, 900, 2048, 2048, 2048]
        assert metrics["mean_response_len"] == pytest.approx(sum(expected_lens) / 12)
        assert metrics["p95_response_len"] == pytest.approx(2048.0)
        # 3 samples clipped (2 with finish_reason="length", 1 with response_len >= max_tokens)
        assert metrics["total_clipped"] == 3
        assert metrics["clip_ratio"] == pytest.approx(3.0 / 12.0)
        # 9 out of 12 samples had valid boxed answers
        assert metrics["boxed_extraction_rate"] == pytest.approx(9.0 / 12.0)

    def test_grade_response_uses_geo3k_compute_boxed_score(self) -> None:
        res_ok = ec.grade_response(
            data_source="aime24",
            response_text=r"<think>200 + 4 = 204</think>Therefore \boxed{204}.",
            ground_truth="204",
        )
        assert res_ok["acc"] == 1.0
        assert res_ok["format"] == 1.0
        assert res_ok["extracted_answer"] == "204"

        res_bad = ec.grade_response(
            data_source="aime24",
            response_text="Truncated output without final box",
            ground_truth="204",
        )
        assert res_bad["acc"] == 0.0
        assert res_bad["format"] == 0.0
        assert res_bad["extracted_answer"] is None


# =============================================================================
# 2. Sharding, Merge Aggregation & Mocked Multi-Shard Execution
# =============================================================================


class TestShardingAndMerge:
    def test_build_gpu_shards_valid_and_invalid(self) -> None:
        assert ec.build_gpu_shards([0, 1, 2, 3, 4, 5, 6, 7], 1) == [
            [0], [1], [2], [3], [4], [5], [6], [7]
        ]
        assert ec.build_gpu_shards([0, 1, 2, 3, 4, 5, 6, 7], 4) == [
            [0, 1, 2, 3], [4, 5, 6, 7]
        ]
        with pytest.raises(ValueError, match="divisible"):
            ec.build_gpu_shards([0, 1, 2], 2)
        with pytest.raises(ValueError, match="fewer than"):
            ec.build_gpu_shards([0, 1], 4)

    def test_shard_indices_partition_and_balance(self) -> None:
        shards = ec.shard_indices(30, 8)
        assert len(shards) == 8
        sizes = [len(s) for s in shards]
        assert max(sizes) - min(sizes) <= 1
        flat = [i for s in shards for i in s]
        assert sorted(flat) == list(range(30))

        # Fewer items than shards -> trailing shards empty.
        small = ec.shard_indices(3, 8)
        assert [s for s in small if s] == [[0], [1], [2]]

    def test_merge_shard_records_invariance_and_error_guards(self) -> None:
        all_records = [
            {
                "row_index": i,
                "data_source": "aime24",
                "ground_truth": str(i),
                "samples": [
                    {
                        "acc": 1.0 if s < (i % 5) else 0.0,
                        "extracted_answer": str(i) if s < (i % 5) else "999",
                        "response_len": 100 + 10 * i + s,
                        "clipped": False,
                    }
                    for s in range(8)
                ],
            }
            for i in range(13)
        ]

        idx_shards = ec.shard_indices(len(all_records), 4)
        # Deliver shards intentionally out of order to verify deterministic sorting.
        shard_payloads = [
            {"shard_id": sid, "records": [all_records[i] for i in idxs]}
            for sid, idxs in reversed(list(enumerate(idx_shards)))
        ]
        merged = ec.merge_shard_records(shard_payloads, expected_num_problems=13)
        assert [r["row_index"] for r in merged] == list(range(13))

        m_single = ec.aggregate_benchmark_metrics(
            all_records, n_samples=8, max_tokens=32768, grader=_simple_boxed_grader
        )
        m_sharded = ec.aggregate_benchmark_metrics(
            merged, n_samples=8, max_tokens=32768, grader=_simple_boxed_grader
        )
        assert m_sharded == m_single

        # Duplicate row index fails closed.
        with pytest.raises(ValueError, match="Duplicate row_index"):
            ec.merge_shard_records([shard_payloads[0], shard_payloads[0]])

        # Missing row index fails closed when expected_num_problems is set.
        with pytest.raises(ValueError, match="missing indices"):
            ec.merge_shard_records(shard_payloads[:-1], expected_num_problems=13)

    def test_run_eval_multi_shard_mocked_subprocesses(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import pyarrow as pa
        import pyarrow.parquet as pq

        ckpt_dir = _make_fake_hf_dir(tmp_path / "Qwen3.5-35B-A3B")
        ds_path = tmp_path / "custom_math.parquet"
        pq.write_table(
            pa.Table.from_pylist(
                [
                    {
                        "data_source": "unit_math",
                        "prompt": [{"role": "user", "content": f"Compute {i}+{i}."}],
                        "ability": "MATH",
                        "reward_model": {"ground_truth": str(2 * i), "style": "rule"},
                        "extra_info": {"index": i},
                    }
                    for i in range(6)
                ]
            ),
            ds_path,
        )

        launched: list[dict[str, Any]] = []

        def fake_launch_shard(
            *,
            shard_id: int,
            shard_gpus: list[int],
            spec_payload: dict[str, Any],
            work_dir: Path,
        ) -> dict[str, Any]:
            del work_dir
            launched.append(
                {
                    "shard_id": shard_id,
                    "shard_gpus": list(shard_gpus),
                    "row_indices": list(spec_payload["row_indices"]),
                    "runtime_env": dict(spec_payload["runtime_env"]),
                }
            )
            recs = []
            for ridx in spec_payload["row_indices"]:
                gt = str(2 * ridx)
                # Even rows all correct, odd rows 50% correct.
                samples = [
                    {
                        "response_len": 128 + ridx,
                        "finish_reason": "stop",
                        "clipped": False,
                        "acc": 1.0 if (ridx % 2 == 0 or s % 2 == 0) else 0.0,
                        "format": 1.0,
                        "score": 1.0 if (ridx % 2 == 0 or s % 2 == 0) else 0.1,
                        "extracted_answer": gt if (ridx % 2 == 0 or s % 2 == 0) else "-1",
                    }
                    for s in range(spec_payload["n_samples"])
                ]
                recs.append(
                    {
                        "row_index": ridx,
                        "data_source": "unit_math",
                        "ground_truth": gt,
                        "cons_correct": True,
                        "samples": samples,
                    }
                )
            return {"shard_id": shard_id, "gpus": shard_gpus, "records": recs}

        monkeypatch.setattr(ec, "_launch_shard_subprocess", fake_launch_shard)

        out_json = tmp_path / "eval_out.json"
        rc = ec.main(
            [
                "eval",
                "--checkpoint",
                str(ckpt_dir),
                "--dataset-path",
                str(ds_path),
                "--dataset-name",
                "unit_math",
                "--arm",
                "invariant",
                "--arm-label",
                "invariant_veomni",
                "--gpus",
                "0,1,2,3",
                "--tp",
                "1",
                "--n-samples",
                "4",
                "--max-tokens",
                "2048",
                "--output",
                str(out_json),
            ]
        )
        assert rc == 0
        assert len(launched) == 4
        assert sorted(i for entry in launched for i in entry["row_indices"]) == list(range(6))
        for entry in launched:
            assert entry["runtime_env"]["VLLM_WORKER_MULTIPROC_METHOD"] == "spawn"
            assert entry["runtime_env"]["NCCL_NET"] == "Socket"
            assert entry["runtime_env"]["NCCL_IB_DISABLE"] == "1"
            assert entry["runtime_env"]["VLLM_BATCH_INVARIANT"] == "1"

        report = json.loads(out_json.read_text(encoding="utf-8"))
        assert report["status"] == "ok"
        assert report["arm"] == "invariant"
        assert report["num_shards"] == 4
        bm = report["benchmarks"]["unit_math"]
        assert bm["num_problems"] == 6
        assert bm["total_rollouts"] == 24
        # 3 even rows (4/4) + 3 odd rows (2/4) = 18/24 = 0.75
        assert bm["avg_at_k"] == pytest.approx(0.75)
        assert bm["pass_at_k"]["1"] == pytest.approx(0.75)
        assert bm["pass_at_k"]["4"] == pytest.approx(1.0)
        assert bm["cons_at_k"] == pytest.approx(1.0)
        assert bm["clip_ratio"] == 0.0
        assert "| Arm | Benchmark | avg@K | cons@K | pass@K | mean_len | clip_ratio |" in report["summary_table_md"]


# =============================================================================
# 3. Checkpoint Detection, Auto-Merge & Dry-Run Config Validation
# =============================================================================


class TestCheckpointDetectionAndDryRun:
    def test_checkpoint_detection_hf_vs_verl_fsdp2(self, tmp_path: Path) -> None:
        hf_dir = _make_fake_hf_dir(tmp_path / "gemma-4-26B-A4B-it", model_type="gemma4")
        res_hf = ec.inspect_checkpoint(hf_dir)
        assert res_hf.kind == "hf_model"
        assert res_hf.needs_merge is False
        assert res_hf.merge_command is None
        assert ec.resolve_checkpoint_model_profile(hf_dir, "auto", res_hf) == "gemma4"

        step_dir = tmp_path / "global_step_200"
        actor_dir = _make_fake_verl_fsdp_actor_dir(step_dir / "actor", model_type="qwen3_5_moe")
        # Both global_step_200/ and global_step_200/actor/ auto-detect as verl_fsdp.
        for candidate in (step_dir, actor_dir):
            res_fsdp = ec.inspect_checkpoint(candidate)
            assert res_fsdp.kind == "verl_fsdp"
            assert res_fsdp.needs_merge is True
            assert res_fsdp.actor_dir == str(actor_dir.resolve())
            assert res_fsdp.resolved_model_dir == str((actor_dir / "merged_hf").resolve())
            assert res_fsdp.merge_command is not None
            assert "verl.model_merger" in res_fsdp.merge_command
            assert "merge" in res_fsdp.merge_command
            assert "--backend" in res_fsdp.merge_command
            assert "fsdp" in res_fsdp.merge_command
            # Model profile resolves from actor/huggingface/config.json even when path lacks model name!
            assert ec.resolve_checkpoint_model_profile(candidate, "auto", res_fsdp) == "qwen35"

        # --no-auto-merge fails closed with instructions.
        with pytest.raises(RuntimeError, match="--no-auto-merge"):
            ec.ensure_hf_checkpoint(ec.inspect_checkpoint(actor_dir), auto_merge=False)

        # Once merged_hf contains complete HF weights, needs_merge flips to False unless --force-merge.
        _make_fake_hf_dir(actor_dir / "merged_hf", model_type="qwen3_5_moe")
        assert ec.inspect_checkpoint(actor_dir).needs_merge is False
        assert ec.inspect_checkpoint(actor_dir, force_merge=True).needs_merge is True

    def test_normalize_fsdp_mesh_dim_names_supports_veomni_dp_shard(self) -> None:
        assert ec.normalize_fsdp_mesh_dim_names(("dp_shard",)) == ("fsdp",)
        assert ec.normalize_fsdp_mesh_dim_names(("dp_replicate", "dp_shard")) == ("ddp", "fsdp")
        assert ec.normalize_fsdp_mesh_dim_names(("dp", "fsdp")) == ("ddp", "fsdp")
        assert ec.normalize_fsdp_mesh_dim_names(("fsdp",)) == ("fsdp",)
        assert ec.normalize_fsdp_mesh_dim_names(("ddp", "fsdp")) == ("ddp", "fsdp")

    def test_dry_run_validates_presets_arms_and_sharding_on_cpu(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        out_json = tmp_path / "dry_run_plan.json"
        rc = ec.main(
            [
                "eval",
                "--checkpoint",
                "./models/Qwen3.5-35B-A3B",
                "--benchmarks",
                "aime24",
                "aime25",
                "math500",
                "geo3k_test",
                "--arm",
                "invariant",
                "--gpus",
                "0,1,2,3,4,5,6,7",
                "--tp",
                "1",
                "--seed",
                "42",
                "--dry-run",
                "--output",
                str(out_json),
            ]
        )
        assert rc == 0
        stdout_payload = json.loads(capsys.readouterr().out)
        disk_payload = json.loads(out_json.read_text(encoding="utf-8"))
        assert stdout_payload == disk_payload
        assert disk_payload["status"] == "dry_run_ok"
        assert disk_payload["dry_run"] is True
        assert disk_payload["model_profile"] == "qwen35"
        assert disk_payload["num_shards"] == 8
        assert disk_payload["shards"] == [[i] for i in range(8)]

        bms = disk_payload["benchmarks"]
        assert bms["aime24"]["n_samples"] == 32
        assert bms["aime24"]["max_tokens"] == 32768
        assert bms["aime24"]["enable_thinking"] is True
        assert bms["aime24"]["multimodal"] is False
        assert bms["aime25"]["n_samples"] == 32
        assert bms["math500"]["n_samples"] == 4
        assert bms["math500"]["max_tokens"] == 32768
        assert bms["geo3k_test"]["n_samples"] == 4
        assert bms["geo3k_test"]["max_tokens"] == 2048
        assert bms["geo3k_test"]["enable_thinking"] is False
        assert bms["geo3k_test"]["multimodal"] is True
        assert bms["geo3k_test"]["engine_kwargs"]["mm_device_do_normalize"] is False
        assert bms["geo3k_test"]["engine_kwargs"]["mm_processor_cache_gb"] == 0
        from invariant_kernel.integrations.vllm.qwen3_5.cache_config import (
            supports_mamba_cache_mode,
        )

        assert bms["aime24"]["engine_kwargs"]["block_size"] == 128
        if supports_mamba_cache_mode():
            assert bms["aime24"]["engine_kwargs"]["mamba_cache_mode"] == "align"
        else:
            assert "mamba_cache_mode" not in bms["aime24"]["engine_kwargs"]
        assert bms["aime24"]["runtime_env"]["VLLM_BATCH_INVARIANT"] == "1"
        assert bms["aime24"]["runtime_env"]["VLLM_PLUGINS"] == "invariant_kernel"
        assert bms["aime24"]["runtime_env"]["VLLM_WORKER_MULTIPROC_METHOD"] == "spawn"
        assert bms["aime24"]["runtime_env"]["NCCL_NET"] == "Socket"
        assert bms["aime24"]["runtime_env"]["NCCL_IB_DISABLE"] == "1"

    def test_dry_run_native_arm_greedy_and_qwen38_profile(self, capsys: pytest.CaptureFixture[str]) -> None:
        # Greedy (temperature=0.0) auto-defaults n_samples=1.
        rc = ec.main(
            [
                "eval",
                "--checkpoint",
                "./models/Qwen3.8-Flash-Next",
                "--benchmarks",
                "aime24",
                "--arm",
                "native",
                "--gpus",
                "0,1,2,3,4,5,6,7",
                "--temperature",
                "0.0",
                "--dry-run",
            ]
        )
        assert rc == 0
        plan = json.loads(capsys.readouterr().out)
        assert plan["model_profile"] == "qwen38"
        assert plan["tp"] == 4
        assert plan["shards"] == [[0, 1, 2, 3], [4, 5, 6, 7]]
        bm = plan["benchmarks"]["aime24"]
        assert bm["n_samples"] == 1
        assert bm["runtime_env"]["VLLM_BATCH_INVARIANT"] == "0"
        assert bm["runtime_env"]["VLLM_PLUGINS"] == ""
        assert bm["engine_kwargs"]["enable_expert_parallel"] is True

        # Greedy + explicit n_samples > 1 must fail closed.
        with pytest.raises(SystemExit) as excinfo:
            ec.main(
                [
                    "eval",
                    "--checkpoint",
                    "./models/Qwen3.5-35B-A3B",
                    "--benchmarks",
                    "aime24",
                    "--temperature",
                    "0.0",
                    "--n-samples",
                    "4",
                    "--dry-run",
                ]
            )
        assert excinfo.value.code == 2

    def test_multimodal_prompt_preparation(self) -> None:
        png = _make_png_bytes(16, 16)
        rows = [
            {
                "prompt": [{"role": "user", "content": "<image>Find angle x."}],
                "images": [{"bytes": png, "path": "fig0.png"}],
                "reward_model": {"ground_truth": "45"},
            },
            {
                "prompt": [{"role": "user", "content": "Compare <image> and <image>."}],
                "images": [{"bytes": png, "path": "a.png"}, {"bytes": png, "path": "b.png"}],
                "reward_model": {"ground_truth": "2"},
            },
        ]

        class _FakeProcessor:
            def apply_chat_template(
                self,
                messages: list[dict[str, Any]],
                *,
                tokenize: bool = False,
                add_generation_prompt: bool = True,
                enable_thinking: bool = False,
            ) -> str:
                del tokenize, add_generation_prompt
                return json.dumps({"thinking": enable_thinking, "messages": messages})

        reqs = ec._prepare_vllm_inputs_for_rows(
            rows, renderer=_FakeProcessor(), enable_thinking=False, multimodal=True
        )
        assert len(reqs) == 2
        assert reqs[0]["multi_modal_data"]["image"].size == (16, 16)
        parsed0 = json.loads(reqs[0]["prompt"])
        assert parsed0["thinking"] is False
        assert parsed0["messages"] == [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": "Find angle x."},
                ],
            }
        ]
        assert isinstance(reqs[1]["multi_modal_data"]["image"], list)
        assert len(reqs[1]["multi_modal_data"]["image"]) == 2


# =============================================================================
# 4. Multi-Arm Comparison Markdown Rendering
# =============================================================================


class TestCompareSubcommand:
    def test_compare_renders_markdown_table_and_pass_curve(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        rep_native = {
            "schema_version": 1,
            "arm": "native",
            "arm_label": "native_veomni",
            "benchmarks": {
                "aime24": {
                    "n_samples": 32,
                    "avg_at_k": 0.525,
                    "avg_at_k_se": 0.041,
                    "cons_at_k": 0.60,
                    "pass_at_k": {"1": 0.525, "4": 0.68, "8": 0.74, "16": 0.80, "32": 0.8333},
                    "mean_response_len": 11240.5,
                    "p95_response_len": 24000.0,
                    "clip_ratio": 0.0625,
                },
                "geo3k_test": {
                    "n_samples": 4,
                    "avg_at_k": 0.64,
                    "avg_at_k_se": 0.018,
                    "cons_at_k": 0.67,
                    "pass_at_k": {"1": 0.64, "4": 0.78},
                    "mean_response_len": 412.2,
                    "p95_response_len": 1120.0,
                    "clip_ratio": 0.01,
                },
            },
        }
        rep_inv = {
            "schema_version": 1,
            "arm": "invariant",
            "arm_label": "invariant_veomni",
            "benchmarks": {
                "aime24": {
                    "n_samples": 32,
                    "avg_at_k": 0.550,
                    "avg_at_k_se": 0.039,
                    "cons_at_k": 0.6333,
                    "pass_at_k": {"1": 0.550, "4": 0.70, "8": 0.76, "16": 0.81, "32": 0.8667},
                    "mean_response_len": 10890.0,
                    "p95_response_len": 23100.0,
                    "clip_ratio": 0.045,
                },
                "geo3k_test": {
                    "n_samples": 4,
                    "avg_at_k": 0.665,
                    "avg_at_k_se": 0.017,
                    "cons_at_k": 0.69,
                    "pass_at_k": {"1": 0.665, "4": 0.80},
                    "mean_response_len": 398.4,
                    "p95_response_len": 1050.0,
                    "clip_ratio": 0.005,
                },
            },
        }

        p1 = tmp_path / "native.json"
        p2 = tmp_path / "invariant.json"
        md_out = tmp_path / "comparison.md"
        json_out = tmp_path / "comparison.json"
        p1.write_text(json.dumps(rep_native), encoding="utf-8")
        p2.write_text(json.dumps(rep_inv), encoding="utf-8")

        rc = ec.main(
            [
                "compare",
                "--reports",
                str(p1),
                str(p2),
                "--show-pass-curve",
                "--output",
                str(md_out),
                "--json-output",
                str(json_out),
            ]
        )
        assert rc == 0
        out = capsys.readouterr().out
        assert "| Arm | Benchmark | avg@K | cons@K | pass@K | mean_len | clip_ratio |" in out
        assert "| `native_veomni` | `aime24` (K=32) | 52.50% ± 4.10% | 60.00% | 83.33% (k=32) | 11240.5 | 6.25% |" in out
        assert "| `invariant_veomni` | `aime24` (K=32) | 55.00% ± 3.90% | 63.33% | 86.67% (k=32) | 10890.0 | 4.50% |" in out
        assert "| `native_veomni` | `geo3k_test` (K=4) | 64.00% ± 1.80% | 67.00% | 78.00% (k=4) | 412.2 | 1.00% |" in out
        assert "| Arm | Benchmark | pass@1 | pass@4 | pass@8 | pass@16 | pass@32 |" in out
        assert md_out.read_text(encoding="utf-8").strip() == out.strip()
        summary = json.loads(json_out.read_text(encoding="utf-8"))
        assert summary["arms"] == ["native_veomni", "invariant_veomni"]


# =============================================================================
# 5. prepare_rl_assets.py Math Eval Presets (aime24, aime25, math500)
# =============================================================================


class TestPrepareRlAssetsEvalPresets:
    def test_list_includes_aime24_aime25_math500(self, capsys: pytest.CaptureFixture[str]) -> None:
        rc = pra.main(["list"])
        assert rc == 0
        out = capsys.readouterr().out
        assert "aime24" in out
        assert "HuggingFaceH4/aime_2024" in out
        assert "aime25" in out
        assert "math-ai/aime25" in out
        assert "math500" in out
        assert "HuggingFaceH4/MATH-500" in out

    def test_prepare_aime24_parquet_and_aime25_math500_jsonl_to_verl_schema(
        self, tmp_path: Path
    ) -> None:
        import pyarrow as pa
        import pyarrow.parquet as pq

        # 1. aime24 from raw parquet
        raw_aime24 = tmp_path / "raw_aime24" / "data"
        raw_aime24.mkdir(parents=True)
        pq.write_table(
            pa.table(
                {
                    "id": [60, 61],
                    "problem": ["Find x if x + 1 = 205.", "Find y if 2y = 100."],
                    "solution": ["x = 204", "y = 50"],
                    "answer": ["204", "50"],
                }
            ),
            raw_aime24 / "train-00000-of-00001.parquet",
        )
        out_aime24 = tmp_path / "datasets" / "aime24"
        rc24 = pra.main(
            [
                "dataset",
                "aime24",
                "--local-source",
                str(tmp_path / "raw_aime24"),
                "--output-dir",
                str(out_aime24),
            ]
        )
        assert rc24 == 0
        rows24 = pq.read_table(out_aime24 / "test.parquet").to_pylist()
        assert len(rows24) == 2
        assert rows24[0]["data_source"] == "HuggingFaceH4/aime_2024"
        assert rows24[0]["ability"] == "MATH"
        assert rows24[0]["reward_model"] == {"ground_truth": "204", "style": "rule"}
        assert rows24[0]["prompt"][0]["role"] == "user"
        assert rows24[0]["prompt"][0]["content"].endswith(pra.MATH_EVAL_PROMPT_SUFFIX)
        assert rows24[0]["extra_info"]["id"] == "60"

        # 2. aime25 from raw test.jsonl (including id="0")
        raw_aime25 = tmp_path / "raw_aime25"
        raw_aime25.mkdir(parents=True)
        (raw_aime25 / "test.jsonl").write_text(
            "\n".join(
                [
                    json.dumps({"problem": "Find sum of bases.", "answer": "70", "id": "0"}),
                    json.dumps({"problem": "Compute 3^4.", "answer": "81", "id": "1"}),
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        out_aime25 = tmp_path / "datasets" / "aime25"
        res25 = pra.prepare_dataset(
            "aime25",
            output_dir=out_aime25,
            local_source=raw_aime25,
            log=lambda _: None,
        )
        assert res25["rows"] == {"raw": 2, "test": 2}
        rows25 = pq.read_table(out_aime25 / "test.parquet").to_pylist()
        assert rows25[0]["data_source"] == "math-ai/aime25"
        assert rows25[0]["reward_model"]["ground_truth"] == "70"
        assert rows25[0]["extra_info"]["id"] == "0"

        # 3. math500 from raw test.jsonl (preserves subject, level, unique_id)
        raw_math500 = tmp_path / "raw_math500"
        raw_math500.mkdir(parents=True)
        (raw_math500 / "test.jsonl").write_text(
            json.dumps(
                {
                    "problem": "Convert (0, 3) to polar.",
                    "solution": "r=3, theta=pi/2",
                    "answer": r"\left( 3, \frac{\pi}{2} \right)",
                    "subject": "Precalculus",
                    "level": 2,
                    "unique_id": "test/precalculus/807.json",
                }
            )
            + "\n",
            encoding="utf-8",
        )
        out_math500 = tmp_path / "datasets" / "math500"
        res500 = pra.prepare_dataset(
            "math500",
            output_dir=out_math500,
            local_source=raw_math500,
            log=lambda _: None,
        )
        assert res500["rows"] == {"raw": 1, "test": 1}
        row500 = pq.read_table(out_math500 / "test.parquet").to_pylist()[0]
        assert row500["data_source"] == "HuggingFaceH4/MATH-500"
        assert row500["reward_model"]["ground_truth"] == r"\left( 3, \frac{\pi}{2} \right)"
        assert row500["extra_info"]["id"] == "test/precalculus/807.json"
        assert row500["extra_info"]["subject"] == "Precalculus"
        assert row500["extra_info"]["level"] == "2"

        # --verify-only passes cleanly and cache reuse returns status="verified".
        assert (
            pra.main(["dataset", "math500", "--output-dir", str(out_math500), "--verify-only"])
            == 0
        )
        cached = pra.prepare_dataset(
            "math500", output_dir=out_math500, local_source=raw_math500, log=lambda _: None
        )
        assert cached["status"] == "verified"
