# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU-only unit tests for ``tools/bench_vllm_standalone.py`` (including Qwen3.5 FP8 W8A8)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from _shared.loaders import REPO_ROOT
from tools import bench_vllm_standalone as bench


SCRIPT_PATH = REPO_ROOT / "tools" / "bench_vllm_standalone.py"


class TestInvariantFp8ConfigAndValidation:
    def test_valid_arms_includes_invariant_fp8_and_both_stays_stock_plus_bf16(self) -> None:
        assert bench.VALID_ARMS == ("native", "stock", "invariant", "invariant_fp8", "both")

        parser = bench.build_parser()
        both_args = parser.parse_args(
            ["--model-profile", "qwen35", "--arm", "both", "--suite", "quick", "--dry-run"]
        )
        both_plan = bench.build_benchmark_plan(both_args)
        assert both_plan["arms"] == ["stock", "invariant"]
        for case in both_plan["cases"]:
            assert "additional_config" not in case["arms"]["invariant"]["engine_kwargs"]

    def test_qwen35_invariant_fp8_engine_config_matches_invariant_plus_fp8_flag(self) -> None:
        parser = bench.build_parser()
        bf16_args = parser.parse_args(
            [
                "--model-profile",
                "qwen35",
                "--arm",
                "invariant",
                "--batch-size",
                "32",
                "--prompt-len",
                "256",
                "--gen-len",
                "64",
                "--max-model-len",
                "2048",
                "--check-zero-ulp",
                "--dry-run",
            ]
        )
        fp8_args = parser.parse_args(
            [
                "--model-profile",
                "qwen35",
                "--arm",
                "invariant_fp8",
                "--batch-size",
                "32",
                "--prompt-len",
                "256",
                "--gen-len",
                "64",
                "--max-model-len",
                "2048",
                "--check-zero-ulp",
                "--dry-run",
            ]
        )

        bf16_plan = bench.build_engine_config(bf16_args)
        fp8_plan = bench.build_engine_config(fp8_args)

        assert fp8_plan["arm"] == "invariant_fp8"
        assert fp8_plan["model_profile"] == "qwen35"
        assert fp8_plan["runtime_env"] == {
            "VLLM_BATCH_INVARIANT": "1",
            "VLLM_PLUGINS": "invariant_kernel",
        }
        assert fp8_plan["runtime_env"] == bf16_plan["runtime_env"]

        fp8_kwargs = dict(fp8_plan["engine_kwargs"])
        assert fp8_kwargs.pop("additional_config") == {"qwen35_fp8_w8a8": True}
        assert fp8_kwargs == bf16_plan["engine_kwargs"]

        cc = fp8_plan["engine_kwargs"]["compilation_config"]
        assert cc["mode"] == 3
        assert cc["backend"] == "inductor"
        assert cc["cudagraph_mode"] == "FULL_AND_PIECEWISE"
        assert "vllm::qwen35_gated_attention_core" in cc["splitting_ops"]
        assert fp8_plan["workloads"]["zero_ulp_parity"]["enabled"] is True

    @pytest.mark.parametrize(
        "argv",
        [
            ["--model-profile", "gemma4", "--arm", "invariant_fp8", "--dry-run"],
            [
                "--model",
                "./models/gemma-4-26B-A4B-it",
                "--arm",
                "invariant_fp8",
                "--dry-run",
            ],
        ],
    )
    def test_invariant_fp8_fails_closed_for_unsupported_profiles(self, argv: list[str]) -> None:
        parser = bench.build_parser()
        args = parser.parse_args(argv)
        with pytest.raises(ValueError, match="invariant_fp8.*qwen35.*qwen38"):
            bench.validate_args(args)
        with pytest.raises(ValueError, match="invariant_fp8.*qwen35.*qwen38"):
            bench.build_engine_config(args)

    def test_qwen38_invariant_fp8_engine_config_sets_qwen38_flag(self) -> None:
        parser = bench.build_parser()
        bf16_plan = bench.build_engine_config(
            parser.parse_args(["--model-profile", "qwen38", "--arm", "invariant", "--dry-run"])
        )
        fp8_plan = bench.build_engine_config(
            parser.parse_args(["--model-profile", "qwen38", "--arm", "invariant_fp8", "--dry-run"])
        )
        assert fp8_plan["arm"] == "invariant_fp8"
        assert fp8_plan["runtime_env"] == bf16_plan["runtime_env"]
        fp8_kwargs = dict(fp8_plan["engine_kwargs"])
        assert fp8_kwargs.pop("additional_config") == {"qwen38_fp8_w8a8": True}
        assert fp8_kwargs == bf16_plan["engine_kwargs"]


class TestInvariantFp8DryRunAndZeroUlp:
    def test_suite_quick_dry_run_and_subprocess_cli(self) -> None:
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONPATH"] = f"{REPO_ROOT}{os.pathsep}{REPO_ROOT / 'src'}"

        proc = subprocess.run(
            [
                sys.executable,
                str(SCRIPT_PATH),
                "--model-profile",
                "qwen35",
                "--arm",
                "invariant_fp8",
                "--suite",
                "quick",
                "--gpus",
                "0",
                "--check-zero-ulp",
                "--dry-run",
                "--json",
            ],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        payload = json.loads(proc.stdout)
        assert payload["status"] == "dry_run_ok"
        assert payload["dry_run"] is True
        assert payload["arm"] == "invariant_fp8"
        assert payload["arms"] == ["invariant_fp8"]
        assert payload["model_profile"] == "qwen35"
        assert payload["gpu_assignments"] == {"invariant_fp8": "0"}
        assert len(payload["cases"]) == 2
        for case in payload["cases"]:
            arm_plan = case["arms"]["invariant_fp8"]
            assert arm_plan["status"] == "dry_run_ok"
            assert arm_plan["engine_kwargs"]["additional_config"] == {"qwen35_fp8_w8a8": True}
            assert arm_plan["runtime_env"] == {
                "VLLM_BATCH_INVARIANT": "1",
                "VLLM_PLUGINS": "invariant_kernel",
            }
            assert arm_plan["workloads"]["zero_ulp_parity"]["enabled"] is True
        assert "invariant_fp8" in payload["comparison_table_md"]

    def test_suite_subprocess_forwards_invariant_fp8_arm(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        captured_cmds: list[list[str]] = []

        def _fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            del kwargs
            captured_cmds.append(list(cmd))
            out_path = Path(cmd[cmd.index("--json") + 1])
            out_path.write_text(
                json.dumps(
                    {
                        "schema_version": bench.SCHEMA_VERSION,
                        "status": "ok",
                        "arm": "invariant_fp8",
                        "steady_state": {"median_s": 1.25, "gen_tok_per_s": 5000.0},
                        "ragged_mixed": {"median_s": 1.1, "gen_tok_per_s": 4200.0},
                        "zero_ulp_parity": {"passed": True},
                    }
                ),
                encoding="utf-8",
            )
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        monkeypatch.setattr(bench.subprocess, "run", _fake_run)
        args = bench.build_parser().parse_args(
            [
                "--model-profile",
                "qwen35",
                "--arm",
                "invariant_fp8",
                "--suite",
                "quick",
                "--gpus",
                "0",
                "--check-zero-ulp",
            ]
        )
        report = bench.run_benchmark(args)
        assert report["status"] == "ok"
        assert len(captured_cmds) == 2
        for cmd in captured_cmds:
            assert cmd[cmd.index("--arm") + 1] == "invariant_fp8"
            assert "--check-zero-ulp" in cmd

    def test_zero_ulp_parity_passes_additional_config_to_llm(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        seen_llm_kwargs: list[dict[str, Any]] = []
        reset_calls = 0

        class _FakeLLM:
            def __init__(self, **kwargs: Any) -> None:
                seen_llm_kwargs.append(dict(kwargs))

            def get_tokenizer(self) -> Any:
                return SimpleNamespace(vocab_size=32000)

            def reset_prefix_cache(self) -> None:
                nonlocal reset_calls
                reset_calls += 1

            def generate(self, prompts: list[Any], sampling_params: Any) -> list[Any]:
                del sampling_params
                outs = []
                for _ in prompts:
                    tids = [201, 202]
                    lps = [
                        {201: SimpleNamespace(logprob=-0.75)},
                        {202: SimpleNamespace(logprob=-0.125)},
                    ]
                    outs.append(
                        SimpleNamespace(outputs=[SimpleNamespace(token_ids=tids, logprobs=lps)])
                    )
                return outs

        class _FakeSamplingParams:
            def __init__(self, **kwargs: Any) -> None:
                self.kwargs = kwargs

        monkeypatch.setitem(
            sys.modules,
            "vllm",
            SimpleNamespace(LLM=_FakeLLM, SamplingParams=_FakeSamplingParams),
        )
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)

        args = bench.build_parser().parse_args(
            [
                "--model-profile",
                "qwen35",
                "--arm",
                "invariant_fp8",
                "--batch-size",
                "4",
                "--prompt-len",
                "64",
                "--gen-len",
                "2",
                "--max-model-len",
                "256",
                "--check-zero-ulp",
                "--parity-samples",
                "2",
                "--warmup-iters",
                "0",
                "--bench-iters",
                "1",
                "--cache-root",
                "/tmp/nonexistent-cache-root-fp8",
            ]
        )
        report = bench._run_single_arm_single_case(args)
        assert report["status"] == "ok"
        assert report["arm"] == "invariant_fp8"
        assert report["zero_ulp_parity"]["passed"] is True
        assert reset_calls == 2
        assert len(seen_llm_kwargs) == 1
        assert seen_llm_kwargs[0]["additional_config"] == {"qwen35_fp8_w8a8": True}
        assert seen_llm_kwargs[0]["compilation_config"]["mode"] == 3
        assert seen_llm_kwargs[0]["compilation_config"]["cudagraph_mode"] == "FULL_AND_PIECEWISE"


def test_qwen38_defaults_to_chunked_prefill_without_whole_prefill_scheduler() -> None:
    parser = bench.build_parser()
    args = parser.parse_args(
        ["--model-profile", "qwen38", "--arm", "both", "--suite", "quick", "--dry-run"]
    )
    plan = bench.build_benchmark_plan(args)
    assert plan["arms"] == ["stock", "invariant"]
    for case in plan["cases"]:
        for arm_label in ("stock", "invariant"):
            ek = case["arms"][arm_label]["engine_kwargs"]
            assert ek["enable_chunked_prefill"] is True
            assert "scheduler_cls" not in ek
            assert ek["compilation_config"]["cudagraph_mode"] == "FULL_AND_PIECEWISE"
            if arm_label == "invariant":
                assert ek["compilation_config"]["mode"] == 3


def test_glm5_enables_expert_parallel_and_symmetric_bf16_kv_cache_and_fp8_flag() -> None:
    parser = bench.build_parser()
    # 1. With tp_size > 1 (e.g. TP=8), both native/stock and invariant arms set enable_expert_parallel=True
    #    and symmetric kv_cache_dtype="bfloat16".
    both_args = parser.parse_args(
        [
            "--model-profile",
            "glm5",
            "--arm",
            "both",
            "--tensor-parallel-size",
            "8",
            "--suite",
            "quick",
            "--dry-run",
        ]
    )
    both_plan = bench.build_benchmark_plan(both_args)
    assert both_plan["arms"] == ["stock", "invariant"]
    for case in both_plan["cases"]:
        for arm_label in ("stock", "invariant"):
            ek = case["arms"][arm_label]["engine_kwargs"]
            assert ek["tensor_parallel_size"] == 8
            assert ek["enable_expert_parallel"] is True
            assert ek["kv_cache_dtype"] == "bfloat16"

    # 2. Native alias ("native") and invariant_fp8 both preserve symmetric kv_cache_dtype="bfloat16",
    #    enable_expert_parallel=True when tp_size > 1 (False/omitted when tp_size == 1), and
    #    canonical_arm FP8 additional_config routing.
    native_tp1 = bench.build_engine_config(
        parser.parse_args(
            ["--model-profile", "glm5", "--arm", "native", "--tensor-parallel-size", "1", "--dry-run"]
        )
    )
    assert native_tp1["engine_kwargs"]["kv_cache_dtype"] == "bfloat16"
    assert not native_tp1["engine_kwargs"].get("enable_expert_parallel", False)

    inv_tp8 = bench.build_engine_config(
        parser.parse_args(
            ["--model-profile", "glm5", "--arm", "invariant", "--tensor-parallel-size", "8", "--dry-run"]
        )
    )
    fp8_tp8 = bench.build_engine_config(
        parser.parse_args(
            [
                "--model-profile",
                "glm5",
                "--arm",
                "invariant_fp8",
                "--tensor-parallel-size",
                "8",
                "--dry-run",
            ]
        )
    )
    assert fp8_tp8["arm"] == "invariant_fp8"
    assert fp8_tp8["engine_kwargs"]["enable_expert_parallel"] is True
    assert fp8_tp8["engine_kwargs"]["kv_cache_dtype"] == "bfloat16"
    fp8_kwargs = dict(fp8_tp8["engine_kwargs"])
    assert fp8_kwargs.pop("additional_config") == {"glm5_fp8_w8a8": True}
    assert fp8_kwargs == inv_tp8["engine_kwargs"]


def test_skip_tokenizer_init_cli_and_resolve_vocab_upper(tmp_path: Path) -> None:
    """Generic --skip-tokenizer-init flag wires skip_tokenizer_init=True and bypasses get_tokenizer()."""
    from types import SimpleNamespace

    parser = bench.build_parser()
    cfg_default = bench.build_engine_config(
        parser.parse_args(["--model-profile", "qwen35", "--arm", "invariant", "--dry-run"])
    )
    assert "skip_tokenizer_init" not in cfg_default["engine_kwargs"]

    cfg_skip = bench.build_engine_config(
        parser.parse_args(
            [
                "--model-profile",
                "qwen35",
                "--arm",
                "invariant",
                "--skip-tokenizer-init",
                "--dry-run",
            ]
        )
    )
    assert cfg_skip["engine_kwargs"]["skip_tokenizer_init"] is True

    # 1. When skip_tokenizer_init=True, get_tokenizer() must NEVER be called; falls back to model_config then config.json.
    class _FailTokLLM:
        def __init__(self, vocab: int | None = None) -> None:
            self.llm_engine = (
                SimpleNamespace(model_config=SimpleNamespace(get_vocab_size=lambda: vocab))
                if vocab is not None
                else None
            )

        def get_tokenizer(self):
            raise AssertionError("get_tokenizer() must not be called when skip_tokenizer_init=True")

    assert bench._resolve_vocab_upper(_FailTokLLM(vocab=2048), str(tmp_path), skip_tokenizer_init=True) == 2048 - 64

    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir()
    (ckpt_dir / "config.json").write_text(
        json.dumps({"text_config": {"vocab_size": 10000}}), encoding="utf-8"
    )
    assert bench._resolve_vocab_upper(_FailTokLLM(vocab=None), str(ckpt_dir), skip_tokenizer_init=True) == 10000 - 64

    # 2. When skip_tokenizer_init=False, reads tokenizer.vocab_size cleanly and caps at 30000.
    ok_llm = SimpleNamespace(get_tokenizer=lambda: SimpleNamespace(vocab_size=151936))
    assert bench._resolve_vocab_upper(ok_llm, str(tmp_path), skip_tokenizer_init=False) == 30000


class TestConcurrencySweepAndEngineInit:
    def test_concurrency_suite_plan_and_fail_closed_max_num_seqs(self) -> None:
        assert "concurrency" in bench.VALID_SUITES
        assert bench.CONCURRENCY_SWEEP_BATCH_SIZES == (1, 2, 16, 32, 64, 96, 128, 256, 512)
        for sz in (192, 320, 384, 512):
            assert sz in bench.DEFAULT_CUDAGRAPH_CAPTURE_SIZES

        parser = bench.build_parser()
        # Reject --max-num-seqs < 512 under --suite concurrency.
        bad_args = parser.parse_args(
            [
                "--model-profile",
                "qwen35",
                "--arm",
                "invariant",
                "--suite",
                "concurrency",
                "--max-num-seqs",
                "256",
                "--dry-run",
            ]
        )
        with pytest.raises(ValueError, match="--max-num-seqs.*512"):
            bench.validate_args(bad_args)

        # Default --suite concurrency auto-enforces max_num_seqs >= 512 and cudagraph capture sizes up to 512.
        args = parser.parse_args(
            [
                "--model-profile",
                "qwen35",
                "--arm",
                "both",
                "--suite",
                "concurrency",
                "--gpus",
                "0,1",
                "--check-zero-ulp",
                "--dry-run",
            ]
        )
        plan = bench.build_benchmark_plan(args)
        assert plan["status"] == "dry_run_ok"
        assert plan["suite"] == "concurrency"
        assert plan["single_engine_instance"] is True
        assert plan["execution_mode"] == "parallel"
        assert [c["batch_size"] for c in plan["cases"]] == [1, 2, 16, 32, 64, 96, 128, 256, 512]
        for entry in plan["cases"]:
            assert entry["prompt_len"] == 512
            assert entry["gen_len"] == 128
            for arm_label in ("stock", "invariant"):
                ek = entry["arms"][arm_label]["engine_kwargs"]
                assert ek["max_num_seqs"] >= 512
                cg_sizes = ek["compilation_config"]["cudagraph_capture_sizes"]
                assert 512 in cg_sizes
                assert max(cg_sizes) >= 512
                assert set(bench.CONCURRENCY_SWEEP_BATCH_SIZES).issubset(set(cg_sizes))
        assert "Jitter (max/med)" in plan["comparison_table_md"]
        assert "Init (s)" in plan["comparison_table_md"]

    def test_concurrency_sweep_boots_single_llm_and_records_init_and_jitter(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        seen_llm_kwargs: list[dict[str, Any]] = []
        reset_calls = 0
        # Deterministic perf_counter ticks: init takes 12.5s; each steady/ragged iter takes known deltas.
        clock_val = [0.0]

        def _fake_perf_counter() -> float:
            return clock_val[0]

        class _FakeLLM:
            def __init__(self, **kwargs: Any) -> None:
                seen_llm_kwargs.append(dict(kwargs))
                clock_val[0] += 12.5

            def get_tokenizer(self) -> Any:
                return SimpleNamespace(vocab_size=32000)

            def reset_prefix_cache(self) -> None:
                nonlocal reset_calls
                reset_calls += 1

            def generate(self, prompts: list[Any], sampling_params: Any) -> list[Any]:
                del sampling_params
                # Advance clock with a mild deterministic jitter pattern across calls.
                clock_val[0] += 0.10 + (0.01 if len(prompts) == 512 else 0.0)
                outs = []
                for _ in prompts:
                    tids = [101, 102]
                    lps = [
                        {101: SimpleNamespace(logprob=-0.5)},
                        {102: SimpleNamespace(logprob=-0.25)},
                    ]
                    outs.append(
                        SimpleNamespace(outputs=[SimpleNamespace(token_ids=tids, logprobs=lps)])
                    )
                return outs

        class _FakeSamplingParams:
            def __init__(self, **kwargs: Any) -> None:
                self.kwargs = kwargs

        monkeypatch.setitem(
            sys.modules,
            "vllm",
            SimpleNamespace(LLM=_FakeLLM, SamplingParams=_FakeSamplingParams),
        )
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
        monkeypatch.setattr(bench.time, "perf_counter", _fake_perf_counter)

        args = bench.build_parser().parse_args(
            [
                "--model-profile",
                "qwen35",
                "--arm",
                "invariant",
                "--suite",
                "concurrency",
                "--warmup-iters",
                "0",
                "--bench-iters",
                "3",
                "--cache-root",
                "/tmp/nonexistent-cache-root-conc",
            ]
        )
        report = bench.run_benchmark(args)
        assert report["status"] == "ok"
        assert report["single_engine_instance"] is True
        # Exactly ONE booted LLM instance across all 9 concurrency points!
        assert len(seen_llm_kwargs) == 1
        assert seen_llm_kwargs[0]["max_num_seqs"] >= 512
        assert 512 in seen_llm_kwargs[0]["compilation_config"]["cudagraph_capture_sizes"]
        assert reset_calls == len(bench.CONCURRENCY_SWEEP_BATCH_SIZES)
        assert report["engine_init_s"] == pytest.approx(12.5)
        assert report["engine_init_s_by_arm"] == {"invariant": pytest.approx(12.5)}
        assert len(report["cases"]) == 9
        for entry in report["cases"]:
            arm_rep = entry["arms"]["invariant"]
            assert arm_rep["status"] == "ok"
            assert arm_rep["engine_init_s"] == pytest.approx(12.5)
            assert len(arm_rep["steady_iter_latencies_s"]) == 3
            assert arm_rep["steady_jitter_ratio"] == pytest.approx(1.0, abs=1e-3)
            assert arm_rep["steady_state"]["jitter_ratio"] == arm_rep["steady_jitter_ratio"]
        assert "12.5" in report["comparison_table_md"]
        assert "1.000x" in report["comparison_table_md"]

    def test_summarize_timings_computes_exact_jitter_ratio_and_arm_both_uses_two_subprocesses(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # 1. Exact max / median jitter calculation.
        s = bench._summarize_timings(
            [1.0, 1.0, 1.3],
            batch_size=64,
            total_prompt_tokens=64 * 512,
            total_gen_tokens=64 * 128,
        )
        assert s["latencies_s"] == [1.0, 1.0, 1.3]
        assert s["median_s"] == pytest.approx(1.0)
        assert s["max_s"] == pytest.approx(1.3)
        assert s["jitter_ratio"] == pytest.approx(1.3)

        # 2. --arm both --suite concurrency runs 1 child process per arm (2 total, never 18).
        sub_calls: list[tuple[str, str | None, bool]] = []

        def _fake_conc_sub(args, *, arm_label, cuda_visible_devices, check_zero_ulp):
            del args
            sub_calls.append((arm_label, cuda_visible_devices, check_zero_ulp))
            init_s = 42.0 if arm_label == "stock" else 55.5
            cases = []
            for bs in bench.CONCURRENCY_SWEEP_BATCH_SIZES:
                cid = f"bs{bs}_p512_g128"
                cases.append(
                    {
                        "case_id": cid,
                        "batch_size": bs,
                        "prompt_len": 512,
                        "gen_len": 128,
                        "max_model_len": 2048,
                        "arms": {
                            arm_label: {
                                "status": "ok",
                                "arm": arm_label,
                                "engine_init_s": init_s,
                                "steady_state": {
                                    "median_s": 1.0,
                                    "max_s": 1.05,
                                    "jitter_ratio": 1.05,
                                    "gen_tok_per_s": float(bs * 128),
                                },
                                "steady_iter_latencies_s": [0.98, 1.0, 1.05],
                                "steady_jitter_ratio": 1.05,
                                "ragged_mixed": {"median_s": 0.9, "gen_tok_per_s": float(bs * 100)},
                                **(
                                    {"zero_ulp_parity": {"passed": True}}
                                    if check_zero_ulp
                                    else {}
                                ),
                            }
                        },
                    }
                )
            return {
                "schema_version": 1,
                "status": "ok",
                "arm": arm_label,
                "engine_init_s": init_s,
                "cases": cases,
            }

        monkeypatch.setattr(bench, "_run_arm_concurrency_subprocess", _fake_conc_sub)
        args = bench.build_parser().parse_args(
            [
                "--model-profile",
                "qwen35",
                "--arm",
                "both",
                "--suite",
                "concurrency",
                "--gpus",
                "6,7",
                "--check-zero-ulp",
            ]
        )
        rep = bench.run_benchmark(args)
        assert rep["status"] == "ok"
        assert len(sub_calls) == 2
        assert ("stock", "6", False) in sub_calls
        assert ("invariant", "7", True) in sub_calls
        assert rep["engine_init_s_by_arm"] == {"stock": 42.0, "invariant": 55.5}
        assert len(rep["cases"]) == 9
        assert rep["cases"][-1]["batch_size"] == 512
        assert rep["cases"][-1]["comparison"]["invariant_engine_init_s"] == 55.5
        assert rep["cases"][-1]["comparison"]["invariant_steady_jitter_ratio"] == 1.05


class TestCodexRound1VllmFixes:
    """Anti-regression CPU tests for P0-4, P1-7, and P1-9 in bench_vllm_standalone.py."""

    @pytest.mark.parametrize(
        ("gen_len", "emitted_len", "expect_pass"),
        [
            (4, 4, True),
            (4, 0, False),
            (4, 2, False),
        ],
    )
    def test_p0_4_zero_ulp_parity_requires_exact_expected_checked_tokens(
        self,
        monkeypatch: pytest.MonkeyPatch,
        gen_len: int,
        emitted_len: int,
        expect_pass: bool,
    ) -> None:
        class _FakeLLM:
            def __init__(self, **kwargs: Any) -> None:
                del kwargs

            def get_tokenizer(self) -> Any:
                return SimpleNamespace(vocab_size=32000)

            def reset_prefix_cache(self) -> None:
                pass

            def generate(self, prompts: list[Any], sampling_params: Any) -> list[Any]:
                del sampling_params
                outs = []
                for _ in prompts:
                    tids = [300 + i for i in range(emitted_len)]
                    lps = [{300 + i: SimpleNamespace(logprob=-0.25)} for i in range(emitted_len)]
                    outs.append(
                        SimpleNamespace(outputs=[SimpleNamespace(token_ids=tids, logprobs=lps)])
                    )
                return outs

        class _FakeSamplingParams:
            def __init__(self, **kwargs: Any) -> None:
                self.kwargs = kwargs

        monkeypatch.setitem(
            sys.modules,
            "vllm",
            SimpleNamespace(LLM=_FakeLLM, SamplingParams=_FakeSamplingParams),
        )
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)

        args = bench.build_parser().parse_args(
            [
                "--model-profile",
                "qwen35",
                "--arm",
                "invariant",
                "--batch-size",
                "4",
                "--prompt-len",
                "64",
                "--gen-len",
                str(gen_len),
                "--max-model-len",
                "256",
                "--check-zero-ulp",
                "--parity-samples",
                "2",
                "--warmup-iters",
                "0",
                "--bench-iters",
                "1",
                "--cache-root",
                "/tmp/nonexistent-cache-root-p04",
            ]
        )
        rep = bench._run_single_arm_single_case(args)
        parity = rep["zero_ulp_parity"]
        assert parity["expected_checked_tokens"] == 2 * gen_len
        assert parity["tokens_checked"] == 2 * emitted_len
        assert parity["token_id_mismatches"] == 0
        assert parity["logprob_bit_mismatches"] == 0
        assert parity["passed"] is expect_pass
        assert rep["status"] == ("ok" if expect_pass else "parity_failed")

    def test_p1_7_concurrency_parent_propagates_child_failure_and_marks_missing_cases_failed(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        def _full_cases(arm_label: str) -> list[dict[str, Any]]:
            return [
                {
                    "case_id": f"bs{bs}_p512_g128",
                    "batch_size": bs,
                    "prompt_len": 512,
                    "gen_len": 128,
                    "max_model_len": 2048,
                    "arms": {
                        arm_label: {
                            "status": "ok",
                            "arm": arm_label,
                            "engine_init_s": 10.0,
                            "steady_state": {"median_s": 1.0, "max_s": 1.0, "jitter_ratio": 1.0, "gen_tok_per_s": 1000.0},
                            "steady_jitter_ratio": 1.0,
                            "ragged_mixed": {"median_s": 1.0, "gen_tok_per_s": 900.0},
                            "peak_mem_reserved_gib": 120.0,
                            "allocator_oom_retries": 0,
                            "degradations": [],
                        }
                    },
                }
                for bs in bench.CONCURRENCY_SWEEP_BATCH_SIZES
            ]

        # 1. Child writes all 9 "ok" cases then exits nonzero (sweep status="failed", rc=137).
        def _fake_failed_sweep(args, *, arm_label, cuda_visible_devices, check_zero_ulp):
            del args, cuda_visible_devices, check_zero_ulp
            return {
                "schema_version": 1,
                "status": "failed" if arm_label == "invariant" else "ok",
                "returncode": 137 if arm_label == "invariant" else 0,
                "error": "SIGKILL after writing cases" if arm_label == "invariant" else None,
                "arm": arm_label,
                "engine_init_s": 10.0,
                "peak_mem_reserved_gib": 120.0,
                "allocator_oom_retries": 0,
                "degradations": [],
                "cases": _full_cases(arm_label),
            }

        monkeypatch.setattr(bench, "_run_arm_concurrency_subprocess", _fake_failed_sweep)
        args = bench.build_parser().parse_args(
            ["--model-profile", "qwen35", "--arm", "both", "--suite", "concurrency", "--gpus", "0,1"]
        )
        rep_fail = bench.run_benchmark(args)
        assert rep_fail["status"] == "failed"
        assert rep_fail["arm_sweep_status"]["invariant"] == "failed"
        assert rep_fail["arm_sweep_returncode"]["invariant"] == 137
        assert any("child concurrency sweep failed" in s for s in rep_fail["sweep_failures"])

        # 2. Child returns sweep status="ok", rc=0, but drops bs512_p512_g128 -> missing case is "failed"!
        def _fake_missing_case_sweep(args, *, arm_label, cuda_visible_devices, check_zero_ulp):
            del args, cuda_visible_devices, check_zero_ulp
            cases = _full_cases(arm_label)
            if arm_label == "invariant":
                cases = [c for c in cases if c["case_id"] != "bs512_p512_g128"]
            return {
                "schema_version": 1,
                "status": "ok",
                "returncode": 0,
                "arm": arm_label,
                "engine_init_s": 10.0,
                "peak_mem_reserved_gib": 120.0,
                "allocator_oom_retries": 0,
                "degradations": [],
                "cases": cases,
            }

        monkeypatch.setattr(bench, "_run_arm_concurrency_subprocess", _fake_missing_case_sweep)
        rep_missing = bench.run_benchmark(args)
        assert rep_missing["status"] == "failed"
        last_inv = rep_missing["cases"][-1]["arms"]["invariant"]
        assert last_inv["status"] == "failed"
        assert "missing concurrency sweep case" in last_inv["error"]
        assert any("missing concurrency case bs512_p512_g128" in s for s in rep_missing["sweep_failures"])

        # 3. Direct _run_arm_concurrency_subprocess propagates nonzero exit after valid JSON.
        monkeypatch.undo()

        def _fake_subproc_run(cmd, **kwargs):
            del kwargs
            out_p = Path(cmd[cmd.index("--json") + 1])
            out_p.write_text(
                json.dumps({"schema_version": 1, "status": "ok", "cases": _full_cases("invariant")}),
                encoding="utf-8",
            )
            return subprocess.CompletedProcess(cmd, 139, stdout="", stderr="Segmentation fault")

        monkeypatch.setattr(bench.subprocess, "run", _fake_subproc_run)
        sub_res = bench._run_arm_concurrency_subprocess(
            args, arm_label="invariant", cuda_visible_devices="0", check_zero_ulp=False
        )
        assert sub_res["status"] == "failed"
        assert sub_res["returncode"] == 139

    def test_p1_9_vllm_worker_telemetry_collects_hbm_retries_degradations_and_exposes_missing(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from invariant_kernel.kernels.common.degradation import (
            record_degradation,
            reset_degradations,
        )

        # 1. Worker extension method collects CUDA reserved/alloc/retries/ooms + degradations.
        reset_degradations()
        try:
            record_degradation("fa4", "test_fallback", "unit test degradation", bucket="unit")
            monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
            monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda _dev=None: int(142.5 * (1024**3)))
            monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda _dev=None: int(130.0 * (1024**3)))
            monkeypatch.setattr(
                torch.cuda,
                "memory_stats",
                lambda _dev=None: {"num_alloc_retries": 2, "num_ooms": 1},
            )
            worker_stub = SimpleNamespace(rank=1, device="cuda:1")
            ext = bench.StandaloneBenchWorkerTelemetryExtension()
            w_tel = bench.StandaloneBenchWorkerTelemetryExtension.invrl_collect_worker_telemetry(worker_stub)
            assert ext is not None
            assert w_tel["rank"] == 1
            assert w_tel["peak_mem_reserved_gib"] == pytest.approx(142.5)
            assert w_tel["peak_mem_alloc_gib"] == pytest.approx(130.0)
            assert w_tel["allocator_oom_retries"] == 2
            assert w_tel["cuda_ooms"] == 1
            assert len(w_tel["degradations"]) == 1
            assert w_tel["degradations"][0]["full_code"] == "fa4/test_fallback"
        finally:
            reset_degradations()

        # 2. End-to-end single-case run collects multi-worker RPC telemetry & passes worker_extension_cls.
        seen_kwargs: list[dict[str, Any]] = []

        class _TelemetryLLM:
            def __init__(self, **kwargs: Any) -> None:
                seen_kwargs.append(dict(kwargs))

            def get_tokenizer(self) -> Any:
                return SimpleNamespace(vocab_size=32000)

            def reset_prefix_cache(self) -> None:
                pass

            def generate(self, prompts: list[Any], sampling_params: Any) -> list[Any]:
                del sampling_params
                return [
                    SimpleNamespace(
                        outputs=[
                            SimpleNamespace(
                                token_ids=[11, 12],
                                logprobs=[
                                    {11: SimpleNamespace(logprob=-0.5)},
                                    {12: SimpleNamespace(logprob=-0.5)},
                                ],
                            )
                        ]
                    )
                    for _ in prompts
                ]

            def collective_rpc(self, method: str) -> list[dict[str, Any]]:
                assert method == "invrl_collect_worker_telemetry"
                return [
                    {
                        "rank": 0,
                        "peak_mem_reserved_gib": 140.0,
                        "peak_mem_alloc_gib": 128.0,
                        "allocator_oom_retries": 0,
                        "cuda_ooms": 0,
                        "degradations": [],
                    },
                    {
                        "rank": 1,
                        "peak_mem_reserved_gib": 148.5,
                        "peak_mem_alloc_gib": 135.25,
                        "allocator_oom_retries": 2,
                        "cuda_ooms": 0,
                        "degradations": [
                            {
                                "category": "gdn",
                                "code": "slow_path",
                                "full_code": "gdn/slow_path",
                                "bucket": "decode",
                                "severity": "warning",
                                "count": 1,
                                "message": "worker 1 degraded",
                                "metadata": {},
                            }
                        ],
                    },
                ]

        class _FakeSP:
            def __init__(self, **kwargs: Any) -> None:
                self.kwargs = kwargs

        monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=_TelemetryLLM, SamplingParams=_FakeSP))
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)

        args = bench.build_parser().parse_args(
            [
                "--model-profile",
                "qwen35",
                "--arm",
                "invariant",
                "--tp",
                "2",
                "--batch-size",
                "2",
                "--prompt-len",
                "32",
                "--gen-len",
                "2",
                "--max-model-len",
                "128",
                "--warmup-iters",
                "0",
                "--bench-iters",
                "1",
                "--cache-root",
                "/tmp/nonexistent-cache-root-p19",
            ]
        )
        rep = bench._run_single_arm_single_case(args)
        assert seen_kwargs[0]["worker_extension_cls"] == bench._WORKER_TELEMETRY_EXT_QUALNAME
        assert rep["telemetry_available"] is True
        assert rep["telemetry_workers_queried"] == 2
        assert rep["peak_mem_reserved_gib"] == pytest.approx(148.5)
        assert rep["allocator_oom_retries"] == 2
        assert rep["allocator_oom_retries_max_rank"] == 2
        assert len(rep["degradations"]) == 1
        assert rep["degradations"][0]["full_code"] == "gdn/slow_path"

        # 2b. R2-P1-3: Partial worker response (2 rows when TP=4 expected) marks telemetry unavailable,
        # preserves any positive observed failure signal, and NEVER fabricates clean 0/[] when workers are missing.
        partial_tel = bench._collect_vllm_worker_telemetry(
            _TelemetryLLM(), expected_workers=4
        )
        assert partial_tel["telemetry_available"] is False
        assert partial_tel["telemetry_workers_queried"] == 2
        assert partial_tel["peak_mem_reserved_gib"] is None
        assert partial_tel["allocator_oom_retries"] == 2
        assert "expected 4" in str(partial_tel["telemetry_error"])

        class _CleanPartialLLM:
            def collective_rpc(self, method: str) -> list[dict[str, Any]]:
                del method
                return [
                    {
                        "peak_mem_reserved_gib": 100.0,
                        "peak_mem_alloc_gib": 90.0,
                        "allocator_oom_retries": 0,
                        "cuda_ooms": 0,
                        "degradations": [],
                    }
                    for _ in range(2)
                ]

        clean_partial_tel = bench._collect_vllm_worker_telemetry(
            _CleanPartialLLM(), expected_workers=4
        )
        assert clean_partial_tel["telemetry_available"] is False
        assert clean_partial_tel["peak_mem_reserved_gib"] is None
        assert clean_partial_tel["allocator_oom_retries"] is None
        assert clean_partial_tel["degradations"] is None
        assert "expected 4" in str(clean_partial_tel["telemetry_error"])

        # 2c. Final Carbon P2: conflicting explicit worker_extension_cls fails fast with ValueError.
        with pytest.raises(ValueError, match="Conflicting worker_extension_cls|already specified worker_extension_cls"):
            bench._boot_llm_with_env(
                args,
                model_profile="qwen35",
                engine_kwargs={
                    "model": "stub",
                    "tensor_parallel_size": 1,
                    "worker_extension_cls": "custom.pkg.OtherWorkerExtension",
                },
                runtime_env={},
            )

        # 3. Failed/unavailable collective_rpc explicitly exposes None instead of fabricating 0 / [].
        class _BrokenRpcLLM:
            def collective_rpc(self, method: str) -> list[dict[str, Any]]:
                del method
                raise RuntimeError("worker rpc unavailable")

        unavail = bench._collect_vllm_worker_telemetry(_BrokenRpcLLM())
        assert unavail["telemetry_available"] is False
        assert unavail["peak_mem_reserved_gib"] is None
        assert unavail["allocator_oom_retries"] is None
        assert unavail["degradations"] is None
        assert "worker rpc unavailable" in unavail["telemetry_error"]

        # 4. Aggregator preserves None when any child lacks telemetry and never masks it as 0/[].
        agg_partial = bench._aggregate_vllm_telemetry(
            [
                {"peak_mem_reserved_gib": 140.0, "allocator_oom_retries": 0, "cuda_ooms": 0, "degradations": []},
                {"peak_mem_reserved_gib": None, "allocator_oom_retries": None, "cuda_ooms": None, "degradations": None},
            ]
        )
        assert agg_partial["telemetry_available"] is False
        assert agg_partial["peak_mem_reserved_gib"] is None
        assert agg_partial["allocator_oom_retries"] is None
        assert agg_partial["degradations"] is None
