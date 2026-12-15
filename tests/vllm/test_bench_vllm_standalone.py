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
