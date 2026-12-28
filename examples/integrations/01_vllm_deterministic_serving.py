#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Drop-in vLLM deterministic serving example (`B = 1` vs `B = 16` ragged batch == `0-ULP`).

Launches vLLM via `invariant_kernel.vllm.create_vllm_llm` with `VLLM_COMPILE (mode=3)`
and `FULL_AND_PIECEWISE` CUDA Graphs enabled, generates tokens across a `B = 16` ragged
`+1`-length prompt batch (`65, 129, 257` tokens), flushes the prefix cache, and proves
that solo `B = 1` requests produce bit-identical token IDs and IEEE-754 FP32 log-probs.

Supports `--tiny-random` (`0 GB` download, `< 45s` on 1x B200) or `--model <hf_id_or_dir>`.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import gc
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import shutil
import struct
import subprocess
import sys
import tempfile
from typing import Any, Iterator

import torch

from invariant_kernel.vllm import create_vllm_llm, vllm_engine_kwargs

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _maybe_disable_compile_cache_for_stock_vllm() -> None:
    """Disable vLLM's outer AOT compile cache only on unpatched stock ``vllm==0.35.0``."""
    try:
        vllm_ver = importlib.metadata.version("vllm")
    except importlib.metadata.PackageNotFoundError:
        return
    if "batchinvariant" not in vllm_ver:
        os.environ.setdefault("VLLM_DISABLE_COMPILE_CACHE", "1")


@contextmanager
def _resolve_model_dir(args: argparse.Namespace) -> Iterator[tuple[str, dict[str, Any]]]:
    """Yield `(model_id_or_dir, extra_vllm_kwargs)` for `--tiny-random` or `--model`."""
    tmp_dir: Path | None = None
    _maybe_disable_compile_cache_for_stock_vllm()
    try:
        if args.tiny_random:
            tmp_dir = Path(tempfile.mkdtemp(prefix=f"ik_tiny_{args.tiny_spec}_"))
            subprocess.run(
                [
                    sys.executable,
                    str(_REPO_ROOT / "tools" / "checkpoints" / "build_tiny_checkpoint.py"),
                    "--from-tiny-spec",
                    args.tiny_spec,
                    "--output-dir",
                    str(tmp_dir),
                    "--seed",
                    str(args.seed),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            model_target = str(tmp_dir)
        else:
            model_target = args.model

        extra: dict[str, Any] = {}
        local_dir = Path(model_target)
        if local_dir.is_dir():
            has_tok = (local_dir / "tokenizer.json").is_file() or (
                local_dir / "tokenizer_config.json"
            ).is_file()
            if not has_tok:
                extra["skip_tokenizer_init"] = True
            cfg_path = local_dir / "config.json"
            if cfg_path.is_file():
                cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
                has_proc = (local_dir / "preprocessor_config.json").is_file() or (
                    local_dir / "processor_config.json"
                ).is_file()
                if "vision_config" in cfg_data and not has_proc:
                    extra["language_model_only"] = True
        yield model_target, extra
    finally:
        if tmp_dir is not None and tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)


def _logprob_fp32_bits(completion: Any) -> list[int]:
    bits: list[int] = []
    for tok_id, step_lp in zip(completion.token_ids, completion.logprobs, strict=True):
        val = float(step_lp[tok_id].logprob)
        bits.append(struct.unpack(">i", struct.pack(">f", val))[0])
    return bits


def _shutdown_vllm(llm: Any) -> None:
    if llm is None:
        return
    engine_core = getattr(getattr(llm, "llm_engine", None), "engine_core", None)
    if hasattr(engine_core, "shutdown"):
        try:
            engine_core.shutdown()
        except Exception:  # noqa: BLE001
            pass


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Deterministic 0-ULP vLLM serving demo.")
    parser.add_argument(
        "--model",
        type=str,
        default="Qwen/Qwen3.5-35B-A3B",
        help="Official Hugging Face repo ID or local checkpoint directory.",
    )
    parser.add_argument(
        "--tiny-random",
        action="store_true",
        help="Materialize a zero-download 4-layer tiny checkpoint for 1-GPU verification.",
    )
    parser.add_argument(
        "--tiny-spec",
        type=str,
        default="qwen35",
        choices=("qwen35", "qwen4_35b", "qwen38", "glm5", "inkling2", "deepseek_v41"),
        help="Registered tiny spec used when --tiny-random is set.",
    )
    parser.add_argument("--fp8", action="store_true", help="Enable opt-in SM100 FP8 W8A8 forward.")
    parser.add_argument("--batch-size", type=int, default=16, help="Ragged batch size (>= 4).")
    parser.add_argument("--gen-tokens", type=int, default=32, help="Tokens generated per request.")
    parser.add_argument("--check-samples", type=int, default=4, help="Solo B=1 requests checked.")
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="Sampling temperature (default: 1.0 to exercise 0-ULP tempered processed_logprobs).",
    )
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args(argv)


def _validate_serving_counts(
    *,
    checked_tokens: int,
    token_mismatches: int,
    bit_mismatches: int,
) -> None:
    if checked_tokens <= 0:
        raise RuntimeError(
            f"Expected checked_tokens > 0 in deterministic serving check, got {checked_tokens}!"
        )
    if token_mismatches != 0:
        raise RuntimeError(f"Found {token_mismatches} token-ID mismatches!")
    if bit_mismatches != 0:
        raise RuntimeError(f"Found {bit_mismatches} FP32 logprob bit mismatches!")


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.batch_size <= 0:
        raise ValueError(f"--batch-size must be > 0, got {args.batch_size}")
    if args.gen_tokens <= 0:
        raise ValueError(f"--gen-tokens must be > 0, got {args.gen_tokens}")
    if args.check_samples <= 0:
        raise ValueError(f"--check-samples must be > 0, got {args.check_samples}")
    if not math.isfinite(args.temperature) or args.temperature < 0.0:
        raise ValueError(f"--temperature must be finite and >= 0.0, got {args.temperature!r}")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (10, 0):
        raise RuntimeError("This example requires an NVIDIA SM100 (B200) GPU.")

    with _resolve_model_dir(args) as (model_path, extra_kwargs):
        preview_kwargs = vllm_engine_kwargs(
            model_path,
            fp8_w8a8=args.fp8,
            configure_env=False,
            **extra_kwargs,
        )
        required_tp = int(preview_kwargs["tensor_parallel_size"])
        visible_gpus = torch.cuda.device_count()
        if visible_gpus < required_tp:
            raise RuntimeError(
                f"Model {model_path!r} defaults to tensor_parallel_size={required_tp} GPUs, "
                f"but only {visible_gpus} CUDA device(s) are visible. Provide >= {required_tp} "
                f"SM100 GPUs or run with --tiny-random for 1-GPU verification."
            )
        llm = None
        try:
            llm = create_vllm_llm(
                model_path,
                fp8_w8a8=args.fp8,
                max_model_len=1024,
                max_num_seqs=max(16, args.batch_size),
                gpu_memory_utilization=0.45 if args.tiny_random else 0.75,
                logprobs_mode="processed_logprobs",
                **extra_kwargs,
            )
            from vllm import SamplingParams

            # Non-128-aligned (+1) ragged prompt lengths exercise arbitrary-length prefill & decode.
            prompt_cycle = (65, 129, 257)
            rng = random.Random(args.seed)
            prompts = [
                {
                    "prompt_token_ids": [
                        rng.randint(128, 16384)
                        for _ in range(prompt_cycle[i % len(prompt_cycle)])
                    ]
                }
                for i in range(args.batch_size)
            ]
            sampling = SamplingParams(
                temperature=args.temperature,
                top_p=1.0,
                top_k=-1,
                seed=args.seed,
                max_tokens=args.gen_tokens,
                min_tokens=args.gen_tokens,
                ignore_eos=True,
                logprobs=1,
            )

            batched_outputs = llm.generate(prompts, sampling_params=sampling)
            n_check = min(args.check_samples, args.batch_size)
            if n_check <= 0:
                raise RuntimeError(
                    f"Expected n_check > 0 solo requests to verify, got {n_check}!"
                )
            token_mismatches = 0
            bit_mismatches = 0
            checked_tokens = 0

            for idx in range(n_check):
                if hasattr(llm, "reset_prefix_cache"):
                    llm.reset_prefix_cache()
                solo_out = llm.generate([prompts[idx]], sampling_params=sampling)[0].outputs[0]
                batch_out = batched_outputs[idx].outputs[0]

                solo_ids = list(solo_out.token_ids)
                batch_ids = list(batch_out.token_ids)
                solo_bits = _logprob_fp32_bits(solo_out)
                batch_bits = _logprob_fp32_bits(batch_out)

                checked_tokens += len(solo_ids)
                token_mismatches += sum(
                    1 for a, b in zip(solo_ids, batch_ids, strict=True) if a != b
                )
                bit_mismatches += sum(
                    1 for a, b in zip(solo_bits, batch_bits, strict=True) if a != b
                )

            _validate_serving_counts(
                checked_tokens=checked_tokens,
                token_mismatches=token_mismatches,
                bit_mismatches=bit_mismatches,
            )
            print(
                f"[PASS 0-ULP] 01_vllm_deterministic_serving: "
                f"batch_size={args.batch_size} solo_checked={n_check} "
                f"tokens_checked={checked_tokens} token_mismatches=0 fp32_bit_mismatches=0"
            )
        finally:
            _shutdown_vllm(llm)
            del llm
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
