#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Flagship 1-GPU proof: vLLM rollout vs. HF Transformers / VeOmni trainer == `0-ULP` + backward.

1. Generates tokens in vLLM (`temperature > 0, top_p = 1.0, top_k = -1, processed_logprobs`)
   on an irregular `+1`-length prompt (`65` tokens) and records exact IEEE-754 FP32 log-prob bits.
2. Cleanly shuts down vLLM, loads the identical checkpoint into either Hugging Face Transformers
   (`AutoInvariantModelForCausalLM`) or VeOmni (`apply_invariant_kernel_to_veomni`), scores the
   generated trajectory via `compute_token_logprobs`, and asserts `torch.equal` on the raw FP32
   bit patterns (`max_ulp_diff == 0`, `max_abs_diff == 0.0`).
3. Runs `.backward()` through the trainer log-probabilities and verifies finite gradients.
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

from invariant_kernel.transformers import (
    AutoInvariantModelForCausalLM,
    compute_token_logprobs,
)
from invariant_kernel.veomni import (
    apply_invariant_kernel_to_veomni,
    veomni_eager_ops_config,
)
from invariant_kernel.vllm import (
    create_vllm_llm,
    resolve_model_profile,
    vllm_engine_kwargs,
)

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
    tmp_dir: Path | None = None
    _maybe_disable_compile_cache_for_stock_vllm()
    try:
        if args.tiny_random:
            tmp_dir = Path(tempfile.mkdtemp(prefix=f"ik_parity_{args.tiny_spec}_"))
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


def _run_vllm_rollout(
    model_path: str,
    *,
    prompt_ids: list[int],
    gen_tokens: int,
    temperature: float,
    fp8_w8a8: bool,
    tiny_random: bool,
    seed: int,
    extra_kwargs: dict[str, Any],
) -> tuple[list[int], torch.Tensor]:
    llm = None
    try:
        llm = create_vllm_llm(
            model_path,
            fp8_w8a8=fp8_w8a8,
            max_model_len=max(512, len(prompt_ids) + gen_tokens + 64),
            max_num_seqs=4,
            gpu_memory_utilization=0.40 if tiny_random else 0.70,
            logprobs_mode="processed_logprobs",
            **extra_kwargs,
        )
        from vllm import SamplingParams

        sampling = SamplingParams(
            temperature=temperature,
            top_p=1.0,
            top_k=-1,
            seed=seed,
            max_tokens=gen_tokens,
            ignore_eos=True,
            logprobs=1,
        )
        out = llm.generate(
            [{"prompt_token_ids": list(prompt_ids)}], sampling_params=sampling
        )[0].outputs[0]
        gen_ids = list(out.token_ids)
        raw_bits = [
            struct.unpack(">i", struct.pack(">f", float(step_lp[tok_id].logprob)))[0]
            for tok_id, step_lp in zip(gen_ids, out.logprobs, strict=True)
        ]
        return gen_ids, torch.tensor(raw_bits, dtype=torch.int32)
    finally:
        if llm is not None:
            engine_core = getattr(getattr(llm, "llm_engine", None), "engine_core", None)
            if hasattr(engine_core, "shutdown"):
                try:
                    engine_core.shutdown()
                except Exception:  # noqa: BLE001
                    pass
            del llm
        gc.collect()
        torch.cuda.empty_cache()


def _load_trainer_model(
    model_path: str,
    *,
    backend: str,
    fp8_w8a8: bool,
    strict: bool | None,
    device: torch.device,
) -> torch.nn.Module:
    if backend == "transformers":
        model = AutoInvariantModelForCausalLM.from_pretrained(
            model_path,
            fp8_w8a8=fp8_w8a8,
            strict=strict,
            install_vision=False,
        )
        return model.to(device)

    from veomni.models.auto import build_foundation_model

    # Load in FP32 first so checkpoint-exact FP32 A_log / router parameters are never
    # rounded during safetensors load; apply_invariant_kernel_to_veomni guards .to(bf16).
    model = build_foundation_model(
        config_path=model_path,
        weights_path=model_path,
        torch_dtype="float32",
        attn_implementation="sdpa",
        ops_implementation=veomni_eager_ops_config(model_path),
        init_device=str(device),
    )
    apply_invariant_kernel_to_veomni(
        model,
        fp8_w8a8=fp8_w8a8,
        strict=strict,
        install_vision=False,
    )
    return model.to(dtype=torch.bfloat16)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify 0-ULP log-probability parity between vLLM rollout and trainer."
    )
    parser.add_argument("--model", type=str, default="Qwen/Qwen3.5-35B-A3B")
    parser.add_argument(
        "--backend",
        choices=("transformers", "veomni"),
        default="transformers",
        help="Trainer backend used to score vLLM rollout tokens.",
    )
    parser.add_argument("--tiny-random", action="store_true")
    parser.add_argument(
        "--tiny-spec",
        type=str,
        default="qwen35",
        choices=("qwen35", "qwen4_35b", "qwen38", "glm5", "inkling2", "deepseek_v41"),
    )
    parser.add_argument("--fp8", action="store_true", help="Enable opt-in SM100 FP8 W8A8 forward.")
    parser.add_argument("--prompt-len", type=int, default=65, help="+1 irregular prompt length.")
    parser.add_argument("--gen-tokens", type=int, default=64, help="Generated tokens to verify.")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.prompt_len <= 0:
        raise ValueError(f"--prompt-len must be > 0, got {args.prompt_len}")
    if args.gen_tokens <= 0:
        raise ValueError(f"--gen-tokens must be > 0, got {args.gen_tokens}")
    if not math.isfinite(args.temperature) or args.temperature <= 0.0:
        raise ValueError(
            "0-ULP rollout-vs-trainer verification requires finite --temperature > 0.0 "
            f"(vLLM greedy temperature=0.0 records untempered T=1.0 log-probs), got {args.temperature!r}."
        )
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (10, 0):
        raise RuntimeError("This example requires an NVIDIA SM100 (B200) GPU.")

    device = torch.device("cuda:0")
    rng = random.Random(args.seed)
    prompt_ids = [rng.randint(128, 16384) for _ in range(args.prompt_len)]

    with _resolve_model_dir(args) as (model_path, extra_kwargs):
        resolved_profile = resolve_model_profile(model_path)
        preview_kwargs = vllm_engine_kwargs(
            model_path,
            profile=resolved_profile,
            fp8_w8a8=args.fp8,
            configure_env=False,
            **extra_kwargs,
        )
        required_tp = int(preview_kwargs["tensor_parallel_size"])
        visible_gpus = torch.cuda.device_count()
        if visible_gpus < required_tp:
            raise RuntimeError(
                f"vLLM rollout for {model_path!r} ({resolved_profile}) requires "
                f"tensor_parallel_size={required_tp} GPUs, but only {visible_gpus} CUDA "
                f"device(s) are visible. Run with --tiny-random --tiny-spec {resolved_profile} "
                "for 1-GPU 0-ULP verification."
            )
        if required_tp > 1:
            gpu_hbm_gib = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            raise RuntimeError(
                f"Full {resolved_profile} checkpoint ({model_path!r}, rollout TP={required_tp}) "
                f"exceeds single-GPU unsharded trainer HBM ({gpu_hbm_gib:.1f} GiB on cuda:0) in "
                "this 1-GPU verification script. Use --tiny-random --tiny-spec "
                f"{resolved_profile} for 1-GPU 0-ULP verification, or run multi-GPU FSDP2 x EP via "
                "examples/integrations/03_veomni_fsdp2_sft_minimal.py / 04_verl_dropin.sh."
            )

        gen_ids, vllm_bits_cpu = _run_vllm_rollout(
            model_path,
            prompt_ids=prompt_ids,
            gen_tokens=args.gen_tokens,
            temperature=args.temperature,
            fp8_w8a8=args.fp8,
            tiny_random=args.tiny_random,
            seed=args.seed,
            extra_kwargs=extra_kwargs,
        )

        if len(gen_ids) <= 0:
            raise RuntimeError("vLLM rollout returned 0 generated tokens; nothing to verify!")

        model = None
        try:
            model = _load_trainer_model(
                model_path,
                backend=args.backend,
                fp8_w8a8=args.fp8,
                strict=False if args.tiny_random else None,
                device=device,
            )
            model.train()

            full_ids = torch.tensor([prompt_ids + gen_ids], dtype=torch.long, device=device)
            pred_indices = torch.arange(
                len(prompt_ids) - 1,
                len(prompt_ids) - 1 + len(gen_ids),
                dtype=torch.long,
                device=device,
            )
            target_ids = torch.tensor(gen_ids, dtype=torch.long, device=device)

            trainer_lp = compute_token_logprobs(
                model,
                full_ids,
                target_ids=target_ids,
                indices=pred_indices,
                temperature=args.temperature,
            )
            trainer_lp_f32 = trainer_lp.detach().to(torch.float32).contiguous()
            trainer_bits = trainer_lp_f32.cpu().view(torch.int32)
            vllm_lp_f32 = vllm_bits_cpu.view(torch.float32)

            ulp_diff = (trainer_bits.to(torch.int64) - vllm_bits_cpu.to(torch.int64)).abs()
            max_ulp = int(ulp_diff.max().item())
            mismatched = int((ulp_diff != 0).sum().item())
            max_abs_diff = float((trainer_lp_f32.cpu() - vllm_lp_f32).abs().max().item())

            if not torch.equal(trainer_bits, vllm_bits_cpu):
                raise RuntimeError(
                    f"vLLM vs {args.backend} trainer 0-ULP mismatch: "
                    f"{mismatched}/{len(gen_ids)} tokens differed "
                    f"(max_ulp={max_ulp}, max_abs_diff={max_abs_diff})"
                )

            # Verify training backward pass produces finite parameter gradients
            loss = -trainer_lp.mean()
            loss.backward()
            grad_tensors = [
                p.grad for p in model.parameters() if p.requires_grad and p.grad is not None
            ]
            if not grad_tensors:
                raise RuntimeError("Expected non-empty parameter gradients after backward()!")
            if not all(bool(torch.isfinite(g).all()) for g in grad_tensors):
                raise RuntimeError("Non-finite gradient!")

            print(
                f"[PASS 0-ULP] 02_verify_vllm_vs_trainer_0ulp (backend={args.backend}): "
                f"tokens_checked={len(gen_ids)} mismatched_tokens={mismatched} "
                f"max_ulp_diff={max_ulp} max_abs_diff={max_abs_diff} backward=OK"
            )
        finally:
            if model is not None:
                model.zero_grad(set_to_none=True)
                del model
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
