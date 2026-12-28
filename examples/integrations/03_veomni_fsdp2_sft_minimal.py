#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Minimal `torchrun` VeOmni FSDP2 (`x EP`) packed-sequence SFT training loop.

Demonstrates how to wire Invariant Kernel into a VeOmni FSDP2 training loop using:
  - `veomni_eager_ops_config` (prevents VeOmni from overriding invariant ops with Liger/FLA)
  - `apply_invariant_kernel_to_veomni` (installs 0-ULP forward + SM100 backward + chunked head)
  - `veomni_fp32_param_context` (preserves FP32 `A_log` / routers & CPU-offloaded PLE across FSDP2)
  - `compute_token_logprobs` on packed varlen (`cu_seqlens`) irregular `+1`-length sequences

Run on 1x B200 (`0 GB` download):
  torchrun --standalone --nproc_per_node=1 examples/integrations/03_veomni_fsdp2_sft_minimal.py --tiny-random
Run on 8x B200 with an official checkpoint:
  torchrun --standalone --nproc_per_node=8 examples/integrations/03_veomni_fsdp2_sft_minimal.py --model Qwen/Qwen3.5-35B-A3B
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any

import torch
import torch.distributed as dist

from invariant_kernel.transformers import compute_token_logprobs
from invariant_kernel.veomni import (
    apply_invariant_kernel_to_veomni,
    veomni_eager_ops_config,
    veomni_fp32_param_context,
)
from invariant_kernel.vllm import resolve_model_profile

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_safetensors_index(model_dir: str) -> dict[str, int]:
    idx_file = Path(model_dir) / "model.safetensors.index.json"
    if not idx_file.is_file():
        return {}
    weight_map = json.loads(idx_file.read_text(encoding="utf-8")).get("weight_map") or {}
    return {str(fqn): int(str(fname).split("-")[1]) for fqn, fname in weight_map.items()}


def _build_packed_batch(
    seq_lengths: tuple[int, ...],
    *,
    device: torch.device,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build packed varlen `input_ids [1, T]`, `position_ids [1, T]`, `cu_seqlens`, and causal targets."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    total_tokens = sum(seq_lengths)
    input_ids = torch.randint(128, 16384, (1, total_tokens), generator=gen, dtype=torch.long).to(
        device
    )
    position_ids = (
        torch.cat([torch.arange(length, dtype=torch.long) for length in seq_lengths])
        .unsqueeze(0)
        .to(device)
    )
    cu_vals = [0]
    for length in seq_lengths:
        cu_vals.append(cu_vals[-1] + length)
    cu_seqlens = torch.tensor(cu_vals, dtype=torch.int32, device=device)

    valid_idx_parts: list[torch.Tensor] = []
    target_parts: list[torch.Tensor] = []
    flat = input_ids.squeeze(0)
    cursor = 0
    for length in seq_lengths:
        valid_idx_parts.append(
            torch.arange(cursor, cursor + length - 1, dtype=torch.long, device=device)
        )
        target_parts.append(flat[cursor + 1 : cursor + length])
        cursor += length

    return (
        input_ids,
        position_ids,
        cu_seqlens,
        torch.cat(valid_idx_parts, dim=0),
        torch.cat(target_parts, dim=0),
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Minimal VeOmni FSDP2 packed-sequence SFT demo.")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3.5-35B-A3B")
    parser.add_argument("--tiny-random", action="store_true")
    parser.add_argument(
        "--tiny-spec",
        type=str,
        default="qwen35",
        choices=("qwen35", "qwen4_35b", "qwen38", "glm5", "inkling2", "deepseek_v41"),
    )
    parser.add_argument("--fp8", action="store_true", help="Enable opt-in SM100 FP8 W8A8 forward.")
    parser.add_argument("--ep-size", type=int, default=1, help="Expert Parallel group size.")
    parser.add_argument("--steps", type=int, default=2, help="SFT optimization steps to execute.")
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.ep_size < 1:
        raise ValueError(f"--ep-size must be >= 1, got {args.ep_size}")
    if args.steps <= 0:
        raise ValueError(f"--steps must be > 0, got {args.steps}")
    if not math.isfinite(args.lr) or args.lr <= 0.0:
        raise ValueError(f"--lr must be finite and > 0.0, got {args.lr!r}")
    if not args.tiny_random and resolve_model_profile(args.model) == "gemma4":
        raise ValueError(
            "Gemma 4 is not supported by pinned VeOmni 0.1.15 (no 'gemma4' foundation-model "
            "loader in veomni.models). Use invariant_kernel.transformers "
            "(AutoInvariantModelForConditionalGeneration / apply_invariant_kernel_to_gemma4) "
            "with PyTorch FSDP2 instead."
        )
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (10, 0):
        raise RuntimeError("This example requires NVIDIA SM100 (B200) GPU(s).")

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    owns_pg = not dist.is_initialized()
    if owns_pg:
        env_world = int(os.environ.get("WORLD_SIZE", "1"))
        env_local_world = int(os.environ.get("LOCAL_WORLD_SIZE", str(env_world)))
        if env_world <= env_local_world and os.environ.get("NCCL_NET", "").strip().lower() == "gib":
            os.environ.pop("NCCL_TUNER_CONFIG_PATH", None)
            os.environ.pop("NCCL_DEBUG_SUBSYS", None)
            os.environ["NCCL_NET"] = "Socket"
            os.environ.setdefault("NCCL_IB_DISABLE", "1")
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", "29541")
        dist.init_process_group(
            "nccl",
            rank=int(os.environ.get("RANK", "0")),
            world_size=env_world,
        )

    rank = dist.get_rank()
    world_size = dist.get_world_size()
    tmp_ckpt_dir: Path | None = None
    model: Any = None

    try:
        if args.ep_size < 1 or world_size % args.ep_size != 0:
            raise ValueError(
                f"--ep-size ({args.ep_size}) must be >= 1 and evenly divide world_size ({world_size})."
            )
        if args.tiny_random:
            shared_holder: list[str] = [""]
            if rank == 0:
                tmp_ckpt_dir = Path(tempfile.mkdtemp(prefix=f"ik_veomni_{args.tiny_spec}_"))
                subprocess.run(
                    [
                        sys.executable,
                        str(_REPO_ROOT / "tools" / "checkpoints" / "build_tiny_checkpoint.py"),
                        "--from-tiny-spec",
                        args.tiny_spec,
                        "--output-dir",
                        str(tmp_ckpt_dir),
                        "--seed",
                        str(args.seed),
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                shared_holder[0] = str(tmp_ckpt_dir)
            dist.broadcast_object_list(shared_holder, src=0)
            model_path = shared_holder[0]
        else:
            model_path = args.model

        ops_cfg = veomni_eager_ops_config(model_path)

        from veomni.arguments import MixedPrecisionConfig
        from veomni.distributed import parallel_state
        from veomni.distributed.torch_parallelize import (
            build_parallelize_model,
            parallelize_model_fsdp2,
        )
        from veomni.models.auto import build_foundation_model

        parallel_state.init_parallel_state(
            dp_size=world_size,
            dp_replicate_size=1,
            dp_shard_size=world_size,
            extra_parallel_sizes=(args.ep_size,),
            ulysses_size=1,
            dp_mode="fsdp2",
        )

        model = build_foundation_model(
            config_path=model_path,
            weights_path=model_path,
            torch_dtype="float32",
            attn_implementation="sdpa",
            ops_implementation=ops_cfg,
            init_device="meta",
        )
        for name, param in model.named_parameters():
            if "visual" in name or "vision" in name:
                param.requires_grad_(False)

        apply_invariant_kernel_to_veomni(
            model,
            fp8_w8a8=args.fp8,
            strict=False if args.tiny_random else None,
            install_vision=False,
        )

        mp_cfg = MixedPrecisionConfig(enable=True)
        basic_modules = list(getattr(model, "_no_split_modules", None) or [])
        fqn_index = _load_safetensors_index(model_path) if Path(model_path).is_dir() else {}

        with veomni_fp32_param_context(model, weights_path=model_path):
            if parallel_state.get_parallel_state().fsdp_enabled:
                model = build_parallelize_model(
                    model,
                    init_device="meta",
                    weights_path=model_path,
                    enable_full_shard=True,
                    mixed_precision=mp_cfg,
                    enable_gradient_checkpointing=True,
                    enable_fsdp_offload=False,
                    basic_modules=basic_modules,
                    enable_reentrant=False,
                    enable_forward_prefetch=True,
                    broadcast_model_weights_from_rank0=True,
                    fqn_to_index_mapping=fqn_index,
                )
            else:
                model = model.float()
                if hasattr(model, "gradient_checkpointing_enable"):
                    model.gradient_checkpointing_enable(
                        gradient_checkpointing_kwargs={"use_reentrant": False}
                    )
                model = parallelize_model_fsdp2(
                    model,
                    weights_path=model_path,
                    enable_reshard_after_forward=True,
                    mixed_precision=mp_cfg,
                    basic_modules=basic_modules,
                    init_device="meta",
                    enable_fsdp_offload=False,
                    enable_forward_prefetch=True,
                    broadcast_model_weights_from_rank0=True,
                    fqn_to_index_mapping=fqn_index,
                )

        model.train()
        trainable = [p for p in model.parameters() if p.requires_grad]
        if not trainable:
            raise RuntimeError("Expected trainable FSDP2 parameters!")
        optimizer = torch.optim.AdamW(trainable, lr=args.lr)

        # Irregular +1 packed sequence lengths [129, 257] (total 386 tokens/GPU)
        losses: list[float] = []
        for step in range(args.steps):
            (
                input_ids,
                position_ids,
                cu_seqlens,
                valid_indices,
                targets,
            ) = _build_packed_batch((129, 257), device=device, seed=args.seed + rank * 97 + step)

            logprobs = compute_token_logprobs(
                model,
                input_ids,
                target_ids=targets,
                indices=valid_indices,
                position_ids=position_ids,
                cu_seqlens=cu_seqlens,
                use_cache=False,
            )
            loss = -logprobs.mean()
            if not bool(torch.isfinite(loss).all()):
                raise RuntimeError(f"Non-finite loss at step {step}: {loss}")
            loss.backward()

            grad_count = 0
            for p in trainable:
                if p.grad is not None:
                    grad_count += 1
                    if not bool(torch.isfinite(p.grad).all()):
                        raise RuntimeError(f"Non-finite gradient at step {step}")
            if grad_count == 0:
                raise RuntimeError(
                    f"Expected non-empty parameter gradients after backward() at step {step}!"
                )
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            losses.append(float(loss.detach().item()))

        if not losses:
            raise RuntimeError("Expected at least one executed SFT step!")
        dist.barrier()
        if rank == 0:
            loss_str = ", ".join(f"{v:.4f}" for v in losses)
            print(
                f"[PASS SFT smoke] 03_veomni_fsdp2_sft_minimal: "
                f"world_size={world_size} ep_size={args.ep_size} steps={args.steps} "
                f"losses=[{loss_str}] fsdp2_backward=OK"
            )
    finally:
        if model is not None:
            del model
        if owns_pg and dist.is_initialized():
            dist.destroy_process_group()
        if rank == 0 and tmp_ckpt_dir is not None and tmp_ckpt_dir.exists():
            shutil.rmtree(tmp_ckpt_dir, ignore_errors=True)
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
