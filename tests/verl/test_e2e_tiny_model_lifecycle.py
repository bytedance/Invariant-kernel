# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Layer 2 Check 5: Single-GPU 6-stage Tiny-Model E2E Lifecycle Matrix.

Runs on 1 SM100/B200 GPU (~30-60s/model) via:
    pytest -m "gpu and full" tests/verl/test_e2e_tiny_model_lifecycle.py

Deselected by default under CPU ``pytest --contract``. Exercises the complete
RL runtime lifecycle across registered models:
- Stage A: Multimodal forward + backward + AdamW.step()
- Stage B: FSDP2 / VeOmni CPU offload + reload + second forward/step
- Stage C: Real vLLM boot + dual-format load_weights (canonical 3D & split 2D)
- Stage D: Real PIL-image multimodal generate() + 0-ULP processed_logprobs Gate 1 parity
- Stage E: sleep(level=2) -> wake_up(weights) -> reload -> wake_up(kv_cache) -> generate()
- Stage F: Hermetic teardown
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import gc
import os
import socket
import struct
from pathlib import Path
from typing import Any

import pytest
import torch
from torch.autograd import DeviceType

from _abi.tiny_models import REGISTERED_SPECS, TinyModelSpec


from _shared.loaders import free_port as _free_port
from _shared.numerics import diff_bits

NATIVE_EAGER_NAMESPACE = "at::native::"
DEFAULT_NATIVE_LAUNCH_RATIO_TOL = 1.15
DEFAULT_NATIVE_LAUNCH_ABS_SLACK = 5

def _first_logprob_bits(completion: Any) -> list[int]:
    bits: list[int] = []
    for token_id, row in zip(completion.token_ids, completion.logprobs, strict=True):
        val = row[token_id].logprob
        bits.append(struct.unpack(">i", struct.pack(">f", float(val)))[0])
    return bits


def _reload_weights_worker(worker: Any, weights_path: str) -> None:
    weights = torch.load(weights_path, map_location="cpu", weights_only=True)
    model = worker.model_runner.model
    model.load_weights(weights)
    if hasattr(model, "process_weights_after_loading"):
        model.process_weights_after_loading()


def _build_vllm_generate_inputs(
    spec: TinyModelSpec,
    batch: Mapping[str, Any],
) -> list[Any]:
    """Build vLLM ``generate()`` prompts for multimodal or text-only tiny specs."""
    if spec.is_multimodal:
        return [
            {
                "prompt": batch["prompt"],
                "multi_modal_data": {"image": batch["image"]},
            }
        ]
    prompt = batch.get("prompt")
    if prompt is not None:
        return [prompt]
    from vllm.inputs import TokensPrompt

    token_ids = batch.get("prompt_token_ids")
    if token_ids is None:
        token_ids = batch["input_ids"][0].tolist()
    return [TokensPrompt(prompt_token_ids=list(token_ids))]


def _apply_lifecycle_cache_env(
    monkeypatch: pytest.MonkeyPatch,
    *,
    cache_root: Path = Path("~/.cache/invariant_kernel/rl_cache").expanduser(),
) -> dict[str, str]:
    """Wire persistent NVMe compiler caches from the canonical precompile contract."""
    import sys

    tools_dir = str(Path(__file__).resolve().parents[2] / "tools")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    from precompile_kernels import resolve_cache_paths

    # tmp_path checkpoint dirs change vLLM's cache key every run while shared
    # TORCHINDUCTOR_CACHE_DIR hits; disable vLLM's outer compile-cache save check.
    monkeypatch.setenv("VLLM_DISABLE_COMPILE_CACHE", "1")
    applied: dict[str, str] = {"VLLM_DISABLE_COMPILE_CACHE": "1"}
    if cache_root.is_dir():
        paths = resolve_cache_paths(
            aot_dir=cache_root / "cute_aot",
            cache_root=cache_root,
            environ={},
        )
        for env_key, env_val in paths.env_vars.items():
            if not os.environ.get(env_key):
                monkeypatch.setenv(env_key, env_val)
            applied[env_key] = os.environ[env_key]
    return applied


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.stack
@pytest.mark.full
@pytest.mark.parametrize("spec", REGISTERED_SPECS, ids=[s.name for s in REGISTERED_SPECS])
def test_e2e_tiny_model_lifecycle(
    spec: TinyModelSpec,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not spec.is_available():
        pytest.skip(f"{spec.name} upstream model classes are not available")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")

    major, _ = torch.cuda.get_device_capability(0)
    if major < 10:
        pytest.skip("SM100/B200 GPU required")

    import torch.distributed as dist
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
    from vllm import LLM, SamplingParams

    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    monkeypatch.setenv("VLLM_PLUGINS", spec.vllm_plugins)
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    _apply_lifecycle_cache_env(monkeypatch)

    device = torch.device("cuda:0")
    ckpt_dir = tmp_path / f"{spec.name}_ckpt"

    # ------------------------------------------------------------------
    # Stage A: Tiny HF checkpoint + multimodal/text forward/backward/step
    # ------------------------------------------------------------------
    cfg = spec.build_config()
    model = spec.build_hf_model(cfg).to(device=device, dtype=torch.bfloat16)
    spec.init_weights(model, seed=2026)
    spec.save_hf_checkpoint(model, cfg, ckpt_dir)
    spec.install_training_hooks(model, spec.engine_kind)

    batch = spec.build_multimodal_batch(ckpt_dir, device)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    assert trainable_params, f"{spec.name}: expected trainable parameters"
    optimizer = torch.optim.AdamW(trainable_params, lr=1e-5)

    fwd_kwargs: dict[str, Any] = {
        "input_ids": batch["input_ids"],
        "attention_mask": batch["attention_mask"],
        "labels": batch["input_ids"],
    }
    if spec.is_multimodal:
        for key in ("pixel_values", "image_grid_thw", "image_position_ids", "mm_token_type_ids"):
            if key in batch:
                fwd_kwargs[key] = batch[key]
        if "image_grid_thw" in fwd_kwargs and "mm_token_type_ids" not in fwd_kwargs:
            img_tok_id = getattr(cfg, "image_token_id", None)
            if img_tok_id is not None:
                fwd_kwargs["mm_token_type_ids"] = (batch["input_ids"] == img_tok_id).long()
        if (
            "image_grid_thw" in fwd_kwargs
            and "position_ids" not in fwd_kwargs
            and hasattr(getattr(model, "model", None), "get_rope_index")
        ):
            pos_3d, _ = model.model.get_rope_index(
                input_ids=batch["input_ids"],
                image_grid_thw=fwd_kwargs["image_grid_thw"],
                mm_token_type_ids=fwd_kwargs.get("mm_token_type_ids"),
                attention_mask=batch["attention_mask"],
            )
            text_pos = torch.arange(
                batch["input_ids"].shape[1], device=device, dtype=pos_3d.dtype
            ).view(1, 1, -1).expand(1, batch["input_ids"].shape[0], -1)
            fwd_kwargs["position_ids"] = torch.cat([text_pos, pos_3d], dim=0)
    elif "position_ids" in batch:
        fwd_kwargs["position_ids"] = batch["position_ids"]

    out = model(**fwd_kwargs)
    loss = out.loss
    assert loss is not None and torch.isfinite(loss), f"{spec.name}: non-finite Stage A loss"
    loss.backward()
    for p in trainable_params:
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"{spec.name}: non-finite gradient"
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)

    # ------------------------------------------------------------------
    # Stage B: FSDP2 / VeOmni offload + reload
    # ------------------------------------------------------------------
    init_pg_here = not dist.is_initialized()
    if init_pg_here:
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", str(_free_port()))
        dist.init_process_group("nccl", rank=0, world_size=1)

    llm: LLM | None = None
    try:
        mp_policy = MixedPrecisionPolicy(
            param_dtype=torch.bfloat16, reduce_dtype=torch.float32
        )
        # Match VeOmni FSDP2 mixed_precision=True (uniform FP32 master weights
        # sharded under BF16 param_dtype / FP32 reduce_dtype; preserve BF16 buffers).
        for p in model.parameters():
            p.data = p.data.to(dtype=torch.float32)
        if spec.fp32_param_predicate is not None:
            from invariant_kernel.integrations.verl._common import (
                native_fp32_param_groups,
            )

            fp32_params = [
                p for n, p in model.named_parameters() if spec.fp32_param_predicate(n)
            ]
            with native_fp32_param_groups(fp32_params):
                fully_shard(model, mp_policy=mp_policy)
        else:
            fully_shard(model, mp_policy=mp_policy)

        if spec.engine_kind == "veomni":
            from invariant_kernel.integrations.veomni.compat import (
                install_veomni_verl_compat,
            )

            install_veomni_verl_compat()
            import verl.workers.engine.veomni.utils as veomni_utils

            veomni_utils.offload_veomni_model_to_cpu(model, empty_cache=True)
            assert all(p.device.type == "cpu" for p in model.parameters())
            assert all(
                p._local_tensor.is_pinned()
                for p in model.parameters()
                if hasattr(p, "_local_tensor")
            )
            veomni_utils.load_veomni_model_to_gpu(model)
            assert all(p.device.type == "cuda" for p in model.parameters())
        else:
            model.cpu()
            torch.cuda.empty_cache()
            model.to(device)

        out2 = model(**fwd_kwargs)
        assert torch.isfinite(out2.loss), f"{spec.name}: non-finite Stage B reload loss"
        out2.loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        # Save refreshed checkpoint & export dual weight iterators before freeing trainer
        canonical_weights, split_weights = spec.export_dual_weight_iterators(model)
        canonical_path = tmp_path / f"{spec.name}_canonical_weights.pt"
        split_path = tmp_path / f"{spec.name}_split_weights.pt"
        torch.save(canonical_weights, canonical_path)
        torch.save(split_weights, split_path)
        del canonical_weights, split_weights
        refreshed_dir = tmp_path / f"{spec.name}_refreshed"
        spec.save_hf_checkpoint(model, cfg, refreshed_dir)
        del optimizer, out, out2
        model.cpu()
        del model
        gc.collect()
        torch.cuda.empty_cache()

        # --------------------------------------------------------------
        # Stage C: Real vLLM boot + dual-format load_weights
        # --------------------------------------------------------------
        llm = LLM(**spec.vllm_engine_kwargs(refreshed_dir))
        llm.collective_rpc(_reload_weights_worker, args=(str(canonical_path),))
        llm.collective_rpc(_reload_weights_worker, args=(str(split_path),))

        # --------------------------------------------------------------
        # Stage D: Multimodal / text generate() + 0-ULP Gate 1 parity
        # --------------------------------------------------------------
        sampling = SamplingParams(
            temperature=1.0,
            top_p=1.0,
            top_k=-1,
            seed=42,
            max_tokens=8,
            logprobs=1,
        )
        if spec.is_multimodal or batch.get("prompt") is not None:
            text_outs = llm.generate(["Hello world"], sampling_params=sampling)
            assert text_outs and len(text_outs[0].outputs[0].token_ids) > 0

        gen_inputs = _build_vllm_generate_inputs(spec, batch)
        eval_outs = llm.generate(gen_inputs, sampling_params=sampling)
        assert eval_outs and eval_outs[0].outputs[0].logprobs is not None
        completion = eval_outs[0].outputs[0]
        vllm_bits = torch.tensor(
            _first_logprob_bits(completion), device=device, dtype=torch.int32
        )

        # Recompute training forward on identical prompt + generated tokens -> 0-ULP check
        train_eval = spec.build_hf_model(cfg).to(device=device, dtype=torch.bfloat16)
        reloaded_sd = dict(torch.load(canonical_path, map_location="cpu", weights_only=True))
        for n, p in train_eval.named_parameters():
            if n.endswith(".A_log") or (
                spec.fp32_param_predicate is not None and spec.fp32_param_predicate(n)
            ):
                p.data = p.data.to(dtype=torch.float32)
        if spec.fp32_param_predicate is not None:
            for n, b in train_eval.named_buffers():
                if spec.fp32_param_predicate(n):
                    b.data = b.data.to(dtype=torch.float32)
        train_eval.load_state_dict(reloaded_sd, strict=True)
        del reloaded_sd
        spec.install_training_hooks(train_eval, spec.engine_kind)
        full_seq = torch.tensor(
            list(eval_outs[0].prompt_token_ids) + list(completion.token_ids),
            device=device,
            dtype=torch.long,
        )
        train_lp = spec.compute_training_logprobs(train_eval, batch, full_seq, device)
        gen_len = len(completion.token_ids)
        prompt_len = len(eval_outs[0].prompt_token_ids)
        train_gen_lp = train_lp[prompt_len - 1 : prompt_len - 1 + gen_len]
        train_bits = train_gen_lp.detach().to(torch.float32).contiguous().view(torch.int32)
        modality_label = "multimodal" if spec.is_multimodal else "text"
        assert torch.equal(train_bits, vllm_bits), (
            f"{spec.name} Stage D {modality_label} 0-ULP parity mismatch: "
            f"{diff_bits(train_gen_lp.detach().to(torch.float32), vllm_bits.view(torch.float32))} mismatched positions"
        )
        del train_eval

        # --------------------------------------------------------------
        # Stage E: sleep(level=2) -> wake_up(weights) -> reload -> wake_up(kv_cache) -> generate()
        # --------------------------------------------------------------
        llm.sleep(level=2)
        llm.wake_up(tags=["weights"])
        llm.collective_rpc(_reload_weights_worker, args=(str(canonical_path),))
        llm.wake_up(tags=["kv_cache"])
        after_wake = llm.generate(gen_inputs, sampling_params=sampling)
        assert after_wake[0].outputs[0].token_ids == completion.token_ids
        assert _first_logprob_bits(after_wake[0].outputs[0]) == _first_logprob_bits(completion)
    finally:
        # --------------------------------------------------------------
        # Stage F: Hermetic teardown
        # --------------------------------------------------------------
        if llm is not None:
            del llm
        if init_pg_here and dist.is_initialized():
            dist.destroy_process_group()
        gc.collect()
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Generic Context-Differential `at::native::` Silent Eager Fallback Gate
# ---------------------------------------------------------------------------


def count_native_cuda_launches(events: Sequence[Any]) -> tuple[int, dict[str, int]]:
    """Count CUDA device kernel launches whose name contains ``at::native::``."""
    counts: dict[str, int] = {}
    for ev in events:
        if getattr(ev, "device_type", None) != DeviceType.CUDA:
            continue
        name = str(getattr(ev, "key", "") or getattr(ev, "name", "") or "")
        if NATIVE_EAGER_NAMESPACE not in name:
            continue
        calls = int(getattr(ev, "count", 1) or 0)
        if calls > 0:
            counts[name] = counts.get(name, 0) + calls
    return sum(counts.values()), counts


def format_native_launch_diff(
    counts_a: Mapping[str, int],
    counts_b: Mapping[str, int],
    *,
    top_k: int = 15,
) -> str:
    """Format a diff table of the top ``at::native::`` kernels whose launches increased A -> B."""
    increases: list[tuple[int, int, int, str]] = []
    for name in set(counts_a) | set(counts_b):
        ca = int(counts_a.get(name, 0))
        cb = int(counts_b.get(name, 0))
        if cb > ca:
            increases.append((cb - ca, ca, cb, name))
    increases.sort(key=lambda item: (-item[0], -item[2], item[3]))
    if not increases:
        return "  (no per-kernel launch count increases from Context A to Context B)"
    lines = [
        f"  {'Delta':>7} | {'Ctx A':>6} | {'Ctx B':>6} | CUDA Kernel ({NATIVE_EAGER_NAMESPACE})",
        f"  {'-' * 7}-+-{'-' * 6}-+-{'-' * 6}-+-{'-' * 60}",
    ]
    for delta, ca, cb, name in increases[: max(1, int(top_k))]:
        lines.append(f"  {delta:+7d} | {ca:6d} | {cb:6d} | {name[:140]}")
    return "\n".join(lines)


def assert_no_silent_eager_fallback(
    counts_a: Mapping[str, int],
    counts_b: Mapping[str, int],
    *,
    label: str = "model",
    ratio_tol: float = DEFAULT_NATIVE_LAUNCH_RATIO_TOL,
    abs_slack: int = DEFAULT_NATIVE_LAUNCH_ABS_SLACK,
    top_k: int = 15,
) -> tuple[int, int, int]:
    """Assert context-differential ``at::native::`` CUDA launch invariance ``N_B <= int(N_A * 1.15) + 5``."""
    n_a = sum(int(v) for v in counts_a.values())
    n_b = sum(int(v) for v in counts_b.values())
    limit = int(n_a * ratio_tol) + int(abs_slack)
    if n_b > limit:
        ratio = n_b / max(n_a, 1)
        diff_table = format_native_launch_diff(counts_a, counts_b, top_k=top_k)
        raise AssertionError(
            f"[{label}] Silent eager fallback detected via context-differential "
            f"{NATIVE_EAGER_NAMESPACE} CUDA launch count: "
            f"N_A={n_a}, N_B={n_b} (+{n_b - n_a}, {ratio:.3f}x), "
            f"allowed <= int({n_a} * {ratio_tol}) + {abs_slack} = {limit}.\n"
            f"Top {NATIVE_EAGER_NAMESPACE} launch count increases (Context A -> Context B):\n"
            f"{diff_table}"
        )
    return n_a, n_b, limit


def profile_native_cuda_launches(
    step_fn: Callable[[], None],
    *,
    warmup_steps: int = 1,
) -> tuple[int, dict[str, int]]:
    """Run ``warmup_steps`` untimed step(s) then profile 1 step and count ``at::native::`` CUDA launches."""
    from torch.profiler import ProfilerActivity, profile

    for _ in range(int(warmup_steps)):
        step_fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        step_fn()
        torch.cuda.synchronize()
    return count_native_cuda_launches(prof.key_averages())


def _extract_vocab_size(cfg: Any) -> int:
    text_cfg = cfg.get_text_config() if hasattr(cfg, "get_text_config") else getattr(cfg, "text_config", cfg)
    return int(text_cfg.vocab_size)


def _build_text_scoring_request(
    spec: TinyModelSpec,
    flat_ids: torch.Tensor,
    *,
    vocab_size: int,
    chunk_size: int = 1024,
) -> Any:
    from invariant_kernel.integrations.transformers._chunked_output_base import (
        ScoringRequestBase,
        VocabularyScoringRequest,
        fp32_bits,
    )

    device = flat_ids.device
    total = int(flat_ids.numel())
    labels = torch.roll(flat_ids, shifts=-1, dims=0)
    indices = torch.arange(total, dtype=torch.long, device=device)
    temperatures = fp32_bits(torch.ones((total,), dtype=torch.float32, device=device))
    if spec.scoring_uses_vocab_mask:
        return VocabularyScoringRequest(
            indices=indices,
            labels=labels,
            temperatures=temperatures,
            vocabulary_mask=torch.zeros((vocab_size,), dtype=torch.bool, device=device),
            calculate_entropy=False,
            calculate_sum_pi_squared=False,
            chunk_size=chunk_size,
        )
    return ScoringRequestBase(
        indices=indices,
        labels=labels,
        temperatures=temperatures,
        calculate_entropy=False,
        calculate_sum_pi_squared=False,
        chunk_size=chunk_size,
    )


def _build_packed_text_batch(
    spec: TinyModelSpec,
    lengths: Sequence[int],
    *,
    vocab_size: int,
    device: torch.device,
    seed: int,
) -> dict[str, Any]:
    total = sum(int(L) for L in lengths)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    low = 128
    high = max(low + 64, min(vocab_size - 64, 30000))
    input_ids = torch.randint(low, high, (1, total), generator=gen, dtype=torch.long).to(device)
    position_ids = (
        torch.cat([torch.arange(int(L), dtype=torch.long) for L in lengths])
        .unsqueeze(0)
        .to(device)
    )
    offsets = [0]
    for L in lengths:
        offsets.append(offsets[-1] + int(L))
    cu_seqlens = torch.tensor(offsets, dtype=torch.int32, device=device)
    max_len = max(int(L) for L in lengths)
    scoring = _build_text_scoring_request(spec, input_ids.squeeze(0), vocab_size=vocab_size)
    return {
        "input_ids": input_ids,
        "position_ids": position_ids,
        "cu_seq_lens_q": cu_seqlens,
        "cu_seq_lens_k": cu_seqlens,
        "max_length_q": max_len,
        "max_length_k": max_len,
        "use_cache": False,
        spec.scoring_kwarg: scoring,
    }


def _build_dense_text_batch(
    spec: TinyModelSpec,
    batch_size: int,
    seq_len: int,
    *,
    vocab_size: int,
    device: torch.device,
    seed: int,
    broadcast_position_ids: bool,
) -> dict[str, Any]:
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    low = 128
    high = max(low + 64, min(vocab_size - 64, 30000))
    input_ids = torch.randint(
        low, high, (int(batch_size), int(seq_len)), generator=gen, dtype=torch.long
    ).to(device)
    attention_mask = torch.ones((int(batch_size), int(seq_len)), dtype=torch.long, device=device)
    scoring = _build_text_scoring_request(spec, input_ids.reshape(-1), vocab_size=vocab_size)
    kwargs: dict[str, Any] = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "use_cache": False,
        spec.scoring_kwarg: scoring,
    }
    if not broadcast_position_ids:
        kwargs["position_ids"] = torch.arange(
            int(seq_len), dtype=torch.long, device=device
        ).unsqueeze(0)
    return kwargs


def build_context_differential_batches(
    spec: TinyModelSpec,
    cfg: Any,
    device: torch.device,
    *,
    seed: int = 42,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Construct Context A (idealized aligned B=1) and Context B (real training) pure-text batches."""
    vocab_size = _extract_vocab_size(cfg)
    if spec.use_remove_padding:
        batch_a = _build_packed_text_batch(
            spec, (128,), vocab_size=vocab_size, device=device, seed=seed
        )
        batch_b = _build_packed_text_batch(
            spec, (65, 128), vocab_size=vocab_size, device=device, seed=seed + 1
        )
        return batch_a, batch_b

    batch_a = _build_dense_text_batch(
        spec,
        batch_size=1,
        seq_len=128,
        vocab_size=vocab_size,
        device=device,
        seed=seed,
        broadcast_position_ids=False,
    )
    batch_b = _build_dense_text_batch(
        spec,
        batch_size=2,
        seq_len=193,
        vocab_size=vocab_size,
        device=device,
        seed=seed + 1,
        broadcast_position_ids=True,
    )
    return batch_a, batch_b


def build_prepared_tiny_training_model(
    spec: TinyModelSpec,
    device: torch.device,
    *,
    seed: int = 2026,
) -> tuple[torch.nn.Module, Any]:
    """Instantiate, initialize, hook, and enable gradient checkpointing on a tiny training model."""
    cfg = spec.build_config()
    with torch.device(device):
        model = spec.build_hf_model(cfg)
    model = model.to(device=device, dtype=torch.bfloat16)
    spec.init_weights(model, seed=seed)
    spec.install_training_hooks(model, spec.engine_kind)
    if spec.prepare_text_training is not None:
        spec.prepare_text_training(model)
    else:
        model.train()
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    return model, cfg


def run_tiny_model_eager_fallback_check(
    spec: TinyModelSpec,
    *,
    device: torch.device | None = None,
    model: torch.nn.Module | None = None,
    cfg: Any | None = None,
    ratio_tol: float = DEFAULT_NATIVE_LAUNCH_RATIO_TOL,
    abs_slack: int = DEFAULT_NATIVE_LAUNCH_ABS_SLACK,
) -> dict[str, Any]:
    """Profile Context A vs Context B on one model instance and assert ``at::native::`` launch invariance."""
    target_device = device if device is not None else torch.device("cuda:0")
    owns_model = model is None
    if owns_model:
        model, cfg = build_prepared_tiny_training_model(spec, target_device)
    elif cfg is None:
        cfg = model.config

    try:
        batch_a, batch_b = build_context_differential_batches(spec, cfg, target_device)

        def _step_a() -> None:
            model.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(**batch_a)
                loss = -out[spec.scoring_result_key]["log_probs"].mean()
            assert torch.isfinite(loss), f"{spec.name}: non-finite Context A loss"
            loss.backward()

        def _step_b() -> None:
            model.zero_grad(set_to_none=True)
            out = model(**batch_b)
            loss = -out[spec.scoring_result_key]["log_probs"].mean()
            assert torch.isfinite(loss), f"{spec.name}: non-finite Context B loss"
            loss.backward()

        n_a, counts_a = profile_native_cuda_launches(_step_a, warmup_steps=1)
        n_b, counts_b = profile_native_cuda_launches(_step_b, warmup_steps=1)
        n_a, n_b, limit = assert_no_silent_eager_fallback(
            counts_a,
            counts_b,
            label=spec.name,
            ratio_tol=ratio_tol,
            abs_slack=abs_slack,
        )
        print(
            f"[eager-fallback-gate] {spec.name}: N_A={n_a}, N_B={n_b}, "
            f"limit={limit} (ratio={n_b / max(n_a, 1):.3f}x, "
            f"use_remove_padding={spec.use_remove_padding})",
            flush=True,
        )
        return {
            "model": spec.name,
            "n_a": n_a,
            "n_b": n_b,
            "limit": limit,
            "counts_a": counts_a,
            "counts_b": counts_b,
        }
    finally:
        if owns_model and model is not None:
            model.zero_grad(set_to_none=True)
            del model
            gc.collect()
            torch.cuda.empty_cache()


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.stack
@pytest.mark.full
@pytest.mark.parametrize("spec", REGISTERED_SPECS, ids=[s.name for s in REGISTERED_SPECS])
def test_tiny_model_no_silent_eager_fallback(
    spec: TinyModelSpec,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Context-differential ``at::native::`` CUDA launch gate across all registered models."""
    if not spec.is_available():
        pytest.skip(f"{spec.name} upstream model classes are not available")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")

    major, _ = torch.cuda.get_device_capability(0)
    if major < 10:
        pytest.skip("SM100/B200 GPU required")

    _apply_lifecycle_cache_env(monkeypatch)
    result = run_tiny_model_eager_fallback_check(spec, device=torch.device("cuda:0"))
    assert result["n_a"] > 0, f"{spec.name}: expected >0 profiled CUDA at::native:: launches"
    assert result["n_b"] <= result["limit"]
