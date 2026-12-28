# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""2-GPU SM100 FSDP2 x EP=2 x emb_parallel=2 Pure-FP8 0-ULP tests for DeepSeek-V4.1."""

from __future__ import annotations

import json
import os
from pathlib import Path
import socket
import tempfile
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from safetensors.torch import save_file

from invariant_kernel.integrations.transformers.deepseek_v41 import (
    DeepseekV41Config,
    DeepseekV41ForCausalLM,
    DeepseekV41TextConfig,
    DeepseekV41VisionConfig,
    is_deepseek_v41_fp32_buffer_name,
    is_deepseek_v41_fp32_param_name,
    is_deepseek_v41_frozen_param_name,
)
from invariant_kernel.integrations.veomni.deepseek_v41 import (
    build_deepseek_v41_veomni_eager_ops_config,
    install_deepseek_v41_veomni_forward,
    register_deepseek_v41_veomni_modeling,
    relocate_deepseek_v41_engram_buffers_to_device,
)
from invariant_kernel.integrations.veomni.deepseek_v41_modeling import (
    quantize_dsv41_fp8_blockwise,
    quantize_dsv41_mxfp4_blockwise,
    revert_deepseek_v41_checkpoint_key,
)
from invariant_kernel.kernels.common.arch import is_sm100


def _require_two_sm100_gpus() -> None:
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        pytest.skip("SM100 CUDA required")
    if not is_sm100(torch.device("cuda", 0)) or not is_sm100(torch.device("cuda", 1)):
        pytest.skip("SM100 CUDA required")


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _make_ep_config(*, vocab_size: int = 512, engram_num_embeddings: int = 460) -> DeepseekV41Config:
    text_cfg = DeepseekV41TextConfig(
        vocab_size=vocab_size,
        hidden_size=512,
        moe_intermediate_size=256,
        shared_expert_intermediate_size=256,
        num_hidden_layers=4,
        num_attention_heads=8,
        num_key_value_heads=1,
        head_dim=512,
        qk_rope_head_dim=64,
        q_lora_rank=256,
        o_lora_rank=128,
        o_groups=4,
        swiglu_limit=10.0,
        rms_norm_eps=1e-20,
        n_routed_experts=16,
        n_shared_experts=1,
        num_experts_per_tok=6,
        routed_scaling_factor=1.5,
        sliding_window=16,
        compress_ratios=[0, 0, 2, 1],
        compress_rope_theta=160000.0,
        kv_source_layer_ids=[2, 3],
        index_source_layer_ids=[2, 3],
        index_n_heads=4,
        index_head_dim=128,
        index_topk=16,
        candidate_source_layer_id=3,
        candidate_topk_blocks=16,
        candidate_block_size=4,
        hc_mult=4,
        hc_sinkhorn_iters=20,
        hc_eps=1e-6,
        engram_layer_ids=[1],
        engram_num_embeddings=[engram_num_embeddings],
        engram_max_ngram_size=4,
        engram_vocab_size=16,
        engram_n_heads=4,
        engram_head_dim=64,
        engram_pad_token_id=2,
        engram_compressed_vocab_size=vocab_size,
        vision_enabled=True,
        image_token_id=vocab_size - 2,
    )
    vis_cfg = DeepseekV41VisionConfig(
        num_hidden_layers=2,
        hidden_size=128,
        num_attention_heads=4,
        intermediate_size=256,
        patch_size=14,
        rope_theta=10000.0,
        downsample_ratio=3,
    )
    return DeepseekV41Config(
        text_config=text_cfg,
        vision_config=vis_cfg,
        image_token_id=vocab_size - 2,
    )


def _export_synthetic_quantized_checkpoint(
    ckpt_dir: Path,
    cfg: DeepseekV41Config,
    *,
    seed: int = 31415,
) -> dict[str, torch.Tensor]:
    """Build a deterministic BF16 reference model and save it in official quantized V4.1 format.

    Returns the exact post-dequantization state dict so a 1-GPU baseline loads identical weights.
    """
    torch.manual_seed(seed)
    ref_model = DeepseekV41ForCausalLM(cfg).to(dtype=torch.bfloat16)
    with torch.no_grad():
        for name, param in ref_model.named_parameters():
            if is_deepseek_v41_fp32_param_name(name):
                param.data = param.data.to(torch.float32)
            if name.endswith(".attn_sink"):
                param.data.fill_(-1.0)
            elif name.endswith((".hc_attn_scale", ".hc_ffn_scale")):
                param.data.fill_(0.25)
            elif name.endswith((".hc_attn_base", ".hc_ffn_base")):
                param.data.normal_(0.0, 0.05)
        for name, buf in ref_model.named_buffers():
            if is_deepseek_v41_fp32_buffer_name(name):
                buf.data = buf.data.to(torch.float32)
            if name.endswith(".engram.embed.weight"):
                buf.copy_((torch.randn(buf.shape) * 0.25).to(torch.float8_e4m3fn))
            elif name.endswith(".engram.embed.scale"):
                buf.view(torch.uint8).copy_(torch.randint(125, 129, buf.shape, dtype=torch.uint8))

    quant_tensors: dict[str, torch.Tensor] = {}
    deq_state: dict[str, torch.Tensor] = {}

    from invariant_kernel.integrations.veomni.deepseek_v41_modeling import (
        dequantize_dsv41_fp8_blockwise,
        dequantize_dsv41_mxfp4_blockwise,
    )

    quant_dense_suffixes = (
        ".attn.wq_a.weight",
        ".attn.wq_b.weight",
        ".attn.wkv.weight",
        ".attn.wo_a.weight",
        ".attn.wo_b.weight",
        ".attn.indexer.wq_b.weight",
        ".ffn.shared_experts.w1.weight",
        ".ffn.shared_experts.w2.weight",
        ".ffn.shared_experts.w3.weight",
        ".engram.wkv.weight",
    )

    for fqn, tensor in ref_model.state_dict().items():
        if fqn.endswith(".ffn.experts.gate_up_proj"):
            prefix = revert_deepseek_v41_checkpoint_key(fqn[: -len(".gate_up_proj")])
            e_cnt = int(tensor.shape[0])
            half = int(tensor.shape[1]) // 2
            deq_w1, deq_w3 = [], []
            for e in range(e_cnt):
                q1, s1 = quantize_dsv41_mxfp4_blockwise(tensor[e, :half], block=32)
                q3, s3 = quantize_dsv41_mxfp4_blockwise(tensor[e, half:], block=32)
                quant_tensors[f"{prefix}.{e}.w1.weight"] = q1
                quant_tensors[f"{prefix}.{e}.w1.scale"] = s1
                quant_tensors[f"{prefix}.{e}.w3.weight"] = q3
                quant_tensors[f"{prefix}.{e}.w3.scale"] = s3
                deq_w1.append(dequantize_dsv41_mxfp4_blockwise(q1, s1))
                deq_w3.append(dequantize_dsv41_mxfp4_blockwise(q3, s3))
            deq_state[fqn] = torch.cat([torch.stack(deq_w1, 0), torch.stack(deq_w3, 0)], dim=1)
        elif fqn.endswith(".ffn.experts.down_proj"):
            prefix = revert_deepseek_v41_checkpoint_key(fqn[: -len(".down_proj")])
            e_cnt = int(tensor.shape[0])
            deq_w2 = []
            for e in range(e_cnt):
                q2, s2 = quantize_dsv41_mxfp4_blockwise(tensor[e], block=32)
                quant_tensors[f"{prefix}.{e}.w2.weight"] = q2
                quant_tensors[f"{prefix}.{e}.w2.scale"] = s2
                deq_w2.append(dequantize_dsv41_mxfp4_blockwise(q2, s2))
            deq_state[fqn] = torch.stack(deq_w2, 0)
        elif fqn.endswith(quant_dense_suffixes) and tensor.ndim == 2 and tensor.shape[0] % 32 == 0 and tensor.shape[1] % 32 == 0:
            raw_key = revert_deepseek_v41_checkpoint_key(fqn)
            q, s = quantize_dsv41_fp8_blockwise(tensor, block=(32, 32))
            quant_tensors[raw_key] = q
            quant_tensors[raw_key[: -len(".weight")] + ".scale"] = s
            deq_state[fqn] = dequantize_dsv41_fp8_blockwise(q, s)
        else:
            raw_key = revert_deepseek_v41_checkpoint_key(fqn)
            quant_tensors[raw_key] = tensor.contiguous()
            deq_state[fqn] = tensor.contiguous()

    # Add dummy MTP key to verify converter skips it cleanly.
    quant_tensors["mtp.0.norm.weight"] = torch.ones((cfg.hidden_size,), dtype=torch.bfloat16)

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    cfg.save_pretrained(str(ckpt_dir))
    save_file(quant_tensors, str(ckpt_dir / "model.safetensors"))
    index = {"metadata": {}, "weight_map": {k: "model.safetensors" for k in sorted(quant_tensors)}}
    (ckpt_dir / "model.safetensors.index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
    return deq_state


def _configure_local_nccl_env(rank: int, world_size: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    # Single-node local 2-GPU test: avoid GCP gIB net plugin failures when
    # `libnccl-net.so` is not on `LD_LIBRARY_PATH` (intra-node uses NVLink/P2P).
    if os.environ.get("NCCL_NET") == "gIB" or not os.environ.get("NCCL_NET"):
        os.environ["NCCL_NET"] = "Socket"
    os.environ["NCCL_IB_DISABLE"] = "1"
    os.environ.pop("NCCL_TUNER_CONFIG_PATH", None)
    os.environ.pop("NCCL_DEBUG_SUBSYS", None)


def _worker_2gpu_fsdp2_ep2_emb2_parity(
    rank: int,
    world_size: int,
    port: int,
    ckpt_dir_str: str,
    batches_path: str,
    out_dir_str: str,
) -> None:
    _configure_local_nccl_env(rank, world_size, port)

    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
    try:
        from veomni.arguments import MixedPrecisionConfig, OptimizerConfig
        from veomni.distributed import parallel_state
        from veomni.distributed.torch_parallelize import build_parallelize_model
        from veomni.models.auto import build_foundation_model
        from veomni.optim.optimizer import build_optimizer

        from invariant_kernel.integrations.veomni._common import exclude_cpu_params_from_fsdp2
        from invariant_kernel.integrations.veomni.compat import install_veomni_verl_compat
        from invariant_kernel.integrations.veomni.fast_stream_load import (
            install_veomni_fast_ep_stream_load,
        )
        from invariant_kernel.integrations.veomni.fp8_all_gather import (
            configure_glm5_fsdp2_comm_overlap,
            hook_optimizer_fp8_cache_invalidation,
            register_glm5_fp8_all_gather,
        )
        from invariant_kernel.integrations.verl._common import native_fp32_param_groups
        from invariant_kernel.integrations.transformers.deepseek_v41 import (
            deepseek_v41_fp32_parameters,
            ensure_meta_deepseek_v41_fp32_params,
        )

        install_veomni_verl_compat()
        register_deepseek_v41_veomni_modeling()
        install_veomni_fast_ep_stream_load()

        parallel_state.init_parallel_state(
            dp_size=world_size,
            dp_replicate_size=1,
            dp_shard_size=world_size,
            extra_parallel_sizes=(world_size,),
            ulysses_size=1,
            dp_mode="fsdp2",
        )

        ops_cfg = build_deepseek_v41_veomni_eager_ops_config()
        model = build_foundation_model(
            config_path=ckpt_dir_str,
            weights_path=ckpt_dir_str,
            torch_dtype="float32",
            attn_implementation="eager",
            ops_implementation=ops_cfg,
            init_device="meta",
        )
        ensure_meta_deepseek_v41_fp32_params(model)
        install_deepseek_v41_veomni_forward(
            model,
            fp8_w8a8=True,
            strict=False,
            ep_tree_leaves=2,
            train_vision_projector=True,
        )
        # Verify emb_parallel sharded to 2 ranks!
        engram_embed = model.model.layers[1].engram.embed
        assert engram_embed.emb_world_size == world_size
        assert engram_embed.emb_rank == rank
        assert engram_embed.part_num_embeddings == 230

        fp32_params = deepseek_v41_fp32_parameters(model)
        ignored_vit = list(model.model.vision.parameters())
        basic_modules = ["DeepseekV41DecoderLayer"]
        idx_map = json.loads((Path(ckpt_dir_str) / "model.safetensors.index.json").read_text())["weight_map"]
        fqn_to_idx = {k: 1 for k in idx_map}

        with (
            native_fp32_param_groups(fp32_params),
            exclude_cpu_params_from_fsdp2(ignored_vit, ()),
        ):
            model = build_parallelize_model(
                model,
                init_device="meta",
                weights_path=ckpt_dir_str,
                enable_reshard_after_forward=True,
                mixed_precision=MixedPrecisionConfig(enable=True, cast_forward_inputs=True),
                enable_gradient_checkpointing=True,
                enable_fsdp_offload=False,
                basic_modules=basic_modules,
                enable_reentrant=False,
                enable_forward_prefetch=True,
                broadcast_model_weights_from_rank0=False,
                fqn_to_index_mapping=fqn_to_idx,
                extra_parallel_stream_load=True,
            )

        # Relocate FSDP2-excluded frozen ViT backbone & sharded FP8 Engram buffers to GPU.
        model.model.vision.to(device=device, dtype=torch.bfloat16)
        relocate_deepseek_v41_engram_buffers_to_device(model, device)

        configure_glm5_fsdp2_comm_overlap(model)
        fp8_ag_count = register_glm5_fp8_all_gather(
            model,
            gpu_fp8_cache=True,
            gpu_l2_cache=False,
            is_fp32_param_name_fn=is_deepseek_v41_fp32_param_name,
        )
        assert fp8_ag_count > 0, "Expected FSDP2 FP8 AllGather to register DeepSeek-V4.1 3D experts"

        opt_cfg = OptimizerConfig(type="adamw", lr=1e-4, betas=(0.9, 0.95), weight_decay=0.0)
        optimizer = build_optimizer(
            model,
            lr=opt_cfg.lr,
            betas=opt_cfg.betas,
            weight_decay=opt_cfg.weight_decay,
            optimizer_type=opt_cfg.type,
            optimizer_config=opt_cfg,
        )
        hook_optimizer_fp8_cache_invalidation(
            optimizer,
            model,
            bf16_optimizer_states=False,
            is_fp32_param_name_fn=is_deepseek_v41_fp32_param_name,
        )

        # Load rank-specific batch (rank 0 = pure text, rank 1 = multimodal with different T!)
        batches = torch.load(batches_path, map_location="cpu", weights_only=True)
        b = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batches[rank].items()}

        # Step 1: exact 0-ULP forward check + backward + AdamW step
        model.train()
        model.model.vision.eval()
        out = model(**b)
        logits_step1 = out.logits.detach().cpu()
        assert torch.isfinite(logits_step1).all()

        loss = out.logits.float().square().mean()
        loss.backward()
        for n, p in model.named_parameters():
            if is_deepseek_v41_frozen_param_name(n):
                assert p.grad is None, f"Frozen param {n} received grad"
            elif p.requires_grad and p.grad is not None:
                local_g = p.grad.to_local() if hasattr(p.grad, "to_local") else p.grad
                assert torch.isfinite(local_g).all(), f"Non-finite grad for {n}"

        aligner_w1_before = model.model.aligner.w1.weight.to_local().detach().clone()
        optimizer.step()
        optimizer.zero_grad()
        aligner_w1_after = model.model.aligner.w1.weight.to_local().detach().clone()
        assert not torch.equal(aligner_w1_before, aligner_w1_after), "Trainable aligner did not update!"

        # Step 2: verify post-step FP8 cache invalidation & second fwd+bwd succeeds cleanly.
        out2 = model(**b)
        assert torch.isfinite(out2.logits).all()
        assert not torch.equal(out2.logits.detach().cpu(), logits_step1)
        out2.logits.float().square().mean().backward()
        optimizer.step()

        torch.save({"logits": logits_step1, "fp8_ag_count": fp8_ag_count}, Path(out_dir_str) / f"rank{rank}.pt")
        dist.barrier()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def test_2gpu_fsdp2_ep2_emb2_fp8_0ulp_parity_vs_1gpu(tmp_path: Path) -> None:
    """2-GPU ``FSDP2 x EP=2 x emb_parallel=2`` Pure-FP8 matches 1-GPU ``0-ULP`` on asymmetric text/MM batches."""
    _require_two_sm100_gpus()
    cfg = _make_ep_config()
    ckpt_dir = tmp_path / "ckpt"
    deq_state = _export_synthetic_quantized_checkpoint(ckpt_dir, cfg, seed=31415)

    # Distinct batches for rank 0 (packed 2 text docs, T=36) and rank 1 (multimodal + text, T=29).
    torch.manual_seed(4242)
    ids0 = torch.randint(4, cfg.vocab_size - 8, (1, 36), dtype=torch.long)
    pos0 = torch.cat([torch.arange(17), torch.arange(19)]).unsqueeze(0)
    cu0 = torch.tensor([0, 17, 36], dtype=torch.int32)
    batch0: dict[str, Any] = {
        "input_ids": ids0,
        "position_ids": pos0,
        "cu_seq_lens_q": cu0,
        "cu_seq_lens_k": cu0,
    }

    ids1 = torch.randint(4, cfg.vocab_size - 8, (1, 29), dtype=torch.long)
    pos1 = torch.arange(29, dtype=torch.long).unsqueeze(0)
    cu1 = torch.tensor([0, 29], dtype=torch.int32)
    tt1 = torch.full((1, 29), -1, dtype=torch.long)
    tt1[0, 6:10] = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    batch1: dict[str, Any] = {
        "input_ids": ids1,
        "position_ids": pos1,
        "cu_seq_lens_q": cu1,
        "cu_seq_lens_k": cu1,
        "token_types": tt1,
        "image_mask": tt1 >= 0,
        "pixel_values": torch.randn((9, 3 * 14 * 14), dtype=torch.bfloat16),
        "image_grid_thw": torch.tensor([[1, 3, 3]], dtype=torch.long),
    }

    batches_path = tmp_path / "batches.pt"
    torch.save([batch0, batch1], batches_path)

    # 1-GPU baseline (`EP=1, emb=1, ep_tree_leaves=2`) with identical post-dequantized weights.
    dev0 = torch.device("cuda", 0)
    ref_model = DeepseekV41ForCausalLM(cfg).to(device=dev0, dtype=torch.bfloat16)
    with torch.no_grad():
        for name, param in ref_model.named_parameters():
            if is_deepseek_v41_fp32_param_name(name):
                param.data = param.data.to(torch.float32)
        for name, buf in ref_model.named_buffers():
            if is_deepseek_v41_fp32_buffer_name(name):
                buf.data = buf.data.to(torch.float32)
    ref_model.load_state_dict(deq_state, strict=True)
    install_deepseek_v41_veomni_forward(
        ref_model,
        fp8_w8a8=True,
        strict=False,
        ep_tree_leaves=2,
        train_vision_projector=True,
    )
    ref_model.eval()
    ref_logits: list[torch.Tensor] = []
    with torch.no_grad():
        for b in (batch0, batch1):
            b_dev = {k: (v.to(dev0) if isinstance(v, torch.Tensor) else v) for k, v in b.items()}
            ref_logits.append(ref_model(**b_dev).logits.detach().cpu())
    del ref_model
    torch.cuda.empty_cache()

    out_dir = tmp_path / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    port = _find_free_port()
    mp.spawn(
        _worker_2gpu_fsdp2_ep2_emb2_parity,
        args=(2, port, str(ckpt_dir), str(batches_path), str(out_dir)),
        nprocs=2,
        join=True,
    )

    for rank in range(2):
        res = torch.load(out_dir / f"rank{rank}.pt", map_location="cpu", weights_only=True)
        got = res["logits"]
        exp = ref_logits[rank]
        diff_bits = int((got.view(torch.uint16) != exp.view(torch.uint16)).sum().item())
        assert diff_bits == 0, (
            f"Rank {rank} 2-GPU FSDP2 x EP=2 x emb=2 Pure-FP8 diverged from 1-GPU baseline: "
            f"diff_bits={diff_bits}, max_abs={(got - exp).abs().max().item()}"
        )
