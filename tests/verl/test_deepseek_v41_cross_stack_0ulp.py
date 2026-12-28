# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Cross-stack 0-ULP parity tests: vLLM (Prefill/Decode, TP=1 & TP=2+EP=2) == VeOmni Training.

Loads identical ``DEEPSEEK_V41_TINY_SPEC`` weights (6L ``[0,0,2,2,1,1]``, full production
widths ``H=5120, HQ=64, D=512, q_lora=1280, o_lora=1024, o_groups=8, E=16, K=6, I=256,
V=129280``, L1 Engram, L2/L4/L5 Two-Level Indexer + Compressor, 1L ViT + Aligner) into both
``integrations/vllm/deepseek_v41/`` and ``integrations/veomni/deepseek_v41_modeling.py``,
asserting exact ``0-ULP`` (``diff_bits == 0``) across:

1. CPU schema, spec, weight-transfer & Engram hash-table bit-identity contract.
2. Text-only ``vLLM Prefill (P) == vLLM Chunked+Decode (D) == VeOmni Forward (F)`` in both
   BF16 and Pure-FP8 W8A8 (``1x128/128x128`` UE8M0) on hidden states, BF16 logits, and
   ``V=129,280`` FP32 selected log-probabilities (``ScoringRequest``).
3. Multimodal ``<｜deepseek_image｜>`` (``129264``) ViT + Aligner + ``bias_vl`` + Engram
   ``~image_mask`` lookback barrier, plus Step-1 post-AdamW FP32 ``gate.weight`` refit across
   ``sleep(level=2)`` -> ``wake_up()`` -> ``export_trainable_only=True`` BF16 ``update_weights``.
4. Real 2-GPU ``vLLM TP=2 + EP=2`` (NVLink SymmP2P + 8-leaf canonical binary trees) vs
   VeOmni training forward in both BF16 and Pure-FP8 W8A8.
"""

from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
import socket
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from _abi.tiny_models import (
    DEEPSEEK_V41_TINY_SPEC,
    _deepseek_v41_export_dual_weights,
    _deepseek_v41_normalize_export_key,
)
from _shared.numerics import diff_bits
from invariant_kernel.integrations.transformers.deepseek_v41 import (
    DEEPSEEK_V41_IMAGE_TOKEN_ID,
    ScoringRequest,
    attach_deepseek_v41_engram_token_map,
    deepseek_v41_selected_logprobs,
    deepseek_v41_text_model,
    is_deepseek_v41_frozen_param_name,
)
from invariant_kernel.integrations.veomni.deepseek_v41 import (
    install_deepseek_v41_veomni_forward,
)
from invariant_kernel.integrations.vllm.deepseek_v41.attention import (
    DeepseekV41InvariantAttentionMetadata,
    DeepseekV41InvariantCompressedKVCache,
    DeepseekV41InvariantCompressorStateCache,
    DeepseekV41InvariantIndexerKCache,
    DeepseekV41InvariantSWACache,
)
from invariant_kernel.integrations.vllm.deepseek_v41.config import (
    DEEPSEEK_V41_SPLITTING_OPS,
)
from invariant_kernel.integrations.vllm.deepseek_v41.modeling import (
    DeepseekV41ForCausalLM as VllmDeepseekV41ForCausalLM,
)
from invariant_kernel.integrations.vllm.deepseek_v41.vision import (
    IMAGE,
    IMAGE_END,
    IMAGE_NEW_LINE,
    IMAGE_SENTINEL_BASE_ID,
    IMAGE_START,
)
from invariant_kernel.kernels.common.arch import is_sm100

TIERB_TOKENIZER_CANDIDATES: tuple[Path, ...] = (
    Path("./models/DeepSeek-V4.1-Flash-tierB-6L"),
    Path("./models/DeepSeek-V4.1-Flash-1214"),
)


def _find_real_tokenizer_dir() -> Path | None:
    for candidate in TIERB_TOKENIZER_CANDIDATES:
        if (candidate / "tokenizer.json").is_file():
            return candidate
    return None


def _require_sm100() -> torch.device:
    if not torch.cuda.is_available() or not is_sm100(torch.device("cuda", 0)):
        pytest.skip("SM100 CUDA required")
    return torch.device("cuda", 0)


def _require_two_sm100() -> None:
    _require_sm100()
    if torch.cuda.device_count() < 2:
        pytest.skip("2 SM100 GPUs required for TP=2+EP=2 parity")


def _make_vllm_config_from_hf(
    hf_cfg: Any,
    *,
    fp8_w8a8: bool,
    tp_size: int = 1,
    block_size: int = 16,
    enable_kv_round: bool = False,
    tokenizer_dir: Path | None = None,
) -> Any:
    """Build a minimal VllmConfig wrapping ``DEEPSEEK_V41_TINY_SPEC`` HF config."""
    text_cfg = getattr(hf_cfg, "text_config", hf_cfg)
    comp_cfg = SimpleNamespace(
        mode=0,
        backend="inductor",
        cudagraph_mode="FULL_AND_PIECEWISE",
        splitting_ops=list(DEEPSEEK_V41_SPLITTING_OPS),
        inductor_compile_config={
            "fallback_by_default": False,
            "emulate_precision_casts": True,
            "eager_numerics.division_rounding": True,
        },
        static_forward_context={},
        fast_moe_cold_start=False,
        static_all_moe_layers=[],
        dynamic_shapes_config=SimpleNamespace(evaluate_guards=False, type="BACKED"),
        init_backend=lambda *a, **kw: "eager",
    )
    return SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=hf_cfg,
            hf_text_config=text_cfg,
            architectures=["DeepseekV41ForCausalLM"],
            dtype=torch.bfloat16,
            head_dtype=torch.bfloat16,
            quantization=None,
            enforce_eager=True,
            max_model_len=2048,
            tokenizer=str(tokenizer_dir) if tokenizer_dir is not None else None,
            trust_remote_code=False,
            revision=None,
            multimodal_config=SimpleNamespace(get_limit_per_prompt=lambda m: None),
            sleep_preserve_parameter_names=[],
        ),
        cache_config=SimpleNamespace(
            cache_dtype="bfloat16",
            block_size=block_size,
            swa_bounded_replay=False,
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp_size,
            pipeline_parallel_size=1,
            data_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            use_sequence_parallel_moe=False,
            is_moe_model=True,
            enable_hc_sp=False,
            use_ubatching=False,
        ),
        scheduler_config=SimpleNamespace(
            max_num_batched_tokens=512,
            max_num_seqs=16,
        ),
        observability_config=SimpleNamespace(enable_layerwise_nvtx_tracing=False),
        compilation_config=comp_cfg,
        attention_config=SimpleNamespace(indexer_sparse_logits=False),
        speculative_config=None,
        lora_config=None,
        additional_config={
            "deepseek_v41_fp8_w8a8": bool(fp8_w8a8),
            "deepseek_v41_fp8_use_ue8m0": True,
            "deepseek_v41_enable_kv_round": bool(enable_kv_round),
        },
    )


def _instantiate_vllm_model(vcfg: Any) -> VllmDeepseekV41ForCausalLM:
    from vllm.config import set_current_vllm_config

    with set_current_vllm_config(vcfg):
        return VllmDeepseekV41ForCausalLM(vllm_config=vcfg)


def _bind_paged_caches(
    model: VllmDeepseekV41ForCausalLM,
    *,
    num_blocks: int,
    device: torch.device,
) -> dict[str, Any]:
    static_ctx = model.vllm_config.compilation_config.static_forward_context
    bound: dict[str, Any] = {}
    for name, mod in static_ctx.items():
        if isinstance(mod, DeepseekV41InvariantSWACache):
            mod.bind_kv_cache(
                torch.zeros((num_blocks, 1, mod.block_size, mod.head_dim), dtype=torch.bfloat16, device=device)
            )
            bound[name] = mod
        elif isinstance(mod, (DeepseekV41InvariantCompressedKVCache, DeepseekV41InvariantIndexerKCache)):
            cmp_bs = mod.block_size // mod.compress_ratio
            mod.bind_kv_cache(
                torch.zeros((num_blocks, 1, cmp_bs, mod.head_dim), dtype=torch.bfloat16, device=device)
            )
            bound[name] = mod
        elif isinstance(mod, DeepseekV41InvariantCompressorStateCache):
            mod.bind_kv_cache(
                torch.zeros((num_blocks, 1, mod.block_size, mod.head_dim), dtype=torch.float32, device=device)
            )
            bound[name] = mod
    return bound


def _build_step_attn_metadata(
    model: VllmDeepseekV41ForCausalLM,
    *,
    req_block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    query_start_loc: torch.Tensor,
    positions: torch.Tensor,
    device: torch.device,
) -> dict[str, DeepseekV41InvariantAttentionMetadata]:
    static_ctx = model.vllm_config.compilation_config.static_forward_context
    num_reqs = int(seq_lens.shape[0])
    t_len = int(positions.shape[0])
    bs = int(model.vllm_config.cache_config.block_size)
    qsl_list = query_start_loc.tolist()
    max_q = max(int(qsl_list[i + 1]) - int(qsl_list[i]) for i in range(num_reqs)) if num_reqs else 0
    max_s = int(seq_lens.max().item()) if num_reqs else 0

    slot_mapping = torch.empty((t_len,), dtype=torch.int64, device=device)
    for r in range(num_reqs):
        s_tok, e_tok = int(qsl_list[r]), int(qsl_list[r + 1])
        for t in range(s_tok, e_tok):
            p = int(positions[t].item())
            blk = int(req_block_tables[r, p // bs].item())
            slot_mapping[t] = blk * bs + (p % bs)

    md_map: dict[str, DeepseekV41InvariantAttentionMetadata] = {}
    for name, mod in static_ctx.items():
        if isinstance(
            mod,
            (
                DeepseekV41InvariantSWACache,
                DeepseekV41InvariantCompressedKVCache,
                DeepseekV41InvariantIndexerKCache,
            ),
        ):
            md_map[name] = DeepseekV41InvariantAttentionMetadata(
                num_actual_tokens=t_len,
                num_reqs=num_reqs,
                max_query_len=max_q,
                max_seq_len=max_s,
                block_table=req_block_tables,
                seq_lens=seq_lens,
                query_start_loc=query_start_loc,
                slot_mapping=slot_mapping,
            )
        elif isinstance(mod, DeepseekV41InvariantCompressorStateCache):
            state_bt = torch.arange(1, num_reqs + 1, dtype=torch.int32, device=device).unsqueeze(1)
            md_map[name] = DeepseekV41InvariantAttentionMetadata(
                num_actual_tokens=t_len,
                num_reqs=num_reqs,
                max_query_len=max_q,
                max_seq_len=max_s,
                block_table=state_bt,
                seq_lens=seq_lens,
                query_start_loc=query_start_loc,
                slot_mapping=slot_mapping,
            )
    return md_map


@contextmanager
def _vllm_forward_context(
    model: VllmDeepseekV41ForCausalLM,
    attn_md_map: dict[str, DeepseekV41InvariantAttentionMetadata],
):
    from vllm.forward_context import set_forward_context

    with set_forward_context(attn_md_map, model.vllm_config):
        yield


def _build_veomni_tiny_model(
    *,
    fp8_w8a8: bool,
    seed: int,
    device: torch.device,
    tokenizer_dir: Path | None,
    enable_kv_round: bool = False,
) -> tuple[Any, torch.nn.Module]:
    cfg = DEEPSEEK_V41_TINY_SPEC.build_config()
    model = DEEPSEEK_V41_TINY_SPEC.build_hf_model(cfg).to(device=device, dtype=torch.bfloat16)
    DEEPSEEK_V41_TINY_SPEC.init_weights(model, seed=seed)
    # Give router bias & bias_vl distinct non-zero FP32 patterns so VL routing is non-vacuous.
    gen = torch.Generator(device="cpu").manual_seed(seed + 77)
    with torch.no_grad():
        for name, buf in model.named_buffers():
            if name.endswith(".gate.bias"):
                buf.copy_(torch.randn(buf.shape, generator=gen, dtype=torch.float32).to(device) * 0.15)
            elif name.endswith(".gate.bias_vl"):
                buf.copy_(torch.randn(buf.shape, generator=gen, dtype=torch.float32).to(device) * 0.35)
    if tokenizer_dir is not None:
        attach_deepseek_v41_engram_token_map(model, tokenizer_dir)
    install_deepseek_v41_veomni_forward(
        model,
        strict=False,
        fp8_w8a8=fp8_w8a8,
        enable_kv_round=enable_kv_round,
        tp_tree_leaves=0,
        ep_tree_leaves=0,
        train_vision_projector=True,
    )
    model.eval()
    return cfg, model


def _export_veomni_weights_for_vllm(
    veomni_model: torch.nn.Module,
    *,
    trainable_only: bool = False,
) -> list[tuple[str, torch.Tensor]]:
    """Export VeOmni state_dict in canonical BF16/FP32/FP8 refit format for vLLM ``load_weights``."""
    canonical, _ = _deepseek_v41_export_dual_weights(veomni_model)
    if not trainable_only:
        return canonical
    return [(k, v) for k, v in canonical if not is_deepseek_v41_frozen_param_name(k)]


def _run_vllm_prefill_and_chunked_decode(
    vllm_model: VllmDeepseekV41ForCausalLM,
    tokens: torch.Tensor,
    *,
    device: torch.device,
    inputs_embeds: torch.Tensor | None = None,
    chunk_cut: int = 9,
    decode_start: int = 14,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run vLLM full Prefill (P), Chunked Prefill, and Single-Token Decode (D)."""
    seq_len = int(tokens.shape[0])
    positions_full = torch.arange(seq_len, dtype=torch.int64, device=device)
    bt = torch.tensor([[1, 2]], dtype=torch.int32, device=device)

    # 1. Full Prefill (P)
    _bind_paged_caches(vllm_model, num_blocks=8, device=device)
    md_full = _build_step_attn_metadata(
        vllm_model,
        req_block_tables=bt,
        seq_lens=torch.tensor([seq_len], dtype=torch.int32, device=device),
        query_start_loc=torch.tensor([0, seq_len], dtype=torch.int32, device=device),
        positions=positions_full,
        device=device,
    )
    with torch.no_grad(), _vllm_forward_context(vllm_model, md_full):
        h_full = vllm_model(tokens, positions_full, inputs_embeds=inputs_embeds)
        logits_full = vllm_model.compute_logits(h_full).clone()

    # 2. Chunked Prefill ([0:chunk_cut] + [chunk_cut:seq_len])
    _bind_paged_caches(vllm_model, num_blocks=8, device=device)
    md_c1 = _build_step_attn_metadata(
        vllm_model,
        req_block_tables=bt,
        seq_lens=torch.tensor([chunk_cut], dtype=torch.int32, device=device),
        query_start_loc=torch.tensor([0, chunk_cut], dtype=torch.int32, device=device),
        positions=positions_full[:chunk_cut],
        device=device,
    )
    with torch.no_grad(), _vllm_forward_context(vllm_model, md_c1):
        h_c1 = vllm_model(
            tokens[:chunk_cut],
            positions_full[:chunk_cut],
            inputs_embeds=None if inputs_embeds is None else inputs_embeds[:chunk_cut],
        )
        logits_c1 = vllm_model.compute_logits(h_c1).clone()

    lb_c2 = torch.tensor(
        [[int(tokens[chunk_cut - 1]), int(tokens[chunk_cut - 2]), int(tokens[chunk_cut - 3])]],
        dtype=torch.int32,
        device=device,
    )
    md_c2 = _build_step_attn_metadata(
        vllm_model,
        req_block_tables=bt,
        seq_lens=torch.tensor([seq_len], dtype=torch.int32, device=device),
        query_start_loc=torch.tensor([0, seq_len - chunk_cut], dtype=torch.int32, device=device),
        positions=positions_full[chunk_cut:],
        device=device,
    )
    with torch.no_grad(), _vllm_forward_context(vllm_model, md_c2):
        h_c2 = vllm_model(
            tokens[chunk_cut:],
            positions_full[chunk_cut:],
            inputs_embeds=None if inputs_embeds is None else inputs_embeds[chunk_cut:],
            lookback_token_ids=lb_c2,
        )
        logits_c2 = vllm_model.compute_logits(h_c2).clone()
    logits_chunked = torch.cat([logits_c1, logits_c2], dim=0)

    # 3. Prefill [0:decode_start] + autoregressive single-token Decode steps [decode_start..seq_len)
    _bind_paged_caches(vllm_model, num_blocks=8, device=device)
    md_p = _build_step_attn_metadata(
        vllm_model,
        req_block_tables=bt,
        seq_lens=torch.tensor([decode_start], dtype=torch.int32, device=device),
        query_start_loc=torch.tensor([0, decode_start], dtype=torch.int32, device=device),
        positions=positions_full[:decode_start],
        device=device,
    )
    with torch.no_grad(), _vllm_forward_context(vllm_model, md_p):
        _ = vllm_model(
            tokens[:decode_start],
            positions_full[:decode_start],
            inputs_embeds=None if inputs_embeds is None else inputs_embeds[:decode_start],
        )

    decode_tail_logits: list[torch.Tensor] = []
    for step_pos in range(decode_start, seq_len):
        lb = torch.tensor(
            [[int(tokens[step_pos - 1]), int(tokens[step_pos - 2]), int(tokens[step_pos - 3])]],
            dtype=torch.int32,
            device=device,
        )
        md_d = _build_step_attn_metadata(
            vllm_model,
            req_block_tables=bt,
            seq_lens=torch.tensor([step_pos + 1], dtype=torch.int32, device=device),
            query_start_loc=torch.tensor([0, 1], dtype=torch.int32, device=device),
            positions=positions_full[step_pos : step_pos + 1],
            device=device,
        )
        with torch.no_grad(), _vllm_forward_context(vllm_model, md_d):
            h_d = vllm_model(
                tokens[step_pos : step_pos + 1],
                positions_full[step_pos : step_pos + 1],
                inputs_embeds=None if inputs_embeds is None else inputs_embeds[step_pos : step_pos + 1],
                lookback_token_ids=lb,
            )
            decode_tail_logits.append(vllm_model.compute_logits(h_d).clone())
    logits_decode_tail = torch.cat(decode_tail_logits, dim=0)
    return h_full.clone(), logits_full, logits_chunked, logits_decode_tail


def _run_veomni_forward_and_logprobs(
    veomni_model: torch.nn.Module,
    tokens: torch.Tensor,
    labels: torch.Tensor,
    *,
    device: torch.device,
    pixel_values: torch.Tensor | None = None,
    image_grid_thw: torch.Tensor | None = None,
    token_types: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run VeOmni training forward (F) returning (hidden, bf16_logits, fp32_selected_logprobs)."""
    seq_len = int(tokens.shape[0])
    seq_2d = tokens.unsqueeze(0)
    pos_2d = torch.arange(seq_len, dtype=torch.long, device=device).unsqueeze(0)
    attn_mask = torch.ones_like(seq_2d)

    extra_kwargs: dict[str, Any] = {}
    if pixel_values is not None:
        extra_kwargs["pixel_values"] = pixel_values
    if image_grid_thw is not None:
        extra_kwargs["image_grid_thw"] = image_grid_thw
    if token_types is not None:
        extra_kwargs["token_types"] = token_types.unsqueeze(0)

    # Full dense logits & hidden states
    with torch.inference_mode():
        backbone_out = veomni_model.model(
            input_ids=seq_2d,
            attention_mask=attn_mask,
            position_ids=pos_2d,
            use_cache=False,
            **extra_kwargs,
        )
        hidden = backbone_out.last_hidden_state.squeeze(0).clone()
        logits_bf16 = veomni_model.lm_head(hidden).clone()

        # Chunked ScoringRequest path (exact VeRL/VeOmni selected-logprobs path on V=129,280)
        req = ScoringRequest(
            indices=torch.arange(seq_len, device=device),
            labels=labels.to(device=device, dtype=torch.long),
            temperatures=torch.ones((seq_len,), device=device, dtype=torch.float32),
            vocabulary_mask=torch.zeros(
                veomni_model.lm_head.weight.shape[0], device=device, dtype=torch.bool
            ),
            calculate_entropy=False,
            calculate_sum_pi_squared=False,
            chunk_size=512,
        )
        scored = veomni_model(
            input_ids=seq_2d,
            attention_mask=attn_mask,
            position_ids=pos_2d,
            use_cache=False,
            _deepseek_v41_scoring=req,
            **extra_kwargs,
        )["deepseek_v41_scores"]["log_probs"].clone()
    return hidden, logits_bf16, scored


# ---------------------------------------------------------------------------
# 1. CPU Contract: Cross-Stack Spec, Weight Schema & Engram Hash-Table Parity
# ---------------------------------------------------------------------------


@pytest.mark.contract
def test_deepseek_v41_cross_stack_weight_schema_and_engram_layout_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify VeOmni and vLLM build identical specs, Engram hash tables, & 0-KeyError refits."""
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    tok_dir = _find_real_tokenizer_dir()
    cfg = DEEPSEEK_V41_TINY_SPEC.build_config()

    with torch.device("meta"):
        veomni_model = DEEPSEEK_V41_TINY_SPEC.build_hf_model(cfg)
    if tok_dir is not None:
        attach_deepseek_v41_engram_token_map(veomni_model, tok_dir)
    text = deepseek_v41_text_model(veomni_model)

    vcfg = _make_vllm_config_from_hf(cfg, fp8_w8a8=True, tp_size=1, tokenizer_dir=tok_dir)
    with torch.device("meta"):
        vllm_model = _instantiate_vllm_model(vcfg)

    # 1. Architecture spec parity across VeOmni & vLLM
    s = vllm_model.spec
    tcfg = cfg.text_config
    assert s.num_hidden_layers == int(tcfg.num_hidden_layers) == 6
    assert s.hidden_size == int(tcfg.hidden_size) == 5120
    assert s.n_routed_experts == int(tcfg.n_routed_experts) == 16
    assert s.moe_intermediate_size == int(tcfg.moe_intermediate_size) == 256
    assert s.vision_layers == int(cfg.vision_config.num_hidden_layers) == 1
    assert s.kv_source_layer_ids == tuple(tcfg.kv_source_layer_ids) == (2, 4)
    assert s.index_source_layer_ids == tuple(tcfg.index_source_layer_ids) == (2, 4, 5)
    assert s.candidate_source_layer_id == int(tcfg.candidate_source_layer_id) == 4
    assert s.engram_layer_ids == tuple(tcfg.engram_layer_ids) == (1,)
    assert s.engram_num_embeddings == tuple(tcfg.engram_num_embeddings) == (4618,)
    assert s.engram_vocab_size == int(tcfg.engram_vocab_size) == 128

    # 2. Engram hash-table bit-identity (when real tokenizer is present)
    vh = vllm_model.model.engram_hash
    assert vh is not None
    if tok_dir is not None:
        assert int(text.engram_pad_id) == int(vh.pad_id)
        # Re-materialize vLLM Engram layout on CPU to compare tensor contents directly
        from invariant_kernel.integrations.vllm.deepseek_v41.modeling import (
            _build_engram_layout_and_map,
        )

        v_tmap, v_mults, v_primes, v_offsets, _, v_pad = _build_engram_layout_and_map(s, vcfg)
        e_tmap, e_mults, e_primes, e_offsets = text._ensure_engram_hash_buffers(torch.device("cpu"))
        assert int(v_pad) == int(text.engram_pad_id)
        assert torch.equal(torch.tensor(v_tmap, dtype=torch.int64), e_tmap.cpu())
        assert torch.equal(v_mults.cpu(), e_mults.cpu())
        assert torch.equal(v_primes.cpu(), e_primes.cpu())
        assert torch.equal(v_offsets.cpu(), e_offsets.cpu())

    # 3. 100% VeOmni state_dict -> vLLM load_weights key parity (zero KeyError)
    veomni_sd = [(_deepseek_v41_normalize_export_key(k), v) for k, v in veomni_model.state_dict().items()]
    loaded = vllm_model.load_weights(veomni_sd)
    assert len(loaded) >= 170, f"Unexpectedly few weights loaded into vLLM: {len(loaded)}"


# ---------------------------------------------------------------------------
# 2. SM100 1-GPU Cross-Stack Text 0-ULP (P == D == F) in BF16 & Pure-FP8 W8A8
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.parametrize("fp8_w8a8", [False, True], ids=["bf16", "fp8_ue8m0"])
def test_deepseek_v41_cross_stack_text_p_d_f_0ulp(
    monkeypatch: pytest.MonkeyPatch,
    fp8_w8a8: bool,
) -> None:
    """Assert exact 0-ULP across vLLM Prefill (P), Chunked+Decode (D), & VeOmni Forward (F)."""
    device = _require_sm100()
    tok_dir = _find_real_tokenizer_dir()
    if tok_dir is None:
        pytest.skip("DeepSeek-V4.1 tokenizer.json required for real-vocab cross-stack Engram test")
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")

    cfg, veomni_model = _build_veomni_tiny_model(
        fp8_w8a8=fp8_w8a8, seed=2026 + int(fp8_w8a8), device=device, tokenizer_dir=tok_dir
    )
    vcfg = _make_vllm_config_from_hf(cfg, fp8_w8a8=fp8_w8a8, tp_size=1, tokenizer_dir=tok_dir)
    vllm_model = _instantiate_vllm_model(vcfg).to(device=device)
    vllm_model.load_weights(_export_veomni_weights_for_vllm(veomni_model, trainable_only=False))
    vllm_model.process_weights_after_loading()

    # Prime +1 length S=17 crossing ratio=2 odd tail & block_size=16 page boundary.
    seq_len = 17
    gen = torch.Generator(device="cpu").manual_seed(901)
    tokens = torch.randint(10, 120_000, (seq_len,), generator=gen, dtype=torch.int64, device="cpu").to(device)
    labels = torch.roll(tokens, shifts=-1, dims=0)

    h_f, logits_f, lp_f = _run_veomni_forward_and_logprobs(veomni_model, tokens, labels, device=device)
    h_p, logits_p, logits_chunked, logits_dec_tail = _run_vllm_prefill_and_chunked_decode(
        vllm_model, tokens, device=device, chunk_cut=9, decode_start=14
    )

    assert torch.isfinite(logits_f).all() and torch.isfinite(logits_p).all()
    assert diff_bits(h_p, h_f) == 0, (
        f"fp8={fp8_w8a8} hidden P vs F drift: diff_bits={diff_bits(h_p, h_f)}, "
        f"max_abs={(h_p.float() - h_f.float()).abs().max().item():.6e}"
    )
    assert diff_bits(logits_p, logits_f) == 0, (
        f"fp8={fp8_w8a8} logits P vs F drift: diff_bits={diff_bits(logits_p, logits_f)}, "
        f"max_abs={(logits_p.float() - logits_f.float()).abs().max().item():.6e}"
    )
    assert diff_bits(logits_chunked, logits_f) == 0, (
        f"fp8={fp8_w8a8} chunked P vs F drift: diff_bits={diff_bits(logits_chunked, logits_f)}"
    )
    assert diff_bits(logits_dec_tail, logits_f[14:]) == 0, (
        f"fp8={fp8_w8a8} decode D vs F drift: diff_bits={diff_bits(logits_dec_tail, logits_f[14:])}"
    )

    # Exact V=129,280 FP32 selected-logprobs 0-ULP parity (vLLM sampler oracle vs VeOmni chunked head)
    lp_p = deepseek_v41_selected_logprobs(logits_p, labels)
    lp_d_tail = deepseek_v41_selected_logprobs(logits_dec_tail, labels[14:])
    assert diff_bits(lp_p, lp_f) == 0, (
        f"fp8={fp8_w8a8} selected logprobs P vs F drift: diff_bits={diff_bits(lp_p, lp_f)}"
    )
    assert diff_bits(lp_d_tail, lp_f[14:]) == 0, (
        f"fp8={fp8_w8a8} selected logprobs D vs F drift: diff_bits={diff_bits(lp_d_tail, lp_f[14:])}"
    )


# ---------------------------------------------------------------------------
# 3. SM100 1-GPU Cross-Stack Multimodal + Step-1 Post-AdamW FP32 gate.weight Refit 0-ULP
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.parametrize("fp8_w8a8", [False, True], ids=["bf16", "fp8_ue8m0"])
def test_deepseek_v41_cross_stack_multimodal_and_step1_adamw_refit_0ulp(
    monkeypatch: pytest.MonkeyPatch,
    fp8_w8a8: bool,
) -> None:
    """Verify multimodal (<|deepseek_image|>, bias_vl, Engram ~image_mask) & Step-1 AdamW refit 0-ULP."""
    device = _require_sm100()
    tok_dir = _find_real_tokenizer_dir()
    if tok_dir is None:
        pytest.skip("DeepSeek-V4.1 tokenizer.json required for real-vocab cross-stack Engram test")
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")

    cfg, veomni_model = _build_veomni_tiny_model(
        fp8_w8a8=fp8_w8a8, seed=3030 + int(fp8_w8a8), device=device, tokenizer_dir=tok_dir
    )
    vcfg = _make_vllm_config_from_hf(cfg, fp8_w8a8=fp8_w8a8, tp_size=1, tokenizer_dir=tok_dir)
    vllm_model = _instantiate_vllm_model(vcfg).to(device=device)
    vllm_model.load_weights(_export_veomni_weights_for_vllm(veomni_model, trainable_only=False))
    vllm_model.process_weights_after_loading()

    # 1 image: vit_grid=(6, 6) -> 36 patches -> 3x3 aligner -> llm_grid=(2, 2) -> span=8 tokens
    gen = torch.Generator(device="cpu").manual_seed(4040)
    patches = (torch.randn((36, 3, 14, 14), generator=gen, dtype=torch.float32) * 0.25).to(
        device=device, dtype=torch.bfloat16
    )
    vit_grid = torch.tensor([[6, 6]], dtype=torch.int64)
    llm_grid = torch.tensor([[2, 2]], dtype=torch.int64)
    image_grid_thw = torch.tensor([[1, 6, 6]], dtype=torch.int64, device=device)
    span_types = torch.tensor(
        [IMAGE_START, IMAGE, IMAGE, IMAGE_NEW_LINE, IMAGE, IMAGE, IMAGE_NEW_LINE, IMAGE_END],
        dtype=torch.int64,
    )
    # Prompt: [text(3), image_span(8), text(6)] -> total S=17 (exercises lookback 129264 Engram barrier!)
    tokens = torch.tensor(
        [101, 202, 303, *([DEEPSEEK_V41_IMAGE_TOKEN_ID] * 8), 404, 505, 606, 707, 808, 909],
        dtype=torch.int64,
        device=device,
    )
    labels = torch.roll(tokens, shifts=-1, dims=0)
    token_types = torch.tensor(
        [-1, -1, -1, *span_types.tolist(), -1, -1, -1, -1, -1, -1],
        dtype=torch.int64,
        device=device,
    )
    assert DEEPSEEK_V41_IMAGE_TOKEN_ID == IMAGE_SENTINEL_BASE_ID

    def _run_mm_pair() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h_f, logits_f, lp_f = _run_veomni_forward_and_logprobs(
            veomni_model,
            tokens,
            labels,
            device=device,
            pixel_values=patches,
            image_grid_thw=image_grid_thw,
            token_types=token_types,
        )
        with torch.no_grad():
            mm_embs = vllm_model.embed_multimodal(
                patches=patches, vit_grid=vit_grid, llm_grid=llm_grid, types=span_types
            )
            is_mm = tokens == IMAGE_SENTINEL_BASE_ID
            inputs_embeds = vllm_model.embed_input_ids(tokens, mm_embs, is_multimodal=is_mm)
        # chunk_cut=11 splits right at the end of the image span (pos 11 sees 3x 129264 in lookback!)
        h_p, logits_p, logits_chunked, logits_dec_tail = _run_vllm_prefill_and_chunked_decode(
            vllm_model,
            tokens,
            device=device,
            inputs_embeds=inputs_embeds,
            chunk_cut=11,
            decode_start=14,
        )
        assert diff_bits(h_p, h_f) == 0, f"MM hidden P vs F drift: {diff_bits(h_p, h_f)}"
        assert diff_bits(logits_p, logits_f) == 0, f"MM logits P vs F drift: {diff_bits(logits_p, logits_f)}"
        assert diff_bits(logits_chunked, logits_f) == 0, (
            f"MM chunked (lookback 129264) vs F drift: {diff_bits(logits_chunked, logits_f)}"
        )
        assert diff_bits(logits_dec_tail, logits_f[14:]) == 0, (
            f"MM decode D vs F drift: {diff_bits(logits_dec_tail, logits_f[14:])}"
        )
        lp_p = deepseek_v41_selected_logprobs(logits_p, labels)
        assert diff_bits(lp_p, lp_f) == 0, f"MM selected logprobs P vs F drift: {diff_bits(lp_p, lp_f)}"
        return h_f, logits_f, lp_f, logits_p, logits_dec_tail

    # Part A: Step-0 Multimodal 0-ULP (P == D == F)
    _, logits_step0, _, _, _ = _run_mm_pair()

    # Part B: Real Step-1 AdamW update (with FP32 gate.weight lower mantissa bits!) + sleep(2) + trainable-only refit
    veomni_model.train()
    trainable_params = [p for p in veomni_model.parameters() if p.requires_grad]
    assert trainable_params
    # Verify frozen ViT & Engram stay requires_grad=False while Aligner/delimiters/gate stay trainable
    for name, p in veomni_model.named_parameters():
        if is_deepseek_v41_frozen_param_name(name):
            assert not p.requires_grad, f"Frozen parameter unexpectedly trainable: {name}"
    opt = torch.optim.AdamW(trainable_params, lr=5e-3)
    seq_2d = tokens.unsqueeze(0)
    pos_2d = torch.arange(tokens.shape[0], dtype=torch.long, device=device).unsqueeze(0)
    out = veomni_model(
        input_ids=seq_2d,
        attention_mask=torch.ones_like(seq_2d),
        position_ids=pos_2d,
        labels=seq_2d,
        pixel_values=patches,
        image_grid_thw=image_grid_thw,
        token_types=token_types.unsqueeze(0),
        use_cache=False,
    )
    assert out.loss is not None and torch.isfinite(out.loss)
    out.loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    veomni_model.eval()

    # Confirm Step-1 FP32 gate.weight actually carries non-zero lower FP32 mantissa bits!
    gate0_w = veomni_model.model.layers[0].ffn.gate.weight
    assert gate0_w.dtype is torch.float32
    assert not torch.equal(gate0_w.detach(), gate0_w.detach().to(torch.bfloat16).float()), (
        "Expected Step-1 AdamW to populate non-zero lower FP32 mantissa bits in gate.weight"
    )

    # Simulate sleep(level=2) -> wake_up(weights) -> trainable-only BF16 refit with fixed GPU addresses
    wq_a0_ptr = (
        vllm_model.model.layers[0].attn.wq_a._w_fp8.data_ptr()
        if fp8_w8a8
        else vllm_model.model.layers[0].attn.wq_a.weight.data_ptr()
    )
    vit0_ptr = vllm_model.vision.blocks[0].attn.wqkv.weight.data_ptr()
    engram1_ptr = vllm_model.model.layers[1].engram.embed.weight.data_ptr()
    vllm_model.on_before_sleep(level=2)
    vllm_model.vision.blocks[0].attn.wqkv.weight.data.zero_()
    vllm_model.model.layers[1].engram.embed.weight.data.zero_()
    vllm_model.on_after_wake_up(tags=["weights"])
    vllm_model.update_weights(_export_veomni_weights_for_vllm(veomni_model, trainable_only=True))

    new_wq_a0_ptr = (
        vllm_model.model.layers[0].attn.wq_a._w_fp8.data_ptr()
        if fp8_w8a8
        else vllm_model.model.layers[0].attn.wq_a.weight.data_ptr()
    )
    assert new_wq_a0_ptr == wq_a0_ptr
    assert vllm_model.vision.blocks[0].attn.wqkv.weight.data_ptr() == vit0_ptr
    assert vllm_model.model.layers[1].engram.embed.weight.data_ptr() == engram1_ptr

    # Verify Step-1 post-AdamW Multimodal 0-ULP (P_1 == D_1 == F_1) and non-vacuous step movement!
    _, logits_step1, _, _, _ = _run_mm_pair()
    assert diff_bits(logits_step1, logits_step0) > 0, "Step-1 AdamW refit produced zero logit change"


# ---------------------------------------------------------------------------
# 4. SM100 2-GPU Cross-Stack vLLM TP=2 + EP=2 == VeOmni Forward (F) 0-ULP
# ---------------------------------------------------------------------------


def _vllm_tp2_ep2_cross_stack_worker(
    rank: int,
    port: int,
    fp8_w8a8: bool,
    weights_path: str,
    tokens_path: str,
    tokenizer_dir_str: str,
    out_dir: str,
) -> None:
    import vllm.envs as envs
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed.parallel_state import (
        destroy_distributed_environment,
        destroy_model_parallel,
        init_distributed_environment,
        initialize_model_parallel,
    )
    from invariant_kernel.integrations.vllm.symm_p2p import (
        reset_model_tp_comm,
    )
    from tools._common import sanitize_single_node_nccl_and_alloc_env

    os.environ["VLLM_BATCH_INVARIANT"] = "1"
    sanitize_single_node_nccl_and_alloc_env(os.environ, nnodes=1)
    envs.VLLM_BATCH_INVARIANT = True

    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)

    init_distributed_environment(
        world_size=2,
        rank=rank,
        distributed_init_method=f"tcp://127.0.0.1:{port}",
        local_rank=rank,
    )
    with set_current_vllm_config(VllmConfig()):
        initialize_model_parallel(tensor_model_parallel_size=2)
    try:
        cfg = DEEPSEEK_V41_TINY_SPEC.build_config()
        vcfg = _make_vllm_config_from_hf(
            cfg,
            fp8_w8a8=fp8_w8a8,
            tp_size=2,
            block_size=16,
            tokenizer_dir=Path(tokenizer_dir_str),
        )
        vllm_model = _instantiate_vllm_model(vcfg).to(device=device)
        weights = torch.load(weights_path, map_location="cpu", weights_only=True)
        vllm_model.load_weights(weights)
        vllm_model.process_weights_after_loading()

        tokens = torch.load(tokens_path, map_location="cpu", weights_only=True).to(device)
        _, logits_p, logits_chunked, logits_dec_tail = _run_vllm_prefill_and_chunked_decode(
            vllm_model, tokens, device=device, chunk_cut=9, decode_start=14
        )
        torch.cuda.synchronize(device)
        torch.save(
            {
                "prefill": logits_p.cpu(),
                "chunked": logits_chunked.cpu(),
                "decode_tail": logits_dec_tail.cpu(),
            },
            Path(out_dir) / f"cross_tp2_rank{rank}.pt",
        )
    finally:
        reset_model_tp_comm()
        destroy_model_parallel()
        destroy_distributed_environment()


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.parametrize("fp8_w8a8", [False, True], ids=["bf16", "fp8_ue8m0"])
def test_deepseek_v41_cross_stack_tp2_ep2_vs_veomni_0ulp(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    fp8_w8a8: bool,
) -> None:
    """Real 2-GPU vLLM TP=2+EP=2 (Prefill+Chunked+Decode) == VeOmni Training Forward at 0-ULP."""
    _require_two_sm100()
    tok_dir = _find_real_tokenizer_dir()
    if tok_dir is None:
        pytest.skip("DeepSeek-V4.1 tokenizer.json required for real-vocab cross-stack Engram test")
    import torch.multiprocessing as mp
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    device0 = torch.device("cuda:0")

    _, veomni_model = _build_veomni_tiny_model(
        fp8_w8a8=fp8_w8a8, seed=5050 + int(fp8_w8a8), device=device0, tokenizer_dir=tok_dir
    )
    seq_len = 17
    gen = torch.Generator(device="cpu").manual_seed(6060)
    tokens_cpu = torch.randint(10, 120_000, (seq_len,), generator=gen, dtype=torch.int64)
    tokens_gpu = tokens_cpu.to(device0)
    labels_gpu = torch.roll(tokens_gpu, shifts=-1, dims=0)

    _, logits_f_gpu, lp_f_gpu = _run_veomni_forward_and_logprobs(
        veomni_model, tokens_gpu, labels_gpu, device=device0
    )
    logits_f_cpu = logits_f_gpu.cpu()
    lp_f_cpu = lp_f_gpu.cpu()

    weights_path = tmp_path / "veomni_weights.pt"
    tokens_path = tmp_path / "tokens.pt"
    torch.save(_export_veomni_weights_for_vllm(veomni_model, trainable_only=False), weights_path)
    torch.save(tokens_cpu, tokens_path)

    del veomni_model, logits_f_gpu, lp_f_gpu
    torch.cuda.empty_cache()

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = int(sock.getsockname()[1])

    mp.spawn(
        _vllm_tp2_ep2_cross_stack_worker,
        args=(
            port,
            fp8_w8a8,
            str(weights_path),
            str(tokens_path),
            str(tok_dir),
            str(tmp_path),
        ),
        nprocs=2,
        join=True,
    )

    for rank in (0, 1):
        saved = torch.load(tmp_path / f"cross_tp2_rank{rank}.pt", weights_only=True)
        assert diff_bits(saved["prefill"], logits_f_cpu) == 0, (
            f"fp8={fp8_w8a8} rank={rank} vLLM TP=2+EP=2 prefill vs VeOmni drift="
            f"{diff_bits(saved['prefill'], logits_f_cpu)}"
        )
        assert diff_bits(saved["chunked"], logits_f_cpu) == 0, (
            f"fp8={fp8_w8a8} rank={rank} vLLM TP=2+EP=2 chunked vs VeOmni drift="
            f"{diff_bits(saved['chunked'], logits_f_cpu)}"
        )
        assert diff_bits(saved["decode_tail"], logits_f_cpu[14:]) == 0, (
            f"fp8={fp8_w8a8} rank={rank} vLLM TP=2+EP=2 decode vs VeOmni drift="
            f"{diff_bits(saved['decode_tail'], logits_f_cpu[14:])}"
        )
        # Verify V=129,280 selected logprobs match VeOmni chunked output 0-ULP on GPU 0
        lp_tp2 = deepseek_v41_selected_logprobs(saved["prefill"].to(device0), labels_gpu).cpu()
        assert diff_bits(lp_tp2, lp_f_cpu) == 0, (
            f"fp8={fp8_w8a8} rank={rank} vLLM TP=2+EP=2 selected logprobs vs VeOmni drift="
            f"{diff_bits(lp_tp2, lp_f_cpu)}"
        )
