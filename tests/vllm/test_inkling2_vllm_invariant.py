# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU contract & wiring tests for the Stage 2 Inkling-2-Small vLLM 0-ULP plugin."""

from __future__ import annotations

import ast
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
from PIL import Image
import pytest
import torch

from invariant_kernel.integrations.vllm import compilation, plugin
from invariant_kernel.integrations.vllm.symm_p2p import (
    canonical_bf16_binary_tree_reduce_local,
    model_ep_all_reduce_symm,
    model_tp_all_reduce_symm,
)
from invariant_kernel.integrations.vllm.inkling2.config import (
    INKLING2_ARCHITECTURES,
    INKLING2_ATTN_SPLITTING_OP,
    INKLING2_FINAL_LOGIT_SOFTCAP,
    INKLING2_SCONV_SPLITTING_OP,
    INKLING2_SPLITTING_OPS,
    INKLING2_V2_SAMPLER_CONFIG,
    INKLING2_V2_VOCAB_SIZE,
    Inkling2InvariantConfig,
    inkling2_fp8_policy,
    install_inkling2_vllm_config,
    register_inkling2_v2_sampler_config,
    resolve_inkling2_layer_types,
    resolve_inkling2_vocab_sizes,
    validate_inkling2_contract,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
INKLING2_VLLM_DIR = (
    REPO_ROOT / "src" / "invariant_kernel" / "integrations" / "vllm" / "inkling2"
)


# ---------------------------------------------------------------------------
# Synthetic Config & Weight Builders (CPU-only, instant)
# ---------------------------------------------------------------------------


def _make_synthetic_hf_config(
    *,
    num_hidden_layers: int = 6,
    block_size: int = 3,
    hidden_size: int = 128,
    num_attention_heads: int = 4,
    num_key_value_heads: int = 2,
    head_dim: int = 64,
    d_rel: int = 16,
    rel_extent: int = 32,
    sliding_window_size: int = 32,
    n_routed_experts: int = 4,
    num_experts_per_tok: int = 2,
    intermediate_size: int = 128,
    vocab_size: int = 256,
    unpadded_vocab_size: int = 250,
    with_vision: bool = True,
    vision_layers: int = 1,
    vision_hidden_size: int = 64,
    vision_heads: int = 4,
    vision_patch_size: int = 4,
    vision_merge_size: int = 2,
    vision_posemb_grid: int = 4,
    vision_proj_dim: int = 64,
    use_layer_types: bool = False,
) -> SimpleNamespace:
    local_ids = [i for i in range(num_hidden_layers) if (i + 1) % block_size != 0]
    text_cfg = SimpleNamespace(
        model_type="inkling2_text",
        vocab_size=vocab_size,
        unpadded_vocab_size=unpadded_vocab_size,
        hidden_size=hidden_size,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        head_dim=head_dim,
        swa_num_attention_heads=num_attention_heads,
        swa_num_key_value_heads=num_key_value_heads,
        swa_head_dim=head_dim,
        d_rel=d_rel,
        rel_extent=rel_extent,
        local_layer_ids=[] if use_layer_types else local_ids,
        layer_types=(
            [
                "hybrid_sliding" if i in local_ids else "hybrid"
                for i in range(num_hidden_layers)
            ]
            if use_layer_types
            else None
        ),
        sliding_window_size=sliding_window_size,
        sconv_kernel_size=4,
        rms_norm_eps=1e-6,
        log_scaling_n_floor=8192,
        log_scaling_alpha=0.1,
        pre_norm_pre_affine=False,
        final_norm_pre_affine=False,
        use_value_norm_no_gamma=True,
        qk_l2_clip_threshold=22.627416997969522,
        rel_l2_clip_threshold=8.0,
        n_layers_per_attn_res_block=block_size,
        attn_res_normalize_values=True,
        final_logit_softcapping=30.0,
        n_routed_experts=n_routed_experts,
        num_experts_per_tok=num_experts_per_tok,
        n_shared_experts=0,
        intermediate_size=intermediate_size,
        mlp_gate_softcap=4.0,
        mlp_up_softcap=25.0,
        route_scale=8.0,
        use_gate_bias=True,
        tie_word_embeddings=False,
        loop_config=None,
    )
    vision_cfg = (
        {
            "hidden_size": vision_hidden_size,
            "num_hidden_layers": vision_layers,
            "num_attention_heads": vision_heads,
            "mlp_ratio": 2.0,
            "native_patch_size": vision_patch_size,
            "temporal_patch_size": 2,
            "adapter_merge_size": vision_merge_size,
            "posemb_grid_size": vision_posemb_grid,
            "layer_norm_eps": 1e-5,
            "projection_hidden_dim": vision_proj_dim,
            "projector_bias": False,
        }
        if with_vision
        else None
    )
    return SimpleNamespace(
        architectures=[
            "Inkling2ForConditionalGeneration" if with_vision else "Inkling2ForCausalLM"
        ],
        model_type="inkling2",
        text_config=text_cfg,
        vision_config=vision_cfg,
        head_dtype="float32",
    )


def _make_fake_vllm_config(
    hf_cfg: SimpleNamespace,
    *,
    cache_dtype: str = "bfloat16",
    block_size: int = 16,
    dtype: torch.dtype = torch.bfloat16,
    fp8_w8a8: bool | None = False,
    fp8_use_ue8m0: bool = True,
    tp_size: int = 1,
    pp_size: int = 1,
    enforce_eager: bool = False,
    speculative_config: Any = None,
    lora_config: Any = None,
    compilation_mode: Any | None = None,
    backend: str | None = "inductor",
    cudagraph_mode: Any = "FULL_AND_PIECEWISE",
    splitting_ops: list[str] | None = None,
    inductor_compile_config: dict[str, Any] | None = None,
    extra_additional_config: dict[str, Any] | None = None,
) -> SimpleNamespace:
    from vllm.config.compilation import CompilationMode

    mode = (
        (CompilationMode.NONE if enforce_eager else CompilationMode.VLLM_COMPILE)
        if compilation_mode is None
        else compilation_mode
    )
    add_cfg: dict[str, Any] = {"inkling2_fp8_use_ue8m0": fp8_use_ue8m0}
    if fp8_w8a8 is not None:
        add_cfg["inkling2_fp8_w8a8"] = fp8_w8a8
    if extra_additional_config:
        add_cfg.update(extra_additional_config)

    return SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=hf_cfg,
            hf_text_config=hf_cfg.text_config,
            architectures=list(hf_cfg.architectures),
            dtype=dtype,
            quantization=None,
            max_model_len=4096,
            enforce_eager=enforce_eager,
            enable_prompt_embeds=False,
            multimodal_config=SimpleNamespace(get_limit_per_prompt=lambda _m: 4),
            sleep_preserve_parameter_names=[],
        ),
        cache_config=SimpleNamespace(
            cache_dtype=cache_dtype,
            block_size=block_size,
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp_size,
            pipeline_parallel_size=pp_size,
            decode_context_parallel_size=1,
            data_parallel_size=1,
            enable_expert_parallel=(tp_size > 1),
        ),
        scheduler_config=SimpleNamespace(
            max_num_batched_tokens=256,
        ),
        speculative_config=speculative_config,
        lora_config=lora_config,
        quant_config=None,
        compilation_config=SimpleNamespace(
            mode=mode,
            backend=backend,
            cudagraph_mode=cudagraph_mode,
            inductor_compile_config=inductor_compile_config or {},
            static_forward_context={},
            splitting_ops=splitting_ops,
            _attention_ops=["vllm::unified_attention_with_output"],
            compile_ranges_split_points=[],
            compile_sizes=[],
            cudagraph_capture_sizes=[],
            custom_ops=[],
            use_cudagraph=(not enforce_eager),
        ),
        additional_config=add_cfg,
    )


def _quantize_to_mxfp8_pair(
    tensor: torch.Tensor, *, block_size: int = 32
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode a BF16 tensor into exact OCP MXFP8 ``(float8_e4m3fn, uint8 UE8M0)``."""
    orig_shape = tensor.shape
    k = int(orig_shape[-1])
    assert k % block_size == 0
    x = tensor.to(torch.float32).reshape(*orig_shape[:-1], k // block_size, block_size)
    amax = x.abs().amax(dim=-1)
    raw_scale = amax * (1.0 / 448.0)
    raw_bits = raw_scale.view(torch.int32)
    exp_raw = ((raw_bits + 0x007FFFFF) & 0x7F800000) >> 23
    exp = torch.where(
        raw_scale <= 2.0**-127,
        torch.zeros_like(exp_raw),
        torch.clamp(exp_raw, max=254),
    ).to(torch.uint8)
    scale = torch.exp2(exp.to(torch.float32) - 127.0)
    q = torch.clamp(x / scale.unsqueeze(-1), -448.0, 448.0).to(torch.float8_e4m3fn)
    return q.reshape(orig_shape).contiguous(), exp.contiguous()


def _interleave_w13(gate_up: torch.Tensor) -> torch.Tensor:
    e, two_i, h = gate_up.shape
    inter = two_i // 2
    return (
        gate_up.view(e, 2, inter, h)
        .transpose(1, 2)
        .reshape(e, two_i, h)
        .contiguous()
    )


def _build_synthetic_weights(
    hf_cfg: SimpleNamespace,
    *,
    mxfp8_ckpt_format: bool,
    include_extra_ignored: bool = False,
    seed: int = 2026,
) -> tuple[list[tuple[str, torch.Tensor]], list[tuple[str, torch.Tensor]]]:
    """Return ``(checkpoint_weights, hf_rl_weights)`` representing the EXACT same model."""
    from invariant_kernel.integrations.vllm.inkling2.moe import (
        dequant_mxfp8_to_bf16_chunked,
    )

    gen = torch.Generator(device="cpu").manual_seed(seed)

    def _bf16(*shape: int) -> torch.Tensor:
        return (torch.randn(shape, generator=gen, dtype=torch.float32) * 0.05).to(
            torch.bfloat16
        )

    def _f32(*shape: int) -> torch.Tensor:
        return torch.randn(shape, generator=gen, dtype=torch.float32) * 0.05

    tc = hf_cfg.text_config
    h = tc.hidden_size
    v_pad = tc.vocab_size
    v_unpad = tc.unpadded_vocab_size
    hq = tc.num_attention_heads
    hkv = tc.num_key_value_heads
    d = tc.head_dim
    d_rel = tc.d_rel
    rel_ext = tc.rel_extent
    e = tc.n_routed_experts
    inter = tc.intermediate_size
    is_local, _, _ = resolve_inkling2_layer_types(tc)

    embed_w = _bf16(v_pad, h)
    embed_norm_w = _bf16(h)
    norm_w = _bf16(h)
    unembed_w = _bf16(v_pad, h)
    unembed_w[v_unpad:].zero_()
    out_q = _f32(h)

    ckpt: list[tuple[str, torch.Tensor]] = [
        ("model.llm.embed.weight", embed_w),
        ("model.llm.embed_norm.weight", embed_norm_w),
        ("model.llm.norm.weight", norm_w),
        ("model.llm.unembed.weight", unembed_w),
        ("model.llm.attn_res.output_query", out_q),
    ]
    hf_rl: list[tuple[str, torch.Tensor]] = [
        ("model.language_model.embed_tokens.weight", embed_w),
        ("model.language_model.embed_tokens.embed_norm.weight", embed_norm_w),
        ("model.language_model.norm.weight", norm_w),
        ("lm_head.weight", unembed_w[:v_unpad].clone()),
        ("model.language_model.final_input.query", out_q),
    ]

    for idx in range(tc.num_hidden_layers):
        local = is_local[idx]
        p_ckpt = f"model.llm.layers.{idx}"
        p_hf = f"model.language_model.layers.{idx}"

        if idx > 0:
            aq = _f32(h) if local else _f32(3, h)
            ckpt.append((f"model.llm.attn_res.attn_queries.{idx - 1}", aq))
            hf_rl.append((f"{p_hf}.attention_input.query", aq))
        mq = _f32(h)
        ckpt.append((f"model.llm.attn_res.mlp_queries.{idx}", mq))
        hf_rl.append((f"{p_hf}.mlp_input.query", mq))

        if local:
            an = _bf16(h)
            ckpt.append((f"{p_ckpt}.attn_norm.weight", an))
            hf_rl.append((f"{p_hf}.input_layernorm.weight", an))
        else:
            for nm in ("q", "k", "v"):
                w_n = _bf16(h)
                ckpt.append((f"{p_ckpt}.{nm}_input_norm.weight", w_n))
                hf_rl.append((f"{p_hf}.{nm}_input_layernorm.weight", w_n))

        mn = _bf16(h)
        ckpt.append((f"{p_ckpt}.mlp_norm.weight", mn))
        hf_rl.append((f"{p_hf}.post_attention_layernorm.weight", mn))

        wq, wr, wg, ws = _bf16(hq * d, h), _bf16(hq * d_rel, h), _bf16(hq * d, h), _bf16(hq, h)
        wk, wv, wo = _bf16(hkv * d, h), _bf16(hkv * d, h), _bf16(h, hq * d)
        qs, rs, rproj = _bf16(hq, d), _bf16(hq, d_rel), _bf16(d_rel, rel_ext)

        ckpt.extend(
            [
                (f"{p_ckpt}.attn.wq_du.weight", wq),
                (f"{p_ckpt}.attn.wr_du.weight", wr),
                (f"{p_ckpt}.attn.gate_attn.weight", wg),
                (f"{p_ckpt}.attn.attn_sink_proj.weight", ws),
                (f"{p_ckpt}.attn.wk_dv.weight", wk),
                (f"{p_ckpt}.attn.wv_dv.weight", wv),
                (f"{p_ckpt}.attn.wo_ud.weight", wo),
                (f"{p_ckpt}.attn.q_l2_clip.scale", qs),
                (f"{p_ckpt}.attn.rel_l2_clip.scale", rs),
                (f"{p_ckpt}.attn.rel_logits_proj.proj", rproj),
            ]
        )
        hf_rl.extend(
            [
                (f"{p_hf}.self_attn.q_proj.linear.weight", wq),
                (f"{p_hf}.self_attn.relative_position_bias.linear.weight", wr),
                (f"{p_hf}.self_attn.o_proj.gate_proj.weight", wg),
                (f"{p_hf}.self_attn.sink_proj.weight", ws),
                (f"{p_hf}.self_attn.k_proj.linear.weight", wk),
                (f"{p_hf}.self_attn.v_proj.linear.weight", wv),
                (f"{p_hf}.self_attn.o_proj.linear.weight", wo),
                (f"{p_hf}.self_attn.q_proj.norm.scale", qs),
                (f"{p_hf}.self_attn.relative_position_bias.norm.scale", rs),
                (f"{p_hf}.self_attn.relative_position_bias.proj", rproj),
            ]
        )

        if local:
            kc, vc = _bf16(hkv * d, 1, 4), _bf16(hkv * d, 1, 4)
            ckpt.extend(
                [
                    (f"{p_ckpt}.attn.k_sconv.weight", kc),
                    (f"{p_ckpt}.attn.v_sconv.weight", vc),
                ]
            )
            hf_rl.extend(
                [
                    (f"{p_hf}.self_attn.k_proj.sconv.conv1d.weight", kc),
                    (f"{p_hf}.self_attn.v_proj.sconv.conv1d.weight", vc),
                ]
            )
        else:
            ksw, kwp = _bf16(4, hkv * d), _bf16(hkv * 4, h)
            vsw, vwp = _bf16(4, hkv * d), _bf16(hkv * 4, h)
            ckpt.extend(
                [
                    (f"{p_ckpt}.attn.k_sconv.static_w", ksw),
                    (f"{p_ckpt}.attn.k_sconv.weight_proj", kwp),
                    (f"{p_ckpt}.attn.v_sconv.static_w", vsw),
                    (f"{p_ckpt}.attn.v_sconv.weight_proj", vwp),
                ]
            )
            hf_rl.extend(
                [
                    (f"{p_hf}.self_attn.k_proj.sconv.static_weight", ksw),
                    (f"{p_hf}.self_attn.k_proj.sconv.weight_proj.weight", kwp),
                    (f"{p_hf}.self_attn.v_proj.sconv.static_weight", vsw),
                    (f"{p_hf}.self_attn.v_proj.sconv.weight_proj.weight", vwp),
                ]
            )

        ac, mc = _bf16(h, 1, 4), _bf16(h, 1, 4)
        ckpt.extend([(f"{p_ckpt}.attn_sconv.weight", ac), (f"{p_ckpt}.mlp_sconv.weight", mc)])
        hf_rl.extend(
            [
                (f"{p_hf}.post_attention_convolution.conv1d.weight", ac),
                (f"{p_hf}.post_mlp_convolution.conv1d.weight", mc),
            ]
        )

        gw, gb = _bf16(e, h), _f32(e)
        ckpt.extend([(f"{p_ckpt}.mlp.gate.weight", gw), (f"{p_ckpt}.mlp.gate.bias", gb)])
        hf_rl.extend(
            [
                (f"{p_hf}.mlp.gate.weight", gw),
                (f"{p_hf}.mlp.gate.e_score_correction_bias", gb),
            ]
        )

        w13_raw = _bf16(e, 2 * inter, h)
        w2_raw = _bf16(e, h, inter)
        if mxfp8_ckpt_format:
            # Make BF16 HF reference EXACTLY match the dequantized MXFP8 values (0-ULP bijection).
            w13_q_deint, w13_s_deint = _quantize_to_mxfp8_pair(w13_raw)
            w2_q, w2_s = _quantize_to_mxfp8_pair(w2_raw)
            w13_bf16_exact = dequant_mxfp8_to_bf16_chunked(w13_q_deint, w13_s_deint)
            w2_bf16_exact = dequant_mxfp8_to_bf16_chunked(w2_q, w2_s)
            # Interleave w13_q and w13_s along dim 1 to match Thinking Machines checkpoint layout.
            w13_q_inter = _interleave_w13(w13_q_deint)
            w13_s_inter = _interleave_w13(w13_s_deint)
            # Intentionally emit scale BEFORE weight on odd layers to test streaming order independence!
            if idx % 2 == 1:
                ckpt.extend(
                    [
                        (f"{p_ckpt}.mlp.experts.w13_weight_scale", w13_s_inter),
                        (f"{p_ckpt}.mlp.experts.w13_weight", w13_q_inter),
                        (f"{p_ckpt}.mlp.experts.w2_weight_scale", w2_s),
                        (f"{p_ckpt}.mlp.experts.w2_weight", w2_q),
                    ]
                )
            else:
                ckpt.extend(
                    [
                        (f"{p_ckpt}.mlp.experts.w13_weight", w13_q_inter),
                        (f"{p_ckpt}.mlp.experts.w13_weight_scale", w13_s_inter),
                        (f"{p_ckpt}.mlp.experts.w2_weight", w2_q),
                        (f"{p_ckpt}.mlp.experts.w2_weight_scale", w2_s),
                    ]
                )
            hf_rl.extend(
                [
                    (f"{p_hf}.mlp.experts.gate_up_proj", w13_bf16_exact),
                    (f"{p_hf}.mlp.experts.down_proj", w2_bf16_exact),
                ]
            )
        else:
            ckpt.extend(
                [
                    (f"{p_ckpt}.mlp.experts.w13_weight", _interleave_w13(w13_raw)),
                    (f"{p_ckpt}.mlp.experts.w2_weight", w2_raw),
                ]
            )
            hf_rl.extend(
                [
                    (f"{p_hf}.mlp.experts.gate_up_proj", w13_raw),
                    (f"{p_hf}.mlp.experts.down_proj", w2_raw),
                ]
            )

    if hf_cfg.vision_config is not None:
        vc = hf_cfg.vision_config
        vh = vc["hidden_size"]
        vi = int(vh * vc["mlp_ratio"])
        vp = vc["native_patch_size"]
        vm = vc["adapter_merge_size"]
        vg = vc["posemb_grid_size"]
        vproj = vc["projection_hidden_dim"]

        pe_w = _bf16(vh, 3 * vp * vp)
        pos_w = _bf16(vg * vg, vh)
        cls_w = _bf16(vh)
        cls_pos_w = _bf16(vh)
        ln_pre_w, ln_pre_b = _bf16(vh), _bf16(vh)
        pi_w, po_w = _bf16(vproj, vm * vm * vh), _bf16(h, vproj)

        ckpt.extend(
            [
                ("model.visual.backbone.embeddings.patch_embedding.weight", pe_w),
                ("model.visual.backbone.embeddings.position_embedding", pos_w),
                ("model.visual.backbone.embeddings.class_embedding", cls_w),
                ("model.visual.backbone.embeddings.cls_position_embedding", cls_pos_w),
                ("model.visual.backbone.ln_pre.weight", ln_pre_w),
                ("model.visual.backbone.ln_pre.bias", ln_pre_b),
                ("model.visual.proj_in.weight", pi_w),
                ("model.visual.proj_out.weight", po_w),
            ]
        )
        hf_rl.extend(
            [
                ("model.vision_tower.embeddings.patch_embedding.weight", pe_w),
                ("model.vision_tower.embeddings.position_embedding", pos_w),
                ("model.vision_tower.embeddings.class_embedding", cls_w),
                ("model.vision_tower.embeddings.cls_position_embedding", cls_pos_w),
                ("model.vision_tower.pre_layernorm.weight", ln_pre_w),
                ("model.vision_tower.pre_layernorm.bias", ln_pre_b),
                ("model.vision_tower.merger.linear_1.weight", pi_w),
                ("model.vision_tower.merger.linear_2.weight", po_w),
            ]
        )
        for v_idx in range(vc["num_hidden_layers"]):
            ln1_w, ln1_b = _bf16(vh), _bf16(vh)
            ln2_w, ln2_b = _bf16(vh), _bf16(vh)
            qw, qb = _bf16(vh, vh), _bf16(vh)
            kw, kb = _bf16(vh, vh), _bf16(vh)
            vw, vb = _bf16(vh, vh), _bf16(vh)
            ow, ob = _bf16(vh, vh), _bf16(vh)
            fc1_w, fc1_b = _bf16(vi, vh), _bf16(vi)
            fc2_w, fc2_b = _bf16(vh, vi), _bf16(vh)
            g1, g2 = _bf16(vh), _bf16(vh)
            pc = f"model.visual.backbone.layers.{v_idx}"
            ph = f"model.vision_tower.layers.{v_idx}"
            ckpt.extend(
                [
                    (f"{pc}.ln_1.weight", ln1_w),
                    (f"{pc}.ln_1.bias", ln1_b),
                    (f"{pc}.ln_2.weight", ln2_w),
                    (f"{pc}.ln_2.bias", ln2_b),
                    (f"{pc}.self_attn.q_proj.weight", qw),
                    (f"{pc}.self_attn.q_proj.bias", qb),
                    (f"{pc}.self_attn.k_proj.weight", kw),
                    (f"{pc}.self_attn.k_proj.bias", kb),
                    (f"{pc}.self_attn.v_proj.weight", vw),
                    (f"{pc}.self_attn.v_proj.bias", vb),
                    (f"{pc}.self_attn.out_proj.weight", ow),
                    (f"{pc}.self_attn.out_proj.bias", ob),
                    (f"{pc}.mlp.c_fc.weight", fc1_w),
                    (f"{pc}.mlp.c_fc.bias", fc1_b),
                    (f"{pc}.mlp.c_proj.weight", fc2_w),
                    (f"{pc}.mlp.c_proj.bias", fc2_b),
                    (f"{pc}.ls_1.gamma", g1),
                    (f"{pc}.ls_2.gamma", g2),
                ]
            )
            hf_rl.extend(
                [
                    (f"{ph}.layernorm_before.weight", ln1_w),
                    (f"{ph}.layernorm_before.bias", ln1_b),
                    (f"{ph}.layernorm_after.weight", ln2_w),
                    (f"{ph}.layernorm_after.bias", ln2_b),
                    (f"{ph}.self_attn.q_proj.weight", qw),
                    (f"{ph}.self_attn.q_proj.bias", qb),
                    (f"{ph}.self_attn.k_proj.weight", kw),
                    (f"{ph}.self_attn.k_proj.bias", kb),
                    (f"{ph}.self_attn.v_proj.weight", vw),
                    (f"{ph}.self_attn.v_proj.bias", vb),
                    (f"{ph}.self_attn.out_proj.weight", ow),
                    (f"{ph}.self_attn.out_proj.bias", ob),
                    (f"{ph}.mlp.fc1.weight", fc1_w),
                    (f"{ph}.mlp.fc1.bias", fc1_b),
                    (f"{ph}.mlp.fc2.weight", fc2_w),
                    (f"{ph}.mlp.fc2.bias", fc2_b),
                    (f"{ph}.lambda_1", g1),
                    (f"{ph}.lambda_2", g2),
                ]
            )

    if include_extra_ignored:
        ckpt.extend(
            [
                ("mtp.layers.0.attn.wq_du.weight", _bf16(hq * d, h)),
                ("mtp.markov_head.weight", _bf16(h, h)),
                (f"model.llm.layers.{tc.num_hidden_layers}.attn_norm.weight", _bf16(h)),
                (f"model.llm.attn_res.attn_queries.{tc.num_hidden_layers - 1}", _f32(h)),
                (f"model.llm.attn_res.mlp_queries.{tc.num_hidden_layers}", _f32(h)),
            ]
        )

    return ckpt, hf_rl


# ---------------------------------------------------------------------------
# CPU Contract & Wiring Tests
# ---------------------------------------------------------------------------


def test_inkling2_plugin_registration_and_default_isolation(monkeypatch) -> None:
    """VLLM_BATCH_INVARIANT=0 is a no-op; =1 registers both Inkling-2 architectures."""
    for invariant_enabled in (False, True):
        registered: dict[str, str] = {}

        class FakeRegistry:
            @staticmethod
            def register_model(arch: str, cls_ref: str) -> None:
                registered[arch] = cls_ref

        fake_vllm = ModuleType("vllm")
        fake_vllm.ModelRegistry = FakeRegistry
        fake_envs = ModuleType("vllm.envs")
        fake_envs.VLLM_BATCH_INVARIANT = invariant_enabled
        fake_vllm.envs = fake_envs
        monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
        monkeypatch.setitem(sys.modules, "vllm.envs", fake_envs)
        monkeypatch.setattr(plugin, "register_training_aligned_rope", lambda: None)
        monkeypatch.setattr(plugin, "install_gemma4_inductor_compatibility", lambda: {})

        plugin.register()

        if not invariant_enabled:
            assert registered == {}
        else:
            for arch in INKLING2_ARCHITECTURES:
                assert arch in registered
                assert registered[arch] == (
                    f"invariant_kernel.integrations.vllm.inkling2.modeling:{arch}"
                )


def test_inkling2_kv_cache_seq_parallel_and_compilation_policy() -> None:
    """Enforce auto->bfloat16, fail closed on non-BF16/seq_parallel, lock mode=3+FULL_AND_PIECEWISE."""
    hf_cfg = _make_synthetic_hf_config()

    cfg_auto = _make_fake_vllm_config(hf_cfg, cache_dtype="auto")
    Inkling2InvariantConfig.verify_and_update_config(cfg_auto)
    assert cfg_auto.cache_config.cache_dtype == "bfloat16"
    assert cfg_auto.additional_config["inkling2_seq_parallel_paths"] is False
    assert "visual.*" in cfg_auto.model_config.sleep_preserve_parameter_names
    for op in INKLING2_SPLITTING_OPS:
        assert op in cfg_auto.compilation_config.splitting_ops

    cfg_empty_split = _make_fake_vllm_config(hf_cfg, cache_dtype="bfloat16", splitting_ops=[])
    Inkling2InvariantConfig.verify_and_update_config(cfg_empty_split)
    assert INKLING2_ATTN_SPLITTING_OP in cfg_empty_split.compilation_config.splitting_ops
    assert INKLING2_SCONV_SPLITTING_OP in cfg_empty_split.compilation_config.splitting_ops
    assert "vllm::unified_kv_cache_update" in cfg_empty_split.compilation_config.splitting_ops

    for bad_dtype in ("fp8", "fp8_e4m3", "float16", "fp8_e5m2"):
        cfg_bad = _make_fake_vllm_config(hf_cfg, cache_dtype=bad_dtype)
        with pytest.raises(ValueError, match="bfloat16"):
            Inkling2InvariantConfig.verify_and_update_config(cfg_bad)

    for sp_key in ("seq_parallel_paths", "inkling2_seq_parallel_paths"):
        cfg_sp = _make_fake_vllm_config(
            hf_cfg, extra_additional_config={sp_key: True}
        )
        with pytest.raises(ValueError, match="seq_parallel_paths"):
            Inkling2InvariantConfig.verify_and_update_config(cfg_sp)

    # Compilation policy contract
    comp_cfg = compilation.inkling2_invariant_compilation_config({})
    assert comp_cfg["mode"] == 3
    assert comp_cfg["backend"] == "inductor"
    assert comp_cfg["cudagraph_mode"] == "FULL_AND_PIECEWISE"
    for op in INKLING2_SPLITTING_OPS:
        assert op in comp_cfg["splitting_ops"]

    with pytest.raises(RuntimeError, match="mode=3"):
        compilation.inkling2_invariant_compilation_config({"mode": 0})
    with pytest.raises(RuntimeError, match="FULL_AND_PIECEWISE"):
        compilation.inkling2_invariant_compilation_config({}, cudagraph_mode="PIECEWISE")


def test_inkling2_v2_sampler_config_and_hygiene() -> None:
    """Verify V2 sampler registration, zero env knobs, acyclicity, and lazy kernel imports."""
    from invariant_kernel.integrations.vllm import sampling_v2

    assert INKLING2_V2_SAMPLER_CONFIG.model_name == "inkling2"
    assert INKLING2_V2_SAMPLER_CONFIG.vocab_size == INKLING2_V2_VOCAB_SIZE == 200_058
    assert INKLING2_V2_SAMPLER_CONFIG.final_logit_softcapping == INKLING2_FINAL_LOGIT_SOFTCAP == 30.0
    assert INKLING2_V2_SAMPLER_CONFIG.head_dtype == "float32"

    register_inkling2_v2_sampler_config()
    assert sampling_v2.get_v2_sampler_config("inkling2") == INKLING2_V2_SAMPLER_CONFIG

    # Policy check (zero env knobs)
    hf_cfg = _make_synthetic_hf_config()
    assert inkling2_fp8_policy(_make_fake_vllm_config(hf_cfg, fp8_w8a8=False)) == (False, True)
    assert inkling2_fp8_policy(
        _make_fake_vllm_config(hf_cfg, fp8_w8a8=True, fp8_use_ue8m0=True)
    ) == (True, True)
    hf_mxfp8 = _make_synthetic_hf_config()
    hf_mxfp8.quantization_config = {"quant_method": "fp8", "weight_block_size": [1, 32]}
    assert inkling2_fp8_policy(_make_fake_vllm_config(hf_mxfp8, fp8_w8a8=None)) == (True, True)

    # AST hygiene across every file in integrations/vllm/inkling2/
    for py_file in sorted(INKLING2_VLLM_DIR.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                if node.value.id == "os" and node.attr in ("environ", "getenv"):
                    pytest.fail(f"Forbidden env access os.{node.attr} in {py_file.name}")
            if isinstance(node, ast.ImportFrom) and node.module:
                if "integrations.veomni" in node.module or "integrations.verl" in node.module:
                    pytest.fail(f"Acyclicity violation importing {node.module} in {py_file.name}")
        # Top-level imports must never eagerly import kernels.inkling2.
        for stmt in tree.body:
            if isinstance(stmt, ast.ImportFrom) and stmt.module:
                if "kernels.inkling2" in stmt.module:
                    pytest.fail(
                        f"Eager top-level import of {stmt.module} in {py_file.name}; keep lazy"
                    )


def test_inkling2_comm_canonical_bf16_binary_tree_and_fail_closed() -> None:
    """Verify exact 8-leaf BF16 binary-tree order and fail-closed SymmP2P guards."""
    gen = torch.Generator(device="cpu").manual_seed(7)
    leaves = (torch.randn((8, 4, 16), generator=gen, dtype=torch.float32) * 3.0).to(
        torch.bfloat16
    )
    expected = (
        ((leaves[0] + leaves[1]).bfloat16() + (leaves[2] + leaves[3]).bfloat16()).bfloat16()
        + ((leaves[4] + leaves[5]).bfloat16() + (leaves[6] + leaves[7]).bfloat16()).bfloat16()
    ).bfloat16()
    actual = canonical_bf16_binary_tree_reduce_local(leaves)
    assert torch.equal(actual, expected)

    # TP=1 and empty tensors are no-ops; CPU tensors with TP>1 fail closed.
    x = leaves[0]
    assert model_tp_all_reduce_symm(x, tp_size=1, model_label="Inkling-2") is x
    assert model_ep_all_reduce_symm(x, ep_size=1, model_label="Inkling-2") is x
    with pytest.raises(RuntimeError, match="CUDA tensor"):
        model_tp_all_reduce_symm(x, tp_size=8, model_label="Inkling-2")
    with pytest.raises(RuntimeError, match="tp_size"):
        model_tp_all_reduce_symm(x, tp_size=3, model_label="Inkling-2")


def test_inkling2_layer_types_vocab_and_contract_validation(monkeypatch) -> None:
    """Verify 48L/6L schedules, HF vs vLLM vocab resolution, and fail-closed contract checks."""
    # 48L Inkling-2-Small schedule: 40 local + 8 full {5, 11, 17, 23, 29, 35, 41, 47}
    prod_cfg = SimpleNamespace(
        num_hidden_layers=48,
        local_layer_ids=[i for i in range(48) if i % 6 != 5],
        n_layers_per_attn_res_block=6,
    )
    flags, local_ids, full_ids = resolve_inkling2_layer_types(prod_cfg)
    assert len(flags) == 48
    assert len(local_ids) == 40
    assert full_ids == [5, 11, 17, 23, 29, 35, 41, 47]

    # HF layer_types format
    hf_lt = _make_synthetic_hf_config(num_hidden_layers=6, block_size=3, use_layer_types=True)
    _, loc_lt, full_lt = resolve_inkling2_layer_types(hf_lt.text_config)
    assert loc_lt == [0, 1, 3, 4]
    assert full_lt == [2, 5]

    # Anti-regression (SM100 P1-C): explicit non-empty HF layer_types must take priority
    # over conflicting local_layer_ids (e.g. tierA_mxfp8 built with --attn-res-block-size 3),
    # while an empty layer_types=[] still falls back to local_layer_ids.
    conflict_cfg = SimpleNamespace(
        num_hidden_layers=6,
        local_layer_ids=[0, 1, 3, 4],
        layer_types=[
            "hybrid_sliding",
            "hybrid_sliding",
            "hybrid_sliding",
            "hybrid_sliding",
            "hybrid_sliding",
            "hybrid",
        ],
    )
    _, loc_conf, full_conf = resolve_inkling2_layer_types(conflict_cfg)
    assert loc_conf == [0, 1, 2, 3, 4]
    assert full_conf == [5]

    empty_lt_cfg = SimpleNamespace(
        num_hidden_layers=6,
        local_layer_ids=[0, 1, 3, 4],
        layer_types=[],
    )
    _, loc_empty, full_empty = resolve_inkling2_layer_types(empty_lt_cfg)
    assert loc_empty == [0, 1, 3, 4]
    assert full_empty == [2, 5]

    # HF vs vLLM vocab resolution
    assert resolve_inkling2_vocab_sizes(
        SimpleNamespace(vocab_size=201024, unpadded_vocab_size=200058)
    ) == (201024, 200058)
    assert resolve_inkling2_vocab_sizes(
        SimpleNamespace(padded_vocab_size=201024, vocab_size=200058, unpadded_vocab_size=200058)
    ) == (201024, 200058)

    # Contract fail-closed checks
    hf_cfg = _make_synthetic_hf_config()
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "0")
    with pytest.raises(RuntimeError, match="VLLM_BATCH_INVARIANT"):
        validate_inkling2_contract(_make_fake_vllm_config(hf_cfg))

    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    valid_cfg = _make_fake_vllm_config(
        hf_cfg, splitting_ops=list(INKLING2_SPLITTING_OPS)
    )
    validate_inkling2_contract(valid_cfg)

    with pytest.raises(ValueError, match="speculative"):
        validate_inkling2_contract(
            _make_fake_vllm_config(
                hf_cfg, speculative_config=object(), splitting_ops=list(INKLING2_SPLITTING_OPS)
            )
        )
    with pytest.raises(ValueError, match="LoRA"):
        validate_inkling2_contract(
            _make_fake_vllm_config(
                hf_cfg, lora_config=object(), splitting_ops=list(INKLING2_SPLITTING_OPS)
            )
        )
    with pytest.raises(ValueError, match="pipeline"):
        validate_inkling2_contract(
            _make_fake_vllm_config(
                hf_cfg, pp_size=2, splitting_ops=list(INKLING2_SPLITTING_OPS)
            )
        )
    with pytest.raises(ValueError, match="FULL_AND_PIECEWISE"):
        validate_inkling2_contract(
            _make_fake_vllm_config(
                hf_cfg, cudagraph_mode="PIECEWISE", splitting_ops=list(INKLING2_SPLITTING_OPS)
            )
        )


def test_inkling2_mxfp8_dequant_and_fixed_address_rl_update() -> None:
    """Verify bit-exact all-256 UE8M0 dequant, MXFP8 streaming, and fixed-address RL refit."""
    from invariant_kernel.integrations.vllm.inkling2.moe import (
        Inkling2InvariantExperts,
        deinterleave_w13_gate_up,
        dequant_mxfp8_to_bf16_chunked,
    )

    # Verify all 256 UE8M0 scale codes (e=0 -> 2^-127, 1..254 -> 2^(e-127), 255 -> NaN).
    scales = torch.arange(256, dtype=torch.uint8).view(1, 256)
    ones_fp8 = torch.ones((1, 256 * 32), dtype=torch.float8_e4m3fn)
    deq = dequant_mxfp8_to_bf16_chunked(ones_fp8, scales).view(256, 32)[:, 0]
    assert deq[0].to(torch.float32).item() == pytest.approx(2.0**-127, rel=0.0, abs=0.0)
    assert deq[127].to(torch.float32).item() == 1.0
    assert deq[128].to(torch.float32).item() == 2.0
    assert torch.isnan(deq[255])

    # Verify de-interleave round-trip
    gate = torch.arange(128, dtype=torch.bfloat16).view(1, 4, 32)
    up = (torch.arange(128, dtype=torch.bfloat16) + 1000).view(1, 4, 32)
    canon = torch.cat((gate, up), dim=1)
    inter = _interleave_w13(canon)
    assert torch.equal(deinterleave_w13_gate_up(inter, dim=1), canon)

    # Verify streaming MXFP8 load == HF BF16 load, and RL update_weights preserves data_ptr!
    gen = torch.Generator(device="cpu").manual_seed(99)
    w13_raw = (torch.randn((4, 256, 128), generator=gen) * 0.05).to(torch.bfloat16)
    w2_raw = (torch.randn((4, 128, 128), generator=gen) * 0.05).to(torch.bfloat16)
    w13_q, w13_s = _quantize_to_mxfp8_pair(w13_raw)
    w2_q, w2_s = _quantize_to_mxfp8_pair(w2_raw)
    w13_exact = dequant_mxfp8_to_bf16_chunked(w13_q, w13_s)
    w2_exact = dequant_mxfp8_to_bf16_chunked(w2_q, w2_s)

    exp_mxfp8 = Inkling2InvariantExperts(
        num_experts=4, hidden_size=128, intermediate_size=128, fp8_w8a8=True, ep_rank=1, ep_size=2
    )
    exp_bf16_rl = Inkling2InvariantExperts(
        num_experts=4, hidden_size=128, intermediate_size=128, fp8_w8a8=True, ep_rank=1, ep_size=2
    )
    orig_ptrs = (
        exp_mxfp8._w13_fp8.data_ptr(),
        exp_mxfp8._w13_scale.data_ptr(),
        exp_mxfp8._w2_fp8.data_ptr(),
        exp_mxfp8._w2_scale.data_ptr(),
    )

    # Stream scale before weight for w13, weight before scale for w2
    exp_mxfp8.load_weights(
        [
            ("w13_weight_scale", _interleave_w13(w13_s)),
            ("w13_weight", _interleave_w13(w13_q)),
            ("w2_weight", w2_q),
            ("w2_weight_scale", w2_s),
        ]
    )
    exp_bf16_rl.load_weights([("gate_up_proj", w13_exact), ("down_proj", w2_exact)])

    assert torch.equal(exp_mxfp8._w13_fp8, exp_bf16_rl._w13_fp8)
    assert torch.equal(exp_mxfp8._w13_scale, exp_bf16_rl._w13_scale)
    assert torch.equal(exp_mxfp8._w2_fp8, exp_bf16_rl._w2_fp8)
    assert torch.equal(exp_mxfp8._w2_scale, exp_bf16_rl._w2_scale)

    # RL BF16 update_weights re-quantizes IN PLACE at exact same fixed CUDA-Graph addresses!
    w13_new = (torch.randn((4, 256, 128), generator=gen) * 0.08).to(torch.bfloat16)
    w2_new = (torch.randn((4, 128, 128), generator=gen) * 0.08).to(torch.bfloat16)
    exp_mxfp8.load_weights([("gate_up_proj", w13_new), ("down_proj", w2_new)])
    new_ptrs = (
        exp_mxfp8._w13_fp8.data_ptr(),
        exp_mxfp8._w13_scale.data_ptr(),
        exp_mxfp8._w2_fp8.data_ptr(),
        exp_mxfp8._w2_scale.data_ptr(),
    )
    assert new_ptrs == orig_ptrs


def test_inkling2_attention_conv_state_specs_and_tp8_qkvr_alignment() -> None:
    """Verify production TP=8 ConvState D_packed=16384, qkvr 8-alignment pad, and KV specs."""
    from vllm.v1 import kv_cache_interface as vllm_kvi
    from vllm.v1.attention.backend import AttentionCGSupport

    FullAttentionSpec = getattr(vllm_kvi, "FullAttentionSpec", None)
    SlidingWindowSpec = getattr(vllm_kvi, "SlidingWindowSpec", None)

    from invariant_kernel.integrations.vllm.inkling2.attention import (
        Inkling2InvariantAttention,
        Inkling2InvariantAttentionBackend,
        Inkling2InvariantConvState,
        Inkling2InvariantMetadataBuilder,
        Inkling2InvariantSconvBackend,
        Inkling2InvariantSconvMetadataBuilder,
    )

    assert Inkling2InvariantAttentionBackend.supports_batch_invariance() is True
    assert Inkling2InvariantAttentionBackend.supports_mm_prefix() is True
    assert Inkling2InvariantMetadataBuilder._cudagraph_support == AttentionCGSupport.ALWAYS
    assert Inkling2InvariantSconvBackend.supports_batch_invariance() is True
    assert Inkling2InvariantSconvMetadataBuilder._cudagraph_support == AttentionCGSupport.ALWAYS

    # Production Inkling-2-Small geometry at TP=8 (48Q/8KV -> 6Q/1KV, H=4608, D=128)
    prod_text = SimpleNamespace(
        hidden_size=4608,
        num_attention_heads=48,
        num_key_value_heads=8,
        head_dim=128,
        swa_num_attention_heads=48,
        swa_num_key_value_heads=8,
        swa_head_dim=128,
        d_rel=16,
        rel_extent=1024,
        sliding_window_size=1024,
        sconv_kernel_size=4,
        rms_norm_eps=1e-6,
        qk_l2_clip_threshold=22.627416997969522,
        rel_l2_clip_threshold=8.0,
    )
    vcfg = SimpleNamespace(
        cache_config=SimpleNamespace(block_size=64, cache_dtype="bfloat16"),
        compilation_config=SimpleNamespace(static_forward_context={}),
    )

    conv_state = Inkling2InvariantConvState(
        num_kv_heads=8,
        head_dim=128,
        hidden_size=4608,
        kernel_size=4,
        tp_size=8,
        vllm_config=vcfg,
        prefix="model.layers.0.conv_state",
        replicate_hidden=True,
    )
    assert conv_state.num_kv_heads == 1
    assert conv_state.head_size == 16384  # next_pow2(2*128 + 2*4608 = 9472)
    assert conv_state.stream_ranges == (
        (0, 128),
        (128, 128),
        (256, 4608),
        (4864, 4608),
    )

    attn_local = Inkling2InvariantAttention(
        prod_text,
        vcfg,
        layer_idx=0,
        is_local=True,
        conv_state=conv_state,
        tp_rank=3,
        tp_size=8,
        prefix="model.layers.0.attn",
    )
    # At TP=8: q_side = 768 + 96 + 768 + 6 = 1638 -> q_pad = 2 -> q_side_padded = 1640, total = 1896
    assert attn_local._q_pad == 2
    assert attn_local._q_side_padded == 1640
    assert attn_local._qkvr_total_rows == 1896
    assert attn_local._q_side_padded % 8 == 0
    assert attn_local._qkvr_total_rows % 8 == 0
    assert attn_local.region_size == 256

    if SlidingWindowSpec is not None:
        spec_local = attn_local.get_kv_cache_spec(vcfg)
        assert isinstance(spec_local, SlidingWindowSpec)
        assert spec_local.sliding_window == 1024
        assert spec_local.dtype is torch.bfloat16
        spec_conv = conv_state.get_kv_cache_spec(vcfg)
        assert isinstance(spec_conv, SlidingWindowSpec)
        assert spec_conv.head_size == 16384
        assert spec_conv.head_size_v == 0
    else:
        cfg_local = attn_local.get_kv_cache_config(vcfg)
        assert cfg_local.spec.dtype is torch.bfloat16
        assert cfg_local.spec.head_size == 128
        assert cfg_local.spec.num_kv_heads == 1
        cfg_conv = conv_state.get_kv_cache_config(vcfg)
        assert cfg_conv.spec.dtype is torch.bfloat16
        assert cfg_conv.spec.head_size == 16384
        assert cfg_conv.spec.head_size_v == 0

    conv_full = Inkling2InvariantConvState(
        num_kv_heads=8,
        head_dim=128,
        hidden_size=4608,
        kernel_size=4,
        tp_size=8,
        vllm_config=vcfg,
        prefix="model.layers.5.conv_state",
        replicate_hidden=True,
    )
    attn_full = Inkling2InvariantAttention(
        prod_text,
        vcfg,
        layer_idx=5,
        is_local=False,
        conv_state=conv_full,
        tp_rank=3,
        tp_size=8,
        prefix="model.layers.5.attn",
    )
    assert attn_full.region_size == 512
    assert attn_full.k_sconv.dynamic is True
    assert attn_full.v_sconv.dynamic is True
    if FullAttentionSpec is not None:
        spec_full = attn_full.get_kv_cache_spec(vcfg)
        assert isinstance(spec_full, FullAttentionSpec)
        assert spec_full.dtype is torch.bfloat16
    else:
        cfg_full = attn_full.get_kv_cache_config(vcfg)
        assert cfg_full.spec.dtype is torch.bfloat16
        assert cfg_full.spec.head_size == 128
        assert cfg_full.spec.num_kv_heads == 1


def test_inkling2_vision_and_embed_norm_bypass(monkeypatch) -> None:
    """Verify frozen ViT, direct pixel norm, HF vs ckpt loading, and embed_norm before scatter."""
    from invariant_kernel.integrations.vllm.inkling2.modeling import (
        Inkling2ForConditionalGeneration,
    )
    from invariant_kernel.integrations.vllm.inkling2.vision import (
        Inkling2InvariantImageProcessor,
    )

    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")

    # Trap 1: direct bf16((v - 127.5) / 127.5) == bf16(2 * (v / 255) - 1) across 0..255
    vals = torch.arange(256, dtype=torch.float32)
    lhs = ((vals - 127.5) / 127.5).to(torch.bfloat16)
    rhs = (2.0 * (vals / 255.0) - 1.0).to(torch.bfloat16)
    assert torch.equal(lhs, rhs)

    # Image processor 40px padding with -1 sentinel
    img = Image.fromarray(np.full((50, 70, 3), 128, dtype=np.uint8))
    proc = Inkling2InvariantImageProcessor(cell_size=40)
    feat = proc.preprocess([img])
    assert tuple(feat["vision_grid_thw"].tolist()) == ([1, 2, 2],)
    assert tuple(feat["vision_pixels"].shape) == (4, 40, 40, 3)
    assert feat["vision_pixels"].dtype is torch.bfloat16
    assert (feat["vision_pixels"] == -1).any()

    # Model embed_input_ids must run embed_norm BEFORE vision scatter (vision bypasses embed_norm)
    from vllm.config import set_current_vllm_config

    hf_cfg = _make_synthetic_hf_config(num_hidden_layers=2, block_size=2, with_vision=True)
    vcfg = _make_fake_vllm_config(hf_cfg, enforce_eager=True)
    with set_current_vllm_config(vcfg):
        model = Inkling2ForConditionalGeneration(vllm_config=vcfg)
    ckpt_w, hf_w = _build_synthetic_weights(hf_cfg, mxfp8_ckpt_format=True)
    model.load_weights(ckpt_w)
    model.process_weights_after_loading()

    assert model.visual is not None
    assert all(not p.requires_grad for p in model.visual.parameters())

    # Encode a 2x2 cell image (cell side = patch_size*merge_size = 4*2 = 8)
    px = torch.randint(0, 256, (4, 8, 8, 3), dtype=torch.int64).to(torch.bfloat16)
    grid = torch.tensor([[1, 2, 2]], dtype=torch.int64)
    mm_embeds = model.embed_multimodal(vision_pixels=px, vision_grid_thw=grid)
    assert len(mm_embeds) == 1
    assert tuple(mm_embeds[0].shape) == (4, hf_cfg.text_config.hidden_size)
    assert mm_embeds[0].dtype is torch.bfloat16

    # Scatter vision embeds into token positions 2..6 -> exact bit-identity (no embed_norm applied!)
    input_ids = torch.tensor([1, 2, 200, 200, 200, 200, 3], dtype=torch.int64)
    is_mm = torch.tensor([False, False, True, True, True, True, False], dtype=torch.bool)
    merged = model.embed_input_ids(input_ids, mm_embeds, is_multimodal=is_mm)
    assert torch.equal(merged[2:6], mm_embeds[0])

    # Verify HF vision_tower keys produce bit-identical ViT output to checkpoint visual keys
    vcfg2 = _make_fake_vllm_config(hf_cfg, enforce_eager=True)
    with set_current_vllm_config(vcfg2):
        model2 = Inkling2ForConditionalGeneration(vllm_config=vcfg2)
    model2.load_weights(hf_w)
    mm_embeds2 = model2.embed_multimodal(vision_pixels=px, vision_grid_thw=grid)
    assert torch.equal(mm_embeds[0], mm_embeds2[0])


@pytest.mark.parametrize("fp8_w8a8", [False, True])
def test_inkling2_e2e_cpu_forward_mxfp8_vs_hf_and_sleep_wake(
    monkeypatch, fp8_w8a8: bool
) -> None:
    """End-to-end 6L Tier-A forward: MXFP8 ckpt == HF RL weights, FP32 softcap-30 logits, sleep/wake ViT."""
    from invariant_kernel.integrations.vllm.inkling2.attention import (
        Inkling2InvariantAttentionMetadata,
        Inkling2InvariantSconvMetadata,
    )
    from invariant_kernel.integrations.vllm.inkling2.modeling import (
        Inkling2ForCausalLM,
        Inkling2ForConditionalGeneration,
    )

    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")

    hf_cfg = _make_synthetic_hf_config(
        num_hidden_layers=6,
        block_size=3,
        hidden_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        n_routed_experts=4,
        num_experts_per_tok=2,
        intermediate_size=128,
        vocab_size=256,
        unpadded_vocab_size=250,
        with_vision=True,
    )
    ckpt_w, hf_w = _build_synthetic_weights(
        hf_cfg, mxfp8_ckpt_format=True, include_extra_ignored=True
    )

    from vllm.config import set_current_vllm_config

    vcfg_ckpt = _make_fake_vllm_config(hf_cfg, fp8_w8a8=fp8_w8a8, enforce_eager=True)
    vcfg_hf = _make_fake_vllm_config(hf_cfg, fp8_w8a8=fp8_w8a8, enforce_eager=True)
    with set_current_vllm_config(vcfg_ckpt):
        model_ckpt = Inkling2ForConditionalGeneration(vllm_config=vcfg_ckpt)
    with set_current_vllm_config(vcfg_hf):
        model_hf = Inkling2ForConditionalGeneration(vllm_config=vcfg_hf)

    assert model_ckpt.model.seq_parallel_paths is False

    loaded_ckpt = model_ckpt.load_weights(ckpt_w)
    model_ckpt.process_weights_after_loading()
    assert not any(k.startswith("mtp.") for k in loaded_ckpt)

    model_hf.load_weights(hf_w)
    model_hf.process_weights_after_loading()

    # Bind paged BF16 KV caches + conv caches for a 5-token sequence and run forward!
    seq_len = 5
    page_size = 16
    num_blocks = 2
    input_ids = torch.tensor([1, 7, 13, 42, 99], dtype=torch.int64)
    positions = torch.arange(seq_len, dtype=torch.int64)

    def _run_model(m: Inkling2ForConditionalGeneration) -> tuple[torch.Tensor, torch.Tensor]:
        attn_md_map: dict[str, Any] = {}
        for layer in m.model.layers:
            kv = torch.zeros(
                (2, num_blocks, page_size, layer.attn.num_kv_heads, layer.attn.head_dim),
                dtype=torch.bfloat16,
            )
            layer.attn.bind_kv_cache(kv)
            conv_c = torch.zeros(
                (num_blocks, layer.conv_state.num_kv_heads, 4, layer.conv_state.head_size),
                dtype=torch.bfloat16,
            )
            layer.conv_state.bind_kv_cache(conv_c)
            attn_md_map[layer.attn.layer_name] = Inkling2InvariantAttentionMetadata(
                num_actual_tokens=seq_len,
                num_reqs=1,
                max_query_len=seq_len,
                max_seq_len=seq_len,
                block_table=torch.tensor([[0, 1]], dtype=torch.int32),
                seq_lens=torch.tensor([seq_len], dtype=torch.int32),
                query_start_loc=torch.tensor([0, seq_len], dtype=torch.int32),
                slot_mapping=torch.arange(seq_len, dtype=torch.int64),
            )
            attn_md_map[layer.conv_state.layer_name] = Inkling2InvariantSconvMetadata(
                block_table=torch.tensor([[0, 1]], dtype=torch.int32),
                slot_mapping=torch.arange(seq_len, dtype=torch.int64),
                seq_idx=torch.zeros(seq_len, dtype=torch.int32),
                query_start=torch.zeros(seq_len, dtype=torch.int32),
            )

        fake_ctx = SimpleNamespace(attn_metadata=attn_md_map)
        import invariant_kernel.integrations.vllm.inkling2.attention as attn_mod

        monkeypatch.setattr(attn_mod, "get_forward_context", lambda: fake_ctx)
        hidden = m(input_ids, positions)
        logits = m.compute_logits(hidden)
        return hidden, logits

    hidden_ckpt, logits_ckpt = _run_model(model_ckpt)
    hidden_hf, logits_hf = _run_model(model_hf)

    assert tuple(hidden_ckpt.shape) == (seq_len, 128)
    assert hidden_ckpt.dtype is torch.bfloat16
    assert tuple(logits_ckpt.shape) == (seq_len, 250)  # unpadded_vocab_size!
    assert logits_ckpt.dtype is torch.float32  # FP32 head!
    assert torch.isfinite(logits_ckpt).all()
    assert float(logits_ckpt.abs().max().item()) <= 30.0
    assert torch.equal(hidden_ckpt, hidden_hf)
    assert torch.equal(logits_ckpt, logits_hf)

    # Sleep(level=2) / wake_up() must preserve ALL frozen ViT weights bit-identically in place!
    assert model_ckpt.visual is not None
    vit_snapshot = {
        k: (p.detach().clone(), p.data_ptr())
        for k, p in model_ckpt.visual.named_parameters()
    }
    model_ckpt.on_before_sleep(level=2)
    # Simulate CuMemAllocator(tag="weights") zeroing/discarding GPU weights on level-2 sleep.
    with torch.no_grad():
        for p in model_ckpt.visual.parameters():
            p.zero_()
    model_ckpt.on_after_wake_up(tags=["weights"])
    for k, p in model_ckpt.visual.named_parameters():
        orig_tensor, orig_ptr = vit_snapshot[k]
        assert p.data_ptr() == orig_ptr
        assert torch.equal(p, orig_tensor)

    # Also test text-only Inkling2ForCausalLM construction and weight loading (skips visual.*)
    text_hf = _make_synthetic_hf_config(num_hidden_layers=2, block_size=2, with_vision=False)
    vcfg_causal = _make_fake_vllm_config(text_hf, fp8_w8a8=fp8_w8a8, enforce_eager=True)
    with set_current_vllm_config(vcfg_causal):
        causal_model = Inkling2ForCausalLM(vllm_config=vcfg_causal)
    assert causal_model.visual is None
    t_ckpt, _ = _build_synthetic_weights(text_hf, mxfp8_ckpt_format=True)
    causal_model.load_weights(t_ckpt)
    causal_model.process_weights_after_loading()


def test_inkling2_install_vllm_config_hooks(monkeypatch) -> None:
    """Verify install_inkling2_vllm_config wires MODELS_CONFIG_MAP, CG guard, sampler, & sleep/wake."""
    from invariant_kernel.integrations.vllm import sampling_v2
    from invariant_kernel.integrations.vllm.inkling2 import config as cfg_mod

    monkeypatch.setattr(cfg_mod, "_CONFIG_INSTALLED", False)
    ok = install_inkling2_vllm_config()
    assert ok is True
    assert sampling_v2.get_v2_sampler_config("inkling2") == INKLING2_V2_SAMPLER_CONFIG

    from vllm.model_executor.models import config as models_config

    for arch in INKLING2_ARCHITECTURES:
        assert arch in models_config.MODELS_CONFIG_MAP
        assert issubclass(models_config.MODELS_CONFIG_MAP[arch], Inkling2InvariantConfig)


def test_inkling2_vllm_integrations_own_zero_triton_kernels_or_dead_oracles() -> None:
    """Anti-regression for P0-5, P1-2, P2-1, P2-2: all kernels & MXFP8 helpers live in kernels/."""
    for py_file in sorted(INKLING2_VLLM_DIR.glob("*.py")):
        src = py_file.read_text(encoding="utf-8")
        assert "@triton.jit" not in src, f"{py_file.name} must not define Triton kernels (ownership rule)"
        assert "_cpu_inkling2_" not in src, f"{py_file.name} retains dead duplicated CPU oracle"
        assert "_cpu_attn_res_stacked" not in src, f"{py_file.name} retains dead AttnRes oracle"
        assert "_cpu_sconv_paged" not in src, f"{py_file.name} retains dead sconv oracle"
        assert "_cpu_paged_attention" not in src, f"{py_file.name} retains dead paged attention oracle"

    modeling_src = (INKLING2_VLLM_DIR / "modeling.py").read_text(encoding="utf-8")
    assert "apply_sm100_fp32_softcap" in modeling_src
    attn_src = (INKLING2_VLLM_DIR / "attention.py").read_text(encoding="utf-8")
    assert "write_kv_cache_paged_inkling2" in attn_src
    assert "fill_sconv_seq_metadata_inkling2" in attn_src
    assert "inkling2_bf16_linear" in attn_src
    moe_src = (INKLING2_VLLM_DIR / "moe.py").read_text(encoding="utf-8")
    assert "from invariant_kernel.kernels.inkling2.moe import" in moe_src


def test_bench_vllm_standalone_inkling2_skip_tokenizer_init_and_auto_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify --skip-tokenizer-init, empty-tiktoken auto-fallback, and TokensPrompt flow."""
    import json
    import sys

    from tools import bench_vllm_standalone as bench

    # 1. Local Inkling-2 checkpoint with empty tiktoken/ and no tokenizer.json (tierB_6l_mxfp8 layout)
    #    must auto-enable skip_tokenizer_init=True + tokenizer_mode="hf" on both native and invariant arms.
    tierb_dir = tmp_path / "tierB_6l_mxfp8"
    (tierb_dir / "tiktoken").mkdir(parents=True)
    (tierb_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "inkling2",
                "architectures": ["Inkling2ForConditionalGeneration"],
                "text_config": {"vocab_size": 200064, "unpadded_vocab_size": 200058},
            }
        ),
        encoding="utf-8",
    )
    (tierb_dir / "tokenizer_config.json").write_text("{}", encoding="utf-8")

    parser = bench.build_parser()
    for arm in ("native", "invariant", "invariant_fp8"):
        args = parser.parse_args(
            [
                "--model",
                str(tierb_dir),
                "--model-profile",
                "inkling2",
                "--arm",
                arm,
                "--tp",
                "8",
                "--dry-run",
            ]
        )
        plan = bench.build_engine_config(args)
        assert plan["engine_kwargs"]["skip_tokenizer_init"] is True
        assert plan["engine_kwargs"]["tokenizer_mode"] == "hf"
        assert plan["engine_kwargs"]["enable_expert_parallel"] is True
        assert plan["engine_kwargs"]["kv_cache_dtype"] == "bfloat16"

    # 2. Local Inkling-2 checkpoint WITH a non-empty tiktoken vocab file does NOT auto-skip
    #    unless --skip-tokenizer-init is explicitly requested.
    full_tok_dir = tmp_path / "inkling2_with_tok"
    (full_tok_dir / "tiktoken").mkdir(parents=True)
    (full_tok_dir / "tiktoken" / "inkling2.tiktoken").write_bytes(b"YQ== 0\n")

    plan_with_tok = bench.build_engine_config(
        parser.parse_args(
            ["--model", str(full_tok_dir), "--model-profile", "inkling2", "--dry-run"]
        )
    )
    assert "skip_tokenizer_init" not in plan_with_tok["engine_kwargs"]
    assert "tokenizer_mode" not in plan_with_tok["engine_kwargs"]

    plan_explicit = bench.build_engine_config(
        parser.parse_args(
            [
                "--model",
                str(full_tok_dir),
                "--model-profile",
                "inkling2",
                "--skip-tokenizer-init",
                "--dry-run",
            ]
        )
    )
    assert plan_explicit["engine_kwargs"]["skip_tokenizer_init"] is True
    assert plan_explicit["engine_kwargs"]["tokenizer_mode"] == "hf"

    # 3. Non-inkling2 profile with explicit --skip-tokenizer-init sets skip_tokenizer_init=True
    #    without forcing tokenizer_mode="hf".
    qwen_explicit = bench.build_engine_config(
        parser.parse_args(
            ["--model-profile", "qwen35", "--skip-tokenizer-init", "--dry-run"]
        )
    )
    assert qwen_explicit["engine_kwargs"]["skip_tokenizer_init"] is True
    assert "tokenizer_mode" not in qwen_explicit["engine_kwargs"]

    # 4. End-to-end mocked benchmark run with get_tokenizer() raising ValueError (matching
    #    real vLLM 0.35 when skip_tokenizer_init=True) exercises B=1 vs B=N 0-ULP + steady + ragged.
    seen_llm_kwargs: list[dict[str, object]] = []
    seen_prompt_lengths: list[list[int]] = []

    class _FakeNoTokLLM:
        def __init__(self, **kwargs: object) -> None:
            seen_llm_kwargs.append(dict(kwargs))

        def get_tokenizer(self) -> object:
            raise ValueError("Tokenizer not available when `skip_tokenizer_init=True`")

        def reset_prefix_cache(self) -> None:
            return None

        def generate(self, prompts: list[dict[str, list[int]]], sampling_params: object) -> list[object]:
            del sampling_params
            lengths = []
            outs = []
            for p in prompts:
                assert isinstance(p, dict) and "prompt_token_ids" in p
                tids_in = p["prompt_token_ids"]
                assert all(128 <= tid <= 30000 for tid in tids_in)
                lengths.append(len(tids_in))
                tids_out = [501, 502]
                lps = [
                    {501: SimpleNamespace(logprob=-0.5)},
                    {502: SimpleNamespace(logprob=-0.25)},
                ]
                outs.append(
                    SimpleNamespace(outputs=[SimpleNamespace(token_ids=tids_out, logprobs=lps)])
                )
            seen_prompt_lengths.append(lengths)
            return outs

    class _FakeSamplingParams:
        def __init__(self, **kwargs: object) -> None:
            self.kwargs = kwargs

    monkeypatch.setitem(
        sys.modules,
        "vllm",
        SimpleNamespace(LLM=_FakeNoTokLLM, SamplingParams=_FakeSamplingParams),
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)

    run_args = parser.parse_args(
        [
            "--model",
            str(tierb_dir),
            "--model-profile",
            "inkling2",
            "--arm",
            "invariant_fp8",
            "--tp",
            "8",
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
            str(tmp_path / "no_cache"),
        ]
    )
    report = bench._run_single_arm_single_case(run_args)
    assert report["status"] == "ok"
    assert report["zero_ulp_parity"]["passed"] is True
    assert len(seen_llm_kwargs) == 1
    assert seen_llm_kwargs[0]["skip_tokenizer_init"] is True
    assert seen_llm_kwargs[0]["tokenizer_mode"] == "hf"
    assert seen_llm_kwargs[0]["additional_config"] == {"inkling2_fp8_w8a8": True}
    # Expected generate() calls: B=4 parity, 2x B=1 parity, B=4 steady, B=4 ragged.
    assert seen_prompt_lengths[0] == [64, 64, 64, 64]
    assert seen_prompt_lengths[1] == [64]
    assert seen_prompt_lengths[2] == [64]
    assert seen_prompt_lengths[3] == [64, 64, 64, 64]
    assert seen_prompt_lengths[4] == bench.build_ragged_prompt_lengths(4, 64)

    # 5. Subprocess forwarding preserves --skip-tokenizer-init under --suite quick / --arm both.
    captured_cmds: list[list[str]] = []

    def _fake_subprocess_run(cmd: list[str], **kwargs: object) -> object:
        del kwargs
        captured_cmds.append(list(cmd))
        out_path = Path(cmd[cmd.index("--json") + 1])
        out_path.write_text(
            json.dumps(
                {
                    "schema_version": bench.SCHEMA_VERSION,
                    "status": "ok",
                    "arm": "invariant_fp8",
                    "steady_state": {"median_s": 1.0, "gen_tok_per_s": 1000.0},
                    "ragged_mixed": {"median_s": 1.0, "gen_tok_per_s": 900.0},
                    "zero_ulp_parity": {"passed": True},
                }
            ),
            encoding="utf-8",
        )
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(bench.subprocess, "run", _fake_subprocess_run)
    suite_args = parser.parse_args(
        [
            "--model",
            str(full_tok_dir),
            "--model-profile",
            "inkling2",
            "--arm",
            "invariant_fp8",
            "--suite",
            "quick",
            "--skip-tokenizer-init",
        ]
    )
    suite_report = bench.run_benchmark(suite_args)
    assert suite_report["status"] == "ok"
    assert len(captured_cmds) == 2
    assert all("--skip-tokenizer-init" in cmd for cmd in captured_cmds)


def test_inkling2_dummy_load_step0_refit_partial_qkv_bucket_and_sleep_wake_vit(
    monkeypatch,
) -> None:
    """Anti-regression for Geo3K load_format='dummy' + Step-0 bucketed ViT refit + sleep/wake.

    Verifies that after DummyModelLoader fills visual.* with dummy weights and caches them
    in `_frozen_cpu_backup`, a Step-0 RL `update_weights` call—even when VeRL splits ViT
    `q_proj`/`k_proj`/`v_proj` shards across separate buckets so individual calls return an
    empty `visual_loaded` set—force-refreshes `_frozen_cpu_backup` so `sleep(level=2)` +
    `wake_up(tags=['weights'])` restores exact bitwise real ViT weights on Steps >= 1."""
    from vllm.config import set_current_vllm_config

    from invariant_kernel.integrations.vllm.inkling2.modeling import (
        Inkling2ForConditionalGeneration,
    )

    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")

    hf_cfg = _make_synthetic_hf_config(num_hidden_layers=2, block_size=2, with_vision=True)
    hf_cfg.vision_config["num_hidden_layers"] = 2
    _, hf_w = _build_synthetic_weights(hf_cfg, mxfp8_ckpt_format=True)

    # Reference model loaded directly from real HF weights.
    vcfg_ref = _make_fake_vllm_config(hf_cfg, enforce_eager=True)
    with set_current_vllm_config(vcfg_ref):
        model_ref = Inkling2ForConditionalGeneration(vllm_config=vcfg_ref)
    model_ref.load_weights(hf_w)
    model_ref.process_weights_after_loading()
    assert model_ref.visual is not None

    # Candidate model simulates vLLM startup under load_format="dummy".
    vcfg = _make_fake_vllm_config(hf_cfg, enforce_eager=True)
    with set_current_vllm_config(vcfg):
        model = Inkling2ForConditionalGeneration(vllm_config=vcfg)
    assert model.visual is not None
    with torch.no_grad():
        for p in model.visual.parameters():
            p.fill_(7.0)  # DummyModelLoader sentinel
    model.process_weights_after_loading()  # Snapshots dummy +7.0 into _frozen_cpu_backup!
    assert all(torch.all(v == 7.0) for v in model.visual._frozen_cpu_backup.values())

    # Simulate initial sleep(level=2) -> wake_up(tags=["weights"]) right before Step-0 refit.
    model.on_before_sleep(level=2)
    with torch.no_grad():
        for p in model.visual.parameters():
            p.zero_()
    model.on_after_wake_up(tags=["weights"])
    assert all(torch.all(p == 7.0) for p in model.visual.parameters())

    # Split real HF model.vision_tower.* tensors across 4 buckets including pure partial Q/K/V
    # buckets (where Inkling2InvariantVisionEncoder.load_weights returns an empty set).
    hf_visual = [(k, v) for k, v in hf_w if k.startswith("model.vision_tower.")]
    assert hf_visual, "Expected synthetic HF weights to include model.vision_tower.*"

    bucket_base: list[tuple[str, torch.Tensor]] = []
    bucket_l0_v: list[tuple[str, torch.Tensor]] = []
    bucket_l1_q: list[tuple[str, torch.Tensor]] = []
    bucket_l1_kv: list[tuple[str, torch.Tensor]] = []
    for k, v in hf_visual:
        if "layers.0.self_attn.v_proj." in k:
            bucket_l0_v.append((k, v))
        elif "layers.1.self_attn.q_proj." in k:
            bucket_l1_q.append((k, v))
        elif "layers.1.self_attn.k_proj." in k or "layers.1.self_attn.v_proj." in k:
            bucket_l1_kv.append((k, v))
        else:
            bucket_base.append((k, v))
    assert bucket_l0_v and bucket_l1_q and bucket_l1_kv

    orig_ptrs = {k: p.data_ptr() for k, p in model.visual.named_parameters()}
    model.update_weights(bucket_base)
    # These three buckets contain ONLY partial Q/K/V shards (return empty loaded set).
    assert model.update_weights(bucket_l0_v) == set()
    assert model.update_weights(bucket_l1_q) == set()
    assert model.update_weights(bucket_l1_kv) == set()

    # Step 0 end: sleep(level=2) zeroes GPU weights; Step 1 start: wake_up restores from CPU backup
    # (NO visual weights are exported on Step >= 1).
    model.on_before_sleep(level=2)
    with torch.no_grad():
        for p in model.visual.parameters():
            p.zero_()
    model.on_after_wake_up(tags=["weights"])

    ref_params = dict(model_ref.visual.named_parameters())
    for k, p in model.visual.named_parameters():
        assert p.data_ptr() == orig_ptrs[k]
        assert torch.equal(p, ref_params[k]), f"Stale/mismatched ViT param after sleep/wake: {k}"

    # Verify bitwise-exact multimodal encoder output after sleep(level=2) -> wake_up.
    gen = torch.Generator(device="cpu").manual_seed(2026)
    px = torch.randint(0, 256, (4, 8, 8, 3), generator=gen, dtype=torch.int64).to(torch.bfloat16)
    grid = torch.tensor([[1, 2, 2]], dtype=torch.int64)
    mm_ref = model_ref.embed_multimodal(vision_pixels=px, vision_grid_thw=grid)
    mm_after_wake = model.embed_multimodal(vision_pixels=px, vision_grid_thw=grid)
    assert len(mm_after_wake) == 1
    assert torch.equal(mm_after_wake[0], mm_ref[0])
