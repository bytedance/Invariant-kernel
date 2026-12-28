# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU pre-flight tests for DeepSeek-V4.1 Stage-4 VeRL RL integration seams.

Covers all Stage-4 RL pre-flight fixes on CPU (``CUDA_VISIBLE_DEVICES=""``):
1. DeepSeek-V4.1 chat template loading / fallback binding on both tokenizers and
   ``DeepseekV41VerlProcessor`` (zero ``tokenizer.chat_template is not set`` crash
   under VeRL ``ContinuousTokenBuilder`` and ``VLContinuousTokenBuilder``).
2. ``DeepseekV41VerlProcessor`` multimodal parity (``supports_multimodal() == True``,
   ``BatchFeature`` output, placeholder-stripped text safety), VeRL
   ``dedup_image_tokens`` collapse (preventing ``L_i * L_i`` vLLM double expansion),
   and ``AgentLoopWorker._compute_multi_modal_inputs`` + ``extract_multi_modal_inputs``
   concatenation across heterogeneous Geo3K samples.
3. Frozen 32L ViT (``DeepseekV41VisionBlock`` / ``vision.*``) FSDP2 exclusion,
   BF16 relocation, fail-fast ``DTensor`` guard, eager Engram token-map attachment in
   ``_deepseek_v41_post_parallelize``, and ``_reclaim_training_caches`` RoPE cleanup.
4. Schema, arm-isolation, and 8G Tier-B ``enable_fsdp_offload=true`` validation on
   all three DeepSeek-V4.1 RL recipes.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from types import SimpleNamespace

from PIL import Image
import pytest
import torch

from invariant_kernel.integrations.transformers.deepseek_v41.modeling import (
    DeepseekV41Config,
    DeepseekV41ForCausalLM,
    _ROPE_CACHE,
    _ROPE_CACHE_LOCK,
    deepseek_v41_frozen_vit_backbone_parameters,
)
from invariant_kernel.integrations.veomni._common import exclude_cpu_params_from_fsdp2
from invariant_kernel.integrations.veomni.compat import _reclaim_training_caches
from invariant_kernel.integrations.veomni.deepseek_v41 import (
    _DEEPSEEK_V41_FP8_SPEC,
    _DEEPSEEK_V41_SPEC,
    _deepseek_v41_fp8_extra_audit,
    _deepseek_v41_post_parallelize,
    _freeze_deepseek_v41_before_forward,
    _prepare_deepseek_v41_frozen_vit_exclusion,
    _relocate_deepseek_v41_frozen_vit_to_device_bf16,
    apply_deepseek_v41_veomni_verl_patches,
)
from invariant_kernel.integrations.verl.deepseek_v41.compat import (
    DEEPSEEK_V41_IMAGE_TOKEN,
    DEEPSEEK_V41_IMAGE_TOKEN_ID,
    DeepseekV41VerlProcessor,
    collapse_deepseek_v41_image_tokens,
    patch_verl_deepseek_v41_agent_loop_mm_inputs,
    patch_verl_deepseek_v41_dedup_image_tokens,
    render_deepseek_v41_chat_template,
)
from invariant_kernel.integrations.transformers.deepseek_v41.vision_render import (
    deepseek_v41_llm_grid,
    encode_deepseek_v41_messages,
    num_deepseek_v41_image_tokens,
    tokenize_deepseek_v41_prompt,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
OFFICIAL_MODEL_DIR = Path("./models/DeepSeek-V4.1-Flash-1214")
GEO3K_TRAIN_PARQUET = Path("./data/geo3k/train.parquet")


def _synthetic_pil(width: int = 168, height: int = 126) -> Image.Image:
    return Image.new("RGB", (width, height), color=(96, 144, 192))


def _make_synthetic_dsv41_tokenizer_dir(
    tmp_path: Path,
    *,
    include_jinja: bool,
    image_token_id: int = DEEPSEEK_V41_IMAGE_TOKEN_ID,
) -> Path:
    pytest.importorskip("tokenizers")
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    base_vocab = {
        "<｜begin▁of▁sentence｜>": 0,
        "<｜end▁of▁sentence｜>": 1,
        "<｜▁pad▁｜>": 2,
        "<｜System｜>": 3,
        "<｜User｜>": 4,
        "<｜Assistant｜>": 5,
        "<think>": 6,
        "</think>": 7,
        "Solve": 8,
        "x": 9,
        "Find": 10,
        "Reasoning": 11,
        "Effort:": 12,
        "75": 13,
        "(range": 14,
        "1-100,": 15,
        "without": 16,
        "placeholder": 17,
        "Hello": 18,
    }
    tok = Tokenizer(WordLevel(vocab=base_vocab, unk_token="<｜▁pad▁｜>"))
    tok.pre_tokenizer = Whitespace()
    data = json.loads(tok.to_str())
    added_specs = [
        (0, "<｜begin▁of▁sentence｜>", True),
        (1, "<｜end▁of▁sentence｜>", True),
        (2, "<｜▁pad▁｜>", True),
        (3, "<｜System｜>", True),
        (4, "<｜User｜>", True),
        (5, "<｜Assistant｜>", True),
        (6, "<think>", True),
        (7, "</think>", True),
        (int(image_token_id), DEEPSEEK_V41_IMAGE_TOKEN, False),
    ]
    data["added_tokens"] = [
        {
            "id": tid,
            "content": content,
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": is_special,
        }
        for tid, content, is_special in added_specs
    ]
    tok = Tokenizer.from_str(json.dumps(data, ensure_ascii=False))
    suffix = "jinja" if include_jinja else f"no_jinja_{image_token_id}"
    ckpt_dir = tmp_path / f"dsv41_{suffix}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    tok.save(str(ckpt_dir / "tokenizer.json"))
    (ckpt_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "deepseek_v41",
                "architectures": ["DeepseekV41ForCausalLM"],
                "text_config": {"model_type": "deepseek_v41_text", "engram_layer_ids": [1]},
                "vision_config": {"num_hidden_layers": 2, "patch_size": 14, "downsample_ratio": 3},
            }
        ),
        encoding="utf-8",
    )
    if include_jinja and (OFFICIAL_MODEL_DIR / "chat_template.jinja").is_file():
        (ckpt_dir / "chat_template.jinja").write_text(
            (OFFICIAL_MODEL_DIR / "chat_template.jinja").read_text(encoding="utf-8"),
            encoding="utf-8",
        )
    return ckpt_dir


def _build_tiny_dsv41_model() -> DeepseekV41ForCausalLM:
    cfg = DeepseekV41Config(
        text_config={
            "vocab_size": 256,
            "hidden_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "head_dim": 64,
            "q_lora_rank": 32,
            "o_lora_rank": 32,
            "o_groups": 2,
            "n_routed_experts": 4,
            "n_shared_experts": 1,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 32,
            "shared_expert_intermediate_size": 32,
            "hc_mult": 4,
            "compress_ratios": [0, 0],
            "kv_source_layer_ids": [],
            "index_source_layer_ids": [],
            "engram_layer_ids": [1],
            "engram_num_embeddings": [460],
            "engram_max_ngram_size": 4,
            "engram_vocab_size": 16,
            "engram_n_heads": 2,
            "engram_head_dim": 32,
            "engram_pad_token_id": 2,
            "engram_compressed_vocab_size": 256,
            "vision_enabled": True,
            "image_token_id": 254,
        },
        vision_config={
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "patch_size": 14,
            "downsample_ratio": 3,
        },
        image_token_id=254,
    )
    return DeepseekV41ForCausalLM(cfg)


# ---------------------------------------------------------------------------
# 1. P0-1 & P0-2a: Chat template + ContinuousTokenBuilder (text + multimodal)
# ---------------------------------------------------------------------------


def test_deepseek_v41_chat_template_text_and_multimodal_ct_builder(tmp_path: Path) -> None:
    """Verify text & multimodal ContinuousTokenBuilder work with zero chat_template errors."""
    verl_agent_loop = pytest.importorskip("verl.experimental.agent_loop.agent_loop")
    verl_tok_mod = pytest.importorskip("verl.utils.tokenizer")
    verl_chat_mod = pytest.importorskip("verl.utils.tokenizer.chat_template")

    apply_deepseek_v41_veomni_verl_patches(fp8_w8a8=True)

    # 1) Synthetic checkpoint WITHOUT chat_template.jinja must still render via bound fallback.
    no_jinja_dir = _make_synthetic_dsv41_tokenizer_dir(tmp_path, include_jinja=False)
    tok_fallback = verl_tok_mod.hf_tokenizer(str(no_jinja_dir))
    proc_fallback = verl_tok_mod.hf_processor(str(no_jinja_dir))
    assert isinstance(proc_fallback, DeepseekV41VerlProcessor)
    assert proc_fallback.image_processor.patch_size == 14

    ct_fallback_text = verl_agent_loop.create_continuous_token_builder(
        tok_fallback, hf_model_type="deepseek_v41", chat_template_kwargs={"enable_thinking": False}
    )
    fb_ids = ct_fallback_text.build_initial_tokens([{"role": "user", "content": "Solve x"}])
    assert isinstance(fb_ids, list) and len(fb_ids) > 0 and fb_ids[0] == 0

    ct_fallback_mm = verl_agent_loop.create_continuous_token_builder(
        tok_fallback,
        hf_model_type="deepseek_v41",
        processor=proc_fallback,
        chat_template_kwargs={"enable_thinking": False},
    )
    assert ct_fallback_mm.supports_multimodal() is True
    img_synth = _synthetic_pil(168, 126)
    fb_mm_ids = ct_fallback_mm.build_initial_tokens(
        [{"role": "user", "content": [{"type": "image", "image": img_synth}, {"type": "text", "text": "Find x"}]}],
        images=[img_synth],
    )
    assert sum(1 for t in fb_mm_ids if t == proc_fallback.image_token_id) > 1

    # Verify add_generation_prompt=False strips trailing <｜Assistant｜><think|</think> cleanly.
    prompt_with_gen = render_deepseek_v41_chat_template(
        tok_fallback,
        [{"role": "user", "content": "Solve x"}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    prompt_no_gen = render_deepseek_v41_chat_template(
        tok_fallback,
        [{"role": "user", "content": "Solve x"}],
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=False,
    )
    assert str(prompt_with_gen).endswith("<｜Assistant｜></think>")
    assert not str(prompt_no_gen).endswith("<｜Assistant｜></think>")
    assert str(prompt_with_gen) == str(prompt_no_gen) + "<｜Assistant｜></think>"

    # 2) Official DeepSeek-V4.1 checkpoint (with chat_template.jinja) + real Geo3K sample.
    if (OFFICIAL_MODEL_DIR / "tokenizer.json").is_file():
        tok = verl_tok_mod.hf_tokenizer(str(OFFICIAL_MODEL_DIR))
        proc = verl_tok_mod.hf_processor(str(OFFICIAL_MODEL_DIR))
        assert tok.chat_template is not None
        assert isinstance(proc, DeepseekV41VerlProcessor)
        assert proc.chat_template is not None

        for enable_thinking, expected_mode in ((True, "thinking"), (False, "chat")):
            msgs = [{"role": "user", "content": "Compute 2 + 2 and box your final answer."}]
            ct_text = verl_agent_loop.create_continuous_token_builder(
                tok,
                hf_model_type="deepseek_v41",
                chat_template_kwargs={"enable_thinking": enable_thinking},
            )
            got_ids = ct_text.build_initial_tokens(msgs)
            ref_prompt, _, _ = encode_deepseek_v41_messages(msgs, thinking_mode=expected_mode)
            ref_ids = tokenize_deepseek_v41_prompt(ref_prompt, tok)
            assert got_ids == ref_ids

        # Dummy-prefix differential call used by VeRL chat_template.apply_chat_template
        diff_out = verl_chat_mod.apply_chat_template(
            proc,
            [{"role": "user", "content": [{"type": "text", "text": "Hello"}]}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        assert "<｜User｜>Hello<｜Assistant｜></think>" in str(diff_out)

        # Real Geo3K row 0 through VLContinuousTokenBuilder
        if GEO3K_TRAIN_PARQUET.is_file():
            import pandas as pd

            row0 = pd.read_parquet(str(GEO3K_TRAIN_PARQUET)).iloc[0]
            geo_img = Image.open(io.BytesIO(row0["images"][0]["bytes"])).convert("RGB")
        else:
            geo_img = _synthetic_pil(250, 258)

        geo_msgs = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": geo_img},
                    {"type": "text", "text": "Find x."},
                ],
            }
        ]
        ct_mm = verl_agent_loop.create_continuous_token_builder(
            tok,
            hf_model_type="deepseek_v41",
            processor=proc,
            chat_template_kwargs={"enable_thinking": False},
        )
        assert ct_mm.supports_multimodal() is True
        mm_out: dict = {}
        prompt_ids = ct_mm.build_initial_tokens(geo_msgs, images=[geo_img], mm_inputs_out=mm_out)
        grid = mm_out["image_grid_thw"][0].tolist()
        n_llm_h, n_llm_w = deepseek_v41_llm_grid(grid[1] * 14, grid[2] * 14)
        expected_span = num_deepseek_v41_image_tokens(n_llm_h, n_llm_w)
        assert sum(1 for t in prompt_ids if t == DEEPSEEK_V41_IMAGE_TOKEN_ID) == expected_span


# ---------------------------------------------------------------------------
# 2. P0-2b & Bonus: dedup_image_tokens + BatchFeature + AgentLoop MM concat
# ---------------------------------------------------------------------------


def test_deepseek_v41_dedup_image_tokens_and_agent_loop_mm_inputs(tmp_path: Path) -> None:
    """Verify dedup_image_tokens collapses 129264 spans and AgentLoop MM inputs concat cleanly."""
    rollout_utils = pytest.importorskip("verl.workers.rollout.utils")
    vllm_async_server = pytest.importorskip("verl.workers.rollout.vllm_rollout.vllm_async_server")
    agent_loop_mod = pytest.importorskip("verl.experimental.agent_loop.agent_loop")
    fsdp_ti = pytest.importorskip("verl.workers.engine.fsdp.transformer_impl")
    verl_tok_mod = pytest.importorskip("verl.utils.tokenizer")

    apply_deepseek_v41_veomni_verl_patches(fp8_w8a8=True)
    assert patch_verl_deepseek_v41_dedup_image_tokens() is True
    assert patch_verl_deepseek_v41_agent_loop_mm_inputs() is True

    ckpt_dir = (
        OFFICIAL_MODEL_DIR
        if (OFFICIAL_MODEL_DIR / "tokenizer.json").is_file()
        else _make_synthetic_dsv41_tokenizer_dir(tmp_path, include_jinja=False)
    )
    tok = verl_tok_mod.hf_tokenizer(str(ckpt_dir))
    proc = verl_tok_mod.hf_processor(str(ckpt_dir))
    assert isinstance(proc, DeepseekV41VerlProcessor)

    # 1) dedup_image_tokens collapses single- & multi-image pre-expanded spans on both modules.
    img_id = proc.image_token_id
    expanded = [0, 4] + [img_id] * 48 + [10, 9] + [img_id] * 32 + [5, 7]
    expected = [0, 4, img_id, 10, 9, img_id, 5, 7]
    assert rollout_utils.dedup_image_tokens(expanded, proc) == expected
    assert vllm_async_server.dedup_image_tokens(expanded, proc) == expected
    # Idempotent on already-collapsed input & no-op on non-DeepSeek processor.
    assert vllm_async_server.dedup_image_tokens(expected, proc) == expected
    assert vllm_async_server.dedup_image_tokens(expanded, SimpleNamespace()) == expanded
    assert collapse_deepseek_v41_image_tokens(expanded, image_token_id=img_id) == expected
    # Default image_token_id (129264) collapse also works unconditionally.
    default_expanded = [0, 4] + [DEEPSEEK_V41_IMAGE_TOKEN_ID] * 48 + [5, 7]
    assert collapse_deepseek_v41_image_tokens(default_expanded) == [
        0,
        4,
        DEEPSEEK_V41_IMAGE_TOKEN_ID,
        5,
        7,
    ]

    # 2) Processor returns BatchFeature supporting .convert_to_tensors("pt") and handles
    #    placeholder-stripped text without crashing.
    img_a = _synthetic_pil(250, 258)
    img_b = _synthetic_pil(336, 196)
    bf = proc(text=[f"Find {DEEPSEEK_V41_IMAGE_TOKEN} x"], images=[img_a], return_tensors="pt")
    assert hasattr(bf, "convert_to_tensors")
    assert isinstance(dict(bf.convert_to_tensors("pt")), dict)

    stripped_bf = proc(text=["Find x without placeholder"], images=[img_a], return_tensors="pt")
    assert "pixel_values" in stripped_bf and "image_grid_thw" in stripped_bf
    assert "token_types" not in stripped_bf and "image_mask" not in stripped_bf

    # Text-only call (DAPO) must emit zero sequence-length token_types / image_mask.
    text_only_bf = proc(text=["Solve x"], images=None, return_tensors="pt")
    assert "token_types" not in text_only_bf and "image_mask" not in text_only_bf
    assert "pixel_values" not in text_only_bf and "image_grid_thw" not in text_only_bf

    # 3) Live AgentLoopWorker & @ray.remote AgentLoopWorkerTQ._compute_multi_modal_inputs on
    #    2 heterogeneous samples -> token_types / image_mask stripped across both classes
    #    and build_multimodal_processor_inputs so extract_multi_modal_inputs concatenates cleanly.
    agent_loop_tq_mod = pytest.importorskip("verl.trainer.ppo.v1.agent_loop_tq")

    assert patch_verl_deepseek_v41_agent_loop_mm_inputs() is True
    tq_mod_cls = agent_loop_tq_mod.AgentLoopWorkerTQ.__ray_metadata__.modified_class
    assert getattr(tq_mod_cls._compute_multi_modal_inputs, "_deepseek_v41_mm_inputs_patched", False)
    assert getattr(
        agent_loop_mod.build_multimodal_processor_inputs, "_deepseek_v41_mm_inputs_patched", False
    )

    fake_worker = SimpleNamespace(
        processor=proc,
        tokenizer=tok,
        _get_mm_processor_kwargs=lambda _audios: {},
    )
    out_a = SimpleNamespace(multi_modal_data={"images": [img_a]}, mm_processor_kwargs={})
    out_b = SimpleNamespace(multi_modal_data={"images": [img_b]}, mm_processor_kwargs={})
    out_txt = SimpleNamespace(multi_modal_data={}, mm_processor_kwargs={})
    ids_a = proc(text=[f"Find {DEEPSEEK_V41_IMAGE_TOKEN}"], images=[img_a], return_tensors="pt")["input_ids"]
    ids_b = proc(
        text=[f"Solve x Find {DEEPSEEK_V41_IMAGE_TOKEN} Solve x"],
        images=[img_b],
        return_tensors="pt",
    )["input_ids"]
    assert ids_a.shape[1] != ids_b.shape[1]

    mm_txt = tq_mod_cls._compute_multi_modal_inputs(fake_worker, out_txt, ids_a)
    assert mm_txt == {}

    mm_a = tq_mod_cls._compute_multi_modal_inputs(fake_worker, out_a, ids_a)
    mm_b = agent_loop_mod.AgentLoopWorker._compute_multi_modal_inputs(fake_worker, out_b, ids_b)
    for mm in (mm_a, mm_b):
        assert "pixel_values" in mm and "image_grid_thw" in mm and "images_seqlens" in mm
        assert "token_types" not in mm and "image_mask" not in mm

    merged = fsdp_ti.extract_multi_modal_inputs([mm_a, mm_b])
    assert merged["pixel_values"].shape[0] == mm_a["pixel_values"].shape[0] + mm_b["pixel_values"].shape[0]
    assert merged["image_grid_thw"].shape == (2, 3)
    assert merged["images_seqlens"].shape == (2,)


def test_deepseek_v41_mm_inputs_chains_with_veomni_placeholder_compat_both_orders(
    tmp_path: Path,
) -> None:
    """Verify DeepSeek-V4.1 & VeOmni build_multimodal_processor_inputs patches chain in both orders."""
    import sys

    verl_tok_mod = pytest.importorskip("verl.utils.tokenizer.tokenizer")
    verl_tok_pkg = pytest.importorskip("verl.utils.tokenizer")
    agent_loop_mod = pytest.importorskip("verl.experimental.agent_loop.agent_loop")
    from invariant_kernel.integrations.veomni.compat import (
        patch_verl_multimodal_processor_placeholder_compat,
    )

    apply_deepseek_v41_veomni_verl_patches(fp8_w8a8=True)
    ckpt_dir = _make_synthetic_dsv41_tokenizer_dir(tmp_path, include_jinja=False)
    proc = verl_tok_pkg.hf_processor(str(ckpt_dir))
    img = _synthetic_pil(250, 258)

    reexport_names = (
        "verl.utils.tokenizer.tokenizer",
        "verl.utils.tokenizer",
        "verl.utils",
        "verl.experimental.agent_loop.agent_loop",
        "verl.trainer.ppo.v1.agent_loop_tq",
        "verl.workers.rollout.schemas",
        "verl.utils.dataset.rl_dataset",
        "verl.utils.tokenizer.continuous_token",
    )
    saved = {
        name: getattr(sys.modules[name], "build_multimodal_processor_inputs")
        for name in reexport_names
        if name in sys.modules and hasattr(sys.modules[name], "build_multimodal_processor_inputs")
    }
    raw_fn = verl_tok_mod.build_multimodal_processor_inputs
    while True:
        prev = getattr(raw_fn, "_original_build_multimodal_processor_inputs", None) or getattr(
            raw_fn, "_original_build_mm", None
        )
        if prev is None:
            break
        raw_fn = prev

    def _reset_to(fn):
        for name in saved:
            setattr(sys.modules[name], "build_multimodal_processor_inputs", fn)

    try:
        for order in ("veomni_first", "dsv41_first"):
            _reset_to(raw_fn)
            if order == "veomni_first":
                assert patch_verl_multimodal_processor_placeholder_compat() is True
                assert patch_verl_deepseek_v41_agent_loop_mm_inputs() is True
            else:
                assert patch_verl_deepseek_v41_agent_loop_mm_inputs() is True
                assert patch_verl_multimodal_processor_placeholder_compat() is True

            fn = verl_tok_mod.build_multimodal_processor_inputs
            assert agent_loop_mod.build_multimodal_processor_inputs is fn
            assert getattr(fn, "_deepseek_v41_mm_inputs_patched", False)
            assert getattr(fn, "_verl_mm_inputs_placeholder_patched", False)

            out_img = fn(proc, text="Describe image without placeholder", images=[img], return_tensors="pt")
            assert "pixel_values" in out_img and "image_grid_thw" in out_img
            assert "token_types" not in out_img and "image_mask" not in out_img

            out_txt = fn(proc, text="Pure text prompt", images=None, return_tensors="pt")
            assert "token_types" not in out_txt and "image_mask" not in out_txt
    finally:
        for name, orig in saved.items():
            setattr(sys.modules[name], "build_multimodal_processor_inputs", orig)


# ---------------------------------------------------------------------------
# 3. P0-3 & P1-4: ViT FSDP2 exclusion, eager Engram token map, & RoPE reclaim
# ---------------------------------------------------------------------------


def test_deepseek_v41_verl_vit_fsdp2_exclusion_engram_map_and_rope_reclaim(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify ViT is excluded from FSDP2, Engram map loads eagerly, and RoPE cache reclaims."""
    assert _DEEPSEEK_V41_SPEC.prepare_cpu_offloaded_params_fn is _prepare_deepseek_v41_frozen_vit_exclusion
    assert _DEEPSEEK_V41_FP8_SPEC.prepare_cpu_offloaded_params_fn is _prepare_deepseek_v41_frozen_vit_exclusion
    assert "images_seqlens" in _DEEPSEEK_V41_SPEC.pop_mm_keys

    # 1) _freeze_deepseek_v41_before_forward strips DeepseekV41VisionBlock from instance only.
    model = _build_tiny_dsv41_model()
    orig_cls_no_split = list(DeepseekV41ForCausalLM._no_split_modules)
    assert "DeepseekV41VisionBlock" in orig_cls_no_split

    freeze_actor = _freeze_deepseek_v41_before_forward(model, is_ref=False)
    assert "DeepseekV41VisionBlock" not in model._no_split_modules
    assert "DeepseekV41DecoderLayer" in model._no_split_modules
    assert list(DeepseekV41ForCausalLM._no_split_modules) == orig_cls_no_split
    assert freeze_actor["frozen_vision_backbone_parameters"] > 0
    assert freeze_actor["trainable_vision_projector_parameters"] > 0
    assert all(not p.requires_grad for p in model.model.vision.parameters())
    assert all(p.requires_grad for p in model.model.aligner.parameters())

    ref_model = _build_tiny_dsv41_model()
    freeze_ref = _freeze_deepseek_v41_before_forward(ref_model, is_ref=True)
    assert freeze_ref["trainable_vision_projector_parameters"] == 0
    assert all(not p.requires_grad for p in ref_model.model.aligner.parameters())

    # 2) _prepare_deepseek_v41_frozen_vit_exclusion passes all vision.* params to exclude_cpu_params_from_fsdp2.
    vit_params, preloaded, audit = _prepare_deepseek_v41_frozen_vit_exclusion(model, None)
    assert len(vit_params) == len(deepseek_v41_frozen_vit_backbone_parameters(model)) > 0
    assert preloaded == set()
    assert audit["excluded_frozen_vit_parameters"] == len(vit_params)

    from veomni.distributed import torch_parallelize as tp_mod

    captured_ignored: list[set[int]] = []

    def _fake_fully_shard(mod, *args, **kwargs):
        del mod, args
        captured_ignored.append({id(p) for p in (kwargs.get("ignored_params") or ())})
        return None

    monkeypatch.setattr(tp_mod, "fully_shard", _fake_fully_shard)
    with exclude_cpu_params_from_fsdp2(vit_params, preloaded):
        tp_mod.fully_shard(model)
    assert captured_ignored and {id(p) for p in vit_params}.issubset(captured_ignored[0])

    # 3) _deepseek_v41_post_parallelize relocates vision.* to BF16 and eagerly attaches Engram map.
    ckpt_dir = _make_synthetic_dsv41_tokenizer_dir(tmp_path, include_jinja=False, image_token_id=254)
    fake_engine = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=model.config,
            local_path=str(ckpt_dir),
        )
    )
    model.model.vision.float()
    assert model.model._engram_tokenizer_loaded is False
    _deepseek_v41_post_parallelize(model, fake_engine)
    assert all(p.dtype is torch.bfloat16 for p in model.model.vision.parameters())
    assert model.model._engram_tokenizer_loaded is True

    # 4) Fail-fast DTensor guard inside _relocate_deepseek_v41_frozen_vit_to_device_bf16.
    class _FakeDTensor:
        shape = (2, 2)

    monkeypatch.setattr(
        "invariant_kernel.integrations.veomni.deepseek_v41.DTensor",
        _FakeDTensor,
    )
    monkeypatch.setattr(
        "invariant_kernel.integrations.veomni.deepseek_v41.deepseek_v41_frozen_vit_backbone_parameters",
        lambda _m: [_FakeDTensor()],
    )
    with pytest.raises(RuntimeError, match="excluded from FSDP2 sharding"):
        _relocate_deepseek_v41_frozen_vit_to_device_bf16(model, None)

    # 5) _deepseek_v41_fp8_extra_audit exposes dense_groups_kept_unsharded_after_forward.
    model._deepseek_v41_fsdp2_comm_overlap = {
        "dense_groups_kept_unsharded_after_forward": 40,
        "forward_prefetch_blocks_configured": 40,
    }
    extra = _deepseek_v41_fp8_extra_audit(fake_engine, model)
    assert extra["dense_groups_kept_unsharded_after_forward"] == 40
    assert extra["forward_prefetch_blocks_configured"] == 40

    # 6) _reclaim_training_caches clears DeepSeek-V4.1 _ROPE_CACHE.
    fake_key = (torch.device("cpu"), 64, 10000.0, 0, 1.0, 1.0, 1.0, 1)
    with _ROPE_CACHE_LOCK:
        _ROPE_CACHE[fake_key] = torch.zeros((16, 64), dtype=torch.float32)
    reclaim_summary = _reclaim_training_caches()
    assert reclaim_summary["deepseek_v41_rope_cleared"] >= 1
    with _ROPE_CACHE_LOCK:
        assert fake_key not in _ROPE_CACHE


# ---------------------------------------------------------------------------
# 4. Stage-4 RL Recipe Schema, Isolation & 8G Tier-B CPU Offload Validation
# ---------------------------------------------------------------------------


def test_deepseek_v41_rl_recipes_validate_and_tierb_offload() -> None:
    """Validate all 3 DeepSeek-V4.1 RL recipes and Tier-B 8G enable_fsdp_offload=True."""
    import entry.rl.main as rl_main

    recipes = (
        "configs/rl/recipes/deepseek_v41_tierb_fp8_8gpu.yaml",
        "configs/rl/recipes/deepseek_v41_geo3k_fp8_32gpu.yaml",
        "configs/rl/recipes/deepseek_v41_dapo_fp8_32gpu.yaml",
    )
    for rel in recipes:
        composed = rl_main.compose_recipe(REPO_ROOT / rel)
        rl_main.validate_rl_config(composed.config)
        baseline = rl_main.compose_recipe(REPO_ROOT / rel, arm="native_veomni")
        rl_main.validate_arm_isolation(composed.config, baseline.config)

    tierb = rl_main.compose_recipe(REPO_ROOT / recipes[0]).config
    actor_veomni = tierb["actor_rollout_ref"]["actor"]["veomni"]
    ref_veomni = tierb["actor_rollout_ref"]["ref"]["veomni"]
    assert actor_veomni["fsdp_size"] == 8
    assert actor_veomni["expert_parallel_size"] == 8
    assert actor_veomni["enable_fsdp_offload"] is True
    assert actor_veomni["param_offload"] is False
    assert actor_veomni["optimizer_offload"] is False
    assert ref_veomni["enable_fsdp_offload"] is True
    assert ref_veomni["param_offload"] is False
