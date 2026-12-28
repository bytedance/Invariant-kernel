# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU + SM100 GPU compatibility tests for DeepSeek-V4.1-Flash VeRL integration seams."""

from __future__ import annotations

import fnmatch
import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
from PIL import Image
import pytest
import torch

from _abi.tiny_models import DEEPSEEK_V41_TINY_SPEC, REGISTERED_SPECS
from invariant_kernel.integrations.verl.deepseek_v41 import (
    DEEPSEEK_V41_ATTN_SPLITTING_OP,
    DEEPSEEK_V41_ENGRAM_HASH_SPLITTING_OP,
    DEEPSEEK_V41_IMAGE_TOKEN,
    DEEPSEEK_V41_IMAGE_TOKEN_ID,
    DEEPSEEK_V41_SLEEP_PRESERVE_PATTERNS,
    DeepseekV41VerlProcessor,
    build_deepseek_v41_compilation_config,
    build_deepseek_v41_image_token_types,
    collapse_deepseek_v41_image_tokens,
    deepseek_v41_sleep_preserve_patterns,
    is_deepseek_v41_frozen_param_name,
    normalize_deepseek_v41_expanded_image_tokens,
    patch_verl_deepseek_v41_hf_processor,
    patch_verl_deepseek_v41_hf_tokenizer,
    patch_verl_deepseek_v41_vllm_runtime,
    validate_and_propagate_deepseek_v41_rollout_config,
)
from invariant_kernel.integrations.verl.vllm_compat import (
    install_verl_vllm_deepseek_v41_compatibility,
)
from invariant_kernel.kernels.deepseek_v41.spec import (
    is_deepseek_v41_config,
    resolve_deepseek_v41_spec,
)
from invariant_kernel.integrations.transformers.deepseek_v41.vision_render import (
    TOKEN_TYPE_IMAGE,
    TOKEN_TYPE_IMAGE_END,
    TOKEN_TYPE_IMAGE_NEW_LINE,
    TOKEN_TYPE_IMAGE_START,
    TOKEN_TYPE_TEXT,
    deepseek_v41_llm_grid,
    num_deepseek_v41_image_tokens,
)
from entry.rl.main import _dispatch_to_verl, compose_recipe


def _synthetic_pil(width: int = 84, height: int = 84, seed: int = 41) -> Image.Image:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 255, (height, width, 3), dtype=np.uint8)
    return Image.fromarray(arr, mode="RGB")


def _make_dsv41_config(*, tp: int = 8, ep: int = 8, load_format: str = "auto", use_v1: bool = True, ext_lib: str = "invariant_kernel.integrations.veomni.verl_deepseek_v41_fp8") -> Any:
    return SimpleNamespace(
        trainer=SimpleNamespace(use_v1=use_v1),
        actor_rollout_ref=SimpleNamespace(
            model=SimpleNamespace(external_lib=ext_lib, override_config=None),
            rollout=SimpleNamespace(
                tensor_model_parallel_size=tp,
                expert_parallel_size=ep,
                load_format=load_format,
                engine_kwargs=SimpleNamespace(vllm={}),
            ),
        ),
    )


# ---------------------------------------------------------------------------
# 1. Frozen-parameter & sleep(level=2) preservation predicates
# ---------------------------------------------------------------------------


def test_deepseek_v41_frozen_param_and_sleep_preserve_patterns() -> None:
    """Frozen 32L ViT & 188.83 GiB Engram tables stay preserved; trainable Aligner & Engram wkv/q/k do not."""
    frozen_names = [
        "vision.patch_embed.proj.weight",
        "vision.blocks.0.attn.qkv.weight",
        "model.vision.norm.weight",
        "_fsdp_wrapped_module.vision.blocks.31.mlp.fc2.weight",
        "layers.1.engram.embed.weight",
        "layers.14.engram.embed.scale",
        "model.layers.1.engram.embed.weight",
        "module.layers.14.engram.embed.scale",
    ]
    trainable_names = [
        "aligner.w1.weight",
        "aligner.w2.bias",
        "image_start",
        "image_end",
        "image_newline",
        "layers.1.engram.wkv.weight",
        "layers.1.engram.q_weight",
        "layers.1.engram.k_weight",
        "layers.0.attn.wq_a.weight",
        "layers.0.ffn.gate.weight",
        "embed.weight",
        "head.weight",
    ]
    for name in frozen_names:
        assert is_deepseek_v41_frozen_param_name(name), f"Expected frozen: {name}"
    for name in trainable_names:
        assert not is_deepseek_v41_frozen_param_name(name), f"Must stay trainable: {name}"

    full_cfg = SimpleNamespace(
        model_type="deepseek_v41",
        text_config=SimpleNamespace(engram_layer_ids=[1, 14]),
        vision_config=SimpleNamespace(num_hidden_layers=32),
    )
    patterns = deepseek_v41_sleep_preserve_patterns(full_cfg, {})
    assert patterns == list(DEEPSEEK_V41_SLEEP_PRESERVE_PATTERNS)

    # Verify fnmatch hits every frozen vLLM parameter name and misses every trainable one.
    vllm_frozen = [
        "vision.patch_embed.proj.weight",
        "vision.blocks.15.attn.proj.weight",
        "layers.1.engram.embed.weight",
        "layers.1.engram.embed.scale",
        "model.layers.14.engram.embed.weight",
        "model.layers.14.engram.embed.scale",
    ]
    vllm_trainable = [
        "aligner.w1.weight",
        "aligner.w2.weight",
        "image_start",
        "image_end",
        "image_newline",
        "layers.1.engram.wkv.weight",
        "layers.1.engram.q_weight",
        "layers.1.engram.k_weight",
        "layers.20.attn.indexer.wq_b.weight",
    ]
    for name in vllm_frozen:
        assert any(fnmatch.fnmatch(name, p) for p in patterns), f"Unmatched frozen key: {name}"
    for name in vllm_trainable:
        assert not any(fnmatch.fnmatch(name, p) for p in patterns), f"Trainable key matched preserve: {name}"

    # language_model_only=True drops vision.* but retains Engram table preservation.
    lm_only = deepseek_v41_sleep_preserve_patterns(full_cfg, {"language_model_only": True})
    assert "vision.*" not in lm_only
    assert "*.engram.embed.weight" in lm_only and "*.engram.embed.scale" in lm_only

    # Explicit vision_config.num_hidden_layers=0 drops vision.*; flat vision_layers>0 keeps it.
    zero_vis = SimpleNamespace(
        model_type="deepseek_v41",
        text_config=SimpleNamespace(engram_layer_ids=[1]),
        vision_config=SimpleNamespace(num_hidden_layers=0),
    )
    assert "vision.*" not in deepseek_v41_sleep_preserve_patterns(zero_vis, {})
    flat_vis = SimpleNamespace(
        model_type="deepseek_v41",
        engram_layer_ids=[1],
        vision_layers=32,
    )
    assert "vision.*" in deepseek_v41_sleep_preserve_patterns(flat_vis, {})


# ---------------------------------------------------------------------------
# 2. Rollout TP == EP fail-closed, tree-leaf propagation, and load_format guard
# ---------------------------------------------------------------------------


def test_validate_and_propagate_deepseek_v41_rollout_config() -> None:
    """Enforce TP == EP in {1,2,4,8}, propagate tree leaves, and reject dummy load_format."""
    cfg = _make_dsv41_config(tp=8, ep=8, load_format="auto")
    summary = validate_and_propagate_deepseek_v41_rollout_config(cfg)
    assert summary["rollout_tp"] == 8
    assert summary["rollout_ep"] == 8
    assert summary["load_format"] == "auto"
    assert cfg.actor_rollout_ref.model.override_config["_deepseek_v41_rollout_tp_tree_leaves"] == 8
    assert cfg.actor_rollout_ref.model.override_config["_deepseek_v41_rollout_ep_tree_leaves"] == 8

    # TP=1, EP=1 succeeds without needing tree leaves
    cfg1 = _make_dsv41_config(tp=1, ep=1, load_format="safetensors")
    summary1 = validate_and_propagate_deepseek_v41_rollout_config(cfg1)
    assert summary1["rollout_tp"] == 1 and summary1["rollout_ep"] == 1

    # Mismatched TP != EP fails closed
    for tp, ep in ((8, 4), (4, 8), (8, 1), (1, 8)):
        with pytest.raises(RuntimeError, match="expert_parallel_size == rollout.tensor_model_parallel_size"):
            validate_and_propagate_deepseek_v41_rollout_config(_make_dsv41_config(tp=tp, ep=ep))

    # Unsupported power-of-2 / non-divisor TP=EP fails closed
    with pytest.raises(RuntimeError, match=r"\(1, 2, 4, 8\)"):
        validate_and_propagate_deepseek_v41_rollout_config(_make_dsv41_config(tp=6, ep=6))

    # Dummy load_format fails closed to prevent zeroed frozen Engram/ViT under export_trainable_only=True
    for bad_fmt in ("dummy", "dummy_dtensor", "dummy_hf"):
        with pytest.raises(RuntimeError, match="load_format='auto'"):
            validate_and_propagate_deepseek_v41_rollout_config(
                _make_dsv41_config(tp=8, ep=8, load_format=bad_fmt)
            )


# ---------------------------------------------------------------------------
# 3. <｜deepseek_image｜> (129264) TokensPrompt dedup / collapse & expansion
# ---------------------------------------------------------------------------


def test_deepseek_v41_tokens_prompt_image_dedup_collapse_and_expand() -> None:
    """Verify collapse & idempotent expansion across all 6 multimodal token patterns."""
    img = DEEPSEEK_V41_IMAGE_TOKEN_ID
    l1 = num_deepseek_v41_image_tokens(4, 4)  # 22
    l2 = num_deepseek_v41_image_tokens(3, 5)  # 20

    # 1. Text-only
    text_ids = [0, 10, 20, 30]
    assert collapse_deepseek_v41_image_tokens(text_ids, []) == text_ids
    exp_txt, rng_txt = normalize_deepseek_v41_expanded_image_tokens(text_ids, [])
    assert exp_txt == text_ids and rng_txt == []

    # 2. Single-image pre-expanded -> collapses to single 129264; normalize is idempotent
    single_pre = [0, 10] + [img] * l1 + [20, 30]
    single_unexp = [0, 10, img, 20, 30]
    assert collapse_deepseek_v41_image_tokens(single_pre, [l1]) == single_unexp
    assert collapse_deepseek_v41_image_tokens(single_unexp, [l1]) == single_unexp
    exp1, rng1 = normalize_deepseek_v41_expanded_image_tokens(single_pre, [l1])
    exp2, rng2 = normalize_deepseek_v41_expanded_image_tokens(single_unexp, [l1])
    assert exp1 == single_pre and exp2 == single_pre and rng1 == [(2, l1)] and rng2 == [(2, l1)]

    # 3. Multi-image heterogeneous separated
    multi_pre = [0] + [img] * l1 + [99, 100] + [img] * l2 + [1]
    multi_unexp = [0, img, 99, 100, img, 1]
    assert collapse_deepseek_v41_image_tokens(multi_pre, [l1, l2]) == multi_unexp
    assert collapse_deepseek_v41_image_tokens(multi_unexp, [l1, l2]) == multi_unexp
    m_exp, m_rng = normalize_deepseek_v41_expanded_image_tokens(multi_pre, [l1, l2])
    assert m_exp == multi_pre and m_rng == [(1, l1), (1 + l1 + 2, l2)]

    # 4. Multi-image back-to-back (zero text tokens between images)
    adj_pre = [0] + [img] * (l1 + l2) + [1]
    adj_unexp = [0, img, img, 1]
    assert collapse_deepseek_v41_image_tokens(adj_pre, [l1, l2]) == adj_unexp
    assert collapse_deepseek_v41_image_tokens(adj_unexp, [l1, l2]) == adj_unexp
    a_exp, a_rng = normalize_deepseek_v41_expanded_image_tokens(adj_pre, [l1, l2])
    assert a_exp == adj_pre and a_rng == [(1, l1), (1 + l1, l2)]

    # 5. Exact token_types layout matches official [START] + ([IMAGE]*W + [NL])*H + [END]
    ttypes = build_deepseek_v41_image_token_types(len(multi_pre), [(4, 4), (3, 5)], [1, 1 + l1 + 2])
    assert ttypes[0] == TOKEN_TYPE_TEXT
    assert ttypes[1] == TOKEN_TYPE_IMAGE_START
    assert ttypes[2] == TOKEN_TYPE_IMAGE
    assert ttypes[2 + 4] == TOKEN_TYPE_IMAGE_NEW_LINE
    assert ttypes[1 + l1 - 1] == TOKEN_TYPE_IMAGE_END
    assert ttypes[1 + l1] == TOKEN_TYPE_TEXT
    assert ttypes[1 + l1 + 2] == TOKEN_TYPE_IMAGE_START
    assert ttypes[-1] == TOKEN_TYPE_TEXT

    # 6. Mismatched counts / span lengths fail closed
    with pytest.raises(ValueError):
        collapse_deepseek_v41_image_tokens([0, img, 1], [])
    with pytest.raises(ValueError):
        collapse_deepseek_v41_image_tokens([0, 1], [l1])
    with pytest.raises(ValueError):
        collapse_deepseek_v41_image_tokens([0] + [img] * (l1 - 1) + [1], [l1])


# ---------------------------------------------------------------------------
# 4. DeepseekV41VerlProcessor & VeRL hf_tokenizer / hf_processor / vLLM hooks
# ---------------------------------------------------------------------------


def test_deepseek_v41_verl_processor_and_hf_allowlist(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Verify hf_processor / hf_tokenizer allowlist and DeepseekV41VerlProcessor multimodal output."""
    tierb = Path("./models/DeepSeek-V4.1-Flash-tierB-6L")
    if (tierb / "tokenizer.json").is_file():
        ckpt_dir = tierb
    else:
        pytest.importorskip("tokenizers")
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace

        vocab = {
            "<｜begin▁of▁sentence｜>": 0,
            "<｜end▁of▁sentence｜>": 1,
            "<｜▁pad▁｜>": 2,
            "hello": 3,
            "world": 4,
            "<｜User｜>": 5,
            "<｜Assistant｜>": 6,
            DEEPSEEK_V41_IMAGE_TOKEN: DEEPSEEK_V41_IMAGE_TOKEN_ID,
        }
        tok_obj = Tokenizer(WordLevel(vocab=vocab, unk_token="<｜▁pad▁｜>"))
        tok_obj.pre_tokenizer = Whitespace()
        ckpt_dir = tmp_path / "dsv41_synth"
        ckpt_dir.mkdir(parents=True)
        tok_json_path = ckpt_dir / "tokenizer.json"
        tok_obj.save(str(tok_json_path))
        tok_json = json.loads(tok_json_path.read_text(encoding="utf-8"))
        tok_json.setdefault("added_tokens", []).append(
            {
                "id": DEEPSEEK_V41_IMAGE_TOKEN_ID,
                "content": DEEPSEEK_V41_IMAGE_TOKEN,
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            }
        )
        tok_json_path.write_text(json.dumps(tok_json), encoding="utf-8")
        (ckpt_dir / "config.json").write_text(
            json.dumps(
                {
                    "model_type": "deepseek_v41",
                    "architectures": ["DeepseekV41ForCausalLM"],
                    "text_config": {"model_type": "deepseek_v41_text", "engram_layer_ids": [1]},
                    "vision_config": {"num_hidden_layers": 1, "patch_size": 14, "downsample_ratio": 3},
                }
            ),
            encoding="utf-8",
        )

    # Stub verl.utils.tokenizer.tokenizer so this runs cleanly even without mutating global state
    orig_hf_tok = lambda name_or_path, *a, **kw: SimpleNamespace(origin="fallback_tok")
    orig_hf_proc = lambda name_or_path, **kw: None
    stub_tok_mod = ModuleType("verl.utils.tokenizer.tokenizer")
    stub_tok_mod.hf_tokenizer = orig_hf_tok
    stub_tok_mod.hf_processor = orig_hf_proc
    stub_tok_pkg = ModuleType("verl.utils.tokenizer")
    stub_tok_pkg.hf_tokenizer = orig_hf_tok
    stub_tok_pkg.hf_processor = orig_hf_proc
    stub_tok_pkg.tokenizer = stub_tok_mod
    stub_utils = ModuleType("verl.utils")
    stub_utils.tokenizer = stub_tok_pkg
    stub_verl = ModuleType("verl")
    stub_verl.utils = stub_utils
    for mod_name, mod in (
        ("verl", stub_verl),
        ("verl.utils", stub_utils),
        ("verl.utils.tokenizer", stub_tok_pkg),
        ("verl.utils.tokenizer.tokenizer", stub_tok_mod),
    ):
        monkeypatch.setitem(sys.modules, mod_name, mod)

    assert patch_verl_deepseek_v41_hf_tokenizer() is True
    assert patch_verl_deepseek_v41_hf_processor() is True

    tok = stub_tok_mod.hf_tokenizer(str(ckpt_dir))
    assert tok.bos_token_id == 0
    assert tok.eos_token_id == 1
    assert tok.pad_token_id == 2

    proc = stub_tok_mod.hf_processor(str(ckpt_dir))
    assert isinstance(proc, DeepseekV41VerlProcessor)
    assert proc.image_token == DEEPSEEK_V41_IMAGE_TOKEN
    assert proc.image_token_id == DEEPSEEK_V41_IMAGE_TOKEN_ID

    img = _synthetic_pil(126, 84)
    out = proc(text=f"hello {DEEPSEEK_V41_IMAGE_TOKEN} world", images=[img], return_tensors="pt")
    assert out["pixel_values"].dtype is torch.bfloat16
    assert out["pixel_values"].shape[1:] == (3, 14, 14)
    grid = out["image_grid_thw"][0].tolist()
    assert grid[0] == 1 and grid[1] * grid[2] == out["pixel_values"].shape[0]
    n_img_tokens = int((out["input_ids"][0] == DEEPSEEK_V41_IMAGE_TOKEN_ID).sum().item())
    n_llm_h, n_llm_w = deepseek_v41_llm_grid(grid[1] * 14, grid[2] * 14)
    assert n_img_tokens == num_deepseek_v41_image_tokens(n_llm_h, n_llm_w)
    assert torch.equal(out["image_mask"], out["token_types"] >= 0)
    assert int(out["image_mask"].sum().item()) == n_img_tokens

    # Non-DeepSeek-V4.1 paths fall through cleanly to original hooks
    other_dir = tmp_path / "other_model"
    other_dir.mkdir()
    (other_dir / "config.json").write_text(json.dumps({"model_type": "qwen2"}), encoding="utf-8")
    assert stub_tok_mod.hf_processor(str(other_dir)) is None

    # pad_token_id=None must fall back to PAD=2, never BOS=0
    class _NoPadTok:
        bos_token_id = 0
        eos_token_id = 1
        pad_token_id = None

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            del add_special_tokens
            return [3 + i for i, _ in enumerate(text.split())]

    no_pad_proc = DeepseekV41VerlProcessor(_NoPadTok())
    no_pad_proc.tokenizer.pad_token_id = None
    batch_out = no_pad_proc(text=["a", "a b c"], return_tensors="pt")
    assert batch_out["input_ids"][0].tolist() == [3, 2, 2]
    assert batch_out["attention_mask"][0].tolist() == [1, 0, 0]


def test_patch_verl_deepseek_v41_vllm_runtime_and_compile_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify vLLMHttpServer._preprocess_engine_kwargs enforces mode=3, FULL_AND_PIECEWISE, sleep_preserve, & load_format."""
    stub_vllm_async = ModuleType("verl.workers.rollout.vllm_rollout.vllm_async_server")

    class _FakeServer:
        def __init__(self, hf_config: Any) -> None:
            self.model_config = SimpleNamespace(hf_config=hf_config)

        def _preprocess_engine_kwargs(self, engine_kwargs: dict[str, Any]) -> None:
            engine_kwargs.setdefault("_base_called", True)

    stub_vllm_async.vLLMHttpServer = _FakeServer
    for name in (
        "verl",
        "verl.workers",
        "verl.workers.rollout",
        "verl.workers.rollout.vllm_rollout",
        "verl.workers.rollout.vllm_rollout.vllm_async_server",
    ):
        monkeypatch.setitem(
            sys.modules,
            name,
            stub_vllm_async if name.endswith("vllm_async_server") else ModuleType(name),
        )
    sys.modules["verl.workers.rollout.vllm_rollout"].vllm_async_server = stub_vllm_async

    assert patch_verl_deepseek_v41_vllm_runtime(fp8_w8a8=True) is True

    dsv41_cfg = SimpleNamespace(
        model_type="deepseek_v41",
        text_config=SimpleNamespace(engram_layer_ids=[1, 14]),
        vision_config=SimpleNamespace(num_hidden_layers=32),
    )
    srv = _FakeServer(dsv41_cfg)
    ek: dict[str, Any] = {"load_format": "auto", "compilation_config": {}}
    srv._preprocess_engine_kwargs(ek)
    assert ek["_base_called"] is True
    assert ek["dtype"] == "bfloat16"
    assert ek["kv_cache_dtype"] == "bfloat16"
    assert ek["enforce_eager"] is False
    assert ek["additional_config"]["deepseek_v41_fp8_w8a8"] is True
    assert ek["additional_config"]["deepseek_v41_fp8_use_ue8m0"] is True
    cc = ek["compilation_config"]
    assert cc["mode"] == 3 and cc["backend"] == "inductor" and cc["cudagraph_mode"] == "FULL_AND_PIECEWISE"
    assert DEEPSEEK_V41_ATTN_SPLITTING_OP in cc["splitting_ops"]
    assert DEEPSEEK_V41_ENGRAM_HASH_SPLITTING_OP in cc["splitting_ops"]

    # Fail closed on eager, PP>1, speculative_config, or load_format='dummy'
    with pytest.raises(RuntimeError, match="CUDA Graphs"):
        srv._preprocess_engine_kwargs({"enforce_eager": True})
    with pytest.raises(RuntimeError, match="PP=1"):
        srv._preprocess_engine_kwargs({"pipeline_parallel_size": 2})
    with pytest.raises(RuntimeError, match="speculative"):
        srv._preprocess_engine_kwargs({"speculative_config": {"method": "mtp"}})
    with pytest.raises(RuntimeError, match="load_format='auto'"):
        srv._preprocess_engine_kwargs({"load_format": "dummy"})

    # Non-DeepSeek-V4.1 configs pass through untouched
    other_srv = _FakeServer(SimpleNamespace(model_type="qwen2"))
    other_ek: dict[str, Any] = {"enforce_eager": True, "load_format": "dummy"}
    other_srv._preprocess_engine_kwargs(other_ek)
    assert other_ek == {"enforce_eager": True, "load_format": "dummy", "_base_called": True}

    # Direct compilation policy helper check
    direct_cc = build_deepseek_v41_compilation_config({})
    assert direct_cc["mode"] == 3 and direct_cc["cudagraph_mode"] == "FULL_AND_PIECEWISE"


# ---------------------------------------------------------------------------
# 5. DeepseekV41VeOmniInvariantTaskRunner & entry/rl/main.py dispatch
# ---------------------------------------------------------------------------


def test_deepseek_v41_task_runner_and_entry_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify TaskRunnerV1 subclassing, TP==EP/load_format checks, and entry.rl.main dispatch."""
    if importlib.util.find_spec("verl") is None or importlib.util.find_spec("ray") is None:
        return

    from verl.trainer import main_ppo as upstream_main_ppo
    from invariant_kernel.integrations.veomni import main_ppo as veomni_main_ppo

    v1_base = veomni_main_ppo._unwrap_ray_actor_class(upstream_main_ppo.TaskRunnerV1)
    dsv41_cls = veomni_main_ppo._unwrap_ray_actor_class(
        veomni_main_ppo.DeepseekV41VeOmniInvariantTaskRunner
    )
    assert issubclass(dsv41_cls, v1_base)

    calls: list[str] = []
    stub_veomni_dsv41 = ModuleType("invariant_kernel.integrations.veomni.deepseek_v41")
    stub_veomni_dsv41.apply_deepseek_v41_veomni_verl_patches = (
        lambda *, fp8_w8a8=False: calls.append(f"dsv41_patches:fp8={fp8_w8a8}")
    )
    monkeypatch.setitem(
        sys.modules, "invariant_kernel.integrations.veomni.deepseek_v41", stub_veomni_dsv41
    )
    monkeypatch.setattr(v1_base, "run", lambda self, cfg: calls.append("v1_run") or "ok")
    monkeypatch.setattr(
        veomni_main_ppo,
        "check_rollout_sampling",
        lambda rollout, name: calls.append(f"sampling:{name}"),
    )
    monkeypatch.setattr(
        veomni_main_ppo, "install_rl_gate1_capture", lambda slug: calls.append(f"gate1:{slug}")
    )
    monkeypatch.setattr(
        "invariant_kernel.integrations.verl.vllm_compat.install_verl_vllm_deepseek_v41_compatibility",
        lambda *, fp8_w8a8=False: calls.append(f"vllm_compat:fp8={fp8_w8a8}") or {},
    )

    cfg_fp8 = _make_dsv41_config(tp=8, ep=8, load_format="auto")
    assert dsv41_cls().run(cfg_fp8) == "ok"
    assert calls == [
        "sampling:DeepSeek-V4.1",
        "vllm_compat:fp8=True",
        "dsv41_patches:fp8=True",
        "gate1:deepseek_v41",
        "v1_run",
    ]
    assert cfg_fp8.actor_rollout_ref.model.override_config["_deepseek_v41_rollout_tp_tree_leaves"] == 8
    assert cfg_fp8.actor_rollout_ref.model.override_config["_deepseek_v41_rollout_ep_tree_leaves"] == 8

    # Reject V0 config
    with pytest.raises(RuntimeError, match="trainer.use_v1=true"):
        dsv41_cls().run(_make_dsv41_config(use_v1=False))

    # Verify entry.rl.main._dispatch_to_verl routes deepseek_v41_tierb_fp8_8gpu cleanly
    if importlib.util.find_spec("omegaconf") is None:
        return
    import ray

    composed = compose_recipe("deepseek_v41_tierb_fp8_8gpu", arm="invariant_veomni_fp8")
    captured: dict[str, Any] = {}
    monkeypatch.setattr(ray, "is_initialized", lambda: False)
    monkeypatch.setattr(
        "invariant_kernel.integrations.verl.gate1.install_rl_gate1_capture",
        lambda slug: captured.setdefault("gate1", slug),
    )
    monkeypatch.setattr(
        upstream_main_ppo,
        "run_ppo",
        lambda merged, task_runner_class: captured.update(
            {"config": merged, "task_runner_class": task_runner_class}
        ),
    )
    _dispatch_to_verl(composed)
    assert captured["task_runner_class"] is veomni_main_ppo.DeepseekV41VeOmniInvariantTaskRunner
    assert captured["gate1"] == "deepseek_v41"
    assert (
        captured["config"].actor_rollout_ref.model.override_config[
            "_deepseek_v41_rollout_tp_tree_leaves"
        ]
        == 8
    )


# ---------------------------------------------------------------------------
# 6. TinyModelSpec & vllm_compat entry sanity
# ---------------------------------------------------------------------------


def test_deepseek_v41_tiny_model_spec_contract() -> None:
    """Verify DEEPSEEK_V41_TINY_SPEC is registered and matches frozen production geometry."""
    names = [s.name for s in REGISTERED_SPECS]
    assert "deepseek_v41" in names
    assert DEEPSEEK_V41_TINY_SPEC.scoring_kwarg == "_deepseek_v41_scoring"
    assert DEEPSEEK_V41_TINY_SPEC.scoring_result_key == "deepseek_v41_scores"

    cfg = DEEPSEEK_V41_TINY_SPEC.build_config()
    assert is_deepseek_v41_config(cfg)
    spec = resolve_deepseek_v41_spec(cfg)
    assert spec.hidden_size == 5120 and spec.head_dim == 512 and spec.o_groups == 8

    vk = DEEPSEEK_V41_TINY_SPEC.vllm_engine_kwargs(Path("/tmp/nonexistent_dsv41"))
    assert vk["load_format"] == "auto"
    assert vk["dtype"] == "bfloat16" and vk["kv_cache_dtype"] == "bfloat16"
    assert vk["compilation_config"]["mode"] == 3
    assert vk["compilation_config"]["cudagraph_mode"] == "FULL_AND_PIECEWISE"
    assert DEEPSEEK_V41_ATTN_SPLITTING_OP in vk["compilation_config"]["splitting_ops"]
    assert DEEPSEEK_V41_ENGRAM_HASH_SPLITTING_OP in vk["compilation_config"]["splitting_ops"]

    # Unmocked GATE1_MODELS registration check (prevents live RL launch ValueError)
    from invariant_kernel.integrations.verl.gate1 import GATE1_MODELS, resolve_model

    assert "deepseek_v41" in GATE1_MODELS
    assert resolve_model("deepseek_v41").slug == "deepseek_v41"

    # Smoke check idempotent top-level helper import
    status = install_verl_vllm_deepseek_v41_compatibility(fp8_w8a8=False)
    assert isinstance(status, dict) and "vllm_runtime_patched" in status
