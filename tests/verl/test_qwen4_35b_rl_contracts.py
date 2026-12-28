# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Hermetic CPU anti-regression contracts for Qwen4-35B-A3B RL wiring.

Locks three operational invariants uncovered during Qwen4-35B-A3B Stage 4 RL:
1. ``configs/rl/models/qwen4_35b.yaml`` (and every composed Qwen4-35B-A3B RL
   recipe) sets ``actor_rollout_ref.rollout.load_format: auto`` because
   ``_QWEN4_35B_SPEC`` / ``_QWEN4_35B_FP8_SPEC`` use ``export_trainable_only=True``.
2. ``patch_verl_qwen4_hf_processor_module`` recovers VeRL's
   ``skip_special_tokens=True`` multimodal extraction (which strips
   ``<|image_pad|>`` / ``<|video_pad|>``) via ``Qwen4VLProcessor``'s
   ``input_ids`` path without altering explicit-placeholder or text-only calls.
3. Under ``VLLM_BATCH_INVARIANT=0``, ``_install_qwen4_native_vllm_bridge_hook``
   and ``integrations/vllm/qwen3_8/tp.py:register`` install strictly the
   zero-arithmetic ``Qwen4Moe* -> Qwen4Exp*`` architecture alias without
   patching any native operator.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
import yaml

from entry.rl.main import CONFIGS_RL_ROOT, compose_recipe

REPO_ROOT = Path(__file__).resolve().parents[2]
QWEN4_35B_RECIPES: tuple[str, ...] = (
    "qwen4_35b_geo3k",
    "qwen4_35b_geo3k_fp8",
    "qwen4_35b_dapo",
    "qwen4_35b_dapo_fp8",
)


def test_qwen4_35b_model_config_requires_load_format_auto() -> None:
    """export_trainable_only=True requires rollout load_format='auto' across all Qwen4-35B recipes."""
    from invariant_kernel.integrations.veomni.qwen3_8 import (
        _QWEN4_35B_FP8_SPEC,
        _QWEN4_35B_SPEC,
    )

    assert _QWEN4_35B_SPEC.export_trainable_only is True
    assert _QWEN4_35B_FP8_SPEC.export_trainable_only is True

    model_yaml_path = CONFIGS_RL_ROOT / "models" / "qwen4_35b.yaml"
    raw_model = yaml.safe_load(model_yaml_path.read_text(encoding="utf-8"))
    assert raw_model["actor_rollout_ref"]["rollout"]["load_format"] == "auto"

    for recipe_name in QWEN4_35B_RECIPES:
        recipe_path = CONFIGS_RL_ROOT / "recipes" / f"{recipe_name}.yaml"
        assert recipe_path.is_file(), f"Missing Qwen4-35B recipe: {recipe_path}"
        for arm in (
            "native_veomni",
            "native_veomni_tis",
            "native_veomni_sc",
            "invariant_veomni",
            "invariant_veomni_fp8",
        ):
            composed = compose_recipe(recipe_path, arm=arm)
            rollout = composed.config["actor_rollout_ref"]["rollout"]
            actor = composed.config["actor_rollout_ref"]["actor"]
            vllm_kwargs = rollout["engine_kwargs"]["vllm"]
            assert rollout["load_format"] == "auto", f"{recipe_name} x {arm} lost load_format=auto"
            assert rollout["tensor_model_parallel_size"] == 1
            assert actor["veomni"]["expert_parallel_size"] == 1
            assert vllm_kwargs["cpu_offload_gb"] == 48
            assert vllm_kwargs["cpu_offload_params"] == ["ngram_embedding"]
            if arm.startswith("invariant_"):
                assert vllm_kwargs["compilation_config"]["mode"] == 3
                assert vllm_kwargs["compilation_config"]["cudagraph_mode"] == "FULL_AND_PIECEWISE"


def test_qwen4_vl_processor_recovers_stripped_special_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Qwen4VLProcessor wrapper recovers VeRL skip_special_tokens=True visual extraction."""
    from invariant_kernel.integrations.transformers.qwen3_8 import (
        qwen4_moe_bridge as hf_bridge,
    )
    from invariant_kernel.integrations.verl.qwen3_8.worker import (
        patch_verl_qwen4_hf_processor_module,
    )

    monkeypatch.setattr(hf_bridge, "install_hf_qwen4_moe_bridge", lambda: True)

    calls: list[dict[str, Any]] = []

    class Qwen4VLProcessor:
        image_token = "<|image_pad|>"
        video_token = "<|video_pad|>"
        image_token_id = 248056
        video_token_id = 248057

        def __call__(
            self,
            images=None,
            text=None,
            videos=None,
            input_ids=None,
            **kwargs: Any,
        ) -> dict[str, Any]:
            # Mirror real Qwen4VLProcessor strict placeholder count validation when
            # input_ids is omitted and text has stripped special tokens.
            if input_ids is None and text is not None:
                texts = list(text) if isinstance(text, (list, tuple)) else [text]
                if images is not None:
                    img_count = len(images) if isinstance(images, (list, tuple)) else 1
                    pad_count = sum(t.count(self.image_token) for t in texts if isinstance(t, str))
                    if pad_count != img_count:
                        raise ValueError(
                            f"Mismatch between image placeholders ({pad_count}) and images ({img_count})"
                        )
                if videos is not None:
                    vid_count = len(videos) if isinstance(videos, (list, tuple)) else 1
                    pad_count = sum(t.count(self.video_token) for t in texts if isinstance(t, str))
                    if pad_count != vid_count:
                        raise ValueError(
                            f"Mismatch between video placeholders ({pad_count}) and videos ({vid_count})"
                        )
            record = {
                "images": images,
                "text": text,
                "videos": videos,
                "input_ids": input_ids,
                "kwargs": kwargs,
            }
            calls.append(record)
            return {
                "pixel_values": "mock_pixels",
                "image_grid_thw": [[1, 2, 2]],
                "input_ids": input_ids,
            }

    fake_cfg = SimpleNamespace(
        model_type="qwen4_exp",
        text_config=SimpleNamespace(hidden_size=2048),
    )

    if importlib.util.find_spec("transformers") is not None:
        import transformers
        from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpModel

        monkeypatch.setattr(
            transformers.AutoProcessor,
            "from_pretrained",
            classmethod(lambda cls, *a, **kw: Qwen4VLProcessor()),
        )
        monkeypatch.setattr(
            transformers.AutoConfig,
            "from_pretrained",
            classmethod(lambda cls, *a, **kw: fake_cfg),
        )
        expected_rope_fn = Qwen4ExpModel.get_rope_index
    else:
        fake_transformers = ModuleType("transformers")

        class _FakePreTrainedTokenizerBase:
            pass

        class _FakeAutoProcessor:
            @classmethod
            def from_pretrained(cls, *a: Any, **kw: Any) -> Qwen4VLProcessor:
                return Qwen4VLProcessor()

        class _FakeAutoConfig:
            @classmethod
            def from_pretrained(cls, *a: Any, **kw: Any) -> SimpleNamespace:
                return fake_cfg

        class _FakeQwen4ExpModel:
            def get_rope_index(self, *a: Any, **kw: Any) -> str:
                return "rope_ok"

        fake_transformers.AutoConfig = _FakeAutoConfig  # type: ignore[attr-defined]
        fake_transformers.AutoProcessor = _FakeAutoProcessor  # type: ignore[attr-defined]
        fake_transformers.PreTrainedTokenizerBase = _FakePreTrainedTokenizerBase  # type: ignore[attr-defined]

        fake_models = ModuleType("transformers.models")
        fake_q4 = ModuleType("transformers.models.qwen4_exp")
        fake_q4_mod = ModuleType("transformers.models.qwen4_exp.modeling_qwen4_exp")
        fake_q4_mod.Qwen4ExpModel = _FakeQwen4ExpModel  # type: ignore[attr-defined]

        monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
        monkeypatch.setitem(sys.modules, "transformers.models", fake_models)
        monkeypatch.setitem(sys.modules, "transformers.models.qwen4_exp", fake_q4)
        monkeypatch.setitem(
            sys.modules, "transformers.models.qwen4_exp.modeling_qwen4_exp", fake_q4_mod
        )
        expected_rope_fn = _FakeQwen4ExpModel.get_rope_index

    fake_tok_mod = ModuleType("fake_verl_tokenizer_mod")
    fake_tok_mod.hf_processor = lambda *a, **kw: None  # type: ignore[attr-defined]
    patch_verl_qwen4_hf_processor_module(fake_tok_mod)
    # Re-applying must remain idempotent.
    patch_verl_qwen4_hf_processor_module(fake_tok_mod)

    proc = fake_tok_mod.hf_processor("/fake/qwen4_35b", trust_remote_code=True)
    assert isinstance(proc, Qwen4VLProcessor)
    assert proc.get_rope_index.__func__ is expected_rope_fn
    assert getattr(Qwen4VLProcessor.__call__, "_qwen4_verl_call_patched", False) is True

    # 1. Stripped <|image_pad|> from VeRL skip_special_tokens=True recovers via input_ids.
    out_img = proc(text=["solve the geometry problem"], images=["img1", "img2"], return_tensors="pt")
    assert out_img["pixel_values"] == "mock_pixels"
    assert calls[-1]["text"] is None
    assert calls[-1]["input_ids"] == [[248056, 248056]]
    assert calls[-1]["images"] == ["img1", "img2"]

    # 2. Mixed single image + video with stripped special tokens synthesizes both token IDs.
    proc(text="describe clip", images="img1", videos=["vid1"], return_tensors="pt")
    assert calls[-1]["text"] is None
    assert calls[-1]["input_ids"] == [[248056, 248057]]

    # 3. Normal prompt with explicit <|image_pad|> passes through unmodified.
    proc(text=["<|image_pad|> solve"], images=["img1"], return_tensors="pt")
    assert calls[-1]["text"] == ["<|image_pad|> solve"]
    assert calls[-1]["input_ids"] is None

    # 4. Text-only prompt passes through unmodified.
    proc(text=["pure text prompt"], return_tensors="pt")
    assert calls[-1]["text"] == ["pure text prompt"]
    assert calls[-1]["images"] is None
    assert calls[-1]["input_ids"] is None

    # 5. Caller-provided input_ids passes through unmodified.
    proc(text=["ignored"], images=["img1"], input_ids=[[248056]], return_tensors="pt")
    assert calls[-1]["text"] == ["ignored"]
    assert calls[-1]["input_ids"] == [[248056]]

    # 6. Partial-placeholder mixed-modality mistakes MUST raise instead of discarding text.
    with pytest.raises(ValueError, match="video placeholders"):
        proc(
            text=["<|image_pad|> describe the clip"],
            images=["img1"],
            videos=["vid1"],
            return_tensors="pt",
        )
    with pytest.raises(ValueError, match="image placeholders"):
        proc(
            text=["<|video_pad|> describe the frame"],
            images=["img1"],
            videos=["vid1"],
            return_tensors="pt",
        )


def test_qwen4_native_vllm_bridge_hook_zero_arithmetic_alias(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """VLLM_BATCH_INVARIANT=0 installs only the zero-arithmetic Qwen4Moe* alias."""
    import os

    from invariant_kernel.integrations.veomni import verl_default
    from invariant_kernel.integrations.vllm.qwen3_8 import (
        qwen4_moe_bridge as vllm_bridge,
        tp as q38_tp,
    )

    # Part A: _install_qwen4_native_vllm_bridge_hook on a synthetic vLLMHttpServer.
    bridge_calls: list[str] = []
    monkeypatch.setattr(
        vllm_bridge,
        "install_vllm_qwen4_moe_bridge",
        lambda: (bridge_calls.append("bridge"), True)[1],
    )

    fake_srv_mod = ModuleType("verl.workers.rollout.vllm_rollout.vllm_async_server")

    class _FakeHttpServer:
        def __init__(self, hf_config: Any) -> None:
            self.model_config = SimpleNamespace(hf_config=hf_config)

        def _preprocess_engine_kwargs(self, engine_kwargs: dict[str, Any]) -> None:
            engine_kwargs["orig_seen"] = True

    fake_srv_mod.vLLMHttpServer = _FakeHttpServer  # type: ignore[attr-defined]
    monkeypatch.setitem(
        sys.modules, "verl.workers.rollout.vllm_rollout.vllm_async_server", fake_srv_mod
    )
    for parent in (
        "verl",
        "verl.workers",
        "verl.workers.rollout",
        "verl.workers.rollout.vllm_rollout",
    ):
        if parent not in sys.modules:
            monkeypatch.setitem(sys.modules, parent, ModuleType(parent))
    monkeypatch.setattr(
        sys.modules["verl.workers.rollout.vllm_rollout"],
        "vllm_async_server",
        fake_srv_mod,
        raising=False,
    )

    verl_default._install_qwen4_native_vllm_bridge_hook()

    q4_cfg = SimpleNamespace(
        model_type="qwen4_moe",
        text_config=SimpleNamespace(hidden_size=2048),
    )
    other_cfg = SimpleNamespace(model_type="qwen3_5_moe")

    # Non-Qwen4 config must not touch VLLM_PLUGINS or install Qwen4 bridge.
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "0")
    monkeypatch.delenv("VLLM_PLUGINS", raising=False)
    ek_other: dict[str, Any] = {}
    _FakeHttpServer(other_cfg)._preprocess_engine_kwargs(ek_other)
    assert ek_other["orig_seen"] is True
    assert "VLLM_PLUGINS" not in os.environ
    assert bridge_calls == []

    # Qwen4 config under VLLM_BATCH_INVARIANT=0 with empty VLLM_PLUGINS sets alias plugin.
    ek_q4: dict[str, Any] = {}
    _FakeHttpServer(q4_cfg)._preprocess_engine_kwargs(ek_q4)
    assert ek_q4["orig_seen"] is True
    assert os.environ.get("VLLM_PLUGINS") == "invariant_kernel_qwen38"
    assert len(bridge_calls) == 1

    # Unset VLLM_BATCH_INVARIANT must default to "0" when injecting the alias plugin
    # so tp.register() does not early-return on None.
    monkeypatch.delenv("VLLM_BATCH_INVARIANT", raising=False)
    monkeypatch.delenv("VLLM_PLUGINS", raising=False)
    _FakeHttpServer(q4_cfg)._preprocess_engine_kwargs({})
    assert os.environ.get("VLLM_BATCH_INVARIANT") == "0"
    assert os.environ.get("VLLM_PLUGINS") == "invariant_kernel_qwen38"

    # Explicit VLLM_PLUGINS is never overwritten.
    monkeypatch.setenv("VLLM_PLUGINS", "custom_plugin")
    _FakeHttpServer(q4_cfg)._preprocess_engine_kwargs({})
    assert os.environ.get("VLLM_PLUGINS") == "custom_plugin"

    # Part B: tp.register() under VLLM_BATCH_INVARIANT=0 installs ONLY the architecture alias.
    bridge_calls.clear()
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "0")
    monkeypatch.setattr(q38_tp, "_has_qwen38_vllm_model", lambda: True)

    def _forbid(*_a: Any, **_kw: Any) -> None:
        raise AssertionError("Invariant operator patcher must NOT run when VLLM_BATCH_INVARIANT=0")

    monkeypatch.setattr(q38_tp, "install_qwen38_torch_compile_vllm", _forbid)
    q38_tp.register()
    assert bridge_calls == ["bridge"]


def test_qwen4_35b_moe_allowed_ep_tree_leaves_matches_kernels() -> None:
    """HF MoE installer admits strictly (0, 4, 8) for Qwen4-35B (matching moe_complete/moe_fp8)."""
    import torch

    from invariant_kernel.integrations.transformers.qwen3_8.modeling import (
        install_qwen38_moe_hf_forward,
    )
    from invariant_kernel.kernels.qwen38.spec import QWEN4_35B_A3B_SPEC

    empty_model = torch.nn.Module()
    for good_leaves in (0, 4, 8):
        summary = install_qwen38_moe_hf_forward(
            empty_model,
            strict=False,
            ep_tree_leaves=good_leaves,
            spec=QWEN4_35B_A3B_SPEC,
        )
        assert summary["ep_tree_leaves"] == good_leaves

    for bad_leaves in (1, 2, 16, True):
        with pytest.raises(ValueError, match=r"ep_tree_leaves in \(0, 4, 8\)"):
            install_qwen38_moe_hf_forward(
                empty_model,
                strict=False,
                ep_tree_leaves=bad_leaves,  # type: ignore[arg-type]
                spec=QWEN4_35B_A3B_SPEC,
            )


def test_qwen4_veomni_bridge_fixes_upstream_no_split_modules_typo() -> None:
    """Upstream VeOmni leaves Qwen4ExpForConditionalGeneration._no_split_modules=None
    and typos Qwen4ExpModel._no_split_modules as Qwen4ExpDecoderLayer. The shared
    bridge must normalize both to include Qwen4ExpTextDecoderLayer so FSDP2 shards
    decoder layers and applies MixedPrecisionPolicy bf16 input casting on native arms.
    """
    from invariant_kernel.integrations.veomni._common import (
        install_qwen4_moe_veomni_verl_bridges,
    )

    install_qwen4_moe_veomni_verl_bridges()
    from veomni.models.transformers.qwen4_exp.modeling_qwen4_exp import (
        Qwen4ExpForConditionalGeneration,
        Qwen4ExpModel,
    )

    assert "Qwen4ExpTextDecoderLayer" in (
        Qwen4ExpForConditionalGeneration._no_split_modules or []
    )
    assert "Qwen4ExpVisionBlock" in (
        Qwen4ExpForConditionalGeneration._no_split_modules or []
    )
    assert "Qwen4ExpTextDecoderLayer" in (Qwen4ExpModel._no_split_modules or [])


def test_qwen4_native_ple_dtype_guard_preserves_bf16_under_autocast() -> None:
    """Verify _preserve_qwen4_native_ple_dtype prevents autocast fp32 promotion."""
    import torch

    from invariant_kernel.integrations.veomni.verl_default import (
        _preserve_qwen4_native_ple_dtype,
    )

    class _FakePle:
        def forward(self, hidden_states):
            # Simulate upstream .sum() promotion to fp32 under autocast.
            return hidden_states.float()

    ple = _FakePle()
    fake_model = SimpleNamespace(
        model=SimpleNamespace(
            language_model=SimpleNamespace(
                layers=[SimpleNamespace(ple=None), SimpleNamespace(ple=ple)]
            )
        )
    )
    assert _preserve_qwen4_native_ple_dtype(fake_model) == 1
    # Idempotent on re-invocation.
    assert _preserve_qwen4_native_ple_dtype(fake_model) == 0
    x = torch.randn(2, 4, dtype=torch.bfloat16)
    out = ple.forward(x)
    assert out.dtype == torch.bfloat16


def test_qwen4_native_tilelang_qsa_selector_enables_tilelang_when_installed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify verl_default upgrades omitted eager QSA to VeOmni's native tilelang backend."""
    import importlib.util

    import verl.workers.engine.veomni.transformer_impl as veomni_ti

    from invariant_kernel.integrations.veomni.verl_default import (
        _install_qwen4_native_tilelang_qsa_selector,
    )

    fake_ops = SimpleNamespace(qsa_attention_implementation="eager")
    monkeypatch.setattr(veomni_ti, "_build_ops_implementation_config", lambda _cfg: fake_ops)
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object() if name == "tilelang" else None)

    _install_qwen4_native_tilelang_qsa_selector()
    res = veomni_ti._build_ops_implementation_config(SimpleNamespace())
    assert res.qsa_attention_implementation == "tilelang"


def test_qwen4_native_vllm_hook_preserves_frozen_vit_and_ple_across_sleep(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify native vLLMHttpServer._preprocess_engine_kwargs sets sleep_preserve_parameter_names."""
    import sys
    from types import ModuleType

    from invariant_kernel.integrations.verl import sleep_preserve
    from invariant_kernel.integrations.verl.qwen3_8 import worker as q38_worker
    from invariant_kernel.integrations.veomni.verl_default import (
        _install_qwen4_native_vllm_bridge_hook,
    )

    class _FakeServer:
        def __init__(self) -> None:
            self.model_config = SimpleNamespace(
                hf_config=SimpleNamespace(
                    model_type="qwen4_moe",
                    language_model_only=False,
                    text_config=SimpleNamespace(ple_layer_ids=[2]),
                )
            )

        def _preprocess_engine_kwargs(self, engine_kwargs: dict) -> None:
            pass

    fake_mod = ModuleType("verl.workers.rollout.vllm_rollout.vllm_async_server")
    fake_mod.vLLMHttpServer = _FakeServer
    monkeypatch.setitem(sys.modules, "verl.workers.rollout.vllm_rollout.vllm_async_server", fake_mod)
    if "verl.workers.rollout.vllm_rollout" in sys.modules:
        monkeypatch.setattr(sys.modules["verl.workers.rollout.vllm_rollout"], "vllm_async_server", fake_mod, raising=False)
    monkeypatch.setattr(q38_worker, "_vllm_supports_sleep_preserve_parameter_names", lambda: True)
    monkeypatch.setattr(sleep_preserve, "vllm_supports_sleep_preserve_parameter_names", lambda: True)
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "0")
    monkeypatch.setenv("VLLM_PLUGINS", "")

    _install_qwen4_native_vllm_bridge_hook()
    ek = {"cpu_offload_gb": 48, "cpu_offload_params": ["ngram_embedding"]}
    _FakeServer()._preprocess_engine_kwargs(ek)
    preserved = ek.get("sleep_preserve_parameter_names", [])
    assert "visual.*" in preserved
    assert "*.ple.kv_proj.*" in preserved
    assert "*.ple.conv1d.*" in preserved


def test_qwen4_vllm_bridge_protects_model_state_across_level2_sleep(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify install_vllm_qwen4_moe_bridge wraps Qwen4ExpModelState.__init__ in runtime_sleep_pool_context."""
    from contextlib import contextmanager
    from types import ModuleType

    from invariant_kernel.integrations.vllm import gdn_v2_common
    from invariant_kernel.integrations.vllm.qwen3_8 import qwen4_moe_bridge

    entered: list[Any] = []

    @contextmanager
    def _fake_pool(vllm_cfg: Any = None):
        entered.append(vllm_cfg)
        yield

    class _FakeModelState:
        def __init__(self, vllm_config: Any) -> None:
            self.vllm_config = vllm_config

    fake_ms_mod = ModuleType("vllm.models.qwen4_exp.nvidia.model_state")
    fake_ms_mod.Qwen4ExpModelState = _FakeModelState
    monkeypatch.setattr(gdn_v2_common, "runtime_sleep_pool_context", _fake_pool)

    assert gdn_v2_common.patch_qwen4_model_state_runtime_sleep_pool(fake_ms_mod) is True
    # Idempotent on re-invocation.
    assert gdn_v2_common.patch_qwen4_model_state_runtime_sleep_pool(fake_ms_mod) is True
    assert getattr(_FakeModelState.__init__, "_q38_runtime_sleep_pool_patched", False) is True

    sentinel_cfg = SimpleNamespace(tag="cfg")
    inst = _FakeModelState(sentinel_cfg)
    assert inst.vllm_config is sentinel_cfg
    assert entered == [sentinel_cfg]

    # Also verify qwen4_moe_bridge invokes the helper on live vllm.models.qwen4_exp.nvidia.model_state.
    import importlib.util

    if importlib.util.find_spec("vllm") is not None:
        monkeypatch.setattr(qwen4_moe_bridge, "_INSTALLED", False)
        assert qwen4_moe_bridge.install_vllm_qwen4_moe_bridge() is True
        from vllm.models.qwen4_exp.nvidia.model_state import Qwen4ExpModelState

        assert getattr(Qwen4ExpModelState.__init__, "_q38_runtime_sleep_pool_patched", False) is True


def test_verl_qwen4_dedup_image_tokens_collapses_consecutive_media_placeholders(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify VeRL dedup_image_tokens collapses Qwen4VLProcessor image/video runs and updates re-exports."""
    from types import ModuleType

    from invariant_kernel.integrations.verl.qwen3_8.worker import (
        patch_verl_qwen4_dedup_image_tokens_module,
    )

    orig_calls: list[tuple[list[int], Any]] = []

    def _orig_dedup(prompt_ids: list[int], processor: Any) -> list[int]:
        orig_calls.append((list(prompt_ids), processor))
        return prompt_ids

    fake_utils = ModuleType("verl.workers.rollout.utils")
    fake_utils.dedup_image_tokens = _orig_dedup  # type: ignore[attr-defined]
    fake_vllm_srv = ModuleType("verl.workers.rollout.vllm_rollout.vllm_async_server")
    fake_vllm_srv.dedup_image_tokens = _orig_dedup  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "verl.workers.rollout.utils", fake_utils)
    monkeypatch.setitem(
        sys.modules, "verl.workers.rollout.vllm_rollout.vllm_async_server", fake_vllm_srv
    )

    patch_verl_qwen4_dedup_image_tokens_module(fake_utils)
    # Idempotent on repeated application.
    patch_verl_qwen4_dedup_image_tokens_module(fake_utils)
    assert fake_vllm_srv.dedup_image_tokens is fake_utils.dedup_image_tokens

    class Qwen4VLProcessor:
        image_token_id = 248056
        video_token_id = 248057

    proc = Qwen4VLProcessor()
    # Single image run + multi-image + video run must collapse to 1 placeholder per run.
    expanded = [10, 248053, 248056, 248056, 248056, 248054, 11, 248053, 248056, 248056, 248054, 248057, 248057, 12]
    deduped = fake_vllm_srv.dedup_image_tokens(expanded, proc)
    assert deduped == [10, 248053, 248056, 248054, 11, 248053, 248056, 248054, 248057, 12]
    assert orig_calls == []

    # Adjacent image + video tokens must preserve both distinct modalities.
    assert fake_utils.dedup_image_tokens([248056, 248056, 248057, 248057], proc) == [248056, 248057]

    # Empty and non-Qwen4 processors pass through cleanly.
    assert fake_utils.dedup_image_tokens([], proc) == []
    other_proc = SimpleNamespace(image_token_id=248056)
    assert fake_utils.dedup_image_tokens([1, 248056, 248056], other_proc) == [1, 248056, 248056]
    assert len(orig_calls) == 1

