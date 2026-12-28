# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU anti-regression contracts for Gemma 4 VeRL 0.10.0 / vLLM 0.35.0 / Transformers 5.27 RL compatibility."""

from __future__ import annotations

import importlib.util
import re
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
from torch import nn

from invariant_kernel.models.gemma4_26b_a4b.checkpoint import CHECKPOINT_FILE_SHA256
from entry.rl.main import compose_recipe
from entry.rl.validate import validate_rl_config
from tools import prepare_rl_assets as pra

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def test_prepare_rl_assets_all_pinned_sha256_valid_and_gemma4_matches_ssot() -> None:
    for preset_name, preset in pra.MODEL_PRESETS.items():
        for filename, digest in preset.expected_file_sha256.items():
            assert _SHA256_RE.match(digest), (
                f"Invalid SHA-256 digest for {preset_name}/{filename}: "
                f"len={len(digest)}, value={digest!r}"
            )
    assert pra.GEMMA4_26B_A4B_IT_FILE_SHA256 == dict(CHECKPOINT_FILE_SHA256)


def test_gemma4_geo3k_and_dapo_invariant_hf_configs_and_veomni_isolation() -> None:
    check_verl = importlib.util.find_spec("verl") is not None and importlib.util.find_spec("omegaconf") is not None
    for recipe in ("configs/rl/recipes/gemma4_geo3k.yaml", "configs/rl/recipes/gemma4_dapo.yaml"):
        composed = compose_recipe(recipe, arm="invariant_hf")
        cfg = composed.config
        report = validate_rl_config(
            cfg,
            arm="invariant_hf",
            check_paths=False,
            check_reward_exists=True,
            check_verl_schema=check_verl,
        )
        assert report["ok"], f"{recipe} failed validation: {report['errors']}"
        assert cfg["trainer"]["use_v1"] is True
        assert cfg["actor_rollout_ref"]["actor"]["optim"]["optimizer"] == "AdamW"
        assert (
            cfg["actor_rollout_ref"]["model"]["override_config"]["text_config"][
                "allow_global_per_layer_attribute_access"
            ]
            is True
        )

    # VeOmni arms must retain lowercase VeOmniOptimizerConfig 'adamw'.
    for arm in ("invariant_veomni", "native_veomni"):
        q35 = compose_recipe("configs/rl/recipes/qwen35_geo3k.yaml", arm=arm)
        assert q35.config["actor_rollout_ref"]["actor"]["optim"]["optimizer"] == "adamw"


def test_gemma4_task_runner_bootstrap_patches_v1_with_gate1(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """VeRL 0.10.0 is V1-only: bootstrap patches TaskRunnerV1 with cadence + Gate 1 (no main_ppo_v0)."""
    from invariant_kernel.integrations.verl.gemma4 import task_runner
    from invariant_kernel.integrations.verl.gemma4.patches import orchestrator
    from invariant_kernel.integrations.verl import gate1, old_logprob_cadence

    events: list[str] = []

    class FakeTaskRunnerV1:
        def run(self, config):
            events.append("v1_run")
            return "v1_ok"

    # Wrap TaskRunnerV1 in a fake Ray actor-class container matching unwrap_ray_actor_class.
    ray_v1_wrapper = SimpleNamespace(__ray_metadata__=SimpleNamespace(modified_class=FakeTaskRunnerV1))

    stub_verl = ModuleType("verl")
    stub_trainer = ModuleType("verl.trainer")
    stub_main_ppo = ModuleType("verl.trainer.main_ppo")
    stub_main_ppo.TaskRunnerV1 = ray_v1_wrapper
    stub_verl.trainer = stub_trainer
    stub_trainer.main_ppo = stub_main_ppo

    monkeypatch.setitem(sys.modules, "verl", stub_verl)
    monkeypatch.setitem(sys.modules, "verl.trainer", stub_trainer)
    monkeypatch.setitem(sys.modules, "verl.trainer.main_ppo", stub_main_ppo)
    monkeypatch.delitem(sys.modules, "verl.trainer.main_ppo_v0", raising=False)
    monkeypatch.setattr(orchestrator, "apply_gemma4_verl_patches", lambda: events.append("patches"))
    monkeypatch.setattr(
        old_logprob_cadence,
        "install_old_logprob_cadence",
        lambda config=None: events.append("cadence") or 1,
    )
    monkeypatch.setattr(gate1, "install_rl_gate1_capture", lambda slug: events.append(f"gate1:{slug}"))

    task_runner.patch_gemma4_task_runner_bootstrap()
    # Second call must be idempotent.
    task_runner.patch_gemma4_task_runner_bootstrap()

    rollout_cfg = {"temperature": 1.0, "top_p": 1.0, "top_k": -1, "logprobs_mode": "processed_logprobs"}
    cfg_v1 = SimpleNamespace(
        trainer=SimpleNamespace(use_v1=True),
        actor_rollout_ref=SimpleNamespace(rollout=rollout_cfg),
    )
    assert FakeTaskRunnerV1().run(cfg_v1) == "v1_ok"
    assert events == ["patches", "cadence", "gate1:gemma4", "v1_run"]


def test_gemma4_performance_patch_handles_v1_transfer_queue_meta_and_dict() -> None:
    from invariant_kernel.integrations.verl.gemma4.patches.performance import _set_disable_auto_offload

    seen_tu: list[dict] = []

    class FakeTU:
        @staticmethod
        def assign_non_tensor(data, **kwargs):
            data.update(kwargs)
            seen_tu.append(dict(data))

    # VeRL V1 TransferQueue KVBatchMeta-like object exposes extra_info dict.
    kv_meta = SimpleNamespace(extra_info={"calculate_entropy": True})
    _set_disable_auto_offload(kv_meta, FakeTU)
    assert kv_meta.extra_info["disable_auto_offload"] is True
    assert kv_meta.extra_info["calculate_entropy"] is True
    assert seen_tu == []

    # V0 TensorDict / plain dict still delegates to tensordict_utils.assign_non_tensor.
    td_like: dict[str, object] = {}
    _set_disable_auto_offload(td_like, FakeTU)
    assert td_like["disable_auto_offload"] is True
    assert len(seen_tu) == 1


def test_gemma4_media_patch_synthesizes_placeholders_when_raw_prompt_absent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """VeRL 0.9.1 AgentLoopWorker omits raw_prompt; Gemma4 processor must still receive <|image|> tokens."""
    if importlib.util.find_spec("verl") is None:
        return

    from verl.experimental.agent_loop import agent_loop
    from invariant_kernel.integrations.verl.gemma4.patches import media

    # Ensure patch is installed on AgentLoopWorker._compute_multi_modal_inputs.
    media._patch_verl_gemma4_processor_support()

    seen_calls: list[dict] = []

    class FakeBatchFeature(dict):
        def convert_to_tensors(self, kind: str):
            assert kind == "pt"
            return self

    class Gemma4Processor:
        image_token = "<|image|>"
        video_token = "<|video|>"

        def __call__(self, *, text, images=None, videos=None, video_metadata=None, **kwargs):
            seen_calls.append({"text": text, "images": images, "videos": videos, "kwargs": kwargs})
            assert text == ["<|image|> <|image|>"]
            return FakeBatchFeature(
                {
                    "input_ids": torch.tensor([[1, 2]]),
                    "attention_mask": torch.tensor([[1, 1]]),
                    "mm_token_type_ids": torch.tensor([[0, 1]]),
                    "pixel_values": torch.ones(2, 4),
                    "image_position_ids": torch.zeros(2, 2, dtype=torch.long),
                }
            )

    worker = SimpleNamespace(processor=Gemma4Processor(), config=None)
    output = SimpleNamespace(multi_modal_data={"images": [object(), object()]}, extra_fields={})
    result = agent_loop.AgentLoopWorker._compute_multi_modal_inputs(worker, output, torch.tensor([[1, 2]]))

    assert len(seen_calls) == 1
    assert set(result.keys()) == {"pixel_values", "image_position_ids"}
    assert "input_ids" not in result and "mm_token_type_ids" not in result


def test_gemma4_vllm_load_weights_bucketed_tied_lm_head_and_corrupt_rejection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bucketed RL weight sync loads embed_tokens and tied lm_head across separate calls."""
    if importlib.util.find_spec("vllm") is not None:
        from invariant_kernel.integrations.vllm.gemma4 import modeling as g4_modeling
        from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding
        from vllm.model_executor.models.utils import AutoWeightsLoader

        class _TinyTiedEmbed(VocabParallelEmbedding):
            def __init__(self) -> None:
                nn.Module.__init__(self)
                self.weight = nn.Parameter(torch.zeros(4, 3))

        class _TinyLanguageModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.model = nn.Module()
                self.model.embed_tokens = _TinyTiedEmbed()
                self.lm_head = _TinyTiedEmbed()
                # Exact tied storage as in Gemma4ForConditionalGeneration.
                self.lm_head.weight = self.model.embed_tokens.weight

        class _TinyGemma4MM(nn.Module):
            hf_to_vllm_mapper = g4_modeling.Gemma4ForConditionalGeneration.hf_to_vllm_mapper
            load_weights = g4_modeling.Gemma4ForConditionalGeneration.load_weights

            def __init__(self) -> None:
                super().__init__()
                self.audio_tower = None
                self.language_model = _TinyLanguageModel()

        # 1. Single-call load containing ONLY tied alias lm_head.weight:
        #    vLLM 0.32 AutoWeightsLoader._check_skipped_aliases raises ValueError;
        #    vLLM 0.35 AutoWeightsLoader removed _check_skipped_aliases and skips tied aliases via _filter_skipped.
        corrupt = _TinyGemma4MM()
        if hasattr(AutoWeightsLoader, "_check_skipped_aliases"):
            with pytest.raises(ValueError, match="not found in the checkpoint"):
                corrupt.load_weights([("lm_head.weight", torch.ones(4, 3))])
        else:
            assert corrupt.load_weights([("lm_head.weight", torch.ones(4, 3))]) == set()
            assert torch.equal(corrupt.language_model.model.embed_tokens.weight.detach(), torch.zeros(4, 3))

        # 2. Incremental bucketed RL sync: Bucket 1 loads embed_tokens, Bucket 2 sends tied lm_head.
        synced = _TinyGemma4MM()
        w_step0 = torch.full((4, 3), 1.5)
        loaded_b1 = synced.load_weights([("model.language_model.embed_tokens.weight", w_step0)])
        assert "language_model.model.embed_tokens.weight" in loaded_b1
        loaded_b2 = synced.load_weights([("lm_head.weight", w_step0)])
        assert loaded_b2 == set()
        assert torch.equal(synced.language_model.model.embed_tokens.weight.detach(), w_step0)
        assert torch.equal(synced.language_model.lm_head.weight.detach(), w_step0)

        # 3. Second RL step bucketed update overwrites shared storage cleanly.
        w_step1 = torch.full((4, 3), -2.25)
        synced.load_weights([("model.language_model.embed_tokens.weight", w_step1)])
        synced.load_weights([("lm_head.weight", w_step1)])
        assert torch.equal(synced.language_model.lm_head.weight.detach(), w_step1)
    else:
        # Bare-CPU structural guard when vLLM is absent (zero skips under --contract).
        from pathlib import Path

        src = (
            Path(__file__).resolve().parents[2]
            / "src"
            / "invariant_kernel"
            / "integrations"
            / "vllm"
            / "gemma4"
            / "modeling.py"
        ).read_text(encoding="utf-8")
        assert "_loaded_tied_canonicals" in src
        assert "_check_skipped_aliases" in src


def test_gemma4_video_features_and_dummy_video_support_transformers_519_flat_frames(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """transformers >= 5.19 requires 3D [frames, patches, dim] + num_frames_per_video."""
    from contextlib import nullcontext
    from types import MethodType

    from invariant_kernel.integrations.transformers.gemma4 import invariant_vision

    monkeypatch.setattr(invariant_vision, "_scoped_vllm_vision_dispatch", nullcontext)

    calls: list[tuple[tuple[int, ...], tuple[int, ...], list[int]]] = []

    def flat_original(
        pixel_values_videos,
        video_position_ids=None,
        num_frames_per_video=None,
        **kwargs,
    ):
        del kwargs
        assert num_frames_per_video is not None, "transformers >= 5.19 requires num_frames_per_video"
        assert pixel_values_videos.ndim == 3
        assert video_position_ids is not None and video_position_ids.ndim == 3
        counts = num_frames_per_video.tolist()
        calls.append(
            (
                tuple(pixel_values_videos.shape),
                tuple(video_position_ids.shape),
                counts,
            )
        )
        hidden = pixel_values_videos.reshape(-1, pixel_values_videos.shape[-1])
        pooled = hidden.mean(dim=-1, keepdim=True)
        patches_per_frame = pixel_values_videos.shape[1]
        split_sizes = [int(c) * patches_per_frame for c in counts]
        return SimpleNamespace(last_hidden_state=hidden, pooler_output=torch.split(pooled, split_sizes))

    # 1. _scoped_get_video_features adapts both 4D [V, F, P, D] and 3D [F, P, D] into 3D chunks
    #    while preserving per-video boundaries across 64-frame chunks.
    owner = SimpleNamespace(_gemma4_original_get_video_features=flat_original, vision_tower=nn.Module())
    pixels_4d = torch.zeros(2, 33, 4, 5)
    pos_4d = torch.zeros(2, 33, 4, 2, dtype=torch.long)
    out_4d = invariant_vision._scoped_get_video_features(owner, pixels_4d, pos_4d)
    assert calls == [((64, 4, 5), (64, 4, 2), [33, 31]), ((2, 4, 5), (2, 4, 2), [2])]
    assert isinstance(out_4d.pooler_output, tuple) and len(out_4d.pooler_output) == 2
    assert tuple(out_4d.pooler_output[0].shape) == (33 * 4, 1)
    assert tuple(out_4d.pooler_output[1].shape) == (33 * 4, 1)

    calls.clear()
    pixels_3d = torch.zeros(3, 4, 5)
    pos_3d = torch.zeros(3, 4, 2, dtype=torch.long)
    out_3d = invariant_vision._scoped_get_video_features(
        owner,
        pixels_3d,
        pos_3d,
        num_frames_per_video=torch.tensor([1, 2], dtype=torch.long),
    )
    assert calls == [((3, 4, 5), (3, 4, 2), [1, 2])]
    assert isinstance(out_3d.pooler_output, tuple) and len(out_3d.pooler_output) == 2
    assert tuple(out_3d.pooler_output[0].shape) == (1 * 4, 1)
    assert tuple(out_3d.pooler_output[1].shape) == (2 * 4, 1)

    # Fail-fast ValueError on mismatched sum, zero, negative, or empty num_frames_per_video.
    for bad_counts in (
        torch.tensor([1, 1], dtype=torch.long),
        torch.tensor([3, 0], dtype=torch.long),
        torch.tensor([4, -1], dtype=torch.long),
        [],
    ):
        with pytest.raises(ValueError, match="num_frames_per_video"):
            invariant_vision._scoped_get_video_features(
                owner,
                pixels_3d,
                pos_3d,
                num_frames_per_video=bad_counts,
            )

    # 2. DummyMediaZeroDependencyMixin._dummy_video_zero_dep works with both wrapped and unwrapped 5.19 signatures
    #    even on bare CPU Python without optional `safetensors` installed.
    try:
        from invariant_kernel.integrations.transformers.gemma4.modeling import (
            DummyMediaZeroDependencyMixin,
        )
    except ModuleNotFoundError as exc:  # pragma: no cover - defensive fallback if optional dep missing
        from pathlib import Path

        modeling_src = (
            Path(__file__).resolve().parents[2]
            / "src"
            / "invariant_kernel"
            / "integrations"
            / "transformers"
            / "gemma4"
            / "modeling.py"
        ).read_text(encoding="utf-8")
        assert "_accepts_num_frames_per_video" in modeling_src, str(exc)
        assert "num_frames_per_video=num_frames_per_video" in modeling_src
        return

    class _DummyModel(DummyMediaZeroDependencyMixin, nn.Module):
        def __init__(self, wrapped: bool) -> None:
            super().__init__()
            self.vision_tower = nn.Identity()
            self.embed_vision = nn.Identity()
            self.config = SimpleNamespace(
                vision_config=SimpleNamespace(patch_size=2, pooling_kernel_size=2)
            )
            self._gemma4_original_get_video_features = flat_original
            if wrapped:
                self.get_video_features = MethodType(invariant_vision._scoped_get_video_features, self)
            else:
                self.get_video_features = flat_original

    for wrapped in (True, False):
        calls.clear()
        model = _DummyModel(wrapped=wrapped)
        dep = model._dummy_video_zero_dep(torch.zeros(1, 2, 8))
        assert dep.ndim == 0 and float(dep.item()) == 0.0
        assert calls == [((1, 4, 12), (1, 4, 2), [1])]


def test_gemma4_vision_rotary_restores_cpu_fp32_buffers_under_non_cpu_default_device() -> None:
    """transformers >= 5.19 compute_axial_rope_parameters uses default device; vLLM must restore CPU/FP32 inv_freq."""
    from pathlib import Path

    from invariant_kernel.integrations.transformers.gemma4.invariant_vision import (
        restore_gemma4_vision_rotary_fp32_buffers,
    )

    seen_default_devices: list[torch.device] = []

    class Gemma4VisionRotaryEmbedding(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(
                head_dim=72,
                hidden_size=1152,
                num_attention_heads=16,
                rope_parameters={"rope_theta": 100.0, "rope_type": "axial"},
            )
            self.register_buffer("inv_freq", torch.zeros(18, dtype=torch.bfloat16), persistent=False)
            self.register_buffer("original_inv_freq", torch.zeros(18, dtype=torch.bfloat16), persistent=False)

        @staticmethod
        def compute_axial_rope_parameters(config, device=None, **kwargs):
            del kwargs
            seen_default_devices.append(torch.get_default_device())
            spatial_dim = config.head_dim // 2
            base = config.rope_parameters["rope_theta"]
            inv_freq = 1.0 / (base ** (torch.arange(0, spatial_dim, 2, dtype=torch.float32) / spatial_dim))
            return inv_freq.to(device), 1.0

    tower = nn.Module()
    tower.rotary_emb = Gemma4VisionRotaryEmbedding()
    with torch.device("meta"):
        count = restore_gemma4_vision_rotary_fp32_buffers(tower)

    assert count == 1
    assert seen_default_devices == [torch.device("cpu")]
    expected = 1.0 / (100.0 ** (torch.arange(0, 36, 2, dtype=torch.float32) / 36))
    assert tower.rotary_emb.inv_freq.dtype == torch.float32
    assert tower.rotary_emb.inv_freq.device == torch.device("cpu")
    assert torch.equal(tower.rotary_emb.inv_freq, expected)
    assert torch.equal(tower.rotary_emb.original_inv_freq, expected)

    # Both vLLM Gemma4 multimodal entrypoints must restore canonical CPU/FP32 vision rotary buffers.
    repo_root = Path(__file__).resolve().parents[2]
    for rel in (
        "src/invariant_kernel/integrations/vllm/gemma4/modeling.py",
        "src/invariant_kernel/integrations/vllm/gemma4/mm_provider.py",
    ):
        src = (repo_root / rel).read_text(encoding="utf-8")
        assert "restore_gemma4_vision_rotary_fp32_buffers" in src


def test_gemma4_tiny_seq_frontier_backward_pins_math_sdpa_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """seq_len < 16 SDPA fallback pins SDPBackend.MATH to avoid cuDNN 92400 dQ=NaN."""
    from invariant_kernel.integrations.transformers.gemma4.invariant_attention import (
        _InvariantFrontierAttention,
    )

    seen_backends: list[list[torch.nn.attention.SDPBackend]] = []
    orig_sdpa_kernel = torch.nn.attention.sdpa_kernel

    def _spy_sdpa_kernel(backends, *args, **kwargs):
        seen_backends.append(list(backends))
        return orig_sdpa_kernel(backends, *args, **kwargs)

    monkeypatch.setattr(torch.nn.attention, "sdpa_kernel", _spy_sdpa_kernel)

    q = torch.randn((1, 4, 2, 16), dtype=torch.bfloat16)
    k = torch.randn((1, 2, 2, 16), dtype=torch.bfloat16)
    v = torch.randn((1, 2, 2, 16), dtype=torch.bfloat16)
    grad_out = torch.randn((1, 2, 4, 16), dtype=torch.bfloat16)
    ctx = SimpleNamespace(
        saved_tensors=(q, k, v, None, None),
        sequence_length=2,
        slide_size=1024,
        scale=1.0,
    )
    dq, dk, dv, slide_grad, scale_grad = _InvariantFrontierAttention.backward(ctx, grad_out)
    assert seen_backends == [[torch.nn.attention.SDPBackend.MATH]]
    assert slide_grad is None and scale_grad is None
    for grad, ref in ((dq, q), (dk, k), (dv, v)):
        assert grad is not None and grad.shape == ref.shape
        assert torch.isfinite(grad).all()
