# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

from __future__ import annotations

import asyncio
import inspect
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn


class _Qwen35RolloutConfig(SimpleNamespace):
    def get(self, key, default=None):
        return getattr(self, key, default)


class _TinyQwen35ActorModule(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([nn.Module() for _ in range(30)])
        for index, layer in enumerate(self.layers):
            layer.register_parameter(
                "A_log",
                nn.Parameter(torch.full((32,), float(index), dtype=torch.float32)),
            )


def test_qwen35_preflight_actor_offload_wraps_update_window(monkeypatch) -> None:
    pytest.importorskip("verl")
    from verl.utils import device as device_utils
    from verl.utils import memory_utils

    from invariant_kernel.integrations.verl.qwen3_5.patches import lifecycle

    events = []
    monkeypatch.setattr(
        lifecycle,
        "_validate_actor_placement",
        lambda _worker, device: events.append(("validate", device)),
    )
    monkeypatch.setattr(
        device_utils,
        "set_expandable_segments",
        lambda enabled: events.append(("expandable", enabled)),
    )
    monkeypatch.setattr(device_utils, "get_device_name", lambda: "cuda")
    monkeypatch.setattr(
        memory_utils,
        "aggressive_empty_cache",
        lambda force_sync: events.append(("empty_cache", force_sync)),
    )

    class Engine:
        _uses_fsdp2_cpu_offload_policy = False

        def __init__(self):
            self.module = _TinyQwen35ActorModule()

        def to(self, device, *, model, optimizer, grad):
            events.append(("to", device, model, optimizer, grad))

    class ActorRolloutRefWorker:
        def __init__(self):
            self.config = SimpleNamespace(
                rollout=_Qwen35RolloutConfig(
                    checkpoint_engine=SimpleNamespace(backend="naive"),
                    free_cache_engine=True,
                    preflight_actor_offload=True,
                )
            )
            self.actor = SimpleNamespace(engine=Engine())

        async def update_weights(self, global_steps=None, mode="auto"):
            events.append(("update", global_steps, mode))
            return {"published": 1}

    lifecycle._patch_actor_rollout_ref_worker_class(ActorRolloutRefWorker)
    result = asyncio.run(ActorRolloutRefWorker().update_weights(global_steps=7))

    assert result == {"published": 1}
    assert events == [
        ("validate", "cuda"),
        ("expandable", False),
        ("to", "cpu", True, True, True),
        ("empty_cache", True),
        ("validate", "cpu"),
        ("update", 7, "auto"),
        ("to", "cuda", True, True, True),
        ("validate", "cuda"),
    ]


def test_qwen35_preflight_actor_offload_is_explicit() -> None:
    from invariant_kernel.integrations.verl.qwen3_5.patches import lifecycle

    worker = SimpleNamespace()
    assert lifecycle.maybe_preflight_actor_offload(worker, mode="naive") is False
    assert (
        lifecycle.maybe_preflight_actor_offload(
            worker, mode="delta_sharded", enabled=True
        )
        is False
    )


def test_qwen35_preflight_optimizer_placement_allows_stock_cpu_step() -> None:
    from invariant_kernel.integrations.verl.qwen3_5.patches import lifecycle

    parameter = nn.Parameter(torch.ones(1))
    optimizer = torch.optim.AdamW([parameter])
    optimizer.state[parameter] = {
        "step": torch.zeros(()),
        "exp_avg": torch.zeros(1),
    }
    worker = SimpleNamespace(
        actor=SimpleNamespace(engine=SimpleNamespace(optimizer=optimizer))
    )

    with pytest.raises(RuntimeError, match="exp_avg"):
        lifecycle._validate_optimizer_placement(worker, "cuda")
    del optimizer.state[parameter]["exp_avg"]
    assert lifecycle._validate_optimizer_placement(worker, "cuda") == 1
    assert lifecycle._validate_optimizer_placement(worker, "cpu") == 1


def test_qwen35_scratch_preflight_keeps_optimizer_on_device(monkeypatch) -> None:
    pytest.importorskip("verl")
    from verl.utils import device, memory_utils
    from verl.utils.profiler import performance
    from invariant_kernel.integrations.verl.qwen3_5.patches import lifecycle

    events = []
    monkeypatch.setattr(device, "set_expandable_segments", lambda enabled: None)
    monkeypatch.setattr(performance, "log_gpu_memory_usage", lambda *args: None)
    monkeypatch.setattr(lifecycle, "_release_hf_attention_frontend_cache",
                        lambda: events.append("release") or (1, 48 << 30))
    monkeypatch.setattr(memory_utils, "aggressive_empty_cache",
                        lambda force_sync: events.append("empty"))

    class ActorRolloutRefWorker:
        config = SimpleNamespace(rollout=_Qwen35RolloutConfig(
            checkpoint_engine=SimpleNamespace(backend="naive"),
            free_cache_engine=True,
            preflight_actor_offload=False,
            preflight_release_scratch=True,
        ))

        @property
        def actor(self):
            raise AssertionError("scratch cleanup must not access model/optimizer placement")

        async def update_weights(self, global_steps=None, mode="auto"):
            events.append("wake")
            return {"published": global_steps}

    lifecycle._patch_actor_rollout_ref_worker_class(ActorRolloutRefWorker)
    assert asyncio.run(ActorRolloutRefWorker().update_weights(7)) == {"published": 7}
    assert events == ["release", "empty", "wake"]
    assert (
        lifecycle.maybe_preflight_scratch_release(
            SimpleNamespace(), mode="delta_sharded", enabled=True
        )
        is False
    )
    assert lifecycle.maybe_preflight_scratch_release(SimpleNamespace(), mode="naive") is False


def test_qwen35_preflight_releases_phase_local_hf_attention_scratch(
    monkeypatch,
) -> None:
    from invariant_kernel.integrations.verl.qwen3_5.patches import lifecycle
    from invariant_kernel.kernels.qwen35 import attention as qwen35_attention

    sentinel = SimpleNamespace(workspace_bytes=48 << 30)
    monkeypatch.setattr(qwen35_attention, "_RAGGED", {0: sentinel})

    assert lifecycle._release_hf_attention_frontend_cache() == (1, 48 << 30)
    assert qwen35_attention._RAGGED == {}


def test_qwen35_verl_serializes_explicit_chunked_prefill_false() -> None:
    pytest.importorskip("verl")
    from verl.workers.rollout.vllm_rollout import vllm_async_server

    from invariant_kernel.integrations.verl.qwen3_5.patches.vllm import (
        _patch_verl_vllm_qwen35_invariant_runtime,
    )

    _patch_verl_vllm_qwen35_invariant_runtime()
    cli = vllm_async_server.build_cli_args_from_config(
        {
            "enable_chunked_prefill": False,
            "enable_prefix_caching": True,
        }
    )

    assert "--no-enable-chunked-prefill" in cli
    assert "--enable_prefix_caching" in cli


def test_qwen35_verl_masks_rollout_logits_and_keeps_weight_loader(
    monkeypatch,
) -> None:
    pytest.importorskip("verl")
    from verl.workers.rollout.vllm_rollout import utils as rollout_utils

    from invariant_kernel.integrations.verl.qwen3_5.patches.vllm import (
        _patch_verl_vllm_qwen35_invariant_runtime,
    )

    _patch_verl_vllm_qwen35_invariant_runtime()
    import torch
    logits = torch.zeros(1, 248320)
    model = SimpleNamespace(compute_logits=lambda *a, **kw: logits.clone())
    config = SimpleNamespace(
        hf_config=SimpleNamespace(model_type="qwen3_5_moe")
    )
    extension = SimpleNamespace(
        _iter_all_models_with_config=lambda: iter(((model, config),)),
        _iter_all_models=lambda: iter((model,)),
        _nvfp4_per_token_config=None,
    )
    patched_models = []
    monkeypatch.setattr(
        rollout_utils,
        "patch_vllm_moe_model_weight_loader",
        patched_models.append,
    )

    rollout_utils.vLLMColocateWorkerExtension.monkey_patch_model(
        extension,
        vocab_size=248077,
        banned_token_ids=[248056, 248057],
    )

    assert patched_models == [model]
    actual = model.compute_logits(None)
    assert torch.isneginf(actual[0, 248077:]).all()
    assert torch.isneginf(actual[0, [248056, 248057]]).all()
    assert actual[0, 42] == 0
    assert model._qwen35_output_policy["vocab_size"] == 248077


def test_qwen35_verl_padding_fallback_unpads_and_repads() -> None:
    pytest.importorskip("verl")
    from verl.utils import attention_utils

    from invariant_kernel.integrations.verl._common import (
        patch_verl_padding_without_flash_attn,
    )

    patch_verl_padding_without_flash_attn()
    index_first_axis, pad_input, _, unpad_input = (
        attention_utils._get_attention_functions()
    )
    hidden = torch.arange(12).reshape(2, 3, 2)
    mask = torch.tensor([[1, 1, 0], [0, 1, 1]], dtype=torch.int64)
    unpadded, indices, cumulative, maximum = unpad_input(hidden, mask)

    assert torch.equal(indices, torch.tensor([0, 1, 4, 5]))
    assert torch.equal(cumulative, torch.tensor([0, 2, 4], dtype=torch.int32))
    assert maximum == 2
    assert torch.equal(unpadded, index_first_axis(hidden.flatten(0, 1), indices))
    expected = hidden * mask.unsqueeze(-1)
    assert torch.equal(pad_input(unpadded, indices, 2, 3), expected)


def test_qwen35_hf_load_policy_keeps_a_log_in_fp32() -> None:
    transformers = pytest.importorskip("transformers")
    from invariant_kernel.integrations.transformers.qwen3_5 import (
        prepare_qwen35_hf_load,
    )

    model_class = transformers.Qwen3_5MoeForCausalLM
    original = model_class._keep_in_fp32_modules_strict
    try:
        model_class._keep_in_fp32_modules_strict = {"existing_parameter"}
        assert prepare_qwen35_hf_load() is model_class
        assert model_class._keep_in_fp32_modules_strict == {
            "A_log",
            "existing_parameter",
        }
    finally:
        model_class._keep_in_fp32_modules_strict = original


def test_qwen35_multimodal_hf_load_policy_keeps_a_log_in_fp32() -> None:
    transformers = pytest.importorskip("transformers")
    from invariant_kernel.integrations.transformers.qwen3_5 import (
        prepare_qwen35_hf_multimodal_load,
    )

    model_class = transformers.Qwen3_5MoeForConditionalGeneration
    original = model_class._keep_in_fp32_modules_strict
    try:
        model_class._keep_in_fp32_modules_strict = {"existing_parameter"}
        assert prepare_qwen35_hf_multimodal_load() is model_class
        assert model_class._keep_in_fp32_modules_strict == {
            "A_log",
            "existing_parameter",
        }
    finally:
        model_class._keep_in_fp32_modules_strict = original


def test_qwen35_vision_contract_has_complete_instantiated_census() -> None:
    from invariant_kernel.integrations.transformers.qwen3_5.invariant_vision import (
        QWEN35_VISION_ATTENTIONS,
        QWEN35_VISION_BLOCKS,
        QWEN35_VISION_GELU_EXACT,
        QWEN35_VISION_GELU_TANH,
        QWEN35_VISION_LAYER_NORMS,
        QWEN35_VISION_LINEARS,
    )

    assert QWEN35_VISION_BLOCKS == 27
    assert QWEN35_VISION_ATTENTIONS == 27
    assert QWEN35_VISION_LINEARS == 110
    assert QWEN35_VISION_LAYER_NORMS == 55
    assert QWEN35_VISION_GELU_TANH == 27
    assert QWEN35_VISION_GELU_EXACT == 1


def test_qwen35_hf_installer_rejects_already_rounded_a_log() -> None:
    from invariant_kernel.integrations.transformers.qwen3_5 import (
        install_qwen35_hf_forward,
    )

    class LinearAttentionLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layer_type = "linear_attention"
            self.linear_attn = nn.Module()
            self.linear_attn.A_log = nn.Parameter(
                torch.zeros(32, dtype=torch.bfloat16)
            )

    class TextModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([LinearAttentionLayer()])

    class Candidate(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = TextModel()

    with pytest.raises(RuntimeError, match="checkpoint-exact FP32 A_log"):
        install_qwen35_hf_forward(Candidate(), strict=False)


def test_qwen35_preserves_a_log_bytes_across_model_wide_to() -> None:
    from invariant_kernel.integrations.transformers.qwen3_5 import (
        preserve_qwen35_a_log_across_module_to,
    )

    class LinearAttention(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.A_log = nn.Parameter(
                torch.tensor([0.123456789, 4.567890123], dtype=torch.float32)
            )
            self.weight = nn.Parameter(torch.ones(2, dtype=torch.float32))

    class Candidate(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear_attn = LinearAttention()
            self.rotary_emb = nn.Module()
            self.rotary_emb.register_buffer(
                "inv_freq",
                torch.tensor([0.123456789, 4.567890123], dtype=torch.float32),
                persistent=False,
            )
            self.register_buffer(
                "ordinary_buffer", torch.ones(2, dtype=torch.float32)
            )

    model = Candidate()
    parameter = model.linear_attn.A_log
    expected = parameter.detach().view(torch.int32).clone()
    inv_freq = model.rotary_emb.inv_freq
    expected_inv_freq = inv_freq.detach().view(torch.int32).clone()
    preserve_qwen35_a_log_across_module_to(model)
    model.to(torch.bfloat16)

    assert model.linear_attn.A_log is parameter
    assert parameter.dtype is torch.float32
    assert torch.equal(parameter.detach().view(torch.int32), expected)
    assert model.linear_attn.weight.dtype is torch.bfloat16
    assert model.rotary_emb.inv_freq.dtype is torch.float32
    assert torch.equal(
        model.rotary_emb.inv_freq.detach().view(torch.int32), expected_inv_freq
    )
    assert model.ordinary_buffer.dtype is torch.bfloat16


def test_qwen35_frozen_visual_is_present_for_fsdp_management() -> None:
    from invariant_kernel.integrations.verl.qwen3_5.patches.fsdp import (
        _qwen35_direct_weight_fsdp_children,
        _qwen35_visual_parameters,
    )

    class Visual(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.ones(2), requires_grad=False)
            self.pos_embed = nn.Embedding(4, 2)
            self.pos_embed.requires_grad_(False)
            self.register_buffer("cache", torch.zeros(2), persistent=False)

        def forward(self, value: torch.Tensor) -> torch.Tensor:
            return value + self.weight + self.cache

    class Candidate(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = nn.Module()
            self.model.visual = Visual()

    model = Candidate()
    visual_parameters = _qwen35_visual_parameters(model)
    assert model.model.visual.weight in visual_parameters
    assert model.model.visual.pos_embed.weight in visual_parameters
    assert all(not parameter.requires_grad for parameter in visual_parameters)
    assert _qwen35_direct_weight_fsdp_children(model) == {
        model.model.visual.pos_embed
    }


def test_qwen35_fsdp_selector_keeps_direct_pos_embed_in_root(monkeypatch) -> None:
    pytest.importorskip("verl")
    from verl.utils import fsdp_utils
    from verl.workers.engine.fsdp import transformer_impl

    from invariant_kernel.integrations.verl.qwen3_5.patches.fsdp import (
        _patch_verl_qwen35_fsdp2_apply,
    )

    class VisionBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.ones(2), requires_grad=False)

    class Visual(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.pos_embed = nn.Embedding(4, 2)
            self.blocks = nn.ModuleList([VisionBlock()])

    class Candidate(nn.Module):
        _no_split_modules = ["VisionBlock"]

        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(tie_word_embeddings=False)
            self.model = nn.Module()
            self.model.visual = Visual()
            self.blocks = nn.ModuleList([nn.Module() for _ in range(30)])
            for block in self.blocks:
                block.A_log = nn.Parameter(torch.ones(32))
            self._qwen35_native_fsdp_precision = True

    calls = []
    monkeypatch.setattr(transformer_impl, "apply_fsdp2", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(fsdp_utils, "fully_shard", lambda module, **kwargs: calls.append((module, kwargs)))
    monkeypatch.setattr(fsdp_utils, "maybe_patch_fsdp_module", lambda _module: nullcontext())
    _patch_verl_qwen35_fsdp2_apply()

    model = Candidate()
    transformer_impl.apply_fsdp2(
        model,
        {"offload_policy": None, "reshard_after_forward": True},
        {"wrap_policy": {}},
    )

    wrapped_modules = [module for module, _kwargs in calls]
    assert model.model.visual.blocks[0] in wrapped_modules
    assert model.model.visual.pos_embed not in wrapped_modules
    assert wrapped_modules[-1] is model
    assert all(not kwargs.get("ignored_params") for _, kwargs in calls)


def test_qwen35_recovers_right_padding_from_sdpa_causal_mask() -> None:
    from invariant_kernel.integrations.transformers.qwen3_5.modeling import (
        _right_padded_lengths,
    )

    tokens = 5
    query = torch.arange(tokens)[None, None, :, None]
    key = torch.arange(tokens)[None, None, None, :]
    lengths = torch.tensor([3, 5])[:, None, None, None]
    mask = (key < lengths) & (key <= query)
    assert _right_padded_lengths(mask, 2, tokens) == [3, 5]

    mask_with_hole = mask.clone()
    mask_with_hole[0, 0, 2, 1] = False
    with pytest.raises(RuntimeError, match="non-causal, packed"):
        _right_padded_lengths(mask_with_hole, 2, tokens)


def test_qwen35_norm_accepts_uniform_interleaved_q_rows_without_packing() -> None:
    from invariant_kernel.kernels.qwen35.norm_rope import (
        _uniform_norm_row_stride,
    )

    q_gate = torch.empty(3, 16, 512)
    query = q_gate[..., :256]
    assert not query.is_contiguous()
    assert query.stride() == (8192, 512, 1)
    assert _uniform_norm_row_stride(query, 256) == 512

    irregular = q_gate.as_strided((2, 2, 256), (8192, 512, 1))
    assert _uniform_norm_row_stride(irregular, 256) is None


def test_qwen35_text_rope_reference_keeps_qk_autograd_connected() -> None:
    from invariant_kernel.integrations.transformers.qwen3_5.modeling import (
        _reference_text_rope,
    )

    value = torch.randn(2, 3, 256, dtype=torch.bfloat16, requires_grad=True)
    cos = torch.randn(2, 64, dtype=torch.bfloat16, requires_grad=True)
    sin = torch.randn(2, 64, dtype=torch.bfloat16, requires_grad=True)
    output = _reference_text_rope(value, cos, sin)
    output.float().square().mean().backward()

    assert value.grad is not None and torch.isfinite(value.grad).all()
    assert cos.grad is not None and torch.isfinite(cos.grad).all()
    assert sin.grad is not None and torch.isfinite(sin.grad).all()
    assert torch.count_nonzero(value.grad) > 0


def test_qwen35_vllm_model_packs_only_native_attention_qkv() -> None:
    pytest.importorskip("vllm")
    from invariant_kernel.integrations.vllm.qwen3_5.modeling import (
        Qwen3_5MoeForCausalLM,
    )

    assert Qwen3_5MoeForCausalLM.packed_modules_mapping == {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"]
    }
    mapping = Qwen3_5MoeForCausalLM.hf_to_vllm_mapper.orig_to_new_prefix
    assert mapping["model.language_model."] == "model."
    assert mapping["model.visual."] is None


def test_qwen35_vllm_multimodal_wrapper_has_same_native_qkv_mapping() -> None:
    pytest.importorskip("vllm")
    from invariant_kernel.integrations.vllm.qwen3_5.modeling import (
        Qwen3_5MoeForConditionalGeneration,
    )

    assert Qwen3_5MoeForConditionalGeneration.packed_modules_mapping == {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"]
    }


def test_qwen35_rollout_publication_invalidates_router_until_post_load(monkeypatch) -> None:
    pytest.importorskip("vllm")
    from invariant_kernel.integrations.vllm.qwen3_5 import modeling as modeling_qwen35

    calls = []

    class FakeLoader:
        def __init__(self, model, *, skip_prefixes=None, ignore_unexpected_prefixes=None):
            calls.append((model, skip_prefixes or ignore_unexpected_prefixes))

        @staticmethod
        def load_weights(weights, *, mapper):
            calls.append((list(weights), mapper))
            return {"model.layers.0.mlp.experts.gate_up_proj"}

    class FakeMoE:
        @staticmethod
        def mark_weights_updated():
            calls.append("marked")

    candidate = SimpleNamespace(
        hf_to_vllm_mapper=object(),
        model=SimpleNamespace(
            layers=[SimpleNamespace(mlp=FakeMoE())]
        ),
        _refresh_runtime_buffers=lambda: calls.append("finalized"),
    )
    monkeypatch.setattr(modeling_qwen35, "AutoWeightsLoader", FakeLoader)

    loaded = modeling_qwen35.Qwen3_5MoeForCausalLM.load_weights(
        candidate, [("ignored", torch.empty(0))]
    )

    assert loaded == {"model.layers.0.mlp.experts.gate_up_proj"}
    assert calls[-1] == "marked"
    assert "finalized" not in calls

    modeling_qwen35.Qwen3_5MoeForCausalLM.process_weights_after_loading(candidate)

    assert calls[-1] == "finalized"


def test_qwen35_multimodal_publication_invalidates_inner_router(monkeypatch) -> None:
    pytest.importorskip("vllm")
    from invariant_kernel.integrations.vllm.qwen3_5 import modeling as modeling_qwen35

    calls = []

    class FakeMoE:
        @staticmethod
        def mark_weights_updated():
            calls.append("marked")

    candidate = object.__new__(
        modeling_qwen35.Qwen3_5MoeForConditionalGeneration
    )
    torch.nn.Module.__init__(candidate)
    candidate.language_model = SimpleNamespace(
        model=SimpleNamespace(
            layers=[SimpleNamespace(mlp=FakeMoE())]
        )
    )

    native_cls = modeling_qwen35._NativeQwen3_5MoeForConditionalGeneration
    monkeypatch.setattr(
        native_cls,
        "load_weights",
        lambda self, weights: {
            "language_model.model.layers.0.mlp.experts.gate_up_proj"
        },
    )

    loaded = (
        modeling_qwen35.Qwen3_5MoeForConditionalGeneration.load_weights(
            candidate, [("ignored", torch.empty(0))]
        )
    )

    assert loaded == {
        "language_model.model.layers.0.mlp.experts.gate_up_proj"
    }
    assert calls == ["marked"]


def test_qwen35_default_complete_moe_is_canonical_cute() -> None:
    from invariant_kernel.kernels.qwen35.moe import (
        qwen35_complete_moe_forward,
    )

    canonical = inspect.getsource(qwen35_complete_moe_forward)
    assert "qwen35_canonical_moe_forward(" in canonical
    assert "interleave" not in canonical
    assert "qwen35_routed_experts_forward(" not in canonical


def test_qwen35_interleaved_mrope_lane_sources() -> None:
    positions = torch.tensor(
        [[10], [20], [30]], dtype=torch.float32
    )
    inv_freq = torch.ones(32, dtype=torch.float32)
    all_frequencies = positions[:, :, None] * inv_freq[None, None, :]
    lane_source = torch.arange(32).remainder(3)
    observed = all_frequencies.permute(1, 2, 0).gather(
        2, lane_source.view(1, -1, 1)
    ).squeeze(-1)
    assert observed[0].tolist() == [10.0, 20.0, 30.0] * 10 + [10.0, 20.0]


@pytest.mark.parametrize("attr_name", ["block_type", "layer_type"])
def test_qwen35_hf_forward_recognizes_block_type_and_layer_type(
    attr_name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from invariant_kernel.integrations.transformers.qwen3_5.modeling import (
        install_qwen35_hf_forward,
    )
    from invariant_kernel.kernels.qwen35 import moe_cute

    monkeypatch.setattr(moe_cute, "qwen35_require_cute_api", lambda: None)

    class _FakeLinearAttn(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.A_log = torch.nn.Parameter(torch.zeros(4, dtype=torch.float32))

    class _FakeSelfAttn(torch.nn.Module):
        pass

    class _FakeLayer(torch.nn.Module):
        def __init__(self, kind: str) -> None:
            super().__init__()
            setattr(self, attr_name, kind)
            self.mlp = torch.nn.Module()
            if kind == "linear_attention":
                self.linear_attn = _FakeLinearAttn()
            else:
                self.self_attn = _FakeSelfAttn()

    class _FakeText(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace()
            self.layers = torch.nn.ModuleList(
                [_FakeLayer("linear_attention"), _FakeLayer("full_attention")]
            )

    class _FakeModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace()
            self.model = _FakeText()
            self.lm_head = torch.nn.Linear(4, 4, bias=False)

    model = _FakeModel()
    census = install_qwen35_hf_forward(model, strict=False)
    assert census["layers"] == 2
    assert census["gdn_layers"] == 1
    assert census["full_attention_layers"] == 1
    assert census["moe_layers"] == 2
    assert census["fp32_A_log"] == 1
    assert getattr(model.model.layers[0].linear_attn, "_qwen35_invariant_gdn", False)
    assert getattr(model.model.layers[1].self_attn, "_qwen35_invariant_attention", False)
