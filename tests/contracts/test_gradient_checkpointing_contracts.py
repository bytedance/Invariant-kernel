# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU contract tests for transformers>=5.23 GradientCheckpointingLayer and Phase-3 ABI fixes.

Verifies:
1. Instance-patched decoder layers (all 7 sites across ``integrations/transformers/``
   and ``integrations/veomni/``) invoke ``_gradient_checkpointing_func`` EXACTLY ONCE
   when ``gradient_checkpointing=True``, ``training=True``, and ``is_grad_enabled()``,
   both standalone and when stacked (row metadata + fused decoder layer, and after
   FSDP2 dynamic subclassing ``FSDP<Layer>``).
2. Non-reentrant ``torch.utils.checkpoint`` Pass 1 and Pass 2 (backward recomputation)
   both observe active row-metadata ``ContextVar`` values (even when
   ``pop_rows_in_decoder=True``) and active ``_CheckpointFrame`` hooks (GLM-5 Pass-1
   indexer/router top-k caching), while ``nn.Module`` forward hooks stay outside
   checkpointing (FSDP2 contract).
3. ``qsa_layer_checkpoint`` compatibility for both positional and keyword ``hidden_states``.
4. Targeted CPU regressions for vLLM 0.35 ``overlap_ba_proj`` GDN ``__init__``,
   Gemma4 video processor placeholder stripping under ``transformers==5.27.1``,
   and Qwen3.8 ``_ple_forward`` / ``_veomni_ple_forward`` extra kwargs.
"""

from __future__ import annotations

from contextvars import ContextVar
from functools import partial
import inspect
from types import MethodType, SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint
from invariant_kernel.integrations.transformers._gradient_checkpointing import (
    _active_layer_ids,
    call_with_gradient_checkpointing,
    unwrap_gradient_checkpointing_forward,
)
try:
    from transformers.modeling_layers import GradientCheckpointingLayer
except ImportError:

    class GradientCheckpointingLayer(nn.Module):  # type: ignore[no-redef]
        """Minimal pure-PyTorch stand-in mirroring transformers>=5.23 ``GradientCheckpointingLayer``."""

        gradient_checkpointing: bool = False
        _gradient_checkpointing_func = staticmethod(partial(checkpoint, use_reentrant=False))

        def __init_subclass__(cls, **kwargs: Any) -> None:
            super().__init_subclass__(**kwargs)
            raw_forward = cls.__dict__.get("forward")
            if raw_forward is not None and not getattr(
                raw_forward, "_is_fallback_ckpt_wrapper", False
            ):

                def forward_with_checkpointing(self: Any, *args: Any, **kw: Any) -> Any:
                    if (
                        id(self) not in _active_layer_ids()
                        and self.gradient_checkpointing
                        and self.training
                        and torch.is_grad_enabled()
                        and type(self).forward is forward_with_checkpointing
                    ):
                        return self._gradient_checkpointing_func(
                            partial(raw_forward, self, **kw), *args
                        )
                    return raw_forward(self, *args, **kw)

                forward_with_checkpointing.__wrapped__ = raw_forward  # type: ignore[attr-defined]
                forward_with_checkpointing._is_fallback_ckpt_wrapper = True  # type: ignore[attr-defined]
                cls.forward = forward_with_checkpointing  # type: ignore[method-assign]
from invariant_kernel.integrations.transformers._packed_row_metadata import (
    create_model_row_metadata_bundle,
)
from invariant_kernel.integrations.transformers.glm5 import modeling as glm5_modeling
from invariant_kernel.integrations.transformers.qwen3_8.qsa_checkpoint import (
    qsa_layer_checkpoint,
)
from invariant_kernel.integrations.veomni._common import (
    VeOmniModelSpec,
    install_veomni_row_metadata,
)


class _TinyCheckpointingLayer(GradientCheckpointingLayer):
    """Minimal real ``GradientCheckpointingLayer`` subclass under transformers>=5.23."""

    def __init__(self, hidden: int = 8) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden, hidden, bias=False)
        self.observed_rows: list[Any] = []
        self.observed_frames: list[tuple[int, Any]] = []
        self.observed_kwargs: list[dict[str, Any]] = []
        self._rows_var: ContextVar[Any] | None = None

    def forward(self, hidden_states: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        self.observed_kwargs.append(dict(kwargs))
        if self._rows_var is not None:
            self.observed_rows.append(self._rows_var.get())
        self.observed_frames.append(glm5_modeling._active_checkpoint_frame())
        return self.proj(hidden_states)


class _FakeFSDPCheckpointingLayer(_TinyCheckpointingLayer):
    """Simulates FSDP2's dynamic ``FSDP<Layer>`` subclassing after wrapper installation."""


def _make_counting_ckpt(counter: list[int], *, use_reentrant: bool = False):
    def _ckpt(fn, *args, **kwargs):
        counter.append(1)
        return checkpoint(fn, *args, use_reentrant=use_reentrant, **kwargs)

    return _ckpt


def _make_fake_veomni_spec(
    *,
    rows_var: ContextVar[Any],
    rows_kwarg: str,
    pop_rows_in_decoder: bool,
    attr_prefix: str,
) -> VeOmniModelSpec:
    return VeOmniModelSpec(
        model_label="TestModel",
        attr_prefix=attr_prefix,
        candidate_name="test-veomni-invariant",
        log_prefix="TEST_VEOMNI",
        selected_logprob_provider="test_provider",
        is_target_config=lambda _cfg: True,
        text_model_fn=lambda m: m,
        active_rows_var=rows_var,
        prepare_rows_fn=lambda *_args, **_kwargs: SimpleNamespace(packed=False),
        row_validator=lambda _mask: None,
        install_forward_fn=lambda _m: {},
        wrap_text_only_output_fn=None,
        num_experts=1,
        expected_a_log_count=0,
        expected_a_log_scalars=0,
        rows_kwarg=rows_kwarg,
        publication_patch_attr=f"{attr_prefix}_pub",
        pop_rows_in_decoder=pop_rows_in_decoder,
    )


def test_packed_row_metadata_checkpoints_exactly_once_before_and_after_fsdp2() -> None:
    """``_packed_row_metadata`` must checkpoint exactly once (not 0, not 2) even after FSDP2."""
    (
        _RowMeta,
        active_rows,
        _current_rows,
        _decoder_forward,
        _prepare_rows,
        _rows_for_layer,
        install_row_metadata,
    ) = create_model_row_metadata_bundle(
        module_name=__name__,
        model_slug="gc_contract_test",
        error_prefix="GCContract",
    )

    for simulate_fsdp2 in (False, True):
        layer = _TinyCheckpointingLayer(8)
        layer._rows_var = active_rows
        text = nn.Module()
        text.layers = nn.ModuleList([layer])
        install_row_metadata(text, validator=lambda _m: None)

        if simulate_fsdp2:
            # FSDP2 dynamically swaps layer.__class__ to a subclass of GradientCheckpointingLayer.
            layer.__class__ = _FakeFSDPCheckpointingLayer

        ckpt_calls: list[int] = []
        layer.gradient_checkpointing = True
        layer._gradient_checkpointing_func = _make_counting_ckpt(ckpt_calls)
        layer.train()

        pre_hooks: list[int] = []
        post_hooks: list[int] = []
        layer.register_forward_pre_hook(lambda _m, _inp: pre_hooks.append(1))
        layer.register_forward_hook(lambda _m, _inp, _out: post_hooks.append(1))

        sentinel_rows = SimpleNamespace(tag="row_meta_token")
        x = torch.randn((2, 4, 8), requires_grad=True)
        out = layer(x, _gc_contract_test_rows=sentinel_rows, use_cache=True, cache="stale")
        loss = out.sum()
        loss.backward()

        assert len(ckpt_calls) == 1, f"expected 1 checkpoint call (fsdp2={simulate_fsdp2}), got {len(ckpt_calls)}"
        # FSDP2 module hooks stay outside checkpoint -> fire once during forward, never on recompute.
        assert len(pre_hooks) == 1 and len(post_hooks) == 1
        # Both Pass 1 (forward) and Pass 2 (backward recomputation) observe sentinel_rows & CheckpointFrame!
        assert layer.observed_rows == [sentinel_rows, sentinel_rows]
        assert active_rows.get() is None
        assert layer.observed_frames[0][0] == 1 and layer.observed_frames[0][1] is not None
        assert layer.observed_frames[1][0] == 2 and layer.observed_frames[1][1] is layer.observed_frames[0][1]
        # Cache kwargs stripped inside checkpoint.
        assert layer.observed_kwargs[0]["use_cache"] is False
        assert layer.observed_kwargs[0]["cache"] is None
        assert x.grad is not None and layer.proj.weight.grad is not None


@pytest.mark.parametrize("pop_rows_in_decoder", [False, True])
@pytest.mark.parametrize("with_inner_wrapper", [False, True])
def test_veomni_decoder_layer_stacked_wrappers_checkpoint_once_and_preserve_rows(
    pop_rows_in_decoder: bool,
    with_inner_wrapper: bool,
) -> None:
    """Stacked VeOmni row-metadata + inner fused decoder wrapper checkpoints once and keeps rows in Pass 2."""
    rows_var: ContextVar[Any] = ContextVar(
        f"test_veomni_gc_rows_{pop_rows_in_decoder}_{with_inner_wrapper}",
        default=None,
    )
    layer = _TinyCheckpointingLayer(8)
    layer._rows_var = rows_var
    orig_body = unwrap_gradient_checkpointing_forward(layer.forward)

    if with_inner_wrapper:
        def _inner_body(self, hidden_states, **kwargs):
            return orig_body(hidden_states, **kwargs)

        def _inner_forward(self, *args, **kwargs):
            return call_with_gradient_checkpointing(self, _inner_body, *args, **kwargs)

        layer.forward = MethodType(_inner_forward, layer)

    text = nn.Module()
    text.layers = nn.ModuleList([layer])
    spec = _make_fake_veomni_spec(
        rows_var=rows_var,
        rows_kwarg="_test_rows",
        pop_rows_in_decoder=pop_rows_in_decoder,
        attr_prefix=f"_test_gc_{int(pop_rows_in_decoder)}_{int(with_inner_wrapper)}",
    )
    install_veomni_row_metadata(text, spec)
    layer.__class__ = _FakeFSDPCheckpointingLayer

    ckpt_calls: list[int] = []
    layer.gradient_checkpointing = True
    layer._gradient_checkpointing_func = _make_counting_ckpt(ckpt_calls)
    layer.train()

    sentinel_rows = SimpleNamespace(tag="veomni_rows")
    x = torch.randn((1, 5, 8), requires_grad=True)
    out = layer(x, _test_rows=sentinel_rows)
    out.sum().backward()

    assert len(ckpt_calls) == 1
    assert layer.observed_rows == [sentinel_rows, sentinel_rows]
    assert rows_var.get() is None
    assert layer.observed_frames[0][0] == 1
    assert layer.observed_frames[1][0] == 2
    assert layer.observed_frames[1][1] is layer.observed_frames[0][1]
    assert x.grad is not None and layer.proj.weight.grad is not None


def test_all_seven_model_decoder_wrappers_invoke_checkpoint_once() -> None:
    """Every model decoder wrapper uses ``call_with_gradient_checkpointing`` without 0x or 2x calls."""
    from invariant_kernel.integrations.transformers.gemma4 import operator_graph as g4_og
    from invariant_kernel.integrations.transformers.inkling2 import modeling as ink_modeling
    from invariant_kernel.integrations.veomni import qwen3_5 as v_q35
    from invariant_kernel.integrations.veomni import qwen3_8 as v_q38

    wrappers = [
        ("glm5", glm5_modeling._glm5_decoder_layer_forward, glm5_modeling, "_glm5_decoder_layer_body"),
        ("gemma4", g4_og.gemma4_training_decoder_layer_forward, g4_og, "_gemma4_training_decoder_layer_forward"),
        ("inkling2", ink_modeling._inkling2_decoder_layer_forward, ink_modeling, "_inkling2_decoder_layer_impl"),
        ("veomni_qwen35", v_q35._veomni_qwen35_decoder_layer_forward, v_q35, "_veomni_qwen35_decoder_layer_body"),
        ("veomni_qwen38", v_q38._veomni_qwen38_decoder_layer_forward, v_q38, "_veomni_qwen38_decoder_layer_body"),
    ]

    for label, wrapper_fn, owner_mod, body_attr in wrappers:
        layer = _TinyCheckpointingLayer(8)
        layer.forward = MethodType(wrapper_fn, layer)
        ckpt_calls: list[int] = []
        layer.gradient_checkpointing = True
        layer._gradient_checkpointing_func = _make_counting_ckpt(ckpt_calls)
        layer.train()

        orig_body = getattr(owner_mod, body_attr)
        frames: list[tuple[int, Any]] = []

        def _stub_body(self_mod, hidden_states, *_args, **_kwargs):
            frames.append(glm5_modeling._active_checkpoint_frame())
            return self_mod.proj(hidden_states)

        setattr(owner_mod, body_attr, _stub_body)
        try:
            x = torch.randn((1, 4, 8), requires_grad=True)
            out = layer(x)
            out.sum().backward()
        finally:
            setattr(owner_mod, body_attr, orig_body)

        assert len(ckpt_calls) == 1, f"{label} expected 1 checkpoint call, got {len(ckpt_calls)}"
        assert frames[0][0] == 1 and frames[1][0] == 2, f"{label} missed checkpoint frame: {frames}"
        assert frames[0][1] is frames[1][1]
        assert x.grad is not None and layer.proj.weight.grad is not None


def test_checkpoint_disabled_modes_and_qsa_layer_checkpoint_kwarg_compat() -> None:
    """Verify eval/no_grad/off skip checkpointing and QSA checkpoint inspects positional & kwarg hidden_states."""
    layer = _TinyCheckpointingLayer(8)
    orig_body = unwrap_gradient_checkpointing_forward(layer.forward)
    layer.forward = MethodType(
        lambda self, *args, **kwargs: call_with_gradient_checkpointing(
            self, lambda _s, *a, **kw: orig_body(*a, **kw), *args, **kwargs
        ),
        layer,
    )

    ckpt_calls: list[int] = []
    layer._gradient_checkpointing_func = _make_counting_ckpt(ckpt_calls)

    x = torch.randn((1, 4, 8), requires_grad=True)
    # 1. gradient_checkpointing=False -> 0 calls
    layer.gradient_checkpointing = False
    layer.train()
    layer(x).sum().backward()
    assert len(ckpt_calls) == 0

    # 2. eval() -> 0 calls
    layer.gradient_checkpointing = True
    layer.eval()
    layer(x).sum().backward()
    assert len(ckpt_calls) == 0

    # 3. torch.no_grad() -> 0 calls
    layer.train()
    with torch.no_grad():
        layer(x)
    assert len(ckpt_calls) == 0

    # 4. qsa_layer_checkpoint accepts both positional and keyword hidden_states via partial.keywords
    qsa_calls: list[int] = []

    def _counting_qsa_ckpt(fn, *args, **kwargs):
        qsa_calls.append(1)
        return qsa_layer_checkpoint(fn, *args, min_sequence=2048, **kwargs)

    layer._gradient_checkpointing_func = _counting_qsa_ckpt
    x1 = torch.randn((1, 4, 8), requires_grad=True)
    layer(x1).sum().backward()
    x2 = torch.randn((1, 4, 8), requires_grad=True)
    layer(hidden_states=x2).sum().backward()
    assert len(qsa_calls) == 2
    assert x1.grad is not None and x2.grad is not None


def test_phase3_abi_regressions_ple_gdn_init_and_gemma4_video() -> None:
    """CPU regression checks for Bugs #5, #6, #7 (GDN overlap_ba_proj, Gemma4 video, Qwen3.8 PLE kwargs)."""
    from invariant_kernel.integrations.transformers.qwen3_8 import ple as hf_ple
    from invariant_kernel.integrations.veomni import qwen3_8 as veomni_q38
    from invariant_kernel.integrations.vllm.gemma4 import modeling as vllm_gemma4

    # 1. Bug #7: Both HF _ple_forward and VeOmni _veomni_ple_forward accept **kwargs (e.g. _qwen38_rows).
    for fn in (hf_ple._ple_forward, veomni_q38._veomni_ple_forward):
        sig = inspect.signature(fn)
        assert any(
            p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        ), f"{fn.__name__} must accept **kwargs for transformers 5.27 _qwen38_rows forwarding"

    # 2. Bug #5 + #104: Both Qwen3.5 and Qwen3.8 vLLM GDN __init__ wrappers accept *args, **kwargs
    #    (vllm 0.35 overlap_ba_proj) and force overlap_ba_proj=False so aux CUDA stream stays off.
    for mod_path in (
        "invariant_kernel.integrations.vllm.qwen3_8.gdn",
        "invariant_kernel.integrations.vllm.qwen3_5.gdn_runtime",
    ):
        mod = __import__(mod_path, fromlist=["_"])
        src = inspect.getsource(mod)
        assert "*args," in src and "**kwargs," in src
        assert 'kwargs["overlap_ba_proj"] = False' in src

    # 3. Bug #6: Gemma4MultiModalProcessor._apply_hf_processor_main strips video placeholders
    #    and skips hf_processor when only videos were passed (avoiding transformers 5.27 ValueError).
    hf_calls: list[dict[str, Any]] = []

    class _FakeProcessor:
        image_token = "<|image|>"
        video_token = "<|video|>"
        boi_token = "<|boi|>"
        eoi_token = "<|eoi|>"

    class _FakeCtx:
        def get_merged_mm_kwargs(self, hf_kwargs):
            return dict(hf_kwargs)

        def call_hf_processor(self, _proc, data, _kwargs):
            hf_calls.append(dict(data))
            if "images" in data:
                n = len(data["images"])
                return {
                    "pixel_values": torch.zeros((n, 4, 3)),
                    "image_position_ids": torch.zeros((n, 4, 2), dtype=torch.long),
                }
            if "<|video|>" in str(data.get("text", "")):
                raise ValueError("Found <|video|> tokens in the text but no videos were passed.")
            return {}

    class _FakeInfo:
        ctx = _FakeCtx()

        def get_hf_processor(self, **_kwargs):
            return _FakeProcessor()

        def _compute_num_soft_tokens(self, _w, _h, *, max_soft_tokens=None):
            return int(max_soft_tokens or 70)

    proc = vllm_gemma4.Gemma4MultiModalProcessor.__new__(vllm_gemma4.Gemma4MultiModalProcessor)
    proc.info = _FakeInfo()
    video_arr = np.zeros((2, 8, 8, 3), dtype=np.uint8)
    video_meta = {"fps": 2.0, "frames_indices": [0, 1]}

    proc._get_hf_mm_inputs = lambda _mm, kw: (
        {"text": "<|video|>", "videos": [(video_arr, video_meta)]},
        kw,
        {},
    )
    proc._get_hf_mm_text = lambda counts: (
        "<|image|>" * counts.get("image", 0) + "<|video|>" * counts.get("video", 0)
    )
    proc._finalize_hf_mm_data = lambda _hf, _kw, _pt, out: out

    fake_mm_items = SimpleNamespace(get_all_counts=lambda: {"video": 1})
    out_video_only = proc._apply_hf_processor_main(fake_mm_items, {})
    assert "pixel_values_videos" in out_video_only
    # Only the video-frame image call ran; no text-only call with stray <|video|> tokens.
    assert len(hf_calls) == 1
    assert "images" in hf_calls[0]
    assert "<|video|>" not in hf_calls[0]["text"]

    # Image + video: second call receives ONLY <|image|> in text (zero <|video|> tokens).
    hf_calls.clear()
    proc._get_hf_mm_inputs = lambda _mm, kw: (
        {"text": "<|image|><|video|>", "images": [object()], "videos": [(video_arr, video_meta)]},
        kw,
        {},
    )
    fake_mm_both = SimpleNamespace(get_all_counts=lambda: {"image": 1, "video": 1})
    out_both = proc._apply_hf_processor_main(fake_mm_both, {})
    assert "pixel_values_videos" in out_both and "pixel_values" in out_both
    assert len(hf_calls) == 2
    assert hf_calls[1]["text"] == "<|image|>"
    assert "<|video|>" not in hf_calls[1]["text"]


def test_phase3_gemma4_video_num_frames_and_breakable_cg_opt_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CPU regression checks for #65 (Gemma4 get_video_features num_frames_per_video) and #66 (breakable CG)."""
    from contextlib import nullcontext

    from invariant_kernel.integrations.transformers.gemma4 import invariant_vision
    from invariant_kernel.integrations.vllm import plugin as vllm_plugin

    # 1. #65: _scoped_get_video_features accepts 3D & 4D and supplies num_frames_per_video
    #    when the underlying transformers>=5.27 get_video_features requires it.
    monkeypatch.setattr(invariant_vision, "_scoped_vllm_vision_dispatch", nullcontext)
    seen_calls: list[tuple[tuple[int, ...], list[int]]] = []

    def _orig_v527(pixel_values_videos, video_position_ids=None, num_frames_per_video=None, **kwargs):
        del video_position_ids, kwargs
        assert num_frames_per_video is not None, "transformers 5.27 requires num_frames_per_video"
        assert pixel_values_videos.ndim == 3
        counts = num_frames_per_video.tolist()
        seen_calls.append((tuple(pixel_values_videos.shape), counts))
        n_frames = int(pixel_values_videos.shape[0])
        hidden = torch.zeros((n_frames, 4, 8))
        pool = tuple(torch.ones((int(c) * 2, 8)) for c in counts)
        return SimpleNamespace(last_hidden_state=hidden, pooler_output=pool)

    owner = SimpleNamespace(
        _gemma4_original_get_video_features=_orig_v527,
        vision_tower=nn.Module(),
        config=SimpleNamespace(vision_config=SimpleNamespace(pooling_kernel_size=2)),
    )
    pixels_3d = torch.zeros((66, 8, 12))
    pos_3d = torch.zeros((66, 8, 2), dtype=torch.long)
    out_3d = invariant_vision._scoped_get_video_features(
        owner,
        pixels_3d,
        pos_3d,
        num_frames_per_video=torch.tensor([30, 36], dtype=torch.long),
    )
    assert seen_calls == [((64, 8, 12), [30, 34]), ((2, 8, 12), [2])]
    assert isinstance(out_3d.pooler_output, tuple) and len(out_3d.pooler_output) == 2
    assert tuple(out_3d.pooler_output[0].shape) == (60, 8)
    assert tuple(out_3d.pooler_output[1].shape) == (72, 8)

    # Also verify 4D input works transparently with transformers 5.27 original.
    seen_calls.clear()
    pixels_4d = torch.zeros((1, 2, 8, 12))
    pos_4d = torch.zeros((1, 2, 8, 2), dtype=torch.long)
    out_4d = invariant_vision._scoped_get_video_features(owner, pixels_4d, pos_4d)
    assert seen_calls == [((2, 8, 12), [2])]
    assert isinstance(out_4d.pooler_output, tuple) and len(out_4d.pooler_output) == 1

    # 2. #66: Qwen3.5 & Gemma4 breakable-cudagraph guard predicate matches target architectures.
    for arch in (
        "Qwen3_5MoeForConditionalGeneration",
        "Qwen3_5MoeForCausalLM",
        "Gemma4ForConditionalGeneration",
        "Gemma4ForCausalLM",
    ):
        fake_cfg = SimpleNamespace(
            model_config=SimpleNamespace(architectures=[arch], hf_text_config=None, hf_config=None)
        )
        assert vllm_plugin._is_invariant_gemma4_or_qwen35_vllm_config(fake_cfg) is True

    other_cfg = SimpleNamespace(
        model_config=SimpleNamespace(
            architectures=["LlamaForCausalLM"],
            hf_text_config=SimpleNamespace(model_type="llama", architectures=[]),
            hf_config=SimpleNamespace(model_type="llama"),
        )
    )
    assert vllm_plugin._is_invariant_gemma4_or_qwen35_vllm_config(other_cfg) is False


def test_vllm_version_guards_accept_cu131_local_tag() -> None:
    """All 5 pinned vLLM version guards accept ``0.35.0+batchinvariant1.cu131`` via ``.partition('+')[0]``."""
    from invariant_kernel.integrations.vllm import rope_alignment
    from invariant_kernel.integrations.vllm.qwen3_8 import (
        gr,
        linear_configs,
        moe_complete,
        ple,
    )

    local_ver = "0.35.0+batchinvariant1.cu131"
    base_ver = local_ver.partition("+")[0]
    for mod in (rope_alignment, linear_configs, gr, ple):
        assert base_ver in mod._SUPPORTED_VLLM_VERSIONS
        src = inspect.getsource(mod)
        assert 'partition("+")' in src or "partition('+')" in src
    moe_src = inspect.getsource(moe_complete.install_qwen38_complete_moe)
    assert "'0.35.0'" in moe_src and "partition('+')" in moe_src


def test_vllm_reload_mode_auto_for_cpu_offload_rl_models() -> None:
    """verl>=0.10 VLLM_RELOAD_MODE=direct vs vllm>=0.35 cpu_offload_gb>0 guard (#86)."""
    from entry.rl.main import compose_recipe

    for recipe in (
        "configs/rl/recipes/qwen4_35b_dapo.yaml",
        "configs/rl/recipes/qwen38_dapo.yaml",
    ):
        for arm in ("native_veomni", "invariant_veomni"):
            composed = compose_recipe(recipe, arm=arm)
            vllm_kw = composed.config["actor_rollout_ref"]["rollout"]["engine_kwargs"]["vllm"]
            assert float(vllm_kw.get("cpu_offload_gb", 0)) > 0
            env_vars = composed.config["ray_kwargs"]["ray_init"]["runtime_env"]["env_vars"]
            assert env_vars.get("VLLM_RELOAD_MODE") == "auto", (recipe, arm)

    # Also verify the defensive entry.rl.main guard when cpu_offload_gb > 0 is enabled via --set
    # on a recipe whose model YAML does not set cpu_offload_gb.
    for arm in ("native_veomni", "invariant_veomni"):
        composed = compose_recipe(
            "configs/rl/recipes/qwen35_dapo.yaml",
            arm=arm,
            set_overrides=["actor_rollout_ref.rollout.engine_kwargs.vllm.cpu_offload_gb=16"],
        )
        env_vars = composed.config["ray_kwargs"]["ray_init"]["runtime_env"]["env_vars"]
        assert env_vars.get("VLLM_RELOAD_MODE") == "auto", arm


def test_v2_sampler_warmup_allows_prompt_logprobs_while_real_request_fails_closed() -> None:
    """vLLM>=0.35 warmup passes with prompt_logprobs=1 while real requests still fail closed (#92)."""
    from types import SimpleNamespace

    from invariant_kernel.integrations.vllm import sampling_v2

    recorded: list[tuple[int, object]] = []

    class _DummyBaseSampler:
        use_flashinfer = True

        def __init__(self) -> None:
            self.sampling_states = SimpleNamespace(apply_temperature=lambda *a, **k: None)

        def add_request(self, req_idx: int, sampling_params: object) -> None:
            recorded.append((req_idx, sampling_params))

    wrapped = sampling_v2.wrap_v2_sampler(_DummyBaseSampler(), config="qwen35")
    assert wrapped._prompt_logprobs_wired is False

    # Verify both vLLM V2 warmup hooks are guarded when vLLM is installed.
    from vllm.sampling_params import SamplingParams
    from vllm.v1.worker.gpu import warmup as gpu_warmup
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    assert getattr(GPUModelRunner._dummy_sampler_run, "_batch_invariant_warmup_guarded", False)
    assert getattr(gpu_warmup._warmup_kernels, "_batch_invariant_warmup_guarded", False)
    assert getattr(
        gpu_warmup.run_mixed_prefill_decode_warmup, "_batch_invariant_warmup_guarded", False
    )
    assert getattr(
        gpu_warmup.run_kv_cache_sizing_warmup, "_batch_invariant_warmup_guarded", False
    )

    warmup_params = SamplingParams.for_sampler_warmup()
    assert warmup_params.prompt_logprobs is not None

    # Outside warmup scope: strictly fail closed.
    with pytest.raises(RuntimeError, match="prompt_logprobs"):
        wrapped.add_request(0, warmup_params)
    assert recorded == []

    # Inside warmup scope: allowed cleanly.
    with sampling_v2._vllm_sampler_warmup_scope():
        wrapped.add_request(0, warmup_params)
    assert len(recorded) == 1

    # Scope unwinds even on exception, keeping real requests strictly fail closed.
    with pytest.raises(ValueError, match="boom"):
        with sampling_v2._vllm_sampler_warmup_scope():
            raise ValueError("boom")
    assert sampling_v2._in_vllm_sampler_warmup() is False
    with pytest.raises(RuntimeError, match="prompt_logprobs"):
        wrapped.add_request(1, warmup_params)


def test_qwen38_gr_grouped_gemma_rmsnorm_is_opaque_custom_op_for_dynamo(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """vLLM>=0.35 grouped_gemma_rmsnorm must be an opaque custom_op to avoid Dynamo gb0177 (#92)."""
    import inspect

    from vllm.models.qwen4_exp.nvidia.ops import hc as hc_ops

    from invariant_kernel.integrations.vllm.qwen3_8 import gr

    for fn in (gr._mix, gr._combine_and_mix):
        src = inspect.getsource(fn)
        assert "qwen38_gr_grouped_gemma_rmsnorm" in src
        assert "from vllm.models.qwen4_exp.nvidia.ops.hc import grouped_gemma_rmsnorm" not in src

    # Prove TorchDynamo traces qwen38_gr_grouped_gemma_rmsnorm as a single fullgraph opaque op
    # without inspecting hc.py / current_platform.is_arch_support_pdl() (@lru_cache).
    called: list[tuple[tuple[int, ...], float, int]] = []

    def _fake_kernel(x: torch.Tensor, w: torch.Tensor, eps: float, num_groups: int) -> torch.Tensor:
        called.append((tuple(x.shape), float(eps), int(num_groups)))
        return x * (1.0 + w)

    monkeypatch.setattr(hc_ops, "grouped_gemma_rmsnorm", _fake_kernel)

    def _traced(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return gr.qwen38_gr_grouped_gemma_rmsnorm(x, w, 1e-6, 4)

    compiled = torch.compile(_traced, fullgraph=True, backend="eager")
    x = torch.randn((3, 16), dtype=torch.bfloat16)
    w = torch.randn((16,), dtype=torch.bfloat16)
    out = compiled(x, w)
    assert out.shape == x.shape and out.dtype == x.dtype
    assert called == [((3, 16), 1e-6, 4)]


def test_gemma4_causal_lm_output_dataclass_fields_compat() -> None:
    """Gemma4ForConditionalGenerationWithSparseSFTLoss adapts to transformers 5.27 output fields (#93)."""
    import dataclasses
    import inspect

    from transformers.models.gemma4.modeling_gemma4 import (
        Gemma4CausalLMOutputWithPast,
        Gemma4ModelOutputWithPast,
    )

    from invariant_kernel.integrations.transformers.gemma4.modeling import (
        Gemma4ForConditionalGenerationWithSparseSFTLoss,
    )

    assert Gemma4ForConditionalGenerationWithSparseSFTLoss is not None
    src = inspect.getsource(Gemma4ForConditionalGenerationWithSparseSFTLoss.forward)
    assert "dataclasses.fields(Gemma4CausalLMOutputWithPast)" in src

    fields = {f.name for f in dataclasses.fields(Gemma4CausalLMOutputWithPast)}
    # Verify constructing both outputs with None multimodal outputs succeeds cleanly (no TypeError
    # and no deprecated image_hidden_states.pooler_output AttributeError).
    base_out = Gemma4ModelOutputWithPast(last_hidden_state=torch.zeros((1, 2, 4)))
    lm_kwargs = {
        "loss": torch.tensor(0.0),
        "logits": None,
        "hidden_states": base_out.hidden_states,
        "attentions": base_out.attentions,
        "shared_kv_states": getattr(base_out, "shared_kv_states", None),
    }
    if "cache" in fields:
        lm_kwargs["cache"] = getattr(base_out, "cache", None)
    elif "past_key_values" in fields:
        lm_kwargs["past_key_values"] = getattr(base_out, "past_key_values", None)
    if "image_outputs" in fields:
        lm_kwargs["image_outputs"] = getattr(base_out, "image_outputs", None)
    if "video_outputs" in fields:
        lm_kwargs["video_outputs"] = getattr(base_out, "video_outputs", None)
    if "audio_outputs" in fields:
        lm_kwargs["audio_outputs"] = getattr(base_out, "audio_outputs", None)
    if "router_logits" in fields:
        lm_kwargs["router_logits"] = getattr(base_out, "router_logits", None)
    out = Gemma4CausalLMOutputWithPast(**lm_kwargs)
    assert out.loss == 0.0


def test_invariant_gdn_disables_vllm35_internal_prefill_checkpoints() -> None:
    """vLLM>=0.35 Mamba internal prefill checkpoints must be disabled on Qwen3.5 & Qwen3.8 GDN (#98)."""
    from types import SimpleNamespace

    from invariant_kernel.integrations.vllm.qwen3_5.modeling import _InvariantGDN
    from invariant_kernel.integrations.vllm.qwen3_8.prefix_cache import bind_gdn_instance

    # 1. Qwen3.5 _InvariantGDN subclass overrides get_cache_checkpoint_alignment -> None
    # even when upstream QwenGatedDeltaNetAttention sets _checkpoint_alignment != None.
    fake_q35 = SimpleNamespace(_checkpoint_alignment=64)
    assert _InvariantGDN.get_cache_checkpoint_alignment(fake_q35) is None

    # 2. Qwen3.8 / Qwen4-35B bind_gdn_instance disables internal prefill checkpoints on both
    # compact SM100 Causal-WY and 3-payload CPR instances.
    fake_q38 = SimpleNamespace(
        _checkpoint_alignment=64,
        get_cache_checkpoint_alignment=lambda: 64,
        get_state_shape=lambda: ((4, 16), (4, 16, 16)),
        get_state_dtype=lambda: (torch.bfloat16, torch.float32),
    )
    bind_gdn_instance(fake_q38)
    assert fake_q38._checkpoint_alignment is None
    assert fake_q38.get_cache_checkpoint_alignment() is None


def test_fa4_phase_decode_library_atomic_lock_prevents_concurrent_short_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Concurrent multi-worker cold-cache compile of decode.so must lock & atomically rename (#101)."""
    import concurrent.futures
    from pathlib import Path
    import time
    from types import SimpleNamespace

    from invariant_kernel.kernels.common.fa4 import phase_host

    src_cu = tmp_path / "decode.cu"
    src_cu.write_text("// dummy phase decode kernel\n")
    build_dir = tmp_path / "build"

    compile_calls = 0

    def _fake_run(cmd: list[str], **_kwargs: object) -> SimpleNamespace:
        nonlocal compile_calls
        compile_calls += 1
        out_path = Path(cmd[cmd.index("-o") + 1])
        # Verify compiler writes to a temp file, NEVER directly to decode.so!
        assert out_path.name != "decode.so"
        assert out_path.name != "decode.so" and out_path.name.endswith(".so")
        # Simulate slow partial write before atomic publish.
        out_path.write_bytes(b"PARTIAL")
        time.sleep(0.08)
        out_path.write_bytes(b"COMPLETE_ELF_PAYLOAD")
        return SimpleNamespace(returncode=0, stdout="ok\n", stderr="")

    class _FakeLib:
        def __init__(self, path: str) -> None:
            data = Path(path).read_bytes()
            assert data == b"COMPLETE_ELF_PAYLOAD", f"saw half-written decode.so: {data!r}"
            self.path = None

        def configure_phase_decode(self) -> int:
            return 0

    monkeypatch.setenv("CUDA_HOME", str(tmp_path / "fake_cuda"))
    monkeypatch.setattr(phase_host.subprocess, "run", _fake_run)
    monkeypatch.setattr(phase_host.ctypes, "CDLL", _FakeLib)

    def _worker() -> object:
        return phase_host.load_phase_decode_library(
            src_cu,
            build_dir=build_dir,
            default_subdir="test_phase",
            configure_bindings=lambda _lib: None,
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(_worker) for _ in range(4)]
        libs = [f.result() for f in futs]

    assert len(libs) == 4
    assert compile_calls == 1, f"expected single locked compile, got {compile_calls}"

    # Verify failed compile does NOT leave decode.so or stray temp files behind.
    build_dir_fail = tmp_path / "build_fail"

    def _failing_run(cmd: list[str], **_kwargs: object) -> SimpleNamespace:
        out_path = Path(cmd[cmd.index("-o") + 1])
        out_path.write_bytes(b"BROKEN")
        return SimpleNamespace(returncode=1, stdout="", stderr="nvcc error")

    monkeypatch.setattr(phase_host.subprocess, "run", _failing_run)
    with pytest.raises(RuntimeError, match="nvcc error"):
        phase_host.load_phase_decode_library(
            src_cu,
            build_dir=build_dir_fail,
            default_subdir="test_phase",
            configure_bindings=lambda _lib: None,
        )
    so_files = list(build_dir_fail.rglob("*decode.so*"))
    assert so_files == [], f"failed compile leaked files: {so_files}"


def test_gdn_init_hooks_disable_overlap_ba_proj_and_gemma4_save_handles_dtensor(
    tmp_path: object,
) -> None:
    """vLLM>=0.35 overlap_ba_proj=True must be forced False and _gemma4_save_ckpt must handle DTensor (#104)."""
    import inspect
    from pathlib import Path
    from types import SimpleNamespace

    from invariant_kernel.integrations.vllm.qwen3_5 import gdn_runtime
    from invariant_kernel.integrations.vllm.qwen3_8 import gdn as q38_gdn

    for fn in (gdn_runtime.install_gdn_engine_patch, q38_gdn._install_qwen38_instance_guard):
        src = inspect.getsource(fn)
        assert 'kwargs["overlap_ba_proj"] = False' in src
        assert "self._ba_stream = None" in src

    from _abi.tiny_models import _gemma4_save_ckpt

    class _FakeDTensor:
        def __init__(self, t: torch.Tensor) -> None:
            self._t = t

        def full_tensor(self) -> torch.Tensor:
            return self._t

    saved: dict[str, object] = {}

    class _FakeCfg:
        architectures = ["Gemma4ForConditionalGenerationWithSparseSFTLoss"]

        def save_pretrained(self, d: Path) -> None:
            saved["cfg_dir"] = d
            saved["cfg_architectures"] = list(self.architectures)

    cfg = _FakeCfg()

    class _FakeModel:
        def state_dict(self) -> dict[str, object]:
            return {"w": _FakeDTensor(torch.ones((2, 2), dtype=torch.float32))}

        def save_pretrained(self, ckpt_dir: Path, *, state_dict: dict[str, torch.Tensor]) -> None:
            saved["dir"] = ckpt_dir
            saved["state_dict"] = state_dict
            # Mimic transformers PreTrainedModel.save_pretrained overwriting cfg.architectures.
            cfg.architectures = ["Gemma4ForConditionalGenerationWithSparseSFTLoss"]
            cfg.save_pretrained(ckpt_dir)

    ckpt_dir = Path(str(tmp_path)) / "gemma4_ckpt"
    _gemma4_save_ckpt(_FakeModel(), cfg, ckpt_dir)
    assert saved["dir"] == ckpt_dir
    assert saved["cfg_dir"] == ckpt_dir
    assert saved["cfg_architectures"] == ["Gemma4ForConditionalGeneration"]
    sd = saved["state_dict"]
    assert isinstance(sd, dict) and isinstance(sd["w"], torch.Tensor)
    assert sd["w"].dtype == torch.bfloat16 and sd["w"].device.type == "cpu"


def test_vllm_layerwise_reload_clones_deferred_ipc_tensors_and_skips_inplace_moe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """vLLM>=0.35 layerwise reload must clone deferred IPC bucket views & skip live-inplace MoE (#119)."""
    from types import SimpleNamespace

    from vllm.model_executor.model_loader.reload import layerwise

    from invariant_kernel.integrations.vllm import reload_compat
    from invariant_kernel.integrations.vllm.qwen3_8.moe_complete import (
        install_qwen38_bf16_3d_routed_experts_loader,
    )

    assert reload_compat.install_layerwise_reload_clone_guard() is True
    # Idempotent second install.
    assert reload_compat.patch_vllm_layerwise_reload_module(layerwise) is True

    # 1. Multi-tensor layer split across reused IPC bucket buffer: weight_a must NOT be
    #    corrupted when ipc_buf is overwritten before weight_b completes the layer.
    class _TwoWeightLayer(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w_a = torch.nn.Parameter(torch.zeros((4, 4), dtype=torch.float32))
            self.w_b = torch.nn.Parameter(torch.zeros((4, 4), dtype=torch.float32))

    two_layer = _TwoWeightLayer()
    ptr_a, ptr_b = two_layer.w_a.data_ptr(), two_layer.w_b.data_ptr()
    layerwise.record_metadata_for_reloading(two_layer)
    layerwise.initialize_layerwise_reload(two_layer)
    assert two_layer.w_a.weight_loader.__name__ == "online_process_loader"
    assert layerwise._get_original_loader(two_layer.w_a) is layerwise.default_weight_loader

    ipc_buf = torch.full((4, 4), 1.5, dtype=torch.float32)
    ipc_buf.custom_tag = "bucket_0"  # type: ignore[attr-defined]
    two_layer.w_a.weight_loader(two_layer.w_a, ipc_buf)
    # Verify custom attribute survived cloning in buffered args.
    info = layerwise.get_layerwise_info(two_layer)
    assert len(info.loaded_weights) == 1
    buffered_tensor = info.loaded_weights[0][1].arguments["loaded_weight"]
    assert buffered_tensor is not ipc_buf
    assert getattr(buffered_tensor, "custom_tag", None) == "bucket_0"

    # Overwrite the reusable IPC bucket buffer before the second weight arrives!
    ipc_buf.fill_(999.0)
    two_layer.w_b.weight_loader(two_layer.w_b, ipc_buf)

    assert two_layer.w_a.data_ptr() == ptr_a and two_layer.w_b.data_ptr() == ptr_b
    assert torch.equal(two_layer.w_a.data, torch.full((4, 4), 1.5, dtype=torch.float32))
    assert torch.equal(two_layer.w_b.data, torch.full((4, 4), 999.0, dtype=torch.float32))

    # 2. Single-tensor layer flushes immediately -> ZERO clones!
    class _OneWeightLayer(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros((4, 4), dtype=torch.float32))

    one_layer = _OneWeightLayer()
    layerwise.record_metadata_for_reloading(one_layer)
    layerwise.initialize_layerwise_reload(one_layer)

    clone_calls = 0
    orig_clone = reload_compat._clone_deferred_value

    def _counting_clone(val: object) -> object:
        nonlocal clone_calls
        clone_calls += 1
        return orig_clone(val)

    monkeypatch.setattr(reload_compat, "_clone_deferred_value", _counting_clone)
    src_one = torch.full((4, 4), 3.25, dtype=torch.float32)
    one_layer.w.weight_loader(one_layer.w, src_one)
    assert clone_calls == 0
    assert torch.equal(one_layer.w.data, src_one)

    # 3. _install_bf16_3d_load_weights marks _skip_layerwise_reload = True so layerwise reload
    #    never replaces live GPU MoE params with meta tensors (preventing Step 1+ silent no-op).
    class _TinyRoutedExperts(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w13_weight = torch.nn.Parameter(torch.zeros((2, 4, 4), dtype=torch.bfloat16))
            self.w2_weight = torch.nn.Parameter(torch.zeros((2, 4, 4), dtype=torch.bfloat16))

    re_mod = _TinyRoutedExperts()
    install_qwen38_bf16_3d_routed_experts_loader(
        re_mod, owner=0, local_experts=2, global_experts=2
    )
    assert getattr(re_mod, "_skip_layerwise_reload", False) is True
    layerwise.record_metadata_for_reloading(re_mod)
    layerwise.initialize_layerwise_reload(re_mod)
    assert not re_mod.w13_weight.is_meta and not re_mod.w2_weight.is_meta
    new_w13 = torch.full((2, 4, 4), 2.0, dtype=torch.bfloat16)
    new_w2 = torch.full((2, 4, 4), -3.0, dtype=torch.bfloat16)
    loaded = list(re_mod.load_weights([("gate_up_proj", new_w13), ("down_proj", new_w2)]))
    assert loaded == ["w13_weight", "w2_weight"]
    assert torch.equal(re_mod.w13_weight.data, new_w13)
    assert torch.equal(re_mod.w2_weight.data, new_w2)


def test_gdn_cs_sleep_lazy_profile_run_enters_cumem_pool_and_handles_inference_tensors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Lazy ChunkSyncedGDN init outside load_model() must enter CuMemAllocator.use_memory_pool and reset inference tensors."""
    from contextlib import contextmanager
    from types import SimpleNamespace

    from vllm.device_allocator.cumem import CuMemAllocator

    from invariant_kernel.kernels.gdn import cs_sleep

    class _FakeAlloc:
        default_tag = "default"

        def __init__(self, initial_tag: str) -> None:
            self.current_tag = initial_tag
            self.pointer_to_data: dict[int, SimpleNamespace] = {}
            self.pool_entries: list[str] = []
            self._in_pool = initial_tag != self.default_tag

        @contextmanager
        def use_memory_pool(self, tag: str | None = None):
            resolved = self.default_tag if tag is None else tag
            prev_tag, prev_in_pool = self.current_tag, self._in_pool
            self.current_tag = resolved
            self._in_pool = True
            self.pool_entries.append(resolved)
            try:
                yield
            finally:
                self.current_tag = prev_tag
                self._in_pool = prev_in_pool

    specs = [("state", (12 << 20,), torch.uint8)]
    orig_zeros = torch.zeros

    # 1. Lazy profile_run() path: current_tag == default_tag and running inside @torch.inference_mode().
    lazy_alloc = _FakeAlloc(initial_tag="default")

    def _recording_zeros(*args, **kwargs):
        t = orig_zeros(*args, **kwargs)
        if lazy_alloc._in_pool and t.numel() >= (10 << 20):
            lazy_alloc.pointer_to_data[t.data_ptr()] = SimpleNamespace(
                tag=lazy_alloc.current_tag,
                handle=(0, t.numel()),
            )
        return t

    monkeypatch.setattr(CuMemAllocator, "instance", lazy_alloc)
    monkeypatch.setattr(torch, "zeros", _recording_zeros)

    with torch.inference_mode():
        res = cs_sleep.alloc_cs_arena(specs, torch.device("cpu"))
        lazy_layer = SimpleNamespace(
            _flat_arena=res["_flat"],
            pos=orig_zeros(4, dtype=torch.int32),
            slot2row=orig_zeros(4, dtype=torch.int32),
            last_used=orig_zeros(4, dtype=torch.int64),
            _clock=orig_zeros(1, dtype=torch.int64),
            _slot2row={1: 1},
            _slot_pending=[1],
            _free=[],
            _row2slot={1: 1},
            _free_set=set(),
            _entry_pos={1: 5},
            _row_pos={1: 5},
            _published_pos={1: 5},
            _driver_managed=True,
            _last_used_host=[0, 1, 2, 3],
            _clock_host=7,
            _host_lru_valid=False,
        )

    assert res is not None
    assert lazy_alloc.pool_entries == [cs_sleep.CS_SLEEP_TAG]
    assert lazy_alloc.current_tag == "default"
    assert not res["_flat"].is_inference()
    assert not res["state"].is_inference()
    assert lazy_layer.pos.is_inference()

    # Worker.sleep() / Worker.wake_up() call _reset_layer OUTSIDE torch.inference_mode():
    # must zero both inference metadata tensors and normal _flat_arena without RuntimeError.
    cs_sleep._reset_layer(lazy_layer, zero_arena=False)
    assert lazy_layer._slot2row == {} and lazy_layer._free == [1, 2, 3]
    cs_sleep._reset_layer(lazy_layer, zero_arena=True)
    assert int(lazy_layer.pos.sum().item()) == 0
    assert int(lazy_layer._flat_arena[:16].sum().item()) == 0

    # 2. Eager load_model() path: current_tag == "weights" (!= default_tag) swaps tag without nesting.
    eager_alloc = _FakeAlloc(initial_tag="weights")

    def _recording_zeros_eager(*args, **kwargs):
        t = orig_zeros(*args, **kwargs)
        if eager_alloc._in_pool and t.numel() >= (10 << 20):
            eager_alloc.pointer_to_data[t.data_ptr()] = SimpleNamespace(
                tag=eager_alloc.current_tag,
                handle=(0, t.numel()),
            )
        return t

    monkeypatch.setattr(CuMemAllocator, "instance", eager_alloc)
    monkeypatch.setattr(torch, "zeros", _recording_zeros_eager)
    res_eager = cs_sleep.alloc_cs_arena(specs, torch.device("cpu"))
    assert res_eager is not None
    assert eager_alloc.pool_entries == []
    assert eager_alloc.current_tag == "weights"


def test_verl_multimodal_processor_placeholder_recovery_for_qwen3vl_and_qwen4vl() -> None:
    """Unified VeOmni compat must recover stripped <|image_pad|>/<|video_pad|> under transformers 5.27."""
    import verl.experimental.agent_loop.agent_loop as verl_agent_loop
    import verl.utils.tokenizer.tokenizer as verl_tok_mod

    from invariant_kernel.integrations.veomni.compat import (
        install_veomni_verl_compat,
        patch_verl_multimodal_processor_placeholder_compat,
    )

    status = install_veomni_verl_compat()
    assert status["verl_mm_placeholder_compat_installed"] is True
    assert patch_verl_multimodal_processor_placeholder_compat() is True
    assert getattr(
        verl_tok_mod.build_multimodal_processor_inputs,
        "_verl_mm_inputs_placeholder_patched",
        False,
    )
    assert (
        verl_agent_loop.build_multimodal_processor_inputs
        is verl_tok_mod.build_multimodal_processor_inputs
    )

    class _StrictVLProcessor:
        image_token = "<|image_pad|>"
        video_token = "<|video_pad|>"

        def __call__(self, *, text, images=None, videos=None, **_kwargs):
            samples = [text] if isinstance(text, str) else list(text)
            if images is not None:
                n_tok = sum(s.count(self.image_token) for s in samples)
                n_img = len(images) if isinstance(images, (list, tuple)) else 1
                if n_tok != n_img:
                    raise ValueError(f"Found total {n_tok} {self.image_token} tokens and {n_img} images.")
            if videos is not None:
                n_tok = sum(s.count(self.video_token) for s in samples)
                n_vid = len(videos) if isinstance(videos, (list, tuple)) else 1
                if n_tok != n_vid:
                    raise ValueError(f"Found total {n_tok} {self.video_token} tokens and {n_vid} videos.")
            return {"text": samples, "images": images, "videos": videos}

    proc = _StrictVLProcessor()

    # 1. Stripped Geo3K single-image prompt (skip_special_tokens=True removed <|image_pad|>).
    out1 = verl_agent_loop.build_multimodal_processor_inputs(
        proc, text=["Find angle x."], images=["img0"]
    )
    assert out1["text"] == ["<|image_pad|>"]

    # 2. Multi-image + video stripped prompt recovers exact counts.
    out2 = verl_agent_loop.build_multimodal_processor_inputs(
        proc, text=["Compare these."], images=["img0", "img1"], videos=["vid0"]
    )
    assert out2["text"] == ["<|image_pad|><|image_pad|><|video_pad|>"]

    # 3. Already-tagged prompt passes through untouched.
    out3 = verl_agent_loop.build_multimodal_processor_inputs(
        proc, text=["Look at <|image_pad|> carefully"], images=["img0"]
    )
    assert out3["text"] == ["Look at <|image_pad|> carefully"]

    # 4. Text-only prompt passes through untouched.
    out4 = verl_agent_loop.build_multimodal_processor_inputs(
        proc, text=["Pure text DAPO prompt"], images=None, videos=None
    )
    assert out4["text"] == ["Pure text DAPO prompt"]










