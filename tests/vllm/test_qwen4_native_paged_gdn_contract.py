# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""CPU contracts for Qwen4-35B / Qwen3.8 native-paged GDN workspace ownership."""

from __future__ import annotations

import inspect
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch

from invariant_kernel.integrations.vllm.qwen3_8 import gdn as qwen38_gdn
from invariant_kernel.integrations.vllm.qwen3_8.model_state import (
    build_qwen38_invariant_model_state_cls,
)


def _qwen4_35b_config() -> dict:
    return {
        "text_config": {
            "model_type": "qwen4_moe_text",
            "hidden_size": 2048,
            "num_hidden_layers": 40,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "hidden_act": "silu",
            "output_gate_type": "sigmoid",
            "mamba_ssm_dtype": "float32",
            "layer_types": [
                kind
                for _ in range(10)
                for kind in (
                    "linear_attention",
                    "linear_attention",
                    "linear_attention",
                    "full_attention",
                )
            ],
        }
    }


def _qwen38_config() -> dict:
    return {
        "text_config": {
            "model_type": "qwen4_exp_text",
            "hidden_size": 2560,
            "num_hidden_layers": 48,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 48,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "hidden_act": "silu",
            "output_gate_type": "sigmoid",
            "mamba_ssm_dtype": "float32",
            "layer_types": [
                kind
                for _ in range(12)
                for kind in (
                    "linear_attention",
                    "linear_attention",
                    "linear_attention",
                    "full_attention",
                )
            ],
        }
    }


def test_qwen4_35b_tp1_b512_native_paged_eliminates_duplicate_pool_and_fits_util075():
    """NativePagedGDN removes >30 GiB duplicate conv+entry state on Qwen4-35B TP=1 B=512."""
    gib = 1024**3
    legacy_bytes = qwen38_gdn.estimate_qwen38_gdn_private_workspace_bytes(
        _qwen4_35b_config(),
        rollout_tp=1,
        max_num_seqs=512,
        causal_wy=True,
        native_paged=False,
    )
    native_bytes = qwen38_gdn.estimate_qwen38_gdn_private_workspace_bytes(
        _qwen4_35b_config(),
        rollout_tp=1,
        max_num_seqs=512,
        causal_wy=True,
        native_paged=True,
    )

    saved_gib = (legacy_bytes - native_bytes) / gib
    assert legacy_bytes / gib > 65.0
    assert native_bytes / gib < 38.0
    assert saved_gib > 30.0  # 30 layers * 513 rows * (conv + FP32 entry) ~= 30.76 GiB

    # Real B200 budget check at gpu_memory_utilization=0.75 (133.76 GiB cap):
    # weights=66.39 GiB + transient_reserve=3.01 GiB = 69.40 GiB.
    util_075_cap_gib = 178.35 * 0.75
    base_non_gdn_gib = 66.39 + 3.01
    assert base_non_gdn_gib + (legacy_bytes / gib) > util_075_cap_gib
    kv_headroom_gib = util_075_cap_gib - (base_non_gdn_gib + (native_bytes / gib))
    assert kv_headroom_gib > 25.0

    # Qwen3.8 TP=4 B=512 also saves >13 GiB/GPU of duplicate private state.
    q38_legacy = qwen38_gdn.estimate_qwen38_gdn_private_workspace_bytes(
        _qwen38_config(),
        rollout_tp=4,
        max_num_seqs=512,
        causal_wy=True,
        native_paged=False,
    )
    q38_native = qwen38_gdn.estimate_qwen38_gdn_private_workspace_bytes(
        _qwen38_config(),
        rollout_tp=4,
        max_num_seqs=512,
        causal_wy=True,
        native_paged=True,
    )
    assert (q38_legacy - q38_native) / gib > 13.5


@pytest.mark.parametrize(
    ("enable_pc", "enable_cp", "cache_mode", "expected"),
    [
        (False, True, "none", True),
        (False, False, "none", True),
        (True, True, "align", True),
        (True, False, "none", True),
        (True, False, "align", False),
    ],
)
def test_use_native_paged_gdn_policy_matrix(enable_pc, enable_cp, cache_mode, expected):
    cfg = SimpleNamespace(
        cache_config=SimpleNamespace(
            enable_prefix_caching=enable_pc,
            mamba_cache_mode=cache_mode,
        ),
        scheduler_config=SimpleNamespace(enable_chunked_prefill=enable_cp),
    )
    assert qwen38_gdn._use_native_paged_gdn(cfg) is expected


def test_native_gdn_workspace_binds_qwen4_gdn_skips_ple_and_rejects_mixed_or_unbound(
    monkeypatch,
):
    """NativeGDNWorkspace skips PLE SHORT_CONV groups, binds Qwen4 GDN TP>=1 layers onto
    native Mamba pages with zero duplicate conv/entry allocation, and fails closed on
    mixed or unbound GDN layers."""
    pytest.importorskip("vllm")
    from vllm.v1.kv_cache_interface import MambaSpec
    import vllm.model_executor.layers.mamba.mamba_utils as vllm_mamba_utils

    from invariant_kernel.integrations.vllm.qwen3_5.native_gdn import NativeGDNWorkspace
    from invariant_kernel.kernels.gdn import causal_wy_prefill as cwy_prefill

    monkeypatch.setattr(vllm_mamba_utils, "is_conv_state_dim_first", lambda: False)
    monkeypatch.setattr(cwy_prefill, "causal_wy_prefill_eligible", lambda **_kw: True)

    num_pages, cap = 8, 2
    gdn_layers = {}
    for idx in (0, 1):
        name = f"model.layers.{idx}.linear_attn"
        gdn_layers[name] = SimpleNamespace(
            _qwen38_native_pages=True,
            prefix=name,
            A_log=torch.zeros(12, dtype=torch.float32),
            dt_bias=torch.zeros(12, dtype=torch.float32),
            conv1d=SimpleNamespace(
                weight=torch.zeros(2560, 1, 4, dtype=torch.bfloat16),
                bias=None,
            ),
            num_k_heads=16,
            num_v_heads=48,
            tp_size=4,
            head_k_dim=128,
            head_v_dim=128,
            activation="silu",
            kv_cache=(
                torch.zeros((num_pages, 3, 2560), dtype=torch.bfloat16),
                torch.zeros((num_pages, 12, 128, 128), dtype=torch.float32),
            ),
        )
    ple_layer = SimpleNamespace(prefix="model.layers.2.ple")

    mamba_sig = inspect.signature(MambaSpec.__init__).parameters
    gdn_kw = dict(shapes=((3, 2560), (12, 128, 128)), dtypes=(torch.bfloat16, torch.float32), block_size=832)
    ple_kw = dict(shapes=((9, 8192),), dtypes=(torch.bfloat16,), block_size=832)
    if "mamba_cache_mode" in mamba_sig:
        gdn_kw["mamba_cache_mode"] = "align"
        ple_kw["mamba_cache_mode"] = "align"
    gdn_spec = MambaSpec(**gdn_kw)
    ple_spec = MambaSpec(**ple_kw)
    wrapped_ple = SimpleNamespace(first_spec=ple_spec)

    runner = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=cap),
        compilation_config=SimpleNamespace(
            static_forward_context={**gdn_layers, "model.layers.2.ple": ple_layer}
        ),
        kv_cache_config=SimpleNamespace(
            kv_cache_groups=[
                SimpleNamespace(kv_cache_spec=wrapped_ple, layer_names=["model.layers.2.ple"]),
                SimpleNamespace(kv_cache_spec=gdn_spec, layer_names=list(gdn_layers)),
            ]
        ),
    )

    # Tails allocate upfront in __init__ (during profile_run, before determine_available_memory).
    ws = NativeGDNWorkspace(runner)
    assert set(ws.modules) == set(gdn_layers)
    assert set(ws.cwy_tails) == set(gdn_layers)

    # bind() skips PLE SHORT_CONV and aliases layer.kv_cache directly (zero duplicate pools).
    ws.bind(runner)
    assert set(ws.states) == set(gdn_layers)
    assert list(ws.groups) == [1]
    for name, layer in gdn_layers.items():
        st = ws.states[name]
        assert layer._qwen35_native_state is st
        assert st.ssm_state is None
        assert st._causal_wy_mode is True
        assert st.entry_state.data_ptr() == layer.kv_cache[1].data_ptr()
        assert st.conv_state.data_ptr() == layer.kv_cache[0].data_ptr()

    # Non-SM100 3-payload CPR fallback also supports Qwen3.8 TP=4 without raising Qwen3.5 TP1 error.
    monkeypatch.setattr(cwy_prefill, "causal_wy_prefill_eligible", lambda **_kw: False)
    for layer in gdn_layers.values():
        layer.kv_cache = (
            torch.zeros((num_pages, 3, 2560), dtype=torch.bfloat16),
            torch.zeros((num_pages, 12, 128, 128), dtype=torch.float32),
            torch.zeros((num_pages, 12, 128, 128), dtype=torch.float32),
        )
    ws_cpr = NativeGDNWorkspace(runner)
    ws_cpr.bind(runner)
    assert ws_cpr._resync_copy_plan is None
    assert len(ws_cpr.states) == 2

    # Mixed GDN + non-GDN group fails closed.
    runner.kv_cache_config.kv_cache_groups[1].layer_names = [
        "model.layers.0.linear_attn",
        "model.layers.2.ple",
    ]
    with pytest.raises(ValueError, match="mixes GDN and non-GDN"):
        ws_cpr.bind(runner)

    # Unbound GDN layer fails closed.
    runner.kv_cache_config.kv_cache_groups[1].layer_names = ["model.layers.0.linear_attn"]
    with pytest.raises(RuntimeError, match="failed to bind 1 GDN layers"):
        ws_cpr.bind(runner)


def test_qwen38_forward_core_native_pages_dispatches_and_fails_closed_without_lazy_alloc(
    monkeypatch,
):
    """Native-paged Qwen3.8/Qwen4-35B GDN never lazily allocates private ChunkSyncedGDN."""
    fwd_calls = []

    def _fake_native_forward(layer, mixed_qkv, b, a, core_attn_out):
        fwd_calls.append(layer.prefix)
        core_attn_out.fill_(1.0)

    monkeypatch.setattr(
        "invariant_kernel.integrations.vllm.qwen3_5.native_gdn.native_forward_core",
        _fake_native_forward,
    )
    monkeypatch.setattr(
        qwen38_gdn,
        "_get_qwen38_layer_state",
        lambda _layer: (_ for _ in ()).throw(
            AssertionError("private ChunkSyncedGDN lazy allocator must not run in native-paged mode")
        ),
    )

    fwd_ctx = SimpleNamespace(attn_metadata={"model.layers.0.linear_attn": object()})
    monkeypatch.setitem(
        sys.modules,
        "vllm.forward_context",
        SimpleNamespace(get_forward_context=lambda: fwd_ctx),
    )

    layer = SimpleNamespace(prefix="model.layers.0.linear_attn", _qwen38_native_pages=True)
    x = torch.zeros((2, 8), dtype=torch.bfloat16)
    b = torch.zeros((2, 2), dtype=torch.bfloat16)
    a = torch.zeros((2, 2), dtype=torch.bfloat16)
    out = torch.zeros((2, 2, 4), dtype=torch.bfloat16)

    # Unbound native-paged layer fails closed without allocating private state.
    with pytest.raises(RuntimeError, match="NativeGDNWorkspace.bind"):
        qwen38_gdn._qwen38_forward_core(layer, x, b, a, out)
    assert not hasattr(layer, "_isoexec_gdn")

    # Bound native-paged layer dispatches cleanly to native_forward_core.
    layer._qwen35_native_state = object()
    qwen38_gdn._qwen38_forward_core(layer, x, b, a, out)
    assert fwd_calls == ["model.layers.0.linear_attn"]
    assert torch.all(out == 1.0)
    assert not hasattr(layer, "_isoexec_gdn")


def test_qwen38_model_state_native_pages_lifecycle_preserves_physical_page_ids(monkeypatch):
    """Under native-paged GDN, Qwen38InvariantModelState runs super().preprocess_state
    before workspace.prepare_v2 and preserves physical Mamba page IDs untouched."""
    events: list[str] = []

    class FakeBaseModelState:
        def __init__(self, model, attn_metadata):
            self.model = model
            self.max_num_reqs = 512
            self._attn_metadata = attn_metadata

        def add_request(self, req_index, new_req_data):
            events.append(f"super.add:{req_index}:{new_req_data.req_id}")

        def remove_request(self, req_id):
            events.append(f"super.remove:{req_id}")

        def preprocess_state(self, *args, **kwargs):
            events.append("super.preprocess")

        def prepare_attn(self, *args, **kwargs):
            return self._attn_metadata

    class FakeGDNAttentionMetadata:
        pass

    full_mode = object()
    for name in (
        "vllm",
        "vllm.models",
        "vllm.models.qwen4_exp",
        "vllm.models.qwen4_exp.nvidia",
        "vllm.config",
        "vllm.v1",
        "vllm.v1.attention",
        "vllm.v1.attention.backends",
    ):
        if name not in sys.modules:
            mod = ModuleType(name)
            mod.__path__ = []
            monkeypatch.setitem(sys.modules, name, mod)
    ms_mod = ModuleType("vllm.models.qwen4_exp.nvidia.model_state")
    ms_mod.Qwen4ExpModelState = FakeBaseModelState
    comp_mod = ModuleType("vllm.config.compilation")
    comp_mod.CUDAGraphMode = SimpleNamespace(FULL=full_mode)
    gdn_md_mod = ModuleType("vllm.v1.attention.backends.gdn_attn")
    gdn_md_mod.GDNAttentionMetadata = FakeGDNAttentionMetadata
    monkeypatch.setitem(sys.modules, ms_mod.__name__, ms_mod)
    monkeypatch.setitem(sys.modules, comp_mod.__name__, comp_mod)
    monkeypatch.setitem(sys.modules, gdn_md_mod.__name__, gdn_md_mod)

    gdn_cls = type("QwenGatedDeltaNetAttention", (), {})
    layers = []
    metadata = {}
    for i in range(30):
        layer = gdn_cls()
        layer.prefix = f"model.layers.{i}.linear_attn"
        layers.append(layer)
        md = FakeGDNAttentionMetadata()
        md.num_decodes = 2
        md.num_prefills = 0
        md.spec_sequence_masks = None
        md.spec_state_indices_tensor = None
        md.non_spec_state_indices_tensor = torch.tensor([42, 99], dtype=torch.int32)
        metadata[layer.prefix] = md

    cfg = SimpleNamespace(text_config=SimpleNamespace(**_qwen4_35b_config()["text_config"]))
    model = SimpleNamespace(config=cfg, modules=lambda: iter(layers))
    state_cls = build_qwen38_invariant_model_state_cls()
    ms = state_cls(model, metadata)

    ws = SimpleNamespace(
        prepare_v2=lambda runner, ib: events.append(f"ws.prepare_v2:{ib.num_reqs}"),
        release=lambda rid: events.append(f"ws.release:{rid}"),
    )
    ms._qwen35_workspace = ws
    ms._qwen35_runner = object()

    ms.add_request(0, SimpleNamespace(req_id="req-0", num_computed_tokens=0))
    assert ms._qwen38_slots_by_request == {}
    ib = SimpleNamespace(
        num_reqs=2,
        idx_mapping=torch.tensor([0, 1], dtype=torch.int32),
    )
    ms.preprocess_state(ib, (), SimpleNamespace(kv_cache_groups=[]), torch.zeros(2))
    assert events == ["super.add:0:req-0", "super.preprocess", "ws.prepare_v2:2"]
    assert model._batch_invariant_qwen38_gdn_native_pages is True

    # prepare_attn must preserve physical Mamba page IDs [42, 99] untouched!
    out_md = ms.prepare_attn(ib, full_mode)
    for layer in layers:
        assert out_md[layer.prefix].non_spec_state_indices_tensor.tolist() == [42, 99]

    # Speculative metadata still fails closed.
    metadata[layers[0].prefix].spec_sequence_masks = torch.ones(1, dtype=torch.bool)
    with pytest.raises(RuntimeError, match="non-speculative"):
        ms.prepare_attn(ib, full_mode)
    metadata[layers[0].prefix].spec_sequence_masks = None

    # R2-P1-20: Partial native GDN metadata (29/30 layers) must fail closed and clear pending
    # workspace step state so finish() never advances request positions.
    ws.step = {"req-0": (1, 0, 1)}
    fake_group = SimpleNamespace(in_real_step=True)
    ws.groups = {0: fake_group}
    removed_md = metadata.pop(layers[-1].prefix)
    ms.preprocess_state(ib, (), SimpleNamespace(kv_cache_groups=[]), torch.zeros(2))
    with pytest.raises(RuntimeError, match="contains only 29/30 GDN layers"):
        ms.prepare_attn(ib, full_mode)
    assert ws.step == {}
    assert fake_group.in_real_step is False

    # Zero GDN metadata on a real step fails closed, while dummy memory profiling is permitted.
    ms._attn_metadata = {}
    ms.preprocess_state(ib, (), SimpleNamespace(kv_cache_groups=[]), torch.zeros(2))
    with pytest.raises(RuntimeError, match="zero GDN metadata entries on a real step"):
        ms.prepare_attn(ib, full_mode)
    # Without preprocess_state (memory profiling dummy step), empty metadata is accepted.
    assert ms.prepare_attn(ib, full_mode) == {}
    metadata[layers[-1].prefix] = removed_md
    ms._attn_metadata = metadata

    ms.remove_request("req-0")
    assert events[-2:] == ["super.remove:req-0", "ws.release:req-0"]


def test_r2_p1_20_qwen38_forward_core_missing_metadata_zeroes_dummy_and_fails_real_step(
    monkeypatch,
):
    """R2-P1-20: _qwen38_forward_core writes deterministic zeros on dummy miss and fails closed on real/partial steps."""
    fwd_ctx = SimpleNamespace(attn_metadata=None)
    monkeypatch.setitem(
        sys.modules,
        "vllm.forward_context",
        SimpleNamespace(get_forward_context=lambda: fwd_ctx),
    )

    x = torch.zeros((2, 8), dtype=torch.bfloat16)
    b = torch.zeros((2, 2), dtype=torch.bfloat16)
    a = torch.zeros((2, 2), dtype=torch.bfloat16)

    # 1. Dummy profiling step (attn_metadata=None, in_real_step=False): writes deterministic zeros.
    layer_dummy = SimpleNamespace(
        prefix="model.layers.0.linear_attn",
        _qwen38_native_pages=True,
        _qwen35_native_state=SimpleNamespace(group=SimpleNamespace(in_real_step=False)),
    )
    out_garbage = torch.full((2, 2, 4), 7.0, dtype=torch.bfloat16)
    qwen38_gdn._qwen38_forward_core(layer_dummy, x, b, a, out_garbage)
    assert torch.equal(out_garbage, torch.zeros_like(out_garbage))

    # 2. Real step (in_real_step=True) with missing metadata fails closed and clears in_real_step.
    real_group = SimpleNamespace(in_real_step=True)
    layer_real = SimpleNamespace(
        prefix="model.layers.0.linear_attn",
        _qwen38_native_pages=True,
        _qwen35_native_state=SimpleNamespace(group=real_group),
    )
    with pytest.raises(RuntimeError, match="missing attention metadata during a real step"):
        qwen38_gdn._qwen38_forward_core(layer_real, x, b, a, out_garbage)
    assert real_group.in_real_step is False

    # 3. Partial GDN metadata dict (another layer's GDNAttentionMetadata present) fails closed.
    class FakeGDNAttentionMetadata:
        pass

    gdn_md_mod = ModuleType("vllm.v1.attention.backends.gdn_attn")
    gdn_md_mod.GDNAttentionMetadata = FakeGDNAttentionMetadata
    monkeypatch.setitem(sys.modules, gdn_md_mod.__name__, gdn_md_mod)
    fwd_ctx.attn_metadata = {"model.layers.1.linear_attn": FakeGDNAttentionMetadata()}
    with pytest.raises(RuntimeError, match="missing from partial GDN attention metadata"):
        qwen38_gdn._qwen38_forward_core(layer_dummy, x, b, a, out_garbage)


def test_ensure_native_gdn_v2_hooks_coexists_with_qwen35_sampler_policy(monkeypatch):
    """ensure_native_gdn_v2_hooks installs V2 hooks without freezing Qwen3.5's sampler lock."""
    from invariant_kernel.integrations.vllm.qwen3_5 import native_gdn

    class FakeRunner:
        def load_model(self):
            return None

        def profile_run(self):
            return None

        def profile_cudagraph_memory(self):
            return None

        def initialize_kv_cache(self):
            return None

        def execute_model(self, scheduler_output):
            return None

        def shutdown(self):
            return None

    runner_mod = ModuleType("vllm.v1.worker.gpu.model_runner")
    runner_mod.GPUModelRunner = FakeRunner
    monkeypatch.setitem(sys.modules, runner_mod.__name__, runner_mod)
    monkeypatch.setattr(native_gdn, "pin_gdn_v2_kernels", lambda: None)
    monkeypatch.setattr(native_gdn, "lift_gdn_batch_invariance_veto", lambda: None)
    monkeypatch.setattr(native_gdn, "register_v2_gdn_wake_reset", lambda: True)
    monkeypatch.setattr(native_gdn, "_installed", False)
    monkeypatch.setattr(native_gdn, "_sampler_enabled", False)

    native_gdn.ensure_native_gdn_v2_hooks(owner="Qwen3.8 GDN")
    assert getattr(FakeRunner, "_qwen35_native_v2_hooked", False) is True
    assert native_gdn._installed is False

    # Subsequent Qwen3.5 install_native_gdn_runtime(install_sampler=True) succeeds cleanly.
    native_gdn.install_native_gdn_runtime(install_sampler=True)
    assert native_gdn._installed is True
    assert native_gdn._sampler_enabled is True


def test_qwen38_native_pages_disables_internal_prefill_checkpoint_alignment(monkeypatch):
    """Qwen3.8/Qwen4-35B native-paged GDN reports get_cache_checkpoint_alignment() -> None."""
    pytest.importorskip("vllm")
    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
        QwenGatedDeltaNetAttention,
    )

    monkeypatch.setattr(qwen38_gdn, "_INSTANCE_GUARD_INSTALLED", False)
    orig_init = QwenGatedDeltaNetAttention.__init__
    orig_ckpt = getattr(QwenGatedDeltaNetAttention, "get_cache_checkpoint_alignment", None)
    try:
        qwen38_gdn._install_qwen38_instance_guard()
        if orig_ckpt is not None:
            native_layer = SimpleNamespace(_qwen38_native_pages=True, _checkpoint_alignment=64)
            legacy_layer = SimpleNamespace(_qwen38_native_pages=False, _checkpoint_alignment=64)
            assert QwenGatedDeltaNetAttention.get_cache_checkpoint_alignment(native_layer) is None
            assert QwenGatedDeltaNetAttention.get_cache_checkpoint_alignment(legacy_layer) == 64
    finally:
        QwenGatedDeltaNetAttention.__init__ = orig_init
        if orig_ckpt is not None:
            QwenGatedDeltaNetAttention.get_cache_checkpoint_alignment = orig_ckpt
