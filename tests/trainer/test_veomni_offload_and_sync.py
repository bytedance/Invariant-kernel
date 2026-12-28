# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Contracts and GPU verification for VeOmni FSDP2 pinned offload and cu_seqlens sync caching."""

from __future__ import annotations

import os
import socket
import sys
import types
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn


# ===========================================================================
# 1. CPU Contract Tests (always run under `pytest --contract`, zero skips)
# ===========================================================================


def test_veomni_offload_compat_patches_non_blocking_helpers_and_export_cpu(monkeypatch) -> None:
    from invariant_kernel.integrations.veomni.compat import install_veomni_verl_compat

    fake_veomni = types.ModuleType("veomni")
    fake_models = types.ModuleType("veomni.models")
    fake_ckpt = types.ModuleType("veomni.models.checkpoint")
    fake_ckpt.get_checkpoint_tensor_converter = lambda _m: None
    fake_dist = types.ModuleType("veomni.distributed")
    fake_ps = types.ModuleType("veomni.distributed.parallel_state")
    fake_ps._init_parallel_state = lambda **kw: kw
    fake_ps.get_parallel_state = lambda: SimpleNamespace(ep_enabled=False)

    monkeypatch.delitem(sys.modules, "veomni.models.checkpoint_tensor_loading", raising=False)

    sync_calls: list[str] = []
    empty_cache_calls: list[str] = []

    class _FakeStream:
        def synchronize(self) -> None:
            sync_calls.append("stream_sync")

    class _FakeDeviceMod:
        @staticmethod
        def is_available() -> bool:
            return True

        @staticmethod
        def current_stream():
            return _FakeStream()

        @staticmethod
        def empty_cache() -> None:
            empty_cache_calls.append("empty_cache")

    fake_verl = types.ModuleType("verl")
    fake_verl_utils = types.ModuleType("verl.utils")
    fake_verl_dev = types.ModuleType("verl.utils.device")
    fake_verl_dev.get_device_id = lambda: "cpu"
    fake_verl_dev.get_torch_device = lambda: _FakeDeviceMod

    fake_workers = types.ModuleType("verl.workers")
    fake_engine_pkg = types.ModuleType("verl.workers.engine")
    fake_engine_pkg.EngineRegistry = SimpleNamespace(
        _engines={"language_model": {"veomni": {"cuda": object()}}}
    )
    fake_veomni_engine_pkg = types.ModuleType("verl.workers.engine.veomni")
    fake_veomni_utils = types.ModuleType("verl.workers.engine.veomni.utils")
    fake_veomni_ti = types.ModuleType("verl.workers.engine.veomni.transformer_impl")

    def _orig_offload_model(model, empty_cache: bool = True):
        raise AssertionError("stock offload_veomni_model_to_cpu should be patched")

    def _orig_load_model(model):
        raise AssertionError("stock load_veomni_model_to_gpu should be patched")

    def _orig_offload_opt(optimizer):
        raise AssertionError("stock offload_veomni_optimizer should be patched")

    def _orig_load_opt(optimizer, device_id):
        raise AssertionError("stock load_veomni_optimizer should be patched")

    orig_export_calls: list[str] = []

    class _FakeVeOmniEngine:
        def get_per_tensor_param(self, **kwargs):
            orig_export_calls.append("orig_export")
            return iter(()), None

    fake_veomni_utils.offload_veomni_model_to_cpu = _orig_offload_model
    fake_veomni_utils.load_veomni_model_to_gpu = _orig_load_model
    fake_veomni_utils.offload_veomni_optimizer = _orig_offload_opt
    fake_veomni_utils.load_veomni_optimizer = _orig_load_opt
    fake_veomni_utils.get_moe_param_handler = lambda _mt, _ep: (lambda n, t, expert_id_base=0: [(n, t)])

    fake_veomni_ti.offload_veomni_model_to_cpu = _orig_offload_model
    fake_veomni_ti.load_veomni_model_to_gpu = _orig_load_model
    fake_veomni_ti.offload_veomni_optimizer = _orig_offload_opt
    fake_veomni_ti.load_veomni_optimizer = _orig_load_opt
    fake_veomni_ti.VeOmniEngine = _FakeVeOmniEngine
    fake_veomni_ti.get_checkpoint_tensor_converter = lambda _m: None
    fake_veomni_ti.fsdp_version = lambda _m: 2
    fake_veomni_ti.convert_weight_keys = lambda params, _m: params
    fake_veomni_ti.parallel_state = fake_ps
    fake_veomni_ti.get_device_id = lambda: "cpu"

    for mod_name, mod in (
        ("veomni", fake_veomni),
        ("veomni.models", fake_models),
        ("veomni.models.checkpoint", fake_ckpt),
        ("veomni.distributed", fake_dist),
        ("veomni.distributed.parallel_state", fake_ps),
        ("verl", fake_verl),
        ("verl.utils", fake_verl_utils),
        ("verl.utils.device", fake_verl_dev),
        ("verl.workers", fake_workers),
        ("verl.workers.engine", fake_engine_pkg),
        ("verl.workers.engine.veomni", fake_veomni_engine_pkg),
        ("verl.workers.engine.veomni.utils", fake_veomni_utils),
        ("verl.workers.engine.veomni.transformer_impl", fake_veomni_ti),
    ):
        monkeypatch.setitem(sys.modules, mod_name, mod)

    status = install_veomni_verl_compat()
    assert status["verl_engine_registered"] is True
    assert fake_veomni_utils.offload_veomni_model_to_cpu is fake_veomni_ti.offload_veomni_model_to_cpu
    assert fake_veomni_utils.load_veomni_model_to_gpu is fake_veomni_ti.load_veomni_model_to_gpu
    assert fake_veomni_utils.offload_veomni_optimizer is fake_veomni_ti.offload_veomni_optimizer
    assert fake_veomni_utils.load_veomni_optimizer is fake_veomni_ti.load_veomni_optimizer
    assert getattr(_FakeVeOmniEngine.get_per_tensor_param, "_fast_fsdp2_export_patched", False)

    # Idempotency check: second call must not clobber an outer wrapper on get_per_tensor_param.
    outer_wrapped = _FakeVeOmniEngine.get_per_tensor_param
    install_veomni_verl_compat()
    assert _FakeVeOmniEngine.get_per_tensor_param is outer_wrapped

    # Exercise model offload/reload call patterns (recording non_blocking=True + multi-group IDLE reset).
    to_calls: list[tuple[tuple, dict]] = []
    reshard_calls: list[str] = []

    class _FakeModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.ones(4, 4))
            self.config = SimpleNamespace(model_type="qwen3_5_moe")

        def reshard(self) -> None:
            reshard_calls.append("reshard")

        def to(self, *args, **kwargs):
            to_calls.append((args, kwargs))
            return self

    model = _FakeModel()

    # Fake multi-group FSDP state on the model.
    from torch.distributed.fsdp._fully_shard._fsdp_common import TrainingState
    import torch.distributed.fsdp._fully_shard._fsdp_state as fsdp_state_mod

    g0 = SimpleNamespace(_training_state=TrainingState.FORWARD)
    g1 = SimpleNamespace(_training_state=TrainingState.PRE_BACKWARD)
    fake_state = SimpleNamespace(_fsdp_param_groups=[g0, g1])
    monkeypatch.setattr(fsdp_state_mod, "_get_module_fsdp_state", lambda m: fake_state if m is model else None)

    # When already on CPU, offload resets multi-group training states, reshards, skips redundant .to(), syncs & empties cache.
    fake_veomni_utils.offload_veomni_model_to_cpu(model, empty_cache=True)
    assert g0._training_state is TrainingState.IDLE
    assert g1._training_state is TrainingState.IDLE
    assert reshard_calls == ["reshard"]
    assert to_calls == []
    assert len(sync_calls) == 1
    assert empty_cache_calls == ["empty_cache"]

    # When a non-CPU tensor is present, offload calls model.to("cpu", non_blocking=True) + sync + empty_cache.
    monkeypatch.setattr(
        "invariant_kernel.integrations.veomni.compat._has_non_cpu_tensor",
        lambda _m: True,
    )
    fake_veomni_utils.offload_veomni_model_to_cpu(model, empty_cache=True)
    assert to_calls == [(("cpu",), {"non_blocking": True})]
    assert len(sync_calls) == 2
    assert len(empty_cache_calls) == 2

    # Load calls model.to(device, non_blocking=True) + sync.
    to_calls.clear()
    fake_veomni_utils.load_veomni_model_to_gpu(model)
    assert to_calls == [(("cpu",), {"non_blocking": True})]
    assert len(sync_calls) == 3

    # Fast FSDP2 get_per_tensor_param streams state_dict without calling load_veomni_model_to_gpu.
    monkeypatch.setattr(
        "invariant_kernel.integrations.veomni.compat._has_non_cpu_tensor",
        lambda _m: False,
    )
    load_spy: list[str] = []
    monkeypatch.setattr(fake_veomni_ti, "load_veomni_model_to_gpu", lambda _m: load_spy.append("load"))
    eng = _FakeVeOmniEngine()
    eng.module = model
    eng._is_offload_param = True
    eng._uses_fsdp2_cpu_offload_policy = False
    gen, meta = eng.get_per_tensor_param()
    assert meta is None
    assert load_spy == []
    assert orig_export_calls == []
    exported = list(gen)
    assert len(exported) == 1 and exported[0][0] == "w"
    assert torch.equal(exported[0][1], model.w)

    # Custom checkpoint converter falls back to original get_per_tensor_param.
    monkeypatch.setattr(
        fake_veomni_ti,
        "get_checkpoint_tensor_converter",
        lambda _m: SimpleNamespace(export_weights=lambda _x: iter(())),
    )
    eng.get_per_tensor_param()
    assert orig_export_calls == ["orig_export"]

    # Optimizer offload/load handles MultiOptimizer and single Optimizer cleanly.
    opt_moves: list[tuple[object, bool]] = []

    class _TrackedTensor(torch.Tensor):
        @staticmethod
        def __new__(cls, data, fake_dev_type="cuda"):
            t = torch.Tensor._make_subclass(cls, data)
            t._fake_dev_type = fake_dev_type
            return t

        @property
        def device(self):
            return SimpleNamespace(type=self._fake_dev_type)

        def to(self, dev, non_blocking=False):
            opt_moves.append((dev, non_blocking))
            return _TrackedTensor(self.detach().clone(), fake_dev_type="cpu" if dev == "cpu" else "cuda")

    p_opt = nn.Parameter(torch.zeros(4))
    sub_opt = SimpleNamespace(
        param_groups=[{"params": [p_opt]}],
        state={
            p_opt: {
                "exp_avg": _TrackedTensor(torch.ones(4), "cuda"),
                "step": _TrackedTensor(torch.tensor(1.0), "cpu"),
            }
        },
    )
    multi_opt = SimpleNamespace(_is_multi_optimizer=True, optimizers_dict={"dense": sub_opt})
    sync_before = len(sync_calls)
    ec_before = len(empty_cache_calls)
    fake_veomni_utils.offload_veomni_optimizer(multi_opt)
    assert opt_moves == [("cpu", True)]
    assert len(sync_calls) == sync_before + 1
    assert len(empty_cache_calls) == ec_before + 1

    opt_moves.clear()
    fake_veomni_utils.load_veomni_optimizer(multi_opt, "cuda:0")
    assert opt_moves == [("cuda:0", True), ("cuda:0", True)]
    assert len(sync_calls) == sync_before + 2


def test_validate_explicit_cu_seqlens_caches_per_rows_and_fails_closed_cpu(monkeypatch) -> None:
    from invariant_kernel.integrations.transformers.qwen3_5.row_metadata import RowMetadata
    from invariant_kernel.integrations.veomni._common import validate_explicit_cu_seqlens

    equal_calls = 0
    orig_equal = torch.equal

    def _counting_equal(a, b):
        nonlocal equal_calls
        equal_calls += 1
        return orig_equal(a, b)

    monkeypatch.setattr(torch, "equal", _counting_equal)

    cu_expected = torch.tensor([0, 3, 5], dtype=torch.int32)
    rows = RowMetadata(
        lengths=[3, 2],
        tokens=5,
        indices=torch.arange(5, dtype=torch.long),
        cu_seqlens=cu_expected,
        dense_batch=1,
        packed=True,
    )

    # 1. Explicit cu_seq_lens_q validated once per rows across 80 layer/recompute calls!
    explicit_cu = torch.tensor([0, 3, 5], dtype=torch.int32)
    for _ in range(80):
        validate_explicit_cu_seqlens(explicit_cu, rows.cu_seqlens, rows=rows)
    assert equal_calls == 1

    # 2. Exact identity fast-path (rows.cu_seqlens) performs 0 torch.equal calls.
    for _ in range(40):
        validate_explicit_cu_seqlens(rows.cu_seqlens, rows.cu_seqlens, rows=rows)
    assert equal_calls == 1

    # 3. Same works under torch.no_grad(); torch.inference_mode() has no tensor _version
    #    counter so it deliberately skips caching to remain unconditionally fail-closed.
    with torch.no_grad():
        for _ in range(40):
            validate_explicit_cu_seqlens(explicit_cu, rows.cu_seqlens, rows=rows)
    assert equal_calls == 1

    with torch.inference_mode():
        inf_expected = torch.tensor([0, 3, 5], dtype=torch.int32)
        inf_cu = torch.tensor([0, 3, 5], dtype=torch.int32)
        inf_rows = RowMetadata(
            lengths=[3, 2],
            tokens=5,
            indices=torch.arange(5, dtype=torch.long),
            cu_seqlens=inf_expected,
            dense_batch=1,
            packed=True,
        )
        for _ in range(3):
            validate_explicit_cu_seqlens(inf_cu, inf_rows.cu_seqlens, rows=inf_rows)
        assert equal_calls == 4
        inf_cu[1] = 4
        with pytest.raises(RuntimeError, match="disagreeing with validated rows"):
            validate_explicit_cu_seqlens(inf_cu, inf_rows.cu_seqlens, rows=inf_rows)
    assert equal_calls == 5

    # 4. Fail-closed: different tensor with mismatching values misses cache and raises!
    bad_cu = torch.tensor([0, 2, 5], dtype=torch.int32)
    with pytest.raises(RuntimeError, match="disagreeing with validated rows"):
        validate_explicit_cu_seqlens(bad_cu, rows.cu_seqlens, rows=rows)
    assert equal_calls == 6

    # 5. Fail-closed: in-place mutation of the previously validated tensor bumps _version and raises!
    explicit_cu[1] = 4
    with pytest.raises(RuntimeError, match="disagreeing with validated rows"):
        validate_explicit_cu_seqlens(explicit_cu, rows.cu_seqlens, rows=rows)
    assert equal_calls == 7

    # 6. Backwards-compatible 2-arg call without `rows` still checks and fails closed.
    validate_explicit_cu_seqlens(torch.tensor([0, 3, 5], dtype=torch.int64), cu_expected)
    assert equal_calls == 8
    with pytest.raises(RuntimeError, match="disagreeing with validated rows"):
        validate_explicit_cu_seqlens(torch.tensor([0, 1, 5], dtype=torch.int32), cu_expected)
    assert equal_calls == 9


def test_packed_row_metadata_validated_cu_seqlens_survives_fsdp2_apply_to_tensors_cpu(
    monkeypatch,
) -> None:
    """FSDP2 _apply_to_tensors dataclass reconstruction must preserve _validated_cu_seqlens."""
    import dataclasses
    import functools

    from torch.distributed.fsdp._fully_shard._fsdp_state import (
        _apply_to_tensors,
        _cast_fp_tensor,
    )

    from invariant_kernel.integrations.transformers._packed_row_metadata import (
        PackedRowMetadata,
    )
    from invariant_kernel.integrations.veomni._common import (
        validate_explicit_cu_seqlens,
    )

    field_names = {f.name for f in dataclasses.fields(PackedRowMetadata)}
    assert "_validated_cu_seqlens" in field_names

    equal_calls = 0
    orig_equal = torch.equal

    def _counting_equal(a, b):
        nonlocal equal_calls
        equal_calls += 1
        return orig_equal(a, b)

    monkeypatch.setattr(torch, "equal", _counting_equal)

    cu_expected = torch.tensor([0, 3, 5], dtype=torch.int32)
    explicit_cu = torch.tensor([0, 3, 5], dtype=torch.int32)
    rows = PackedRowMetadata(
        lengths=[3, 2],
        tokens=5,
        indices=torch.arange(5, dtype=torch.long),
        cu_seqlens=cu_expected,
        dense_batch=1,
        packed=True,
    )

    # First validation populates rows._validated_cu_seqlens with 1 torch.equal call.
    validate_explicit_cu_seqlens(explicit_cu, rows.cu_seqlens, rows=rows, model_label="Inkling2")
    assert equal_calls == 1
    assert len(rows._validated_cu_seqlens) == 1

    # Simulate FSDPState._cast_forward_inputs across 48 decoder layers via real _apply_to_tensors.
    cast_fn = functools.partial(_cast_fp_tensor, torch.bfloat16)
    layer_kwargs = {
        "hidden_states": torch.zeros((1, 5, 4), dtype=torch.float32),
        "cu_seq_lens_q": explicit_cu,
        "_rows": rows,
    }
    cur_rows = rows
    for _ in range(48):
        cast_kwargs = _apply_to_tensors(cast_fn, {**layer_kwargs, "_rows": cur_rows})
        reconstructed = cast_kwargs["_rows"]
        assert reconstructed is not cur_rows
        assert cast_kwargs["hidden_states"].dtype is torch.bfloat16
        validate_explicit_cu_seqlens(
            cast_kwargs["cu_seq_lens_q"],
            reconstructed.cu_seqlens,
            rows=reconstructed,
            model_label="Inkling2",
        )
        cur_rows = reconstructed
    assert equal_calls == 1, f"Expected 0 extra torch.equal calls after FSDP2 _apply_to_tensors, got {equal_calls - 1}"

    # Fail-closed: in-place mutation of cu_seq_lens_q still invalidates the preserved cache entry.
    explicit_cu[1] = 4
    with pytest.raises(RuntimeError, match="disagreeing with validated rows"):
        validate_explicit_cu_seqlens(
            explicit_cu,
            cur_rows.cu_seqlens,
            rows=cur_rows,
            model_label="Inkling2",
        )
    assert equal_calls == 2


def test_veomni_decoder_layers_skip_redundant_cu_seqlens_syncs_cpu(monkeypatch) -> None:
    from invariant_kernel.integrations.veomni import qwen3_5 as veomni_q35
    from invariant_kernel.kernels.qwen35 import moe_cute

    monkeypatch.setattr(moe_cute, "qwen35_require_cute_api", lambda: None)

    gdn_calls = 0
    attn_calls = 0

    def _stub_gdn(self, hidden_states, **kwargs):
        nonlocal gdn_calls
        gdn_calls += 1
        return hidden_states

    def _stub_attn(self, hidden_states, position_embeddings, attention_mask, **kwargs):
        nonlocal attn_calls
        attn_calls += 1
        return hidden_states, None

    monkeypatch.setattr(veomni_q35, "_gdn_forward", _stub_gdn)
    monkeypatch.setattr(veomni_q35, "_attention_forward", _stub_attn)

    class _FakeGDN(nn.Module):
        def __init__(self):
            super().__init__()
            self.A_log = nn.Parameter(torch.zeros(32, dtype=torch.float32))

        def forward(self, hidden_states, **kwargs):
            return hidden_states

    class _FakeAttn(nn.Module):
        def forward(self, hidden_states, position_embeddings, attention_mask, **kwargs):
            return hidden_states, None

    class _FakeLayer(nn.Module):
        def __init__(self, block_type: str):
            super().__init__()
            self.block_type = block_type
            if block_type == "linear_attention":
                self.linear_attn = _FakeGDN()
            else:
                self.self_attn = _FakeAttn()

        def forward(self, hidden_states, attention_mask=None, position_embeddings=(None, None), **kwargs):
            if self.block_type == "linear_attention":
                # Simulate forward + gradient-checkpoint recompute invocation on each layer.
                h = self.linear_attn(hidden_states, attention_mask=attention_mask, cu_seq_lens_q=kwargs["cu_seq_lens_q"])
                return self.linear_attn(h, attention_mask=attention_mask, cu_seq_lens_q=kwargs["cu_seq_lens_q"])
            h, _ = self.self_attn(
                hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                cu_seq_lens_q=kwargs["cu_seq_lens_q"],
            )
            h, _ = self.self_attn(
                h,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                cu_seq_lens_q=kwargs["cu_seq_lens_q"],
            )
            return h

    class _FakeText(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList(
                [_FakeLayer("linear_attention") for _ in range(6)]
                + [_FakeLayer("full_attention") for _ in range(2)]
            )
            self.config = SimpleNamespace(use_cache=False)

        def forward(self, input_ids=None, attention_mask=None, position_ids=None, inputs_embeds=None, **kwargs):
            h = inputs_embeds
            for layer in self.layers:
                h = layer(h, attention_mask=attention_mask[layer.block_type], **kwargs)
            return SimpleNamespace(last_hidden_state=h)

    class _FakeRoot(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = _FakeText()
            self.lm_head = nn.Linear(16, 32, bias=False)
            self.config = SimpleNamespace(use_cache=False, text_config=self.model.config)

    root = _FakeRoot()
    veomni_q35.install_qwen35_veomni_forward(root, strict=False, install_vision=False)

    equal_calls = 0
    orig_equal = torch.equal

    def _counting_equal(a, b):
        nonlocal equal_calls
        equal_calls += 1
        return orig_equal(a, b)

    monkeypatch.setattr(torch, "equal", _counting_equal)

    x = torch.zeros(1, 5, 16)
    pos = torch.tensor([[0, 1, 2, 0, 1]], dtype=torch.long)
    explicit_cu = torch.tensor([0, 3, 5], dtype=torch.int32)
    root.model(inputs_embeds=x, position_ids=pos, cu_seq_lens_q=explicit_cu)

    assert gdn_calls == 12
    assert attn_calls == 4
    # Exactly 1 validation at _text_forward; 0 redundant syncs across all 16 layer/recompute calls!
    assert equal_calls == 1

    # Mismatched cu_seq_lens_q still fails closed at _text_forward.
    with pytest.raises(RuntimeError, match="disagreeing with validated rows"):
        root.model(
            inputs_embeds=x,
            position_ids=pos,
            cu_seq_lens_q=torch.tensor([0, 2, 5], dtype=torch.int32),
        )


def test_symmetric_vision_freeze_handles_all_vlm_attr_names(monkeypatch) -> None:
    """verl_default._install_symmetric_vision_freeze() freezes every standard VLM vision attr."""
    from invariant_kernel.integrations.veomni import verl_default

    class _TopVisualVLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.visual = nn.Linear(4, 4)
            self.language = nn.Linear(4, 4)

    class _NestedVisualVLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = nn.Module()
            self.model.visual = nn.Linear(4, 4)
            self.model.language = nn.Linear(4, 4)

    class _TopVisionTowerVLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.vision_tower = nn.Linear(4, 4)
            self.language = nn.Linear(4, 4)

    class _NestedVisionTowerVLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = nn.Module()
            self.model.vision_tower = nn.Linear(4, 4)
            self.model.language = nn.Linear(4, 4)

    builders = [
        ("visual", _TopVisualVLM, lambda m: (m.visual, m.language)),
        ("model.visual", _NestedVisualVLM, lambda m: (m.model.visual, m.model.language)),
        ("vision_tower", _TopVisionTowerVLM, lambda m: (m.vision_tower, m.language)),
        ("model.vision_tower", _NestedVisionTowerVLM, lambda m: (m.model.vision_tower, m.model.language)),
    ]

    fake_ti = types.ModuleType("verl.workers.engine.veomni.transformer_impl")
    fake_ti.build_foundation_model = lambda cls: cls()
    monkeypatch.setitem(sys.modules, "verl.workers.engine.veomni.transformer_impl", fake_ti)
    veomni_pkg = sys.modules.get("verl.workers.engine.veomni")
    if veomni_pkg is not None:
        monkeypatch.setattr(veomni_pkg, "transformer_impl", fake_ti, raising=False)

    verl_default._install_symmetric_vision_freeze()
    assert getattr(fake_ti, "_invariant_rl_symmetric_vision_freeze", False) is True

    wrapped_once = fake_ti.build_foundation_model
    verl_default._install_symmetric_vision_freeze()
    assert fake_ti.build_foundation_model is wrapped_once

    for label, cls, parts_fn in builders:
        built = fake_ti.build_foundation_model(cls)
        vision_mod, lang_mod = parts_fn(built)
        assert all(not p.requires_grad for p in vision_mod.parameters()), (
            f"Expected vision submodule {label!r} to be frozen"
        )
        assert all(p.requires_grad for p in lang_mod.parameters()), (
            f"Expected language submodule alongside {label!r} to stay trainable"
        )


def test_veomni_wave5_expandable_segments_and_old_logprob_keep_on_gpu_cpu(monkeypatch) -> None:
    import asyncio
    from tensordict import TensorDict
    from transfer_queue import KVBatchMeta
    import verl.utils.tensordict_utils as tu
    from invariant_kernel.integrations.veomni.compat import (
        _patch_veomni_worker_and_trainer_lifecycle,
    )

    class _FakeVeOmniEngine:
        pass

    class _FakeEvalCtx:
        def __init__(self, engine, disable_auto_offload: bool = False):
            self.engine = engine
            self.disable_auto_offload = disable_auto_offload
            self.events: list[str] = []

        def __exit__(self, exc_type, exc_value, traceback):
            self.events.append("reshard")
            if not self.disable_auto_offload:
                self.events.append("offload_cpu")
            self.engine.mode = None

    fake_ti = types.ModuleType("verl.workers.engine.veomni.transformer_impl")
    fake_ti.VeOmniEngine = _FakeVeOmniEngine
    fake_ti.EngineEvalModeCtx = _FakeEvalCtx

    exp_calls: list[bool] = []
    fake_device_mod = SimpleNamespace(is_available=lambda: True)
    fake_verl_device = types.ModuleType("verl.utils.device")
    fake_verl_device.set_expandable_segments = lambda enable: exp_calls.append(bool(enable))
    fake_verl_device.get_torch_device = lambda: fake_device_mod

    class _FakeWorker:
        def __init__(self, engine):
            self.actor = SimpleNamespace(engine=engine)

        async def update_weights(self, *args, **kwargs):
            return "synced"

        def compute_log_prob(self, data):
            ctx = _FakeEvalCtx(self.actor.engine)
            raise_err = False
            extra = getattr(data, "extra_info", None)
            if isinstance(extra, dict):
                raise_err = bool(extra.get("raise_err", False))
            elif isinstance(data, dict):
                raise_err = bool(data.get("raise_err", False))
            elif "raise_err" in data.keys():
                raise_err = bool(tu.get_non_tensor_data(data, "raise_err", default=False))
            try:
                if raise_err:
                    raise RuntimeError("boom")
            except RuntimeError as exc:
                ctx.__exit__(RuntimeError, exc, None)
                return ctx.events
            ctx.__exit__(None, None, None)
            return ctx.events

    _FakeWorker.update_weights.marker = "uw_marker"
    _FakeWorker.compute_log_prob.marker = "clp_marker"
    fake_ew = types.ModuleType("verl.workers.engine_workers")
    fake_ew.ActorRolloutRefWorker = _FakeWorker

    seen_extra_in_old_lp: list[dict] = []

    class _FakeTrainer:
        def __init__(self, *, use_ref=False, use_critic=False, ref_in_actor=False, warmup=0, step=1):
            self.use_reference_policy = use_ref
            self.use_critic = use_critic
            self.ref_in_actor = ref_in_actor
            self.global_steps = step
            self.config = SimpleNamespace(trainer=SimpleNamespace(critic_warmup=warmup))

        def _compute_old_log_prob(self, batch, metrics=None):
            seen_extra_in_old_lp.append(dict(batch.extra_info))
            return batch

    fake_trainer_mod = types.ModuleType("verl.trainer.ppo.v1.trainer_base")
    fake_trainer_mod.PPOTrainer = _FakeTrainer

    for name, mod in (
        ("verl.workers.engine.veomni.transformer_impl", fake_ti),
        ("verl.workers.engine_workers", fake_ew),
        ("verl.utils.device", fake_verl_device),
        ("verl.trainer.ppo.v1.trainer_base", fake_trainer_mod),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    _patch_veomni_worker_and_trainer_lifecycle(fake_ti)
    assert _FakeWorker.update_weights.marker == "uw_marker"
    assert _FakeWorker.compute_log_prob.marker == "clp_marker"
    uw_once = _FakeWorker.update_weights
    clp_once = _FakeWorker.compute_log_prob
    old_lp_once = _FakeTrainer._compute_old_log_prob
    _patch_veomni_worker_and_trainer_lifecycle(fake_ti)
    assert _FakeWorker.update_weights is uw_once
    assert _FakeWorker.compute_log_prob is clp_once
    assert _FakeTrainer._compute_old_log_prob is old_lp_once

    w_veomni = _FakeWorker(_FakeVeOmniEngine())
    w_other = _FakeWorker(object())
    assert asyncio.run(w_other.update_weights()) == "synced"
    assert exp_calls == []
    assert asyncio.run(w_veomni.update_weights()) == "synced"
    assert exp_calls == [False]

    batch_eligible = KVBatchMeta(keys=["k0"], tags=[{}], extra_info={})
    _FakeTrainer(use_ref=False, use_critic=False, ref_in_actor=False)._compute_old_log_prob(
        batch_eligible
    )
    assert seen_extra_in_old_lp[-1] == {"keep_model_on_device": True}
    assert batch_eligible.extra_info == {}

    # None critic_warmup is treated as 0 rather than failing int(None).
    batch_none_warmup = KVBatchMeta(keys=["k0"], tags=[{}], extra_info={})
    _FakeTrainer(warmup=None, step=1)._compute_old_log_prob(batch_none_warmup)
    assert seen_extra_in_old_lp[-1] == {"keep_model_on_device": True}
    assert batch_none_warmup.extra_info == {}

    for trainer_kw in (
        {"use_ref": True},
        {"use_critic": True},
        {"ref_in_actor": True},
        {"warmup": 2, "step": 1},
    ):
        batch_skip = KVBatchMeta(keys=["k0"], tags=[{}], extra_info={})
        _FakeTrainer(**trainer_kw)._compute_old_log_prob(batch_skip)
        assert "keep_model_on_device" not in seen_extra_in_old_lp[-1]

    # Real VeRL V1 path passes KVBatchMeta (metadata inside .extra_info dict).
    meta_keep = KVBatchMeta(keys=["k0"], tags=[{}], extra_info={"keep_model_on_device": True})
    assert w_veomni.compute_log_prob(meta_keep) == ["reshard"]
    assert "keep_model_on_device" not in meta_keep.extra_info
    assert w_veomni.actor.engine._veomni_skip_next_eval_exit_offload is False
    assert w_veomni.compute_log_prob(
        KVBatchMeta(keys=["k0"], tags=[{}], extra_info={"keep_model_on_device": False})
    ) == ["reshard", "offload_cpu"]
    assert w_veomni.compute_log_prob(
        KVBatchMeta(
            keys=["k0"], tags=[{}], extra_info={"keep_model_on_device": True, "raise_err": True}
        )
    ) == ["reshard", "offload_cpu"]
    assert w_veomni.actor.engine._veomni_skip_next_eval_exit_offload is False

    # Direct TensorDict path (post-tqbridge or non-KVBatchMeta callers) via real tu.pop.
    td_keep = TensorDict({"x": torch.tensor([1])}, batch_size=[1])
    tu.assign_non_tensor(td_keep, keep_model_on_device=True)
    assert w_veomni.compute_log_prob(td_keep) == ["reshard"]
    assert "keep_model_on_device" not in td_keep.keys()
    assert w_veomni.actor.engine._veomni_skip_next_eval_exit_offload is False

    # Plain dict path.
    data_keep = {"keep_model_on_device": True}
    assert w_veomni.compute_log_prob(data_keep) == ["reshard"]
    assert "keep_model_on_device" not in data_keep
    assert w_veomni.actor.engine._veomni_skip_next_eval_exit_offload is False


def test_veomni_update_weights_and_export_reclaim_hbm_before_kv_wakeup_cpu(monkeypatch) -> None:
    import asyncio
    import gc as gc_mod
    import invariant_kernel.integrations.veomni.compat as compat_mod

    events: list[str] = []

    class _FakeModule(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(model_type="glm_moe_dsa")
            self.w = nn.Parameter(torch.ones(2, 2))

        def reshard(self):
            events.append("reshard")

    class _FakeVeOmniEngine:
        def __init__(self):
            self.module = _FakeModule()
            self._is_offload_param = False
            self._uses_fsdp2_cpu_offload_policy = True

        def get_per_tensor_param(self, **kwargs):
            raise AssertionError("original get_per_tensor_param should be bypassed for FSDP2")

    fake_device_mod = SimpleNamespace(
        is_available=lambda: True,
        synchronize=lambda: events.append("synchronize"),
        empty_cache=lambda: events.append("empty_cache"),
        ipc_collect=lambda: events.append("ipc_collect"),
    )
    fake_verl_device = types.ModuleType("verl.utils.device")
    fake_verl_device.get_device_id = lambda: "cpu"
    fake_verl_device.get_torch_device = lambda: fake_device_mod
    fake_verl_device.set_expandable_segments = lambda enable: events.append(
        f"expandable:{bool(enable)}"
    )

    fake_ti = types.ModuleType("verl.workers.engine.veomni.transformer_impl")
    fake_ti.VeOmniEngine = _FakeVeOmniEngine
    fake_ti.get_checkpoint_tensor_converter = lambda m: None
    fake_ti.fsdp_version = lambda m: 2
    fake_ti.convert_weight_keys = lambda params, mod: params
    fake_ti.parallel_state = SimpleNamespace(
        get_parallel_state=lambda: SimpleNamespace(ep_enabled=False, ep_rank=0, ep_size=1, ep_group=None)
    )
    fake_ti.get_moe_param_handler = lambda model_type, ep_enabled: (lambda n, t, expert_id_base=0: [(n, t)])
    fake_ti.get_device_id = lambda: "cpu"
    fake_ti.offload_veomni_model_to_cpu = lambda m, empty_cache=True: events.append("offload_model")
    fake_ti.load_veomni_model_to_gpu = lambda m: events.append("load_model")
    fake_ti.offload_veomni_optimizer = lambda o: events.append("offload_opt")
    fake_ti.load_veomni_optimizer = lambda o, d: events.append("load_opt")

    fake_utils = types.ModuleType("verl.workers.engine.veomni.utils")
    fake_utils.offload_veomni_model_to_cpu = fake_ti.offload_veomni_model_to_cpu
    fake_utils.load_veomni_model_to_gpu = fake_ti.load_veomni_model_to_gpu
    fake_utils.offload_veomni_optimizer = fake_ti.offload_veomni_optimizer
    fake_utils.load_veomni_optimizer = fake_ti.load_veomni_optimizer
    fake_utils.get_moe_param_handler = fake_ti.get_moe_param_handler

    class _FakeWorker:
        def __init__(self, engine):
            self.actor = SimpleNamespace(engine=engine)

        async def update_weights(self, *args, **kwargs):
            events.append("resume_weights")
            gen, _ = self.actor.engine.get_per_tensor_param()
            exported = list(gen)
            assert len(exported) == 1 and exported[0][0] == "w"
            events.append("resume_kv_cache")
            return "ok"

    fake_ew = types.ModuleType("verl.workers.engine_workers")
    fake_ew.ActorRolloutRefWorker = _FakeWorker

    stub_verl = types.ModuleType("verl")
    stub_verl_utils = types.ModuleType("verl.utils")
    stub_verl_workers = types.ModuleType("verl.workers")
    stub_verl_engine = types.ModuleType("verl.workers.engine")
    stub_verl_veomni = types.ModuleType("verl.workers.engine.veomni")
    stub_verl.utils = stub_verl_utils
    stub_verl_utils.device = fake_verl_device
    stub_verl.workers = stub_verl_workers
    stub_verl_workers.engine = stub_verl_engine
    stub_verl_workers.engine_workers = fake_ew
    stub_verl_engine.veomni = stub_verl_veomni
    stub_verl_veomni.transformer_impl = fake_ti
    stub_verl_veomni.utils = fake_utils

    for name, mod in (
        ("verl", stub_verl),
        ("verl.utils", stub_verl_utils),
        ("verl.utils.device", fake_verl_device),
        ("verl.workers", stub_verl_workers),
        ("verl.workers.engine", stub_verl_engine),
        ("verl.workers.engine.veomni", stub_verl_veomni),
        ("verl.workers.engine.veomni.transformer_impl", fake_ti),
        ("verl.workers.engine.veomni.utils", fake_utils),
        ("verl.workers.engine_workers", fake_ew),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    monkeypatch.setattr(
        compat_mod, "drain_async_cpu_grad_acc", lambda: events.append("drain_async_grad")
    )
    monkeypatch.setattr(gc_mod, "collect", lambda: events.append("gc.collect") or 0)

    compat_mod._patch_veomni_offload_multi_param_group()

    worker = _FakeWorker(_FakeVeOmniEngine())
    assert asyncio.run(worker.update_weights()) == "ok"

    rw_idx = events.index("resume_weights")
    kv_idx = events.index("resume_kv_cache")
    pre_weights = events[:rw_idx]
    between_export_and_kv = events[rw_idx + 1 : kv_idx]
    post_kv = events[kv_idx + 1 :]

    for step in ("drain_async_grad", "reshard", "gc.collect", "synchronize", "empty_cache", "ipc_collect"):
        assert step in pre_weights, f"missing {step} before resume(weights): {pre_weights}"
        assert step in between_export_and_kv, (
            f"missing {step} between export and resume(kv_cache): {between_export_and_kv}"
        )
    assert post_kv == ["expandable:False"]

    # Early generator close also runs the finally reclamation block.
    events.clear()
    gen_early, _ = worker.actor.engine.get_per_tensor_param()
    assert next(gen_early)[0] == "w"
    gen_early.close()
    for step in ("drain_async_grad", "reshard", "gc.collect", "synchronize", "empty_cache", "ipc_collect"):
        assert step in events, f"missing {step} on early generator close: {events}"


def test_veomni_wave5_load_model_to_gpu_noop_and_swap_adamw_hygiene_cpu(monkeypatch) -> None:
    from invariant_kernel.integrations.veomni.compat import (
        _all_movable_tensors_on_device,
        _load_veomni_model_to_gpu_fast_factory,
        _patch_swap_adamw_stream_hygiene,
    )

    class _FakeCudaTensor(torch.Tensor):
        @staticmethod
        def __new__(cls, data, dev_str="cuda:0"):
            t = torch.Tensor._make_subclass(cls, data)
            t._fake_dev = torch.device(dev_str)
            return t

        @property
        def device(self):
            return self._fake_dev

    class _FakeCudaParam(nn.Parameter):
        @staticmethod
        def __new__(cls, data, dev_str="cuda:0"):
            t = torch.Tensor._make_subclass(cls, data)
            t._fake_dev = torch.device(dev_str)
            return t

        @property
        def device(self):
            return self._fake_dev

    class _FakeDTensorParam(nn.Parameter):
        @staticmethod
        def __new__(cls, data, local_dev_str="cuda:0"):
            t = torch.Tensor._make_subclass(cls, data)
            t._local_dev_str = local_dev_str
            return t

        def to_local(self):
            return _FakeCudaTensor(self.detach(), self._local_dev_str)

    class _MixedModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.gpu_w = _FakeCudaParam(torch.ones(2, 2), "cuda:0")
            self.ple = nn.Parameter(torch.zeros(2, 2), requires_grad=False)
            self.ple._qwen38_ple_cpu_offloaded = True
            self.to_calls: list[tuple] = []

        def to(self, *args, **kwargs):
            self.to_calls.append((args, kwargs))
            return self

    model = _MixedModel()
    assert _all_movable_tensors_on_device(model, torch.device("cuda:0")) is True
    assert _all_movable_tensors_on_device(model, torch.device("cuda:1")) is False
    assert _all_movable_tensors_on_device(nn.Module(), torch.device("cuda:0")) is False

    # Edge cases: grad mismatch, buffer mismatch, meta param, and DTensor.to_local().
    grad_mismatch = _MixedModel()
    grad_mismatch.gpu_w.grad = torch.ones(2, 2)
    assert _all_movable_tensors_on_device(grad_mismatch, torch.device("cuda:0")) is False
    grad_mismatch.gpu_w.grad = _FakeCudaTensor(torch.ones(2, 2), "cuda:0")
    assert _all_movable_tensors_on_device(grad_mismatch, torch.device("cuda:0")) is True

    buf_mismatch = _MixedModel()
    buf_mismatch.register_buffer("cpu_buf", torch.ones(2))
    assert _all_movable_tensors_on_device(buf_mismatch, torch.device("cuda:0")) is False
    buf_mismatch._buffers["cpu_buf"] = _FakeCudaTensor(torch.ones(2), "cuda:0")
    assert _all_movable_tensors_on_device(buf_mismatch, torch.device("cuda:0")) is True

    meta_model = nn.Module()
    meta_model.w = nn.Parameter(torch.empty(2, 2, device="meta"))
    assert _all_movable_tensors_on_device(meta_model, torch.device("cuda:0")) is False

    dtensor_cuda = nn.Module()
    dtensor_cuda.w = _FakeDTensorParam(torch.ones(2, 2), "cuda:0")
    assert _all_movable_tensors_on_device(dtensor_cuda, torch.device("cuda:0")) is True
    dtensor_cpu = nn.Module()
    dtensor_cpu.w = _FakeDTensorParam(torch.ones(2, 2), "cpu")
    assert _all_movable_tensors_on_device(dtensor_cpu, torch.device("cuda:0")) is False

    sync_calls: list[str] = []
    fake_dev_mod = SimpleNamespace(
        is_available=lambda: True,
        current_stream=lambda: SimpleNamespace(synchronize=lambda: sync_calls.append("sync")),
    )
    loader_cuda0 = _load_veomni_model_to_gpu_fast_factory(lambda: "cuda:0", lambda: fake_dev_mod)
    loader_cuda0(model)
    assert model.to_calls == []
    assert sync_calls == []

    loader_cuda1 = _load_veomni_model_to_gpu_fast_factory(lambda: "cuda:1", lambda: fake_dev_mod)
    loader_cuda1(model)
    assert model.to_calls == [(("cuda:1",), {"non_blocking": True})]
    assert sync_calls == ["sync"]

    empty_cache_calls: list[str] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda: 2 * (1 << 30))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda: 1 << 30)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: empty_cache_calls.append("empty"))

    class _FakeSwapAdamW:
        def __init__(self, params):
            self._device_type = "cuda"
            self.params = list(params)
            self.steps = {p: 0 for p in self.params}
            self._device_states = {
                p: {"exp_avg": torch.zeros_like(p), "exp_avg_sq": torch.zeros_like(p)}
                for p in self.params
            }
            self.group = {
                "lr": 1e-3,
                "betas": (0.9, 0.999),
                "weight_decay": 0.01,
                "eps": 1e-8,
                "amsgrad": False,
                "maximize": False,
            }

        def _bump_step(self, p):
            self.steps[p] += 1
            return self.steps[p]

        def _fused_adamw_bucket(self, params, group):
            steps = [torch.tensor(self._bump_step(p), dtype=torch.float32) for p in params]
            torch._fused_adamw_(
                list(params),
                [p.grad for p in params],
                [self._device_states[p]["exp_avg"] for p in params],
                [self._device_states[p]["exp_avg_sq"] for p in params],
                [],
                steps,
                lr=group["lr"],
                beta1=group["betas"][0],
                beta2=group["betas"][1],
                weight_decay=group["weight_decay"],
                eps=group["eps"],
                amsgrad=False,
                maximize=False,
            )

        def step(self, closure=None):
            self._fused_adamw_bucket(self.params, self.group)
            cache = getattr(self, "_veomni_cached_step_tensors", None)
            if cache is not None:
                self.mid_step_cache_sizes.append(len(cache))
            return None

    fake_swap_mod = types.ModuleType("veomni.optim.swap_adamw")
    fake_swap_mod.SwapAdamW = _FakeSwapAdamW
    fake_swap_mod._to_local = lambda t: t
    monkeypatch.setitem(sys.modules, "veomni.optim.swap_adamw", fake_swap_mod)

    torch.manual_seed(11)
    p_ref = [nn.Parameter(torch.randn(8, 8)) for _ in range(3)]
    for p in p_ref:
        p.grad = torch.randn_like(p)
    p_pat = [nn.Parameter(p.detach().clone()) for p in p_ref]
    for p, pr in zip(p_pat, p_ref):
        p.grad = pr.grad.detach().clone()

    ref_opt = _FakeSwapAdamW(p_ref)
    ref_opt.mid_step_cache_sizes = []
    for _ in range(2):
        ref_opt.step()

    _patch_swap_adamw_stream_hygiene()
    pat_opt = _FakeSwapAdamW(p_pat)
    pat_opt.mid_step_cache_sizes = []
    for _ in range(2):
        pat_opt.step()

    assert empty_cache_calls == ["empty", "empty", "empty", "empty"]
    # All 3 params in each step share 1 cached 0-D tensor, and finally: clears it before empty_cache().
    assert pat_opt.mid_step_cache_sizes == [1, 1]
    assert pat_opt._veomni_cached_step_tensors == {}
    for pr, pp in zip(p_ref, p_pat):
        assert torch.equal(pr, pp)
        assert torch.equal(ref_opt._device_states[pr]["exp_avg"], pat_opt._device_states[pp]["exp_avg"])
        assert torch.equal(ref_opt._device_states[pr]["exp_avg_sq"], pat_opt._device_states[pp]["exp_avg_sq"])


# ===========================================================================
# 2. GPU SM100 Multi-Group FSDP2 Pinned Offload + Bit-Exactness Verification
# ===========================================================================


from _shared.loaders import free_port as _free_port

@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.stack
@pytest.mark.full
def test_veomni_fsdp2_multigroup_pinned_offload_reload_and_export_gpu() -> None:
    """Real multi-group FSDP2 (FP32 A_log + BF16 MP) offload/reload/export on SM100 GPU."""
    pytest.importorskip("verl")
    pytest.importorskip("veomni")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")

    import torch.distributed as dist
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

    from invariant_kernel.integrations.veomni.compat import install_veomni_verl_compat
    from invariant_kernel.integrations.verl._common import (
        native_fp32_param_groups,
    )

    install_veomni_verl_compat()
    import verl.workers.engine.veomni.transformer_impl as veomni_ti
    import verl.workers.engine.veomni.utils as veomni_utils
    from veomni.distributed import parallel_state

    init_pg_here = not dist.is_initialized()
    if init_pg_here:
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(_free_port())
        dist.init_process_group("nccl", rank=0, world_size=1)

    try:
        torch.cuda.set_device(0)
        parallel_state.init_parallel_state(
            dp_size=1,
            dp_replicate_size=1,
            dp_shard_size=1,
            extra_parallel_sizes=(1,),
            ulysses_size=1,
            dp_mode="fsdp2",
        )

        class _Block(nn.Module):
            def __init__(self):
                super().__init__()
                self.A_log = nn.Parameter(torch.randn(32, dtype=torch.float32, device="cuda"))
                self.fc1 = nn.Linear(512, 1024, bias=False, device="cuda", dtype=torch.float32)
                self.fc2 = nn.Linear(1024, 512, bias=False, device="cuda", dtype=torch.float32)

            def forward(self, x):
                return self.fc2(torch.relu(self.fc1(x))) + self.A_log.sum().to(x.dtype) * 0.0

        class _ToyNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.config = SimpleNamespace(model_type="qwen3_5_moe")
                self.layers = nn.ModuleList([_Block() for _ in range(4)])
                self.register_buffer(
                    "inv_freq", torch.arange(32, dtype=torch.float32, device="cuda"), persistent=False
                )

            def forward(self, x):
                for layer in self.layers:
                    x = layer(x)
                return x

        torch.manual_seed(2026)
        model = _ToyNet()
        a_logs = [p for n, p in model.named_parameters() if n.endswith(".A_log")]
        mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
        with native_fp32_param_groups(a_logs):
            for layer in model.layers:
                fully_shard(layer, mp_policy=mp)
            fully_shard(model, mp_policy=mp)

        opt = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=False, foreach=True)
        x = torch.randn(4, 512, device="cuda", dtype=torch.bfloat16)
        model(x).sum().backward()
        opt.step()
        opt.zero_grad(set_to_none=True)

        param_snaps = {
            n: p._local_tensor.detach().cpu().clone() for n, p in model.named_parameters()
        }
        opt_snaps = {
            n: opt.state[p]["exp_avg"]._local_tensor.detach().cpu().clone()
            for n, p in model.named_parameters()
        }

        param_bytes = sum(p._local_tensor.numel() * p._local_tensor.element_size() for p in model.parameters())
        opt_bytes = sum(
            v._local_tensor.numel() * v._local_tensor.element_size()
            for st in opt.state.values()
            for v in st.values()
            if hasattr(v, "_local_tensor")
        )

        for _ in range(3):
            alloc_before_offload = torch.cuda.memory_allocated()
            veomni_utils.offload_veomni_model_to_cpu(model, empty_cache=True)
            veomni_utils.offload_veomni_optimizer(opt)
            alloc_after_offload = torch.cuda.memory_allocated()
            assert all(p.device.type == "cpu" for p in model.parameters())
            assert all(p._local_tensor.is_pinned() for p in model.parameters())
            assert all(
                v._local_tensor.is_pinned()
                for st in opt.state.values()
                for k, v in st.items()
                if k != "step" and hasattr(v, "_local_tensor")
            )
            assert alloc_before_offload - alloc_after_offload >= param_bytes + opt_bytes

            # Streaming FSDP2 export keeps model on CPU and yields bit-exact GPU tensors.
            fake_engine = veomni_ti.VeOmniEngine.__new__(veomni_ti.VeOmniEngine)
            fake_engine.module = model
            fake_engine._is_offload_param = True
            fake_engine._uses_fsdp2_cpu_offload_policy = False
            gen, meta = fake_engine.get_per_tensor_param()
            assert meta is None
            assert torch.cuda.memory_allocated() == alloc_after_offload
            exported = {k: v.detach().cpu().clone() for k, v in gen}
            assert set(exported) == set(param_snaps)
            for name, snap in param_snaps.items():
                assert torch.equal(exported[name].view(torch.int32), snap.view(torch.int32))
            assert all(p.device.type == "cpu" for p in model.parameters())

            veomni_utils.load_veomni_model_to_gpu(model)
            veomni_utils.load_veomni_optimizer(opt, "cuda")
            assert all(p.device.type == "cuda" for p in model.parameters())

        for name, p in model.named_parameters():
            assert torch.equal(
                p._local_tensor.detach().cpu().view(torch.int32),
                param_snaps[name].view(torch.int32),
            )
            assert torch.equal(
                opt.state[p]["exp_avg"]._local_tensor.detach().cpu().view(torch.int32),
                opt_snaps[name].view(torch.int32),
            )
        # Forward + backward + optimizer step after repeated offload/reload stays finite & clean.
        out = model(x)
        assert torch.isfinite(out).all()
        out.sum().backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    finally:
        if init_pg_here and dist.is_initialized():
            dist.destroy_process_group()
        torch.cuda.empty_cache()


def test_compat_bridges_ep_sharded_stream_load_to_extra_parallel_stream_load(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """verl 0.10.0 passing ep_sharded_stream_load=True must never silently disable VeOmni stream load."""
    veomni_tp = pytest.importorskip("veomni.distributed.torch_parallelize")
    veomni_ti = pytest.importorskip("verl.workers.engine.veomni.transformer_impl")
    from invariant_kernel.integrations.veomni.compat import (
        _patch_veomni_extra_parallel_stream_load_bridge,
        install_veomni_verl_compat,
    )

    seen_build: list[dict[str, object]] = []
    seen_fsdp2: list[dict[str, object]] = []
    seen_ti: list[dict[str, object]] = []

    def _raw_build(model, weights_path=None, extra_parallel_only=False, enable_reshard_after_forward=True, **kwargs):
        seen_build.append(
            {
                "extra_parallel_only": extra_parallel_only,
                "enable_reshard_after_forward": enable_reshard_after_forward,
                "extra_parallel_stream_load": bool(kwargs.get("extra_parallel_stream_load")),
                "has_legacy_ep_kw": "ep_sharded_stream_load" in kwargs,
                "has_legacy_full_shard_kw": "enable_full_shard" in kwargs,
            }
        )
        return model

    def _raw_fsdp2(model, weights_path=None, extra_parallel_only=False, enable_reshard_after_forward=True, **kwargs):
        seen_fsdp2.append(
            {
                "extra_parallel_only": extra_parallel_only,
                "enable_reshard_after_forward": enable_reshard_after_forward,
                "extra_parallel_stream_load": bool(kwargs.get("extra_parallel_stream_load")),
                "has_legacy_ep_kw": "ep_sharded_stream_load" in kwargs,
            }
        )
        return model

    def _raw_ti_build(model, **kwargs):
        seen_ti.append(
            {
                "extra_parallel_stream_load": bool(kwargs.get("extra_parallel_stream_load")),
                "has_legacy_ep_kw": "ep_sharded_stream_load" in kwargs,
            }
        )
        return model

    monkeypatch.setattr(veomni_tp, "build_parallelize_model", _raw_build)
    monkeypatch.setattr(veomni_tp, "parallelize_model_fsdp2", _raw_fsdp2)
    monkeypatch.setattr(veomni_ti, "build_parallelize_model", _raw_ti_build)

    assert _patch_veomni_extra_parallel_stream_load_bridge() is True
    # Idempotency: installing twice must not double-wrap.
    wrapped_build = veomni_tp.build_parallelize_model
    assert _patch_veomni_extra_parallel_stream_load_bridge() is True
    assert veomni_tp.build_parallelize_model is wrapped_build

    dummy = nn.Linear(2, 2)
    # 1. Legacy verl 0.10.0 call passing ep_sharded_stream_load=True + enable_full_shard=False.
    veomni_tp.build_parallelize_model(
        dummy,
        weights_path="/tmp/ckpt",
        ep_sharded_stream_load=True,
        enable_full_shard=False,
    )
    assert seen_build[-1] == {
        "extra_parallel_only": False,
        "enable_reshard_after_forward": False,
        "extra_parallel_stream_load": True,
        "has_legacy_ep_kw": False,
        "has_legacy_full_shard_kw": False,
    }

    # 2. Explicit extra_parallel_stream_load=False is respected even if legacy kwarg is absent or True.
    veomni_tp.build_parallelize_model(
        dummy,
        weights_path="/tmp/ckpt",
        ep_sharded_stream_load=True,
        extra_parallel_stream_load=False,
    )
    assert seen_build[-1]["extra_parallel_stream_load"] is False
    assert seen_build[-1]["has_legacy_ep_kw"] is False

    # 3. Direct parallelize_model_fsdp2 and verl transformer_impl binding also bridge cleanly.
    veomni_tp.parallelize_model_fsdp2(dummy, weights_path="/tmp/ckpt", ep_sharded_stream_load=True)
    assert seen_fsdp2[-1] == {
        "extra_parallel_only": False,
        "enable_reshard_after_forward": True,
        "extra_parallel_stream_load": True,
        "has_legacy_ep_kw": False,
    }
    veomni_ti.build_parallelize_model(dummy, weights_path="/tmp/ckpt", ep_sharded_stream_load=True)
    assert seen_ti[-1] == {
        "extra_parallel_stream_load": True,
        "has_legacy_ep_kw": False,
    }

    # 4. Also verify live install_veomni_verl_compat() reports bridge active on real modules.
    monkeypatch.undo()
    status = install_veomni_verl_compat()
    assert status["extra_parallel_stream_load_bridged"] is True
    assert getattr(veomni_tp.build_parallelize_model, "_veomni_stream_load_bridge_patched", False)
    assert getattr(veomni_tp.parallelize_model_fsdp2, "_veomni_stream_load_bridge_patched", False)
    assert getattr(veomni_ti.build_parallelize_model, "_veomni_stream_load_bridge_patched", False)
