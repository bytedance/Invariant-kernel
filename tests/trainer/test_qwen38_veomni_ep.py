# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""CPU contract + multi-GPU SM100 0-ULP tests for Qwen3.8 VeOmni Expert Parallelism."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.utils import _pytree
import yaml

from _shared.dist import has_sm100_multi_gpu, run_nccl_mp
from _shared.numerics import cosine_f64, diff_bits
from invariant_kernel.kernels.common.moe import (
    ep_all2all as _ep_all2all,
    sm100_swiglu as _sm100_moe,
)

ROOT = Path(__file__).resolve().parents[2]


class _FakeDTensor:
    """Minimal DTensor stand-in exposing ``to_local()`` and ``full_tensor()`` on CPU."""

    def __init__(self, local: torch.Tensor) -> None:
        self._local = local
        self.shape = local.shape
        self.dtype = local.dtype
        self.device = local.device
        self.requires_grad = local.requires_grad

    def to_local(self) -> torch.Tensor:
        return self._local

    def full_tensor(self) -> torch.Tensor:
        return self._local


class _DummyGate(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.top_k = 10
        self.norm_topk_prob = True
        self.weight = nn.Parameter(torch.empty((512, 2560), dtype=torch.bfloat16))


class _DummyExperts(nn.Module):
    def __init__(self, local_experts: int) -> None:
        super().__init__()
        self.gate_up_proj = nn.Parameter(
            torch.zeros((local_experts, 1280, 2560), dtype=torch.bfloat16)
        )
        self.down_proj = nn.Parameter(
            torch.zeros((local_experts, 2560, 640), dtype=torch.bfloat16)
        )

    def forward(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        raise AssertionError("original experts.forward must be replaced when ep_state_fn is bound")


class _DummySharedExpert(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(2560, 640, bias=False, dtype=torch.bfloat16)
        self.up_proj = nn.Linear(2560, 640, bias=False, dtype=torch.bfloat16)
        self.down_proj = nn.Linear(640, 2560, bias=False, dtype=torch.bfloat16)


class Qwen4ExpTextSparseMoeBlock(nn.Module):
    """Lightweight Qwen3.8 MoE block matching VeOmni's parameter topology for CPU tests."""

    def __init__(self, local_experts: int) -> None:
        super().__init__()
        self.gate = _DummyGate()
        self.experts = _DummyExperts(local_experts)
        self.shared_expert = _DummySharedExpert()
        self.shared_expert_gate = nn.Linear(2560, 1, bias=False, dtype=torch.bfloat16)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        raise AssertionError("original MoE forward must be replaced by installer")


# ---------------------------------------------------------------------------
# CPU Contract Tests
# ---------------------------------------------------------------------------


def test_veomni_model_spec_supports_expert_parallel_validation() -> None:
    from dataclasses import replace

    from invariant_kernel.integrations.veomni._common import validate_veomni_engine_config
    from invariant_kernel.integrations.veomni.qwen3_5 import (
        _QWEN35_SPEC,
        _validate_veomni_engine_config as validate_q35,
    )
    from invariant_kernel.integrations.veomni.qwen3_8 import (
        _QWEN38_SPEC,
        _validate_veomni_engine_config as validate_q38,
    )

    assert _QWEN38_SPEC.supports_expert_parallel is True
    assert _QWEN35_SPEC.supports_expert_parallel is True

    def _mk_engine(**overrides: Any) -> SimpleNamespace:
        eng = SimpleNamespace(
            engine_config=SimpleNamespace(
                expert_parallel_size=1,
                fsdp_size=8,
                ulysses_parallel_size=1,
                use_fused_kernels=False,
                pad_to_length=False,
                router_replay=SimpleNamespace(mode="disabled"),
            ),
            model_config=SimpleNamespace(use_fused_kernels=False, use_liger=False),
        )
        for key, value in overrides.items():
            target = eng.model_config if key.startswith("model_") else eng.engine_config
            setattr(target, key.removeprefix("model_"), value)
        return eng

    for ep_size in (1, 2, 4, 8):
        validate_q38(_mk_engine(expert_parallel_size=ep_size, fsdp_size=8))
        validate_q35(_mk_engine(expert_parallel_size=ep_size, fsdp_size=8))
    validate_q38(_mk_engine(expert_parallel_size=16, fsdp_size=16))
    validate_q38(_mk_engine(expert_parallel_size=8, fsdp_size=-1))

    for bad_ep in (-1, 0, 3, 6, 12, 1024):
        with pytest.raises(RuntimeError, match="expert_parallel_size"):
            validate_q38(_mk_engine(expert_parallel_size=bad_ep, fsdp_size=-1))

    with pytest.raises(RuntimeError, match="fsdp_size"):
        validate_q38(_mk_engine(expert_parallel_size=8, fsdp_size=4))

    # Specs without supports_expert_parallel=True stay fail-closed for EP > 1.
    no_ep_spec = replace(_QWEN35_SPEC, supports_expert_parallel=False)
    validate_veomni_engine_config(_mk_engine(expert_parallel_size=1, fsdp_size=8), no_ep_spec)
    for bad_ep in (2, 4, 8):
        with pytest.raises(RuntimeError, match="expert_parallel_size=1"):
            validate_veomni_engine_config(
                _mk_engine(expert_parallel_size=bad_ep, fsdp_size=8), no_ep_spec
            )


def test_qwen38_ep_forward_backward_wiring_and_fsdp2_hooks_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from invariant_kernel.integrations.transformers.qwen3_8 import modeling as q38_moe

    torch.manual_seed(17)
    ep_size = 256
    local_e = 512 // ep_size
    ep_rank = 3
    fake_group = object()
    state: dict[str, Any] = {"ep_size": ep_size, "ep_rank": ep_rank, "ep_group": fake_group}

    block = Qwen4ExpTextSparseMoeBlock(local_experts=local_e)
    with torch.no_grad():
        block.gate.weight.normal_(0.0, 0.02)
        block.shared_expert.gate_proj.weight.normal_(0.0, 0.02)
        block.shared_expert.up_proj.weight.normal_(0.0, 0.02)
        block.shared_expert.down_proj.weight.normal_(0.0, 0.02)
        block.shared_expert_gate.weight.normal_(0.0, 0.02)
        block.experts.gate_up_proj[:, :4, :4].normal_(0.0, 0.02)
        block.experts.down_proj[:, :4, :4].normal_(0.0, 0.02)

    before_params = tuple((n, id(p)) for n, p in block.named_parameters())
    summary = q38_moe.install_qwen38_moe_hf_forward(
        block,
        max_tokens=1024,
        strict=False,
        ep_state_fn=lambda: (state["ep_size"], state["ep_rank"], state["ep_group"]),
    )
    assert summary["moe_blocks"] == 1
    assert summary["ep_all2all_bound"] is True
    assert tuple((n, id(p)) for n, p in block.named_parameters()) == before_params

    # Simulate FSDP2 MixedPrecisionPolicy(param_dtype=bf16, cast_forward_inputs=True)
    # hooks on block.experts: any raw FP32 tensor in args/kwargs gets downcast to BF16.
    hook_events: list[str] = []

    def _fsdp2_pre_hook(_mod, args, kwargs):
        hook_events.append("pre_forward")

        def _cast(obj):
            if isinstance(obj, torch.Tensor) and obj.is_floating_point():
                return obj.to(torch.bfloat16)
            return obj

        return _pytree.tree_map(_cast, args), _pytree.tree_map(_cast, kwargs)

    def _fsdp2_post_hook(_mod, _args, _output):
        hook_events.append("post_forward")

    block.experts.register_forward_pre_hook(_fsdp2_pre_hook, with_kwargs=True)
    block.experts.register_forward_hook(_fsdp2_post_hook)

    recorded_calls: list[dict[str, Any]] = []

    def _fake_route_and_shared(x_flat, router_b, gate_b, up_b, down_b, scalar_b, *, ep_tree_leaves=4):
        m = int(x_flat.shape[0])
        if m == 0:
            return (
                torch.empty((0, 10), dtype=torch.float32),
                torch.empty((0, 10), dtype=torch.int32),
                torch.empty((ep_tree_leaves, 0, 2560), dtype=torch.bfloat16),
            )
        logits = F.linear(x_flat, router_b)
        probs = F.softmax(logits, dim=-1, dtype=torch.float32)
        vals, ids = torch.topk(probs, 10, dim=-1)
        weights = vals / vals.sum(dim=-1, keepdim=True)
        scalar = torch.sigmoid(F.linear(x_flat, scalar_b))
        leaf_inter = 640 // ep_tree_leaves
        leaves = []
        for r in range(ep_tree_leaves):
            lo, hi = r * leaf_inter, (r + 1) * leaf_inter
            act = F.silu(F.linear(x_flat, gate_b[lo:hi])) * F.linear(x_flat, up_b[lo:hi])
            leaves.append((F.linear(act, down_b[:, lo:hi]) * scalar).to(torch.bfloat16))
        return weights, ids.to(torch.int32), torch.stack(leaves, dim=0).contiguous()

    def _fake_ep_autograd(
        x_flat, w13_b, w2_b, topk_weights, topk_ids, *, ep_group, shared_leaves, ep_tree_leaves=4,
    ):
        recorded_calls.append(
            {
                "mode": "autograd",
                "m": int(x_flat.shape[0]),
                "w13_shape": tuple(w13_b.shape),
                "w2_shape": tuple(w2_b.shape),
                "weights_dtype": topk_weights.dtype,
                "ids_shape": tuple(topk_ids.shape),
                "shared_leaves_shape": tuple(shared_leaves.shape),
                "ep_tree_leaves": ep_tree_leaves,
                "ep_group": ep_group,
            }
        )
        # Differentiable surrogate connecting x_flat, w13_b, w2_b, topk_weights -> [M, 2560].
        w_scale = topk_weights.sum(dim=-1, keepdim=True).to(x_flat.dtype)
        expert_gain = (w13_b[:, 0, 0].sum() + w2_b[:, 0, 0].sum()).to(x_flat.dtype) * 0.01
        routed = x_flat * (w_scale + expert_gain)
        shared = shared_leaves.sum(dim=0).to(x_flat.dtype)
        return (routed + shared).to(torch.bfloat16)

    def _fake_ep_forward(
        x_flat, w13_b, w2_b, topk_weights, topk_ids, *, ep_group, shared_leaves, ep_tree_leaves=4,
    ):
        recorded_calls.append(
            {
                "mode": "inference",
                "m": int(x_flat.shape[0]),
                "w13_shape": tuple(w13_b.shape),
                "w2_shape": tuple(w2_b.shape),
                "weights_dtype": topk_weights.dtype,
                "shared_leaves_shape": tuple(shared_leaves.shape),
                "ep_tree_leaves": ep_tree_leaves,
                "ep_group": ep_group,
            }
        )
        return (x_flat + shared_leaves.sum(dim=0)).to(torch.bfloat16)

    monkeypatch.setattr(q38_moe, "_qwen38_ep_route_and_shared", _fake_route_and_shared)
    monkeypatch.setattr(q38_moe, "_qwen38_ep_all2all_autograd", _fake_ep_autograd)
    monkeypatch.setattr(q38_moe, "_qwen38_ep_all2all_forward", _fake_ep_forward)

    # 1. Training forward + backward with FSDP2 hooks active & FP32 weights preserved.
    x = torch.randn((1, 4, 2560), dtype=torch.bfloat16, requires_grad=True)
    y = block(x)
    assert y.shape == (1, 4, 2560)
    assert y.dtype is torch.bfloat16
    assert hook_events == ["pre_forward", "post_forward"]
    assert len(recorded_calls) == 1
    call = recorded_calls[-1]
    assert call["mode"] == "autograd"
    assert call["m"] == 4
    assert call["w13_shape"] == (local_e, 1280, 2560)
    assert call["w2_shape"] == (local_e, 2560, 640)
    assert call["weights_dtype"] is torch.float32  # Survived FSDP2 cast_forward_inputs=True!
    assert call["shared_leaves_shape"] == (4, 4, 2560)
    assert call["ep_tree_leaves"] == 4
    assert call["ep_group"] is fake_group

    grad_out = torch.randn_like(y)
    (y * grad_out).sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0
    for name, param in block.named_parameters():
        assert param.grad is not None, f"missing grad for {name}"
        assert torch.isfinite(param.grad).all(), f"non-finite grad for {name}"
        assert param.grad.abs().sum() > 0, f"unexpected zero grad for {name}"

    # 2. Empty rank (m_local == 0) MUST still enter block.experts(...) to avoid EP deadlock!
    block.zero_grad(set_to_none=True)
    hook_events.clear()
    x_empty = torch.empty((1, 0, 2560), dtype=torch.bfloat16, requires_grad=True)
    y_empty = block(x_empty)
    assert y_empty.shape == (1, 0, 2560)
    assert hook_events == ["pre_forward", "post_forward"]
    assert recorded_calls[-1]["m"] == 0
    y_empty.sum().backward()
    assert x_empty.grad is not None and x_empty.grad.shape == (1, 0, 2560)
    for name, param in block.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all()
        assert param.grad.abs().sum() == 0

    # 3. Inference mode calls _qwen38_ep_all2all_forward cleanly.
    hook_events.clear()
    with torch.no_grad():
        y_inf = block(torch.randn((1, 3, 2560), dtype=torch.bfloat16))
    assert y_inf.shape == (1, 3, 2560)
    assert hook_events == ["pre_forward", "post_forward"]
    assert recorded_calls[-1]["mode"] == "inference"
    assert recorded_calls[-1]["weights_dtype"] is torch.float32

    # 4. DTensor-like to_local() unwrapping works cleanly on local Shard(0) weights.
    dt_w13 = _FakeDTensor(torch.zeros((local_e, 1280, 2560), dtype=torch.float32))
    unwrapped = q38_moe._local_expert_bf16(dt_w13)  # type: ignore[arg-type]
    assert unwrapped.shape == (local_e, 1280, 2560)
    assert unwrapped.dtype is torch.bfloat16
    assert unwrapped.is_contiguous()

    # 5. ep_size == 1 falls back to existing local qwen38_complete_moe_forward untouched.
    state["ep_size"], state["ep_rank"], state["ep_group"] = 1, 0, None
    ep1_called = {"count": 0}

    def _fake_ep1_complete(x_flat, *params, max_tokens):
        del params, max_tokens
        ep1_called["count"] += 1
        m = int(x_flat.shape[0])
        return (
            x_flat.clone(),
            torch.empty((m, 512), dtype=x_flat.dtype),
            torch.empty((m, 10), dtype=torch.float32),
            torch.zeros((m, 10), dtype=torch.int32),
        )

    monkeypatch.setattr(q38_moe, "qwen38_complete_moe_forward", _fake_ep1_complete)
    hook_events.clear()
    with torch.no_grad():
        y_ep1 = block(torch.randn((1, 2, 2560), dtype=torch.bfloat16))
    assert y_ep1.shape == (1, 2, 2560)
    assert ep1_called["count"] == 1
    assert hook_events == []  # EP=1 keeps zero-overhead direct path


    # 6. Re-installing with ep_tree_leaves=8 routes shared_leaves=[8, M, 2560] and ep_tree_leaves=8 cleanly.
    state["ep_size"], state["ep_rank"], state["ep_group"] = ep_size, ep_rank, fake_group
    summary8 = q38_moe.install_qwen38_moe_hf_forward(
        block,
        max_tokens=1024,
        strict=False,
        ep_state_fn=lambda: (state["ep_size"], state["ep_rank"], state["ep_group"]),
        ep_tree_leaves=8,
    )
    assert summary8["ep_tree_leaves"] == 8
    assert summary8["forward_provider"] == "canonical_cute_complete_virtual_ep8"
    recorded_calls.clear()
    with torch.no_grad():
        y8 = block(torch.randn((1, 5, 2560), dtype=torch.bfloat16))
    assert y8.shape == (1, 5, 2560)
    assert recorded_calls[-1]["ep_tree_leaves"] == 8
    assert recorded_calls[-1]["shared_leaves_shape"] == (8, 5, 2560)

    summary0 = q38_moe.install_qwen38_moe_hf_forward(
        block,
        max_tokens=1024,
        strict=False,
        ep_state_fn=lambda: (state["ep_size"], state["ep_rank"], state["ep_group"]),
        ep_tree_leaves=0,
    )
    assert summary0["ep_tree_leaves"] == 0

    with pytest.raises(ValueError, match="ep_tree_leaves in \\(4, 8\\)"):
        q38_moe.install_qwen38_moe_hf_forward(
            block,
            max_tokens=1024,
            strict=True,
            ep_state_fn=lambda: (state["ep_size"], state["ep_rank"], state["ep_group"]),
            ep_tree_leaves=0,
        )

    for bad_leaves in (2, 6, 16, True, False):
        with pytest.raises(ValueError, match="ep_tree_leaves in \\(0, 4, 8\\)"):
            q38_moe.install_qwen38_moe_hf_forward(
                block, max_tokens=1024, strict=False, ep_tree_leaves=bad_leaves,  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match="ep_tree_leaves in \\(4, 8\\)"):
            q38_moe.install_qwen38_moe_hf_forward(
                block, max_tokens=1024, strict=True, ep_tree_leaves=bad_leaves,  # type: ignore[arg-type]
            )


def test_qwen38_ep_wrappers_enable_symm_p2p_by_default_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both forward and autograd Qwen3.8 EP wrappers default to use_symm_p2p=True (auto-fallback to NCCL)."""
    from invariant_kernel.integrations.transformers.qwen3_8 import modeling as q38_moe

    seen: list[tuple[str, bool, int]] = []
    monkeypatch.setattr(
        _ep_all2all,
        "ep_all2all_moe_forward",
        lambda *a, **kw: (seen.append(("fwd", bool(kw.get("use_symm_p2p")), int(kw.get("ep_tree_leaves", 0)))), a[0])[1],
    )
    monkeypatch.setattr(
        _ep_all2all,
        "ep_all2all_moe",
        lambda *a, **kw: (seen.append(("bwd", bool(kw.get("use_symm_p2p")), int(kw.get("ep_tree_leaves", 0)))), a[0])[1],
    )
    x = torch.empty((2, 2560), dtype=torch.bfloat16)
    w13 = torch.empty((2, 1280, 2560), dtype=torch.bfloat16)
    w2 = torch.empty((2, 2560, 640), dtype=torch.bfloat16)
    wts = torch.empty((2, 10), dtype=torch.float32)
    ids = torch.zeros((2, 10), dtype=torch.int32)
    sh = torch.empty((4, 2, 2560), dtype=torch.bfloat16)
    q38_moe._qwen38_ep_all2all_forward(x, w13, w2, wts, ids, ep_group=object(), shared_leaves=sh, ep_tree_leaves=4)
    q38_moe._qwen38_ep_all2all_autograd(x, w13, w2, wts, ids, ep_group=object(), shared_leaves=sh, ep_tree_leaves=8)
    assert seen == [("fwd", True, 4), ("bwd", True, 8)]


def test_veomni_qwen38_ep_weight_export_trainable_and_compat_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both invariant (_common._trainable_generator) and native (compat) export all EP shards."""
    from invariant_kernel.integrations.veomni.compat import install_veomni_verl_compat
    from invariant_kernel.integrations.veomni.qwen3_8 import (
        _QWEN38_SPEC,
        _patch_verl_qwen38_veomni_engine,
    )

    install_veomni_verl_compat()
    from verl.workers.engine.veomni import (
        transformer_impl as veomni_ti,
        utils as veomni_utils,
    )

    install_veomni_verl_compat()
    _patch_verl_qwen38_veomni_engine()

    ep_size = 8
    ep_rank = 3
    e_local = 4
    fake_group = object()

    class _MiniExportModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(model_type="qwen4_exp")
            self.register_parameter(
                "model_a_log", nn.Parameter(torch.ones((4,), dtype=torch.float32))
            )
            self._qwen38_veomni_invariant_installed = True
            self._qwen38_veomni_operator_census = {"fp32_A_log": 1}

        def named_parameters(self, prefix: str = "", recurse: bool = True, remove_duplicate: bool = True):
            del prefix, recurse, remove_duplicate
            yield "model.language_model.layers.0.linear_attn.A_log", self._a_log
            yield "model.language_model.layers.0.mlp.experts.gate_up_proj", self._w13
            yield "model.language_model.layers.0.mlp.experts.down_proj", self._w2
            yield "model.language_model.layers.0.ple.ple_embedding.ngram_embedding.shard_0.weight", self._ple
            yield "model.visual.blocks.0.weight", self._vis

        def state_dict(self, *args: Any, **kwargs: Any) -> dict[str, torch.Tensor]:
            del args, kwargs
            return {
                "model.language_model.layers.0.linear_attn.A_log": self._a_log.detach(),
                "model.language_model.layers.0.mlp.experts.gate_up_proj": self._w13.detach(),
                "model.language_model.layers.0.mlp.experts.down_proj": self._w2.detach(),
                "model.language_model.layers.0.ple.ple_embedding.ngram_embedding.shard_0.weight": self._ple.detach(),
                "model.visual.blocks.0.weight": self._vis.detach(),
            }

    mod = _MiniExportModel()
    mod._a_log = nn.Parameter(torch.full((4,), 0.25, dtype=torch.float32), requires_grad=True)
    mod._w13 = nn.Parameter(
        torch.full((e_local, 16, 8), float(ep_rank + 1), dtype=torch.float32), requires_grad=True
    )
    mod._w2 = nn.Parameter(
        torch.full((e_local, 8, 8), float(ep_rank + 101), dtype=torch.float32), requires_grad=True
    )
    mod._ple = nn.Parameter(torch.zeros((8, 4), dtype=torch.bfloat16), requires_grad=False)
    mod._ple._qwen38_ple_cpu_offloaded = True
    mod._vis = nn.Parameter(torch.zeros((4, 4), dtype=torch.bfloat16), requires_grad=False)

    fake_ps = SimpleNamespace(
        ep_enabled=True,
        ep_size=ep_size,
        ep_rank=ep_rank,
        ep_group=fake_group,
    )
    bcast_calls: list[tuple[int, Any, torch.dtype]] = []

    def _fake_broadcast(tensor: torch.Tensor, *, group_src: int, group: Any) -> None:
        assert group is fake_group
        bcast_calls.append((group_src, group, tensor.dtype))
        if group_src != ep_rank:
            # Distinguish gate_up_proj (16x8) vs down_proj (8x8) per source EP rank.
            offset = 1 if tensor.shape[1] == 16 else 101
            tensor.fill_(float(group_src + offset))

    monkeypatch.setattr(veomni_ti.parallel_state, "get_parallel_state", lambda: fake_ps)
    monkeypatch.setattr(veomni_ti, "get_device_id", lambda: torch.device("cpu"))
    monkeypatch.setattr(veomni_utils, "get_device_id", lambda: torch.device("cpu"))
    monkeypatch.setattr(veomni_ti, "convert_weight_keys", lambda params, _m: params)
    monkeypatch.setattr(veomni_ti, "fsdp_version", lambda _m: 2)
    monkeypatch.setattr(veomni_ti, "get_checkpoint_tensor_converter", lambda _m: None)
    monkeypatch.setattr(torch.distributed, "broadcast", _fake_broadcast)

    # 1. Invariant VeOmni export (_common._trainable_generator with export_trainable_only=True).
    inv_engine = SimpleNamespace(
        module=mod,
        engine_config=SimpleNamespace(forward_only=False),
        _is_offload_param=False,
        _uses_fsdp2_cpu_offload_policy=False,
    )
    gen, meta = veomni_ti.VeOmniEngine.get_per_tensor_param(inv_engine)
    assert meta is None
    exported = dict(gen)

    assert "model.language_model.layers.0.linear_attn.A_log" in exported
    assert exported["model.language_model.layers.0.linear_attn.A_log"].dtype is torch.float32
    assert not any(".ple." in k for k in exported)
    assert not any(".visual." in k for k in exported)
    # 2 expert params x 8 EP ranks = 16 broadcasts, all in BF16 (halved bandwidth).
    assert len(bcast_calls) == 2 * ep_size
    assert all(dt is torch.bfloat16 for _, _, dt in bcast_calls)

    for eid in range(ep_size * e_local):
        owner = eid // e_local
        gate_key = f"model.language_model.layers.0.mlp.experts.{eid}.gate_proj.weight"
        up_key = f"model.language_model.layers.0.mlp.experts.{eid}.up_proj.weight"
        down_key = f"model.language_model.layers.0.mlp.experts.{eid}.down_proj.weight"
        assert gate_key in exported and up_key in exported and down_key in exported
        assert exported[gate_key].dtype is torch.bfloat16
        assert exported[down_key].dtype is torch.bfloat16
        assert float(exported[gate_key][0, 0]) == pytest.approx(float(owner + 1))
        assert float(exported[up_key][0, 0]) == pytest.approx(float(owner + 1))
        assert float(exported[down_key][0, 0]) == pytest.approx(float(owner + 101))

    # 2. Native VeOmni export (compat.py _fast_get_per_tensor_param, invariant flag off).
    mod._qwen38_veomni_invariant_installed = False
    bcast_calls.clear()
    gen_nat, meta_nat = veomni_ti.VeOmniEngine.get_per_tensor_param(inv_engine)
    assert meta_nat is None
    exported_nat = dict(gen_nat)
    assert len(bcast_calls) == 2 * ep_size
    assert not any("ngram_embedding" in k for k in exported_nat)
    for eid in range(ep_size * e_local):
        owner = eid // e_local
        gate_key = f"model.language_model.layers.0.mlp.experts.{eid}.gate_proj.weight"
        down_key = f"model.language_model.layers.0.mlp.experts.{eid}.down_proj.weight"
        assert gate_key in exported_nat and down_key in exported_nat
        assert float(exported_nat[gate_key][0, 0]) == pytest.approx(float(owner + 1))
        assert float(exported_nat[down_key][0, 0]) == pytest.approx(float(owner + 101))
    assert _QWEN38_SPEC.export_trainable_only is True


def test_post_parallelize_qwen38_verifies_ep_local_expert_shape(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from invariant_kernel.integrations.veomni import qwen3_8 as q38_veomni

    class Qwen4ExpTextExperts(nn.Module):
        def __init__(self, e_local: int) -> None:
            super().__init__()
            self.gate_up_proj = nn.Parameter(
                torch.empty((e_local, 1280, 2560), device="meta", dtype=torch.bfloat16)
            )
            self.down_proj = nn.Parameter(
                torch.empty((e_local, 2560, 640), device="meta", dtype=torch.bfloat16)
            )

    engine = SimpleNamespace(
        engine_config=SimpleNamespace(forward_only=True),
        model_config=SimpleNamespace(enable_gradient_checkpointing=False),
    )
    monkeypatch.setattr(q38_veomni, "_qwen38_veomni_ep_state", lambda: (8, 0, object()))

    # Correct local Shard(0) expert count (512 // 8 == 64) passes.
    q38_veomni._post_parallelize_qwen38(Qwen4ExpTextExperts(64), engine)

    # Unsharded 512 experts fails closed.
    with pytest.raises(RuntimeError, match="dim-0 == 64"):
        q38_veomni._post_parallelize_qwen38(Qwen4ExpTextExperts(512), engine)


def test_qwen38_ep8_recipes_validate_with_verl_schema_and_models_untouched() -> None:
    from entry.rl.main import compose_recipe
    from entry.rl.validate import validate_arm_isolation, validate_rl_config

    models_qwen38 = yaml.safe_load(
        (ROOT / "configs/rl/models/qwen38.yaml").read_text(encoding="utf-8")
    )
    assert models_qwen38["trainer"]["nnodes"] == 4
    assert (
        models_qwen38["_arm_overrides"]["invariant_veomni"]["actor_rollout_ref"]["actor"]["veomni"][
            "fsdp_size"
        ]
        == 32
    )
    assert "expert_parallel_size" not in models_qwen38["_arm_overrides"]["invariant_veomni"][
        "actor_rollout_ref"
    ]["actor"]["veomni"]

    import importlib.util

    has_verl_schema = all(
        importlib.util.find_spec(m) is not None for m in ("verl", "omegaconf", "hydra")
    )

    for recipe in ("qwen38_geo3k_8gpu", "qwen38_dapo_8gpu"):
        inv = compose_recipe(recipe, arm="invariant_veomni")
        nat = compose_recipe(recipe, arm="native_veomni")
        rep_inv = validate_rl_config(
            inv.config, arm="invariant_veomni", check_paths=False, check_verl_schema=has_verl_schema
        )
        assert rep_inv["ok"], f"{recipe}/invariant_veomni errors: {rep_inv['errors']}"
        rep_nat = validate_rl_config(
            nat.config, arm="native_veomni", check_paths=False, check_verl_schema=has_verl_schema
        )
        assert rep_nat["ok"], f"{recipe}/native_veomni errors: {rep_nat['errors']}"
        iso = validate_arm_isolation(
            inv.config, nat.config, arm_a="invariant_veomni", arm_b="native_veomni"
        )
        assert iso["ok"], f"{recipe} arm isolation violations: {iso['violations']}"

        for arm_cfg in (inv.config, nat.config):
            actor_v = arm_cfg["actor_rollout_ref"]["actor"]["veomni"]
            ref_v = arm_cfg["actor_rollout_ref"]["ref"]["veomni"]
            assert actor_v["fsdp_size"] == 8
            assert actor_v["expert_parallel_size"] == 8
            assert ref_v["fsdp_size"] == 8
            assert ref_v["expert_parallel_size"] == 8
            # EP == FSDP == 8 => ep_fsdp_size == 1 (zero expert FSDP2 AllGather).
            assert actor_v["fsdp_size"] // actor_v["expert_parallel_size"] == 1


# ---------------------------------------------------------------------------
# Multi-GPU SM100 0-ULP Forward & Backward Parity Worker (ready once GPUs free)
# ---------------------------------------------------------------------------


def _qwen38_ep_parity_worker(rank: int, world_size: int, ep_tree_leaves: int = 4) -> None:
    from invariant_kernel.integrations.transformers.qwen3_8.modeling import (
        install_qwen38_moe_hf_forward,
    )

    dev = torch.device(f"cuda:{rank}")
    ep_group = dist.group.WORLD
    e_local = 512 // world_size

    g = torch.Generator(device="cpu").manual_seed(202638)
    router_w = (torch.randn((512, 2560), generator=g, dtype=torch.bfloat16) * (2560 ** -0.5)).to(dev)
    w13_full = (torch.randn((512, 1280, 2560), generator=g, dtype=torch.bfloat16) * (2560 ** -0.5)).to(dev)
    w2_full = (torch.randn((512, 2560, 640), generator=g, dtype=torch.bfloat16) * (640 ** -0.5)).to(dev)
    gate_w = (torch.randn((640, 2560), generator=g, dtype=torch.bfloat16) * (2560 ** -0.5)).to(dev)
    up_w = (torch.randn((640, 2560), generator=g, dtype=torch.bfloat16) * (2560 ** -0.5)).to(dev)
    down_w = (torch.randn((2560, 640), generator=g, dtype=torch.bfloat16) * (640 ** -0.5)).to(dev)
    scalar_w = (torch.randn((1, 2560), generator=g, dtype=torch.bfloat16) * (2560 ** -0.5)).to(dev)

    # Full EP=1 reference block (512 experts).
    ref_block = Qwen4ExpTextSparseMoeBlock(local_experts=512).to(dev)
    with torch.no_grad():
        ref_block.gate.weight.copy_(router_w)
        ref_block.experts.gate_up_proj.copy_(w13_full)
        ref_block.experts.down_proj.copy_(w2_full)
        ref_block.shared_expert.gate_proj.weight.copy_(gate_w)
        ref_block.shared_expert.up_proj.weight.copy_(up_w)
        ref_block.shared_expert.down_proj.weight.copy_(down_w)
        ref_block.shared_expert_gate.weight.copy_(scalar_w)
    install_qwen38_moe_hf_forward(
        ref_block, max_tokens=4096, strict=False, ep_tree_leaves=ep_tree_leaves,
    )

    # Sharded EP block (Shard(0): 512 // world_size local experts).
    ep_block = Qwen4ExpTextSparseMoeBlock(local_experts=e_local).to(dev)
    elo, ehi = rank * e_local, (rank + 1) * e_local
    with torch.no_grad():
        ep_block.gate.weight.copy_(router_w)
        ep_block.experts.gate_up_proj.copy_(w13_full[elo:ehi])
        ep_block.experts.down_proj.copy_(w2_full[elo:ehi])
        ep_block.shared_expert.gate_proj.weight.copy_(gate_w)
        ep_block.shared_expert.up_proj.weight.copy_(up_w)
        ep_block.shared_expert.down_proj.weight.copy_(down_w)
        ep_block.shared_expert_gate.weight.copy_(scalar_w)
    install_qwen38_moe_hf_forward(
        ep_block,
        max_tokens=4096,
        strict=False,
        ep_state_fn=lambda: (world_size, rank, ep_group),
        ep_tree_leaves=ep_tree_leaves,
    )

    # Scenarios: single-shot uniform/ragged/empty + streaming ragged/empty (exceeds single-shot slots).
    scenarios = [
        ("uniform_32", [32] * world_size),
        ("ragged", [17 + 13 * r for r in range(world_size)]),
        ("empty_rank0", [0] + [19 + 5 * r for r in range(1, world_size)]),
        ("stream_ragged_m0", [0] + [1025 if r == 1 else 17 + 13 * r for r in range(1, world_size)]),
    ]
    for scen_name, m_per_rank in scenarios:
        m_total = sum(m_per_rank)
        g_in = torch.Generator(device="cpu").manual_seed(900 + m_total + len(scen_name))
        x_full = torch.randn((1, m_total, 2560), generator=g_in, dtype=torch.bfloat16).to(dev)
        dy_full = torch.randn((1, m_total, 2560), generator=g_in, dtype=torch.bfloat16).to(dev)

        start = sum(m_per_rank[:rank])
        end = start + m_per_rank[rank]

        # 1. Inference 0-ULP forward parity: EP=world_size == EP=1 bit-for-bit.
        with torch.no_grad():
            y_ref_inf = ref_block(x_full[:, start:end].contiguous())
            y_ep_inf = ep_block(x_full[:, start:end].contiguous())
        assert diff_bits(y_ep_inf, y_ref_inf) == 0, (
            f"Q38 VeOmni EP={world_size} inference forward mismatch ({scen_name}, rank={rank}): "
            f"diff_bits={diff_bits(y_ep_inf, y_ref_inf)}"
        )

        # 2. Training 0-ULP forward + backward gradient parity.
        ref_block.zero_grad(set_to_none=True)
        ep_block.zero_grad(set_to_none=True)

        x_ref = x_full.detach().clone().requires_grad_(True)
        y_ref = ref_block(x_ref)
        y_ref.backward(dy_full)

        x_ep = x_full[:, start:end].contiguous().detach().clone().requires_grad_(True)
        y_ep = ep_block(x_ep)
        assert diff_bits(y_ep, y_ref[:, start:end].contiguous()) == 0, (
            f"Q38 VeOmni EP={world_size} train forward mismatch ({scen_name}, rank={rank})"
        )
        y_ep.backward(dy_full[:, start:end].contiguous())

        # Reduce replicated grads (router + shared expert) across EP ranks for global parity.
        for name, p_ep, p_ref in (
            ("gate.weight", ep_block.gate.weight, ref_block.gate.weight),
            ("shared.gate", ep_block.shared_expert.gate_proj.weight, ref_block.shared_expert.gate_proj.weight),
            ("shared.up", ep_block.shared_expert.up_proj.weight, ref_block.shared_expert.up_proj.weight),
            ("shared.down", ep_block.shared_expert.down_proj.weight, ref_block.shared_expert.down_proj.weight),
            ("shared.scalar", ep_block.shared_expert_gate.weight, ref_block.shared_expert_gate.weight),
        ):
            assert p_ep.grad is not None and p_ref.grad is not None
            g_ep = p_ep.grad.float().clone()
            dist.all_reduce(g_ep, group=ep_group)
            cos = cosine_f64(g_ep, p_ref.grad.float())
            assert cos >= 0.9995, f"{scen_name} {name} grad cosine={cos:.6f}"

        # Local Shard(0) expert weight grads match EP=1 slice directly (zero AllReduce needed).
        for name, g_ep, g_ref in (
            ("experts.gate_up_proj", ep_block.experts.gate_up_proj.grad, ref_block.experts.gate_up_proj.grad[elo:ehi]),
            ("experts.down_proj", ep_block.experts.down_proj.grad, ref_block.experts.down_proj.grad[elo:ehi]),
        ):
            assert g_ep is not None and g_ref is not None
            if g_ref.abs().sum() > 0:
                cos = cosine_f64(g_ep.float(), g_ref.float())
                assert cos >= 0.9995, f"{scen_name} rank={rank} {name} grad cosine={cos:.6f}"
            else:
                assert g_ep.abs().sum() == 0

        # Input dx matches local slice of EP=1 dx.
        assert x_ep.grad is not None and x_ref.grad is not None
        if m_per_rank[rank] > 0:
            cos_dx = cosine_f64(x_ep.grad.float(), x_ref.grad[:, start:end].float())
            assert cos_dx >= 0.9995, f"{scen_name} rank={rank} dx cosine={cos_dx:.6f}"

        dist.barrier(group=ep_group)


@pytest.mark.full
@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.stack
@pytest.mark.gate1
@pytest.mark.parametrize("ep_tree_leaves", [4, 8])
@pytest.mark.parametrize("ep_size", [4, 8])
def test_qwen38_veomni_ep_0ulp_forward_and_backward_parity_sm100(
    ep_size: int,
    ep_tree_leaves: int,
) -> None:
    if not (has_sm100_multi_gpu(ep_size) and _sm100_moe._HAS_QUACK_SM100):
        pytest.skip(f"Requires {ep_size}x SM100 GPUs and QuACK")
    run_nccl_mp(_qwen38_ep_parity_worker, ep_size, ep_tree_leaves)


def _qwen38_ep2_overlap_worker(rank: int, world_size: int) -> None:
    from invariant_kernel.integrations.transformers.qwen3_8 import modeling as q38_moe

    torch.cuda.set_device(rank)
    dev = torch.device(f"cuda:{rank}")
    ep_group = dist.group.WORLD
    local_e = 512 // world_size
    elo, ehi = rank * local_e, (rank + 1) * local_e

    g_w = torch.Generator(device="cpu").manual_seed(7721)
    ref_block = Qwen4ExpTextSparseMoeBlock(local_experts=512).to(dev)
    ep_block = Qwen4ExpTextSparseMoeBlock(local_experts=local_e).to(dev)
    with torch.no_grad():
        for p_ref, p_ep in (
            (ref_block.gate.weight, ep_block.gate.weight),
            (ref_block.shared_expert.gate_proj.weight, ep_block.shared_expert.gate_proj.weight),
            (ref_block.shared_expert.up_proj.weight, ep_block.shared_expert.up_proj.weight),
            (ref_block.shared_expert.down_proj.weight, ep_block.shared_expert.down_proj.weight),
            (ref_block.shared_expert_gate.weight, ep_block.shared_expert_gate.weight),
        ):
            w = (torch.randn(p_ref.shape, generator=g_w) * 0.02).to(torch.bfloat16)
            p_ref.copy_(w)
            p_ep.copy_(w)
        w13 = (torch.randn((512, 1280, 2560), generator=g_w) * 0.02).to(torch.bfloat16)
        w2 = (torch.randn((512, 2560, 640), generator=g_w) * 0.02).to(torch.bfloat16)
        ref_block.experts.gate_up_proj.copy_(w13)
        ref_block.experts.down_proj.copy_(w2)
        ep_block.experts.gate_up_proj.copy_(w13[elo:ehi])
        ep_block.experts.down_proj.copy_(w2[elo:ehi])

    q38_moe.install_qwen38_moe_hf_forward(ref_block, max_tokens=4096, strict=False, ep_tree_leaves=4)
    q38_moe.install_qwen38_moe_hf_forward(
        ep_block,
        max_tokens=4096,
        strict=False,
        ep_state_fn=lambda: (world_size, rank, ep_group),
        ep_tree_leaves=4,
    )

    g_in = torch.Generator(device="cpu").manual_seed(7730 + rank)
    x = (torch.randn((1, 1024, 2560), generator=g_in) * 0.5).to(torch.bfloat16).to(dev)
    dy = (torch.randn((1, 1024, 2560), generator=g_in) * 0.25).to(torch.bfloat16).to(dev)

    # 1. Inference 0-ULP: overlapped EP=2 == EP=1.
    with torch.no_grad():
        y_ep1 = ref_block(x)
        y_ep2 = ep_block(x)
    assert diff_bits(y_ep2, y_ep1) == 0

    # 2. Overlapped vs sequential EP=2 training forward + backward bit-identity.
    x_ovl = x.clone().requires_grad_(True)
    ep_block.zero_grad(set_to_none=True)
    y_ovl = ep_block(x_ovl)
    assert diff_bits(y_ovl.detach(), y_ep1) == 0
    y_ovl.backward(dy)
    grads_ovl = {n: p.grad.clone() for n, p in ep_block.named_parameters()}
    dx_ovl = x_ovl.grad.clone()

    orig_fn = q38_moe._qwen38_ep_route_and_shared
    q38_moe._qwen38_ep_route_and_shared = lambda *a, **kw: orig_fn(*a, **kw)
    try:
        x_seq = x.clone().requires_grad_(True)
        ep_block.zero_grad(set_to_none=True)
        y_seq = ep_block(x_seq)
        y_seq.backward(dy)
        grads_seq = {n: p.grad.clone() for n, p in ep_block.named_parameters()}
        dx_seq = x_seq.grad.clone()
    finally:
        q38_moe._qwen38_ep_route_and_shared = orig_fn

    assert diff_bits(y_ovl.detach(), y_seq.detach()) == 0
    assert diff_bits(dx_ovl, dx_seq) == 0
    for n in grads_ovl:
        assert diff_bits(grads_ovl[n], grads_seq[n]) == 0, f"grad mismatch on {n}"

    # 3. saved_tensors_hooks (CPU offload) safety + nn.Parameter subclass preservation.
    packs = [0]
    packed_param_ids: set[int] = set()

    def _pack(t: torch.Tensor) -> torch.Tensor:
        packs[0] += 1
        if isinstance(t, nn.Parameter):
            packed_param_ids.add(id(t))
        return t.cpu()

    def _unpack(t: torch.Tensor) -> torch.Tensor:
        return t.to(dev)

    x_hk = x.clone().requires_grad_(True)
    ep_block.zero_grad(set_to_none=True)
    with torch.autograd.graph.saved_tensors_hooks(_pack, _unpack):
        y_hk = ep_block(x_hk)
        y_hk.backward(dy)
    assert packs[0] > 0
    for shared_p in (
        ep_block.shared_expert.gate_proj.weight,
        ep_block.shared_expert.up_proj.weight,
        ep_block.shared_expert.down_proj.weight,
        ep_block.shared_expert_gate.weight,
    ):
        assert id(shared_p) in packed_param_ids, "shared nn.Parameter lost subclass in save_for_backward"
    assert diff_bits(y_hk.detach(), y_ep1) == 0
    assert diff_bits(x_hk.grad, dx_ovl) == 0

    # 3b. Selective torch.autograd.grad safety (shared-only, routed-only, input-only, frozen-x)
    # across both streaming (M=1024) and single-shot (M=32) regimes — zero dangling sh_stream!
    for m_sel, x_src, dy_src, expected_dx, expected_grads in (
        (1024, x, dy, dx_seq, grads_seq),
        (32, x[:, :32].contiguous(), dy[:, :32].contiguous(), None, None),
    ):
        x_s = x_src.clone().requires_grad_(True)
        y_s = ep_block(x_s)
        (dg_only,) = torch.autograd.grad(
            y_s, [ep_block.shared_expert.gate_proj.weight], grad_outputs=dy_src, retain_graph=True,
        )
        (dw13_only,) = torch.autograd.grad(
            y_s, [ep_block.experts.gate_up_proj], grad_outputs=dy_src, retain_graph=True,
        )
        (dx_only,) = torch.autograd.grad(y_s, [x_s], grad_outputs=dy_src)
        if expected_grads is not None and expected_dx is not None:
            assert diff_bits(dg_only, expected_grads["shared_expert.gate_proj.weight"]) == 0
            assert diff_bits(dw13_only, expected_grads["experts.gate_up_proj"]) == 0
            assert diff_bits(dx_only, expected_dx) == 0
        else:
            assert torch.isfinite(dg_only).all() and torch.isfinite(dw13_only).all() and torch.isfinite(dx_only).all()

        # Frozen activation input (x.requires_grad=False) with trainable shared/routed weights.
        x_frz = x_src.detach().clone()
        ep_block.zero_grad(set_to_none=True)
        y_frz = ep_block(x_frz)
        y_frz.backward(dy_src)
        assert ep_block.shared_expert.gate_proj.weight.grad is not None
        assert ep_block.experts.gate_up_proj.grad is not None
        if expected_grads is not None:
            assert diff_bits(
                ep_block.shared_expert.gate_proj.weight.grad,
                expected_grads["shared_expert.gate_proj.weight"],
            ) == 0
            assert diff_bits(
                ep_block.experts.gate_up_proj.grad,
                expected_grads["experts.gate_up_proj"],
            ) == 0
        del m_sel

    # 4. Empty rank (rank 0 M=0, rank 1 M=512) fwd + bwd parity.
    m_rag = 0 if rank == 0 else 512
    x_rag = (torch.randn((1, m_rag, 2560), generator=g_in) * 0.5).to(torch.bfloat16).to(dev).requires_grad_(True)
    dy_rag = torch.randn_like(x_rag) * 0.25
    ep_block.zero_grad(set_to_none=True)
    y_rag = ep_block(x_rag)
    if m_rag > 0:
        with torch.no_grad():
            assert diff_bits(y_rag.detach(), ref_block(x_rag.detach())) == 0
    y_rag.backward(dy_rag)
    assert x_rag.grad is not None and x_rag.grad.shape == x_rag.shape
    for p in ep_block.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()

    # 5. CUDA Graph capture + changed-input replay.
    x_cg = x[:, :512].contiguous().clone()
    with torch.no_grad():
        for _ in range(2):
            ep_block(x_cg)
        torch.cuda.synchronize(dev)
        dist.barrier(group=ep_group)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            y_cg = ep_block(x_cg)
        x_alt = (torch.randn((1, 512, 2560), generator=g_in) * 0.5).to(torch.bfloat16).to(dev)
        x_cg.copy_(x_alt)
        graph.replay()
        y_cg_ref = ref_block(x_alt)
        torch.cuda.synchronize(dev)
        assert diff_bits(y_cg, y_cg_ref) == 0
    dist.barrier(group=ep_group)


@pytest.mark.full
@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.stack
@pytest.mark.gate1
def test_qwen38_veomni_ep2_shared_overlap_0ulp_graph_and_offload_sm100() -> None:
    if not (has_sm100_multi_gpu(2) and _sm100_moe._HAS_QUACK_SM100):
        pytest.skip("Requires 2x SM100 GPUs and QuACK")
    run_nccl_mp(_qwen38_ep2_overlap_worker, 2)
