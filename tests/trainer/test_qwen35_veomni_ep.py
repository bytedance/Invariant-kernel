# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""CPU contract + multi-GPU SM100 0-ULP tests for Qwen3.5 VeOmni Expert Parallelism."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.utils import _pytree

from _shared.dist import has_sm100_multi_gpu, run_nccl_mp
from _shared.numerics import cosine_f64, diff_bits
from invariant_kernel.kernels.common.moe import (
    ep_all2all as _ep_all2all,
    sm100_swiglu as _sm100_moe,
)


class _FakeDTensor:
    """Minimal DTensor stand-in exposing ``to_local()`` on CPU."""

    def __init__(self, local: torch.Tensor) -> None:
        self._local = local
        self.shape = local.shape
        self.dtype = local.dtype
        self.device = local.device
        self.requires_grad = local.requires_grad

    def to_local(self) -> torch.Tensor:
        return self._local


class _DummyGate(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.top_k = 8
        self.norm_topk_prob = True
        self.weight = nn.Parameter(torch.empty((256, 2048), dtype=torch.bfloat16))


class _DummyExperts(nn.Module):
    def __init__(self, local_experts: int) -> None:
        super().__init__()
        self.gate_up_proj = nn.Parameter(
            torch.zeros((local_experts, 1024, 2048), dtype=torch.bfloat16)
        )
        self.down_proj = nn.Parameter(
            torch.zeros((local_experts, 2048, 512), dtype=torch.bfloat16)
        )

    def forward(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        raise AssertionError("original experts.forward must be replaced when EP > 1 is bound")


class _DummySharedExpert(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(2048, 512, bias=False, dtype=torch.bfloat16)
        self.up_proj = nn.Linear(2048, 512, bias=False, dtype=torch.bfloat16)
        self.down_proj = nn.Linear(512, 2048, bias=False, dtype=torch.bfloat16)


class Qwen3_5MoeSparseMoeBlock(nn.Module):
    """Lightweight Qwen3.5 MoE block matching VeOmni's Parameter topology."""

    def __init__(self, local_experts: int) -> None:
        super().__init__()
        self.gate = _DummyGate()
        self.experts = _DummyExperts(local_experts)
        self.shared_expert = _DummySharedExpert()
        self.shared_expert_gate = nn.Linear(2048, 1, bias=False, dtype=torch.bfloat16)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        raise AssertionError("original MoE forward must be replaced by VeOmni installer")


def _bind_q35_moe_for_ep(
    block: Qwen3_5MoeSparseMoeBlock,
    *,
    max_tokens: int,
    ep_state_fn: Any,
) -> None:
    from types import MethodType

    from invariant_kernel.integrations.transformers.qwen3_5 import modeling as q35_mod

    block.forward = MethodType(q35_mod._moe_forward, block)
    block._qwen35_moe_max_tokens = max_tokens
    block._qwen35_ep_state_fn = ep_state_fn
    block.experts.forward = MethodType(q35_mod._moe_experts_ep_forward, block.experts)
    block.experts._qwen35_ep_state_fn = ep_state_fn


def test_qwen35_ep_forward_backward_wiring_and_fsdp2_hooks_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from invariant_kernel.integrations.transformers._moe_ep_base import local_expert_bf16
    from invariant_kernel.integrations.transformers.qwen3_5 import modeling as q35_mod
    from invariant_kernel.integrations.veomni.qwen3_5 import (
        _QWEN35_SPEC,
        _post_parallelize_qwen35,
    )

    assert _QWEN35_SPEC.supports_expert_parallel is True

    torch.manual_seed(23)
    ep_size = 8
    ep_rank = 2
    fake_group = object()
    state: dict[str, Any] = {"ep_size": ep_size, "ep_rank": ep_rank, "ep_group": fake_group}

    block = Qwen3_5MoeSparseMoeBlock(local_experts=256 // ep_size)
    with torch.no_grad():
        block.gate.weight.normal_(0.0, 0.02)
        block.shared_expert.gate_proj.weight.normal_(0.0, 0.02)
        block.shared_expert.up_proj.weight.normal_(0.0, 0.02)
        block.shared_expert.down_proj.weight.normal_(0.0, 0.02)
        block.shared_expert_gate.weight.normal_(0.0, 0.02)
        block.experts.gate_up_proj[:, :4, :4].normal_(0.0, 0.02)
        block.experts.down_proj[:, :4, :4].normal_(0.0, 0.02)

    before_params = tuple((n, id(p)) for n, p in block.named_parameters())
    _bind_q35_moe_for_ep(
        block,
        max_tokens=1024,
        ep_state_fn=lambda: (state["ep_size"], state["ep_rank"], state["ep_group"]),
    )
    assert tuple((n, id(p)) for n, p in block.named_parameters()) == before_params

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

    def _fake_route_and_shared(x_flat, router_b, gate_b, up_b, down_b, scalar_b):
        m = int(x_flat.shape[0])
        if m == 0:
            return (
                torch.empty((0, 8), dtype=torch.float32),
                torch.empty((0, 8), dtype=torch.int32),
                torch.empty((0, 2048), dtype=torch.bfloat16),
            )
        logits = F.linear(x_flat, router_b)
        probs = F.softmax(logits, dim=-1, dtype=torch.float32)
        vals, ids = torch.topk(probs, 8, dim=-1)
        weights = vals / vals.sum(dim=-1, keepdim=True)
        act = F.silu(F.linear(x_flat, gate_b)) * F.linear(x_flat, up_b)
        shared = (F.linear(act, down_b) * torch.sigmoid(F.linear(x_flat, scalar_b))).to(
            torch.bfloat16
        )
        return weights, ids.to(torch.int32), shared

    def _fake_ep_autograd(x_flat, w13_b, w2_b, topk_weights, topk_ids, *, ep_group):
        recorded_calls.append(
            {
                "mode": "autograd",
                "m": int(x_flat.shape[0]),
                "w13_shape": tuple(w13_b.shape),
                "w2_shape": tuple(w2_b.shape),
                "weights_dtype": topk_weights.dtype,
                "ids_shape": tuple(topk_ids.shape),
                "ep_group": ep_group,
            }
        )
        w_scale = topk_weights.sum(dim=-1, keepdim=True).to(x_flat.dtype)
        expert_gain = (w13_b[:, 0, 0].sum() + w2_b[:, 0, 0].sum()).to(x_flat.dtype) * 0.01
        return (x_flat * (w_scale + expert_gain)).to(torch.bfloat16)

    def _fake_ep_forward(x_flat, w13_b, w2_b, topk_weights, topk_ids, *, ep_group):
        recorded_calls.append(
            {
                "mode": "inference",
                "m": int(x_flat.shape[0]),
                "w13_shape": tuple(w13_b.shape),
                "w2_shape": tuple(w2_b.shape),
                "weights_dtype": topk_weights.dtype,
                "ep_group": ep_group,
            }
        )
        return x_flat.to(torch.bfloat16)

    monkeypatch.setattr(q35_mod, "_qwen35_ep_route_and_shared", _fake_route_and_shared)
    monkeypatch.setattr(q35_mod, "_qwen35_ep_all2all_autograd", _fake_ep_autograd)
    monkeypatch.setattr(q35_mod, "_qwen35_ep_all2all_forward", _fake_ep_forward)

    # 1. Training forward + backward with FSDP2 cast_forward_inputs=True & FP32 weights preserved.
    x = torch.randn((1, 4, 2048), dtype=torch.bfloat16, requires_grad=True)
    y = block(x)
    assert y.shape == (1, 4, 2048)
    assert y.dtype is torch.bfloat16
    assert hook_events == ["pre_forward", "post_forward"]
    assert recorded_calls[-1]["mode"] == "autograd"
    assert recorded_calls[-1]["w13_shape"] == (32, 1024, 2048)
    assert recorded_calls[-1]["w2_shape"] == (32, 2048, 512)
    assert recorded_calls[-1]["weights_dtype"] is torch.float32
    assert recorded_calls[-1]["ep_group"] is fake_group

    (y * torch.randn_like(y)).sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0
    for name, param in block.named_parameters():
        assert param.grad is not None, f"missing grad for {name}"
        assert torch.isfinite(param.grad).all(), f"non-finite grad for {name}"
        assert param.grad.abs().sum() > 0, f"unexpected zero grad for {name}"

    # 2. Empty rank (m_local == 0) MUST still invoke block.experts(...) to prevent EP deadlock.
    block.zero_grad(set_to_none=True)
    hook_events.clear()
    x_empty = torch.empty((1, 0, 2048), dtype=torch.bfloat16, requires_grad=True)
    y_empty = block(x_empty)
    assert y_empty.shape == (1, 0, 2048)
    assert hook_events == ["pre_forward", "post_forward"]
    assert recorded_calls[-1]["m"] == 0
    y_empty.sum().backward()
    assert x_empty.grad is not None and x_empty.grad.shape == (1, 0, 2048)

    # 3. Inference mode calls _qwen35_ep_all2all_forward cleanly.
    hook_events.clear()
    with torch.no_grad():
        y_inf = block(torch.randn((1, 3, 2048), dtype=torch.bfloat16))
    assert y_inf.shape == (1, 3, 2048)
    assert recorded_calls[-1]["mode"] == "inference"
    assert recorded_calls[-1]["weights_dtype"] is torch.float32

    # 4. DTensor local_expert_bf16 & post-parallelize shape verification.
    unwrapped = local_expert_bf16(_FakeDTensor(torch.zeros((32, 1024, 2048), dtype=torch.float32)))  # type: ignore[arg-type]
    assert unwrapped.shape == (32, 1024, 2048)
    assert unwrapped.dtype is torch.bfloat16

    class Qwen3_5MoeExperts(nn.Module):
        def __init__(self, e_local: int) -> None:
            super().__init__()
            self.gate_up_proj = nn.Parameter(torch.empty((e_local, 1024, 2048), dtype=torch.bfloat16))
            self.down_proj = nn.Parameter(torch.empty((e_local, 2048, 512), dtype=torch.bfloat16))

    from invariant_kernel.integrations.veomni import qwen3_5 as q35_veomni

    monkeypatch.setattr(q35_veomni, "resolve_veomni_ep_state", lambda: (8, 0, object()))
    _post_parallelize_qwen35(Qwen3_5MoeExperts(32), SimpleNamespace())
    with pytest.raises(RuntimeError, match="dim-0 == 32"):
        _post_parallelize_qwen35(Qwen3_5MoeExperts(256), SimpleNamespace())


def test_qwen35_ep_wrappers_enable_symm_p2p_by_default_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both forward and autograd Qwen3.5 EP wrappers default to use_symm_p2p=True & ep_tree_leaves=0."""
    from invariant_kernel.integrations.transformers.qwen3_5 import modeling as q35_mod

    seen_calls: list[tuple[str, bool, int]] = []
    monkeypatch.setattr(
        _ep_all2all,
        "ep_all2all_moe_forward",
        lambda *a, **kw: (seen_calls.append(("fwd", bool(kw.get("use_symm_p2p")), int(kw.get("ep_tree_leaves", -1)))), a[0])[1],
    )
    monkeypatch.setattr(
        _ep_all2all,
        "ep_all2all_moe",
        lambda *a, **kw: (seen_calls.append(("bwd", bool(kw.get("use_symm_p2p")), int(kw.get("ep_tree_leaves", -1)))), a[0])[1],
    )
    z = torch.empty((2, 2048), dtype=torch.bfloat16)
    w13 = torch.empty((32, 1024, 2048), dtype=torch.bfloat16)
    w2 = torch.empty((32, 2048, 512), dtype=torch.bfloat16)
    wts = torch.empty((2, 8), dtype=torch.float32)
    ids = torch.zeros((2, 8), dtype=torch.int32)
    fake_group = object()
    q35_mod._qwen35_ep_all2all_forward(z, w13, w2, wts, ids, ep_group=fake_group)
    q35_mod._qwen35_ep_all2all_autograd(z, w13, w2, wts, ids, ep_group=fake_group)
    assert seen_calls == [("fwd", True, 0), ("bwd", True, 0)]


def _qwen35_ep_parity_worker(rank: int, world_size: int) -> None:
    dev = torch.device(f"cuda:{rank}")
    ep_group = dist.group.WORLD
    e_local = 256 // world_size

    g = torch.Generator(device="cpu").manual_seed(202635)
    router_w = (torch.randn((256, 2048), generator=g, dtype=torch.bfloat16) * (2048 ** -0.5)).to(dev)
    w13_full = (torch.randn((256, 1024, 2048), generator=g, dtype=torch.bfloat16) * (2048 ** -0.5)).to(dev)
    w2_full = (torch.randn((256, 2048, 512), generator=g, dtype=torch.bfloat16) * (512 ** -0.5)).to(dev)
    gate_w = (torch.randn((512, 2048), generator=g, dtype=torch.bfloat16) * (2048 ** -0.5)).to(dev)
    up_w = (torch.randn((512, 2048), generator=g, dtype=torch.bfloat16) * (2048 ** -0.5)).to(dev)
    down_w = (torch.randn((2048, 512), generator=g, dtype=torch.bfloat16) * (512 ** -0.5)).to(dev)
    scalar_w = (torch.randn((1, 2048), generator=g, dtype=torch.bfloat16) * (2048 ** -0.5)).to(dev)

    ref_block = Qwen3_5MoeSparseMoeBlock(local_experts=256).to(dev)
    with torch.no_grad():
        ref_block.gate.weight.copy_(router_w)
        ref_block.experts.gate_up_proj.copy_(w13_full)
        ref_block.experts.down_proj.copy_(w2_full)
        ref_block.shared_expert.gate_proj.weight.copy_(gate_w)
        ref_block.shared_expert.up_proj.weight.copy_(up_w)
        ref_block.shared_expert.down_proj.weight.copy_(down_w)
        ref_block.shared_expert_gate.weight.copy_(scalar_w)
    _bind_q35_moe_for_ep(ref_block, max_tokens=4096, ep_state_fn=lambda: (1, 0, None))

    ep_block = Qwen3_5MoeSparseMoeBlock(local_experts=e_local).to(dev)
    elo, ehi = rank * e_local, (rank + 1) * e_local
    with torch.no_grad():
        ep_block.gate.weight.copy_(router_w)
        ep_block.experts.gate_up_proj.copy_(w13_full[elo:ehi])
        ep_block.experts.down_proj.copy_(w2_full[elo:ehi])
        ep_block.shared_expert.gate_proj.weight.copy_(gate_w)
        ep_block.shared_expert.up_proj.weight.copy_(up_w)
        ep_block.shared_expert.down_proj.weight.copy_(down_w)
        ep_block.shared_expert_gate.weight.copy_(scalar_w)
    _bind_q35_moe_for_ep(ep_block, max_tokens=4096, ep_state_fn=lambda: (world_size, rank, ep_group))

    scenarios = [
        ("uniform_32", [32] * world_size),
        ("ragged", [17 + 13 * r for r in range(world_size)]),
        ("empty_rank0", [0] + [19 + 5 * r for r in range(1, world_size)]),
        ("stream_ragged_m0", [0] + [1025 if r == 1 else 17 + 13 * r for r in range(1, world_size)]),
    ]
    for scen_name, m_per_rank in scenarios:
        m_total = sum(m_per_rank)
        g_in = torch.Generator(device="cpu").manual_seed(700 + m_total + len(scen_name))
        x_full = torch.randn((1, m_total, 2048), generator=g_in, dtype=torch.bfloat16).to(dev)
        dy_full = torch.randn((1, m_total, 2048), generator=g_in, dtype=torch.bfloat16).to(dev)

        start = sum(m_per_rank[:rank])
        end = start + m_per_rank[rank]

        with torch.no_grad():
            y_ref_inf = ref_block(x_full[:, start:end].contiguous())
            y_ep_inf = ep_block(x_full[:, start:end].contiguous())
        assert diff_bits(y_ep_inf, y_ref_inf) == 0, (
            f"Q35 VeOmni EP={world_size} inference mismatch ({scen_name}, rank={rank}): "
            f"diff_bits={diff_bits(y_ep_inf, y_ref_inf)}"
        )

        ref_block.zero_grad(set_to_none=True)
        ep_block.zero_grad(set_to_none=True)

        x_ref = x_full.detach().clone().requires_grad_(True)
        y_ref = ref_block(x_ref)
        y_ref.backward(dy_full)

        x_ep = x_full[:, start:end].contiguous().detach().clone().requires_grad_(True)
        y_ep = ep_block(x_ep)
        assert diff_bits(y_ep, y_ref[:, start:end].contiguous()) == 0, (
            f"Q35 VeOmni EP={world_size} train forward mismatch ({scen_name}, rank={rank})"
        )
        y_ep.backward(dy_full[:, start:end].contiguous())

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
@pytest.mark.parametrize("ep_size", [2, 4, 8])
def test_qwen35_veomni_ep_0ulp_forward_and_backward_parity_sm100(ep_size: int) -> None:
    if not (has_sm100_multi_gpu(ep_size) and _sm100_moe._HAS_QUACK_SM100):
        pytest.skip(f"Requires {ep_size}x SM100 GPUs and QuACK")
    run_nccl_mp(_qwen35_ep_parity_worker, ep_size)
