# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU contracts, multi-process Gloo parity, and SM100 NCCL 0-ULP tests for Qwen3.8 EP refit."""

from __future__ import annotations

import asyncio
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
import torch
from torch import nn
import torch.distributed as dist
import torch.multiprocessing as mp


class _MockQuantMethod:
    def __init__(self) -> None:
        self.calls = 0

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        del layer
        self.calls += 1


class _MockBf16RoutedExperts(nn.Module):
    """Minimal replica of vLLM BF16 RoutedExperts supporting legacy 2D per-expert loading."""

    def __init__(
        self,
        *,
        owner: int,
        local_experts: int,
        global_experts: int,
        hidden_size: int = 256,
        intermediate_size: int = 128,
        device: torch.device | str = "cpu",
        is_fused_checkpoint_transposed: bool = False,
    ) -> None:
        super().__init__()
        self.owner = int(owner)
        self.local_num_experts = int(local_experts)
        self.global_num_experts = int(global_experts)
        self.is_fused_checkpoint_transposed = bool(is_fused_checkpoint_transposed)
        self.w13_weight = nn.Parameter(
            torch.zeros(
                (local_experts, 2 * intermediate_size, hidden_size),
                dtype=torch.bfloat16,
                device=device,
            ),
            requires_grad=False,
        )
        self.w2_weight = nn.Parameter(
            torch.zeros(
                (local_experts, hidden_size, intermediate_size),
                dtype=torch.bfloat16,
                device=device,
            ),
            requires_grad=False,
        )
        self.quant_method = _MockQuantMethod()
        self.fallback_calls = 0

    def _map_global_expert_id_to_local_expert_id(self, expert_id: int) -> int:
        start = self.owner * self.local_num_experts
        local = int(expert_id) - start
        return local if 0 <= local < self.local_num_experts else -1

    @torch.no_grad()
    def load_weights(self, weights):
        """Legacy per-expert 2D loader matching vLLM RoutedExperts semantics."""
        self.fallback_calls += 1
        half = self.w13_weight.shape[1] // 2
        for name, tensor in weights:
            clean = name.removeprefix("experts.")
            parts = clean.split(".")
            if len(parts) < 2 or not parts[0].isdecimal():
                raise ValueError(f"Unsupported legacy key {name!r}")
            local_id = self._map_global_expert_id_to_local_expert_id(int(parts[0]))
            if local_id < 0:
                continue
            proj = parts[1]
            if proj == "gate_proj":
                self.w13_weight.data[local_id, :half].copy_(tensor)
                yield "w13_weight"
            elif proj == "up_proj":
                self.w13_weight.data[local_id, half:].copy_(tensor)
                yield "w13_weight"
            elif proj == "down_proj":
                self.w2_weight.data[local_id].copy_(tensor)
                yield "w2_weight"
            else:
                raise ValueError(f"Unsupported legacy proj {proj!r}")


def _legacy_split_to_2d_items(
    w13_shard: torch.Tensor,
    w2_shard: torch.Tensor,
    *,
    expert_id_base: int,
) -> list[tuple[str, torch.Tensor]]:
    """Mirror VeRL default_moe_param_handler splitting 3D shards into per-expert 2D items."""
    gate, up = w13_shard.chunk(2, dim=1)
    items: list[tuple[str, torch.Tensor]] = []
    for i in range(int(w13_shard.size(0))):
        eid = expert_id_base + i
        items.append((f"{eid}.gate_proj.weight", gate[i]))
        items.append((f"{eid}.up_proj.weight", up[i]))
        items.append((f"{eid}.down_proj.weight", w2_shard[i]))
    return items


# ===========================================================================
# 1. Config Resolution & P2P Planner Contracts (CPU, zero skips)
# ===========================================================================


def _make_worker(
    *,
    backend: str = "naive",
    rollout_name: str = "vllm",
    rollout_tp: int = 4,
    rollout_ep: int = 4,
    rollout_dp: int = 1,
    rollout_pp: int = 1,
    rollout_rank: int | None = 2,
    disagg_enabled: bool = False,
    pd_role: str | None = None,
    lora_rank: int = 0,
    lora_sub_rank: int = 0,
    engine_is_lora: bool = False,
    model_type: str = "qwen4_exp",
    bucket_mb: int | None = 4096,
    use_shm: bool = False,
) -> SimpleNamespace:
    rollout_cfg = SimpleNamespace(
        name=rollout_name,
        tensor_model_parallel_size=rollout_tp,
        expert_parallel_size=rollout_ep,
        data_parallel_size=rollout_dp,
        pipeline_model_parallel_size=rollout_pp,
        disaggregation=SimpleNamespace(enabled=disagg_enabled),
        checkpoint_engine=SimpleNamespace(
            backend=backend,
            update_weights_bucket_megabytes=bucket_mb,
        ),
    )
    model_cfg = SimpleNamespace(
        lora_rank=lora_rank,
        lora={"rank": lora_sub_rank},
    )
    engine = SimpleNamespace(
        _is_lora=engine_is_lora,
        module=SimpleNamespace(config=SimpleNamespace(model_type=model_type)),
    )
    rollout_adapter = SimpleNamespace(
        rollout_rank=rollout_rank,
        _pd_role=pd_role,
        use_shm=use_shm,
    )
    return SimpleNamespace(
        config=SimpleNamespace(rollout=rollout_cfg, model=model_cfg),
        actor=SimpleNamespace(engine=engine),
        rollout=rollout_adapter,
    )


def test_resolve_colocated_rollout_ep_config_gates_and_fallbacks() -> None:
    from invariant_kernel.integrations.veomni._common import (
        ColocatedRolloutEpConfig,
        resolve_colocated_rollout_ep_config,
    )

    for ep in (2, 4, 8):
        worker = _make_worker(rollout_tp=ep, rollout_ep=ep, rollout_rank=ep - 1)
        cfg = resolve_colocated_rollout_ep_config(worker)
        assert cfg == ColocatedRolloutEpConfig(
            rollout_ep_size=ep,
            rollout_ep_rank=ep - 1,
            bucket_size_bytes=4096 << 20,
            use_shm=False,
        )

    # Disaggregated modes and non-colocated settings must return None (safe fallback).
    assert resolve_colocated_rollout_ep_config(_make_worker(backend="nccl")) is None
    assert resolve_colocated_rollout_ep_config(_make_worker(backend="delta_sharded")) is None
    assert resolve_colocated_rollout_ep_config(_make_worker(backend="naive"), mode="nccl") is None
    assert resolve_colocated_rollout_ep_config(_make_worker(rollout_name="sglang")) is None
    assert resolve_colocated_rollout_ep_config(_make_worker(disagg_enabled=True)) is None
    assert resolve_colocated_rollout_ep_config(_make_worker(pd_role="prefill")) is None
    assert resolve_colocated_rollout_ep_config(_make_worker(lora_rank=16)) is None
    assert resolve_colocated_rollout_ep_config(_make_worker(lora_sub_rank=8)) is None
    assert resolve_colocated_rollout_ep_config(_make_worker(engine_is_lora=True)) is None
    assert resolve_colocated_rollout_ep_config(_make_worker(model_type="qwen3_5_moe")) is None
    assert resolve_colocated_rollout_ep_config(_make_worker(rollout_dp=2)) is None
    assert resolve_colocated_rollout_ep_config(_make_worker(rollout_pp=2)) is None
    assert resolve_colocated_rollout_ep_config(_make_worker(rollout_tp=4, rollout_ep=1)) is None
    assert resolve_colocated_rollout_ep_config(_make_worker(rollout_tp=4, rollout_ep=2)) is None
    assert resolve_colocated_rollout_ep_config(_make_worker(rollout_rank=None)) is None
    assert resolve_colocated_rollout_ep_config(_make_worker(rollout_rank=4, rollout_ep=4)) is None
    assert resolve_colocated_rollout_ep_config(_make_worker(rollout_rank=-1)) is None


@pytest.mark.parametrize(
    ("actor_ep", "rollout_ep", "group_ranks_list"),
    [
        (8, 4, [(0, 1, 2, 3, 4, 5, 6, 7), (16, 17, 18, 19, 20, 21, 22, 23)]),
        (8, 8, [(0, 1, 2, 3, 4, 5, 6, 7)]),
        (8, 2, [(0, 1, 2, 3, 4, 5, 6, 7)]),
        (4, 4, [(0, 1, 2, 3), (4, 5, 6, 7)]),
        (4, 2, [(0, 1, 2, 3), (4, 5, 6, 7)]),
        (2, 4, [(0, 1), (2, 3), (4, 5), (6, 7)]),
        (4, 8, [(0, 1, 2, 3), (4, 5, 6, 7)]),
    ],
)
def test_plan_colocated_ep_p2p_bijection_and_expert_coverage(
    actor_ep: int,
    rollout_ep: int,
    group_ranks_list: list[tuple[int, ...]],
) -> None:
    from invariant_kernel.integrations.veomni._common import plan_colocated_ep_p2p

    total_experts = 512
    e_actor = total_experts // actor_ep
    e_rollout = total_experts // rollout_ep

    for group_ranks in group_ranks_list:
        owners = tuple(g % rollout_ep for g in group_ranks)
        plans = [
            plan_colocated_ep_p2p(actor_ep, r, rollout_ep, owners)
            for r in range(actor_ep)
        ]

        # 1. Exact send <-> recv bijection (zero deadlocks, zero self-sends).
        sent_edges: set[tuple[int, int, int, int]] = set()
        recv_edges: set[tuple[int, int, int, int]] = set()
        for r, (sends, recvs) in enumerate(plans):
            for dst, sub, nsub in sends:
                assert dst != r
                edge = (r, dst, sub, nsub)
                assert edge not in sent_edges
                sent_edges.add(edge)
            for src, _slot, sub, nsub in recvs:
                if src != r:
                    edge = (src, r, sub, nsub)
                    assert edge not in recv_edges
                    recv_edges.add(edge)
        assert sent_edges == recv_edges

        # 2. Exact contiguous global expert ownership on every rank.
        for r, (_sends, recvs) in enumerate(plans):
            assembled: list[int] = []
            for slot_idx, (src, dst_slot, sub, nsub) in enumerate(recvs):
                assert dst_slot == slot_idx
                sub_e = e_actor // nsub
                base = src * e_actor + sub * sub_e
                assembled.extend(range(base, base + sub_e))
            expected_owner = owners[r]
            expected = list(range(expected_owner * e_rollout, (expected_owner + 1) * e_rollout))
            assert assembled == expected

        # 3. Matched actor_ep == rollout_ep performs zero remote transfers.
        if actor_ep == rollout_ep:
            assert not sent_edges
        # 4. EP8 -> EP4 transfers at most 2 shards per rank (75% MoE reduction vs 8 shards).
        if actor_ep == 8 and rollout_ep == 4:
            for sends, recvs in plans:
                assert len(recvs) == 2
                assert len(sends) in (1, 2)

    with pytest.raises(ValueError, match="mutually divisible"):
        plan_colocated_ep_p2p(6, 0, 4, (0, 1, 2, 3, 0, 1))


# ===========================================================================
# 2. vLLM FP8 & BF16 3D Local vs Full vs Legacy 2D 0-ULP Loading (CPU)
# ===========================================================================


def test_slice_local_experts_3d_fp8_and_bf16_0ulp_and_fixed_ptr_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from invariant_kernel.integrations.vllm.qwen3_8 import moe_complete as vllm_moe
    from invariant_kernel.integrations.vllm.qwen3_8.fp8 import (
        convert_qwen38_routed_experts_to_fp8,
        slice_local_experts_3d,
    )
    from invariant_kernel.integrations.vllm.qwen3_8.moe_complete import (
        install_qwen38_bf16_3d_routed_experts_loader,
    )

    gen = torch.Generator(device="cpu").manual_seed(404)
    global_e = 16
    ep_size = 4
    local_e = global_e // ep_size
    hidden_size = 256
    inter_size = 128

    w13_global = (
        torch.randn((global_e, 2 * inter_size, hidden_size), generator=gen, dtype=torch.bfloat16)
        * 0.25
    )
    w2_global = (
        torch.randn((global_e, hidden_size, inter_size), generator=gen, dtype=torch.bfloat16)
        * 0.25
    )
    legacy_items = _legacy_split_to_2d_items(w13_global, w2_global, expert_id_base=0)

    for owner in range(ep_size):
        start = owner * local_e
        stop = start + local_e
        w13_local = w13_global[start:stop].contiguous()
        w2_local = w2_global[start:stop].contiguous()

        # --- BF16 RoutedExperts: legacy 2D vs full 3D vs pre-filtered local 3D ---
        bf16_legacy = _MockBf16RoutedExperts(
            owner=owner,
            local_experts=local_e,
            global_experts=global_e,
            hidden_size=hidden_size,
            intermediate_size=inter_size,
        )
        list(bf16_legacy.load_weights(legacy_items))

        bf16_full = _MockBf16RoutedExperts(
            owner=owner,
            local_experts=local_e,
            global_experts=global_e,
            hidden_size=hidden_size,
            intermediate_size=inter_size,
        )
        install_qwen38_bf16_3d_routed_experts_loader(
            bf16_full, owner=owner, local_experts=local_e, global_experts=global_e
        )
        w13_ptr_full = bf16_full.w13_weight.data_ptr()
        w2_ptr_full = bf16_full.w2_weight.data_ptr()
        loaded_full = list(
            bf16_full.load_weights([("gate_up_proj", w13_global), ("down_proj", w2_global)])
        )
        assert loaded_full == ["w13_weight", "w2_weight"]
        assert bf16_full.fallback_calls == 0
        assert bf16_full.w13_weight.data_ptr() == w13_ptr_full
        assert bf16_full.w2_weight.data_ptr() == w2_ptr_full
        assert torch.equal(
            bf16_full.w13_weight.view(torch.int16), bf16_legacy.w13_weight.view(torch.int16)
        )
        assert torch.equal(
            bf16_full.w2_weight.view(torch.int16), bf16_legacy.w2_weight.view(torch.int16)
        )

        # Pre-filtered [local_e, ...] 3D refit on owner 0..3 must match legacy 0-ULP & preserve ptrs.
        bf16_local = _MockBf16RoutedExperts(
            owner=owner,
            local_experts=local_e,
            global_experts=global_e,
            hidden_size=hidden_size,
            intermediate_size=inter_size,
        )
        install_qwen38_bf16_3d_routed_experts_loader(
            bf16_local, owner=owner, local_experts=local_e, global_experts=global_e
        )
        w13_ptr_loc = bf16_local.w13_weight.data_ptr()
        w2_ptr_loc = bf16_local.w2_weight.data_ptr()
        loaded_loc = list(
            bf16_local.load_weights(
                [("experts.gate_up_proj", w13_local), ("experts.down_proj", w2_local)]
            )
        )
        assert loaded_loc == ["w13_weight", "w2_weight"]
        assert bf16_local.fallback_calls == 0
        assert bf16_local.w13_weight.data_ptr() == w13_ptr_loc
        assert bf16_local.w2_weight.data_ptr() == w2_ptr_loc
        assert torch.equal(
            bf16_local.w13_weight.view(torch.int16), bf16_legacy.w13_weight.view(torch.int16)
        )
        assert torch.equal(
            bf16_local.w2_weight.view(torch.int16), bf16_legacy.w2_weight.view(torch.int16)
        )

        # Legacy 2D keys still delegate cleanly through the BF16 3D wrapper.
        bf16_local.w13_weight.data.zero_()
        bf16_local.w2_weight.data.zero_()
        list(bf16_local.load_weights(legacy_items))
        assert bf16_local.fallback_calls == 1
        assert torch.equal(
            bf16_local.w13_weight.view(torch.int16), bf16_legacy.w13_weight.view(torch.int16)
        )
        assert torch.equal(
            bf16_local.w2_weight.view(torch.int16), bf16_legacy.w2_weight.view(torch.int16)
        )

        # Transposed checkpoint layout check.
        bf16_trans = _MockBf16RoutedExperts(
            owner=owner,
            local_experts=local_e,
            global_experts=global_e,
            hidden_size=hidden_size,
            intermediate_size=inter_size,
            is_fused_checkpoint_transposed=True,
        )
        install_qwen38_bf16_3d_routed_experts_loader(
            bf16_trans, owner=owner, local_experts=local_e, global_experts=global_e
        )
        list(
            bf16_trans.load_weights(
                [
                    ("gate_up_proj", w13_local.transpose(-1, -2).contiguous()),
                    ("down_proj", w2_local.transpose(-1, -2).contiguous()),
                ]
            )
        )
        assert torch.equal(
            bf16_trans.w13_weight.view(torch.int16), bf16_legacy.w13_weight.view(torch.int16)
        )
        assert torch.equal(
            bf16_trans.w2_weight.view(torch.int16), bf16_legacy.w2_weight.view(torch.int16)
        )

        # --- FP8 RoutedExperts: legacy 2D vs full 3D vs pre-filtered local 3D ---
        fp8_legacy = _MockBf16RoutedExperts(
            owner=owner,
            local_experts=local_e,
            global_experts=global_e,
            hidden_size=hidden_size,
            intermediate_size=inter_size,
        )
        convert_qwen38_routed_experts_to_fp8(
            fp8_legacy,
            owner=owner,
            local_experts=local_e,
            global_experts=global_e,
            hidden_size=hidden_size,
            intermediate_size=inter_size,
            use_ue8m0=True,
        )
        list(fp8_legacy.load_weights(legacy_items))

        fp8_local = _MockBf16RoutedExperts(
            owner=owner,
            local_experts=local_e,
            global_experts=global_e,
            hidden_size=hidden_size,
            intermediate_size=inter_size,
        )
        convert_qwen38_routed_experts_to_fp8(
            fp8_local,
            owner=owner,
            local_experts=local_e,
            global_experts=global_e,
            hidden_size=hidden_size,
            intermediate_size=inter_size,
            use_ue8m0=True,
        )
        q13_ptr, s13_ptr = fp8_local._w13_fp8.data_ptr(), fp8_local._w13_scale.data_ptr()
        q2_ptr, s2_ptr = fp8_local._w2_fp8.data_ptr(), fp8_local._w2_scale.data_ptr()
        loaded_fp8 = list(
            fp8_local.load_weights([("gate_up_proj", w13_local), ("down_proj", w2_local)])
        )
        assert loaded_fp8 == ["w13_weight", "w2_weight"]
        assert fp8_local._w13_fp8.data_ptr() == q13_ptr
        assert fp8_local._w13_scale.data_ptr() == s13_ptr
        assert fp8_local._w2_fp8.data_ptr() == q2_ptr
        assert fp8_local._w2_scale.data_ptr() == s2_ptr
        assert torch.equal(
            fp8_local._w13_fp8.view(torch.uint8), fp8_legacy._w13_fp8.view(torch.uint8)
        )
        assert torch.equal(fp8_local._w13_scale, fp8_legacy._w13_scale)
        assert torch.equal(
            fp8_local._w2_fp8.view(torch.uint8), fp8_legacy._w2_fp8.view(torch.uint8)
        )
        assert torch.equal(fp8_local._w2_scale, fp8_legacy._w2_scale)

    # Fail-closed validation in slice_local_experts_3d.
    dummy = SimpleNamespace()
    with pytest.raises(ValueError, match="Unexpected expert count"):
        slice_local_experts_3d(
            dummy,
            torch.zeros((6, 256, 256), dtype=torch.bfloat16),
            owner=0,
            local_experts=4,
            global_experts=16,
            expected_tail=(256, 256),
            name="gate_up_proj",
        )
    with pytest.raises(ValueError, match="Unexpected 3D MoE tensor shape"):
        slice_local_experts_3d(
            dummy,
            torch.zeros((4, 128, 256), dtype=torch.bfloat16),
            owner=0,
            local_experts=4,
            global_experts=16,
            expected_tail=(256, 256),
            name="gate_up_proj",
        )
    for bad_owner in (-1, 4):
        with pytest.raises(ValueError, match="EP owner"):
            slice_local_experts_3d(
                dummy,
                torch.zeros((4, 256, 256), dtype=torch.bfloat16),
                owner=bad_owner,
                local_experts=4,
                global_experts=16,
                expected_tail=(256, 256),
                name="gate_up_proj",
            )

    # Verify moe_complete._init wires BF16 3D loader automatically when qwen38_fp8_w8a8=False.
    def _fake_orig_init(self, vllm_config, prefix=""):
        del vllm_config, prefix
        self.shared_expert = object()
        self.replicate_shared_expert = False
        self.is_fused_shared_expert_enabled = False
        re_mod = _MockBf16RoutedExperts(
            owner=2, local_experts=128, global_experts=512, hidden_size=256, intermediate_size=128
        )
        self.experts = SimpleNamespace(routed_experts=re_mod)

    monkeypatch.setattr(vllm_moe, "_ORIGINAL_INIT", _fake_orig_init)
    monkeypatch.setitem(
        sys.modules,
        "vllm.distributed",
        SimpleNamespace(get_ep_group=lambda: SimpleNamespace(world_size=4, rank_in_group=2)),
    )
    cfg = SimpleNamespace(
        additional_config={"qwen38_fp8_w8a8": False},
        parallel_config=SimpleNamespace(
            tensor_parallel_size=4,
            enable_expert_parallel=True,
            data_parallel_size=1,
            use_sequence_parallel_moe=False,
            enable_eplb=False,
            enable_dbo=False,
            expert_placement_strategy="linear",
        ),
        model_config=SimpleNamespace(
            dtype=torch.bfloat16,
            hf_text_config=SimpleNamespace(
                hidden_size=2560,
                num_experts=512,
                num_experts_per_tok=10,
                moe_intermediate_size=640,
                shared_expert_intermediate_size=640,
                norm_topk_prob=True,
                hidden_act="silu",
            ),
        ),
        quant_config=None,
        kernel_config=SimpleNamespace(moe_backend="auto"),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=2048),
        compilation_config=SimpleNamespace(max_cudagraph_capture_size=128),
    )
    block = SimpleNamespace()
    vllm_moe._init(block, cfg, reduce_results=True)
    assert block._qwen38_fp8_w8a8 is False
    assert getattr(block.experts.routed_experts, "_qwen38_bf16_3d_loader_installed", False) is True
    assert block.experts.routed_experts._qwen38_bf16_owner == 2
    assert block.experts.routed_experts._qwen38_bf16_local_experts == 128


# ===========================================================================
# 3. VeRL ActorRolloutRefWorker Context Scoping & EP=1->EP4 3D Slice (CPU)
# ===========================================================================


def test_update_weights_scoping_and_ep1_to_ep4_export_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from invariant_kernel.integrations.veomni import _common as veomni_common
    from invariant_kernel.integrations.veomni._common import (
        ColocatedRolloutEpConfig,
        _COLOCATED_ROLLOUT_EP_ATTR,
        _patch_verl_colocated_rollout_ep_context,
        install_veomni_invariant_engine,
    )
    from invariant_kernel.integrations.veomni.qwen3_8 import _QWEN38_SPEC

    # Install synthetic verl/veomni modules if running in bare-CPU env; otherwise patch in place.
    orig_engine_workers = sys.modules.get("verl.workers.engine_workers")
    seen_plans: list[ColocatedRolloutEpConfig | None] = []

    class _FakeActorRolloutRefWorker:
        def __init__(self, base: SimpleNamespace, *, raise_error: bool = False) -> None:
            self.config = base.config
            self.actor = base.actor
            self.rollout = base.rollout
            self._raise_error = raise_error

        async def update_weights(self, global_steps=None, mode="auto"):
            del global_steps, mode
            seen_plans.append(getattr(self.actor.engine, _COLOCATED_ROLLOUT_EP_ATTR, None))
            if self._raise_error:
                raise RuntimeError("boom")
            return "ok"

    fake_ew_mod = ModuleType("verl.workers.engine_workers")
    fake_ew_mod.ActorRolloutRefWorker = _FakeActorRolloutRefWorker
    monkeypatch.setitem(sys.modules, "verl.workers.engine_workers", fake_ew_mod)
    _patch_verl_colocated_rollout_ep_context()
    assert getattr(_FakeActorRolloutRefWorker.update_weights, "_veomni_colocated_ep_refit_patched")

    # 1. Naive colocated Qwen3.8 scopes the plan and cleans it up afterwards.
    worker_ok = _FakeActorRolloutRefWorker(
        _make_worker(rollout_tp=4, rollout_ep=4, rollout_rank=3)
    )
    res = asyncio.run(worker_ok.update_weights(global_steps=1, mode="auto"))
    assert res == "ok"
    assert seen_plans[-1] == ColocatedRolloutEpConfig(
        rollout_ep_size=4,
        rollout_ep_rank=3,
        bucket_size_bytes=4096 << 20,
        use_shm=False,
    )
    assert not hasattr(worker_ok.actor.engine, _COLOCATED_ROLLOUT_EP_ATTR)

    # 2. Exception still cleans up the scoped attribute.
    worker_err = _FakeActorRolloutRefWorker(
        _make_worker(rollout_tp=4, rollout_ep=4, rollout_rank=1),
        raise_error=True,
    )
    with pytest.raises(RuntimeError, match="boom"):
        asyncio.run(worker_err.update_weights())
    assert not hasattr(worker_err.actor.engine, _COLOCATED_ROLLOUT_EP_ATTR)

    # 3. Disaggregated mode="nccl" leaves attribute unset.
    worker_nccl = _FakeActorRolloutRefWorker(
        _make_worker(rollout_tp=4, rollout_ep=4, rollout_rank=1)
    )
    asyncio.run(worker_nccl.update_weights(global_steps=1, mode="nccl"))
    assert seen_plans[-1] is None

    if orig_engine_workers is not None:
        monkeypatch.setitem(sys.modules, "verl.workers.engine_workers", orig_engine_workers)

    # 4. EP=1 -> rollout EP=4 export slices local 3D tensor directly & honors use_shm bucket cap.
    class _MiniModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(model_type="qwen4_exp")
            self._qwen38_veomni_invariant_installed = True
            self._qwen38_veomni_operator_census = {"fp32_A_log": 1}
            self._a_log = nn.Parameter(torch.full((4,), 0.5, dtype=torch.float32))
            w13 = torch.arange(16 * 16 * 8, dtype=torch.float32).view(16, 16, 8)
            w2 = torch.arange(16 * 8 * 8, dtype=torch.float32).view(16, 8, 8) + 1000.0
            self._w13 = nn.Parameter(w13)
            self._w2 = nn.Parameter(w2)
            self._ple = nn.Parameter(torch.zeros((4, 4), dtype=torch.bfloat16), requires_grad=False)

        def named_parameters(self, prefix: str = "", recurse: bool = True, remove_duplicate: bool = True):
            del prefix, recurse, remove_duplicate
            yield "model.language_model.layers.0.linear_attn.A_log", self._a_log
            yield "model.language_model.layers.0.mlp.experts.gate_up_proj", self._w13
            yield "model.language_model.layers.0.mlp.experts.down_proj", self._w2
            yield "model.language_model.layers.0.ple.ngram.weight", self._ple

    class _FakeVeOmniEngine:
        def _build_model_optimizer(self):
            raise NotImplementedError

        def get_per_tensor_param(self, *args, **kwargs):
            raise NotImplementedError

    def _default_handler(name, tensor, expert_id_base=0):
        if "gate_up_proj" in name:
            g, u = tensor.chunk(2, dim=1)
            for i in range(tensor.size(0)):
                eid = expert_id_base + i
                yield name.replace("mlp.experts.", f"mlp.experts.{eid}.").replace("gate_up_proj", "gate_proj") + ".weight", g[i]
                yield name.replace("mlp.experts.", f"mlp.experts.{eid}.").replace("gate_up_proj", "up_proj") + ".weight", u[i]
        else:
            for i in range(tensor.size(0)):
                eid = expert_id_base + i
                yield name.replace("mlp.experts.", f"mlp.experts.{eid}.") + ".weight", tensor[i]

    fake_ti = ModuleType("verl.workers.engine.veomni.transformer_impl")
    fake_ti.VeOmniEngine = _FakeVeOmniEngine
    fake_ti.parallel_state = SimpleNamespace(
        get_parallel_state=lambda: SimpleNamespace(ep_enabled=False, ep_size=1, ep_rank=0, ep_group=None)
    )
    fake_ti.get_device_id = lambda: torch.device("cpu")

    fake_utils = ModuleType("verl.workers.engine.veomni.utils")
    fake_utils.get_moe_param_handler = lambda _mt, _ep: _default_handler

    fake_veomni_pkg = ModuleType("verl.workers.engine.veomni")
    fake_veomni_pkg.transformer_impl = fake_ti
    fake_veomni_pkg.utils = fake_utils
    fake_engine_pkg = ModuleType("verl.workers.engine")
    fake_engine_pkg.veomni = fake_veomni_pkg
    fake_workers_pkg = ModuleType("verl.workers")
    fake_workers_pkg.engine = fake_engine_pkg
    fake_workers_pkg.engine_workers = fake_ew_mod
    fake_verl_pkg = ModuleType("verl")
    fake_verl_pkg.workers = fake_workers_pkg

    fake_veomni_args = ModuleType("veomni.arguments")
    fake_veomni_args.MixedPrecisionConfig = object
    fake_veomni_tp = ModuleType("veomni.distributed.torch_parallelize")
    fake_veomni_tp.build_parallelize_model = lambda *a, **kw: None
    fake_veomni_dist = ModuleType("veomni.distributed")
    fake_veomni_dist.torch_parallelize = fake_veomni_tp
    fake_veomni_auto = ModuleType("veomni.models.auto")
    fake_veomni_auto.build_foundation_model = lambda *a, **kw: None
    fake_veomni_models = ModuleType("veomni.models")
    fake_veomni_models.auto = fake_veomni_auto
    fake_veomni_root = ModuleType("veomni")
    fake_veomni_root.arguments = fake_veomni_args
    fake_veomni_root.distributed = fake_veomni_dist
    fake_veomni_root.models = fake_veomni_models

    monkeypatch.setattr(veomni_common, "install_veomni_verl_compat", lambda: {})
    monkeypatch.setitem(sys.modules, "verl", fake_verl_pkg)
    monkeypatch.setitem(sys.modules, "verl.workers", fake_workers_pkg)
    monkeypatch.setitem(sys.modules, "verl.workers.engine", fake_engine_pkg)
    monkeypatch.setitem(sys.modules, "verl.workers.engine.veomni", fake_veomni_pkg)
    monkeypatch.setitem(sys.modules, "verl.workers.engine.veomni.transformer_impl", fake_ti)
    monkeypatch.setitem(sys.modules, "verl.workers.engine.veomni.utils", fake_utils)
    monkeypatch.setitem(sys.modules, "verl.workers.engine_workers", fake_ew_mod)
    monkeypatch.setitem(sys.modules, "veomni", fake_veomni_root)
    monkeypatch.setitem(sys.modules, "veomni.arguments", fake_veomni_args)
    monkeypatch.setitem(sys.modules, "veomni.distributed", fake_veomni_dist)
    monkeypatch.setitem(sys.modules, "veomni.distributed.torch_parallelize", fake_veomni_tp)
    monkeypatch.setitem(sys.modules, "veomni.models", fake_veomni_models)
    monkeypatch.setitem(sys.modules, "veomni.models.auto", fake_veomni_auto)

    install_veomni_invariant_engine(_QWEN38_SPEC)
    mod = _MiniModel()
    eng = SimpleNamespace(module=mod, engine_config=SimpleNamespace(forward_only=False))

    # Colocated EP1 -> EP4 rank 2 exports 3D [4, 16, 8] & [4, 8, 8] (experts 8..11) + FP32 A_log.
    plan_ep4 = ColocatedRolloutEpConfig(rollout_ep_size=4, rollout_ep_rank=2)
    gen, meta = _FakeVeOmniEngine.get_per_tensor_param(eng, colocated_rollout_ep=plan_ep4)
    assert meta is None
    exported = dict(gen)
    assert set(exported.keys()) == {
        "model.language_model.layers.0.linear_attn.A_log",
        "model.language_model.layers.0.mlp.experts.gate_up_proj",
        "model.language_model.layers.0.mlp.experts.down_proj",
    }
    assert exported["model.language_model.layers.0.linear_attn.A_log"].dtype is torch.float32
    w13_out = exported["model.language_model.layers.0.mlp.experts.gate_up_proj"]
    w2_out = exported["model.language_model.layers.0.mlp.experts.down_proj"]
    assert w13_out.shape == (4, 16, 8) and w13_out.dtype is torch.bfloat16
    assert w2_out.shape == (4, 8, 8) and w2_out.dtype is torch.bfloat16
    assert torch.equal(w13_out, mod._w13.detach().to(torch.bfloat16)[8:12])
    assert torch.equal(w2_out, mod._w2.detach().to(torch.bfloat16)[8:12])

    # Tiny use_shm bucket falls back cleanly to legacy 2D per-expert export.
    plan_tiny_shm = ColocatedRolloutEpConfig(
        rollout_ep_size=4, rollout_ep_rank=2, bucket_size_bytes=64, use_shm=True
    )
    gen_fb, _ = _FakeVeOmniEngine.get_per_tensor_param(eng, colocated_rollout_ep=plan_tiny_shm)
    exported_fb = dict(gen_fb)
    assert "model.language_model.layers.0.mlp.experts.0.gate_proj.weight" in exported_fb
    assert "model.language_model.layers.0.mlp.experts.gate_up_proj" not in exported_fb

    # 5. EP=8 -> rollout EP=4 routes through gather_colocated_ep_expert_tensor (zero broadcast).
    gather_calls: list[tuple[int, int, int, tuple[int, ...]]] = []

    def _spy_gather(
        local_tensor: torch.Tensor,
        *,
        actor_ep_size: int,
        actor_ep_rank: int,
        ep_group: Any,
        rollout_ep_size: int,
        group_owners: tuple[int, ...],
    ) -> torch.Tensor:
        del ep_group
        gather_calls.append((actor_ep_size, actor_ep_rank, rollout_ep_size, group_owners))
        k = actor_ep_size // rollout_ep_size
        return torch.cat([local_tensor] * k, dim=0)

    def _forbid_broadcast(*args, **kwargs):
        raise AssertionError("broadcast must not run when colocated EP P2P is active")

    fake_ti.parallel_state = SimpleNamespace(
        get_parallel_state=lambda: SimpleNamespace(
            ep_enabled=True,
            ep_size=8,
            ep_rank=7,
            ep_group=SimpleNamespace(_test_global_ranks=(0, 1, 2, 3, 4, 5, 6, 7)),
        )
    )
    monkeypatch.setattr(veomni_common, "gather_colocated_ep_expert_tensor", _spy_gather)
    monkeypatch.setattr(torch.distributed, "broadcast", _forbid_broadcast)

    plan_ep8_to_4 = ColocatedRolloutEpConfig(rollout_ep_size=4, rollout_ep_rank=3)
    setattr(eng, _COLOCATED_ROLLOUT_EP_ATTR, plan_ep8_to_4)
    gen_ep8, _ = _FakeVeOmniEngine.get_per_tensor_param(eng)
    exported_ep8 = dict(gen_ep8)
    assert len(gather_calls) == 2
    assert all(c == (8, 7, 4, (0, 1, 2, 3, 0, 1, 2, 3)) for c in gather_calls)
    assert set(exported_ep8.keys()) == {
        "model.language_model.layers.0.linear_attn.A_log",
        "model.language_model.layers.0.mlp.experts.gate_up_proj",
        "model.language_model.layers.0.mlp.experts.down_proj",
    }
    assert exported_ep8["model.language_model.layers.0.mlp.experts.gate_up_proj"].shape == (32, 16, 8)
    assert exported_ep8["model.language_model.layers.0.mlp.experts.down_proj"].shape == (32, 8, 8)


# ===========================================================================
# 4. Multi-Process Gloo Distributed Refit 0-ULP Parity (CPU, 8 ranks)
# ===========================================================================


def _gloo_refit_worker(rank: int, world_size: int, store_path: str) -> None:
    from invariant_kernel.integrations.veomni._common import (
        _resolve_colocated_ep_group_owners,
        gather_colocated_ep_expert_tensor,
    )
    from invariant_kernel.integrations.vllm.qwen3_8.fp8 import (
        convert_qwen38_routed_experts_to_fp8,
    )
    from invariant_kernel.integrations.vllm.qwen3_8.moe_complete import (
        install_qwen38_bf16_3d_routed_experts_loader,
    )

    store = dist.FileStore(store_path, world_size)
    dist.init_process_group("gloo", store=store, rank=rank, world_size=world_size)
    try:
        global_e = 16
        hidden_size, inter_size = 256, 128

        # Identical deterministic global weights across all ranks.
        gen = torch.Generator(device="cpu").manual_seed(2026)
        w13_global_fp32 = torch.randn((global_e, 2 * inter_size, hidden_size), generator=gen) * 0.25
        w2_global_fp32 = torch.randn((global_e, hidden_size, inter_size), generator=gen) * 0.25

        for actor_ep, rollout_ep in ((8, 4), (4, 4), (2, 4), (8, 8)):
            ep_group = None
            for base in range(0, world_size, actor_ep):
                grp = dist.new_group(ranks=list(range(base, base + actor_ep)))
                if base <= rank < base + actor_ep:
                    ep_group = grp
            assert ep_group is not None
            ep_rank = rank % actor_ep
            rollout_rank = rank % rollout_ep

            e_actor = global_e // actor_ep
            e_rollout = global_e // rollout_ep

            w13_shard = w13_global_fp32[ep_rank * e_actor : (ep_rank + 1) * e_actor].to(
                torch.bfloat16
            )
            w2_shard = w2_global_fp32[ep_rank * e_actor : (ep_rank + 1) * e_actor].to(
                torch.bfloat16
            )

            owners = _resolve_colocated_ep_group_owners(
                ep_group,
                actor_ep_size=actor_ep,
                actor_ep_rank=ep_rank,
                rollout_ep_size=rollout_ep,
                rollout_ep_rank=rollout_rank,
            )
            assert owners is not None

            # --- Path A: New colocated filtered 3D P2P refit ---
            w13_local_3d = gather_colocated_ep_expert_tensor(
                w13_shard,
                actor_ep_size=actor_ep,
                actor_ep_rank=ep_rank,
                ep_group=ep_group,
                rollout_ep_size=rollout_ep,
                group_owners=owners,
            )
            w2_local_3d = gather_colocated_ep_expert_tensor(
                w2_shard,
                actor_ep_size=actor_ep,
                actor_ep_rank=ep_rank,
                ep_group=ep_group,
                rollout_ep_size=rollout_ep,
                group_owners=owners,
            )
            assert tuple(w13_local_3d.shape) == (e_rollout, 2 * inter_size, hidden_size)
            assert tuple(w2_local_3d.shape) == (e_rollout, hidden_size, inter_size)

            # --- Path B: Legacy all-EP broadcast -> per-expert 2D slicing ---
            legacy_items: list[tuple[str, torch.Tensor]] = []
            for src_ep in range(actor_ep):
                b13 = w13_shard if src_ep == ep_rank else torch.empty_like(w13_shard)
                b2 = w2_shard if src_ep == ep_rank else torch.empty_like(w2_shard)
                dist.broadcast(b13, group_src=src_ep, group=ep_group)
                dist.broadcast(b2, group_src=src_ep, group=ep_group)
                legacy_items.extend(
                    _legacy_split_to_2d_items(b13, b2, expert_id_base=src_ep * e_actor)
                )

            # Verify 0-ULP bitwise parity on BF16 RoutedExperts.
            bf16_new = _MockBf16RoutedExperts(
                owner=rollout_rank,
                local_experts=e_rollout,
                global_experts=global_e,
                hidden_size=hidden_size,
                intermediate_size=inter_size,
            )
            install_qwen38_bf16_3d_routed_experts_loader(
                bf16_new, owner=rollout_rank, local_experts=e_rollout, global_experts=global_e
            )
            list(bf16_new.load_weights([("gate_up_proj", w13_local_3d), ("down_proj", w2_local_3d)]))

            bf16_leg = _MockBf16RoutedExperts(
                owner=rollout_rank,
                local_experts=e_rollout,
                global_experts=global_e,
                hidden_size=hidden_size,
                intermediate_size=inter_size,
            )
            list(bf16_leg.load_weights(legacy_items))

            assert torch.equal(
                bf16_new.w13_weight.view(torch.int16), bf16_leg.w13_weight.view(torch.int16)
            )
            assert torch.equal(
                bf16_new.w2_weight.view(torch.int16), bf16_leg.w2_weight.view(torch.int16)
            )

            # Verify 0-ULP bitwise parity on FP8 RoutedExperts.
            fp8_new = _MockBf16RoutedExperts(
                owner=rollout_rank,
                local_experts=e_rollout,
                global_experts=global_e,
                hidden_size=hidden_size,
                intermediate_size=inter_size,
            )
            convert_qwen38_routed_experts_to_fp8(
                fp8_new,
                owner=rollout_rank,
                local_experts=e_rollout,
                global_experts=global_e,
                hidden_size=hidden_size,
                intermediate_size=inter_size,
                use_ue8m0=True,
            )
            list(fp8_new.load_weights([("gate_up_proj", w13_local_3d), ("down_proj", w2_local_3d)]))

            fp8_leg = _MockBf16RoutedExperts(
                owner=rollout_rank,
                local_experts=e_rollout,
                global_experts=global_e,
                hidden_size=hidden_size,
                intermediate_size=inter_size,
            )
            convert_qwen38_routed_experts_to_fp8(
                fp8_leg,
                owner=rollout_rank,
                local_experts=e_rollout,
                global_experts=global_e,
                hidden_size=hidden_size,
                intermediate_size=inter_size,
                use_ue8m0=True,
            )
            list(fp8_leg.load_weights(legacy_items))

            assert torch.equal(
                fp8_new._w13_fp8.view(torch.uint8), fp8_leg._w13_fp8.view(torch.uint8)
            )
            assert torch.equal(fp8_new._w13_scale, fp8_leg._w13_scale)
            assert torch.equal(
                fp8_new._w2_fp8.view(torch.uint8), fp8_leg._w2_fp8.view(torch.uint8)
            )
            assert torch.equal(fp8_new._w2_scale, fp8_leg._w2_scale)

            # Verify byte volume reduction: 3D filtered exports 1/rollout_ep of global MoE bytes.
            new_bytes = w13_local_3d.nbytes + w2_local_3d.nbytes
            leg_bytes = sum(t.nbytes for _, t in legacy_items)
            assert leg_bytes == rollout_ep * new_bytes
            dist.barrier()
    finally:
        dist.destroy_process_group()


def test_distributed_gloo_colocated_ep_refit_0ulp_cpu() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        store_path = str(Path(tmpdir) / "gloo_ep_refit_store")
        mp.spawn(_gloo_refit_worker, args=(8, store_path), nprocs=8, join=True)


# ===========================================================================
# 5. Multi-GPU SM100 NCCL 0-ULP Parity & Unaligned Bucket Guard (GPU / full)
# ===========================================================================


def _nccl_sm100_refit_worker(rank: int, world_size: int, store_path: str, rollout_ep: int) -> None:
    from invariant_kernel.integrations.veomni._common import (
        _resolve_colocated_ep_group_owners,
        gather_colocated_ep_expert_tensor,
    )
    from invariant_kernel.integrations.vllm.qwen3_8.fp8 import (
        convert_qwen38_routed_experts_to_fp8,
    )
    from invariant_kernel.integrations.vllm.qwen3_8.moe_complete import (
        install_qwen38_bf16_3d_routed_experts_loader,
    )

    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    store = dist.FileStore(store_path, world_size)
    dist.init_process_group("nccl", store=store, rank=rank, world_size=world_size)
    try:
        ep_group = dist.new_group(ranks=list(range(world_size)))
        actor_ep = world_size
        ep_rank = rank
        rollout_rank = rank % rollout_ep

        # Real Qwen3.8 hidden/intermediate geometry (2560, 640) with 32 global experts for fast GPU check.
        global_e = 32
        e_actor = global_e // actor_ep
        e_rollout = global_e // rollout_ep
        hidden_size, inter_size = 2560, 640

        gen = torch.Generator(device="cpu").manual_seed(3804)
        w13_global = (
            torch.randn((global_e, 2 * inter_size, hidden_size), generator=gen, dtype=torch.bfloat16)
            * 0.25
        )
        w2_global = (
            torch.randn((global_e, hidden_size, inter_size), generator=gen, dtype=torch.bfloat16)
            * 0.25
        )
        w13_shard = w13_global[ep_rank * e_actor : (ep_rank + 1) * e_actor].to(device).contiguous()
        w2_shard = w2_global[ep_rank * e_actor : (ep_rank + 1) * e_actor].to(device).contiguous()

        owners = _resolve_colocated_ep_group_owners(
            ep_group,
            actor_ep_size=actor_ep,
            actor_ep_rank=ep_rank,
            rollout_ep_size=rollout_ep,
            rollout_ep_rank=rollout_rank,
        )
        assert owners is not None

        w13_local_3d = gather_colocated_ep_expert_tensor(
            w13_shard,
            actor_ep_size=actor_ep,
            actor_ep_rank=ep_rank,
            ep_group=ep_group,
            rollout_ep_size=rollout_ep,
            group_owners=owners,
        )
        w2_local_3d = gather_colocated_ep_expert_tensor(
            w2_shard,
            actor_ep_size=actor_ep,
            actor_ep_rank=ep_rank,
            ep_group=ep_group,
            rollout_ep_size=rollout_ep,
            group_owners=owners,
        )

        # Simulate BucketedWeightSender 2-byte unaligned IPC view to test 32-byte alignment guard.
        raw_buf = torch.empty(w13_local_3d.nbytes + 64, dtype=torch.uint8, device=device)
        unaligned_w13 = (
            raw_buf[2 : 2 + w13_local_3d.nbytes].view(torch.bfloat16).view(w13_local_3d.shape)
        )
        unaligned_w13.copy_(w13_local_3d)
        assert (unaligned_w13.data_ptr() & 31) == 2

        legacy_items: list[tuple[str, torch.Tensor]] = []
        for src_ep in range(actor_ep):
            b13 = w13_shard if src_ep == ep_rank else torch.empty_like(w13_shard)
            b2 = w2_shard if src_ep == ep_rank else torch.empty_like(w2_shard)
            dist.broadcast(b13, group_src=src_ep, group=ep_group)
            dist.broadcast(b2, group_src=src_ep, group=ep_group)
            legacy_items.extend(
                _legacy_split_to_2d_items(b13, b2, expert_id_base=src_ep * e_actor)
            )

        # BF16 0-ULP check on GPU.
        bf16_new = _MockBf16RoutedExperts(
            owner=rollout_rank,
            local_experts=e_rollout,
            global_experts=global_e,
            hidden_size=hidden_size,
            intermediate_size=inter_size,
            device=device,
        )
        install_qwen38_bf16_3d_routed_experts_loader(
            bf16_new, owner=rollout_rank, local_experts=e_rollout, global_experts=global_e
        )
        list(bf16_new.load_weights([("gate_up_proj", unaligned_w13), ("down_proj", w2_local_3d)]))

        bf16_leg = _MockBf16RoutedExperts(
            owner=rollout_rank,
            local_experts=e_rollout,
            global_experts=global_e,
            hidden_size=hidden_size,
            intermediate_size=inter_size,
            device=device,
        )
        list(bf16_leg.load_weights(legacy_items))
        assert torch.equal(
            bf16_new.w13_weight.view(torch.int16), bf16_leg.w13_weight.view(torch.int16)
        )
        assert torch.equal(
            bf16_new.w2_weight.view(torch.int16), bf16_leg.w2_weight.view(torch.int16)
        )

        # FP8 SM100 packed INT32 UE8M0 0-ULP check (both aligned and 2-byte unaligned views).
        fp8_new = _MockBf16RoutedExperts(
            owner=rollout_rank,
            local_experts=e_rollout,
            global_experts=global_e,
            hidden_size=hidden_size,
            intermediate_size=inter_size,
            device=device,
        )
        convert_qwen38_routed_experts_to_fp8(
            fp8_new,
            owner=rollout_rank,
            local_experts=e_rollout,
            global_experts=global_e,
            hidden_size=hidden_size,
            intermediate_size=inter_size,
            use_ue8m0=True,
            device=device,
        )
        assert fp8_new._w13_scale.dtype is torch.int32
        list(fp8_new.load_weights([("gate_up_proj", unaligned_w13), ("down_proj", w2_local_3d)]))

        fp8_leg = _MockBf16RoutedExperts(
            owner=rollout_rank,
            local_experts=e_rollout,
            global_experts=global_e,
            hidden_size=hidden_size,
            intermediate_size=inter_size,
            device=device,
        )
        convert_qwen38_routed_experts_to_fp8(
            fp8_leg,
            owner=rollout_rank,
            local_experts=e_rollout,
            global_experts=global_e,
            hidden_size=hidden_size,
            intermediate_size=inter_size,
            use_ue8m0=True,
            device=device,
        )
        list(fp8_leg.load_weights(legacy_items))

        assert torch.equal(fp8_new._w13_fp8.view(torch.uint8), fp8_leg._w13_fp8.view(torch.uint8))
        assert torch.equal(fp8_new._w13_scale, fp8_leg._w13_scale)
        assert torch.equal(fp8_new._w2_fp8.view(torch.uint8), fp8_leg._w2_fp8.view(torch.uint8))
        assert torch.equal(fp8_new._w2_scale, fp8_leg._w2_scale)
        torch.cuda.synchronize(device)
        dist.barrier()
    finally:
        dist.destroy_process_group()


def test_resolve_colocated_ep_group_owners_fails_closed_when_dist_initialized(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from invariant_kernel.integrations.veomni._common import _resolve_colocated_ep_group_owners

    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(
        dist,
        "get_process_group_ranks",
        lambda grp: (_ for _ in ()).throw(RuntimeError("cannot inspect group")),
    )
    assert (
        _resolve_colocated_ep_group_owners(
            object(),
            actor_ep_size=8,
            actor_ep_rank=1,
            rollout_ep_size=4,
            rollout_ep_rank=1,
        )
        is None
    )

    monkeypatch.setattr(dist, "get_process_group_ranks", lambda grp: [0, 1])
    assert (
        _resolve_colocated_ep_group_owners(
            object(),
            actor_ep_size=8,
            actor_ep_rank=1,
            rollout_ep_size=4,
            rollout_ep_rank=1,
        )
        is None
    )


@pytest.mark.full
@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.gate1
@pytest.mark.parametrize(("world_size", "rollout_ep"), [(4, 2), (8, 4)])
def test_distributed_nccl_colocated_ep_refit_0ulp_sm100(
    world_size: int, rollout_ep: int
) -> None:
    from invariant_kernel.kernels.common.arch import is_sm100

    if not torch.cuda.is_available() or torch.cuda.device_count() < world_size:
        pytest.skip(f"Requires {world_size}x SM100 GPUs")
    if not is_sm100(torch.device("cuda:0")):
        pytest.skip("Requires SM100/B200")

    with tempfile.TemporaryDirectory() as tmpdir:
        store_path = str(Path(tmpdir) / f"nccl_ep_refit_{world_size}_{rollout_ep}")
        mp.spawn(
            _nccl_sm100_refit_worker,
            args=(world_size, store_path, rollout_ep),
            nprocs=world_size,
            join=True,
        )
