# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""Distributed EP / SymmP2P symmetry & unanimity contract tests (Defense #3).

Pure-CPU mock and multi-rank Gloo tests verifying:
  1. ``M_local == 0`` symmetry (wave plans, empty send-slot inversion, and
     Qwen3.8 EP module forward/backward + selective ``autograd.grad``).
  2. Non-QuACK backward fallback ``_build_send_slots_from_inv_perm`` preserves
     index ``0`` across all-``-1`` and sparse invalid routes.
  3. Collective unanimity (``all_reduce(MIN)``) in ``SymmP2PPool.ensure_capacity``
     and ``ep_hier_all2all.get_or_init_hier_context`` when a single rank or
     single node fails initialization (zero 1-rank NCCL fallback deadlock).
  4. Separate ``ws.cold_fwd_bwdmeta_synced`` tracking ensures ``cold_sync``
     fires at most once across a 48-layer step-1 forward phase while keeping
     ``ws.cold_bwd_synced`` independent for backward.
  5. Deferred shared-expert stream launch joins ``sh_stream`` on exception both
     inside ``_launch_deferred_shared_leaves`` and in single-shot EP forward.
"""

from __future__ import annotations

import contextlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F

from invariant_kernel.kernels.common import dist_p2p
from invariant_kernel.kernels.common.moe import (
    ep_all2all as _ep_all2all,
    ep_hier_all2all as _ep_hier,
)


# ---------------------------------------------------------------------------
# 1. Non-QuACK send_slots_fb sentinel inversion (index 0 preserved!)
# ---------------------------------------------------------------------------


def test_non_quack_send_slots_fb_preserves_index0_and_handles_invalid_routes_cpu() -> None:
    """``_build_send_slots_from_inv_perm`` must never clobber slot 0 on ``-1`` entries."""
    # Empty (M_local == 0 -> num_slots == 0)
    empty_inv = torch.empty((0,), dtype=torch.int32)
    res_empty = _ep_all2all._build_send_slots_from_inv_perm(empty_inv, 0)
    assert res_empty.shape == (1,) and int(res_empty[0].item()) == 0

    # All-(-1) routes: no OOB, clean zeros
    all_neg1 = torch.full((10,), -1, dtype=torch.int32)
    res_all_neg1 = _ep_all2all._build_send_slots_from_inv_perm(all_neg1, 10)
    assert res_all_neg1.shape == (10,)
    assert torch.equal(res_all_neg1, torch.zeros((10,), dtype=torch.int32))

    # Slot 0 is invalid (-1), slot 3 maps to packed position 0, trailing slots are -1!
    # The old scatter_(..., where(valid, inv, 0), ...) clobbered index 0 with 0.
    sparse_inv = torch.tensor([-1, -1, 1, 0, -1, 2, -1], dtype=torch.int32)
    res_sparse = _ep_all2all._build_send_slots_from_inv_perm(sparse_inv, 7)
    assert int(res_sparse[0].item()) == 3, f"index 0 clobbered: got {res_sparse.tolist()}"
    assert int(res_sparse[1].item()) == 2
    assert int(res_sparse[2].item()) == 5

    # Slot 5 maps to packed position 0, slot 6 is -1 (later -1 must not clobber slot 0).
    late_neg1 = torch.tensor([1, 2, 3, -1, 4, 0, -1], dtype=torch.int32)
    res_late = _ep_all2all._build_send_slots_from_inv_perm(late_neg1, 7)
    assert int(res_late[0].item()) == 5
    assert [int(res_late[i].item()) for i in range(5)] == [5, 0, 1, 2, 4]

    # Stress across dense, sparse, and all-invalid random permutations
    g = torch.Generator(device="cpu").manual_seed(20261126)
    for pad_frac in (0.0, 0.25, 0.5, 0.9, 1.0):
        for n in (1, 8, 37, 128):
            valid_mask = torch.rand((n,), generator=g) >= pad_frac
            n_valid = int(valid_mask.sum().item())
            perm = torch.randperm(n_valid, generator=g, dtype=torch.int32)
            inv = torch.full((n,), -1, dtype=torch.int32)
            inv[valid_mask] = perm
            send_slots = _ep_all2all._build_send_slots_from_inv_perm(inv, n)
            assert send_slots.shape == (n,)
            for s in range(n):
                p = int(inv[s].item())
                if p >= 0:
                    assert int(send_slots[p].item()) == s


# ---------------------------------------------------------------------------
# 2. M_local == 0 symmetry + selective autograd.grad & nn.Parameter preservation
# ---------------------------------------------------------------------------


def test_m_local_zero_and_selective_autograd_preserves_parameters_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify M_local == 0 symmetry, selective autograd.grad, and nn.Parameter in saved_tensors_hooks."""
    from invariant_kernel.integrations.transformers.qwen3_8 import modeling as q38_moe

    # Wave plan symmetry with M_local == 0 on subsets or all ranks
    for m_per_rank in ((0, 0), (0, 1025), (0, 0, 0, 4096), (0, 0, 0, 0)):
        ep_size = len(m_per_rank)
        plans = [_ep_all2all._stream_wave_plan(m_per_rank, r, top_k=10) for r in range(ep_size)]
        assert len({len(p) for p in plans}) == 1
        for w in range(len(plans[0])):
            assert len({plans[r][w][2] for r in range(ep_size)}) == 1

    # Qwen3.8 EP block with selective autograd.grad and saved_tensors_hooks nn.Parameter check
    class _MiniGate(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.top_k = 10
            self.norm_topk_prob = True
            self.weight = nn.Parameter(torch.randn((512, 2560), dtype=torch.bfloat16) * 0.01)

    class _MiniExperts(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate_up_proj = nn.Parameter(torch.zeros((256, 1280, 2560), dtype=torch.bfloat16))
            self.down_proj = nn.Parameter(torch.zeros((256, 2560, 640), dtype=torch.bfloat16))

        def forward(self, *args: Any, **kwargs: Any) -> torch.Tensor:
            raise AssertionError("must be patched")

    class _MiniShared(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate_proj = nn.Linear(2560, 640, bias=False, dtype=torch.bfloat16)
            self.up_proj = nn.Linear(2560, 640, bias=False, dtype=torch.bfloat16)
            self.down_proj = nn.Linear(640, 2560, bias=False, dtype=torch.bfloat16)

    class Qwen4ExpTextSparseMoeBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate = _MiniGate()
            self.experts = _MiniExperts()
            self.shared_expert = _MiniShared()
            self.shared_expert_gate = nn.Linear(2560, 1, bias=False, dtype=torch.bfloat16)

    block = Qwen4ExpTextSparseMoeBlock()
    q38_moe.install_qwen38_moe_hf_forward(
        block,
        max_tokens=1024,
        strict=False,
        ep_state_fn=lambda: (2, 0, object()),
    )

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
        return weights, ids.to(torch.int32), torch.zeros((ep_tree_leaves, m, 2560), dtype=torch.bfloat16)

    def _fake_ep_autograd(
        x_flat, w13_b, w2_b, topk_weights, topk_ids, *, ep_group, shared_leaves, ep_tree_leaves=4,
    ):
        del topk_ids, ep_group, ep_tree_leaves
        return (
            x_flat * (topk_weights.sum(dim=-1, keepdim=True).to(x_flat.dtype) + (w13_b[:, 0, 0].sum() + w2_b[:, 0, 0].sum()).to(x_flat.dtype) * 0.01)
            + shared_leaves.sum(dim=0).to(x_flat.dtype)
        ).to(torch.bfloat16)

    monkeypatch.setattr(q38_moe, "_qwen38_ep_route_and_shared", _fake_route_and_shared)
    monkeypatch.setattr(q38_moe, "_qwen38_ep_all2all_autograd", _fake_ep_autograd)

    # Verify saved_tensors_hooks sees real nn.Parameter instances for shared weights (not detached Tensors!)
    seen_param_ids: set[int] = set()

    def _pack(t: torch.Tensor) -> torch.Tensor:
        if isinstance(t, nn.Parameter):
            seen_param_ids.add(id(t))
        return t

    shared_params = (
        block.shared_expert.gate_proj.weight,
        block.shared_expert.up_proj.weight,
        block.shared_expert.down_proj.weight,
        block.shared_expert_gate.weight,
    )
    for m in (0, 3):
        seen_param_ids.clear()
        x = torch.randn((1, m, 2560), dtype=torch.bfloat16, requires_grad=True)
        with torch.autograd.graph.saved_tensors_hooks(_pack, lambda t: t):
            y = block(x)
        for p in shared_params:
            assert id(p) in seen_param_ids, "shared weight lost nn.Parameter subclass in save_for_backward"
        # Selective autograd.grad for ONLY shared gate weight
        (dg,) = torch.autograd.grad(y.sum(), [block.shared_expert.gate_proj.weight], retain_graph=True)
        assert dg.shape == block.shared_expert.gate_proj.weight.shape and torch.isfinite(dg).all()
        # Selective autograd.grad for ONLY routed expert weight
        (dw13,) = torch.autograd.grad(y.sum(), [block.experts.gate_up_proj])
        assert dw13.shape == block.experts.gate_up_proj.shape and torch.isfinite(dw13).all()


# ---------------------------------------------------------------------------
# 3. Collective unanimity in SymmP2PPool & ep_hier_all2all (Real Gloo multi-rank)
# ---------------------------------------------------------------------------


def _gloo_batched_unanimity_worker(rank: int, world_size: int, store_path: str, out_dir: str) -> None:
    """Run all SymmP2P (3 modes) and Hier-EP (2 modes) unanimity checks in one Gloo pool."""
    import traceback

    out_path = Path(out_dir)
    store = dist.FileStore(store_path, world_size)
    dist.init_process_group(backend="gloo", store=store, rank=rank, world_size=world_size)
    try:
        ep_group = dist.group.WORLD
        num_nodes, local_ep_size = 2, 2
        node_id = rank // local_ep_size
        local_rank = rank % local_ep_size
        intra_pgs = [dist.new_group([0, 1]), dist.new_group([2, 3])]
        rail_pgs = [dist.new_group([0, 2]), dist.new_group([1, 3])]
        intra_pg = intra_pgs[node_id]
        rail_pg = rail_pgs[local_rank]

        # ------------------------------------------------------------------
        # Phase 1: SymmP2PPool single-rank failure unanimity (3 modes, 2-rank groups)
        # ------------------------------------------------------------------
        orig_symm = dist_p2p._symm_mem
        orig_has = dist_p2p._HAS_SYMM_MEM
        orig_cuda_dev = torch.cuda.device
        orig_def_stream = torch.cuda.default_stream
        orig_cur_stream = torch.cuda.current_stream
        orig_capturing = torch.cuda.is_current_stream_capturing
        orig_tensor = torch.tensor
        dummy_stream = SimpleNamespace(synchronize=lambda: None)

        def _cpu_tensor(data, *args, **kwargs):
            if "device" in kwargs:
                kwargs = dict(kwargs, device="cpu")
            return orig_tensor(data, *args, **kwargs)

        try:
            torch.cuda.device = lambda *_a, **_kw: contextlib.nullcontext()  # type: ignore[assignment]
            torch.cuda.default_stream = lambda *_a, **_kw: dummy_stream  # type: ignore[assignment]
            torch.cuda.current_stream = lambda *_a, **_kw: dummy_stream  # type: ignore[assignment]
            torch.cuda.is_current_stream_capturing = lambda: False  # type: ignore[assignment]
            torch.tensor = _cpu_tensor  # type: ignore[assignment]
            dist_p2p._HAS_SYMM_MEM = True

            for mode in ("alloc_fail_rank1", "rdv_fail_rank1", "all_ok"):
                rdv_calls = [0]
                barrier_calls = [0]

                class _FakeHdl:
                    def __init__(self, bad_ptr: bool) -> None:
                        self.world_size = local_ep_size
                        self.rank = local_rank
                        self.buffer_ptrs = [
                            0 if (bad_ptr and r == local_rank) else (0x2000 + r * 0x100)
                            for r in range(local_ep_size)
                        ]
                        self._bufs = [torch.zeros((4096,), dtype=torch.uint8) for _ in range(local_ep_size)]

                    def get_buffer(self, r: int, shape, dtype, storage_offset: int = 0):
                        del storage_offset
                        return self._bufs[r][: shape[0]].view(dtype)

                    def barrier(self, channel: int = 0, timeout_ms: int = 0) -> None:
                        del channel, timeout_ms
                        barrier_calls[0] += 1

                def _fake_empty(shape, dtype=torch.uint8, device=None, _mode=mode):
                    del device
                    if _mode == "alloc_fail_rank1" and local_rank == 1:
                        raise RuntimeError("injected single-rank SymmMem alloc OOM")
                    return torch.zeros(shape, dtype=dtype)

                def _fake_rendezvous(_buf, _pg, _mode=mode):
                    rdv_calls[0] += 1
                    return _FakeHdl(bad_ptr=(_mode == "rdv_fail_rank1" and local_rank == 1))

                dist_p2p._symm_mem = SimpleNamespace(
                    get_backend=lambda _dev: "CUDA",
                    empty=_fake_empty,
                    rendezvous=_fake_rendezvous,
                )
                try:
                    pool = dist_p2p.SymmP2PPool(
                        intra_pg, f"gloo_{mode}_n{node_id}", torch.device("cuda", 0), local_ep_size, tag=mode
                    )
                    ok = pool.ensure_capacity(4096)
                    if mode == "alloc_fail_rank1":
                        assert ok is False, f"rank {rank} diverged on alloc failure"
                        assert pool.unsupported is True
                        assert rdv_calls[0] == 0, f"rank {rank} entered rendezvous despite peer alloc failure"
                        assert barrier_calls[0] == 0
                    elif mode == "rdv_fail_rank1":
                        assert ok is False, f"rank {rank} diverged on rendezvous failure"
                        assert pool.unsupported is True
                        assert rdv_calls[0] == 1
                        assert barrier_calls[0] == 0, f"rank {rank} entered barrier despite peer rdv failure"
                    else:
                        assert ok is True
                        assert pool.unsupported is False
                        assert rdv_calls[0] == 1
                        assert barrier_calls[0] == 1
                except BaseException:
                    (out_path / f"symm_p2p_rank{rank}_{mode}.err").write_text(
                        traceback.format_exc(), encoding="utf-8"
                    )
                dist.barrier()
        finally:
            dist_p2p._symm_mem = orig_symm
            dist_p2p._HAS_SYMM_MEM = orig_has
            torch.cuda.device = orig_cuda_dev  # type: ignore[assignment]
            torch.cuda.default_stream = orig_def_stream  # type: ignore[assignment]
            torch.cuda.current_stream = orig_cur_stream  # type: ignore[assignment]
            torch.cuda.is_current_stream_capturing = orig_capturing  # type: ignore[assignment]
            torch.tensor = orig_tensor  # type: ignore[assignment]

        # ------------------------------------------------------------------
        # Phase 2: Hier-EP single-node failure unanimity (2 modes, 4-rank WORLD)
        # ------------------------------------------------------------------
        orig_is_sm100 = _ep_hier.is_sm100
        orig_has_quack = _ep_hier._HAS_QUACK_SM100
        orig_get_ws = _ep_all2all._get_or_init_symm_workspace
        try:
            _ep_hier.is_sm100 = lambda _d: True
            _ep_hier._HAS_QUACK_SM100 = True

            for fail_node1 in (True, False):
                _ep_hier._clear_hier_context_cache()

                def _fake_get_ws(*_a, _fail=fail_node1, **_kw):
                    if _fail and node_id == 1:
                        return None
                    return SimpleNamespace(tag=f"ws_node{node_id}_lr{local_rank}")

                _ep_all2all._get_or_init_symm_workspace = _fake_get_ws  # type: ignore[assignment]
                try:
                    ctx = _ep_hier.get_or_init_hier_context(
                        ep_group,
                        torch.device("cuda", 0),
                        world_size,
                        rank,
                        hidden=2560,
                        explicit_groups=(num_nodes, local_ep_size, node_id, local_rank, intra_pg, rail_pg),
                    )
                    if fail_node1:
                        assert ctx is None, f"rank {rank} (node {node_id}) entered hier EP while node 1 failed!"
                    else:
                        assert ctx is not None and ctx.node_id == node_id and ctx.local_rank == local_rank
                except BaseException:
                    (out_path / f"hier_ep_rank{rank}_{int(fail_node1)}.err").write_text(
                        traceback.format_exc(), encoding="utf-8"
                    )
                dist.barrier()
        finally:
            _ep_hier.is_sm100 = orig_is_sm100
            _ep_hier._HAS_QUACK_SM100 = orig_has_quack
            _ep_all2all._get_or_init_symm_workspace = orig_get_ws  # type: ignore[assignment]
            _ep_hier._clear_hier_context_cache()

        if rank == 0:
            (out_path / "completed.ok").write_text("ok", encoding="utf-8")
    finally:
        dist.destroy_process_group()


@pytest.fixture(scope="module")
def _gloo_unanimity_results(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out_dir = tmp_path_factory.mktemp("gloo_unanimity_batch")
    store_path = str(out_dir / "batched_unanimity.store")
    mp.spawn(
        _gloo_batched_unanimity_worker,
        args=(4, store_path, str(out_dir)),
        nprocs=4,
        join=True,
    )
    assert (out_dir / "completed.ok").is_file(), "batched Gloo unanimity worker did not complete"
    return out_dir


def test_symm_p2p_init_single_rank_failure_unanimity_gloo_cpu(_gloo_unanimity_results: Path) -> None:
    """Single-rank SymmP2PPool init failure must unanimously fall back across all ranks."""
    errs = sorted(_gloo_unanimity_results.glob("symm_p2p_*.err"))
    assert not errs, "\n".join(f"=== {p.name} ===\n{p.read_text(encoding='utf-8')}" for p in errs)


def test_hier_ep_init_single_node_failure_unanimity_gloo_cpu(_gloo_unanimity_results: Path) -> None:
    """Single-node intra_ws failure must unanimously disable hier EP on all nodes."""
    errs = sorted(_gloo_unanimity_results.glob("hier_ep_*.err"))
    assert not errs, "\n".join(f"=== {p.name} ===\n{p.read_text(encoding='utf-8')}" for p in errs)


# ---------------------------------------------------------------------------
# 4. Separate cold_fwd_bwdmeta_synced: <= 1 cold_sync per 48-layer forward phase
# ---------------------------------------------------------------------------


def test_cold_fwd_bwdmeta_sync_count_at_most_one_per_forward_phase_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """48 training-forward layers must trigger cold_sync only once, keeping cold_bwd_synced False."""
    shm_calls = [0]
    sync_calls = [0]

    class _FakeShm:
        def exchange(self, val: int) -> tuple[int, ...]:
            del val
            shm_calls[0] += 1
            return (0, 0)

    class _FakePool:
        def barrier(self, channel: int = 0) -> None:
            del channel

    ws = SimpleNamespace(
        ep_size=2,
        rank=0,
        cold_fwd_synced=False,
        cold_fwd_bwdmeta_synced=False,
        cold_bwd_synced=False,
        cold_dedup_modes=set(),
        shm=_FakeShm(),
        pool=_FakePool(),
        dummy_i32=torch.zeros((16,), dtype=torch.int32),
        sig_ptrs_dev=torch.zeros((2,), dtype=torch.int64),
        stream_meta_send_tok_counts=(torch.zeros((16,), dtype=torch.int32), torch.zeros((16,), dtype=torch.int32)),
        stream_meta_send_slot_counts=(torch.zeros((16,), dtype=torch.int32), torch.zeros((16,), dtype=torch.int32)),
        stream_meta_send_tok_starts=(torch.zeros((16,), dtype=torch.int32), torch.zeros((16,), dtype=torch.int32)),
        stream_meta_send_slot_starts=(torch.zeros((16,), dtype=torch.int32), torch.zeros((16,), dtype=torch.int32)),
        next_stream_meta_slot=lambda *, is_capturing: 0,
    )

    class _NoopKernel:
        def __getitem__(self, _grid):
            return lambda *a, **kw: None

    monkeypatch.setattr(_ep_all2all, "_ep_stream_zero_meta_kernel", _NoopKernel())
    monkeypatch.setattr(_ep_all2all, "_ep_dedup_hist_kernel", _NoopKernel())
    monkeypatch.setattr(_ep_all2all, "_ep_dedup_scan_kernel", _NoopKernel())
    monkeypatch.setattr(_ep_all2all, "_ep_dedup_scatter_kernel", _NoopKernel())
    monkeypatch.setattr(_ep_all2all, "_ep_stream_compute_recv_meta_kernel", _NoopKernel())
    monkeypatch.setattr(_ep_all2all, "_launch_p2p_stream_transfer", lambda *a, **kw: None)
    monkeypatch.setattr(
        torch.cuda,
        "current_stream",
        lambda *_a, **_kw: SimpleNamespace(synchronize=lambda: sync_calls.__setitem__(0, sync_calls[0] + 1)),
    )

    x = torch.empty((4, 16), dtype=torch.bfloat16)
    wts = torch.ones((4, 10), dtype=torch.float32)
    ids = torch.zeros((4, 10), dtype=torch.int32)

    cold_sync_waves = 0
    for _layer in range(48):
        before = shm_calls[0]
        _ep_all2all._stream_dedup_dispatch_wave(
            ws,  # type: ignore[arg-type]
            x,
            wts,
            ids,
            m_wave_total=8,
            local_experts=32,
            need_weights=True,
            need_bwd_meta=True,
            is_capturing=False,
        )
        if shm_calls[0] > before:
            cold_sync_waves += 1

    assert cold_sync_waves == 1, f"expected <= 1 cold_sync wave across 48 layers, got {cold_sync_waves}"
    assert shm_calls[0] == 3 and sync_calls[0] == 3
    assert ws.cold_fwd_bwdmeta_synced is True
    assert ws.cold_bwd_synced is False


# ---------------------------------------------------------------------------
# 5. Deferred shared-expert stream launch exception join hygiene
# ---------------------------------------------------------------------------


def test_launch_deferred_shared_leaves_and_single_shot_join_on_exception_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``_launch_deferred_shared_leaves`` must record+wait done_ev when callback raises."""
    events_log: list[str] = []

    class _FakeStream:
        def __init__(self, name: str) -> None:
            self.name = name

        def wait_event(self, ev: Any) -> None:
            events_log.append(f"{self.name}.wait_event({ev.name})")

    class _FakeEvent:
        def __init__(self, name: str) -> None:
            self.name = name

        def record(self, stream: Any) -> None:
            events_log.append(f"{self.name}.record({stream.name})")

    main_s = _FakeStream("main")
    sh_s = _FakeStream("sh")
    start_ev = _FakeEvent("start")
    done_ev = _FakeEvent("done")

    monkeypatch.setattr(torch.cuda, "stream", lambda _s: contextlib.nullcontext())

    def _boom() -> torch.Tensor:
        raise RuntimeError("shared_leaves_fn_boom")

    with pytest.raises(RuntimeError, match="shared_leaves_fn_boom"):
        _ep_all2all._launch_deferred_shared_leaves(
            _boom,
            (sh_s, start_ev, done_ev),  # type: ignore[arg-type]
            main_s,  # type: ignore[arg-type]
        )

    assert events_log == [
        "start.record(main)",
        "sh.wait_event(start)",
        "done.record(sh)",
        "main.wait_event(done)",
    ]

    # Single-shot forward: if _validate_ep_tree_args raises after launch, finally must still join!
    events_log.clear()
    fake_ws = SimpleNamespace(shm=SimpleNamespace(exchange=lambda m: (m, m)))
    monkeypatch.setattr(_ep_all2all, "_validate_ep_inputs", lambda x, w13, w2, wts, ids: (2, 16, 8, 4, 10, ids))
    monkeypatch.setattr(_ep_all2all, "_resolve_ep_rank_world", lambda _g: (0, 2))
    monkeypatch.setattr(_ep_all2all, "_get_or_init_symm_workspace", lambda *a, **kw: fake_ws)
    monkeypatch.setattr(_ep_all2all, "_max_single_shot_slots", lambda _h: 1024)
    monkeypatch.setattr(torch.cuda, "device", lambda _d: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _d: main_s)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    val_calls = [0]

    def _fail_on_second_validate(*_a, **_kw):
        val_calls[0] += 1
        if val_calls[0] == 2:
            raise ValueError("bad_shared_leaves_shape")
        return 4

    monkeypatch.setattr(_ep_all2all, "_validate_ep_tree_args", _fail_on_second_validate)

    with pytest.raises(ValueError, match="bad_shared_leaves_shape"):
        _ep_all2all.ep_all2all_moe_forward(
            torch.empty((2, 16), dtype=torch.bfloat16),
            torch.empty((4, 16, 16), dtype=torch.bfloat16),
            torch.empty((4, 16, 8), dtype=torch.bfloat16),
            torch.empty((2, 10), dtype=torch.float32),
            torch.zeros((2, 10), dtype=torch.int32),
            ep_group=object(),  # type: ignore[arg-type]
            ep_tree_leaves=4,
            shared_leaves_fn=lambda: torch.empty((4, 2, 16), dtype=torch.bfloat16),
            shared_overlap_ctx=(sh_s, start_ev, done_ev),  # type: ignore[arg-type]
        )

    assert "done.record(sh)" in events_log
    assert "main.wait_event(done)" in events_log
