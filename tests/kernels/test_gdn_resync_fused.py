# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU contract and SM100 0-ULP GPU verification for fused GDN ``layer_batched_resync``."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from invariant_kernel.integrations.vllm.qwen3_5 import native_gdn as native
from invariant_kernel.integrations.vllm.qwen3_5.native_gdn import (
    GroupRows,
    NativeGDNWorkspace,
    NativePagedGDN,
)
from invariant_kernel.kernels.common.arch import is_sm100
from invariant_kernel.kernels.gdn.chunk_synced import chunk_boundary_states, native_matched_prep
from invariant_kernel.kernels.gdn.chunk_synced_state import ChunkSyncedGDN, layer_batched_resync
from invariant_kernel.kernels.gdn.resync_copy import NativeResyncCopies, PrivateResyncCopies
from invariant_kernel.kernels.gdn.resync_fused import _max_chunks_per_wave

KERNELS_DIR = Path(__file__).resolve().parents[2] / "src/invariant_kernel/kernels/gdn"


# ---------------------------------------------------------------------------
# CPU Contract Tests (always run under `pytest --contract`, zero skips)
# ---------------------------------------------------------------------------


def test_resync_fused_ast_int64_no_env_knobs_and_no_scalar_to_int64():
    src = (KERNELS_DIR / "resync_fused.py").read_text(encoding="utf-8")
    assert "os.environ" not in src
    assert "os.getenv" not in src
    tree = ast.parse(src)
    jit_kernels = [
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef)
        and any("triton.jit" in ast.unparse(dec) for dec in n.decorator_list)
    ]
    assert len(jit_kernels) >= 5
    for fn in jit_kernels:
        fn_src = ast.unparse(fn)
        assert "tl.program_id(0).to(tl.int64)" in fn_src, f"{fn.name} must widen pid(0) to tl.int64"
        assert "M.to(tl.int64)" not in fn_src, f"{fn.name} must not call .to(tl.int64) on scalar M"
        assert "chunk_offset.to(tl.int64)" not in fn_src, (
            f"{fn.name} must not call .to(tl.int64) on scalar chunk_offset"
        )
        for arg in fn.args.args:
            if arg.annotation and "constexpr" in ast.unparse(arg.annotation):
                assert arg.arg not in {"M", "T", "N", "chunk_offset"}, (
                    f"{fn.name} must not mark dynamic {arg.arg} constexpr"
                )


def test_native_workspace_finish_lifts_grid_y_limit_for_large_grid_plan(monkeypatch):
    workspace = NativeGDNWorkspace.__new__(NativeGDNWorkspace)
    workspace._resync_rows = native._DEFAULT_NATIVE_RESYNC_ROWS
    workspace.owner = SimpleNamespace(positions={})
    workspace.states = {str(i): SimpleNamespace(_entry_pos={}, num_v_heads=32) for i in range(30)}
    workspace.groups = {}
    workspace.step = {str(row): (row, 63, 1) for row in range(1, 257)}
    workspace._resync_copy_plan = SimpleNamespace(supports_large_grid=True)
    batches: list[int] = []

    def fake_resync(layers, pairs, *, copy_plan):
        assert copy_plan is workspace._resync_copy_plan
        batches.append(len(pairs))

    monkeypatch.setattr(native, "layer_batched_resync", fake_resync)
    workspace.finish()
    # Default _DEFAULT_NATIVE_RESYNC_ROWS=0 + supports_large_grid=True dispatches all 256 rows in 1 call.
    assert batches == [256]


def test_native_workspace_finish_honors_explicit_resync_rows_even_with_large_grid_plan(monkeypatch):
    workspace = NativeGDNWorkspace.__new__(NativeGDNWorkspace)
    workspace._resync_rows = 64
    workspace.owner = SimpleNamespace(positions={})
    workspace.states = {str(i): SimpleNamespace(_entry_pos={}, num_v_heads=32) for i in range(30)}
    workspace.groups = {}
    workspace.step = {str(row): (row, 63, 1) for row in range(1, 130)}
    workspace._resync_copy_plan = SimpleNamespace(supports_large_grid=True)
    batches: list[int] = []

    monkeypatch.setattr(native, "layer_batched_resync", lambda layers, pairs, **kw: batches.append(len(pairs)))
    workspace.finish()
    assert batches == [64, 64, 1]


def test_native_workspace_finish_calls_ensure_fresh_before_large_grid_check(monkeypatch):
    workspace = NativeGDNWorkspace.__new__(NativeGDNWorkspace)
    workspace._resync_rows = native._DEFAULT_NATIVE_RESYNC_ROWS
    workspace.owner = SimpleNamespace(positions={})
    workspace.states = {str(i): SimpleNamespace(_entry_pos={}, num_v_heads=32) for i in range(30)}
    workspace.groups = {}
    workspace.step = {str(row): (row, 63, 1) for row in range(1, 141)}

    class _RefitInvalidatedPlan:
        def __init__(self) -> None:
            self.supports_large_grid = True
            self.fresh_calls = 0

        def ensure_fresh(self) -> None:
            self.fresh_calls += 1
            self.supports_large_grid = False

    plan = _RefitInvalidatedPlan()
    workspace._resync_copy_plan = plan
    batches: list[int] = []
    monkeypatch.setattr(native, "layer_batched_resync", lambda layers, pairs, **kw: batches.append(len(pairs)))
    workspace.finish()
    # 65535 // (30 * 32) == 68 -> 140 rows split into [68, 68, 4] after ensure_fresh() drops large-grid support.
    assert plan.fresh_calls == 1
    assert batches == [68, 68, 4]


def test_layer_batched_resync_dispatches_fused_and_updates_entry_pos():
    calls: list[list[int]] = []
    layers = [
        SimpleNamespace(
            chunk_size=64,
            _slot2row={1: 1, 2: 2, 3: 3},
            _entry_pos={2: 64},  # already serviced -> must be skipped
            _native_core=True,
            ssm_state=torch.empty(0),
            num_v_heads=32,
            head_k_dim=128,
            head_v_dim=128,
        )
        for _ in range(3)
    ]

    class _FakeFusedPlan:
        supports_fused_resync = True

        def __init__(self, ls):
            self.layers = tuple(ls)

        def fused_resync(self, rows_t):
            calls.append(rows_t.tolist())

    plan = _FakeFusedPlan(layers)
    n = layer_batched_resync(layers, [(1, 64), (2, 64), (3, 128), (1, 65)], copy_plan=plan)
    assert n == 2
    assert calls == [[1, 3]]
    for ly in layers:
        assert ly._entry_pos[1] == 64
        assert ly._entry_pos[2] == 64
        assert ly._entry_pos[3] == 128


def test_layer_batched_resync_calls_ensure_fresh_before_checking_fused():
    fresh_calls = 0
    fused_calls = 0
    pack_calls = 0
    layers = [
        SimpleNamespace(
            chunk_size=64,
            _slot2row={1: 1},
            _entry_pos={},
            _native_core=True,
            ssm_state=torch.empty(0),
            num_k_heads=16,
            num_v_heads=32,
            head_k_dim=128,
            head_v_dim=128,
        )
    ]

    class _FlippingPlan:
        def __init__(self, ls):
            self.layers = tuple(ls)
            self.supports_fused_resync = True

        def ensure_fresh(self):
            nonlocal fresh_calls
            fresh_calls += 1
            # Simulate a refit invalidating fused support -> must fall back instead of raising.
            self.supports_fused_resync = False

        def fused_resync(self, rows_t):
            nonlocal fused_calls
            fused_calls += 1

        def pack(self, rows_t):
            nonlocal pack_calls
            pack_calls += 1
            raise StopIteration("reached legacy fallback cleanly")

    with pytest.raises(StopIteration, match="reached legacy fallback cleanly"):
        layer_batched_resync(layers, [(1, 64)], copy_plan=_FlippingPlan(layers))
    assert fresh_calls == 1
    assert fused_calls == 0
    assert pack_calls == 1


def test_max_chunks_per_wave_is_positive_and_monotonic():
    w_q35 = _max_chunks_per_wave(16, 32, 64, 128, torch.device("cpu"))
    w_q38_tp4 = _max_chunks_per_wave(4, 12, 64, 128, torch.device("cpu"))
    w_q38_tp1 = _max_chunks_per_wave(16, 48, 64, 128, torch.device("cpu"))
    assert w_q35 >= 1
    assert w_q38_tp4 > w_q35 > w_q38_tp1 >= 1


# ---------------------------------------------------------------------------
# SM100 GPU 0-ULP, Ragged, Refit, Qwen3.8 & Zero-Host-Sync Tests
# ---------------------------------------------------------------------------


def _make_native_layers(
    num_layers: int,
    max_bs: int,
    hk: int,
    hv: int,
    *,
    a_dtype: torch.dtype = torch.float32,
    d_dtype: torch.dtype = torch.bfloat16,
    pitched: bool = True,
    reverse_layer_order: bool = False,
    seed: int = 42,
):
    dev = torch.device("cuda")
    cap = max_bs + 8
    num_pages = cap + 16
    group = GroupRows(cap, num_pages, dev)
    perm = torch.randperm(num_pages - 1, generator=torch.Generator().manual_seed(seed + 7)) + 1
    group.update({row: int(perm[row - 1]) for row in range(1, cap + 1)})

    gen = torch.Generator(device=dev).manual_seed(seed)
    layers = []
    init_entries = []
    page_elems = hv * 128 * 128
    stride_elems = page_elems + (256 if pitched else 0)
    for _ in range(num_layers):
        e_raw = torch.randn((num_pages, stride_elems), device=dev, dtype=torch.float32, generator=gen) * 0.25
        r_raw = torch.zeros((num_pages, stride_elems), device=dev, dtype=torch.float32)
        entry = e_raw[:, :page_elems].view(num_pages, hv, 128, 128)
        running = r_raw[:, :page_elems].view(num_pages, hv, 128, 128)
        conv = torch.zeros((num_pages, 16, 3), device=dev, dtype=torch.bfloat16)
        k_buf = torch.randn((cap + 1, 64, hk, 128), device=dev, dtype=torch.bfloat16, generator=gen)
        v_buf = torch.randn((cap + 1, 64, hv, 128), device=dev, dtype=torch.bfloat16, generator=gen)
        g_buf = torch.randn((cap + 1, 64, hv), device=dev, dtype=torch.bfloat16, generator=gen) * 2.0
        b_buf = torch.randn((cap + 1, 64, hv), device=dev, dtype=torch.bfloat16, generator=gen) * 2.0
        pos = torch.full((cap + 1,), 64, device=dev, dtype=torch.long)
        a_log = torch.randn((hv,), device=dev, dtype=a_dtype, generator=gen) * 0.5
        dt_bias = torch.randn((hv,), device=dev, dtype=d_dtype, generator=gen) * 0.5
        st = NativePagedGDN(
            capacity=cap,
            conv_state=conv,
            ssm_state=running,
            entry_state=entry,
            group=group,
            tails=(k_buf, v_buf, g_buf, b_buf, pos),
            conv_weight=torch.zeros(16, 4, device=dev, dtype=torch.bfloat16),
            conv_bias=None,
            A_log=a_log,
            dt_bias=dt_bias,
            num_k_heads=hk,
            num_v_heads=hv,
            head_k_dim=128,
            head_v_dim=128,
            device=dev,
        )
        layers.append(st)
        init_entries.append(entry.clone())
    if reverse_layer_order:
        # Exercise negative signed int64 element offsets relative to layers[0].
        layers.reverse()
        init_entries.reverse()
    return layers, init_entries


def _restore(layers, init_entries):
    for ly, ie in zip(layers, init_entries, strict=True):
        ly.entry_state.copy_(ie)
        ly.ssm_state.zero_()
        ly._entry_pos.clear()


@pytest.mark.full
@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.parametrize("bs", [1, 16, 32, 64, 96, 128, 256])
def test_qwen35_fused_resync_exact_0ulp_across_batch_sizes(bs: int):
    if not torch.cuda.is_available() or not is_sm100():
        pytest.skip("SM100 GPU required")

    num_layers = 4 if bs >= 128 else 6
    layers, init_entries = _make_native_layers(
        num_layers, bs, hk=16, hv=32, pitched=True, reverse_layer_order=(bs in (1, 96))
    )
    plan = NativeResyncCopies(layers)
    assert plan.supports_fused_resync is True
    assert plan.supports_large_grid is True

    # Ragged non-contiguous row permutation + one skipped already-resynced row + one non-boundary row.
    perm_rows = [bs - i for i in range(bs)]
    pairs = [(r, 64) for r in perm_rows] + [(bs + 1, 63)]

    # 1. Reference via legacy pack/chunk_boundary_states/write (32-row slices)
    _restore(layers, init_entries)
    plan.supports_fused_resync = False
    for off in range(0, len(pairs), 32):
        layer_batched_resync(layers, pairs[off : off + 32], copy_plan=plan)
    ref_entry = [ly.entry_state.clone() for ly in layers]
    ref_ssm = [ly.ssm_state.clone() for ly in layers]

    # 2. Candidate via single-call fused SM100 resync
    _restore(layers, init_entries)
    plan.supports_fused_resync = True
    resynced = layer_batched_resync(layers, pairs, copy_plan=plan)
    assert resynced == bs
    torch.cuda.synchronize()

    for l_idx, ly in enumerate(layers):
        e_diff = int((ly.entry_state.view(torch.int32) != ref_entry[l_idx].view(torch.int32)).sum().item())
        r_diff = int((ly.ssm_state.view(torch.int32) != ref_ssm[l_idx].view(torch.int32)).sum().item())
        assert e_diff == 0, f"bs={bs} layer={l_idx} entry_state mismatch: {e_diff} elements"
        assert r_diff == 0, f"bs={bs} layer={l_idx} ssm_state mismatch: {r_diff} elements"
        assert all(ly._entry_pos[r] == 64 for r in perm_rows)
        assert (bs + 1) not in ly._entry_pos


@pytest.mark.full
@pytest.mark.gpu
@pytest.mark.sm100
def test_qwen35_fused_resync_matches_training_prefill_chunk_boundary_states_0ulp():
    if not torch.cuda.is_available() or not is_sm100():
        pytest.skip("SM100 GPU required")

    layers, init_entries = _make_native_layers(
        2, 16, hk=16, hv=32, a_dtype=torch.float32, d_dtype=torch.float32, pitched=False, seed=99
    )
    plan = NativeResyncCopies(layers)
    rows = [3, 11, 1, 16, 7]
    pairs = [(r, 64) for r in rows]

    _restore(layers, init_entries)
    layer_batched_resync(layers, pairs, copy_plan=plan)
    torch.cuda.synchronize()

    # Compare every (layer, row) directly against standalone training/prefill chunk_boundary_states!
    cu_single = torch.tensor([0, 64], dtype=torch.int32, device="cuda")
    for ly, ie in zip(layers, init_entries, strict=True):
        for r in rows:
            page = int(ly.group.row_to_page[r].item())
            k_raw = ly.k_buf[r : r + 1]  # [1, 64, Hk, 128]
            v_raw = ly.v_buf[r : r + 1]
            a_raw = ly.g_buf[r]
            b_raw = ly.b_buf[r]
            kn, g, beta = native_matched_prep(k_raw, a_raw, b_raw, ly.A_log, ly.dt_bias)
            _, final, _ = chunk_boundary_states(
                None,
                kn,
                v_raw,
                g.reshape(1, 64, 32),
                beta.reshape(1, 64, 32),
                cu_single,
                64,
                initial_state=ie[page : page + 1],
                output_final_state=True,
                lens=[64],
            )
            final_fp32 = final[0].to(torch.float32)
            snap_fp32 = final_fp32.to(torch.bfloat16).to(torch.float32)
            assert torch.equal(ly.entry_state[page].view(torch.int32), final_fp32.view(torch.int32))
            assert torch.equal(ly.ssm_state[page].view(torch.int32), snap_fp32.view(torch.int32))


@pytest.mark.full
@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.parametrize(("hk", "hv"), [(4, 12), (8, 24), (16, 48)])
def test_qwen38_private_resync_copies_exact_0ulp_and_storage_invalidation(hk: int, hv: int):
    if not torch.cuda.is_available() or not is_sm100():
        pytest.skip("SM100 GPU required")

    dev = torch.device("cuda")
    cap = 20
    num_layers = 3
    gen = torch.Generator(device=dev).manual_seed(77 + hv)
    layers: list[ChunkSyncedGDN] = []
    init_entries: list[torch.Tensor] = []
    for _ in range(num_layers):
        st = ChunkSyncedGDN(
            capacity=cap,
            chunk_size=64,
            conv_weight=torch.zeros(16, 4, device=dev, dtype=torch.bfloat16),
            conv_bias=None,
            A_log=torch.randn(hv, device=dev, dtype=torch.float32, generator=gen) * 0.5,
            dt_bias=torch.randn(hv, device=dev, dtype=torch.bfloat16, generator=gen) * 0.5,
            num_k_heads=hk,
            num_v_heads=hv,
            head_k_dim=128,
            head_v_dim=128,
            device=dev,
        )
        st.entry_state.copy_(torch.randn_like(st.entry_state, generator=gen) * 0.25)
        st.k_buf.copy_(torch.randn_like(st.k_buf, generator=gen))
        st.v_buf.copy_(torch.randn_like(st.v_buf, generator=gen))
        st.g_buf.copy_(torch.randn_like(st.g_buf, generator=gen) * 2.0)
        st.b_buf.copy_(torch.randn_like(st.b_buf, generator=gen) * 2.0)
        st._slot2row = {r: r for r in range(1, cap + 1)}
        layers.append(st)
        init_entries.append(st.entry_state.clone())

    plan = PrivateResyncCopies(layers)
    assert plan.supports_fused_resync is True
    rows = [15, 2, 9, 1, 18, 7, 4, 12]
    pairs = [(r, 64) for r in rows]

    # Reference with copy_plan=None
    _restore(layers, init_entries)
    layer_batched_resync(layers, pairs, copy_plan=None)
    ref_e = [ly.entry_state.clone() for ly in layers]
    ref_r = [ly.ssm_state.clone() for ly in layers]

    # Fused via PrivateResyncCopies
    _restore(layers, init_entries)
    layer_batched_resync(layers, pairs, copy_plan=plan)
    torch.cuda.synchronize()
    for l_idx, ly in enumerate(layers):
        assert torch.equal(ly.entry_state.view(torch.int32), ref_e[l_idx].view(torch.int32))
        assert torch.equal(ly.ssm_state.view(torch.int32), ref_r[l_idx].view(torch.int32))

    # Weight/storage replacement must invalidate PrivateResyncCopies cleanly!
    layers[0].dt_bias = torch.randn(hv, device=dev, dtype=torch.bfloat16) * 0.5
    _restore(layers, init_entries)
    layer_batched_resync(layers, pairs, copy_plan=None)
    ref_e2 = [ly.entry_state.clone() for ly in layers]
    ref_r2 = [ly.ssm_state.clone() for ly in layers]

    _restore(layers, init_entries)
    layer_batched_resync(layers, pairs, copy_plan=plan)
    torch.cuda.synchronize()
    for l_idx, ly in enumerate(layers):
        assert torch.equal(ly.entry_state.view(torch.int32), ref_e2[l_idx].view(torch.int32))
        assert torch.equal(ly.ssm_state.view(torch.int32), ref_r2[l_idx].view(torch.int32))


@pytest.mark.full
@pytest.mark.gpu
@pytest.mark.sm100
def test_fused_resync_zero_host_sync():
    if not torch.cuda.is_available() or not is_sm100():
        pytest.skip("SM100 GPU required")

    layers, init_entries = _make_native_layers(4, 32, hk=16, hv=32, pitched=True, seed=13)
    plan = NativeResyncCopies(layers)
    rows_t = torch.arange(1, 33, dtype=torch.int64, device="cuda")

    # Warmup Triton JIT compilation first
    plan.fused_resync(rows_t)
    torch.cuda.synchronize()

    # Verify zero host sync inside fused_resync under strict CUDA sync error mode!
    prev = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode("error")
        plan.fused_resync(rows_t)
    finally:
        torch.cuda.set_sync_debug_mode(prev)
    torch.cuda.synchronize()
