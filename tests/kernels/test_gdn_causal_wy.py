# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU contracts & SM100 GPU 0-ULP / Gate-2 / CUDA-Graph / 262K tests for Causal-WY (C=64) GDN."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from invariant_kernel.kernels.common.arch import is_sm100
from invariant_kernel.kernels.gdn import chunk_synced, chunk_synced_state, ops as gdn_ops
from invariant_kernel.kernels.gdn.causal_wy_decode import (
    CausalWyDecodeState,
    causal_wy_decode_eligible,
    causal_wy_decode_step,
)
from invariant_kernel.kernels.gdn.causal_wy_prefill import (
    CausalWyStage2Sm100,
    _plan_packed_slab_groups,
    _select_stage2_bv,
    causal_wy_prefill_eligible,
    causal_wy_prefill_fwd,
    causal_wy_prefill_varlen,
)

KERNELS_DIR = Path(__file__).resolve().parents[2] / "src/invariant_kernel/kernels/gdn"


def _diff_bits(a: torch.Tensor, b: torch.Tensor) -> int:
    assert a.shape == b.shape and a.dtype == b.dtype, (a.shape, b.shape, a.dtype, b.dtype)
    if a.dtype == torch.bfloat16:
        return int((a.view(torch.int16) != b.view(torch.int16)).sum().item())
    if a.dtype == torch.float32:
        return int((a.view(torch.int32) != b.view(torch.int32)).sum().item())
    return int((a != b).sum().item())


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    return float(F.cosine_similarity(af, bf, dim=0).item())


def _make_gdn_inputs(
    L: int,
    Hk: int,
    Hv: int,
    *,
    device: torch.device,
    seed: int = 123,
    dt_bias_dtype: torch.dtype = torch.bfloat16,
):
    g = torch.Generator(device="cpu").manual_seed(seed)
    conv_d = (2 * Hk + Hv) * 128
    y = (torch.randn((L, conv_d), generator=g, dtype=torch.float32) * 0.7).to(torch.bfloat16).to(device)
    a = (torch.randn((L, Hv), generator=g, dtype=torch.float32) * 0.7).to(torch.bfloat16).to(device)
    b = (torch.randn((L, Hv), generator=g, dtype=torch.float32) * 0.7).to(torch.bfloat16).to(device)
    A_log = torch.log(torch.empty(Hv, dtype=torch.float32).uniform_(1.0, 16.0, generator=g)).to(device)
    dt = torch.exp(torch.empty(Hv, dtype=torch.float32).uniform_(-6.9, -2.3, generator=g))
    dt_bias = (dt + torch.log(-torch.expm1(-dt))).to(dt_bias_dtype).to(device)
    return y, a, b, A_log, dt_bias


def _split_y(y: torch.Tensor, Hk: int, Hv: int):
    qk_d = Hk * 128
    v_d = Hv * 128
    q = y[:, :qk_d].contiguous().view(1, -1, Hk, 128)
    k = y[:, qk_d : 2 * qk_d].contiguous().view(1, -1, Hk, 128)
    v = y[:, 2 * qk_d : 2 * qk_d + v_d].contiguous().view(1, -1, Hv, 128)
    return q, k, v


# ============================================================================
# Pure-CPU Static & Contract Tests (always run under default pytest --contract)
# ============================================================================
def test_causal_wy_static_hygiene_and_sm100_compiler_guardrails():
    for fname in ("causal_wy_common.py", "causal_wy_prefill.py", "causal_wy_decode.py"):
        src = (KERNELS_DIR / fname).read_text(encoding="utf-8")
        tree = ast.parse(src)
        assert "os.environ" not in src, f"{fname} must not read os.environ (Decision 0011)"
        assert "os.getenv" not in src, f"{fname} must not read os.getenv (Decision 0011)"
        assert "L2::cache_hint" not in src, f"{fname} must not use cp.async L2::cache_hint (ptxas sm_100a bug)"
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(("tilelang", "fla"))
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(("tilelang", "fla"))
    for fname in ("causal_wy_prefill.py", "causal_wy_decode.py"):
        src = (KERNELS_DIR / fname).read_text(encoding="utf-8")
        assert "Int64(" in src, f"{fname} must use Int64 token/row addressing for 262K+"
        assert "load_or_compile_cute_aot" in src, f"{fname} must persist compiled kernels via CuTe AOT cache"


@pytest.mark.parametrize("Hk,Hv", [(16, 32), (4, 12), (16, 48)])
def test_causal_wy_decode_state_arena_specs_and_host_resync(Hk: int, Hv: int):
    specs = CausalWyDecodeState.arena_specs(rows=5, Hk=Hk, Hv=Hv)
    by_name = {name: (shape, dtype) for name, shape, dtype in specs}
    assert by_name["cwy_H_pool"] == ((5, Hv, 128, 128), torch.bfloat16)
    assert by_name["cwy_k_buf"] == ((5, Hk, 64, 128), torch.bfloat16)
    assert by_name["cwy_vb_buf"] == ((5, Hv, 64, 128), torch.bfloat16)
    assert by_name["cwy_d_buf"] == ((5, Hv, 64, 128), torch.bfloat16)
    assert by_name["cwy_T_diag"] == ((5, Hv, 16, 16), torch.float32)
    assert by_name["cwy_T_top32"] == ((5, Hv, 32, 32), torch.bfloat16)
    assert by_name["cwy_nL_bot"] == ((5, Hv, 32, 32), torch.bfloat16)
    assert by_name["cwy_sch16"] == ((5, Hv, 3, 16, 16), torch.bfloat16)
    assert by_name["cwy_g_buf"] == ((5, Hv, 64), torch.float32)
    assert by_name["cwy_b_buf"] == ((5, Hv, 64), torch.float32)

    class _DummyCausalWyLayer:
        _causal_wy_mode = True
        chunk_size = 64

        def __init__(self):
            self._slot2row = {10: 1, 20: 2}
            self._entry_pos = {}

    layers = [_DummyCausalWyLayer(), _DummyCausalWyLayer()]
    updated = chunk_synced_state.layer_batched_resync(layers, [(10, 64), (20, 63), (20, 128)])
    assert updated == 2
    for ly in layers:
        assert ly._entry_pos == {1: 64, 2: 128}
    # Second call with same positions is a no-op.
    assert chunk_synced_state.layer_batched_resync(layers, [(10, 64), (20, 128)]) == 0

    # Causal-WY sleep arena specs drop redundant CPR running/replay buffers while
    # non-Causal-WY specs keep them for non-SM100 fallback.
    conv_shape = (5, (2 * Hk + Hv) * 128, 3)
    cwy_specs = dict(
        (name, (shape, dt))
        for name, shape, dt in chunk_synced_state.cs_arena_specs(
            rows=5,
            C=64,
            HV=Hv,
            K=128,
            V=128,
            Hk=Hk,
            dt=torch.bfloat16,
            gdt=torch.float32,
            conv_shape=conv_shape,
            include_causal_wy=True,
        )
    )
    for dropped in ("ssm_state", "k_buf", "v_buf", "g_buf", "b_buf"):
        assert dropped not in cwy_specs
    assert "conv_state" in cwy_specs
    assert "entry_state" in cwy_specs
    assert "cwy_H_pool" in cwy_specs

    cpr_specs = dict(
        (name, (shape, dt))
        for name, shape, dt in chunk_synced_state.cs_arena_specs(
            rows=5,
            C=64,
            HV=Hv,
            K=128,
            V=128,
            Hk=Hk,
            dt=torch.bfloat16,
            gdt=torch.float32,
            conv_shape=conv_shape,
            include_causal_wy=False,
        )
    )
    for kept in ("conv_state", "ssm_state", "entry_state", "k_buf", "v_buf", "g_buf", "b_buf"):
        assert kept in cpr_specs
    assert "cwy_H_pool" not in cpr_specs


def test_chunk_synced_two_payload_prefix_cache_bind_adopt_publish_cpu() -> None:
    """SM100 Causal-WY accepts 2-payload prefix cache (running=None) without clobbering entry_state."""
    from invariant_kernel.kernels.gdn.chunk_synced_state import ChunkSyncedGDN

    Hk, Hv, conv_d = 4, 12, (2 * 4 + 12) * 128
    conv_pool = torch.zeros((4, conv_d, 3), dtype=torch.bfloat16)
    entry_pool = torch.zeros((4, Hv, 128, 128), dtype=torch.float32)

    # 1) Non-Causal-WY fails closed on missing running_state.
    st_cpr = object.__new__(ChunkSyncedGDN)
    st_cpr._causal_wy_mode = False
    st_cpr._native_prefix_cache = True
    st_cpr.conv_state = torch.zeros((4, conv_d, 3), dtype=torch.bfloat16)
    st_cpr.entry_state = torch.zeros((4, Hv, 128, 128), dtype=torch.float32)
    with pytest.raises(RuntimeError, match="running page is required"):
        st_cpr.bind_native_prefix_cache(conv_pool, None, entry_pool, layer_prefix="layers.0.linear_attn")

    # 2) Causal-WY mode accepts 2-payload (running=None), adopts into conv + entry + H_pool,
    #    never overwrites aliased entry_state via ssm_state, and publishes (conv, entry).
    st = object.__new__(ChunkSyncedGDN)
    st._causal_wy_mode = True
    st._native_prefix_cache = True
    st.chunk_size = 64
    st._slot2row = {10: 1, 20: 2}
    st._entry_pos = {}
    st._row_pos = {}
    st._published_pos = {}
    st._assign_many = lambda slots: [st._slot2row[s] for s in slots]
    st.conv_state = torch.zeros((4, conv_d, 3), dtype=torch.bfloat16)
    st.entry_state = torch.zeros((4, Hv, 128, 128), dtype=torch.float32)
    st.ssm_state = st.entry_state  # aliased as in Causal-WY __init__
    st.pos = torch.zeros((4,), dtype=torch.int64)
    st.len_in_chunk = torch.zeros((4,), dtype=torch.int64)
    st.k_buf = torch.zeros((4, 64, Hk, 128), dtype=torch.bfloat16)
    st.v_buf = torch.zeros((4, 64, Hv, 128), dtype=torch.bfloat16)
    st.g_buf = torch.zeros((4, 64, Hv), dtype=torch.float32)
    st.b_buf = torch.zeros((4, 64, Hv), dtype=torch.float32)
    st._cwy_state = type(
        "_FakeCwy",
        (),
        {"H_pool": torch.zeros((4, Hv, 128, 128), dtype=torch.bfloat16)},
    )()
    st._prefix_cache_conv = None
    st._prefix_cache_running = None
    st._prefix_cache_entry = None

    conv_pool[3].fill_(1.5)
    entry_pool[3].fill_(2.25)
    st.bind_native_prefix_cache(conv_pool, None, entry_pool, layer_prefix="layers.0.linear_attn")
    assert st._prefix_pages_bound() is True

    # Adopt page 3 into slot 10 (row 1) at pos=832.
    st.adopt_native_prefix_cache([10], [3], [832])
    assert torch.equal(st.conv_state[1], conv_pool[3])
    assert torch.equal(st.entry_state[1], entry_pool[3])
    assert torch.equal(st._cwy_state.H_pool[1], entry_pool[3].to(torch.bfloat16))
    assert int(st.pos[1].item()) == 832
    assert st._entry_pos[1] == 832
    assert st._row_pos[1] == 832

    # Even if a 3-payload cache is bound in Causal-WY mode, adopt must NOT overwrite
    # aliased entry_state with running_state.
    running_poison = torch.full_like(entry_pool, -99.0)
    st.bind_native_prefix_cache(conv_pool, running_poison, entry_pool, layer_prefix="layers.0.linear_attn")
    st.adopt_native_prefix_cache([20], [3], [128])
    assert torch.equal(st.entry_state[2], entry_pool[3])

    # Publish row 1 back into page 2 under 2-payload mode.
    st.bind_native_prefix_cache(conv_pool, None, entry_pool, layer_prefix="layers.0.linear_attn")
    st.conv_state[1].fill_(3.0)
    st.entry_state[1].fill_(4.5)
    st._entry_pos[1] = 896
    st.publish_native_boundary_pages([10], [2], [896])
    assert torch.equal(conv_pool[2], st.conv_state[1])
    assert torch.equal(entry_pool[2], st.entry_state[1])
    assert st._published_pos[1] == 896


def test_stage2_bv_hardware_dispatch_and_zero_env_switches(monkeypatch):
    from invariant_kernel.kernels.gdn import causal_wy_prefill as pref

    dev = torch.device("cpu")
    # B200 (148 SMs): BV=32 runs 2 CTAs/SM with ns=2, so 4*N*Hv <= 2*nsm fits 1 wave.
    monkeypatch.setattr(pref, "sm_count", lambda _d: 148)
    assert _select_stage2_bv(1, 32, dev) == 32   # Q35 B=1 -> 128 CTAs
    assert _select_stage2_bv(2, 32, dev) == 32   # Q35 B=2 -> 256 CTAs (<= 2*148)
    assert _select_stage2_bv(3, 32, dev) == 128  # Q35 B=3 -> 96 CTAs
    assert _select_stage2_bv(1, 12, dev) == 32   # Q38 TP4 B=1 -> 48 CTAs
    assert _select_stage2_bv(3, 12, dev) == 32   # Q38 TP4 B=3 -> 144 CTAs
    assert _select_stage2_bv(4, 12, dev) == 32   # Q38 TP4 B=4 -> 192 CTAs (<= 2*148)
    assert _select_stage2_bv(6, 12, dev) == 32   # Q38 TP4 B=6 -> 288 CTAs (<= 2*148)
    assert _select_stage2_bv(7, 12, dev) == 128  # Q38 TP4 B=7 -> 84 CTAs
    assert _select_stage2_bv(1, 48, dev) == 32   # Q38 train B=1 -> 192 CTAs (<= 2*148)
    assert _select_stage2_bv(2, 48, dev) == 128  # Q38 train B=2 -> 96 CTAs

    # Smaller SM counts scale down gracefully
    monkeypatch.setattr(pref, "sm_count", lambda _d: 64)
    assert _select_stage2_bv(1, 12, dev) == 32   # 48 <= 128
    assert _select_stage2_bv(1, 32, dev) == 32   # 128 <= 128
    assert _select_stage2_bv(2, 32, dev) == 128  # 256 > 128

    # Stage 2 parameterization invariants (SMEM/TMEM/register schedules)
    op128 = CausalWyStage2Sm100(16, 32, bv=128)
    assert (op128.BV, op128.n_v, op128.num_stages, op128.tmem_cols, op128.reg_wg0, op128.reg_wg1, op128.reg_wg2) == (128, 1, 2, 256, 232, 192, 40)
    op64 = CausalWyStage2Sm100(16, 48, bv=64)
    assert (op64.BV, op64.n_v, op64.num_stages, op64.tmem_cols, op64.reg_wg0, op64.reg_wg1, op64.reg_wg2) == (64, 2, 4, 128, 208, 176, 48)
    op32 = CausalWyStage2Sm100(16, 32, bv=32)
    assert (op32.BV, op32.n_v, op32.num_stages, op32.tmem_cols, op32.reg_wg0, op32.reg_wg1, op32.reg_wg2) == (32, 4, 2, 64, 104, 96, 40)
    with pytest.raises(ValueError, match="Unsupported Stage 2 V-split BV"):
        CausalWyStage2Sm100(16, 32, bv=16)


def test_packed_slab_group_planner_and_stage2_vsplit_contracts():
    # Packed group planner: exact partition coverage & chunk bound
    for lens, max_chunks in (
        ([100, 200, 300], 512),
        ([65536, 65536, 65536, 65536], 512),
        ([0, 32768, 0, 1000, 40000, 100], 512),
        ([1, 17, 64, 65, 193], 2),
        ([513, 0, 64, 0], 4),
    ):
        groups = _plan_packed_slab_groups(lens, max_chunks)
        assert groups[0][0] == 0 and groups[-1][1] == len(lens)
        assert groups[0][2] == 0 and groups[-1][3] == sum(lens)
        for idx, (sa, sb, ta, tb) in enumerate(groups):
            assert sa < sb
            assert tb - ta == sum(lens[sa:sb])
            if idx > 0:
                assert sa == groups[idx - 1][1] and ta == groups[idx - 1][3]
            if sb - sa > 1:
                chunks = sum((sl + 63) // 64 for sl in lens[sa:sb])
                assert chunks <= max_chunks

    # Static contract checks: AOT v3 key, evict_first=True on tma_W (H2 streaming), workspace reuse helper
    pref_src = (KERNELS_DIR / "causal_wy_prefill.py").read_text(encoding="utf-8")
    assert '"gdn_causal_wy_stage2_sm100_v3"' in pref_src
    assert "_tma_g2s_3d_at_row(tma_W, mW_tma, sW[None, None, st], tma_row, i_hv, mbar_dr + st, True)" in pref_src
    assert "_alloc_prefill_workspace(" in pref_src


# ============================================================================
# SM100 GPU Tests: Exact 0-ULP P == D == F == Split == Slab
# ============================================================================
@pytest.mark.full
@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.gate1
@pytest.mark.parametrize(
    "Hk,Hv,dt_bias_dtype",
    [
        (16, 32, torch.bfloat16),
        (4, 12, torch.bfloat16),
        (16, 48, torch.float32),
    ],
)
def test_causal_wy_zero_ulp_p_d_f_split_varlen(Hk: int, Hv: int, dt_bias_dtype: torch.dtype):
    if not torch.cuda.is_available() or not is_sm100():
        pytest.skip("SM100/B200 CUDA required")
    dev = torch.device("cuda", torch.cuda.current_device())
    assert causal_wy_prefill_eligible(device=dev, dtype=torch.bfloat16, Hk=Hk, Hv=Hv, K=128, V=128, chunk_size=64)

    for L in (1, 16, 17, 63, 64, 65, 193, 513):
        y, a, b, A_log, dt_bias = _make_gdn_inputs(L, Hk, Hv, device=dev, seed=100 + L, dt_bias_dtype=dt_bias_dtype)
        cu = torch.tensor([0, L], dtype=torch.int32, device=dev)

        # 1. Prefill P (fused y)
        e_p = torch.zeros((1, Hv, 128, 128), dtype=torch.float32, device=dev)
        o_p, _ = causal_wy_prefill_varlen(
            a=a, b=b, A_log=A_log, dt_bias=dt_bias, cu_seqlens=cu,
            Hk=Hk, Hv=Hv, y=y, lens_host=[L], out_E=e_p,
        )

        # 2. Training Forward F (split q, k, v via gdn_native_chunk_synced_fwd)
        q, k, v = _split_y(y, Hk, Hv)
        o_f = chunk_synced.gdn_native_chunk_synced_fwd(
            q, k, v, a, b, A_log, dt_bias, cu_seqlens=cu, chunk_size=64
        )
        assert _diff_bits(o_p, o_f[0]) == 0, f"P != F at (Hk={Hk},Hv={Hv},L={L})"

        # 3. Decode D (step-by-step with pitched E_pool + null row 0 + advance_pos=True)
        # Allocate pitched E_pool (extra stride between slots) to test native page addressing.
        e_raw = torch.zeros((4, Hv + 2, 128, 128), dtype=torch.float32, device=dev)
        e_pitched = e_raw[:, :Hv]
        st = CausalWyDecodeState.allocate(3, Hk=Hk, Hv=Hv, device=dev, e_pool=e_pitched)
        trows = torch.tensor([0, 2], dtype=torch.int64, device=dev)
        srows = torch.tensor([0, 3], dtype=torch.int32, device=dev)
        assert causal_wy_decode_eligible(y[:2], a[:2], b[:2], A_log, dt_bias, e_pool=e_pitched, Hk=Hk, Hv=Hv)
        outs_d = []
        for t in range(L):
            yt = torch.stack([y[t], y[t]], dim=0)
            at = torch.stack([a[t], a[t]], dim=0)
            bt = torch.stack([b[t], b[t]], dim=0)
            ot = causal_wy_decode_step(
                yt, at, bt, A_log, dt_bias,
                state=st, e_pool=e_pitched,
                tail_rows=trows, state_rows=srows, pos_table=st.pos,
                advance_pos=True,
                sched_commit_first=(t % 2 == 0),
            )
            outs_d.append(ot[1])
        o_d = torch.stack(outs_d, dim=0)
        assert int(st.pos[0].item()) == 0 and int(st.pos[2].item()) == L
        assert _diff_bits(o_p, o_d) == 0, f"P != D at (Hk={Hk},Hv={Hv},L={L})"
        assert _diff_bits(e_p[0], e_pitched[3]) == 0, f"E_P != E_D at (Hk={Hk},Hv={Hv},L={L})"
        # Null row 0 must remain untouched zeros.
        assert float(e_pitched[0].abs().max().item()) == 0.0
        assert float(st.H_pool[0].abs().max().item()) == 0.0

    # 4. Mid-chunk split: Prefill(0..93) -> Decode(93..150 crossing 128) -> Prefill(150..220) -> Decode(220..260)
    L_tot = 260
    y, a, b, A_log, dt_bias = _make_gdn_inputs(L_tot, Hk, Hv, device=dev, seed=777, dt_bias_dtype=dt_bias_dtype)
    cu_tot = torch.tensor([0, L_tot], dtype=torch.int32, device=dev)
    e_ref = torch.zeros((1, Hv, 128, 128), dtype=torch.float32, device=dev)
    o_ref, _ = causal_wy_prefill_varlen(
        a=a, b=b, A_log=A_log, dt_bias=dt_bias, cu_seqlens=cu_tot,
        Hk=Hk, Hv=Hv, y=y, lens_host=[L_tot], out_E=e_ref,
    )
    e_sp = torch.zeros((3, Hv, 128, 128), dtype=torch.float32, device=dev)
    st_sp = CausalWyDecodeState.allocate(3, Hk=Hk, Hv=Hv, device=dev, e_pool=e_sp)
    r1 = torch.tensor([1], dtype=torch.int64, device=dev)
    sr1 = torch.tensor([2], dtype=torch.int64, device=dev)
    sr1_i32 = sr1.to(torch.int32)
    # Segment A: Prefill [0, 93)
    o_a, _ = causal_wy_prefill_varlen(
        a=a[:93], b=b[:93], A_log=A_log, dt_bias=dt_bias,
        cu_seqlens=torch.tensor([0, 93], dtype=torch.int32, device=dev),
        Hk=Hk, Hv=Hv, y=y[:93], lens_host=[93],
        out_E=e_sp, state_rows=sr1, tail_rows=r1, tail_state=st_sp,
    )
    st_sp.pos[1] = 93
    # Segment B: Decode [93, 128) closing chunk 1 inline at j==63
    o_b = torch.cat([
        causal_wy_decode_step(
            y[t : t + 1], a[t : t + 1], b[t : t + 1], A_log, dt_bias,
            state=st_sp, e_pool=e_sp, tail_rows=r1, state_rows=sr1_i32, pos_table=st_sp.pos, advance_pos=True,
        )
        for t in range(93, 128)
    ], dim=0)
    # Segment C: Continuation Prefill [128, 220) starting from E_128
    o_c, _ = causal_wy_prefill_varlen(
        a=a[128:220], b=b[128:220], A_log=A_log, dt_bias=dt_bias,
        cu_seqlens=torch.tensor([0, 92], dtype=torch.int32, device=dev),
        Hk=Hk, Hv=Hv, y=y[128:220], lens_host=[92],
        initial_E=e_sp, out_E=e_sp, state_rows=sr1,
        has_initial_state=torch.tensor([1], dtype=torch.int32, device=dev),
        tail_rows=r1, tail_state=st_sp,
    )
    st_sp.pos[1] = 220
    # Segment D: Decode [220, 260) crossing 256 inline
    o_d2 = torch.cat([
        causal_wy_decode_step(
            y[t : t + 1], a[t : t + 1], b[t : t + 1], A_log, dt_bias,
            state=st_sp, e_pool=e_sp, tail_rows=r1, state_rows=sr1_i32, pos_table=st_sp.pos, advance_pos=True,
        )
        for t in range(220, L_tot)
    ], dim=0)
    o_split = torch.cat([o_a, o_b, o_c, o_d2], dim=0)
    assert _diff_bits(o_ref, o_split) == 0, f"Split != Full at (Hk={Hk},Hv={Hv})"
    assert _diff_bits(e_ref[0], e_sp[2]) == 0, f"Split E != Full E at (Hk={Hk},Hv={Hv})"

    # 5. Ragged varlen batch [1, 17, 64, 65, 193] vs independent single-seq prefills
    lens = [1, 17, 64, 65, 193]
    ys, as_, bs_ = [], [], []
    o_singles, e_singles = [], []
    for idx, sl in enumerate(lens):
        yi, ai, bi, _, _ = _make_gdn_inputs(sl, Hk, Hv, device=dev, seed=900 + idx, dt_bias_dtype=dt_bias_dtype)
        ys.append(yi); as_.append(ai); bs_.append(bi)
        ei = torch.zeros((1, Hv, 128, 128), dtype=torch.float32, device=dev)
        oi, _ = causal_wy_prefill_varlen(
            a=ai, b=bi, A_log=A_log, dt_bias=dt_bias,
            cu_seqlens=torch.tensor([0, sl], dtype=torch.int32, device=dev),
            Hk=Hk, Hv=Hv, y=yi, lens_host=[sl], out_E=ei,
        )
        o_singles.append(oi); e_singles.append(ei[0])
    cu_v = torch.tensor([0, 1, 18, 82, 147, 340], dtype=torch.int32, device=dev)
    e_var = torch.zeros((len(lens) + 1, Hv, 128, 128), dtype=torch.float32, device=dev)
    srows_v = torch.arange(1, len(lens) + 1, dtype=torch.int64, device=dev)
    o_var, _ = causal_wy_prefill_varlen(
        a=torch.cat(as_, dim=0), b=torch.cat(bs_, dim=0), A_log=A_log, dt_bias=dt_bias,
        cu_seqlens=cu_v, Hk=Hk, Hv=Hv, y=torch.cat(ys, dim=0), lens_host=lens,
        out_E=e_var, state_rows=srows_v,
    )
    assert _diff_bits(o_var, torch.cat(o_singles, dim=0)) == 0
    assert _diff_bits(e_var[1:], torch.stack(e_singles, dim=0)) == 0


@pytest.mark.full
@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.gate1
@pytest.mark.parametrize("L", [1025, 8193, 16385])
def test_causal_wy_plus1_lengths_zero_ulp_p_equals_f_equals_split(L: int):
    if not torch.cuda.is_available() or not is_sm100():
        pytest.skip("SM100/B200 CUDA required")
    dev = torch.device("cuda", torch.cuda.current_device())
    Hk, Hv = 16, 32
    y, a, b, A_log, dt_bias = _make_gdn_inputs(L, Hk, Hv, device=dev, seed=3000 + L)
    cu = torch.tensor([0, L], dtype=torch.int32, device=dev)
    e_p = torch.zeros((1, Hv, 128, 128), dtype=torch.float32, device=dev)
    o_p, _ = causal_wy_prefill_varlen(
        a=a, b=b, A_log=A_log, dt_bias=dt_bias, cu_seqlens=cu, Hk=Hk, Hv=Hv, y=y, lens_host=[L], out_E=e_p,
    )
    q, k, v = _split_y(y, Hk, Hv)
    o_f = chunk_synced.gdn_native_chunk_synced_fwd(q, k, v, a, b, A_log, dt_bias, cu_seqlens=cu, chunk_size=64)
    assert _diff_bits(o_p, o_f[0]) == 0
    # Split at chunk boundary L - 1 -> decode the +1 tail token
    cut = L - 1
    e_s = torch.zeros((2, Hv, 128, 128), dtype=torch.float32, device=dev)
    st = CausalWyDecodeState.allocate(2, Hk=Hk, Hv=Hv, device=dev, e_pool=e_s)
    r1 = torch.tensor([1], dtype=torch.int64, device=dev)
    o_head, _ = causal_wy_prefill_varlen(
        a=a[:cut], b=b[:cut], A_log=A_log, dt_bias=dt_bias,
        cu_seqlens=torch.tensor([0, cut], dtype=torch.int32, device=dev),
        Hk=Hk, Hv=Hv, y=y[:cut], lens_host=[cut],
        out_E=e_s, state_rows=r1, tail_rows=r1, tail_state=st,
    )
    st.pos[1] = cut
    o_last = causal_wy_decode_step(
        y[cut:], a[cut:], b[cut:], A_log, dt_bias,
        state=st, e_pool=e_s, tail_rows=r1, state_rows=r1.to(torch.int32), pos_table=st.pos, advance_pos=True,
    )
    assert _diff_bits(o_p, torch.cat([o_head, o_last], dim=0)) == 0
    assert _diff_bits(e_p[0], e_s[1]) == 0


@pytest.mark.full
@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.gate1
def test_causal_wy_262k_int64_and_slab_equivalence():
    if not torch.cuda.is_available() or not is_sm100():
        pytest.skip("SM100/B200 CUDA required")
    dev = torch.device("cuda", torch.cuda.current_device())
    # 1. Exact slab equivalence on non-aligned 65537 (slab_L=32768 vs slab_L=65536)
    Hk, Hv = 16, 32
    y1, a1, b1, A_log, dt_bias = _make_gdn_inputs(65537, Hk, Hv, device=dev, seed=4242)
    cu1 = torch.tensor([0, 65537], dtype=torch.int32, device=dev)
    e32 = torch.zeros((1, Hv, 128, 128), dtype=torch.float32, device=dev)
    e64 = torch.zeros((1, Hv, 128, 128), dtype=torch.float32, device=dev)
    o32, _ = causal_wy_prefill_varlen(
        a=a1, b=b1, A_log=A_log, dt_bias=dt_bias, cu_seqlens=cu1, Hk=Hk, Hv=Hv, y=y1, lens_host=[65537],
        out_E=e32, slab_L=32768,
    )
    o64, _ = causal_wy_prefill_varlen(
        a=a1, b=b1, A_log=A_log, dt_bias=dt_bias, cu_seqlens=cu1, Hk=Hk, Hv=Hv, y=y1, lens_host=[65537],
        out_E=e64, slab_L=65536,
    )
    assert _diff_bits(o32, o64) == 0 and _diff_bits(e32, e64) == 0
    del y1, a1, b1, o32, o64, e32, e64

    # 2. Full 262K (262144) int64 addressing at Qwen3.8 full-head geometry (Hk=16, Hv=48, 262144*10240 > 2^31)
    Hk38, Hv38 = 16, 48
    L = 262144
    y2, a2, b2, A_log38, dt_bias38 = _make_gdn_inputs(L, Hk38, Hv38, device=dev, seed=262144, dt_bias_dtype=torch.float32)
    cu2 = torch.tensor([0, L], dtype=torch.int32, device=dev)
    e_a = torch.zeros((1, Hv38, 128, 128), dtype=torch.float32, device=dev)
    e_b = torch.zeros((1, Hv38, 128, 128), dtype=torch.float32, device=dev)
    o_a, _ = causal_wy_prefill_varlen(
        a=a2, b=b2, A_log=A_log38, dt_bias=dt_bias38, cu_seqlens=cu2, Hk=Hk38, Hv=Hv38, y=y2, lens_host=[L],
        out_E=e_a, slab_L=32768,
    )
    o_b, _ = causal_wy_prefill_varlen(
        a=a2, b=b2, A_log=A_log38, dt_bias=dt_bias38, cu_seqlens=cu2, Hk=Hk38, Hv=Hv38, y=y2, lens_host=[L],
        out_E=e_b, slab_L=65536,
    )
    assert torch.isfinite(o_a).all() and torch.isfinite(e_a).all()
    assert _diff_bits(o_a, o_b) == 0 and _diff_bits(e_a, e_b) == 0


# ============================================================================
# SM100 GPU Tests: Gate 2 Forward & Training Backward Parity
# ============================================================================
@pytest.mark.full
@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.gate2
@pytest.mark.parametrize("Hk,Hv,L", [(16, 32, 193), (16, 32, 1025), (16, 48, 1025)])
def test_causal_wy_gate2_forward_and_training_backward(Hk: int, Hv: int, L: int):
    if not torch.cuda.is_available() or not is_sm100():
        pytest.skip("SM100/B200 CUDA required")
    dev = torch.device("cuda", torch.cuda.current_device())
    y, a, b, A_log, dt_bias = _make_gdn_inputs(L, Hk, Hv, device=dev, seed=555 + L, dt_bias_dtype=torch.float32)
    q, k, v = _split_y(y, Hk, Hv)
    cu = torch.tensor([0, L], dtype=torch.int32, device=dev)
    do = (torch.randn((1, L, Hv, 128), device=dev, dtype=torch.float32) * 0.5).to(torch.bfloat16)

    # Candidate autograd (Causal-WY forward + SM100 backward)
    q_c = q.clone().detach().requires_grad_(True)
    k_c = k.clone().detach().requires_grad_(True)
    v_c = v.clone().detach().requires_grad_(True)
    a_c = a.clone().detach().requires_grad_(True)
    b_c = b.clone().detach().requires_grad_(True)
    al_c = A_log.clone().detach().requires_grad_(True)
    db_c = dt_bias.clone().detach().requires_grad_(True)
    o_c = gdn_ops.gdn_native_chunk_synced(q_c, k_c, v_c, a_c, b_c, al_c, db_c, cu_seqlens=cu)
    o_c.backward(do)

    # FP32 reference autograd via _eager_native_composition
    q_r = q.clone().detach().requires_grad_(True)
    k_r = k.clone().detach().requires_grad_(True)
    v_r = v.clone().detach().requires_grad_(True)
    a_r = a.clone().detach().requires_grad_(True)
    b_r = b.clone().detach().requires_grad_(True)
    al_r = A_log.clone().detach().requires_grad_(True)
    db_r = dt_bias.clone().detach().requires_grad_(True)
    o_r = gdn_ops._eager_native_composition(q_r, k_r, v_r, a_r, b_r, al_r, db_r, cu, 64)
    o_r.backward(do)

    assert _cos(o_c, o_r) >= 0.99998, f"fwd cos={_cos(o_c, o_r)}"
    for name, gc, gr in (
        ("dq", q_c.grad, q_r.grad),
        ("dk", k_c.grad, k_r.grad),
        ("dv", v_c.grad, v_r.grad),
        ("da", a_c.grad, a_r.grad),
        ("db", b_c.grad, b_r.grad),
        ("dA_log", al_c.grad, al_r.grad),
        ("ddt_bias", db_c.grad, db_r.grad),
    ):
        c = _cos(gc, gr)
        assert c >= 0.9999, f"bwd {name} cos={c} at (Hk={Hk},Hv={Hv},L={L})"


# ============================================================================
# SM100 GPU Tests: Changed-Input CUDA Graph Replay + Staggered j=0..63
# ============================================================================
@pytest.mark.full
@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.gate1
@pytest.mark.parametrize("N", [64, 96])
def test_causal_wy_decode_changed_input_cudagraph_and_staggered_j(N: int):
    if not torch.cuda.is_available() or not is_sm100():
        pytest.skip("SM100/B200 CUDA required")
    dev = torch.device("cuda", torch.cuda.current_device())
    Hk, Hv = 16, 32

    y1, a1, b1, A_log, dt_bias = _make_gdn_inputs(N, Hk, Hv, device=dev, seed=8100 + N)
    y2, a2, b2, _, _ = _make_gdn_inputs(N, Hk, Hv, device=dev, seed=8200 + N)
    state0 = (torch.randn((N, Hv, 128, 128), device=dev, dtype=torch.float32) * 0.1)
    h0 = state0.to(torch.bfloat16).contiguous()

    # Check staggered j = 0..63 with zero prefix produces 0-ULP identical O to j = 0
    e_j0 = torch.zeros((N + 1, Hv, 128, 128), dtype=torch.float32, device=dev)
    e_j0[1:].copy_(state0)
    st_j0 = CausalWyDecodeState.allocate(N + 1, Hk=Hk, Hv=Hv, device=dev, e_pool=e_j0)
    st_j0.H_pool[1:].copy_(h0)
    rows = torch.arange(1, N + 1, dtype=torch.int64, device=dev)
    rows_null = rows.clone()
    rows_null[0] = 0  # exercise null padding row inside CUDA Graph
    srows_null = rows_null.to(torch.int32)
    o_j0 = causal_wy_decode_step(
        y1, a1, b1, A_log, dt_bias,
        state=st_j0, e_pool=e_j0, tail_rows=rows_null, state_rows=srows_null, pos_table=st_j0.pos, advance_pos=False,
    )

    pos_init = torch.zeros(N + 1, dtype=torch.int64, device=dev)
    pos_init[1:] = torch.arange(N, dtype=torch.int64, device=dev) % 64

    # Graph state vs Eager state
    e_g = torch.zeros((N + 1, Hv, 128, 128), dtype=torch.float32, device=dev)
    st_g = CausalWyDecodeState.allocate(N + 1, Hk=Hk, Hv=Hv, device=dev, e_pool=e_g)
    y_buf, a_buf, b_buf = y1.clone(), a1.clone(), b1.clone()
    out_buf = torch.empty((N, Hv, 128), dtype=torch.bfloat16, device=dev)

    # Warmup
    e_g[1:].copy_(state0); st_g.H_pool[1:].copy_(h0); st_g.pos.copy_(pos_init)
    o_stag = causal_wy_decode_step(
        y_buf, a_buf, b_buf, A_log, dt_bias,
        state=st_g, e_pool=e_g, tail_rows=rows_null, state_rows=srows_null, pos_table=st_g.pos,
        output=out_buf, advance_pos=True,
    )
    assert _diff_bits(o_stag[1:], o_j0[1:]) == 0, "Staggered j=0..63 with zero prefix must be 0-ULP vs j=0"
    torch.cuda.synchronize()

    # Capture
    e_g[1:].copy_(state0); st_g.H_pool[1:].copy_(h0); st_g.pos.copy_(pos_init)
    g_cap = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_cap):
        causal_wy_decode_step(
            y_buf, a_buf, b_buf, A_log, dt_bias,
            state=st_g, e_pool=e_g, tail_rows=rows_null, state_rows=srows_null, pos_table=st_g.pos,
            output=out_buf, advance_pos=True,
        )

    # Replay with CHANGED inputs y2, a2, b2
    y_buf.copy_(y2); a_buf.copy_(a2); b_buf.copy_(b2)
    e_g[1:].copy_(state0); st_g.H_pool[1:].copy_(h0); st_g.pos.copy_(pos_init)
    g_cap.replay()
    torch.cuda.synchronize()

    # Eager reference on y2, a2, b2
    e_ref = torch.zeros((N + 1, Hv, 128, 128), dtype=torch.float32, device=dev)
    e_ref[1:].copy_(state0)
    st_ref = CausalWyDecodeState.allocate(N + 1, Hk=Hk, Hv=Hv, device=dev, e_pool=e_ref)
    st_ref.H_pool[1:].copy_(h0); st_ref.pos.copy_(pos_init)
    o_ref = causal_wy_decode_step(
        y2, a2, b2, A_log, dt_bias,
        state=st_ref, e_pool=e_ref, tail_rows=rows_null, state_rows=srows_null, pos_table=st_ref.pos, advance_pos=True,
    )
    assert _diff_bits(out_buf[1:], o_ref[1:]) == 0
    assert _diff_bits(e_g, e_ref) == 0
    assert _diff_bits(st_g.H_pool, st_ref.H_pool) == 0
    assert torch.equal(st_g.pos, st_ref.pos)


@pytest.mark.full
@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.gate1
def test_causal_wy_prefill_changed_input_cudagraph():
    if not torch.cuda.is_available() or not is_sm100():
        pytest.skip("SM100/B200 CUDA required")
    dev = torch.device("cuda", torch.cuda.current_device())
    Hk, Hv, L = 16, 32, 1025
    y1, a1, b1, A_log, dt_bias = _make_gdn_inputs(L, Hk, Hv, device=dev, seed=9101)
    y2, a2, b2, _, _ = _make_gdn_inputs(L, Hk, Hv, device=dev, seed=9102)
    q1, k1, v1 = _split_y(y1, Hk, Hv)
    q2, k2, v2 = _split_y(y2, Hk, Hv)
    cu = torch.tensor([0, L], dtype=torch.int32, device=dev)

    q_b, k_b, v_b, a_b, b_b = q1.clone(), k1.clone(), v1.clone(), a1.clone(), b1.clone()
    # Warmup
    _ = causal_wy_prefill_fwd(q_b, k_b, v_b, a_b, b_b, A_log, dt_bias, cu_seqlens=cu, lens_host=[L])
    torch.cuda.synchronize()

    g_cap = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_cap):
        o_cap = causal_wy_prefill_fwd(q_b, k_b, v_b, a_b, b_b, A_log, dt_bias, cu_seqlens=cu, lens_host=[L])

    q_b.copy_(q2); k_b.copy_(k2); v_b.copy_(v2); a_b.copy_(a2); b_b.copy_(b2)
    g_cap.replay()
    torch.cuda.synchronize()

    o_ref = causal_wy_prefill_fwd(q2, k2, v2, a2, b2, A_log, dt_bias, cu_seqlens=cu, lens_host=[L])
    assert _diff_bits(o_cap, o_ref) == 0


# ============================================================================
# SM100 GPU State-Machine Lifecycle Test (ChunkSyncedGDN post-conv + decode)
# ============================================================================
@pytest.mark.full
@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.gate1
def test_chunk_synced_gdn_causal_wy_lifecycle_zero_ulp():
    if not torch.cuda.is_available() or not is_sm100():
        pytest.skip("SM100/B200 CUDA required")
    dev = torch.device("cuda", torch.cuda.current_device())
    Hk, Hv, L = 4, 12, 160
    conv_d = (2 * Hk + Hv) * 128
    y, a, b, A_log, dt_bias = _make_gdn_inputs(L, Hk, Hv, device=dev, seed=6006)
    cw = torch.randn((conv_d, 4), device=dev, dtype=torch.bfloat16) * 0.1
    cb = torch.zeros((conv_d,), device=dev, dtype=torch.bfloat16)

    st = chunk_synced_state.ChunkSyncedGDN(
        capacity=8, chunk_size=64,
        conv_weight=cw, conv_bias=cb, A_log=A_log, dt_bias=dt_bias,
        num_k_heads=Hk, head_k_dim=128, num_v_heads=Hv, head_v_dim=128,
        activation="silu", dtype=torch.bfloat16, device=dev,
    )
    assert st._causal_wy_mode is True and st._cwy_state is not None
    # Verify Causal-WY HBM compaction: legacy CPR tensors alias Causal-WY / entry tensors.
    assert st.ssm_state is st.entry_state
    assert st.k_buf.data_ptr() == st._cwy_state.k_buf.data_ptr()
    assert st.v_buf.data_ptr() == st._cwy_state.vb_buf.data_ptr()
    assert st.g_buf.data_ptr() == st._cwy_state.g_buf.data_ptr()
    assert st.b_buf.data_ptr() == st._cwy_state.b_buf.data_ptr()

    # Full-sequence reference via _prefill_causal_wy_post_conv on row 1
    o_full, _ = st._prefill_causal_wy_post_conv(
        y, a, b,
        rows=[1], rows_t=torch.tensor([1], dtype=torch.long, device=dev),
        state_rows_t=torch.tensor([1], dtype=torch.long, device=dev),
        qsl=[0, L], pos0=[0], lens=[L], is_cont=[False],
        fresh_rows=[1],
    )
    e_full = st.entry_state[1].clone()

    # Split lifecycle on row 2: prefill [0, 50) -> mid-chunk continuation prefill [50, 140) -> decode [140, 160)
    o1, _ = st._prefill_causal_wy_post_conv(
        y[:50], a[:50], b[:50],
        rows=[2], rows_t=torch.tensor([2], dtype=torch.long, device=dev),
        state_rows_t=torch.tensor([2], dtype=torch.long, device=dev),
        qsl=[0, 50], pos0=[0], lens=[50], is_cont=[False],
        fresh_rows=[2],
    )
    o2, _ = st._prefill_causal_wy_post_conv(
        y[50:140], a[50:140], b[50:140],
        rows=[2], rows_t=torch.tensor([2], dtype=torch.long, device=dev),
        state_rows_t=torch.tensor([2], dtype=torch.long, device=dev),
        qsl=[0, 90], pos0=[50], lens=[90], is_cont=[True],
        fresh_rows=[],
    )
    r2 = torch.tensor([2], dtype=torch.int64, device=dev)
    o3 = torch.cat([
        causal_wy_decode_step(
            y[t : t + 1], a[t : t + 1], b[t : t + 1], A_log, dt_bias,
            state=st._cwy_state, e_pool=st.entry_state,
            tail_rows=r2, state_rows=r2.to(torch.int32), pos_table=st.pos, advance_pos=True,
        )
        for t in range(140, L)
    ], dim=0)
    assert _diff_bits(o_full, torch.cat([o1, o2, o3], dim=0)) == 0
    assert _diff_bits(e_full, st.entry_state[2]) == 0


def test_chunk_synced_host_resync_noop_in_causal_wy_mode() -> None:
    """ChunkSyncedGDN.host_resync() and _resync() must never run legacy CPR resync in Causal-WY mode."""
    from invariant_kernel.kernels.gdn.chunk_synced_state import ChunkSyncedGDN

    st = object.__new__(ChunkSyncedGDN)
    st._causal_wy_mode = True
    st.chunk_size = 64
    st._slot2row = {7: 2}
    st._entry_pos = {}
    resync_called = False

    def _forbid_resync(_rows):
        nonlocal resync_called
        resync_called = True
        raise AssertionError("legacy CPR _resync() must not be called in Causal-WY mode")

    st._resync = _forbid_resync
    assert ChunkSyncedGDN.host_resync(st, [(7, 64), (7, 128), (7, 65)]) == 0
    assert not resync_called
    assert st._entry_pos == {2: 128}
    # Direct _resync() guard is also a safe no-op.
    ChunkSyncedGDN._resync(st, [2])


def test_publish_native_prefill_boundaries_allows_dummy_none_when_pages_unbound() -> None:
    """Dummy capture (None, (False, ...)) must short-circuit even when prefix pages are unbound."""
    from invariant_kernel.kernels.gdn.chunk_synced_state import ChunkSyncedGDN

    st = object.__new__(ChunkSyncedGDN)
    st._native_prefix_cache = True
    st._prefix_pages_bound = lambda: False
    # Must return cleanly without raising RuntimeError("native prefix-cache pages are not bound").
    ChunkSyncedGDN._publish_native_prefill_boundaries(
        st,
        rows=[1],
        pos0=[0],
        lens=[4],
        qsl=[0, 4],
        x=None,
        conv_before=None,
        finals=None,
        cache_state_indices=(None, (False,)),
        materialized_cache_state_indices=None,
        pass_seqs=[],
        prev_finals=None,
    )


def test_cs_sleep_reset_layer_clears_published_pos() -> None:
    """cs_sleep._reset_layer() must clear _published_pos across sleep/wake cycles."""
    import torch
    from invariant_kernel.kernels.gdn.cs_sleep import _reset_layer

    class _DummyLayer:
        def __init__(self):
            self._slot2row = {1: 1}
            self._row2slot = {1: 1}
            self._entry_pos = {1: 64}
            self._row_pos = {1: 64}
            self._published_pos = {1: 832}
            self.pos = torch.zeros((4,), dtype=torch.int64)

    ly = _DummyLayer()
    _reset_layer(ly, zero_arena=False)
    assert ly._published_pos == {}
    assert ly._entry_pos == {}
    assert ly._row_pos == {}


def test_v2_prefill_indices_contiguous_suffix_matches_vllm_v2() -> None:
    """v2_prefill_indices must match vLLM V2 contiguous-suffix split_decodes_and_prefills."""
    from invariant_kernel.integrations.vllm.qwen3_8.prefix_cache import v2_prefill_indices

    # [A(q=1,pos=0), B(q=1,pos=832), C(q=832,pos=0)]: A is first prefill, so B & C are in suffix.
    assert v2_prefill_indices([1, 1, 832], [0, 832, 0], 3) == [0, 1, 2]
    # Pure decodes followed by prefills:
    assert v2_prefill_indices([1, 1, 1, 64], [10, 832, 0, 0], 4) == [2, 3]
    # Pure decodes:
    assert v2_prefill_indices([1, 1], [10, 832], 2) == []


def test_eval_checkpoint_qwen38_chunked_prefill_no_whole_prefill_scheduler() -> None:
    """eval_checkpoint.py must not pair enable_chunked_prefill=True with WholePrefillAsyncScheduler."""
    from tools.release.eval_checkpoint import build_vllm_engine_plan

    plan = build_vllm_engine_plan(
        model_path="./models/Qwen3.8-Flash-Next",
        model_profile="qwen38",
        arm="invariant",
        tp_size=4,
        max_model_len=8192,
        max_num_seqs=96,
        max_num_batched_tokens=16384,
        gpu_memory_utilization=0.75,
        cudagraph_mode="FULL_AND_PIECEWISE",
        multimodal=False,
    )
    ek = plan["engine_kwargs"]
    assert ek["enable_chunked_prefill"] is True
    assert "scheduler_cls" not in ek


@pytest.mark.full
@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.gate1
@pytest.mark.parametrize(
    "Hk,Hv,dt_bias_dtype",
    [
        (16, 32, torch.bfloat16),
        (4, 12, torch.bfloat16),
        (16, 48, torch.float32),
    ],
)
def test_stage2_vsplit_bv32_bv64_zero_ulp_vs_bv128_decode_and_slab_reuse(
    Hk: int, Hv: int, dt_bias_dtype: torch.dtype
):
    """Exact 0-ULP bit identity across Stage 2 BV=32/64/128, open-tail j<63, decode continuation, and packed slabbing."""
    if not torch.cuda.is_available() or not is_sm100():
        pytest.skip("SM100/B200 CUDA required")
    dev = torch.device("cuda", torch.cuda.current_device())

    # 1. Single-sequence with initial_E (pitched) + open tail (j < 63): BV=32 == BV=64 == BV=128
    for L in (1, 17, 63, 64, 65, 193, 513):
        y, a, b, A_log, dt_bias = _make_gdn_inputs(L, Hk, Hv, device=dev, seed=7100 + L, dt_bias_dtype=dt_bias_dtype)
        cu = torch.tensor([0, L], dtype=torch.int32, device=dev)
        e0_raw = torch.randn((3, Hv + 2, 128, 128), device=dev, dtype=torch.float32) * 0.05
        e0_pitched = e0_raw[:, :Hv]
        srow = torch.tensor([2], dtype=torch.int64, device=dev)
        trow = torch.tensor([1], dtype=torch.int64, device=dev)
        hinit = torch.tensor([1], dtype=torch.int32, device=dev)

        outs_by_bv = {}
        for bv in (128, 64, 32):
            e_out_raw = torch.zeros_like(e0_raw)
            e_out_p = e_out_raw[:, :Hv]
            st = CausalWyDecodeState.allocate(2, Hk=Hk, Hv=Hv, device=dev, e_pool=e_out_p)
            o_bv, _ = causal_wy_prefill_varlen(
                a=a, b=b, A_log=A_log, dt_bias=dt_bias, cu_seqlens=cu,
                Hk=Hk, Hv=Hv, y=y, lens_host=[L],
                initial_E=e0_pitched, out_E=e_out_p, state_rows=srow,
                has_initial_state=hinit, tail_rows=trow, tail_state=st,
                slab_L=None, stage2_bv=bv,
            )
            outs_by_bv[bv] = (o_bv, e_out_p[2].clone(), st.H_pool[1].clone(), st.d_buf[1].clone(), st, e_out_p)

        o_ref, e_ref, hp_ref, db_ref, _, _ = outs_by_bv[128]
        for bv in (64, 32):
            o_c, e_c, hp_c, db_c, _, _ = outs_by_bv[bv]
            assert _diff_bits(o_c, o_ref) == 0, f"O mismatch BV={bv} vs 128 at (Hk={Hk},Hv={Hv},L={L})"
            assert _diff_bits(e_c, e_ref) == 0, f"E mismatch BV={bv} vs 128 at (Hk={Hk},Hv={Hv},L={L})"
            assert _diff_bits(hp_c, hp_ref) == 0, f"H_pool mismatch BV={bv} vs 128 at (Hk={Hk},Hv={Hv},L={L})"
            if L % 64 != 0:
                assert _diff_bits(db_c[:, : L % 64], db_ref[:, : L % 64]) == 0, (
                    f"d_buf mismatch BV={bv} vs 128 at (Hk={Hk},Hv={Hv},L={L})"
                )

    # 2. Decode continuation from BV=32 & BV=64 open-tail (L_prefill=93 -> decode 93..160) == full BV=128
    L_tot, cut = 160, 93
    y, a, b, A_log, dt_bias = _make_gdn_inputs(L_tot, Hk, Hv, device=dev, seed=7500, dt_bias_dtype=dt_bias_dtype)
    e_full = torch.zeros((1, Hv, 128, 128), dtype=torch.float32, device=dev)
    o_full, _ = causal_wy_prefill_varlen(
        a=a, b=b, A_log=A_log, dt_bias=dt_bias,
        cu_seqlens=torch.tensor([0, L_tot], dtype=torch.int32, device=dev),
        Hk=Hk, Hv=Hv, y=y, lens_host=[L_tot], out_E=e_full, stage2_bv=128,
    )
    for bv in (64, 32):
        e_p = torch.zeros((2, Hv, 128, 128), dtype=torch.float32, device=dev)
        st = CausalWyDecodeState.allocate(2, Hk=Hk, Hv=Hv, device=dev, e_pool=e_p)
        r1 = torch.tensor([1], dtype=torch.int64, device=dev)
        o_pre, _ = causal_wy_prefill_varlen(
            a=a[:cut], b=b[:cut], A_log=A_log, dt_bias=dt_bias,
            cu_seqlens=torch.tensor([0, cut], dtype=torch.int32, device=dev),
            Hk=Hk, Hv=Hv, y=y[:cut], lens_host=[cut],
            out_E=e_p, state_rows=r1, tail_rows=r1, tail_state=st, stage2_bv=bv,
        )
        st.pos[1] = cut
        o_dec = torch.cat([
            causal_wy_decode_step(
                y[t : t + 1], a[t : t + 1], b[t : t + 1], A_log, dt_bias,
                state=st, e_pool=e_p, tail_rows=r1, state_rows=r1.to(torch.int32),
                pos_table=st.pos, advance_pos=True,
            )
            for t in range(cut, L_tot)
        ], dim=0)
        assert _diff_bits(torch.cat([o_pre, o_dec], dim=0), o_full) == 0, f"BV={bv} prefill+decode != full"
        assert _diff_bits(e_p[1], e_full[0]) == 0, f"BV={bv} prefill+decode E != full E"

    # 3. Packed varlen slabbing with workspace reuse (N > 1, mixed short + >slab_L sequences) across BV=32/64/128
    lens = [1, 17, 64, 65, 193, 257]
    T_pack = sum(lens)
    y_p, a_p, b_p, A_log_p, dt_bias_p = _make_gdn_inputs(T_pack, Hk, Hv, device=dev, seed=7700, dt_bias_dtype=dt_bias_dtype)
    cu_vals = [0]
    for sl in lens:
        cu_vals.append(cu_vals[-1] + sl)
    cu_p = torch.tensor(cu_vals, dtype=torch.int32, device=dev)
    e0_p = torch.randn((len(lens) + 1, Hv, 128, 128), device=dev, dtype=torch.float32) * 0.05
    srows_p = torch.arange(1, len(lens) + 1, dtype=torch.int64, device=dev)
    trows_p = torch.arange(1, len(lens) + 1, dtype=torch.int64, device=dev)
    hinit_p = torch.tensor([1, 0, 1, 0, 1, 1], dtype=torch.int32, device=dev)

    e_ref_p = torch.zeros_like(e0_p)
    st_ref_p = CausalWyDecodeState.allocate(len(lens) + 1, Hk=Hk, Hv=Hv, device=dev, e_pool=e_ref_p)
    o_ref_p, _ = causal_wy_prefill_varlen(
        a=a_p, b=b_p, A_log=A_log_p, dt_bias=dt_bias_p, cu_seqlens=cu_p,
        Hk=Hk, Hv=Hv, y=y_p, lens_host=lens,
        initial_E=e0_p, out_E=e_ref_p, state_rows=srows_p,
        has_initial_state=hinit_p, tail_rows=trows_p, tail_state=st_ref_p,
        slab_L=None, stage2_bv=128,
    )
    for bv in (32, 64, 128):
        e_sl = torch.zeros_like(e0_p)
        st_sl = CausalWyDecodeState.allocate(len(lens) + 1, Hk=Hk, Hv=Hv, device=dev, e_pool=e_sl)
        o_sl, _ = causal_wy_prefill_varlen(
            a=a_p, b=b_p, A_log=A_log_p, dt_bias=dt_bias_p, cu_seqlens=cu_p,
            Hk=Hk, Hv=Hv, y=y_p, lens_host=lens,
            initial_E=e0_p, out_E=e_sl, state_rows=srows_p,
            has_initial_state=hinit_p, tail_rows=trows_p, tail_state=st_sl,
            slab_L=128, stage2_bv=bv,
        )
        assert _diff_bits(o_sl, o_ref_p) == 0, f"Packed slabbed O mismatch BV={bv}"
        assert _diff_bits(e_sl[1:], e_ref_p[1:]) == 0, f"Packed slabbed E mismatch BV={bv}"
        assert _diff_bits(st_sl.H_pool[1:], st_ref_p.H_pool[1:]) == 0, f"Packed slabbed H_pool mismatch BV={bv}"
        for idx_s, sl in enumerate(lens):
            if sl % 64 != 0:
                r_s = idx_s + 1
                assert _diff_bits(st_sl.d_buf[r_s, :, : sl % 64], st_ref_p.d_buf[r_s, :, : sl % 64]) == 0


@pytest.mark.full
@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.gate1
@pytest.mark.parametrize("bv", [32, 64, 128])
def test_stage2_vsplit_changed_input_cudagraph_and_slab_replay(bv: int):
    if not torch.cuda.is_available() or not is_sm100():
        pytest.skip("SM100/B200 CUDA required")
    dev = torch.device("cuda", torch.cuda.current_device())
    Hk, Hv, L = 16, 32, 513
    y1, a1, b1, A_log, dt_bias = _make_gdn_inputs(L, Hk, Hv, device=dev, seed=9400 + bv)
    y2, a2, b2, _, _ = _make_gdn_inputs(L, Hk, Hv, device=dev, seed=9500 + bv)
    e0_1 = torch.randn((1, Hv, 128, 128), device=dev, dtype=torch.float32) * 0.05
    e0_2 = torch.randn((1, Hv, 128, 128), device=dev, dtype=torch.float32) * 0.05
    cu = torch.tensor([0, L], dtype=torch.int32, device=dev)

    y_b, a_b, b_b, e0_b = y1.clone(), a1.clone(), b1.clone(), e0_1.clone()
    out_cap = torch.empty((L, Hv, 128), dtype=torch.bfloat16, device=dev)
    e_cap = torch.empty((1, Hv, 128, 128), dtype=torch.float32, device=dev)

    # Warmup (exercises slab_L=256 workspace reuse across 3 slabs)
    causal_wy_prefill_varlen(
        a=a_b, b=b_b, A_log=A_log, dt_bias=dt_bias, cu_seqlens=cu,
        Hk=Hk, Hv=Hv, y=y_b, lens_host=[L],
        initial_E=e0_b, out_E=e_cap, out=out_cap, slab_L=256, stage2_bv=bv,
    )
    torch.cuda.synchronize()

    g_cap = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_cap):
        causal_wy_prefill_varlen(
            a=a_b, b=b_b, A_log=A_log, dt_bias=dt_bias, cu_seqlens=cu,
            Hk=Hk, Hv=Hv, y=y_b, lens_host=[L],
            initial_E=e0_b, out_E=e_cap, out=out_cap, slab_L=256, stage2_bv=bv,
        )

    y_b.copy_(y2); a_b.copy_(a2); b_b.copy_(b2); e0_b.copy_(e0_2)
    g_cap.replay()
    torch.cuda.synchronize()

    e_ref = torch.empty_like(e_cap)
    o_ref, _ = causal_wy_prefill_varlen(
        a=a2, b=b2, A_log=A_log, dt_bias=dt_bias, cu_seqlens=cu,
        Hk=Hk, Hv=Hv, y=y2, lens_host=[L],
        initial_E=e0_2, out_E=e_ref, slab_L=None, stage2_bv=128,
    )
    assert _diff_bits(out_cap, o_ref) == 0, f"CUDA Graph changed-input O mismatch BV={bv}"
    assert _diff_bits(e_cap, e_ref) == 0, f"CUDA Graph changed-input E mismatch BV={bv}"


@pytest.mark.full
@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.gate1
def test_packed_slabbing_empty_seq_zeroes_state_and_capture_bypasses(monkeypatch):
    if not torch.cuda.is_available() or not is_sm100():
        pytest.skip("SM100/B200 CUDA required")
    from invariant_kernel.kernels.gdn import causal_wy_prefill as cwy_mod

    dev = torch.device("cuda", torch.cuda.current_device())
    Hk, Hv = 16, 32
    lens = [193, 0, 193]
    T_pack = sum(lens)
    y, a, b, A_log, dt_bias = _make_gdn_inputs(T_pack, Hk, Hv, device=dev, seed=9601)
    cu = torch.tensor([0, 193, 193, 386], dtype=torch.int32, device=dev)
    e0 = torch.randn((4, Hv, 128, 128), device=dev, dtype=torch.float32) * 0.05
    srows = torch.tensor([1, 2, 3], dtype=torch.int64, device=dev)
    trows = torch.tensor([1, 2, 3], dtype=torch.int64, device=dev)
    hinit = torch.tensor([1, 0, 1], dtype=torch.int32, device=dev)

    # Non-slabbed oracle with poisoned e_ref / st_ref.H_pool
    e_ref = torch.full_like(e0, 77.0)
    st_ref = CausalWyDecodeState.allocate(4, Hk=Hk, Hv=Hv, device=dev, e_pool=e_ref)
    st_ref.H_pool.fill_(77.0)
    o_ref, _ = causal_wy_prefill_varlen(
        a=a, b=b, A_log=A_log, dt_bias=dt_bias, cu_seqlens=cu,
        Hk=Hk, Hv=Hv, y=y, lens_host=lens,
        initial_E=e0, out_E=e_ref, state_rows=srows,
        has_initial_state=hinit, tail_rows=trows, tail_state=st_ref,
        slab_L=None, stage2_bv=128,
    )

    # Slabbed path with poisoned outputs -> empty seq (si=1, row=2) must be explicitly zeroed
    e_sl = torch.full_like(e0, 77.0)
    st_sl = CausalWyDecodeState.allocate(4, Hk=Hk, Hv=Hv, device=dev, e_pool=e_sl)
    st_sl.H_pool.fill_(77.0)
    o_sl, _ = causal_wy_prefill_varlen(
        a=a, b=b, A_log=A_log, dt_bias=dt_bias, cu_seqlens=cu,
        Hk=Hk, Hv=Hv, y=y, lens_host=lens,
        initial_E=e0, out_E=e_sl, state_rows=srows,
        has_initial_state=hinit, tail_rows=trows, tail_state=st_sl,
        slab_L=128, stage2_bv=32,
    )
    assert _diff_bits(o_sl, o_ref) == 0
    assert _diff_bits(e_sl[1:], e_ref[1:]) == 0
    assert _diff_bits(st_sl.H_pool[1:], st_ref.H_pool[1:]) == 0
    assert torch.count_nonzero(e_sl[2]).item() == 0
    assert torch.count_nonzero(st_sl.H_pool[2]).item() == 0

    # Even with initial_E=None + save_tail=True, empty seq tail H_pool[2] & e_out[1] must be zeroed
    st_no_e0 = CausalWyDecodeState.allocate(4, Hk=Hk, Hv=Hv, device=dev)
    st_no_e0.H_pool.fill_(77.0)
    o_no_e0, e_no_e0 = causal_wy_prefill_varlen(
        a=a, b=b, A_log=A_log, dt_bias=dt_bias, cu_seqlens=cu,
        Hk=Hk, Hv=Hv, y=y, lens_host=lens,
        initial_E=None, tail_rows=trows, tail_state=st_no_e0,
        slab_L=128, stage2_bv=32,
    )
    assert e_no_e0 is not None and torch.count_nonzero(e_no_e0[1]).item() == 0
    assert torch.count_nonzero(st_no_e0.H_pool[2]).item() == 0

    # Under CUDA Graph capture, even with lens_host provided, slabbing must bypass cleanly
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(
        cwy_mod, "_plan_packed_slab_groups",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("slabbing must bypass under capture")),
    )
    e_cap = torch.full_like(e0, 77.0)
    st_cap = CausalWyDecodeState.allocate(4, Hk=Hk, Hv=Hv, device=dev, e_pool=e_cap)
    st_cap.H_pool.fill_(77.0)
    o_cap, _ = causal_wy_prefill_varlen(
        a=a, b=b, A_log=A_log, dt_bias=dt_bias, cu_seqlens=cu,
        Hk=Hk, Hv=Hv, y=y, lens_host=lens,
        initial_E=e0, out_E=e_cap, state_rows=srows,
        has_initial_state=hinit, tail_rows=trows, tail_state=st_cap,
        slab_L=128, stage2_bv=32,
    )
    assert _diff_bits(o_cap, o_ref) == 0
    assert _diff_bits(e_cap[1:], e_ref[1:]) == 0
    assert _diff_bits(st_cap.H_pool[1:], st_ref.H_pool[1:]) == 0
