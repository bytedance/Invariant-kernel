# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU contract & SM100 GPU Gate-2 / CUDA-Graph verification for native SM100 GDN backward."""

from __future__ import annotations

import ast
import math
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from invariant_kernel.kernels.common.arch import is_sm100
from invariant_kernel.kernels.gdn import (
    fla_backward as gdn_fla_backward,
    ops as gdn_ops,
    sm100_backward as gdn_sm100_backward,
)

KERNELS_DIR = Path(__file__).resolve().parents[2] / "src/invariant_kernel/kernels/gdn"


def test_sm100_backward_has_zero_tilelang_or_env_switches_and_uses_int64():
    src = (KERNELS_DIR / "sm100_backward.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("tilelang")
                assert not alias.name.startswith("fla")
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("tilelang")
            assert not node.module.startswith("fla")
    assert "os.environ" not in src
    assert "os.getenv" not in src
    assert "torch.arange" not in src

    jit_kernels = [
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef)
        and any("triton.jit" in ast.unparse(dec) for dec in n.decorator_list)
    ]
    assert len(jit_kernels) >= 12
    for fn in jit_kernels:
        body_src = ast.unparse(fn)
        assert "tl.int64" in body_src, f"{fn.name} must cast program_id / token offsets to tl.int64"
        for arg in fn.args.args:
            if arg.annotation and "constexpr" in ast.unparse(arg.annotation):
                assert arg.arg not in {"T", "n_rows", "n_chunks", "N"}, (
                    f"{fn.name} marks dynamic token/row count {arg.arg!r} as tl.constexpr"
                )


def test_no_duplicate_arch_or_stale_env_in_gdn_and_vendored_fla_kernels():
    assert not (KERNELS_DIR / "_arch.py").exists()
    for py_path in sorted(KERNELS_DIR.glob("*.py")):
        txt = py_path.read_text(encoding="utf-8")
        assert "BATCH_INVARIANT_QWEN35_GDN_PREFILL_STATE" not in txt

    for fla_file in ("l2norm.py", "op.py", "solve_tril.py", "utils.py"):
        txt = (KERNELS_DIR / "fla" / fla_file).read_text(encoding="utf-8")
        assert "os.environ" not in txt, f"fla/{fla_file} still reads os.environ"
        assert "os.getenv" not in txt, f"fla/{fla_file} still reads os.getenv"

    for fla_int64_file in ("chunk_delta_h.py", "chunk_scaled_dot_kkt.py", "cumsum.py", "solve_tril.py", "wy_fast.py"):
        txt = (KERNELS_DIR / "fla" / fla_int64_file).read_text(encoding="utf-8")
        assert "tl.load(cu_seqlens + i_n).to(tl.int64)" in txt, f"fla/{fla_int64_file} bos must be tl.int64"


@pytest.mark.parametrize("num_heads", [12, 32, 48])
def test_intra_cp_planner_wave_alignment_and_memoization(num_heads: int):
    gdn_sm100_backward._CP_PLAN_CACHE.clear()

    # Short 1K sequence (16 chunks < 32): stays single-partition (no CP overhead)
    p_short = gdn_sm100_backward.plan_intra_cp_bwd(None, 1024, num_heads, torch.device("cpu"))
    assert p_short.is_intra is False
    assert p_short.n_part == 1
    assert p_short.n_total_chunks == 16

    # Batched B=2, cu_seqlens=None memoization without GPU arange / D2H sync
    pb1 = gdn_sm100_backward.plan_intra_cp_bwd(None, 8192, num_heads, torch.device("cpu"), batch_size=2)
    pb2 = gdn_sm100_backward.plan_intra_cp_bwd(None, 8192, num_heads, torch.device("cpu"), batch_size=2)
    assert pb1 is pb2
    assert pb1.n_seq == 2
    assert pb1.n_total_chunks == 8192 // 64
    assert int(pb1.cp_cu[0]) == 0 and int(pb1.cp_cu[-1]) == 8192

    # Long 16K..262K sequences: splits into wave-aligned intra-CP partitions covering all tokens
    for T in (4096, 16384, 65536, 262144):
        plan = gdn_sm100_backward.plan_intra_cp_bwd(None, T, num_heads, torch.device("cpu"))
        assert plan.is_intra is True
        assert plan.n_part > 1
        assert plan.n_total_chunks == T // 64
        assert int(plan.cp_cu[0]) == 0 and int(plan.cp_cu[-1]) == T
        assert bool(plan.ht_mask_fwd[-1]) is True
        assert bool(plan.ht_mask_bwd[0]) is True
        assert not any(bool(x) for x in plan.ht_mask_fwd[:-1])
        assert not any(bool(x) for x in plan.ht_mask_bwd[1:])

    # Ragged packed cu_seqlens memoization check
    cu = torch.tensor([0, 137, 4200, 9000], dtype=torch.int32)
    p1 = gdn_sm100_backward.plan_intra_cp_bwd(cu, 9000, num_heads, torch.device("cpu"))
    p2 = gdn_sm100_backward.plan_intra_cp_bwd(cu, 9000, num_heads, torch.device("cpu"))
    assert p1 is p2
    expected_chunks = math.ceil(137 / 64) + math.ceil((4200 - 137) / 64) + math.ceil((9000 - 4200) / 64)
    assert p1.n_total_chunks == expected_chunks
    if p1.is_intra:
        assert int(p1.seq_map_r2c[0]) == 0 and int(p1.seq_map_r2c[-1]) == p1.n_part

    # Ragged packed cu_seqlens with long tail forces intra-CP and verifies seq_map_r2c
    cu_long = torch.tensor([0, 137, 4200, 24000], dtype=torch.int32)
    pl = gdn_sm100_backward.plan_intra_cp_bwd(cu_long, 24000, num_heads, torch.device("cpu"))
    assert pl.is_intra is True
    assert int(pl.seq_map_r2c[0]) == 0 and int(pl.seq_map_r2c[-1]) == pl.n_part

    # GQA-aware grouped-QK wave target (n_part=9 -> 144 CTAs = 1 B200 wave for Hg=16)
    if num_heads in (32, 48):
        p_grp = gdn_sm100_backward.plan_intra_cp_bwd(
            None, 262144, num_heads, torch.device("cpu"), num_kv_heads=16
        )
        assert p_grp.is_intra is True
        assert p_grp.n_part == 9


@pytest.mark.full
@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.gate2
def test_sm100_gdn_backward_gate2_and_changed_input_cudagraph():
    if not torch.cuda.is_available() or not is_sm100():
        pytest.skip("requires SM100 GPU")

    torch.manual_seed(2026)
    for T, cu_list, Hg, H, decay_mode in (
        (1024, None, 16, 32, "normal"),
        (1025, [0, 1025], 16, 32, "normal"),
        (193, [0, 193], 16, 32, "fast"),
        (1025, [0, 1025], 16, 48, "normal"),
        (4096, [0, 4096], 16, 48, "normal"),
        (4096, [0, 4096], 16, 48, "fast"),
        (4096, [0, 137, 4096], 16, 48, "slow"),
    ):
        q = torch.randn(1, T, Hg, 128, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(1, T, Hg, 128, device="cuda", dtype=torch.bfloat16)
        v = torch.randn(1, T, H, 128, device="cuda", dtype=torch.bfloat16)
        a = torch.randn(T, H, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(T, H, device="cuda", dtype=torch.bfloat16)
        if decay_mode == "slow":
            A_log = torch.full((H,), -4.0, device="cuda", dtype=torch.float32)
            dt_bias = torch.full((H,), -4.0, device="cuda", dtype=torch.float32)
        elif decay_mode == "fast":
            # Forces g_end < -200 per 64-token chunk, exercising fast-decay fallback & cancellation.
            A_log = torch.full((H,), 1.8, device="cuda", dtype=torch.float32)
            dt_bias = torch.full((H,), 1.0, device="cuda", dtype=torch.float32)
        else:
            A_log = torch.log(torch.empty(H, device="cuda").uniform_(1.0, 16.0))
            dt_bias = torch.randn(H, device="cuda", dtype=torch.float32) * 0.1
        do = torch.randn(1, T, H, 128, device="cuda", dtype=torch.bfloat16)
        cu = torch.tensor(cu_list, device="cuda", dtype=torch.int32) if cu_list is not None else None

        leaves = [t.detach().clone().requires_grad_(True) for t in (q, k, v, a, b, A_log, dt_bias)]
        with torch.enable_grad():
            o_ref = gdn_ops._eager_native_composition(*leaves, cu, 64)
            ref_grads = torch.autograd.grad(o_ref, leaves, do.float())

        cand_grads = gdn_fla_backward.fla_native_core_vjp(q, k, v, a, b, A_log, dt_bias, do, None, cu, 64)
        for nm, gr, gc in zip(("dq", "dk", "dv", "da", "db", "dA_log", "ddt_bias"), ref_grads, cand_grads):
            assert torch.isfinite(gc).all(), f"{nm} non-finite at T={T}, decay={decay_mode}"
            gr_f, gc_f = gr.to(gc.dtype).float(), gc.float()
            mae = (gr_f - gc_f).abs().mean().item()
            cos = F.cosine_similarity(gr_f.flatten(), gc_f.flatten(), dim=0).item()
            tol = 5e-2 if nm in ("dA_log", "ddt_bias") else (2e-3 if nm == "db" else 1e-3)
            assert cos > 0.9995 and mae < tol, f"{nm} failed (T={T}, {decay_mode}): mae={mae}, cos={cos}"

    # Verify changed-input CUDA Graph 0-ULP replay on the short-seq 2-CTA splitv path (T=1025, H=48).
    T_s, Hg_s, H_s = 1025, 16, 48
    qs = torch.randn(1, T_s, Hg_s, 128, device="cuda", dtype=torch.bfloat16)
    ks = torch.randn(1, T_s, Hg_s, 128, device="cuda", dtype=torch.bfloat16)
    vs = torch.randn(1, T_s, H_s, 128, device="cuda", dtype=torch.bfloat16)
    as_ = torch.randn(T_s, H_s, device="cuda", dtype=torch.bfloat16)
    bs = torch.randn(T_s, H_s, device="cuda", dtype=torch.bfloat16)
    Al_s = torch.log(torch.empty(H_s, device="cuda").uniform_(1.0, 16.0))
    dt_s = torch.randn(H_s, device="cuda", dtype=torch.float32) * 0.1
    dos = torch.randn(1, T_s, H_s, 128, device="cuda", dtype=torch.bfloat16)
    cu_s = torch.tensor([0, T_s], device="cuda", dtype=torch.int32)
    _ = gdn_sm100_backward.sm100_gdn_native_core_vjp(qs, ks, vs, as_, bs, Al_s, dt_s, dos, None, cu_s, 64)
    st = torch.cuda.Stream()
    st.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(st):
        gs = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gs):
            g_out = gdn_sm100_backward.sm100_gdn_native_core_vjp(
                qs, ks, vs, as_, bs, Al_s, dt_s, dos, None, cu_s, 64
            )
    torch.cuda.current_stream().wait_stream(st)
    qs.copy_(torch.randn_like(qs))
    ks.copy_(torch.randn_like(ks))
    vs.copy_(torch.randn_like(vs))
    dos.copy_(torch.randn_like(dos))
    gs.replay()
    torch.cuda.synchronize()
    e_out = gdn_sm100_backward.sm100_gdn_native_core_vjp(
        qs, ks, vs, as_, bs, Al_s, dt_s, dos, None, cu_s, 64
    )
    for gg, ge in zip(g_out, e_out):
        assert torch.equal(gg, ge)


@pytest.mark.full
@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.gate2
def test_sm100_gdn_backward_batched_b2_no_cu_seqlens_eager_and_cudagraph():
    if not torch.cuda.is_available() or not is_sm100():
        pytest.skip("requires SM100 GPU")

    torch.manual_seed(2027)
    B, T_per_b, Hg, H = 2, 2048, 16, 32
    q = torch.randn(B, T_per_b, Hg, 128, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(B, T_per_b, Hg, 128, device="cuda", dtype=torch.bfloat16)
    # Exercise non-bf16 (fp32) v in B > 1, cu_seqlens=None branch ([R2-P1-1])
    v = torch.randn(B, T_per_b, H, 128, device="cuda", dtype=torch.float32)
    a = torch.randn(B, T_per_b, H, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(B, T_per_b, H, device="cuda", dtype=torch.bfloat16)
    A_log = torch.log(torch.empty(H, device="cuda").uniform_(1.0, 16.0))
    dt_bias = torch.randn(H, device="cuda", dtype=torch.float32) * 0.1
    do = torch.randn(B, T_per_b, H, 128, device="cuda", dtype=torch.bfloat16)

    # Compare B=2, cu_seqlens=None against packed cu=[0, T_per_b, 2*T_per_b]
    cu_equiv = torch.tensor([0, T_per_b, 2 * T_per_b], device="cuda", dtype=torch.int32)
    g_batched = gdn_sm100_backward.sm100_gdn_native_core_vjp(
        q, k, v, a, b, A_log, dt_bias, do, None, None, 64
    )
    g_packed = gdn_sm100_backward.sm100_gdn_native_core_vjp(
        q.reshape(1, B * T_per_b, Hg, 128),
        k.reshape(1, B * T_per_b, Hg, 128),
        v.reshape(1, B * T_per_b, H, 128),
        a.reshape(B * T_per_b, H),
        b.reshape(B * T_per_b, H),
        A_log,
        dt_bias,
        do.reshape(1, B * T_per_b, H, 128),
        None,
        cu_equiv,
        64,
    )
    assert g_batched[2].dtype == torch.float32
    for gb, gp in zip(g_batched, g_packed):
        assert torch.equal(gb.reshape_as(gp), gp)

    # Verify cold + changed-input CUDA Graph capture & 0-ULP replay on B=2, cu_seqlens=None
    gdn_sm100_backward._CP_PLAN_CACHE.clear()
    # One warmup to compile Triton kernels, then clear plan cache so cold capture exercises CPU tuple path!
    gdn_sm100_backward._CP_PLAN_CACHE.clear()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            graph_out = gdn_sm100_backward.sm100_gdn_native_core_vjp(
                q, k, v, a, b, A_log, dt_bias, do, None, None, 64
            )
    torch.cuda.current_stream().wait_stream(s)

    # Mutate all inputs in place and verify 0-ULP replay vs eager!
    q.copy_(torch.randn_like(q))
    k.copy_(torch.randn_like(k))
    v.copy_(torch.randn_like(v))
    a.copy_(torch.randn_like(a))
    b.copy_(torch.randn_like(b))
    do.copy_(torch.randn_like(do))
    graph.replay()
    torch.cuda.synchronize()
    eager_after = gdn_sm100_backward.sm100_gdn_native_core_vjp(
        q, k, v, a, b, A_log, dt_bias, do, None, None, 64
    )
    for gg, ge in zip(graph_out, eager_after):
        assert torch.equal(gg, ge)

    # Also verify sm100_gdn_chunk_vjp with B=2, cu_seqlens=None under CUDA Graph
    g_prep = -F.softplus(a.float() + dt_bias).to(torch.float32) * A_log.exp()
    beta_prep = torch.sigmoid(b.float()).to(torch.bfloat16)
    qn = F.normalize(q.float(), dim=-1).to(torch.bfloat16)
    kn = F.normalize(k.float(), dim=-1).to(torch.bfloat16)
    _ = gdn_sm100_backward.sm100_gdn_chunk_vjp(qn, kn, v, g_prep, beta_prep, do, None, None, 64)
    gdn_sm100_backward._CP_PLAN_CACHE.clear()
    with torch.cuda.stream(s):
        graph2 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph2):
            chunk_graph_out = gdn_sm100_backward.sm100_gdn_chunk_vjp(
                qn, kn, v, g_prep, beta_prep, do, None, None, 64
            )
    torch.cuda.current_stream().wait_stream(s)
    do.copy_(torch.randn_like(do))
    graph2.replay()
    torch.cuda.synchronize()
    chunk_eager_after = gdn_sm100_backward.sm100_gdn_chunk_vjp(
        qn, kn, v, g_prep, beta_prep, do, None, None, 64
    )
    for gg, ge in zip(chunk_graph_out, chunk_eager_after):
        assert torch.equal(gg, ge)
