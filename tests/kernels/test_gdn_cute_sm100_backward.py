# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU contract and SM100 GPU Gate-2 / CUDA-Graph / 320K int64 tests for native CuTe GDN backward."""

from __future__ import annotations

import ast
import gc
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


def test_cute_sm100_backward_ast_and_hygiene_contract():
    cute_pkg = KERNELS_DIR / "cute_bwd"
    assert cute_pkg.is_dir()

    pkg_files = {
        name: cute_pkg / name
        for name in ("__init__.py", "common.py", "prepare_h.py", "fused_bwd.py", "kkt_solve.py")
    }
    for name, path in pkg_files.items():
        assert path.is_file(), f"Missing cute_bwd/{name}"

    all_paths = list(pkg_files.values())
    for path in all_paths:
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("tilelang"), path
                    assert not alias.name.startswith("fla"), path
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("tilelang"), path
                assert not node.module.startswith("fla"), path
        assert "os.environ" not in src, path
        assert "os.getenv" not in src, path

    # Each kernel module wires persistent AOT cache tracking both its own file and common.py,
    # and uses 64-bit token indexing.
    expected_classes = {
        "prepare_h.py": "class CutePrepareHSm100",
        "fused_bwd.py": "class CuteFusedGdrBwdSm100",
        "kkt_solve.py": "class CuteKktSolve64Sm100",
    }
    for mod_name, cls_decl in expected_classes.items():
        mod_src = pkg_files[mod_name].read_text(encoding="utf-8")
        assert cls_decl in mod_src, f"{mod_name} missing {cls_decl}"
        assert "load_or_compile_cute_aot" in mod_src, f"{mod_name} missing load_or_compile_cute_aot"
        assert "common.__file__" in mod_src, f"{mod_name} must include common.__file__ in AOT source_files"
        assert "Int64(" in mod_src, f"{mod_name} missing Int64 addressing"

    # Ensure sm100_backward dispatches directly to .cute_bwd on SM100 with no env switch and zero
    # superseded legacy SM100 Triton backward kernels remaining.
    bwd_src = (KERNELS_DIR / "sm100_backward.py").read_text(encoding="utf-8")
    assert "from .cute_bwd import" in bwd_src
    assert "if not is_sm100(qn):" in bwd_src
    assert "cute_kkt_solve_64_sm100" in bwd_src
    assert "cute_recompute_h_sm100" in bwd_src
    assert "cute_fused_gdr_bwd_sm100" in bwd_src
    for retired in (
        "_ungated_kkt_64_kernel",
        "_solve_16_from_kkt_kernel",
        "_merge_64_from_kkt_kernel",
        "_recompute_h_and_vp_kernel",
        "_pgdo_only_kernel",
        "_reverse_dhu_dv_kernel",
        "_reverse_dhu_dv_splitv_kernel",
        "_chunk_local_dqkwg_bwd_kernel",
    ):
        assert retired not in bwd_src, f"Retired SM100 Triton backward kernel {retired} still in sm100_backward.py"

    # Retired dead vendored FLA chunk-output files must remain deleted.
    assert not (KERNELS_DIR / "fla" / "chunk.py").exists()
    assert not (KERNELS_DIR / "fla" / "chunk_o.py").exists()


def test_gdn_mixed_training_cpu_contracts_and_autograd(monkeypatch):
    """CPU contracts for fused-y mixed training: signatures, dynamic strides, autograd & no-grad."""
    import inspect
    from invariant_kernel.kernels.gdn import chunk_synced as gdn_chunk_synced
    from invariant_kernel.kernels.gdn.cute_bwd import common as cute_bwd_common

    # 1. Existing _GdnNativeChunkSyncedAutograd signature stays untouched; new mixed sibling matches contract.
    assert list(inspect.signature(gdn_ops._GdnNativeChunkSyncedAutograd.forward).parameters) == [
        "ctx", "q", "k", "v", "a", "b", "A_log", "dt_bias", "cu_seqlens", "chunk_size",
    ]
    assert list(inspect.signature(gdn_ops._GdnNativeChunkSyncedMixedAutograd.forward).parameters) == [
        "ctx", "mixed", "a", "b", "A_log", "dt_bias", "Hk", "Hv", "cu_seqlens", "chunk_size",
    ]

    # 2. _mark_3d_strided uses mark_layout_dynamic(leading_dim=2) and bumped AOT cache keys.
    common_src = (KERNELS_DIR / "cute_bwd" / "common.py").read_text(encoding="utf-8")
    assert "mark_layout_dynamic(leading_dim=2)" in common_src
    prep_src = (KERNELS_DIR / "cute_bwd" / "prepare_h.py").read_text(encoding="utf-8")
    fused_src = (KERNELS_DIR / "cute_bwd" / "fused_bwd.py").read_text(encoding="utf-8")
    assert "gdn_cute_prepare_h_sm100_v3" in prep_src
    assert "gdn_cute_fused_bwd_sm100_v5" in fused_src

    # 3. _as_3d_heads preserves zero-copy strided views for mixed slices.
    mixed_cpu = torch.randn((17, (2 * 2 + 4) * 128), dtype=torch.bfloat16)
    v_strided_3d = mixed_cpu[:, 4 * 128 :].view(17, 4, 128)
    v_strided_4d = v_strided_3d.unsqueeze(0)
    assert cute_bwd_common._as_3d_heads(v_strided_3d, 4, 128) is v_strided_3d
    v_from_4d = cute_bwd_common._as_3d_heads(v_strided_4d, 4, 128)
    assert v_from_4d.shape == (17, 4, 128) and v_from_4d.stride() == (1024, 128, 1)
    assert v_from_4d.data_ptr() == v_strided_3d.data_ptr()

    # 4. sm100_gdn_mixed_eligible rejects CPU and invalid geometry cleanly.
    assert gdn_sm100_backward.sm100_gdn_mixed_eligible(mixed_cpu, 2, 4, 64) is False
    assert gdn_sm100_backward.sm100_gdn_mixed_eligible(mixed_cpu, 2, 4, 32) is False

    # 5. End-to-end CPU autograd parity (2D single, 2D packed ragged, 3D batched, no_grad, inference_mode, partial grad).
    def _fake_fwd(q, k, v, a, b, A_log, dt_bias, *, cu_seqlens, chunk_size, state_mode=None):
        del state_mode
        return gdn_ops._eager_native_composition(q, k, v, a, b, A_log, dt_bias, cu_seqlens, chunk_size).to(v.dtype)

    monkeypatch.setattr(gdn_chunk_synced, "gdn_native_chunk_synced_fwd", _fake_fwd)
    Hk, Hv = 2, 4
    kd, vd = Hk * 128, Hv * 128
    conv_d = 2 * kd + vd

    for tag, shape, cu_vals in (
        ("2d_single", (19, conv_d), None),
        ("2d_ragged", (23, conv_d), [0, 7, 23]),
        ("3d_batched", (2, 11, conv_d), None),
    ):
        torch.manual_seed(9100 + len(tag))
        mixed = torch.randn(shape, dtype=torch.bfloat16) * 0.25
        a_shape = (*shape[:-1], Hv)
        a = torch.randn(a_shape, dtype=torch.bfloat16) * 0.25
        b = torch.randn(a_shape, dtype=torch.bfloat16) * 0.25
        A_log = torch.randn((Hv,), dtype=torch.float32) * 0.2 - 1.0
        dt_bias = torch.randn((Hv,), dtype=torch.float32) * 0.1
        cu = torch.tensor(cu_vals, dtype=torch.int32) if cu_vals is not None else None
        out_shape = (*shape[:-1], Hv, 128) if len(shape) == 3 else (1, shape[0], Hv, 128)
        do = torch.randn(out_shape, dtype=torch.bfloat16) * 0.25

        # Training autograd under inference_mode(False)
        with torch.inference_mode(False):
            m_f, a_f, b_f, al_f, db_f = [t.clone().requires_grad_(True) for t in (mixed, a, b, A_log, dt_bias)]
            o_f = gdn_ops.gdn_native_chunk_synced_mixed(m_f, a_f, b_f, al_f, db_f, Hk=Hk, Hv=Hv, cu_seqlens=cu)
            o_f.backward(do)

            m_r, a_r, b_r, al_r, db_r = [t.clone().requires_grad_(True) for t in (mixed, a, b, A_log, dt_bias)]
            tot = mixed.numel() // conv_d
            q_r, k_r, v_r = torch.split(m_r.reshape(tot, conv_d), (kd, kd, vd), dim=-1)
            q_r, k_r, v_r = q_r.view(1, tot, Hk, 128), k_r.view(1, tot, Hk, 128), v_r.view(1, tot, Hv, 128)
            cu_ref = cu if cu is not None else (
                torch.arange(shape[0] + 1, dtype=torch.int32) * shape[1]
                if len(shape) == 3
                else torch.tensor([0, tot], dtype=torch.int32)
            )
            o_r = gdn_ops._eager_native_composition(
                q_r, k_r, v_r, a_r.reshape(tot, Hv), b_r.reshape(tot, Hv), al_r, db_r, cu_ref, 64
            ).to(torch.bfloat16).reshape(out_shape)
            o_r.backward(do)

        assert torch.equal(o_f.detach(), o_r.detach()), f"CPU mixed fwd mismatch ({tag})"
        for nm, gf, gr in zip(
            ("dmixed", "da", "db", "dA_log", "ddt_bias"),
            (m_f.grad, a_f.grad, b_f.grad, al_f.grad, db_f.grad),
            (m_r.grad, a_r.grad, b_r.grad, al_r.grad, db_r.grad),
            strict=True,
        ):
            assert gf is not None and gf.shape == gr.shape and gf.dtype == gr.dtype
            cos = _cos_f64(gf, gr)
            assert cos >= 0.9999, f"CPU mixed {nm} ({tag}) cos={cos}"

    # 6. no_grad, inference_mode, partial requires_grad, and zero-extra saved_tensors checks.
    mixed_t = torch.randn((13, conv_d), dtype=torch.bfloat16) * 0.25
    a_t = torch.randn((13, Hv), dtype=torch.bfloat16) * 0.25
    b_t = torch.randn((13, Hv), dtype=torch.bfloat16) * 0.25
    al_t = torch.randn((Hv,), dtype=torch.float32) * 0.2
    db_t = torch.randn((Hv,), dtype=torch.float32) * 0.1
    with torch.no_grad():
        o_ng = gdn_ops.gdn_native_chunk_synced_mixed(
            mixed_t.clone().requires_grad_(True), a_t, b_t, al_t, db_t, Hk=Hk, Hv=Hv
        )
        assert not o_ng.requires_grad
    with torch.inference_mode():
        o_im = gdn_ops.gdn_native_chunk_synced_mixed(mixed_t, a_t, b_t, al_t, db_t, Hk=Hk, Hv=Hv)
        assert not o_im.requires_grad

    m_part = mixed_t.clone().requires_grad_(True)
    o_part = gdn_ops.gdn_native_chunk_synced_mixed(m_part, a_t, b_t, al_t, db_t, Hk=Hk, Hv=Hv)
    o_part.sum().backward()
    assert m_part.grad is not None and m_part.grad.shape == mixed_t.shape
    assert a_t.grad is None and al_t.grad is None

    # Direct ctx check: saved_tensors stores mixed itself (zero extra saved-activation bytes).
    class _StubCtx:
        def save_for_backward(self, *ts):
            self.saved_tensors = ts

    ctx = _StubCtx()
    gdn_ops._GdnNativeChunkSyncedMixedAutograd.forward(ctx, mixed_t, a_t, b_t, al_t, db_t, Hk, Hv, None, 64)
    assert len(ctx.saved_tensors) == 5 and ctx.saved_tensors[0] is mixed_t


def _make_inputs(T: int, Hg: int, H: int, decay_mode: str = "normal", seed: int = 2026):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    q = torch.randn((1, T, Hg, 128), generator=gen, device="cuda", dtype=torch.bfloat16)
    k = torch.randn((1, T, Hg, 128), generator=gen, device="cuda", dtype=torch.bfloat16)
    v = torch.randn((1, T, H, 128), generator=gen, device="cuda", dtype=torch.bfloat16)
    a = torch.randn((T, H), generator=gen, device="cuda", dtype=torch.bfloat16)
    b = torch.randn((T, H), generator=gen, device="cuda", dtype=torch.bfloat16)
    if decay_mode == "slow":
        A_log = torch.full((H,), -4.0, device="cuda", dtype=torch.float32)
        dt_bias = torch.full((H,), -4.0, device="cuda", dtype=torch.float32)
    elif decay_mode == "fast":
        A_log = torch.full((H,), 1.8, device="cuda", dtype=torch.float32)
        dt_bias = torch.full((H,), 1.0, device="cuda", dtype=torch.float32)
    else:
        A_log = torch.log(torch.empty((H,), device="cuda").uniform_(1.0, 16.0, generator=gen))
        dt_bias = torch.randn((H,), generator=gen, device="cuda", dtype=torch.float32) * 0.1
    do = torch.randn((1, T, H, 128), generator=gen, device="cuda", dtype=torch.bfloat16)
    return q, k, v, a, b, A_log, dt_bias, do


def _run_fla_ref(monkeypatch, fn, *args, **kwargs):
    """Run pinned external FLA backward oracle (bypassing SM100 dispatch)."""
    monkeypatch.setattr(gdn_sm100_backward, "sm100_gdn_eligible", lambda *_a, **_kw: False)
    try:
        return fn(*args, **kwargs)
    finally:
        monkeypatch.undo()


def _cos_f64(a: torch.Tensor, b: torch.Tensor) -> float:
    return F.cosine_similarity(a.double().flatten(), b.double().flatten(), dim=0).item()


@pytest.mark.full
@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.gate2
def test_cute_sm100_gdn_backward_gate2_precision_and_edge_cases(monkeypatch):
    if not torch.cuda.is_available() or not is_sm100():
        pytest.skip("requires SM100 GPU")

    cases = (
        (1, None, 16, 32, "normal", False),
        (1, None, 16, 32, "normal", True),
        (17, None, 16, 32, "normal", True),
        (63, None, 16, 32, "normal", False),
        (64, None, 16, 32, "normal", False),
        (65, None, 16, 32, "normal", True),
        (193, [0, 193], 16, 32, "fast", False),
        (1024, None, 16, 32, "normal", False),
        (1025, [0, 1025], 16, 32, "normal", True),
        (4096, [0, 137, 4096], 16, 32, "slow", False),
        (16384, [0, 16384], 16, 32, "normal", False),
        (16385, [0, 16385], 16, 32, "fast", True),
        (35841, [0, 35841], 16, 32, "normal", False),
        (1024, None, 16, 48, "normal", False),
        (1025, [0, 1025], 16, 48, "fast", True),
        (4096, [0, 137, 4096], 16, 48, "normal", False),
        (16385, [0, 16385], 16, 48, "normal", False),
        (35841, [0, 35841], 16, 48, "normal", False),
    )
    names = ("dq", "dk", "dv", "da", "db", "dA_log", "ddt_bias")
    for idx, (T, cu_list, Hg, H, decay_mode, use_init) in enumerate(cases):
        q, k, v, a, b, A_log, dt_bias, do = _make_inputs(T, Hg, H, decay_mode, seed=3100 + idx)
        cu = torch.tensor(cu_list, device="cuda", dtype=torch.int32) if cu_list is not None else None
        n_seq = (len(cu_list) - 1) if cu_list is not None else 1
        h0 = (
            torch.randn((n_seq, H, 128, 128), device="cuda", dtype=torch.float32) * 0.05
            if use_init
            else None
        )

        cand = gdn_sm100_backward.sm100_gdn_native_core_vjp(
            q, k, v, a, b, A_log, dt_bias, do, h0, cu, 64
        )
        ref = _run_fla_ref(
            monkeypatch,
            gdn_fla_backward.fla_native_core_vjp,
            q, k, v, a, b, A_log, dt_bias, do, h0, cu, 64,
        )
        torch.cuda.synchronize()
        for nm, gc_t, gt_t in zip(names, cand, ref, strict=True):
            assert torch.isfinite(gc_t).all(), f"{nm} non-finite at T={T}, H={H}, decay={decay_mode}"
            if gt_t.abs().max().item() < 1e-7:
                assert (gc_t.float() - gt_t.float()).abs().max().item() < 1e-6, (
                    f"{nm} zero-grad mismatch at T={T}, H={H}"
                )
            else:
                cos = _cos_f64(gc_t, gt_t)
                assert cos >= 0.9999, f"{nm} vs FLA cos={cos:.6f} < 0.9999 at T={T}, H={H}, decay={decay_mode}"

        # Also compare against eager FP32 composition on <= 1025 with h0=None
        if T <= 1025 and not use_init:
            leaves = [t.detach().clone().requires_grad_(True) for t in (q, k, v, a, b, A_log, dt_bias)]
            with torch.enable_grad():
                o_ref = gdn_ops._eager_native_composition(*leaves, cu, 64)
                ref_grads = torch.autograd.grad(o_ref, leaves, do.float())
            for nm, gc_t, gr_t in zip(names, cand, ref_grads, strict=True):
                if gr_t.abs().max().item() < 1e-7:
                    assert (gc_t.float() - gr_t.float()).abs().max().item() < 1e-6
                else:
                    cos = _cos_f64(gc_t, gr_t.to(gc_t.dtype))
                    assert cos >= 0.9995, f"{nm} vs eager cos={cos:.6f} at T={T}, H={H}, decay={decay_mode}"

    # Verify sm100_gdn_chunk_vjp directly on both ungrouped (+1 T=1025) and grouped (+1 T=16385)
    for T_c, Hg, H in ((1025, 16, 32), (16385, 16, 32), (1025, 16, 48)):
        q, k, v, a, b, A_log, dt_bias, do = _make_inputs(T_c, Hg, H, "normal", seed=4100 + H + T_c)
        qn = F.normalize(q.float(), dim=-1).to(torch.bfloat16)
        kn = F.normalize(k.float(), dim=-1).to(torch.bfloat16)
        g_raw = (-F.softplus(a.float() + dt_bias) * A_log.exp()).unsqueeze(0).to(torch.float32)
        beta = torch.sigmoid(b.float()).unsqueeze(0).to(torch.bfloat16)
        cu = torch.tensor([0, T_c], device="cuda", dtype=torch.int32)
        cand_c = gdn_sm100_backward.sm100_gdn_chunk_vjp(qn, kn, v, g_raw, beta, do, None, cu, 64)
        ref_c = _run_fla_ref(
            monkeypatch,
            gdn_fla_backward.fla_chunk_vjp,
            qn, kn, v, g_raw, beta, do, None, cu, 64,
        )
        torch.cuda.synchronize()
        for nm, gc_t, gt_t in zip(("dq", "dk", "dv", "dg", "dbeta"), cand_c, ref_c, strict=True):
            assert torch.isfinite(gc_t).all(), f"chunk_vjp {nm} non-finite T={T_c}, H={H}"
            cos = _cos_f64(gc_t, gt_t)
            assert cos >= 0.9999, f"chunk_vjp {nm} vs FLA cos={cos:.6f} < 0.9999 T={T_c}, H={H}"


@pytest.mark.full
@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.gate2
def test_cute_sm100_gdn_backward_cudagraph_and_zero_leak():
    if not torch.cuda.is_available() or not is_sm100():
        pytest.skip("requires SM100 GPU")

    for T, Hg, H in (
        (1025, 16, 32),
        (4096, 16, 32),
        (16385, 16, 32),
        (1025, 16, 48),
        (4096, 16, 48),
    ):
        q, k, v, a, b, A_log, dt_bias, do = _make_inputs(T, Hg, H, "normal", seed=5100 + T + H)
        cu = torch.tensor([0, T], device="cuda", dtype=torch.int32)

        # Warmup compilation + plan cache
        out0 = gdn_sm100_backward.sm100_gdn_native_core_vjp(q, k, v, a, b, A_log, dt_bias, do, None, cu, 64)
        del out0
        torch.cuda.synchronize()

        # Changed-input CUDA Graph 0-ULP replay
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                g_out = gdn_sm100_backward.sm100_gdn_native_core_vjp(
                    q, k, v, a, b, A_log, dt_bias, do, None, cu, 64
                )
        torch.cuda.current_stream().wait_stream(stream)

        q.copy_(torch.randn_like(q))
        k.copy_(torch.randn_like(k))
        v.copy_(torch.randn_like(v))
        a.copy_(torch.randn_like(a))
        b.copy_(torch.randn_like(b))
        do.copy_(torch.randn_like(do))
        graph.replay()
        torch.cuda.synchronize()
        e_out = gdn_sm100_backward.sm100_gdn_native_core_vjp(
            q, k, v, a, b, A_log, dt_bias, do, None, cu, 64
        )
        for gg, ge in zip(g_out, e_out, strict=True):
            assert torch.equal(gg, ge), f"CUDA Graph replay mismatch at T={T}, H={H}"
        del graph, g_out, e_out

        # Zero GPU memory leak across 10 consecutive invocations
        gc.collect()
        torch.cuda.synchronize()
        base_alloc = torch.cuda.memory_allocated()
        for _ in range(10):
            res = gdn_sm100_backward.sm100_gdn_native_core_vjp(
                q, k, v, a, b, A_log, dt_bias, do, None, cu, 64
            )
            del res
        gc.collect()
        torch.cuda.synchronize()
        assert torch.cuda.memory_allocated() == base_alloc, (
            f"GPU memory leak at T={T}, H={H}: "
            f"{torch.cuda.memory_allocated() - base_alloc} bytes retained"
        )


@pytest.mark.full
@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.gate2
@pytest.mark.parametrize("H", [32, 48])
@pytest.mark.parametrize("T", [65536, 262144, 327680])
def test_cute_sm100_gdn_backward_long_seq_int64_gate2(monkeypatch, T: int, H: int):
    if not torch.cuda.is_available() or not is_sm100():
        pytest.skip("requires SM100 GPU")

    Hg = 16
    q, k, v, a, b, A_log, dt_bias, do = _make_inputs(T, Hg, H, "normal", seed=6100 + H)
    cu = torch.tensor([0, T], device="cuda", dtype=torch.int32)
    cand = gdn_sm100_backward.sm100_gdn_native_core_vjp(q, k, v, a, b, A_log, dt_bias, do, None, cu, 64)
    ref = _run_fla_ref(
        monkeypatch,
        gdn_fla_backward.fla_native_core_vjp,
        q, k, v, a, b, A_log, dt_bias, do, None, cu, 64,
    )
    torch.cuda.synchronize()
    names = ("dq", "dk", "dv", "da", "db", "dA_log", "ddt_bias")
    for nm, gc_t, gt_t in zip(names, cand, ref, strict=True):
        assert torch.isfinite(gc_t).all(), f"{nm} non-finite at T={T}, H={H}"
        cos = _cos_f64(gc_t, gt_t)
        assert cos >= 0.9999, f"{nm} vs FLA cos={cos:.6f} < 0.9999 at T={T}, H={H}"


@pytest.mark.full
@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.gate2
def test_sm100_gdn_native_mixed_vjp_parity_and_cudagraph():
    if not torch.cuda.is_available() or not is_sm100():
        pytest.skip("requires SM100 GPU")

    # 1. Exact 0-ULP forward + bitwise-identical backward across ungrouped (<4K), grouped (>=16K),
    #    partial <64 tails (exercising dynamic-stride _mark_3d_strided), and packed ragged varlen.
    cases = (
        (1, None, 16, 32),
        (17, None, 16, 32),
        (63, None, 16, 32),
        (64, None, 16, 32),
        (65, None, 16, 32),
        (193, [0, 193], 16, 32),
        (1025, [0, 137, 1025], 16, 32),
        (16385, [0, 16385], 16, 32),
        (65536, [0, 65536], 16, 32),
        (65, None, 16, 48),
        (1025, [0, 137, 1025], 16, 48),
        (16385, [0, 16385], 16, 48),
        (65536, [0, 65536], 16, 48),
    )
    for idx, (T, cu_list, Hg, H) in enumerate(cases):
        q, k, v, a, b, A_log, dt_bias, do = _make_inputs(T, Hg, H, "normal", seed=7100 + idx)
        kd = Hg * 128
        mixed = torch.cat((q.reshape(T, kd), k.reshape(T, kd), v.reshape(T, H * 128)), dim=-1).contiguous()
        cu = torch.tensor(cu_list, device="cuda", dtype=torch.int32) if cu_list is not None else None

        # Forward 0-ULP parity via gdn_native_chunk_synced_mixed vs gdn_native_chunk_synced
        with torch.no_grad():
            o_mix = gdn_ops.gdn_native_chunk_synced_mixed(mixed, a, b, A_log, dt_bias, Hk=Hg, Hv=H, cu_seqlens=cu)
            o_ref = gdn_ops.gdn_native_chunk_synced(q, k, v, a, b, A_log, dt_bias, cu_seqlens=cu)
        assert torch.equal(o_mix, o_ref), f"mixed fwd 0-ULP mismatch at T={T}, H={H}"

        # Backward bitwise parity: sm100_gdn_native_mixed_vjp vs sm100_gdn_native_core_vjp
        dmixed, da_m, db_m, dA_m, ddt_m = gdn_sm100_backward.sm100_gdn_native_mixed_vjp(
            mixed, a, b, A_log, dt_bias, do, Hk=Hg, Hv=H, cu_seqlens=cu, chunk_size=64, return_mixed_grad=True
        )
        dq_r, dk_r, dv_r, da_r, db_r, dA_r, ddt_r = gdn_sm100_backward.sm100_gdn_native_core_vjp(
            q, k, v, a, b, A_log, dt_bias, do, None, cu, 64
        )
        torch.cuda.synchronize()
        dq_m = dmixed[:, :kd].view(1, T, Hg, 128)
        dk_m = dmixed[:, kd : 2 * kd].view(1, T, Hg, 128)
        dv_m = dmixed[:, 2 * kd :].view(1, T, H, 128)
        for nm, gm, gr in zip(
            ("dq", "dk", "dv", "da", "db", "dA_log", "ddt_bias"),
            (dq_m, dk_m, dv_m, da_m, db_m, dA_m, ddt_m),
            (dq_r, dk_r, dv_r, da_r, db_r, dA_r, ddt_r),
            strict=True,
        ):
            assert torch.isfinite(gm).all(), f"mixed vjp {nm} non-finite at T={T}, H={H}"
            assert torch.equal(gm, gr), f"mixed vjp {nm} mismatch vs core vjp at T={T}, H={H}"

    # 2. End-to-end autograd backward through gdn_native_chunk_synced_mixed
    q, k, v, a, b, A_log, dt_bias, do = _make_inputs(1025, 16, 32, "normal", seed=7300)
    kd = 16 * 128
    mixed = torch.cat((q.reshape(1025, kd), k.reshape(1025, kd), v.reshape(1025, 32 * 128)), dim=-1).contiguous()
    cu = torch.tensor([0, 1025], device="cuda", dtype=torch.int32)
    m_l, a_l, b_l, al_l, db_l = [t.clone().requires_grad_(True) for t in (mixed, a, b, A_log, dt_bias)]
    out_ag = gdn_ops.gdn_native_chunk_synced_mixed(m_l, a_l, b_l, al_l, db_l, Hk=16, Hv=32, cu_seqlens=cu)
    out_ag.backward(do)
    ref_bwd = gdn_sm100_backward.sm100_gdn_native_core_vjp(q, k, v, a, b, A_log, dt_bias, do, None, cu, 64)
    assert torch.equal(m_l.grad[:, :kd].view(1, 1025, 16, 128), ref_bwd[0])
    assert torch.equal(m_l.grad[:, kd : 2 * kd].view(1, 1025, 16, 128), ref_bwd[1])
    assert torch.equal(m_l.grad[:, 2 * kd :].view(1, 1025, 32, 128), ref_bwd[2])
    assert torch.equal(a_l.grad, ref_bwd[3]) and torch.equal(b_l.grad, ref_bwd[4])

    # 3. Changed-input CUDA Graph 0-ULP replay + zero GPU memory leak across 10 calls
    for T, Hg, H in ((1025, 16, 32), (16385, 16, 32), (1025, 16, 48), (16385, 16, 48)):
        q, k, v, a, b, A_log, dt_bias, do = _make_inputs(T, Hg, H, "normal", seed=7500 + T + H)
        kd = Hg * 128
        mixed = torch.cat((q.reshape(T, kd), k.reshape(T, kd), v.reshape(T, H * 128)), dim=-1).contiguous()
        cu = torch.tensor([0, T], device="cuda", dtype=torch.int32)

        w0 = gdn_sm100_backward.sm100_gdn_native_mixed_vjp(mixed, a, b, A_log, dt_bias, do, Hk=Hg, Hv=H, cu_seqlens=cu)
        del w0
        torch.cuda.synchronize()

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                g_out = gdn_sm100_backward.sm100_gdn_native_mixed_vjp(
                    mixed, a, b, A_log, dt_bias, do, Hk=Hg, Hv=H, cu_seqlens=cu
                )
        torch.cuda.current_stream().wait_stream(stream)

        mixed.copy_(torch.randn_like(mixed))
        a.copy_(torch.randn_like(a))
        b.copy_(torch.randn_like(b))
        do.copy_(torch.randn_like(do))
        graph.replay()
        torch.cuda.synchronize()
        e_out = gdn_sm100_backward.sm100_gdn_native_mixed_vjp(
            mixed, a, b, A_log, dt_bias, do, Hk=Hg, Hv=H, cu_seqlens=cu
        )
        for gg, ge in zip(g_out, e_out, strict=True):
            assert torch.equal(gg, ge), f"mixed VJP CUDA Graph replay mismatch at T={T}, H={H}"
        del graph, g_out, e_out

        gc.collect()
        torch.cuda.synchronize()
        base_alloc = torch.cuda.memory_allocated()
        for _ in range(10):
            res = gdn_sm100_backward.sm100_gdn_native_mixed_vjp(
                mixed, a, b, A_log, dt_bias, do, Hk=Hg, Hv=H, cu_seqlens=cu
            )
            del res
        gc.collect()
        torch.cuda.synchronize()
        assert torch.cuda.memory_allocated() == base_alloc, (
            f"mixed VJP GPU memory leak at T={T}, H={H}: "
            f"{torch.cuda.memory_allocated() - base_alloc} bytes retained"
        )


@pytest.mark.full
@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.gate2
@pytest.mark.parametrize("H", [32, 48])
@pytest.mark.parametrize("T", [262144, 327680])
def test_sm100_gdn_native_mixed_vjp_long_seq_int64(T: int, H: int):
    if not torch.cuda.is_available() or not is_sm100():
        pytest.skip("requires SM100 GPU")

    Hg = 16
    kd = Hg * 128
    q, k, v, a, b, A_log, dt_bias, do = _make_inputs(T, Hg, H, "normal", seed=7700 + H)
    mixed = torch.cat((q.reshape(T, kd), k.reshape(T, kd), v.reshape(T, H * 128)), dim=-1).contiguous()
    cu = torch.tensor([0, T], device="cuda", dtype=torch.int32)

    dmixed, da_m, db_m, dA_m, ddt_m = gdn_sm100_backward.sm100_gdn_native_mixed_vjp(
        mixed, a, b, A_log, dt_bias, do, Hk=Hg, Hv=H, cu_seqlens=cu
    )
    dq_r, dk_r, dv_r, da_r, db_r, dA_r, ddt_r = gdn_sm100_backward.sm100_gdn_native_core_vjp(
        q, k, v, a, b, A_log, dt_bias, do, None, cu, 64
    )
    torch.cuda.synchronize()
    for nm, gm, gr in zip(
        ("dq", "dk", "dv", "da", "db", "dA_log", "ddt_bias"),
        (dmixed[:, :kd].view(1, T, Hg, 128), dmixed[:, kd : 2 * kd].view(1, T, Hg, 128), dmixed[:, 2 * kd :].view(1, T, H, 128), da_m, db_m, dA_m, ddt_m),
        (dq_r, dk_r, dv_r, da_r, db_r, dA_r, ddt_r),
        strict=True,
    ):
        assert torch.isfinite(gm).all(), f"mixed long-seq {nm} non-finite at T={T}, H={H}"
        assert torch.equal(gm, gr), f"mixed long-seq {nm} mismatch at T={T}, H={H}"


@pytest.mark.full
@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.gate1
def test_sm100_gdn_native_mixed_vjp_rep1_split_grad_and_unaligned_clone_guard():
    if not torch.cuda.is_available() or not is_sm100():
        pytest.skip("requires SM100 GPU")

    from invariant_kernel.kernels.gdn.ops import gdn_native_chunk_synced, gdn_native_chunk_synced_mixed

    Hg, H, T = 16, 16, 193
    kd = Hg * 128
    conv_d = (2 * Hg + H) * 128
    q, k, v, a, b, A_log, dt_bias, do = _make_inputs(T, Hg, H, "normal", seed=7801)
    cu = torch.tensor([0, T], device="cuda", dtype=torch.int32)

    mixed_aligned = torch.cat(
        (q.reshape(T, kd), k.reshape(T, kd), v.reshape(T, H * 128)), dim=-1
    ).contiguous()
    # Contiguous 1D slice offset by 1 BF16 element -> is_contiguous() == True yet data_ptr() % 16 != 0.
    raw = torch.empty((T * conv_d + 8,), dtype=torch.bfloat16, device="cuda")
    mixed_unaligned = raw[1 : 1 + T * conv_d].view(T, conv_d)
    mixed_unaligned.copy_(mixed_aligned)
    assert mixed_unaligned.is_contiguous() and (mixed_unaligned.data_ptr() % 16 != 0)

    out_aligned = gdn_native_chunk_synced_mixed(
        mixed_aligned, a, b, A_log, dt_bias, Hk=Hg, Hv=H, cu_seqlens=cu
    )
    out_unaligned = gdn_native_chunk_synced_mixed(
        mixed_unaligned, a, b, A_log, dt_bias, Hk=Hg, Hv=H, cu_seqlens=cu
    )
    out_split = gdn_native_chunk_synced(q, k, v, a, b, A_log, dt_bias, cu_seqlens=cu)
    assert torch.equal(out_unaligned, out_aligned)
    assert torch.equal(out_unaligned, out_split)

    # Check return_mixed_grad=False at rep == 1 and unaligned forward/backward `.clone()` guard.
    split_unaligned = gdn_sm100_backward.sm100_gdn_native_mixed_vjp(
        mixed_unaligned, a, b, A_log, dt_bias, do,
        Hk=Hg, Hv=H, cu_seqlens=cu, return_mixed_grad=False,
    )
    ref_split = gdn_sm100_backward.sm100_gdn_native_core_vjp(
        q, k, v, a, b, A_log, dt_bias, do, None, cu, 64
    )
    torch.cuda.synchronize()
    for nm, gm, gr in zip(
        ("dq", "dk", "dv", "da", "db", "dA_log", "ddt_bias"), split_unaligned, ref_split, strict=True
    ):
        assert torch.equal(gm, gr), f"rep=1 / unaligned split grad {nm} mismatch"
