# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""SM100 CuTe Qwen3.8 QSA optimization contracts (transposed decode, early-exit split-8, dynamic-LPT, fused gate)."""

from __future__ import annotations

import pytest
import torch

from _shared.numerics import (
    assert_cuda_graph_changed_input_0ulp,
    assert_zero_host_sync,
)
from invariant_kernel.kernels.qwen38.qsa import contiguous as qsa_contig
from invariant_kernel.kernels.qwen38.qsa import cute_fwd as qsa_cute_fwd
from invariant_kernel.kernels.qwen38.qsa import qsa as qsa_paged


def _is_sm100() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 10


_REQUIRE_SM100 = pytest.mark.skipif(not _is_sm100(), reason="requires SM100 GPU")


def _diff_bits(a: torch.Tensor, b: torch.Tensor) -> int:
    assert a.shape == b.shape and a.dtype == b.dtype
    return int((a.contiguous().view(torch.uint16) != b.contiguous().view(torch.uint16)).sum().item())


def _make_paged_kv(
    k_c: torch.Tensor,
    v_c: torch.Tensor,
    *,
    seed: int = 0,
    scatter_pages: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    batch, kv_len, hkv, hd = k_c.shape
    device = k_c.device
    pages_per_req = (kv_len + 63) // 64
    total_pages = batch * pages_per_req
    gen = torch.Generator(device="cpu").manual_seed(seed)
    perm = torch.randperm(total_pages, generator=gen) if scatter_pages else torch.arange(total_pages)
    kp = torch.zeros((total_pages, 64, hkv, hd), dtype=k_c.dtype, device=device)
    vp = torch.zeros((total_pages, 64, hkv, hd), dtype=v_c.dtype, device=device)
    bt = torch.full((batch, pages_per_req), -1, dtype=torch.int32, device=device)
    for b in range(batch):
        for p in range(pages_per_req):
            pid = int(perm[b * pages_per_req + p].item())
            bt[b, p] = pid
            lo = p * 64
            hi = min(lo + 64, kv_len)
            kp[pid, : hi - lo] = k_c[b, lo:hi]
            vp[pid, : hi - lo] = v_c[b, lo:hi]
    return kp, vp, bt


def _build_causal_sink_window_routes(length: int, device: torch.device) -> torch.Tensor:
    routes = torch.full((length, 2051), -1, dtype=torch.int32, device=device)
    q = torch.arange(length, dtype=torch.int32, device=device)
    cols = torch.arange(2051, dtype=torch.int32, device=device)[None, :]
    short = q < 2048
    if short.any():
        qs = q[short]
        rs = torch.where(cols <= qs[:, None], cols, torch.full_like(cols, -1))
        routes[short] = rs
    if (~short).any():
        ql = q[~short]
        ws = ((ql // 128) - 14) * 128
        wlen = ql - ws + 1
        cnt = 128 + wlen
        c = cols.expand(ql.shape[0], -1)
        sink = c < 128
        win = (c >= 128) & (c < cnt[:, None])
        rl = torch.full_like(c, -1)
        rl = torch.where(sink, c, rl)
        rl = torch.where(win, ws[:, None] + (c - 128), rl)
        routes[~short] = rl
    return routes


def test_qwen38_qsa_sm100_cta_register_pool_and_config_invariants():
    """CPU contract: QsaDecodeSm100D256, QsaDecodeWarpMmaSm100D256, QsaCompactSplitsSm100, and QsaForwardSm100D256."""
    for cluster_size, use_pdl_split, evict_kv, fused_gate in (
        (8, False, False, False),
        (8, False, False, True),
        (8, True, False, False),
        (4, False, False, False),
        (2, False, False, False),
        (1, False, True, True),
    ):
        dec = qsa_cute_fwd.QsaDecodeSm100D256(
            cluster_size=cluster_size,
            use_pdl_split=use_pdl_split,
            evict_kv=evict_kv,
            fused_gate=fused_gate,
        )
        assert dec.kv_stages == (3 if cluster_size in (1, 8) else 2)
        assert dec.k_stages == (3 if cluster_size in (1, 2, 8) else 2)
        assert dec.v_stages == dec.kv_stages
        assert dec.split_bufs == (1 if dec.single_split else 2)
        assert dec.p_stages == 2 and dec.s_stages == 2 and dec.o_stages == 2
        assert dec.ctrl_stages == (8 // cluster_size)
        assert dec.use_cluster is ((cluster_size > 1) and (not use_pdl_split))
        assert dec.cluster_size == cluster_size
        assert dec.use_pdl_split is use_pdl_split

    for evict_kv, fused_gate in ((True, False), (True, True), (False, False)):
        wm = qsa_cute_fwd.QsaDecodeWarpMmaSm100D256(evict_kv=evict_kv, fused_gate=fused_gate)
        assert wm.kv_stages == 2
        assert wm.evict_kv is evict_kv
        assert wm.fused_gate is fused_gate

    for group_size, r_q in ((6, 16), (12, 8)):
        cmp_op = qsa_cute_fwd.QsaCompactSplitsSm100(group_size=group_size, r_q=r_q)
        assert cmp_op.num_head_groups == (1 if group_size == 6 else 2)

    for group_size, r_q, paged, split_mode in (
        (6, 16, True, True),
        (6, 16, True, False),
        (6, 20, True, True),
        (6, 20, True, False),
        (12, 8, False, True),
        (12, 8, False, False),
        (12, 1, False, True),
    ):
        op = qsa_cute_fwd.QsaForwardSm100D256(
            group_size=group_size,
            r_q=r_q,
            paged_kv=paged,
            split_mode=split_mode,
        )
        assert op.dynamic_lpt is (not split_mode)
        assert op.split_dynamic_lpt is (split_mode and r_q > 1)
        assert op.use_hom_list is ((not split_mode) and (r_q > 1))
        assert op.rq_slots == (16 if r_q <= 16 else 24)
        assert op.active_rows == r_q * group_size <= 128
        assert op.threads_per_cta == 512
        total_regs = 128 * (
            op.num_regs_softmax + op.num_regs_corr + op.num_regs_load + op.num_regs_mma_wg
        )
        assert total_regs <= 65536
        freed_regs = 128 * ((128 - op.num_regs_load) + (128 - op.num_regs_mma_wg))
        needed_regs = 128 * ((op.num_regs_softmax - 128) + (op.num_regs_corr - 128))
        assert freed_regs >= needed_regs
        assert op.k_stage == 2 and op.v_stage == 2 and op.meta_stage == 4
        assert op.p_stage == 2 and op.s_stage == 1
        assert (
            op.tmem_P0_offset,
            op.tmem_P1_offset,
            op.tmem_S_offset,
            op.tmem_O0_offset,
            op.tmem_O1_offset,
            op.tmem_SplitAcc_offset,
            op.num_tmem_alloc_cols,
        ) == (0, 32, 64, 128, 192, 256, 512)

    from invariant_kernel.kernels.common import cute_ptx_math as ptx_math
    from invariant_kernel.kernels.qwen38.qsa import (
        _cute_decode,
        _cute_prefill,
        _cute_split_merge,
    )

    for group_size, r_q, split_mode in (
        (6, 16, False),
        (6, 16, True),
        (6, 20, False),
        (6, 20, True),
        (12, 8, False),
        (12, 8, True),
    ):
        cls_op = qsa_cute_fwd.QsaClassifyBlocksSm100(group_size=group_size, r_q=r_q, split_mode=split_mode)
        assert cls_op.num_head_groups == (1 if group_size == 6 else 2)
        assert cls_op.split_mode is split_mode

    for group_size, paged_kv, write_lse, fused_gate in (
        (6, True, False, False),
        (6, True, False, True),
        (12, False, True, False),
        (12, False, True, True),
        (12, False, False, False),
    ):
        sp_op = qsa_cute_fwd.QsaSparseWarpMmaSm100D256(
            group_size=group_size,
            paged_kv=paged_kv,
            write_lse=write_lse,
            fused_gate=fused_gate,
        )
        assert sp_op.ctas_per_sm == 3
        assert sp_op.q_smem_rows == (12 if group_size == 12 else 8)
        assert sp_op.p_smem_rows == (12 if group_size == 12 else 8)

    assert qsa_cute_fwd.QsaDecodeSm100D256 is _cute_decode.QsaDecodeSm100D256
    assert qsa_cute_fwd.QsaDecodeWarpMmaSm100D256 is _cute_decode.QsaDecodeWarpMmaSm100D256
    assert qsa_cute_fwd.QsaForwardSm100D256 is _cute_prefill.QsaForwardSm100D256
    assert qsa_cute_fwd.QsaClassifyBlocksSm100 is _cute_prefill.QsaClassifyBlocksSm100
    assert qsa_cute_fwd.QsaSparseWarpMmaSm100D256 is _cute_prefill.QsaSparseWarpMmaSm100D256
    assert qsa_cute_fwd.QsaCompactSplitsSm100 is _cute_split_merge.QsaCompactSplitsSm100
    assert qsa_cute_fwd.QsaMergeSplitsSm100 is _cute_split_merge.QsaMergeSplitsSm100
    aot_resolved = {p.resolve() for p in qsa_cute_fwd._AOT_SOURCES}
    assert len(aot_resolved) >= 6
    assert ptx_math.__file__ is not None
    assert any(p.name == "cute_ptx_math.py" for p in aot_resolved)

    # Lock vLLM 0.32 _qsa_prepare_kernel num_warps=1 parity across contiguous Triton fallback
    # and SM100 CuTe qk_gate_sm100 (v2) so an upstream num_warps change fails fast on CPU.
    import importlib
    import inspect
    from pathlib import Path
    from invariant_kernel.kernels.qwen38.qsa import qk_gate_sm100

    assert "qwen38_qsa_qk_gate_sm100_v2" in Path(qk_gate_sm100.__file__).read_text(encoding="utf-8")
    contig_src = Path(qsa_contig.__file__).read_text(encoding="utf-8")
    assert "num_warps=1" in contig_src
    try:
        vllm_qsa_prep = importlib.import_module("vllm.models.qwen4_exp.nvidia.ops.qsa_prepare")
    except ModuleNotFoundError:
        vllm_qsa_prep = None
    if vllm_qsa_prep is not None:
        prep_src = inspect.getsource(vllm_qsa_prep.qsa_prepare)
        assert "num_warps=1" in prep_src, (
            "Upstream vLLM qsa_prepare changed num_warps; re-verify qk_gate_sm100 1D(256) reduction tree!"
        )


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.full
@_REQUIRE_SM100
@pytest.mark.parametrize(
    "batch,kv_len,scattered_routes",
    [
        (1, 1, False),
        (1, 17, False),
        (1, 64, False),
        (1, 65, False),
        (8, 193, True),
        (16, 193, False),
        (16, 65, True),
        (24, 193, False),
        (32, 1, False),
        (32, 65, True),
        (32, 1025, False),
        (48, 512, True),
        (64, 512, True),
        (96, 1025, False),
        (128, 1025, False),
        (192, 64, False),
        (192, 512, False),
        (192, 1025, True),
        (256, 1, False),
        (256, 512, False),
        (256, 2048, True),
    ],
)
def test_qwen38_qsa_decode_sm100_split8_and_online_0ulp(
    monkeypatch,
    batch: int,
    kv_len: int,
    scattered_routes: bool,
) -> None:
    """QsaDecodeSm100D256 / QsaDecodeWarpMmaSm100D256 match contiguous at 0-ULP without prefill fallback."""
    device = torch.device("cuda")
    gen = torch.Generator(device="cpu").manual_seed(7100 + batch * 17 + kv_len + int(scattered_routes))
    q_d = (torch.randn((batch, 6, 256), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(device)
    g_d = (torch.randn((batch, 6, 256), generator=gen, dtype=torch.float32) * 1.5).bfloat16().to(device)
    k_c = (torch.randn((batch, kv_len, 1, 256), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(device)
    v_c = (torch.randn((batch, kv_len, 1, 256), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(device)
    kp, vp, bt = _make_paged_kv(k_c, v_c, seed=batch * 31 + kv_len, scatter_pages=True)

    routes = torch.full((batch, 2051), -1, dtype=torch.int32, device=device)
    take = min(kv_len, 2048)
    if scattered_routes and take > 8:
        # Mix non-contiguous token ordering (forces cp.async fallback) with full-page contiguous tiles (TMA fast path).
        perm = torch.arange(take, dtype=torch.int32, device=device)
        perm[: min(64, take)] = torch.flip(perm[: min(64, take)], dims=[0])
        routes[:, :take] = perm.unsqueeze(0)
    else:
        routes[:, :take] = torch.arange(take, dtype=torch.int32, device=device).unsqueeze(0)
    t2r = torch.arange(batch, dtype=torch.int32, device=device)

    orig_compile_decode = qsa_cute_fwd._compile_qsa_cute_decode
    orig_compile_wmma = qsa_cute_fwd._compile_qsa_cute_decode_warp_mma
    dec_calls = 0
    wmma_calls = 0

    def _spy_decode(*args, **kwargs):
        nonlocal dec_calls
        dec_calls += 1
        return orig_compile_decode(*args, **kwargs)

    def _spy_wmma(*args, **kwargs):
        nonlocal wmma_calls
        wmma_calls += 1
        return orig_compile_wmma(*args, **kwargs)

    monkeypatch.setattr(qsa_cute_fwd, "_compile_qsa_cute_decode", _spy_decode)
    monkeypatch.setattr(qsa_cute_fwd, "_compile_qsa_cute_decode_warp_mma", _spy_wmma)
    out_d = qsa_paged.qwen38_qsa_fixed_sparse_paged_attention(q_d, kp, vp, routes, bt, t2r)
    out_dg = torch.empty_like(q_d)
    assert qsa_cute_fwd.try_qwen38_qsa_cute_paged_forward(
        q_d, kp, vp, routes, bt, t2r, out_dg, gate=g_d,
    )
    if batch > qsa_cute_fwd.sm_count(device):
        assert wmma_calls == 2 and dec_calls == 0, (
            f"Expected QsaDecodeWarpMmaSm100D256 on both ungated and gated decode at B={batch}, "
            f"got wmma={wmma_calls}, dec={dec_calls}"
        )
    else:
        assert dec_calls == 2 and wmma_calls == 0, (
            f"Expected QsaDecodeSm100D256 on both ungated and gated decode at B={batch}, "
            f"got dec={dec_calls}, wmma={wmma_calls}"
        )

    q24 = torch.zeros((batch, 24, 256), dtype=torch.bfloat16, device=device)
    g24 = torch.zeros((batch, 24, 256), dtype=torch.bfloat16, device=device)
    q24[:, :6] = q_d
    g24[:, :6] = g_d
    k_flat = torch.zeros((batch * kv_len, 2, 256), dtype=torch.bfloat16, device=device)
    v_flat = torch.zeros((batch * kv_len, 2, 256), dtype=torch.bfloat16, device=device)
    k_flat[:, :1] = k_c.reshape(batch * kv_len, 1, 256)
    v_flat[:, :1] = v_c.reshape(batch * kv_len, 1, 256)
    seq_starts = torch.arange(batch, dtype=torch.int64, device=device) * kv_len
    seq_lens = torch.full((batch,), kv_len, dtype=torch.int32, device=device)
    out_c = qsa_contig.qwen38_qsa_fixed_sparse_contiguous_attention(
        q24, k_flat, v_flat, routes, seq_starts, seq_lens, t2r,
    )
    out_cg = qsa_contig.qwen38_qsa_fixed_sparse_contiguous_attention(
        q24, k_flat, v_flat, routes, seq_starts, seq_lens, t2r, gate=g24,
    )
    torch.cuda.synchronize()

    assert _diff_bits(out_d, out_c[:, :6]) == 0
    assert _diff_bits(out_dg, out_cg[:, :6]) == 0


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.full
@_REQUIRE_SM100
def test_qwen38_qsa_fused_gate_exhaustive_bf16_and_prefill_regimes_0ulp() -> None:
    """Verify exact 0-ULP fused-gate parity across all finite BF16 values and P==F parity across split-8 and dynamic-LPT."""
    device = torch.device("cuda")
    torch.manual_seed(7200)

    # 1. Exhaustive finite BF16 check for QsaMergeSplitsSm100 fused_gate vs Triton & PyTorch sigmoid.
    all_u16 = torch.arange(65536, dtype=torch.int32, device=device).to(torch.uint16)
    finite_bf16 = all_u16.view(torch.bfloat16)
    finite_bf16 = finite_bf16[torch.isfinite(finite_bf16)]

    n_gate = 128
    q = (torch.randn((n_gate, 24, 256), device=device, dtype=torch.float32) * 0.5).bfloat16()
    k = (torch.randn((n_gate, 2, 256), device=device, dtype=torch.float32) * 0.5).bfloat16()
    v = (torch.randn((n_gate, 2, 256), device=device, dtype=torch.float32) * 0.5).bfloat16()
    g = (torch.randn((n_gate, 24, 256), device=device, dtype=torch.float32) * 3.0).bfloat16()
    g.view(-1)[: finite_bf16.numel()] = finite_bf16
    routes = _build_causal_sink_window_routes(n_gate, device)
    gated_fused, ungated, _ = qsa_contig.qwen38_qsa_fixed_sparse_contiguous_attention(
        q, k, v, routes, gate=g, return_aux=True,
    )
    gated_triton = qsa_cute_fwd.qwen38_qsa_apply_sigmoid_gate(ungated, g)
    gated_torch = (ungated.float() * torch.sigmoid(g.float()).bfloat16().float()).bfloat16()
    torch.cuda.synchronize()
    assert _diff_bits(gated_fused, gated_triton) == 0
    assert _diff_bits(gated_fused, gated_torch) == 0

    # 2. Cross-regime P == F 0-ULP spanning split-8 (1025), train dynamic-LPT / rollout split-8 (1537), and both dynamic-LPT (2049, 4097).
    for seq_len in (1025, 1537, 2049, 4097):
        q_f = (torch.randn((seq_len, 24, 256), device=device, dtype=torch.float32) * 0.5).bfloat16()
        k_f = (torch.randn((seq_len, 2, 256), device=device, dtype=torch.float32) * 0.5).bfloat16()
        v_f = (torch.randn((seq_len, 2, 256), device=device, dtype=torch.float32) * 0.5).bfloat16()
        g_f = (torch.randn((seq_len, 24, 256), device=device, dtype=torch.float32) * 1.5).bfloat16()
        rt = _build_causal_sink_window_routes(seq_len, device)
        kp, vp, bt = _make_paged_kv(k_f[:, :1].unsqueeze(0), v_f[:, :1].unsqueeze(0), seed=seq_len)
        t2r = torch.zeros((seq_len,), dtype=torch.int32, device=device)

        out_p = qsa_paged.qwen38_qsa_fixed_sparse_paged_attention(q_f[:, :6].contiguous(), kp, vp, rt, bt, t2r)
        gated_f, ungated_f, lse_f = qsa_contig.qwen38_qsa_fixed_sparse_contiguous_attention(
            q_f, k_f, v_f, rt, gate=g_f, return_aux=True,
        )
        torch.cuda.synchronize()
        assert torch.isfinite(lse_f).all()
        assert _diff_bits(out_p, ungated_f[:, :6]) == 0
        assert _diff_bits(gated_f, qsa_cute_fwd.qwen38_qsa_apply_sigmoid_gate(ungated_f, g_f)) == 0


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.full
@_REQUIRE_SM100
def test_qwen38_qsa_sm100_changed_input_cuda_graph_and_counter_reset() -> None:
    """Verify changed-input CUDA Graph replay is exact 0-ULP across all QSA SM100 paths and resets dynamic-LPT counters to 0."""
    device = torch.device("cuda")
    torch.manual_seed(7300)

    def _check_graph(run_fn, q_buf: torch.Tensor, get_out):
        # Warmup outside capture.
        run_fn()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out_g = run_fn()
        torch.cuda.synchronize()
        for step in range(5):
            new_q = (torch.randn_like(q_buf, dtype=torch.float32) * (0.4 + 0.1 * step)).bfloat16()
            q_buf.copy_(new_q)
            g.replay()
            got = get_out(out_g).clone()
            eager = get_out(run_fn())
            torch.cuda.synchronize()
            assert _diff_bits(got, eager) == 0, f"CUDA Graph changed-input mismatch at replay step {step}"

    # 1. Decode across all SM100 tiers: cluster-8 (B=1,8), PDL split-8 (B=16), cluster-4/2 (B=24..64), online (B=96,128), warp-MMA (B=192,256).
    for batch in (1, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256):
        kv_len = 256
        q_d = (torch.randn((batch, 6, 256), device=device, dtype=torch.float32) * 0.5).bfloat16()
        g_d = (torch.randn((batch, 6, 256), device=device, dtype=torch.float32) * 1.2).bfloat16()
        k_c = (torch.randn((batch, kv_len, 1, 256), device=device, dtype=torch.float32) * 0.5).bfloat16()
        v_c = (torch.randn((batch, kv_len, 1, 256), device=device, dtype=torch.float32) * 0.5).bfloat16()
        kp, vp, bt = _make_paged_kv(k_c, v_c, seed=batch)
        rt = torch.full((batch, 2051), -1, dtype=torch.int32, device=device)
        rt[:, :kv_len] = torch.arange(kv_len, dtype=torch.int32, device=device).unsqueeze(0)
        t2r = torch.arange(batch, dtype=torch.int32, device=device)
        _check_graph(
            lambda: qsa_paged.qwen38_qsa_fixed_sparse_paged_attention(q_d, kp, vp, rt, bt, t2r),
            q_d,
            lambda o: o,
        )
        if batch in (192, 256):
            def _run_gated():
                out_g = torch.empty_like(q_d)
                assert qsa_cute_fwd.try_qwen38_qsa_cute_paged_forward(
                    q_d, kp, vp, rt, bt, t2r, out_g, gate=g_d,
                )
                return out_g

            _check_graph(_run_gated, q_d, lambda o: o)

    # 2. Rollout prefill compacted split-8 (L=1025, 2048) and dynamic-LPT (L=2560 > 148*16=2368, multi-wave atomic counter).
    for seq_len in (1025, 2048, 2560):
        q_p = (torch.randn((seq_len, 6, 256), device=device, dtype=torch.float32) * 0.5).bfloat16()
        k_c = (torch.randn((1, seq_len, 1, 256), device=device, dtype=torch.float32) * 0.5).bfloat16()
        v_c = (torch.randn((1, seq_len, 1, 256), device=device, dtype=torch.float32) * 0.5).bfloat16()
        kp, vp, bt = _make_paged_kv(k_c, v_c, seed=seq_len)
        rt = _build_causal_sink_window_routes(seq_len, device)
        t2r = torch.zeros((seq_len,), dtype=torch.int32, device=device)
        _check_graph(
            lambda: qsa_paged.qwen38_qsa_fixed_sparse_paged_attention(q_p, kp, vp, rt, bt, t2r),
            q_p,
            lambda o: o,
        )

    # 3. Train contiguous compacted split-8+fused-gate (L=1025) and dynamic-LPT (L=2048 > 74*8=592, multi-wave atomic counter).
    for seq_len in (1025, 2048):
        q_t = (torch.randn((seq_len, 24, 256), device=device, dtype=torch.float32) * 0.5).bfloat16()
        k_t = (torch.randn((seq_len, 2, 256), device=device, dtype=torch.float32) * 0.5).bfloat16()
        v_t = (torch.randn((seq_len, 2, 256), device=device, dtype=torch.float32) * 0.5).bfloat16()
        g_t = (torch.randn((seq_len, 24, 256), device=device, dtype=torch.float32) * 1.0).bfloat16()
        rt = _build_causal_sink_window_routes(seq_len, device)
        _check_graph(
            lambda: qsa_contig.qwen38_qsa_fixed_sparse_contiguous_attention(
                q_t, k_t, v_t, rt, gate=g_t, return_aux=True,
            ),
            q_t,
            lambda o: o[0],
        )

    wc = qsa_cute_fwd._get_work_counters(device)
    assert wc.tolist() == [0] * 8, f"Dynamic-LPT / split-compaction work counters did not self-reset: {wc.tolist()}"


def test_qwen38_qsa_qk_gate_sm100_cpu_dispatch_contracts() -> None:
    """CPU contract: qk_gate SM100 cutoff avoids power-of-2 canary boundaries."""
    from invariant_kernel.kernels.qwen38.qsa import qk_gate_sm100

    assert qk_gate_sm100._SMALL_M_CUTOFF not in (1024, 8192, 16384)
    assert qk_gate_sm100._SMALL_M_CUTOFF > 193


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.full
@_REQUIRE_SM100
def test_qwen38_qsa_qk_gate_sm100_0ulp_pdf_cudagraph_and_320k(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SM100 CuTe qk_gate matches Triton 0-ULP across M=0..327680, +1, adversarial trees, and CUDA Graph."""
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(7400)
    qw = torch.randn((256,), generator=gen, device=device, dtype=torch.bfloat16) * 0.25
    kw = torch.randn((256,), generator=gen, device=device, dtype=torch.bfloat16) * 0.25

    def _triton_ref(qg, k, cos, sin, eps=1e-6):
        rows = qg.shape[0]
        qo = torch.empty((rows, 24, 256), dtype=torch.bfloat16, device=device)
        ko = torch.empty((rows, 2, 256), dtype=torch.bfloat16, device=device)
        go = torch.empty_like(qo)
        if rows == 0:
            return qo, ko, go
        orig_triton[(rows, 26)](
            qg, k, cos, sin, qw, kw, qo, ko, go,
            qg.stride(0), k.stride(0), cos.stride(0), sin.stride(0),
            qo.stride(0), qo.stride(1), ko.stride(0), ko.stride(1),
            go.stride(0), go.stride(1), rows,
            eps=float(eps), NUM_Q_HEADS=24, NUM_KV_HEADS=2,
            HEAD_DIM=256, ROTARY_DIM=64, HEAD_BLOCK=256, ROT_HALF_BLOCK=32,
            num_warps=1, num_stages=2,
        )
        return qo, ko, go

    orig_triton = qsa_contig._qwen38_qsa_contiguous_qk_gate_kernel
    monkeypatch.setattr(
        qsa_contig,
        "_qwen38_qsa_contiguous_qk_gate_kernel",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("unexpected Triton qk_gate fallback on SM100")),
    )

    # 1. Adversarial bit-level reduction-tree cancellation check + cross-M P==D==F across buckets.
    max_m = 16385
    qg_pool = torch.randn((max_m, 12288), generator=gen, device=device, dtype=torch.bfloat16)
    k_pool = torch.randn((max_m, 512), generator=gen, device=device, dtype=torch.bfloat16)
    cos_pool = torch.randn((max_m, 64), generator=gen, device=device, dtype=torch.bfloat16)
    sin_pool = torch.randn((max_m, 64), generator=gen, device=device, dtype=torch.bfloat16)
    # Plant large canceling pairs at every power-of-two bit distance (1, 2, 4, 8, 16, 32, 64, 128).
    for row_i, dist in enumerate((1, 2, 4, 8, 16, 32, 64, 128)):
        qg_pool[row_i, :256] = 1e-3
        qg_pool[row_i, 0] = 512.0
        qg_pool[row_i, dist] = -512.0
        k_pool[row_i, :256] = 1e-3
        k_pool[row_i, 0] = 512.0
        k_pool[row_i, dist] = -512.0

    rq_head, rk_head, rg_head = qsa_contig.qwen38_qsa_contiguous_qk_gate(
        qg_pool[:8].contiguous(), k_pool[:8].contiguous(),
        cos_pool[:8].contiguous(), sin_pool[:8].contiguous(),
        qw, kw, eps=1e-6,
    )
    for m in (0, 1, 8, 17, 32, 128, 193, 384, 385, 513, 1024, 1025, 8193, 16385):
        qo, ko, go = qsa_contig.qwen38_qsa_contiguous_qk_gate(
            qg_pool[:m].contiguous(), k_pool[:m].contiguous(),
            cos_pool[:m].contiguous(), sin_pool[:m].contiguous(),
            qw, kw, eps=1e-6,
        )
        assert qo.shape == (m, 24, 256) and ko.shape == (m, 2, 256) and go.shape == (m, 24, 256)
        if m == 0:
            continue
        assert torch.isfinite(qo).all() and torch.isfinite(ko).all() and torch.isfinite(go).all()
        cmp_rows = min(m, 8)
        assert _diff_bits(qo[:cmp_rows], rq_head[:cmp_rows]) == 0, f"qk_gate P==D==F Q mismatch at M={m}"
        assert _diff_bits(ko[:cmp_rows], rk_head[:cmp_rows]) == 0, f"qk_gate P==D==F K mismatch at M={m}"
        assert _diff_bits(go[:cmp_rows], rg_head[:cmp_rows]) == 0, f"qk_gate P==D==F gate mismatch at M={m}"
        if m in (1, 8, 193, 384, 385, 1025):
            rq, rk, rg = _triton_ref(
                qg_pool[:m].contiguous(), k_pool[:m].contiguous(),
                cos_pool[:m].contiguous(), sin_pool[:m].contiguous(),
            )
            torch.cuda.synchronize()
            assert _diff_bits(qo, rq) == 0, f"qk_gate Q vs Triton mismatch at M={m}"
            assert _diff_bits(ko, rk) == 0, f"qk_gate K vs Triton mismatch at M={m}"
            assert _diff_bits(go, rg) == 0, f"qk_gate gate vs Triton mismatch at M={m}"
    del qg_pool, k_pool, cos_pool, sin_pool

    # 2. Zero host sync + changed-input CUDA Graph 0-ULP across both small & large buckets.
    for m in (1, 32, 128, 1024):
        def _mk():
            return (
                torch.randn((m, 12288), generator=gen, device=device, dtype=torch.bfloat16),
                torch.randn((m, 512), generator=gen, device=device, dtype=torch.bfloat16),
                torch.randn((m, 64), generator=gen, device=device, dtype=torch.bfloat16),
                torch.randn((m, 64), generator=gen, device=device, dtype=torch.bfloat16),
            )

        a = _mk()
        b = _mk()
        fn = lambda qg, k, c, s: qsa_contig.qwen38_qsa_contiguous_qk_gate(qg, k, c, s, qw, kw, eps=1e-6)
        assert_zero_host_sync(fn, *a)
        assert_cuda_graph_changed_input_0ulp(fn, a, b, label=f"qwen38_qk_gate_m{m}")

    # 3. 320K (327,680 > 2^31 input elements: 327680 * 12288 = 4.027B) int64 addressing check.
    m320 = 327680
    qg_320 = torch.randn((m320, 12288), generator=gen, device=device, dtype=torch.bfloat16) * 0.5
    k_320 = torch.randn((m320, 512), generator=gen, device=device, dtype=torch.bfloat16) * 0.5
    cos_320 = torch.randn((m320, 64), generator=gen, device=device, dtype=torch.bfloat16)
    sin_320 = torch.randn((m320, 64), generator=gen, device=device, dtype=torch.bfloat16)
    qo_320, ko_320, go_320 = qsa_contig.qwen38_qsa_contiguous_qk_gate(
        qg_320, k_320, cos_320, sin_320, qw, kw, eps=1e-6
    )
    for sl in (slice(210000, 210008), slice(m320 - 8, m320)):
        rq_s, rk_s, rg_s = _triton_ref(
            qg_320[sl].contiguous(), k_320[sl].contiguous(),
            cos_320[sl].contiguous(), sin_320[sl].contiguous(),
        )
        torch.cuda.synchronize()
        assert _diff_bits(qo_320[sl], rq_s) == 0, f"qk_gate 320K Q mismatch at {sl}"
        assert _diff_bits(ko_320[sl], rk_s) == 0, f"qk_gate 320K K mismatch at {sl}"
        assert _diff_bits(go_320[sl], rg_s) == 0, f"qk_gate 320K gate mismatch at {sl}"
    del qg_320, k_320, cos_320, sin_320, qo_320, ko_320, go_320


def _make_v32_interleaved_kv(
    k_c: torch.Tensor,
    v_c: torch.Tensor,
    *,
    page_size: int = 1600,
    num_layers: int = 1,
    layer_idx: int = 0,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build vLLM 0.32's interleaved KV cache (LBNHC when num_layers=1; BLNHC when num_layers>1)."""
    batch, kv_len, hkv, hd = k_c.shape
    assert hkv == 1 and hd == 256
    device = k_c.device
    pages_per_req = (kv_len + page_size - 1) // page_size
    num_blocks = batch * pages_per_req
    gen = torch.Generator(device="cpu").manual_seed(seed)
    perm = torch.randperm(num_blocks, generator=gen)
    # Allocate [num_blocks, num_layers, 1, page_size, 512] so slicing one layer yields
    # stride(0) == num_layers * page_size * 512 (exact vLLM 0.32 BLNHC striding).
    kv_all = torch.zeros((num_blocks, num_layers, 1, page_size, 512), dtype=k_c.dtype, device=device)
    kv = kv_all[:, layer_idx]
    bt = torch.full((batch, pages_per_req), -1, dtype=torch.int32, device=device)
    for b in range(batch):
        for p in range(pages_per_req):
            pid = int(perm[b * pages_per_req + p].item())
            bt[b, p] = pid
            lo = p * page_size
            hi = min(lo + page_size, kv_len)
            kv[pid, 0, : hi - lo, :256] = k_c[b, lo:hi, 0]
            kv[pid, 0, : hi - lo, 256:] = v_c[b, lo:hi, 0]
    kc, vc = kv.transpose(1, 2).split(256, dim=-1)
    assert kc.stride(1) == 512 and vc.stride(1) == 512
    assert kc.stride(0) == num_layers * page_size * 512
    assert not kc.is_contiguous() and not vc.is_contiguous()
    return kv_all, kc, vc, bt


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.full
@_REQUIRE_SM100
def test_qwen38_qsa_v32_interleaved_paged_0ulp_and_cudagraph(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SM100 CuTe QSA natively handles vLLM 0.32 BLNHC & LBNHC interleaved KV, valid_count & fused gate."""
    device = torch.device("cuda")

    def _forbid(*_a, **_kw):
        raise AssertionError("unexpected Triton QSA fallback on vLLM 0.32 interleaved KV cache")

    # 1. Decode across all 6 SM100 tiers + BLNHC block-outermost stride + non-64 page_size + straddle + empty mix.
    decode_cases = (
        (1, 256, 1600, 12, "dense"),
        (1, 2051, 1600, 12, "straddle"),
        (16, 513, 1600, 12, "straddle"),
        (32, 1025, 1600, 4, "empty_mix"),
        (64, 512, 1600, 12, "dense"),
        (64, 2051, 1600, 6, "straddle"),
        (96, 256, 1600, 12, "dense"),
        (96, 512, 1600, 4, "empty_mix"),
        (128, 1025, 1600, 4, "scattered"),
        (192, 512, 1600, 4, "dense"),
        (256, 2051, 1600, 1, "straddle"),
        (8, 200, 16, 12, "dense"),
        (64, 500, 80, 12, "straddle"),
    )
    orig_partial = qsa_paged._qwen38_qsa_split_paged_partial_kernel
    orig_merge = qsa_paged._qwen38_qsa_sequential_merge_kernel
    orig_fake = qsa_paged._qwen38_qsa_fake_split_sparse_paged_attention

    for batch, kv_len, page_size, num_layers, mode in decode_cases:
        gen = torch.Generator(device="cpu").manual_seed(8100 + batch * 37 + kv_len + page_size)
        q_d = (torch.randn((batch, 6, 256), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(device)
        g_d = (torch.randn((batch, 6, 256), generator=gen, dtype=torch.float32) * 1.5).bfloat16().to(device)
        k_c = (torch.randn((batch, kv_len, 1, 256), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(device)
        v_c = (torch.randn((batch, kv_len, 1, 256), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(device)
        _kv, kc, vc, bt = _make_v32_interleaved_kv(
            k_c, v_c, page_size=page_size, num_layers=num_layers, layer_idx=num_layers // 2, seed=batch + kv_len,
        )
        t2r = torch.arange(batch, dtype=torch.int32, device=device)

        idx_2052 = torch.full((batch, 2052), -1, dtype=torch.int32, device=device)
        take = min(kv_len, 2051)
        if mode == "dense":
            idx_2052[:, :take] = torch.arange(take, dtype=torch.int32, device=device).unsqueeze(0)
            idx_2052[:, 2051] = take
        elif mode == "scattered":
            perm = torch.arange(take, dtype=torch.int32, device=device)
            perm[: min(64, take)] = torch.flip(perm[: min(64, take)], dims=[0])
            idx_2052[:, :take] = perm.unsqueeze(0)
            idx_2052[:, 2051] = take
        elif mode == "straddle":
            start = 12 if kv_len > 100 else 0
            cnt = min(kv_len - start, 2051)
            idx_2052[:, :cnt] = torch.arange(start, start + cnt, dtype=torch.int32, device=device).unsqueeze(0)
            idx_2052[:, 2051] = cnt
        else:
            for b in range(batch):
                if b % 4 == 0:
                    idx_2052[b, 2051] = 0
                else:
                    cnt = min(kv_len, (b * 37) % (take + 1))
                    if cnt > 0:
                        idx_2052[b, :cnt] = torch.arange(cnt, dtype=torch.int32, device=device)
                    idx_2052[b, 2051] = cnt

        # Forbid Triton fallback to prove native SM100 CuTe execution.
        with monkeypatch.context() as mp:
            mp.setattr(qsa_paged, "_qwen38_qsa_fake_split_sparse_paged_attention", _forbid)
            mp.setattr(qsa_paged, "_qwen38_qsa_split_paged_partial_kernel", _forbid)
            mp.setattr(qsa_paged, "_qwen38_qsa_sequential_merge_kernel", _forbid)
            mp.setattr(qsa_paged, "_NATIVE_PARTIAL_KERNEL", _forbid)
            mp.setattr(qsa_paged, "_NATIVE_MERGE_KERNEL", _forbid)
            out_u = qsa_paged.qwen38_qsa_fixed_sparse_paged_attention(q_d, kc, vc, idx_2052, bt, t2r)
            out_g = qsa_paged.qwen38_qsa_fixed_sparse_paged_attention(
                q_d, kc, vc, idx_2052, bt, t2r, output_gate=g_d.view(batch, -1),
            )
            out_g_2051 = qsa_paged.qwen38_qsa_fixed_sparse_paged_attention(
                q_d, kc, vc, idx_2052[:, :2051], bt, t2r, output_gate=g_d,
            )

        # Exact 0-ULP D == F parity against contiguous SM100 CuTe forward.
        q24 = torch.zeros((batch, 24, 256), dtype=torch.bfloat16, device=device)
        g24 = torch.zeros((batch, 24, 256), dtype=torch.bfloat16, device=device)
        q24[:, :6] = q_d
        g24[:, :6] = g_d
        k_flat = torch.zeros((batch * kv_len, 2, 256), dtype=torch.bfloat16, device=device)
        v_flat = torch.zeros((batch * kv_len, 2, 256), dtype=torch.bfloat16, device=device)
        k_flat[:, :1] = k_c.reshape(batch * kv_len, 1, 256)
        v_flat[:, :1] = v_c.reshape(batch * kv_len, 1, 256)
        seq_starts = torch.arange(batch, dtype=torch.int64, device=device) * kv_len
        seq_lens = torch.full((batch,), kv_len, dtype=torch.int32, device=device)
        out_cu = qsa_contig.qwen38_qsa_fixed_sparse_contiguous_attention(
            q24, k_flat, v_flat, idx_2052[:, :2051].contiguous(), seq_starts, seq_lens, t2r,
        )[:, :6]
        out_cg = qsa_contig.qwen38_qsa_fixed_sparse_contiguous_attention(
            q24, k_flat, v_flat, idx_2052[:, :2051].contiguous(), seq_starts, seq_lens, t2r, gate=g24,
        )[:, :6]

        # Cross-check Gate-2 parity against Triton split-8 reference on interleaved KV.
        with monkeypatch.context() as mp:
            mp.setattr(qsa_paged, "_NATIVE_PARTIAL_KERNEL", orig_partial)
            mp.setattr(qsa_paged, "_NATIVE_MERGE_KERNEL", orig_merge)
            mp.setattr(qsa_paged, "_qwen38_qsa_fake_split_sparse_paged_attention", orig_fake)
            out_triton_g = qsa_paged.qwen38_qsa_fixed_sparse_paged_attention(
                q_d, kc, vc, idx_2052, bt, t2r, output_gate=g_d, _route=qsa_paged.qwen38_qsa_fixed_route(),
            )
        torch.cuda.synchronize()

        assert _diff_bits(out_u, out_cu) == 0, f"D==F ungated mismatch at B={batch} L={kv_len} P={page_size} {mode}"
        assert _diff_bits(out_g, out_cg) == 0, f"D==F gated mismatch at B={batch} L={kv_len} P={page_size} {mode}"
        assert _diff_bits(out_g_2051, out_cg) == 0, f"2051-slice mismatch at B={batch} L={kv_len} P={page_size} {mode}"
        assert (out_g.float() - out_triton_g.float()).abs().max().item() < 1e-2

    # 2. Prefill (split-8 compact <= 2048 and dynamic-LPT > 2048) on vLLM 0.32 interleaved PAGE_SIZE=1600.
    for num_reqs, plen in ((2, 512), (2, 1605)):
        rows = num_reqs * plen
        gen = torch.Generator(device="cpu").manual_seed(8500 + rows)
        q_p = (torch.randn((rows, 6, 256), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(device)
        g_p = (torch.randn((rows, 6, 256), generator=gen, dtype=torch.float32) * 1.5).bfloat16().to(device)
        k_c = (torch.randn((num_reqs, plen, 1, 256), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(device)
        v_c = (torch.randn((num_reqs, plen, 1, 256), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(device)
        _kv, kc, vc, bt = _make_v32_interleaved_kv(
            k_c, v_c, page_size=1600, num_layers=12, layer_idx=5, seed=rows,
        )
        t2r = torch.arange(num_reqs, dtype=torch.int32, device=device).repeat_interleave(plen)
        pos = torch.arange(plen, dtype=torch.int32, device=device).repeat(num_reqs)
        cols = torch.arange(2051, dtype=torch.int32, device=device)[None, :]
        take = torch.minimum(pos + 1, torch.full_like(pos, 2051))
        idx_2052 = torch.full((rows, 2052), -1, dtype=torch.int32, device=device)
        idx_2052[:, :2051] = torch.where(cols < take[:, None], cols, torch.full_like(cols, -1))
        idx_2052[:, 2051] = take

        with monkeypatch.context() as mp:
            mp.setattr(qsa_paged, "_qwen38_qsa_fake_split_sparse_paged_attention", _forbid)
            mp.setattr(qsa_paged, "_qwen38_qsa_split_paged_partial_kernel", _forbid)
            out_pg = qsa_paged.qwen38_qsa_fixed_sparse_paged_attention(
                q_p, kc, vc, idx_2052, bt, t2r, output_gate=g_p,
            )

        q24 = torch.zeros((rows, 24, 256), dtype=torch.bfloat16, device=device)
        g24 = torch.zeros((rows, 24, 256), dtype=torch.bfloat16, device=device)
        q24[:, :6] = q_p
        g24[:, :6] = g_p
        k_flat = torch.zeros((rows, 2, 256), dtype=torch.bfloat16, device=device)
        v_flat = torch.zeros((rows, 2, 256), dtype=torch.bfloat16, device=device)
        k_flat[:, :1] = k_c.reshape(rows, 1, 256)
        v_flat[:, :1] = v_c.reshape(rows, 1, 256)
        seq_starts = torch.arange(num_reqs, dtype=torch.int64, device=device) * plen
        seq_lens = torch.full((num_reqs,), plen, dtype=torch.int32, device=device)
        out_fg = qsa_contig.qwen38_qsa_fixed_sparse_contiguous_attention(
            q24, k_flat, v_flat, idx_2052[:, :2051].contiguous(), seq_starts, seq_lens, t2r, gate=g24,
        )[:, :6]
        torch.cuda.synchronize()
        assert _diff_bits(out_pg, out_fg) == 0, f"P==F gated mismatch on v0.32 interleaved at rows={rows}"

    # 3. Changed-input CUDA Graph 0-ULP replay on vLLM 0.32 interleaved decode (B=64, B=96, B=192).
    for batch in (64, 96, 192):
        kv_len = 512
        q_a = (torch.randn((batch, 6, 256), device=device, dtype=torch.float32) * 0.5).bfloat16()
        q_b = (torch.randn((batch, 6, 256), device=device, dtype=torch.float32) * 0.5).bfloat16()
        g_a = (torch.randn((batch, 6, 256), device=device, dtype=torch.float32) * 1.2).bfloat16()
        g_b = (torch.randn((batch, 6, 256), device=device, dtype=torch.float32) * 1.2).bfloat16()
        k_c = (torch.randn((batch, kv_len, 1, 256), device=device, dtype=torch.float32) * 0.5).bfloat16()
        v_c = (torch.randn((batch, kv_len, 1, 256), device=device, dtype=torch.float32) * 0.5).bfloat16()
        _kv, kc, vc, bt = _make_v32_interleaved_kv(
            k_c, v_c, page_size=1600, num_layers=12, layer_idx=7, seed=batch,
        )
        idx_2052 = torch.full((batch, 2052), -1, dtype=torch.int32, device=device)
        idx_2052[:, :kv_len] = torch.arange(kv_len, dtype=torch.int32, device=device).unsqueeze(0)
        idx_2052[:, 2051] = kv_len
        t2r = torch.arange(batch, dtype=torch.int32, device=device)
        fn = lambda q_in, g_in: qsa_paged.qwen38_qsa_fixed_sparse_paged_attention(
            q_in, kc, vc, idx_2052, bt, t2r, output_gate=g_in,
        )
        assert_zero_host_sync(fn, q_a, g_a)
        assert_cuda_graph_changed_input_0ulp(fn, (q_a, g_a), (q_b, g_b), label=f"qwen38_qsa_v32_b{batch}")

    # 4. Exact CUDA-vs-CPU parity for coalesced v0.32 ordered block expansion across edge rows.
    from invariant_kernel.integrations.vllm.qwen3_8.qsa_selection import (
        qwen38_qsa_v32_ordered_expand_block_indices,
    )

    exp_rows = 12
    gen_e = torch.Generator(device="cpu").manual_seed(9123)
    blk_cpu = torch.randint(0, 4096, (exp_rows, 512), generator=gen_e, dtype=torch.int32)
    blk_cpu[0, :4] = torch.tensor([10, -1, 5, 2], dtype=torch.int32)
    qpos_cpu = torch.tensor([-1, 0, 1, 2, 3, 4, 15, 2047, 2048, 2049, 2050, 3999], dtype=torch.int64)
    vis_cpu = torch.tensor([0, 0, 0, 1, 1, 1, 4, 512, 512, 512, 512, 999], dtype=torch.int32)
    out_cpu = torch.full((exp_rows, 2052), 77, dtype=torch.int32)
    out_gpu = torch.full((exp_rows, 2052), 77, dtype=torch.int32, device=device)
    qwen38_qsa_v32_ordered_expand_block_indices(blk_cpu, qpos_cpu, vis_cpu, 4, 2048, out_cpu)
    qwen38_qsa_v32_ordered_expand_block_indices(
        blk_cpu.to(device), qpos_cpu.to(device), vis_cpu.to(device), 4, 2048, out_gpu,
    )
    torch.cuda.synchronize()
    assert torch.equal(out_gpu.cpu(), out_cpu), "v0.32 ordered expand CUDA vs CPU mismatch"


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.full
@_REQUIRE_SM100
@pytest.mark.parametrize(
    "batch,kv_len,expected_route",
    [
        (1, 2048, "decode_cluster8"),
        (1, 8192, "decode_cluster8"),
        (16, 2048, "decode_pdl_merge"),
        (16, 8192, "decode_pdl_merge"),
        (64, 2048, "decode_cluster2"),
        (64, 8192, "decode_cluster2"),
        (96, 2048, "decode_cluster1"),
        (96, 8192, "decode_cluster1"),
        (192, 2048, "decode_warp_mma"),
        (192, 8192, "decode_warp_mma"),
    ],
)
def test_qwen38_qsa_v32_blnhc_1600_stride512_fastpath_and_0ulp(
    monkeypatch: pytest.MonkeyPatch,
    batch: int,
    kv_len: int,
    expected_route: str,
) -> None:
    """Explicit vLLM 0.32 BLNHC (block_size=1600, stride=512, valid_count, fused gate) fast-path & 0-ULP guard."""
    device = torch.device("cuda")
    page_size = 1600
    num_layers = 12
    layer_idx = 5

    gen = torch.Generator(device="cpu").manual_seed(9600 + batch * 53 + kv_len)
    q_d = (torch.randn((batch, 6, 256), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(device)
    g_d = (torch.randn((batch, 6, 256), generator=gen, dtype=torch.float32) * 1.4).bfloat16().to(device)
    k_c = (torch.randn((batch, kv_len, 1, 256), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(device)
    v_c = (torch.randn((batch, kv_len, 1, 256), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(device)
    _kv_all, kc, vc, bt = _make_v32_interleaved_kv(
        k_c,
        v_c,
        page_size=page_size,
        num_layers=num_layers,
        layer_idx=layer_idx,
        seed=batch * 101 + kv_len,
    )
    assert kc.shape[1] == 1600 and kc.stride(1) == 512 and vc.stride(1) == 512
    assert kc.stride(0) == num_layers * page_size * 512
    t2r = torch.arange(batch, dtype=torch.int32, device=device)

    idx_2052 = torch.full((batch, 2052), -1, dtype=torch.int32, device=device)
    if kv_len <= 2048:
        idx_2052[:, :kv_len] = torch.arange(kv_len, dtype=torch.int32, device=device).unsqueeze(0)
        idx_2052[:, 2051] = kv_len
    else:
        # Sink (128) + trailing 1920 window crossing multiple 1600-token BLNHC blocks.
        sink = torch.arange(128, dtype=torch.int32, device=device)
        win = torch.arange(kv_len - 1920, kv_len, dtype=torch.int32, device=device)
        idx_2052[:, :2048] = torch.cat([sink, win], dim=0).unsqueeze(0)
        idx_2052[:, 2051] = 2048

    def _forbid(*_a, **_kw):
        raise AssertionError(
            f"unexpected Triton fallback on vLLM 0.32 BLNHC (B={batch}, kv={kv_len}, route={expected_route})"
        )

    orig_dec = qsa_cute_fwd._compile_qsa_cute_decode
    orig_wmma = qsa_cute_fwd._compile_qsa_cute_decode_warp_mma
    orig_merge = qsa_cute_fwd._compile_qsa_cute_merge
    dec_cfgs: list[tuple] = []
    wmma_cfgs: list[tuple] = []
    merge_cfgs: list[tuple] = []

    def _spy_dec(*a, **kw):
        dec_cfgs.append((a, kw))
        return orig_dec(*a, **kw)

    def _spy_wmma(*a, **kw):
        wmma_cfgs.append((a, kw))
        return orig_wmma(*a, **kw)

    def _spy_merge(*a, **kw):
        merge_cfgs.append((a, kw))
        return orig_merge(*a, **kw)

    with monkeypatch.context() as mp:
        mp.setattr(qsa_paged, "_qwen38_qsa_fake_split_sparse_paged_attention", _forbid)
        mp.setattr(qsa_paged, "_qwen38_qsa_split_paged_partial_kernel", _forbid)
        mp.setattr(qsa_paged, "_qwen38_qsa_sequential_merge_kernel", _forbid)
        mp.setattr(qsa_paged, "_NATIVE_PARTIAL_KERNEL", _forbid)
        mp.setattr(qsa_paged, "_NATIVE_MERGE_KERNEL", _forbid)
        mp.setattr(qsa_cute_fwd, "_compile_qsa_cute_decode", _spy_dec)
        mp.setattr(qsa_cute_fwd, "_compile_qsa_cute_decode_warp_mma", _spy_wmma)
        mp.setattr(qsa_cute_fwd, "_compile_qsa_cute_merge", _spy_merge)

        out_u = qsa_paged.qwen38_qsa_fixed_sparse_paged_attention(q_d, kc, vc, idx_2052, bt, t2r)
        out_g = qsa_paged.qwen38_qsa_fixed_sparse_paged_attention(
            q_d, kc, vc, idx_2052, bt, t2r, output_gate=g_d.view(batch, -1),
        )
        out_g_2051 = qsa_paged.qwen38_qsa_fixed_sparse_paged_attention(
            q_d, kc, vc, idx_2052[:, :2051], bt, t2r, output_gate=g_d,
        )

    if expected_route == "decode_warp_mma":
        assert len(wmma_cfgs) == 3 and len(dec_cfgs) == 0 and len(merge_cfgs) == 0
    elif expected_route == "decode_pdl_merge":
        assert len(dec_cfgs) == 3 and len(merge_cfgs) == 3 and len(wmma_cfgs) == 0
        assert all(args[0] == 8 and args[1] is True for args, _ in dec_cfgs)
    else:
        expected_cs = {"decode_cluster8": 8, "decode_cluster2": 2, "decode_cluster1": 1}[expected_route]
        assert len(dec_cfgs) == 3 and len(wmma_cfgs) == 0 and len(merge_cfgs) == 0
        assert all(args[0] == expected_cs and args[1] is False for args, _ in dec_cfgs)

    q24 = torch.zeros((batch, 24, 256), dtype=torch.bfloat16, device=device)
    g24 = torch.zeros((batch, 24, 256), dtype=torch.bfloat16, device=device)
    q24[:, :6] = q_d
    g24[:, :6] = g_d
    k_flat = torch.zeros((batch * kv_len, 2, 256), dtype=torch.bfloat16, device=device)
    v_flat = torch.zeros((batch * kv_len, 2, 256), dtype=torch.bfloat16, device=device)
    k_flat[:, :1] = k_c.reshape(batch * kv_len, 1, 256)
    v_flat[:, :1] = v_c.reshape(batch * kv_len, 1, 256)
    seq_starts = torch.arange(batch, dtype=torch.int64, device=device) * kv_len
    seq_lens = torch.full((batch,), kv_len, dtype=torch.int32, device=device)
    out_cu = qsa_contig.qwen38_qsa_fixed_sparse_contiguous_attention(
        q24, k_flat, v_flat, idx_2052[:, :2051].contiguous(), seq_starts, seq_lens, t2r,
    )[:, :6]
    out_cg = qsa_contig.qwen38_qsa_fixed_sparse_contiguous_attention(
        q24, k_flat, v_flat, idx_2052[:, :2051].contiguous(), seq_starts, seq_lens, t2r, gate=g24,
    )[:, :6]
    torch.cuda.synchronize()

    assert _diff_bits(out_u, out_cu) == 0, f"BLNHC ungated 0-ULP mismatch at B={batch} kv={kv_len}"
    assert _diff_bits(out_g, out_cg) == 0, f"BLNHC gated 0-ULP mismatch at B={batch} kv={kv_len}"
    assert _diff_bits(out_g_2051, out_cg) == 0, f"BLNHC 2051-col vs 2052-col mismatch at B={batch} kv={kv_len}"


def test_qwen38_qsa_backward_512k_int64_workspace_and_stride_contracts() -> None:
    """CPU contract: QsaBackwardSm100D256 workspace sizing and Int64 strides hold at 384K/512K (> 2**31/6144)."""
    from pathlib import Path
    from invariant_kernel.kernels.qwen38.qsa.backward import _qsa_d256

    for seqlen in (393216, 524288):
        assert seqlen * 24 * 256 > (1 << 31) - 1
        assert _qsa_d256.QsaBackwardSm100D256.workspace_lse_bytes(seqlen) == seqlen * 16 * 2 * 4
        assert _qsa_d256.QsaBackwardSm100D256.workspace_dkv_bytes(seqlen) == seqlen * 512 * 4

    src = Path(_qsa_d256.__file__).read_text(encoding="utf-8")
    assert src.count("Int64(q_row_stride)") >= 3
    assert "Int64(self.acc_kv_dim)" in src


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.full
@_REQUIRE_SM100
def test_qwen38_qsa_backward_512k_int64_fidelity_empty_topk_and_graph() -> None:
    """Anti-regression: SM100 QSA backward preserves exact fidelity, mdQ_zero, and 0-ULP dQ graph replay at 384K/512K."""
    import torch.nn.functional as F
    from invariant_kernel.integrations.transformers.qwen3_8.qsa_backward import (
        _qwen38_qsa_gate_vjp,
    )
    from invariant_kernel.kernels.qwen38.qsa.backward import qsa_backward

    device = torch.device("cuda")
    scale = 1.0 / 16.0

    for length in (393216, 524288):
        torch.manual_seed(3511 + length)
        q = (torch.randn((length, 24, 256), device=device, dtype=torch.bfloat16)) * 0.5
        k = (torch.randn((length, 2, 256), device=device, dtype=torch.bfloat16)) * 0.5
        v = (torch.randn((length, 2, 256), device=device, dtype=torch.bfloat16)) * 0.5
        gate = (torch.randn((length, 24, 256), device=device, dtype=torch.bfloat16)) * 0.5
        do = (torch.randn((length, 24, 256), device=device, dtype=torch.bfloat16)) * 0.5
        routes = _build_causal_sink_window_routes(length, device)
        counts = (routes >= 0).sum(dim=-1, dtype=torch.int32)

        _, ung, lse = qsa_contig.qwen38_qsa_fixed_sparse_contiguous_attention(
            q, k, v, routes, gate=gate, scale=scale, return_aux=True,
        )
        du, dgate = _qwen38_qsa_gate_vjp(do, ung, gate)
        dq4, dk4, dv4 = qsa_backward(
            q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0),
            ung.unsqueeze(0), du.unsqueeze(0), lse.unsqueeze(0),
            routes.unsqueeze(0), counts.unsqueeze(0),
            scale=scale,
        )
        torch.cuda.synchronize()
        dq, dk, dv = dq4[0], dk4[0], dv4[0]
        assert torch.isfinite(dq).all() and torch.isfinite(dk).all()
        assert torch.isfinite(dv).all() and torch.isfinite(dgate).all()

        # Verify sampled query rows straddling signed int32 boundary 2**31 / 6144 = 349,525.33.
        for r in (1024, 349525, 349526, length - 1):
            cnt = int(counts[r].item())
            idx = routes[r, :cnt].long()
            qr, kr, vr, dur = q[r].float(), k[idx].float(), v[idx].float(), du[r].float()
            dq_ref = torch.zeros_like(qr)
            for grp in range(2):
                qg = qr[grp * 12 : (grp + 1) * 12]
                dug = dur[grp * 12 : (grp + 1) * 12]
                kg, vg = kr[:, grp, :], vr[:, grp, :]
                p = torch.softmax((qg @ kg.T) * scale, dim=-1)
                og = p @ vg
                dp = dug @ vg.T
                d_val = (og * dug).sum(-1, keepdim=True)
                dq_ref[grp * 12 : (grp + 1) * 12] = (p * (dp - d_val) * scale) @ kg
            dq_cos = F.cosine_similarity(dq[r].float().flatten(), dq_ref.flatten(), dim=0).item()
            dq_mae = (dq[r].float() - dq_ref).abs().mean().item()
            assert dq_cos >= 0.9999 and dq_mae <= 1e-3, f"S={length} row={r}: cos={dq_cos} mae={dq_mae}"

        # Verify high-index KV token dK/dV accumulation above int32 boundary.
        kv_pos = length - 10
        dk_ref = torch.zeros((2, 256), dtype=torch.float32, device=device)
        dv_ref = torch.zeros((2, 256), dtype=torch.float32, device=device)
        for r in range(kv_pos, length):
            cnt = int(counts[r].item())
            idx = routes[r, :cnt].long()
            j = int((idx == kv_pos).nonzero(as_tuple=True)[0].item())
            qr, kr, vr, dur = q[r].float(), k[idx].float(), v[idx].float(), du[r].float()
            for grp in range(2):
                qg = qr[grp * 12 : (grp + 1) * 12]
                dug = dur[grp * 12 : (grp + 1) * 12]
                kg, vg = kr[:, grp, :], vr[:, grp, :]
                p = torch.softmax((qg @ kg.T) * scale, dim=-1)
                og = p @ vg
                dp = dug @ vg.T
                d_val = (og * dug).sum(-1, keepdim=True)
                ds = p * (dp - d_val) * scale
                dv_ref[grp] += p[:, j] @ dug
                dk_ref[grp] += ds[:, j] @ qg
        dk_cos = F.cosine_similarity(dk[kv_pos].float().flatten(), dk_ref.flatten(), dim=0).item()
        dv_cos = F.cosine_similarity(dv[kv_pos].float().flatten(), dv_ref.flatten(), dim=0).item()
        assert dk_cos >= 0.9999 and dv_cos >= 0.9999, f"S={length} kv={kv_pos}: dk_cos={dk_cos} dv_cos={dv_cos}"

        if length == 524288:
            # Verify mdQ_zero Int64 path on empty-topk rows above 349,526 + 512K CUDA Graph 0-ULP dQ replay.
            empty_rows = (0, 349525, 349526, length - 1)
            for r in empty_rows:
                counts[r] = 0
                routes[r].fill_(-1)
            q4, k4, v4, u4, du4, lse3, r4, c2 = (
                q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0),
                ung.unsqueeze(0), du.unsqueeze(0), lse.unsqueeze(0),
                routes.unsqueeze(0), counts.unsqueeze(0),
            )
            dq_z, _, _ = qsa_backward(q4, k4, v4, u4, du4, lse3, r4, c2, scale=scale)
            torch.cuda.synchronize()
            for r in empty_rows:
                assert dq_z[0, r].abs().max().item() == 0.0, f"Expected exact zero dQ at empty row {r}"
            assert dq_z[0, 349527].abs().max().item() > 0.0

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                dq_g, _, _ = qsa_backward(q4, k4, v4, u4, du4, lse3, r4, c2, scale=scale)
            torch.cuda.synchronize()
            du.mul_(-1.0)
            g.replay()
            dq_e, _, _ = qsa_backward(q4, k4, v4, u4, du4, lse3, r4, c2, scale=scale)
            torch.cuda.synchronize()
            assert _diff_bits(dq_g, dq_e) == 0, "512K QSA backward CUDA Graph dQ mismatch"
            del dq_z, dq_g, dq_e, g

        del q, k, v, gate, do, routes, counts, ung, lse, du, dgate, dq4, dk4, dv4, dq, dk, dv
        torch.cuda.empty_cache()


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.full
@_REQUIRE_SM100
def test_qwen38_qsa_heterogeneous_sparse_0ulp_cudagraph_and_latency_bound() -> None:
    """Verify exact 0-ULP parity (P==D==F, BLNHC, +1, empty/ragged, CUDA Graph) & latency bound on heterogeneous sparse QSA."""
    device = torch.device("cuda")

    def _real_indexer_routes(ns: int, sl: int, seed: int) -> torch.Tensor:
        rows = ns * sl
        gen = torch.Generator(device=device).manual_seed(seed)
        qi = torch.randn((rows, 4, 128), generator=gen, device=device, dtype=torch.bfloat16)
        kc = torch.randn((ns, (sl + 3) // 4, 128), generator=gen, device=device, dtype=torch.bfloat16)
        t2r = torch.arange(ns, dtype=torch.int32, device=device).repeat_interleave(sl)
        qpos = torch.arange(sl, dtype=torch.int64, device=device).repeat(ns)
        lens = torch.full((ns,), sl, dtype=torch.int32, device=device)
        return qsa_contig.qwen38_qsa_select_contiguous_tokens(qi, kc, t2r, qpos, lens)

    def _bench_ms(fn, warmup: int = 4, iters: int = 10) -> float:
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        st = torch.cuda.Event(enable_timing=True)
        ed = torch.cuda.Event(enable_timing=True)
        st.record()
        for _ in range(iters):
            fn()
        ed.record()
        torch.cuda.synchronize()
        return st.elapsed_time(ed) / iters

    # 1. Strict 0-ULP across +1 lengths, split-8 & dynamic-LPT boundaries, empty/ragged mixes, and BLNHC page_size=1600.
    for ns, sl, mode in (
        (1, 193, "real"),
        (1, 513, "real"),
        (1, 1025, "real"),
        (1, 1537, "real"),
        (1, 2049, "real"),
        (1, 4097, "real"),
        (3, 2100, "real"),
        (2, 256, "empty_het"),
    ):
        rows = ns * sl
        gen = torch.Generator(device=device).manual_seed(9800 + rows)
        q = (torch.randn((rows, 24, 256), generator=gen, device=device, dtype=torch.bfloat16) * 0.5).contiguous()
        k = (torch.randn((rows, 2, 256), generator=gen, device=device, dtype=torch.bfloat16) * 0.5).contiguous()
        v = (torch.randn((rows, 2, 256), generator=gen, device=device, dtype=torch.bfloat16) * 0.5).contiguous()
        g = (torch.randn((rows, 24, 256), generator=gen, device=device, dtype=torch.bfloat16) * 1.3).contiguous()
        starts = torch.arange(ns, dtype=torch.int64, device=device) * sl
        lens = torch.full((ns,), sl, dtype=torch.int32, device=device)
        t2r = torch.arange(ns, dtype=torch.int32, device=device).repeat_interleave(sl)

        if mode == "real":
            rt = _real_indexer_routes(ns, sl, seed=9900 + rows)
        else:
            rt = torch.full((rows, 2051), -1, dtype=torch.int32, device=device)
            for r in range(rows):
                if r % 3 == 1:
                    rt[r, :19] = torch.arange(r % 5, r % 5 + 19, dtype=torch.int32, device=device)
                elif r % 3 == 2:
                    rt[r, 1024:1032] = torch.arange(r % 7, r % 7 + 8, dtype=torch.int32, device=device)

        out_u = torch.empty_like(q)
        out_g = torch.empty_like(q)
        lse = torch.empty((rows, 24), device=device, dtype=torch.float32)
        assert qsa_cute_fwd.try_qwen38_qsa_cute_contiguous_forward(
            q, k, v, rt, starts, lens, t2r, out_u, gate=g, gated_out=out_g, lse=lse, write_ungated=True,
        )
        out_g_only = torch.empty_like(q)
        assert qsa_cute_fwd.try_qwen38_qsa_cute_contiguous_forward(
            q, k, v, rt, starts, lens, t2r, out_g_only, gate=g, gated_out=out_g_only, lse=None, write_ungated=False,
        )

        # Paged BLNHC (page_size=1600, stride=512, 2052-col valid_count) P == F 0-ULP check.
        _kv_all, kc_b, vc_b, bt_b = _make_v32_interleaved_kv(
            k[:, :1].view(ns, sl, 1, 256),
            v[:, :1].view(ns, sl, 1, 256),
            page_size=1600,
            num_layers=6,
            layer_idx=2,
            seed=rows,
        )
        q6 = q[:, :6].contiguous()
        g6 = g[:, :6].contiguous()
        valid_mask = rt >= 0
        col_idx = torch.arange(1, rt.shape[1] + 1, device=device, dtype=torch.int32).unsqueeze(0)
        valid_prefix_len = torch.where(valid_mask, col_idx, torch.zeros_like(col_idx)).max(dim=-1, keepdim=True).values
        rt2052 = torch.cat([rt, valid_prefix_len], dim=-1).contiguous()
        out_p = torch.empty_like(q6)
        out_pg = torch.empty_like(q6)
        assert qsa_cute_fwd.try_qwen38_qsa_cute_paged_forward(q6, kc_b, vc_b, rt, bt_b, t2r, out_p)
        assert qsa_cute_fwd.try_qwen38_qsa_cute_paged_forward(q6, kc_b, vc_b, rt2052, bt_b, t2r, out_pg, gate=g6)

        # Single-row r_q=1 reference (completely independent kernel path!) on sampled rows for BOTH out & lse!
        sample_rows = sorted({0, min(rows - 1, 17), min(rows - 1, 2055), rows - 1})
        for sr in sample_rows:
            out_r1 = torch.empty((1, 24, 256), device=device, dtype=torch.bfloat16)
            lse_r1 = torch.empty((1, 24), device=device, dtype=torch.float32)
            assert qsa_cute_fwd.try_qwen38_qsa_cute_contiguous_forward(
                q[sr : sr + 1].contiguous(),
                k,
                v,
                rt[sr : sr + 1].contiguous(),
                starts,
                lens,
                t2r[sr : sr + 1].contiguous(),
                out_r1,
                lse=lse_r1,
            )
            torch.cuda.synchronize()
            assert _diff_bits(out_u[sr : sr + 1], out_r1) == 0, f"F!=r_q=1 out mismatch at rows={rows} sr={sr}"
            assert torch.equal(lse[sr : sr + 1].view(torch.int32), lse_r1.view(torch.int32)), (
                f"F!=r_q=1 lse mismatch at rows={rows} sr={sr}"
            )

        torch.cuda.synchronize()
        assert _diff_bits(out_p, out_u[:, :6]) == 0, f"BLNHC P!=F ungated mismatch at rows={rows}"
        assert _diff_bits(out_pg, out_g[:, :6]) == 0, f"BLNHC P!=F gated mismatch at rows={rows}"
        assert _diff_bits(out_g_only, out_g) == 0, f"write_ungated=False mismatch at rows={rows}"
        assert _diff_bits(out_g, qsa_cute_fwd.qwen38_qsa_apply_sigmoid_gate(out_u, g)) == 0

    # 2. Zero host sync + changed-input CUDA Graph replay switching homogeneous <-> heterogeneous routes.
    for sl in (1025, 2560):
        gen = torch.Generator(device=device).manual_seed(9950 + sl)
        q_a = (torch.randn((sl, 24, 256), generator=gen, device=device, dtype=torch.bfloat16) * 0.5).contiguous()
        q_b = (torch.randn((sl, 24, 256), generator=gen, device=device, dtype=torch.bfloat16) * 0.5).contiguous()
        k_g = (torch.randn((sl, 2, 256), generator=gen, device=device, dtype=torch.bfloat16) * 0.5).contiguous()
        v_g = (torch.randn((sl, 2, 256), generator=gen, device=device, dtype=torch.bfloat16) * 0.5).contiguous()
        rt_hom = _build_causal_sink_window_routes(sl, device)
        rt_het = _real_indexer_routes(1, sl, seed=9970 + sl)
        if sl < 2048:
            # Force genuine per-query heterogeneous conflicts even below 2048.
            blk = torch.argsort(torch.rand((sl, sl // 4), generator=gen, device=device), dim=-1)[:, :128].sort(dim=-1).values
            rt_het = torch.full((sl, 2051), -1, dtype=torch.int32, device=device)
            rt_het[:, :512] = (blk.unsqueeze(-1) * 4 + torch.arange(4, device=device)).reshape(sl, 512).to(torch.int32)
        starts = torch.tensor([0], dtype=torch.int64, device=device)
        lens = torch.tensor([sl], dtype=torch.int32, device=device)
        t2r = torch.zeros((sl,), dtype=torch.int32, device=device)

        def _run_c(q_in: torch.Tensor, rt_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            o = torch.empty_like(q_in)
            l = torch.empty((sl, 24), device=device, dtype=torch.float32)
            assert qsa_cute_fwd.try_qwen38_qsa_cute_contiguous_forward(q_in, k_g, v_g, rt_in, starts, lens, t2r, o, lse=l)
            return o, l

        assert_zero_host_sync(_run_c, q_a, rt_het)
        assert_cuda_graph_changed_input_0ulp(_run_c, (q_a, rt_hom), (q_b, rt_het), label=f"qsa_hetero_c_{sl}")

    wc = qsa_cute_fwd._get_work_counters(device)
    hc = qsa_cute_fwd._get_het_counters(device)
    assert wc.tolist() == [0] * 8, f"Work counters did not self-reset: {wc.tolist()}"
    assert hc.tolist() == [0, 0], f"Het counters did not self-reset: {hc.tolist()}"

    # 3. Latency regression guard on real Qwen3.8 SFT 8x4096 heterogeneous routes (eliminates 6x-11x cliff).
    ns, sl = 8, 4096
    rows = ns * sl
    q = (torch.randn((rows, 24, 256), device=device, dtype=torch.bfloat16) * 0.5).contiguous()
    k = (torch.randn((rows, 2, 256), device=device, dtype=torch.bfloat16) * 0.5).contiguous()
    v = (torch.randn((rows, 2, 256), device=device, dtype=torch.bfloat16) * 0.5).contiguous()
    starts = torch.arange(ns, dtype=torch.int64, device=device) * sl
    lens = torch.full((ns,), sl, dtype=torch.int32, device=device)
    t2r = torch.arange(ns, dtype=torch.int32, device=device).repeat_interleave(sl)
    rt_hom = _build_causal_sink_window_routes(sl, device).repeat(ns, 1).contiguous()
    rt_het = _real_indexer_routes(ns, sl, seed=9999)
    out = torch.empty_like(q)
    lse = torch.empty((rows, 24), device=device, dtype=torch.float32)
    ms_hom = _bench_ms(lambda: qsa_cute_fwd.try_qwen38_qsa_cute_contiguous_forward(q, k, v, rt_hom, starts, lens, t2r, out, lse=lse))
    ms_het = _bench_ms(lambda: qsa_cute_fwd.try_qwen38_qsa_cute_contiguous_forward(q, k, v, rt_het, starts, lens, t2r, out, lse=lse))
    assert ms_het < 16.0, f"8x4096 heterogeneous QSA forward too slow: {ms_het:.3f} ms (expected < 16 ms)"
    assert (ms_het / ms_hom) <= 2.5, (
        f"8x4096 heterogeneous/homogeneous ratio regressed: {ms_het:.3f} / {ms_hom:.3f} = {ms_het / ms_hom:.2f}x"
    )


def test_qwen38_qsa_backward_v2_split_pass_and_int64_contracts() -> None:
    """CPU contract: SM100 v2 split-pass backward kernels keep Int64 512K addressing, AOT v2 keys & 0 env knobs."""
    from pathlib import Path
    from invariant_kernel.kernels.qwen38.qsa.backward import _bridge, _qsa_d256

    required_classes = (
        "QsaBackwardSm100D256",
        "QsaBwdLseOdOSm100",
        "QsaBwdPackBatchRoutesSm100",
        "QsaBwdQOuterCsrBuilderSm100",
        "QsaBwdDqDenseTileSm100",
        "QsaBwdDqSparseSm100",
        "QsaBwdKvCsrBuilderSm100",
        "QsaBwdDkvKvOuterSm100",
        "QsaBwdConvertDkvSm100",
    )
    for cls_name in required_classes:
        assert hasattr(_qsa_d256, cls_name), f"Missing SM100 v2 backward class: {cls_name}"

    assert _bridge._AOT_KEY_PREFIX == "qwen38_qsa_d256_sm100_bwd_v2"
    assert _bridge._select_kv_csr_tier(512) == 1024
    assert _bridge._select_kv_csr_tier(1024) == 1024
    assert _bridge._select_kv_csr_tier(2048) == 2048
    assert _bridge._select_kv_csr_tier(4096) == 4096
    assert _bridge._select_kv_csr_tier(8192) == 8192

    qsa_src = Path(_qsa_d256.__file__).read_text(encoding="utf-8")
    bridge_src = Path(_bridge.__file__).read_text(encoding="utf-8")
    for mod_name, src in (("_qsa_d256.py", qsa_src), ("_bridge.py", bridge_src)):
        assert "os.environ" not in src and "os.getenv" not in src, f"env knob found in {mod_name} (docs/implementation/knobs.md)"
    assert qsa_src.count("Int64(6144)") >= 6, "SM100 v2 Q/O/dO/dQ kernels must widen row offset with Int64(6144)"


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.full
@_REQUIRE_SM100
def test_qwen38_qsa_backward_v2_heterogeneous_unsorted_multibatch_cudagraph_and_latency() -> None:
    """Gate 2 fidelity, unsorted+empty rows, B>1 packing, zero-sync dense<->sparse CUDAGraph & latency bounds."""
    import torch.nn.functional as F
    from invariant_kernel.kernels.qwen38.qsa.backward import qsa_backward

    device = torch.device("cuda")
    scale = 1.0 / 16.0

    def _fp32_ref(q, k, v, do, rt, cnt):
        B, S, H, D = q.shape
        dq_r = torch.zeros((B, S, H, D), dtype=torch.float32, device=device)
        dk_r = torch.zeros((B, S, 2, D), dtype=torch.float32, device=device)
        dv_r = torch.zeros((B, S, 2, D), dtype=torch.float32, device=device)
        for bi in range(B):
            for ri in range(S):
                c = int(cnt[bi, ri].item())
                if c <= 0:
                    continue
                idx = rt[bi, ri, :c]
                idx = idx[(idx >= 0) & (idx < S)].long()
                if idx.numel() == 0:
                    continue
                qr, kr, vr, dor = q[bi, ri].float(), k[bi, idx].float(), v[bi, idx].float(), do[bi, ri].float()
                for grp in range(2):
                    qg = qr[grp * 12 : (grp + 1) * 12]
                    dog = dor[grp * 12 : (grp + 1) * 12]
                    kg, vg = kr[:, grp, :], vr[:, grp, :]
                    p = torch.softmax((qg @ kg.T) * scale, dim=-1)
                    og = p @ vg
                    dp = dog @ vg.T
                    dv_s = (og * dog).sum(-1, keepdim=True)
                    ds = p * (dp - dv_s) * scale
                    dq_r[bi, ri, grp * 12 : (grp + 1) * 12] = ds @ kg
                    dv_r[bi, idx, grp, :] += p.T @ dog
                    dk_r[bi, idx, grp, :] += ds.T @ qg
        return dq_r, dk_r, dv_r

    def _real_routes(ns: int, sl: int, seed: int):
        rows = ns * sl
        g = torch.Generator(device=device).manual_seed(seed)
        qi = torch.randn((rows, 4, 128), generator=g, device=device, dtype=torch.bfloat16)
        kc = torch.randn((ns, (sl + 3) // 4, 128), generator=g, device=device, dtype=torch.bfloat16)
        t2r = torch.arange(ns, dtype=torch.int32, device=device).repeat_interleave(sl)
        qpos = torch.arange(sl, dtype=torch.int64, device=device).repeat(ns)
        lens = torch.full((ns,), sl, dtype=torch.int32, device=device)
        rt = qsa_contig.qwen38_qsa_select_contiguous_tokens(qi, kc, t2r, qpos, lens)
        starts = torch.arange(ns, dtype=torch.int64, device=device) * sl
        return rt, starts, lens, t2r

    # 1. Gate 2 vs FP32 reference: unsorted+empty S=513 and non-64-aligned multi-batch B=3 x S=300.
    S = 513
    gen = torch.Generator(device=device).manual_seed(6101)
    q = (torch.randn((1, S, 24, 256), generator=gen, device=device, dtype=torch.bfloat16) * 0.5).contiguous()
    k = (torch.randn((1, S, 2, 256), generator=gen, device=device, dtype=torch.bfloat16) * 0.5).contiguous()
    v = (torch.randn((1, S, 2, 256), generator=gen, device=device, dtype=torch.bfloat16) * 0.5).contiguous()
    do = (torch.randn((1, S, 24, 256), generator=gen, device=device, dtype=torch.bfloat16) * 0.5).contiguous()
    rt = torch.full((1, S, 2051), -1, dtype=torch.int32, device=device)
    empty_rows = (0, 7, 128, 512)
    for ri in range(S):
        if ri in empty_rows:
            continue
        cand = torch.randperm(S, generator=gen, device=device, dtype=torch.int32)[:193]
        rt[0, ri, :193] = cand
    cnt = (rt >= 0).sum(dim=-1, dtype=torch.int32).contiguous()
    out = torch.zeros_like(q)
    lse = torch.full((1, S, 24), float("-inf"), dtype=torch.float32, device=device)
    for ri in range(S):
        c = int(cnt[0, ri].item())
        if c == 0:
            continue
        idx = rt[0, ri, :c].long()
        for grp in range(2):
            qg = q[0, ri, grp * 12 : (grp + 1) * 12].float()
            kg, vg = k[0, idx, grp].float(), v[0, idx, grp].float()
            sc = (qg @ kg.T) * scale
            lse[0, ri, grp * 12 : (grp + 1) * 12] = torch.logsumexp(sc, dim=-1)
            out[0, ri, grp * 12 : (grp + 1) * 12] = (torch.softmax(sc, dim=-1) @ vg).to(torch.bfloat16)
    dq, dk, dv = qsa_backward(q, k, v, out, do, lse, rt, cnt, scale=scale)
    torch.cuda.synchronize()
    dq_r, dk_r, dv_r = _fp32_ref(q, k, v, do, rt, cnt)
    for er in empty_rows:
        assert dq[0, er].abs().max().item() == 0.0, f"Empty row {er} non-zero dQ"
    for lbl, got, ref in (("dQ", dq, dq_r), ("dK", dk, dk_r), ("dV", dv, dv_r)):
        cos = F.cosine_similarity(got.float().flatten(), ref.flatten(), dim=0).item()
        assert cos >= 0.99999, f"Unsorted S=513 {lbl} cos={cos}"

    # Multi-batch B=3, S=300 (non-64-aligned)
    B_m, S_m = 3, 300
    q_m = (torch.randn((B_m, S_m, 24, 256), generator=gen, device=device, dtype=torch.bfloat16) * 0.5).contiguous()
    k_m = (torch.randn((B_m, S_m, 2, 256), generator=gen, device=device, dtype=torch.bfloat16) * 0.5).contiguous()
    v_m = (torch.randn((B_m, S_m, 2, 256), generator=gen, device=device, dtype=torch.bfloat16) * 0.5).contiguous()
    do_m = (torch.randn((B_m, S_m, 24, 256), generator=gen, device=device, dtype=torch.bfloat16) * 0.5).contiguous()
    rt_l, out_l, lse_l = [], [], []
    for bi in range(B_m):
        rb, st_b, ln_b, t2r_b = _real_routes(1, S_m, 6200 + bi)
        _, ob, lb = qsa_contig.qwen38_qsa_fixed_sparse_contiguous_attention(
            q_m[bi], k_m[bi], v_m[bi], rb, st_b, ln_b, t2r_b, gate=torch.zeros_like(q_m[bi]), return_aux=True,
        )
        rt_l.append(rb); out_l.append(ob); lse_l.append(lb)
    rt_m = torch.stack(rt_l, dim=0).contiguous()
    out_m = torch.stack(out_l, dim=0).contiguous()
    lse_m = torch.stack(lse_l, dim=0).contiguous()
    cnt_m = (rt_m >= 0).sum(dim=-1, dtype=torch.int32).contiguous()
    dq_m, dk_m, dv_m = qsa_backward(q_m, k_m, v_m, out_m, do_m, lse_m, rt_m, cnt_m, scale=scale)
    torch.cuda.synchronize()
    dq_mr, dk_mr, dv_mr = _fp32_ref(q_m, k_m, v_m, do_m, rt_m, cnt_m)
    for lbl, got, ref in (("dQ", dq_m, dq_mr), ("dK", dk_m, dk_mr), ("dV", dv_m, dv_mr)):
        cos = F.cosine_similarity(got.float().flatten(), ref.flatten(), dim=0).item()
        assert cos >= 0.99999, f"Multi-batch B=3 S=300 {lbl} cos={cos}"

    # 2. Zero host sync + changed-input CUDA Graph switching dense (8x4096) <-> sparse (1x32768) + latency guards.
    S32 = 32768
    q32 = (torch.randn((1, S32, 24, 256), generator=gen, device=device, dtype=torch.bfloat16) * 0.5).contiguous()
    k32 = (torch.randn((1, S32, 2, 256), generator=gen, device=device, dtype=torch.bfloat16) * 0.5).contiguous()
    v32 = (torch.randn((1, S32, 2, 256), generator=gen, device=device, dtype=torch.bfloat16) * 0.5).contiguous()
    do32 = (torch.randn((1, S32, 24, 256), generator=gen, device=device, dtype=torch.bfloat16) * 0.5).contiguous()

    def _pack_case(ns: int, sl: int, seed: int):
        rb, st_b, ln_b, t2r_b = _real_routes(ns, sl, seed)
        _, ob, lb = qsa_contig.qwen38_qsa_fixed_sparse_contiguous_attention(
            q32[0], k32[0], v32[0], rb, st_b, ln_b, t2r_b, gate=torch.zeros_like(q32[0]), return_aux=True,
        )
        if ns > 1:
            rb = torch.where(rb >= 0, rb + torch.arange(ns, dtype=torch.int32, device=device).repeat_interleave(sl).unsqueeze(1) * sl, rb).contiguous()
        cb = (rb >= 0).sum(dim=-1, dtype=torch.int32).contiguous()
        return rb.unsqueeze(0), cb.unsqueeze(0), ob.unsqueeze(0), lb.unsqueeze(0)

    rt_d, cnt_d, out_d, lse_d = _pack_case(8, 4096, 6301)
    rt_s, cnt_s, out_s, lse_s = _pack_case(1, 32768, 6302)

    assert_zero_host_sync(qsa_backward, q32, k32, v32, out_d, do32, lse_d, rt_d, cnt_d)
    assert_zero_host_sync(qsa_backward, q32, k32, v32, out_s, do32, lse_s, rt_s, cnt_s)

    rt_buf, cnt_buf, out_buf, lse_buf = rt_d.clone(), cnt_d.clone(), out_d.clone(), lse_d.clone()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        dq_g, dk_g, dv_g = qsa_backward(q32, k32, v32, out_buf, do32, lse_buf, rt_buf, cnt_buf, scale=scale)
    torch.cuda.synchronize()

    do32.mul_(-1.0)
    g.replay()
    dq_ed, _, _ = qsa_backward(q32, k32, v32, out_buf, do32, lse_buf, rt_buf, cnt_buf, scale=scale)
    torch.cuda.synchronize()
    assert _diff_bits(dq_g, dq_ed) == 0, "CUDAGraph dense 8x4096 dQ mismatch"

    rt_buf.copy_(rt_s); cnt_buf.copy_(cnt_s); out_buf.copy_(out_s); lse_buf.copy_(lse_s)
    g.replay()
    dq_es, dk_es, dv_es = qsa_backward(q32, k32, v32, out_buf, do32, lse_buf, rt_buf, cnt_buf, scale=scale)
    torch.cuda.synchronize()
    assert _diff_bits(dq_g, dq_es) == 0, "CUDAGraph dense->sparse 1x32768 dQ mismatch"
    assert F.cosine_similarity(dk_g.float().flatten(), dk_es.float().flatten(), dim=0).item() >= 0.999999
    assert F.cosine_similarity(dv_g.float().flatten(), dv_es.float().flatten(), dim=0).item() >= 0.999999

    def _bench_bwd(out_i, lse_i, rt_i, cnt_i, iters: int = 5) -> float:
        for _ in range(2):
            qsa_backward(q32, k32, v32, out_i, do32, lse_i, rt_i, cnt_i, scale=scale)
        torch.cuda.synchronize()
        st, ed = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        st.record()
        for _ in range(iters):
            qsa_backward(q32, k32, v32, out_i, do32, lse_i, rt_i, cnt_i, scale=scale)
        ed.record()
        torch.cuda.synchronize()
        return st.elapsed_time(ed) / iters

    ms_8x4k = _bench_bwd(out_d, lse_d, rt_d, cnt_d)
    ms_1x32k = _bench_bwd(out_s, lse_s, rt_s, cnt_s)
    assert ms_8x4k < 15.0, f"8x4096_het QSA backward regressed: {ms_8x4k:.3f} ms (expected < 15 ms)"
    assert ms_1x32k < 42.0, f"1x32768_het QSA backward regressed: {ms_1x32k:.3f} ms (expected < 42 ms)"


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.full
@_REQUIRE_SM100
def test_qwen38_qsa_paged_prefill_rq20_parallel_classify_0ulp_and_graph(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify rollout prefill (128 < rows <= 2048) r_q=20 + parallel (q_blocks, 8) classify 0-ULP, NaN-safety & CUDA Graph."""
    device = torch.device("cuda")

    # 1. Verify r_q=20 split-8 dispatch on 128 < rows <= 2048 and exact 0-ULP across dense, het, empty-last-row,
    #    LBNHC & BLNHC layouts, 2051 & 2052 valid_count, ungated & gated, and NaN/Inf in unused physical page slots.
    orig_cls = qsa_cute_fwd._compile_qsa_cute_classify
    orig_fwd = qsa_cute_fwd._compile_qsa_cute_fwd
    orig_partial = qsa_paged._qwen38_qsa_split_paged_partial_kernel
    orig_merge = qsa_paged._qwen38_qsa_sequential_merge_kernel

    for rows in (1, 8, 64, 128, 193, 256, 512, 513, 1024, 1025, 1536, 2048, 4096):
        pages = (rows + 63) // 64
        gen = torch.Generator(device="cpu").manual_seed(14000 + rows)
        q = (torch.randn((rows, 6, 256), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(device)
        gate = (torch.randn((rows, 6, 256), generator=gen, dtype=torch.float32) * 1.3).bfloat16().to(device)
        k_c = (torch.randn((1, rows, 1, 256), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(device)
        v_c = (torch.randn((1, rows, 1, 256), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(device)
        kp, vp, bt = _make_paged_kv(k_c, v_c, seed=rows + 7, scatter_pages=True)
        # Poison unused tail slots of the last physical page with NaN/Inf to guard partial-tile K-TMA + V cp.async.
        rem_tail = pages * 64 - rows
        if rem_tail > 0:
            last_pid = int(bt[0, pages - 1].item())
            kp[last_pid, 64 - rem_tail :] = float("nan")
            vp[last_pid, 64 - rem_tail :] = float("inf")
        t2r = torch.zeros((rows,), dtype=torch.int32, device=device)

        q24 = torch.zeros((rows, 24, 256), dtype=torch.bfloat16, device=device)
        g24 = torch.zeros((rows, 24, 256), dtype=torch.bfloat16, device=device)
        q24[:, :6] = q
        g24[:, :6] = gate
        k24 = torch.zeros((rows, 2, 256), dtype=torch.bfloat16, device=device)
        v24 = torch.zeros((rows, 2, 256), dtype=torch.bfloat16, device=device)
        k24[:, :1] = k_c[0]
        v24[:, :1] = v_c[0]
        starts = torch.tensor([0], dtype=torch.int64, device=device)
        lens = torch.tensor([rows], dtype=torch.int32, device=device)

        modes = ("dense",) if rows <= 128 or rows == 4096 else ("dense", "het", "empty_last_row")
        for mode in modes:
            if mode == "dense":
                rt = _build_causal_sink_window_routes(rows, device)
            elif mode == "het":
                n_blks = max(1, min(128, rows // 4))
                g_d = torch.Generator(device=device).manual_seed(14500 + rows)
                blk = (
                    torch.argsort(torch.rand((rows, max(1, rows // 4)), generator=g_d, device=device), dim=-1)[
                        :, :n_blks
                    ]
                    .sort(dim=-1)
                    .values
                )
                rt = torch.full((rows, 2051), -1, dtype=torch.int32, device=device)
                rt[:, : n_blks * 4] = (
                    blk.unsqueeze(-1) * 4 + torch.arange(4, device=device)
                ).reshape(rows, n_blks * 4).to(torch.int32)
            else:
                # Non-causal empty-last-row-in-block + split-7 tail cols (2048..2050) to exercise full fallback scan.
                rt = torch.full((rows, 2051), -1, dtype=torch.int32, device=device)
                for r in range(rows):
                    if (r % 20) != 19 and r != rows - 1:
                        rt[r, 1024:1040] = torch.arange(16, dtype=torch.int32, device=device)
                        rt[r, 2048:2051] = torch.tensor([16, 17, 18], dtype=torch.int32, device=device)

            valid_mask = rt >= 0
            col_idx = torch.arange(1, 2052, dtype=torch.int32, device=device).unsqueeze(0)
            vc = torch.where(valid_mask, col_idx, torch.zeros_like(col_idx)).max(dim=-1, keepdim=True).values
            rt2052 = torch.cat([rt, vc], dim=-1).contiguous()

            cls_seen: list[tuple] = []
            fwd_seen: list[tuple] = []
            with monkeypatch.context() as mp:
                mp.setattr(
                    qsa_cute_fwd,
                    "_compile_qsa_cute_classify",
                    lambda *a, **kw: (cls_seen.append(a), orig_cls(*a, **kw))[1],
                )
                mp.setattr(
                    qsa_cute_fwd,
                    "_compile_qsa_cute_fwd",
                    lambda *a, **kw: (fwd_seen.append(a), orig_fwd(*a, **kw))[1],
                )
                out_u = qsa_paged.qwen38_qsa_fixed_sparse_paged_attention(q, kp, vp, rt, bt, t2r)
                out_u2 = qsa_paged.qwen38_qsa_fixed_sparse_paged_attention(q, kp, vp, rt2052, bt, t2r)
                out_g = qsa_paged.qwen38_qsa_fixed_sparse_paged_attention(
                    q, kp, vp, rt, bt, t2r, output_gate=gate,
                )
                out_g2 = qsa_paged.qwen38_qsa_fixed_sparse_paged_attention(
                    q, kp, vp, rt2052, bt, t2r, output_gate=gate,
                )
            if 128 < rows <= 2048:
                assert cls_seen == [(6, 20, True)] * 4, f"Expected r_q=20 split classify at rows={rows}, got {cls_seen}"
                assert fwd_seen == [(6, 20, True, True, False)] * 4, f"Expected r_q=20 split fwd at rows={rows}, got {fwd_seen}"

            ref_u = qsa_contig.qwen38_qsa_fixed_sparse_contiguous_attention(
                q24, k24, v24, rt, starts, lens, t2r,
            )[:, :6]
            ref_g = qsa_contig.qwen38_qsa_fixed_sparse_contiguous_attention(
                q24, k24, v24, rt, starts, lens, t2r, gate=g24,
            )[:, :6]
            torch.cuda.synchronize()
            assert torch.isfinite(out_u).all() and torch.isfinite(out_g).all()
            assert _diff_bits(out_u, ref_u) == 0, f"LBNHC ungated 0-ULP mismatch at rows={rows} mode={mode}"
            assert _diff_bits(out_u, out_u2) == 0, f"2051!=2052 ungated mismatch at rows={rows} mode={mode}"
            assert _diff_bits(out_g, ref_g) == 0, f"LBNHC gated 0-ULP mismatch at rows={rows} mode={mode}"
            assert _diff_bits(out_g, out_g2) == 0, f"2051!=2052 gated mismatch at rows={rows} mode={mode}"

            # Also cross-check BLNHC (page_size=1600, stride=512) and Triton split-8 oracle on key lengths.
            if rows in (193, 513, 1024, 1025, 2048):
                _kv_b, kc_b, vc_b, bt_b = _make_v32_interleaved_kv(
                    k_c, v_c, page_size=1600, num_layers=6, layer_idx=3, seed=rows + 31,
                )
                out_bu = qsa_paged.qwen38_qsa_fixed_sparse_paged_attention(q, kc_b, vc_b, rt2052, bt_b, t2r)
                out_bg = qsa_paged.qwen38_qsa_fixed_sparse_paged_attention(
                    q, kc_b, vc_b, rt2052, bt_b, t2r, output_gate=gate,
                )
                with monkeypatch.context() as mp:
                    mp.setattr(qsa_paged, "_NATIVE_PARTIAL_KERNEL", orig_partial)
                    mp.setattr(qsa_paged, "_NATIVE_MERGE_KERNEL", orig_merge)
                    out_tr = qsa_paged.qwen38_qsa_fixed_sparse_paged_attention(
                        q, kp, vp, rt, bt, t2r, _route=qsa_paged.qwen38_qsa_fixed_route(),
                    )
                torch.cuda.synchronize()
                assert _diff_bits(out_bu, ref_u) == 0, f"BLNHC ungated mismatch at rows={rows} mode={mode}"
                assert _diff_bits(out_bg, ref_g) == 0, f"BLNHC gated mismatch at rows={rows} mode={mode}"
                assert (out_u.float() - out_tr.float()).abs().max().item() < 1e-2

    # 2. Batch invariance (B=1 == B=3 packed multi-request prefill spanning r_q=20 boundaries at rows=1025).
    req_lens = (300, 412, 313)  # sum = 1025
    total_b = sum(req_lens)
    gen_b = torch.Generator(device="cpu").manual_seed(14900)
    q_list, k_list, v_list, rt_list, out_single_list = [], [], [], [], []
    for ri, rl in enumerate(req_lens):
        qi = (torch.randn((rl, 6, 256), generator=gen_b, dtype=torch.float32) * 0.5).bfloat16().to(device)
        ki = (torch.randn((1, rl, 1, 256), generator=gen_b, dtype=torch.float32) * 0.5).bfloat16().to(device)
        vi = (torch.randn((1, rl, 1, 256), generator=gen_b, dtype=torch.float32) * 0.5).bfloat16().to(device)
        kpi, vpi, bti = _make_paged_kv(ki, vi, seed=14900 + ri, scatter_pages=True)
        rti = _build_causal_sink_window_routes(rl, device)
        t2ri = torch.zeros((rl,), dtype=torch.int32, device=device)
        out_single_list.append(qsa_paged.qwen38_qsa_fixed_sparse_paged_attention(qi, kpi, vpi, rti, bti, t2ri))
        q_list.append(qi); k_list.append(ki); v_list.append(vi); rt_list.append(rti)

    max_rl = max(req_lens)
    k_pad = torch.zeros((len(req_lens), max_rl, 1, 256), dtype=torch.bfloat16, device=device)
    v_pad = torch.zeros((len(req_lens), max_rl, 1, 256), dtype=torch.bfloat16, device=device)
    for ri, rl in enumerate(req_lens):
        k_pad[ri, :rl] = k_list[ri][0]
        v_pad[ri, :rl] = v_list[ri][0]
    kp_b, vp_b, bt_b = _make_paged_kv(k_pad, v_pad, seed=14999, scatter_pages=True)
    q_b = torch.cat(q_list, dim=0).contiguous()
    rt_b = torch.cat(rt_list, dim=0).contiguous()
    t2r_b = torch.cat(
        [torch.full((rl,), ri, dtype=torch.int32, device=device) for ri, rl in enumerate(req_lens)]
    ).contiguous()
    out_batched = qsa_paged.qwen38_qsa_fixed_sparse_paged_attention(q_b, kp_b, vp_b, rt_b, bt_b, t2r_b)
    torch.cuda.synchronize()
    assert _diff_bits(out_batched, torch.cat(out_single_list, dim=0)) == 0, "B=1 != B=3 packed prefill mismatch"
    assert total_b == 1025

    # 3. Zero host sync + changed-input CUDA Graph replay switching dense <-> heterogeneous routes at 1024/1025/2048.
    for sl in (1024, 1025, 2048):
        pages = (sl + 63) // 64
        g_cg = torch.Generator(device=device).manual_seed(15100 + sl)
        q_a = (torch.randn((sl, 6, 256), generator=g_cg, device=device, dtype=torch.bfloat16) * 0.5).contiguous()
        q_b2 = (torch.randn((sl, 6, 256), generator=g_cg, device=device, dtype=torch.bfloat16) * 0.5).contiguous()
        g_a = (torch.randn((sl, 6, 256), generator=g_cg, device=device, dtype=torch.bfloat16) * 1.1).contiguous()
        g_b2 = (torch.randn((sl, 6, 256), generator=g_cg, device=device, dtype=torch.bfloat16) * 1.1).contiguous()
        kc_g = (torch.randn((pages, 64, 1, 256), generator=g_cg, device=device, dtype=torch.bfloat16) * 0.5).contiguous()
        vc_g = (torch.randn((pages, 64, 1, 256), generator=g_cg, device=device, dtype=torch.bfloat16) * 0.5).contiguous()
        bt_g = torch.arange(pages, dtype=torch.int32, device=device).unsqueeze(0)
        t2r_g = torch.zeros((sl,), dtype=torch.int32, device=device)
        rt_hom = _build_causal_sink_window_routes(sl, device)
        blk = (
            torch.argsort(torch.rand((sl, sl // 4), generator=g_cg, device=device), dim=-1)[:, :128]
            .sort(dim=-1)
            .values
        )
        rt_het = torch.full((sl, 2051), -1, dtype=torch.int32, device=device)
        rt_het[:, :512] = (blk.unsqueeze(-1) * 4 + torch.arange(4, device=device)).reshape(sl, 512).to(torch.int32)

        def _run_paged(q_in: torch.Tensor, g_in: torch.Tensor, rt_in: torch.Tensor) -> torch.Tensor:
            return qsa_paged.qwen38_qsa_fixed_sparse_paged_attention(
                q_in, kc_g, vc_g, rt_in, bt_g, t2r_g, output_gate=g_in,
            )

        assert_zero_host_sync(_run_paged, q_a, g_a, rt_hom)
        assert_zero_host_sync(_run_paged, q_a, g_a, rt_het)
        assert_cuda_graph_changed_input_0ulp(
            _run_paged,
            (q_a, g_a, rt_hom),
            (q_b2, g_b2, rt_het),
            label=f"qsa_paged_rq20_hom_to_het_{sl}",
        )
        assert_cuda_graph_changed_input_0ulp(
            _run_paged,
            (q_b2, g_b2, rt_het),
            (q_a, g_a, rt_hom),
            label=f"qsa_paged_rq20_het_to_hom_{sl}",
        )

    wc = qsa_cute_fwd._get_work_counters(device)
    hc = qsa_cute_fwd._get_het_counters(device)
    assert wc.tolist() == [0] * 8, f"Work counters did not self-reset: {wc.tolist()}"
    assert hc.tolist() == [0, 0], f"Het counters did not self-reset: {hc.tolist()}"

