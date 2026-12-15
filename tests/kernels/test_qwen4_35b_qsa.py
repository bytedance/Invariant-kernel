# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Qwen4-35B (16Q/2KV & 8Q/1KV) and Qwen3.8 (24Q/2KV & 6Q/1KV) SM100 QSA kernel tests.

Covers:
1. CPU geometry, SMEM alias guard (g=8, r_q=16 split_mode overflow), merge/decode/backward
   class parameterization contracts.
2. Exact 0-ULP P == D == F invariance for (16Q, 2KV) and (8Q, 1KV) across dense (S=128, 1024),
   sparse (S=2052, 4096), +1 odd (S=2053, 4097), both LBNHC and vLLM 0.32 BLHNC paged KV
   layouts, ragged/batch relocation, all decode cluster/warp-MMA tiers, and fused output gate.
3. Exact 0-ULP SM100 CuTe qk_gate_sm100 vs Triton reference across per_head and row_team.
4. SM100 backward (dQ, dK, dV) accuracy vs FP32 reference (dense & sparse S=4096, plus
   sparse-dQ kernel trigger at S=12288, (8Q, 1KV), B=2 packing, and bwd_ops helpers).
5. Qwen3.8 (24Q, 2KV) and (6Q, 1KV) backward-compatibility regression suite.
"""

from __future__ import annotations

import pytest
import torch

from invariant_kernel.kernels.qwen38.qsa import bwd_ops
from invariant_kernel.kernels.qwen38.qsa import contiguous as qsa_contig
from invariant_kernel.kernels.qwen38.qsa import qsa as qsa_paged
from invariant_kernel.kernels.qwen38.qsa._cute_decode import (
    QsaDecodeSm100D256,
    QsaDecodeWarpMmaSm100D256,
)
from invariant_kernel.kernels.qwen38.qsa._cute_prefill import (
    QsaClassifyBlocksSm100,
    QsaForwardSm100D256,
    QsaSparseWarpMmaSm100D256,
)
from invariant_kernel.kernels.qwen38.qsa._cute_split_merge import (
    QsaCompactSplitsSm100,
    QsaMergeSplitsSm100,
)
from invariant_kernel.kernels.qwen38.qsa.backward import qsa_backward
from invariant_kernel.kernels.qwen38.qsa.backward._forward_lse import attention_with_lse
from invariant_kernel.kernels.qwen38.qsa.backward._qsa_d256 import (
    QsaBackwardSm100D256,
    QsaBwdConvertDkvSm100,
    QsaBwdDkvKvOuterSm100,
    QsaBwdDqDenseTileSm100,
    QsaBwdDqSparseSm100,
    QsaBwdLseOdOSm100,
)


from _shared.numerics import diff_bits as _diff_bits


@pytest.fixture(autouse=True)
def _skip_sm100_without_b200(request: pytest.FixtureRequest) -> None:
    if request.node.get_closest_marker("sm100") is not None:
        if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10:
            pytest.skip("SM100 CUDA required")


def _single_seq_meta(
    seq_len: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.tensor([0], dtype=torch.int64, device=device),
        torch.tensor([seq_len], dtype=torch.int32, device=device),
        torch.zeros((seq_len,), dtype=torch.int32, device=device),
    )


def _max_abs_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).abs().max().item())


def _cosine_and_mae(actual: torch.Tensor, ref: torch.Tensor) -> tuple[float, float]:
    af = actual.float().reshape(-1)
    rf = ref.float().reshape(-1)
    cos = float(torch.nn.functional.cosine_similarity(af.unsqueeze(0), rf.unsqueeze(0)).item())
    mae = float((af - rf).abs().mean().item())
    return cos, mae


def _build_routes(length: int, device: torch.device, *, sparse_stride: int = 1) -> torch.Tensor:
    """Build deterministic causal QSA [length, 2051] int32 routes (dense <= 2048, sparse > 2048)."""
    routes = torch.full((length, 2051), -1, dtype=torch.int32, device="cpu")
    for r in range(length):
        if r < 2048 and sparse_stride == 1:
            routes[r, : r + 1] = torch.arange(r + 1, dtype=torch.int32)
        elif sparse_stride == 1:
            # Causal sink (first 128) + sliding recent window (1920) + partial tail (up to 3).
            n_tail = (r + 1) % 4
            tail_start = r + 1 - n_tail
            sink = torch.arange(128, dtype=torch.int32)
            win_end = tail_start
            win_start = max(128, win_end - 1920)
            win = torch.arange(win_start, win_end, dtype=torch.int32)
            tail = torch.arange(tail_start, r + 1, dtype=torch.int32)
            sel = torch.cat([sink, win, tail], dim=0)[:2051]
            routes[r, : sel.numel()] = sel
        else:
            # Scattered strided causal tokens to exercise non-contiguous/sparse paths.
            cands = torch.arange(r % sparse_stride, r + 1, sparse_stride, dtype=torch.int32)
            if cands.numel() > 2051:
                cands = cands[-2051:]
            routes[r, : cands.numel()] = cands
    return routes.to(device=device)


def _pack_routes_2052(routes: torch.Tensor) -> torch.Tensor:
    valid = routes >= 0
    cols = torch.arange(1, routes.shape[1] + 1, device=routes.device, dtype=torch.int32).unsqueeze(0)
    vc = torch.where(valid, cols, torch.zeros_like(cols)).max(dim=-1, keepdim=True).values
    return torch.cat([routes, vc], dim=-1).contiguous()


def _make_lbnhc_paged_kv(
    k_c: torch.Tensor,
    v_c: torch.Tensor,
    *,
    page_size: int = 64,
    seed: int = 0,
    poison_unused: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack [B, kv_len, hkv, 256] into contiguous LBNHC [num_blocks, page_size, hkv, 256]."""
    batch, kv_len, hkv, hd = k_c.shape
    device = k_c.device
    pages_per_req = (kv_len + page_size - 1) // page_size
    total_pages = batch * pages_per_req
    gen = torch.Generator(device="cpu").manual_seed(seed)
    perm = torch.randperm(total_pages, generator=gen)
    kp = torch.full(
        (total_pages, page_size, hkv, hd),
        float("nan") if poison_unused else 0.0,
        dtype=k_c.dtype,
        device=device,
    )
    vp = torch.full(
        (total_pages, page_size, hkv, hd),
        float("inf") if poison_unused else 0.0,
        dtype=v_c.dtype,
        device=device,
    )
    bt = torch.full((batch, pages_per_req), -1, dtype=torch.int32, device=device)
    for b in range(batch):
        for p in range(pages_per_req):
            pid = int(perm[b * pages_per_req + p].item())
            bt[b, p] = pid
            lo = p * page_size
            hi = min(lo + page_size, kv_len)
            kp[pid, : hi - lo] = k_c[b, lo:hi]
            vp[pid, : hi - lo] = v_c[b, lo:hi]
    return kp, vp, bt


def _make_blhnc_paged_kv(
    k_c: torch.Tensor,
    v_c: torch.Tensor,
    *,
    page_size: int = 1600,
    num_layers: int = 4,
    layer_idx: int = 2,
    seed: int = 7,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack [B, kv_len, hkv, 256] into vLLM 0.32 BLHNC [num_blocks, num_layers, hkv, page_size, 512]."""
    batch, kv_len, hkv, hd = k_c.shape
    assert hd == 256
    device = k_c.device
    pages_per_req = (kv_len + page_size - 1) // page_size
    total_pages = batch * pages_per_req
    gen = torch.Generator(device="cpu").manual_seed(seed)
    perm = torch.randperm(total_pages, generator=gen)
    kv_all = torch.full(
        (total_pages, num_layers, hkv, page_size, 512),
        float("nan"),
        dtype=k_c.dtype,
        device=device,
    )
    bt = torch.full((batch, pages_per_req), -1, dtype=torch.int32, device=device)
    for b in range(batch):
        for p in range(pages_per_req):
            pid = int(perm[b * pages_per_req + p].item())
            bt[b, p] = pid
            lo = p * page_size
            hi = min(lo + page_size, kv_len)
            # BLHNC stores [hkv, page_size, 512]; split(256, dim=-1) gives K in [:256], V in [256:].
            kv_all[pid, layer_idx, :, : hi - lo, :256] = k_c[b, lo:hi].transpose(0, 1)
            kv_all[pid, layer_idx, :, : hi - lo, 256:] = v_c[b, lo:hi].transpose(0, 1)
    k_view, v_view = kv_all[:, layer_idx].transpose(1, 2).split(256, dim=-1)
    assert k_view.shape == (total_pages, page_size, hkv, 256)
    assert k_view.stride(1) == 512 and k_view.stride(3) == 1
    if hkv > 1:
        assert k_view.stride(2) == page_size * 512
    return kv_all, k_view, v_view, bt


def _fp32_qsa_backward_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dout: torch.Tensor,
    routes: torch.Tensor,
    counts: torch.Tensor,
    *,
    scale: float = 1.0 / 16.0,
    chunk_q: int = 128,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Chunked exact FP32 autograd-free analytical reference for QSA sparse attention backward."""
    b, s, hq, hd = q.shape
    hkv = k.shape[2]
    g = hq // hkv
    device = q.device
    dq_ref = torch.zeros((b, s, hq, hd), dtype=torch.float32, device=device)
    dk_ref = torch.zeros((b, s, hkv, hd), dtype=torch.float32, device=device)
    dv_ref = torch.zeros((b, s, hkv, hd), dtype=torch.float32, device=device)

    for bi in range(b):
        qf = q[bi].float()       # [S, Hq, D]
        kf = k[bi].float()       # [S, Hkv, D]
        vf = v[bi].float()       # [S, Hkv, D]
        dof = dout[bi].float()   # [S, Hq, D]
        rt_b = routes[bi]        # [S, K]
        cnt_b = counts[bi]       # [S]
        max_k = int(cnt_b.max().item())
        if max_k == 0:
            continue
        for q0 in range(0, s, chunk_q):
            q1 = min(s, q0 + chunk_q)
            c = q1 - q0
            cnt_c = cnt_b[q0:q1]
            ck = int(cnt_c.max().item())
            if ck == 0:
                continue
            rt_c = rt_b[q0:q1, :ck]
            col_idx = torch.arange(ck, device=device, dtype=torch.int32).unsqueeze(0)
            valid = (col_idx < cnt_c.unsqueeze(1)) & (rt_c >= 0) & (rt_c < s)
            safe_rt = rt_c.clamp(0, s - 1).long()  # [c, ck]

            # Gather K, V -> [c, ck, Hkv, D]
            kg = kf[safe_rt]
            vg = vf[safe_rt]
            qc = qf[q0:q1].view(c, hkv, g, hd)
            doc = dof[q0:q1].view(c, hkv, g, hd)

            # scores: [c, Hkv, g, ck]
            scores = torch.einsum("chgd,ckhd->chgk", qc, kg) * scale
            scores = scores.masked_fill(~valid[:, None, None, :], float("-inf"))
            any_valid = valid.any(dim=-1)  # [c]
            probs = torch.softmax(scores, dim=-1)
            probs = probs.masked_fill(~any_valid[:, None, None, None], 0.0)

            out_c = torch.einsum("chgk,ckhd->chgd", probs, vg)
            odo = (out_c * doc).sum(dim=-1, keepdim=True)  # [c, Hkv, g, 1]
            dp = torch.einsum("chgd,ckhd->chgk", doc, vg)
            ds = probs * (dp - odo) * scale

            dq_c = torch.einsum("chgk,ckhd->chgd", ds, kg).reshape(c, hq, hd)
            dq_ref[bi, q0:q1] = dq_c

            dv_c = torch.einsum("chgk,chgd->ckhd", probs, doc)  # [c, ck, Hkv, D]
            dk_c = torch.einsum("chgk,chgd->ckhd", ds, qc)      # [c, ck, Hkv, D]
            flat_idx = safe_rt.reshape(-1)
            flat_v = valid.reshape(-1, 1, 1)
            dv_ref[bi].index_add_(0, flat_idx, (dv_c.reshape(-1, hkv, hd) * flat_v))
            dk_ref[bi].index_add_(0, flat_idx, (dk_c.reshape(-1, hkv, hd) * flat_v))

    return dq_ref, dk_ref, dv_ref


# ---------------------------------------------------------------------------
# 1. Pure CPU Geometry, SMEM Alias Guard & Parameterization Contracts
# ---------------------------------------------------------------------------


@pytest.mark.contract
def test_qwen4_35b_qsa_geometry_and_smem_contracts() -> None:
    """Verify g=8 SMEM alias guard, classify/merge/decode/backward parameterization on CPU."""
    # Critical SMEM alias catch: g=8, r_q=16 (128 rows) -> sEpiPart = 130 KiB > 128 KiB (sK+sV).
    with pytest.raises(AssertionError):
        QsaForwardSm100D256(group_size=8, r_q=16, paged_kv=True, split_mode=True, num_kv_heads=2)
    with pytest.raises(AssertionError):
        QsaForwardSm100D256(group_size=8, r_q=16, paged_kv=False, split_mode=True, num_kv_heads=1)

    # Safe configurations: split_mode=True with r_q in (12, 14), split_mode=False with r_q=16.
    for hkv in (1, 2):
        for r_q in (12, 14):
            op_sp = QsaForwardSm100D256(group_size=8, r_q=r_q, paged_kv=True, split_mode=True, num_kv_heads=hkv)
            assert op_sp.num_kv_heads == hkv and op_sp.num_query_heads == 8 * hkv
        op_full = QsaForwardSm100D256(group_size=8, r_q=16, paged_kv=True, split_mode=False, num_kv_heads=hkv)
        assert op_full.num_kv_heads == hkv and op_full.num_query_heads == 8 * hkv

    # QsaClassifyBlocksSm100 accepts r_q in (8, 12, 14, 16, 20) and group_size in (6, 8, 12).
    for g, hkv in ((6, 1), (8, 1), (8, 2), (12, 2)):
        for r_q in (8, 12, 14, 16, 20):
            cls_op = QsaClassifyBlocksSm100(group_size=g, r_q=r_q, split_mode=True, num_kv_heads=hkv)
            assert cls_op.num_query_heads == g * hkv
            assert cls_op.num_kv_heads == hkv

    # QsaSparseWarpMmaSm100D256 gates high-8 rows and zero-init cleanly.
    sp8_2 = QsaSparseWarpMmaSm100D256(group_size=8, paged_kv=True, num_kv_heads=2)
    assert sp8_2.num_query_heads == 16 and sp8_2.num_kv_heads == 2 and not sp8_2.has_hi
    sp8_1 = QsaSparseWarpMmaSm100D256(group_size=8, paged_kv=True, num_kv_heads=1)
    assert sp8_1.num_query_heads == 8 and sp8_1.num_kv_heads == 1 and not sp8_1.has_hi
    sp12_2 = QsaSparseWarpMmaSm100D256(group_size=12, paged_kv=False, num_kv_heads=2)
    assert sp12_2.num_query_heads == 24 and sp12_2.has_hi

    # QsaMergeSplitsSm100 uses heads_per_cta=8 when num_heads % 8 == 0 (8, 16, 24) and 6 otherwise (6).
    assert QsaMergeSplitsSm100(8, write_lse=False).heads_per_cta == 8
    assert QsaMergeSplitsSm100(16, write_lse=False).heads_per_cta == 8
    assert QsaMergeSplitsSm100(24, write_lse=False).heads_per_cta == 8
    assert QsaMergeSplitsSm100(6, write_lse=False).heads_per_cta == 6
    with pytest.raises(ValueError):
        QsaMergeSplitsSm100(10, write_lse=False)

    # QsaCompactSplitsSm100 supports group_size=8 with hkv in (1, 2).
    assert QsaCompactSplitsSm100(group_size=8, r_q=14, num_kv_heads=2).num_query_heads == 16
    assert QsaCompactSplitsSm100(group_size=8, r_q=14, num_kv_heads=1).num_query_heads == 8

    # Decode kernels accept group_size=8 and num_kv_heads in (1, 2).
    for cs in (1, 2, 4, 8):
        for hkv in (1, 2):
            dec = QsaDecodeSm100D256(cluster_size=cs, group_size=8, num_kv_heads=hkv)
            assert dec.group_size == 8 and dec.num_kv_heads == hkv and dec.num_query_heads == 8 * hkv
    for hkv in (1, 2):
        wm = QsaDecodeWarpMmaSm100D256(group_size=8, num_kv_heads=hkv)
        assert wm.group_size == 8 and wm.num_kv_heads == hkv and wm.num_query_heads == 8 * hkv

    # Backward kernels instantiate cleanly across all four geometries.
    for hq, hkv in ((16, 2), (8, 1), (24, 2), (6, 1)):
        assert QsaBwdLseOdOSm100(num_q_heads=hq).q_row_stride == hq * 256
        assert QsaBwdDqDenseTileSm100(num_q_heads=hq, num_kv_heads=hkv).group_size == hq // hkv
        assert QsaBwdDqSparseSm100(num_q_heads=hq, num_kv_heads=hkv).group_size == hq // hkv
        assert QsaBwdDkvKvOuterSm100(num_q_heads=hq, num_kv_heads=hkv).group_size == hq // hkv
        assert QsaBwdConvertDkvSm100(num_kv_heads=hkv).kv_row_stride == hkv * 256
        assert QsaBackwardSm100D256(num_q_heads=hq, num_kv_heads=hkv).valid_heads == hq // hkv


# ---------------------------------------------------------------------------
# 2. Exact 0-ULP P == D == F Invariance for Qwen4-35B (16Q/2KV & 8Q/1KV)
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.kernel
@pytest.mark.gate1
@pytest.mark.parametrize("hq,hkv", [(16, 2), (8, 1)])
@pytest.mark.parametrize("seq_len", [128, 1024, 2052, 2053, 4096, 4097])
def test_qwen4_35b_qsa_pdf_0ulp(hq: int, hkv: int, seq_len: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """Prove exact 0-ULP P == D == F for (16Q, 2KV) and (8Q, 1KV), LBNHC + BLHNC, ungated + gated."""
    device = torch.device("cuda")
    gen = torch.Generator(device="cpu").manual_seed(10000 + hq * 100 + seq_len)
    q = (torch.randn((seq_len, hq, 256), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(device)
    k = (torch.randn((seq_len, hkv, 256), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(device)
    v = (torch.randn((seq_len, hkv, 256), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(device)
    gate = (torch.randn((seq_len, hq, 256), generator=gen, dtype=torch.float32) * 1.2).bfloat16().to(device)

    routes = _build_routes(seq_len, device)
    routes_2052 = _pack_routes_2052(routes)
    starts, lens, t2r = _single_seq_meta(seq_len, device)

    # F (Contiguous forward, ungated + gated + aux LSE)
    out_f_g, out_f_u, lse_f = qsa_contig.qwen38_qsa_fixed_sparse_contiguous_attention(
        q, k, v, routes, starts, lens, t2r, gate=gate, return_aux=True,
    )
    out_f_u_direct = qsa_contig.qwen38_qsa_fixed_sparse_contiguous_attention(
        q, k, v, routes, starts, lens, t2r,
    )
    assert _diff_bits(out_f_u, out_f_u_direct) == 0
    assert torch.isfinite(out_f_u).all() and torch.isfinite(out_f_g).all() and torch.isfinite(lse_f).all()

    # P (Paged prefill: contiguous LBNHC page_size=64 AND vLLM 0.32 BLHNC page_size=1600)
    kp_lb, vp_lb, bt_lb = _make_lbnhc_paged_kv(k.unsqueeze(0), v.unsqueeze(0), page_size=64, seed=seq_len + hq)
    _kv_all, kp_bl, vp_bl, bt_bl = _make_blhnc_paged_kv(
        k.unsqueeze(0), v.unsqueeze(0), page_size=1600, num_layers=4, layer_idx=2, seed=seq_len + hq + 3,
    )

    out_p_lb_u = qsa_paged.qwen38_qsa_fixed_sparse_paged_attention(q, kp_lb, vp_lb, routes, bt_lb, t2r)
    out_p_lb_u2 = qsa_paged.qwen38_qsa_fixed_sparse_paged_attention(q, kp_lb, vp_lb, routes_2052, bt_lb, t2r)
    out_p_lb_g = qsa_paged.qwen38_qsa_fixed_sparse_paged_attention(
        q, kp_lb, vp_lb, routes_2052, bt_lb, t2r, output_gate=gate,
    )
    out_p_bl_u = qsa_paged.qwen38_qsa_fixed_sparse_paged_attention(q, kp_bl, vp_bl, routes_2052, bt_bl, t2r)
    out_p_bl_g = qsa_paged.qwen38_qsa_fixed_sparse_paged_attention(
        q, kp_bl, vp_bl, routes_2052, bt_bl, t2r, output_gate=gate,
    )

    # D (Single-token paged decode at boundary and interior positions on LBNHC & BLHNC)
    probe_positions = sorted({0, 1, 63, 64, seq_len // 2, seq_len - 2, seq_len - 1})
    t2r_1 = torch.zeros((1,), dtype=torch.int32, device=device)
    for pos in probe_positions:
        q1 = q[pos : pos + 1].contiguous()
        g1 = gate[pos : pos + 1].contiguous()
        r1 = routes[pos : pos + 1].contiguous()
        r1_2052 = routes_2052[pos : pos + 1].contiguous()
        d_lb_u = qsa_paged.qwen38_qsa_fixed_sparse_paged_attention(q1, kp_lb, vp_lb, r1, bt_lb, t2r_1)
        d_lb_g = qsa_paged.qwen38_qsa_fixed_sparse_paged_attention(
            q1, kp_lb, vp_lb, r1_2052, bt_lb, t2r_1, output_gate=g1,
        )
        d_bl_u = qsa_paged.qwen38_qsa_fixed_sparse_paged_attention(q1, kp_bl, vp_bl, r1_2052, bt_bl, t2r_1)
        d_bl_g = qsa_paged.qwen38_qsa_fixed_sparse_paged_attention(
            q1, kp_bl, vp_bl, r1_2052, bt_bl, t2r_1, output_gate=g1,
        )
        assert _diff_bits(d_lb_u, out_f_u[pos : pos + 1]) == 0 and _max_abs_diff(d_lb_u, out_f_u[pos : pos + 1]) == 0.0
        assert _diff_bits(d_lb_g, out_f_g[pos : pos + 1]) == 0 and _max_abs_diff(d_lb_g, out_f_g[pos : pos + 1]) == 0.0
        assert _diff_bits(d_bl_u, out_f_u[pos : pos + 1]) == 0 and _max_abs_diff(d_bl_u, out_f_u[pos : pos + 1]) == 0.0
        assert _diff_bits(d_bl_g, out_f_g[pos : pos + 1]) == 0 and _max_abs_diff(d_bl_g, out_f_g[pos : pos + 1]) == 0.0

    torch.cuda.synchronize()
    for tag, cand, ref in (
        ("P_lb_u", out_p_lb_u, out_f_u),
        ("P_lb_u2052", out_p_lb_u2, out_f_u),
        ("P_lb_g", out_p_lb_g, out_f_g),
        ("P_bl_u", out_p_bl_u, out_f_u),
        ("P_bl_g", out_p_bl_g, out_f_g),
    ):
        assert _diff_bits(cand, ref) == 0 and _max_abs_diff(cand, ref) == 0.0, (
            f"{tag} != F at ({hq}Q,{hkv}KV) S={seq_len}: "
            f"diff_bits={_diff_bits(cand, ref)}, max_abs={_max_abs_diff(cand, ref)}"
        )

    # Cross-check Gate-2 fidelity against Triton split-8 oracle on dense & sparse+1 lengths.
    if seq_len in (128, 2053):
        with monkeypatch.context() as mp:
            mp.setattr(qsa_paged, "_NATIVE_PARTIAL_KERNEL", qsa_paged._qwen38_qsa_split_paged_partial_kernel)
            mp.setattr(qsa_paged, "_NATIVE_MERGE_KERNEL", qsa_paged._qwen38_qsa_sequential_merge_kernel)
            out_triton = qsa_paged.qwen38_qsa_fixed_sparse_paged_attention(
                q, kp_lb, vp_lb, routes, bt_lb, t2r, _route=qsa_paged.qwen38_qsa_fixed_route(),
            )
        cos_tr, _ = _cosine_and_mae(out_triton, out_f_u)
        assert _max_abs_diff(out_triton, out_f_u) < 1e-2 and cos_tr > 0.99999


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.kernel
@pytest.mark.gate1
@pytest.mark.parametrize("hq,hkv", [(16, 2), (8, 1)])
def test_qwen4_35b_qsa_decode_tiers_and_ragged_relocation_0ulp(hq: int, hkv: int) -> None:
    """Verify every decode wave tier (cluster 8/PDL-merge/4/2/1 + warp-MMA) and ragged relocation at 0-ULP."""
    device = torch.device("cuda")
    # 1. Exercise all decode tiers on BLHNC layout with mixed contiguous/non-contiguous routes.
    tier_batches = (1, 6, 12, 24, 48, 80) if hkv == 2 else (1, 12, 24, 48, 96, 152)
    kv_len = 260
    for batch in tier_batches:
        gen = torch.Generator(device="cpu").manual_seed(20000 + hq * 100 + batch)
        q_d = (torch.randn((batch, hq, 256), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(device)
        g_d = (torch.randn((batch, hq, 256), generator=gen, dtype=torch.float32) * 1.1).bfloat16().to(device)
        k_c = (torch.randn((batch, kv_len, hkv, 256), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(device)
        v_c = (torch.randn((batch, kv_len, hkv, 256), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(device)

        routes = torch.full((batch, 2051), -1, dtype=torch.int32, device=device)
        perm = torch.arange(kv_len, dtype=torch.int32, device=device)
        # Flip first 64 entries to force cp.async path alongside TMA contiguous pages.
        perm[:64] = torch.flip(perm[:64], dims=[0])
        routes[:, :kv_len] = perm.unsqueeze(0)
        routes_2052 = _pack_routes_2052(routes)
        t2r = torch.arange(batch, dtype=torch.int32, device=device)

        _kv_all, kp_bl, vp_bl, bt_bl = _make_blhnc_paged_kv(
            k_c, v_c, page_size=128, num_layers=3, layer_idx=1, seed=batch + hq,
        )
        out_du = qsa_paged.qwen38_qsa_fixed_sparse_paged_attention(q_d, kp_bl, vp_bl, routes_2052, bt_bl, t2r)
        out_dg = qsa_paged.qwen38_qsa_fixed_sparse_paged_attention(
            q_d, kp_bl, vp_bl, routes_2052, bt_bl, t2r, output_gate=g_d,
        )

        seq_starts = torch.arange(batch, dtype=torch.int64, device=device) * kv_len
        seq_lens = torch.full((batch,), kv_len, dtype=torch.int32, device=device)
        out_fu = qsa_contig.qwen38_qsa_fixed_sparse_contiguous_attention(
            q_d, k_c.reshape(batch * kv_len, hkv, 256), v_c.reshape(batch * kv_len, hkv, 256),
            routes, seq_starts, seq_lens, t2r,
        )
        out_fg = qsa_contig.qwen38_qsa_fixed_sparse_contiguous_attention(
            q_d, k_c.reshape(batch * kv_len, hkv, 256), v_c.reshape(batch * kv_len, hkv, 256),
            routes, seq_starts, seq_lens, t2r, gate=g_d,
        )
        assert _diff_bits(out_du, out_fu) == 0, f"decode tier B={batch} ({hq}Q/{hkv}KV) ungated mismatch"
        assert _diff_bits(out_dg, out_fg) == 0, f"decode tier B={batch} ({hq}Q/{hkv}KV) gated mismatch"

    # 2. Ragged multi-request packing + batch relocation invariance ([A, B, C] vs [C, A, B] vs solo).
    seq_lens_list = [137, 2053, 519]
    gen = torch.Generator(device="cpu").manual_seed(30000 + hq)
    seqs = []
    for sl in seq_lens_list:
        sq = (torch.randn((sl, hq, 256), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(device)
        sk = (torch.randn((sl, hkv, 256), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(device)
        sv = (torch.randn((sl, hkv, 256), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(device)
        sg = (torch.randn((sl, hq, 256), generator=gen, dtype=torch.float32) * 1.0).bfloat16().to(device)
        sr = _build_routes(sl, device)
        seqs.append((sq, sk, sv, sg, sr))

    # Solo contiguous F baselines per sequence.
    solo_u = []
    solo_g = []
    for sq, sk, sv, sg, sr in seqs:
        st, ln, tr = _single_seq_meta(sq.shape[0], device)
        og, ou, _ = qsa_contig.qwen38_qsa_fixed_sparse_contiguous_attention(
            sq, sk, sv, sr, st, ln, tr, gate=sg, return_aux=True,
        )
        solo_u.append(ou)
        solo_g.append(og)

    # Packed orders [0, 1, 2] and relocated [2, 0, 1] in both contiguous F and paged BLHNC P.
    for order in ((0, 1, 2), (2, 0, 1)):
        q_pack = torch.cat([seqs[i][0] for i in order], dim=0).contiguous()
        k_pack = torch.cat([seqs[i][1] for i in order], dim=0).contiguous()
        v_pack = torch.cat([seqs[i][2] for i in order], dim=0).contiguous()
        g_pack = torch.cat([seqs[i][3] for i in order], dim=0).contiguous()
        r_pack = torch.cat([seqs[i][4] for i in order], dim=0).contiguous()
        lens_ord = [seq_lens_list[i] for i in order]
        starts_ord = [0]
        for ln in lens_ord[:-1]:
            starts_ord.append(starts_ord[-1] + ln)
        st_t = torch.tensor(starts_ord, dtype=torch.int64, device=device)
        ln_t = torch.tensor(lens_ord, dtype=torch.int32, device=device)
        t2r_t = torch.cat(
            [torch.full((ln,), req_i, dtype=torch.int32, device=device) for req_i, ln in enumerate(lens_ord)],
            dim=0,
        )

        fg_pack, fu_pack, _ = qsa_contig.qwen38_qsa_fixed_sparse_contiguous_attention(
            q_pack, k_pack, v_pack, r_pack, st_t, ln_t, t2r_t, gate=g_pack, return_aux=True,
        )

        # Build ragged paged BLHNC cache with per-request distinct page tables.
        page_size = 64
        max_pages = max((ln + page_size - 1) // page_size for ln in lens_ord)
        total_pages = sum((ln + page_size - 1) // page_size for ln in lens_ord)
        kv_all = torch.full((total_pages, 2, hkv, page_size, 512), float("nan"), dtype=torch.bfloat16, device=device)
        bt = torch.full((len(order), max_pages), -1, dtype=torch.int32, device=device)
        perm = torch.randperm(total_pages, generator=torch.Generator(device="cpu").manual_seed(77 + sum(order)))
        cur_p = 0
        for req_i, idx in enumerate(order):
            sk, sv = seqs[idx][1], seqs[idx][2]
            sl = sk.shape[0]
            n_p = (sl + page_size - 1) // page_size
            for p in range(n_p):
                pid = int(perm[cur_p].item())
                cur_p += 1
                bt[req_i, p] = pid
                lo, hi = p * page_size, min((p + 1) * page_size, sl)
                kv_all[pid, 1, :, : hi - lo, :256] = sk[lo:hi].transpose(0, 1)
                kv_all[pid, 1, :, : hi - lo, 256:] = sv[lo:hi].transpose(0, 1)
        kp_bl, vp_bl = kv_all[:, 1].transpose(1, 2).split(256, dim=-1)

        pu_pack = qsa_paged.qwen38_qsa_fixed_sparse_paged_attention(
            q_pack, kp_bl, vp_bl, _pack_routes_2052(r_pack), bt, t2r_t,
        )
        pg_pack = qsa_paged.qwen38_qsa_fixed_sparse_paged_attention(
            q_pack, kp_bl, vp_bl, _pack_routes_2052(r_pack), bt, t2r_t, output_gate=g_pack,
        )

        for req_i, idx in enumerate(order):
            s0 = starts_ord[req_i]
            s1 = s0 + seq_lens_list[idx]
            assert _diff_bits(fu_pack[s0:s1], solo_u[idx]) == 0
            assert _diff_bits(fg_pack[s0:s1], solo_g[idx]) == 0
            assert _diff_bits(pu_pack[s0:s1], solo_u[idx]) == 0
            assert _diff_bits(pg_pack[s0:s1], solo_g[idx]) == 0


# ---------------------------------------------------------------------------
# 3. Exact 0-ULP qk_gate_sm100 Across All Head Pairs & M Schedules
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.kernel
@pytest.mark.gate1
@pytest.mark.parametrize("hq,hkv", [(16, 2), (8, 1), (24, 2), (6, 1)])
def test_qwen4_35b_qsa_qk_gate_sm100_0ulp(hq: int, hkv: int) -> None:
    """Verify qk_gate_sm100 (per_head & row_team) matches Triton at exact 0-ULP for all geometries."""
    device = torch.device("cuda")
    eps = 1e-6
    gen = torch.Generator(device="cpu").manual_seed(40000 + hq * 10 + hkv)
    qw = (torch.randn((256,), generator=gen, dtype=torch.float32) * 0.2).bfloat16().to(device)
    kw = (torch.randn((256,), generator=gen, dtype=torch.float32) * 0.2).bfloat16().to(device)

    for rows in (1, 17, 384, 385, 2053, 4097):
        qg = (torch.randn((rows, hq * 512), generator=gen, dtype=torch.float32) * 0.7).bfloat16().to(device)
        k = (torch.randn((rows, hkv * 256), generator=gen, dtype=torch.float32) * 0.7).bfloat16().to(device)
        angles = torch.randn((rows, 32), generator=gen, dtype=torch.float32)
        cos = torch.cat([angles.cos(), angles.cos()], dim=-1).bfloat16().to(device)
        sin = torch.cat([angles.sin(), angles.sin()], dim=-1).bfloat16().to(device)

        q_sm100, k_sm100, g_sm100 = qsa_contig.qwen38_qsa_contiguous_qk_gate(
            qg, k, cos, sin, qw, kw, eps=eps,
        )

        # Direct Triton reference launch.
        q_ref = torch.empty_like(q_sm100)
        k_ref = torch.empty_like(k_sm100)
        g_ref = torch.empty_like(g_sm100)
        qsa_contig._qwen38_qsa_contiguous_qk_gate_kernel[(rows, hq + hkv)](
            qg, k, cos, sin, qw, kw, q_ref, k_ref, g_ref,
            qg.stride(0), k.stride(0), cos.stride(0), sin.stride(0),
            q_ref.stride(0), q_ref.stride(1), k_ref.stride(0), k_ref.stride(1),
            g_ref.stride(0), g_ref.stride(1), rows,
            eps=eps, NUM_Q_HEADS=hq, NUM_KV_HEADS=hkv,
            HEAD_DIM=256, ROTARY_DIM=64, HEAD_BLOCK=256, ROT_HALF_BLOCK=32,
            num_warps=1, num_stages=2,
        )
        torch.cuda.synchronize()
        assert _diff_bits(q_sm100, q_ref) == 0 and _max_abs_diff(q_sm100, q_ref) == 0.0
        assert _diff_bits(k_sm100, k_ref) == 0 and _max_abs_diff(k_sm100, k_ref) == 0.0
        assert _diff_bits(g_sm100, g_ref) == 0 and _max_abs_diff(g_sm100, g_ref) == 0.0


# ---------------------------------------------------------------------------
# 4. SM100 Backward Accuracy vs FP32 Reference & bwd_ops
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.kernel
def test_qwen4_35b_qsa_backward_16q2kv_dense_and_sparse_s4096() -> None:
    """Verify (16Q, 2KV) backward dQ/dK/dV vs FP32 reference at S=4096 (dense & sparse) + determinism."""
    device = torch.device("cuda")
    scale = 1.0 / 16.0
    for mode, seq_len, sparse_stride in (
        ("dense_s4096", 4096, 1),
        ("sparse_s4096", 4096, 3),
    ):
        gen = torch.Generator(device="cpu").manual_seed(50000 + sparse_stride * 100)
        q = (torch.randn((1, seq_len, 16, 256), generator=gen, dtype=torch.float32) * 0.4).bfloat16().to(device)
        k = (torch.randn((1, seq_len, 2, 256), generator=gen, dtype=torch.float32) * 0.4).bfloat16().to(device)
        v = (torch.randn((1, seq_len, 2, 256), generator=gen, dtype=torch.float32) * 0.4).bfloat16().to(device)
        dout = (torch.randn((1, seq_len, 16, 256), generator=gen, dtype=torch.float32) * 0.4).bfloat16().to(device)

        if mode == "dense_s4096":
            # Dense window of 1024 tokens per query -> high block density (dense-tile dQ path).
            routes_2d = torch.full((seq_len, 2051), -1, dtype=torch.int32, device="cpu")
            for r in range(seq_len):
                lo = max(0, r - 1023)
                sel = torch.arange(lo, r + 1, dtype=torch.int32)
                routes_2d[r, : sel.numel()] = sel
            routes_2d = routes_2d.to(device)
        else:
            routes_2d = _build_routes(seq_len, device, sparse_stride=sparse_stride)

        starts, lens, t2r = _single_seq_meta(seq_len, device)

        out_2d, lse_2d = attention_with_lse(q[0], k[0], v[0], routes_2d, starts, lens, t2r)
        routes = routes_2d.unsqueeze(0)
        counts = (routes >= 0).sum(dim=-1, dtype=torch.int32)

        dq1, dk1, dv1 = qsa_backward(
            q, k, v, out_2d.unsqueeze(0), dout, lse_2d.unsqueeze(0), routes, counts, scale=scale,
        )
        dq2, _dk2, _dv2 = qsa_backward(
            q, k, v, out_2d.unsqueeze(0), dout, lse_2d.unsqueeze(0), routes, counts, scale=scale,
        )
        torch.cuda.synchronize()
        assert _diff_bits(dq1, dq2) == 0, f"{mode}: dQ must be bitwise deterministic"

        dq_ref, dk_ref, dv_ref = _fp32_qsa_backward_reference(q, k, v, dout, routes, counts, scale=scale)
        for name, act, ref in (("dQ", dq1, dq_ref), ("dK", dk1, dk_ref), ("dV", dv1, dv_ref)):
            cos, mae = _cosine_and_mae(act, ref)
            assert cos > 0.9999, f"{mode} {name} cosine={cos:.6f} <= 0.9999 (mae={mae:.6e})"
            assert mae < 5e-3, f"{mode} {name} mae={mae:.6e} too large (cos={cos:.6f})"


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.kernel
def test_qwen4_35b_qsa_backward_sparse_dq_path_8q1kv_and_bwd_ops() -> None:
    """Verify QsaBwdDqSparseSm100 (>160 KV blocks/QB), (8Q, 1KV) bwd, B=2 packing, s==1, and bwd_ops."""
    device = torch.device("cuda")
    scale = 1.0 / 16.0

    # 1. Trigger QsaBwdDqSparseSm100 explicitly on (16Q, 2KV): S=12288 (192 KV blocks) with routes
    #    touching >160 distinct KV blocks within one 128-query block (so use_dense == 0).
    s_long = 12288
    gen = torch.Generator(device="cpu").manual_seed(60001)
    q = (torch.randn((1, s_long, 16, 256), generator=gen, dtype=torch.float32) * 0.35).bfloat16().to(device)
    k = (torch.randn((1, s_long, 2, 256), generator=gen, dtype=torch.float32) * 0.35).bfloat16().to(device)
    v = (torch.randn((1, s_long, 2, 256), generator=gen, dtype=torch.float32) * 0.35).bfloat16().to(device)
    dout = (torch.randn((1, s_long, 16, 256), generator=gen, dtype=torch.float32) * 0.35).bfloat16().to(device)

    routes_2d = torch.full((s_long, 2051), -1, dtype=torch.int32, device="cpu")
    # Every query in the last block attends to 180 distinct KV blocks (stride 64 -> 180 > MAX_TILES_PER_QB=160).
    for r in range(s_long):
        cands = torch.arange(r % 64, r + 1, 64, dtype=torch.int32)[:192]
        routes_2d[r, : cands.numel()] = cands
    routes_2d = routes_2d.to(device)
    starts, lens, t2r = _single_seq_meta(s_long, device)
    out_2d, lse_2d = attention_with_lse(q[0], k[0], v[0], routes_2d, starts, lens, t2r)
    routes = routes_2d.unsqueeze(0)
    counts = (routes >= 0).sum(dim=-1, dtype=torch.int32)

    dq1, dk1, dv1 = qsa_backward(
        q, k, v, out_2d.unsqueeze(0), dout, lse_2d.unsqueeze(0), routes, counts, scale=scale,
    )
    dq2, _, _ = qsa_backward(
        q, k, v, out_2d.unsqueeze(0), dout, lse_2d.unsqueeze(0), routes, counts, scale=scale,
    )
    assert _diff_bits(dq1, dq2) == 0
    dq_ref, dk_ref, dv_ref = _fp32_qsa_backward_reference(
        q, k, v, dout, routes, counts, scale=scale, chunk_q=256,
    )
    for name, act, ref in (("sparse_dQ", dq1, dq_ref), ("sparse_dK", dk1, dk_ref), ("sparse_dV", dv1, dv_ref)):
        cos, mae = _cosine_and_mae(act, ref)
        assert cos > 0.9999, f"S=12288 {name} cosine={cos:.6f} <= 0.9999 (mae={mae:.6e})"
        assert mae < 5e-3, f"S=12288 {name} mae={mae:.6e}"

    # 2. (8Q, 1KV) backward with B=2 multi-batch packing at S=257 (+1 odd), plus s==1 edge case.
    b, s_odd = 2, 257
    q8 = (torch.randn((b, s_odd, 8, 256), generator=gen, dtype=torch.float32) * 0.4).bfloat16().to(device)
    k1 = (torch.randn((b, s_odd, 1, 256), generator=gen, dtype=torch.float32) * 0.4).bfloat16().to(device)
    v1 = (torch.randn((b, s_odd, 1, 256), generator=gen, dtype=torch.float32) * 0.4).bfloat16().to(device)
    do8 = (torch.randn((b, s_odd, 8, 256), generator=gen, dtype=torch.float32) * 0.4).bfloat16().to(device)
    r8 = torch.stack([_build_routes(s_odd, device) for _ in range(b)], dim=0)
    c8 = (r8 >= 0).sum(dim=-1, dtype=torch.int32)
    st_odd, ln_odd, t2r_odd = _single_seq_meta(s_odd, device)
    outs8, lses8 = [], []
    for bi in range(b):
        o_i, l_i = attention_with_lse(
            q8[bi], k1[bi], v1[bi], r8[bi], st_odd, ln_odd, t2r_odd,
        )
        outs8.append(o_i)
        lses8.append(l_i)
    dq8, dk1, dv1 = qsa_backward(
        q8, k1, v1, torch.stack(outs8, dim=0), do8, torch.stack(lses8, dim=0), r8, c8, scale=scale,
    )
    dq8_ref, dk1_ref, dv1_ref = _fp32_qsa_backward_reference(q8, k1, v1, do8, r8, c8, scale=scale)
    for name, act, ref in (("8Q_dQ", dq8, dq8_ref), ("8Q_dK", dk1, dk1_ref), ("8Q_dV", dv1, dv1_ref)):
        cos, mae = _cosine_and_mae(act, ref)
        assert cos > 0.9999, f"(8Q,1KV) B=2 {name} cosine={cos:.6f} (mae={mae:.6e})"
        assert mae < 5e-3

    # s == 1 shortcut for (16Q, 2KV) and (8Q, 1KV).
    for hq, hkv in ((16, 2), (8, 1)):
        qs = torch.randn((2, 1, hq, 256), device=device, dtype=torch.bfloat16)
        ks = torch.randn((2, 1, hkv, 256), device=device, dtype=torch.bfloat16)
        vs = torch.randn((2, 1, hkv, 256), device=device, dtype=torch.bfloat16)
        dos = torch.randn((2, 1, hq, 256), device=device, dtype=torch.bfloat16)
        lses = torch.zeros((2, 1, hq), device=device, dtype=torch.float32)
        rs = torch.full((2, 1, 2051), -1, device=device, dtype=torch.int32)
        rs[:, :, 0] = 0
        cs = torch.ones((2, 1), device=device, dtype=torch.int32)
        dqs, dks, dvs = qsa_backward(qs, ks, vs, qs, dos, lses, rs, cs, scale=scale)
        assert (dqs == 0).all() and (dks == 0).all()
        dv_exp = dos.reshape(2, 1, hkv, hq // hkv, 256).float().sum(3).to(torch.bfloat16)
        assert _diff_bits(dvs, dv_exp) == 0

    # 3. bwd_ops helpers (copy_q_grad_into_qgate & fused_gate_vjp) for hq in (16, 8, 24).
    for hq in (16, 8, 24):
        toks = 131
        drq = torch.randn((toks, hq, 256), device=device, dtype=torch.bfloat16)
        dqgate = torch.zeros((toks, hq * 512), device=device, dtype=torch.bfloat16)
        bwd_ops.qwen38_qsa_copy_q_grad_into_qgate(drq, dqgate, toks)
        assert _diff_bits(dqgate.view(toks, hq, 512)[:, :, :256], drq) == 0
        assert (dqgate.view(toks, hq, 512)[:, :, 256:] == 0).all()

        grad = torch.randn((toks, hq, 256), device=device, dtype=torch.bfloat16)
        out = torch.randn((toks, hq, 256), device=device, dtype=torch.bfloat16)
        qgate = torch.randn((toks, hq * 512), device=device, dtype=torch.bfloat16)
        do_out = torch.empty_like(out)
        dqg_out = torch.zeros_like(qgate)
        bwd_ops.qwen38_qsa_fused_gate_vjp(grad, out, qgate, do_out, dqg_out, tokens=toks, need_qgate=True)
        gate_slice = qgate.view(toks, hq, 512)[:, :, 256:].contiguous()
        do_ref, dgate_ref = bwd_ops.qwen38_qsa_gate_vjp(grad, out, gate_slice)
        assert _diff_bits(do_out, do_ref) == 0
        assert _diff_bits(dqg_out.view(toks, hq, 512)[:, :, 256:], dgate_ref) == 0


# ---------------------------------------------------------------------------
# 5. Qwen3.8 (24Q/2KV & 6Q/1KV) Backward-Compatibility Regression Suite
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.kernel
@pytest.mark.gate1
def test_qwen38_qsa_regression_24q2kv_and_6q1kv() -> None:
    """Confirm zero regressions on Qwen3.8 (24Q/2KV) F, (6Q/1KV) P/D, and (24Q/2KV) backward."""
    device = torch.device("cuda")
    for seq_len in (128, 2053, 4097):
        gen = torch.Generator(device="cpu").manual_seed(70000 + seq_len)
        q24 = (torch.randn((seq_len, 24, 256), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(device)
        k2 = (torch.randn((seq_len, 2, 256), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(device)
        v2 = (torch.randn((seq_len, 2, 256), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(device)
        g24 = (torch.randn((seq_len, 24, 256), generator=gen, dtype=torch.float32) * 1.1).bfloat16().to(device)
        routes = _build_routes(seq_len, device)
        routes_2052 = _pack_routes_2052(routes)
        starts = torch.tensor([0], dtype=torch.int64, device=device)
        lens = torch.tensor([seq_len], dtype=torch.int32, device=device)
        t2r = torch.zeros((seq_len,), dtype=torch.int32, device=device)

        fg24, fu24, _lse = qsa_contig.qwen38_qsa_fixed_sparse_contiguous_attention(
            q24, k2, v2, routes, starts, lens, t2r, gate=g24, return_aux=True,
        )

        # Compare TP4 shard 0: Q[:, :6], K[:, :1], V[:, :1] across LBNHC and BLHNC P + D.
        q6 = q24[:, :6].contiguous()
        g6 = g24[:, :6].contiguous()
        k1 = k2[:, :1].contiguous()
        v1 = v2[:, :1].contiguous()
        _kv_all, kp_bl, vp_bl, bt_bl = _make_blhnc_paged_kv(
            k1.unsqueeze(0), v1.unsqueeze(0), page_size=1600, num_layers=3, layer_idx=1, seed=seq_len + 11,
        )
        pu6 = qsa_paged.qwen38_qsa_fixed_sparse_paged_attention(q6, kp_bl, vp_bl, routes_2052, bt_bl, t2r)
        pg6 = qsa_paged.qwen38_qsa_fixed_sparse_paged_attention(
            q6, kp_bl, vp_bl, routes_2052, bt_bl, t2r, output_gate=g6,
        )
        du6 = qsa_paged.qwen38_qsa_fixed_sparse_paged_attention(
            q6[-1:].contiguous(), kp_bl, vp_bl, routes_2052[-1:].contiguous(), bt_bl,
            torch.zeros((1,), dtype=torch.int32, device=device),
        )
        assert _diff_bits(pu6, fu24[:, :6]) == 0
        assert _diff_bits(pg6, fg24[:, :6]) == 0
        assert _diff_bits(du6, fu24[-1:, :6]) == 0

    # Qwen3.8 (24Q, 2KV) backward regression check.
    s_bwd = 1024
    gen = torch.Generator(device="cpu").manual_seed(75000)
    q = (torch.randn((1, s_bwd, 24, 256), generator=gen, dtype=torch.float32) * 0.4).bfloat16().to(device)
    k = (torch.randn((1, s_bwd, 2, 256), generator=gen, dtype=torch.float32) * 0.4).bfloat16().to(device)
    v = (torch.randn((1, s_bwd, 2, 256), generator=gen, dtype=torch.float32) * 0.4).bfloat16().to(device)
    do = (torch.randn((1, s_bwd, 24, 256), generator=gen, dtype=torch.float32) * 0.4).bfloat16().to(device)
    r24 = _build_routes(s_bwd, device)
    out24, lse24 = attention_with_lse(q[0], k[0], v[0], r24, *_single_seq_meta(s_bwd, device))
    c24 = (r24 >= 0).sum(dim=-1, dtype=torch.int32).unsqueeze(0)
    dq, dk, dv = qsa_backward(q, k, v, out24.unsqueeze(0), do, lse24.unsqueeze(0), r24.unsqueeze(0), c24)
    dq_ref, dk_ref, dv_ref = _fp32_qsa_backward_reference(q, k, v, do, r24.unsqueeze(0), c24)
    for name, act, ref in (("q38_dQ", dq, dq_ref), ("q38_dK", dk, dk_ref), ("q38_dV", dv, dv_ref)):
        cos, mae = _cosine_and_mae(act, ref)
        assert cos > 0.9999 and mae < 5e-3, f"Qwen3.8 {name} regression: cos={cos:.6f}, mae={mae:.6e}"
