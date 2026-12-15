# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""SM100 Gemma 4 SWA optimization contracts: cluster decode, 1-CTA contig, 2-CTA rcp, CUDA Graph, and int64 320K."""

from __future__ import annotations

import pytest
import torch

from invariant_kernel.kernels.common.arch import is_sm100
from invariant_kernel.kernels.gemma4.swa import (
    decode_sm100 as swa_decode,
    fa4 as swa_fa4,
    fused as swa_fused,
    paged_fused as swa_paged_fused,
    triton as swa_triton,
)


_REQUIRE_SM100 = pytest.mark.skipif(
    not is_sm100(),
    reason="SM100 Blackwell GPU required for Gemma 4 SWA SM100 optimization tests",
)


from _shared.numerics import diff_bits as _diff_bits
from _shared.cuda import make_paged_kv

@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.full
@_REQUIRE_SM100
@pytest.mark.parametrize(
    "seq_lens",
    [
        [2049, 2049, 2049, 2049, 2049],
        [8192] * 8,
        [8193, 17, 128, 1024, 1025, 2049, 4097, 8192],
    ],
)
def test_gemma4_swa_cluster_decode_0ulp_and_nan_tail(monkeypatch, seq_lens: list[int]) -> None:
    """Cluster DSMEM decode (B=5..8, max_seq_len>2048) matches canonical Triton oracle bit-for-bit."""
    device = torch.device("cuda")
    batch = len(seq_lens)
    max_seq = max(seq_lens)
    gen = torch.Generator(device="cpu").manual_seed(1100 + batch * 31 + max_seq)
    q = (torch.randn((batch, 16, 256), generator=gen, dtype=torch.float32) * (256**-0.5)).bfloat16().to(device)
    k = (torch.randn((batch, 8, max_seq, 256), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(device)
    v = (torch.randn((batch, 8, max_seq, 256), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(device)
    kp, vp, bt = make_paged_kv(k, v, page_size=16, seq_lens=seq_lens, seed=2100 + max_seq, spare_pages=4, poison_nan_tail=True, bhsd_input=True)
    qsl = torch.arange(0, batch + 1, dtype=torch.int32, device=device)
    sl_t = torch.tensor(seq_lens, dtype=torch.int32, device=device)
    ws = swa_triton.allocate_gemma4_swa_workspace(
        num_query_tokens=batch, max_query_len=1, max_seq_len=max_seq, device=device
    )

    hits = 0
    orig_getter = swa_triton._get_cute_swa_decode_cluster_fn

    def _spy_getter(*args, **kwargs):
        fn = orig_getter(*args, **kwargs)
        assert fn is not None

        def _wrapped(*f_args, **f_kwargs):
            nonlocal hits
            hits += 1
            return fn(*f_args, **f_kwargs)

        return _wrapped

    monkeypatch.setattr(swa_triton, "_get_cute_swa_decode_cluster_fn", _spy_getter)
    out_fast, lse_fast, _ = swa_triton.gemma4_swa_paged_forward(
        q, kp, vp,
        query_start_loc=qsl, seq_lens=sl_t, block_table=bt,
        max_query_len=1, max_seq_len=max_seq, scale=1.0, workspace=ws,
    )
    torch.cuda.synchronize()
    assert hits == 1
    assert torch.isfinite(out_fast).all() and torch.isfinite(lse_fast).all()

    monkeypatch.setattr(swa_triton, "_can_use_paged_decode_tma", lambda _k, _v: False)
    out_ref, lse_ref, _ = swa_triton.gemma4_swa_paged_forward(
        q, kp, vp,
        query_start_loc=qsl, seq_lens=sl_t, block_table=bt,
        max_query_len=1, max_seq_len=max_seq, scale=1.0, workspace=ws,
    )
    torch.cuda.synchronize()
    assert _diff_bits(out_fast, out_ref) == 0
    assert _diff_bits(lse_fast, lse_ref) == 0


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.full
@_REQUIRE_SM100
def test_gemma4_swa_cluster_decode_cuda_graph_changed_input_0ulp() -> None:
    """Cluster decode replays identically at 0-ULP under CUDA Graph capture with changed inputs."""
    device = torch.device("cuda")
    batch, kv_len = 8, 2049
    gen = torch.Generator(device="cpu").manual_seed(3301)
    q_a = (torch.randn((batch, 16, 256), generator=gen, dtype=torch.float32) * (256**-0.5)).bfloat16().to(device)
    k_a = (torch.randn((batch, 8, kv_len, 256), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(device)
    v_a = (torch.randn((batch, 8, kv_len, 256), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(device)
    kp_a, vp_a, bt = make_paged_kv(k_a, v_a, page_size=16, seq_lens=[kv_len] * batch, seed=3302, spare_pages=4, poison_nan_tail=True, bhsd_input=True)
    qsl = torch.arange(0, batch + 1, dtype=torch.int32, device=device)
    sl_t = torch.full((batch,), kv_len, dtype=torch.int32, device=device)
    ws = swa_triton.allocate_gemma4_swa_workspace(
        num_query_tokens=batch, max_query_len=1, max_seq_len=kv_len, device=device
    )

    q_buf = q_a.clone()
    kp_buf = kp_a.clone()
    vp_buf = vp_a.clone()
    out_buf = torch.empty_like(q_buf)
    lse_buf = torch.empty((batch, 16), dtype=torch.float32, device=device)

    # Warmup outside capture so AOT executable is populated.
    swa_triton.gemma4_swa_paged_forward_vllm(
        q_buf, kp_buf, vp_buf,
        query_start_loc=qsl, seq_lens=sl_t, block_table=bt,
        max_query_len=1, max_seq_len=kv_len, scale=1.0, workspace=ws,
        output=out_buf, lse=lse_buf,
    )
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        swa_triton.gemma4_swa_paged_forward_vllm(
            q_buf, kp_buf, vp_buf,
            query_start_loc=qsl, seq_lens=sl_t, block_table=bt,
            max_query_len=1, max_seq_len=kv_len, scale=1.0, workspace=ws,
            output=out_buf, lse=lse_buf,
        )

    # Replay with freshly randomized inputs and compare against eager decode.
    q_b = (torch.randn((batch, 16, 256), generator=gen, dtype=torch.float32) * (256**-0.5)).bfloat16().to(device)
    k_b = (torch.randn((batch, 8, kv_len, 256), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(device)
    v_b = (torch.randn((batch, 8, kv_len, 256), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(device)
    kp_b, vp_b, bt_b = make_paged_kv(k_b, v_b, page_size=16, seq_lens=[kv_len] * batch, seed=3302, spare_pages=4, poison_nan_tail=True, bhsd_input=True)
    assert torch.equal(bt, bt_b)
    q_buf.copy_(q_b)
    kp_buf.copy_(kp_b)
    vp_buf.copy_(vp_b)
    graph.replay()
    torch.cuda.synchronize()

    out_eager, lse_eager, _ = swa_triton.gemma4_swa_paged_forward_vllm(
        q_b, kp_b, vp_b,
        query_start_loc=qsl, seq_lens=sl_t, block_table=bt,
        max_query_len=1, max_seq_len=kv_len, scale=1.0, workspace=ws,
    )
    torch.cuda.synchronize()
    assert _diff_bits(out_buf, out_eager) == 0
    assert _diff_bits(lse_buf, lse_eager) == 0


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.full
@_REQUIRE_SM100
@pytest.mark.parametrize(
    "batch,q_len,kv_len,bnhd_view",
    [
        (1, 17, 17, False),
        (1, 1024, 1024, False),
        (1, 1025, 1025, False),
        (1, 1025, 1025, True),
        (2, 513, 1537, False),
        (1, 4096, 4096, False),
    ],
)
def test_gemma4_swa_fa4_1cta_contig_and_2cta_paged_rcp_0ulp(
    batch: int, q_len: int, kv_len: int, bnhd_view: bool
) -> None:
    """1-CTA contig and 2-CTA paged FA4 with hoisted rcp.approx.f32 match canonical Triton 0-ULP."""
    device = torch.device("cuda")
    gen = torch.Generator(device="cpu").manual_seed(4400 + batch * 17 + q_len + kv_len)
    if bnhd_view:
        q = (torch.randn((batch, q_len, 16, 256), generator=gen, dtype=torch.float32) * (256**-0.5)).bfloat16().to(device).transpose(1, 2)
        k = (torch.randn((batch, kv_len, 8, 256), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(device).transpose(1, 2)
        v = (torch.randn((batch, kv_len, 8, 256), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(device).transpose(1, 2)
    else:
        q = (torch.randn((batch, 16, q_len, 256), generator=gen, dtype=torch.float32) * (256**-0.5)).bfloat16().to(device)
        k = (torch.randn((batch, 8, kv_len, 256), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(device)
        v = (torch.randn((batch, 8, kv_len, 256), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(device)

    out_c, lse_c, _ = swa_fused.gemma4_swa_contiguous_fused_forward(q, k, v, scale=1.0)
    out_oracle, lse_oracle, _ = swa_triton.gemma4_swa_contiguous_forward(q, k, v, scale=1.0)
    torch.cuda.synchronize()
    assert _diff_bits(out_c, out_oracle) == 0
    assert _diff_bits(lse_c, lse_oracle) == 0

    if not bnhd_view:
        kp, vp, bt = make_paged_kv(
            k,
            v,
            page_size=16,
            seq_lens=[kv_len] * batch,
            seed=4500 + q_len,
            spare_pages=4,
            poison_nan_tail=True,
            bhsd_input=True,
        )
        q_p = q.transpose(1, 2).reshape(batch * q_len, 16, 256).contiguous()
        qsl = torch.arange(0, (batch + 1) * q_len, q_len, dtype=torch.int32, device=device)
        sl_t = torch.full((batch,), kv_len, dtype=torch.int32, device=device)
        out_p, lse_p, _ = swa_paged_fused.gemma4_swa_paged_fused_forward(
            q_p, kp, vp,
            query_start_loc=qsl, seq_lens=sl_t, block_table=bt,
            max_query_len=q_len, max_seq_len=kv_len, scale=1.0,
        )
        torch.cuda.synchronize()
        assert _diff_bits(out_p, out_oracle.transpose(1, 2).reshape(batch * q_len, 16, 256)) == 0
        assert _diff_bits(lse_p, lse_oracle.transpose(1, 2).reshape(batch * q_len, 16)) == 0


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.full
@_REQUIRE_SM100
def test_gemma4_swa_fa4_320k_int64_addressing_parity() -> None:
    """Both 1-CTA contig and 2-CTA paged FA4 address L=327680 (>2 GiB) cleanly at 0-ULP."""
    device = torch.device("cuda")
    seq_len = 327680
    gen = torch.Generator(device="cpu").manual_seed(5501)
    # Build deterministic periodic K/V and Q to keep CPU RNG fast while stressing >2 GiB device addresses.
    q_tile = (torch.randn((1, 16, 1024, 256), generator=gen, dtype=torch.float32) * (256**-0.5)).bfloat16().to(device)
    k_tile = (torch.randn((1, 8, 1024, 256), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(device)
    v_tile = (torch.randn((1, 8, 1024, 256), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(device)
    q = q_tile.repeat(1, 1, seq_len // 1024, 1).contiguous()
    k = k_tile.repeat(1, 1, seq_len // 1024, 1).contiguous()
    v = v_tile.repeat(1, 1, seq_len // 1024, 1).contiguous()

    out_c, lse_c, _ = swa_fused.gemma4_swa_contiguous_fused_forward(q, k, v, scale=1.0)
    torch.cuda.synchronize()
    assert torch.isfinite(out_c).all() and torch.isfinite(lse_c).all()

    # Compare tail window [seq_len-2048:] against canonical Triton slice (exact SWA1024 dependence!).
    tail_q = q[:, :, -2048:, :].contiguous()
    tail_k = k[:, :, -3072:, :].contiguous()
    tail_v = v[:, :, -3072:, :].contiguous()
    out_tail_ref, lse_tail_ref, _ = swa_triton.gemma4_swa_contiguous_forward(
        tail_q, tail_k, tail_v, query_start=1024, scale=1.0
    )
    torch.cuda.synchronize()
    assert _diff_bits(out_c[:, :, -2048:, :], out_tail_ref) == 0
    assert _diff_bits(lse_c[:, :, -2048:], lse_tail_ref) == 0

    # Paged NHD 320K check: reuse 64 physical pages cyclically via block_table[0, :]!
    pages = seq_len // 16
    kp = k_tile[0].transpose(0, 1).reshape(64, 16, 8, 256).contiguous()
    vp = v_tile[0].transpose(0, 1).reshape(64, 16, 8, 256).contiguous()
    bt = (torch.arange(pages, dtype=torch.int32, device=device) % 64).unsqueeze(0)
    q_p = q[0].transpose(0, 1).contiguous()
    qsl = torch.tensor([0, seq_len], dtype=torch.int32, device=device)
    sl_t = torch.tensor([seq_len], dtype=torch.int32, device=device)
    out_p, lse_p, _ = swa_paged_fused.gemma4_swa_paged_fused_forward(
        q_p, kp, vp,
        query_start_loc=qsl, seq_lens=sl_t, block_table=bt,
        max_query_len=seq_len, max_seq_len=seq_len, scale=1.0,
    )
    torch.cuda.synchronize()
    assert _diff_bits(out_p, out_c[0].transpose(0, 1)) == 0
    assert _diff_bits(lse_p, lse_c[0].transpose(0, 1)) == 0


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.full
@_REQUIRE_SM100
def test_gemma4_swa_paged_prefill_varlen_chunked_nan_tail_and_pdf_0ulp() -> None:
    """Multi-batch varlen + chunked prefill + NaN-tail paged FA4 matches contiguous & decode at 0-ULP."""
    device = torch.device("cuda")
    q_lens = [193, 513, 1025, 4097]
    kv_lens = [193, 1537, 2049, 4097]
    batch = len(q_lens)
    max_q = max(q_lens)
    max_kv = max(kv_lens)
    gen = torch.Generator(device="cpu").manual_seed(6601)

    k_full = (torch.randn((batch, 8, max_kv, 256), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(device)
    v_full = (torch.randn((batch, 8, max_kv, 256), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(device)
    kp, vp, bt = make_paged_kv(
        k_full,
        v_full,
        page_size=16,
        seq_lens=kv_lens,
        seed=6602,
        spare_pages=8,
        poison_nan_tail=True,
        bhsd_input=True,
    )

    q_chunks = []
    q_last_rows = []
    ref_o_chunks = []
    ref_lse_chunks = []
    for b, (ql, kl) in enumerate(zip(q_lens, kv_lens)):
        qb = (torch.randn((1, 16, ql, 256), generator=gen, dtype=torch.float32) * (256**-0.5)).bfloat16().to(device)
        q_chunks.append(qb[0].transpose(0, 1).contiguous())
        q_last_rows.append(qb[0, :, -1, :].contiguous())
        o_ref, lse_ref, _ = swa_triton.gemma4_swa_contiguous_forward(
            qb, k_full[b : b + 1, :, :kl, :], v_full[b : b + 1, :, :kl, :], query_start=kl - ql, scale=1.0
        )
        ref_o_chunks.append(o_ref[0].transpose(0, 1).contiguous())
        ref_lse_chunks.append(lse_ref[0].transpose(0, 1).contiguous())

    q_packed = torch.cat(q_chunks, dim=0)
    qsl = torch.tensor([0, 193, 193 + 513, 193 + 513 + 1025, sum(q_lens)], dtype=torch.int32, device=device)
    sl_t = torch.tensor(kv_lens, dtype=torch.int32, device=device)
    out_p, lse_p, _ = swa_paged_fused.gemma4_swa_paged_fused_forward(
        q_packed,
        kp,
        vp,
        query_start_loc=qsl,
        seq_lens=sl_t,
        block_table=bt,
        max_query_len=max_q,
        max_seq_len=max_kv,
        scale=1.0,
    )
    torch.cuda.synchronize()
    assert torch.isfinite(out_p).all() and torch.isfinite(lse_p).all()
    assert _diff_bits(out_p, torch.cat(ref_o_chunks, dim=0)) == 0
    assert _diff_bits(lse_p, torch.cat(ref_lse_chunks, dim=0)) == 0

    # Verify exact 3-way P == D == F 0-ULP on the last token of every request.
    q_dec = torch.stack(q_last_rows, dim=0)
    qsl_dec = torch.arange(0, batch + 1, dtype=torch.int32, device=device)
    out_d, lse_d, _ = swa_paged_fused.gemma4_swa_paged_fused_forward(
        q_dec,
        kp,
        vp,
        query_start_loc=qsl_dec,
        seq_lens=sl_t,
        block_table=bt,
        max_query_len=1,
        max_seq_len=max_kv,
        scale=1.0,
    )
    torch.cuda.synchronize()
    ends = [int(qsl[b + 1].item()) - 1 for b in range(batch)]
    for b, idx in enumerate(ends):
        assert _diff_bits(out_p[idx], out_d[b]) == 0
        assert _diff_bits(lse_p[idx], lse_d[b]) == 0


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.full
@_REQUIRE_SM100
@pytest.mark.parametrize("seq_len", [1025, 8193])
def test_gemma4_swa_paged_prefill_cuda_graph_changed_input_0ulp(seq_len: int) -> None:
    """Changed-input CUDA Graph replay for SM100 paged SWA prefill is 0-ULP exact."""
    device = torch.device("cuda")
    gen = torch.Generator(device="cpu").manual_seed(7700 + seq_len)
    q_a = (torch.randn((seq_len, 16, 256), generator=gen, dtype=torch.float32) * (256**-0.5)).bfloat16().to(device)
    k_a = (torch.randn((1, 8, seq_len, 256), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(device)
    v_a = (torch.randn((1, 8, seq_len, 256), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(device)
    kp_a, vp_a, bt = make_paged_kv(
        k_a, v_a, page_size=16, seq_lens=[seq_len], seed=7701 + seq_len, spare_pages=4, poison_nan_tail=True, bhsd_input=True
    )
    qsl = torch.tensor([0, seq_len], dtype=torch.int32, device=device)
    sl_t = torch.tensor([seq_len], dtype=torch.int32, device=device)

    q_buf = q_a.clone()
    kp_buf = kp_a.clone()
    vp_buf = vp_a.clone()
    out_buf = torch.empty_like(q_buf)
    lse_buf = torch.empty((seq_len, 16), dtype=torch.float32, device=device)

    # Warmup outside graph capture.
    swa_paged_fused.gemma4_swa_paged_fused_forward(
        q_buf, kp_buf, vp_buf,
        query_start_loc=qsl, seq_lens=sl_t, block_table=bt,
        max_query_len=seq_len, max_seq_len=seq_len, scale=1.0,
        output=out_buf, lse=lse_buf,
    )
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        swa_paged_fused.gemma4_swa_paged_fused_forward(
            q_buf, kp_buf, vp_buf,
            query_start_loc=qsl, seq_lens=sl_t, block_table=bt,
            max_query_len=seq_len, max_seq_len=seq_len, scale=1.0,
            output=out_buf, lse=lse_buf,
        )

    q_b = (torch.randn((seq_len, 16, 256), generator=gen, dtype=torch.float32) * (256**-0.5)).bfloat16().to(device)
    k_b = (torch.randn((1, 8, seq_len, 256), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(device)
    v_b = (torch.randn((1, 8, seq_len, 256), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(device)
    kp_b, vp_b, bt_b = make_paged_kv(
        k_b, v_b, page_size=16, seq_lens=[seq_len], seed=7701 + seq_len, spare_pages=4, poison_nan_tail=True, bhsd_input=True
    )
    assert torch.equal(bt, bt_b)
    q_buf.copy_(q_b)
    kp_buf.copy_(kp_b)
    vp_buf.copy_(vp_b)
    graph.replay()
    torch.cuda.synchronize()

    out_eager, lse_eager, _ = swa_paged_fused.gemma4_swa_paged_fused_forward(
        q_b, kp_b, vp_b,
        query_start_loc=qsl, seq_lens=sl_t, block_table=bt,
        max_query_len=seq_len, max_seq_len=seq_len, scale=1.0,
    )
    torch.cuda.synchronize()
    assert _diff_bits(out_buf, out_eager) == 0
    assert _diff_bits(lse_buf, lse_eager) == 0
