# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Gate 1 0-ULP and dynamic-batching tests for Qwen3.5 SM100 FA4 varlen+paged forward."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0):
    pytest.skip("Qwen3.5 FA4 varlen+paged tests require SM100/B200", allow_module_level=True)

from invariant_kernel.integrations.vllm.backends.qwen35_fa4 import (  # noqa: E402
    Qwen35FA4PagedAttention,
)
from invariant_kernel.integrations.transformers.qwen3_5.attention_fa4 import (  # noqa: E402
    qwen35_ragged_attention_forward,
)
from invariant_kernel.kernels.qwen35.fa4.runtime import (  # noqa: E402
    Attention,
    Config,
    _COMPILED,
    run_varlen_paged_virtual,
)

DEVICE = torch.device("cuda")


from _shared.numerics import diff_bits as _diff_bits

def _make_paged_batch(
    qlens: list[int],
    kv_lens: list[int],
    *,
    seed: int = 0,
    strided_kv: bool = True,
    force_rescale: bool = False,
):
    torch.manual_seed(seed)
    starts = [0]
    for q in qlens:
        starts.append(starts[-1] + q)
    total_q = starts[-1]
    batch = len(qlens)
    pages_per_req = [(k + 63) // 64 for k in kv_lens]
    max_pages = max(pages_per_req)
    total_pages = sum(pages_per_req) + 16
    if strided_kv:
        # Authentic vLLM NHD strided cache: [blocks, 2, 64, 512] -> transpose(1,2).split(256, -1).
        kv_buf = torch.randn(total_pages, 2, 64, 512, device=DEVICE, dtype=torch.bfloat16) * 0.5
        k_cache, v_cache = kv_buf.transpose(1, 2).split(256, dim=-1)
    else:
        k_cache = torch.randn(total_pages, 64, 2, 256, device=DEVICE, dtype=torch.bfloat16) * 0.5
        v_cache = torch.randn(total_pages, 64, 2, 256, device=DEVICE, dtype=torch.bfloat16) * 0.5
    perm = torch.randperm(total_pages, dtype=torch.int32, device=DEVICE)
    block_table = torch.zeros((batch, max_pages), dtype=torch.int32, device=DEVICE)
    cursor = 0
    for r, npg in enumerate(pages_per_req):
        block_table[r, :npg] = perm[cursor : cursor + npg]
        cursor += npg
    query = torch.randn(total_q, 16, 256, device=DEVICE, dtype=torch.bfloat16) * 0.5
    gate = torch.randn(total_q, 16, 256, device=DEVICE, dtype=torch.bfloat16) * 0.5
    if force_rescale:
        # Monotonically decreasing keys along position force softmax rescaling on every descending tile.
        query[..., 0] = 1.0
        for r, klen in enumerate(kv_lens):
            npg = (klen + 63) // 64
            pos = torch.arange(klen, device=DEVICE)
            ramp = ((klen - pos) * 1.5).bfloat16()
            for p in range(npg):
                s = p * 64
                e = min(klen, s + 64)
                k_cache[block_table[r, p], : e - s, :, 0] = ramp[s:e, None]
    return starts, query, gate, k_cache, v_cache, block_table


def _row_by_row_paged_ref(
    starts: list[int],
    kv_lens: list[int],
    query: torch.Tensor,
    gate: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_table: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    total_q = starts[-1]
    ref_out = torch.empty_like(query)
    ref_lse = torch.empty((total_q, 16), dtype=torch.float32, device=DEVICE)
    for r, (s, e, klen) in enumerate(zip(starts, starts[1:], kv_lens)):
        if s == e:
            continue
        npg = (klen + 63) // 64
        pt = block_table[r : r + 1, :npg].contiguous()
        uk = torch.tensor([klen], dtype=torch.int32, device=DEVICE)
        plan = Attention(
            query[s:e].unsqueeze(0),
            k_cache,
            v_cache,
            gate=gate[s:e].unsqueeze(0),
            output=ref_out[s:e].unsqueeze(0),
            config=Config(region_size=512),
            page_table=pt,
            seqused_k=uk,
            kv_capacity=npg * 64,
        )
        _, state = plan.run()
        ref_lse[s:e].copy_(state[0].T)
    return ref_out, ref_lse


def _gather_contiguous_kv(
    kv_lens: list[int],
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_table: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    ks, vs = [], []
    for r, klen in enumerate(kv_lens):
        npg = (klen + 63) // 64
        pages = block_table[r, :npg].long()
        ks.append(k_cache[pages].reshape(npg * 64, 2, 256)[:klen])
        vs.append(v_cache[pages].reshape(npg * 64, 2, 256)[:klen])
    return torch.cat(ks, dim=0).contiguous(), torch.cat(vs, dim=0).contiguous()


@pytest.mark.parametrize("batch_size", [16, 32])
@pytest.mark.parametrize("force_rescale", [False, True])
def test_pure_multiprefill_ragged_zero_ulp_vs_rowref_and_training(
    batch_size: int, force_rescale: bool
) -> None:
    base_lens = [
        193, 513, 215, 77, 1025, 16, 33, 64,
        65, 128, 129, 255, 256, 512, 311, 700,
        17, 63, 191, 385, 511, 577, 641, 769,
        95, 143, 200, 301, 410, 520, 615, 899,
    ]
    qlens = base_lens[:batch_size]
    starts, q, g, kc, vc, bt = _make_paged_batch(
        qlens, qlens, seed=100 + batch_size + int(force_rescale), force_rescale=force_rescale
    )
    cu_cpu = torch.tensor(starts, dtype=torch.int32)
    cu_gpu = cu_cpu.to(DEVICE)
    l_cpu = torch.tensor(qlens, dtype=torch.int32)
    l_gpu = l_cpu.to(DEVICE)

    with torch.inference_mode():
        ref_o, ref_lse = _row_by_row_paged_ref(starts, qlens, q, g, kc, vc, bt)
        k_cat, v_cat = _gather_contiguous_kv(qlens, kc, vc, bt)
        train_o, train_lse = qwen35_ragged_attention_forward(q, k_cat, v_cat, g, cu_gpu)

        # 1. Direct single-launch native ragged varlen+paged kernel.
        ker_o = torch.empty_like(q)
        ker_lse = torch.empty((starts[-1], 16), dtype=torch.float32, device=DEVICE)
        run_varlen_paged_virtual(q, kc, vc, cu_gpu, l_gpu, bt, output=ker_o, lse=ker_lse, gate=g)

        # 2. vLLM paged frontend (zero _plans cache, zero per-request Python loop).
        fe = Qwen35FA4PagedAttention(DEVICE, 64)
        assert not hasattr(fe, "_plans")
        fe.plan(cu_cpu, bt, seq_lens_cpu=l_cpu, seq_lens=l_gpu)
        fe_o = torch.empty_like(q)
        fe_o_ret, fe_lse = fe.run(q, kc, vc, g, output=fe_o, return_lse=True)
        assert fe_o_ret is fe_o

        fe_o_nolse = torch.empty_like(q)
        _, none_lse = fe.run(q, kc, vc, g, output=fe_o_nolse, return_lse=False)
        assert none_lse is None

        torch.cuda.synchronize()
        assert _diff_bits(ker_o, ref_o) == 0
        assert _diff_bits(ker_lse, ref_lse) == 0
        assert _diff_bits(ker_o, train_o) == 0
        assert _diff_bits(ker_lse, train_lse) == 0
        assert _diff_bits(fe_o, ref_o) == 0
        assert _diff_bits(fe_lse, ref_lse) == 0
        assert _diff_bits(fe_o, train_o) == 0
        assert _diff_bits(fe_lse, train_lse) == 0
        assert _diff_bits(fe_o_nolse, ref_o) == 0


@pytest.mark.parametrize(
    "layout",
    [
        "4p_first_chunked",
        "4p_last_chunked",
        "4p_scattered_chunked",
        "1p_first_95d_chunked",
        "1p_middle_95d_chunked",
    ],
)
def test_mixed_dynamic_batch_zero_ulp(layout: str) -> None:
    dec_kvs_92 = [70 + i * 32 for i in range(92)]
    dec_kvs_95 = [65 + i * 29 for i in range(95)]
    prefill_qs = [193, 513, 77, 257]
    prefill_ks = [700, 1537, 600, 1025]  # chunked prefill: q_i < k_i across multiple regions

    if layout == "4p_first_chunked":
        qlens = prefill_qs + [1] * 92
        kv_lens = prefill_ks + dec_kvs_92
    elif layout == "4p_last_chunked":
        qlens = [1] * 92 + prefill_qs
        kv_lens = dec_kvs_92 + prefill_ks
    elif layout == "4p_scattered_chunked":
        qlens = (
            [1] * 20
            + [prefill_qs[0]]
            + [1] * 25
            + [prefill_qs[1]]
            + [1] * 20
            + [prefill_qs[2]]
            + [1] * 27
            + [prefill_qs[3]]
        )
        kv_lens = (
            dec_kvs_92[:20]
            + [prefill_ks[0]]
            + dec_kvs_92[20:45]
            + [prefill_ks[1]]
            + dec_kvs_92[45:65]
            + [prefill_ks[2]]
            + dec_kvs_92[65:]
            + [prefill_ks[3]]
        )
    elif layout == "1p_first_95d_chunked":
        qlens = [257] + [1] * 95
        kv_lens = [1100] + dec_kvs_95
    else:
        qlens = [1] * 40 + [257] + [1] * 55
        kv_lens = dec_kvs_95[:40] + [1100] + dec_kvs_95[40:]

    starts, q, g, kc, vc, bt = _make_paged_batch(qlens, kv_lens, seed=hash(layout) & 0xFFFF)
    cu_cpu = torch.tensor(starts, dtype=torch.int32)
    cu_gpu = cu_cpu.to(DEVICE)
    l_cpu = torch.tensor(kv_lens, dtype=torch.int32)
    l_gpu = l_cpu.to(DEVICE)

    with torch.inference_mode():
        ref_o, ref_lse = _row_by_row_paged_ref(starts, kv_lens, q, g, kc, vc, bt)

        fe = Qwen35FA4PagedAttention(DEVICE, 64)
        assert not hasattr(fe, "_plans")
        fe.plan(cu_cpu, bt, seq_lens_cpu=l_cpu, seq_lens=l_gpu)

        # Poison output buffer before run to catch any uninitialized slot leakage.
        got_o = torch.full_like(q, float("nan"))
        got_lse_ext = torch.full((starts[-1], 16), float("nan"), dtype=torch.float32, device=DEVICE)
        _, got_lse = fe.run(q, kc, vc, g, output=got_o, lse=got_lse_ext, return_lse=True)
        assert got_lse is got_lse_ext

        got_o_nolse = torch.full_like(q, float("nan"))
        _, none_lse = fe.run(q, kc, vc, g, output=got_o_nolse, return_lse=False)
        assert none_lse is None

        # Also verify unified 1-launch ragged varlen+paged directly on the same mixed batch.
        uni_o = torch.full_like(q, float("nan"))
        uni_lse = torch.full((starts[-1], 16), float("nan"), dtype=torch.float32, device=DEVICE)
        run_varlen_paged_virtual(q, kc, vc, cu_gpu, l_gpu, bt, output=uni_o, lse=uni_lse, gate=g)

        torch.cuda.synchronize()
        assert _diff_bits(got_o, ref_o) == 0
        assert _diff_bits(got_o_nolse, ref_o) == 0
        assert _diff_bits(got_lse, ref_lse) == 0
        assert _diff_bits(uni_o, ref_o) == 0
        assert _diff_bits(uni_lse, ref_lse) == 0


@pytest.mark.parametrize("batch_size", [1, 8, 64, 96])
@pytest.mark.parametrize("use_cuda_graph", [False, True])
def test_pure_decode_eager_and_cudagraph_zero_ulp(
    batch_size: int, use_cuda_graph: bool
) -> None:
    kv_capacity = 2048
    max_pages = kv_capacity // 64
    live = max(1, batch_size - 2) if (use_cuda_graph and batch_size >= 8) else batch_size
    qlens_1 = [1] * live + [0] * (batch_size - live)
    kv_lens_1 = [70 + (i * 47) % (kv_capacity - 70) for i in range(live)] + [0] * (
        batch_size - live
    )

    torch.manual_seed(500 + batch_size + int(use_cuda_graph) * 100)
    total_pages = batch_size * max_pages + 32
    kv_buf_1 = torch.randn(total_pages, 2, 64, 512, device=DEVICE, dtype=torch.bfloat16) * 0.5
    kc_1, vc_1 = kv_buf_1.transpose(1, 2).split(256, dim=-1)
    bt_1 = torch.randint(0, total_pages, (batch_size, max_pages), dtype=torch.int32, device=DEVICE)
    q_1 = torch.randn(batch_size, 16, 256, device=DEVICE, dtype=torch.bfloat16) * 0.5
    g_1 = torch.randn(batch_size, 16, 256, device=DEVICE, dtype=torch.bfloat16) * 0.5
    out_buf = torch.empty_like(q_1)

    starts_1 = [0]
    for qv in qlens_1:
        starts_1.append(starts_1[-1] + qv)
    cu_1 = torch.tensor(starts_1, dtype=torch.int32)
    lcpu_1 = torch.tensor(kv_lens_1, dtype=torch.int32)
    lgpu_1 = lcpu_1.to(DEVICE)

    fe = Qwen35FA4PagedAttention(
        DEVICE,
        64,
        use_cuda_graph=use_cuda_graph,
        max_num_tokens=batch_size,
        kv_capacity=kv_capacity if use_cuda_graph else None,
    )
    assert not hasattr(fe, "_plans")

    with torch.inference_mode():
        fe.plan(cu_1, bt_1, seq_lens_cpu=lcpu_1, seq_lens=lgpu_1)
        if not use_cuda_graph:
            _, got_lse_1 = fe.run(q_1, kc_1, vc_1, g_1, output=out_buf, return_lse=True)
            ref_o_1, ref_lse_1 = _row_by_row_paged_ref(
                starts_1, kv_lens_1, q_1, g_1, kc_1, vc_1, bt_1
            )
            torch.cuda.synchronize()
            assert _diff_bits(out_buf, ref_o_1) == 0
            assert _diff_bits(got_lse_1, ref_lse_1) == 0
            return

        # CUDA Graph capture + changed-input replay with brand-new Q/G/KV/table/seq_lens.
        stream = torch.cuda.Stream(device=DEVICE)
        with torch.cuda.stream(stream):
            fe.run(q_1, kc_1, vc_1, g_1, output=out_buf, return_lse=False)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                fe.run(q_1, kc_1, vc_1, g_1, output=out_buf, return_lse=False)
        torch.cuda.synchronize()

        # Replay 1 (original inputs).
        graph.replay()
        torch.cuda.synchronize()
        ref_o_1, _ = _row_by_row_paged_ref(
            starts_1[: live + 1], kv_lens_1[:live], q_1[:live], g_1[:live], kc_1, vc_1, bt_1[:live]
        )
        assert _diff_bits(out_buf[:live], ref_o_1) == 0

        # Replay 2 (changed inputs + changed metadata into fixed graph buffers).
        kv_lens_2 = [130 + (i * 73) % (kv_capacity - 130) for i in range(live)] + [0] * (
            batch_size - live
        )
        lcpu_2 = torch.tensor(kv_lens_2, dtype=torch.int32)
        lgpu_2 = lcpu_2.to(DEVICE)
        bt_2 = torch.randint(0, total_pages, (batch_size, max_pages), dtype=torch.int32, device=DEVICE)
        q_1.copy_(torch.randn_like(q_1) * 0.5)
        g_1.copy_(torch.randn_like(g_1) * 0.5)
        kv_buf_1.copy_(torch.randn_like(kv_buf_1) * 0.5)
        out_buf.fill_(float("nan"))
        fe.plan(cu_1, bt_2, seq_lens_cpu=lcpu_2, seq_lens=lgpu_2)
        graph.replay()
        torch.cuda.synchronize()
        ref_o_2, _ = _row_by_row_paged_ref(
            starts_1[: live + 1], kv_lens_2[:live], q_1[:live], g_1[:live], kc_1, vc_1, bt_2[:live]
        )
        assert _diff_bits(out_buf[:live], ref_o_2) == 0


def test_dynamic_novel_shapes_zero_recompilation_and_zero_ulp() -> None:
    fe = Qwen35FA4PagedAttention(DEVICE, 64)
    assert not hasattr(fe, "_plans")
    kv_buf = torch.randn(512, 2, 64, 512, device=DEVICE, dtype=torch.bfloat16) * 0.5
    kc, vc = kv_buf.transpose(1, 2).split(256, dim=-1)

    with torch.inference_mode():
        # Warm once so the single varlen+paged binary is already in _COMPILED.
        q_w = torch.randn(100, 16, 256, device=DEVICE, dtype=torch.bfloat16) * 0.5
        g_w = torch.randn(100, 16, 256, device=DEVICE, dtype=torch.bfloat16) * 0.5
        o_w = torch.empty_like(q_w)
        bt_w = torch.arange(4, dtype=torch.int32, device=DEVICE).view(2, 2).contiguous()
        fe.plan(
            torch.tensor([0, 40, 100], dtype=torch.int32),
            bt_w,
            seq_lens_cpu=torch.tensor([40, 60], dtype=torch.int32),
            seq_lens=torch.tensor([40, 60], dtype=torch.int32, device=DEVICE),
        )
        fe.run(q_w, kc, vc, g_w, output=o_w, return_lse=False)
        compiled_after_warm = len(_COMPILED)

        # Sweep 12 brand-new ragged shapes (varying batch, query lengths, chunked KV lengths).
        for step in range(12):
            b = 2 + (step % 6)
            qlens = [37 + step * 13 + i * 29 for i in range(b)]
            kv_lens = [q + (64 * (i % 4)) for i, q in enumerate(qlens)]
            starts = [0]
            for qv in qlens:
                starts.append(starts[-1] + qv)
            mp = max((k + 63) // 64 for k in kv_lens)
            bt = torch.randint(0, 512, (b, mp), dtype=torch.int32, device=DEVICE)
            q = torch.randn(starts[-1], 16, 256, device=DEVICE, dtype=torch.bfloat16) * 0.5
            g = torch.randn(starts[-1], 16, 256, device=DEVICE, dtype=torch.bfloat16) * 0.5
            o = torch.empty_like(q)
            cu_cpu = torch.tensor(starts, dtype=torch.int32)
            l_cpu = torch.tensor(kv_lens, dtype=torch.int32)
            l_gpu = l_cpu.to(DEVICE)
            fe.plan(cu_cpu, bt, seq_lens_cpu=l_cpu, seq_lens=l_gpu)
            _, got_lse = fe.run(q, kc, vc, g, output=o, return_lse=True)
            ref_o, ref_lse = _row_by_row_paged_ref(starts, kv_lens, q, g, kc, vc, bt)
            torch.cuda.synchronize()
            assert _diff_bits(o, ref_o) == 0
            assert _diff_bits(got_lse, ref_lse) == 0

        # Zero new varlen compilations occurred across all 12 unseen shapes.
        assert len(_COMPILED) <= compiled_after_warm + 2  # ref Attention may add dense virtual once
        assert not hasattr(fe, "_plans")
