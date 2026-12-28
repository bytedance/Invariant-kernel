# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Anti-regression tests for Gemma 4 32K 0-ULP SWA WAR fix and vLLM V2 E2E paths."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch


def test_gemma4_full_builder_never_launches_token_to_request_triton_kernel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FA4 full-attention builder never allocates token_to_request or launches Triton t2r."""
    pytest.importorskip("vllm")
    import vllm.v1.attention.ops.metadata as vllm_meta_ops
    from vllm.config import CUDAGraphMode
    from vllm.platforms import current_platform
    from vllm.v1.attention.backend import CommonAttentionMetadata

    from invariant_kernel.integrations.vllm.backends.full import (
        BatchInvariantAttentionMetadataBuilder,
    )

    triton_calls = 0

    def _forbid_t2r(*_args, **_kwargs):
        nonlocal triton_calls
        triton_calls += 1
        raise AssertionError("compute_token_to_req_indices must not be called by FA4 builder")

    monkeypatch.setattr(vllm_meta_ops, "compute_token_to_req_indices", _forbid_t2r)
    monkeypatch.setattr(current_platform, "is_device_capability", lambda _cap: False)

    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(
            max_model_len=512,
            rswa_window=None,
            get_num_attention_heads=lambda _pc: 16,
            get_num_kv_heads=lambda _pc: 2,
            get_head_size=lambda: 512,
        ),
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
            cudagraph_capture_sizes=[1, 2, 4],
            static_forward_context={},
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=8, max_num_batched_tokens=256),
        parallel_config=SimpleNamespace(tensor_parallel_size=1),
        speculative_config=None,
    )
    builder = BatchInvariantAttentionMetadataBuilder(
        SimpleNamespace(block_size=32, num_kv_heads=2, head_size=512),
        ["model.layers.5.self_attn.attn"],
        vllm_config,
        torch.device("cpu"),
    )
    assert not hasattr(builder, "token_to_request_buffer")

    # 1. Ordinary padded single-token decode (3 live + 1 padded): zero Triton calls.
    qsl = torch.tensor([0, 1, 2, 3, 3], dtype=torch.int32)
    sl = torch.tensor([40, 80, 120, 0], dtype=torch.int32)
    cam_dec = CommonAttentionMetadata(
        query_start_loc=qsl,
        query_start_loc_cpu=qsl.clone(),
        seq_lens=sl,
        num_reqs=4,
        num_actual_tokens=3,
        max_query_len=1,
        max_seq_len=120,
        block_table_tensor=torch.arange(64, dtype=torch.int32).view(4, 16),
        slot_mapping=torch.arange(3, dtype=torch.int64),
        seq_lens_cpu_upper_bound=sl.clone(),
    )
    md_dec = builder.build(0, cam_dec)
    assert triton_calls == 0
    assert not hasattr(md_dec, "token_to_request")

    # 2. Non-contiguous leading zero-query request also requires zero Triton t2r launches.
    qsl_gap = torch.tensor([0, 0, 1], dtype=torch.int32)
    sl_gap = torch.tensor([0, 40], dtype=torch.int32)
    cam_gap = CommonAttentionMetadata(
        query_start_loc=qsl_gap,
        query_start_loc_cpu=qsl_gap.clone(),
        seq_lens=sl_gap,
        num_reqs=2,
        num_actual_tokens=1,
        max_query_len=1,
        max_seq_len=40,
        block_table_tensor=torch.arange(32, dtype=torch.int32).view(2, 16),
        slot_mapping=torch.arange(1, dtype=torch.int64),
        seq_lens_cpu_upper_bound=sl_gap.clone(),
    )
    md_gap = builder.build(0, cam_gap)
    assert triton_calls == 0
    assert not hasattr(md_gap, "token_to_request")


@pytest.mark.full
def test_gemma4_swa_sm100_odd_ft_l2_cold_scattered_0ulp() -> None:
    """Stress all 3 SM100 SWA decode kernels with L2-cold scattered pages on odd first_tile_g."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from invariant_kernel.kernels.common.arch import is_sm100
    from invariant_kernel.kernels.gemma4.swa.triton import (
        gemma4_swa_contiguous_forward,
        gemma4_swa_paged_forward_vllm,
    )

    device = torch.device("cuda")
    if not is_sm100(device):
        pytest.skip("SM100 required")

    gen = torch.Generator(device=device).manual_seed(2026)
    l2_flush = torch.empty((64 * 1024 * 1024,), dtype=torch.int32, device=device)

    for B in (8, 16, 96):
        for sl in (1056, 1185, 1321):
            assert (((sl - 1024) >> 5) & 1) == 1
            n_pages = (sl + 15) // 16
            total_pages = B * n_pages + 128
            kv_raw = (
                torch.randn((total_pages, 8, 16, 512), device=device, dtype=torch.float32, generator=gen)
                * 0.25
            ).to(torch.bfloat16)
            k_cache, v_cache = kv_raw.transpose(1, 2).split(256, dim=-1)
            q = (torch.randn((B, 16, 256), device=device, dtype=torch.float32, generator=gen) * 0.25).to(
                torch.bfloat16
            )
            perm = torch.randperm(total_pages, device=device, generator=gen)[: B * n_pages].to(torch.int32)
            bt = perm.view(B, n_pages).contiguous()
            qsl = torch.arange(B + 1, device=device, dtype=torch.int32)
            sl_t = torch.full((B,), sl, device=device, dtype=torch.int32)

            # Reference via canonical contiguous training SWA
            k_dense = (
                k_cache.index_select(0, bt.reshape(-1).long())
                .view(B, n_pages * 16, 8, 256)[:, :sl]
                .transpose(1, 2)
                .contiguous()
            )
            v_dense = (
                v_cache.index_select(0, bt.reshape(-1).long())
                .view(B, n_pages * 16, 8, 256)[:, :sl]
                .transpose(1, 2)
                .contiguous()
            )
            ref_o, ref_l, _ = gemma4_swa_contiguous_forward(
                q.unsqueeze(2).contiguous(), k_dense, v_dense, query_start=sl - 1
            )
            ref_out = ref_o[:, :, 0, :].contiguous()
            ref_lse = ref_l[:, :, 0].contiguous()
            torch.cuda.synchronize()

            out = torch.empty_like(q)
            lse = torch.empty((B, 16), device=device, dtype=torch.float32)
            for rep in range(50):
                l2_flush.fill_(rep)
                gemma4_swa_paged_forward_vllm(
                    q, k_cache, v_cache,
                    query_start_loc=qsl, seq_lens=sl_t, block_table=bt,
                    max_query_len=1, max_seq_len=sl, scale=1.0, output=out, lse=lse,
                )
                assert torch.equal(out.view(torch.int16), ref_out.view(torch.int16)), (
                    f"SWA SM100 WAR mismatch at B={B} sl={sl} rep={rep}"
                )
                assert torch.equal(lse.view(torch.int32), ref_lse.view(torch.int32)), (
                    f"SWA SM100 LSE mismatch at B={B} sl={sl} rep={rep}"
                )


@pytest.mark.full
def test_gemma4_fa4_decode_sm100_lbnhc_and_varlen_prefill_0ulp() -> None:
    """Verify SM100 FA4 decode eligibility and varlen paged prefill on vLLM 0.32 LBNHC layout."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from invariant_kernel.integrations.transformers.gemma4.attention_fa4 import (
        gemma4_fa4_contiguous_forward,
    )
    from invariant_kernel.kernels.common.arch import is_sm100
    from invariant_kernel.kernels.gemma4.attention.fa4.decode_sm100 import (
        is_sm100_decode_eligible,
    )
    from invariant_kernel.kernels.gemma4.attention.fa4.runtime import (
        Attention,
        Config,
        run_varlen_paged_virtual,
    )

    device = torch.device("cuda")
    if not is_sm100(device):
        pytest.skip("SM100 required")

    gen = torch.Generator(device=device).manual_seed(4027)
    page_size = 32

    # 1. DecodeSm100 accepts LBNHC KV strides and matches WarpDecode at 0-ULP.
    B, sl = 16, 1537
    n_pages = (sl + page_size - 1) // page_size
    kv_raw = (
        torch.randn((B * n_pages, 2, page_size, 1024), device=device, dtype=torch.float32, generator=gen)
        * 0.25
    ).to(torch.bfloat16)
    k_cache, v_cache = kv_raw.transpose(1, 2).split(512, dim=-1)
    q = (torch.randn((B, 1, 16, 512), device=device, dtype=torch.float32, generator=gen) * (512**-0.5)).to(
        torch.bfloat16
    )
    out = torch.empty_like(q)
    pt = torch.randperm(B * n_pages, device=device, generator=gen).to(torch.int32).view(B, n_pages).contiguous()
    sk = torch.full((B,), sl, device=device, dtype=torch.int32)
    assert is_sm100_decode_eligible(q, k_cache, v_cache, out, pt, 512, 32, False, True) is True

    att_sm100 = Attention(q, k_cache, v_cache, output=out, config=Config(region_size=512), page_table=pt, seqused_k=sk, route="decode")
    assert att_sm100._sm100_decode is True
    o_sm100, lse_sm100 = att_sm100.run()
    att_ref = Attention(q, k_cache, v_cache, config=Config(region_size=512), page_table=pt, seqused_k=sk, route="decode", debug=True)
    assert att_ref._sm100_decode is False
    o_ref, lse_ref = att_ref.run()
    torch.cuda.synchronize()
    assert torch.equal(o_sm100.view(torch.int16), o_ref.view(torch.int16))
    assert torch.equal(lse_sm100.view(torch.int32), lse_ref.view(torch.int32))

    # 2. Varlen paged prefill matches contiguous training FA4 at 0-ULP on LBNHC KV layout.
    q_lens = [1, 15, 16, 17, 33, 65, 193]
    k_lens = [33, 15, 64, 17, 513, 129, 193]
    cu = [0]
    for ql in q_lens:
        cu.append(cu[-1] + ql)
    q_v = (torch.randn((cu[-1], 16, 512), device=device, dtype=torch.float32, generator=gen) * (512**-0.5)).to(
        torch.bfloat16
    )
    max_p = max((kl + page_size - 1) // page_size for kl in k_lens)
    pt_v = torch.zeros((len(q_lens), max_p), device=device, dtype=torch.int32)
    cur = 0
    for r, kl in enumerate(k_lens):
        np = (kl + page_size - 1) // page_size
        for pi in range(np):
            pt_v[r, pi] = cur
            cur += 1
    out_v = torch.empty_like(q_v)
    lse_v = torch.empty((cu[-1], 16), device=device, dtype=torch.float32)
    run_varlen_paged_virtual(
        q_v, k_cache, v_cache,
        torch.tensor(cu, device=device, dtype=torch.int32),
        torch.tensor(k_lens, device=device, dtype=torch.int32),
        pt_v, output=out_v, lse=lse_v, config=Config(region_size=512),
    )
    torch.cuda.synchronize()
    for r, (ql, kl) in enumerate(zip(q_lens, k_lens)):
        s, e = cu[r], cu[r + 1]
        np = (kl + page_size - 1) // page_size
        pids = pt_v[r, :np].long()
        kd = k_cache.index_select(0, pids).reshape(np * page_size, 2, 512)[:kl]
        vd = v_cache.index_select(0, pids).reshape(np * page_size, 2, 512)[:kl]
        or_, lr_, _ = gemma4_fa4_contiguous_forward(
            q_v[s:e].unsqueeze(0).transpose(1, 2).contiguous(),
            kd.unsqueeze(0).transpose(1, 2).contiguous(),
            vd.unsqueeze(0).transpose(1, 2).contiguous(),
            query_start=kl - ql,
        )
        torch.cuda.synchronize()
        assert torch.equal(out_v[s:e].view(torch.int16), or_[0].transpose(0, 1).contiguous().view(torch.int16))
        assert torch.equal(lse_v[s:e].view(torch.int32), lr_[0].T.contiguous().view(torch.int32))
