# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Declarative per-model dynamic-batching contract suite.

Register each supported model once in ``DYNAMIC_BATCHING_MODEL_SPECS`` to guard
sequence-level attention/recurrent frontends and high-batch samplers against:
  1. Per-request Python loops or bounded ``_plans`` shape caches on ragged bursts
     and mixed prefill+decode steps (0-ULP + stateless execution).
  2. Unseen dynamic sequence/``NB`` shapes triggering Triton ``do_bench()``
     autotune or JIT recompilation spikes.
  3. High-batch (``B=96``) sampler fallbacks breaking 0-ULP parity.
"""

from __future__ import annotations

import ast
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src" / "invariant_kernel"
SKIP_REASON_SM100 = "Dynamic-batching GPU contracts require SM100/B200"


from _shared.cuda import require_sm100

@dataclass(frozen=True)
class DynamicBatchingModelSpec:
    """Declarative dynamic-batching checks for a supported model family."""

    name: str
    backend_files: tuple[str, ...]
    forbid_shape_plan_cache: bool = True
    run_ragged_and_mixed: Callable[[], None] | None = None
    run_unseen_shape_latency_guard: Callable[[], None] | None = None


def _qwen35_ragged_and_mixed_check() -> None:
    """Verify Qwen3.5 SM100 FA4 handles ragged bursts and mixed 4p+92d at 0-ULP without _plans."""
    from invariant_kernel.integrations.vllm.backends.qwen35_fa4 import (
        Qwen35FA4PagedAttention,
    )
    from invariant_kernel.kernels.qwen35.fa4.runtime import run_varlen_paged_virtual
    from invariant_kernel.kernels.qwen35.attention import (
        qwen35_ragged_attention_forward,
    )

    device = torch.device("cuda")
    dtype = torch.bfloat16
    num_heads, num_kv_heads, head_dim, block_size = 16, 2, 256, 64
    scale = head_dim**-0.5

    frontend = Qwen35FA4PagedAttention(device, block_size)
    assert not hasattr(frontend, "_plans"), "Qwen35FA4PagedAttention must not reintroduce _plans LRU cache"

    # 1. Ragged burst (8 unseen uneven prompts) -> 0-ULP vs training varlen FA4
    gen = torch.Generator(device=device).manual_seed(2026)
    q_lens = [37, 129, 255, 64, 193, 17, 311, 95]
    total_q = sum(q_lens)
    q = torch.randn((total_q, num_heads, head_dim), device=device, dtype=dtype, generator=gen) * 0.2
    k = torch.randn((total_q, num_kv_heads, head_dim), device=device, dtype=dtype, generator=gen) * 0.2
    v = torch.randn((total_q, num_kv_heads, head_dim), device=device, dtype=dtype, generator=gen) * 0.2
    gate = torch.randn((total_q, num_heads, head_dim), device=device, dtype=dtype, generator=gen) * 0.2

    cu_list = [0]
    for ql in q_lens:
        cu_list.append(cu_list[-1] + ql)
    cu_q_cpu = torch.tensor(cu_list, device="cpu", dtype=torch.int32)
    cu_q = cu_q_cpu.to(device=device)
    seq_k_cpu = torch.tensor(q_lens, device="cpu", dtype=torch.int32)
    seqused_k = seq_k_cpu.to(device=device)
    max_pages = max((ql + block_size - 1) // block_size for ql in q_lens)
    total_pages = sum((ql + block_size - 1) // block_size for ql in q_lens)
    k_cache = torch.zeros((total_pages, block_size, num_kv_heads, head_dim), device=device, dtype=dtype)
    v_cache = torch.zeros_like(k_cache)
    page_table = torch.zeros((len(q_lens), max_pages), device=device, dtype=torch.int32)
    page_cursor = 0
    for row_idx, ql in enumerate(q_lens):
        start = cu_list[row_idx]
        n_pages = (ql + block_size - 1) // block_size
        for p_idx in range(n_pages):
            pid = page_cursor
            page_cursor += 1
            page_table[row_idx, p_idx] = pid
            seg_start = p_idx * block_size
            seg_len = min(block_size, ql - seg_start)
            k_cache[pid, :seg_len].copy_(k[start + seg_start : start + seg_start + seg_len])
            v_cache[pid, :seg_len].copy_(v[start + seg_start : start + seg_start + seg_len])

    frontend.plan(cu_q_cpu, page_table, seq_lens_cpu=seq_k_cpu, seq_lens=seqused_k)
    out_paged = torch.empty_like(q)
    _, lse_paged = frontend.run(q, k_cache, v_cache, gate, output=out_paged)
    out_train, lse_train = qwen35_ragged_attention_forward(
        q, k, v, gate, cu_q
    )
    assert torch.equal(out_paged.view(torch.int16), out_train.view(torch.int16)), (
        "Qwen3.5 ragged burst paged FA4 diverged from training varlen FA4"
    )
    assert torch.equal(lse_paged.view(torch.int32), lse_train.view(torch.int32)), (
        "Qwen3.5 ragged burst paged FA4 LSE diverged from training varlen FA4"
    )

    # 2. Mixed dynamic batch (4 prefills + 92 decodes) via frontend -> 0-ULP
    mix_q_lens = [129, 65, 193, 97] + [1] * 92
    mix_k_lens = [256, 192, 320, 160] + [128 + (i % 4) * 64 for i in range(92)]
    mix_total_q = sum(mix_q_lens)
    mix_cu = [0]
    for ql in mix_q_lens:
        mix_cu.append(mix_cu[-1] + ql)
    mix_cu_cpu = torch.tensor(mix_cu, device="cpu", dtype=torch.int32)
    mix_cu_t = mix_cu_cpu.to(device=device)
    mix_seq_k_cpu = torch.tensor(mix_k_lens, device="cpu", dtype=torch.int32)
    mix_seq_k = mix_seq_k_cpu.to(device=device)
    mix_max_pages = max((kl + block_size - 1) // block_size for kl in mix_k_lens)
    mix_total_pages = sum((kl + block_size - 1) // block_size for kl in mix_k_lens)
    mk_cache = torch.randn(
        (mix_total_pages, block_size, num_kv_heads, head_dim),
        device=device,
        dtype=dtype,
        generator=gen,
    ) * 0.2
    mv_cache = torch.randn_like(mk_cache) * 0.2
    mix_pt = torch.zeros((len(mix_q_lens), mix_max_pages), device=device, dtype=torch.int32)
    p_cur = 0
    for r, kl in enumerate(mix_k_lens):
        npages = (kl + block_size - 1) // block_size
        for pi in range(npages):
            mix_pt[r, pi] = p_cur
            p_cur += 1

    mq = torch.randn((mix_total_q, num_heads, head_dim), device=device, dtype=dtype, generator=gen) * 0.2
    mg = torch.randn((mix_total_q, num_heads, head_dim), device=device, dtype=dtype, generator=gen) * 0.2
    frontend.plan(mix_cu_cpu, mix_pt, seq_lens_cpu=mix_seq_k_cpu, seq_lens=mix_seq_k)
    assert frontend._mode == "mixed"
    out_mixed = torch.empty_like(mq)
    frontend.run(mq, mk_cache, mv_cache, mg, output=out_mixed)

    # Compare prefill rows against direct varlen paged kernel at 0-ULP
    out_pf_ref = torch.empty_like(mq[: mix_cu[4]])
    lse_pf_ref = torch.empty((mix_cu[4], num_heads), device=device, dtype=torch.float32)
    run_varlen_paged_virtual(
        mq[: mix_cu[4]],
        mk_cache,
        mv_cache,
        mix_cu_t[:5],
        mix_seq_k[:4],
        mix_pt[:4],
        output=out_pf_ref,
        lse=lse_pf_ref,
        gate=mg[: mix_cu[4]],
    )
    assert torch.equal(
        out_mixed[: mix_cu[4]].view(torch.int16), out_pf_ref.view(torch.int16)
    ), "Qwen3.5 mixed dynamic batch prefill rows diverged from varlen paged FA4"


def _qwen35_unseen_shape_latency_guard() -> None:
    """Verify Qwen3.5 conv1d backward has no unseen-NB autotune spike and B=96 V2 logprobs match at 0-ULP."""
    from fla.modules.convolution import causal_conv1d_bwd

    from invariant_kernel.integrations.vllm.sampling_v2 import (
        QWEN35_V2_SAMPLER_CONFIG,
        compute_invariant_v2_token_logprobs,
    )
    from invariant_kernel.kernels.gdn.batch_invariant import (
        pin_fla_autotune_configs,
    )
    from invariant_kernel.kernels.qwen35.log_softmax import qwen35_selected_logprobs

    pin_fla_autotune_configs()
    device = torch.device("cuda")
    D, W = 8192, 4
    w = torch.randn((D, W), device=device, dtype=torch.bfloat16) * 0.1

    def _run_conv_bwd(total_t: int) -> float:
        x = torch.randn((1, total_t, D), device=device, dtype=torch.bfloat16) * 0.1
        dy = torch.randn_like(x) * 0.1
        cu = torch.tensor([0, total_t // 2, total_t], device=device, dtype=torch.int64)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        causal_conv1d_bwd(
            x=x,
            dy=dy,
            dht=None,
            weight=w,
            bias=None,
            activation="silu",
            cu_seqlens=cu,
        )
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1000.0

    # Warm both 16-aligned and unaligned specializations
    _run_conv_bwd(4096)
    _run_conv_bwd(4100)
    # Unseen NB buckets must not trigger do_bench() (>500ms)
    for unseen_t in (6144, 9216, 12292):
        ms = _run_conv_bwd(unseen_t)
        assert ms < 250.0, (
            f"Qwen3.5 conv1d bwd hit unseen-NB latency spike ({ms:.1f} ms at T={unseen_t}); "
            "check pin_fla_autotune_configs()"
        )

    # High-batch B=96 Qwen3.5 V2 0-ULP logprobs parity vs training qwen35_selected_logprobs.
    logits = torch.randn((96, 248320), device=device, dtype=torch.bfloat16)
    token_ids = torch.randint(0, 248320, (96, 1), device=device, dtype=torch.int64)
    v2_lp = compute_invariant_v2_token_logprobs(
        logits, token_ids, config=QWEN35_V2_SAMPLER_CONFIG, strict_0ulp=True
    )[:, 0]
    train_lp = qwen35_selected_logprobs(logits, token_ids[:, 0])
    torch.cuda.synchronize()
    assert torch.equal(v2_lp.view(torch.int32), train_lp.view(torch.int32)), (
        "Qwen3.5 B=96 V2 logprobs diverged from training qwen35_selected_logprobs"
    )


def _gemma4_ragged_and_mixed_check() -> None:
    """Verify Gemma 4 SM100 FA4 handles ragged bursts and mixed 4p+92d at 0-ULP without plan LRU."""
    from invariant_kernel.integrations.transformers.gemma4.attention_fa4 import (
        gemma4_fa4_contiguous_forward,
    )
    from invariant_kernel.integrations.vllm.backends.gemma4_fa4 import (
        Gemma4FA4PagedAttention,
    )
    from invariant_kernel.integrations.vllm.backends.gemma4_fa4_workspace import (
        plan_gemma4_fa4_workspace,
    )

    device = torch.device("cuda")
    dtype = torch.bfloat16
    num_heads, num_kv_heads, head_dim, page_size = 16, 2, 512, 32
    scale = head_dim**-0.5

    ws_spec = plan_gemma4_fa4_workspace(
        max_num_seqs=96,
        max_model_len=2048,
        page_size=page_size,
        region_size=512,
    )
    workspace = torch.empty(ws_spec.bytes, device=device, dtype=torch.uint8)
    frontend = Gemma4FA4PagedAttention(device, workspace)
    assert not hasattr(frontend, "_plans"), "Gemma4FA4PagedAttention must not define _plans LRU"
    assert not hasattr(frontend, "plans"), "Gemma4FA4PagedAttention must not define plans LRU"

    gen = torch.Generator(device=device).manual_seed(4026)

    # 1. Ragged burst (6 unseen uneven prompts) -> 0-ULP vs training contiguous FA4
    q_lens = [37, 129, 255, 64, 193, 95]
    total_q = sum(q_lens)
    q = (torch.randn((total_q, num_heads, head_dim), device=device, dtype=torch.float32, generator=gen) * scale).to(dtype)
    k_rows = [
        (torch.randn((ql, num_kv_heads, head_dim), device=device, dtype=torch.float32, generator=gen) * 0.5).to(dtype)
        for ql in q_lens
    ]
    v_rows = [
        (torch.randn((ql, num_kv_heads, head_dim), device=device, dtype=torch.float32, generator=gen) * 0.5).to(dtype)
        for ql in q_lens
    ]

    cu_list = [0]
    for ql in q_lens:
        cu_list.append(cu_list[-1] + ql)
    cu_q = torch.tensor(cu_list, device=device, dtype=torch.int32)
    seq_k = torch.tensor(q_lens, device=device, dtype=torch.int32)
    max_pages = max((ql + page_size - 1) // page_size for ql in q_lens)
    total_pages = sum((ql + page_size - 1) // page_size for ql in q_lens)
    perm = torch.randperm(total_pages, device=device, generator=gen)
    k_cache = torch.zeros((total_pages, page_size, num_kv_heads, head_dim), device=device, dtype=dtype)
    v_cache = torch.zeros_like(k_cache)
    page_table = torch.zeros((len(q_lens), max_pages), device=device, dtype=torch.int32)
    cursor = 0
    for r, ql in enumerate(q_lens):
        n_pages = (ql + page_size - 1) // page_size
        for pi in range(n_pages):
            pid = int(perm[cursor].item())
            cursor += 1
            page_table[r, pi] = pid
            seg_lo = pi * page_size
            seg_hi = min(seg_lo + page_size, ql)
            k_cache[pid, : seg_hi - seg_lo].copy_(k_rows[r][seg_lo:seg_hi])
            v_cache[pid, : seg_hi - seg_lo].copy_(v_rows[r][seg_lo:seg_hi])

    frontend.plan(
        cu_list,
        q_lens,
        page_table,
        page_size,
        lengths_device=seq_k,
        query_starts_device=cu_q,
    )
    out_paged = torch.empty_like(q)
    _, lse_paged = frontend.run(q, k_cache, v_cache, output=out_paged)
    torch.cuda.synchronize()

    for r, ql in enumerate(q_lens):
        s, e = cu_list[r], cu_list[r + 1]
        q_ref = q[s:e].unsqueeze(0).transpose(1, 2).contiguous()
        k_ref = k_rows[r].unsqueeze(0).transpose(1, 2).contiguous()
        v_ref = v_rows[r].unsqueeze(0).transpose(1, 2).contiguous()
        out_train, lse_train, _ = gemma4_fa4_contiguous_forward(q_ref, k_ref, v_ref)
        torch.cuda.synchronize()
        out_train_row = out_train[0].transpose(0, 1).contiguous()
        lse_train_row = lse_train[0].T.contiguous()
        assert torch.equal(out_paged[s:e].view(torch.int16), out_train_row.view(torch.int16)), (
            f"Gemma 4 ragged burst row {r} (q={ql}) output diverged from contiguous FA4"
        )
        assert torch.equal(lse_paged[s:e].view(torch.int32), lse_train_row.view(torch.int32)), (
            f"Gemma 4 ragged burst row {r} (q={ql}) LSE diverged from contiguous FA4"
        )

    # 2. Mixed dynamic batch (4 prefills + 92 decodes spanning single & multi R512 splits) -> 0-ULP
    mix_q_lens = [129, 65, 193, 97] + [1] * 92
    mix_k_lens = [256, 192, 320, 160] + [128 + (i % 5) * 160 for i in range(92)]
    mix_cu = [0]
    for ql in mix_q_lens:
        mix_cu.append(mix_cu[-1] + ql)
    mix_total_q = mix_cu[-1]
    mix_cu_t = torch.tensor(mix_cu, device=device, dtype=torch.int32)
    mix_seq_k = torch.tensor(mix_k_lens, device=device, dtype=torch.int32)
    mix_max_pages = max((kl + page_size - 1) // page_size for kl in mix_k_lens)
    mix_total_pages = sum((kl + page_size - 1) // page_size for kl in mix_k_lens)
    mk_cache = (
        torch.randn((mix_total_pages, page_size, num_kv_heads, head_dim), device=device, dtype=torch.float32, generator=gen) * 0.5
    ).to(dtype)
    mv_cache = (
        torch.randn((mix_total_pages, page_size, num_kv_heads, head_dim), device=device, dtype=torch.float32, generator=gen) * 0.5
    ).to(dtype)
    m_perm = torch.randperm(mix_total_pages, device=device, generator=gen)
    mix_pt = torch.zeros((len(mix_q_lens), mix_max_pages), device=device, dtype=torch.int32)
    p_cur = 0
    for r, kl in enumerate(mix_k_lens):
        n_pages = (kl + page_size - 1) // page_size
        for pi in range(n_pages):
            mix_pt[r, pi] = int(m_perm[p_cur].item())
            p_cur += 1

    mq = (torch.randn((mix_total_q, num_heads, head_dim), device=device, dtype=torch.float32, generator=gen) * scale).to(dtype)
    frontend.plan(
        mix_cu,
        mix_k_lens,
        mix_pt,
        page_size,
        lengths_device=mix_seq_k,
        query_starts_device=mix_cu_t,
    )
    assert frontend._decode_contig == (mix_cu[4], mix_cu[4] + 92)
    out_mixed = torch.empty_like(mq)
    _, lse_mixed = frontend.run(mq, mk_cache, mv_cache, output=out_mixed)
    torch.cuda.synchronize()

    # Check all 4 prefill rows + decode rows covering every KV length regime (128..768) & tail row.
    checked_rows = [0, 1, 2, 3, 4, 5, 6, 7, 8, 95]
    for r in checked_rows:
        s, e = mix_cu[r], mix_cu[r + 1]
        ql, kl = mix_q_lens[r], mix_k_lens[r]
        n_pages = (kl + page_size - 1) // page_size
        pids = mix_pt[r, :n_pages].long()
        k_dense = mk_cache.index_select(0, pids).reshape(n_pages * page_size, num_kv_heads, head_dim)[:kl]
        v_dense = mv_cache.index_select(0, pids).reshape(n_pages * page_size, num_kv_heads, head_dim)[:kl]
        q_ref = mq[s:e].unsqueeze(0).transpose(1, 2).contiguous()
        k_ref = k_dense.unsqueeze(0).transpose(1, 2).contiguous()
        v_ref = v_dense.unsqueeze(0).transpose(1, 2).contiguous()
        out_ref, lse_ref, _ = gemma4_fa4_contiguous_forward(
            q_ref, k_ref, v_ref, query_start=kl - ql
        )
        torch.cuda.synchronize()
        out_ref_row = out_ref[0].transpose(0, 1).contiguous()
        lse_ref_row = lse_ref[0].T.contiguous()
        assert torch.equal(out_mixed[s:e].view(torch.int16), out_ref_row.view(torch.int16)), (
            f"Gemma 4 mixed batch row {r} (q={ql}, k={kl}) output diverged from contiguous FA4"
        )
        assert torch.equal(lse_mixed[s:e].view(torch.int32), lse_ref_row.view(torch.int32)), (
            f"Gemma 4 mixed batch row {r} (q={ql}, k={kl}) LSE diverged from contiguous FA4"
        )


def _gemma4_unseen_shape_latency_guard() -> None:
    """Verify stateless Gemma 4 FA4 has no unseen-shape compile spike and B=96 V2 logprobs match at 0-ULP."""
    from invariant_kernel.integrations.vllm.backends.gemma4_fa4 import (
        Gemma4FA4PagedAttention,
    )
    from invariant_kernel.integrations.vllm.backends.gemma4_fa4_workspace import (
        plan_gemma4_fa4_workspace,
    )
    from invariant_kernel.integrations.vllm.sampling_v2 import (
        GEMMA4_SUPPRESSED_TOKEN_IDS,
        GEMMA4_V2_SAMPLER_CONFIG,
        compute_invariant_v2_token_logprobs,
    )
    from invariant_kernel.kernels.gemma4.head.log_softmax import gemma4_log_softmax

    device = torch.device("cuda")
    page_size = 32
    ws_spec = plan_gemma4_fa4_workspace(
        max_num_seqs=16, max_model_len=2048, page_size=page_size, region_size=512
    )
    frontend = Gemma4FA4PagedAttention(
        device, torch.empty(ws_spec.bytes, device=device, dtype=torch.uint8)
    )
    total_pages = 64
    k_cache = torch.randn((total_pages, page_size, 2, 512), device=device, dtype=torch.bfloat16) * 0.1
    v_cache = torch.randn_like(k_cache)

    def _run_prefill(seq_len: int) -> float:
        n_pages = (seq_len + page_size - 1) // page_size
        q = torch.randn((seq_len, 16, 512), device=device, dtype=torch.bfloat16) * (512**-0.5)
        out = torch.empty_like(q)
        pt = torch.arange(n_pages, device=device, dtype=torch.int32).unsqueeze(0)
        sk = torch.tensor([seq_len], device=device, dtype=torch.int32)
        cu = torch.tensor([0, seq_len], device=device, dtype=torch.int32)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        frontend.plan((0, seq_len), (seq_len,), pt, page_size, lengths_device=sk, query_starts_device=cu)
        frontend.run(q, k_cache, v_cache, output=out)
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1000.0

    _run_prefill(128)
    _run_prefill(256)
    for unseen_len in (193, 385, 513, 1025):
        ms = _run_prefill(unseen_len)
        assert ms < 250.0, (
            f"Gemma 4 FA4 hit unseen-shape latency spike ({ms:.1f} ms at L={unseen_len})"
        )

    # High-batch B=96 V2 0-ULP logprobs parity vs training gemma4_log_softmax.
    torch.manual_seed(4096)
    logits = torch.randn((96, 262144), device=device, dtype=torch.bfloat16)
    logits[:, list(GEMMA4_SUPPRESSED_TOKEN_IDS)] = 12.0
    token_ids = torch.randint(0, 250000, (96, 2), device=device, dtype=torch.int64)
    v2_lp = compute_invariant_v2_token_logprobs(
        logits, token_ids, config=GEMMA4_V2_SAMPLER_CONFIG, strict_0ulp=True
    )
    train_lp = gemma4_log_softmax(
        logits.float(), dim=-1, suppress_token_ids=GEMMA4_SUPPRESSED_TOKEN_IDS
    ).gather(-1, token_ids)
    torch.cuda.synchronize()
    assert torch.equal(v2_lp.view(torch.int32), train_lp.view(torch.int32)), (
        "Gemma 4 B=96 V2 logprobs diverged from training gemma4_log_softmax"
    )


def _build_qwen38_causal_routes_for_rows(
    q_positions: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """Build deterministic causal sink-window routes [rows, 2051] for arbitrary query positions."""
    rows = q_positions.shape[0]
    routes = torch.full((rows, 2051), -1, dtype=torch.int32, device=device)
    cols = torch.arange(2051, dtype=torch.int32, device=device)[None, :]
    short = q_positions < 2048
    if short.any():
        qs = q_positions[short]
        routes[short] = torch.where(cols <= qs[:, None], cols, torch.full_like(cols, -1))
    if (~short).any():
        ql = q_positions[~short]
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


def _run_qwen4_family_ragged_and_mixed_check(
    *,
    hq_paged: int,
    hkv_paged: int,
    hq_contig: int,
    hkv_contig: int,
    seed: int,
    label_prefix: str,
) -> None:
    """Verify Qwen4-family SM100 QSA handles ragged bursts and mixed 4p+92d at 0-ULP vs contiguous."""
    from invariant_kernel.kernels.qwen38.qsa.contiguous import (
        qwen38_qsa_fixed_sparse_contiguous_attention,
    )
    from invariant_kernel.kernels.qwen38.qsa.qsa import (
        qwen38_qsa_fixed_sparse_paged_attention,
        qwen38_qsa_ordered_expand_block_indices,
    )

    device = torch.device("cuda")
    dtype = torch.bfloat16
    page_size = 64
    gen = torch.Generator(device=device).manual_seed(seed)

    def _run_batch(q_lens: list[int], k_lens: list[int], label: str) -> None:
        num_reqs = len(q_lens)
        total_q = sum(q_lens)
        total_k = sum(k_lens)
        max_pages = max((kl + page_size - 1) // page_size for kl in k_lens)
        total_pages = sum((kl + page_size - 1) // page_size for kl in k_lens)

        q_paged = (torch.randn((total_q, hq_paged, 256), device=device, dtype=torch.float32, generator=gen) * 0.5).to(dtype)
        q_contig = torch.zeros((total_q, hq_contig, 256), device=device, dtype=dtype)
        q_contig[:, :hq_paged] = q_paged

        k_flat = torch.zeros((total_k, hkv_contig, 256), device=device, dtype=dtype)
        v_flat = torch.zeros((total_k, hkv_contig, 256), device=device, dtype=dtype)
        k_flat[:, :hkv_paged] = (torch.randn((total_k, hkv_paged, 256), device=device, dtype=torch.float32, generator=gen) * 0.5).to(dtype)
        v_flat[:, :hkv_paged] = (torch.randn((total_k, hkv_paged, 256), device=device, dtype=torch.float32, generator=gen) * 0.5).to(dtype)

        k_cache = torch.zeros((total_pages, page_size, hkv_paged, 256), device=device, dtype=dtype)
        v_cache = torch.zeros_like(k_cache)
        block_table = torch.full((num_reqs, max_pages), -1, device=device, dtype=torch.int32)
        perm = torch.randperm(total_pages, device=device, generator=gen)

        seq_starts_list: list[int] = []
        t2r_list: list[int] = []
        qpos_list: list[int] = []
        k_cursor = 0
        p_cursor = 0
        for r, (ql, kl) in enumerate(zip(q_lens, k_lens)):
            seq_starts_list.append(k_cursor)
            n_pages = (kl + page_size - 1) // page_size
            for pi in range(n_pages):
                pid = int(perm[p_cursor].item())
                p_cursor += 1
                block_table[r, pi] = pid
                lo = pi * page_size
                hi = min(lo + page_size, kl)
                k_cache[pid, : hi - lo].copy_(k_flat[k_cursor + lo : k_cursor + hi, :hkv_paged])
                v_cache[pid, : hi - lo].copy_(v_flat[k_cursor + lo : k_cursor + hi, :hkv_paged])
            start_pos = kl - ql
            for off in range(ql):
                t2r_list.append(r)
                qpos_list.append(start_pos + off)
            k_cursor += kl

        seq_starts = torch.tensor(seq_starts_list, device=device, dtype=torch.int64)
        seq_lens = torch.tensor(k_lens, device=device, dtype=torch.int32)
        t2r = torch.tensor(t2r_list, device=device, dtype=torch.int32)
        qpos_i32 = torch.tensor(qpos_list, device=device, dtype=torch.int32)
        routes = _build_qwen38_causal_routes_for_rows(qpos_i32, device)

        out_paged = qwen38_qsa_fixed_sparse_paged_attention(
            q_paged, k_cache, v_cache, routes, block_table, t2r
        )
        out_contig = qwen38_qsa_fixed_sparse_contiguous_attention(
            q_contig, k_flat, v_flat, routes, seq_starts, seq_lens, t2r
        )
        torch.cuda.synchronize()
        assert torch.equal(out_paged.view(torch.int16), out_contig[:, :hq_paged].contiguous().view(torch.int16)), (
            f"{label_prefix} QSA {label} paged output diverged from contiguous training attention"
        )

    # 1. Ragged burst (6 unseen uneven prompts)
    ragged_q = [37, 129, 255, 64, 193, 95]
    _run_batch(ragged_q, ragged_q, "ragged burst")

    # 2. Mixed dynamic batch (4 prefills + 92 decodes)
    mix_q = [129, 65, 193, 97] + [1] * 92
    mix_k = [256, 192, 320, 160] + [128 + (i % 4) * 192 for i in range(92)]
    _run_batch(mix_q, mix_k, "mixed 4p+92d")

    # 3. Verify ordered block-index expansion is batch-invariant across mixed batch vs single row.
    mix_total_q = sum(mix_q)
    mix_t2r = torch.tensor(
        [r for r, ql in enumerate(mix_q) for _ in range(ql)],
        device=device,
        dtype=torch.int32,
    )
    mix_qpos = torch.tensor(
        [kl - ql + off for ql, kl in zip(mix_q, mix_k) for off in range(ql)],
        device=device,
        dtype=torch.int64,
    )
    mix_slens = torch.tensor(mix_k, device=device, dtype=torch.int32)
    block_ids = torch.randint(0, 64, (mix_total_q, 512), device=device, dtype=torch.int32, generator=gen)
    expanded_batched = qwen38_qsa_ordered_expand_block_indices(
        block_ids, mix_qpos, mix_slens, mix_t2r, compress_ratio=4, token_topk=2048
    )
    row_probe = mix_total_q - 1
    expanded_single = qwen38_qsa_ordered_expand_block_indices(
        block_ids[row_probe : row_probe + 1],
        mix_qpos[row_probe : row_probe + 1],
        mix_slens,
        mix_t2r[row_probe : row_probe + 1],
        compress_ratio=4,
        token_topk=2048,
    )
    torch.cuda.synchronize()
    assert torch.equal(expanded_batched[row_probe : row_probe + 1], expanded_single), (
        f"{label_prefix} QSA ordered block expansion diverged between mixed batch and single row"
    )


def _run_qwen4_family_unseen_shape_latency_guard(
    *,
    hq_paged: int,
    hkv_paged: int,
    seed: int,
    label_prefix: str,
) -> None:
    """Verify Qwen4-family QSA has no unseen-row autotune spike and B=96 V2 logprobs match at 0-ULP."""
    from invariant_kernel.integrations.vllm.sampling_v2 import (
        QWEN38_V2_SAMPLER_CONFIG,
        compute_invariant_v2_token_logprobs,
    )
    from invariant_kernel.kernels.qwen38.log_softmax import qwen38_selected_logprobs
    from invariant_kernel.kernels.qwen38.qsa.qsa import (
        qwen38_qsa_fixed_sparse_paged_attention,
    )

    device = torch.device("cuda")
    page_size = 64
    total_pages = 32
    k_cache = torch.randn((total_pages, page_size, hkv_paged, 256), device=device, dtype=torch.bfloat16) * 0.2
    v_cache = torch.randn_like(k_cache)
    block_table = torch.arange(total_pages, device=device, dtype=torch.int32).unsqueeze(0)

    def _run_qsa(num_rows: int) -> float:
        q = torch.randn((num_rows, hq_paged, 256), device=device, dtype=torch.bfloat16) * 0.2
        qpos = torch.arange(num_rows, device=device, dtype=torch.int32)
        routes = _build_qwen38_causal_routes_for_rows(qpos, device)
        t2r = torch.zeros((num_rows,), device=device, dtype=torch.int32)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        qwen38_qsa_fixed_sparse_paged_attention(q, k_cache, v_cache, routes, block_table, t2r)
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1000.0

    # Warm decode/small-M, 75<=rows<=128 warp-MMA tier, and large-M prefill regimes
    _run_qsa(64)
    _run_qsa(96)
    _run_qsa(512)
    for unseen_rows in (97, 311, 777):
        ms = _run_qsa(unseen_rows)
        assert ms < 250.0, (
            f"{label_prefix} QSA hit unseen-row latency spike ({ms:.1f} ms at rows={unseen_rows})"
        )

    # High-batch B=96 Qwen4-family V2 0-ULP logprobs parity vs training qwen38_selected_logprobs.
    torch.manual_seed(seed)
    logits = torch.randn((96, 248320), device=device, dtype=torch.bfloat16)
    token_ids = torch.randint(0, 248320, (96, 1), device=device, dtype=torch.int64)
    v2_lp = compute_invariant_v2_token_logprobs(
        logits, token_ids, config=QWEN38_V2_SAMPLER_CONFIG, strict_0ulp=True
    )[:, 0]
    train_lp = qwen38_selected_logprobs(logits, token_ids[:, 0])
    torch.cuda.synchronize()
    assert torch.equal(v2_lp.view(torch.int32), train_lp.view(torch.int32)), (
        f"{label_prefix} B=96 V2 logprobs diverged from training qwen38_selected_logprobs"
    )


def _qwen38_ragged_and_mixed_check() -> None:
    """Verify Qwen3.8 SM100 QSA handles ragged bursts and mixed 4p+92d at 0-ULP vs contiguous."""
    _run_qwen4_family_ragged_and_mixed_check(
        hq_paged=6, hkv_paged=1, hq_contig=24, hkv_contig=2, seed=3826, label_prefix="Qwen3.8"
    )


def _qwen38_unseen_shape_latency_guard() -> None:
    """Verify Qwen3.8 QSA has no unseen-row autotune spike and B=96 V2 logprobs match at 0-ULP."""
    _run_qwen4_family_unseen_shape_latency_guard(
        hq_paged=6, hkv_paged=1, seed=3896, label_prefix="Qwen3.8"
    )


def _qwen4_35b_ragged_and_mixed_check() -> None:
    """Verify Qwen4-35B SM100 QSA (16Q/2KV) handles ragged bursts and mixed 4p+92d at 0-ULP vs contiguous."""
    _run_qwen4_family_ragged_and_mixed_check(
        hq_paged=16, hkv_paged=2, hq_contig=16, hkv_contig=2, seed=43526, label_prefix="Qwen4-35B"
    )


def _qwen4_35b_unseen_shape_latency_guard() -> None:
    """Verify Qwen4-35B QSA (16Q/2KV) has no unseen-row autotune spike and B=96 V2 logprobs match at 0-ULP."""
    _run_qwen4_family_unseen_shape_latency_guard(
        hq_paged=16, hkv_paged=2, seed=43596, label_prefix="Qwen4-35B"
    )


def _glm5_ragged_and_mixed_check() -> None:
    """Verify GLM-5.3 SM100 Indexer + Sparse MLA handle ragged bursts & mixed 4p+92d at 0-ULP."""
    from invariant_kernel.integrations.vllm.glm5.attention import (
        Glm5InvariantMetadataBuilder,
    )
    from invariant_kernel.kernels.glm5 import (
        GLM5_INDEXER_DEFAULT_TOPK,
        GLM5_INDEXER_HEAD_DIM,
        GLM5_INDEXER_HEADS,
        GLM5_MLA_KV_LORA_RANK,
        GLM5_MLA_NUM_HEADS,
        GLM5_MLA_QK_ROPE_HEAD_DIM,
        glm5_indexer_scores_and_topk_contiguous,
        glm5_indexer_topk_paged,
        glm5_indexer_write_k_cache,
        glm5_mla_write_kv_cache,
        glm5_sparse_mla_forward_contiguous,
        glm5_sparse_mla_forward_paged,
    )

    assert not hasattr(Glm5InvariantMetadataBuilder, "_plans"), (
        "Glm5InvariantMetadataBuilder must not introduce _plans cache"
    )
    assert not hasattr(Glm5InvariantMetadataBuilder, "plans"), (
        "Glm5InvariantMetadataBuilder must not introduce plans cache"
    )

    device = torch.device("cuda")
    dtype = torch.bfloat16
    page_size = 64
    h_idx, d_idx = GLM5_INDEXER_HEADS, GLM5_INDEXER_HEAD_DIM
    h_mla, d_nope, d_rope = GLM5_MLA_NUM_HEADS, GLM5_MLA_KV_LORA_RANK, GLM5_MLA_QK_ROPE_HEAD_DIM
    d_kv = d_nope + d_rope
    top_k = GLM5_INDEXER_DEFAULT_TOPK
    idx_scale = d_idx**-0.5
    mla_scale = 256**-0.5
    gen = torch.Generator(device=device).manual_seed(5326)

    def _run_batch(q_lens: list[int], k_lens: list[int], check_rows: list[int], label: str) -> None:
        num_reqs = len(q_lens)
        total_q = sum(q_lens)
        total_k = sum(k_lens)
        max_pages = max((kl + page_size - 1) // page_size for kl in k_lens)
        total_pages = sum((kl + page_size - 1) // page_size for kl in k_lens)

        q_idx = (torch.randn((total_q, h_idx, d_idx), device=device, dtype=torch.float32, generator=gen) * 0.25).to(dtype)
        w_idx = torch.randn((total_q, h_idx), device=device, dtype=torch.float32, generator=gen) * 0.1
        k_idx_flat = (torch.randn((total_k, d_idx), device=device, dtype=torch.float32, generator=gen) * 0.25).to(dtype)

        q_nope = (torch.randn((total_q, h_mla, d_nope), device=device, dtype=torch.float32, generator=gen) * 0.25).to(dtype)
        q_pe = (torch.randn((total_q, h_mla, d_rope), device=device, dtype=torch.float32, generator=gen) * 0.25).to(dtype)
        c_kv_flat = (torch.randn((total_k, d_nope), device=device, dtype=torch.float32, generator=gen) * 0.25).to(dtype)
        k_pe_flat = (torch.randn((total_k, d_rope), device=device, dtype=torch.float32, generator=gen) * 0.25).to(dtype)
        kv_latent_flat = torch.cat([c_kv_flat, k_pe_flat], dim=-1).contiguous()

        k_idx_cache = torch.zeros((total_pages, page_size, d_idx), device=device, dtype=dtype)
        kv_mla_cache = torch.zeros((total_pages, page_size, d_kv), device=device, dtype=dtype)
        block_table = torch.zeros((num_reqs, max_pages), device=device, dtype=torch.int32)
        perm = torch.randperm(total_pages, device=device, generator=gen)

        cu_q_list = [0]
        cu_k_list = [0]
        slot_list: list[int] = []
        qpos_list: list[int] = []
        p_cur = 0
        for r, (ql, kl) in enumerate(zip(q_lens, k_lens)):
            cu_q_list.append(cu_q_list[-1] + ql)
            cu_k_list.append(cu_k_list[-1] + kl)
            n_pages = (kl + page_size - 1) // page_size
            for pi in range(n_pages):
                pid = int(perm[p_cur].item())
                p_cur += 1
                block_table[r, pi] = pid
                seg_len = min(page_size, kl - pi * page_size)
                for off in range(seg_len):
                    slot_list.append(pid * page_size + off)
            start_pos = kl - ql
            for off in range(ql):
                qpos_list.append(start_pos + off)

        slot_mapping = torch.tensor(slot_list, device=device, dtype=torch.int32)
        glm5_indexer_write_k_cache(k_idx_flat, k_idx_cache, slot_mapping)
        glm5_mla_write_kv_cache(c_kv_flat, k_pe_flat, kv_mla_cache, slot_mapping)

        cu_q = torch.tensor(cu_q_list, device=device, dtype=torch.int32)
        seq_lens = torch.tensor(k_lens, device=device, dtype=torch.int32)
        qpos = torch.tensor(qpos_list, device=device, dtype=torch.int32)

        topk_paged = glm5_indexer_topk_paged(
            q_idx,
            k_idx_cache,
            w_idx,
            block_table,
            seq_lens,
            q_positions=qpos,
            top_k=top_k,
            sm_scale=idx_scale,
            cu_seqlens_q=cu_q,
        )
        out_paged = glm5_sparse_mla_forward_paged(
            q_nope,
            q_pe,
            kv_mla_cache,
            block_table,
            seq_lens,
            topk_paged,
            mla_scale,
            query_start_loc=cu_q,
        )
        torch.cuda.synchronize()

        for r in check_rows:
            qs, qe = cu_q_list[r], cu_q_list[r + 1]
            ks, ke = cu_k_list[r], cu_k_list[r + 1]
            _, topk_ref = glm5_indexer_scores_and_topk_contiguous(
                q_idx[qs:qe],
                k_idx_flat[ks:ke],
                w_idx[qs:qe],
                top_k=top_k,
                sm_scale=idx_scale,
                q_positions=qpos[qs:qe],
                return_scores=False,
            )
            out_ref = glm5_sparse_mla_forward_contiguous(
                q_nope[qs:qe],
                q_pe[qs:qe],
                kv_latent_flat[ks:ke],
                topk_ref,
                mla_scale,
            )
            torch.cuda.synchronize()
            assert torch.equal(topk_paged[qs:qe], topk_ref), (
                f"GLM-5.3 {label} row {r} paged indexer topk diverged from contiguous"
            )
            assert torch.equal(
                out_paged[qs:qe].view(torch.int16), out_ref.view(torch.int16)
            ), f"GLM-5.3 {label} row {r} paged Sparse MLA diverged from contiguous"

    # 1. Ragged burst (6 unseen uneven prompts)
    ragged_q = [37, 129, 255, 64, 193, 95]
    _run_batch(ragged_q, ragged_q, list(range(len(ragged_q))), "ragged burst")

    # 2. Mixed dynamic batch (4 prefills + 92 decodes, incl. KV > 2048 exercising Radix Top-2048)
    mix_q = [129, 65, 193, 97] + [1] * 92
    mix_k = [256, 192, 320, 160] + [
        2113 if i == 91 else (128 + (i % 4) * 192) for i in range(92)
    ]
    _run_batch(mix_q, mix_k, [0, 1, 2, 3, 4, 5, 6, 7, 95], "mixed 4p+92d")


def _glm5_unseen_shape_latency_guard() -> None:
    """Verify stateless GLM-5.3 Indexer + Sparse MLA have no unseen-shape spike & B=96 logprobs match 0-ULP."""
    from invariant_kernel.kernels.common.logprob.sm100_selected import (
        launch_sm100_selected_logprobs,
    )
    from invariant_kernel.kernels.glm5 import (
        GLM5_INDEXER_DEFAULT_TOPK,
        GLM5_INDEXER_HEAD_DIM,
        GLM5_INDEXER_HEADS,
        GLM5_MLA_KV_LORA_RANK,
        GLM5_MLA_NUM_HEADS,
        GLM5_MLA_QK_ROPE_HEAD_DIM,
        glm5_indexer_topk_paged,
        glm5_sparse_mla_forward_paged,
    )

    device = torch.device("cuda")
    page_size = 64
    kv_len = 2113
    n_pages = (kv_len + page_size - 1) // page_size
    k_idx_cache = torch.randn(
        (n_pages, page_size, GLM5_INDEXER_HEAD_DIM), device=device, dtype=torch.bfloat16
    ) * 0.2
    kv_mla_cache = torch.randn(
        (n_pages, page_size, GLM5_MLA_KV_LORA_RANK + GLM5_MLA_QK_ROPE_HEAD_DIM),
        device=device,
        dtype=torch.bfloat16,
    ) * 0.2
    block_table = torch.arange(n_pages, device=device, dtype=torch.int32).unsqueeze(0)
    seq_lens = torch.tensor([kv_len], device=device, dtype=torch.int32)

    def _run_step(num_rows: int) -> float:
        q_idx = torch.randn(
            (num_rows, GLM5_INDEXER_HEADS, GLM5_INDEXER_HEAD_DIM),
            device=device,
            dtype=torch.bfloat16,
        ) * 0.2
        w_idx = torch.randn((num_rows, GLM5_INDEXER_HEADS), device=device, dtype=torch.float32) * 0.1
        q_nope = torch.randn(
            (num_rows, GLM5_MLA_NUM_HEADS, GLM5_MLA_KV_LORA_RANK),
            device=device,
            dtype=torch.bfloat16,
        ) * 0.2
        q_pe = torch.randn(
            (num_rows, GLM5_MLA_NUM_HEADS, GLM5_MLA_QK_ROPE_HEAD_DIM),
            device=device,
            dtype=torch.bfloat16,
        ) * 0.2
        cu_q = torch.tensor([0, num_rows], device=device, dtype=torch.int32)
        qpos = torch.arange(kv_len - num_rows, kv_len, device=device, dtype=torch.int32)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        topk = glm5_indexer_topk_paged(
            q_idx,
            k_idx_cache,
            w_idx,
            block_table,
            seq_lens,
            q_positions=qpos,
            top_k=GLM5_INDEXER_DEFAULT_TOPK,
            sm_scale=GLM5_INDEXER_HEAD_DIM**-0.5,
            cu_seqlens_q=cu_q,
        )
        glm5_sparse_mla_forward_paged(
            q_nope,
            q_pe,
            kv_mla_cache,
            block_table,
            seq_lens,
            topk,
            256**-0.5,
            query_start_loc=cu_q,
        )
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1000.0

    # Warm small and large query slabs
    _run_step(64)
    _run_step(512)
    for unseen_rows in (97, 311, 777):
        ms = _run_step(unseen_rows)
        assert ms < 250.0, (
            f"GLM-5.3 Indexer+SparseMLA hit unseen-row latency spike ({ms:.1f} ms at rows={unseen_rows})"
        )

    # High-batch B=96 V=154880 0-ULP selected logprobs batch-invariance check
    torch.manual_seed(5396)
    logits = torch.randn((96, 154880), device=device, dtype=torch.bfloat16)
    token_ids = torch.randint(0, 154880, (96,), device=device, dtype=torch.int64)
    lp_b96 = torch.empty((96,), device=device, dtype=torch.float32)
    launch_sm100_selected_logprobs(
        logits, token_ids, lp_b96, num_token_ids=1, max_contiguous_4=True, scalar_topk=True
    )
    lp_b1 = torch.empty((1,), device=device, dtype=torch.float32)
    launch_sm100_selected_logprobs(
        logits[95:96], token_ids[95:96], lp_b1, num_token_ids=1, max_contiguous_4=True, scalar_topk=True
    )
    torch.cuda.synchronize()
    assert torch.equal(lp_b96[95:96].view(torch.int32), lp_b1.view(torch.int32)), (
        "GLM-5.3 B=96 V=154880 selected logprobs diverged from B=1 single-row execution"
    )


def _inkling2_ragged_and_mixed_check() -> None:
    """Verify Inkling-2-Small paged SWA/Full attention + ShortConv match varlen 0-ULP on ragged & mixed batches."""
    from invariant_kernel.kernels.inkling2.attention import (
        inkling2_attention_forward_paged,
        inkling2_attention_forward_varlen,
    )
    from invariant_kernel.kernels.inkling2.sconv import (
        inkling2_static_sconv_paged,
        inkling2_static_sconv_varlen,
    )
    from invariant_kernel.kernels.inkling2.spec import D, REL_EXTENT, W_SWA

    device = torch.device("cuda")
    torch.manual_seed(202612)
    hq, hkv = 6, 1  # TP=8 GQA-6 head slice
    page_size = 64

    def _run_attn_batch(
        q_lens: list[int],
        kv_lens: list[int],
        check_rows: list[int],
        label: str,
        *,
        is_local: bool,
    ) -> None:
        num_reqs = len(q_lens)
        cu_q_list = [0]
        cu_k_list = [0]
        for ql, kl in zip(q_lens, kv_lens, strict=True):
            cu_q_list.append(cu_q_list[-1] + ql)
            cu_k_list.append(cu_k_list[-1] + kl)
        total_q = cu_q_list[-1]
        total_k = cu_k_list[-1]

        q = torch.randn((total_q, hq, D), device=device, dtype=torch.bfloat16) * 0.2
        k_flat = torch.randn((total_k, hkv, D), device=device, dtype=torch.bfloat16) * 0.2
        v_flat = torch.randn((total_k, hkv, D), device=device, dtype=torch.bfloat16) * 0.2
        rel_logits = torch.randn((total_q, hq, REL_EXTENT), device=device, dtype=torch.bfloat16) * 0.05
        sinks = torch.randn((total_q, hq), device=device, dtype=torch.bfloat16) * 0.1
        gate = torch.randn((total_q, hq, D), device=device, dtype=torch.bfloat16) * 0.2

        pages_per_req = [(kl + page_size - 1) // page_size for kl in kv_lens]
        max_blocks = max(pages_per_req)
        total_pages = sum(pages_per_req)
        perm = torch.randperm(total_pages, device=device, dtype=torch.int32)
        block_table = torch.zeros((num_reqs, max_blocks), device=device, dtype=torch.int32)
        key_cache = torch.zeros((total_pages, page_size, hkv, D), device=device, dtype=torch.bfloat16)
        value_cache = torch.zeros((total_pages, page_size, hkv, D), device=device, dtype=torch.bfloat16)

        page_cursor = 0
        for r, (kl, n_p) in enumerate(zip(kv_lens, pages_per_req, strict=True)):
            req_pages = perm[page_cursor : page_cursor + n_p]
            page_cursor += n_p
            block_table[r, :n_p] = req_pages
            ks, ke = cu_k_list[r], cu_k_list[r + 1]
            for pos in range(kl):
                pid = int(req_pages[pos // page_size].item())
                off = pos % page_size
                key_cache[pid, off] = k_flat[ks + pos]
                value_cache[pid, off] = v_flat[ks + pos]

        cu_q = torch.tensor(cu_q_list, device=device, dtype=torch.int32)
        seqused_k = torch.tensor(kv_lens, device=device, dtype=torch.int32)
        out_paged = inkling2_attention_forward_paged(
            q,
            key_cache,
            value_cache,
            rel_logits,
            sinks,
            block_table,
            seqused_k,
            gate,
            cu_seqlens_q=cu_q,
            max_seqlen_q=max(q_lens),
            is_local=is_local,
            window_size=W_SWA,
        )
        torch.cuda.synchronize()

        for r in check_rows:
            qs, qe = cu_q_list[r], cu_q_list[r + 1]
            ks, ke = cu_k_list[r], cu_k_list[r + 1]
            ql = qe - qs
            kl = ke - ks
            cu_q_1 = torch.tensor([0, ql], device=device, dtype=torch.int32)
            cu_k_1 = torch.tensor([0, kl], device=device, dtype=torch.int32)
            out_ref = inkling2_attention_forward_varlen(
                q[qs:qe],
                k_flat[ks:ke],
                v_flat[ks:ke],
                rel_logits[qs:qe],
                sinks[qs:qe],
                gate[qs:qe],
                cu_seqlens_q=cu_q_1,
                cu_seqlens_k=cu_k_1,
                max_seqlen_q=ql,
                is_local=is_local,
                window_size=W_SWA,
            )
            torch.cuda.synchronize()
            assert torch.equal(
                out_paged[qs:qe].view(torch.int16), out_ref.view(torch.int16)
            ), f"Inkling-2 {label} (is_local={is_local}) row {r} paged attention diverged from varlen"

    # 1. Ragged burst (6 unseen uneven prompts) across local SWA and global full attention.
    ragged_q = [37, 129, 255, 64, 193, 95]
    for is_local in (True, False):
        _run_attn_batch(ragged_q, ragged_q, list(range(len(ragged_q))), "ragged burst", is_local=is_local)

    # 2. Mixed dynamic batch (4 prefills + 92 decodes, incl. KV > 1024 crossing SWA & rel horizon).
    mix_q = [129, 65, 193, 97] + [1] * 92
    mix_k = [256, 192, 320, 160] + [
        1153 if i == 91 else (128 + (i % 4) * 192) for i in range(92)
    ]
    for is_local in (True, False):
        _run_attn_batch(mix_q, mix_k, [0, 1, 2, 3, 4, 5, 6, 7, 95], "mixed 4p+92d", is_local=is_local)

    # 3. Ragged burst ShortConv paged vs varlen 0-ULP parity (C=128 = 1 KV head * 128).
    sconv_block = 16
    cu_sc = [0]
    for ql in ragged_q:
        cu_sc.append(cu_sc[-1] + ql)
    total_sc = cu_sc[-1]
    x_sc = torch.randn((total_sc, D), device=device, dtype=torch.bfloat16) * 0.2
    w_sc = torch.randn((D, 4), device=device, dtype=torch.bfloat16) * 0.1
    out_sc_varlen = inkling2_static_sconv_varlen(
        x_sc, w_sc, cu_seqlens=torch.tensor(cu_sc, device=device, dtype=torch.int32)
    )
    sc_pages_per_req = [(ql + sconv_block - 1) // sconv_block for ql in ragged_q]
    sc_total_pages = sum(sc_pages_per_req)
    sc_bt = torch.zeros((len(ragged_q), max(sc_pages_per_req)), device=device, dtype=torch.int32)
    sc_cache = torch.zeros((sc_total_pages, 1, sconv_block, D), device=device, dtype=torch.bfloat16)
    positions_list: list[int] = []
    seq_idx_list: list[int] = []
    slot_list: list[int] = []
    cursor = 0
    for r, (ql, npg) in enumerate(zip(ragged_q, sc_pages_per_req, strict=True)):
        for p_i in range(npg):
            sc_bt[r, p_i] = cursor + p_i
        for pos in range(ql):
            positions_list.append(pos)
            seq_idx_list.append(r)
            slot_list.append((cursor + pos // sconv_block) * sconv_block + (pos % sconv_block))
        cursor += npg
    out_sc_paged = inkling2_static_sconv_paged(
        x_sc,
        w_sc,
        sc_cache,
        torch.tensor(positions_list, device=device, dtype=torch.int32),
        sc_bt,
        torch.tensor(seq_idx_list, device=device, dtype=torch.int32),
        torch.tensor(slot_list, device=device, dtype=torch.int32),
        torch.tensor(cu_sc, device=device, dtype=torch.int32),
        stream_offset=0,
        stream_width=D,
    )
    torch.cuda.synchronize()
    assert torch.equal(out_sc_paged.view(torch.int16), out_sc_varlen.view(torch.int16)), (
        "Inkling-2 ragged burst paged ShortConv diverged from varlen"
    )


def _inkling2_unseen_shape_latency_guard() -> None:
    """Verify stateless Inkling-2 paged attention has no unseen-shape spike & B=96 V=200058 softcap logprobs match 0-ULP."""
    from invariant_kernel.kernels.common.logprob.sm100_selected import (
        INKLING2_LOGIT_SOFTCAP,
        INKLING2_VOCAB_SIZE,
        launch_sm100_selected_logprobs,
    )
    from invariant_kernel.kernels.inkling2.attention import inkling2_attention_forward_paged
    from invariant_kernel.kernels.inkling2.spec import D, REL_EXTENT, W_SWA

    device = torch.device("cuda")
    hq, hkv = 6, 1
    page_size = 64
    kv_len = 1153
    n_pages = (kv_len + page_size - 1) // page_size
    key_cache = torch.randn((n_pages, page_size, hkv, D), device=device, dtype=torch.bfloat16) * 0.2
    value_cache = torch.randn((n_pages, page_size, hkv, D), device=device, dtype=torch.bfloat16) * 0.2
    block_table = torch.arange(n_pages, device=device, dtype=torch.int32).unsqueeze(0)
    seqused_k = torch.tensor([kv_len], device=device, dtype=torch.int32)

    def _run_step(num_rows: int) -> float:
        q = torch.randn((num_rows, hq, D), device=device, dtype=torch.bfloat16) * 0.2
        rel = torch.randn((num_rows, hq, REL_EXTENT), device=device, dtype=torch.bfloat16) * 0.05
        sinks = torch.zeros((num_rows, hq), device=device, dtype=torch.bfloat16)
        gate = torch.randn((num_rows, hq, D), device=device, dtype=torch.bfloat16) * 0.2
        cu_q = torch.tensor([0, num_rows], device=device, dtype=torch.int32)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for is_local in (True, False):
            inkling2_attention_forward_paged(
                q,
                key_cache,
                value_cache,
                rel,
                sinks,
                block_table,
                seqused_k,
                gate,
                cu_seqlens_q=cu_q,
                max_seqlen_q=num_rows,
                is_local=is_local,
                window_size=W_SWA,
            )
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1000.0

    # Warm small and large query slabs.
    _run_step(64)
    _run_step(512)
    for unseen_rows in (97, 311, 777):
        ms = _run_step(unseen_rows)
        assert ms < 250.0, (
            f"Inkling-2 paged attention hit unseen-row latency spike ({ms:.1f} ms at rows={unseen_rows})"
        )

    # High-batch B=96 V=200058 fused FP32 softcap=30.0 0-ULP selected logprobs check.
    torch.manual_seed(200058)
    raw_logits = torch.randn((96, INKLING2_VOCAB_SIZE), device=device, dtype=torch.bfloat16)
    token_ids = torch.randint(0, INKLING2_VOCAB_SIZE, (96,), device=device, dtype=torch.int64)
    lp_b96 = torch.empty((96,), device=device, dtype=torch.float32)
    launch_sm100_selected_logprobs(
        raw_logits,
        token_ids,
        lp_b96,
        num_token_ids=1,
        max_contiguous_4=True,
        scalar_topk=True,
        softcap=INKLING2_LOGIT_SOFTCAP,
    )
    lp_b1 = torch.empty((1,), device=device, dtype=torch.float32)
    launch_sm100_selected_logprobs(
        raw_logits[95:96],
        token_ids[95:96],
        lp_b1,
        num_token_ids=1,
        max_contiguous_4=True,
        scalar_topk=True,
        softcap=INKLING2_LOGIT_SOFTCAP,
    )
    torch.cuda.synchronize()
    assert torch.equal(lp_b96[95:96].view(torch.int32), lp_b1.view(torch.int32)), (
        "Inkling-2 B=96 V=200058 softcap=30 selected logprobs diverged from B=1 single-row execution"
    )


def _deepseek_v41_ragged_and_mixed_check() -> None:
    """Verify DeepSeek-V4.1 SM100 Two-Level Indexer + CSA2 Sparse MQA match 0-ULP on ragged & mixed 4p+92d."""
    from invariant_kernel.kernels.deepseek_v41 import (
        DEEPSEEK_V41_FLASH_SPEC,
        dsv41_indexer_scores_and_topk_contiguous,
        dsv41_indexer_topk_paged,
        dsv41_indexer_write_k_cache,
        dsv41_mqa_write_kv_cache,
        dsv41_sparse_mqa_forward_contiguous,
        dsv41_sparse_mqa_forward_paged,
    )

    device = torch.device("cuda")
    dtype = torch.bfloat16
    page_size = 64
    h_idx = DEEPSEEK_V41_FLASH_SPEC.index_n_heads
    d_idx = DEEPSEEK_V41_FLASH_SPEC.index_head_dim
    h_mqa = DEEPSEEK_V41_FLASH_SPEC.num_attention_heads
    d_mqa = DEEPSEEK_V41_FLASH_SPEC.head_dim
    top_k = DEEPSEEK_V41_FLASH_SPEC.index_topk
    idx_scale = DEEPSEEK_V41_FLASH_SPEC.index_softmax_scale
    mqa_scale = DEEPSEEK_V41_FLASH_SPEC.softmax_scale
    cand_topk_blocks = 64
    cand_block_size = DEEPSEEK_V41_FLASH_SPEC.candidate_block_size
    gen = torch.Generator(device=device).manual_seed(4126)

    def _run_batch(q_lens: list[int], k_lens: list[int], check_rows: list[int], label: str) -> None:
        num_reqs = len(q_lens)
        total_q = sum(q_lens)
        total_k = sum(k_lens)
        max_pages = max((kl + page_size - 1) // page_size for kl in k_lens)
        total_pages = sum((kl + page_size - 1) // page_size for kl in k_lens)

        q_idx_l1 = (torch.randn((total_q, h_idx, d_idx), device=device, dtype=torch.float32, generator=gen) * 0.25).to(dtype)
        w_idx_l1 = torch.randn((total_q, h_idx), device=device, dtype=torch.float32, generator=gen) * 0.1
        q_idx_l2 = (torch.randn((total_q, h_idx, d_idx), device=device, dtype=torch.float32, generator=gen) * 0.25).to(dtype)
        w_idx_l2 = torch.randn((total_q, h_idx), device=device, dtype=torch.float32, generator=gen) * 0.1
        k_idx_flat = (torch.randn((total_k, d_idx), device=device, dtype=torch.float32, generator=gen) * 0.25).to(dtype)

        q_mqa = (torch.randn((total_q, h_mqa, d_mqa), device=device, dtype=torch.float32, generator=gen) * 0.2).to(dtype)
        kv_flat = (torch.randn((total_k, d_mqa), device=device, dtype=torch.float32, generator=gen) * 0.2).to(dtype)
        attn_sink = torch.randn((h_mqa,), device=device, dtype=torch.float32, generator=gen) * 0.1

        k_idx_cache = torch.zeros((total_pages, page_size, d_idx), device=device, dtype=dtype)
        kv_mqa_cache = torch.zeros((total_pages, page_size, d_mqa), device=device, dtype=dtype)
        block_table = torch.zeros((num_reqs, max_pages), device=device, dtype=torch.int32)
        perm = torch.randperm(total_pages, device=device, generator=gen)

        cu_q_list = [0]
        cu_k_list = [0]
        slot_list: list[int] = []
        qpos_list: list[int] = []
        p_cur = 0
        for r, (ql, kl) in enumerate(zip(q_lens, k_lens, strict=True)):
            cu_q_list.append(cu_q_list[-1] + ql)
            cu_k_list.append(cu_k_list[-1] + kl)
            n_pages = (kl + page_size - 1) // page_size
            for pi in range(n_pages):
                pid = int(perm[p_cur].item())
                p_cur += 1
                block_table[r, pi] = pid
                seg_len = min(page_size, kl - pi * page_size)
                for off in range(seg_len):
                    slot_list.append(pid * page_size + off)
            start_pos = kl - ql
            for off in range(ql):
                qpos_list.append(start_pos + off)

        slot_mapping = torch.tensor(slot_list, device=device, dtype=torch.int32)
        dsv41_indexer_write_k_cache(k_idx_flat, k_idx_cache, slot_mapping)
        dsv41_mqa_write_kv_cache(kv_flat, kv_mqa_cache, slot_mapping)

        cu_q = torch.tensor(cu_q_list, device=device, dtype=torch.int32)
        seq_lens = torch.tensor(k_lens, device=device, dtype=torch.int32)
        qpos = torch.tensor(qpos_list, device=device, dtype=torch.int32)

        # Level-1 candidate source + Top-512
        topk_l1_paged, cand_paged = dsv41_indexer_topk_paged(
            q_idx_l1,
            k_idx_cache,
            w_idx_l1,
            block_table,
            seq_lens,
            q_positions=qpos,
            top_k=top_k,
            sm_scale=idx_scale,
            compress_ratio=1,
            cu_seqlens_q=cu_q,
            is_candidate_source=True,
            candidate_topk_blocks=cand_topk_blocks,
            candidate_block_size=cand_block_size,
        )
        # Level-2 candidate-filtered Top-512
        topk_l2_paged, _ = dsv41_indexer_topk_paged(
            q_idx_l2,
            k_idx_cache,
            w_idx_l2,
            block_table,
            seq_lens,
            q_positions=qpos,
            top_k=top_k,
            sm_scale=idx_scale,
            compress_ratio=1,
            cu_seqlens_q=cu_q,
            candidate_blocks=cand_paged,
            candidate_block_size=cand_block_size,
        )
        # CSA2 Sparse MQA paged forward driven by Level-2 Top-512 indices
        out_paged = dsv41_sparse_mqa_forward_paged(
            q_mqa,
            kv_mqa_cache,
            block_table,
            seq_lens,
            attn_sink,
            topk_l2_paged,
            mqa_scale,
            query_start_loc=cu_q,
        )
        torch.cuda.synchronize()

        for r in check_rows:
            qs, qe = cu_q_list[r], cu_q_list[r + 1]
            ks, ke = cu_k_list[r], cu_k_list[r + 1]
            _, topk_l1_ref, cand_ref = dsv41_indexer_scores_and_topk_contiguous(
                q_idx_l1[qs:qe],
                k_idx_flat[ks:ke],
                w_idx_l1[qs:qe],
                top_k=top_k,
                sm_scale=idx_scale,
                compress_ratio=1,
                q_positions=qpos[qs:qe],
                return_scores=False,
                is_candidate_source=True,
                candidate_topk_blocks=cand_topk_blocks,
                candidate_block_size=cand_block_size,
            )
            _, topk_l2_ref, _ = dsv41_indexer_scores_and_topk_contiguous(
                q_idx_l2[qs:qe],
                k_idx_flat[ks:ke],
                w_idx_l2[qs:qe],
                top_k=top_k,
                sm_scale=idx_scale,
                compress_ratio=1,
                q_positions=qpos[qs:qe],
                return_scores=False,
                candidate_blocks=cand_ref,
                candidate_block_size=cand_block_size,
            )
            out_ref = dsv41_sparse_mqa_forward_contiguous(
                q_mqa[qs:qe],
                kv_flat[ks:ke],
                attn_sink,
                topk_l2_ref,
                mqa_scale,
            )
            torch.cuda.synchronize()
            assert torch.equal(topk_l1_paged[qs:qe], topk_l1_ref), (
                f"DeepSeek-V4.1 {label} row {r} paged Level-1 indexer diverged from contiguous"
            )
            assert torch.equal(topk_l2_paged[qs:qe], topk_l2_ref), (
                f"DeepSeek-V4.1 {label} row {r} paged Level-2 indexer diverged from contiguous"
            )
            assert torch.equal(
                out_paged[qs:qe].view(torch.int16), out_ref.view(torch.int16)
            ), f"DeepSeek-V4.1 {label} row {r} paged CSA2 Sparse MQA diverged from contiguous"

    # 1. Ragged burst (6 unseen uneven prompts)
    ragged_q = [37, 129, 255, 64, 193, 95]
    _run_batch(ragged_q, ragged_q, list(range(len(ragged_q))), "ragged burst")

    # 2. Mixed dynamic batch (4 prefills + 92 decodes, incl. KV > 512 exercising Radix Top-512 & L2 candidates)
    mix_q = [129, 65, 193, 97] + [1] * 92
    mix_k = [256, 192, 640, 160] + [
        1057 if i == 91 else (128 + (i % 4) * 160) for i in range(92)
    ]
    _run_batch(mix_q, mix_k, [0, 1, 2, 3, 4, 5, 6, 7, 95], "mixed 4p+92d")


def _deepseek_v41_unseen_shape_latency_guard() -> None:
    """Verify stateless DeepSeek-V4.1 Indexer + CSA2 MQA have no unseen-shape spike & B=96 V=129280 logprobs match 0-ULP."""
    from invariant_kernel.kernels.common.logprob.sm100_selected import (
        launch_sm100_selected_logprobs,
    )
    from invariant_kernel.kernels.deepseek_v41 import (
        DEEPSEEK_V41_FLASH_SPEC,
        dsv41_indexer_topk_paged,
        dsv41_sparse_mqa_forward_paged,
    )

    device = torch.device("cuda")
    page_size = 64
    kv_len = 1057
    n_pages = (kv_len + page_size - 1) // page_size
    k_idx_cache = torch.randn(
        (n_pages, page_size, DEEPSEEK_V41_FLASH_SPEC.index_head_dim),
        device=device,
        dtype=torch.bfloat16,
    ) * 0.2
    kv_mqa_cache = torch.randn(
        (n_pages, page_size, DEEPSEEK_V41_FLASH_SPEC.head_dim),
        device=device,
        dtype=torch.bfloat16,
    ) * 0.2
    attn_sink = torch.zeros(
        (DEEPSEEK_V41_FLASH_SPEC.num_attention_heads,), device=device, dtype=torch.float32
    )
    block_table = torch.arange(n_pages, device=device, dtype=torch.int32).unsqueeze(0)
    seq_lens = torch.tensor([kv_len], device=device, dtype=torch.int32)

    def _run_step(num_rows: int) -> float:
        q_idx = torch.randn(
            (num_rows, DEEPSEEK_V41_FLASH_SPEC.index_n_heads, DEEPSEEK_V41_FLASH_SPEC.index_head_dim),
            device=device,
            dtype=torch.bfloat16,
        ) * 0.2
        w_idx = torch.randn(
            (num_rows, DEEPSEEK_V41_FLASH_SPEC.index_n_heads), device=device, dtype=torch.float32
        ) * 0.1
        q_mqa = torch.randn(
            (num_rows, DEEPSEEK_V41_FLASH_SPEC.num_attention_heads, DEEPSEEK_V41_FLASH_SPEC.head_dim),
            device=device,
            dtype=torch.bfloat16,
        ) * 0.2
        cu_q = torch.tensor([0, num_rows], device=device, dtype=torch.int32)
        qpos = torch.arange(kv_len - num_rows, kv_len, device=device, dtype=torch.int32)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        topk, _ = dsv41_indexer_topk_paged(
            q_idx,
            k_idx_cache,
            w_idx,
            block_table,
            seq_lens,
            q_positions=qpos,
            top_k=DEEPSEEK_V41_FLASH_SPEC.index_topk,
            sm_scale=DEEPSEEK_V41_FLASH_SPEC.index_softmax_scale,
            compress_ratio=1,
            cu_seqlens_q=cu_q,
        )
        dsv41_sparse_mqa_forward_paged(
            q_mqa,
            kv_mqa_cache,
            block_table,
            seq_lens,
            attn_sink,
            topk,
            DEEPSEEK_V41_FLASH_SPEC.softmax_scale,
            query_start_loc=cu_q,
        )
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1000.0

    # Warm small and large query slabs
    _run_step(64)
    _run_step(512)
    for unseen_rows in (97, 311, 777):
        ms = _run_step(unseen_rows)
        assert ms < 250.0, (
            f"DeepSeek-V4.1 Indexer+CSA2-MQA hit unseen-row latency spike ({ms:.1f} ms at rows={unseen_rows})"
        )

    # High-batch B=96 V=129280 0-ULP selected logprobs batch-invariance check
    torch.manual_seed(129280)
    vocab_size = DEEPSEEK_V41_FLASH_SPEC.vocab_size
    logits = torch.randn((96, vocab_size), device=device, dtype=torch.bfloat16)
    token_ids = torch.randint(0, vocab_size, (96,), device=device, dtype=torch.int64)
    lp_b96 = torch.empty((96,), device=device, dtype=torch.float32)
    launch_sm100_selected_logprobs(
        logits, token_ids, lp_b96, num_token_ids=1, max_contiguous_4=True, scalar_topk=True
    )
    lp_b1 = torch.empty((1,), device=device, dtype=torch.float32)
    launch_sm100_selected_logprobs(
        logits[95:96], token_ids[95:96], lp_b1, num_token_ids=1, max_contiguous_4=True, scalar_topk=True
    )
    torch.cuda.synchronize()
    assert torch.equal(lp_b96[95:96].view(torch.int32), lp_b1.view(torch.int32)), (
        "DeepSeek-V4.1 B=96 V=129280 selected logprobs diverged from B=1 single-row execution"
    )


DYNAMIC_BATCHING_MODEL_SPECS: tuple[DynamicBatchingModelSpec, ...] = (
    DynamicBatchingModelSpec(
        name="qwen35",
        backend_files=(
            "integrations/vllm/backends/qwen35.py",
            "integrations/vllm/backends/qwen35_fa4.py",
        ),
        forbid_shape_plan_cache=True,
        run_ragged_and_mixed=_qwen35_ragged_and_mixed_check,
        run_unseen_shape_latency_guard=_qwen35_unseen_shape_latency_guard,
    ),
    DynamicBatchingModelSpec(
        name="gemma4",
        backend_files=(
            "integrations/vllm/backends/gemma4_fa4.py",
            "integrations/vllm/backends/gemma4_swa_fused.py",
        ),
        forbid_shape_plan_cache=True,
        run_ragged_and_mixed=_gemma4_ragged_and_mixed_check,
        run_unseen_shape_latency_guard=_gemma4_unseen_shape_latency_guard,
    ),
    DynamicBatchingModelSpec(
        name="qwen38",
        backend_files=(
            "integrations/vllm/qwen3_8/qsa.py",
            "integrations/vllm/qwen3_8/qsa_selection.py",
            "integrations/vllm/qwen3_8/prefix_cache.py",
        ),
        forbid_shape_plan_cache=True,
        run_ragged_and_mixed=_qwen38_ragged_and_mixed_check,
        run_unseen_shape_latency_guard=_qwen38_unseen_shape_latency_guard,
    ),
    DynamicBatchingModelSpec(
        name="qwen4_35b",
        backend_files=(
            "integrations/vllm/qwen3_8/qsa.py",
            "integrations/vllm/qwen3_8/gdn.py",
            "integrations/vllm/qwen3_8/moe_complete.py",
            "integrations/vllm/qwen3_8/gr.py",
            "integrations/vllm/qwen3_8/ple.py",
        ),
        forbid_shape_plan_cache=True,
        run_ragged_and_mixed=_qwen4_35b_ragged_and_mixed_check,
        run_unseen_shape_latency_guard=_qwen4_35b_unseen_shape_latency_guard,
    ),
    DynamicBatchingModelSpec(
        name="glm5",
        backend_files=("integrations/vllm/glm5/attention.py",),
        forbid_shape_plan_cache=True,
        run_ragged_and_mixed=_glm5_ragged_and_mixed_check,
        run_unseen_shape_latency_guard=_glm5_unseen_shape_latency_guard,
    ),
    DynamicBatchingModelSpec(
        name="inkling2",
        backend_files=("integrations/vllm/inkling2/attention.py",),
        forbid_shape_plan_cache=True,
        run_ragged_and_mixed=_inkling2_ragged_and_mixed_check,
        run_unseen_shape_latency_guard=_inkling2_unseen_shape_latency_guard,
    ),
    DynamicBatchingModelSpec(
        name="deepseek_v41",
        backend_files=(
            "kernels/deepseek_v41/sparse_mqa.py",
            "kernels/deepseek_v41/indexer.py",
            *(
                ("integrations/vllm/deepseek_v41/attention.py",)
                if (SRC_ROOT / "integrations/vllm/deepseek_v41/attention.py").is_file()
                else ()
            ),
        ),
        forbid_shape_plan_cache=True,
        run_ragged_and_mixed=_deepseek_v41_ragged_and_mixed_check,
        run_unseen_shape_latency_guard=_deepseek_v41_unseen_shape_latency_guard,
    ),
)


@pytest.mark.parametrize(
    "spec", DYNAMIC_BATCHING_MODEL_SPECS, ids=[s.name for s in DYNAMIC_BATCHING_MODEL_SPECS]
)
def test_dynamic_batching_registry_structure(spec: DynamicBatchingModelSpec) -> None:
    """CPU structural guard: registered backend files exist and enforce stateless plan contracts."""
    for rel in spec.backend_files:
        path = SRC_ROOT / rel
        assert path.is_file(), f"{spec.name}: registered backend file missing: {rel}"
        if spec.forbid_shape_plan_cache:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute) and node.attr in {"_plans", "plans"}:
                    pytest.fail(
                        f"{spec.name}: forbidden shape-keyed '{node.attr}' cache found in {rel}:{node.lineno}"
                    )


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.parametrize(
    "spec", DYNAMIC_BATCHING_MODEL_SPECS, ids=[s.name for s in DYNAMIC_BATCHING_MODEL_SPECS]
)
def test_dynamic_batching_ragged_and_mixed_zero_ulp(spec: DynamicBatchingModelSpec) -> None:
    if spec.run_ragged_and_mixed is None:
        return
    require_sm100(SKIP_REASON_SM100, allow_newer=True)
    spec.run_ragged_and_mixed()


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.parametrize(
    "spec", DYNAMIC_BATCHING_MODEL_SPECS, ids=[s.name for s in DYNAMIC_BATCHING_MODEL_SPECS]
)
def test_dynamic_batching_unseen_shapes_no_latency_spike(
    spec: DynamicBatchingModelSpec,
) -> None:
    if spec.run_unseen_shape_latency_guard is None:
        return
    require_sm100(SKIP_REASON_SM100, allow_newer=True)
    spec.run_unseen_shape_latency_guard()
