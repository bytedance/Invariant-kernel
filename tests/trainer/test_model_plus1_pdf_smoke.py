# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""Tiny/fake-config model-level N=1025 (non-128-multiple) P-D-F 0-ULP & SM100 backward smoke."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch

_HAS_SM100 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 0)
_REQUIRE_SM100 = pytest.mark.skipif(not _HAS_SM100, reason="SM100/B200 CUDA required")

_SEQ_LEN = 1025  # 8 * 128 + 1 == 16 * 64 + 1 == 2 * 512 + 1 (non-128-multiple +1 tail)
assert _SEQ_LEN % 128 == 1


def _alloc_scrambled_kv_cache(
    num_tokens: int,
    page_size: int,
    num_kv_heads: int,
    head_dim: int,
    *,
    device: torch.device,
    seed: int,
    nan_k_tail: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Allocate a scrambled physical KV cache with NaN/sentinel tail poison."""
    pages_needed = (num_tokens + page_size - 1) // page_size
    phys_cap = pages_needed * page_size
    total_pages = pages_needed + 3
    cpu_gen = torch.Generator(device="cpu").manual_seed(seed)
    perm = torch.randperm(total_pages, generator=cpu_gen, dtype=torch.int32)
    block_table = perm[:pages_needed].view(1, pages_needed).contiguous().to(device)
    fill_k = float("nan") if nan_k_tail else 777.0
    k_cache = torch.full(
        (total_pages, page_size, num_kv_heads, head_dim),
        fill_k,
        device=device,
        dtype=torch.bfloat16,
    )
    v_cache = torch.full_like(k_cache, float("nan") if nan_k_tail else -777.0)
    # Active pages get finite sentinel V tails so masked 0.0 * V never creates 0*NaN in UMMA.
    v_cache[block_table[0].long()] = 1234.5
    return k_cache, v_cache, block_table, phys_cap


def _scatter_kv_range(
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_table_row: torch.Tensor,
    k_seq: torch.Tensor,
    v_seq: torch.Tensor,
    start_pos: int,
    end_pos: int,
    page_size: int,
) -> None:
    """Vectorized scatter of ``k_seq[start_pos:end_pos]`` into scrambled KV pages."""
    pos = torch.arange(start_pos, end_pos, device=k_cache.device, dtype=torch.int64)
    pages = block_table_row[pos // page_size].to(torch.int64)
    offs = pos % page_size
    k_cache[pages, offs] = k_seq[start_pos:end_pos]
    v_cache[pages, offs] = v_seq[start_pos:end_pos]


def gdn_causal_wy_prefill_and_decode_step(
    y_all: torch.Tensor,
    a_all: torch.Tensor,
    b_all: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    *,
    num_k_heads: int,
    num_v_heads: int,
    prefill_len: int = 989,
    chunk_size: int = 64,
    return_full: bool = False,
) -> torch.Tensor:
    """Execute SM100 Causal-WY (docs/implementation/gdn.md) prefill -> paged decode across C=64 boundary +1 tail.

    Prefills ``[0:prefill_len]`` via ``causal_wy_prefill_varlen`` into non-trivial paged
    ``e_pool[2]`` and open-tail slot ``1`` (default ``prefill_len = 989 = 15*64 + 29``),
    then steps ``t = prefill_len .. T-1`` via ``causal_wy_decode_step`` (covering the
    ``j == 63`` inline boundary commit at ``t = 1023`` and the ``j == 0`` ``+1`` tail step
    at ``t = 1024``). Returns ``[T, num_v_heads, 128]`` when ``return_full=True`` or the
    final 2 decode steps ``[2, num_v_heads, 128]`` otherwise.
    """
    from invariant_kernel.kernels.gdn import (
        causal_wy_decode as cwy_dec,
        causal_wy_prefill as cwy_pre,
    )

    if chunk_size != 64:
        raise ValueError(f"SM100 Causal-WY requires chunk_size=64, got {chunk_size}")
    seq_len = int(y_all.shape[0])
    if not 0 < prefill_len < seq_len:
        raise ValueError(f"prefill_len must be in (0, {seq_len}), got {prefill_len}")

    device = y_all.device
    head_dim = 128
    # Non-trivial page index 2 in a 4-page pool + tail slot 1 exercises distinct
    # state_rows vs tail_rows addressing just like vLLM V2 native Mamba pages.
    e_pool = torch.zeros(
        (4, num_v_heads, head_dim, head_dim), dtype=torch.float32, device=device
    )
    state = cwy_dec.CausalWyDecodeState.allocate(
        2, Hk=num_k_heads, Hv=num_v_heads, device=device, e_pool=e_pool
    )
    tail_rows = torch.tensor([1], dtype=torch.int64, device=device)
    state_rows_i64 = torch.tensor([2], dtype=torch.int64, device=device)
    state_rows_i32 = state_rows_i64.to(torch.int32)
    cu_pre = torch.tensor([0, prefill_len], dtype=torch.int32, device=device)

    out_pre, _ = cwy_pre.causal_wy_prefill_varlen(
        a=a_all[:prefill_len],
        b=b_all[:prefill_len],
        A_log=A_log,
        dt_bias=dt_bias,
        cu_seqlens=cu_pre,
        Hk=num_k_heads,
        Hv=num_v_heads,
        y=y_all[:prefill_len],
        lens_host=[prefill_len],
        out_E=e_pool,
        state_rows=state_rows_i64,
        tail_rows=tail_rows,
        tail_state=state,
    )
    assert state.pos is not None
    state.pos[1] = prefill_len

    decode_outs = [
        cwy_dec.causal_wy_decode_step(
            y_all[t : t + 1],
            a_all[t : t + 1],
            b_all[t : t + 1],
            A_log,
            dt_bias,
            state=state,
            e_pool=e_pool,
            tail_rows=tail_rows,
            state_rows=state_rows_i32,
            pos_table=state.pos,
            advance_pos=True,
        )
        for t in range(prefill_len, seq_len)
    ]
    decoded = torch.cat(decode_outs, dim=0)
    if return_full:
        return torch.cat([out_pre, decoded], dim=0)
    return decoded[-2:]


# ===========================================================================
# 1. Gemma 4 (N=1025): RMSNorm + RoPE + SWA/FA4 P-D-F 0-ULP + SM100 Backward
# ===========================================================================


@pytest.mark.gpu
@pytest.mark.sm100
@_REQUIRE_SM100
def test_gemma4_n1025_pdf_0ulp_and_sm100_backward(monkeypatch) -> None:
    """Gemma 4 tiny 2-layer (SWA + Global FA4) N=1025 P-D-F 0-ULP & SM100 training backward."""
    from invariant_kernel.kernels.gemma4.attention_config import GEMMA4_FULL_ATTENTION_REGION_SIZE
    from invariant_kernel.integrations.transformers.gemma4 import (
        cute_swa_backward,
        fused_swa,
        invariant_attention,
    )
    from invariant_kernel.kernels.gemma4.attention import (
        bwd_sm100,
        training_attention,
    )
    from invariant_kernel.kernels.gemma4.attention.fa4.runtime import Attention, Config
    from invariant_kernel.kernels.gemma4.head.selected import (
        selected_backward,
        selected_forward,
    )
    from invariant_kernel.kernels.gemma4.linear import (
        gemma4_26b_a4b_deepgemm_linear_forward,
    )
    from invariant_kernel.kernels.gemma4.rms_norm import (
        gemma4_26b_a4b_rms_norm_forward,
        gemma4_rms_norm_backward,
    )
    from invariant_kernel.kernels.gemma4.rope.direct import gemma4_rope_direct
    from invariant_kernel.kernels.gemma4.swa import backward_cute
    from invariant_kernel.kernels.gemma4.swa.paged_fused import (
        gemma4_swa_paged_fused_forward,
    )

    # Isolate process-wide Gemma 4 attention hooks to this test.
    monkeypatch.setattr(
        invariant_attention,
        "_load_shared_attention_api",
        fused_swa._original_shared_attention_api,
    )
    monkeypatch.setattr(
        invariant_attention._InvariantFrontierAttention,
        "forward",
        staticmethod(cute_swa_backward._original_forward),
    )
    monkeypatch.setattr(
        invariant_attention._InvariantFrontierAttention,
        "backward",
        staticmethod(cute_swa_backward._original_backward),
    )
    fused_swa.install_gemma4_fused_swa()
    cute_swa_backward.install_gemma4_cute_swa_backward()

    # Spy SM100 backward kernels and forbid slow Triton fallbacks.
    orig_d512_bwd = bwd_sm100.gemma4_d512_backward_sm100
    orig_swa_bwd = backward_cute.gemma4_swa_backward_cute
    d512_bwd_calls = 0
    swa_bwd_calls = 0

    def _spy_d512_bwd(*args: Any, **kwargs: Any):
        nonlocal d512_bwd_calls
        d512_bwd_calls += 1
        return orig_d512_bwd(*args, **kwargs)

    def _spy_swa_bwd(*args: Any, **kwargs: Any):
        nonlocal swa_bwd_calls
        swa_bwd_calls += 1
        return orig_swa_bwd(*args, **kwargs)

    class _ForbiddenTritonKernel:
        def __getitem__(self, _grid: Any):
            raise AssertionError("Gemma 4 global FA4 backward fell back to Triton at N=1025")

    orig_frontier_bwd = cute_swa_backward._original_backward

    def _forbid_swa_triton_bwd(ctx: Any, grad_output: torch.Tensor):
        if getattr(ctx, "slide_size", 0) > 0:
            raise AssertionError("Gemma 4 SWA backward fell back to Triton at N=1025")
        return orig_frontier_bwd(ctx, grad_output)

    monkeypatch.setattr(bwd_sm100, "gemma4_d512_backward_sm100", _spy_d512_bwd)
    monkeypatch.setattr(training_attention, "_flash_attn_gqa_bwd_dq_kernel", _ForbiddenTritonKernel())
    monkeypatch.setattr(training_attention, "_flash_attn_gqa_bwd_dkv_packed_kernel", _ForbiddenTritonKernel())
    monkeypatch.setattr(backward_cute, "gemma4_swa_backward_cute", _spy_swa_bwd)
    monkeypatch.setattr(cute_swa_backward, "_original_backward", _forbid_swa_triton_bwd)

    class _Gemma4RmsNormOp(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, x: torch.Tensor, w: torch.Tensor | None) -> torch.Tensor:
            y = gemma4_26b_a4b_rms_norm_forward(x, w, eps=1e-6)
            ctx.save_for_backward(x, *(w,) if w is not None else ())
            ctx.has_weight = w is not None
            return y

        @staticmethod
        def backward(ctx: Any, dy: torch.Tensor):
            saved = ctx.saved_tensors
            x = saved[0]
            w = saved[1] if ctx.has_weight else None
            dx, dw = gemma4_rms_norm_backward(
                x, dy.contiguous(), w, 1e-6,
                needs_input_grad=ctx.needs_input_grad[0],
                needs_weight_grad=bool(ctx.has_weight and ctx.needs_input_grad[1]),
            )
            return dx, dw

    class _Gemma4LinearOp(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            x2 = x.reshape(-1, x.shape[-1]).contiguous()
            y2 = gemma4_26b_a4b_deepgemm_linear_forward(x2, w)
            ctx.save_for_backward(x2, w)
            ctx.in_shape = x.shape
            return y2.view(*x.shape[:-1], w.shape[0])

        @staticmethod
        def backward(ctx: Any, dy: torch.Tensor):
            x2, w = ctx.saved_tensors
            dy2 = dy.reshape(-1, dy.shape[-1]).contiguous()
            dx = torch.mm(dy2, w).view(ctx.in_shape) if ctx.needs_input_grad[0] else None
            dw = torch.mm(dy2.t(), x2) if ctx.needs_input_grad[1] else None
            return dx, dw

    class _Gemma4SelectedHeadOp(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx: Any, logits: torch.Tensor, labels: torch.Tensor, temps: torch.Tensor
        ) -> torch.Tensor:
            capped = logits.detach().clone()
            selected, state = selected_forward(
                capped, labels, temps, softcap=30.0, inplace=True, need_state=True,
            )
            ctx.save_for_backward(logits.detach(), capped, labels, temps, state)
            return selected

        @staticmethod
        def backward(ctx: Any, grad_selected: torch.Tensor):
            raw_logits, capped, labels, temps, state = ctx.saved_tensors
            d_capped = selected_backward(capped, labels, temps, state, grad_selected)
            t = torch.tanh(raw_logits.float() / 30.0)
            d_raw = (d_capped.float() * (1.0 - t * t)).to(raw_logits.dtype)
            return d_raw, None, None

    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(4041025)
    H = 2816
    V = 262144

    def _w(out_f: int, in_f: int, scale: float = 0.02) -> torch.Tensor:
        return (torch.randn((out_f, in_f), device=device, generator=gen, dtype=torch.float32) * scale).bfloat16().requires_grad_(True)

    def _nw(dim: int) -> torch.Tensor:
        return torch.empty((dim,), device=device, dtype=torch.float32).uniform_(0.85, 1.15, generator=gen).bfloat16().requires_grad_(True)

    # Tiny 2-layer Gemma 4 weights: Layer 0 = SWA (D=256), Layer 1 = Global FA4 (D=512, K=V), Head = 262144.
    w_in0, w_post0 = _nw(H), _nw(H)
    w_q0, w_k0, w_v0, w_o0 = _w(4096, H), _w(2048, H), _w(2048, H), _w(H, 4096)
    w_qn0, w_kn0 = _nw(256), _nw(256)

    w_in1, w_post1 = _nw(H), _nw(H)
    w_q1, w_kv1, w_o1 = _w(8192, H), _w(1024, H), _w(H, 8192)
    w_qn1, w_kn1 = _nw(512), _nw(512)

    w_final_norm = _nw(H)
    w_head = _w(V, H, scale=0.015)

    x0 = (torch.randn((1, _SEQ_LEN, H), device=device, generator=gen, dtype=torch.float32) * 0.25).bfloat16().requires_grad_(True)
    theta_swa = torch.randn((1, _SEQ_LEN, 128), device=device, generator=gen, dtype=torch.float32)
    cos_swa = torch.cos(theta_swa).repeat(1, 1, 2).bfloat16()
    sin_swa = torch.sin(theta_swa).repeat(1, 1, 2).bfloat16()
    theta_full = torch.randn((1, _SEQ_LEN, 256), device=device, generator=gen, dtype=torch.float32)
    cos_full = torch.cos(theta_full).repeat(1, 1, 2).bfloat16()
    sin_full = torch.sin(theta_full).repeat(1, 1, 2).bfloat16()
    labels = torch.randint(16, 200000, (_SEQ_LEN,), device=device, generator=gen, dtype=torch.int64)
    temps = torch.full((_SEQ_LEN,), 0.85, device=device, dtype=torch.float32)
    causal_mod = SimpleNamespace(is_causal=True)

    def _swa_qkv(h_tok: torch.Tensor, cos_s: torch.Tensor, sin_s: torch.Tensor):
        n0 = _Gemma4RmsNormOp.apply(h_tok, w_in0)
        q = _Gemma4LinearOp.apply(n0, w_q0).view(1, -1, 16, 256)
        k = _Gemma4LinearOp.apply(n0, w_k0).view(1, -1, 8, 256)
        v = _Gemma4LinearOp.apply(n0, w_v0).view(1, -1, 8, 256)
        q = gemma4_rope_direct(_Gemma4RmsNormOp.apply(q, w_qn0), cos_s, sin_s)
        k = gemma4_rope_direct(_Gemma4RmsNormOp.apply(k, w_kn0), cos_s, sin_s)
        v = _Gemma4RmsNormOp.apply(v, None)
        return q, k, v

    def _full_qkv(h_tok: torch.Tensor, cos_f: torch.Tensor, sin_f: torch.Tensor):
        n1 = _Gemma4RmsNormOp.apply(h_tok, w_in1)
        q = _Gemma4LinearOp.apply(n1, w_q1).view(1, -1, 16, 512)
        raw_kv = _Gemma4LinearOp.apply(n1, w_kv1).view(1, -1, 2, 512)
        q = gemma4_rope_direct(_Gemma4RmsNormOp.apply(q, w_qn1), cos_f, sin_f)
        k = gemma4_rope_direct(_Gemma4RmsNormOp.apply(raw_kv, w_kn1), cos_f, sin_f)
        v = _Gemma4RmsNormOp.apply(raw_kv, None)
        return q, k, v

    # --- 1. Rollout P (paged prefill on N=1025) & D (step-by-step paged decode @ 1023, 1024) ---
    with torch.no_grad():
        q0_p, k0_p, v0_p = _swa_qkv(x0.detach(), cos_swa, sin_swa)
        kc_swa, vc_swa, bt_swa, _ = _alloc_scrambled_kv_cache(
            _SEQ_LEN, 16, 8, 256, device=device, seed=4101, nan_k_tail=False,
        )
        _scatter_kv_range(kc_swa, vc_swa, bt_swa[0], k0_p[0], v0_p[0], 0, _SEQ_LEN, 16)
        q_start_p = torch.tensor([0, _SEQ_LEN], dtype=torch.int32, device=device)
        seq_len_p = torch.tensor([_SEQ_LEN], dtype=torch.int32, device=device)
        attn0_p, _, _ = gemma4_swa_paged_fused_forward(
            q0_p[0].contiguous(), kc_swa, vc_swa,
            query_start_loc=q_start_p, seq_lens=seq_len_p, block_table=bt_swa,
            max_query_len=_SEQ_LEN, max_seq_len=_SEQ_LEN, scale=1.0,
        )
        h1_p = x0.detach() + _Gemma4RmsNormOp.apply(
            _Gemma4LinearOp.apply(attn0_p.view(1, _SEQ_LEN, 4096), w_o0), w_post0,
        )

        q1_p, k1_p, v1_p = _full_qkv(h1_p, cos_full, sin_full)
        kc_full, vc_full, bt_full, cap_full = _alloc_scrambled_kv_cache(
            _SEQ_LEN, 32, 2, 512, device=device, seed=4102, nan_k_tail=True,
        )
        _scatter_kv_range(kc_full, vc_full, bt_full[0], k1_p[0], v1_p[0], 0, _SEQ_LEN, 32)
        plan1_p = Attention(
            q1_p, kc_full, vc_full,
            config=Config(region_size=GEMMA4_FULL_ATTENTION_REGION_SIZE),
            page_table=bt_full, seqused_q=seq_len_p, seqused_k=seq_len_p,
            kv_capacity=cap_full, route="virtual",
        )
        assert plan1_p.workspace_bytes == 0
        attn1_p, _ = plan1_p.run()
        h2_p = h1_p + _Gemma4RmsNormOp.apply(
            _Gemma4LinearOp.apply(attn1_p.view(1, _SEQ_LEN, 8192), w_o1), w_post1,
        )
        hn_p = _Gemma4RmsNormOp.apply(h2_p, w_final_norm)
        logits_p_all = _Gemma4LinearOp.apply(hn_p[0], w_head)
        logits_p_tail = logits_p_all[-2:].clone()
        lp_p, _ = selected_forward(
            logits_p_all, labels, temps, softcap=30.0, inplace=True, need_state=False,
        )
        del logits_p_all

        # Step-by-step paged decode D across t = 1023 (window=1024 boundary) and t = 1024 (N=1025 +1 tail).
        kc_swa_d, vc_swa_d, bt_swa_d, _ = _alloc_scrambled_kv_cache(
            _SEQ_LEN, 16, 8, 256, device=device, seed=4201, nan_k_tail=False,
        )
        _scatter_kv_range(kc_swa_d, vc_swa_d, bt_swa_d[0], k0_p[0], v0_p[0], 0, _SEQ_LEN - 2, 16)
        kc_full_d, vc_full_d, bt_full_d, cap_full_d = _alloc_scrambled_kv_cache(
            _SEQ_LEN, 32, 2, 512, device=device, seed=4202, nan_k_tail=True,
        )
        _scatter_kv_range(kc_full_d, vc_full_d, bt_full_d[0], k1_p[0], v1_p[0], 0, _SEQ_LEN - 2, 32)
        q_start_d = torch.tensor([0, 1], dtype=torch.int32, device=device)

        logits_d_steps: list[torch.Tensor] = []
        lp_d_steps: list[torch.Tensor] = []
        for t in (_SEQ_LEN - 2, _SEQ_LEN - 1):
            cur_len = t + 1
            seq_len_d = torch.tensor([cur_len], dtype=torch.int32, device=device)
            x_step = x0.detach()[:, t : t + 1]
            q0_s, k0_s, v0_s = _swa_qkv(x_step, cos_swa[:, t : t + 1], sin_swa[:, t : t + 1])
            _scatter_kv_range(kc_swa_d, vc_swa_d, bt_swa_d[0], k0_s.expand(1, _SEQ_LEN, 8, 256)[0], v0_s.expand(1, _SEQ_LEN, 8, 256)[0], t, cur_len, 16)
            attn0_d, _, _ = gemma4_swa_paged_fused_forward(
                q0_s[0].contiguous(), kc_swa_d, vc_swa_d,
                query_start_loc=q_start_d, seq_lens=seq_len_d, block_table=bt_swa_d,
                max_query_len=1, max_seq_len=cur_len, scale=1.0,
            )
            h1_s = x_step + _Gemma4RmsNormOp.apply(
                _Gemma4LinearOp.apply(attn0_d.view(1, 1, 4096), w_o0), w_post0,
            )

            q1_s, k1_s, v1_s = _full_qkv(h1_s, cos_full[:, t : t + 1], sin_full[:, t : t + 1])
            _scatter_kv_range(kc_full_d, vc_full_d, bt_full_d[0], k1_s.expand(1, _SEQ_LEN, 2, 512)[0], v1_s.expand(1, _SEQ_LEN, 2, 512)[0], t, cur_len, 32)
            plan1_d = Attention(
                q1_s, kc_full_d, vc_full_d,
                config=Config(region_size=GEMMA4_FULL_ATTENTION_REGION_SIZE),
                page_table=bt_full_d, seqused_q=q_start_d[1:], seqused_k=seq_len_d,
                kv_capacity=cap_full_d,
            )
            assert plan1_d._sm100_decode is True
            attn1_d, _ = plan1_d.run()
            h2_s = h1_s + _Gemma4RmsNormOp.apply(
                _Gemma4LinearOp.apply(attn1_d.view(1, 1, 8192), w_o1), w_post1,
            )
            hn_s = _Gemma4RmsNormOp.apply(h2_s, w_final_norm)
            logits_s = _Gemma4LinearOp.apply(hn_s[0], w_head)
            logits_d_steps.append(logits_s.clone())
            lp_s, _ = selected_forward(
                logits_s.clone(), labels[t : t + 1], temps[t : t + 1],
                softcap=30.0, inplace=True, need_state=False,
            )
            lp_d_steps.append(lp_s)

        logits_d_tail = torch.cat(logits_d_steps, dim=0)
        lp_d_tail = torch.cat(lp_d_steps, dim=0)

    # --- 2. Training F (gemma4_invariant_frontier_attention + backward on N=1025) ---
    q0_f, k0_f, v0_f = _swa_qkv(x0, cos_swa, sin_swa)
    attn0_f, _ = invariant_attention.gemma4_invariant_frontier_attention(
        causal_mod,
        q0_f.permute(0, 2, 1, 3), k0_f.permute(0, 2, 1, 3), v0_f.permute(0, 2, 1, 3),
        None, scaling=1.0, sliding_window=1024,
    )
    h1_f = x0 + _Gemma4RmsNormOp.apply(
        _Gemma4LinearOp.apply(attn0_f.reshape(1, _SEQ_LEN, 4096), w_o0), w_post0,
    )

    q1_f, k1_f, v1_f = _full_qkv(h1_f, cos_full, sin_full)
    attn1_f, _ = invariant_attention.gemma4_invariant_frontier_attention(
        causal_mod,
        q1_f.permute(0, 2, 1, 3), k1_f.permute(0, 2, 1, 3), v1_f.permute(0, 2, 1, 3),
        None, scaling=1.0, sliding_window=0,
    )
    h2_f = h1_f + _Gemma4RmsNormOp.apply(
        _Gemma4LinearOp.apply(attn1_f.reshape(1, _SEQ_LEN, 8192), w_o1), w_post1,
    )
    hn_f = _Gemma4RmsNormOp.apply(h2_f, w_final_norm)
    logits_f = _Gemma4LinearOp.apply(hn_f[0], w_head)
    logits_f_tail = logits_f[-2:].detach().clone()
    lp_f = _Gemma4SelectedHeadOp.apply(logits_f, labels, temps)

    loss_weights = torch.linspace(-0.5, 0.5, _SEQ_LEN, device=device, dtype=torch.float32)
    (lp_f * loss_weights).sum().backward()
    torch.cuda.synchronize()

    # Exact 0-ULP P-D-F assertions on N=1025!
    assert torch.equal(logits_p_tail, logits_d_tail)
    assert torch.equal(logits_f_tail, logits_d_tail)
    assert torch.equal(logits_p_tail[-1:], logits_d_tail[-1:])
    assert torch.equal(lp_p, lp_f.detach())
    assert torch.equal(lp_p[-2:], lp_d_tail)
    assert torch.equal(lp_f.detach()[-1:], lp_d_tail[-1:])

    # SM100 training backward path & finiteness assertions!
    assert swa_bwd_calls == 1
    assert d512_bwd_calls == 1
    checked_tensors = (
        x0, w_in0, w_q0, w_k0, w_v0, w_qn0, w_kn0, w_o0, w_post0,
        w_in1, w_q1, w_kv1, w_qn1, w_kn1, w_o1, w_post1, w_final_norm, w_head,
    )
    for idx, t in enumerate(checked_tensors):
        assert t.grad is not None, f"missing Gemma 4 grad at index {idx}"
        assert torch.isfinite(t.grad).all(), f"non-finite Gemma 4 grad at index {idx}"
    del logits_f
    torch.cuda.empty_cache()


# ===========================================================================
# 2. Qwen3.5 (N=1025): RMSNorm + Linear + GDN/FA4 + MoE + Selected Logprob
# ===========================================================================


@pytest.mark.gpu
@pytest.mark.sm100
@_REQUIRE_SM100
def test_qwen35_n1025_pdf_0ulp_and_sm100_backward(monkeypatch) -> None:
    """Qwen3.5 tiny 2-layer (GDN+MoE + FA4+MoE) N=1025 P-D-F 0-ULP & SM100 backward."""
    from invariant_kernel.integrations.transformers.qwen3_5.attention_backward import (
        gated_attention_vjp,
    )
    from invariant_kernel.integrations.transformers.qwen3_5.invariant_logprob import (
        _InvariantSelectedLogprobs,
    )
    from invariant_kernel.kernels.common.cute_aot_cache import (
        load_or_compile_cute_aot,
    )
    from invariant_kernel.kernels.common.moe.routing import ordered_topk
    from invariant_kernel.kernels.common.moe.sm100_swiglu import (
        sm100_swiglu_moe_forward,
        sm100_swiglu_moe_forward_with_state,
    )
    from invariant_kernel.kernels.common.moe.sm100_swiglu_backward import (
        sm100_swiglu_moe_backward_from_state,
    )
    from invariant_kernel.kernels.common.rms_norm import sm100_rms_norm_backward
    from invariant_kernel.kernels.gdn import (
        causal_wy_decode,
        causal_wy_prefill,
        chunk_synced,
        cute_prefill,
        fla_backward,
        ops as gdn_ops,
        sm100_backward,
    )
    from invariant_kernel.kernels.qwen35.fa4 import decode as fa4_decode_mod
    from invariant_kernel.kernels.qwen35.fa4.runtime import Attention, Config
    from invariant_kernel.kernels.qwen35.linear import (
        qwen35_bf16_linear_forward,
        qwen35_router_linear_forward,
    )
    from invariant_kernel.kernels.qwen35.log_softmax import qwen35_selected_logprobs
    from invariant_kernel.kernels.qwen35.norm_rope import (
        qwen35_gdn_gated_rms_norm_forward,
        qwen35_text_rope_forward,
        qwen35_zero_centered_rms_norm_forward,
    )
    from invariant_kernel.kernels.qwen35.rope_backward import qwen35_text_rope_vjp

    # Spy SM100 Causal-WY GDN forward/decode & CuTe backward and forbid legacy CPR/FLA fallbacks.
    orig_cwy_prefill = causal_wy_prefill.causal_wy_prefill_fwd
    orig_cwy_decode = causal_wy_decode.causal_wy_decode_step
    orig_sm100_vjp = sm100_backward.sm100_gdn_native_core_vjp
    gdn_fwd_calls = 0
    gdn_dec_calls = 0
    gdn_bwd_calls = 0

    def _spy_cwy_prefill(*args: Any, **kwargs: Any):
        nonlocal gdn_fwd_calls
        gdn_fwd_calls += 1
        return orig_cwy_prefill(*args, **kwargs)

    def _spy_cwy_decode(*args: Any, **kwargs: Any):
        nonlocal gdn_dec_calls
        gdn_dec_calls += 1
        return orig_cwy_decode(*args, **kwargs)

    def _spy_sm100_vjp(*args: Any, **kwargs: Any):
        nonlocal gdn_bwd_calls
        gdn_bwd_calls += 1
        return orig_sm100_vjp(*args, **kwargs)

    def _forbid_cpr_gdn(*_args: Any, **_kwargs: Any):
        raise AssertionError("Qwen3.5 GDN prefill fell back to legacy CPR kernel at N=1025")

    def _forbid_ext_fla(*_args: Any, **_kwargs: Any):
        raise AssertionError("Qwen3.5 GDN backward fell back to external FLA at N=1025")

    def _forbid_warp_decode(*_args: Any, **_kwargs: Any):
        raise AssertionError("Qwen3.5 FA4 unexpectedly fell back to WarpDecode at N=1025")

    monkeypatch.setattr(causal_wy_prefill, "causal_wy_prefill_fwd", _spy_cwy_prefill)
    monkeypatch.setattr(causal_wy_decode, "causal_wy_decode_step", _spy_cwy_decode)
    monkeypatch.setattr(cute_prefill, "cute_prefill_bf16_state", _forbid_cpr_gdn)
    monkeypatch.setattr(gdn_ops, "gdn_native_core_kernel", _forbid_cpr_gdn)
    monkeypatch.setattr(sm100_backward, "sm100_gdn_native_core_vjp", _spy_sm100_vjp)
    monkeypatch.setattr(fla_backward, "get_fla_chunk_backward", _forbid_ext_fla)
    monkeypatch.setattr(fa4_decode_mod, "WarpDecode", _forbid_warp_decode)

    # Cache external flash_attn.cute SM100 HD256 backward into cute_aot so repeated smoke runs stay <10s.
    import flash_attn.cute.interface as fa_cute_interface

    orig_cute_compile = fa_cute_interface.cute.compile

    _fa_bwd_classes = tuple(
        cls
        for cls in (
            getattr(fa_cute_interface, "FlashAttentionBackwardSm100", None),
            getattr(fa_cute_interface, "BlackwellFusedMultiHeadAttentionBackward", None),
        )
        if cls is not None
    )

    def _aot_cached_fa_bwd_compile(*c_args: Any, **c_kwargs: Any):
        if (
            c_args
            and _fa_bwd_classes
            and isinstance(c_args[0], _fa_bwd_classes)
            and c_kwargs.get("options") == "--enable-tvm-ffi"
        ):
            obj = c_args[0]
            obj_attrs = sorted(
                (k, v)
                for k, v in vars(obj).items()
                if isinstance(v, (int, float, bool, str, tuple, type(None)))
            )
            return load_or_compile_cute_aot(
                key_parts=("qwen35_n1025_pdf_smoke_fa4_hd256_bwd_v2", type(obj).__name__, obj_attrs),
                source_files=(fa_cute_interface.__file__,),
                compile_options="--enable-tvm-ffi",
                cuda_arch="sm_100a",
                enable_tvm_ffi=True,
                build_fn=lambda: orig_cute_compile(*c_args, **c_kwargs),
            )
        return orig_cute_compile(*c_args, **c_kwargs)

    monkeypatch.setattr(fa_cute_interface.cute, "compile", _aot_cached_fa_bwd_compile)

    class _Q35ZeroRmsNormOp(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            y = qwen35_zero_centered_rms_norm_forward(x, w, eps=1e-6)
            ctx.save_for_backward(x, w)
            return y

        @staticmethod
        def backward(ctx: Any, dy: torch.Tensor):
            x, w = ctx.saved_tensors
            dx, dw = sm100_rms_norm_backward(
                x, dy.contiguous(), w, 1e-6,
                needs_input_grad=ctx.needs_input_grad[0],
                needs_weight_grad=ctx.needs_input_grad[1],
                zero_centered=True,
            )
            return dx, dw

    class _Q35LinearOp(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            y = qwen35_bf16_linear_forward(x, w)
            ctx.save_for_backward(x, w)
            return y

        @staticmethod
        def backward(ctx: Any, dy: torch.Tensor):
            x, w = ctx.saved_tensors
            dy_c = dy.contiguous()
            dx = torch.mm(dy_c, w) if ctx.needs_input_grad[0] else None
            dw = torch.mm(dy_c.t(), x) if ctx.needs_input_grad[1] else None
            return dx, dw

    class _Q35GdnCoreOp(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx: Any,
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            a: torch.Tensor,
            b: torch.Tensor,
            A_log: torch.Tensor,
            dt_bias: torch.Tensor,
            cu: torch.Tensor,
        ) -> torch.Tensor:
            out = chunk_synced.gdn_native_chunk_synced_fwd(
                q, k, v, a.unsqueeze(0), b.unsqueeze(0), A_log, dt_bias,
                cu_seqlens=cu, chunk_size=64,
            )
            ctx.save_for_backward(q, k, v, a, b, A_log, dt_bias, cu)
            return out

        @staticmethod
        def backward(ctx: Any, do: torch.Tensor):
            q, k, v, a, b, A_log, dt_bias, cu = ctx.saved_tensors
            dq, dk, dv, da, db, dA, ddt = fla_backward.fla_native_core_vjp(
                q, k, v, a, b, A_log, dt_bias, do.contiguous(), None, cu, 64,
            )
            return dq, dk, dv, da, db, dA, ddt.to(dt_bias.dtype), None

    class _Q35GdnGatedNormOp(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx: Any, x: torch.Tensor, z: torch.Tensor, w: torch.Tensor
        ) -> torch.Tensor:
            out = qwen35_gdn_gated_rms_norm_forward(x, z, w, eps=1e-6)
            ctx.save_for_backward(x, z, w)
            return out

        @staticmethod
        def backward(ctx: Any, dy: torch.Tensor):
            x, z, w = ctx.saved_tensors
            with torch.enable_grad():
                xr = x.detach().float().requires_grad_(True)
                zr = z.detach().float().requires_grad_(True)
                wr = w.detach().float().requires_grad_(True)
                inv = torch.rsqrt(xr.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
                yr = (xr * inv).to(torch.bfloat16).float() * wr
                yr = yr.to(torch.bfloat16).float() * torch.nn.functional.silu(zr)
                dx, dz, dw = torch.autograd.grad(yr, (xr, zr, wr), dy.float())
            return dx.to(x.dtype), dz.to(z.dtype), dw.to(w.dtype)

    class _Q35RopeOp(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx: Any, q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
        ):
            qo, ko = qwen35_text_rope_forward(q, k, cos, sin)
            ctx.save_for_backward(cos, sin)
            return qo, ko

        @staticmethod
        def backward(ctx: Any, dq: torch.Tensor, dk: torch.Tensor):
            cos, sin = ctx.saved_tensors
            dq_in, dk_in = qwen35_text_rope_vjp(
                dq.contiguous(), dk.contiguous(), cos, sin,
                needs=(ctx.needs_input_grad[0], ctx.needs_input_grad[1]),
            )
            return dq_in, dk_in, None, None

    class _Q35Fa4Op(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx: Any,
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            gate: torch.Tensor,
            cu: torch.Tensor,
        ) -> torch.Tensor:
            out_g, _ = Attention(
                q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0),
                gate=gate.unsqueeze(0), config=Config(),
            ).run()
            ungated, lse = Attention(
                q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), config=Config(),
            ).run()
            # lse from Attention.run() is [1, 16, T]; gated_attention_vjp expects [T, 16].
            ctx.save_for_backward(q, k, v, gate, cu, ungated.squeeze(0), lse.squeeze(0).mT)
            return out_g.squeeze(0)

        @staticmethod
        def backward(ctx: Any, dy: torch.Tensor):
            q, k, v, gate, cu, ungated, lse = ctx.saved_tensors
            dq, dk, dv, dg = gated_attention_vjp(
                q, k, v, gate, cu, ungated, lse, dy.contiguous(), max_seqlen=q.shape[0],
            )
            return dq, dk, dv, dg, None

    class _Q35RoutedMoeOp(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx: Any,
            x: torch.Tensor,
            w_router: torch.Tensor,
            w13: torch.Tensor,
            w2: torch.Tensor,
        ) -> torch.Tensor:
            with torch.no_grad():
                r_logits = qwen35_router_linear_forward(x.detach(), w_router.detach())
                wts, ids = ordered_topk(r_logits, 8)
            out, state = sm100_swiglu_moe_forward_with_state(x.detach(), w13.detach(), w2.detach(), wts, ids)
            ctx.state = state
            ctx.save_for_backward(x, w_router, wts, ids)
            return out

        @staticmethod
        def backward(ctx: Any, dy: torch.Tensor):
            x, w_router, wts, ids = ctx.saved_tensors
            dx_routed, dw13, dw2, droute = sm100_swiglu_moe_backward_from_state(
                ctx.state,
                dy.contiguous(),
                (True, True, True, True),
                release_state=True,
            )
            # Propagate droute through top-k softmax into router weight & x.
            p = wts
            dlogits_k = p * (droute - (droute * p).sum(dim=-1, keepdim=True))
            dlogits = torch.zeros((x.shape[0], w_router.shape[0]), device=x.device, dtype=torch.float32)
            dlogits.scatter_add_(1, ids.long(), dlogits_k)
            dx_r = (dlogits @ w_router.float()).to(x.dtype)
            dw_r = (dlogits.t() @ x.float()).to(w_router.dtype)
            return dx_routed + dx_r, dw_r, dw13, dw2

    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(3501025)
    H = 2048
    V = 248320

    def _w(out_f: int, in_f: int, scale: float = 0.02) -> torch.Tensor:
        return (torch.randn((out_f, in_f), device=device, generator=gen, dtype=torch.float32) * scale).bfloat16().requires_grad_(True)

    def _nw(dim: int, scale: float = 0.1) -> torch.Tensor:
        return (torch.randn((dim,), device=device, generator=gen, dtype=torch.float32) * scale).bfloat16().requires_grad_(True)

    # Tiny 2-layer Qwen3.5 weights: Layer 0 = GDN + MoE, Layer 1 = FA4 + MoE, Head = 248320.
    w_norm0_in, w_norm0_post = _nw(H), _nw(H)
    w_gdn_in = _w(12352, H)
    w_gdn_norm = torch.empty((128,), device=device, dtype=torch.float32).uniform_(0.85, 1.15, generator=gen).bfloat16().requires_grad_(True)
    w_gdn_out = _w(H, 4096)
    A_log0 = torch.empty((32,), device=device, dtype=torch.float32).uniform_(-2.0, -0.3, generator=gen).requires_grad_(True)
    dt_bias0 = (torch.randn((32,), device=device, generator=gen, dtype=torch.float32) * 0.05).requires_grad_(True)
    w_router0 = _w(256, H)
    w13_0 = (torch.randn((256, 1024, H), device=device, generator=gen, dtype=torch.float32) * 0.02).bfloat16().requires_grad_(True)
    w2_0 = (torch.randn((256, H, 512), device=device, generator=gen, dtype=torch.float32) * 0.02).bfloat16().requires_grad_(True)

    w_norm1_in, w_norm1_post = _nw(H), _nw(H)
    w_q1, w_gate1 = _w(4096, H), _w(4096, H)
    w_k1, w_v1, w_o1 = _w(512, H), _w(512, H), _w(H, 4096)
    w_qn1, w_kn1 = _nw(256), _nw(256)
    w_router1 = _w(256, H)
    w13_1 = (torch.randn((256, 1024, H), device=device, generator=gen, dtype=torch.float32) * 0.02).bfloat16().requires_grad_(True)
    w2_1 = (torch.randn((256, H, 512), device=device, generator=gen, dtype=torch.float32) * 0.02).bfloat16().requires_grad_(True)

    w_final_norm = _nw(H)
    w_head = _w(V, H, scale=0.015)

    x0 = (torch.randn((_SEQ_LEN, H), device=device, generator=gen, dtype=torch.float32) * 0.25).bfloat16().requires_grad_(True)
    theta = torch.randn((_SEQ_LEN, 32), device=device, generator=gen, dtype=torch.float32)
    cos_rope = torch.cos(theta).repeat(1, 2).bfloat16()
    sin_rope = torch.sin(theta).repeat(1, 2).bfloat16()
    labels = torch.randint(16, 200000, (_SEQ_LEN,), device=device, generator=gen, dtype=torch.int64)
    cu_full = torch.tensor([0, _SEQ_LEN], dtype=torch.int32, device=device)

    def _moe_infer(h_in: torch.Tensor, wr: torch.Tensor, w13: torch.Tensor, w2: torch.Tensor) -> torch.Tensor:
        wts, ids = ordered_topk(qwen35_router_linear_forward(h_in, wr), 8)
        return sm100_swiglu_moe_forward(h_in, w13, w2, wts, ids)

    # --- 1. Rollout P (paged prefill on N=1025) & D (paged decode @ 1023 resync -> 1024) ---
    with torch.no_grad():
        # Layer 0 (GDN + MoE) Prefill P
        n0_p = qwen35_zero_centered_rms_norm_forward(x0.detach(), w_norm0_in)
        proj0_p = qwen35_bf16_linear_forward(n0_p, w_gdn_in)
        y_qkv_p, z_p, b_p, a_p = torch.split(proj0_p, (8192, 4096, 32, 32), dim=-1)
        gdn_core_p = chunk_synced.gdn_native_chunk_synced_fwd(
            y_qkv_p[:, :2048].contiguous().view(1, _SEQ_LEN, 16, 128),
            y_qkv_p[:, 2048:4096].contiguous().view(1, _SEQ_LEN, 16, 128),
            y_qkv_p[:, 4096:].contiguous().view(1, _SEQ_LEN, 32, 128),
            a_p.contiguous().unsqueeze(0), b_p.contiguous().unsqueeze(0),
            A_log0, dt_bias0, cu_seqlens=cu_full, chunk_size=64,
        )[0]
        gdn_norm_p = qwen35_gdn_gated_rms_norm_forward(
            gdn_core_p, z_p.view(_SEQ_LEN, 32, 128), w_gdn_norm,
        ).view(_SEQ_LEN, 4096)
        h0_mid_p = x0.detach() + qwen35_bf16_linear_forward(gdn_norm_p, w_gdn_out)
        h1_in_p = h0_mid_p + _moe_infer(
            qwen35_zero_centered_rms_norm_forward(h0_mid_p, w_norm0_post),
            w_router0, w13_0, w2_0,
        )

        # Layer 1 (FA4 + MoE) Paged Prefill P
        n1_p = qwen35_zero_centered_rms_norm_forward(h1_in_p, w_norm1_in)
        q1_raw_p = qwen35_zero_centered_rms_norm_forward(
            qwen35_bf16_linear_forward(n1_p, w_q1).view(_SEQ_LEN, 16, 256), w_qn1,
        )
        k1_raw_p = qwen35_zero_centered_rms_norm_forward(
            qwen35_bf16_linear_forward(n1_p, w_k1).view(_SEQ_LEN, 2, 256), w_kn1,
        )
        v1_p = qwen35_bf16_linear_forward(n1_p, w_v1).view(_SEQ_LEN, 2, 256)
        gate1_p = qwen35_bf16_linear_forward(n1_p, w_gate1).view(_SEQ_LEN, 16, 256)
        q1_p, k1_p = qwen35_text_rope_forward(q1_raw_p, k1_raw_p, cos_rope, sin_rope)

        kc_q35, vc_q35, bt_q35, cap_q35 = _alloc_scrambled_kv_cache(
            _SEQ_LEN, 64, 2, 256, device=device, seed=3501, nan_k_tail=True,
        )
        _scatter_kv_range(kc_q35, vc_q35, bt_q35[0], k1_p, v1_p, 0, _SEQ_LEN, 64)
        seq_len_p = torch.tensor([_SEQ_LEN], dtype=torch.int32, device=device)
        plan_fa4_p = Attention(
            q1_p.unsqueeze(0), kc_q35, vc_q35, gate=gate1_p.unsqueeze(0),
            page_table=bt_q35, seqused_q=seq_len_p, seqused_k=seq_len_p,
            kv_capacity=cap_q35, config=Config(), route="virtual",
        )
        assert plan_fa4_p.workspace_bytes == 0
        attn1_p, _ = plan_fa4_p.run()
        h1_mid_p = h1_in_p + qwen35_bf16_linear_forward(attn1_p.view(_SEQ_LEN, 4096), w_o1)
        h2_p = h1_mid_p + _moe_infer(
            qwen35_zero_centered_rms_norm_forward(h1_mid_p, w_norm1_post),
            w_router1, w13_1, w2_1,
        )
        hn_p = qwen35_zero_centered_rms_norm_forward(h2_p, w_final_norm)
        logits_p = qwen35_bf16_linear_forward(hn_p, w_head)
        logits_p_tail = logits_p[-2:].clone()
        lp_p = qwen35_selected_logprobs(logits_p, labels)
        del logits_p

        # Rollout Paged Decode D across t = 1023 (j==63 Causal-WY inline commit!) and t = 1024 (N=1025!).
        gdn_tail_d = gdn_causal_wy_prefill_and_decode_step(
            y_qkv_p.contiguous(), a_p.contiguous(), b_p.contiguous(), A_log0, dt_bias0,
            num_k_heads=16, num_v_heads=32, chunk_size=64,
        )
        kc_q35_d, vc_q35_d, bt_q35_d, cap_q35_d = _alloc_scrambled_kv_cache(
            _SEQ_LEN, 64, 2, 256, device=device, seed=3502, nan_k_tail=True,
        )
        _scatter_kv_range(kc_q35_d, vc_q35_d, bt_q35_d[0], k1_p, v1_p, 0, _SEQ_LEN - 2, 64)

        logits_d_steps: list[torch.Tensor] = []
        lp_d_steps: list[torch.Tensor] = []
        for step_idx, t in enumerate((_SEQ_LEN - 2, _SEQ_LEN - 1)):
            cur_len = t + 1
            x_s = x0.detach()[t : t + 1]
            n0_s = qwen35_zero_centered_rms_norm_forward(x_s, w_norm0_in)
            proj0_s = qwen35_bf16_linear_forward(n0_s, w_gdn_in)
            z_s = proj0_s[:, 8192 : 8192 + 4096].view(1, 32, 128)
            gdn_norm_s = qwen35_gdn_gated_rms_norm_forward(
                gdn_tail_d[step_idx : step_idx + 1], z_s, w_gdn_norm,
            ).view(1, 4096)
            h0_mid_s = x_s + qwen35_bf16_linear_forward(gdn_norm_s, w_gdn_out)
            h1_in_s = h0_mid_s + _moe_infer(
                qwen35_zero_centered_rms_norm_forward(h0_mid_s, w_norm0_post),
                w_router0, w13_0, w2_0,
            )

            n1_s = qwen35_zero_centered_rms_norm_forward(h1_in_s, w_norm1_in)
            q1_raw_s = qwen35_zero_centered_rms_norm_forward(
                qwen35_bf16_linear_forward(n1_s, w_q1).view(1, 16, 256), w_qn1,
            )
            k1_raw_s = qwen35_zero_centered_rms_norm_forward(
                qwen35_bf16_linear_forward(n1_s, w_k1).view(1, 2, 256), w_kn1,
            )
            v1_s = qwen35_bf16_linear_forward(n1_s, w_v1).view(1, 2, 256)
            gate1_s = qwen35_bf16_linear_forward(n1_s, w_gate1).view(1, 16, 256)
            q1_s, k1_s = qwen35_text_rope_forward(
                q1_raw_s, k1_raw_s, cos_rope[t : t + 1], sin_rope[t : t + 1],
            )
            _scatter_kv_range(
                kc_q35_d, vc_q35_d, bt_q35_d[0],
                k1_s.expand(_SEQ_LEN, 2, 256), v1_s.expand(_SEQ_LEN, 2, 256),
                t, cur_len, 64,
            )
            seq_len_d = torch.tensor([cur_len], dtype=torch.int32, device=device)
            plan_fa4_d = Attention(
                q1_s.unsqueeze(0), kc_q35_d, vc_q35_d, gate=gate1_s.unsqueeze(0),
                page_table=bt_q35_d, seqused_k=seq_len_d, kv_capacity=cap_q35_d,
                config=Config(),
            )
            assert plan_fa4_d._sm100_decode is True
            attn1_d, _ = plan_fa4_d.run()
            h1_mid_s = h1_in_s + qwen35_bf16_linear_forward(attn1_d.view(1, 4096), w_o1)
            h2_s = h1_mid_s + _moe_infer(
                qwen35_zero_centered_rms_norm_forward(h1_mid_s, w_norm1_post),
                w_router1, w13_1, w2_1,
            )
            hn_s = qwen35_zero_centered_rms_norm_forward(h2_s, w_final_norm)
            logits_s = qwen35_bf16_linear_forward(hn_s, w_head)
            logits_d_steps.append(logits_s)
            lp_d_steps.append(qwen35_selected_logprobs(logits_s, labels[t : t + 1]))

        logits_d_tail = torch.cat(logits_d_steps, dim=0)
        lp_d_tail = torch.cat(lp_d_steps, dim=0)

    # --- 2. Training F (contiguous N=1025 forward + SM100 backward) ---
    n0_f = _Q35ZeroRmsNormOp.apply(x0, w_norm0_in)
    proj0_f = _Q35LinearOp.apply(n0_f, w_gdn_in)
    y_qkv_f, z_f, b_f, a_f = torch.split(proj0_f, (8192, 4096, 32, 32), dim=-1)
    gdn_core_f = _Q35GdnCoreOp.apply(
        y_qkv_f[:, :2048].contiguous().view(1, _SEQ_LEN, 16, 128),
        y_qkv_f[:, 2048:4096].contiguous().view(1, _SEQ_LEN, 16, 128),
        y_qkv_f[:, 4096:].contiguous().view(1, _SEQ_LEN, 32, 128),
        a_f.contiguous(), b_f.contiguous(), A_log0, dt_bias0, cu_full,
    )[0]
    gdn_norm_f = _Q35GdnGatedNormOp.apply(
        gdn_core_f, z_f.contiguous().view(_SEQ_LEN, 32, 128), w_gdn_norm,
    ).view(_SEQ_LEN, 4096)
    h0_mid_f = x0 + _Q35LinearOp.apply(gdn_norm_f, w_gdn_out)
    h1_in_f = h0_mid_f + _Q35RoutedMoeOp.apply(
        _Q35ZeroRmsNormOp.apply(h0_mid_f, w_norm0_post), w_router0, w13_0, w2_0,
    )

    n1_f = _Q35ZeroRmsNormOp.apply(h1_in_f, w_norm1_in)
    q1_raw_f = _Q35ZeroRmsNormOp.apply(
        _Q35LinearOp.apply(n1_f, w_q1).view(_SEQ_LEN, 16, 256), w_qn1,
    )
    k1_raw_f = _Q35ZeroRmsNormOp.apply(
        _Q35LinearOp.apply(n1_f, w_k1).view(_SEQ_LEN, 2, 256), w_kn1,
    )
    v1_f = _Q35LinearOp.apply(n1_f, w_v1).view(_SEQ_LEN, 2, 256)
    gate1_f = _Q35LinearOp.apply(n1_f, w_gate1).view(_SEQ_LEN, 16, 256)
    q1_f, k1_f = _Q35RopeOp.apply(q1_raw_f, k1_raw_f, cos_rope, sin_rope)
    attn1_f = _Q35Fa4Op.apply(q1_f, k1_f, v1_f, gate1_f, cu_full)
    h1_mid_f = h1_in_f + _Q35LinearOp.apply(attn1_f.view(_SEQ_LEN, 4096), w_o1)
    h2_f = h1_mid_f + _Q35RoutedMoeOp.apply(
        _Q35ZeroRmsNormOp.apply(h1_mid_f, w_norm1_post), w_router1, w13_1, w2_1,
    )
    hn_f = _Q35ZeroRmsNormOp.apply(h2_f, w_final_norm)
    logits_f = _Q35LinearOp.apply(hn_f, w_head)
    logits_f_tail = logits_f[-2:].detach().clone()
    lp_f = _InvariantSelectedLogprobs.apply(logits_f, labels)

    loss_weights = torch.linspace(-0.5, 0.5, _SEQ_LEN, device=device, dtype=torch.float32)
    (lp_f * loss_weights).sum().backward()
    torch.cuda.synchronize()

    # Exact 0-ULP P-D-F assertions on N=1025!
    assert torch.equal(logits_p_tail, logits_d_tail)
    assert torch.equal(logits_f_tail, logits_d_tail)
    assert torch.equal(logits_p_tail[-1:], logits_d_tail[-1:])
    assert torch.equal(lp_p, lp_f.detach())
    assert torch.equal(lp_p[-2:], lp_d_tail)
    assert torch.equal(lp_f.detach()[-1:], lp_d_tail[-1:])

    # SM100 path & backward finiteness assertions!
    assert gdn_fwd_calls == 2  # P and F
    assert gdn_dec_calls == _SEQ_LEN - 989
    assert gdn_bwd_calls == 1
    checked_tensors = (
        x0, w_norm0_in, w_gdn_in, w_gdn_norm, w_gdn_out, A_log0, dt_bias0,
        w_norm0_post, w_router0, w13_0, w2_0,
        w_norm1_in, w_q1, w_k1, w_v1, w_gate1, w_qn1, w_kn1, w_o1,
        w_norm1_post, w_router1, w13_1, w2_1, w_final_norm, w_head,
    )
    for idx, t in enumerate(checked_tensors):
        assert t.grad is not None, f"missing Qwen3.5 grad at index {idx}"
        assert torch.isfinite(t.grad).all(), f"non-finite Qwen3.5 grad at index {idx}"
    del logits_f
    torch.cuda.empty_cache()


# ===========================================================================
# 3. Qwen3.8 (N=1025): GR + Linear + GDN/QSA + MoE + Selected Logprob
# ===========================================================================


@pytest.mark.gpu
@pytest.mark.sm100
@_REQUIRE_SM100
def test_qwen38_n1025_pdf_0ulp_and_sm100_backward(monkeypatch) -> None:
    """Qwen3.8 tiny 4-stream GR + GDN + QSA + Top-10 MoE + Selected Logprob N=1025 P-D-F 0-ULP & backward."""
    from invariant_kernel.integrations.transformers.qwen3_8.chunked_output import (
        _head_linear,
    )
    from invariant_kernel.integrations.transformers.qwen3_8.gated_residual import (
        _Qwen38GrGateMix,
        _Qwen38GrInjectScale,
        _Qwen38GrSiluDiv4,
    )
    from invariant_kernel.integrations.transformers.qwen3_8.invariant_logprob import (
        _InvariantSelectedLogprobs,
    )
    from invariant_kernel.integrations.transformers.qwen3_8.qsa_backward import (
        SavedQsaBody,
        _qwen38_qsa_gate_vjp,
    )
    from invariant_kernel.kernels.common.rms_norm import sm100_rms_norm_backward
    from invariant_kernel.kernels.common.training_vision import matmul_persistent
    from invariant_kernel.kernels.gdn import (
        causal_wy_decode,
        causal_wy_prefill,
        chunk_synced,
        cute_prefill,
        fla_backward,
        ops as gdn_ops,
        sm100_backward,
    )
    from invariant_kernel.kernels.qwen35.norm_rope import (
        qwen35_zero_centered_rms_norm_forward,
    )
    from invariant_kernel.kernels.qwen38.gr.gated_residual import (
        _Qwen38GroupedRmsNorm,
        qwen38_gr_linear_forward,
    )
    from invariant_kernel.kernels.qwen38.linear import (
        qwen38_attention_output_projection,
        qwen38_attention_tp4_tree,
        qwen38_bf16_linear_forward,
        qwen38_fsdp_attention_output_projection,
    )
    from invariant_kernel.kernels.qwen38.log_softmax import qwen38_selected_logprobs
    from invariant_kernel.kernels.qwen38.moe_complete import (
        qwen38_complete_moe_forward_with_state,
        qwen38_local_moe_forward,
        qwen38_routed_moe_backward_from_state,
    )
    from invariant_kernel.kernels.qwen38.qsa.backward import _bridge as qsa_bwd_bridge
    from invariant_kernel.kernels.qwen38.qsa.contiguous import (
        qwen38_qsa_contiguous_qk_gate,
    )
    from invariant_kernel.kernels.qwen38.qsa.cute_fwd import (
        qwen38_qsa_apply_sigmoid_gate,
        try_qwen38_qsa_cute_paged_forward,
    )
    from invariant_kernel.kernels.qwen38.qsa.qsa import (
        QWEN38_QSA_BLOCK_TOPK,
        QWEN38_QSA_COMPRESS_RATIO,
        QWEN38_QSA_TOKEN_TOPK,
        qwen38_qsa_ordered_expand_block_indices,
    )

    # Spy SM100 Causal-WY GDN + QSA CuTe backward routes and forbid legacy CPR/FLA fallbacks.
    orig_cwy_prefill = causal_wy_prefill.causal_wy_prefill_fwd
    orig_cwy_decode = causal_wy_decode.causal_wy_decode_step
    orig_gdn_vjp = sm100_backward.sm100_gdn_native_core_vjp
    orig_qsa_bwd = qsa_bwd_bridge.run_qsa_d256_backward
    gdn_fwd_calls = 0
    gdn_dec_calls = 0
    gdn_bwd_calls = 0
    qsa_bwd_calls = 0

    def _spy_cwy_prefill(*args: Any, **kwargs: Any):
        nonlocal gdn_fwd_calls
        gdn_fwd_calls += 1
        return orig_cwy_prefill(*args, **kwargs)

    def _spy_cwy_decode(*args: Any, **kwargs: Any):
        nonlocal gdn_dec_calls
        gdn_dec_calls += 1
        return orig_cwy_decode(*args, **kwargs)

    def _spy_gdn_vjp(*args: Any, **kwargs: Any):
        nonlocal gdn_bwd_calls
        gdn_bwd_calls += 1
        return orig_gdn_vjp(*args, **kwargs)

    def _spy_qsa_bwd(*args: Any, **kwargs: Any):
        nonlocal qsa_bwd_calls
        qsa_bwd_calls += 1
        return orig_qsa_bwd(*args, **kwargs)

    def _forbid_cpr_gdn(*_args: Any, **_kwargs: Any):
        raise AssertionError("Qwen3.8 GDN prefill fell back to legacy CPR kernel at N=1025")

    def _forbid_ext_fla(*_args: Any, **_kwargs: Any):
        raise AssertionError("Qwen3.8 GDN backward fell back to external FLA at N=1025")

    monkeypatch.setattr(causal_wy_prefill, "causal_wy_prefill_fwd", _spy_cwy_prefill)
    monkeypatch.setattr(causal_wy_decode, "causal_wy_decode_step", _spy_cwy_decode)
    monkeypatch.setattr(cute_prefill, "cute_prefill_bf16_state", _forbid_cpr_gdn)
    monkeypatch.setattr(gdn_ops, "gdn_native_core_kernel", _forbid_cpr_gdn)
    monkeypatch.setattr(sm100_backward, "sm100_gdn_native_core_vjp", _spy_gdn_vjp)
    monkeypatch.setattr(fla_backward, "get_fla_chunk_backward", _forbid_ext_fla)
    monkeypatch.setattr(qsa_bwd_bridge, "run_qsa_d256_backward", _spy_qsa_bwd)

    class _Q38ZeroRmsNormOp(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            y = qwen35_zero_centered_rms_norm_forward(x, w, eps=1e-6)
            ctx.save_for_backward(x, w)
            return y

        @staticmethod
        def backward(ctx: Any, dy: torch.Tensor):
            x, w = ctx.saved_tensors
            dx, dw = sm100_rms_norm_backward(
                x, dy.contiguous(), w, 1e-6,
                needs_input_grad=ctx.needs_input_grad[0],
                needs_weight_grad=ctx.needs_input_grad[1],
                zero_centered=True,
            )
            return dx, dw

    class _Q38LinearOp(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            y = qwen38_bf16_linear_forward(x, w)
            ctx.save_for_backward(x, w)
            return y

        @staticmethod
        def backward(ctx: Any, dy: torch.Tensor):
            x, w = ctx.saved_tensors
            dy_c = dy.contiguous()
            dx = torch.mm(dy_c, w) if ctx.needs_input_grad[0] else None
            dw = torch.mm(dy_c.t(), x) if ctx.needs_input_grad[1] else None
            return dx, dw

    class _Q38FsdpOProjOp(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            y = qwen38_fsdp_attention_output_projection(x.contiguous(), w)
            ctx.save_for_backward(x, w)
            return y

        @staticmethod
        def backward(ctx: Any, dy: torch.Tensor):
            x, w = ctx.saved_tensors
            dy_c = dy.reshape(-1, dy.shape[-1]).contiguous()
            x2 = x.reshape(-1, x.shape[-1]).contiguous()
            dx = torch.mm(dy_c, w).view_as(x) if ctx.needs_input_grad[0] else None
            dw = torch.mm(dy_c.t(), x2) if ctx.needs_input_grad[1] else None
            return dx, dw

    class _Q38SigmoidGateOp(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, ungated: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
            u_c = ungated.contiguous()
            g_c = gate.contiguous()
            out = qwen38_qsa_apply_sigmoid_gate(u_c, g_c)
            ctx.save_for_backward(u_c, g_c)
            return out

        @staticmethod
        def backward(ctx: Any, dy: torch.Tensor):
            u_c, g_c = ctx.saved_tensors
            du, dg = _qwen38_qsa_gate_vjp(dy, u_c, g_c)
            return du, dg

    class _Q38GdnCoreOp(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx: Any,
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            a: torch.Tensor,
            b: torch.Tensor,
            A_log: torch.Tensor,
            dt_bias: torch.Tensor,
            cu: torch.Tensor,
        ) -> torch.Tensor:
            out = chunk_synced.gdn_native_chunk_synced_fwd(
                q, k, v, a.unsqueeze(0), b.unsqueeze(0), A_log, dt_bias,
                cu_seqlens=cu, chunk_size=64,
            )
            ctx.save_for_backward(q, k, v, a, b, A_log, dt_bias, cu)
            return out

        @staticmethod
        def backward(ctx: Any, do: torch.Tensor):
            q, k, v, a, b, A_log, dt_bias, cu = ctx.saved_tensors
            dq, dk, dv, da, db, dA, ddt = fla_backward.fla_native_core_vjp(
                q, k, v, a, b, A_log, dt_bias, do.contiguous(), None, cu, 64,
            )
            return dq, dk, dv, da, db, dA, ddt.to(dt_bias.dtype), None

    class _Q38CompleteMoeOp(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx: Any,
            x: torch.Tensor,
            w_router: torch.Tensor,
            w13: torch.Tensor,
            w2: torch.Tensor,
            w_sh_gate: torch.Tensor,
            w_sh_up: torch.Tensor,
            w_sh_down: torch.Tensor,
            w_sh_scalar: torch.Tensor,
        ) -> torch.Tensor:
            out, _logits, wts, ids, state = qwen38_complete_moe_forward_with_state(
                x.detach(),
                w_router.detach(),
                w13.detach(),
                w2.detach(),
                w_sh_gate.detach(),
                w_sh_up.detach(),
                w_sh_down.detach(),
                w_sh_scalar.detach(),
                max_tokens=4096,
            )
            ctx.state = state
            ctx.save_for_backward(
                x, w_router, wts, ids, w_sh_gate, w_sh_up, w_sh_down, w_sh_scalar,
            )
            return out

        @staticmethod
        def backward(ctx: Any, dy: torch.Tensor):
            x, w_router, wts, ids, w_sh_gate, w_sh_up, w_sh_down, w_sh_scalar = ctx.saved_tensors
            dy_c = dy.contiguous()
            dx_routed, dw13, dw2, droute = qwen38_routed_moe_backward_from_state(
                ctx.state,
                dy_c,
                (True, True, True, True),
                release_state=True,
            )
            p = wts
            dlogits_k = p * (droute - (droute * p).sum(dim=-1, keepdim=True))
            dlogits = torch.zeros((x.shape[0], w_router.shape[0]), device=x.device, dtype=torch.float32)
            dlogits.scatter_add_(1, ids.long(), dlogits_k)
            dx_r = (dlogits @ w_router.float()).to(x.dtype)
            dw_r = (dlogits.t() @ x.float()).to(w_router.dtype)

            with torch.enable_grad():
                xr = x.detach().float().requires_grad_(True)
                wg = w_sh_gate.detach().float().requires_grad_(True)
                wu = w_sh_up.detach().float().requires_grad_(True)
                wd = w_sh_down.detach().float().requires_grad_(True)
                ws = w_sh_scalar.detach().float().requires_grad_(True)
                sc = torch.sigmoid(xr @ ws.t())
                act = torch.nn.functional.silu(xr @ wg.t()) * (xr @ wu.t())
                sh_out = (act @ wd.t()) * sc
                dx_sh, dwg, dwu, dwd, dws = torch.autograd.grad(
                    sh_out, (xr, wg, wu, wd, ws), dy_c.float(),
                )
            return (
                dx_routed + dx_r + dx_sh.to(x.dtype),
                dw_r,
                dw13,
                dw2,
                dwg.to(w_sh_gate.dtype),
                dwu.to(w_sh_up.dtype),
                dwd.to(w_sh_down.dtype),
                dws.to(w_sh_scalar.dtype),
            )

    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(3801025)
    H = 2560
    HH = 10240  # 4 * 2560 hyper-connection streams
    V = 248320

    def _w(out_f: int, in_f: int, scale: float = 0.02) -> torch.Tensor:
        return (torch.randn((out_f, in_f), device=device, generator=gen, dtype=torch.float32) * scale).bfloat16().requires_grad_(True)

    def _nw(dim: int, scale: float = 0.05) -> torch.Tensor:
        return (torch.randn((dim,), device=device, generator=gen, dtype=torch.float32) * scale).bfloat16().requires_grad_(True)

    def _make_gr_params():
        return (
            _nw(HH),        # hc_norm (10240)
            _w(320, HH),    # input_mix_weight_down
            _w(HH, 320),    # input_mix_weight_up
            _w(4, HH),      # block_inject_weight
        )

    def _gr_premix(hyper: torch.Tensor, gr_params: tuple[torch.Tensor, ...]):
        w_hc, w_down, w_up, w_inj = gr_params
        normed = _Qwen38GroupedRmsNorm.apply(hyper, w_hc, 1e-6)
        lora = _Qwen38GrSiluDiv4.apply(qwen38_gr_linear_forward(normed, w_down))
        mixed = _Qwen38GrGateMix.apply(normed, qwen38_gr_linear_forward(lora, w_up))
        inj = _Qwen38GrInjectScale.apply(qwen38_gr_linear_forward(normed, w_inj))
        return mixed, hyper, inj

    def _gr_combine(branch_out: torch.Tensor, hyper: torch.Tensor, inj: torch.Tensor) -> torch.Tensor:
        return hyper + (branch_out.unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2)

    # Sublayer 0: GR + TP4 GDN (Hq=16, Hk=16, Hv=48, D=128)
    gr_gdn = _make_gr_params()
    w_gdn_qkvz = [_w(4096, H) for _ in range(4)]  # per-TP-rank [q512, k512, v1536, z1536]
    w_gdn_ba = [_w(24, H) for _ in range(4)]      # per-TP-rank [b12, a12]
    w_gdn_norm = _nw(256)
    w_gdn_o = _w(H, 6144)
    A_log38 = torch.empty((48,), device=device, dtype=torch.float32).uniform_(-2.0, -0.3, generator=gen).requires_grad_(True)
    dt_bias38 = (torch.randn((48,), device=device, generator=gen, dtype=torch.float32) * 0.05).requires_grad_(True)

    # Sublayer 1: GR + TP4 QSA (Hq=24, Hkv=2, D=256)
    gr_qsa = _make_gr_params()
    w_qsa_qg = [_w(4096, H) for _ in range(3)]    # 3 * 4096 = 12288 Q+gate
    w_qsa_k = _w(512, H)
    w_qsa_v = _w(512, H)
    w_qsa_qn, w_qsa_kn = _nw(256), _nw(256)
    w_qsa_o = _w(H, 6144)

    # Sublayer 2: GR + Top-10 Complete MoE (E=512, K=10, H=2560, I=640)
    gr_moe = _make_gr_params()
    w_moe_router = _w(512, H)
    w_moe_w13 = (torch.randn((512, 1280, H), device=device, generator=gen, dtype=torch.float32) * 0.02).bfloat16().requires_grad_(True)
    w_moe_w2 = (torch.randn((512, H, 640), device=device, generator=gen, dtype=torch.float32) * 0.02).bfloat16().requires_grad_(True)
    w_sh_gate = _w(640, H)
    w_sh_up = _w(640, H)
    w_sh_down = _w(H, 640)
    w_sh_scalar = _w(1, H)

    w_final_norm = _nw(H)
    w_head = _w(V, H, scale=0.015)

    hyper0 = (torch.randn((_SEQ_LEN, HH), device=device, generator=gen, dtype=torch.float32) * 0.25).bfloat16().requires_grad_(True)
    theta38 = torch.randn((_SEQ_LEN, 32), device=device, generator=gen, dtype=torch.float32)
    cos38 = torch.cos(theta38).repeat(1, 2).bfloat16()
    sin38 = torch.sin(theta38).repeat(1, 2).bfloat16()
    labels = torch.randint(16, 200000, (_SEQ_LEN,), device=device, generator=gen, dtype=torch.int64)
    cu_full = torch.tensor([0, _SEQ_LEN], dtype=torch.int32, device=device)

    # Canonical QSA block indices & expanded routes [1025, 2051] (covers 256 blocks + +1 tail token 1024).
    base_blocks = torch.arange(QWEN38_QSA_BLOCK_TOPK, device=device, dtype=torch.int32).unsqueeze(0).expand(_SEQ_LEN, -1).contiguous()
    qpos_full = torch.arange(_SEQ_LEN, device=device, dtype=torch.int64)
    slen_full = torch.tensor([_SEQ_LEN], device=device, dtype=torch.int32)
    t2r_full = torch.zeros((_SEQ_LEN,), device=device, dtype=torch.int32)
    starts_full = torch.zeros((1,), device=device, dtype=torch.int64)
    routes_full = qwen38_qsa_ordered_expand_block_indices(
        base_blocks, qpos_full, slen_full, t2r_full,
        QWEN38_QSA_COMPRESS_RATIO, QWEN38_QSA_TOKEN_TOPK,
    )
    assert int(routes_full[-1, 1024].item()) == 1024 and int(routes_full[-1, 1025].item()) == -1

    def _split_gdn_tp4(hs_tok: torch.Tensor, *, diff: bool):
        lin_fn = _Q38LinearOp.apply if diff else qwen38_bf16_linear_forward
        qs, ks, vs, zs, bs, as_ = [], [], [], [], [], []
        for r in range(4):
            qkvz_r = lin_fn(hs_tok, w_gdn_qkvz[r])
            ba_r = lin_fn(hs_tok, w_gdn_ba[r])
            qr, kr, vr, zr = torch.split(qkvz_r, (512, 512, 1536, 1536), dim=-1)
            br, ar = torch.split(ba_r, (12, 12), dim=-1)
            qs.append(qr)
            ks.append(kr)
            vs.append(vr)
            zs.append(zr)
            bs.append(br)
            as_.append(ar)
        return (
            torch.cat(qs, dim=-1),
            torch.cat(ks, dim=-1),
            torch.cat(vs, dim=-1),
            torch.cat(zs, dim=-1),
            torch.cat(bs, dim=-1),
            torch.cat(as_, dim=-1),
        )

    w_gdn_o_tp4 = w_gdn_o.detach().view(H, 4, 1536).permute(1, 0, 2).contiguous()
    w_qsa_o_tp4 = w_qsa_o.detach().view(H, 4, 1536).permute(1, 0, 2).contiguous()

    def _rollout_ep4_moe(hs_tok: torch.Tensor) -> torch.Tensor:
        leaves = torch.empty((4, hs_tok.shape[0], H), device=device, dtype=torch.bfloat16)
        for ep_rank in range(4):
            elo, ehi = ep_rank * 128, (ep_rank + 1) * 128
            ilo, ihi = ep_rank * 160, (ep_rank + 1) * 160
            leaf_out, _, _, _ = qwen38_local_moe_forward(
                hs_tok,
                w_moe_router.detach(),
                w_moe_w13.detach()[elo:ehi].contiguous(),
                w_moe_w2.detach()[elo:ehi].contiguous(),
                w_sh_gate.detach()[ilo:ihi].contiguous(),
                w_sh_up.detach()[ilo:ihi].contiguous(),
                w_sh_down.detach()[:, ilo:ihi].contiguous(),
                w_sh_scalar.detach(),
                owner=ep_rank,
                max_tokens=4096,
            )
            leaves[ep_rank] = leaf_out
        return qwen38_attention_tp4_tree(leaves)

    def _rollout_tp4_head(hn_tok: torch.Tensor) -> torch.Tensor:
        shard_v = V // 4  # 62080
        shards = [
            matmul_persistent(hn_tok, w_head.detach()[r * shard_v : (r + 1) * shard_v].t(), block_k=128)
            for r in range(4)
        ]
        return torch.cat(shards, dim=-1)

    # --- 1. Rollout TP4/EP4 P (paged prefill N=1025) & D (paged decode @ 1023 -> 1024) ---
    with torch.no_grad():
        # Sublayer 0: GR + TP4 GDN Prefill P
        hs0_p, hyp0_p, inj0_p = _gr_premix(hyper0.detach(), tuple(p.detach() for p in gr_gdn))
        q_g, k_g, v_g, z_g, b_g, a_g = _split_gdn_tp4(hs0_p, diff=False)
        y_gdn_p = torch.cat((q_g, k_g, v_g), dim=-1).contiguous()
        gdn_core_p = chunk_synced.gdn_native_chunk_synced_fwd(
            q_g.contiguous().view(1, _SEQ_LEN, 16, 128),
            k_g.contiguous().view(1, _SEQ_LEN, 16, 128),
            v_g.contiguous().view(1, _SEQ_LEN, 48, 128),
            a_g.contiguous().unsqueeze(0), b_g.contiguous().unsqueeze(0),
            A_log38.detach(), dt_bias38.detach(), cu_seqlens=cu_full, chunk_size=64,
        )[0]
        gdn_normed_p = qwen35_zero_centered_rms_norm_forward(
            gdn_core_p.view(_SEQ_LEN, 24, 256), w_gdn_norm.detach(),
        ).view(_SEQ_LEN, 48, 128)
        gdn_gated_p = qwen38_qsa_apply_sigmoid_gate(gdn_normed_p, z_g.view(_SEQ_LEN, 48, 128)).view(_SEQ_LEN, 4, 1536)
        gdn_o_p, _ = qwen38_attention_output_projection(
            gdn_gated_p.permute(1, 0, 2).contiguous(), w_gdn_o_tp4,
        )
        hyper1_p = _gr_combine(gdn_o_p, hyp0_p, inj0_p)

        # Sublayer 1: GR + TP4 Paged QSA Prefill P (r_q=16)
        hs1_p, hyp1_p, inj1_p = _gr_premix(hyper1_p, tuple(p.detach() for p in gr_qsa))
        qg_p = torch.cat([qwen38_bf16_linear_forward(hs1_p, w.detach()) for w in w_qsa_qg], dim=-1)
        rk_p = qwen38_bf16_linear_forward(hs1_p, w_qsa_k.detach())
        v_qsa_p = qwen38_bf16_linear_forward(hs1_p, w_qsa_v.detach()).view(_SEQ_LEN, 2, 256)
        q_qsa_p, k_qsa_p, gate_qsa_p = qwen38_qsa_contiguous_qk_gate(
            qg_p, rk_p, cos38, sin38, w_qsa_qn.detach(), w_qsa_kn.detach(), eps=1e-6,
        )

        # Two scrambled KV caches (one per KV head 0/1) shared by TP ranks (0,1) and (2,3).
        qsa_caches_p = [
            _alloc_scrambled_kv_cache(_SEQ_LEN, 64, 1, 256, device=device, seed=3801 + kv_h, nan_k_tail=False)
            for kv_h in range(2)
        ]
        for kv_h in range(2):
            kc_h, vc_h, bt_h, _ = qsa_caches_p[kv_h]
            _scatter_kv_range(
                kc_h, vc_h, bt_h[0],
                k_qsa_p[:, kv_h : kv_h + 1].contiguous(),
                v_qsa_p[:, kv_h : kv_h + 1].contiguous(),
                0, _SEQ_LEN, 64,
            )
        qsa_rank_outs_p = torch.empty((4, _SEQ_LEN, 1536), device=device, dtype=torch.bfloat16)
        for r in range(4):
            kc_h, vc_h, bt_h, _ = qsa_caches_p[r // 2]
            out_r = torch.empty((_SEQ_LEN, 6, 256), device=device, dtype=torch.bfloat16)
            ok = try_qwen38_qsa_cute_paged_forward(
                q_qsa_p[:, r * 6 : (r + 1) * 6].contiguous(),
                kc_h, vc_h, routes_full, bt_h, t2r_full, out_r,
                gate=gate_qsa_p[:, r * 6 : (r + 1) * 6].contiguous(),
            )
            assert ok is True
            qsa_rank_outs_p[r] = out_r.view(_SEQ_LEN, 1536)
        qsa_o_p, _ = qwen38_attention_output_projection(qsa_rank_outs_p, w_qsa_o_tp4)
        hyper2_p = _gr_combine(qsa_o_p, hyp1_p, inj1_p)

        # Sublayer 2: GR + EP4 Local MoE + TP4 Tree + Final Norm + TP4 Head + Logprob
        hs2_p, hyp2_p, inj2_p = _gr_premix(hyper2_p, tuple(p.detach() for p in gr_moe))
        moe_o_p = _rollout_ep4_moe(hs2_p)
        hyper3_p = _gr_combine(moe_o_p, hyp2_p, inj2_p)
        h_sum_p = qwen38_attention_tp4_tree(hyper3_p.view(_SEQ_LEN, 4, H).permute(1, 0, 2).contiguous())
        hn_p = qwen35_zero_centered_rms_norm_forward(h_sum_p, w_final_norm.detach())
        logits_p = _rollout_tp4_head(hn_p)
        logits_p_tail = logits_p[-2:].clone()
        lp_p = qwen38_selected_logprobs(logits_p, labels)
        del logits_p

        # Rollout Paged Decode D across t = 1023 (j==63 Causal-WY inline commit) and t = 1024 (N=1025 +1 tail).
        gdn_tail_d = gdn_causal_wy_prefill_and_decode_step(
            y_gdn_p, a_g.contiguous(), b_g.contiguous(), A_log38.detach(), dt_bias38.detach(),
            num_k_heads=16, num_v_heads=48, chunk_size=64,
        )
        qsa_caches_d = [
            _alloc_scrambled_kv_cache(_SEQ_LEN, 64, 1, 256, device=device, seed=3811 + kv_h, nan_k_tail=False)
            for kv_h in range(2)
        ]
        for kv_h in range(2):
            kc_h, vc_h, bt_h, _ = qsa_caches_d[kv_h]
            _scatter_kv_range(
                kc_h, vc_h, bt_h[0],
                k_qsa_p[:, kv_h : kv_h + 1].contiguous(),
                v_qsa_p[:, kv_h : kv_h + 1].contiguous(),
                0, _SEQ_LEN - 2, 64,
            )
        t2r_d = torch.zeros((1,), device=device, dtype=torch.int32)
        blocks_d = base_blocks[:1].contiguous()

        logits_d_steps: list[torch.Tensor] = []
        lp_d_steps: list[torch.Tensor] = []
        for step_idx, t in enumerate((_SEQ_LEN - 2, _SEQ_LEN - 1)):
            cur_len = t + 1
            hs0_s, hyp0_s, inj0_s = _gr_premix(hyper0.detach()[t : t + 1], tuple(p.detach() for p in gr_gdn))
            _, _, _, z_s, _, _ = _split_gdn_tp4(hs0_s, diff=False)
            gdn_normed_s = qwen35_zero_centered_rms_norm_forward(
                gdn_tail_d[step_idx : step_idx + 1].view(1, 24, 256), w_gdn_norm.detach(),
            ).view(1, 48, 128)
            gdn_gated_s = qwen38_qsa_apply_sigmoid_gate(gdn_normed_s, z_s.view(1, 48, 128)).view(1, 4, 1536)
            gdn_o_s, _ = qwen38_attention_output_projection(
                gdn_gated_s.permute(1, 0, 2).contiguous(), w_gdn_o_tp4,
            )
            hyper1_s = _gr_combine(gdn_o_s, hyp0_s, inj0_s)

            hs1_s, hyp1_s, inj1_s = _gr_premix(hyper1_s, tuple(p.detach() for p in gr_qsa))
            qg_s = torch.cat([qwen38_bf16_linear_forward(hs1_s, w.detach()) for w in w_qsa_qg], dim=-1)
            rk_s = qwen38_bf16_linear_forward(hs1_s, w_qsa_k.detach())
            v_qsa_s = qwen38_bf16_linear_forward(hs1_s, w_qsa_v.detach()).view(1, 2, 256)
            q_qsa_s, k_qsa_s, gate_qsa_s = qwen38_qsa_contiguous_qk_gate(
                qg_s, rk_s, cos38[t : t + 1], sin38[t : t + 1],
                w_qsa_qn.detach(), w_qsa_kn.detach(), eps=1e-6,
            )
            for kv_h in range(2):
                kc_h, vc_h, bt_h, _ = qsa_caches_d[kv_h]
                _scatter_kv_range(
                    kc_h, vc_h, bt_h[0],
                    k_qsa_s[:, kv_h : kv_h + 1].expand(_SEQ_LEN, 1, 256),
                    v_qsa_s[:, kv_h : kv_h + 1].expand(_SEQ_LEN, 1, 256),
                    t, cur_len, 64,
                )
            routes_s = qwen38_qsa_ordered_expand_block_indices(
                blocks_d,
                torch.tensor([t], device=device, dtype=torch.int64),
                torch.tensor([cur_len], device=device, dtype=torch.int32),
                t2r_d, QWEN38_QSA_COMPRESS_RATIO, QWEN38_QSA_TOKEN_TOPK,
            )
            qsa_rank_outs_s = torch.empty((4, 1, 1536), device=device, dtype=torch.bfloat16)
            q_qsa_s_tp4 = q_qsa_s.view(4, 6, 256)
            gate_qsa_s_tp4 = gate_qsa_s.view(4, 6, 256)
            for r in range(4):
                kc_h, vc_h, bt_h, _ = qsa_caches_d[r // 2]
                out_r_s = torch.empty((1, 6, 256), device=device, dtype=torch.bfloat16)
                ok_s = try_qwen38_qsa_cute_paged_forward(
                    q_qsa_s_tp4[r].view(1, 6, 256),
                    kc_h, vc_h, routes_s, bt_h, t2r_d, out_r_s,
                    gate=gate_qsa_s_tp4[r].view(1, 6, 256),
                )
                assert ok_s is True
                qsa_rank_outs_s[r] = out_r_s.view(1, 1536)
            qsa_o_s, _ = qwen38_attention_output_projection(qsa_rank_outs_s, w_qsa_o_tp4)
            hyper2_s = _gr_combine(qsa_o_s, hyp1_s, inj1_s)

            hs2_s, hyp2_s, inj2_s = _gr_premix(hyper2_s, tuple(p.detach() for p in gr_moe))
            moe_o_s = _rollout_ep4_moe(hs2_s)
            hyper3_s = _gr_combine(moe_o_s, hyp2_s, inj2_s)
            h_sum_s = qwen38_attention_tp4_tree(hyper3_s.view(1, 4, H).permute(1, 0, 2).contiguous())
            hn_s = qwen35_zero_centered_rms_norm_forward(h_sum_s, w_final_norm.detach())
            logits_s = _rollout_tp4_head(hn_s)
            logits_d_steps.append(logits_s)
            lp_d_steps.append(qwen38_selected_logprobs(logits_s, labels[t : t + 1]))

        logits_d_tail = torch.cat(logits_d_steps, dim=0)
        lp_d_tail = torch.cat(lp_d_steps, dim=0)

    # --- 2. Training F (1-kernel CuTe O-proj + SavedQsaBody + Complete 512-Expert MoE + Backward) ---
    hs0_f, hyp0_f, inj0_f = _gr_premix(hyper0, gr_gdn)
    q_gf, k_gf, v_gf, z_gf, b_gf, a_gf = _split_gdn_tp4(hs0_f, diff=True)
    gdn_core_f = _Q38GdnCoreOp.apply(
        q_gf.contiguous().view(1, _SEQ_LEN, 16, 128),
        k_gf.contiguous().view(1, _SEQ_LEN, 16, 128),
        v_gf.contiguous().view(1, _SEQ_LEN, 48, 128),
        a_gf.contiguous(), b_gf.contiguous(), A_log38, dt_bias38, cu_full,
    )[0]
    gdn_normed_f = _Q38ZeroRmsNormOp.apply(
        gdn_core_f.view(_SEQ_LEN, 24, 256), w_gdn_norm,
    ).view(_SEQ_LEN, 48, 128)
    gdn_gated_f = _Q38SigmoidGateOp.apply(gdn_normed_f, z_gf.view(_SEQ_LEN, 48, 128)).view(_SEQ_LEN, 6144)
    gdn_o_f = _Q38FsdpOProjOp.apply(gdn_gated_f, w_gdn_o)
    hyper1_f = _gr_combine(gdn_o_f, hyp0_f, inj0_f)

    hs1_f, hyp1_f, inj1_f = _gr_premix(hyper1_f, gr_qsa)
    qg_f = torch.cat([_Q38LinearOp.apply(hs1_f, w) for w in w_qsa_qg], dim=-1).view(1, _SEQ_LEN, 12288)
    rk_f = _Q38LinearOp.apply(hs1_f, w_qsa_k).view(1, _SEQ_LEN, 512)
    v_qsa_f = _Q38LinearOp.apply(hs1_f, w_qsa_v).view(1, _SEQ_LEN, 512)
    routes_bwd = routes_full.view(1, _SEQ_LEN, -1)
    counts_bwd = (routes_bwd >= 0).sum(-1, dtype=torch.int32)
    qsa_gated_f = SavedQsaBody.apply(
        qg_f, rk_f, v_qsa_f,
        cos38.unsqueeze(0), sin38.unsqueeze(0),
        w_qsa_qn, w_qsa_kn,
        routes_bwd, counts_bwd, starts_full, slen_full, t2r_full, 1e-6,
    ).view(_SEQ_LEN, 6144)
    qsa_o_f = _Q38FsdpOProjOp.apply(qsa_gated_f, w_qsa_o)
    hyper2_f = _gr_combine(qsa_o_f, hyp1_f, inj1_f)

    hs2_f, hyp2_f, inj2_f = _gr_premix(hyper2_f, gr_moe)
    moe_o_f = _Q38CompleteMoeOp.apply(
        hs2_f, w_moe_router, w_moe_w13, w_moe_w2,
        w_sh_gate, w_sh_up, w_sh_down, w_sh_scalar,
    )
    hyper3_f = _gr_combine(moe_o_f, hyp2_f, inj2_f)
    # Explicit BF16 tree (s0 + s1) + (s2 + s3) matching qwen38_attention_tp4_tree.
    s0, s1, s2, s3 = hyper3_f.view(_SEQ_LEN, 4, H).unbind(dim=1)
    h_sum_f = (s0 + s1) + (s2 + s3)
    hn_f = _Q38ZeroRmsNormOp.apply(h_sum_f, w_final_norm)
    logits_f = _head_linear(hn_f, w_head)
    logits_f_tail = logits_f[-2:].detach().clone()
    lp_f = _InvariantSelectedLogprobs.apply(logits_f, labels)

    loss_weights = torch.linspace(-0.5, 0.5, _SEQ_LEN, device=device, dtype=torch.float32)
    (lp_f * loss_weights).sum().backward()
    torch.cuda.synchronize()

    # Exact 0-ULP P-D-F assertions on N=1025!
    assert torch.equal(logits_p_tail, logits_d_tail)
    assert torch.equal(logits_f_tail, logits_d_tail)
    assert torch.equal(logits_p_tail[-1:], logits_d_tail[-1:])
    assert torch.equal(lp_p, lp_f.detach())
    assert torch.equal(lp_p[-2:], lp_d_tail)
    assert torch.equal(lp_f.detach()[-1:], lp_d_tail[-1:])

    # SM100 path & backward finiteness assertions!
    assert gdn_fwd_calls == 2  # P and F
    assert gdn_dec_calls == _SEQ_LEN - 989
    assert gdn_bwd_calls == 1
    assert qsa_bwd_calls == 1
    checked_tensors = (
        hyper0,
        *gr_gdn, *w_gdn_qkvz, *w_gdn_ba, w_gdn_norm, w_gdn_o, A_log38, dt_bias38,
        *gr_qsa, *w_qsa_qg, w_qsa_k, w_qsa_v, w_qsa_qn, w_qsa_kn, w_qsa_o,
        *gr_moe, w_moe_router, w_moe_w13, w_moe_w2,
        w_sh_gate, w_sh_up, w_sh_down, w_sh_scalar,
        w_final_norm, w_head,
    )
    for idx, t in enumerate(checked_tensors):
        assert t.grad is not None, f"missing Qwen3.8 grad at index {idx}"
        assert torch.isfinite(t.grad).all(), f"non-finite Qwen3.8 grad at index {idx}"
    del logits_f
    torch.cuda.empty_cache()


@pytest.mark.gpu
@pytest.mark.sm100
@_REQUIRE_SM100
def test_gdn_cpr_pool_state_mode_fallback_prefill_and_decode_0ulp() -> None:
    """Dedicated fallback test preserving explicit ``state_mode='pool'`` CPR coverage across C=64 +1."""
    from invariant_kernel.kernels.gdn import (
        chunk_synced,
        cute_decode_fused,
        ops as gdn_ops,
    )

    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(20261211)
    seq_len, base_boundary, chunk_size = 129, 64, 64
    hk, hv, d = 4, 8, 128
    kd, vd = hk * d, hv * d

    y = torch.randn((seq_len, 2 * kd + vd), device=device, generator=gen, dtype=torch.bfloat16) * 0.2
    a = torch.randn((seq_len, hv), device=device, generator=gen, dtype=torch.bfloat16)
    b = torch.randn((seq_len, hv), device=device, generator=gen, dtype=torch.bfloat16)
    A_log = torch.empty((hv,), device=device, dtype=torch.float32).uniform_(-2.0, -0.3, generator=gen)
    dt_bias = torch.randn((hv,), device=device, generator=gen, dtype=torch.float32) * 0.05
    cu_full = torch.tensor([0, seq_len], dtype=torch.int32, device=device)

    with torch.no_grad():
        q = y[:, :kd].contiguous().view(1, seq_len, hk, d)
        k = y[:, kd : 2 * kd].contiguous().view(1, seq_len, hk, d)
        v = y[:, 2 * kd :].contiguous().view(1, seq_len, hv, d)
        out_pool = chunk_synced.gdn_native_chunk_synced_fwd(
            q,
            k,
            v,
            a.unsqueeze(0),
            b.unsqueeze(0),
            A_log,
            dt_bias,
            cu_seqlens=cu_full,
            chunk_size=chunk_size,
            state_mode="pool",
        )[0]
        out_mixed_pool = gdn_ops.gdn_native_chunk_synced_mixed(
            y, a, b, A_log, dt_bias, Hk=hk, Hv=hv, cu_seqlens=cu_full, state_mode="pool"
        )
        assert torch.equal(out_pool.reshape(seq_len, hv, d), out_mixed_pool.reshape(seq_len, hv, d))

        cu_base = torch.tensor([0, base_boundary], dtype=torch.int32, device=device)
        kn_0, g_0, beta_0 = chunk_synced.native_matched_prep(
            k[:, :base_boundary],
            a[:base_boundary].unsqueeze(0),
            b[:base_boundary].unsqueeze(0),
            A_log,
            dt_bias,
        )
        _, entry_0, _ = chunk_synced.chunk_boundary_states(
            None,
            kn_0,
            v[:, :base_boundary],
            g_0.view(1, base_boundary, hv),
            beta_0.view(1, base_boundary, hv),
            cu_base,
            chunk_size,
            output_final_state=True,
            lens=[base_boundary],
            cu_fla=cu_base,
        )
        ssm_state = torch.zeros((4, hv, d, d), dtype=torch.float32, device=device)
        entry_state = torch.zeros((2, hv, d, d), dtype=torch.float32, device=device)
        entry_state[1] = entry_0[0].float()
        ssm_state[2] = entry_state[1].to(torch.bfloat16).to(torch.float32)

        k_buf = torch.zeros((2, chunk_size, hk, d), dtype=torch.bfloat16, device=device)
        v_buf = torch.zeros((2, chunk_size, hv, d), dtype=torch.bfloat16, device=device)
        g_buf = torch.zeros((2, chunk_size, hv), dtype=torch.bfloat16, device=device)
        b_buf = torch.zeros((2, chunk_size, hv), dtype=torch.bfloat16, device=device)
        pos = torch.tensor([0, base_boundary], dtype=torch.int64, device=device)
        state_idx = torch.tensor([2], dtype=torch.int32, device=device)
        rows = torch.tensor([1], dtype=torch.int64, device=device)

        tail_outs: list[torch.Tensor] = []
        for t in range(base_boundary, seq_len):
            step_out = cute_decode_fused.maybe_cute_decode_fused(
                y[t : t + 1],
                a[t : t + 1],
                b[t : t + 1],
                A_log,
                dt_bias,
                ssm_state=ssm_state,
                state_indices=state_idx,
                rows=rows,
                pos=pos,
                k_buf=k_buf,
                v_buf=v_buf,
                g_buf=g_buf,
                b_buf=b_buf,
            )
            assert step_out is not None
            if t >= seq_len - 2:
                tail_outs.append(step_out[0].clone())
            if (t + 1) % chunk_size == 0:
                kn_c, g_c, beta_c = chunk_synced.native_matched_prep(
                    k_buf[1:2], g_buf[1:2], b_buf[1:2], A_log, dt_bias
                )
                _, final_c, _ = chunk_synced.chunk_boundary_states(
                    None,
                    kn_c,
                    v_buf[1:2],
                    g_c.view(1, chunk_size, hv),
                    beta_c.view(1, chunk_size, hv),
                    cu_base,
                    chunk_size,
                    initial_state=entry_state[1:2],
                    output_final_state=True,
                    lens=[chunk_size],
                    cu_fla=cu_base,
                )
                entry_state[1] = final_c[0].float()
                ssm_state[2] = entry_state[1].to(torch.bfloat16).to(torch.float32)

        assert torch.equal(out_pool[-2:], torch.stack(tail_outs, dim=0))
