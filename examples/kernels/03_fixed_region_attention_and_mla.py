#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Standalone SM100 0-ULP example: Fixed-Region (R=512) Gated FA4 & Absorbed Sparse MLA.

Populates shuffled `page_size = 64` paged KV caches at `L = 1025` (`2 * 512 + 1` fixed regions)
and verifies `torch.equal` (`0-ULP`) across:
  1. Gated Fixed-Region FA4 (`16Q / 2KV, D = 256`):
     `varlen` (training) == `paged_prefill` == `paged_decode` (outputs + FP32 LSE) + `.backward()`
  2. Absorbed Sparse MLA (`H = 16, D_nope = 512, D_rope = 64, K_top = 513`):
     `absorbed_sparse_mla` (contiguous training) == `absorbed_sparse_mla_paged` (prefill & T=1 decode)
     + `.backward()`
"""

from __future__ import annotations

import math

import torch

from invariant_kernel import ops


def _scatter_kv_to_shuffled_pages(
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    page_size: int,
    gen: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Scatter contiguous `[L, H_kv, D]` KV into a shuffled `[num_pages, page_size, H_kv, D]` cache."""
    seq_len, num_kv_heads, head_dim = k.shape
    num_pages = (seq_len + page_size - 1) // page_size
    perm = torch.randperm(num_pages + 4, generator=gen, dtype=torch.int32)[:num_pages].to(k.device)

    k_cache = torch.zeros(
        (num_pages + 4, page_size, num_kv_heads, head_dim), dtype=k.dtype, device=k.device
    )
    v_cache = torch.zeros_like(k_cache)
    for logical_idx in range(num_pages):
        start = logical_idx * page_size
        end = min(seq_len, start + page_size)
        phys_page = int(perm[logical_idx].item())
        k_cache[phys_page, : end - start].copy_(k[start:end])
        v_cache[phys_page, : end - start].copy_(v[start:end])
    return k_cache, v_cache, perm.unsqueeze(0).contiguous()


def _build_causal_sparse_topk(seq_len: int, k_top: int, device: torch.device) -> torch.Tensor:
    """Build deterministic causal sparse `topk_indices [L, K_top]` (`-1` where `pos + 1 < K_top`)."""
    rows: list[torch.Tensor] = []
    for pos in range(seq_len):
        avail = pos + 1
        if avail <= k_top:
            valid = torch.arange(avail, dtype=torch.int32)
            pad = torch.full((k_top - avail,), -1, dtype=torch.int32)
            rows.append(torch.cat([valid, pad], dim=0))
        else:
            # Always include position 0, recent window, and strided anchors across all 3 R=512 regions.
            stride_idx = torch.linspace(0, pos, steps=k_top, dtype=torch.float64).long().to(torch.int32)
            rows.append(stride_idx)
    return torch.stack(rows, dim=0).to(device=device).contiguous()


def main() -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (10, 0):
        raise RuntimeError("This example requires an NVIDIA SM100 (B200) GPU.")

    device = torch.device("cuda:0")
    gen = torch.Generator(device="cpu").manual_seed(2026)

    # L = 1025 = 2 * 512 + 1 spans two full R=512 KV regions plus a 1-token third region.
    seq_len = 1025
    page_size = 64
    cu_seqlens = torch.tensor([0, seq_len], dtype=torch.int32, device=device)
    seqused_k = torch.tensor([seq_len], dtype=torch.int32, device=device)

    # -------------------------------------------------------------------------
    # Part 1: Fixed-Region (R=512) Gated FA4 (16Q / 2KV, D=256)
    # -------------------------------------------------------------------------
    q = (
        torch.randn((seq_len, 16, 256), generator=gen, dtype=torch.float32)
        .mul(0.3)
        .bfloat16()
        .to(device)
        .requires_grad_(True)
    )
    k = (
        torch.randn((seq_len, 2, 256), generator=gen, dtype=torch.float32)
        .mul(0.3)
        .bfloat16()
        .to(device)
        .requires_grad_(True)
    )
    v = (
        torch.randn((seq_len, 2, 256), generator=gen, dtype=torch.float32)
        .mul(0.3)
        .bfloat16()
        .to(device)
        .requires_grad_(True)
    )
    gate = (
        torch.randn((seq_len, 16, 256), generator=gen, dtype=torch.float32)
        .bfloat16()
        .to(device)
        .requires_grad_(True)
    )

    out_varlen, lse_varlen = ops.gated_fixed_region_attention_varlen(
        q, k, v, gate, cu_seqlens, region_size=512, return_lse=True
    )
    out_varlen.float().square().mean().backward()
    for name, grad in (("q", q.grad), ("k", k.grad), ("v", v.grad), ("gate", gate.grad)):
        assert grad is not None and torch.isfinite(grad).all(), f"Invalid FA4 gradient for {name}"

    k_cache, v_cache, page_table = _scatter_kv_to_shuffled_pages(
        k.detach(), v.detach(), page_size=page_size, gen=gen
    )
    out_paged_prefill, lse_paged_prefill = ops.gated_fixed_region_attention_paged_prefill(
        q.detach(),
        k_cache,
        v_cache,
        gate.detach(),
        cu_seqlens,
        seqused_k,
        page_table,
        region_size=512,
        return_lse=True,
    )
    max_kv_capacity = page_table.shape[1] * page_size
    out_paged_decode, lse_paged_decode = ops.gated_fixed_region_attention_paged_decode(
        q.detach()[-1:].unsqueeze(0),
        k_cache,
        v_cache,
        gate.detach()[-1:].unsqueeze(0),
        page_table,
        seqused_k,
        max_kv_len=max_kv_capacity,
        region_size=512,
        return_lse=True,
    )

    assert torch.equal(
        out_varlen.detach(), out_paged_prefill
    ), "FA4 varlen vs paged_prefill output drifted!"
    assert torch.equal(
        lse_varlen.detach(), lse_paged_prefill
    ), "FA4 varlen vs paged_prefill FP32 LSE drifted!"
    assert torch.equal(
        out_varlen.detach()[-1:], out_paged_decode.squeeze(0)
    ), "FA4 varlen last token vs explicit split-KV paged_decode drifted!"
    assert torch.equal(
        lse_varlen.detach()[-1:], lse_paged_decode.reshape(1, 16)
    ), "FA4 varlen last-token LSE vs paged_decode LSE drifted!"

    # -------------------------------------------------------------------------
    # Part 2: Absorbed Sparse MLA (H=16, D_nope=512, D_rope=64, K_top=513)
    # -------------------------------------------------------------------------
    num_mla_heads, d_nope, d_rope, k_top = 16, 512, 64, 513
    sm_scale = 1.0 / math.sqrt(d_nope + d_rope)
    q_nope = (
        torch.randn((seq_len, num_mla_heads, d_nope), generator=gen, dtype=torch.float32)
        .mul(0.25)
        .bfloat16()
        .to(device)
        .requires_grad_(True)
    )
    q_pe = (
        torch.randn((seq_len, num_mla_heads, d_rope), generator=gen, dtype=torch.float32)
        .mul(0.25)
        .bfloat16()
        .to(device)
        .requires_grad_(True)
    )
    kv_latent = (
        torch.randn((seq_len, d_nope + d_rope), generator=gen, dtype=torch.float32)
        .mul(0.25)
        .bfloat16()
        .to(device)
        .requires_grad_(True)
    )
    topk_indices = _build_causal_sparse_topk(seq_len, k_top, device)

    out_mla_train, lse_mla_train = ops.absorbed_sparse_mla(
        q_nope,
        q_pe,
        kv_latent,
        topk_indices,
        sm_scale=sm_scale,
        cu_seqlens_q=cu_seqlens,
        cu_seqlens_k=cu_seqlens,
        return_lse=True,
    )
    out_mla_train.float().square().mean().backward()
    for name, grad in (
        ("q_nope", q_nope.grad),
        ("q_pe", q_pe.grad),
        ("kv_latent", kv_latent.grad),
    ):
        assert grad is not None and torch.isfinite(grad).all(), f"Invalid MLA gradient for {name}"

    mla_cache_4d, _, mla_block_table = _scatter_kv_to_shuffled_pages(
        kv_latent.detach().unsqueeze(1),
        kv_latent.detach().unsqueeze(1),
        page_size=page_size,
        gen=gen,
    )
    mla_cache = mla_cache_4d.squeeze(2).contiguous()

    out_mla_paged, lse_mla_paged = ops.absorbed_sparse_mla_paged(
        q_nope.detach(),
        q_pe.detach(),
        mla_cache,
        mla_block_table,
        seqused_k,
        topk_indices,
        sm_scale=sm_scale,
        return_lse=True,
    )
    out_mla_decode, lse_mla_decode = ops.absorbed_sparse_mla_paged(
        q_nope.detach()[-1:],
        q_pe.detach()[-1:],
        mla_cache,
        mla_block_table,
        seqused_k,
        topk_indices[-1:],
        sm_scale=sm_scale,
        return_lse=True,
    )

    assert torch.equal(
        out_mla_train.detach(), out_mla_paged
    ), "Sparse MLA contiguous vs paged prefill drifted!"
    assert torch.equal(
        lse_mla_train.detach(), lse_mla_paged
    ), "Sparse MLA contiguous vs paged FP32 LSE drifted!"
    assert torch.equal(
        out_mla_train.detach()[-1:], out_mla_decode
    ), "Sparse MLA contiguous vs single-token split-KV decode drifted!"
    assert torch.equal(
        lse_mla_train.detach()[-1:], lse_mla_decode
    ), "Sparse MLA contiguous vs single-token decode LSE drifted!"

    print(
        "[PASS 0-ULP] 03_fixed_region_attention_and_mla: "
        f"L={seq_len} FA4(varlen==paged_prefill==paged_decode)=0-ULP "
        "MLA(contiguous==paged==decode)=0-ULP backward=OK"
    )


if __name__ == "__main__":
    main()
