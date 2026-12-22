#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Standalone SM100 0-ULP example: Skewed-Routing SwiGLU MoE & Chunked Selected LM Head.

Verifies two key RL invariants on 1x NVIDIA B200:
  1. Routed SwiGLU MoE (`E = 256, K = 8, H = 2048, I = 512`):
     Under realistic power-law skewed expert load (plus exact logit ties broken by
     deterministic ascending expert ID in `ops.ordered_topk`), `M = 1` solo decode
     matches `M = 2500` (`> quack_cutoff = 2048` grouped-GEMM prefill/training) at
     `0-ULP` (`torch.equal`) in both BF16 (`ops.swiglu_moe`) and FP8 W8A8
     (`ops.fp8_swiglu_moe`), with autograd `.backward()`.
  2. Chunked Selected Log-Prob LM Head (`V = 248320, T = 513, chunk_size = 128`):
     `ops.chunked_selected_lm_head` matches `ops.selected_logprobs(ops.bf16_linear(h, w), y)`
     bit-for-bit (`0-ULP`) without ever allocating the full `[T, V]` logits tensor. Requesting
     per-row entropy and `sum(p^2)` keeps those bits; both metrics come out of the same
     exp-sum pass and do not depend on the chunk size.
"""

from __future__ import annotations

import torch

from invariant_kernel import nn, ops


def main() -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (10, 0):
        raise RuntimeError("This example requires an NVIDIA SM100 (B200) GPU.")

    device = torch.device("cuda:0")
    torch.manual_seed(2026)

    # -------------------------------------------------------------------------
    # Part 1: Skewed-Routing SwiGLU MoE (M=1 small-M vs M=2500 grouped-GEMM)
    # -------------------------------------------------------------------------
    num_tokens, hidden_size, inter_size = 2500, 2048, 512
    num_experts, top_k = 256, 8

    hidden = (
        torch.randn(num_tokens, hidden_size, device=device, dtype=torch.float32)
        .mul(0.2)
        .bfloat16()
    )
    # Power-law expert popularity bias + exact logit tie on token 0 (experts 3 and 17)
    expert_popularity = torch.arange(1, num_experts + 1, device=device, dtype=torch.float32).pow(
        -0.75
    ) * 3.0
    router_logits = (
        torch.randn(num_tokens, num_experts, device=device, dtype=torch.float32) * 0.5
        + expert_popularity.unsqueeze(0)
    ).bfloat16()
    max_val = (router_logits[0].max().float() + 1.0).bfloat16()
    router_logits[0, 17] = max_val
    router_logits[0, 3] = max_val

    topk_weights_1, topk_ids_1 = ops.ordered_topk(router_logits[:1], top_k)
    topk_weights_n, topk_ids_n = ops.ordered_topk(router_logits, top_k)
    if not torch.equal(topk_ids_1, topk_ids_n[:1]):
        raise RuntimeError("ordered_topk ids violated batch invariance!")
    if not torch.equal(topk_weights_1, topk_weights_n[:1]):
        raise RuntimeError("ordered_topk weights violated batch invariance!")
    if not torch.allclose(
        topk_weights_n.sum(dim=-1), torch.ones(num_tokens, device=device)
    ):
        raise RuntimeError("ordered_topk weights must sum to 1.0!")
    # Ascending expert-ID tie-break puts expert 3 ahead of expert 17 on exact tie.
    if int(topk_ids_1[0, 0].item()) != 3 or int(topk_ids_1[0, 1].item()) != 17:
        raise RuntimeError(
            f"Expected ascending expert-ID tie-break [3, 17], got {topk_ids_1[0, :2].tolist()}!"
        )

    moe_bf16 = nn.InvariantSwiGLUMoE(
        hidden_size, inter_size, num_experts, fp8_w8a8=False
    ).to(device=device, dtype=torch.bfloat16)
    torch.nn.init.normal_(moe_bf16.w13_weight, mean=0.0, std=0.02)
    torch.nn.init.normal_(moe_bf16.w2_weight, mean=0.0, std=0.02)

    out_bf16_m1 = ops.swiglu_moe(
        hidden[:1], moe_bf16.w13_weight, moe_bf16.w2_weight, topk_weights_n[:1], topk_ids_n[:1]
    )
    out_bf16_mn = moe_bf16(hidden, topk_weights_n, topk_ids_n)
    if not torch.equal(out_bf16_m1, out_bf16_mn[:1]):
        raise RuntimeError(
            "BF16 SwiGLU MoE drifted between M=1 decode and M=2500 QuACK grouped-GEMM!"
        )

    # FP8 W8A8 SwiGLU MoE: swapped-AB CuTe small-M (M=1) == DeepGEMM grouped FP8 (M=2500)
    out_fp8_m1 = ops.fp8_swiglu_moe(
        hidden[:1], moe_bf16.w13_weight, moe_bf16.w2_weight, topk_weights_n[:1], topk_ids_n[:1]
    )
    out_fp8_mn = ops.fp8_swiglu_moe(
        hidden, moe_bf16.w13_weight, moe_bf16.w2_weight, topk_weights_n, topk_ids_n
    )
    if not torch.equal(out_fp8_m1, out_fp8_mn[:1]):
        raise RuntimeError(
            "FP8 SwiGLU MoE drifted between M=1 CuTe small-M and M=2500 DeepGEMM grouped!"
        )

    w13_q, w2_q = ops.fp8_prepare_moe_weights(
        moe_bf16.w13_weight.detach(), moe_bf16.w2_weight.detach()
    )
    out_fp8_prequant = ops.fp8_swiglu_moe(
        hidden[:1], w13_q, w2_q, topk_weights_n[:1], topk_ids_n[:1]
    )
    if not torch.equal(out_fp8_m1, out_fp8_prequant):
        raise RuntimeError("Pre-quantized FP8 MoE drifted from STE!")

    # Backward check on BF16 + FP8 STE MoE
    h_grad = hidden[:64].detach().clone().requires_grad_(True)
    tw_grad = topk_weights_n[:64].detach().clone().requires_grad_(True)
    moe_loss = (
        moe_bf16(h_grad, tw_grad, topk_ids_n[:64])
        + ops.fp8_swiglu_moe(
            h_grad, moe_bf16.w13_weight, moe_bf16.w2_weight, tw_grad, topk_ids_n[:64]
        )
    ).float().square().mean()
    moe_loss.backward()
    for name, grad in (
        ("hidden", h_grad.grad),
        ("topk_weights", tw_grad.grad),
        ("w13_weight", moe_bf16.w13_weight.grad),
        ("w2_weight", moe_bf16.w2_weight.grad),
    ):
        if grad is None or not bool(torch.isfinite(grad).all()):
            raise RuntimeError(f"Invalid MoE gradient for {name}")

    # -------------------------------------------------------------------------
    # Part 2: Chunked Selected Log-Prob LM Head (V=248320, T=513, chunk_size=128)
    # -------------------------------------------------------------------------
    seq_tokens, vocab_size = 513, 248320
    lm_head = nn.InvariantChunkedLMHead(hidden_size, vocab_size, chunk_size=128).to(
        device=device, dtype=torch.bfloat16
    )
    torch.nn.init.normal_(lm_head.weight, mean=0.0, std=0.02)

    h_lm = hidden[:seq_tokens].detach().clone().requires_grad_(True)
    labels = torch.randint(0, vocab_size, (seq_tokens,), device=device, dtype=torch.int64)
    temperatures = torch.full((seq_tokens,), 0.8, device=device, dtype=torch.float32)

    logp_chunked = lm_head(h_lm, labels, temperatures=temperatures)
    with torch.no_grad():
        full_logits = ops.bf16_linear(h_lm.detach(), lm_head.weight.detach())
        logp_full = ops.selected_logprobs(full_logits, labels, temperatures=temperatures)

    if not torch.equal(logp_chunked.detach(), logp_full):
        raise RuntimeError(
            "chunked_selected_lm_head drifted from bf16_linear + selected_logprobs!"
        )

    # Entropy and sum(p^2) ride the exp-sum pass that normalizes the log-probabilities.
    logp_aux, entropy, sum_pi_squared = lm_head(
        h_lm,
        labels,
        temperatures=temperatures,
        calculate_entropy=True,
        calculate_sum_pi_squared=True,
    )
    with torch.no_grad():
        _, entropy_rechunked, sum_pi_squared_rechunked = lm_head(
            h_lm,
            labels,
            temperatures=temperatures,
            chunk_size=64,
            calculate_entropy=True,
            calculate_sum_pi_squared=True,
        )
        scaled = (full_logits.float() / temperatures.unsqueeze(-1)).double()
        ref_logp = scaled - torch.logsumexp(scaled, dim=-1, keepdim=True)
        ref_entropy = -(ref_logp.exp() * ref_logp).sum(dim=-1)
        ref_sum_pi_squared = (2.0 * ref_logp).exp().sum(dim=-1)
    if not torch.equal(logp_aux.detach(), logp_full):
        raise RuntimeError("Requesting entropy changed the selected log-probabilities!")
    if not torch.equal(entropy.detach(), entropy_rechunked) or not torch.equal(
        sum_pi_squared.detach(), sum_pi_squared_rechunked
    ):
        raise RuntimeError("entropy / sum(p^2) depend on the chunk size!")
    if float((entropy.detach().double() - ref_entropy).abs().max()) > 1e-4:
        raise RuntimeError("Same-pass entropy drifted from the FP64 reference!")
    if float((sum_pi_squared.detach().double() / ref_sum_pi_squared - 1.0).abs().max()) > 1e-4:
        raise RuntimeError("Same-pass sum(p^2) drifted from the FP64 reference!")

    # PPO-style loss with an entropy bonus: one backward through the joint VJP.
    (-logp_aux.mean() - 0.01 * entropy.mean()).backward()
    if h_lm.grad is None or not bool(torch.isfinite(h_lm.grad).all()):
        raise RuntimeError("Invalid gradient for h_lm!")
    if lm_head.weight.grad is None or not bool(torch.isfinite(lm_head.weight.grad).all()):
        raise RuntimeError("Invalid gradient for lm_head.weight!")

    print(
        "[PASS 0-ULP] 04_moe_and_chunked_logprobs: "
        "MoE(M=1==M=2500 BF16 & FP8)=0-ULP chunked_lm_head(V=248320)=0-ULP "
        "entropy/sum_pi_squared=chunk-invariant backward=OK"
    )


if __name__ == "__main__":
    main()
