#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Standalone SM100 0-ULP example: Causal-WY GDN (C=64) Prefill == Decode == Train (P == D == F).

Evaluates an irregular `T = 193` (`3 * 64 + 1` `+1` tail) Gated DeltaNet sequence three ways:
  - (F) Packed varlen training forward (`ops.causal_wy_gdn`) + SM100 `tcgen05` `.backward()`
  - (P) `C=64`-aligned multi-chunk prefill (`[0:128]` then `[128:193]`, `ops.causal_wy_gdn_prefill`)
  - (D) Mid-chunk prefill `[0:61]` + 132 token-by-token paged decode steps (`ops.causal_wy_gdn_decode_step`)
        crossing three inline `j == 63` chunk-boundary commits (`t = 63, 127, 191`) + `+1` tail

Asserts `torch.equal(out_F, out_P)` and `torch.equal(out_F, out_D)` (`0-ULP`), plus SM100 CuTe
`ops.causal_conv1d` forward/backward on 1x NVIDIA B200.
"""

from __future__ import annotations

import torch

from invariant_kernel import nn, ops


def main() -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (10, 0):
        raise RuntimeError("This example requires an NVIDIA SM100 (B200) GPU.")

    device = torch.device("cuda:0")
    torch.manual_seed(2026)

    # Qwen3.5 GDN head geometry: Hk=16, Hv=32, D=128 -> mixed QKV width = (2*16 + 32)*128 = 8192.
    # T = 193 = 3 * 64 + 1 exercises three full C=64 chunks plus a +1 unaligned open tail.
    total_tokens = 193
    hk, hv, head_dim = 16, 32, 128
    mixed_dim = (2 * hk + hv) * head_dim

    cu_full = torch.tensor([0, total_tokens], dtype=torch.int32, device=device)

    # 1. SM100 CuTe varlen causal_conv1d (W=4, SiLU) -> produces mixed QKV activations
    conv_mod = nn.InvariantCausalConv1d(mixed_dim, kernel_size=4, bias=False, activation="silu").to(
        device=device, dtype=torch.bfloat16
    )
    raw_qkv = (
        torch.randn(total_tokens, mixed_dim, device=device, dtype=torch.float32).mul(0.2).bfloat16()
    ).requires_grad_(True)
    mixed = conv_mod(raw_qkv, cu_seqlens=cu_full)

    # verify bs-independent varlen conv1d matches single-sequence conv1d at 0-ULP
    mixed_unpacked = ops.causal_conv1d(
        raw_qkv.detach(), conv_mod.weight.detach(), activation="silu"
    )
    assert torch.equal(mixed.detach(), mixed_unpacked), "causal_conv1d varlen vs dense drifted!"

    a = (
        torch.randn(total_tokens, hv, device=device, dtype=torch.float32)
        .mul(0.25)
        .bfloat16()
        .requires_grad_(True)
    )
    b = (
        torch.randn(total_tokens, hv, device=device, dtype=torch.float32)
        .mul(0.25)
        .bfloat16()
        .requires_grad_(True)
    )
    # GDN checkpoints store A_log in exact FP32.
    a_log = (
        torch.empty(hv, device=device, dtype=torch.float32)
        .uniform_(-2.5, -0.4)
        .requires_grad_(True)
    )
    dt_bias = (
        torch.randn(hv, device=device, dtype=torch.float32)
        .mul(0.05)
        .bfloat16()
        .requires_grad_(True)
    )

    # 2. (F) Training varlen forward + SM100 CuTe backward across causal_conv1d + causal_wy_gdn
    out_f = ops.causal_wy_gdn(
        mixed, a, b, a_log, dt_bias, Hk=hk, Hv=hv, cu_seqlens=cu_full
    )
    loss = out_f.float().square().mean()
    loss.backward()
    for name, grad in (
        ("raw_qkv", raw_qkv.grad),
        ("conv.weight", conv_mod.weight.grad),
        ("a", a.grad),
        ("b", b.grad),
        ("A_log", a_log.grad),
        ("dt_bias", dt_bias.grad),
    ):
        assert grad is not None and torch.isfinite(grad).all(), f"Invalid gradient for {name}"

    mixed_det = mixed.detach()
    a_det, b_det = a.detach(), b.detach()
    a_log_det, dt_bias_det = a_log.detach(), dt_bias.detach()

    # 3. (P) C=64-aligned chunked / prefix-cached prefill: [0:128] -> [128:193]
    #    Slot 0 is reserved as the CUDA-Graph null padding row; active sequence uses slot 1.
    e_prefill = torch.zeros((2, hv, head_dim, head_dim), dtype=torch.float32, device=device)
    st_prefill = ops.CausalWyDecodeState.allocate(
        2, Hk=hk, Hv=hv, device=device, e_pool=e_prefill
    )
    slot_i64 = torch.tensor([1], dtype=torch.int64, device=device)
    has_init = torch.tensor([1], dtype=torch.int32, device=device)

    out_p1, _ = ops.causal_wy_gdn_prefill(
        mixed_det[:128],
        a_det[:128],
        b_det[:128],
        a_log_det,
        dt_bias_det,
        cu_seqlens=torch.tensor([0, 128], dtype=torch.int32, device=device),
        Hk=hk,
        Hv=hv,
        state=st_prefill,
        e_pool=e_prefill,
        state_rows=slot_i64,
        tail_rows=slot_i64,
    )
    out_p2, _ = ops.causal_wy_gdn_prefill(
        mixed_det[128:],
        a_det[128:],
        b_det[128:],
        a_log_det,
        dt_bias_det,
        cu_seqlens=torch.tensor([0, total_tokens - 128], dtype=torch.int32, device=device),
        Hk=hk,
        Hv=hv,
        state=st_prefill,
        e_pool=e_prefill,
        state_rows=slot_i64,
        tail_rows=slot_i64,
        has_initial_state=has_init,
    )
    out_p = torch.cat([out_p1, out_p2], dim=0)
    assert torch.equal(out_f.detach(), out_p), "Chunked prefill (P) drifted from training (F)!"

    # 4. (D) Mid-chunk prefill [0:61] + 132 single-token decode steps crossing j==63 three times
    cut = 61
    e_decode = torch.zeros((2, hv, head_dim, head_dim), dtype=torch.float32, device=device)
    st_decode = ops.CausalWyDecodeState.allocate(
        2, Hk=hk, Hv=hv, device=device, e_pool=e_decode
    )
    out_d_head, _ = ops.causal_wy_gdn_prefill(
        mixed_det[:cut],
        a_det[:cut],
        b_det[:cut],
        a_log_det,
        dt_bias_det,
        cu_seqlens=torch.tensor([0, cut], dtype=torch.int32, device=device),
        Hk=hk,
        Hv=hv,
        state=st_decode,
        e_pool=e_decode,
        state_rows=slot_i64,
        tail_rows=slot_i64,
    )
    assert int(st_decode.pos[1].item()) == cut
    slot_i32 = slot_i64.to(torch.int32)
    decode_steps = [
        ops.causal_wy_gdn_decode_step(
            mixed_det[t : t + 1],
            a_det[t : t + 1],
            b_det[t : t + 1],
            a_log_det,
            dt_bias_det,
            state=st_decode,
            e_pool=e_decode,
            tail_rows=slot_i64,
            state_rows=slot_i32,
            pos_table=st_decode.pos,
            advance_pos=True,
        )
        for t in range(cut, total_tokens)
    ]
    out_d = torch.cat([out_d_head, *decode_steps], dim=0)

    assert torch.equal(out_f.detach(), out_d), "Paged decode (D) drifted from training (F)!"
    assert torch.equal(e_prefill[1], e_decode[1]), "Inter-chunk FP32 state E_pool drifted!"

    print(
        "[PASS 0-ULP] 02_causal_wy_gdn_p_d_f: "
        f"T={total_tokens} (3*64+1) F==P=0-ULP F==D=0-ULP E_state=0-ULP conv1d+gdn_backward=OK"
    )


if __name__ == "__main__":
    main()
