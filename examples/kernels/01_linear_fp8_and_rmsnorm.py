#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Standalone SM100 0-ULP example: BF16 Linear, FP8 W8A8 Linear, and RMSNorm.

Demonstrates batch-size invariance (`bs=1` solo decode vs `bs=129` `+1` prime batch)
with `torch.equal` (`0-ULP`), standard PyTorch `state_dict()` compatibility on
`invariant_kernel.nn` modules, and autograd `.backward()` on 1x NVIDIA B200.
"""

from __future__ import annotations

import torch

from invariant_kernel import nn, ops


def main() -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (10, 0):
        raise RuntimeError("This example requires an NVIDIA SM100 (B200) GPU.")

    device = torch.device("cuda:0")
    torch.manual_seed(2026)

    # Prime +1 batch size M=129 ensures bs=1 and bs=129 take distinct tile schedules
    # while sharing sequential UMMA_K=16 BF16->FP32 accumulation and fixed per-row norms.
    batch_size, in_features, out_features = 129, 2048, 2560
    x = (torch.randn(batch_size, in_features, device=device, dtype=torch.float32) * 0.25).bfloat16()
    residual = (
        torch.randn(batch_size, in_features, device=device, dtype=torch.float32) * 0.25
    ).bfloat16()

    # 1. BF16 Linear: bs=1 == bs=129[:1] (0-ULP) + drop-in nn.InvariantLinear state_dict
    ref_linear = torch.nn.Linear(
        in_features, out_features, bias=True, device=device, dtype=torch.bfloat16
    )
    inv_linear = nn.InvariantLinear(
        in_features, out_features, bias=True, device=device, dtype=torch.bfloat16
    )
    inv_linear.load_state_dict(ref_linear.state_dict(), strict=True)

    y_bf16_bs1 = ops.bf16_linear(x[:1], inv_linear.weight, inv_linear.bias)
    y_bf16_bsn = inv_linear(x)
    assert torch.equal(y_bf16_bs1, y_bf16_bsn[:1]), "BF16 Linear violated 0-ULP batch invariance!"

    # 2. FP8 W8A8 Linear (1x128 UE8M0 act, 128x128 UE8M0 weight):
    #    Lean CuTe small-M (M=1) == DeepGEMM fp8_gemm_nt (M=129) AND STE == pre-quantized tuple.
    inv_fp8 = nn.InvariantFP8Linear(in_features, out_features).to(
        device=device, dtype=torch.bfloat16
    )
    with torch.no_grad():
        inv_fp8.weight.copy_(ref_linear.weight)

    y_fp8_bs1 = ops.fp8_linear(x[:1], inv_fp8.weight)
    y_fp8_bsn = ops.fp8_linear(x, inv_fp8.weight)
    assert torch.equal(y_fp8_bs1, y_fp8_bsn[:1]), "FP8 W8A8 Linear violated 0-ULP batch invariance!"

    w_fp8, w_scale = ops.fp8_quantize_weight_128x128(inv_fp8.weight.detach())
    y_fp8_prequant = ops.fp8_linear(x, (w_fp8, w_scale))
    assert torch.equal(y_fp8_bsn, y_fp8_prequant), "Pre-quantized FP8 Linear drifted from STE path!"

    # 3. RMSNorm & Fused Add+RMSNorm (D=2048 in SM100_RMS_NORM_WIDTHS):
    norm_std = nn.InvariantRMSNorm(in_features, eps=1e-6, zero_centered=False).to(
        device=device, dtype=torch.bfloat16
    )
    norm_zc = nn.InvariantRMSNorm(in_features, eps=1e-6, zero_centered=True).to(
        device=device, dtype=torch.bfloat16
    )
    assert torch.equal(norm_std(x[:1]), norm_std(x)[:1]), "RMSNorm violated 0-ULP batch invariance!"
    assert torch.equal(
        norm_zc(x[:1]), norm_zc(x)[:1]
    ), "Zero-centered RMSNorm violated 0-ULP batch invariance!"

    normed_fused, added_out = ops.fused_add_rms_norm(x, residual, norm_std.weight, eps=1e-6)
    added_ref = (x + residual).bfloat16()
    normed_ref = ops.rms_norm(added_ref, norm_std.weight, eps=1e-6)
    assert torch.equal(added_out, added_ref), "fused_add_rms_norm residual sum drifted!"
    assert torch.equal(normed_fused, normed_ref), "fused_add_rms_norm output drifted from add+rms_norm!"

    # 4. Autograd backward verification across norm -> BF16 linear + FP8 STE linear
    x_grad = x.detach().clone().requires_grad_(True)
    res_grad = residual.detach().clone().requires_grad_(True)
    h_norm, _ = ops.fused_add_rms_norm(x_grad, res_grad, norm_std.weight, eps=1e-6)
    loss = (inv_linear(h_norm) + ops.fp8_linear(h_norm, inv_fp8.weight)).float().square().mean()
    loss.backward()

    for name, grad in (
        ("x", x_grad.grad),
        ("residual", res_grad.grad),
        ("norm.weight", norm_std.weight.grad),
        ("linear.weight", inv_linear.weight.grad),
        ("fp8_linear.weight", inv_fp8.weight.grad),
    ):
        assert grad is not None and torch.isfinite(grad).all(), f"Invalid gradient for {name}"

    print(
        "[PASS 0-ULP] 01_linear_fp8_and_rmsnorm: "
        "bf16_linear=0-ULP fp8_linear=0-ULP rms_norm=0-ULP fused_add_rms_norm=0-ULP backward=OK"
    )


if __name__ == "__main__":
    main()
