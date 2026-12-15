# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""CPU contracts and SM100 0-ULP / BF16-rounding / empty-expert / stride tests for Gemma 4 MoE."""

from __future__ import annotations

import importlib.util

import pytest
import torch

from _shared.numerics import cosine_f64 as _cosine_f64, diff_bits as _diff_bits
from invariant_kernel.integrations.transformers.gemma4.invariant_moe import _fixed_route_hf_reference
from invariant_kernel.kernels.common.arch import is_sm100
from invariant_kernel.kernels.gemma4.moe import moe as _gemma4_moe


def _has_quack_cutlass() -> bool:
    return (
        _gemma4_moe._HAS_QUACK_SM100
        and importlib.util.find_spec("quack") is not None
        and importlib.util.find_spec("cutlass") is not None
    )


def _has_sm100_quack() -> bool:
    return torch.cuda.is_available() and is_sm100() and _has_quack_cutlass()


def _poison_cuda_allocator(megabytes: int = 128) -> None:
    elems = (megabytes * 1024 * 1024) // 2
    poison = torch.full((elems,), float("nan"), device="cuda", dtype=torch.bfloat16)
    torch.cuda.synchronize()
    del poison


def _reference_4acc_combine(sorted_rows: torch.Tensor, order: torch.Tensor, top_k: int) -> torch.Tensor:
    slots = torch.empty_like(sorted_rows)
    slots[order.long()] = sorted_rows
    slots_3d = slots.view(-1, top_k, sorted_rows.shape[1]).float()
    if top_k == 8:
        v = [slots_3d[:, i] for i in range(8)]
        total = (((v[0] + v[4]) + (v[1] + v[5])) + (v[2] + v[6])) + (v[3] + v[7])
        return total.to(torch.bfloat16)
    a = [torch.zeros_like(slots_3d[:, 0]) for _ in range(4)]
    for j in range(top_k):
        a[j % 4] = a[j % 4] + slots_3d[:, j]
    return (((a[0] + a[1]) + a[2]) + a[3]).to(torch.bfloat16)


# ---------------------------------------------------------------------------
# CPU Contracts
# ---------------------------------------------------------------------------


def test_backward_weight_alignment_validation_cpu() -> None:
    if not _has_quack_cutlass():
        pytest.skip("SM100 and QuACK required")
    from invariant_kernel.kernels.common.moe import backward_weight as _bwd_weight

    with pytest.raises(ValueError, match="must be BF16"):
        _bwd_weight._validate_aligned_bf16(torch.empty((4, 8), dtype=torch.float32))
    with pytest.raises(ValueError, match="aligned contiguous"):
        _bwd_weight._validate_aligned_bf16(torch.empty((4, 16), dtype=torch.bfloat16)[:, ::2])
    with pytest.raises(ValueError, match="aligned contiguous"):
        _bwd_weight._validate_aligned_bf16(torch.empty((4, 10), dtype=torch.bfloat16))
    unaligned_1d = torch.empty((17,), dtype=torch.bfloat16)
    unaligned = unaligned_1d[1:].view(2, 8)
    assert unaligned.is_contiguous() and unaligned.data_ptr() % 16 != 0
    with pytest.raises(ValueError, match="aligned contiguous"):
        _bwd_weight._validate_aligned_bf16(unaligned)


def test_gemma4_gather_backward_validation_cpu() -> None:
    if not _has_quack_cutlass():
        pytest.skip("SM100 and QuACK required")
    from invariant_kernel.kernels.gemma4.moe import backward_gather as _gemma4_bwd_gather

    saved = (
        torch.empty((2, 8), dtype=torch.bfloat16),
        torch.empty((4, 12, 8), dtype=torch.bfloat16),
        torch.empty((4, 8, 6), dtype=torch.bfloat16),
        torch.empty((2, 2), dtype=torch.float32),
    )
    ids = torch.zeros((2, 2), dtype=torch.int32)
    grad = torch.ones_like(saved[0])
    assert _gemma4_bwd_gather.gemma4_moe_gather_backward(saved, (False,) * 4, grad, ids) == (None,) * 4
    for bad_chunk in (0, -1, True):
        with pytest.raises(ValueError, match="positive integer"):
            _gemma4_bwd_gather.gemma4_moe_gather_backward(saved, (True,) * 4, grad, ids, token_chunk=bad_chunk)
    with pytest.raises(ValueError, match="requires CUDA"):
        _gemma4_bwd_gather.gemma4_moe_gather_backward(saved, (True,) * 4, grad, ids)


# ---------------------------------------------------------------------------
# SM100 GPU 0-ULP, BF16 Rounding Order, Empty Experts & Stride Tests
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.gate1
@pytest.mark.skipif(not _has_sm100_quack(), reason="SM100 and QuACK required")
def test_backward_weight_bf16_chunk_rounding_and_empty_experts() -> None:
    from invariant_kernel.kernels.common.moe import backward_weight as _bwd_weight

    torch.manual_seed(4042)
    E, M_dim, N_dim, K_dim = 8, 256, 256, 64
    # Active experts: 0 and 3 (32 rows each); empty experts: 1, 2, 4, 5, 6, 7.
    counts = [32, 0, 0, 32, 0, 0, 0, 0]
    cu = torch.tensor([0, 32, 32, 32, 64, 64, 64, 64, 64], device="cuda", dtype=torch.int32)
    total = int(cu[-1].item())
    token_pool = 80
    token_indices = torch.randperm(token_pool, device="cuda", dtype=torch.int32)[:total].contiguous()

    a_rows = torch.randint(-4, 5, (total, M_dim), device="cuda", dtype=torch.int32).to(torch.bfloat16)
    b_rows = torch.randint(-4, 5, (total, N_dim), device="cuda", dtype=torch.int32).to(torch.bfloat16)
    a_pool = torch.randint(-4, 5, (token_pool, M_dim), device="cuda", dtype=torch.int32).to(torch.bfloat16)
    b_pool = torch.randint(-4, 5, (token_pool, N_dim), device="cuda", dtype=torch.int32).to(torch.bfloat16)

    _poison_cuda_allocator(64)

    # 1. grouped_weight_gradient_add_ (overwrite=True clears NaN on empty experts; overwrite=False keeps sentinel)
    acc = torch.full((E, M_dim, N_dim), float("nan"), device="cuda", dtype=torch.float32)
    _bwd_weight.grouped_weight_gradient_add_(a_rows, b_rows, cu, acc, overwrite=True)
    assert torch.isfinite(acc).all()
    for e in range(E):
        if counts[e] == 0:
            assert int((acc[e].view(torch.int32) != 0).sum().item()) == 0
        else:
            s, t = int(cu[e].item()), int(cu[e + 1].item())
            ref = (a_rows[s:t].float().T @ b_rows[s:t].float()).to(torch.bfloat16).float()
            assert _diff_bits(acc[e], ref) == 0

    sentinel = 3.25
    acc.fill_(sentinel)
    _bwd_weight.grouped_weight_gradient_add_(a_rows, b_rows, cu, acc, overwrite=False)
    for e in range(E):
        if counts[e] == 0:
            assert _diff_bits(acc[e], torch.full_like(acc[e], sentinel)) == 0
        else:
            s, t = int(cu[e].item()), int(cu[e + 1].item())
            ref = (a_rows[s:t].float().T @ b_rows[s:t].float()).to(torch.bfloat16).float() + sentinel
            assert _diff_bits(acc[e], ref) == 0

    # 2. BF16-round-before-FP32-add contract check:
    # Chunk sum 257.0 rounds to 256.0 in BF16 (mantissa 8 bits -> ULP=2 at 256), so 256.0 + 1.0 == 257.0
    # (whereas unrounded FP32 accumulation would give 257.0 + 1.0 == 258.0).
    a_exact = torch.zeros((total, M_dim), device="cuda", dtype=torch.bfloat16)
    b_exact = torch.zeros((total, N_dim), device="cuda", dtype=torch.bfloat16)
    a_exact[:32, 0] = 1.0
    b_exact[:32, 0] = 8.0
    b_exact[0, 0] = 9.0  # sum over 32 rows = 31 * 8 + 9 = 257.0
    acc_round = torch.ones((E, M_dim, N_dim), device="cuda", dtype=torch.float32)
    _bwd_weight.grouped_weight_gradient_add_(a_exact, b_exact, cu, acc_round, overwrite=False)
    assert float(acc_round[0, 0, 0].item()) == 257.0

    # 3. grouped_weight_gradient_gather_add_ (transpose_out=True, shape [E, N_dim, M_dim])
    acc_g = torch.full((E, N_dim, M_dim), float("nan"), device="cuda", dtype=torch.float32)
    _bwd_weight.grouped_weight_gradient_gather_add_(
        b_rows, a_pool, token_indices, cu, acc_g, overwrite=True, use_tma_gather=False,
    )
    assert torch.isfinite(acc_g).all()
    for e in range(E):
        if counts[e] == 0:
            assert int((acc_g[e].view(torch.int32) != 0).sum().item()) == 0
        else:
            s, t = int(cu[e].item()), int(cu[e + 1].item())
            idx = token_indices[s:t].long()
            ref = (b_rows[s:t].float().T @ a_pool[idx].float()).to(torch.bfloat16).float()
            assert _diff_bits(acc_g[e], ref) == 0

    # 4. grouped_weight_gradient_ab_gather_add_ (transpose_out=False, shape [E, M_dim, N_dim])
    acc_ab = torch.full((E, M_dim, N_dim), sentinel, device="cuda", dtype=torch.float32)
    _bwd_weight.grouped_weight_gradient_ab_gather_add_(
        a_pool, b_rows, token_indices, cu, acc_ab, overwrite=False, use_tma_gather=False,
    )
    for e in range(E):
        if counts[e] == 0:
            assert _diff_bits(acc_ab[e], torch.full_like(acc_ab[e], sentinel)) == 0
        else:
            s, t = int(cu[e].item()), int(cu[e + 1].item())
            idx = token_indices[s:t].long()
            ref = (a_pool[idx].float().T @ b_rows[s:t].float()).to(torch.bfloat16).float() + sentinel
            assert _diff_bits(acc_ab[e], ref) == 0

    # 5. CUDA fail-closed alignment checks
    unaligned_1d = torch.empty((total * M_dim + 1,), device="cuda", dtype=torch.bfloat16)
    a_unaligned = unaligned_1d[1:].view(total, M_dim)
    with pytest.raises(ValueError, match="aligned contiguous"):
        _bwd_weight.grouped_weight_gradient_add_(a_unaligned, b_rows, cu, acc)
    a_bad_stride = torch.empty((total, M_dim + 4), device="cuda", dtype=torch.bfloat16)[:, :M_dim]
    with pytest.raises(ValueError, match="aligned contiguous"):
        _bwd_weight.grouped_weight_gradient_add_(a_bad_stride, b_rows, cu, acc)


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.gate1
@pytest.mark.skipif(not _has_sm100_quack(), reason="SM100 and QuACK required")
def test_gemma4_moe_backward_empty_experts_m0_chunked_unaligned_and_rounding() -> None:
    from invariant_kernel.kernels.gemma4.moe import (
        backward as _gemma4_bwd,
        backward_gather as _gemma4_bwd_gather,
    )

    torch.manual_seed(4043)
    E, K, H, I = (
        _gemma4_moe.GEMMA4_26B_MOE_NUM_EXPERTS,
        _gemma4_moe.GEMMA4_26B_MOE_TOP_K,
        _gemma4_moe.GEMMA4_26B_MOE_HIDDEN_SIZE,
        _gemma4_moe.GEMMA4_26B_MOE_INTERMEDIATE_SIZE,
    )
    w13 = (torch.randn((E, 2 * I, H), device="cuda", dtype=torch.bfloat16) * (H ** -0.5))
    w2 = (torch.randn((E, H, I), device="cuda", dtype=torch.bfloat16) * (I ** -0.5))

    _poison_cuda_allocator(128)

    # 1. M=0 across forward_with_state, backward, and backward_from_state.
    x0 = torch.empty((0, H), device="cuda", dtype=torch.bfloat16)
    dy0 = torch.empty((0, H), device="cuda", dtype=torch.bfloat16)
    wts0 = torch.empty((0, K), device="cuda", dtype=torch.float32)
    ids0 = torch.empty((0, K), device="cuda", dtype=torch.int32)
    y0, st0 = _gemma4_moe.gemma4_moe_forward_with_state(x0, w13, w2, wts0, ids0)
    assert y0.shape == (0, H) and y0.dtype == torch.bfloat16
    for grads0 in (
        _gemma4_bwd_gather.gemma4_moe_gather_backward((x0, w13, w2, wts0), (True,) * 4, dy0, ids0),
        _gemma4_bwd_gather.gemma4_moe_gather_backward_from_state(st0, dy0, dw_dtype=torch.bfloat16),
    ):
        dx0, dw13_0, dw2_0, dr0 = grads0
        assert dx0.shape == (0, H) and dr0.shape == (0, K)
        assert int((dw13_0.view(torch.int16) != 0).sum().item()) == 0
        assert int((dw2_0.view(torch.int16) != 0).sum().item()) == 0

    # 2. Extreme empty experts: only experts 0..7 active (120 experts 8..127 have 0 tokens).
    M = 32
    x = torch.randn((M, H), device="cuda", dtype=torch.bfloat16)
    dy = torch.randn((M, H), device="cuda", dtype=torch.bfloat16)
    ids = torch.arange(K, device="cuda", dtype=torch.int32).unsqueeze(0).expand(M, -1).contiguous()
    wts = torch.softmax(torch.randn((M, K), device="cuda", dtype=torch.float32), dim=-1)

    _poison_cuda_allocator(64)
    y_state, state = _gemma4_moe.gemma4_moe_forward_with_state(x, w13, w2, wts, ids)
    y_fwd = _gemma4_moe.gemma4_26b_a4b_complete_expert_forward(x, w13, w2, wts, ids)
    assert _diff_bits(y_state, y_fwd) == 0

    grads_rec = _gemma4_bwd_gather.gemma4_moe_gather_backward((x, w13, w2, wts), (True,) * 4, dy, ids)
    grads_st = _gemma4_bwd_gather.gemma4_moe_gather_backward_from_state(state, dy, dw_dtype=torch.bfloat16)
    for idx, (gr, gs) in enumerate(zip(grads_rec, grads_st, strict=True)):
        assert _diff_bits(gr, gs) == 0, f"Gemma4 backward vs state mismatch grad[{idx}]"

    dx_g, dw13_g, dw2_g, dr_g = grads_rec
    assert int((dw13_g[8:].view(torch.int16) != 0).sum().item()) == 0
    assert int((dw2_g[8:].view(torch.int16) != 0).sum().item()) == 0

    # Compare against HF ATen GeGLU autograd reference and unfused gemma4_moe_route_vjp.
    x_hf = x.detach().clone().requires_grad_(True)
    w13_hf = w13.detach().clone().requires_grad_(True)
    w2_hf = w2.detach().clone().requires_grad_(True)
    wts_hf = wts.detach().clone().requires_grad_(True)
    y_hf = _fixed_route_hf_reference(x_hf, w13_hf, w2_hf, wts_hf, ids)
    hf_grads = torch.autograd.grad(y_hf, (x_hf, w13_hf, w2_hf, wts_hf), dy)
    for name, c, r in (
        ("dx", dx_g, hf_grads[0]),
        ("dw13_active", dw13_g[:8], hf_grads[1][:8]),
        ("dw2_active", dw2_g[:8], hf_grads[2][:8]),
        ("droute", dr_g, hf_grads[3]),
    ):
        assert _cosine_f64(c, r) >= 0.9999, f"Gemma4 HF cosine too low for {name}"

    unfused_grads = _gemma4_bwd.gemma4_moe_route_vjp((x, w13, w2, wts), (True,) * 4, dy, ids)
    for name, c, r in (
        ("dx", dx_g, unfused_grads[0]),
        ("dw13_active", dw13_g[:8], unfused_grads[1][:8]),
        ("dw2_active", dw2_g[:8], unfused_grads[2][:8]),
        ("droute", dr_g, unfused_grads[3]),
    ):
        assert _cosine_f64(c, r) >= 0.9999, f"Gemma4 unfused route_vjp cosine too low for {name}"

    # 3. Chunked backward: chunk 0 hits experts 0..7, chunk 1 hits experts 120..127 (8..119 empty in both).
    ids_chk = torch.empty((M, K), device="cuda", dtype=torch.int32)
    ids_chk[:16] = torch.arange(K, device="cuda", dtype=torch.int32)
    ids_chk[16:] = torch.arange(120, 128, device="cuda", dtype=torch.int32)
    _poison_cuda_allocator(64)
    grads_unchk = _gemma4_bwd_gather.gemma4_moe_gather_backward((x, w13, w2, wts), (True,) * 4, dy, ids_chk)
    grads_chk = _gemma4_bwd_gather.gemma4_moe_gather_backward(
        (x, w13, w2, wts), (True,) * 4, dy, ids_chk, token_chunk=16, direct_accumulation=True,
    )
    assert int((grads_chk[1][8:120].view(torch.int16) != 0).sum().item()) == 0
    assert int((grads_chk[2][8:120].view(torch.int16) != 0).sum().item()) == 0
    assert _diff_bits(grads_chk[0], grads_unchk[0]) == 0
    assert _diff_bits(grads_chk[3], grads_unchk[3]) == 0
    for sl in (slice(0, 8), slice(120, 128)):
        assert _cosine_f64(grads_chk[1][sl], grads_unchk[1][sl]) >= 0.9999
        assert _cosine_f64(grads_chk[2][sl], grads_unchk[2][sl]) >= 0.9999

    # 4. Non-contiguous padded-stride dy and contiguous-but-unaligned dy match contiguous at 0-ULP.
    dy_wide = torch.full((M, H + 16), float("nan"), device="cuda", dtype=torch.bfloat16)
    dy_nc = dy_wide[:, :H]
    dy_nc.copy_(dy)
    dy_1d = torch.empty((M * H + 1,), device="cuda", dtype=torch.bfloat16)
    dy_unaligned = dy_1d[1:].view(M, H)
    dy_unaligned.copy_(dy)
    assert not dy_nc.is_contiguous()
    assert dy_unaligned.is_contiguous() and dy_unaligned.data_ptr() % 16 != 0

    for label, dy_var in (("padded_stride", dy_nc), ("contiguous_unaligned", dy_unaligned)):
        got_rec = _gemma4_bwd_gather.gemma4_moe_gather_backward((x, w13, w2, wts), (True,) * 4, dy_var, ids)
        got_st = _gemma4_bwd_gather.gemma4_moe_gather_backward_from_state(state, dy_var, dw_dtype=torch.bfloat16)
        for idx, (a, b) in enumerate(zip(got_rec, grads_rec, strict=True)):
            assert _diff_bits(a, b) == 0, f"Gemma4 rec {label} grad[{idx}] mismatch"
        for idx, (a, b) in enumerate(zip(got_st, grads_st, strict=True)):
            assert _diff_bits(a, b) == 0, f"Gemma4 state {label} grad[{idx}] mismatch"
