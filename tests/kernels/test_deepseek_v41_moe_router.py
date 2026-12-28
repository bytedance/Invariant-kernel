# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Gate 1/2/3 verification for DeepSeek-V4.1 Dual Interleaved RoPE, VL-Aware
``sqrtsoftplus`` Top-6 Router, ``swiglu_limit=10.0`` Pure-FP8 MoE, Shared Expert,
and Canonical ``K=6`` EP-Tree (1-GPU & 2-GPU SymmP2P).
"""

from __future__ import annotations

import functools
import math
import os
import socket

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from invariant_kernel.kernels.common.fp8.moe import (
    fp8_moe_prepare_expert_weights,
    sm100_fp8_combine_k6_ep_tree,
    sm100_fp8_swiglu_moe_autograd,
    sm100_fp8_swiglu_moe_forward,
    sm100_fp8_swiglu_moe_forward_routed,
)
from invariant_kernel.kernels.common.fp8.moe_backward import (
    sm100_fp8_swiglu_moe_backward,
)
from invariant_kernel.kernels.common.fp8.quant import (
    dequant_fp8_weight_blocks,
    fp8_quantize_act_1x128,
)
from invariant_kernel.kernels.common.fp8.shared_expert import (
    fp8_shared_silu_mul_quant_packed_ue8m0,
)
from invariant_kernel.kernels.common.fp8.small_m_cute import (
    sm100_fp8_small_m_routed_cute,
)
from invariant_kernel.kernels.common.moe.ep_all2all import (
    ep_all2all_moe,
    ep_all2all_moe_forward,
)
from invariant_kernel.kernels.deepseek_v41.ep_tree import (
    dsv41_canonical_bf16_tree_reduce,
    dsv41_combine_k6_ep_tree,
)
from invariant_kernel.kernels.deepseek_v41.router_rope import (
    DSV41_COMPRESS_ROPE_THETA,
    DSV41_HIDDEN_SIZE,
    DSV41_NORM_TOPK_EPS,
    DSV41_NUM_EXPERTS,
    DSV41_ROPE_DIM,
    DSV41_ROUTED_SCALING_FACTOR,
    DSV41_SWA_ROPE_THETA,
    DSV41_TOP_K,
    DSV41_YARN_BETA_FAST,
    DSV41_YARN_BETA_SLOW,
    DSV41_YARN_FACTOR,
    DSV41_YARN_ORIGINAL_MAX_POS,
    dsv41_active_checkpoint_frame,
    dsv41_apply_trailing_rope,
    dsv41_build_dual_rope_caches,
    dsv41_build_rope_cos_sin_cache,
    dsv41_build_rope_inv_freq,
    dsv41_interleaved_rope,
    dsv41_interleaved_rope_forward,
    dsv41_lookup_checkpoint_router_topk,
    dsv41_noaux_tc_routing,
    dsv41_router_logits,
    dsv41_store_checkpoint_router_topk,
    dsv41_topk_router,
)


def _require_sm100() -> None:
    if not torch.cuda.is_available():
        pytest.skip("SM100 CUDA required")
    cap = torch.cuda.get_device_capability(torch.cuda.current_device())
    if cap[0] < 10:
        pytest.skip("SM100 CUDA required")


def _diff_bits(a: torch.Tensor, b: torch.Tensor) -> int:
    assert a.shape == b.shape, f"shape mismatch: {a.shape} vs {b.shape}"
    assert a.dtype == b.dtype, f"dtype mismatch: {a.dtype} vs {b.dtype}"
    if a.dtype in (torch.bfloat16, torch.float16):
        return int((a.contiguous().view(torch.int16) != b.contiguous().view(torch.int16)).sum().item())
    if a.dtype == torch.float32:
        return int((a.contiguous().view(torch.int32) != b.contiguous().view(torch.int32)).sum().item())
    return int((a != b).sum().item())


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    denom = float(af.norm() * bf.norm())
    if denom == 0.0:
        return 1.0 if float((af - bf).abs().max()) == 0.0 else 0.0
    return float(torch.dot(af, bf) / denom)


# ---------------------------------------------------------------------------
# Independent pure-PyTorch reference oracles
# ---------------------------------------------------------------------------


def _ref_interleaved_rope_fp32(
    x: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    *,
    inverse: bool = False,
) -> torch.Tensor:
    was_2d = x.ndim == 2
    x3 = x.unsqueeze(1) if was_2d else x
    half = x3.shape[-1] // 2
    cs = cos_sin_cache.index_select(0, positions.to(torch.int64)).to(torch.float32)
    cos = cs[:, :half].unsqueeze(1)
    sin = cs[:, half:].unsqueeze(1)
    if inverse:
        sin = -sin
    xf = x3.to(torch.float32)
    x0 = xf[..., 0::2]
    x1 = xf[..., 1::2]
    y0 = x0 * cos - x1 * sin
    y1 = x1 * cos + x0 * sin
    out = torch.stack((y0, y1), dim=-1).reshape_as(x3).to(x.dtype)
    return out.squeeze(1) if was_2d else out


def _ref_router_sqrtsoftplus_fp64(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    bias_vl: torch.Tensor | None,
    image_mask: torch.Tensor | None,
    *,
    top_k: int = DSV41_TOP_K,
    norm_topk_prob: bool = True,
    routed_scaling_factor: float = DSV41_ROUTED_SCALING_FACTOR,
    gate_temp: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    logits = (x.to(torch.float64) @ weight.to(torch.float64).t()) / float(gate_temp)
    # Exact FP64 softplus with threshold=20.0
    sp = torch.where(logits > 20.0, logits, torch.log1p(torch.exp(logits.clamp(max=20.0))))
    scores = torch.sqrt(sp)
    choice = scores.clone()
    if bias_vl is not None and image_mask is not None:
        b_txt = bias.to(torch.float64) if bias is not None else torch.zeros_like(bias_vl, dtype=torch.float64)
        b_row = torch.where(image_mask.reshape(-1, 1), bias_vl.to(torch.float64), b_txt)
        choice = choice + b_row
    elif bias is not None:
        choice = choice + bias.to(torch.float64)
    # Deterministic ascending tie-break via stable sort on (-choice, idx).
    idx_list = []
    for row in choice.cpu().tolist():
        ranked = sorted(range(len(row)), key=lambda i: (-row[i], i))[:top_k]
        idx_list.append(ranked)
    indices = torch.tensor(idx_list, device=x.device, dtype=torch.int32)
    weights = scores.gather(1, indices.to(torch.int64))
    if norm_topk_prob and top_k > 1:
        weights = weights / (weights.sum(dim=-1, keepdim=True) + DSV41_NORM_TOPK_EPS)
    weights = weights * float(routed_scaling_factor)
    return logits.to(torch.float32), weights.to(torch.float32), indices


def _ref_clamped_swiglu_moe_fp32(
    x: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    swiglu_limit: float,
) -> torch.Tensor:
    m, h = x.shape
    k = topk_ids.shape[1]
    inter = w2.shape[2]
    out = torch.zeros((m, h), device=x.device, dtype=torch.float32)
    xf = x.to(torch.float32)
    w13f = w13.to(torch.float32)
    w2f = w2.to(torch.float32)
    wf = topk_weights.to(torch.float32)
    for t in range(m):
        acc = torch.zeros((h,), device=x.device, dtype=torch.float32)
        for j in range(k):
            e = int(topk_ids[t, j].item())
            if e < 0:
                continue
            gu = xf[t] @ w13f[e].t()
            g = gu[:inter]
            u = gu[inter:]
            if swiglu_limit > 0.0:
                g = g.clamp(max=swiglu_limit)
                u = u.clamp(min=-swiglu_limit, max=swiglu_limit)
            act = F.silu(g) * u
            y = act @ w2f[e].t()
            acc = acc + y * wf[t, j]
        out[t] = acc
    return out.to(torch.bfloat16)


def _ref_combine_k6_ep_tree_exact(
    y_rows: torch.Tensor,
    inv_perm: torch.Tensor | None,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    num_experts: int,
    ep_tree_leaves: int,
    shared_leaves: torch.Tensor | None = None,
) -> torch.Tensor:
    """Independent leaf-by-leaf FP32/BF16 binary-tree oracle matching ``dsv41_combine_k6_ep_tree``."""
    m, k = topk_ids.shape
    assert k == 6
    routed_2d = y_rows.reshape(-1, y_rows.shape[-1])
    h = routed_2d.shape[1]
    dev = routed_2d.device
    e_per_leaf = num_experts // ep_tree_leaves
    leaf_tensors: list[torch.Tensor] = []
    for leaf in range(ep_tree_leaves):
        leaf_out = torch.zeros((m, h), dtype=torch.bfloat16, device=dev)
        for t in range(m):
            ps = []
            for j in range(6):
                e = int(topk_ids[t, j].item())
                idx = int(inv_perm[t * 6 + j].item()) if inv_perm is not None else (t * 6 + j)
                if 0 <= e < num_experts and idx >= 0 and (e // e_per_leaf) == leaf:
                    val = routed_2d[idx].to(torch.float32) * float(topk_weights[t, j].item())
                else:
                    val = torch.zeros((h,), dtype=torch.float32, device=dev)
                ps.append(val)
            acc = ((ps[0] + ps[1]) + (ps[2] + ps[3])) + (ps[4] + ps[5])
            acc = torch.where(acc == 0.0, torch.zeros_like(acc), acc)
            b = acc.to(torch.bfloat16)
            if shared_leaves is not None:
                b = (b.to(torch.float32) + shared_leaves[leaf, t].to(torch.float32)).to(torch.bfloat16)
            leaf_out[t] = b
        leaf_tensors.append(leaf_out)
    return dsv41_canonical_bf16_tree_reduce(leaf_tensors)


def _dequant_fp8_expert_weights(w_q: torch.Tensor, w_s: torch.Tensor, n: int, k: int) -> torch.Tensor:
    return dequant_fp8_weight_blocks(w_q, w_s, dtype=torch.bfloat16)


# ---------------------------------------------------------------------------
# CPU Contract & Unit Tests (run under pytest --contract with 0 GPU)
# ---------------------------------------------------------------------------


def test_dsv41_dual_rope_cpu_tables_bit_exact() -> None:
    """Verify CPU-FP32 (cos, sin) tables match VeOmni formula bit-for-bit for SWA & YaRN."""
    seqlen = 512
    swa, comp = dsv41_build_dual_rope_caches(max_position_embeddings=seqlen, device="cpu")
    assert swa.shape == (seqlen, DSV41_ROPE_DIM)
    assert comp.shape == (seqlen, DSV41_ROPE_DIM)
    assert swa.dtype == torch.float32 and comp.dtype == torch.float32

    # Independent SWA reference (theta=10000, no YaRN)
    pos = torch.arange(seqlen, dtype=torch.float32)
    inv_swa = 1.0 / (DSV41_SWA_ROPE_THETA ** (torch.arange(0, DSV41_ROPE_DIM, 2, dtype=torch.float32) / DSV41_ROPE_DIM))
    f_swa = pos[:, None] * inv_swa[None, :]
    ref_swa = torch.cat((f_swa.cos(), f_swa.sin()), dim=-1)
    assert _diff_bits(swa, ref_swa) == 0

    # Independent YaRN reference (theta=160000, orig=65536, factor=16, beta_fast=32, beta_slow=1)
    base = DSV41_COMPRESS_ROPE_THETA
    dim = DSV41_ROPE_DIM
    inv_c = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    low = max(math.floor(dim * math.log(DSV41_YARN_ORIGINAL_MAX_POS / (DSV41_YARN_BETA_FAST * 2.0 * math.pi)) / (2.0 * math.log(base))), 0)
    high = min(math.ceil(dim * math.log(DSV41_YARN_ORIGINAL_MAX_POS / (DSV41_YARN_BETA_SLOW * 2.0 * math.pi)) / (2.0 * math.log(base))), dim - 1)
    ramp = ((torch.arange(dim // 2, dtype=torch.float32) - low) / max(high - low, 1e-3)).clamp(0.0, 1.0)
    smooth = 1.0 - ramp
    inv_c = inv_c / DSV41_YARN_FACTOR * (1.0 - smooth) + inv_c * smooth
    assert _diff_bits(
        dsv41_build_rope_inv_freq(
            dim,
            base,
            original_max_position_embeddings=DSV41_YARN_ORIGINAL_MAX_POS,
            factor=DSV41_YARN_FACTOR,
            beta_fast=DSV41_YARN_BETA_FAST,
            beta_slow=DSV41_YARN_BETA_SLOW,
        ),
        inv_c,
    ) == 0
    f_comp = pos[:, None] * inv_c[None, :]
    ref_comp = torch.cat((f_comp.cos(), f_comp.sin()), dim=-1)
    assert _diff_bits(comp, ref_comp) == 0


def test_dsv41_checkpoint_router_topk_cache_cpu() -> None:
    """Verify weak-keyed Pass-1 checkpoint topk_ids cache packs E=384 as uint16 and E<=256 as uint8."""

    class _DummyFrame:
        pass

    mode, frame_none = dsv41_active_checkpoint_frame()
    assert mode == 0 and frame_none is None

    frame = _DummyFrame()
    idx_384 = torch.tensor([[0, 5, 128, 255, 256, 383], [10, 20, 30, 300, 350, 380]], dtype=torch.int32)
    dsv41_store_checkpoint_router_topk(frame, 42, idx_384, num_experts=384)
    got_384 = dsv41_lookup_checkpoint_router_topk(frame, 42)
    assert got_384 is not None
    assert got_384.dtype == torch.uint16
    assert torch.equal(got_384.to(torch.int32), idx_384)

    idx_256 = torch.tensor([[0, 1, 2, 3, 127, 255]], dtype=torch.int32)
    dsv41_store_checkpoint_router_topk(frame, 99, idx_256, num_experts=256)
    got_256 = dsv41_lookup_checkpoint_router_topk(frame, 99)
    assert got_256 is not None
    assert got_256.dtype == torch.uint8
    assert torch.equal(got_256.to(torch.int32), idx_256)

    # Anti-regression: inside real non-reentrant torch.utils.checkpoint (including
    # VeOmni's early_stop=True), dsv41_active_checkpoint_frame() must return
    # (1, frame) on Pass-1 and (2, frame) with the identical _CheckpointFrame on
    # Pass-2 so Pass-1 topk_ids & indexer skip caches are actually active.
    from torch.utils.checkpoint import checkpoint

    seen_frames: list[tuple[int, object]] = []
    pass2_hits: list[torch.Tensor | None] = []

    def _ckpt_body(x: torch.Tensor) -> torch.Tensor:
        cmode, cframe = dsv41_active_checkpoint_frame()
        seen_frames.append((cmode, cframe))
        if cmode == 1 and cframe is not None:
            dsv41_store_checkpoint_router_topk(cframe, 777, idx_384, num_experts=384)
        elif cmode == 2 and cframe is not None:
            pass2_hits.append(dsv41_lookup_checkpoint_router_topk(cframe, 777))
        return x * x

    inp = torch.randn(4, requires_grad=True)
    out = checkpoint(_ckpt_body, inp, use_reentrant=False, early_stop=True)
    out.sum().backward()
    assert len(seen_frames) == 2
    assert seen_frames[0][0] == 1 and seen_frames[0][1] is not None
    assert seen_frames[1][0] == 2 and seen_frames[1][1] is seen_frames[0][1]
    assert len(pass2_hits) == 1 and pass2_hits[0] is not None
    assert torch.equal(pass2_hits[0].to(torch.int32), idx_384)


def test_dsv41_validation_fail_fast_cpu() -> None:
    from invariant_kernel.kernels.deepseek_v41.router_rope import _dsv41_trailing_rope_forward

    with pytest.raises(ValueError, match="rotary_dim"):
        dsv41_build_rope_cos_sin_cache(64, rotary_dim=63, device="cpu")
    x_cpu = torch.zeros((2, 16), dtype=torch.bfloat16)
    pos_cpu = torch.zeros((2,), dtype=torch.int64)
    for bad_r in (0, 1, 3):
        bad_cache = torch.zeros((8, bad_r), dtype=torch.float32)
        with pytest.raises(ValueError, match="rotary_dim"):
            dsv41_apply_trailing_rope(x_cpu, pos_cpu, bad_cache)
        with pytest.raises(ValueError, match="rotary_dim"):
            _dsv41_trailing_rope_forward(x_cpu, pos_cpu, bad_cache)
    with pytest.raises(ValueError, match="2D"):
        dsv41_apply_trailing_rope(x_cpu, pos_cpu, torch.zeros((8, 4, 2), dtype=torch.float32))
    with pytest.raises(ValueError, match="2D"):
        _dsv41_trailing_rope_forward(x_cpu, pos_cpu, torch.zeros((8, 4, 2), dtype=torch.float32))
    with pytest.raises(ValueError, match="rotary_dim"):
        _dsv41_trailing_rope_forward(x_cpu, pos_cpu, torch.zeros((8, 32), dtype=torch.float32))
    with pytest.raises(ValueError, match="ep_tree_leaves"):
        dsv41_combine_k6_ep_tree(
            torch.empty(6, 16, dtype=torch.bfloat16),
            None,
            torch.zeros(1, 6, dtype=torch.int32),
            torch.ones(1, 6, dtype=torch.float32),
            num_experts=16,
            ep_tree_leaves=3,
        )


def test_get_dummy_out_buf_exits_inference_mode_cpu() -> None:
    """Anti-regression: rollout inference_mode() must never cache an inference tensor in dummy_buf."""
    from invariant_kernel.kernels.common import dummy_buf as _db

    key = ("cpu", None, torch.bool)
    _db._DUMMY_OUT_BUF_CACHE.pop(key, None)
    with torch.inference_mode():
        buf = _db.get_dummy_out_buf("cpu", torch.bool)
        assert not buf.is_inference()
        stale = torch.empty((1,), dtype=torch.bool, device="cpu")
        assert stale.is_inference()
        _db._DUMMY_OUT_BUF_CACHE[key] = stale
    recovered = _db.get_dummy_out_buf("cpu", torch.bool)
    assert not recovered.is_inference()
    assert recovered is not stale


# ---------------------------------------------------------------------------
# SM100 GPU Tests: Dual Interleaved RoPE
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.sm100
def test_dsv41_dual_rope_0ulp_pdf_inverse_backward_and_cudagraph() -> None:
    _require_sm100()
    dev = torch.device("cuda")
    torch.manual_seed(1234)
    swa_cache, comp_cache = dsv41_build_dual_rope_caches(max_position_embeddings=8192, device=dev)

    for cache in (swa_cache, comp_cache):
        for heads in (64, 32, 1):
            for inverse in (False, True):
                t_big = 513
                x_big = torch.randn((t_big, heads, 64), device=dev, dtype=torch.bfloat16)
                pos_big = torch.randint(0, 8192, (t_big,), device=dev, dtype=torch.int64)
                y_big = dsv41_interleaved_rope(x_big, pos_big, cache, inverse=inverse)

                # Reference fidelity (0-ULP or <=1 ULP vs FP32 PyTorch non-FMA)
                y_ref = _ref_interleaved_rope_fp32(x_big, pos_big, cache, inverse=inverse)
                assert torch.allclose(y_big.float(), y_ref.float(), atol=1e-2, rtol=1e-2)

                # Exact 0-ULP batch invariance P == D == F across T=1, 7, 17, 128, 129, 513
                for t_sub in (1, 7, 17, 128, 129):
                    y_sub = dsv41_interleaved_rope(
                        x_big[:t_sub].contiguous(), pos_big[:t_sub].contiguous(), cache, inverse=inverse
                    )
                    assert _diff_bits(y_sub, y_big[:t_sub]) == 0, f"P==D==F failed for H={heads}, inv={inverse}, T={t_sub}"

                # Exact 0-ULP CuTe == Triton parity (trigger Triton via fp16 or unaligned stride;
                # use H=4 to exercise Triton pow2 directly on same rows!)
                if heads == 64:
                    y_triton = dsv41_interleaved_rope(
                        x_big[:19, :4, :].contiguous(), pos_big[:19].contiguous(), cache, inverse=inverse
                    )
                    assert _diff_bits(y_triton, y_big[:19, :4, :].contiguous()) == 0

    # Trailing RoPE on full head_dim=512 (NoPE preserved + trailing 64 rotated) + roundtrip inverse
    x_full = torch.randn((33, 64, 512), device=dev, dtype=torch.bfloat16)
    pos = torch.randint(0, 4096, (33,), device=dev, dtype=torch.int64)
    y_rot = dsv41_apply_trailing_rope(x_full, pos, comp_cache, inverse=False)
    assert _diff_bits(y_rot[..., :-64], x_full[..., :-64]) == 0
    y_back = dsv41_apply_trailing_rope(y_rot, pos, comp_cache, inverse=True)
    assert float((y_back.float() - x_full.float()).abs().max()) < 0.05

    # Single-pass fused & zero-CopySlices inplace trailing RoPE: 0-ULP fwd & bwd vs torch.cat oracle
    for shape in ((1, 512), (17, 512), (129, 8, 512), (257, 64, 512), (33, 32, 128)):
        t_s = shape[0]
        pos_s = torch.randint(0, 4096, (t_s,), device=dev, dtype=torch.int64)
        x_s0 = torch.randn(shape, device=dev, dtype=torch.bfloat16)
        dy_s = torch.randn(shape, device=dev, dtype=torch.bfloat16)
        for inverse in (False, True):
            xr = x_s0.clone().requires_grad_(True)
            y_ref = torch.cat(
                (xr[..., :-64], dsv41_interleaved_rope(xr[..., -64:], pos_s, comp_cache, inverse=inverse)),
                dim=-1,
            )
            y_ref.backward(dy_s)

            # Out-of-place single-pass fused autograd
            xo = x_s0.clone().requires_grad_(True)
            y_oop = dsv41_apply_trailing_rope(xo, pos_s, comp_cache, inverse=inverse, inplace=False)
            y_oop.backward(dy_s)
            assert _diff_bits(y_ref, y_oop) == 0
            assert _diff_bits(xr.grad, xo.grad) == 0

            # In-place non-leaf non-view autograd (zero alloc, zero CopySlices/SliceBackward)
            xl = x_s0.clone().requires_grad_(True)
            xi = xl * 1.0  # fresh non-leaf, non-view tensor
            xi_ptr = xi.data_ptr()
            y_ip = dsv41_apply_trailing_rope(xi, pos_s, comp_cache, inverse=inverse, inplace=True)
            assert y_ip.data_ptr() == xi_ptr
            assert type(y_ip.grad_fn).__name__ == "_Dsv41TrailingRopeInplaceFnBackward"
            y_ip.backward(dy_s)
            assert _diff_bits(y_ref, y_ip) == 0
            assert _diff_bits(xr.grad, xl.grad) == 0

            # Packed 2D [T, H*D] with head_dim=... avoids view CopySlices on linear outputs
            if len(shape) == 3:
                xl2 = x_s0.reshape(t_s, shape[1] * shape[2]).clone().requires_grad_(True)
                xi2 = xl2 * 1.0
                xi2_ptr = xi2.data_ptr()
                y_ip2 = dsv41_apply_trailing_rope(
                    xi2, pos_s, comp_cache, inverse=inverse, inplace=True, head_dim=shape[2]
                )
                assert y_ip2.data_ptr() == xi2_ptr
                assert type(y_ip2.grad_fn).__name__ == "_Dsv41TrailingRopeInplaceFnBackward"
                y_ip2.reshape(shape).backward(dy_s)
                assert _diff_bits(y_ref, y_ip2.reshape(shape)) == 0
                assert _diff_bits(xr.grad, xl2.grad.reshape(shape)) == 0

            # Leaf input with inplace=True safely falls back to out-of-place without RuntimeError
            x_leaf = x_s0.clone().requires_grad_(True)
            y_leaf = dsv41_apply_trailing_rope(x_leaf, pos_s, comp_cache, inverse=inverse, inplace=True)
            assert type(y_leaf.grad_fn).__name__ == "_Dsv41TrailingRopeFnBackward"
            y_leaf.backward(dy_s)
            assert _diff_bits(y_ref, y_leaf) == 0
            assert _diff_bits(xr.grad, x_leaf.grad) == 0

            # Non-leaf view input with inplace=True safely falls back to out-of-place (zero CopySlices)
            xv_leaf = x_s0.clone().requires_grad_(True)
            xv = (xv_leaf * 1.0).view(shape)
            y_view = dsv41_apply_trailing_rope(xv, pos_s, comp_cache, inverse=inverse, inplace=True)
            assert type(y_view.grad_fn).__name__ == "_Dsv41TrailingRopeFnBackward"
            y_view.backward(dy_s)
            assert _diff_bits(y_ref, y_view) == 0
            assert _diff_bits(xr.grad, xv_leaf.grad) == 0

    # Strided non-contiguous x (CONTIGUOUS_X=False), non-contiguous dy with poisoned odd cols,
    # non-reentrant checkpoint(), and save_on_cpu() compatibility for trailing RoPE.
    from torch.utils.checkpoint import checkpoint as _ckpt

    shape_nc = (65, 8, 512)
    pos_nc = torch.randint(0, 4096, (shape_nc[0],), device=dev, dtype=torch.int64)
    x_pad = torch.randn((shape_nc[0], shape_nc[1] + 2, shape_nc[2]), device=dev, dtype=torch.bfloat16)
    x_nc = x_pad[:, : shape_nc[1], :]
    assert not x_nc.is_contiguous()
    y_nc = dsv41_apply_trailing_rope(x_nc, pos_nc, comp_cache, inverse=False, inplace=False)
    y_ctg = dsv41_apply_trailing_rope(x_nc.contiguous(), pos_nc, comp_cache, inverse=False, inplace=False)
    assert _diff_bits(y_nc, y_ctg) == 0

    dy_wide = torch.randn((shape_nc[0], shape_nc[1], shape_nc[2] * 2), device=dev, dtype=torch.bfloat16)
    dy_wide[:, :, 1::2] = -77.0
    dy_nc = dy_wide[:, :, ::2]
    assert not dy_nc.is_contiguous()
    x_ref_nc = x_nc.contiguous().clone().requires_grad_(True)
    y_ref_nc = torch.cat(
        (x_ref_nc[..., :-64], dsv41_interleaved_rope(x_ref_nc[..., -64:], pos_nc, comp_cache, inverse=False)),
        dim=-1,
    )
    y_ref_nc.backward(dy_nc.contiguous())

    for ip_flag in (False, True):
        # Non-contiguous dy backward
        xl_nc = x_nc.contiguous().clone().requires_grad_(True)
        y_bwd_nc = dsv41_apply_trailing_rope(xl_nc * 1.0, pos_nc, comp_cache, inverse=False, inplace=ip_flag)
        y_bwd_nc.backward(dy_nc)
        assert _diff_bits(y_bwd_nc, y_ref_nc) == 0
        assert _diff_bits(xl_nc.grad, x_ref_nc.grad) == 0

        # Non-reentrant activation checkpointing
        xl_ck = x_nc.contiguous().clone().requires_grad_(True)
        y_ck = _ckpt(
            lambda t: dsv41_apply_trailing_rope(t * 1.0, pos_nc, comp_cache, inverse=False, inplace=ip_flag),
            xl_ck,
            use_reentrant=False,
        )
        y_ck.backward(dy_nc.contiguous())
        assert _diff_bits(y_ck, y_ref_nc) == 0
        assert _diff_bits(xl_ck.grad, x_ref_nc.grad) == 0

        # torch.autograd.graph.save_on_cpu() offload compatibility
        xl_cpu = x_nc.contiguous().clone().requires_grad_(True)
        with torch.autograd.graph.save_on_cpu(pin_memory=False):
            y_cpu = dsv41_apply_trailing_rope(xl_cpu * 1.0, pos_nc, comp_cache, inverse=False, inplace=ip_flag)
        y_cpu.backward(dy_nc.contiguous())
        assert _diff_bits(y_cpu, y_ref_nc) == 0
        assert _diff_bits(xl_cpu.grad, x_ref_nc.grad) == 0

    # CUDA Graph capture + changed-input replay for trailing RoPE across vLLM decode shapes
    for cg_shape in ((1, 512), (64, 8, 512), (64, 4, 128)):
        cg_x = torch.randn(cg_shape, device=dev, dtype=torch.bfloat16)
        cg_pos = torch.randint(0, 4096, (cg_shape[0],), device=dev, dtype=torch.int64)
        # Warmup outside graph
        dsv41_apply_trailing_rope(cg_x, cg_pos, comp_cache, inverse=False, inplace=False)
        torch.cuda.synchronize()
        cg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg):
            cg_out = dsv41_apply_trailing_rope(cg_x, cg_pos, comp_cache, inverse=False, inplace=False)
        cg.replay()
        cg_eager0 = dsv41_apply_trailing_rope(cg_x, cg_pos, comp_cache, inverse=False, inplace=False)
        assert _diff_bits(cg_out, cg_eager0) == 0
        # Replay with completely fresh inputs and positions
        cg_x.copy_(torch.randn_like(cg_x))
        cg_pos.copy_(torch.randint(0, 4096, (cg_shape[0],), device=dev, dtype=torch.int64))
        cg.replay()
        cg_eager1 = dsv41_apply_trailing_rope(cg_x, cg_pos, comp_cache, inverse=False, inplace=False)
        assert _diff_bits(cg_out, cg_eager1) == 0

    # Exact autograd backward for BOTH inverse=False and inverse=True
    for inverse in (False, True):
        x_f32 = torch.randn((23, 16, 64), device=dev, dtype=torch.float32, requires_grad=True)
        x_ref_in = x_f32.detach().clone().requires_grad_(True)
        pos_b = torch.randint(0, 4096, (23,), device=dev, dtype=torch.int64)
        dy = torch.randn_like(x_f32)
        out_k = dsv41_interleaved_rope(x_f32, pos_b, comp_cache, inverse=inverse)
        out_k.backward(dy)
        out_r = _ref_interleaved_rope_fp32(x_ref_in, pos_b, comp_cache, inverse=inverse)
        out_r.backward(dy)
        assert torch.allclose(x_f32.grad, x_ref_in.grad, atol=1e-5, rtol=1e-5)

    # Non-power-of-two dim (D=48) Triton general kernel
    cache_48 = dsv41_build_rope_cos_sin_cache(512, rotary_dim=48, device=dev)
    x_48 = torch.randn((17, 8, 48), device=dev, dtype=torch.bfloat16)
    pos_48 = torch.randint(0, 512, (17,), device=dev, dtype=torch.int64)
    y_48 = dsv41_interleaved_rope(x_48, pos_48, cache_48, inverse=True)
    y_48_ref = _ref_interleaved_rope_fp32(x_48, pos_48, cache_48, inverse=True)
    assert _diff_bits(y_48, y_48_ref) == 0

    # CUDA Graph capture + changed-input replay (0-ULP vs eager)
    g_x = torch.randn((129, 64, 64), device=dev, dtype=torch.bfloat16)
    g_pos = torch.randint(0, 4096, (129,), device=dev, dtype=torch.int64)
    g_out = torch.empty_like(g_x)
    # Warmup
    dsv41_interleaved_rope_forward(g_x, g_pos, comp_cache, inverse=True, out=g_out)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        dsv41_interleaved_rope_forward(g_x, g_pos, comp_cache, inverse=True, out=g_out)
    # Replay with brand-new inputs
    g_x.copy_(torch.randn_like(g_x))
    g_pos.copy_(torch.randint(0, 4096, (129,), device=dev, dtype=torch.int64))
    graph.replay()
    eager = dsv41_interleaved_rope_forward(g_x, g_pos, comp_cache, inverse=True)
    assert _diff_bits(g_out, eager) == 0


# ---------------------------------------------------------------------------
# SM100 GPU Tests: VL-Aware sqrtsoftplus Top-6 Router
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.sm100
def test_dsv41_router_0ulp_pdf_vl_extremes_backward_and_cudagraph() -> None:
    _require_sm100()
    dev = torch.device("cuda")
    torch.manual_seed(2026)

    e_dim, k_top, h_dim = DSV41_NUM_EXPERTS, DSV41_TOP_K, DSV41_HIDDEN_SIZE
    t_big = 513
    x_big = torch.randn((t_big, h_dim), device=dev, dtype=torch.bfloat16) * 0.1
    w_bf16 = torch.randn((e_dim, h_dim), device=dev, dtype=torch.bfloat16) * 0.05
    w_fp32 = torch.randn((e_dim, h_dim), device=dev, dtype=torch.float32) * 0.05
    bias = torch.randn((e_dim,), device=dev, dtype=torch.float32) * 0.1
    bias_vl = torch.randn((e_dim,), device=dev, dtype=torch.float32) * 0.1
    img_mask = (torch.arange(t_big, device=dev) % 3) == 0

    # 1. Batch invariance P == D == F across BF16xBF16 and BF16xFP32 (tcgen05 + Triton split-K)
    for w_in in (w_bf16, w_fp32):
        logits_big, w_big, idx_big = dsv41_topk_router(
            x_big, w_in, bias, bias_vl, img_mask
        )
        for t_sub in (1, 7, 128, 385):
            logits_sub, w_sub, idx_sub = dsv41_topk_router(
                x_big[:t_sub].contiguous(),
                w_in,
                bias,
                bias_vl,
                img_mask[:t_sub].contiguous(),
            )
            assert _diff_bits(logits_sub, logits_big[:t_sub]) == 0
            assert _diff_bits(w_sub, w_big[:t_sub]) == 0
            assert _diff_bits(idx_sub, idx_big[:t_sub]) == 0

        # Pass-2 fixed_topk_indices 0-ULP weight parity
        _, w_fixed, idx_fixed = dsv41_topk_router(
            x_big, w_in, bias, bias_vl, img_mask, fixed_topk_indices=idx_big
        )
        assert _diff_bits(idx_fixed, idx_big) == 0
        assert _diff_bits(w_fixed, w_big) == 0

    # 2. Exact 0-ULP CuTe (E=384) == Triton (trigger Triton via 4B-aligned non-16B slice)
    logits_padded = torch.randn((19, e_dim + 1), device=dev, dtype=torch.float32)
    logits_aligned = logits_padded[:, :e_dim].contiguous()
    logits_unaligned = logits_padded[:, 1:]  # stride = 385 * 4 -> not 16B aligned -> Triton!
    logits_unaligned.copy_(logits_aligned)
    for mask_arg, bvl_arg in ((None, None), (img_mask[:19], bias_vl)):
        w_cute, i_cute = dsv41_noaux_tc_routing(logits_aligned, bias, bvl_arg, mask_arg)
        w_triton, i_triton = dsv41_noaux_tc_routing(logits_unaligned, bias, bvl_arg, mask_arg)
        assert _diff_bits(i_cute, i_triton) == 0
        assert _diff_bits(w_cute, w_triton) == 0

    # 3. Fidelity vs independent FP64 oracle (text-only, all-image, mixed, gate_temp=0.5)
    x_sm = torch.randn((29, 256), device=dev, dtype=torch.float32) * 0.2
    w_sm = torch.randn((e_dim, 256), device=dev, dtype=torch.float32) * 0.2
    m_sm = (torch.arange(29, device=dev) % 2) == 1
    for m_opt, bvl_opt, temp in ((None, None, 1.0), (m_sm, bias_vl, 1.0), (m_sm, bias_vl, 0.5)):
        l_k, w_k, i_k = dsv41_topk_router(x_sm, w_sm, bias, bvl_opt, m_opt, gate_temp=temp)
        l_r, w_r, i_r = _ref_router_sqrtsoftplus_fp64(x_sm, w_sm, bias, bvl_opt, m_opt, gate_temp=temp)
        assert float((l_k - l_r).abs().max()) < 1e-4
        assert torch.equal(i_k, i_r)
        assert float((w_k - w_r).abs().max()) < 1e-5

    # 4. Extremes, tie-breaking (ascending expert id), and -0.0 canonicalization
    z_ext = torch.full((4, e_dim), -120.0, device=dev, dtype=torch.float32)
    # Row 0: exact ties at 0.0 & -0.0 -> must pick ascending experts [0, 1, 2, 3, 4, 5]
    z_ext[0, :12] = torch.tensor(
        [0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0],
        device=dev,
        dtype=torch.float32,
    )
    # Row 1: threshold boundaries (-104.5, -103.5, -100, -30, -2.0, 20.0, 50.0)
    vals_r1 = [-104.5, -103.5, -100.0, -30.0, -2.0, -1.999, 20.0, 50.0]
    for j, v in enumerate(vals_r1):
        z_ext[1, 300 + j] = v
    # Row 2: all -120.0 -> scores all 0.0 -> denom = 1e-20 -> weights 0.0, ids [0..5]
    # Row 3: tie-break across CuTe lanes (experts 5, 133, 261, 10, 138, 266 all = 3.0)
    for eid in (266, 138, 10, 261, 133, 5):
        z_ext[3, eid] = 3.0
    w_ext, i_ext = dsv41_noaux_tc_routing(z_ext, bias=None)
    assert torch.isfinite(w_ext).all()
    assert i_ext[0].tolist() == [0, 1, 2, 3, 4, 5]
    assert i_ext[1].tolist()[:6] == [307, 306, 305, 304, 303, 302]
    assert i_ext[2].tolist() == [0, 1, 2, 3, 4, 5]
    assert float(w_ext[2].abs().max()) == 0.0
    assert i_ext[3].tolist() == [5, 10, 133, 138, 261, 266]

    # 5. Exact autograd backward (including extreme z <= -104 -> zero NaNs!)
    x_g = torch.randn((17, 128), device=dev, dtype=torch.float32, requires_grad=True)
    w_g = torch.randn((e_dim, 128), device=dev, dtype=torch.float32, requires_grad=True)
    x_g_ref = x_g.detach().clone().requires_grad_(True)
    w_g_ref = w_g.detach().clone().requires_grad_(True)
    gw = torch.randn((17, k_top), device=dev, dtype=torch.float32)

    _, wk, ik = dsv41_topk_router(x_g, w_g, bias, bias_vl, img_mask[:17], gate_temp=0.75)
    wk.backward(gw)

    # Independent PyTorch FP64 autograd with same selected indices
    z_ref = (x_g_ref.double() @ w_g_ref.double().t()) / 0.75
    sp_ref = torch.where(z_ref > 20.0, z_ref, torch.log1p(torch.exp(z_ref.clamp(max=20.0))))
    s_ref = torch.sqrt(sp_ref).gather(1, ik.long())
    w_ref = (s_ref / (s_ref.sum(dim=-1, keepdim=True) + DSV41_NORM_TOPK_EPS)) * DSV41_ROUTED_SCALING_FACTOR
    w_ref.backward(gw.double())

    assert torch.isfinite(x_g.grad).all() and torch.isfinite(w_g.grad).all()
    assert torch.allclose(x_g.grad, x_g_ref.grad.float(), atol=1e-4, rtol=1e-4)
    assert torch.allclose(w_g.grad, w_g_ref.grad.float(), atol=1e-4, rtol=1e-4)

    # Extreme negative backward NaN safety check (z ~ -150)
    x_neg = torch.full((4, 128), -20.0, device=dev, dtype=torch.float32, requires_grad=True)
    w_pos = torch.full((e_dim, 128), 0.1, device=dev, dtype=torch.float32, requires_grad=True)
    _, w_neg, _ = dsv41_topk_router(x_neg, w_pos)
    w_neg.sum().backward()
    assert torch.isfinite(x_neg.grad).all() and torch.isfinite(w_pos.grad).all()

    # 6. CUDA Graph capture + changed-input replay (0-ULP vs eager)
    gx = torch.randn((65, h_dim), device=dev, dtype=torch.bfloat16) * 0.1
    gmask = (torch.arange(65, device=dev) % 2) == 0
    # Warmup
    dsv41_topk_router(gx, w_bf16, bias, bias_vl, gmask)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        gl, gw_out, gi_out = dsv41_topk_router(gx, w_bf16, bias, bias_vl, gmask)
    gx.copy_(torch.randn_like(gx) * 0.1)
    gmask.copy_((torch.arange(65, device=dev) % 3) == 1)
    graph.replay()
    el, ew, ei = dsv41_topk_router(gx, w_bf16, bias, bias_vl, gmask)
    assert _diff_bits(gl, el) == 0
    assert _diff_bits(gw_out, ew) == 0
    assert _diff_bits(gi_out, ei) == 0

    # 7. Anti-regression: non-contiguous sliced router_logits (stride(0) > 384) with
    # bias=None/bias_vl=None, bias=None + bias_vl=Tensor, and BF16 bias stay on SM100 CuTe 0-ULP!
    logits_pad = torch.randn((33, e_dim + 64), device=dev, dtype=torch.float32) * 0.5
    logits_view = logits_pad[:, :e_dim]  # non-contiguous, stride(0)=448, stride(1)=1
    w_nc0, i_nc0 = dsv41_noaux_tc_routing(logits_view, None, None, None)
    w_c0, i_c0 = dsv41_noaux_tc_routing(logits_view.contiguous(), None, None, None)
    assert _diff_bits(w_nc0, w_c0) == 0 and _diff_bits(i_nc0, i_c0) == 0

    w_vl_only, i_vl_only = dsv41_noaux_tc_routing(logits_view, None, bias_vl, img_mask[:33])
    w_vl_z, i_vl_z = dsv41_noaux_tc_routing(
        logits_view.contiguous(), torch.zeros_like(bias), bias_vl, img_mask[:33]
    )
    assert _diff_bits(w_vl_only, w_vl_z) == 0 and _diff_bits(i_vl_only, i_vl_z) == 0

    w_bf_bias, i_bf_bias = dsv41_noaux_tc_routing(
        logits_view, bias.to(torch.bfloat16), bias_vl.to(torch.bfloat16), img_mask[:33]
    )
    w_f32_bias, i_f32_bias = dsv41_noaux_tc_routing(
        logits_view.contiguous(),
        bias.to(torch.bfloat16).float(),
        bias_vl.to(torch.bfloat16).float(),
        img_mask[:33],
    )
    assert _diff_bits(w_bf_bias, w_f32_bias) == 0 and _diff_bits(i_bf_bias, i_f32_bias) == 0


# ---------------------------------------------------------------------------
# SM100 GPU Tests: Pure-FP8 MoE swiglu_limit=10.0, K=6, Shared Expert, Backward
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.sm100
def test_dsv41_fp8_moe_swiglu_limit_and_k6_0ulp_and_backward() -> None:
    _require_sm100()
    dev = torch.device("cuda")
    torch.manual_seed(42)

    # Use realistic DeepSeek-V4.1 dims (H=5120, I=2304, K=6) with E=32 for fast unit execution
    # plus a decode check on full E=384.
    num_e, k_top, h_dim, inter = 32, 6, 5120, 2304
    # Scale inputs/weights large enough that many gate/up entries exceed 10.0!
    w13_bf16 = torch.randn((num_e, 2 * inter, h_dim), device=dev, dtype=torch.bfloat16) * 0.25
    w2_bf16 = torch.randn((num_e, h_dim, inter), device=dev, dtype=torch.bfloat16) * 0.04
    (w13_fp8, w13_s), (w2_fp8, w2_s) = fp8_moe_prepare_expert_weights(w13_bf16, w2_bf16, use_ue8m0=True)

    t_big = 65
    x_big = torch.randn((t_big, h_dim), device=dev, dtype=torch.bfloat16) * 1.2
    # Deterministic distinct K=6 routes per token
    ids_big = torch.stack(
        [(torch.arange(t_big, device=dev) * 7 + j * 5) % num_e for j in range(k_top)], dim=1
    ).to(torch.int32)
    wts_big = F.softmax(torch.randn((t_big, k_top), device=dev, dtype=torch.float32), dim=-1) * 1.5

    # 1. Verify swiglu_limit=10.0 actively clamps (differs significantly from swiglu_limit=0.0)
    y_clamped = sm100_fp8_swiglu_moe_forward(
        x_big, w13_fp8, w13_s, w2_fp8, w2_s, wts_big, ids_big, swiglu_limit=10.0
    )
    y_unclamped = sm100_fp8_swiglu_moe_forward(
        x_big, w13_fp8, w13_s, w2_fp8, w2_s, wts_big, ids_big, swiglu_limit=0.0
    )
    assert float((y_clamped.float() - y_unclamped.float()).abs().max()) > 0.5, (
        "test inputs must trigger swiglu_limit=10.0 clamping"
    )

    # 2. Exact 0-ULP batch invariance P == D == F (T=1, 7, 17, 65) + small-M CuTe == DeepGEMM grouped
    for t_sub in (1, 7, 17):
        y_sub = sm100_fp8_swiglu_moe_forward(
            x_big[:t_sub].contiguous(),
            w13_fp8,
            w13_s,
            w2_fp8,
            w2_s,
            wts_big[:t_sub].contiguous(),
            ids_big[:t_sub].contiguous(),
            swiglu_limit=10.0,
        )
        assert _diff_bits(y_sub, y_clamped[:t_sub]) == 0, f"P==D==F failed at T={t_sub}"

    # Direct small-M CuTe (1-CTA & Cluster-2) routed vs DeepGEMM grouped routed (0-ULP!)
    routed_dg = sm100_fp8_swiglu_moe_forward_routed(
        x_big[:7].contiguous(),
        w13_fp8,
        w13_s,
        w2_fp8,
        w2_s,
        ids_big[:7].contiguous(),
        swiglu_limit=10.0,
    )
    for cluster_flag in (False, True):
        routed_sm_raw, inv_sm = sm100_fp8_small_m_routed_cute(
            x_big[:7].contiguous(),
            w13_fp8,
            w13_s,
            w2_fp8,
            w2_s,
            ids_big[:7].contiguous(),
            cluster_override=cluster_flag,
            swiglu_limit=10.0,
        )
        routed_sm = routed_sm_raw.index_select(0, inv_sm.to(torch.int64)).view(7, k_top, h_dim)
        assert _diff_bits(routed_sm, routed_dg) == 0, (
            f"small-M CuTe (cluster={cluster_flag}) vs DeepGEMM grouped diverged under swiglu_limit=10.0"
        )

    # 3. Fidelity vs independent pure-PyTorch clamped-SwiGLU oracle on dequantized FP8 weights
    w13_dq = _dequant_fp8_expert_weights(w13_fp8, w13_s, 2 * inter, h_dim)
    w2_dq = _dequant_fp8_expert_weights(w2_fp8, w2_s, h_dim, inter)
    y_ref = _ref_clamped_swiglu_moe_fp32(
        x_big[:17], w13_dq, w2_dq, wts_big[:17], ids_big[:17], swiglu_limit=10.0
    )
    assert _cos_sim(y_clamped[:17], y_ref) > 0.998

    # 4. Canonical K=6 EP-tree combine (ep_tree_leaves in {2, 4, 8}, with & without shared_leaves)
    for leaves in (2, 4, 8):
        sh_leaves = torch.randn((leaves, 17, h_dim), device=dev, dtype=torch.bfloat16) * 0.1
        for sh in (None, sh_leaves):
            y_tree = sm100_fp8_swiglu_moe_forward(
                x_big[:17].contiguous(),
                w13_fp8,
                w13_s,
                w2_fp8,
                w2_s,
                wts_big[:17].contiguous(),
                ids_big[:17].contiguous(),
                ep_tree_leaves=leaves,
                shared_leaves=sh,
                swiglu_limit=10.0,
            )
            routed_17 = sm100_fp8_swiglu_moe_forward_routed(
                x_big[:17].contiguous(),
                w13_fp8,
                w13_s,
                w2_fp8,
                w2_s,
                ids_big[:17].contiguous(),
                swiglu_limit=10.0,
            )
            y_comb = dsv41_combine_k6_ep_tree(
                routed_17.view(-1, h_dim),
                None,
                ids_big[:17].contiguous(),
                wts_big[:17].contiguous(),
                num_experts=num_e,
                ep_tree_leaves=leaves,
                shared_leaves=sh,
            )
            y_oracle = _ref_combine_k6_ep_tree_exact(
                routed_17.view(-1, h_dim),
                None,
                ids_big[:17].contiguous(),
                wts_big[:17].contiguous(),
                num_experts=num_e,
                ep_tree_leaves=leaves,
                shared_leaves=sh,
            )
            assert _diff_bits(y_tree, y_comb) == 0
            assert _diff_bits(y_comb, y_oracle) == 0

            # Also check EP=1 ep_all2all_moe_forward matches at 0-ULP
            y_ep1 = ep_all2all_moe_forward(
                x_big[:17].contiguous(),
                w13_bf16,
                w2_bf16,
                wts_big[:17].contiguous(),
                ids_big[:17].contiguous(),
                ep_group=None,
                ep_tree_leaves=leaves,
                shared_leaves=sh,
                fp8_w8a8=True,
                swiglu_limit=10.0,
            )
            assert _diff_bits(y_ep1, y_tree) == 0

    # 5. Shared expert swiglu_limit=10.0 (both I=512 CuTe and I=2304 Triton)
    for sh_i in (512, 2304):
        gu_sh = torch.randn((33, 2 * sh_i), device=dev, dtype=torch.bfloat16) * 8.0
        q_lim, s_lim = fp8_shared_silu_mul_quant_packed_ue8m0(gu_sh, swiglu_limit=10.0)
        q_nolim, s_nolim = fp8_shared_silu_mul_quant_packed_ue8m0(gu_sh, swiglu_limit=0.0)
        # Unpack TMA MN-major int32 -> row-major uint8 UE8M0 bytes [33, 4 * s_cols][:, :n_blk]
        # (use clone(memory_format=contiguous) because shape (33, 1) with stride (1, 36) is treated as contiguous by PyTorch)
        n_blk = sh_i // 128
        raw_bytes = s_lim.clone(memory_format=torch.contiguous_format).view(torch.uint8)[:, :n_blk]
        scales = (raw_bytes.to(torch.int32) << 23).view(torch.float32)
        dq = q_lim.to(torch.float32).view(33, n_blk, 128) * scales.unsqueeze(-1)
        dq = dq.view(33, sh_i)
        g_ref = gu_sh[:, :sh_i].float().clamp(max=10.0)
        u_ref = gu_sh[:, sh_i:].float().clamp(min=-10.0, max=10.0)
        y_sh_ref = F.silu(g_ref) * u_ref
        assert _cos_sim(dq, y_sh_ref) > 0.998
        assert _diff_bits(q_lim.view(torch.uint8), q_nolim.view(torch.uint8)) > 0

    # 6. Full DeepSeek-V4.1 expert-count check (E=384, K=6, H=5120, I=2304, ep_tree_leaves=8)
    e_full = DSV41_NUM_EXPERTS
    w13_f8_raw = torch.randint(-64, 64, (e_full, 2 * inter, h_dim), device=dev, dtype=torch.int8).to(torch.float8_e4m3fn)
    w13_s_raw = torch.full((e_full, (2 * inter) // 128, h_dim // 128), 2.0**-7, device=dev, dtype=torch.float32)
    w2_f8_raw = torch.randint(-64, 64, (e_full, h_dim, inter), device=dev, dtype=torch.int8).to(torch.float8_e4m3fn)
    w2_s_raw = torch.full((e_full, h_dim // 128, inter // 128), 2.0**-9, device=dev, dtype=torch.float32)
    (w13_f8_full, w13_s_full), (w2_f8_full, w2_s_full) = fp8_moe_prepare_expert_weights(
        (w13_f8_raw, w13_s_raw), (w2_f8_raw, w2_s_raw), use_ue8m0=True
    )
    del w13_f8_raw, w13_s_raw, w2_f8_raw, w2_s_raw
    ids_full = torch.stack(
        [(torch.arange(33, device=dev) * 29 + j * 61) % e_full for j in range(6)], dim=1
    ).to(torch.int32)
    wts_full = F.softmax(torch.randn((33, 6), device=dev, dtype=torch.float32), dim=-1) * 1.5
    x_full = x_big[:33].contiguous()
    y_full_33 = sm100_fp8_swiglu_moe_forward(
        x_full, w13_f8_full, w13_s_full, w2_f8_full, w2_s_full, wts_full, ids_full,
        ep_tree_leaves=8, swiglu_limit=10.0,
    )
    y_full_1 = sm100_fp8_swiglu_moe_forward(
        x_full[:1].contiguous(), w13_f8_full, w13_s_full, w2_f8_full, w2_s_full,
        wts_full[:1].contiguous(), ids_full[:1].contiguous(),
        ep_tree_leaves=8, swiglu_limit=10.0,
    )
    assert _diff_bits(y_full_1, y_full_33[:1]) == 0, "E=384 K=6 ep_tree_leaves=8 T=1 vs T=33 diverged"
    # Regression (#55): ep_tree_leaves=0 direct K=6 combine must compile cleanly (no NUM_EXPERTS // 0).
    y_ep0_33 = sm100_fp8_swiglu_moe_forward(
        x_full, w13_f8_full, w13_s_full, w2_f8_full, w2_s_full, wts_full, ids_full,
        ep_tree_leaves=0, swiglu_limit=10.0,
    )
    y_ep0_1 = sm100_fp8_swiglu_moe_forward(
        x_full[:1].contiguous(), w13_f8_full, w13_s_full, w2_f8_full, w2_s_full,
        wts_full[:1].contiguous(), ids_full[:1].contiguous(),
        ep_tree_leaves=0, swiglu_limit=10.0,
    )
    assert _diff_bits(y_ep0_1, y_ep0_33[:1]) == 0, "E=384 K=6 ep_tree_leaves=0 T=1 vs T=33 diverged"
    del w13_f8_full, w13_s_full, w2_f8_full, w2_s_full

    # 7. FP8 MoE backward with swiglu_limit=10.0 (clamping mask check + grad fidelity)
    # Use a compact shape (E=8, K=6, H=512, I=512) with strong clamping so mask effect is huge.
    eb, hb, ib = 8, 512, 512
    x_b = (torch.randn((24, hb), device=dev, dtype=torch.bfloat16) * 2.5).requires_grad_(True)
    w13_b = (torch.randn((eb, 2 * ib, hb), device=dev, dtype=torch.bfloat16) * 0.4).requires_grad_(True)
    w2_b = (torch.randn((eb, hb, ib), device=dev, dtype=torch.bfloat16) * 0.1).requires_grad_(True)
    ids_b = torch.stack(
        [(torch.arange(24, device=dev) * 3 + j) % eb for j in range(6)], dim=1
    ).to(torch.int32)
    wts_b = (F.softmax(torch.randn((24, 6), device=dev, dtype=torch.float32), dim=-1) * 1.5).requires_grad_(True)
    dy_b = torch.randn((24, hb), device=dev, dtype=torch.bfloat16)

    y_ag = sm100_fp8_swiglu_moe_autograd(
        x_b,
        w13_b,
        w2_b,
        wts_b,
        ids_b,
        ep_tree_leaves=8,
        fp8_backward=True,
        swiglu_limit=10.0,
    )
    y_ag.backward(dy_b)

    # Independent PyTorch autograd reference on dequantized FP8 inputs/weights so the
    # discontinuous clamp boundary at +-10.0 sees the same forward fc1 values as FP8 W8A8.
    xq_b, xs_b = fp8_quantize_act_1x128(x_b.detach(), use_ue8m0=True, pack_ue8m0=False)
    x_dq_b = (xq_b.float().view(24, hb // 128, 128) * xs_b.float().unsqueeze(-1)).view(24, hb)
    (w13_q_b, w13_s_b), (w2_q_b, w2_s_b) = fp8_moe_prepare_expert_weights(
        w13_b.detach(), w2_b.detach(), use_ue8m0=True
    )
    w13_dq_b = dequant_fp8_weight_blocks(w13_q_b, w13_s_b, dtype=torch.float32)
    w2_dq_b = dequant_fp8_weight_blocks(w2_q_b, w2_s_b, dtype=torch.float32)

    x_r = x_dq_b.clone().requires_grad_(True)
    w13_r = w13_dq_b.clone().requires_grad_(True)
    w2_r = w2_dq_b.clone().requires_grad_(True)
    wts_r = wts_b.detach().clone().float().requires_grad_(True)
    out_r = torch.zeros((24, hb), device=dev, dtype=torch.float32)
    for t in range(24):
        acc = torch.zeros((hb,), device=dev, dtype=torch.float32)
        for j in range(6):
            e = int(ids_b[t, j].item())
            gu = x_r[t] @ w13_r[e].t()
            g = gu[:ib].clamp(max=10.0)
            u = gu[ib:].clamp(min=-10.0, max=10.0)
            act = F.silu(g) * u
            acc = acc + (act @ w2_r[e].t()) * wts_r[t, j]
        out_r[t] = acc
    out_r.backward(dy_b.float())

    assert _cos_sim(x_b.grad, x_r.grad) > 0.995
    assert _cos_sim(w13_b.grad, w13_r.grad) > 0.995
    assert _cos_sim(w2_b.grad, w2_r.grad) > 0.995
    assert _cos_sim(wts_b.grad, wts_r.grad) > 0.995

    # Also exercise the Triton dswiglu fallback path (partial needs: w2 frozen)
    dx_tr, dw13_tr, dw2_tr, dwts_tr = sm100_fp8_swiglu_moe_backward(
        x_b.detach(), w13_b.detach(), w2_b.detach(), wts_b.detach(), dy_b, ids_b,
        needs=(True, True, False, True), swiglu_limit=10.0,
    )
    assert dw2_tr is None
    assert _cos_sim(dx_tr, x_b.grad) > 0.999
    assert _cos_sim(dw13_tr, w13_b.grad) > 0.999
    assert _cos_sim(dwts_tr, wts_b.grad) > 0.999

    # Verify swiglu_limit=10.0 backward differs significantly from unclamped backward
    dx_u, dw13_u, dw2_u, dwts_u = sm100_fp8_swiglu_moe_backward(
        x_b.detach(), w13_b.detach(), w2_b.detach(), wts_b.detach(), dy_b, ids_b, swiglu_limit=0.0
    )
    assert _cos_sim(w13_b.grad, dw13_u) < 0.98, "clamped backward must mask saturated gate/up gradients"


# ---------------------------------------------------------------------------
# Multi-GPU SM100 Test: 2-GPU EP=2 SymmP2P K=6 + swiglu_limit=10.0 == 1-GPU 0-ULP
# ---------------------------------------------------------------------------


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _ep2_k6_worker(rank: int, world_size: int, port: int, err_queue) -> None:
    try:
        from invariant_kernel.kernels.common.moe import ep_all2all as _ep_mod

        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(port)
        os.environ["NCCL_NET"] = "Socket"
        os.environ["NCCL_DEBUG"] = "WARN"
        torch.cuda.set_device(rank)
        dist.init_process_group("nccl", rank=rank, world_size=world_size)
        ep_group = dist.new_group(list(range(world_size)))
        dev = torch.device("cuda", rank)

        torch.manual_seed(777)
        e_total, k_top, h_dim, inter = 16, 6, 512, 512
        e_local = e_total // world_size
        w13_all = torch.randn((e_total, 2 * inter, h_dim), device=dev, dtype=torch.bfloat16) * 0.35
        w2_all = torch.randn((e_total, h_dim, inter), device=dev, dtype=torch.bfloat16) * 0.08
        w13_loc = w13_all[rank * e_local : (rank + 1) * e_local].contiguous()
        w2_loc = w2_all[rank * e_local : (rank + 1) * e_local].contiguous()

        # Test both ragged token counts across ranks and streaming vs single-shot regimes
        m_per_rank = (19, 13)
        m_local = m_per_rank[rank]
        x_all = torch.randn((sum(m_per_rank), h_dim), device=dev, dtype=torch.bfloat16) * 1.5
        ids_all = torch.stack(
            [(torch.arange(sum(m_per_rank), device=dev) * 5 + j * 3) % e_total for j in range(k_top)], dim=1
        ).to(torch.int32)
        wts_all = F.softmax(torch.randn((sum(m_per_rank), k_top), device=dev, dtype=torch.float32), dim=-1) * 1.5

        sl = slice(0, m_per_rank[0]) if rank == 0 else slice(m_per_rank[0], sum(m_per_rank))
        x_loc = x_all[sl].contiguous()
        ids_loc = ids_all[sl].contiguous()
        wts_loc = wts_all[sl].contiguous()

        # Verify EP=2 SymmP2P matches EP=1 at exact 0-ULP for ep_tree_leaves in (2, 4, 8)
        # (both without and with shared_leaves) AND with combine_fn=partial(dsv41_combine_k6_ep_tree, ...)
        for leaves in (2, 4, 8):
            sh_all = torch.randn((leaves, sum(m_per_rank), h_dim), device=dev, dtype=torch.bfloat16) * 0.1
            sh_loc = sh_all[:, sl, :].contiguous()
            for sh_a, sh_l in ((None, None), (sh_all, sh_loc)):
                y_ref_all = ep_all2all_moe_forward(
                    x_all, w13_all, w2_all, wts_all, ids_all,
                    ep_group=None, ep_tree_leaves=leaves, shared_leaves=sh_a, fp8_w8a8=True, swiglu_limit=10.0,
                )
                y_ep2 = ep_all2all_moe_forward(
                    x_loc, w13_loc, w2_loc, wts_loc, ids_loc,
                    ep_group=ep_group, use_symm_p2p=True, ep_tree_leaves=leaves,
                    shared_leaves=sh_l, fp8_w8a8=True, swiglu_limit=10.0,
                )
                diff = _diff_bits(y_ep2, y_ref_all[sl].contiguous())
                assert diff == 0, f"rank={rank} leaves={leaves} shared={sh_l is not None} EP=2 vs EP=1 diff_bits={diff}"

            # Streaming path via combine_fn partial (exercises SM100 CuTe remote-leaf reduce for L=2,4 and home k6 for L=8)
            y_ref_nosh = ep_all2all_moe_forward(
                x_all, w13_all, w2_all, wts_all, ids_all,
                ep_group=None, ep_tree_leaves=leaves, fp8_w8a8=True, swiglu_limit=10.0,
            )
            y_ep2_cfn = ep_all2all_moe_forward(
                x_loc, w13_loc, w2_loc, wts_loc, ids_loc,
                ep_group=ep_group,
                use_symm_p2p=True,
                combine_fn=functools.partial(dsv41_combine_k6_ep_tree, ep_tree_leaves=leaves),
                fp8_w8a8=True,
                swiglu_limit=10.0,
            )
            diff_cfn = _diff_bits(y_ep2_cfn, y_ref_nosh[sl].contiguous())
            assert diff_cfn == 0, f"rank={rank} leaves={leaves} combine_fn EP=2 vs EP=1 diff_bits={diff_cfn}"

        # Verify differentiable EP=2 streaming autograd (fp8_backward=True, swiglu_limit=10.0)
        dy_all = torch.randn_like(x_all)
        dy_loc = dy_all[sl].contiguous()

        x_ref_g = x_all.clone().requires_grad_(True)
        w13_ref_g = w13_all.clone().requires_grad_(True)
        w2_ref_g = w2_all.clone().requires_grad_(True)
        wts_ref_g = wts_all.clone().requires_grad_(True)
        y_ref_g = ep_all2all_moe(
            x_ref_g, w13_ref_g, w2_ref_g, wts_ref_g, ids_all,
            ep_group=None, ep_tree_leaves=4, fp8_w8a8=True, fp8_backward=True, swiglu_limit=10.0,
        )
        y_ref_g.backward(dy_all)

        x_loc_g = x_loc.clone().requires_grad_(True)
        w13_loc_g = w13_loc.clone().requires_grad_(True)
        w2_loc_g = w2_loc.clone().requires_grad_(True)
        wts_loc_g = wts_loc.clone().requires_grad_(True)
        y_ep2_g = ep_all2all_moe(
            x_loc_g, w13_loc_g, w2_loc_g, wts_loc_g, ids_loc,
            ep_group=ep_group, use_symm_p2p=True, ep_tree_leaves=4,
            fp8_w8a8=True, fp8_backward=True, swiglu_limit=10.0,
        )
        assert _diff_bits(y_ep2_g.detach(), y_ref_g.detach()[sl].contiguous()) == 0
        y_ep2_g.backward(dy_loc)

        assert _cos_sim(x_loc_g.grad, x_ref_g.grad[sl]) > 0.995
        assert _cos_sim(wts_loc_g.grad, wts_ref_g.grad[sl]) > 0.995
        assert _cos_sim(w13_loc_g.grad, w13_ref_g.grad[rank * e_local : (rank + 1) * e_local]) > 0.995
        assert _cos_sim(w2_loc_g.grad, w2_ref_g.grad[rank * e_local : (rank + 1) * e_local]) > 0.995
        assert len(_ep_mod._EP_WS_CACHE) >= 1, "expected SymmP2PPool to be active on intra-node EP=2"

        dist.barrier()
    except BaseException as exc:  # pragma: no cover - surfaced in parent
        import traceback

        err_queue.put((rank, traceback.format_exc()))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.gpu
@pytest.mark.sm100
def test_dsv41_ep2_symmp2p_k6_swiglu_limit_0ulp() -> None:
    _require_sm100()
    if torch.cuda.device_count() < 2:
        pytest.skip("SM100 CUDA required")
    port = _find_free_port()
    ctx = mp.get_context("spawn")
    err_queue = ctx.Queue()
    mp.spawn(_ep2_k6_worker, args=(2, port, err_queue), nprocs=2, join=True)
    if not err_queue.empty():
        rank, tb = err_queue.get()
        pytest.fail(f"EP=2 worker rank {rank} failed:\n{tb}")
