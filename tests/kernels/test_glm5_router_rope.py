# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Gate 1/2/3 verification for GLM-5.3 Interleaved RoPE, FP32 LayerNorm,
NoAux-TC Sigmoid Router, and `kernels/common/` GLM-5 shape compatibility audit.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from invariant_kernel.kernels.glm5.router_rope import (
    GLM5_HIDDEN_SIZE,
    GLM5_INDEXER_HEAD_DIM,
    GLM5_INDEXER_K_NORM_EPS,
    GLM5_MAX_POSITION_EMBEDDINGS,
    GLM5_NORM_TOPK_EPS,
    GLM5_NUM_EXPERTS,
    GLM5_ROPE_DIM,
    GLM5_ROPE_THETA,
    GLM5_ROUTED_SCALING_FACTOR,
    GLM5_TOP_K,
    glm5_build_rope_cos_sin_cache,
    glm5_interleaved_rope,
    glm5_layernorm_fp32,
    glm5_noaux_tc_routing,
    glm5_router_logits,
    glm5_topk_router,
)


def _require_sm100() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    cap = torch.cuda.get_device_capability(torch.cuda.current_device())
    if cap[0] < 10:
        pytest.skip(f"requires SM100+, got SM{cap[0]}{cap[1]}")


def _diff_bits(a: torch.Tensor, b: torch.Tensor) -> int:
    assert a.shape == b.shape, f"shape mismatch: {a.shape} vs {b.shape}"
    assert a.dtype == b.dtype, f"dtype mismatch: {a.dtype} vs {b.dtype}"
    if a.dtype == torch.bfloat16:
        return int((a.contiguous().view(torch.int16) != b.contiguous().view(torch.int16)).sum().item())
    if a.dtype == torch.float32:
        return int((a.contiguous().view(torch.int32) != b.contiguous().view(torch.int32)).sum().item())
    if a.dtype == torch.float16:
        return int((a.contiguous().view(torch.int16) != b.contiguous().view(torch.int16)).sum().item())
    return int((a != b).sum().item())


def _ref_interleaved_rope_fp32(
    x: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
) -> torch.Tensor:
    """Reference interleaved even/odd RoPE matching vLLM `is_neox_style=False`."""
    was_2d = x.ndim == 2
    x3 = x.unsqueeze(1) if was_2d else x
    half = x3.shape[-1] // 2
    cs = cos_sin_cache.index_select(0, positions.to(torch.int64)).to(torch.float32)
    cos = cs[:, :half].unsqueeze(1)
    sin = cs[:, half:].unsqueeze(1)
    xf = x3.to(torch.float32)
    x0 = xf[..., 0::2]
    x1 = xf[..., 1::2]
    y0 = x0 * cos - x1 * sin
    y1 = x1 * cos + x0 * sin
    out = torch.stack((y0, y1), dim=-1).flatten(-2).to(x.dtype)
    return out.squeeze(1) if was_2d else out


def _ref_noaux_tc_router_fp64(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    e_score_correction_bias: torch.Tensor | None,
    *,
    n_group: int = 1,
    topk_group: int = 1,
    top_k: int = 8,
    norm_topk_prob: bool = True,
    routed_scaling_factor: float = 2.5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """High-precision FP64 reference for NoAux-TC sigmoid routing."""
    x_2d = hidden_states.reshape(-1, hidden_states.shape[-1]).to(torch.float64)
    w_64 = weight.to(torch.float64)
    logits = F.linear(x_2d, w_64)
    scores = torch.sigmoid(logits)
    choice = scores + e_score_correction_bias.to(torch.float64) if e_score_correction_bias is not None else scores
    num_tokens, num_experts = choice.shape
    if n_group > 1 and topk_group < n_group:
        grouped = choice.view(num_tokens, n_group, num_experts // n_group)
        if e_score_correction_bias is not None and (num_experts // n_group) >= 2:
            group_scores = grouped.topk(2, dim=-1).values.sum(dim=-1)
        else:
            group_scores = grouped.max(dim=-1).values
        group_idx = torch.topk(group_scores, k=topk_group, dim=-1, sorted=True).indices
        group_mask = torch.zeros_like(group_scores, dtype=torch.bool)
        group_mask.scatter_(1, group_idx, True)
        score_mask = group_mask.unsqueeze(-1).expand(-1, n_group, num_experts // n_group).reshape(num_tokens, num_experts)
        choice = choice.masked_fill(~score_mask, float("-inf"))
    topk_indices = torch.topk(choice, k=top_k, dim=-1, sorted=True).indices
    topk_weights = scores.gather(1, topk_indices)
    if norm_topk_prob:
        topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + GLM5_NORM_TOPK_EPS)
    topk_weights = topk_weights * routed_scaling_factor
    return logits, topk_weights, topk_indices


# ============================================================================
# 1. Interleaved RoPE Tests (Gate 1 & Gate 2)
# ============================================================================


@pytest.mark.gpu
class TestGlm5InterleavedRope:
    def test_cos_sin_cache_defaults_and_prefix_invariance(self) -> None:
        _require_sm100()
        dev = torch.device("cuda", torch.cuda.current_device())
        assert GLM5_ROPE_THETA == 8_000_000.0
        assert GLM5_MAX_POSITION_EMBEDDINGS == 1_048_576
        assert GLM5_ROPE_DIM == 64

        c_small = glm5_build_rope_cos_sin_cache(4096, 64, 8_000_000.0, device=dev)
        c_full = glm5_build_rope_cos_sin_cache(device=dev)
        assert c_full.shape == (GLM5_MAX_POSITION_EMBEDDINGS, GLM5_ROPE_DIM)
        assert c_full.dtype == torch.float32
        assert _diff_bits(c_small, c_full[:4096]) == 0

        # Arbitrary rope_theta (e.g. GLM-5.0 1e6) also works and is deterministic.
        c_1m_a = glm5_build_rope_cos_sin_cache(202752, 64, 1_000_000.0, device=dev)
        c_1m_b = glm5_build_rope_cos_sin_cache(1024, 64, 1_000_000.0, device=dev)
        assert _diff_bits(c_1m_a[:1024], c_1m_b) == 0
        assert _diff_bits(c_1m_b, c_small[:1024]) > 0

        # Exact 0-ULP match vs FP32 HF/vLLM elementwise formula and tight parity vs FP64.
        inv_freq_32 = 1.0 / (8_000_000.0 ** (torch.arange(0, 64, 2, device=dev, dtype=torch.float32) / 64.0))
        pos_32 = torch.arange(4096, device=dev, dtype=torch.float32)
        freqs_32 = pos_32[:, None] * inv_freq_32[None, :]
        ref_cache_32 = torch.cat((torch.cos(freqs_32), torch.sin(freqs_32)), dim=-1)
        assert _diff_bits(c_small, ref_cache_32) == 0

        inv_freq_64 = 1.0 / (8_000_000.0 ** (torch.arange(0, 64, 2, device=dev, dtype=torch.float64) / 64.0))
        pos_64 = torch.arange(4096, device=dev, dtype=torch.float64)
        freqs_64 = pos_64[:, None] * inv_freq_64[None, :]
        ref_cache_64 = torch.cat((torch.cos(freqs_64), torch.sin(freqs_64)), dim=-1).float()
        assert (c_small - ref_cache_64).abs().max().item() < 5e-4

    @pytest.mark.parametrize("heads", [1, 32, 64])
    @pytest.mark.parametrize("pos_dtype", [torch.int64, torch.int32])
    def test_gate1_batch_invariance_and_strided_views(
        self,
        heads: int,
        pos_dtype: torch.dtype,
    ) -> None:
        _require_sm100()
        dev = torch.device("cuda", torch.cuda.current_device())
        torch.manual_seed(42 + heads)
        cache = glm5_build_rope_cos_sin_cache(8192, 64, GLM5_ROPE_THETA, device=dev)

        max_t = 2049
        x_full = torch.randn((max_t, heads, 64), device=dev, dtype=torch.bfloat16)
        pos_full = torch.randint(0, 8192, (max_t,), device=dev, dtype=pos_dtype)

        y_ref_big = glm5_interleaved_rope(x_full, pos_full, cache)
        for t in (1, 17, 129, 2049):
            y_t = glm5_interleaved_rope(x_full[:t].contiguous(), pos_full[:t].contiguous(), cache)
            assert _diff_bits(y_t, y_ref_big[:t]) == 0, f"batch invariance failed at T={t}, H={heads}"

        # Non-contiguous slice view (like q_pe = q[..., 192:] in MLA) must match contiguous 0-ULP.
        parent = torch.randn((129, heads, 256), device=dev, dtype=torch.bfloat16)
        q_pe_view = parent[..., 192:]
        assert not q_pe_view.is_contiguous()
        y_view = glm5_interleaved_rope(q_pe_view, pos_full[:129], cache)
        y_contig = glm5_interleaved_rope(q_pe_view.contiguous(), pos_full[:129], cache)
        assert _diff_bits(y_view, y_contig) == 0

        # 2D convenience ([T, 64] like k_pe) matches 3D [T, 1, 64] at 0-ULP.
        if heads == 1:
            y_2d = glm5_interleaved_rope(x_full[:129, 0, :], pos_full[:129], cache)
            assert y_2d.shape == (129, 64)
            assert _diff_bits(y_2d, y_ref_big[:129, 0, :]) == 0

    def test_gate1_high_position_1m_and_cuda_graph(self) -> None:
        _require_sm100()
        dev = torch.device("cuda", torch.cuda.current_device())
        torch.manual_seed(7)
        cache = glm5_build_rope_cos_sin_cache(GLM5_MAX_POSITION_EMBEDDINGS, 64, GLM5_ROPE_THETA, device=dev)

        # High positions up to 1,048,575 test int64 cache indexing.
        x = torch.randn((17, 64, 64), device=dev, dtype=torch.bfloat16)
        pos = torch.tensor(
            [0, 1, 131071, 131072, 202751, 524288, 1_048_575] + list(range(100, 110)),
            device=dev,
            dtype=torch.int64,
        )
        y = glm5_interleaved_rope(x, pos, cache)
        y_ref = _ref_interleaved_rope_fp32(x, pos, cache)
        assert _diff_bits(y, y_ref) == 0

        # CUDA Graph capture + changed-input replay.
        x_buf = x.clone()
        pos_buf = pos.clone()
        # Warmup
        _ = glm5_interleaved_rope(x_buf, pos_buf, cache)
        torch.cuda.synchronize(dev)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            y_graph = glm5_interleaved_rope(x_buf, pos_buf, cache)

        x_new = torch.randn_like(x_buf)
        pos_new = torch.randint(0, GLM5_MAX_POSITION_EMBEDDINGS, pos_buf.shape, device=dev, dtype=torch.int64)
        x_buf.copy_(x_new)
        pos_buf.copy_(pos_new)
        g.replay()
        y_eager = glm5_interleaved_rope(x_new, pos_new, cache)
        assert _diff_bits(y_graph, y_eager) == 0

    def test_gate2_reference_inner_product_and_autograd_backward(self) -> None:
        _require_sm100()
        dev = torch.device("cuda", torch.cuda.current_device())
        torch.manual_seed(99)
        cache = glm5_build_rope_cos_sin_cache(4096, 64, GLM5_ROPE_THETA, device=dev)

        # Verify exact inner-product equivalence against HF/VeOmni cat([r1, r2]) layout.
        q = torch.randn((33, 32, 64), device=dev, dtype=torch.bfloat16)
        k = torch.randn((33, 1, 64), device=dev, dtype=torch.bfloat16)
        pos = torch.randint(0, 4096, (33,), device=dev, dtype=torch.int64)
        q_rot = glm5_interleaved_rope(q, pos, cache)
        k_rot = glm5_interleaved_rope(k, pos, cache)
        assert _diff_bits(q_rot, _ref_interleaved_rope_fp32(q, pos, cache)) == 0

        cs = cache[pos]
        cos_h, sin_h = cs[:, :32].unsqueeze(1), cs[:, 32:].unsqueeze(1)
        q_hf = torch.cat((q.float()[..., 0::2] * cos_h - q.float()[..., 1::2] * sin_h,
                          q.float()[..., 1::2] * cos_h + q.float()[..., 0::2] * sin_h), dim=-1).to(torch.bfloat16)
        k_hf = torch.cat((k.float()[..., 0::2] * cos_h - k.float()[..., 1::2] * sin_h,
                          k.float()[..., 1::2] * cos_h + k.float()[..., 0::2] * sin_h), dim=-1).to(torch.bfloat16)
        dot_ours = torch.einsum("thd,shd->ths", q_rot.float(), k_rot.float().expand(-1, 32, -1))
        dot_hf = torch.einsum("thd,shd->ths", q_hf.float(), k_hf.float().expand(-1, 32, -1))
        assert (dot_ours - dot_hf).abs().max().item() < 1e-4

        # Autograd backward verification on both FP32 (tight) and BF16.
        for dtype, atol in ((torch.float32, 1e-6), (torch.bfloat16, 2e-2)):
            x_cand = torch.randn((65, 64, 64), device=dev, dtype=dtype, requires_grad=True)
            x_ref = x_cand.detach().to(torch.float64).requires_grad_(True)
            grad_out = torch.randn_like(x_cand)

            y_cand = glm5_interleaved_rope(x_cand, pos[:1].expand(65), cache)
            y_cand.backward(grad_out)

            cs64 = cache[pos[:1].expand(65)].to(torch.float64)
            c64, s64 = cs64[:, :32].unsqueeze(1), cs64[:, 32:].unsqueeze(1)
            y_ref64 = torch.stack(
                (x_ref[..., 0::2] * c64 - x_ref[..., 1::2] * s64,
                 x_ref[..., 1::2] * c64 + x_ref[..., 0::2] * s64),
                dim=-1,
            ).flatten(-2)
            y_ref64.backward(grad_out.to(torch.float64))

            assert x_cand.grad is not None and torch.isfinite(x_cand.grad).all()
            err = (x_cand.grad.to(torch.float64) - x_ref.grad).abs().max().item()
            assert err < atol, f"RoPE backward err={err} >= {atol} for {dtype}"


# ============================================================================
# 2. FP32-Accumulated LayerNorm Tests (Gate 1 & Gate 2)
# ============================================================================


@pytest.mark.gpu
class TestGlm5LayerNormFp32:
    @pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float32])
    def test_gate1_batch_invariance_1_to_4097_and_param_dtype_parity(
        self,
        out_dtype: torch.dtype,
    ) -> None:
        _require_sm100()
        dev = torch.device("cuda", torch.cuda.current_device())
        torch.manual_seed(11)
        d = GLM5_INDEXER_HEAD_DIM
        eps = GLM5_INDEXER_K_NORM_EPS

        x_full = torch.randn((4097, d), device=dev, dtype=torch.bfloat16)
        w_bf16 = torch.randn((d,), device=dev, dtype=torch.bfloat16)
        b_bf16 = torch.randn((d,), device=dev, dtype=torch.bfloat16)
        w_fp32 = w_bf16.to(torch.float32)
        b_fp32 = b_bf16.to(torch.float32)

        y_big = glm5_layernorm_fp32(x_full, w_fp32, b_fp32, eps=eps, output_dtype=out_dtype)
        for t in (1, 17, 129, 2049, 4097):
            y_t = glm5_layernorm_fp32(
                x_full[:t].contiguous(), w_fp32, b_fp32, eps=eps, output_dtype=out_dtype
            )
            assert _diff_bits(y_t, y_big[:t]) == 0, f"LayerNorm batch invariance failed at T={t}"

        # VeOmni BF16 params vs vLLM FP32 params (from same BF16 checkpoint) must match 0-ULP!
        y_bf16_params = glm5_layernorm_fp32(
            x_full[:129].contiguous(), w_bf16, b_bf16, eps=eps, output_dtype=out_dtype
        )
        assert _diff_bits(y_bf16_params, y_big[:129]) == 0

    def test_gate1_no_affine_large_width_and_cuda_graph(self) -> None:
        _require_sm100()
        dev = torch.device("cuda", torch.cuda.current_device())
        torch.manual_seed(12)

        # Optional weight=None / bias=None
        x = torch.randn((129, 128), device=dev, dtype=torch.bfloat16)
        y_none = glm5_layernorm_fp32(x, None, None, eps=1e-6)
        y_ref = F.layer_norm(x.float(), (128,), None, None, 1e-6).to(torch.bfloat16)
        assert (y_none.float() - y_ref.float()).abs().max().item() <= 2e-2

        # Large width D=2048 tiled path batch invariance
        x_wide = torch.randn((129, 2048), device=dev, dtype=torch.bfloat16)
        w_wide = torch.randn((2048,), device=dev, dtype=torch.float32)
        b_wide = torch.randn((2048,), device=dev, dtype=torch.float32)
        yw_129 = glm5_layernorm_fp32(x_wide, w_wide, b_wide, eps=1e-6)
        yw_1 = glm5_layernorm_fp32(x_wide[:1].contiguous(), w_wide, b_wide, eps=1e-6)
        yw_17 = glm5_layernorm_fp32(x_wide[:17].contiguous(), w_wide, b_wide, eps=1e-6)
        assert _diff_bits(yw_1, yw_129[:1]) == 0
        assert _diff_bits(yw_17, yw_129[:17]) == 0

        # CUDA Graph capture + changed-input replay
        w = torch.randn((128,), device=dev, dtype=torch.float32)
        b = torch.randn((128,), device=dev, dtype=torch.float32)
        x_buf = x.clone()
        _ = glm5_layernorm_fp32(x_buf, w, b, eps=1e-6)
        torch.cuda.synchronize(dev)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            y_graph = glm5_layernorm_fp32(x_buf, w, b, eps=1e-6)

        x_new = torch.randn_like(x_buf)
        x_buf.copy_(x_new)
        g.replay()
        y_eager = glm5_layernorm_fp32(x_new, w, b, eps=1e-6)
        assert _diff_bits(y_graph, y_eager) == 0

    @pytest.mark.parametrize("param_dtype", [torch.float32, torch.bfloat16])
    @pytest.mark.parametrize("width", [128, 2048])
    def test_gate2_reference_and_autograd_backward(
        self,
        param_dtype: torch.dtype,
        width: int,
    ) -> None:
        _require_sm100()
        dev = torch.device("cuda", torch.cuda.current_device())
        torch.manual_seed(13 + width)

        x = torch.randn((129, width), device=dev, dtype=torch.bfloat16, requires_grad=True)
        w = torch.randn((width,), device=dev, dtype=param_dtype, requires_grad=True)
        b = torch.randn((width,), device=dev, dtype=param_dtype, requires_grad=True)
        grad_out = torch.randn((129, width), device=dev, dtype=torch.bfloat16)

        y = glm5_layernorm_fp32(x, w, b, eps=GLM5_INDEXER_K_NORM_EPS)
        y.backward(grad_out)

        x_ref = x.detach().to(torch.float64).requires_grad_(True)
        w_ref = w.detach().to(torch.float64).requires_grad_(True)
        b_ref = b.detach().to(torch.float64).requires_grad_(True)
        y_ref = F.layer_norm(x_ref, (width,), w_ref, b_ref, GLM5_INDEXER_K_NORM_EPS)
        y_ref.backward(grad_out.to(torch.float64))

        # Forward parity (BF16 output lattice)
        fwd_cos = F.cosine_similarity(y.float().flatten(), y_ref.float().flatten(), dim=0).item()
        fwd_mae = (y.float() - y_ref.float()).abs().mean().item()
        assert fwd_cos > 0.99999 and fwd_mae < 5e-3

        # Backward parity
        assert x.grad is not None and w.grad is not None and b.grad is not None
        assert torch.isfinite(x.grad).all() and torch.isfinite(w.grad).all() and torch.isfinite(b.grad).all()

        dx_cos = F.cosine_similarity(x.grad.float().flatten(), x_ref.grad.float().flatten(), dim=0).item()
        dw_cos = F.cosine_similarity(w.grad.float().flatten(), w_ref.grad.float().flatten(), dim=0).item()
        db_cos = F.cosine_similarity(b.grad.float().flatten(), b_ref.grad.float().flatten(), dim=0).item()
        assert dx_cos > 0.9999 and dw_cos > 0.9999 and db_cos > 0.9999


# ============================================================================
# 3. NoAux-TC Sigmoid MoE Router Tests (Gate 1 & Gate 2)
# ============================================================================


@pytest.mark.gpu
class TestGlm5TopkRouter:
    @pytest.mark.parametrize("weight_dtype", [torch.bfloat16, torch.float32])
    def test_gate1_batch_invariance_1_to_2049(self, weight_dtype: torch.dtype) -> None:
        _require_sm100()
        dev = torch.device("cuda", torch.cuda.current_device())
        torch.manual_seed(21)

        max_t = 2049
        x_full = torch.randn((max_t, GLM5_HIDDEN_SIZE), device=dev, dtype=torch.bfloat16) * 0.1
        w = torch.randn((GLM5_NUM_EXPERTS, GLM5_HIDDEN_SIZE), device=dev, dtype=weight_dtype) * 0.05
        bias = torch.randn((GLM5_NUM_EXPERTS,), device=dev, dtype=torch.float32) * 0.05

        logits_big, weights_big, ids_big = glm5_topk_router(
            x_full,
            w,
            bias,
            n_group=1,
            topk_group=1,
            top_k=GLM5_TOP_K,
            norm_topk_prob=True,
            routed_scaling_factor=GLM5_ROUTED_SCALING_FACTOR,
        )
        assert logits_big.dtype == torch.float32
        assert weights_big.dtype == torch.float32
        assert ids_big.dtype == torch.int32

        for t in (1, 17, 65, 129, 385, 1537, 2049):
            l_t, w_t, i_t = glm5_topk_router(
                x_full[:t].contiguous(),
                w,
                bias,
                n_group=1,
                topk_group=1,
                top_k=GLM5_TOP_K,
                norm_topk_prob=True,
                routed_scaling_factor=GLM5_ROUTED_SCALING_FACTOR,
            )
            assert _diff_bits(l_t, logits_big[:t]) == 0, f"router logits drift at T={t}, w={weight_dtype}"
            assert _diff_bits(w_t, weights_big[:t]) == 0, f"router weights drift at T={t}, w={weight_dtype}"
            assert _diff_bits(i_t, ids_big[:t]) == 0, f"router ids drift at T={t}, w={weight_dtype}"

        # Cross-dtype 0-ULP parity: BF16 weight vs FP32 copy of same BF16 weight must match 0-ULP!
        if weight_dtype is torch.bfloat16:
            l_f32_copy = glm5_router_logits(x_full[:129].contiguous(), w.to(torch.float32))
            assert _diff_bits(l_f32_copy, logits_big[:129]) == 0
        else:
            # True FP32 weight must preserve full FP32 precision (not silent TF32 truncation).
            ref_64 = (x_full[:129].double() @ w.double().T).float()
            assert (logits_big[:129] - ref_64).abs().max().item() < 5e-6

    def test_gate1_deterministic_tie_breaking_and_groups(self) -> None:
        _require_sm100()
        dev = torch.device("cuda", torch.cuda.current_device())

        # Case A: All exact zeros -> sigmoid = 0.5 for all 256 experts -> must pick [0..7].
        logits_zero = torch.zeros((17, GLM5_NUM_EXPERTS), device=dev, dtype=torch.float32)
        bias_zero = torch.zeros((GLM5_NUM_EXPERTS,), device=dev, dtype=torch.float32)
        w_z, ids_z = glm5_noaux_tc_routing(logits_zero, bias_zero, top_k=8, routed_scaling_factor=2.5)
        expected_ids = torch.arange(8, device=dev, dtype=torch.int32).unsqueeze(0).expand(17, 8)
        assert torch.equal(ids_z, expected_ids)
        assert torch.allclose(w_z, torch.full_like(w_z, 2.5 / 8.0), atol=1e-6)

        # Case B: Exact ties at top-8 boundary + signed zero canonicalization (-0.0 vs +0.0).
        logits_tie = torch.full((4, 256), -10.0, device=dev, dtype=torch.float32)
        # Put 3 strict winners at [200, 150, 100] and 10 tied candidates at [5, 10, 20, 30, 40, 50, 60, 70, 80, 90]
        logits_tie[:, 200] = 5.0
        logits_tie[:, 150] = 4.0
        logits_tie[:, 100] = 3.0
        tied_experts = [90, 80, 70, 60, 50, 40, 30, 20, 10, 5]
        for idx, eid in enumerate(tied_experts):
            logits_tie[:, eid] = -0.0 if (idx % 2 == 0) else 0.0
        _, ids_t = glm5_noaux_tc_routing(logits_tie, None, top_k=8, routed_scaling_factor=2.5)
        # First 3 are 200, 150, 100; next 5 MUST be lowest expert_ids among tied: 5, 10, 20, 30, 40!
        expected = torch.tensor([200, 150, 100, 5, 10, 20, 30, 40], device=dev, dtype=torch.int32)
        for r in range(4):
            assert torch.equal(ids_t[r], expected)

        # Case C: Multi-group NoAux-TC (n_group=8, topk_group=4) parity & deterministic group ties.
        torch.manual_seed(77)
        logits_g = torch.randn((33, 256), device=dev, dtype=torch.float32)
        bias_g = torch.randn((256,), device=dev, dtype=torch.float32) * 0.1
        w_g, ids_g = glm5_noaux_tc_routing(
            logits_g, bias_g, n_group=8, topk_group=4, top_k=8, norm_topk_prob=True, routed_scaling_factor=2.5
        )
        # Batch invariance on grouped routing
        w_g1, ids_g1 = glm5_noaux_tc_routing(
            logits_g[:1].contiguous(), bias_g, n_group=8, topk_group=4, top_k=8, norm_topk_prob=True, routed_scaling_factor=2.5
        )
        assert _diff_bits(w_g1, w_g[:1]) == 0
        assert _diff_bits(ids_g1, ids_g[:1]) == 0

        # Exact reference match on tie-free multi-group inputs
        scores = torch.sigmoid(logits_g.double())
        choice = scores + bias_g.double()
        g_scores = choice.view(33, 8, 32).topk(2, dim=-1).values.sum(dim=-1)
        g_idx = g_scores.topk(4, dim=-1).indices
        g_mask = torch.zeros_like(g_scores, dtype=torch.bool).scatter_(1, g_idx, True)
        mask = g_mask.unsqueeze(-1).expand(-1, 8, 32).reshape(33, 256)
        ref_ids = choice.masked_fill(~mask, float("-inf")).topk(8, dim=-1, sorted=True).indices.to(torch.int32)
        ref_w = scores.gather(1, ref_ids.long())
        ref_w = (ref_w / (ref_w.sum(dim=-1, keepdim=True) + GLM5_NORM_TOPK_EPS) * 2.5).float()
        assert torch.equal(ids_g, ref_ids)
        assert (w_g - ref_w).abs().max().item() < 1e-6

    @pytest.mark.parametrize("num_tokens", [16, 129, 513])
    def test_gate1_cuda_graph_capture_and_replay(self, num_tokens: int) -> None:
        _require_sm100()
        dev = torch.device("cuda", torch.cuda.current_device())
        torch.manual_seed(31 + num_tokens)

        x_buf = torch.randn((num_tokens, GLM5_HIDDEN_SIZE), device=dev, dtype=torch.bfloat16) * 0.1
        w = torch.randn((GLM5_NUM_EXPERTS, GLM5_HIDDEN_SIZE), device=dev, dtype=torch.bfloat16) * 0.05
        bias = torch.randn((GLM5_NUM_EXPERTS,), device=dev, dtype=torch.float32) * 0.05

        _ = glm5_topk_router(x_buf, w, bias)
        torch.cuda.synchronize(dev)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            l_g, w_g, i_g = glm5_topk_router(x_buf, w, bias)

        x_new = torch.randn_like(x_buf) * 0.1
        x_buf.copy_(x_new)
        g.replay()
        l_e, w_e, i_e = glm5_topk_router(x_new, w, bias)
        assert _diff_bits(l_g, l_e) == 0
        assert _diff_bits(w_g, w_e) == 0
        assert _diff_bits(i_g, i_e) == 0

    @pytest.mark.parametrize("weight_dtype", [torch.bfloat16, torch.float32])
    @pytest.mark.parametrize("norm_topk_prob", [True, False])
    def test_gate2_reference_and_autograd_backward(
        self,
        weight_dtype: torch.dtype,
        norm_topk_prob: bool,
    ) -> None:
        _require_sm100()
        dev = torch.device("cuda", torch.cuda.current_device())
        torch.manual_seed(41 + int(norm_topk_prob))

        # Test 3D [B, S, H] input shape matching VeOmni GlmMoeDsaTopkRouter.
        x = (torch.randn((2, 33, GLM5_HIDDEN_SIZE), device=dev, dtype=torch.bfloat16) * 0.1).requires_grad_(True)
        w = (torch.randn((GLM5_NUM_EXPERTS, GLM5_HIDDEN_SIZE), device=dev, dtype=weight_dtype) * 0.05).requires_grad_(True)
        bias = torch.randn((GLM5_NUM_EXPERTS,), device=dev, dtype=torch.float32) * 0.05

        logits, topk_w, topk_ids = glm5_topk_router(
            x,
            w,
            bias,
            n_group=1,
            topk_group=1,
            top_k=GLM5_TOP_K,
            norm_topk_prob=norm_topk_prob,
            routed_scaling_factor=GLM5_ROUTED_SCALING_FACTOR,
        )

        x_ref = x.detach().to(torch.float64).requires_grad_(True)
        w_ref = w.detach().to(torch.float64).requires_grad_(True)
        logits_ref, topk_w_ref, topk_ids_ref = _ref_noaux_tc_router_fp64(
            x_ref,
            w_ref,
            bias,
            n_group=1,
            topk_group=1,
            top_k=GLM5_TOP_K,
            norm_topk_prob=norm_topk_prob,
            routed_scaling_factor=GLM5_ROUTED_SCALING_FACTOR,
        )

        # Forward Gate 2 parity
        assert (logits.double() - logits_ref).abs().max().item() < 1e-3
        assert torch.equal(topk_ids, topk_ids_ref.to(torch.int32))
        assert (topk_w.double() - topk_w_ref).abs().max().item() < 5e-4

        # Backward Gate 2: loss depends on topk_weights (plus auxiliary logits grad)
        gw = torch.randn_like(topk_w)
        gl = torch.randn_like(logits) * 0.01
        loss = (topk_w * gw).sum() + (logits * gl).sum()
        loss.backward()

        loss_ref = (topk_w_ref * gw.double()).sum() + (logits_ref * gl.double()).sum()
        loss_ref.backward()

        assert x.grad is not None and w.grad is not None
        assert x.grad.shape == x.shape and w.grad.shape == w.shape
        assert torch.isfinite(x.grad).all() and torch.isfinite(w.grad).all()

        dx_cos = F.cosine_similarity(x.grad.float().flatten(), x_ref.grad.float().flatten(), dim=0).item()
        dw_cos = F.cosine_similarity(w.grad.float().flatten(), w_ref.grad.float().flatten(), dim=0).item()
        assert dx_cos > 0.9999, f"router dx cosine={dx_cos}"
        assert dw_cos > 0.9999, f"router dw cosine={dw_cos}"


# ============================================================================
# 4. GLM-5 Shape Compatibility Audit of `kernels/common/` (Read-Only)
# ============================================================================


@pytest.mark.gpu
class TestGlm5CommonKernelsAudit:
    @pytest.mark.parametrize(
        "name,n,k",
        [
            ("q_a_proj", 2048, 6144),
            ("kv_a_proj_with_mqa", 576, 6144),
            ("fused_qkv_a_proj", 2624, 6144),
            ("q_b_proj", 16384, 2048),
            ("kv_b_proj", 28672, 512),
            ("o_proj", 6144, 16384),
            ("dense_mlp_up", 12288, 6144),
            ("dense_mlp_down", 6144, 12288),
            ("shared_mlp_up", 2048, 6144),
            ("shared_mlp_down", 6144, 2048),
            ("indexer_wq_b", 4096, 2048),
            ("indexer_wk", 128, 6144),
            ("indexer_weights_proj", 32, 6144),
            ("lm_head", 154880, 6144),
        ],
    )
    def test_common_linear_sm100_core_glm5_shapes(self, name: str, n: int, k: int) -> None:
        _require_sm100()
        from invariant_kernel.kernels.common.linear import sm100_core
        from invariant_kernel.kernels.common.linear.deep_gemm_loader import make_deep_gemm_loader

        dev = torch.device("cuda", torch.cuda.current_device())
        loader = make_deep_gemm_loader(
            required_version=None,
            consumer_label="glm5 audit",
            allow_vllm_vendored=True,
            require_bf16_gemm_nt=True,
        )
        torch.manual_seed(101 + n + k)
        x_full = torch.randn((257, k), device=dev, dtype=torch.bfloat16) * 0.05
        w = torch.randn((n, k), device=dev, dtype=torch.bfloat16) * 0.05

        spec_outs: dict[str, torch.Tensor] = {}
        for spec in ("deep_gemm", "L_64x32_c11", "Q_256x256_c21_clc_s6_e2"):
            outs = {}
            for t in (1, 17, 257):
                out = torch.empty((t, n), device=dev, dtype=torch.bfloat16)
                sm100_core.run_sm100_spec_into(
                    x_full[:t].contiguous(), w, out, spec=spec, load_deep_gemm_fn=loader
                )
                outs[t] = out
            assert _diff_bits(outs[1], outs[257][:1]) == 0, f"{name}/{spec} T=1 vs T=257 drift"
            assert _diff_bits(outs[17], outs[257][:17]) == 0, f"{name}/{spec} T=17 vs T=257 drift"
            spec_outs[spec] = outs[257]

        # Cross-spec 0-ULP equivalence: deep_gemm == Lean == QuACK.
        assert _diff_bits(spec_outs["deep_gemm"], spec_outs["L_64x32_c11"]) == 0
        assert _diff_bits(spec_outs["deep_gemm"], spec_outs["Q_256x256_c21_clc_s6_e2"]) == 0

    @pytest.mark.parametrize("width,eps", [(512, 1e-6), (2048, 1e-6)])
    def test_common_rms_norm_supported_glm5_lora_widths(self, width: int, eps: float) -> None:
        _require_sm100()
        from invariant_kernel.kernels.common import rms_norm

        dev = torch.device("cuda", torch.cuda.current_device())
        torch.manual_seed(202 + width)
        x_full = torch.randn((257, width), device=dev, dtype=torch.bfloat16)
        w = torch.randn((width,), device=dev, dtype=torch.bfloat16)

        y1 = rms_norm.sm100_rms_norm_forward(x_full[:1].contiguous(), w, eps, zero_centered=False)
        y17 = rms_norm.sm100_rms_norm_forward(x_full[:17].contiguous(), w, eps, zero_centered=False)
        y257 = rms_norm.sm100_rms_norm_forward(x_full, w, eps, zero_centered=False)
        assert _diff_bits(y1, y257[:1]) == 0
        assert _diff_bits(y17, y257[:17]) == 0

        ref = (x_full.float() * torch.rsqrt(x_full.float().pow(2).mean(-1, keepdim=True) + eps) * w.float()).to(
            torch.bfloat16
        )
        assert (y257.float() - ref.float()).abs().max().item() < 2e-2

        g = torch.randn_like(x_full)
        dx, dw = rms_norm.sm100_rms_norm_backward(
            x_full, g, w, eps, needs_input_grad=True, needs_weight_grad=True, zero_centered=False
        )
        assert dx is not None and dw is not None
        assert torch.isfinite(dx).all() and torch.isfinite(dw).all()

    def test_common_rms_norm_h6144_supported_and_zero_ulp(self) -> None:
        """GLM-5.3 hidden width H=6144 is supported in `common/rms_norm` with 0-ULP parity."""
        _require_sm100()
        from invariant_kernel.kernels.common import rms_norm

        assert 6144 in rms_norm.SM100_RMS_NORM_WIDTHS
        dev = torch.device("cuda", torch.cuda.current_device())
        torch.manual_seed(203)
        x = torch.randn((17, 6144), device=dev, dtype=torch.bfloat16)
        w = torch.ones((6144,), device=dev, dtype=torch.bfloat16)
        ref = (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-5)).to(torch.bfloat16)
        y17 = rms_norm.sm100_rms_norm_forward(x, w, 1e-5, zero_centered=False)
        y1 = rms_norm.sm100_rms_norm_forward(x[:1].contiguous(), w, 1e-5, zero_centered=False)
        assert torch.isfinite(y17).all()
        assert (y17.float() - ref.float()).abs().max().item() < 2e-2
        assert _diff_bits(y1, y17[:1]) == 0

    def test_common_moe_sm100_swiglu_glm5_shape_fwd_and_bwd(self) -> None:
        _require_sm100()
        from invariant_kernel.kernels.common.moe import sm100_swiglu, sm100_swiglu_backward

        dev = torch.device("cuda", torch.cuda.current_device())
        h, e, inter, k = 6144, 256, 2048, 8
        torch.manual_seed(303)
        w13 = (torch.randn((e, 2 * inter, h), device=dev, dtype=torch.bfloat16) * 0.02).contiguous()
        w2 = (torch.randn((e, h, inter), device=dev, dtype=torch.bfloat16) * 0.02).contiguous()

        geom = sm100_swiglu.infer_geometry(w13, w2, k)
        assert (geom.hidden, geom.intermediate, geom.local_experts, geom.top_k) == (h, inter, e, k)

        # Include T=2049 to verify 0-ULP across small-M Triton (< 2048) AND QuACK SM100 (>= 2048).
        max_t = 2049
        x_full = (torch.randn((max_t, h), device=dev, dtype=torch.bfloat16) * 0.1).contiguous()
        logits = torch.randn((max_t, e), device=dev, dtype=torch.float32)
        topk_w, topk_ids = torch.topk(logits, k, dim=-1)
        topk_w = (torch.softmax(topk_w, dim=-1) * GLM5_ROUTED_SCALING_FACTOR).contiguous()
        topk_ids = topk_ids.to(torch.int32).contiguous()

        y2049 = sm100_swiglu.sm100_swiglu_moe_forward(x_full, w13, w2, topk_w, topk_ids)
        for t in (1, 17, 257):
            yt = sm100_swiglu.sm100_swiglu_moe_forward(
                x_full[:t].contiguous(), w13, w2, topk_w[:t].contiguous(), topk_ids[:t].contiguous()
            )
            assert _diff_bits(yt, y2049[:t]) == 0, f"SwiGLU MoE drift at T={t} vs T=2049"

        # Backward finiteness check
        g = torch.randn((17, h), device=dev, dtype=torch.bfloat16) * 0.1
        dx, dw13, dw2, droute = sm100_swiglu_backward.sm100_swiglu_moe_backward(
            x_full[:17].contiguous(), w13, w2, topk_w[:17].contiguous(), g, topk_ids[:17].contiguous()
        )
        assert all(z is not None and torch.isfinite(z).all() for z in (dx, dw13, dw2, droute))

    def test_common_logprob_sm100_selected_glm5_vocab_154880(self) -> None:
        _require_sm100()
        from invariant_kernel.kernels.common.logprob import selected_backward, sm100_selected

        dev = torch.device("cuda", torch.cuda.current_device())
        vocab = 154_880
        torch.manual_seed(404)
        logits_full = torch.randn((257, vocab), device=dev, dtype=torch.bfloat16)
        ids_full = torch.randint(0, vocab, (257,), device=dev, dtype=torch.int64)
        temps_full = torch.full((257,), 0.8, device=dev, dtype=torch.float32)

        for mc4 in (True, False):
            outs = {}
            for t in (1, 17, 257):
                out = torch.empty((t,), device=dev, dtype=torch.float32)
                sm100_selected.launch_sm100_selected_logprobs(
                    logits_full[:t].contiguous(),
                    ids_full[:t].contiguous(),
                    out,
                    num_token_ids=1,
                    max_contiguous_4=mc4,
                    scalar_topk=True,
                )
                outs[t] = out
            assert _diff_bits(outs[1], outs[257][:1]) == 0
            assert _diff_bits(outs[17], outs[257][:17]) == 0
            ref = F.log_softmax(logits_full[:17].float(), dim=-1).gather(1, ids_full[:17, None]).squeeze(1)
            assert (outs[17] - ref).abs().max().item() < 1e-4

        outs_t = {}
        for t in (1, 17, 257):
            out = torch.empty((t,), device=dev, dtype=torch.float32)
            sm100_selected.launch_sm100_tempered_selected_logprobs(
                logits_full[:t].contiguous(),
                ids_full[:t].contiguous(),
                temps_full[:t].contiguous(),
                out,
            )
            outs_t[t] = out
        assert _diff_bits(outs_t[1], outs_t[257][:1]) == 0
        assert _diff_bits(outs_t[17], outs_t[257][:17]) == 0

        # GLM-5.3 vocab V=154880 is supported by `selected_backward.selected_logprob_first_order_vjp`.
        probs = torch.softmax(logits_full[:4].float(), dim=-1).contiguous()
        grad_sel = torch.ones((4,), device=dev, dtype=torch.float32)
        dlogits = selected_backward.selected_logprob_first_order_vjp(probs, ids_full[:4], grad_sel, torch.bfloat16)
        assert dlogits.shape == (4, vocab) and dlogits.dtype == torch.bfloat16
        assert torch.isfinite(dlogits).all()


# ============================================================================
# 5. CPU Contract & Unit Tests (zero skips under `pytest --contract`)
# ============================================================================


def test_glm5_topk_router_fixed_topk_indices_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify ``glm5_topk_router(..., fixed_topk_indices=...)`` on CPU (no-grad & autograd paths)."""
    import invariant_kernel.kernels.glm5.router_rope as rr

    torch.manual_seed(314)
    num_tokens, hidden, num_experts, top_k = 7, 32, 16, 4
    x_2d = torch.randn((num_tokens, hidden), dtype=torch.bfloat16) * 0.25
    w = torch.randn((num_experts, hidden), dtype=torch.float32) * 0.1
    bias = torch.randn((num_experts,), dtype=torch.float32) * 0.05

    monkeypatch.setattr(rr, "glm5_router_logits", lambda x_in, w_in: F.linear(x_in.float(), w_in.float()))

    def _forbid_noaux(*_args, **_kwargs):
        raise AssertionError("glm5_noaux_tc_routing must not run when fixed_topk_indices is supplied")

    monkeypatch.setattr(rr, "glm5_noaux_tc_routing", _forbid_noaux)

    # Deliberately supply non-contiguous int64 indices (not matching arg-topk of logits)
    # to prove exact index preservation, dtype cast -> int32, and contiguous output.
    fixed_raw = torch.tensor(
        [
            [15, 2, 7, 0],
            [1, 3, 5, 9],
            [14, 12, 10, 8],
            [0, 1, 2, 3],
            [11, 6, 4, 13],
            [8, 7, 6, 5],
            [3, 15, 1, 14],
        ],
        dtype=torch.int64,
    )
    fixed_noncontig = fixed_raw.t().contiguous().t()
    assert not fixed_noncontig.is_contiguous()

    expected_logits = F.linear(x_2d.float(), w.float())
    selected_scores = expected_logits.gather(1, fixed_raw).sigmoid()

    # 1. Inference (no-grad) path: norm_topk_prob=True & False, 2D and 3D inputs, and T=0 empty batch.
    for norm_topk_prob in (True, False):
        scale = 2.5
        if norm_topk_prob:
            expected_w = (
                selected_scores / (selected_scores.sum(dim=-1, keepdim=True) + GLM5_NORM_TOPK_EPS)
            ) * scale
        else:
            expected_w = selected_scores * scale

        logits_out, weights_out, ids_out = glm5_topk_router(
            x_2d,
            w,
            bias,
            top_k=top_k,
            norm_topk_prob=norm_topk_prob,
            routed_scaling_factor=scale,
            fixed_topk_indices=fixed_noncontig,
        )
        assert ids_out.dtype is torch.int32 and ids_out.is_contiguous()
        assert torch.equal(ids_out, fixed_raw.to(torch.int32))
        assert torch.equal(logits_out, expected_logits)
        assert weights_out.dtype is torch.float32 and weights_out.is_contiguous()
        assert torch.equal(weights_out, expected_w)

    # 3D [B, S, H] input flattens cleanly while preserving fixed_topk_indices.
    x_3d = x_2d[:6].reshape(2, 3, hidden)
    logits_3d, weights_3d, ids_3d = glm5_topk_router(
        x_3d,
        w,
        bias,
        top_k=top_k,
        norm_topk_prob=True,
        routed_scaling_factor=2.5,
        fixed_topk_indices=fixed_raw[:6].to(torch.int32).contiguous(),
    )
    assert logits_3d.shape == (6, num_experts)
    assert weights_3d.shape == (6, top_k)
    assert torch.equal(ids_3d, fixed_raw[:6].to(torch.int32))

    # Empty T=0 batch (both no-grad and autograd paths).
    x_empty = torch.empty((0, hidden), dtype=torch.bfloat16)
    empty_ids = torch.empty((0, top_k), dtype=torch.int32)
    l0, w0, i0 = glm5_topk_router(x_empty, w, bias, top_k=top_k, fixed_topk_indices=empty_ids)
    assert l0.shape == (0, num_experts) and w0.shape == (0, top_k) and i0.shape == (0, top_k)

    # 2. Autograd path (_Glm5TopkRouterFn.apply): index preservation, non-differentiability,
    #    gradient flow through router_logits + topk_weights, 3D reshape, and T=0 backward zeros.
    import contextlib

    bwd_seen_ids: list[torch.Tensor] = []

    class _FakeRoutingBwdKernel:
        def __getitem__(self, _grid):
            def _launch(
                router_logits,
                topk_indices,
                gw_buf,
                d_logits,
                *_args,
                **_kwargs,
            ) -> None:
                del router_logits, gw_buf, d_logits
                bwd_seen_ids.append(topk_indices.clone())

            return _launch

    monkeypatch.setattr(torch.cuda, "device", lambda _dev: contextlib.nullcontext())
    monkeypatch.setattr(rr, "_glm5_noaux_tc_routing_bwd_kernel", _FakeRoutingBwdKernel())

    x_ag = x_2d[:6].reshape(2, 3, hidden).clone().requires_grad_(True)
    w_ag = w.to(torch.bfloat16).clone().requires_grad_(True)
    l_ag, wt_ag, id_ag = glm5_topk_router(
        x_ag,
        w_ag,
        bias,
        top_k=top_k,
        norm_topk_prob=True,
        routed_scaling_factor=2.5,
        fixed_topk_indices=fixed_noncontig[:6],
    )
    assert id_ag.dtype is torch.int32 and id_ag.is_contiguous()
    assert not id_ag.requires_grad
    assert l_ag.requires_grad and wt_ag.requires_grad
    assert torch.equal(id_ag, fixed_raw[:6].to(torch.int32))
    expected_l6 = F.linear(x_2d[:6].float(), w_ag.detach().float())
    sel6 = expected_l6.gather(1, fixed_raw[:6]).sigmoid()
    expected_w6 = (sel6 / (sel6.sum(dim=-1, keepdim=True) + GLM5_NORM_TOPK_EPS)) * 2.5
    assert torch.equal(wt_ag.detach(), expected_w6)

    g_logits = torch.randn_like(l_ag)
    l_ag.backward(g_logits)
    assert len(bwd_seen_ids) == 1 and torch.equal(bwd_seen_ids[0], fixed_raw[:6].to(torch.int32))
    assert x_ag.grad is not None and x_ag.grad.shape == (2, 3, hidden) and x_ag.grad.dtype is torch.bfloat16
    assert w_ag.grad is not None and w_ag.grad.shape == w_ag.shape and w_ag.grad.dtype is torch.bfloat16
    ref_dl = g_logits.to(torch.bfloat16)
    assert torch.equal(x_ag.grad, torch.mm(ref_dl, w_ag.detach()).reshape(2, 3, hidden))
    assert torch.equal(w_ag.grad, torch.mm(ref_dl.transpose(0, 1), x_2d[:6]))

    # T=0 autograd backward produces exact zero grads without launching CUDA kernels.
    x0_ag = torch.empty((0, hidden), dtype=torch.bfloat16, requires_grad=True)
    w0_ag = w.clone().requires_grad_(True)
    l0_ag, w0_out, _i0_ag = glm5_topk_router(
        x0_ag, w0_ag, bias, top_k=top_k, fixed_topk_indices=empty_ids
    )
    (l0_ag.sum() + w0_out.sum()).backward()
    assert x0_ag.grad is not None and x0_ag.grad.shape == (0, hidden)
    assert w0_ag.grad is not None and torch.equal(w0_ag.grad, torch.zeros_like(w))
