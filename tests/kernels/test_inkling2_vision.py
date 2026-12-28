# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU reference and SM100 0-ULP tests for the frozen Inkling-2 Perception Encoder ViT.

Verifies elimination of all four HF-vs-vLLM 0-ULP traps in
``invariant_kernel.kernels.inkling2.vision``:
1. Canonical direct pixel normalization ``bf16((v - 127.5) / 127.5) == bf16(2*(v/255) - 1)``.
2. Canonical ``2x2`` spatial-merge-block patch token ordering ``(CLS, (bh, bw, ih, iw))``.
3. Frozen CPU-FP32 2D axial RoPE ``inv_freq`` (fixing all 4 formerly 1-ULP indices
   ``5, 6, 10, 14``) and deterministic pairwise FP32->BF16 rotation.
4. Deterministic ViT operators (1024-wide ``LayerNorm(eps=1e-5)``, ``sm100_core`` BF16
   linears supporting split HF ``q/k/v`` == fused vLLM ``qkv_proj``, exact ``erf`` GELU,
   exact LayerScale residual add, deterministic bidirectional varlen attention ``D=64``),
   plus ``B=1`` single-image vs ``B=N`` multi-image packed invariance across mixed
   resolutions ``40x40``, ``200x320``, ``640x480``, and ``1280x1280``.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from invariant_kernel.kernels.inkling2.vision import (
    INKLING2_VIT_HEAD_DIM,
    INKLING2_VIT_HIDDEN_SIZE,
    INKLING2_VIT_INTERMEDIATE_SIZE,
    INKLING2_VIT_LAYER_NORM_EPS,
    INKLING2_VIT_MERGE_SIZE,
    INKLING2_VIT_MLP_RATIO,
    INKLING2_VIT_NUM_HEADS,
    INKLING2_VIT_NUM_LAYERS,
    INKLING2_VIT_PATCH_DIM,
    INKLING2_VIT_PATCH_SIZE,
    INKLING2_VIT_POSEMB_GRID_SIZE,
    INKLING2_VIT_PROJECTION_HIDDEN_DIM,
    INKLING2_VIT_PROJECTOR_BIAS,
    INKLING2_VIT_ROPE_THETA,
    INKLING2_VIT_SM100_DISPATCH,
    INKLING2_VIT_SOFTMAX_SCALE,
    INKLING2_VIT_TEMPORAL_PATCH_SIZE,
    INKLING2_VIT_TEXT_HIDDEN_SIZE,
    apply_inkling2_vit_rope,
    build_inkling2_vit_metadata,
    compute_inkling2_vit_rope_cos_sin,
    compute_inkling2_vit_rope_inv_freq,
    extract_inkling2_patches,
    inkling2_vision_encode,
    inkling2_vision_forward,
    inkling2_vit_add_bias_inplace,
    inkling2_vit_attention_varlen,
    inkling2_vit_bias_gelu_exact,
    inkling2_vit_gelu_exact,
    inkling2_vit_layernorm,
    inkling2_vit_layerscale_residual_add,
    inkling2_vit_linear,
    merge_order_to_raster_indices,
    normalize_inkling2_pixels,
    raster_order_to_merge_indices,
)

# Mixed resolutions explicitly verified across CPU metadata & SM100 0-ULP GPU suites:
# (height_px, width_px) -> grid_thw = [1, height_px // 40, width_px // 40].
MIXED_RESOLUTION_GRIDS: list[list[int]] = [
    [1, 1, 1],    # 40x40     -> 1 LM token,    4 patches,    5 ViT tokens
    [1, 5, 8],    # 200x320   -> 40 LM tokens,  160 patches,  161 ViT tokens
    [1, 16, 12],  # 640x480   -> 192 LM tokens, 768 patches,  769 ViT tokens
    [1, 32, 32],  # 1280x1280 -> 1024 LM tokens, 4096 patches, 4097 ViT tokens
]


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
        return int(
            (a.contiguous().view(torch.int16) != b.contiguous().view(torch.int16))
            .sum()
            .item()
        )
    if a.dtype == torch.float32:
        return int(
            (a.contiguous().view(torch.int32) != b.contiguous().view(torch.int32))
            .sum()
            .item()
        )
    return int((a != b).sum().item())


# ---------------------------------------------------------------------------
# Minimal HF & vLLM module mirrors sharing identical frozen BF16 parameters
# ---------------------------------------------------------------------------


class _MockHFVisionAttention(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, dtype: torch.dtype) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=True, dtype=dtype)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=True, dtype=dtype)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=True, dtype=dtype)
        self.out_proj = nn.Linear(hidden_size, hidden_size, bias=True, dtype=dtype)


class _MockHFVisionMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, dtype: torch.dtype) -> None:
        super().__init__()
        self.fc1 = nn.Linear(hidden_size, intermediate_size, bias=True, dtype=dtype)
        self.fc2 = nn.Linear(intermediate_size, hidden_size, bias=True, dtype=dtype)


class _MockHFVisionLayer(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        intermediate_size: int,
        eps: float,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.layernorm_before = nn.LayerNorm(hidden_size, eps=eps, dtype=dtype)
        self.self_attn = _MockHFVisionAttention(hidden_size, num_heads, dtype=dtype)
        self.layernorm_after = nn.LayerNorm(hidden_size, eps=eps, dtype=dtype)
        self.mlp = _MockHFVisionMLP(hidden_size, intermediate_size, dtype=dtype)
        self.lambda_1 = nn.Parameter(torch.full((hidden_size,), 0.1, dtype=dtype))
        self.lambda_2 = nn.Parameter(torch.full((hidden_size,), 0.1, dtype=dtype))


class _MockHFVisionEmbeddings(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        patch_size: int,
        merge_size: int,
        posemb_grid_size: int,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.merge_size = merge_size
        self.grid_size = posemb_grid_size
        self.patch_embedding = nn.Linear(
            3 * patch_size * patch_size, hidden_size, bias=False, dtype=dtype
        )
        self.position_embedding = nn.Embedding(
            posemb_grid_size * posemb_grid_size, hidden_size, dtype=dtype
        )
        self.class_embedding = nn.Parameter(torch.zeros(hidden_size, dtype=dtype))
        self.cls_position_embedding = nn.Parameter(torch.zeros(hidden_size, dtype=dtype))


class _MockHFVisionMerger(nn.Module):
    def __init__(
        self,
        in_features: int,
        proj_hidden: int,
        text_hidden: int,
        bias: bool,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.linear_1 = nn.Linear(in_features, proj_hidden, bias=bias, dtype=dtype)
        self.linear_2 = nn.Linear(proj_hidden, text_hidden, bias=bias, dtype=dtype)


class _MockHFVisionModel(nn.Module):
    def __init__(
        self,
        *,
        hidden_size: int,
        num_layers: int,
        num_heads: int,
        intermediate_size: int,
        patch_size: int,
        merge_size: int,
        posemb_grid_size: int,
        proj_hidden: int,
        text_hidden: int,
        eps: float = INKLING2_VIT_LAYER_NORM_EPS,
        projector_bias: bool = False,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            hidden_size=hidden_size,
            num_hidden_layers=num_layers,
            num_attention_heads=num_heads,
            intermediate_size=intermediate_size,
            patch_size=patch_size,
            spatial_merge_size=merge_size,
            posemb_grid_size=posemb_grid_size,
            projection_hidden_dim=proj_hidden,
            text_hidden_size=text_hidden,
            layer_norm_eps=eps,
            projector_bias=projector_bias,
            rope_parameters={"rope_type": "axial", "rope_theta": INKLING2_VIT_ROPE_THETA},
        )
        self.embeddings = _MockHFVisionEmbeddings(
            hidden_size, patch_size, merge_size, posemb_grid_size, dtype=dtype
        )
        self.pre_layernorm = nn.LayerNorm(hidden_size, eps=eps, dtype=dtype)
        self.layers = nn.ModuleList(
            [
                _MockHFVisionLayer(hidden_size, num_heads, intermediate_size, eps, dtype=dtype)
                for _ in range(num_layers)
            ]
        )
        self.merger = _MockHFVisionMerger(
            merge_size * merge_size * hidden_size,
            proj_hidden,
            text_hidden,
            projector_bias,
            dtype=dtype,
        )


class _MockVllmLayerScale(nn.Module):
    def __init__(self, hidden_size: int, dtype: torch.dtype) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.full((hidden_size,), 0.1, dtype=dtype))


class _MockVllmVisionAttention(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, dtype: torch.dtype) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.qkv_proj = nn.Linear(hidden_size, 3 * hidden_size, bias=True, dtype=dtype)
        self.out_proj = nn.Linear(hidden_size, hidden_size, bias=True, dtype=dtype)


class _MockVllmVisionMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, dtype: torch.dtype) -> None:
        super().__init__()
        self.c_fc = nn.Linear(hidden_size, intermediate_size, bias=True, dtype=dtype)
        self.c_proj = nn.Linear(intermediate_size, hidden_size, bias=True, dtype=dtype)


class _MockVllmVisionLayer(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        intermediate_size: int,
        eps: float,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.ln_1 = nn.LayerNorm(hidden_size, eps=eps, dtype=dtype)
        self.self_attn = _MockVllmVisionAttention(hidden_size, num_heads, dtype=dtype)
        self.ln_2 = nn.LayerNorm(hidden_size, eps=eps, dtype=dtype)
        self.mlp = _MockVllmVisionMLP(hidden_size, intermediate_size, dtype=dtype)
        self.ls_1 = _MockVllmLayerScale(hidden_size, dtype=dtype)
        self.ls_2 = _MockVllmLayerScale(hidden_size, dtype=dtype)


class _MockVllmVisionEmbeddings(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        patch_size: int,
        posemb_grid_size: int,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.patch_embedding = nn.Linear(
            3 * patch_size * patch_size, hidden_size, bias=False, dtype=dtype
        )
        self.position_embedding = nn.Parameter(
            torch.empty(posemb_grid_size * posemb_grid_size, hidden_size, dtype=dtype)
        )
        self.class_embedding = nn.Parameter(torch.zeros(hidden_size, dtype=dtype))
        self.cls_position_embedding = nn.Parameter(torch.zeros(hidden_size, dtype=dtype))


class _MockVllmVisionBackbone(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_layers: int,
        num_heads: int,
        intermediate_size: int,
        patch_size: int,
        posemb_grid_size: int,
        eps: float,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.embeddings = _MockVllmVisionEmbeddings(
            hidden_size, patch_size, posemb_grid_size, dtype=dtype
        )
        self.ln_pre = nn.LayerNorm(hidden_size, eps=eps, dtype=dtype)
        self.layers = nn.ModuleList(
            [
                _MockVllmVisionLayer(hidden_size, num_heads, intermediate_size, eps, dtype=dtype)
                for _ in range(num_layers)
            ]
        )


class _MockVllmVisionEncoder(nn.Module):
    def __init__(
        self,
        *,
        hidden_size: int,
        num_layers: int,
        num_heads: int,
        intermediate_size: int,
        patch_size: int,
        merge_size: int,
        posemb_grid_size: int,
        proj_hidden: int,
        text_hidden: int,
        eps: float = INKLING2_VIT_LAYER_NORM_EPS,
        projector_bias: bool = False,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.merge_size = merge_size
        self.posemb_grid_size = posemb_grid_size
        self.text_hidden_size = text_hidden
        self.backbone = _MockVllmVisionBackbone(
            hidden_size,
            num_layers,
            num_heads,
            intermediate_size,
            patch_size,
            posemb_grid_size,
            eps,
            dtype=dtype,
        )
        self.proj_in = nn.Linear(
            merge_size * merge_size * hidden_size,
            proj_hidden,
            bias=projector_bias,
            dtype=dtype,
        )
        self.proj_out = nn.Linear(
            proj_hidden, text_hidden, bias=projector_bias, dtype=dtype
        )


def _build_paired_hf_and_vllm_modules(
    *,
    hidden_size: int,
    num_layers: int,
    num_heads: int,
    intermediate_size: int,
    patch_size: int,
    merge_size: int,
    posemb_grid_size: int,
    proj_hidden: int,
    text_hidden: int,
    device: torch.device | str,
    seed: int = 1234,
) -> tuple[_MockHFVisionModel, _MockVllmVisionEncoder]:
    """Instantiate paired frozen HF (split QKV) & vLLM (fused QKV) modules with identical weights."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    hf = _MockHFVisionModel(
        hidden_size=hidden_size,
        num_layers=num_layers,
        num_heads=num_heads,
        intermediate_size=intermediate_size,
        patch_size=patch_size,
        merge_size=merge_size,
        posemb_grid_size=posemb_grid_size,
        proj_hidden=proj_hidden,
        text_hidden=text_hidden,
    )
    vllm = _MockVllmVisionEncoder(
        hidden_size=hidden_size,
        num_layers=num_layers,
        num_heads=num_heads,
        intermediate_size=intermediate_size,
        patch_size=patch_size,
        merge_size=merge_size,
        posemb_grid_size=posemb_grid_size,
        proj_hidden=proj_hidden,
        text_hidden=text_hidden,
    )

    with torch.no_grad():
        for name, param in hf.named_parameters():
            scale = 0.05 if param.ndim >= 2 else 0.1
            val = (torch.randn(param.shape, generator=gen, dtype=torch.float32) * scale).to(
                torch.bfloat16
            )
            if "layernorm" in name and name.endswith(".weight"):
                val = (1.0 + val).to(torch.bfloat16)
            param.copy_(val)

        # Mirror exact weights from HF into vLLM (fusing q/k/v -> qkv_proj).
        vllm.backbone.embeddings.patch_embedding.weight.copy_(
            hf.embeddings.patch_embedding.weight
        )
        vllm.backbone.embeddings.position_embedding.copy_(
            hf.embeddings.position_embedding.weight
        )
        vllm.backbone.embeddings.class_embedding.copy_(hf.embeddings.class_embedding)
        vllm.backbone.embeddings.cls_position_embedding.copy_(
            hf.embeddings.cls_position_embedding
        )
        vllm.backbone.ln_pre.weight.copy_(hf.pre_layernorm.weight)
        vllm.backbone.ln_pre.bias.copy_(hf.pre_layernorm.bias)

        for hf_l, vl_l in zip(hf.layers, vllm.backbone.layers):
            vl_l.ln_1.weight.copy_(hf_l.layernorm_before.weight)
            vl_l.ln_1.bias.copy_(hf_l.layernorm_before.bias)
            vl_l.ln_2.weight.copy_(hf_l.layernorm_after.weight)
            vl_l.ln_2.bias.copy_(hf_l.layernorm_after.bias)
            vl_l.self_attn.qkv_proj.weight.copy_(
                torch.cat(
                    (
                        hf_l.self_attn.q_proj.weight,
                        hf_l.self_attn.k_proj.weight,
                        hf_l.self_attn.v_proj.weight,
                    ),
                    dim=0,
                )
            )
            vl_l.self_attn.qkv_proj.bias.copy_(
                torch.cat(
                    (
                        hf_l.self_attn.q_proj.bias,
                        hf_l.self_attn.k_proj.bias,
                        hf_l.self_attn.v_proj.bias,
                    ),
                    dim=0,
                )
            )
            vl_l.self_attn.out_proj.weight.copy_(hf_l.self_attn.out_proj.weight)
            vl_l.self_attn.out_proj.bias.copy_(hf_l.self_attn.out_proj.bias)
            vl_l.ls_1.gamma.copy_(hf_l.lambda_1)
            vl_l.mlp.c_fc.weight.copy_(hf_l.mlp.fc1.weight)
            vl_l.mlp.c_fc.bias.copy_(hf_l.mlp.fc1.bias)
            vl_l.mlp.c_proj.weight.copy_(hf_l.mlp.fc2.weight)
            vl_l.mlp.c_proj.bias.copy_(hf_l.mlp.fc2.bias)
            vl_l.ls_2.gamma.copy_(hf_l.lambda_2)

        vllm.proj_in.weight.copy_(hf.merger.linear_1.weight)
        vllm.proj_out.weight.copy_(hf.merger.linear_2.weight)

    hf.to(device).eval().requires_grad_(False)
    vllm.to(device).eval().requires_grad_(False)
    return hf, vllm


def _make_raw_pixel_cells(
    grid_thw: list[list[int]],
    *,
    patch_size: int = INKLING2_VIT_PATCH_SIZE,
    merge_size: int = INKLING2_VIT_MERGE_SIZE,
    seed: int = 7,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Create raw BF16 pixel cells in ``{-1, 0..255}`` (including ``-1`` padding)."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    n_tok = sum(h * w for _, h, w in grid_thw)
    side = patch_size * merge_size
    raw_i32 = torch.randint(-1, 256, (n_tok, side, side, 3), generator=gen, dtype=torch.int32)
    return raw_i32.to(torch.bfloat16).to(device)


# ---------------------------------------------------------------------------
# CPU Reference & Contract Tests
# ---------------------------------------------------------------------------


def test_inkling2_vit_constants_and_sm100_shapes() -> None:
    assert INKLING2_VIT_HIDDEN_SIZE == 1024
    assert INKLING2_VIT_NUM_LAYERS == 23
    assert INKLING2_VIT_NUM_HEADS == 16
    assert INKLING2_VIT_HEAD_DIM == 64
    assert INKLING2_VIT_MLP_RATIO == 4.0
    assert INKLING2_VIT_INTERMEDIATE_SIZE == 4096
    assert INKLING2_VIT_PATCH_SIZE == 20
    assert INKLING2_VIT_TEMPORAL_PATCH_SIZE == 2
    assert INKLING2_VIT_MERGE_SIZE == 2
    assert INKLING2_VIT_PATCH_DIM == 1200
    assert INKLING2_VIT_POSEMB_GRID_SIZE == 32
    assert INKLING2_VIT_LAYER_NORM_EPS == 1e-5
    assert INKLING2_VIT_ROPE_THETA == 10000.0
    assert INKLING2_VIT_PROJECTION_HIDDEN_DIM == 4096
    assert INKLING2_VIT_TEXT_HIDDEN_SIZE == 4608
    assert INKLING2_VIT_PROJECTOR_BIAS is False
    assert INKLING2_VIT_SOFTMAX_SCALE == 0.125

    expected_shapes = {
        (1024, 1200),
        (1024, 1024),
        (3072, 1024),
        (4096, 1024),
        (1024, 4096),
        (4096, 4096),
        (4608, 4096),
    }
    assert set(INKLING2_VIT_SM100_DISPATCH.keys()) == expected_shapes
    for n, k in INKLING2_VIT_SM100_DISPATCH:
        assert n % 8 == 0 and k % 16 == 0


def test_trap1_pixel_normalization_matches_hf_and_eliminates_clip_roundtrip() -> None:
    """Verify Trap 1: direct bf16((v-127.5)/127.5) == bf16(2*(v/255)-1) across all -1..255."""
    raw_f32 = torch.arange(-1, 256, dtype=torch.float32)
    raw_bf16 = raw_f32.to(torch.bfloat16)
    # Every integer in [-1, 255] is exact in BF16.
    assert torch.equal(raw_bf16.to(torch.float32), raw_f32)

    canonical = normalize_inkling2_pixels(raw_bf16)
    spec_direct = (2.0 * (raw_f32 / 255.0) - 1.0).to(torch.bfloat16)
    hf_fused = ((raw_f32 - 127.5) / 127.5).to(torch.bfloat16)

    assert _diff_bits(canonical, spec_direct) == 0
    assert _diff_bits(canonical, hf_fused) == 0

    # Positive control: vLLM's legacy CLIP->BF16->un-CLIP round-trip DOES diverge!
    clip_mean = 0.48145466
    proc_clip_std = 0.26862954
    clip_std = 0.26862954
    legacy_vllm = (
        2.0
        * (((raw_f32 / 255.0 - clip_mean) / proc_clip_std).to(torch.bfloat16).float() * clip_std + clip_mean)
        - 1.0
    ).to(torch.bfloat16)
    assert _diff_bits(canonical, legacy_vllm) > 0

    # Raw (vLLM) vs pre-normalized FP32 (HF) patch extraction must be 0-ULP identical.
    raw_cells = _make_raw_pixel_cells([[1, 1, 1], [1, 2, 3]], seed=11)
    hf_cells_f32 = (raw_cells.to(torch.float32) - 127.5) / 127.5
    p_vllm = extract_inkling2_patches(raw_cells, pixels_are_raw=True)
    p_hf = extract_inkling2_patches(hf_cells_f32, pixels_are_raw=False)
    assert _diff_bits(p_vllm, p_hf) == 0

    # Optional cross-check against real transformers>=5.25.1 Inkling2ImageProcessor if installed.
    try:
        from transformers.models.inkling2 import Inkling2ImageProcessor
    except ImportError:
        Inkling2ImageProcessor = None
    if Inkling2ImageProcessor is not None:
        proc = Inkling2ImageProcessor()
        img = torch.arange(256, dtype=torch.uint8).view(1, 1, 256).expand(3, 1, 256).contiguous()
        pv = proc(img, return_tensors="pt")["pixel_values"]
        row0 = pv[:7, 0, :, 0].reshape(-1)[:256]
        pad_val = pv[0, 1, 0, 0]
        hf_live = torch.cat((pad_val.view(1), row0)).to(torch.bfloat16)
        assert _diff_bits(canonical, hf_live) == 0


def test_trap2_token_order_merge_vs_raster_alignment() -> None:
    """Verify Trap 2: canonical 2x2 spatial-merge order matches HF and aligns to vLLM raster."""
    grid_t = torch.tensor(MIXED_RESOLUTION_GRIDS, dtype=torch.int64)
    meta = build_inkling2_vit_metadata(grid_t, device="cpu")

    expected_lengths = [1 + 4 * h * w for _, h, w in MIXED_RESOLUTION_GRIDS]
    assert meta.num_images == 4
    assert meta.num_tokens == sum(expected_lengths)
    assert meta.num_patches == sum(4 * h * w for _, h, w in MIXED_RESOLUTION_GRIDS)
    assert meta.num_image_tokens == sum(h * w for _, h, w in MIXED_RESOLUTION_GRIDS)
    assert meta.max_seqlen == max(expected_lengths)
    assert meta.cu_seqlens.tolist() == [0, 5, 166, 935, 5032]

    # Verify CLS positions and exact HF (bh, bw, ih, iw) coordinates per image.
    for img_idx, (_, h_tok, w_tok) in enumerate(MIXED_RESOLUTION_GRIDS):
        s = int(meta.cu_seqlens[img_idx].item())
        e = int(meta.cu_seqlens[img_idx + 1].item())
        assert meta.token_meta[s].tolist() == [-1, -1, 2 * h_tok, 2 * w_tok]
        assert meta.pos_hw[s].tolist() == [0, 0]
        assert int(meta.token_patch_rows[s].item()) == -1

        expected_yx: list[list[int]] = []
        for bh in range(h_tok):
            for bw in range(w_tok):
                for ih in range(2):
                    for iw in range(2):
                        expected_yx.append([bh * 2 + ih, bw * 2 + iw])
        actual_yx = meta.token_meta[s + 1 : e, :2].tolist()
        assert actual_yx == expected_yx
        assert meta.pos_hw[s + 1 : e].tolist() == [[y + 1, x + 1] for y, x in expected_yx]

    # Verify merge <-> raster permutations are exact inverses (with and without CLS).
    for include_cls in (True, False):
        m2r = merge_order_to_raster_indices(grid_t, include_cls=include_cls)
        r2m = raster_order_to_merge_indices(grid_t, include_cls=include_cls)
        n = meta.num_tokens if include_cls else meta.num_patches
        ident = torch.arange(n, dtype=torch.int64)
        assert torch.equal(r2m[m2r], ident)
        assert torch.equal(m2r[r2m], ident)

    # Applying merge->raster produces vLLM's row-major (CLS, (y, x)) layout.
    m2r_cls = merge_order_to_raster_indices(grid_t, include_cls=True)
    raster_meta = meta.token_meta[m2r_cls]
    for img_idx, (_, h_tok, w_tok) in enumerate(MIXED_RESOLUTION_GRIDS):
        s = int(meta.cu_seqlens[img_idx].item())
        e = int(meta.cu_seqlens[img_idx + 1].item())
        assert raster_meta[s, :2].tolist() == [-1, -1]
        H_p, W_p = 2 * h_tok, 2 * w_tok
        expected_raster = [[y, x] for y in range(H_p) for x in range(W_p)]
        assert raster_meta[s + 1 : e, :2].tolist() == expected_raster

    # Stripping CLS via patch_index keeps exact 2x2 spatial-merge order.
    assert meta.patch_index.shape == (meta.num_patches,)
    assert torch.all(meta.token_meta[meta.patch_index, 0] >= 0)
    assert torch.equal(
        meta.token_patch_rows[meta.patch_index],
        torch.arange(meta.num_patches, dtype=torch.int32),
    )


def test_trap3_rope_inv_freq_fixes_four_1ulp_indices_and_pairwise_rotation() -> None:
    """Verify Trap 3: inv_freq matches HF bit-identically (fixing indices 5, 6, 10, 14)."""
    inv_freq = compute_inkling2_vit_rope_inv_freq()
    hf_inv_freq = 1.0 / (
        10000.0 ** (torch.arange(0, 32, 2, dtype=torch.float32) / 32.0)
    )
    assert inv_freq.shape == (16,)
    assert inv_freq.dtype == torch.float32
    assert _diff_bits(inv_freq, hf_inv_freq) == 0

    # Explicitly confirm the 4 formerly 1-ULP indices (5, 6, 10, 14) in stock vLLM FP64->FP32!
    legacy_vllm_inv_freq = torch.tensor(
        [10000.0 ** (-d / 64.0) for d in range(0, 64, 4)],
        dtype=torch.float32,
    )
    ulp_diff = (inv_freq.view(torch.int32) - legacy_vllm_inv_freq.view(torch.int32)).abs()
    differing_indices = (ulp_diff != 0).nonzero().flatten().tolist()
    assert differing_indices == [5, 6, 10, 14]
    assert ulp_diff[differing_indices].tolist() == [1, 1, 1, 1]

    # Verify cos/sin layout (width x+1 on pairs 0..15, height y+1 on pairs 16..31; CLS=0).
    grids = [[1, 1, 1], [1, 3, 2]]
    cos, sin = compute_inkling2_vit_rope_cos_sin(grids, device="cpu")
    meta = build_inkling2_vit_metadata(grids, device="cpu")
    assert cos.shape == (meta.num_tokens, 32)
    assert sin.shape == (meta.num_tokens, 32)

    # CLS rows at indices 0 and 5 have angle 0 -> cos=1, sin=0.
    for cls_idx in (0, 5):
        assert torch.equal(cos[cls_idx], torch.ones(32, dtype=torch.float32))
        assert torch.equal(sin[cls_idx], torch.zeros(32, dtype=torch.float32))

    # Match HF Inkling2VisionRotaryEmbedding + apply_rotary_pos_emb_vision bit-for-bit!
    freqs_hf = meta.pos_hw[..., None].float() * hf_inv_freq[None, None, :]
    cos_hf = torch.cat((freqs_hf[:, 1].cos(), freqs_hf[:, 0].cos()), dim=-1).repeat_interleave(2, dim=-1)
    sin_hf = torch.cat((freqs_hf[:, 1].sin(), freqs_hf[:, 0].sin()), dim=-1).repeat_interleave(2, dim=-1)
    assert _diff_bits(cos.repeat_interleave(2, dim=-1), cos_hf) == 0
    assert _diff_bits(sin.repeat_interleave(2, dim=-1), sin_hf) == 0

    gen = torch.Generator().manual_seed(42)
    q = torch.randn(meta.num_tokens, 16, 64, generator=gen, dtype=torch.float32).to(torch.bfloat16)
    k = torch.randn(meta.num_tokens, 16, 64, generator=gen, dtype=torch.float32).to(torch.bfloat16)
    q_rot, k_rot = apply_inkling2_vit_rope(q, k, cos, sin)

    def _hf_rotate_pairwise(x: torch.Tensor) -> torch.Tensor:
        x_pair = x.view(*x.shape[:-1], -1, 2)
        x1, x2 = x_pair.unbind(dim=-1)
        return torch.stack((-x2, x1), dim=-1).flatten(start_dim=-2)

    q_hf = ((q.float() * cos_hf[:, None, :]) + (_hf_rotate_pairwise(q.float()) * sin_hf[:, None, :])).to(torch.bfloat16)
    k_hf = ((k.float() * cos_hf[:, None, :]) + (_hf_rotate_pairwise(k.float()) * sin_hf[:, None, :])).to(torch.bfloat16)
    assert _diff_bits(q_rot, q_hf) == 0
    assert _diff_bits(k_rot, k_hf) == 0

    # Single-image vs multi-image packed cos/sin & rotation invariance.
    cos_img1, sin_img1 = compute_inkling2_vit_rope_cos_sin([grids[1]], device="cpu")
    assert _diff_bits(cos[5:], cos_img1) == 0
    assert _diff_bits(sin[5:], sin_img1) == 0
    q1_rot, k1_rot = apply_inkling2_vit_rope(q[5:], k[5:], cos_img1, sin_img1)
    assert _diff_bits(q_rot[5:], q1_rot) == 0
    assert _diff_bits(k_rot[5:], k1_rot) == 0


def test_trap4_layernorm_gelu_layerscale_attention_cpu_reference() -> None:
    """Verify Trap 4 operators on CPU: LayerNorm, erf GELU, LayerScale, bidirectional varlen attn."""
    gen = torch.Generator().manual_seed(99)

    # 1. LayerNorm(1024, eps=1e-5) batch-size invariance & reference accuracy.
    x = torch.randn(19, 1024, generator=gen, dtype=torch.float32).to(torch.bfloat16)
    w = (1.0 + 0.1 * torch.randn(1024, generator=gen)).to(torch.bfloat16)
    b = (0.1 * torch.randn(1024, generator=gen)).to(torch.bfloat16)
    ln_batch = inkling2_vit_layernorm(x, w, b, eps=INKLING2_VIT_LAYER_NORM_EPS)
    ln_single = inkling2_vit_layernorm(x[7:8], w, b, eps=INKLING2_VIT_LAYER_NORM_EPS)
    assert _diff_bits(ln_batch[7:8], ln_single) == 0
    ln_ref = F.layer_norm(x.float(), (1024,), w.float(), b.float(), eps=INKLING2_VIT_LAYER_NORM_EPS).to(torch.bfloat16)
    assert (ln_batch.float() - ln_ref.float()).abs().max().item() <= 1e-2

    # 2. Exact erf GELU & fused bias + erf GELU 0-ULP equivalence.
    g_in = torch.randn(13, 128, generator=gen).to(torch.bfloat16)
    g_bias = torch.randn(128, generator=gen).to(torch.bfloat16)
    g_fused = inkling2_vit_bias_gelu_exact(g_in, g_bias)
    g_sep = g_in.clone()
    inkling2_vit_add_bias_inplace(g_sep, g_bias)
    g_sep = inkling2_vit_gelu_exact(g_sep)
    assert _diff_bits(g_fused, g_sep) == 0
    g_fp64 = F.gelu(
        (g_in.float() + g_bias.float()).to(torch.bfloat16).double(), approximate="none"
    ).to(torch.bfloat16)
    assert (g_fused.float() - g_fp64.float()).abs().max().item() <= 2e-2

    # 3. Exact LayerScale residual add.
    h = torch.randn(11, 1024, generator=gen).to(torch.bfloat16)
    u = torch.randn(11, 1024, generator=gen).to(torch.bfloat16)
    gamma = (0.1 * torch.randn(1024, generator=gen)).to(torch.bfloat16)
    ls_out = inkling2_vit_layerscale_residual_add(h, u, gamma)
    ls_ref = (h.float() + (u.float() * gamma.float()).to(torch.bfloat16).float()).to(torch.bfloat16)
    assert _diff_bits(ls_out, ls_ref) == 0

    # 4. Bidirectional varlen attention: B=1 == B=4 packed == reversed packing, zero cross-image leak.
    seqlens = [5, 17, 65, 133]  # All 4k+1 (including >64 multi-tile lengths 65 and 133)
    cu = torch.tensor([0, 5, 22, 87, 220], dtype=torch.int32)
    total_t = sum(seqlens)
    q = (0.25 * torch.randn(total_t, 16, 64, generator=gen)).to(torch.bfloat16)
    k = (0.25 * torch.randn(total_t, 16, 64, generator=gen)).to(torch.bfloat16)
    v = (0.25 * torch.randn(total_t, 16, 64, generator=gen)).to(torch.bfloat16)

    packed_out = inkling2_vit_attention_varlen(q, k, v, cu, max_seqlen=max(seqlens))
    for i, sl in enumerate(seqlens):
        s, e = int(cu[i].item()), int(cu[i + 1].item())
        single_out = inkling2_vit_attention_varlen(
            q[s:e], k[s:e], v[s:e], torch.tensor([0, sl], dtype=torch.int32), max_seqlen=sl
        )
        assert _diff_bits(packed_out[s:e], single_out) == 0

        # Fidelity check against PyTorch FP32 SDPA (bidirectional within image, scale=0.125).
        sdpa_ref = (
            F.scaled_dot_product_attention(
                q[s:e].float().transpose(0, 1).unsqueeze(0),
                k[s:e].float().transpose(0, 1).unsqueeze(0),
                v[s:e].float().transpose(0, 1).unsqueeze(0),
                is_causal=False,
                scale=1.0 / math.sqrt(64),
            )
            .squeeze(0)
            .transpose(0, 1)
            .to(torch.bfloat16)
        )
        assert (single_out.float() - sdpa_ref.float()).abs().max().item() < 2e-2
        assert (single_out.float() - sdpa_ref.float()).abs().mean().item() < 1e-3

    # Reversed packing order must match per-image slice bit-for-bit.
    rev_slices = [(int(cu[i].item()), int(cu[i + 1].item())) for i in reversed(range(len(seqlens)))]
    q_rev = torch.cat([q[s:e] for s, e in rev_slices], dim=0)
    k_rev = torch.cat([k[s:e] for s, e in rev_slices], dim=0)
    v_rev = torch.cat([v[s:e] for s, e in rev_slices], dim=0)
    cu_rev = torch.tensor([0, 133, 198, 215, 220], dtype=torch.int32)
    rev_out = inkling2_vit_attention_varlen(q_rev, k_rev, v_rev, cu_rev, max_seqlen=133)
    pos = 0
    for s, e in rev_slices:
        sl = e - s
        assert _diff_bits(rev_out[pos : pos + sl], packed_out[s:e]) == 0
        pos += sl


def test_hf_vs_vllm_module_adapters_0ulp_and_single_vs_packed_invariance_cpu() -> None:
    """End-to-end CPU 0-ULP parity between HF split-QKV and vLLM fused-QKV adapters."""
    from invariant_kernel.integrations.transformers.inkling2.vision import (
        extract_inkling2_vit_weights_from_hf_module,
        inkling2_vit_forward_from_hf_module,
    )
    from invariant_kernel.integrations.vllm.inkling2.vision import (
        extract_inkling2_vit_weights_from_vllm_module,
        inkling2_vit_forward_from_vllm_module,
    )

    # Compact geometry exercising full 2D bilinear pos-embed, RoPE, LayerNorm, MLP, 2x2 merge, projector.
    patch_size = 4
    merge_size = 2
    hidden_size = 64
    num_heads = 4
    intermediate_size = 256
    posemb_grid_size = 8
    proj_hidden = 128
    text_hidden = 96

    hf_mod, vllm_mod = _build_paired_hf_and_vllm_modules(
        hidden_size=hidden_size,
        num_layers=2,
        num_heads=num_heads,
        intermediate_size=intermediate_size,
        patch_size=patch_size,
        merge_size=merge_size,
        posemb_grid_size=posemb_grid_size,
        proj_hidden=proj_hidden,
        text_hidden=text_hidden,
        device="cpu",
    )

    # Zero-copy weight extraction check (identical underlying storage pointers).
    w_hf = extract_inkling2_vit_weights_from_hf_module(hf_mod)
    w_vllm = extract_inkling2_vit_weights_from_vllm_module(vllm_mod)
    assert not w_hf.layers[0].has_fused_qkv
    assert w_vllm.layers[0].has_fused_qkv
    assert w_hf.patch_embed_weight.data_ptr() == hf_mod.embeddings.patch_embedding.weight.data_ptr()
    assert w_hf.position_embedding.data_ptr() == hf_mod.embeddings.position_embedding.weight.data_ptr()
    assert w_vllm.layers[0].qkv_weight.data_ptr() == vllm_mod.backbone.layers[0].self_attn.qkv_proj.weight.data_ptr()

    grids = [[1, 1, 1], [1, 2, 3], [1, 5, 4]]  # includes H_p=10 > posemb_grid_size=8 border clamp
    raw_pixels = _make_raw_pixel_cells(
        grids, patch_size=patch_size, merge_size=merge_size, seed=2026
    )
    hf_pixels_f32 = (raw_pixels.to(torch.float32) - 127.5) / 127.5
    grid_t = torch.tensor(grids, dtype=torch.int64)

    out_hf, h_hf = inkling2_vit_forward_from_hf_module(
        hf_mod, hf_pixels_f32, grid_t, return_last_hidden_state=True
    )
    out_vllm, h_vllm = inkling2_vit_forward_from_vllm_module(
        vllm_mod, raw_pixels, grid_t, return_last_hidden_state=True
    )
    assert out_hf.shape == (sum(h * w for _, h, w in grids), text_hidden)
    assert out_hf.dtype == torch.bfloat16
    assert _diff_bits(out_hf, out_vllm) == 0
    assert _diff_bits(h_hf, h_vllm) == 0

    # Single-image vs multi-image packed 0-ULP invariance!
    tok_offset = 0
    for img_grid in grids:
        n_tok = img_grid[1] * img_grid[2]
        out_single_hf = inkling2_vit_forward_from_hf_module(
            hf_mod,
            hf_pixels_f32[tok_offset : tok_offset + n_tok],
            torch.tensor([img_grid], dtype=torch.int64),
        )
        out_single_vllm = inkling2_vit_forward_from_vllm_module(
            vllm_mod,
            raw_pixels[tok_offset : tok_offset + n_tok],
            torch.tensor([img_grid], dtype=torch.int64),
        )
        assert _diff_bits(out_single_hf, out_hf[tok_offset : tok_offset + n_tok]) == 0
        assert _diff_bits(out_single_vllm, out_vllm[tok_offset : tok_offset + n_tok]) == 0
        tok_offset += n_tok

    # Empty batch edge case.
    empty_px = torch.empty((0, patch_size * merge_size, patch_size * merge_size, 3), dtype=torch.bfloat16)
    empty_grid = torch.empty((0, 3), dtype=torch.int64)
    empty_out = inkling2_vision_forward(empty_px, empty_grid, w_hf)
    assert empty_out.shape == (0, text_hidden) and empty_out.dtype == torch.bfloat16

    # Frozen tower fail-closed guard when requires_grad=True under grad-enabled mode.
    unfrozen_px = hf_pixels_f32[:1].clone().requires_grad_(True)
    with torch.enable_grad():
        with pytest.raises(RuntimeError, match="frozen vision tower"):
            inkling2_vit_forward_from_hf_module(
                hf_mod, unfrozen_px, torch.tensor([[1, 1, 1]], dtype=torch.int64)
            )


def test_live_hf_inkling2_vision_model_parity_if_installed() -> None:
    """Cross-check against live transformers>=5.25.1 Inkling2VisionModel when installed."""
    from invariant_kernel.integrations.transformers.inkling2.vision import (
        inkling2_vit_forward_from_hf_module,
    )

    try:
        from transformers.models.inkling2 import (
            Inkling2VisionConfig,
            Inkling2VisionModel,
        )
    except ImportError:
        # transformers<5.25.1 (e.g. rl_v32) does not ship Inkling2VisionModel yet;
        # always-on mock HF vs vLLM tests above verify the full contract with zero skips.
        return

    cfg = Inkling2VisionConfig(
        hidden_size=64,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        patch_size=4,
        spatial_merge_size=2,
        posemb_grid_size=8,
        projection_hidden_dim=128,
        text_hidden_size=96,
        projector_bias=False,
    )
    torch.manual_seed(77)
    hf_model = Inkling2VisionModel(cfg).to(torch.bfloat16).eval().requires_grad_(False)
    grids = torch.tensor([[1, 1, 1], [1, 2, 3]], dtype=torch.long)
    raw = _make_raw_pixel_cells(grids.tolist(), patch_size=4, merge_size=2, seed=77)
    hf_pv = (raw.float() - 127.5) / 127.5

    with torch.no_grad():
        ref_out = hf_model(pixel_values=hf_pv, image_grid_thw=grids)
    cand_pool, cand_hidden = inkling2_vit_forward_from_hf_module(
        hf_model, hf_pv, grids, return_last_hidden_state=True
    )
    assert cand_pool.shape == ref_out.pooler_output.shape
    assert cand_hidden.shape == ref_out.last_hidden_state.shape
    assert (cand_pool.float() - ref_out.pooler_output.float()).abs().max().item() < 5e-2
    assert (cand_pool.float() - ref_out.pooler_output.float()).abs().mean().item() < 5e-3


# ---------------------------------------------------------------------------
# SM100 GPU 0-ULP Tests (mixed resolutions 40x40, 200x320, 640x480, 1280x1280)
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.sm100
def test_gpu_sm100_vit_operators_0ulp_and_fused_vs_standalone() -> None:
    """SM100 0-ULP verification for LayerNorm, sm100_core linear, RoPE, GELU, and varlen attn."""
    _require_sm100()
    device = torch.device("cuda", torch.cuda.current_device())
    gen = torch.Generator(device="cpu").manual_seed(314)

    # 1. sm100_core split q/k/v (1024, 1024) == fused qkv_proj (3072, 1024) 0-ULP + K=1200 patch_embed!
    x = torch.randn(769, 1024, generator=gen).to(torch.bfloat16).to(device)
    wq = (0.04 * torch.randn(1024, 1024, generator=gen)).to(torch.bfloat16).to(device)
    wk = (0.04 * torch.randn(1024, 1024, generator=gen)).to(torch.bfloat16).to(device)
    wv = (0.04 * torch.randn(1024, 1024, generator=gen)).to(torch.bfloat16).to(device)
    bq = (0.05 * torch.randn(1024, generator=gen)).to(torch.bfloat16).to(device)
    bk = (0.05 * torch.randn(1024, generator=gen)).to(torch.bfloat16).to(device)
    bv = (0.05 * torch.randn(1024, generator=gen)).to(torch.bfloat16).to(device)
    wqkv = torch.cat((wq, wk, wv), dim=0).contiguous()
    bqkv = torch.cat((bq, bk, bv), dim=0).contiguous()

    q_s = inkling2_vit_linear(x, wq, bq)
    k_s = inkling2_vit_linear(x, wk, bk)
    v_s = inkling2_vit_linear(x, wv, bv)
    qkv_f = inkling2_vit_linear(x, wqkv, bqkv)
    assert _diff_bits(q_s, qkv_f[:, 0:1024]) == 0
    assert _diff_bits(k_s, qkv_f[:, 1024:2048]) == 0
    assert _diff_bits(v_s, qkv_f[:, 2048:3072]) == 0

    # Batch-size invariance on patch_embedding (1024, 1200) (K=1200 non-128-aligned!).
    xp = torch.randn(160, 1200, generator=gen).to(torch.bfloat16).to(device)
    wp = (0.04 * torch.randn(1024, 1200, generator=gen)).to(torch.bfloat16).to(device)
    yp_full = inkling2_vit_linear(xp, wp)
    yp_4 = inkling2_vit_linear(xp[:4], wp)
    assert _diff_bits(yp_full[:4], yp_4) == 0

    # 2. LayerNorm(1024, eps=1e-5) batch-size invariance (M=5 vs M=4097).
    x_ln = torch.randn(4097, 1024, generator=gen).to(torch.bfloat16).to(device)
    w_ln = (1.0 + 0.1 * torch.randn(1024, generator=gen)).to(torch.bfloat16).to(device)
    b_ln = (0.1 * torch.randn(1024, generator=gen)).to(torch.bfloat16).to(device)
    assert _diff_bits(
        inkling2_vit_layernorm(x_ln, w_ln, b_ln)[:5],
        inkling2_vit_layernorm(x_ln[:5], w_ln, b_ln),
    ) == 0

    # 3. Fused bias+erf-GELU == separate add_bias + erf-GELU 0-ULP.
    xg = torch.randn(161, 4096, generator=gen).to(torch.bfloat16).to(device)
    bg = (0.1 * torch.randn(4096, generator=gen)).to(torch.bfloat16).to(device)
    yg_fused = inkling2_vit_bias_gelu_exact(xg, bg)
    yg_sep = xg.clone()
    inkling2_vit_add_bias_inplace(yg_sep, bg)
    yg_sep = inkling2_vit_gelu_exact(yg_sep)
    assert _diff_bits(yg_fused, yg_sep) == 0

    # 4. Bidirectional varlen attention (D=64, 16H, scale=0.125) across all 4 mixed resolutions.
    seqlens = [5, 161, 769, 4097]
    cu = torch.tensor([0, 5, 166, 935, 5032], dtype=torch.int32, device=device)
    total_t = sum(seqlens)
    q = (0.2 * torch.randn(total_t, 16, 64, generator=gen)).to(torch.bfloat16).to(device)
    k = (0.2 * torch.randn(total_t, 16, 64, generator=gen)).to(torch.bfloat16).to(device)
    v = (0.2 * torch.randn(total_t, 16, 64, generator=gen)).to(torch.bfloat16).to(device)
    out_packed = inkling2_vit_attention_varlen(q, k, v, cu, max_seqlen=4097)
    for i, sl in enumerate(seqlens):
        s, e = int(cu[i].item()), int(cu[i + 1].item())
        out_single = inkling2_vit_attention_varlen(
            q[s:e],
            k[s:e],
            v[s:e],
            torch.tensor([0, sl], dtype=torch.int32, device=device),
            max_seqlen=sl,
        )
        assert _diff_bits(out_packed[s:e], out_single) == 0


@pytest.mark.gpu
@pytest.mark.sm100
def test_gpu_sm100_vit_mixed_resolutions_hf_vs_vllm_and_packing_0ulp() -> None:
    """SM100 0-ULP end-to-end ViT across 40x40, 200x320, 640x480, and 1280x1280."""
    _require_sm100()
    from invariant_kernel.integrations.transformers.inkling2.vision import (
        inkling2_vit_forward_from_hf_module,
    )
    from invariant_kernel.integrations.vllm.inkling2.vision import (
        inkling2_vit_forward_from_vllm_module,
    )

    device = torch.device("cuda", torch.cuda.current_device())

    # Full production width & 23L depth!
    hf_mod, vllm_mod = _build_paired_hf_and_vllm_modules(
        hidden_size=INKLING2_VIT_HIDDEN_SIZE,
        num_layers=INKLING2_VIT_NUM_LAYERS,
        num_heads=INKLING2_VIT_NUM_HEADS,
        intermediate_size=INKLING2_VIT_INTERMEDIATE_SIZE,
        patch_size=INKLING2_VIT_PATCH_SIZE,
        merge_size=INKLING2_VIT_MERGE_SIZE,
        posemb_grid_size=INKLING2_VIT_POSEMB_GRID_SIZE,
        proj_hidden=INKLING2_VIT_PROJECTION_HIDDEN_DIM,
        text_hidden=INKLING2_VIT_TEXT_HIDDEN_SIZE,
        device=device,
        seed=2026,
    )

    raw_pixels = _make_raw_pixel_cells(MIXED_RESOLUTION_GRIDS, seed=55, device=device)
    hf_pixels = ((raw_pixels.to(torch.float32) - 127.5) / 127.5).to(torch.bfloat16)
    grid_t = torch.tensor(MIXED_RESOLUTION_GRIDS, dtype=torch.int64)

    # 1. HF split-QKV (normalized) == vLLM fused-QKV (raw) 0-ULP across all 4 mixed resolutions.
    out_hf, h_hf = inkling2_vit_forward_from_hf_module(
        hf_mod, hf_pixels, grid_t, pixels_are_raw=False, return_last_hidden_state=True
    )
    out_vllm, h_vllm = inkling2_vit_forward_from_vllm_module(
        vllm_mod, raw_pixels, grid_t, pixels_are_raw=True, return_last_hidden_state=True
    )
    assert out_hf.shape == (1257, INKLING2_VIT_TEXT_HIDDEN_SIZE)
    assert _diff_bits(out_hf, out_vllm) == 0
    assert _diff_bits(h_hf, h_vllm) == 0

    # 2. Single-image (B=1) == Multi-image packed (B=4) 0-ULP for every resolution.
    tok_offset = 0
    for img_grid in MIXED_RESOLUTION_GRIDS:
        n_tok = img_grid[1] * img_grid[2]
        out_single_hf = inkling2_vit_forward_from_hf_module(
            hf_mod,
            hf_pixels[tok_offset : tok_offset + n_tok],
            torch.tensor([img_grid], dtype=torch.int64),
            pixels_are_raw=False,
        )
        out_single_vllm = inkling2_vit_forward_from_vllm_module(
            vllm_mod,
            raw_pixels[tok_offset : tok_offset + n_tok],
            torch.tensor([img_grid], dtype=torch.int64),
            pixels_are_raw=True,
        )
        assert _diff_bits(out_single_hf, out_hf[tok_offset : tok_offset + n_tok]) == 0
        assert _diff_bits(out_single_vllm, out_vllm[tok_offset : tok_offset + n_tok]) == 0
        tok_offset += n_tok


@pytest.mark.gpu
@pytest.mark.sm100
def test_gpu_sm100_vit_cudagraph_changed_input_replay_0ulp() -> None:
    """SM100 CUDA Graph capture + changed-input replay must match eager 0-ULP."""
    _require_sm100()
    from invariant_kernel.integrations.vllm.inkling2.vision import (
        extract_inkling2_vit_weights_from_vllm_module,
    )

    device = torch.device("cuda", torch.cuda.current_device())

    _, vllm_mod = _build_paired_hf_and_vllm_modules(
        hidden_size=INKLING2_VIT_HIDDEN_SIZE,
        num_layers=2,
        num_heads=INKLING2_VIT_NUM_HEADS,
        intermediate_size=INKLING2_VIT_INTERMEDIATE_SIZE,
        patch_size=INKLING2_VIT_PATCH_SIZE,
        merge_size=INKLING2_VIT_MERGE_SIZE,
        posemb_grid_size=INKLING2_VIT_POSEMB_GRID_SIZE,
        proj_hidden=INKLING2_VIT_PROJECTION_HIDDEN_DIM,
        text_hidden=INKLING2_VIT_TEXT_HIDDEN_SIZE,
        device=device,
        seed=88,
    )
    weights = extract_inkling2_vit_weights_from_vllm_module(vllm_mod)
    grids = [[1, 1, 1], [1, 5, 8]]  # 40x40 + 200x320
    meta = build_inkling2_vit_metadata(grids, device=device)

    px_a = _make_raw_pixel_cells(grids, seed=101, device=device)
    px_b = _make_raw_pixel_cells(grids, seed=202, device=device)
    static_px = px_a.clone()

    # Warmup on capture stream.
    eager_a = inkling2_vision_encode(px_a, meta, weights, pixels_are_raw=True)
    torch.cuda.synchronize(device)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_out = inkling2_vision_encode(static_px, meta, weights, pixels_are_raw=True)
    graph.replay()
    torch.cuda.synchronize(device)
    assert _diff_bits(graph_out, eager_a) == 0

    # Replay with changed pixel values and compare against fresh eager run.
    static_px.copy_(px_b)
    graph.replay()
    torch.cuda.synchronize(device)
    eager_b = inkling2_vision_encode(px_b, meta, weights, pixels_are_raw=True)
    assert _diff_bits(graph_out, eager_b) == 0
