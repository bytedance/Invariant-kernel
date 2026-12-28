# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU & SM100 0-ULP / Autograd / CUDA-Graph tests for DeepSeek-V4.1 mHC, Engram, and Vision.

Covers the three kernel modules in ``invariant_kernel.kernels.deepseek_v41``:
1. ``mhc.py``: Single-Pass mHC (``mhc_mixes``, ``mhc_unweighted_rms_norm``,
   ``mhc_mix_linear``, ``mhc_split_sinkhorn``, ``mhc_pre_collapse``, ``mhc_post_expand``)
   with exact ``0-ULP`` P == D == F parity across ``T=1..4096`` (split-K == single-pass),
   exact ``comb[k, h]`` index orientation, independent FP64 backward gradcheck, and
   CUDA Graph changed-input replay.
2. ``engram.py``: Deterministic tokenizer compression, prime layout, ``0-ULP`` packed
   training == streaming ``EngramHashCache`` (batched & zero-host-sync GPU varlen +
   CUDA Graph), bit-exact UE8M0 FP8 lookup/dequant, sharded ``emb=1 == emb=8 == emb=32``
   invariance (including ``-0.0`` canonicalization), and fused ``engram_gate`` ``0-ULP``
   forward, edge-case backward gradcheck, and CUDA Graph replay.
3. ``vision.py``: Frozen 32L 2D-RoPE ViT (CPU-FP32 ``inv_freq``, half-split RoPE,
   ``RMSNorm(eps=1e-6)``, ``K=588->640`` PatchEmbed, ``B=1 == B=N`` multi-resolution
   ``0-ULP``) + trainable Aligner (exact ``(C, kh, kw)`` 3x3 unfold, ATen exact ``erf``
   GELU, frozen == trainable ``0-ULP``, FP64 backward gradcheck, CUDA Graph replay).
"""

from __future__ import annotations

import ast
import math
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from invariant_kernel.kernels.deepseek_v41 import engram, mhc, vision


_REPO_ROOT = Path(__file__).resolve().parents[2]
_KERNELS_DIR = _REPO_ROOT / "src" / "invariant_kernel" / "kernels" / "deepseek_v41"
_REAL_TOKENIZER_PATH = Path("./models/DeepSeek-V4.1-Flash-1214/tokenizer.json")


# ---------------------------------------------------------------------------
# Independent Pure-PyTorch FP64 / FP32 Reference Oracles
# ---------------------------------------------------------------------------


def _ref_mhc_mixes_fp64(
    x: torch.Tensor,
    hc_fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    *,
    norm_eps: float = mhc.DSV41_NORM_EPS,
    hc_mult: int = mhc.DSV41_HC_MULT,
    sinkhorn_iters: int = mhc.DSV41_HC_SINKHORN_ITERS,
    hc_eps: float = mhc.DSV41_HC_EPS,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Independent FP64 oracle matching ``/tmp/dsv41_ref/model.py::Block.hc_mixes``."""
    xf = x.flatten(-2).to(torch.float64)
    rstd = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + float(norm_eps))
    mixes = (xf * rstd) @ hc_fn.to(torch.float64).T
    sc = hc_scale.to(torch.float64)
    hb = hc_base.to(torch.float64)
    k = int(hc_mult)
    pre = torch.sigmoid(mixes[..., :k] * sc[0] + hb[:k]) + float(hc_eps)
    post = 2.0 * torch.sigmoid(mixes[..., k : 2 * k] * sc[1] + hb[k : 2 * k])
    comb_logits = mixes[..., 2 * k :].unflatten(-1, (k, k)) * sc[2] + hb[2 * k :].unflatten(-1, (k, k))
    comb = torch.softmax(comb_logits, dim=-1) + float(hc_eps)
    comb = comb / (comb.sum(dim=-2, keepdim=True) + float(hc_eps))
    for _ in range(int(sinkhorn_iters) - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + float(hc_eps))
        comb = comb / (comb.sum(dim=-2, keepdim=True) + float(hc_eps))
    return pre, post, comb


def _ref_mhc_post_fp64(
    x: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
) -> torch.Tensor:
    """Independent FP64 oracle matching ``/tmp/dsv41_ref/model.py::Block.hc_post`` line 967."""
    return post.to(torch.float64).unsqueeze(-1) * x.to(torch.float64).unsqueeze(-2) + torch.sum(
        comb.to(torch.float64).unsqueeze(-1) * residual.to(torch.float64).unsqueeze(-2),
        dim=-3,
    )


def _ref_engram_gate_fp64(
    h: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    *,
    token_mask: torch.Tensor | None = None,
    eps: float = engram.DSV41_ENGRAM_NORM_EPS,
    clamp_min: float = engram.DSV41_ENGRAM_CLAMP_VALUE,
) -> torch.Tensor:
    """Independent FP64 oracle matching ``/tmp/dsv41_ref/model.py::Engram.forward`` lines 355-365."""
    hf = h.to(torch.float64)
    kf = key.to(torch.float64)
    vf = value.to(torch.float64)
    wf = q_weight.to(torch.float64) * k_weight.to(torch.float64)
    d = int(h.shape[-1])
    rstd = torch.rsqrt(hf.square().mean(dim=-1) + float(eps)) * torch.rsqrt(kf.square().mean(dim=-1) + float(eps))
    dot = (hf * wf * kf).sum(dim=-1) * rstd * (float(d) ** -0.5)
    gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(float(clamp_min)).sqrt(), dot))
    if token_mask is not None:
        gate = gate.masked_fill(~token_mask.to(torch.bool).unsqueeze(-1), 0.0)
    return hf + gate.unsqueeze(-1) * vf.unsqueeze(-2)


def _ref_vit_and_aligner_fp32(
    patches: torch.Tensor,
    grids: list[tuple[int, int]],
    weights: vision.DeepseekV41VisionWeights,
) -> torch.Tensor:
    """Independent pure-PyTorch reference matching ``/tmp/dsv41_ref/vision.py``."""
    device = patches.device
    hidden = F.linear(
        patches.to(torch.float32),
        weights.patch_embed_weight.to(torch.float32),
        None if weights.patch_embed_bias is None else weights.patch_embed_bias.to(torch.float32),
    )

    def _rms(t: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return t * torch.rsqrt(t.square().mean(dim=-1, keepdim=True) + float(weights.rms_norm_eps)) * w.to(torch.float32)

    # Independent CPU-FP32 2D RoPE matching /tmp/dsv41_ref/vision.py.
    rope_dim = weights.head_dim // 2
    inv_freq = 1.0 / (weights.rope_theta ** (torch.arange(0, rope_dim, 2, dtype=torch.float32) / rope_dim))
    cos_parts: list[torch.Tensor] = []
    sin_parts: list[torch.Tensor] = []
    for nh, nw in grids:
        y = torch.arange(nh, dtype=torch.float32).unsqueeze(1).expand(nh, nw).reshape(-1)
        x = torch.arange(nw, dtype=torch.float32).unsqueeze(0).expand(nh, nw).reshape(-1)
        fy = torch.outer(y, inv_freq)
        fx = torch.outer(x, inv_freq)
        angles = torch.cat((fy, fx), dim=-1)
        cos_parts.append(angles.cos())
        sin_parts.append(angles.sin())
    cos = torch.cat(cos_parts, dim=0).to(device=device, dtype=torch.float32).unsqueeze(1)
    sin = torch.cat(sin_parts, dim=0).to(device=device, dtype=torch.float32).unsqueeze(1)

    def _half_rope(t: torch.Tensor) -> torch.Tensor:
        t1, t2 = t.chunk(2, dim=-1)
        return torch.cat((t1 * cos - t2 * sin, t1 * sin + t2 * cos), dim=-1)

    num_heads, head_dim = weights.num_heads, weights.head_dim
    h_dim = weights.hidden_size
    for layer in weights.layers:
        n1 = _rms(hidden, layer.norm1_weight)
        qkv = F.linear(
            n1,
            layer.wqkv_weight.to(torch.float32),
            None if layer.wqkv_bias is None else layer.wqkv_bias.to(torch.float32),
        )
        q, k, v = qkv.split([h_dim, h_dim, h_dim], dim=-1)
        q = _half_rope(q.view(-1, num_heads, head_dim))
        k = _half_rope(k.view(-1, num_heads, head_dim))
        v = v.view(-1, num_heads, head_dim)

        attn_parts: list[torch.Tensor] = []
        off = 0
        for nh, nw in grids:
            n_tok = nh * nw
            qi = q[off : off + n_tok].transpose(0, 1)  # [H, N, D]
            ki = k[off : off + n_tok].transpose(0, 1)
            vi = v[off : off + n_tok].transpose(0, 1)
            scores = torch.matmul(qi, ki.transpose(-2, -1)) * (head_dim**-0.5)
            probs = torch.softmax(scores, dim=-1)
            out_i = torch.matmul(probs, vi).transpose(0, 1).reshape(n_tok, h_dim)
            attn_parts.append(out_i)
            off += n_tok
        attn_ctx = torch.cat(attn_parts, dim=0)
        hidden = hidden + F.linear(
            attn_ctx,
            layer.wo_weight.to(torch.float32),
            None if layer.wo_bias is None else layer.wo_bias.to(torch.float32),
        )

        n2 = _rms(hidden, layer.norm2_weight)
        gu = F.linear(n2, layer.w1_weight.to(torch.float32))
        g, u = gu.chunk(2, dim=-1)
        act = F.silu(g) * u
        hidden = hidden + F.linear(act, layer.w2_weight.to(torch.float32))

    features = _rms(hidden, weights.norm_weight)

    # Aligner: exact (C, kh, kw) unfold + w1 + exact erf GELU + w2.
    unfolded_parts: list[torch.Tensor] = []
    off = 0
    r = weights.downsample_ratio
    for nh, nw in grids:
        chunk = features[off : off + nh * nw].view(nh, nw, h_dim).permute(2, 0, 1).unsqueeze(0)
        off += nh * nw
        ph = (r - nh % r) % r
        pw = (r - nw % r) % r
        if ph or pw:
            chunk = F.pad(chunk, (0, pw, 0, ph))
        u = F.unfold(chunk, kernel_size=r, stride=r).squeeze(0).transpose(0, 1)
        unfolded_parts.append(u)
    u_all = torch.cat(unfolded_parts, dim=0)
    h1 = F.linear(
        u_all,
        weights.aligner_w1_weight.to(torch.float32),
        None if weights.aligner_w1_bias is None else weights.aligner_w1_bias.to(torch.float32),
    )
    h1 = F.gelu(h1, approximate="none")
    return F.linear(
        h1,
        weights.aligner_w2_weight.to(torch.float32),
        None if weights.aligner_w2_bias is None else weights.aligner_w2_bias.to(torch.float32),
    )


def _make_vit_weights(device: torch.device | str, *, num_layers: int = 2) -> vision.DeepseekV41VisionWeights:
    g = torch.Generator(device="cpu").manual_seed(1234)

    def _w(*shape: int, dtype: torch.dtype = torch.bfloat16, scale: float = 0.02) -> torch.Tensor:
        return (torch.randn(shape, generator=g, dtype=torch.float32) * scale).to(device=device, dtype=dtype)

    layers = tuple(
        vision.DeepseekV41VisionLayerWeights(
            norm1_weight=(torch.ones(1024) + 0.05 * torch.randn(1024, generator=g)).to(device=device),
            wqkv_weight=_w(3072, 1024),
            wqkv_bias=_w(3072),
            wo_weight=_w(1024, 1024),
            wo_bias=_w(1024),
            norm2_weight=(torch.ones(1024) + 0.05 * torch.randn(1024, generator=g)).to(device=device),
            w1_weight=_w(5632, 1024),
            w2_weight=_w(1024, 2816),
        )
        for _ in range(num_layers)
    )
    return vision.DeepseekV41VisionWeights(
        patch_embed_weight=_w(1024, 588),
        patch_embed_bias=_w(1024),
        layers=layers,
        norm_weight=(torch.ones(1024) + 0.05 * torch.randn(1024, generator=g)).to(device=device),
        aligner_w1_weight=_w(5120, 9216),
        aligner_w1_bias=_w(5120),
        aligner_w2_weight=_w(5120, 5120),
        aligner_w2_bias=_w(5120),
    )


# ---------------------------------------------------------------------------
# 1. CPU Contract, Architecture & Hygiene Tests (always run in pytest --contract)
# ---------------------------------------------------------------------------


def test_deepseek_v41_constants_and_hygiene_contracts() -> None:
    # Frozen DeepSeek-V4.1-Flash constants.
    assert (mhc.DSV41_HC_MULT, mhc.DSV41_HIDDEN_SIZE, mhc.DSV41_HC_DIM, mhc.DSV41_MHC_MIX_DIM) == (4, 5120, 20480, 24)
    assert (mhc.DSV41_HC_SINKHORN_ITERS, mhc.DSV41_HC_EPS, mhc.DSV41_NORM_EPS) == (20, 1e-6, 1e-20)
    assert engram.DSV41_ENGRAM_LAYER_IDS == (1, 14)
    assert engram.DSV41_ENGRAM_NUM_EMBEDDINGS == (384006168, 384016682)
    assert (engram.DSV41_ENGRAM_MAX_NGRAM_SIZE, engram.DSV41_ENGRAM_N_HEADS, engram.DSV41_ENGRAM_N_HASH_COLS) == (4, 8, 24)
    assert (engram.DSV41_ENGRAM_HEAD_DIM, engram.DSV41_ENGRAM_PAD_ID, engram.DSV41_ENGRAM_COMPRESSED_VOCAB_SIZE) == (
        256,
        2,
        99092,
    )
    assert (vision.DSV41_VIT_NUM_LAYERS, vision.DSV41_VIT_HIDDEN_SIZE, vision.DSV41_VIT_NUM_HEADS) == (32, 1024, 16)
    assert (vision.DSV41_VIT_HEAD_DIM, vision.DSV41_VIT_INTERMEDIATE_SIZE, vision.DSV41_VIT_PATCH_DIM) == (64, 2816, 588)
    assert (vision.DSV41_VIT_RMS_NORM_EPS, vision.DSV41_VIT_DOWNSAMPLE_RATIO, vision.DSV41_ALIGNER_IN_DIM) == (
        1e-6,
        3,
        9216,
    )

    forbidden_siblings = {"gemma4", "qwen35", "qwen38", "qwen4_35b", "glm5", "inkling2"}
    for fname in ("mhc.py", "engram.py", "vision.py"):
        src = (_KERNELS_DIR / fname).read_text(encoding="utf-8")
        assert "SPDX-License-Identifier: MIT" in src
        tree = ast.parse(src, filename=fname)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                parts = set(mod.split("."))
                assert not (parts & forbidden_siblings), f"{fname} imports sibling model {mod}"
                if "common" in parts:
                    for alias in node.names:
                        assert not alias.name.startswith("_"), f"{fname} imports private {alias.name} from {mod}"
            elif isinstance(node, ast.Attribute):
                assert not (
                    isinstance(node.value, ast.Name)
                    and node.value.id == "os"
                    and node.attr in {"environ", "getenv"}
                ), f"{fname} reads env var via os.{node.attr}"
        if fname == "vision.py":
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    assert "libdevice" not in (node.module or ""), "vision.py must never import libdevice"
                    for alias in node.names:
                        assert "libdevice" not in alias.name, "vision.py must never import libdevice"
                elif isinstance(node, ast.Attribute):
                    assert node.attr != "libdevice", "vision.py must never reference libdevice"


def test_mhc_cpu_oracle_orientation_and_gradcheck() -> None:
    torch.manual_seed(7)
    t, k, d = 5, 4, 16
    x = torch.randn(t, k, d, dtype=torch.float64, requires_grad=True)
    fn = (torch.randn(24, k * d, dtype=torch.float64) * 0.1).detach().requires_grad_(True)
    sc = (torch.randn(3, dtype=torch.float64) * 0.2).detach().requires_grad_(True)
    hb = (torch.randn(24, dtype=torch.float64) * 0.2).detach().requires_grad_(True)

    pre, post, comb = mhc.mhc_mixes(x.float(), fn.float(), sc.float(), hb.float())
    pre_r, post_r, comb_r = _ref_mhc_mixes_fp64(x, fn, sc, hb)
    assert torch.allclose(pre.double(), pre_r, atol=1e-6, rtol=1e-6)
    assert torch.allclose(post.double(), post_r, atol=1e-6, rtol=1e-6)
    assert torch.allclose(comb.double(), comb_r, atol=1e-6, rtol=1e-6)
    # Doubly-stochastic Sinkhorn verification.
    assert torch.allclose(comb.sum(dim=-1), torch.ones(t, k), atol=1e-4)
    assert torch.allclose(comb.sum(dim=-2), torch.ones(t, k), atol=1e-4)

    # Asymmetric comb orientation negative control: comb[k, h] weights residual stream k in output h.
    sub = mhc.mhc_pre_collapse(x.detach().float(), pre)
    comb_asym = torch.arange(1, 1 + t * 16, dtype=torch.float32).reshape(t, 4, 4) * 0.05
    out = mhc.mhc_post_expand(sub, x.detach().float(), post, comb_asym)
    out_ref = _ref_mhc_post_fp64(sub, x.detach().float(), post, comb_asym).float()
    out_wrong_transpose = _ref_mhc_post_fp64(sub, x.detach().float(), post, comb_asym.transpose(-1, -2)).float()
    assert torch.allclose(out, out_ref, atol=1e-6, rtol=1e-6)
    assert (out - out_wrong_transpose).abs().max().item() > 0.5

    # Helper roundtrip: expand_to_streams + make_identity_pre_mix recovers hidden_states.
    h_in = torch.randn(4, 16, dtype=torch.bfloat16)
    expanded = mhc.expand_to_streams(h_in, hc_mult=4)
    id_pre = mhc.make_identity_pre_mix(h_in, hc_mult=4)
    assert torch.equal(mhc.mhc_pre_collapse(expanded, id_pre), h_in)


def test_engram_tokenizer_compression_and_layout_cpu() -> None:
    class _MiniBackend:
        def __init__(self, vocab: list[str]) -> None:
            self._vocab = vocab

        def get_vocab_size(self) -> int:
            return len(self._vocab)

        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            return self._vocab[ids[0]]

        def id_to_token(self, idx: int) -> str:
            return f"<raw_{idx}>"

    # Tests NFKC, NFD+StripAccents, Lowercase, whitespace collapse, single-space sentinel, and \ufffd fallback.
    backend = _MiniBackend(["Café", "cafe", "  hello\t\nworld  ", "hello world", " ", "   ", "\ufffd", "\ufffd"])
    tmap, comp_vocab = engram.build_compressed_token_map(backend)
    assert tmap[0] == tmap[1]  # Café -> cafe
    assert tmap[2] == tmap[3]  # whitespace collapse + strip
    assert tmap[4] == tmap[5]  # whitespace-only collapses to single space sentinel
    assert tmap[6] != tmap[7]  # distinct raw token keys for \ufffd
    assert comp_vocab == len(set(tmap))

    # Official DeepSeek-V4.1 tokenizer check when local checkpoint assets exist.
    if _REAL_TOKENIZER_PATH.is_file():
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(_REAL_TOKENIZER_PATH))
        real_map, real_cvocab = engram.build_compressed_token_map(tok)
        assert len(real_map) == engram.DSV41_ENGRAM_TOKENIZER_VOCAB_SIZE
        assert real_cvocab == engram.DSV41_ENGRAM_COMPRESSED_VOCAB_SIZE
        assert real_map[engram.DSV41_ENGRAM_PAD_ID] == engram.DSV41_ENGRAM_PAD_ID

    # Prime layout & multipliers.
    layout = engram.EngramLayout.default_dsv41()
    assert layout.num_embeddings == engram.DSV41_ENGRAM_NUM_EMBEDDINGS
    all_primes = [p for layer in layout.primes for per_ng in layer for p in per_ng]
    assert len(all_primes) == len(set(all_primes)) == 2 * 24
    mult = engram.compute_hash_multipliers(layout.layer_ids, layout.max_ngram_size, 99092)
    assert mult.shape == (2, 4) and mult.dtype is torch.int64
    assert torch.all((mult % 2) == 1) and torch.all(mult > 0)
    assert int(mult.max().item()) * 99091 < (1 << 63)


def test_engram_packed_vs_streaming_cpu_0ulp() -> None:
    torch.manual_seed(11)
    layout = engram.EngramLayout.build(layer_ids=(1, 14), max_ngram_size=4, n_heads=8, vocab_size=1024)
    vocab = 512
    tmap = torch.arange(vocab, dtype=torch.int64)
    mult = engram.compute_hash_multipliers(layout.layer_ids, layout.max_ngram_size, vocab)
    primes = layout.primes_tensor()
    offsets = layout.offsets_tensor()
    pad_id = 2

    s0 = torch.randint(0, vocab, (11,), dtype=torch.int64)
    s1 = torch.randint(0, vocab, (14,), dtype=torch.int64)
    m0 = torch.ones(11, dtype=torch.bool)
    m0[3:6] = False
    m1 = torch.ones(14, dtype=torch.bool)
    m1[0:2] = False
    m1[8] = False

    ids_packed = torch.cat((s0, s1))
    pos_packed = torch.cat((torch.arange(11), torch.arange(14)))
    mask_packed = torch.cat((m0, m1))
    h_packed = engram.engram_rolling_hash_packed(
        ids_packed, tmap, mult, primes, offsets, pad_id, token_mask=mask_packed, position_ids=pos_packed
    )

    # Batched streaming + slot reuse after start_pos=0 reset.
    cache = engram.EngramHashCache(layout=layout, token_map=tmap, compressed_vocab_size=vocab, device="cpu")
    p0a = cache.forward_batch(s0[:4].unsqueeze(0), start_pos=0, token_mask=m0[:4].unsqueeze(0))
    p0b = cache.forward_batch(s0[4:9].unsqueeze(0), start_pos=4, token_mask=m0[4:9].unsqueeze(0))
    p0c = torch.cat(
        [cache.forward_batch(s0[i : i + 1].unsqueeze(0), start_pos=i, token_mask=m0[i : i + 1].unsqueeze(0)) for i in range(9, 11)],
        dim=1,
    )
    assert torch.equal(torch.cat((p0a, p0b, p0c), dim=1).squeeze(0), h_packed[:11])

    # Reuse slot 0 with start_pos=0 for s1 (must clear stale history!).
    p1 = cache.forward_batch(s1.unsqueeze(0), start_pos=0, token_mask=m1.unsqueeze(0)).squeeze(0)
    assert torch.equal(p1, h_packed[11:])

    # Ragged varlen CPU path.
    hv1 = cache.forward_varlen(
        torch.cat((s0[:5], s1[:6])),
        torch.tensor([0, 5, 11]),
        torch.tensor([1, 2]),
        torch.tensor([0, 0]),
        token_mask=torch.cat((m0[:5], m1[:6])),
    )
    hv2 = cache.forward_varlen(
        torch.cat((s0[5:], s1[6:])),
        torch.tensor([0, 6, 14]),
        torch.tensor([1, 2]),
        torch.tensor([5, 6]),
        token_mask=torch.cat((m0[5:], m1[6:])),
    )
    assert torch.equal(torch.cat((hv1[:5], hv2[:6]), dim=0), h_packed[:11])
    assert torch.equal(torch.cat((hv1[5:], hv2[6:]), dim=0), h_packed[11:])


def test_engram_varlen_cpu_mixed_empty_and_nonempty_requests() -> None:
    """CPU forward_varlen resets empty start_pos=0 slots with DSV41_ENGRAM_DEAD without NameError."""
    torch.manual_seed(17)
    layout = engram.EngramLayout.build(layer_ids=(1, 14), max_ngram_size=4, n_heads=8, vocab_size=1024)
    vocab = 512
    tmap = torch.arange(vocab, dtype=torch.int64)
    cache = engram.EngramHashCache(layout=layout, token_map=tmap, compressed_vocab_size=vocab, device="cpu")

    # Seed slots 0 and 1 with non-dead history.
    seed_ids = torch.tensor([[10, 11, 12, 13]], dtype=torch.int64)
    cache.forward_batch(seed_ids, start_pos=0, batch_slots=torch.tensor([0]))
    cache.forward_batch(seed_ids + 5, start_pos=0, batch_slots=torch.tensor([1]))
    slot1_before = cache.history[1].clone()
    assert not torch.all(cache.history[0] == engram.DSV41_ENGRAM_DEAD)

    # Mixed ragged batch:
    # - req 0: empty (0 tokens), slot=0, start_pos=0 -> must reset slot 0 to DSV41_ENGRAM_DEAD
    # - req 1: empty (0 tokens), slot=1, start_pos=4 -> must preserve slot 1 history
    # - req 2: non-empty (5 tokens), slot=2, start_pos=0 -> must match forward_batch bit-for-bit
    req2_ids = torch.tensor([20, 21, 22, 23, 24], dtype=torch.int64)
    out = cache.forward_varlen(
        req2_ids,
        cu_query_lens=torch.tensor([0, 0, 0, 5], dtype=torch.int64),
        req_slots=torch.tensor([0, 1, 2], dtype=torch.int64),
        start_positions=torch.tensor([0, 4, 0], dtype=torch.int64),
    )
    assert torch.all(cache.history[0] == engram.DSV41_ENGRAM_DEAD)
    assert torch.equal(cache.history[1], slot1_before)

    ref_cache = engram.EngramHashCache(layout=layout, token_map=tmap, compressed_vocab_size=vocab, device="cpu")
    expected = ref_cache.forward_batch(req2_ids.unsqueeze(0), start_pos=0, batch_slots=torch.tensor([2])).squeeze(0)
    assert torch.equal(out, expected)


def test_engram_ue8m0_all_256_bytes_and_gate_cpu_gradcheck() -> None:
    u8 = torch.arange(256, dtype=torch.uint8)
    decoded = engram._decode_ue8m0_cpu_f32(u8)
    ref = u8.view(torch.float8_e8m0fnu).to(torch.float32)
    assert torch.equal(decoded.view(torch.uint32)[:255], ref.view(torch.uint32)[:255])
    assert torch.isnan(decoded[255]) and torch.isnan(ref[255])

    # FP64 finite-difference gradcheck on engram_gate covering positive/negative dot and masked row.
    torch.manual_seed(3)
    h = torch.randn(4, 4, 8, dtype=torch.float64, requires_grad=True)
    k = torch.randn(4, 4, 8, dtype=torch.float64, requires_grad=True)
    v = torch.randn(4, 8, dtype=torch.float64, requires_grad=True)
    qw = torch.randn(4, 8, dtype=torch.float64, requires_grad=True)
    kw = torch.randn(4, 8, dtype=torch.float64, requires_grad=True)
    tm = torch.tensor([True, True, False, True], dtype=torch.bool)
    assert torch.autograd.gradcheck(
        lambda h_, k_, v_, qw_, kw_: engram.engram_gate(h_, k_, v_, qw_, kw_, token_mask=tm),
        (h, k, v, qw, kw),
        eps=1e-6,
        atol=1e-4,
    )


def test_vision_rope_cpu_fp32_and_aligner_unfold_order_cpu() -> None:
    inv_freq = vision.compute_dsv41_vit_rope_inv_freq()
    expected_inv = 1.0 / (10000.0 ** (torch.arange(0, 32, 2, dtype=torch.float32) / 32.0))
    assert torch.equal(inv_freq, expected_inv)

    # Exact (C, kh, kw) unfold parity vs PyTorch F.unfold for both divisible & non-divisible grids.
    torch.manual_seed(5)
    grids = [(6, 9), (7, 11)]
    c = 32
    feats = torch.randn(6 * 9 + 7 * 11, c, dtype=torch.float32)
    got = vision.dsv41_aligner_unfold(feats, grids, downsample_ratio=3)
    parts = []
    off = 0
    for nh, nw in grids:
        ch = feats[off : off + nh * nw].view(nh, nw, c).permute(2, 0, 1).unsqueeze(0)
        off += nh * nw
        ph, pw = (3 - nh % 3) % 3, (3 - nw % 3) % 3
        if ph or pw:
            ch = F.pad(ch, (0, pw, 0, ph))
        parts.append(F.unfold(ch, kernel_size=3, stride=3).squeeze(0).transpose(0, 1))
    assert torch.equal(got, torch.cat(parts, dim=0))

    # Image span assembly layout: [START] + ([IMG]*n_llm_w + [NL])*n_llm_h + [END].
    img_rows = torch.arange(6 * 4, dtype=torch.bfloat16).reshape(6, 4)  # 6 = ceil(6/3)*ceil(9/3) = 2*3
    s_tok = torch.full((4,), -1.0, dtype=torch.bfloat16)
    nl_tok = torch.full((4,), -2.0, dtype=torch.bfloat16)
    e_tok = torch.full((4,), -3.0, dtype=torch.bfloat16)
    span = vision.assemble_dsv41_image_spans(img_rows, [(6, 9)], s_tok, nl_tok, e_tok, downsample_ratio=3)
    assert span.shape == (1 + 2 * (3 + 1) + 1, 4)
    assert torch.equal(span[0], s_tok) and torch.equal(span[-1], e_tok)
    assert torch.equal(span[4], nl_tok) and torch.equal(span[8], nl_tok)

    # Frozen ViT backbone fails fast if requires_grad=True on patches or backbone weights.
    vw = _make_vit_weights("cpu", num_layers=1)
    p_grad = torch.randn(6 * 9, 588, dtype=torch.bfloat16, requires_grad=True)
    meta = vision.build_dsv41_vit_metadata([(6, 9)], device="cpu")
    with pytest.raises(RuntimeError, match="frozen vision tower"):
        vision.dsv41_vision_backbone_encode(p_grad, meta, vw)


# ---------------------------------------------------------------------------
# 2. SM100 GPU Qualification Tests (0-ULP, Gradcheck, CUDA Graph)
# ---------------------------------------------------------------------------


def _require_cuda() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    return torch.device("cuda", torch.cuda.current_device())


@pytest.mark.gpu
@pytest.mark.parametrize("fn_dtype", [torch.float32, torch.bfloat16])
def test_mhc_gpu_0ulp_pdf_and_orientation(fn_dtype: torch.dtype) -> None:
    device = _require_cuda()
    torch.manual_seed(42)
    k, d = mhc.DSV41_HC_MULT, mhc.DSV41_HIDDEN_SIZE
    t_big = 2113  # crosses split-K (<= 2048) -> single-pass (> 2048) boundary!
    x_big = torch.randn(t_big, k, d, dtype=torch.bfloat16, device=device)
    fn_w = (torch.randn(24, k * d, dtype=fn_dtype, device=device) * 0.02).contiguous()
    sc = (torch.randn(3, dtype=torch.float32, device=device) * 0.1).contiguous()
    hb = (torch.randn(24, dtype=torch.float32, device=device) * 0.1).contiguous()

    pre_big, post_big, comb_big = mhc.mhc_mixes(x_big, fn_w, sc, hb)
    sub_big = mhc.mhc_pre_collapse(x_big, pre_big)
    out_big = mhc.mhc_post_expand(sub_big, x_big, post_big, comb_big)

    # Bitwise 0-ULP invariance across decode (1, 7, 17), chunk (64, 65, 128, 129, 513),
    # and the exact split-K <-> single-pass boundary (2048 vs 2049 vs 2113).
    for t_sub in (1, 7, 17, 64, 65, 128, 129, 513, 2048, 2049):
        pre_s, post_s, comb_s = mhc.mhc_mixes(x_big[:t_sub], fn_w, sc, hb)
        assert torch.equal(pre_s, pre_big[:t_sub]), f"mhc_mixes pre 0-ULP mismatch at T={t_sub}"
        assert torch.equal(post_s, post_big[:t_sub]), f"mhc_mixes post 0-ULP mismatch at T={t_sub}"
        assert torch.equal(comb_s, comb_big[:t_sub]), f"mhc_mixes comb 0-ULP mismatch at T={t_sub}"
        sub_s = mhc.mhc_pre_collapse(x_big[:t_sub], pre_s)
        out_s = mhc.mhc_post_expand(sub_s, x_big[:t_sub], post_s, comb_s)
        assert torch.equal(sub_s, sub_big[:t_sub]), f"mhc_pre_collapse 0-ULP mismatch at T={t_sub}"
        assert torch.equal(out_s, out_big[:t_sub]), f"mhc_post_expand 0-ULP mismatch at T={t_sub}"

    # Gate 2 fidelity vs independent FP64 oracle on slice.
    pre_r, post_r, comb_r = _ref_mhc_mixes_fp64(x_big[:65], fn_w, sc, hb)
    tol = 5e-5 if fn_dtype is torch.float32 else 2e-5
    assert (pre_big[:65].double() - pre_r).abs().max().item() < tol
    assert (post_big[:65].double() - post_r).abs().max().item() < tol
    assert (comb_big[:65].double() - comb_r).abs().max().item() < tol

    # Asymmetric comb orientation check + negative control against transposed comb.
    comb_asym = torch.randn(32, 4, 4, dtype=torch.float32, device=device)
    out_asym = mhc.mhc_post_expand(sub_big[:32], x_big[:32], post_big[:32], comb_asym)
    # Exact FP32 left-to-right reference matching /tmp/dsv41_ref/model.py line 967.
    r_f32 = x_big[:32].float()
    c_f32 = comb_asym.float()
    res_sum_f32 = (
        (c_f32[:, 0, :, None] * r_f32[:, 0, None, :] + c_f32[:, 1, :, None] * r_f32[:, 1, None, :])
        + c_f32[:, 2, :, None] * r_f32[:, 2, None, :]
    ) + c_f32[:, 3, :, None] * r_f32[:, 3, None, :]
    out_ref_f32 = (post_big[:32].float().unsqueeze(-1) * sub_big[:32].float().unsqueeze(1) + res_sum_f32).to(
        torch.bfloat16
    )
    out_ref_f64 = _ref_mhc_post_fp64(sub_big[:32], x_big[:32], post_big[:32], comb_asym).to(torch.bfloat16)
    out_transposed = _ref_mhc_post_fp64(
        sub_big[:32], x_big[:32], post_big[:32], comb_asym.transpose(-1, -2)
    ).to(torch.bfloat16)
    assert torch.equal(out_asym, out_ref_f32)
    assert torch.allclose(out_asym.float(), out_ref_f64.float(), atol=1e-2, rtol=1e-2)
    assert (out_asym.float() - out_transposed.float()).abs().max().item() > 1.0


@pytest.mark.gpu
def test_mhc_gpu_backward_gradcheck_all_ops() -> None:
    device = _require_cuda()
    torch.manual_seed(17)
    t, k, d = 37, 4, 5120

    # 1. Fused mhc_mixes backward (FP32 hc_fn, matching checkpoint).
    x = torch.randn(t, k, d, dtype=torch.bfloat16, device=device, requires_grad=True)
    fn = (torch.randn(24, k * d, dtype=torch.float32, device=device) * 0.02).detach().requires_grad_(True)
    sc = (torch.randn(3, dtype=torch.float32, device=device) * 0.1).detach().requires_grad_(True)
    hb = (torch.randn(24, dtype=torch.float32, device=device) * 0.1).detach().requires_grad_(True)
    pre, post, comb = mhc.mhc_mixes(x, fn, sc, hb)
    gp, gpo, gc = torch.randn_like(pre), torch.randn_like(post), torch.randn_like(comb)
    ((pre * gp).sum() + (post * gpo).sum() + (comb * gc).sum()).backward()

    xr = x.detach().double().requires_grad_(True)
    fnr = fn.detach().double().requires_grad_(True)
    scr = sc.detach().double().requires_grad_(True)
    hbr = hb.detach().double().requires_grad_(True)
    pr, por, cr = _ref_mhc_mixes_fp64(xr, fnr, scr, hbr)
    ((pr * gp.double()).sum() + (por * gpo.double()).sum() + (cr * gc.double()).sum()).backward()
    assert (x.grad.double() - xr.grad).abs().max() / (xr.grad.abs().max() + 1e-12) < 8e-3
    assert (fn.grad.double() - fnr.grad).abs().max() / (fnr.grad.abs().max() + 1e-12) < 1e-4
    assert (sc.grad.double() - scr.grad).abs().max() / (scr.grad.abs().max() + 1e-12) < 5e-5
    assert (hb.grad.double() - hbr.grad).abs().max() / (hbr.grad.abs().max() + 1e-12) < 5e-5

    # 2. mhc_pre_collapse & mhc_post_expand backward vs FP64 oracle (K=4 fast path & K=2 general path).
    for k_cur in (4, 2):
        xk = torch.randn(23, k_cur, 256, dtype=torch.bfloat16, device=device, requires_grad=True)
        pk = torch.randn(23, k_cur, dtype=torch.float32, device=device, requires_grad=True)
        sub = mhc.mhc_pre_collapse(xk, pk)
        gsub = torch.randn_like(sub)
        (sub.float() * gsub.float()).sum().backward()
        xkr = xk.detach().double().requires_grad_(True)
        pkr = pk.detach().double().requires_grad_(True)
        ((pkr.unsqueeze(-1) * xkr).sum(dim=1) * gsub.double()).sum().backward()
        assert (xk.grad.double() - xkr.grad).abs().max() / (xkr.grad.abs().max() + 1e-12) < 5e-3
        assert (pk.grad.double() - pkr.grad).abs().max() / (pkr.grad.abs().max() + 1e-12) < 1e-5

        sk = torch.randn(23, 256, dtype=torch.bfloat16, device=device, requires_grad=True)
        rk = torch.randn(23, k_cur, 256, dtype=torch.bfloat16, device=device, requires_grad=True)
        pok = torch.randn(23, k_cur, dtype=torch.float32, device=device, requires_grad=True)
        ck = torch.randn(23, k_cur, k_cur, dtype=torch.float32, device=device, requires_grad=True)
        outk = mhc.mhc_post_expand(sk, rk, pok, ck)
        gout = torch.randn_like(outk)
        (outk.float() * gout.float()).sum().backward()
        skr = sk.detach().double().requires_grad_(True)
        rkr = rk.detach().double().requires_grad_(True)
        pokr = pok.detach().double().requires_grad_(True)
        ckr = ck.detach().double().requires_grad_(True)
        (_ref_mhc_post_fp64(skr, rkr, pokr, ckr) * gout.double()).sum().backward()
        assert (sk.grad.double() - skr.grad).abs().max() / (skr.grad.abs().max() + 1e-12) < 5e-3
        assert (rk.grad.double() - rkr.grad).abs().max() / (rkr.grad.abs().max() + 1e-12) < 5e-3
        assert (pok.grad.double() - pokr.grad).abs().max() / (pokr.grad.abs().max() + 1e-12) < 1e-5
        assert (ck.grad.double() - ckr.grad).abs().max() / (ckr.grad.abs().max() + 1e-12) < 1e-5

    # 3. Standalone decomposed blocks: mhc_unweighted_rms_norm -> mhc_mix_linear -> mhc_split_sinkhorn.
    xd = torch.randn(19, 128, dtype=torch.bfloat16, device=device, requires_grad=True)
    fnd = (torch.randn(24, 128, dtype=torch.float32, device=device) * 0.05).detach().requires_grad_(True)
    scd = sc.detach().clone().requires_grad_(True)
    hbd = hb.detach().clone().requires_grad_(True)
    xn = mhc.mhc_unweighted_rms_norm(xd)
    mx = mhc.mhc_mix_linear(xn, fnd)
    pd, pod, cd = mhc.mhc_split_sinkhorn(mx, scd, hbd)
    ((pd * gp[:19]).sum() + (pod * gpo[:19]).sum() + (cd * gc[:19]).sum()).backward()
    assert xd.grad is not None and fnd.grad is not None and scd.grad is not None and hbd.grad is not None
    assert torch.isfinite(xd.grad).all() and torch.isfinite(fnd.grad).all()


@pytest.mark.gpu
def test_mhc_gpu_cuda_graph_changed_input_replay() -> None:
    device = _require_cuda()
    torch.manual_seed(99)
    x_buf = torch.randn(16, 4, 5120, dtype=torch.bfloat16, device=device)
    fn_w = (torch.randn(24, 20480, dtype=torch.float32, device=device) * 0.02).contiguous()
    sc = (torch.randn(3, dtype=torch.float32, device=device) * 0.1).contiguous()
    hb = (torch.randn(24, dtype=torch.float32, device=device) * 0.1).contiguous()

    def _step() -> torch.Tensor:
        pre, post, comb = mhc.mhc_mixes(x_buf, fn_w, sc, hb)
        sub = mhc.mhc_pre_collapse(x_buf, pre)
        return mhc.mhc_post_expand(sub, x_buf, post, comb)

    # Warmup on side stream before CUDA Graph capture.
    s = torch.cuda.Stream(device=device)
    s.wait_stream(torch.cuda.current_stream(device=device))
    with torch.cuda.stream(s):
        for _ in range(3):
            _ = _step()
    torch.cuda.current_stream(device=device).wait_stream(s)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out_buf = _step()

    # Overwrite input with completely new data and verify changed-input replay is 0-ULP vs eager.
    x_new = torch.randn_like(x_buf) * 2.5 - 0.7
    x_buf.copy_(x_new)
    graph.replay()
    torch.cuda.synchronize(device=device)
    eager = _step()
    assert torch.equal(out_buf, eager)


@pytest.mark.gpu
def test_engram_gpu_packed_vs_streaming_varlen_and_cuda_graph() -> None:
    device = _require_cuda()
    torch.manual_seed(23)
    layout = engram.EngramLayout.default_dsv41()
    vocab = 4096
    tmap = torch.randint(0, vocab, (vocab,), dtype=torch.int64, device=device)
    tmap[2] = 2
    mult = engram.compute_hash_multipliers(layout.layer_ids, layout.max_ngram_size, vocab).to(device)
    primes = layout.primes_tensor(device)
    offsets = layout.offsets_tensor(device)

    s0 = torch.randint(0, vocab, (13,), dtype=torch.int64, device=device)
    s1 = torch.randint(0, vocab, (17,), dtype=torch.int64, device=device)
    m0 = torch.ones(13, dtype=torch.bool, device=device)
    m0[4:7] = False
    m1 = torch.ones(17, dtype=torch.bool, device=device)
    m1[0:2] = False
    m1[11] = False

    ids_packed = torch.cat((s0, s1))
    pos_packed = torch.cat((torch.arange(13, device=device), torch.arange(17, device=device)))
    mask_packed = torch.cat((m0, m1))

    h_gpu = engram.engram_rolling_hash_packed(
        ids_packed, tmap, mult, primes, offsets, 2, token_mask=mask_packed, position_ids=pos_packed
    )
    h_cpu = engram.engram_rolling_hash_packed(
        ids_packed.cpu(), tmap.cpu(), mult.cpu(), primes.cpu(), offsets.cpu(), 2,
        token_mask=mask_packed.cpu(), position_ids=pos_packed.cpu(),
    )
    assert torch.equal(h_gpu.cpu(), h_cpu)

    # Zero-host-sync GPU forward_varlen across 3 mixed prefill + single-token decode steps.
    cache = engram.EngramHashCache(layout=layout, token_map=tmap, compressed_vocab_size=vocab, device=device)
    hv1 = cache.forward_varlen(
        torch.cat((s0[:6], s1[:5])),
        torch.tensor([0, 6, 11], dtype=torch.int64, device=device),
        torch.tensor([2, 5], dtype=torch.int64, device=device),
        torch.tensor([0, 0], dtype=torch.int64, device=device),
        token_mask=torch.cat((m0[:6], m1[:5])),
    )
    hv2 = cache.forward_varlen(
        torch.cat((s0[6:7], s1[5:12])),
        torch.tensor([0, 1, 8], dtype=torch.int64, device=device),
        torch.tensor([2, 5], dtype=torch.int64, device=device),
        torch.tensor([6, 5], dtype=torch.int64, device=device),
        token_mask=torch.cat((m0[6:7], m1[5:12])),
    )
    hv3 = cache.forward_varlen(
        torch.cat((s0[7:], s1[12:])),
        torch.tensor([0, 6, 11], dtype=torch.int64, device=device),
        torch.tensor([2, 5], dtype=torch.int64, device=device),
        torch.tensor([7, 12], dtype=torch.int64, device=device),
        token_mask=torch.cat((m0[7:], m1[12:])),
    )
    assert torch.equal(torch.cat((hv1[:6], hv2[:1], hv3[:6]), dim=0), h_gpu[:13])
    assert torch.equal(torch.cat((hv1[6:], hv2[1:], hv3[6:]), dim=0), h_gpu[13:])

    # CUDA Graph capture + changed-input replay of zero-sync forward_varlen.
    cg_cache = engram.EngramHashCache(layout=layout, token_map=tmap, compressed_vocab_size=vocab, device=device)
    ids_buf = torch.randint(0, vocab, (4,), dtype=torch.int64, device=device)
    cu_buf = torch.tensor([0, 1, 2, 3, 4], dtype=torch.int64, device=device)
    slots_buf = torch.tensor([0, 1, 2, 3], dtype=torch.int64, device=device)
    starts_buf = torch.tensor([4, 4, 4, 4], dtype=torch.int64, device=device)
    hist_snapshot = torch.randint(0, vocab, (4, 3), dtype=torch.int64, device=device)
    cg_cache.history[:4].copy_(hist_snapshot)

    s = torch.cuda.Stream(device=device)
    s.wait_stream(torch.cuda.current_stream(device=device))
    with torch.cuda.stream(s):
        for _ in range(3):
            cg_cache.history[:4].copy_(hist_snapshot)
            _ = cg_cache.forward_varlen(ids_buf, cu_buf, slots_buf, starts_buf)
    torch.cuda.current_stream(device=device).wait_stream(s)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out_cg = cg_cache.forward_varlen(ids_buf, cu_buf, slots_buf, starts_buf)

    ids_new = torch.randint(0, vocab, (4,), dtype=torch.int64, device=device)
    ids_buf.copy_(ids_new)
    cg_cache.history[:4].copy_(hist_snapshot)
    graph.replay()
    torch.cuda.synchronize(device=device)
    out_from_graph = out_cg.clone()

    cg_cache.history[:4].copy_(hist_snapshot)
    out_eager = cg_cache.forward_varlen(ids_new, cu_buf, slots_buf, starts_buf)
    assert torch.equal(out_from_graph, out_eager)


@pytest.mark.gpu
def test_engram_gpu_fp8_lookup_dequant_sharded_0ulp_and_frozen() -> None:
    device = _require_cuda()
    torch.manual_seed(31)

    # 1. Bit-exact UE8M0 all-256-byte GPU dequant.
    w_all = torch.ones((256, 256), dtype=torch.float32, device=device).to(torch.float8_e4m3fn)
    s_all = torch.arange(256, dtype=torch.uint8, device=device).unsqueeze(1).expand(256, 8).contiguous()
    got_all = engram.engram_fp8_dequant(w_all, s_all)
    ref_all = (w_all.float().unflatten(-1, (-1, 32)) * s_all.view(torch.float8_e8m0fnu).float().unsqueeze(-1)).flatten(-2).to(torch.bfloat16)
    assert torch.equal(got_all[:255], ref_all[:255])
    assert torch.isnan(got_all[255]).all()

    # 2. Fused lookup + dequant + sharded emb=1 == emb=8 == emb=32 (including -0.0 FP8 rows!).
    v_total = 1024
    w_fp8 = torch.randn(v_total, 256, device=device).to(torch.float8_e4m3fn)
    # Explicitly inject -0.0 FP8 values (0x80) to prove -0.0 -> +0.0 canonicalization!
    w_u8 = w_fp8.view(torch.uint8)
    w_u8[0::7, 0:32] = 0x80
    w_fp8 = w_u8.view(torch.float8_e4m3fn)
    w_scale = torch.randint(120, 134, (v_total, 8), dtype=torch.uint8, device=device).view(torch.float8_e8m0fnu)
    indices = torch.randint(0, v_total, (37, 24), dtype=torch.int64, device=device)
    indices[0, 0] = 0  # hits -0.0 row

    ref_unsharded = engram.engram_fp8_lookup_dequant(indices, w_fp8, w_scale, canonicalize_zero=True)
    ref_pt = (
        (w_fp8[indices].float().unflatten(-1, (-1, 32)) * w_scale[indices].float().unsqueeze(-1)).flatten(-2) + 0.0
    ).to(torch.bfloat16)
    assert torch.equal(ref_unsharded, ref_pt)

    # Simulate emb_parallel sharded all-reduce across emb_size in (8, 32): bitwise 0-ULP!
    for emb_size in (8, 32):
        shard = v_total // emb_size
        accum = torch.zeros_like(ref_unsharded)
        for r in range(emb_size):
            vs, ve = r * shard, (r + 1) * shard
            part = engram.engram_fp8_lookup_dequant(
                indices, w_fp8[vs:ve], w_scale[vs:ve], vocab_start_idx=vs, vocab_end_idx=ve, canonicalize_zero=True
            )
            accum = accum + part
        assert torch.equal(accum, ref_unsharded), f"sharded emb={emb_size} != emb=1 0-ULP mismatch"

    # Frozen table gets None gradient.
    assert not ref_unsharded.requires_grad


@pytest.mark.gpu
def test_engram_gpu_gate_0ulp_gradcheck_and_cuda_graph() -> None:
    device = _require_cuda()
    torch.manual_seed(55)

    # 1. 0-ULP invariance across T=1, 17, 67, 513 for both D=5120 (5x1024 fast path) and D=256 (general path).
    for d in (5120, 256):
        h = torch.randn(513, 4, d, dtype=torch.bfloat16, device=device)
        k = torch.randn(513, 4, d, dtype=torch.bfloat16, device=device)
        v = torch.randn(513, d, dtype=torch.bfloat16, device=device)
        qw = torch.randn(4, d, dtype=torch.float32, device=device)
        kw = torch.randn(4, d, dtype=torch.float32, device=device)
        tm = torch.ones(513, dtype=torch.bool, device=device)
        tm[0] = False
        tm[13] = False
        out_big = engram.engram_gate(h, k, v, qw, kw, token_mask=tm)
        # Masked tokens pass h untouched bit-for-bit.
        assert torch.equal(out_big[0], h[0]) and torch.equal(out_big[13], h[13])
        for t_sub in (1, 17, 67):
            out_s = engram.engram_gate(h[:t_sub], k[:t_sub], v[:t_sub], qw, kw, token_mask=tm[:t_sub])
            assert torch.equal(out_s, out_big[:t_sub]), f"engram_gate 0-ULP fail D={d} T={t_sub}"

    # 2. Analytical backward gradcheck including |dot| < 1e-6 (clamped), |dot| > 1e-6, negative dot, masked token.
    t_g, d_g = 29, 5120
    h = torch.randn(t_g, 4, d_g, dtype=torch.bfloat16, device=device)
    k = torch.randn(t_g, 4, d_g, dtype=torch.bfloat16, device=device)
    # Force row 1 to be orthogonal / tiny dot (|dot| < 1e-6) to exercise clamp boundary!
    k[1] = 0.0
    h.requires_grad_(True)
    k.requires_grad_(True)
    v = torch.randn(t_g, d_g, dtype=torch.bfloat16, device=device, requires_grad=True)
    qw = torch.randn(4, d_g, dtype=torch.float32, device=device, requires_grad=True)
    kw = torch.randn(4, d_g, dtype=torch.float32, device=device, requires_grad=True)
    tm = torch.ones(t_g, dtype=torch.bool, device=device)
    tm[4] = False

    out = engram.engram_gate(h, k, v, qw, kw, token_mask=tm)
    go = torch.randn_like(out)
    (out.float() * go.float()).sum().backward()

    hr = h.detach().double().requires_grad_(True)
    kr = k.detach().double().requires_grad_(True)
    vr = v.detach().double().requires_grad_(True)
    qwr = qw.detach().double().requires_grad_(True)
    kwr = kw.detach().double().requires_grad_(True)
    out_r = _ref_engram_gate_fp64(hr, kr, vr, qwr, kwr, token_mask=tm)
    (out_r * go.double()).sum().backward()
    for got, ref, tol in (
        (h.grad, hr.grad, 5e-3),
        (k.grad, kr.grad, 5e-3),
        (v.grad, vr.grad, 5e-3),
        (qw.grad, qwr.grad, 1e-4),
        (kw.grad, kwr.grad, 1e-4),
    ):
        assert (got.double() - ref).abs().max() / (ref.abs().max() + 1e-12) < tol
    # Clamped row 1 has zero d_key and dh == go!
    assert torch.equal(k.grad[1], torch.zeros_like(k.grad[1]))
    assert torch.equal(h.grad[4], go[4])

    # 3. CUDA Graph capture + changed-input replay.
    hb = torch.randn(16, 4, 5120, dtype=torch.bfloat16, device=device)
    kb = torch.randn(16, 4, 5120, dtype=torch.bfloat16, device=device)
    vb = torch.randn(16, 5120, dtype=torch.bfloat16, device=device)
    qwb = qw.detach().clone()
    kwb = kw.detach().clone()
    tmb = torch.ones(16, dtype=torch.bool, device=device)
    tmb[3] = False

    s = torch.cuda.Stream(device=device)
    s.wait_stream(torch.cuda.current_stream(device=device))
    with torch.cuda.stream(s):
        for _ in range(3):
            _ = engram.engram_gate(hb, kb, vb, qwb, kwb, token_mask=tmb)
    torch.cuda.current_stream(device=device).wait_stream(s)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out_cg = engram.engram_gate(hb, kb, vb, qwb, kwb, token_mask=tmb)

    hb.copy_(torch.randn_like(hb))
    kb.copy_(torch.randn_like(kb))
    vb.copy_(torch.randn_like(vb))
    graph.replay()
    torch.cuda.synchronize(device=device)
    assert torch.equal(out_cg, engram.engram_gate(hb, kb, vb, qwb, kwb, token_mask=tmb))


@pytest.mark.gpu
def test_vision_gpu_vit_0ulp_multi_res_rope_and_cuda_graph() -> None:
    device = _require_cuda()
    torch.manual_seed(77)

    # 1. Explicit CPU-FP32 inv_freq invariance even under torch.set_default_device("cuda")!
    ref_inv = vision.compute_dsv41_vit_rope_inv_freq()
    prev_dev = torch.get_default_device()
    try:
        torch.set_default_device(device)
        inv_under_cuda_default = vision.compute_dsv41_vit_rope_inv_freq()
    finally:
        torch.set_default_device(prev_dev)
    assert inv_under_cuda_default.device.type == "cpu"
    assert torch.equal(inv_under_cuda_default, ref_inv)

    # 2. Multi-resolution batched (B=3) vs single-image (B=1) 0-ULP across non-multiple-of-3 grids!
    grids = [(6, 9), (7, 11), (14, 14)]
    vw = _make_vit_weights(device, num_layers=2)
    patch_list = [torch.randn(nh * nw, 588, dtype=torch.bfloat16, device=device) for nh, nw in grids]
    patches_cat = torch.cat(patch_list, dim=0)

    out_batched, feat_batched = vision.dsv41_vision_forward(
        patches_cat, grids, vw, return_patch_features=True
    )
    al_off, f_off = 0, 0
    for (nh, nw), p_img in zip(grids, patch_list):
        out_single, feat_single = vision.dsv41_vision_forward(
            p_img, [(nh, nw)], vw, return_patch_features=True
        )
        n_al = out_single.shape[0]
        n_f = feat_single.shape[0]
        assert torch.equal(feat_batched[f_off : f_off + n_f], feat_single), f"ViT backbone 0-ULP fail {(nh, nw)}"
        assert torch.equal(out_batched[al_off : al_off + n_al], out_single), f"ViT+Aligner 0-ULP fail {(nh, nw)}"
        al_off += n_al
        f_off += n_f

    # 3. Gate 2 fidelity against independent pure-PyTorch FP32 reference matching /tmp/dsv41_ref/vision.py.
    ref_out = _ref_vit_and_aligner_fp32(patches_cat, grids, vw)
    cos_sim = F.cosine_similarity(out_batched.float().flatten(), ref_out.flatten(), dim=0).item()
    mean_abs = (out_batched.float() - ref_out).abs().mean().item()
    assert cos_sim > 0.9995, f"Vision Gate 2 cosine similarity too low: {cos_sim}"
    assert mean_abs < 2e-2, f"Vision Gate 2 mean abs diff too high: {mean_abs}"

    # 4. CUDA Graph capture + changed-input replay of dsv41_vision_encode.
    meta = vision.build_dsv41_vit_metadata([(6, 9), (7, 11)], device=device)
    p_buf = torch.randn(meta.num_patches, 588, dtype=torch.bfloat16, device=device)
    s = torch.cuda.Stream(device=device)
    s.wait_stream(torch.cuda.current_stream(device=device))
    with torch.cuda.stream(s):
        for _ in range(3):
            _ = vision.dsv41_vision_encode(p_buf, meta, vw)
    torch.cuda.current_stream(device=device).wait_stream(s)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out_cg = vision.dsv41_vision_encode(p_buf, meta, vw)

    p_buf.copy_(torch.randn_like(p_buf))
    graph.replay()
    torch.cuda.synchronize(device=device)
    assert torch.equal(out_cg, vision.dsv41_vision_encode(p_buf, meta, vw))


@pytest.mark.gpu
def test_vision_gpu_aligner_trainable_0ulp_and_gradcheck() -> None:
    device = _require_cuda()
    torch.manual_seed(88)
    grids = [(6, 9), (7, 11)]
    vw = _make_vit_weights(device, num_layers=1)
    feats = torch.randn(6 * 9 + 7 * 11, 1024, dtype=torch.bfloat16, device=device)

    with torch.no_grad():
        out_frozen = vision.dsv41_aligner_forward(
            feats, grids, vw.aligner_w1_weight, vw.aligner_w1_bias, vw.aligner_w2_weight, vw.aligner_w2_bias
        )

    f_t = feats.clone().requires_grad_(True)
    w1_t = vw.aligner_w1_weight.clone().requires_grad_(True)
    b1_t = vw.aligner_w1_bias.clone().requires_grad_(True)
    w2_t = vw.aligner_w2_weight.clone().requires_grad_(True)
    b2_t = vw.aligner_w2_bias.clone().requires_grad_(True)
    out_train = vision.dsv41_aligner_forward(f_t, grids, w1_t, b1_t, w2_t, b2_t)
    assert torch.equal(out_train.detach(), out_frozen), "Aligner frozen != trainable 0-ULP!"

    go = torch.randn_like(out_train)
    (out_train.float() * go.float()).sum().backward()

    # Independent FP64 oracle backward for Aligner.
    fr = feats.detach().double().requires_grad_(True)
    w1r = vw.aligner_w1_weight.detach().double().requires_grad_(True)
    b1r = vw.aligner_w1_bias.detach().double().requires_grad_(True)
    w2r = vw.aligner_w2_weight.detach().double().requires_grad_(True)
    b2r = vw.aligner_w2_bias.detach().double().requires_grad_(True)
    parts = []
    off = 0
    for nh, nw in grids:
        ch = fr[off : off + nh * nw].view(nh, nw, 1024).permute(2, 0, 1).unsqueeze(0)
        off += nh * nw
        ph, pw = (3 - nh % 3) % 3, (3 - nw % 3) % 3
        if ph or pw:
            ch = F.pad(ch, (0, pw, 0, ph))
        parts.append(F.unfold(ch, kernel_size=3, stride=3).squeeze(0).transpose(0, 1))
    u_all = torch.cat(parts, dim=0)
    ref_out = F.linear(F.gelu(F.linear(u_all, w1r, b1r), approximate="none"), w2r, b2r)
    (ref_out * go.double()).sum().backward()

    for got, ref in (
        (f_t.grad, fr.grad),
        (w1_t.grad, w1r.grad),
        (b1_t.grad, b1r.grad),
        (w2_t.grad, w2r.grad),
        (b2_t.grad, b2r.grad),
    ):
        assert (got.double() - ref).abs().max() / (ref.abs().max() + 1e-12) < 8e-3


@pytest.mark.gpu
def test_vision_gpu_no_bias_qkv_and_wo() -> None:
    """Anti-regression: bias-free ViT QKV/WO/PatchEmbed uses dummy_buf cleanly on CUDA."""
    device = _require_cuda()
    torch.manual_seed(101)
    grids = [(6, 9), (7, 11)]
    vw_base = _make_vit_weights(device, num_layers=2)
    layers_nb = tuple(
        vision.DeepseekV41VisionLayerWeights(
            norm1_weight=layer.norm1_weight,
            wqkv_weight=layer.wqkv_weight,
            wqkv_bias=None,
            wo_weight=layer.wo_weight,
            wo_bias=None,
            norm2_weight=layer.norm2_weight,
            w1_weight=layer.w1_weight,
            w2_weight=layer.w2_weight,
        )
        for layer in vw_base.layers
    )
    vw_nb = vision.DeepseekV41VisionWeights(
        patch_embed_weight=vw_base.patch_embed_weight,
        patch_embed_bias=None,
        layers=layers_nb,
        norm_weight=vw_base.norm_weight,
        aligner_w1_weight=vw_base.aligner_w1_weight,
        aligner_w1_bias=None,
        aligner_w2_weight=vw_base.aligner_w2_weight,
        aligner_w2_bias=None,
    )
    patch_list = [torch.randn(nh * nw, 588, dtype=torch.bfloat16, device=device) for nh, nw in grids]
    patches_cat = torch.cat(patch_list, dim=0)
    out_b = vision.dsv41_vision_forward(patches_cat, grids, vw_nb)
    off = 0
    for (nh, nw), p_img in zip(grids, patch_list):
        out_s = vision.dsv41_vision_forward(p_img, [(nh, nw)], vw_nb)
        assert torch.equal(out_b[off : off + out_s.shape[0]], out_s)
        off += out_s.shape[0]
    ref_out = _ref_vit_and_aligner_fp32(patches_cat, grids, vw_nb)
    assert F.cosine_similarity(out_b.float().flatten(), ref_out.flatten(), dim=0).item() > 0.9995


@pytest.mark.gpu
def test_engram_gpu_varlen_cuda_graph_padded_bucket_and_dummy_slots() -> None:
    """Anti-regression: CUDA-Graph bucket padding (T > cu[-1]) and q_len==0, slot==-1 dummies."""
    device = _require_cuda()
    torch.manual_seed(102)
    layout = engram.EngramLayout.default_dsv41()
    vocab = 4096
    tmap = torch.randint(0, vocab, (vocab,), dtype=torch.int64, device=device)
    tmap[2] = 2
    mult = engram.compute_hash_multipliers(layout.layer_ids, layout.max_ngram_size, vocab).to(device)
    primes = layout.primes_tensor(device)
    offsets = layout.offsets_tensor(device)

    s0 = torch.randint(0, vocab, (5,), dtype=torch.int64, device=device)
    s1 = torch.randint(0, vocab, (4,), dtype=torch.int64, device=device)
    ids_ref = torch.cat((s0, s1))
    pos_ref = torch.cat((torch.arange(5, device=device), torch.arange(4, device=device)))
    h_ref = engram.engram_rolling_hash_packed(ids_ref, tmap, mult, primes, offsets, 2, position_ids=pos_ref)

    # Padded CUDA Graph bucket: T_padded = 16 > cu[-1] = 9, with BOTH interleaved and trailing
    # dummy requests (q_len == 0, slot == -1) and out-of-vocab garbage in padded tail ids!
    ids_padded = torch.full((16,), 999_999, dtype=torch.int64, device=device)
    ids_padded[:9].copy_(ids_ref)
    cu = torch.tensor([0, 0, 5, 5, 9, 9], dtype=torch.int64, device=device)
    slots = torch.tensor([-1, 3, -1, 7, -1], dtype=torch.int64, device=device)
    starts = torch.tensor([0, 0, 0, 0, 0], dtype=torch.int64, device=device)

    cache = engram.EngramHashCache(layout=layout, token_map=tmap, compressed_vocab_size=vocab, device=device)
    out_eager = cache.forward_varlen(ids_padded, cu, slots, starts)
    assert torch.equal(out_eager[:9], h_ref)
    # Padded tail hashes [9:16] must be valid in-bounds table indices (matching pad hash).
    for li, n_emb in enumerate(layout.num_embeddings):
        assert int(out_eager[9:, li].min().item()) >= 0
        assert int(out_eager[9:, li].max().item()) < n_emb

    # Also verify CUDA Graph capture + replay with padded bucket & slot=-1 dummy requests.
    cg_cache = engram.EngramHashCache(layout=layout, token_map=tmap, compressed_vocab_size=vocab, device=device)
    ids_buf = ids_padded.clone()
    s = torch.cuda.Stream(device=device)
    s.wait_stream(torch.cuda.current_stream(device=device))
    with torch.cuda.stream(s):
        for _ in range(3):
            cg_cache.reset()
            _ = cg_cache.forward_varlen(ids_buf, cu, slots, starts)
    torch.cuda.current_stream(device=device).wait_stream(s)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out_cg = cg_cache.forward_varlen(ids_buf, cu, slots, starts)

    s0_new = torch.randint(0, vocab, (5,), dtype=torch.int64, device=device)
    s1_new = torch.randint(0, vocab, (4,), dtype=torch.int64, device=device)
    ids_buf[:5].copy_(s0_new)
    ids_buf[5:9].copy_(s1_new)
    cg_cache.reset()
    graph.replay()
    torch.cuda.synchronize(device=device)
    h_ref_new = engram.engram_rolling_hash_packed(
        torch.cat((s0_new, s1_new)), tmap, mult, primes, offsets, 2, position_ids=pos_ref
    )
    assert torch.equal(out_cg[:9], h_ref_new)


@pytest.mark.gpu
def test_all_kernels_gpu_noncontiguous_strided_grad_output_backward() -> None:
    """Anti-regression: non-contiguous strided grad_output matches contiguous backward exactly."""
    device = _require_cuda()
    torch.manual_seed(103)

    # 1. mhc_mixes, mhc_pre_collapse, mhc_post_expand with strided grad_outputs.
    t, k, d = 19, 4, 256
    x = torch.randn(t, k, d, dtype=torch.bfloat16, device=device)
    fn = (torch.randn(24, k * d, dtype=torch.float32, device=device) * 0.05).contiguous()
    sc = (torch.randn(3, dtype=torch.float32, device=device) * 0.1).contiguous()
    hb = (torch.randn(24, dtype=torch.float32, device=device) * 0.1).contiguous()

    g_pre_nc = torch.randn(2 * t, k, dtype=torch.float32, device=device)[::2]
    g_post_nc = torch.randn(k, t, dtype=torch.float32, device=device).T
    g_comb_nc = torch.randn(t, k, k, dtype=torch.float32, device=device).transpose(-1, -2)
    assert not g_pre_nc.is_contiguous() and not g_post_nc.is_contiguous() and not g_comb_nc.is_contiguous()

    grads_pair = []
    for g_pre, g_post, g_comb in (
        (g_pre_nc, g_post_nc, g_comb_nc),
        (g_pre_nc.contiguous(), g_post_nc.contiguous(), g_comb_nc.contiguous()),
    ):
        xi = x.clone().requires_grad_(True)
        fni = fn.clone().requires_grad_(True)
        sci = sc.clone().requires_grad_(True)
        hbi = hb.clone().requires_grad_(True)
        pre, post, comb = mhc.mhc_mixes(xi, fni, sci, hbi)
        torch.autograd.backward((pre, post, comb), (g_pre, g_post, g_comb))
        grads_pair.append((xi.grad, fni.grad, sci.grad, hbi.grad))
    for g_nc, g_c in zip(*grads_pair):
        assert torch.equal(g_nc, g_c)

    sub = torch.randn(t, d, dtype=torch.bfloat16, device=device)
    pre_v = torch.randn(t, k, dtype=torch.float32, device=device)
    post_v = torch.randn(t, k, dtype=torch.float32, device=device)
    comb_v = torch.randn(t, k, k, dtype=torch.float32, device=device)
    g_sub_nc = torch.randn(d, t, dtype=torch.bfloat16, device=device).T
    g_out_nc = torch.randn(t, d, k, dtype=torch.bfloat16, device=device).transpose(1, 2)
    assert not g_sub_nc.is_contiguous() and not g_out_nc.is_contiguous()

    pre_bwd_pair = []
    for gs in (g_sub_nc, g_sub_nc.contiguous()):
        xi = x.clone().requires_grad_(True)
        pi = pre_v.clone().requires_grad_(True)
        mhc.mhc_pre_collapse(xi, pi).backward(gs)
        pre_bwd_pair.append((xi.grad, pi.grad))
    for g_nc, g_c in zip(*pre_bwd_pair):
        assert torch.equal(g_nc, g_c)

    post_bwd_pair = []
    for go in (g_out_nc, g_out_nc.contiguous()):
        si = sub.clone().requires_grad_(True)
        ri = x.clone().requires_grad_(True)
        poi = post_v.clone().requires_grad_(True)
        ci = comb_v.clone().requires_grad_(True)
        mhc.mhc_post_expand(si, ri, poi, ci).backward(go)
        post_bwd_pair.append((si.grad, ri.grad, poi.grad, ci.grad))
    for g_nc, g_c in zip(*post_bwd_pair):
        assert torch.equal(g_nc, g_c)

    # 2. engram_gate with non-contiguous strided grad_output (D=5120 fast path).
    he = torch.randn(17, 4, 5120, dtype=torch.bfloat16, device=device)
    ke = torch.randn(17, 4, 5120, dtype=torch.bfloat16, device=device)
    ve = torch.randn(17, 5120, dtype=torch.bfloat16, device=device)
    qwe = torch.randn(4, 5120, dtype=torch.float32, device=device)
    kwe = torch.randn(4, 5120, dtype=torch.float32, device=device)
    g_eg_nc = torch.randn(17, 5120, 4, dtype=torch.bfloat16, device=device).transpose(1, 2)
    assert not g_eg_nc.is_contiguous()
    eg_pair = []
    for go in (g_eg_nc, g_eg_nc.contiguous()):
        hi, ki, vi = he.clone().requires_grad_(True), ke.clone().requires_grad_(True), ve.clone().requires_grad_(True)
        qwi, kwi = qwe.clone().requires_grad_(True), kwe.clone().requires_grad_(True)
        engram.engram_gate(hi, ki, vi, qwi, kwi).backward(go)
        eg_pair.append((hi.grad, ki.grad, vi.grad, qwi.grad, kwi.grad))
    for g_nc, g_c in zip(*eg_pair):
        assert torch.equal(g_nc, g_c)

    # 3. dsv41_aligner_forward with non-contiguous strided grad_output.
    grids = [(6, 9)]
    vw = _make_vit_weights(device, num_layers=1)
    feats = torch.randn(6 * 9, 1024, dtype=torch.bfloat16, device=device)
    g_al_nc = torch.randn(5120, 6, dtype=torch.bfloat16, device=device).T
    assert not g_al_nc.is_contiguous()
    al_pair = []
    for go in (g_al_nc, g_al_nc.contiguous()):
        fi = feats.clone().requires_grad_(True)
        w1i = vw.aligner_w1_weight.clone().requires_grad_(True)
        b1i = vw.aligner_w1_bias.clone().requires_grad_(True)
        w2i = vw.aligner_w2_weight.clone().requires_grad_(True)
        b2i = vw.aligner_w2_bias.clone().requires_grad_(True)
        vision.dsv41_aligner_forward(fi, grids, w1i, b1i, w2i, b2i).backward(go)
        al_pair.append((fi.grad, w1i.grad, b1i.grad, w2i.grad, b2i.grad))
    for g_nc, g_c in zip(*al_pair):
        assert torch.equal(g_nc, g_c)


def test_vit_device_cached_rope_is_0ulp_identical_to_independent_oracle() -> None:
    grids = [(12, 16), (8, 8), (12, 16), (16, 20), (8, 8)]
    rope_dim = 36
    rope_theta = 10000.0
    vision._vision_cos_sin_cpu_cached.cache_clear()
    vision._vision_cos_sin_device_cached.cache_clear()

    inv_freq_ref = 1.0 / (
        rope_theta ** (torch.arange(0, rope_dim, 2, dtype=torch.float32) / float(rope_dim))
    )
    ref_cos_parts: list[torch.Tensor] = []
    ref_sin_parts: list[torch.Tensor] = []
    for nh, nw in grids:
        h_idx = torch.arange(nh, dtype=torch.float32).unsqueeze(1).expand(nh, nw).reshape(-1, 1)
        w_idx = torch.arange(nw, dtype=torch.float32).unsqueeze(0).expand(nh, nw).reshape(-1, 1)
        angles = torch.cat([h_idx * inv_freq_ref, w_idx * inv_freq_ref], dim=-1)
        ref_cos_parts.append(angles.cos())
        ref_sin_parts.append(angles.sin())
    oracle_cos = torch.cat(ref_cos_parts, dim=0)
    oracle_sin = torch.cat(ref_sin_parts, dim=0)

    meta = vision.build_dsv41_vit_metadata(grids, device="cpu", rope_dim=rope_dim, rope_theta=rope_theta)
    assert torch.equal(meta.rope_cos, oracle_cos)
    assert torch.equal(meta.rope_sin, oracle_sin)

    c_parts = []
    s_parts = []
    for nh, nw in grids:
        c, s = vision._vision_cos_sin_device_cached(nh, nw, rope_dim, rope_theta, "cpu")
        c_parts.append(c)
        s_parts.append(s)
    assert torch.equal(torch.cat(c_parts, dim=0), oracle_cos)
    assert torch.equal(torch.cat(s_parts, dim=0), oracle_sin)
    assert vision._vision_cos_sin_device_cached.cache_info().currsize == 3


def test_vit_rope_cache_populated_under_inference_mode_never_leaks_inference_tensors() -> None:
    vision._vision_cos_sin_cpu_cached.cache_clear()
    vision._vision_cos_sin_device_cached.cache_clear()
    with torch.inference_mode():
        _ = vision.build_dsv41_vit_metadata([(6, 8)], device="cpu", rope_dim=36, rope_theta=10000.0)
        _ = vision._vision_cos_sin_device_cached(6, 8, 36, 10000.0, "cpu")

    c_cpu, s_cpu = vision._vision_cos_sin_cpu_cached(6, 8, 36, 10000.0)
    c_dev, s_dev = vision._vision_cos_sin_device_cached(6, 8, 36, 10000.0, "cpu")
    meta_train = vision.build_dsv41_vit_metadata([(6, 8)], device="cpu", rope_dim=36, rope_theta=10000.0)
    assert not c_cpu.is_inference()
    assert not s_cpu.is_inference()
    assert not c_dev.is_inference()
    assert not s_dev.is_inference()
    assert not meta_train.rope_cos.is_inference()
    assert not meta_train.rope_sin.is_inference()

    x = torch.randn_like(meta_train.rope_cos, requires_grad=True)
    loss = (x * meta_train.rope_cos + x * meta_train.rope_sin).sum()
    loss.backward()
    assert x.grad is not None


def test_vit_metadata_canonicalizes_unindexed_cuda_device_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_keys: list[str] = []
    current_dev = {"idx": 0}

    def _fake_dev_cache(nh: int, nw: int, rope_dim: int, rope_theta: float, device_str: str):
        seen_keys.append(device_str)
        return vision._vision_cos_sin_cpu_cached(nh, nw, rope_dim, rope_theta)

    monkeypatch.setattr(torch.cuda, "current_device", lambda: current_dev["idx"])
    monkeypatch.setattr(vision, "_vision_cos_sin_device_cached", _fake_dev_cache)
    orig_tensor = torch.tensor

    def _cpu_tensor(data, *args, **kwargs):
        kwargs.pop("device", None)
        return orig_tensor(data, *args, **kwargs)

    monkeypatch.setattr(vision.torch, "tensor", _cpu_tensor)

    vision.build_dsv41_vit_metadata([(4, 4)], device="cuda", rope_dim=36, rope_theta=10000.0)
    current_dev["idx"] = 1
    vision.build_dsv41_vit_metadata([(4, 4)], device=torch.device("cuda"), rope_dim=36, rope_theta=10000.0)
    assert seen_keys == ["cuda:0", "cuda:1"]


@pytest.mark.parametrize("ratio", [1, 2, 4])
@pytest.mark.parametrize(
    "packed_lengths",
    [
        [17],
        [1, 3, 2, 0, 11, 5],
        [64, 129, 7, 1, 255],
        [0, 1, 1],
    ],
)
def test_compressor_group_starts_packed_lengths_matches_cu_seqlens_0ulp(
    ratio: int, packed_lengths: list[int]
) -> None:
    from invariant_kernel.kernels.deepseek_v41.compressor import (
        dsv41_build_compressor_group_starts,
    )

    total = sum(packed_lengths)
    cu = [0]
    for seg in packed_lengths:
        cu.append(cu[-1] + seg)
    cu_t = torch.tensor(cu, dtype=torch.int32)

    oracle_starts: list[int] = []
    oracle_cu: list[int] = [0]
    doc_begin = 0
    for seg_len in packed_lengths:
        n_full_groups = seg_len // ratio
        for g in range(n_full_groups):
            oracle_starts.append(doc_begin + g * ratio)
        oracle_cu.append(oracle_cu[-1] + n_full_groups)
        doc_begin += seg_len
    oracle_starts_t = torch.tensor(oracle_starts, dtype=torch.int32)
    oracle_cu_t = torch.tensor(oracle_cu, dtype=torch.int32)

    starts_ref, cu_ref = dsv41_build_compressor_group_starts(
        total,
        ratio=ratio,
        device=torch.device("cpu"),
        cu_seqlens=cu_t,
    )
    starts_cpu, cu_cpu = dsv41_build_compressor_group_starts(
        total,
        ratio=ratio,
        device=torch.device("cpu"),
        packed_lengths=packed_lengths,
    )
    assert torch.equal(starts_ref, oracle_starts_t)
    assert torch.equal(cu_ref, oracle_cu_t)
    assert torch.equal(starts_cpu, oracle_starts_t)
    assert torch.equal(cu_cpu, oracle_cu_t)

