# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Tests for GLM-5 / GLM-5.3 0-ULP BF16/FP32 Absorbed Sparse MLA kernels.

Covers:
- Pure-CPU static hygiene, acyclic dependency, Decision 0011, and int64 contracts.
- Paged BF16 latent KV-cache writer (`glm5_mla_write_kv_cache`) with shuffled
  slots, `-1` skips, poisoned unused blocks, and CUDA Graph capture/replay.
- 0-ULP batched projections (`glm5_mla_absorb_q`, `glm5_mla_project_v`) across
  `T=1..2049` (`diff_bits == 0`) plus accurate autograd backward (`dx`, `dw`).
- Gate 1 (`P == D == F`, `diff_bits == 0`): `T=1, 17, 65, 513, 2049`,
  `K_top=17, 65, 513, 2048, 2049, 4097`, `B=1` vs `B=4` vs packed varlen,
  chunked paged prefill splits, shuffled paged blocks (`block_size=7, 16, 64`),
  mixed `-1` sentinels, empty middle regions, all-`-1` edge case, and TP-sharded
  head counts (`H=8, 16, 32, 64`).
- Gate 2: exact forward + LSE parity vs FP32 PyTorch reference plus negative control.
- Autograd backward (`glm5_sparse_mla_autograd` & Triton fallback) matching FP32
  reference on single-doc, packed multi-doc varlen, non-64-aligned `K_top`, and
  all-`-1` rows.
- CUDA Graph capture & changed-input replay exactness (`diff_bits == 0`).
- SM100 latency sanity check (`B=1/8, K_top=2048` decode; `T=2048/4096, K_top=2048` prefill).
"""

from __future__ import annotations

import ast
import math
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from invariant_kernel.kernels.common.arch import is_sm100
from invariant_kernel.kernels.glm5.sparse_mla import (
    GLM5_MLA_DEFAULT_TOPK,
    GLM5_MLA_KV_LORA_RANK,
    GLM5_MLA_NUM_HEADS,
    GLM5_MLA_QK_NOPE_HEAD_DIM,
    GLM5_MLA_QK_ROPE_HEAD_DIM,
    GLM5_MLA_REGION_SIZE,
    GLM5_MLA_V_HEAD_DIM,
    _resolve_global_topk,
    _triton_sparse_mla_backward,
    glm5_mla_absorb_q,
    glm5_mla_project_v,
    glm5_mla_write_kv_cache,
    glm5_sparse_mla_autograd,
    glm5_sparse_mla_forward_contiguous,
    glm5_sparse_mla_forward_paged,
)

SPARSE_MLA_PATH = (
    Path(__file__).resolve().parents[2] / "src/invariant_kernel/kernels/glm5/sparse_mla.py"
)


def _diff_bits_bf16(a: torch.Tensor, b: torch.Tensor) -> int:
    assert a.shape == b.shape and a.dtype == torch.bfloat16 and b.dtype == torch.bfloat16
    return int((a.contiguous().view(torch.int16) != b.contiguous().view(torch.int16)).sum().item())


def _diff_bits_f32(a: torch.Tensor, b: torch.Tensor) -> int:
    assert a.shape == b.shape and a.dtype == torch.float32 and b.dtype == torch.float32
    return int((a.contiguous().view(torch.int32) != b.contiguous().view(torch.int32)).sum().item())


def _cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    return float(F.cosine_similarity(af, bf, dim=0).item())


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    return float((af - bf).norm().item() / (bf.norm().item() + 1e-12))


def _require_cuda() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    return torch.device("cuda", torch.cuda.current_device())


def _make_sparse_mla_inputs(
    t_q: int,
    t_kv: int,
    k_top: int,
    *,
    num_heads: int = GLM5_MLA_NUM_HEADS,
    device: torch.device,
    seed: int = 1234,
    causal: bool = True,
    sentinel_prob: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    q_nope = (torch.randn((t_q, num_heads, GLM5_MLA_KV_LORA_RANK), generator=g) * 0.25).to(
        torch.bfloat16
    ).to(device)
    q_pe = (torch.randn((t_q, num_heads, GLM5_MLA_QK_ROPE_HEAD_DIM), generator=g) * 0.25).to(
        torch.bfloat16
    ).to(device)
    kv_latent = (
        torch.randn((t_kv, GLM5_MLA_KV_LORA_RANK + GLM5_MLA_QK_ROPE_HEAD_DIM), generator=g) * 0.25
    ).to(torch.bfloat16).to(device)

    topk = torch.full((t_q, k_top), -1, dtype=torch.int32)
    for t in range(t_q):
        q_pos = (t_kv - t_q) + t if causal else (t_kv - 1)
        n_vis = max(0, min(q_pos + 1, t_kv))
        if n_vis == 0:
            continue
        if n_vis <= k_top:
            topk[t, :n_vis] = torch.arange(n_vis, dtype=torch.int32)
        else:
            perm = torch.randperm(n_vis, generator=g)[:k_top]
            sel, _ = torch.sort(perm)
            topk[t] = sel.to(torch.int32)
        if sentinel_prob > 0.0:
            drop = torch.rand((k_top,), generator=g) < sentinel_prob
            topk[t, drop] = -1
    return q_nope, q_pe, kv_latent, topk.to(device)


def _build_shuffled_paged_mla_cache(
    kv_list: list[torch.Tensor],
    *,
    block_size: int,
    seed: int = 77,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack multiple latent KV sequences [T_i, 576] into shuffled paged kv_cache using write_kv_cache."""
    device = kv_list[0].device
    d_total = int(kv_list[0].shape[1])
    b_count = len(kv_list)
    blks_per_req = [max(1, (int(kv.shape[0]) + block_size - 1) // block_size) for kv in kv_list]
    max_blocks = max(1, max(blks_per_req))
    total_blocks = sum(blks_per_req) + 9  # extra poisoned unused blocks
    g = torch.Generator(device="cpu").manual_seed(seed)
    perm = torch.randperm(total_blocks, generator=g, dtype=torch.int32).to(device)

    # Poison cache with large values to catch any OOB or stale read immediately
    kv_cache = torch.full((total_blocks, block_size, d_total), 11.25, device=device, dtype=torch.bfloat16)
    block_table = torch.full((b_count, max_blocks), -1, device=device, dtype=torch.int32)
    seq_lens = torch.tensor([int(kv.shape[0]) for kv in kv_list], device=device, dtype=torch.int32)

    cursor = 0
    for b, kv_seq in enumerate(kv_list):
        n_tok = int(kv_seq.shape[0])
        n_blk = blks_per_req[b]
        req_blks = perm[cursor : cursor + n_blk]
        cursor += n_blk
        block_table[b, :n_blk] = req_blks
        if n_tok == 0:
            continue
        pos = torch.arange(n_tok, device=device, dtype=torch.int64)
        slots = req_blks[pos // block_size].to(torch.int64) * block_size + (pos % block_size)
        # Append a -1 padding token to verify safe negative slot skip
        c_kv = torch.cat(
            [
                kv_seq[:, :GLM5_MLA_KV_LORA_RANK],
                torch.full((1, GLM5_MLA_KV_LORA_RANK), -7.5, device=device, dtype=torch.bfloat16),
            ],
            dim=0,
        )
        k_pe = torch.cat(
            [
                kv_seq[:, GLM5_MLA_KV_LORA_RANK:],
                torch.full((1, GLM5_MLA_QK_ROPE_HEAD_DIM), -7.5, device=device, dtype=torch.bfloat16),
            ],
            dim=0,
        )
        slots_padded = torch.cat([slots, torch.tensor([-1], device=device, dtype=torch.int64)], dim=0)
        ret = glm5_mla_write_kv_cache(c_kv, k_pe, kv_cache, slots_padded)
        assert ret is None

    return kv_cache, block_table, seq_lens


def _fp32_sparse_mla_ref(
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    kv_latent: torch.Tensor,
    topk_indices: torch.Tensor,
    sm_scale: float,
    cu_seqlens_q: torch.Tensor | None = None,
    cu_seqlens_k: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32 PyTorch reference (autograd-capable) for Absorbed Sparse MLA."""
    t_q, num_heads, _ = q_nope.shape
    t_kv = kv_latent.shape[0]
    k_top = topk_indices.shape[1]
    device = q_nope.device

    qn = q_nope.float()
    qp = q_pe.float()
    kv = kv_latent.float()
    c_kv = kv[:, :GLM5_MLA_KV_LORA_RANK]
    k_pe = kv[:, GLM5_MLA_KV_LORA_RANK:]

    if cu_seqlens_q is None:
        cu_q_list = [0, t_q]
        cu_k_list = [0, t_kv]
    else:
        cu_q_list = cu_seqlens_q.cpu().tolist()
        cu_k_list = (cu_seqlens_q if cu_seqlens_k is None else cu_seqlens_k).cpu().tolist()

    outs: list[torch.Tensor] = []
    lses: list[torch.Tensor] = []
    for d in range(len(cu_q_list) - 1):
        qs, qe = cu_q_list[d], cu_q_list[d + 1]
        ks, ke = cu_k_list[d], cu_k_list[d + 1]
        k_len = ke - ks
        tk_doc = topk_indices[qs:qe].to(torch.int64)
        valid = (tk_doc >= 0) & (tk_doc < k_len)
        safe_g = torch.where(valid, ks + tk_doc, torch.zeros_like(tk_doc)).clamp(0, max(t_kv - 1, 0))

        # Gather sparse K_nope, K_pe for this doc: [T_doc, K_top, D]
        k_n_g = c_kv[safe_g]
        k_p_g = k_pe[safe_g]
        scores = (
            torch.einsum("thd,tkd->thk", qn[qs:qe], k_n_g)
            + torch.einsum("thd,tkd->thk", qp[qs:qe], k_p_g)
        ) * float(sm_scale)
        scores = scores.masked_fill(~valid[:, None, :], float("-inf"))

        has_any = valid.any(dim=-1, keepdim=True)  # [T_doc, 1]
        lse_doc = torch.logsumexp(scores, dim=-1)  # [T_doc, H]
        lse_doc = torch.where(has_any, lse_doc, torch.full_like(lse_doc, float("-inf")))

        # Safe softmax: all-(-inf) rows produce 0 weights
        safe_scores = torch.where(has_any[:, :, None], scores, torch.zeros_like(scores))
        probs = torch.softmax(safe_scores, dim=-1)
        probs = torch.where(valid[:, None, :] & has_any[:, :, None], probs, torch.zeros_like(probs))
        out_doc = torch.einsum("thk,tkd->thd", probs, k_n_g)
        outs.append(out_doc)
        lses.append(lse_doc)

    if not outs:
        return (
            torch.empty((0, num_heads, GLM5_MLA_KV_LORA_RANK), device=device, dtype=torch.float32),
            torch.empty((0, num_heads), device=device, dtype=torch.float32),
        )
    return torch.cat(outs, dim=0), torch.cat(lses, dim=0)


# ============================================================================
# Pure-CPU Static Hygiene & Input Validation Contracts (`pytest --contract`)
# ============================================================================


@pytest.mark.contract
@pytest.mark.kernel
def test_glm5_sparse_mla_static_hygiene_and_acyclic_contracts() -> None:
    src = SPARSE_MLA_PATH.read_text(encoding="utf-8")
    lines = src.splitlines()
    assert lines[0] == "# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates"
    assert lines[1] == "# SPDX-License-Identifier: MIT"
    assert "os.environ" not in src, "Decision 0011: no env var switches in sparse_mla.py"
    assert "os.getenv" not in src, "Decision 0011: no env var switches in sparse_mla.py"
    assert "L2::cache_hint" not in src, "Avoid sm_100a ptxas L2::cache_hint hazard"
    assert "inline_asm" not in src, "All inline-PTX helpers must live in kernels/common/cute_ptx_math.py"
    assert "tl.int64" in src
    assert "with torch.cuda.device(" in src

    # Constants contract
    assert GLM5_MLA_NUM_HEADS == 64
    assert GLM5_MLA_KV_LORA_RANK == 512
    assert GLM5_MLA_QK_ROPE_HEAD_DIM == 64
    assert GLM5_MLA_QK_NOPE_HEAD_DIM == 192
    assert GLM5_MLA_V_HEAD_DIM == 256
    assert GLM5_MLA_REGION_SIZE == 512
    assert GLM5_MLA_DEFAULT_TOPK == 2048

    tree = ast.parse(src)
    # Acyclic import boundary
    forbidden_roots = ("gdn", "gemma4", "qwen35", "qwen38", "integrations")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                for bad in forbidden_roots:
                    assert f".{bad}" not in alias.name
        elif isinstance(node, ast.ImportFrom) and node.module:
            for bad in forbidden_roots:
                assert bad not in node.module.split("."), f"Acyclic violation: {node.module}"

    # Bare torch.cuda.set_device is permitted ONLY inside autograd.Function.backward
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name != "backward":
            seg = ast.get_source_segment(src, node) or ""
            assert "torch.cuda.set_device" not in seg, (
                f"Forward/helper {node.name!r} must use `with torch.cuda.device(...)`, not set_device"
            )
    bwd_fns = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "backward"]
    assert len(bwd_fns) >= 2
    for fn in bwd_fns:
        seg = ast.get_source_segment(src, fn) or ""
        assert "torch.cuda.set_device" in seg


@pytest.mark.contract
@pytest.mark.kernel
def test_glm5_sparse_mla_cpu_input_validation() -> None:
    q_nope = torch.randn(4, 64, 512, dtype=torch.bfloat16)
    q_pe = torch.randn(4, 64, 64, dtype=torch.bfloat16)
    kv = torch.randn(4, 576, dtype=torch.bfloat16)
    topk = torch.zeros(4, 16, dtype=torch.int32)
    w_uk = torch.randn(64, 192, 512, dtype=torch.bfloat16)
    w_uv = torch.randn(64, 512, 256, dtype=torch.bfloat16)
    q_192 = torch.randn(4, 64, 192, dtype=torch.bfloat16)

    with pytest.raises(ValueError, match="CUDA"):
        glm5_sparse_mla_forward_contiguous(q_nope, q_pe, kv, topk, sm_scale=0.1)
    with pytest.raises(ValueError, match="CUDA"):
        glm5_mla_absorb_q(q_192, w_uk)
    with pytest.raises(ValueError, match="CUDA"):
        glm5_mla_project_v(q_nope, w_uv)
    with pytest.raises(ValueError, match="CUDA"):
        glm5_mla_write_kv_cache(
            torch.randn(2, 512, dtype=torch.bfloat16),
            torch.randn(2, 64, dtype=torch.bfloat16),
            torch.randn(2, 16, 576, dtype=torch.bfloat16),
            torch.zeros(2, dtype=torch.int64),
        )


# ============================================================================
# 1. Paged Latent KV-Cache Writer Tests
# ============================================================================


@pytest.mark.gpu
@pytest.mark.kernel
@pytest.mark.gate1
@pytest.mark.parametrize("block_size", [7, 16, 64])
def test_glm5_mla_write_kv_cache_shuffled_and_skip_negative(block_size: int) -> None:
    device = _require_cuda()
    g = torch.Generator(device="cpu").manual_seed(42 + block_size)
    t_len = 131
    c_kv = torch.randn((t_len, 512), generator=g).to(torch.bfloat16).to(device)
    k_pe = torch.randn((t_len, 64), generator=g).to(torch.bfloat16).to(device)

    num_blocks = (t_len + block_size - 1) // block_size + 5
    kv_cache = torch.full((num_blocks, block_size, 576), 9.5, device=device, dtype=torch.bfloat16)
    total_slots = num_blocks * block_size
    perm_slots = torch.randperm(total_slots, generator=g, dtype=torch.int64)[:t_len].to(device)
    # Mark every 11th token as -1 sentinel skip
    skip_mask = (torch.arange(t_len, device=device) % 11) == 0
    slots = torch.where(skip_mask, torch.full_like(perm_slots, -1), perm_slots)

    ret = glm5_mla_write_kv_cache(c_kv, k_pe, kv_cache, slots)
    assert ret is None

    # Verify written slots are bit-identical and untouched slots remain poisoned (9.5)
    flat_cache = kv_cache.view(total_slots, 576)
    valid_idx = (~skip_mask).nonzero(as_tuple=False).squeeze(-1)
    valid_slots = slots[valid_idx]
    expected = torch.cat([c_kv[valid_idx], k_pe[valid_idx]], dim=-1)
    assert _diff_bits_bf16(flat_cache[valid_slots], expected) == 0

    untouched = torch.ones(total_slots, dtype=torch.bool, device=device)
    untouched[valid_slots] = False
    assert bool((flat_cache[untouched] == 9.5).all().item())

    # Verify 4D [num_blocks, block_size, 1, 576] and 3D [T, 1, 64] k_pe compatibility
    kv_cache_4d = torch.full((num_blocks, block_size, 1, 576), 9.5, device=device, dtype=torch.bfloat16)
    glm5_mla_write_kv_cache(c_kv, k_pe.unsqueeze(1), kv_cache_4d, slots.to(torch.int32))
    assert _diff_bits_bf16(kv_cache_4d.squeeze(2), kv_cache) == 0


# ============================================================================
# 2. 0-ULP Batched Projections (`glm5_mla_absorb_q`, `glm5_mla_project_v`)
# ============================================================================


@pytest.mark.gpu
@pytest.mark.kernel
@pytest.mark.gate1
@pytest.mark.parametrize("num_heads", [8, 16, 32, 64])
def test_glm5_mla_absorb_q_and_project_v_zero_ulp_and_backward(num_heads: int) -> None:
    device = _require_cuda()
    g = torch.Generator(device="cpu").manual_seed(1000 + num_heads)

    t_big = 513
    q_nope_big = (torch.randn((t_big, num_heads, 192), generator=g) * 0.25).to(torch.bfloat16).to(device)
    w_uk = (torch.randn((num_heads, 192, 512), generator=g) * (192.0**-0.5)).to(torch.bfloat16).to(device)

    attn_big = (torch.randn((t_big, num_heads, 512), generator=g) * 0.25).to(torch.bfloat16).to(device)
    w_uv = (torch.randn((num_heads, 512, 256), generator=g) * (512.0**-0.5)).to(torch.bfloat16).to(device)

    y_q_big = glm5_mla_absorb_q(q_nope_big, w_uk)
    y_v_big = glm5_mla_project_v(attn_big, w_uv)
    assert y_q_big.shape == (t_big, num_heads, 512) and y_q_big.dtype == torch.bfloat16
    assert y_v_big.shape == (t_big, num_heads, 256) and y_v_big.dtype == torch.bfloat16

    # Bit-identical 0-ULP across every BM bucket (T=1, 16, 17, 32, 33, 64, 65, 513)
    for t_sub in (1, 2, 16, 17, 33, 65, 129):
        y_q_sub = glm5_mla_absorb_q(q_nope_big[:t_sub], w_uk)
        y_v_sub = glm5_mla_project_v(attn_big[:t_sub], w_uv)
        assert _diff_bits_bf16(y_q_sub, y_q_big[:t_sub]) == 0, f"absorb_q 0-ULP drift at T={t_sub}"
        assert _diff_bits_bf16(y_v_sub, y_v_big[:t_sub]) == 0, f"project_v 0-ULP drift at T={t_sub}"

    # Gate 2 fidelity vs FP32 reference
    ref_q = torch.einsum("thk,hkn->thn", q_nope_big.float(), w_uk.float())
    ref_v = torch.einsum("thk,hkn->thn", attn_big.float(), w_uv.float())
    assert _cosine_sim(y_q_big, ref_q) > 0.9999
    assert _cosine_sim(y_v_big, ref_v) > 0.9999
    assert float((y_q_big.float() - ref_q).abs().mean().item()) < 2e-3
    assert float((y_v_big.float() - ref_v).abs().mean().item()) < 2e-3

    # Exact autograd backward for both inputs (q_nope/w_uk and attn_out/w_uv)
    t_bwd = 65
    for fn, x_base, w_base in (
        (glm5_mla_absorb_q, q_nope_big[:t_bwd], w_uk),
        (glm5_mla_project_v, attn_big[:t_bwd], w_uv),
    ):
        x = x_base.detach().clone().requires_grad_(True)
        w = w_base.detach().clone().requires_grad_(True)
        out = fn(x, w)
        dy = (torch.randn(out.shape, generator=g) * 0.5).to(torch.bfloat16).to(device)
        out.backward(dy)

        x_ref = x_base.detach().float().requires_grad_(True)
        w_ref = w_base.detach().float().requires_grad_(True)
        out_ref = torch.einsum("thk,hkn->thn", x_ref, w_ref)
        out_ref.backward(dy.float())

        assert x.grad is not None and torch.isfinite(x.grad).all()
        assert w.grad is not None and torch.isfinite(w.grad).all()
        assert _cosine_sim(x.grad, x_ref.grad) > 0.9995
        assert _cosine_sim(w.grad, w_ref.grad) > 0.9995

        # Non-contiguous strided dy[:, :, ::2] backward parity (poisoned odd columns).
        dy_wide = torch.full(
            (out.shape[0], out.shape[1], out.shape[2] * 2),
            float("nan"),
            dtype=torch.bfloat16,
            device=device,
        )
        dy_strided = dy_wide[:, :, ::2]
        dy_strided.copy_(dy)
        assert not dy_strided.is_contiguous()
        x_nc = x_base.detach().clone().requires_grad_(True)
        w_nc = w_base.detach().clone().requires_grad_(True)
        fn(x_nc, w_nc).backward(dy_strided)
        assert x_nc.grad is not None and torch.isfinite(x_nc.grad).all()
        assert w_nc.grad is not None and torch.isfinite(w_nc.grad).all()
        assert _diff_bits_bf16(x_nc.grad, x.grad) == 0
        assert _diff_bits_bf16(w_nc.grad, w.grad) == 0


# ============================================================================
# 3. Gate 1 & Gate 2: Absorbed Sparse MLA Forward (`P == D == F`, `diff_bits == 0`)
# ============================================================================


@pytest.mark.gpu
@pytest.mark.kernel
@pytest.mark.gate1
@pytest.mark.parametrize("seq_len", [1, 17, 65, 513, 2049])
@pytest.mark.parametrize("k_top", [17, 65, 513, 2048])
def test_gate1_sparse_mla_pdf_zero_ulp_lengths_and_topk(seq_len: int, k_top: int) -> None:
    device = _require_cuda()
    sm_scale = 1.0 / math.sqrt(GLM5_MLA_QK_NOPE_HEAD_DIM + GLM5_MLA_QK_ROPE_HEAD_DIM)
    q_nope, q_pe, kv_latent, topk = _make_sparse_mla_inputs(
        seq_len,
        seq_len,
        k_top,
        device=device,
        seed=200 + seq_len + k_top,
        causal=True,
        sentinel_prob=0.05 if seq_len >= 17 else 0.0,
    )

    # P / F contiguous single-doc
    out_p, lse_p = glm5_sparse_mla_forward_contiguous(
        q_nope, q_pe, kv_latent, topk, sm_scale, return_lse=True
    )
    assert out_p.shape == (seq_len, GLM5_MLA_NUM_HEADS, GLM5_MLA_KV_LORA_RANK)
    assert out_p.dtype == torch.bfloat16
    assert lse_p.shape == (seq_len, GLM5_MLA_NUM_HEADS) and lse_p.dtype == torch.float32

    # F with explicit single-doc cu_seqlens
    cu = torch.tensor([0, seq_len], device=device, dtype=torch.int32)
    out_f, lse_f = glm5_sparse_mla_forward_contiguous(
        q_nope, q_pe, kv_latent, topk, sm_scale, cu_seqlens_q=cu, cu_seqlens_k=cu, return_lse=True
    )
    assert _diff_bits_bf16(out_p, out_f) == 0
    assert _diff_bits_f32(lse_p, lse_f) == 0

    # D paged (shuffled blocks, including non-power-of-two block_size=7 on <= 513)
    block_sizes = (16, 64, 7) if seq_len <= 513 else (16,)
    for bs in block_sizes:
        kv_cache, bt, seq_lens = _build_shuffled_paged_mla_cache([kv_latent], block_size=bs, seed=seq_len + bs)
        out_d, lse_d = glm5_sparse_mla_forward_paged(
            q_nope, q_pe, kv_cache, bt, seq_lens, topk, sm_scale, return_lse=True
        )
        assert _diff_bits_bf16(out_p, out_d) == 0, f"P vs D out drift T={seq_len}, K={k_top}, bs={bs}"
        assert _diff_bits_f32(lse_p, lse_d) == 0, f"P vs D lse drift T={seq_len}, K={k_top}, bs={bs}"

        # Single-token decode D (B=1, T=1) vs full prefill P (exercises explicit Split-KV vs Virtual-Split!)
        for probe_idx in (0, seq_len // 2, seq_len - 1):
            out_tok, lse_tok = glm5_sparse_mla_forward_paged(
                q_nope[probe_idx : probe_idx + 1],
                q_pe[probe_idx : probe_idx + 1],
                kv_cache,
                bt,
                seq_lens,
                topk[probe_idx : probe_idx + 1],
                sm_scale,
                return_lse=True,
            )
            assert _diff_bits_bf16(out_tok[0], out_p[probe_idx]) == 0, (
                f"Split-KV D(T=1) vs P(T={seq_len}) out drift at pos={probe_idx}, K={k_top}"
            )
            assert _diff_bits_f32(lse_tok[0], lse_p[probe_idx]) == 0, (
                f"Split-KV D(T=1) vs P(T={seq_len}) lse drift at pos={probe_idx}, K={k_top}"
            )


@pytest.mark.gpu
@pytest.mark.kernel
@pytest.mark.gate1
@pytest.mark.parametrize("k_top", [513, 2049, 4097])
def test_gate1_sparse_mla_plus1_topk_and_chunked_splits(k_top: int) -> None:
    device = _require_cuda()
    seq_len = 513
    kv_len = max(seq_len, k_top + 17)
    sm_scale = 1.0 / math.sqrt(256.0)
    q_nope, q_pe, kv_latent, topk = _make_sparse_mla_inputs(
        seq_len, kv_len, k_top, device=device, seed=300 + k_top, causal=False, sentinel_prob=0.1
    )

    out_full, lse_full = glm5_sparse_mla_forward_contiguous(
        q_nope, q_pe, kv_latent, topk, sm_scale, return_lse=True
    )
    kv_cache, bt, seq_lens = _build_shuffled_paged_mla_cache([kv_latent], block_size=16, seed=k_top)

    # Arbitrary non-128-aligned chunked splits
    bounds = [0, 1, 17, 65, 193, 513]
    for s, e in zip(bounds[:-1], bounds[1:]):
        out_c, lse_c = glm5_sparse_mla_forward_paged(
            q_nope[s:e], q_pe[s:e], kv_cache, bt, seq_lens, topk[s:e], sm_scale, return_lse=True
        )
        assert _diff_bits_bf16(out_c, out_full[s:e]) == 0
        assert _diff_bits_f32(lse_c, lse_full[s:e]) == 0


@pytest.mark.gpu
@pytest.mark.kernel
@pytest.mark.gate1
def test_gate1_sparse_mla_b1_vs_b4_vs_packed_varlen_and_query_start_loc() -> None:
    device = _require_cuda()
    sm_scale = 1.0 / math.sqrt(256.0)
    k_top = 2048
    doc_specs = [(1, 17), (17, 65), (65, 513), (33, 2049)]

    qn_list, qp_list, kv_list, tk_list = [], [], [], []
    ref_outs, ref_lses = [], []
    for i, (tq, tkv) in enumerate(doc_specs):
        qn, qp, kv, tk = _make_sparse_mla_inputs(
            tq, tkv, k_top, device=device, seed=500 + i, causal=True, sentinel_prob=0.05
        )
        qn_list.append(qn)
        qp_list.append(qp)
        kv_list.append(kv)
        tk_list.append(tk)
        o_single, l_single = glm5_sparse_mla_forward_contiguous(qn, qp, kv, tk, sm_scale, return_lse=True)
        ref_outs.append(o_single)
        ref_lses.append(l_single)

    # 1. Packed varlen contiguous F across all 4 docs
    cu_q = torch.tensor([0, 1, 18, 83, 116], device=device, dtype=torch.int32)
    cu_k = torch.tensor([0, 17, 82, 595, 2644], device=device, dtype=torch.int32)
    qn_pack = torch.cat(qn_list, dim=0)
    qp_pack = torch.cat(qp_list, dim=0)
    kv_pack = torch.cat(kv_list, dim=0)
    tk_pack = torch.cat(tk_list, dim=0)
    out_pack, lse_pack = glm5_sparse_mla_forward_contiguous(
        qn_pack, qp_pack, kv_pack, tk_pack, sm_scale, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k, return_lse=True
    )
    assert _diff_bits_bf16(out_pack, torch.cat(ref_outs, dim=0)) == 0
    assert _diff_bits_f32(lse_pack, torch.cat(ref_lses, dim=0)) == 0

    # 2. Paged multi-request with query_start_loc (shuffled blocks across B=4 requests)
    kv_cache, bt, seq_lens = _build_shuffled_paged_mla_cache(kv_list, block_size=16, seed=777)
    out_qsl, lse_qsl = glm5_sparse_mla_forward_paged(
        qn_pack,
        qp_pack,
        kv_cache,
        bt,
        seq_lens,
        tk_pack,
        sm_scale,
        query_start_loc=cu_q,
        return_lse=True,
    )
    assert _diff_bits_bf16(out_qsl, out_pack) == 0
    assert _diff_bits_f32(lse_qsl, lse_pack) == 0

    # 3. Batched B=4 decode (T == B == 4, last token of each request, query_start_loc=None)
    qn_b4 = torch.cat([x[-1:] for x in qn_list], dim=0)
    qp_b4 = torch.cat([x[-1:] for x in qp_list], dim=0)
    tk_b4 = torch.cat([x[-1:] for x in tk_list], dim=0)
    out_b4, lse_b4 = glm5_sparse_mla_forward_paged(
        qn_b4, qp_b4, kv_cache, bt, seq_lens, tk_b4, sm_scale, return_lse=True
    )
    ref_b4_out = torch.cat([o[-1:] for o in ref_outs], dim=0)
    ref_b4_lse = torch.cat([l[-1:] for l in ref_lses], dim=0)
    assert _diff_bits_bf16(out_b4, ref_b4_out) == 0
    assert _diff_bits_f32(lse_b4, ref_b4_lse) == 0


@pytest.mark.gpu
@pytest.mark.kernel
@pytest.mark.gate1
@pytest.mark.parametrize("num_heads", [8, 16, 32, 64])
def test_gate1_sparse_mla_all_minus_one_and_empty_middle_regions(num_heads: int) -> None:
    device = _require_cuda()
    sm_scale = 1.0 / math.sqrt(256.0)
    t_q = 70  # > 64 to exercise Virtual-Split, compared against T=1 Split-KV
    t_kv = 1600
    k_top = 2048
    q_nope, q_pe, kv_latent, topk = _make_sparse_mla_inputs(
        t_q, t_kv, k_top, num_heads=num_heads, device=device, seed=888 + num_heads, causal=False
    )

    # Row 0: ALL -1 sentinels -> must output exact zeros and lse = -inf (zero NaNs!)
    topk[0, :] = -1
    # Row 1: region 0 valid, region 1 all -1, region 2 valid, region 3 all -1
    topk[1, 512:1024] = -1
    topk[1, 1536:2048] = -1
    # Row 2: regions 0 & 1 all -1, only 1 valid slot in region 3!
    topk[2, :] = -1
    topk[2, 1777] = 42

    out_c, lse_c = glm5_sparse_mla_forward_contiguous(
        q_nope, q_pe, kv_latent, topk, sm_scale, return_lse=True
    )
    assert torch.isfinite(out_c).all()
    assert bool((out_c[0] == 0).all().item())
    assert bool((lse_c[0] == float("-inf")).all().item())
    assert torch.isfinite(lse_c[1:]).all()

    kv_cache, bt, seq_lens = _build_shuffled_paged_mla_cache([kv_latent], block_size=16, seed=901)
    for idx in (0, 1, 2, 69):
        out_p, lse_p = glm5_sparse_mla_forward_paged(
            q_nope[idx : idx + 1],
            q_pe[idx : idx + 1],
            kv_cache,
            bt,
            seq_lens,
            topk[idx : idx + 1],
            sm_scale,
            return_lse=True,
        )
        assert _diff_bits_bf16(out_p[0], out_c[idx]) == 0
        assert _diff_bits_f32(lse_p[0], lse_c[idx]) == 0


@pytest.mark.gpu
@pytest.mark.kernel
@pytest.mark.gate2
def test_gate2_sparse_mla_fidelity_vs_fp32_reference_and_negative_control() -> None:
    device = _require_cuda()
    sm_scale = 1.0 / math.sqrt(256.0)
    t_q, t_kv, k_top = 73, 1200, 1025
    q_nope, q_pe, kv_latent, topk = _make_sparse_mla_inputs(
        t_q, t_kv, k_top, device=device, seed=1111, causal=False, sentinel_prob=0.1
    )
    topk[0, :] = -1  # all-sentinel row

    out, lse = glm5_sparse_mla_forward_contiguous(
        q_nope, q_pe, kv_latent, topk, sm_scale, return_lse=True
    )
    ref_out, ref_lse = _fp32_sparse_mla_ref(q_nope, q_pe, kv_latent, topk, sm_scale)

    assert bool((out[0] == 0).all().item()) and bool((ref_out[0] == 0).all().item())
    assert bool((lse[0] == float("-inf")).all().item()) and bool((ref_lse[0] == float("-inf")).all().item())

    mean_abs = float((out[1:].float() - ref_out[1:]).abs().mean().item())
    cos = _cosine_sim(out[1:], ref_out[1:])
    lse_max = float((lse[1:] - ref_lse[1:]).abs().max().item())
    assert mean_abs < 2e-3, f"Gate 2 mean_abs too large: {mean_abs}"
    assert cos > 0.9998, f"Gate 2 cosine too low: {cos}"
    assert lse_max < 2e-2, f"Gate 2 LSE max diff too large: {lse_max}"

    # Negative control: corrupting topk indices must visibly degrade cosine & error
    topk_bad = torch.where(topk >= 0, (topk + 17) % t_kv, topk)
    out_bad = glm5_sparse_mla_forward_contiguous(q_nope, q_pe, kv_latent, topk_bad, sm_scale)
    mean_abs_bad = float((out_bad[1:].float() - ref_out[1:]).abs().mean().item())
    cos_bad = _cosine_sim(out_bad[1:], ref_out[1:])
    assert mean_abs_bad > mean_abs * 10.0 and cos_bad < 0.90, (
        f"Negative control did not diverge: mean_abs_bad={mean_abs_bad} vs {mean_abs}, cos_bad={cos_bad}"
    )


# ============================================================================
# 4. Autograd Backward (`glm5_sparse_mla_autograd` & Triton Fallback)
# ============================================================================


@pytest.mark.gpu
@pytest.mark.kernel
@pytest.mark.gate2
@pytest.mark.parametrize("k_top", [17, 64, 513])
def test_glm5_sparse_mla_autograd_single_doc_and_triton_fallback(k_top: int) -> None:
    device = _require_cuda()
    sm_scale = 1.0 / math.sqrt(256.0)
    t_q, t_kv = 33, 600
    qn_base, qp_base, kv_base, topk = _make_sparse_mla_inputs(
        t_q, t_kv, k_top, device=device, seed=1300 + k_top, causal=False, sentinel_prob=0.1
    )
    topk[0, :] = -1  # all-sentinel row must produce exact zero grad without NaNs

    g = torch.Generator(device="cpu").manual_seed(1400 + k_top)
    dout = (torch.randn((t_q, GLM5_MLA_NUM_HEADS, GLM5_MLA_KV_LORA_RANK), generator=g) * 0.5).to(
        torch.bfloat16
    ).to(device)

    # 1. Autograd path (0-ULP forward + primary backward)
    qn = qn_base.detach().clone().requires_grad_(True)
    qp = qp_base.detach().clone().requires_grad_(True)
    kv = kv_base.detach().clone().requires_grad_(True)
    out = glm5_sparse_mla_autograd(qn, qp, kv, topk, sm_scale)
    out_fwd, lse_fwd = glm5_sparse_mla_forward_contiguous(
        qn_base, qp_base, kv_base, topk, sm_scale, return_lse=True
    )
    assert _diff_bits_bf16(out.detach(), out_fwd) == 0, "autograd forward must be 0-ULP identical"
    out.backward(dout)

    # 2. Exact FP32 autograd reference
    qn_r = qn_base.detach().float().requires_grad_(True)
    qp_r = qp_base.detach().float().requires_grad_(True)
    kv_r = kv_base.detach().float().requires_grad_(True)
    out_r, _ = _fp32_sparse_mla_ref(qn_r, qp_r, kv_r, topk, sm_scale)
    out_r.backward(dout.float())

    for name, got, ref in (
        ("dq_nope", qn.grad, qn_r.grad),
        ("dq_pe", qp.grad, qp_r.grad),
        ("dkv_latent", kv.grad, kv_r.grad),
    ):
        assert got is not None and torch.isfinite(got).all(), f"{name} non-finite"
        assert _cosine_sim(got, ref) > 0.998, f"{name} cosine too low: {_cosine_sim(got, ref)}"
        assert float((got.float() - ref).abs().mean().item()) < 5e-3
    assert bool((qn.grad[0] == 0).all().item())
    assert bool((qp.grad[0] == 0).all().item())

    # Strided non-contiguous dout[:, :, ::2] backward parity (poisoned odd columns).
    dout_wide = torch.full(
        (t_q, GLM5_MLA_NUM_HEADS, GLM5_MLA_KV_LORA_RANK * 2),
        float("nan"),
        dtype=torch.bfloat16,
        device=device,
    )
    dout_strided = dout_wide[:, :, ::2]
    dout_strided.copy_(dout)
    assert not dout_strided.is_contiguous()
    qn_nc = qn_base.detach().clone().requires_grad_(True)
    qp_nc = qp_base.detach().clone().requires_grad_(True)
    kv_nc = kv_base.detach().clone().requires_grad_(True)
    glm5_sparse_mla_autograd(qn_nc, qp_nc, kv_nc, topk, sm_scale).backward(dout_strided)
    for name, got_nc, got_c, ref in (
        ("dq_nope_strided", qn_nc.grad, qn.grad, qn_r.grad),
        ("dq_pe_strided", qp_nc.grad, qp.grad, qp_r.grad),
        ("dkv_latent_strided", kv_nc.grad, kv.grad, kv_r.grad),
    ):
        assert got_nc is not None and torch.isfinite(got_nc).all(), f"{name} non-finite"
        assert _cosine_sim(got_nc, ref) > 0.998
        assert _cosine_sim(got_nc, got_c) > 0.99999

    # 3. Direct verification of Triton sparse backward fallback
    global_topk = _resolve_global_topk(topk, t_kv, None, None)
    dqn_t, dqp_t, dkv_t = _triton_sparse_mla_backward(
        qn_base,
        qp_base,
        kv_base,
        out_fwd,
        dout,
        lse_fwd,
        global_topk,
        sm_scale,
        need_dq_nope=True,
        need_dq_pe=True,
        need_dkv=True,
    )
    for name, got, ref in (
        ("triton_dq_nope", dqn_t, qn_r.grad),
        ("triton_dq_pe", dqp_t, qp_r.grad),
        ("triton_dkv_latent", dkv_t, kv_r.grad),
    ):
        assert got is not None and torch.isfinite(got).all(), f"{name} non-finite"
        assert _cosine_sim(got, ref) > 0.998, f"{name} cosine too low: {_cosine_sim(got, ref)}"


@pytest.mark.gpu
@pytest.mark.kernel
@pytest.mark.gate2
def test_glm5_sparse_mla_autograd_packed_varlen() -> None:
    device = _require_cuda()
    sm_scale = 1.0 / math.sqrt(256.0)
    k_top = 128
    docs = [(11, 29), (17, 150), (9, 80)]
    qn_l, qp_l, kv_l, tk_l = [], [], [], []
    for i, (tq, tkv) in enumerate(docs):
        qn, qp, kv, tk = _make_sparse_mla_inputs(
            tq, tkv, k_top, device=device, seed=1700 + i, causal=True, sentinel_prob=0.1
        )
        qn_l.append(qn)
        qp_l.append(qp)
        kv_l.append(kv)
        tk_l.append(tk)

    cu_q = torch.tensor([0, 11, 28, 37], device=device, dtype=torch.int32)
    cu_k = torch.tensor([0, 29, 179, 259], device=device, dtype=torch.int32)
    qn_base = torch.cat(qn_l, dim=0)
    qp_base = torch.cat(qp_l, dim=0)
    kv_base = torch.cat(kv_l, dim=0)
    tk_base = torch.cat(tk_l, dim=0)

    g = torch.Generator(device="cpu").manual_seed(1799)
    dout = (torch.randn(qn_base.shape, generator=g) * 0.5).to(torch.bfloat16).to(device)

    qn = qn_base.detach().clone().requires_grad_(True)
    qp = qp_base.detach().clone().requires_grad_(True)
    kv = kv_base.detach().clone().requires_grad_(True)
    out = glm5_sparse_mla_autograd(qn, qp, kv, tk_base, sm_scale, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k)
    out.backward(dout)

    qn_r = qn_base.detach().float().requires_grad_(True)
    qp_r = qp_base.detach().float().requires_grad_(True)
    kv_r = kv_base.detach().float().requires_grad_(True)
    out_r, _ = _fp32_sparse_mla_ref(qn_r, qp_r, kv_r, tk_base, sm_scale, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k)
    out_r.backward(dout.float())

    for name, got, ref in (
        ("varlen_dq_nope", qn.grad, qn_r.grad),
        ("varlen_dq_pe", qp.grad, qp_r.grad),
        ("varlen_dkv", kv.grad, kv_r.grad),
    ):
        assert got is not None and torch.isfinite(got).all()
        assert _cosine_sim(got, ref) >= 0.997, f"{name} cosine too low: {_cosine_sim(got, ref)}"
        assert _rel_l2(got, ref) <= 0.08, f"{name} rel_l2 too high: {_rel_l2(got, ref)}"


@pytest.mark.gpu
@pytest.mark.kernel
@pytest.mark.gate2
@pytest.mark.parametrize("num_heads", [8, 16, 32, 64])
def test_glm5_sparse_mla_autograd_head_counts_partial_grads_and_3d_kv(num_heads: int) -> None:
    """Verify SM100 CuTe backward across H<=64, +1 lengths, 3D KV, empty docs & grad masks."""
    device = _require_cuda()
    sm_scale = 1.0 / math.sqrt(576.0)
    t_q, t_kv, k_top = 129, 257, 65
    qn_base, qp_base, kv_base, tk_base = _make_sparse_mla_inputs(
        t_q, t_kv, k_top, num_heads=num_heads, device=device, seed=2100 + num_heads, causal=False, sentinel_prob=0.1
    )
    # Include empty doc boundaries + all-sentinel row + OOB sentinel values.
    cu_q = torch.tensor([0, 0, 64, 64, 129], device=device, dtype=torch.int32)
    cu_k = torch.tensor([0, 0, 128, 128, 257], device=device, dtype=torch.int32)
    tk_base = tk_base.clone()
    tk_base[:64] = torch.clamp(tk_base[:64], max=127)
    tk_base[64:] = torch.clamp(tk_base[64:], max=128)
    tk_base[0, :] = -1
    tk_base[64, 0] = 99999  # OOB local index must be safely masked

    g = torch.Generator(device="cpu").manual_seed(2200 + num_heads)
    dout = (torch.randn(qn_base.shape, generator=g) * 0.4).to(torch.bfloat16).to(device)

    qn_r = qn_base.detach().float().requires_grad_(True)
    qp_r = qp_base.detach().float().requires_grad_(True)
    kv_r = kv_base.detach().float().requires_grad_(True)
    out_r, _ = _fp32_sparse_mla_ref(
        qn_r, qp_r, kv_r, tk_base, sm_scale, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k
    )
    out_r.backward(dout.float())

    # Full grads with 3D kv_latent [T_kv, 1, 576].
    qn = qn_base.detach().clone().requires_grad_(True)
    qp = qp_base.detach().clone().requires_grad_(True)
    kv3 = kv_base.detach().clone().unsqueeze(1).requires_grad_(True)
    out = glm5_sparse_mla_autograd(
        qn, qp, kv3, tk_base, sm_scale, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k
    )
    out.backward(dout)
    assert kv3.grad is not None and kv3.grad.shape == kv3.shape
    # Clamping indices to doc bounds intentionally piles ~35 duplicates onto the boundary token
    # (coherent FP8 dP noise across duplicates), so allow rel_l2 <= 0.09 while keeping cos >= 0.995.
    for name, got, ref in (
        ("dq_nope", qn.grad, qn_r.grad),
        ("dq_pe", qp.grad, qp_r.grad),
        ("dkv_3d", kv3.grad.squeeze(1), kv_r.grad),
    ):
        assert got is not None and torch.isfinite(got).all(), f"{name} non-finite"
        assert _cosine_sim(got, ref) >= 0.995, f"{name} H={num_heads} cos={_cosine_sim(got, ref)}"
        assert _rel_l2(got, ref) <= 0.09, f"{name} H={num_heads} rel_l2={_rel_l2(got, ref)}"
    assert bool((qn.grad[0] == 0).all().item())
    assert bool((qp.grad[0] == 0).all().item())

    # Partial requires_grad masks (only run full matrix on H=64 to keep runtime fast).
    if num_heads == 64:
        for req_qn, req_qp, req_kv in ((True, False, False), (False, True, False), (False, False, True)):
            qn_p = qn_base.detach().clone().requires_grad_(req_qn)
            qp_p = qp_base.detach().clone().requires_grad_(req_qp)
            kv_p = kv_base.detach().clone().requires_grad_(req_kv)
            out_p = glm5_sparse_mla_autograd(
                qn_p, qp_p, kv_p, tk_base, sm_scale, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k
            )
            out_p.backward(dout)
            for flag, got, ref, nm in (
                (req_qn, qn_p.grad, qn_r.grad, "partial_dqn"),
                (req_qp, qp_p.grad, qp_r.grad, "partial_dqp"),
                (req_kv, kv_p.grad, kv_r.grad, "partial_dkv"),
            ):
                if flag:
                    assert got is not None and torch.isfinite(got).all()
                    assert _cosine_sim(got, ref) >= 0.995, f"{nm} cos={_cosine_sim(got, ref)}"
                    assert _rel_l2(got, ref) <= 0.09, f"{nm} rel_l2={_rel_l2(got, ref)}"
                else:
                    assert got is None, f"{nm} should be None when requires_grad=False"


@pytest.mark.gpu
@pytest.mark.kernel
@pytest.mark.gate2
def test_glm5_sparse_mla_autograd_32k_fidelity_and_euler_identity() -> None:
    """Verify 32K (T=32768, H=64, K_top=2048) backward finiteness, 0-ULP fwd, dQ spot-check & Euler dKV identity."""
    device = _require_cuda()
    sm_scale = 1.0 / math.sqrt(576.0)
    t_q, k_top, num_heads = 32768, 2048, GLM5_MLA_NUM_HEADS
    g = torch.Generator(device=device).manual_seed(32001)
    qn = (torch.randn((t_q, num_heads, GLM5_MLA_KV_LORA_RANK), generator=g, device=device, dtype=torch.bfloat16) * 0.1).requires_grad_(True)
    qp = (torch.randn((t_q, num_heads, GLM5_MLA_QK_ROPE_HEAD_DIM), generator=g, device=device, dtype=torch.bfloat16) * 0.1).requires_grad_(True)
    kv = (torch.randn((t_q, GLM5_MLA_KV_LORA_RANK + GLM5_MLA_QK_ROPE_HEAD_DIM), generator=g, device=device, dtype=torch.bfloat16) * 0.1).requires_grad_(True)
    dout = torch.randn((t_q, num_heads, GLM5_MLA_KV_LORA_RANK), generator=g, device=device, dtype=torch.bfloat16) * 0.1

    # Realistic causal top-k: first 64 sink tokens + local 512 window + scattered prefix; early rows padded with -1.
    pos = torch.arange(t_q, device=device, dtype=torch.int32).unsqueeze(1)
    slots = torch.arange(k_top, device=device, dtype=torch.int32).unsqueeze(0)
    rand_idx = torch.randint(0, t_q, (t_q, k_top), generator=g, device=device, dtype=torch.int32)
    rand_causal = torch.remainder(rand_idx, pos + 1)
    topk = torch.where(slots < 64, slots, torch.where(slots < 576, pos - (slots - 64), rand_causal))
    topk = torch.where((topk >= 0) & (topk <= pos), topk, torch.full_like(topk, -1))
    topk[0, :] = -1  # all-sentinel query row at 32K scale

    out_fwd = glm5_sparse_mla_forward_contiguous(qn.detach(), qp.detach(), kv.detach(), topk, sm_scale)
    out = glm5_sparse_mla_autograd(qn, qp, kv, topk, sm_scale)
    assert _diff_bits_bf16(out.detach(), out_fwd) == 0, "32K autograd forward must stay 0-ULP"
    out.backward(dout)

    assert qn.grad is not None and qp.grad is not None and kv.grad is not None
    assert torch.isfinite(qn.grad).all() and torch.isfinite(qp.grad).all() and torch.isfinite(kv.grad).all()
    assert bool((qn.grad[0] == 0).all().item()) and bool((qp.grad[0] == 0).all().item())

    # Exact FP32 reference spot-check on sampled 32K rows (short causal prefix, mid, tail).
    sample_rows = [1, 17, 513, 4097, 16384, 32767]
    for r in sample_rows:
        qn_s = qn.detach()[r : r + 1].float().requires_grad_(True)
        qp_s = qp.detach()[r : r + 1].float().requires_grad_(True)
        kv_s = kv.detach().float()
        tk_s = topk[r : r + 1]
        out_s, _ = _fp32_sparse_mla_ref(qn_s, qp_s, kv_s, tk_s, sm_scale)
        out_s.backward(dout[r : r + 1].float())
        assert _cosine_sim(qn.grad[r : r + 1], qn_s.grad) >= 0.997
        assert _rel_l2(qn.grad[r : r + 1], qn_s.grad) <= 0.08
        assert _cosine_sim(qp.grad[r : r + 1], qp_s.grad) >= 0.997
        assert _rel_l2(qp.grad[r : r + 1], qp_s.grad) <= 0.08

    # Global Euler conservation identities verifying ALL 32,768 rows of dKV jointly:
    #   <dKV_pe, KV_pe> == <dQ_pe, Q_pe>
    #   <dKV_nope, KV_nope> == <dQ_nope, Q_nope> + <dO, O>
    # 1) On random zero-mean dout (where <dO, O> cancels ~1e4x vs ||dKV||*||KV||), verify
    #    norm-normalized residual is < 1e-3.
    lhs_pe = float((kv.grad[:, 512:].float() * kv.detach()[:, 512:].float()).sum().item())
    rhs_pe = float((qp.grad.float() * qp.detach().float()).sum().item())
    norm_pe = float((kv.grad[:, 512:].float().norm() * kv.detach()[:, 512:].float().norm()).item())
    assert abs(lhs_pe - rhs_pe) / (norm_pe + 1e-6) < 1e-3, (
        f"32K random-dout dKV_pe Euler mismatch: {lhs_pe} vs {rhs_pe} (norm={norm_pe})"
    )

    lhs_nope = float((kv.grad[:, :512].float() * kv.detach()[:, :512].float()).sum().item())
    rhs_nope = float(
        (qn.grad.float() * qn.detach().float()).sum().item()
        + (dout.float() * out.detach().float()).sum().item()
    )
    norm_nope = float((kv.grad[:, :512].float().norm() * kv.detach()[:, :512].float().norm()).item())
    assert abs(lhs_nope - rhs_nope) / (norm_nope + 1e-6) < 1e-3, (
        f"32K random-dout dKV_nope Euler mismatch: {lhs_nope} vs {rhs_nope} (norm={norm_nope})"
    )

    # 2) On non-cancelling dout = out.detach() (<dO, O> = ||O||^2), verify tight < 2% relative Euler conservation.
    qn2 = qn.detach().clone().requires_grad_(True)
    qp2 = qp.detach().clone().requires_grad_(True)
    kv2 = kv.detach().clone().requires_grad_(True)
    out2 = glm5_sparse_mla_autograd(qn2, qp2, kv2, topk, sm_scale)
    dout_corr = out2.detach().clone()
    out2.backward(dout_corr)
    lhs_pe2 = float((kv2.grad[:, 512:].float() * kv2.detach()[:, 512:].float()).sum().item())
    rhs_pe2 = float((qp2.grad.float() * qp2.detach().float()).sum().item())
    assert abs(lhs_pe2 - rhs_pe2) / (abs(rhs_pe2) + 1e-6) < 0.02, (
        f"32K correlated dKV_pe Euler mismatch: {lhs_pe2} vs {rhs_pe2}"
    )
    lhs_nope2 = float((kv2.grad[:, :512].float() * kv2.detach()[:, :512].float()).sum().item())
    rhs_nope2 = float(
        (qn2.grad.float() * qn2.detach().float()).sum().item()
        + (dout_corr.float() * out2.detach().float()).sum().item()
    )
    assert abs(lhs_nope2 - rhs_nope2) / (abs(rhs_nope2) + 1e-6) < 0.02, (
        f"32K correlated dKV_nope Euler mismatch: {lhs_nope2} vs {rhs_nope2}"
    )


@pytest.mark.gpu
@pytest.mark.kernel
@pytest.mark.gate2
def test_glm5_sparse_mla_autograd_fp8_spike_lazy_rescale_and_strided_kv() -> None:
    """Exercise lazy online tDQ rescale (20x late-tile spike) and non-contiguous KV stride(0)."""
    device = _require_cuda()
    sm_scale = 1.0 / math.sqrt(256.0)
    t_q, t_kv, k_top = 33, 257, 193  # +1 lengths across 4 tiles (64, 64, 64, 1)
    qn_base, qp_base, kv_base, tk_base = _make_sparse_mla_inputs(
        t_q, t_kv, k_top, device=device, seed=4242, causal=False, sentinel_prob=0.05
    )
    # Force a 30x jump from tile 0 (rows 0..127) to tiles 1..3 (rows 128..256) so tile 1
    # exceeds the 7x headroom (448/64) on every head and triggers lazy tDQ rescaling (any_cta_grow).
    kv_spiked = kv_base.clone()
    kv_spiked[:128, :] *= 0.05
    kv_spiked[128:, :] *= 1.5
    # Place kv_spiked inside a padded [T_kv, 640] tensor so stride(0) == 640 != 576.
    kv_padded = torch.full((t_kv, 640), 7.5, device=device, dtype=torch.bfloat16)
    kv_padded[:, :576] = kv_spiked
    kv_strided = kv_padded[:, :576]
    assert kv_strided.stride(0) == 640 and kv_strided.stride(1) == 1

    # Construct distinct non-duplicate topk with small rows in tile 0 and spiked rows in tiles 1..3.
    g = torch.Generator(device="cpu").manual_seed(4243)
    tk = torch.empty((t_q, k_top), dtype=torch.int32)
    for t in range(t_q):
        small_idx = torch.randperm(128, generator=g)[:64].sort().values
        large_idx = (torch.randperm(129, generator=g)[: k_top - 64] + 128).sort().values
        tk[t, :64] = small_idx.to(torch.int32)
        tk[t, 64:] = large_idx.to(torch.int32)
    tk = tk.to(device)
    dout = (torch.randn(qn_base.shape, generator=g) * 0.4).to(torch.bfloat16).to(device)

    qn = qn_base.detach().clone().requires_grad_(True)
    qp = qp_base.detach().clone().requires_grad_(True)
    kv = kv_strided.detach().requires_grad_(True)
    out_fwd = glm5_sparse_mla_forward_contiguous(qn.detach(), qp.detach(), kv_spiked, tk, sm_scale)
    out = glm5_sparse_mla_autograd(qn, qp, kv, tk, sm_scale)
    assert _diff_bits_bf16(out.detach(), out_fwd) == 0
    out.backward(dout)

    qn_r = qn_base.detach().float().requires_grad_(True)
    qp_r = qp_base.detach().float().requires_grad_(True)
    kv_r = kv_spiked.detach().float().requires_grad_(True)
    out_r, _ = _fp32_sparse_mla_ref(qn_r, qp_r, kv_r, tk, sm_scale)
    out_r.backward(dout.float())

    for name, got, ref in (
        ("spike_dq_nope", qn.grad, qn_r.grad),
        ("spike_dq_pe", qp.grad, qp_r.grad),
        ("spike_dkv", kv.grad, kv_r.grad),
    ):
        assert got is not None and torch.isfinite(got).all(), f"{name} non-finite"
        assert _cosine_sim(got, ref) >= 0.995, f"{name} cos={_cosine_sim(got, ref)}"
        assert _rel_l2(got, ref) <= 0.08, f"{name} rel_l2={_rel_l2(got, ref)}"


# ============================================================================
# 5. CUDA Graph Capture & Changed-Input Replay Exactness (`diff_bits == 0`)
# ============================================================================


@pytest.mark.gpu
@pytest.mark.kernel
@pytest.mark.gate1
def test_glm5_sparse_mla_cuda_graph_capture_and_changed_input_replay() -> None:
    device = _require_cuda()
    sm_scale = 1.0 / math.sqrt(256.0)
    batch_size = 4
    block_size = 16
    k_top = 2048

    def _make_step_data(seed: int, lens: list[int]):
        g = torch.Generator(device="cpu").manual_seed(seed)
        q_192 = (torch.randn((batch_size, 64, 192), generator=g) * 0.25).to(torch.bfloat16).to(device)
        q_pe = (torch.randn((batch_size, 64, 64), generator=g) * 0.25).to(torch.bfloat16).to(device)
        kv_list = [
            (torch.randn((l, 576), generator=g) * 0.25).to(torch.bfloat16).to(device)
            for l in lens
        ]
        # Pad block_table to fixed max_blocks=160 so shapes stay constant across replays
        max_blocks = 160
        total_blocks = max_blocks * batch_size + 8
        perm = torch.randperm(total_blocks, generator=g, dtype=torch.int32).to(device)
        kv_cache = torch.full((total_blocks, block_size, 576), 5.0, device=device, dtype=torch.bfloat16)
        bt = torch.full((batch_size, max_blocks), -1, device=device, dtype=torch.int32)
        seq_lens = torch.tensor(lens, device=device, dtype=torch.int32)
        append_c = torch.empty((batch_size, 512), device=device, dtype=torch.bfloat16)
        append_k = torch.empty((batch_size, 64), device=device, dtype=torch.bfloat16)
        append_slots = torch.empty((batch_size,), device=device, dtype=torch.int64)

        cur = 0
        topk = torch.full((batch_size, k_top), -1, dtype=torch.int32)
        for b, kv_seq in enumerate(kv_list):
            n_tok = len(kv_seq)
            n_blk = (n_tok + block_size - 1) // block_size
            blks = perm[cur : cur + n_blk]
            cur += n_blk
            bt[b, :n_blk] = blks
            # Pre-populate prefix [0..n_tok-2], leave last token for graph-captured write_kv_cache!
            if n_tok > 1:
                pos = torch.arange(n_tok - 1, device=device, dtype=torch.int64)
                pre_slots = blks[pos // block_size].to(torch.int64) * block_size + (pos % block_size)
                glm5_mla_write_kv_cache(kv_seq[:-1, :512], kv_seq[:-1, 512:], kv_cache, pre_slots)
            last_pos = n_tok - 1
            append_c[b] = kv_seq[-1, :512]
            append_k[b] = kv_seq[-1, 512:]
            append_slots[b] = int(blks[last_pos // block_size].item()) * block_size + (last_pos % block_size)

            if n_tok <= k_top:
                topk[b, :n_tok] = torch.arange(n_tok, dtype=torch.int32)
            else:
                sel, _ = torch.sort(torch.randperm(n_tok, generator=g)[:k_top])
                topk[b] = sel.to(torch.int32)

        return q_192, q_pe, kv_list, kv_cache, bt, seq_lens, topk.to(device), append_c, append_k, append_slots

    g_w = torch.Generator(device="cpu").manual_seed(2026)
    w_uk = (torch.randn((64, 192, 512), generator=g_w) * (192.0**-0.5)).to(torch.bfloat16).to(device)
    w_uv = (torch.randn((64, 512, 256), generator=g_w) * (512.0**-0.5)).to(torch.bfloat16).to(device)

    step1 = _make_step_data(2101, [19, 129, 513, 2100])
    step2 = _make_step_data(2202, [65, 2200, 17, 1025])

    q192_buf, qp_buf, kv1_list, cache_buf, bt_buf, sl_buf, tk_buf, ac_buf, ak_buf, as_buf = step1
    qsl_buf = torch.arange(batch_size + 1, device=device, dtype=torch.int32)

    def _run_pipeline():
        glm5_mla_write_kv_cache(ac_buf, ak_buf, cache_buf, as_buf)
        q_abs = glm5_mla_absorb_q(q192_buf, w_uk)
        attn_out, lse_out = glm5_sparse_mla_forward_paged(
            q_abs,
            qp_buf,
            cache_buf,
            bt_buf,
            sl_buf,
            tk_buf,
            sm_scale,
            query_start_loc=qsl_buf,
            return_lse=True,
        )
        proj_out = glm5_mla_project_v(attn_out, w_uv)
        return proj_out, lse_out

    # Warmup outside graph
    torch.cuda.synchronize(device)
    _ = _run_pipeline()
    torch.cuda.synchronize(device)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        g_out, g_lse = _run_pipeline()
    torch.cuda.synchronize(device)

    # Replay 1 (step1 data)
    graph.replay()
    torch.cuda.synchronize(device)
    for b in range(batch_size):
        q_abs_ref = glm5_mla_absorb_q(q192_buf[b : b + 1], w_uk)
        ao_ref, lse_ref = glm5_sparse_mla_forward_contiguous(
            q_abs_ref, qp_buf[b : b + 1], kv1_list[b], tk_buf[b : b + 1], sm_scale, return_lse=True
        )
        po_ref = glm5_mla_project_v(ao_ref, w_uv)
        assert _diff_bits_bf16(g_out[b : b + 1], po_ref) == 0
        assert _diff_bits_f32(g_lse[b : b + 1], lse_ref) == 0

    # Replay 2 (completely changed inputs & lengths in-place!)
    q192_2, qp_2, kv2_list, cache_2, bt_2, sl_2, tk_2, ac_2, ak_2, as_2 = step2
    q192_buf.copy_(q192_2)
    qp_buf.copy_(qp_2)
    cache_buf.copy_(cache_2)
    bt_buf.copy_(bt_2)
    sl_buf.copy_(sl_2)
    tk_buf.copy_(tk_2)
    ac_buf.copy_(ac_2)
    ak_buf.copy_(ak_2)
    as_buf.copy_(as_2)

    graph.replay()
    torch.cuda.synchronize(device)
    for b in range(batch_size):
        q_abs_ref = glm5_mla_absorb_q(q192_buf[b : b + 1], w_uk)
        ao_ref, lse_ref = glm5_sparse_mla_forward_contiguous(
            q_abs_ref, qp_buf[b : b + 1], kv2_list[b], tk_buf[b : b + 1], sm_scale, return_lse=True
        )
        po_ref = glm5_mla_project_v(ao_ref, w_uv)
        assert _diff_bits_bf16(g_out[b : b + 1], po_ref) == 0, f"Changed-input Graph out drift req={b}"
        assert _diff_bits_f32(g_lse[b : b + 1], lse_ref) == 0, f"Changed-input Graph lse drift req={b}"


# ============================================================================
# 6. SM100 Latency Sanity Check (`B=1/8, K_top=2048` decode & `T=2048/4096` prefill)
# ============================================================================


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.kernel
def test_glm5_sparse_mla_sm100_latency_sanity() -> None:
    device = _require_cuda()
    if not is_sm100(device):
        pytest.skip("SM100 required")

    sm_scale = 1.0 / math.sqrt(256.0)
    k_top = GLM5_MLA_DEFAULT_TOPK

    def _bench_us(fn, iters: int = 20, warmup: int = 5) -> float:
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize(device)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            fn()
        end.record()
        torch.cuda.synchronize(device)
        return float(start.elapsed_time(end)) * 1000.0 / float(iters)

    # Decode B=1, B=8 at S_kv=4096, K_top=2048
    results: dict[str, float] = {}
    for b in (1, 8):
        kv_list = [
            (torch.randn((4096, 576), device=device, dtype=torch.bfloat16) * 0.25)
            for _ in range(b)
        ]
        kv_cache, bt, seq_lens = _build_shuffled_paged_mla_cache(kv_list, block_size=16, seed=3000 + b)
        qn = torch.randn((b, 64, 512), device=device, dtype=torch.bfloat16) * 0.25
        qp = torch.randn((b, 64, 64), device=device, dtype=torch.bfloat16) * 0.25
        tk = torch.arange(k_top, device=device, dtype=torch.int32).unsqueeze(0).expand(b, -1).contiguous()
        results[f"decode_B{b}_K{k_top}_us"] = _bench_us(
            lambda: glm5_sparse_mla_forward_paged(qn, qp, kv_cache, bt, seq_lens, tk, sm_scale)
        )

    # Prefill T=2048, T=4096 at K_top=2048 (+ FP8 backward sanity at T=4096)
    for t in (2048, 4096):
        qn, qp, kv, tk = _make_sparse_mla_inputs(
            t, t, k_top, device=device, seed=4000 + t, causal=True
        )
        results[f"prefill_T{t}_K{k_top}_us"] = _bench_us(
            lambda: glm5_sparse_mla_forward_contiguous(qn, qp, kv, tk, sm_scale),
            iters=10,
            warmup=3,
        )
        if t == 4096:
            from invariant_kernel.kernels.glm5.sparse_mla import _try_cute_sparse_mla_backward

            out_b, lse_b = glm5_sparse_mla_forward_contiguous(qn, qp, kv, tk, sm_scale, return_lse=True)
            do_b = torch.randn_like(out_b)
            results[f"bwd_T{t}_K{k_top}_us"] = _bench_us(
                lambda: _try_cute_sparse_mla_backward(
                    qn,
                    qp,
                    kv,
                    out_b,
                    do_b,
                    lse_b,
                    tk,
                    None,
                    None,
                    sm_scale,
                    need_dq_nope=True,
                    need_dq_pe=True,
                    need_dkv=True,
                ),
                iters=10,
                warmup=3,
            )

    print("\n[GLM-5.3 Sparse MLA SM100 Latency Sanity]", results)
    for k, v in results.items():
        assert math.isfinite(v) and v > 0.0, f"Invalid latency {k}={v}"


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.kernel
@pytest.mark.parametrize("block_size", [16, 12])
def test_glm5_sparse_mla_tp8_h8_split_kv_and_half_heads_zero_ulp(block_size: int) -> None:
    """TP8 H=8 half-heads + 2-stage K_rope + dynamic split-KV (T_q=65/74/75) stays 0-ULP vs H=64 actor."""
    from invariant_kernel.kernels.common.arch import sm_count
    from invariant_kernel.kernels.glm5.sparse_mla import _should_use_split_kv

    device = _require_cuda()
    if not is_sm100(device):
        pytest.skip("SM100 required")

    n_sm = sm_count(device)
    if n_sm == 148:
        # On 148-SM B200, H=8 extends split-KV smoothly across the old T_q=64->65 cliff to 2 waves (74).
        assert _should_use_split_kv(65, 8, 4, device) is True
        assert _should_use_split_kv(74, 8, 4, device) is True
        assert _should_use_split_kv(75, 8, 4, device) is False
        assert _should_use_split_kv(37, 64, 4, device) is True
        assert _should_use_split_kv(64, 64, 4, device) is False
    elif n_sm > 148:
        # Higher-SM Blackwell parts (e.g. 152-SM GB300) scale the 2-wave threshold by n_sm // 2.
        half_sm = n_sm // 2
        assert _should_use_split_kv(half_sm, 8, 4, device) is True
        assert _should_use_split_kv(half_sm + 1, 8, 4, device) is False

    sm_scale = 1.0 / math.sqrt(256.0)
    s_kv = 2400
    k_top = GLM5_MLA_DEFAULT_TOPK
    gen = torch.Generator(device=device).manual_seed(2026 + block_size)
    kv_contig = torch.randn((s_kv, 576), generator=gen, device=device, dtype=torch.bfloat16) * 0.2
    kv_cache, bt_single, _ = _build_shuffled_paged_mla_cache([kv_contig], block_size=block_size, seed=77 + block_size)

    for t_q in (1, 17, 65, 74, 75):
        qn64 = torch.randn((t_q, 64, 512), generator=gen, device=device, dtype=torch.bfloat16) * 0.2
        qp64 = torch.randn((t_q, 64, 64), generator=gen, device=device, dtype=torch.bfloat16) * 0.2
        topk = torch.randint(0, s_kv, (t_q, k_top), generator=gen, device=device, dtype=torch.int32).sort(dim=-1).values
        topk[0, 128:] = -1
        if t_q > 1:
            topk[-1, :] = -1
        out64, lse64 = glm5_sparse_mla_forward_contiguous(
            qn64, qp64, kv_contig, topk, sm_scale, return_lse=True
        )
        qn8 = qn64[:, :8, :].contiguous()
        qp8 = qp64[:, :8, :].contiguous()
        out8_c, lse8_c = glm5_sparse_mla_forward_contiguous(
            qn8, qp8, kv_contig, topk, sm_scale, return_lse=True
        )
        bt = bt_single.expand(t_q, -1).contiguous()
        sl = torch.full((t_q,), s_kv, device=device, dtype=torch.int32)
        out8_p, lse8_p = glm5_sparse_mla_forward_paged(
            qn8, qp8, kv_cache, bt, sl, topk, sm_scale, return_lse=True
        )
        assert _diff_bits_bf16(out8_c, out64[:, :8, :]) == 0, f"H=8 contig drift at T_q={t_q}"
        assert _diff_bits_bf16(out8_p, out64[:, :8, :]) == 0, f"H=8 paged drift at T_q={t_q}"
        assert _diff_bits_f32(lse8_c, lse64[:, :8]) == 0, f"H=8 contig lse drift at T_q={t_q}"
        assert _diff_bits_f32(lse8_p, lse64[:, :8]) == 0, f"H=8 paged lse drift at T_q={t_q}"


# ============================================================================
# 7. Recompute-Only SM100 Pure-FP8 Sparse MLA Forward & Prequant KV Handoff
# ============================================================================


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.kernel
@pytest.mark.gate2
@pytest.mark.parametrize("use_reentrant", [False, True])
def test_glm5_sparse_mla_fp8_recomp_checkpoint_0ulp_pass1_and_grad_fidelity(
    use_reentrant: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pass-1 stays 0-ULP BF16; Pass-2 recompute uses Pure-FP8 forward + prequant KV handoff."""
    import invariant_kernel.kernels.glm5.sparse_mla as sm_mod

    device = _require_cuda()
    if not is_sm100(device):
        pytest.skip("SM100 required")

    # Verify 0-arg AOT getter is callable (precompile_kernels.py contract).
    assert callable(sm_mod._get_sparse_mla_fp8_recomp_cute_kernel())

    sm_scale = 1.0 / math.sqrt(576.0)
    t_q, t_kv, k_top = 129, 257, 193  # +1 non-aligned lengths
    qn_base, qp_base, kv_base, tk_base = _make_sparse_mla_inputs(
        t_q, t_kv, k_top, device=device, seed=7100 + int(use_reentrant), causal=False, sentinel_prob=0.05
    )
    g = torch.Generator(device="cpu").manual_seed(7200 + int(use_reentrant))
    dout = (torch.randn(qn_base.shape, generator=g) * 0.4).to(torch.bfloat16).to(device)

    out_direct = glm5_sparse_mla_forward_contiguous(qn_base, qp_base, kv_base, tk_base, sm_scale)

    recomp_calls = 0
    bwd_prequant_hits = 0
    orig_recomp = sm_mod._try_cute_sparse_mla_fp8_recomp_forward
    orig_bwd = sm_mod._try_cute_sparse_mla_backward

    def _wrapped_recomp(*args, **kwargs):
        nonlocal recomp_calls
        recomp_calls += 1
        return orig_recomp(*args, **kwargs)

    def _wrapped_bwd(*args, **kwargs):
        nonlocal bwd_prequant_hits
        if kwargs.get("prequant_kv") is not None:
            bwd_prequant_hits += 1
        return orig_bwd(*args, **kwargs)

    monkeypatch.setattr(sm_mod, "_try_cute_sparse_mla_fp8_recomp_forward", _wrapped_recomp)
    monkeypatch.setattr(sm_mod, "_try_cute_sparse_mla_backward", _wrapped_bwd)

    qn = qn_base.detach().clone().requires_grad_(True)
    qp = qp_base.detach().clone().requires_grad_(True)
    kv = kv_base.detach().clone().requires_grad_(True)

    def _ckpt_block(a, b, c):
        return glm5_sparse_mla_autograd(a, b, c, tk_base, sm_scale)

    out_ckpt = torch.utils.checkpoint.checkpoint(
        _ckpt_block, qn, qp, kv, use_reentrant=use_reentrant
    )
    assert recomp_calls == 0, f"Pass-1 must NOT run FP8 recompute (got {recomp_calls} calls)"
    assert _diff_bits_bf16(out_ckpt.detach(), out_direct) == 0, (
        "Checkpoint Pass-1 forward drifted from 0-ULP BF16"
    )

    out_ckpt.backward(dout)
    assert recomp_calls == 1, f"Pass-2 recompute must run Pure-FP8 forward once (got {recomp_calls})"
    assert bwd_prequant_hits == 1, (
        f"Backward must reuse prequant (kv_fp8, kv_scale) from Pass-2 (got {bwd_prequant_hits})"
    )

    qn_r = qn_base.detach().float().requires_grad_(True)
    qp_r = qp_base.detach().float().requires_grad_(True)
    kv_r = kv_base.detach().float().requires_grad_(True)
    out_r, _ = _fp32_sparse_mla_ref(qn_r, qp_r, kv_r, tk_base, sm_scale)
    out_r.backward(dout.float())

    for name, got, ref in (
        ("recomp_dq_nope", qn.grad, qn_r.grad),
        ("recomp_dq_pe", qp.grad, qp_r.grad),
        ("recomp_dkv", kv.grad, kv_r.grad),
    ):
        assert got is not None and torch.isfinite(got).all(), f"{name} non-finite"
        assert _cosine_sim(got, ref) >= 0.998, f"{name} cos={_cosine_sim(got, ref):.6f}"
        assert _rel_l2(got, ref) <= 0.06, f"{name} rel_l2={_rel_l2(got, ref):.6f}"

    # Verify zero persistent cross-layer kv_fp8/kv_scale HBM retention in Pass-1 (use_reentrant=False).
    if not use_reentrant:
        saved_nbytes: list[int] = []
        saved_shapes: list[tuple[int, ...]] = []

        def _pack(t: torch.Tensor):
            saved_nbytes.append(t.untyped_storage().nbytes())
            saved_shapes.append(tuple(t.shape))
            return t

        def _unpack(t: torch.Tensor):
            return t

        qn2 = qn_base.detach().clone().requires_grad_(True)
        qp2 = qp_base.detach().clone().requires_grad_(True)
        kv2 = kv_base.detach().clone().requires_grad_(True)
        with torch.autograd.graph.saved_tensors_hooks(_pack, _unpack):
            _ = glm5_sparse_mla_autograd(qn2, qp2, kv2, tk_base, sm_scale)
        # Last two saved tensors are 1B/4B expanded placeholders matching Pass-2 shapes (zero HBM growth).
        assert saved_nbytes[-2:] == [1, 4], f"Expected 1B/4B expanded placeholders, got {saved_nbytes[-2:]}"
        assert saved_shapes[-2:] == [(t_kv, 576), (t_kv,)], (
            f"Placeholder shapes must match Pass-2 metadata, got {saved_shapes[-2:]}"
        )


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.kernel
@pytest.mark.gate2
def test_glm5_sparse_mla_fp8_recomp_edge_cases_varlen_plus1_empty_doc_and_32k() -> None:
    """Verify FP8 recompute forward on +1/odd k_top, varlen empty docs, all_-1, H<64, 3D KV, and 32K."""
    from invariant_kernel.kernels.glm5.sparse_mla import _try_cute_sparse_mla_fp8_recomp_forward

    device = _require_cuda()
    if not is_sm100(device):
        pytest.skip("SM100 required")

    sm_scale = 1.0 / math.sqrt(576.0)
    # 1) Packed varlen + empty docs + all_-1 + OOB + odd k_top + H in {16, 64} + 3D KV
    for num_heads in (16, 64):
        t_q, t_kv, k_top = 131, 257, 127
        qn, qp, kv, tk = _make_sparse_mla_inputs(
            t_q, t_kv, k_top, num_heads=num_heads, device=device, seed=8100 + num_heads, causal=False, sentinel_prob=0.1
        )
        cu_q = torch.tensor([0, 0, 64, 64, 131], device=device, dtype=torch.int32)
        cu_k = torch.tensor([0, 0, 128, 128, 257], device=device, dtype=torch.int32)
        tk = tk.clone()
        tk[:64] = torch.clamp(tk[:64], max=127)
        tk[64:] = torch.clamp(tk[64:], max=128)
        tk[0, :] = -1
        tk[64, 0] = 99999  # OOB local index

        o_bf16, lse_bf16 = glm5_sparse_mla_forward_contiguous(
            qn, qp, kv, tk, sm_scale, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k, return_lse=True
        )
        kv_in = kv.unsqueeze(1) if num_heads == 16 else kv
        res = _try_cute_sparse_mla_fp8_recomp_forward(
            qn, qp, kv_in, tk, sm_scale, cu_q, cu_k
        )
        assert res is not None
        o_fp8, lse_fp8, kv_fp8, kv_scale = res
        assert kv_fp8.shape == (t_kv, 576) and kv_fp8.dtype == torch.float8_e4m3fn
        assert kv_scale.shape == (t_kv,) and kv_scale.dtype == torch.float32
        assert bool((o_fp8[0] == 0).all().item()), "all_-1 row must output exact 0"
        assert bool(torch.isneginf(lse_fp8[0]).all().item()), "all_-1 row must output -inf lse"
        assert torch.isfinite(o_fp8[1:]).all() and torch.isfinite(lse_fp8[1:]).all()
        assert _cosine_sim(o_fp8[1:], o_bf16[1:]) >= 0.9985, (
            f"H={num_heads} FP8 recomp O cos={_cosine_sim(o_fp8[1:], o_bf16[1:]):.6f}"
        )
        lse_err = float((lse_fp8[1:] - lse_bf16[1:]).abs().max().item())
        assert lse_err <= 0.08, f"H={num_heads} FP8 recomp LSE max_err={lse_err:.4f}"

    # 2) 32K checkpointed forward + recompute backward (M=32768, H=64, K_top=2048)
    t_32k, k_32k = 32768, 2048
    g = torch.Generator(device=device).manual_seed(32888)
    qn32 = (torch.randn((t_32k, 64, 512), generator=g, device=device, dtype=torch.bfloat16) * 0.1).requires_grad_(True)
    qp32 = (torch.randn((t_32k, 64, 64), generator=g, device=device, dtype=torch.bfloat16) * 0.1).requires_grad_(True)
    kv32 = (torch.randn((t_32k, 576), generator=g, device=device, dtype=torch.bfloat16) * 0.1).requires_grad_(True)
    dout32 = torch.randn((t_32k, 64, 512), generator=g, device=device, dtype=torch.bfloat16) * 0.1
    pos = torch.arange(t_32k, device=device, dtype=torch.int32).unsqueeze(1)
    slots = torch.arange(k_32k, device=device, dtype=torch.int32).unsqueeze(0)
    rand_causal = torch.remainder(
        torch.randint(0, t_32k, (t_32k, k_32k), generator=g, device=device, dtype=torch.int32),
        pos + 1,
    )
    tk32 = torch.where(slots < 64, slots, torch.where(slots < 576, pos - (slots - 64), rand_causal))
    tk32 = torch.where((tk32 >= 0) & (tk32 <= pos), tk32, torch.full_like(tk32, -1))
    tk32[0, :] = -1

    out32_ref = glm5_sparse_mla_forward_contiguous(qn32.detach(), qp32.detach(), kv32.detach(), tk32, sm_scale)
    out32_ckpt = torch.utils.checkpoint.checkpoint(
        lambda a, b, c: glm5_sparse_mla_autograd(a, b, c, tk32, sm_scale),
        qn32,
        qp32,
        kv32,
        use_reentrant=False,
    )
    assert _diff_bits_bf16(out32_ckpt.detach(), out32_ref) == 0, "32K checkpoint Pass-1 must be 0-ULP"
    out32_ckpt.backward(dout32)
    assert torch.isfinite(qn32.grad).all() and torch.isfinite(qp32.grad).all() and torch.isfinite(kv32.grad).all()
    assert bool((qn32.grad[0] == 0).all().item()) and bool((qp32.grad[0] == 0).all().item())
    for r in (1, 513, 16384, 32767):
        qn_s = qn32.detach()[r : r + 1].float().requires_grad_(True)
        qp_s = qp32.detach()[r : r + 1].float().requires_grad_(True)
        kv_s = kv32.detach().float()
        out_s, _ = _fp32_sparse_mla_ref(qn_s, qp_s, kv_s, tk32[r : r + 1], sm_scale)
        out_s.backward(dout32[r : r + 1].float())
        assert _cosine_sim(qn32.grad[r : r + 1], qn_s.grad) >= 0.997
        assert _cosine_sim(qp32.grad[r : r + 1], qp_s.grad) >= 0.997


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.kernel
@pytest.mark.gate1
def test_glm5_sparse_mla_uint16_topk_0ulp_and_single_recomp_unpack(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify uint16 topk_indices matches int32 at 0-ULP and unpacks only once across Pass-2 + backward."""
    import invariant_kernel.kernels.glm5.indexer as idx_mod

    device = _require_cuda()
    if not is_sm100(device):
        pytest.skip("SM100 required")

    sm_scale = 1.0 / math.sqrt(576.0)
    # Packed varlen with +1 lengths, -1 sentinels, and an all_-1 row
    t_q, t_kv, k_top = 194, 194, 129
    cu = torch.tensor([0, 65, 194], device=device, dtype=torch.int32)
    qn_base, qp_base, kv_base, tk_i32 = _make_sparse_mla_inputs(
        t_q, t_kv, k_top, num_heads=16, device=device, seed=9201, causal=False, sentinel_prob=0.1
    )
    tk_i32 = tk_i32.clone()
    tk_i32[:65] = torch.clamp(tk_i32[:65], max=64)
    tk_i32[65:] = torch.clamp(tk_i32[65:], max=128)
    tk_i32[0, :] = -1
    tk_u16 = idx_mod.glm5_pack_topk_indices_uint16(tk_i32, max_doc_len=129)
    assert tk_u16.dtype is torch.uint16 and tk_u16.nbytes * 2 == tk_i32.nbytes

    # 1. Direct forward contiguous: exact 0-ULP O and LSE
    o_i32, lse_i32 = glm5_sparse_mla_forward_contiguous(
        qn_base, qp_base, kv_base, tk_i32, sm_scale, cu_seqlens_q=cu, cu_seqlens_k=cu, return_lse=True
    )
    o_u16, lse_u16 = glm5_sparse_mla_forward_contiguous(
        qn_base, qp_base, kv_base, tk_u16, sm_scale, cu_seqlens_q=cu, cu_seqlens_k=cu, return_lse=True
    )
    assert _diff_bits_bf16(o_u16, o_i32) == 0
    assert torch.equal(lse_u16.view(torch.int32), lse_i32.view(torch.int32))

    # 2. Checkpointed autograd: Pass-1 0-ULP, dQ 0-ULP, and ONLY 1 unpack across Pass-2 + backward!
    g = torch.Generator(device="cpu").manual_seed(9202)
    dout = (torch.randn(qn_base.shape, generator=g) * 0.3).to(torch.bfloat16).to(device)

    unpack_calls = {"fwd": 0, "bwd": 0}
    phase = {"cur": "fwd"}
    orig_unpack = idx_mod.glm5_unpack_topk_indices_int32

    def _counting_unpack(t: torch.Tensor) -> torch.Tensor:
        if t.dtype is torch.uint16:
            unpack_calls[phase["cur"]] += 1
        return orig_unpack(t)

    monkeypatch.setattr(idx_mod, "glm5_unpack_topk_indices_int32", _counting_unpack)

    qn_u = qn_base.clone().requires_grad_(True)
    qp_u = qp_base.clone().requires_grad_(True)
    kv_u = kv_base.clone().requires_grad_(True)
    phase["cur"] = "fwd"
    out_u = torch.utils.checkpoint.checkpoint(
        lambda a, b, c: glm5_sparse_mla_autograd(a, b, c, tk_u16, sm_scale, cu_seqlens_q=cu, cu_seqlens_k=cu),
        qn_u,
        qp_u,
        kv_u,
        use_reentrant=False,
    )
    phase["cur"] = "bwd"
    out_u.backward(dout)
    assert unpack_calls["fwd"] == 1, f"Expected 1 Pass-1 unpack, got {unpack_calls}"
    assert unpack_calls["bwd"] == 1, (
        f"Expected exactly 1 unpack across Pass-2 + backward (reused via tk_i32_save), got {unpack_calls}"
    )

    qn_i = qn_base.clone().requires_grad_(True)
    qp_i = qp_base.clone().requires_grad_(True)
    kv_i = kv_base.clone().requires_grad_(True)
    out_i = torch.utils.checkpoint.checkpoint(
        lambda a, b, c: glm5_sparse_mla_autograd(a, b, c, tk_i32, sm_scale, cu_seqlens_q=cu, cu_seqlens_k=cu),
        qn_i,
        qp_i,
        kv_i,
        use_reentrant=False,
    )
    out_i.backward(dout)
    assert _diff_bits_bf16(out_u.detach(), out_i.detach()) == 0
    assert _diff_bits_bf16(qn_u.grad, qn_i.grad) == 0
    assert _diff_bits_bf16(qp_u.grad, qp_i.grad) == 0

    # 3. Single-query T_q=1 (zero multi-CTA atomicAdd race): exact 0-ULP on O, dQ_nope, dQ_pe, AND dKV!
    tk1_i32 = tk_i32[1:2].contiguous()
    tk1_u16 = idx_mod.glm5_pack_topk_indices_uint16(tk1_i32, max_doc_len=t_kv)
    a1_u = qn_base[1:2].clone().requires_grad_(True)
    b1_u = qp_base[1:2].clone().requires_grad_(True)
    c1_u = kv_base.clone().requires_grad_(True)
    o1_u = torch.utils.checkpoint.checkpoint(
        lambda a, b, c: glm5_sparse_mla_autograd(a, b, c, tk1_u16, sm_scale),
        a1_u,
        b1_u,
        c1_u,
        use_reentrant=False,
    )
    o1_u.backward(dout[1:2])

    a1_i = qn_base[1:2].clone().requires_grad_(True)
    b1_i = qp_base[1:2].clone().requires_grad_(True)
    c1_i = kv_base.clone().requires_grad_(True)
    o1_i = torch.utils.checkpoint.checkpoint(
        lambda a, b, c: glm5_sparse_mla_autograd(a, b, c, tk1_i32, sm_scale),
        a1_i,
        b1_i,
        c1_i,
        use_reentrant=False,
    )
    o1_i.backward(dout[1:2])
    assert _diff_bits_bf16(o1_u.detach(), o1_i.detach()) == 0
    assert _diff_bits_bf16(a1_u.grad, a1_i.grad) == 0
    assert _diff_bits_bf16(b1_u.grad, b1_i.grad) == 0
    assert _diff_bits_bf16(c1_u.grad, c1_i.grad) == 0


