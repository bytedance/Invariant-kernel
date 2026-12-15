# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Tests for GLM-5 / GLM-5.3 0-ULP BF16/FP32 DSA Lightning Indexer kernels.

Covers:
- Pure-CPU static hygiene, acyclic dependency, zero-env-knob (knobs.md), and int64 contracts.
- Gate 1 (P == D == F exact 0-ULP equality on topk_indices and scores):
  T=1, 17, 129, 513, 2049, 4097; top_k=17, 129, 2048; chunked prefill splits;
  mixed-length batched paged decode (B=1, 8, 16) with shuffled block tables and
  negative padding slots; multi-doc packed cu_seqlens; deliberate exact-tie and
  all-zero ReLU inputs; non-default shape & strided k_cache fallback;
  32K+ sequence length O(L) memory sanity; and CUDA Graph capture/replay.
- Gate 2: exact parity vs FP32 PyTorch reference on tie-free inputs
  (max_score_diff <= 1e-4, 100% top-k match).
- Gate 3: L0 latency benchmark on SM100 (S=2048, 8192, 16384; decode B=1, 16, 64
  at S_kv=8192) compared against cuDNN FE DSA indexer when available.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from invariant_kernel.kernels.common.arch import is_sm100
from invariant_kernel.kernels.glm5.indexer import (
    GLM5_INDEXER_DEFAULT_TOPK,
    GLM5_INDEXER_HEAD_DIM,
    GLM5_INDEXER_HEADS,
    glm5_indexer_scores_and_topk_contiguous,
    glm5_indexer_scores_paged,
    glm5_indexer_topk_paged,
    glm5_indexer_write_k_cache,
)

INDEXER_PATH = (
    Path(__file__).resolve().parents[2] / "src/invariant_kernel/kernels/glm5/indexer.py"
)


def _diff_bits_f32(a: torch.Tensor, b: torch.Tensor) -> int:
    assert a.shape == b.shape and a.dtype == torch.float32 and b.dtype == torch.float32
    return int((a.contiguous().view(torch.int32) != b.contiguous().view(torch.int32)).sum().item())


def _fp32_ref_scores_and_topk(
    q: torch.Tensor,
    k: torch.Tensor,
    weights_fp32: torch.Tensor,
    top_k: int,
    *,
    sm_scale: float | None = None,
    q_positions: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32 PyTorch + deterministic (score desc, j asc) reference."""
    t_q, _, d_idx = q.shape
    t_kv = k.shape[0]
    scale = float(d_idx**-0.5 if sm_scale is None else sm_scale)
    if q_positions is None:
        q_pos = torch.arange(t_kv - t_q, t_kv, device=q.device, dtype=torch.int64)
    else:
        q_pos = q_positions.to(device=q.device, dtype=torch.int64)
    n_vis = (q_pos + 1).clamp(min=0, max=t_kv)

    # Chunk over queries to stay memory-light even at T=4097
    scores = torch.full((t_q, t_kv), float("-inf"), device=q.device, dtype=torch.float32)
    kf = k.float()
    for q0 in range(0, t_q, 256):
        q1 = min(t_q, q0 + 256)
        dots = torch.einsum("qhd,kd->qhk", q[q0:q1].float(), kf) * scale
        act = torch.clamp(dots, min=0.0)
        sc = torch.einsum("qh,qhk->qk", weights_fp32[q0:q1].float(), act)
        cols = torch.arange(t_kv, device=q.device, dtype=torch.int64)[None, :]
        vis = cols < n_vis[q0:q1, None]
        scores[q0:q1] = torch.where(vis, sc, torch.full_like(sc, float("-inf")))

    # Deterministic tie-break: (score desc with -0.0==+0.0, j asc), output ascending
    scores_cpu = scores.cpu()
    n_vis_cpu = n_vis.cpu().tolist()
    topk_out = torch.full((t_q, top_k), -1, dtype=torch.int32)
    for i, nv in enumerate(n_vis_cpu):
        if nv <= 0:
            continue
        if nv <= top_k:
            topk_out[i, :nv] = torch.arange(nv, dtype=torch.int32)
        else:
            row = scores_cpu[i, :nv].tolist()
            pairs = [(-(0.0 if v == 0.0 else v), j) for j, v in enumerate(row)]
            pairs.sort()
            sel = sorted(j for _, j in pairs[:top_k])
            topk_out[i] = torch.tensor(sel, dtype=torch.int32)
    return scores, topk_out.to(q.device)


def _assert_canonical_topk(topk: torch.Tensor, n_vis: torch.Tensor, top_k: int) -> None:
    """Verify canonical ascending valid indices followed strictly by -1 sentinels."""
    assert topk.dtype == torch.int32
    assert topk.ndim == 2 and topk.shape[1] == top_k
    tk_cpu = topk.cpu()
    nv_cpu = n_vis.cpu().tolist()
    for i, nv in enumerate(nv_cpu):
        row = tk_cpu[i]
        expected_valid = min(max(int(nv), 0), top_k)
        valid_part = row[:expected_valid]
        pad_part = row[expected_valid:]
        if expected_valid > 0:
            assert int(valid_part[0].item()) >= 0
            assert int(valid_part[-1].item()) < nv
            if expected_valid > 1:
                assert bool((valid_part[1:] > valid_part[:-1]).all().item()), (
                    f"Row {i} valid indices not strictly ascending"
                )
        if pad_part.numel() > 0:
            assert bool((pad_part == -1).all().item()), f"Row {i} trailing slots not -1"
        if nv <= top_k and expected_valid > 0:
            assert torch.equal(valid_part, torch.arange(expected_valid, dtype=torch.int32))


def _make_inputs(
    t_q: int,
    t_kv: int,
    *,
    h_idx: int = GLM5_INDEXER_HEADS,
    d_idx: int = GLM5_INDEXER_HEAD_DIM,
    device: torch.device,
    seed: int = 1234,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    q = (torch.randn((t_q, h_idx, d_idx), generator=g, dtype=torch.float32) * 0.5).to(
        torch.bfloat16
    ).to(device)
    k = (torch.randn((t_kv, d_idx), generator=g, dtype=torch.float32) * 0.5).to(
        torch.bfloat16
    ).to(device)
    w = (torch.randn((t_q, h_idx), generator=g, dtype=torch.float32) * (h_idx**-0.5)).to(device)
    return q, k, w


def _build_shuffled_paged_cache(
    k_list: list[torch.Tensor],
    *,
    block_size: int,
    seed: int = 99,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack multiple K sequences into a randomly shuffled paged k_cache using write_k_cache."""
    device = k_list[0].device
    d_idx = int(k_list[0].shape[1])
    b_count = len(k_list)
    blks_per_req = [(int(k.shape[0]) + block_size - 1) // block_size for k in k_list]
    max_blocks = max(1, max(blks_per_req))
    total_needed = sum(blks_per_req) + 7  # extra unused blocks to catch stale reads
    g = torch.Generator(device="cpu").manual_seed(seed)
    perm = torch.randperm(total_needed, generator=g, dtype=torch.int32).to(device)

    # Fill cache with non-zero poison values so any OOB/unwritten read is caught immediately
    k_cache = torch.full(
        (total_needed, block_size, d_idx), 13.5, device=device, dtype=torch.bfloat16
    )
    block_table = torch.zeros((b_count, max_blocks), device=device, dtype=torch.int32)
    seq_lens = torch.tensor([int(k.shape[0]) for k in k_list], device=device, dtype=torch.int32)

    cursor = 0
    for b, k_seq in enumerate(k_list):
        n_tok = int(k_seq.shape[0])
        n_blk = blks_per_req[b]
        req_blocks = perm[cursor : cursor + n_blk]
        cursor += n_blk
        block_table[b, :n_blk] = req_blocks
        # Include a -1 padding slot at the end of slot_mapping to verify safe skip!
        pos = torch.arange(n_tok, device=device, dtype=torch.int64)
        slots = req_blocks[pos // block_size].to(torch.int64) * block_size + (pos % block_size)
        k_padded = torch.cat([k_seq, torch.full((1, d_idx), -9.0, device=device, dtype=torch.bfloat16)], dim=0)
        slots_padded = torch.cat([slots, torch.tensor([-1], device=device, dtype=torch.int64)], dim=0)
        ret = glm5_indexer_write_k_cache(k_padded, k_cache, slots_padded)
        assert ret is k_cache

    return k_cache, block_table, seq_lens


# ============================================================================
# Pure-CPU Static & API Hygiene Contracts (always run under pytest --contract)
# ============================================================================


@pytest.mark.contract
@pytest.mark.kernel
def test_glm5_indexer_static_hygiene_and_acyclic_contracts() -> None:
    src = INDEXER_PATH.read_text(encoding="utf-8")
    lines = src.splitlines()
    assert lines[0] == "# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates"
    assert lines[1] == "# SPDX-License-Identifier: MIT"
    assert "os.environ" not in src, "knobs.md: no env var switches in kernels/glm5/indexer.py"
    assert "os.getenv" not in src, "knobs.md: no env var switches in kernels/glm5/indexer.py"
    assert "L2::cache_hint" not in src, "Avoid sm_100a ptxas L2::cache_hint odd-register LDGSTS hazard"
    assert "torch.cuda.set_device" not in src, "Use `with torch.cuda.device(...)`, never bare set_device"
    assert "with torch.cuda.device(" in src
    assert "load_or_compile_cute_aot" in src
    assert "Int64(" in src and "tl.int64" in src
    assert "inline_asm" not in src, "All inline-PTX helpers must live in kernels/common/cute_ptx_math.py"

    tree = ast.parse(src)
    forbidden_roots = ("gdn", "gemma4", "qwen35", "qwen38", "integrations")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                for bad in forbidden_roots:
                    assert f".{bad}" not in alias.name
        elif isinstance(node, ast.ImportFrom) and node.module:
            for bad in forbidden_roots:
                assert bad not in node.module.split("."), f"Acyclic violation: {node.module}"


@pytest.mark.contract
@pytest.mark.kernel
def test_glm5_indexer_cpu_input_validation() -> None:
    q = torch.randn(4, 32, 128, dtype=torch.bfloat16)
    k = torch.randn(4, 128, dtype=torch.bfloat16)
    w = torch.randn(4, 32, dtype=torch.float32)
    with pytest.raises(ValueError, match="CUDA"):
        glm5_indexer_scores_and_topk_contiguous(q, k, w, top_k=16)


# ============================================================================
# Gate 1: Exact 0-ULP Equality across P, D, F, Chunks, Varlen, Ties, Graphs
# ============================================================================


@pytest.mark.gpu
@pytest.mark.kernel
@pytest.mark.gate1
@pytest.mark.parametrize("seq_len", [1, 17, 129, 513, 2049, 4097])
@pytest.mark.parametrize("top_k", [17, 129, 2048])
def test_gate1_pdf_zero_ulp_lengths_and_arbitrary_topk(seq_len: int, top_k: int) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    device = torch.device("cuda", torch.cuda.current_device())
    q, k, w = _make_inputs(seq_len, seq_len, device=device, seed=100 + seq_len + top_k)

    # 1. Contiguous prefill P (return_scores=False slabbed O(L) path)
    sc_none, tk_p_slab = glm5_indexer_scores_and_topk_contiguous(
        q, k, w, top_k=top_k, return_scores=False
    )
    assert sc_none is None
    n_vis_all = torch.arange(1, seq_len + 1, device=device, dtype=torch.int32)
    _assert_canonical_topk(tk_p_slab, n_vis_all, top_k)

    # 2. Contiguous training forward F with explicit cu_seqlens + return_scores=True (for <= 2049)
    cu = torch.tensor([0, seq_len], device=device, dtype=torch.int32)
    need_scores = seq_len <= 2049
    sc_f, tk_f = glm5_indexer_scores_and_topk_contiguous(
        q, k, w, top_k=top_k, cu_seqlens_q=cu, cu_seqlens_k=cu, return_scores=need_scores
    )
    assert torch.equal(tk_p_slab, tk_f), f"P vs F topk mismatch at T={seq_len}, top_k={top_k}"

    # 3. Paged decode D on shuffled k_cache (block_size=16 and non-aligned block_size=7 on <= 513)
    block_sizes = (16, 64, 7) if seq_len <= 513 else (16,)
    for bs in block_sizes:
        k_cache, bt, seq_lens = _build_shuffled_paged_cache([k], block_size=bs, seed=seq_len + bs)
        q_pos = torch.arange(seq_len, device=device, dtype=torch.int32)
        tk_d = glm5_indexer_topk_paged(
            q, k_cache, w, bt, seq_lens, q_positions=q_pos, top_k=top_k
        )
        assert torch.equal(tk_p_slab, tk_d), (
            f"P vs D topk mismatch at T={seq_len}, top_k={top_k}, block_size={bs}"
        )
        if need_scores:
            sc_d = glm5_indexer_scores_paged(q, k_cache, w, bt, seq_lens, q_positions=q_pos)
            vis = torch.arange(seq_len, device=device)[None, :] <= q_pos[:, None]
            assert _diff_bits_f32(sc_f[vis], sc_d[:, :seq_len][vis]) == 0, (
                f"P vs D score 0-ULP mismatch at T={seq_len}, block_size={bs}"
            )


@pytest.mark.gpu
@pytest.mark.kernel
@pytest.mark.gate1
def test_gate1_chunked_prefill_splits_zero_ulp() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    device = torch.device("cuda", torch.cuda.current_device())
    seq_len = 4097
    top_k = 2048
    q, k, w = _make_inputs(seq_len, seq_len, device=device, seed=2026)

    _, tk_full = glm5_indexer_scores_and_topk_contiguous(q, k, w, top_k=top_k, return_scores=False)

    # Split into arbitrary non-128-aligned chunks
    bounds = [0, 17, 129, 1025, 2049, 2561, 4097]
    k_cache, bt, _ = _build_shuffled_paged_cache([k], block_size=16, seed=314)
    for start, end in zip(bounds[:-1], bounds[1:]):
        q_pos = torch.arange(start, end, device=device, dtype=torch.int64)  # test int64 q_positions
        _, tk_chunk = glm5_indexer_scores_and_topk_contiguous(
            q[start:end],
            k[:end],
            w[start:end],
            top_k=top_k,
            q_positions=q_pos,
            return_scores=False,
        )
        assert torch.equal(tk_chunk, tk_full[start:end]), f"Contiguous chunk [{start},{end}) mismatch"

        # Same chunk over paged k_cache
        seq_lens_chunk = torch.tensor([end], device=device, dtype=torch.int32)
        tk_paged_chunk = glm5_indexer_topk_paged(
            q[start:end],
            k_cache,
            w[start:end],
            bt,
            seq_lens_chunk,
            q_positions=q_pos,
            top_k=top_k,
        )
        assert torch.equal(tk_paged_chunk, tk_full[start:end]), f"Paged chunk [{start},{end}) mismatch"


@pytest.mark.gpu
@pytest.mark.kernel
@pytest.mark.gate1
@pytest.mark.parametrize("batch_size", [1, 8, 16])
def test_gate1_mixed_length_batched_paged_decode_zero_ulp(batch_size: int) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    device = torch.device("cuda", torch.cuda.current_device())
    pool_lens = [1, 17, 129, 513, 2048, 2049, 2561, 4097, 3, 65, 257, 1025, 2100, 3001, 3585, 4095]
    lens = pool_lens[:batch_size]
    top_k = 2048

    q_rows = []
    w_rows = []
    k_seqs = []
    ref_topk = []
    ref_scores = []
    for b, slen in enumerate(lens):
        q_b, k_b, w_b = _make_inputs(1, slen, device=device, seed=500 + b * 31)
        q_pos_b = torch.tensor([slen - 1], device=device, dtype=torch.int32)
        sc_b, tk_b = glm5_indexer_scores_and_topk_contiguous(
            q_b, k_b, w_b, top_k=top_k, q_positions=q_pos_b, return_scores=True
        )
        q_rows.append(q_b)
        w_rows.append(w_b)
        k_seqs.append(k_b)
        ref_topk.append(tk_b[0])
        ref_scores.append(sc_b[0])

    q_batched = torch.cat(q_rows, dim=0)
    w_batched = torch.cat(w_rows, dim=0)
    k_cache, bt, seq_lens = _build_shuffled_paged_cache(k_seqs, block_size=16, seed=777 + batch_size)

    tk_batched = glm5_indexer_topk_paged(
        q_batched, k_cache, w_batched, bt, seq_lens, q_positions=None, top_k=top_k
    )
    sc_batched = glm5_indexer_scores_paged(
        q_batched, k_cache, w_batched, bt, seq_lens, q_positions=None
    )
    _assert_canonical_topk(tk_batched, seq_lens, top_k)

    for b, slen in enumerate(lens):
        assert torch.equal(tk_batched[b], ref_topk[b]), (
            f"Batch B={batch_size} row {b} (len={slen}) topk diverged from standalone P"
        )
        assert _diff_bits_f32(sc_batched[b, :slen], ref_scores[b]) == 0, (
            f"Batch B={batch_size} row {b} (len={slen}) score 0-ULP diverged from standalone P"
        )


@pytest.mark.gpu
@pytest.mark.kernel
@pytest.mark.gate1
def test_gate1_multidoc_packed_cu_seqlens_zero_ulp() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    device = torch.device("cuda", torch.cuda.current_device())
    # Non-aligned lengths + empty doc to exercise Q-tile doc boundaries & binary search
    doc_lens = [17, 129, 0, 2049, 513, 2561]
    top_k = 129

    qs, ks, ws = [], [], []
    standalone_tk = []
    standalone_sc = []
    for idx, dl in enumerate(doc_lens):
        if dl == 0:
            continue
        qi, ki, wi = _make_inputs(dl, dl, device=device, seed=900 + idx * 17)
        qs.append(qi)
        ks.append(ki)
        ws.append(wi)
        sc_i, tk_i = glm5_indexer_scores_and_topk_contiguous(
            qi, ki, wi, top_k=top_k, return_scores=True
        )
        standalone_tk.append(tk_i)
        standalone_sc.append(sc_i)

    q_pack = torch.cat(qs, dim=0)
    k_pack = torch.cat(ks, dim=0)
    w_pack = torch.cat(ws, dim=0)
    cu = [0]
    for dl in doc_lens:
        cu.append(cu[-1] + dl)
    cu_t = torch.tensor(cu, device=device, dtype=torch.int32)

    sc_pack, tk_pack_sc = glm5_indexer_scores_and_topk_contiguous(
        q_pack, k_pack, w_pack, top_k=top_k, cu_seqlens_q=cu_t, cu_seqlens_k=cu_t, return_scores=True
    )
    _, tk_pack_slab = glm5_indexer_scores_and_topk_contiguous(
        q_pack, k_pack, w_pack, top_k=top_k, cu_seqlens_q=cu_t, cu_seqlens_k=cu_t, return_scores=False
    )
    assert torch.equal(tk_pack_sc, tk_pack_slab)

    off = 0
    non_empty_idx = 0
    for dl in doc_lens:
        if dl == 0:
            continue
        assert torch.equal(tk_pack_slab[off : off + dl], standalone_tk[non_empty_idx]), (
            f"Packed doc {non_empty_idx} (len={dl}) topk mismatch vs standalone"
        )
        vis = torch.arange(dl, device=device)[None, :] <= torch.arange(dl, device=device)[:, None]
        assert (
            _diff_bits_f32(
                sc_pack[off : off + dl, :dl][vis],
                standalone_sc[non_empty_idx][vis],
            )
            == 0
        ), f"Packed doc {non_empty_idx} (len={dl}) score 0-ULP mismatch vs standalone"
        off += dl
        non_empty_idx += 1

    # Also test asymmetric cu_seqlens_q != cu_seqlens_k (packed chunked prefill)
    q_sub = torch.cat([qs[0][-5:], qs[2][-11:]], dim=0)
    w_sub = torch.cat([ws[0][-5:], ws[2][-11:]], dim=0)
    k_sub = torch.cat([ks[0], ks[2]], dim=0)
    cu_q_sub = torch.tensor([0, 5, 16], device=device, dtype=torch.int32)
    cu_k_sub = torch.tensor([0, ks[0].shape[0], ks[0].shape[0] + ks[2].shape[0]], device=device, dtype=torch.int32)
    _, tk_asym = glm5_indexer_scores_and_topk_contiguous(
        q_sub, k_sub, w_sub, top_k=top_k, cu_seqlens_q=cu_q_sub, cu_seqlens_k=cu_k_sub, return_scores=False
    )
    assert torch.equal(tk_asym[:5], standalone_tk[0][-5:])
    assert torch.equal(tk_asym[5:], standalone_tk[2][-11:])


@pytest.mark.gpu
@pytest.mark.kernel
@pytest.mark.gate1
@pytest.mark.parametrize("top_k", [17, 129, 2048])
def test_gate1_exact_ties_and_all_zero_relu_deterministic(top_k: int) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    device = torch.device("cuda", torch.cuda.current_device())
    seq_len = 2561

    # Case A: All-zero ReLU scores (q = +1, k = -1 -> dot = -128 -> ReLU = 0.0) with negative weights!
    q_neg = torch.ones((seq_len, GLM5_INDEXER_HEADS, GLM5_INDEXER_HEAD_DIM), device=device, dtype=torch.bfloat16)
    k_neg = -torch.ones((seq_len, GLM5_INDEXER_HEAD_DIM), device=device, dtype=torch.bfloat16)
    w_neg = -torch.ones((seq_len, GLM5_INDEXER_HEADS), device=device, dtype=torch.float32) * (GLM5_INDEXER_HEADS**-0.5)

    _, tk_zero_c = glm5_indexer_scores_and_topk_contiguous(
        q_neg, k_neg, w_neg, top_k=top_k, return_scores=False
    )
    k_cache, bt, seq_lens = _build_shuffled_paged_cache([k_neg], block_size=16, seed=11)
    q_pos = torch.arange(seq_len, device=device, dtype=torch.int32)
    tk_zero_p = glm5_indexer_topk_paged(
        q_neg, k_cache, w_neg, bt, seq_lens, q_positions=q_pos, top_k=top_k
    )
    assert torch.equal(tk_zero_c, tk_zero_p)
    # Tie-break (score DESC, j ASC): on all-0.0 rows with n_vis > top_k, MUST select [0, 1, ..., top_k - 1]
    expected_full = torch.arange(top_k, device=device, dtype=torch.int32)
    assert torch.equal(tk_zero_c[-1], expected_full)
    assert torch.equal(tk_zero_c[top_k], expected_full)

    # Case B: Massive deliberate cutoff ties via repeating 7 distinct K vectors
    q_t, k_base, w_t = _make_inputs(33, 7, device=device, seed=888)
    k_rep = k_base.repeat((seq_len + 6) // 7, 1)[:seq_len].contiguous()
    q_pos_t = torch.linspace(top_k + 5, seq_len - 1, steps=33, device=device).to(torch.int32)

    sc_c, tk_c = glm5_indexer_scores_and_topk_contiguous(
        q_t, k_rep, w_t, top_k=top_k, q_positions=q_pos_t, return_scores=True
    )
    _, tk_c_slab = glm5_indexer_scores_and_topk_contiguous(
        q_t, k_rep, w_t, top_k=top_k, q_positions=q_pos_t, return_scores=False
    )
    k_cache2, bt2, sl2 = _build_shuffled_paged_cache([k_rep], block_size=16, seed=22)
    tk_p = glm5_indexer_topk_paged(
        q_t, k_cache2, w_t, bt2, sl2, q_positions=q_pos_t, top_k=top_k
    )
    assert torch.equal(tk_c, tk_c_slab)
    assert torch.equal(tk_c, tk_p)

    # Verify exact deterministic tie-break against CPU sort on the exact device scores!
    sc_cpu = sc_c.cpu()
    nv_cpu = (q_pos_t + 1).cpu().tolist()
    for i, nv in enumerate(nv_cpu):
        row = sc_cpu[i, :nv].tolist()
        pairs = [(-(0.0 if v == 0.0 else v), j) for j, v in enumerate(row)]
        pairs.sort()
        exp = torch.tensor(sorted(j for _, j in pairs[:top_k]), dtype=torch.int32)
        assert torch.equal(tk_c[i].cpu(), exp), f"Cutoff tie mismatch on row {i} (top_k={top_k})"


@pytest.mark.gpu
@pytest.mark.kernel
@pytest.mark.gate1
def test_gate1_general_shape_and_strided_cache_fallback_zero_ulp() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    device = torch.device("cuda", torch.cuda.current_device())
    seq_len, h_idx, d_idx, top_k = 300, 16, 64, 65
    q, k, w = _make_inputs(seq_len, seq_len, h_idx=h_idx, d_idx=d_idx, device=device, seed=404)

    sc_c, tk_c = glm5_indexer_scores_and_topk_contiguous(q, k, w, top_k=top_k, return_scores=True)
    _, tk_c_slab = glm5_indexer_scores_and_topk_contiguous(q, k, w, top_k=top_k, return_scores=False)
    assert torch.equal(tk_c, tk_c_slab)

    # Non-contiguous strided k_cache (slice of a wider unified cache tensor)
    block_size = 16
    num_blocks = (seq_len + block_size - 1) // block_size + 2
    wide_cache = torch.zeros((num_blocks, block_size, d_idx + 16), device=device, dtype=torch.bfloat16)
    k_cache_strided = wide_cache[:, :, :d_idx]
    perm = torch.randperm(num_blocks, device=device, dtype=torch.int32)
    bt = perm[: (seq_len + block_size - 1) // block_size].unsqueeze(0).contiguous()
    pos = torch.arange(seq_len, device=device, dtype=torch.int64)
    slots = bt[0, pos // block_size].to(torch.int64) * block_size + (pos % block_size)
    glm5_indexer_write_k_cache(k, k_cache_strided, slots)

    q_pos = torch.arange(seq_len, device=device, dtype=torch.int32)
    seq_lens = torch.tensor([seq_len], device=device, dtype=torch.int32)
    tk_p = glm5_indexer_topk_paged(
        q, k_cache_strided, w, bt, seq_lens, q_positions=q_pos, top_k=top_k
    )
    sc_p = glm5_indexer_scores_paged(q, k_cache_strided, w, bt, seq_lens, q_positions=q_pos)
    assert torch.equal(tk_c, tk_p)
    vis = torch.arange(seq_len, device=device)[None, :] <= q_pos[:, None]
    assert _diff_bits_f32(sc_c[vis], sc_p[:, :seq_len][vis]) == 0


@pytest.mark.gpu
@pytest.mark.kernel
@pytest.mark.gate1
def test_gate1_32k_long_context_memory_and_parity() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    device = torch.device("cuda", torch.cuda.current_device())
    seq_len = 32769  # 32K + 1 non-aligned! Full [32769, 32769] FP32 would be ~4,096 MiB!
    top_k = GLM5_INDEXER_DEFAULT_TOPK

    q, k, w = _make_inputs(seq_len, seq_len, device=device, seed=32769)
    # Warmup small call first so compilation caches don't skew peak memory delta
    glm5_indexer_scores_and_topk_contiguous(q[:32], k[:32], w[:32], top_k=16, return_scores=False)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(device)
    base_mem = torch.cuda.memory_allocated(device)

    sc_none, tk_32k = glm5_indexer_scores_and_topk_contiguous(
        q, k, w, top_k=top_k, return_scores=False
    )
    torch.cuda.synchronize()
    peak_delta_mib = (torch.cuda.max_memory_allocated(device) - base_mem) / (1024 * 1024)
    assert sc_none is None
    assert tk_32k.shape == (seq_len, top_k) and tk_32k.dtype == torch.int32
    print(f"  [32K+1 Memory] T={seq_len} peak_delta={peak_delta_mib:.1f} MiB (vs dense O(L^2)=4096.3 MiB)")
    # topk_out = 32769 * 2048 * 4 B = 256 MiB, slab <= 80 MiB -> must stay far below 4096 MiB!
    assert peak_delta_mib < 512.0, f"Peak memory delta too high ({peak_delta_mib:.1f} MiB): O(L^2) leak?"

    # Spot-check boundary rows (short row, crossover row 2048, mid row 16385, last row 32768)
    # against standalone paged decode (exact 0-ULP match!)
    k_cache, bt, seq_lens = _build_shuffled_paged_cache([k], block_size=64, seed=32769)
    probe_rows = torch.tensor([17, 2047, 2048, 16385, seq_len - 1], device=device, dtype=torch.int32)
    tk_probe = glm5_indexer_topk_paged(
        q[probe_rows], k_cache, w[probe_rows], bt, seq_lens, q_positions=probe_rows, top_k=top_k
    )
    assert torch.equal(tk_32k[probe_rows], tk_probe), "32K+1 slabbed prefill diverged from paged decode"
    _assert_canonical_topk(tk_probe, probe_rows + 1, top_k)


@pytest.mark.gpu
@pytest.mark.kernel
@pytest.mark.gate1
def test_gate1_cuda_graph_capture_and_changed_input_replay() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    device = torch.device("cuda", torch.cuda.current_device())
    top_k = 2048

    # ---- Graph A: write_k_cache + paged decode (B=16, changing q/k/w/seq_lens/slots!) ----
    batch_size = 16
    block_size = 16
    max_kv = 3072
    max_blocks = max_kv // block_size
    num_blocks = batch_size * max_blocks + 4

    q_buf, _, w_buf = _make_inputs(batch_size, 1, device=device, seed=1001)
    k_new_buf = torch.randn(batch_size, GLM5_INDEXER_HEAD_DIM, device=device, dtype=torch.bfloat16)
    k_cache_buf = torch.randn(
        num_blocks, block_size, GLM5_INDEXER_HEAD_DIM, device=device, dtype=torch.bfloat16
    ) * 0.5
    bt_buf = (
        torch.arange(batch_size * max_blocks, device=device, dtype=torch.int32)
        .view(batch_size, max_blocks)
        .contiguous()
    )
    seq_lens_buf = torch.tensor(
        [17, 129, 2048, 2049, 2500, 3000, 1, 513, 2200, 2900, 3071, 2050, 100, 2600, 2700, 2800],
        device=device,
        dtype=torch.int32,
    )
    # Write token at pos = seq_lens - 1 for even requests, and -1 (skip) for odd requests
    slot_map_buf = torch.where(
        (torch.arange(batch_size, device=device) % 2) == 0,
        bt_buf[torch.arange(batch_size, device=device), (seq_lens_buf - 1) // block_size].to(torch.int64)
        * block_size
        + ((seq_lens_buf - 1) % block_size).to(torch.int64),
        torch.full((batch_size,), -1, device=device, dtype=torch.int64),
    )

    # Warmup outside graph
    for _ in range(3):
        glm5_indexer_write_k_cache(k_new_buf, k_cache_buf, slot_map_buf)
        _ = glm5_indexer_topk_paged(q_buf, k_cache_buf, w_buf, bt_buf, seq_lens_buf, top_k=top_k)
    torch.cuda.synchronize()

    g_paged = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_paged):
        glm5_indexer_write_k_cache(k_new_buf, k_cache_buf, slot_map_buf)
        tk_graph_out = glm5_indexer_topk_paged(
            q_buf, k_cache_buf, w_buf, bt_buf, seq_lens_buf, top_k=top_k
        )

    # Mutate ALL inputs before replay!
    q_new, _, w_new = _make_inputs(batch_size, 1, device=device, seed=2002)
    q_buf.copy_(q_new)
    w_buf.copy_(w_new)
    k_new_buf.copy_(torch.randn_like(k_new_buf) * 0.8)
    seq_lens_buf.copy_(
        torch.tensor(
            [2999, 2049, 513, 3072, 17, 2561, 2048, 2100, 129, 2400, 2222, 1, 3001, 2055, 50, 2900],
            device=device,
            dtype=torch.int32,
        )
    )
    slot_map_buf.copy_(
        bt_buf[torch.arange(batch_size, device=device), (seq_lens_buf - 1) // block_size].to(torch.int64)
        * block_size
        + ((seq_lens_buf - 1) % block_size).to(torch.int64)
    )
    k_cache_eager = k_cache_buf.clone()

    g_paged.replay()
    torch.cuda.synchronize()

    glm5_indexer_write_k_cache(k_new_buf, k_cache_eager, slot_map_buf)
    tk_eager = glm5_indexer_topk_paged(
        q_buf, k_cache_eager, w_buf, bt_buf, seq_lens_buf, top_k=top_k
    )
    assert torch.equal(k_cache_buf, k_cache_eager)
    assert torch.equal(tk_graph_out, tk_eager), "Paged CUDA Graph replay diverged from eager"

    # ---- Graph B: contiguous varlen prefill (return_scores=False) ----
    t_pack = 2561
    qc_buf, kc_buf, wc_buf = _make_inputs(t_pack, t_pack, device=device, seed=3003)
    cu_buf = torch.tensor([0, 512, 2561], device=device, dtype=torch.int32)
    for _ in range(3):
        glm5_indexer_scores_and_topk_contiguous(
            qc_buf, kc_buf, wc_buf, top_k=129, cu_seqlens_q=cu_buf, cu_seqlens_k=cu_buf, return_scores=False
        )
    torch.cuda.synchronize()

    g_contig = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_contig):
        _, tk_c_graph = glm5_indexer_scores_and_topk_contiguous(
            qc_buf, kc_buf, wc_buf, top_k=129, cu_seqlens_q=cu_buf, cu_seqlens_k=cu_buf, return_scores=False
        )

    qc_new, kc_new, wc_new = _make_inputs(t_pack, t_pack, device=device, seed=4004)
    qc_buf.copy_(qc_new)
    kc_buf.copy_(kc_new)
    wc_buf.copy_(wc_new)
    cu_buf.copy_(torch.tensor([0, 129, 2561], device=device, dtype=torch.int32))

    g_contig.replay()
    torch.cuda.synchronize()

    _, tk_c_eager = glm5_indexer_scores_and_topk_contiguous(
        qc_buf, kc_buf, wc_buf, top_k=129, cu_seqlens_q=cu_buf, cu_seqlens_k=cu_buf, return_scores=False
    )
    assert torch.equal(tk_c_graph, tk_c_eager), "Contiguous varlen CUDA Graph replay diverged"


# ============================================================================
# Gate 2: Exact Parity vs FP32 PyTorch Reference on Tie-Free Inputs
# ============================================================================


@pytest.mark.gpu
@pytest.mark.kernel
@pytest.mark.gate2
@pytest.mark.parametrize(
    "seq_len,top_k",
    [(17, 17), (129, 17), (513, 129), (2049, 129), (2049, 2048), (4097, 2048)],
)
def test_gate2_fp32_reference_fidelity(seq_len: int, top_k: int) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    device = torch.device("cuda", torch.cuda.current_device())
    # Add positive bias to weights + Q/K so scores are strictly positive and tie-free
    g = torch.Generator(device="cpu").manual_seed(7000 + seq_len + top_k)
    q = (torch.randn((seq_len, GLM5_INDEXER_HEADS, GLM5_INDEXER_HEAD_DIM), generator=g) * 0.5 + 0.15).to(
        torch.bfloat16
    ).to(device)
    k = (torch.randn((seq_len, GLM5_INDEXER_HEAD_DIM), generator=g) * 0.5 + 0.15).to(
        torch.bfloat16
    ).to(device)
    w = (
        (torch.rand((seq_len, GLM5_INDEXER_HEADS), generator=g) + 0.25)
        * (GLM5_INDEXER_HEADS**-0.5)
    ).to(device)

    sc_ref, tk_ref = _fp32_ref_scores_and_topk(q, k, w, top_k=top_k)
    sc_cand, tk_cand = glm5_indexer_scores_and_topk_contiguous(
        q, k, w, top_k=top_k, return_scores=True
    )
    _, tk_slab = glm5_indexer_scores_and_topk_contiguous(
        q, k, w, top_k=top_k, return_scores=False
    )
    assert torch.equal(tk_cand, tk_slab)

    vis = torch.arange(seq_len, device=device)[None, :] <= torch.arange(seq_len, device=device)[:, None]
    diff = (sc_cand[vis] - sc_ref[vis]).abs()
    max_diff = float(diff.max().item())
    mean_diff = float(diff.mean().item())
    cos = float(F.cosine_similarity(sc_cand[vis].reshape(-1), sc_ref[vis].reshape(-1), dim=0).item())
    match_rate = float((tk_cand == tk_ref).float().mean().item())

    assert max_diff <= 1e-4, f"max_score_diff={max_diff:.3e} > 1e-4"
    assert mean_diff <= 1e-5, f"mean_score_diff={mean_diff:.3e} > 1e-5"
    assert cos >= 0.999999, f"cosine={cos:.8f} < 0.999999"
    assert match_rate == 1.0, f"top-k exact match rate {match_rate:.6f} != 1.0"
    print(
        f"  [Gate 2 T={seq_len}, K={top_k}] max_diff={max_diff:.3e}, "
        f"mean_diff={mean_diff:.3e}, cos={cos:.8f}, topk_match={match_rate*100:.1f}%"
    )


# ============================================================================
# Gate 3: SM100 L0 Latency Benchmark (Contiguous Prefill + Paged Decode)
# ============================================================================


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.kernel
def test_gate3_l0_latency_prefill_and_decode() -> None:
    if not torch.cuda.is_available() or not is_sm100():
        pytest.skip("SM100/B200 CUDA required")
    device = torch.device("cuda", torch.cuda.current_device())
    top_k = GLM5_INDEXER_DEFAULT_TOPK
    sm_scale = GLM5_INDEXER_HEAD_DIM**-0.5

    # Optional cuDNN FE DSA indexer baseline (veomni uses cudnn.DSA.indexer_forward_wrapper + topk)
    cudnn_dsa = None
    try:
        from cudnn import DSA as _cudnn_dsa

        cudnn_dsa = _cudnn_dsa
    except Exception:
        cudnn_dsa = None

    print("\n=== GLM-5 Indexer Gate 3 L0 Latency (SM100) ===")
    for seq_len in (2048, 8192, 16384):
        q, k, w = _make_inputs(seq_len, seq_len, device=device, seed=seq_len)
        for _ in range(3):
            _, tk = glm5_indexer_scores_and_topk_contiguous(q, k, w, top_k=top_k, return_scores=False)
        torch.cuda.synchronize()
        iters = 20
        s_ev, e_ev = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s_ev.record()
        for _ in range(iters):
            _, tk = glm5_indexer_scores_and_topk_contiguous(q, k, w, top_k=top_k, return_scores=False)
        e_ev.record()
        torch.cuda.synchronize()
        our_ms = s_ev.elapsed_time(e_ev) / iters
        assert tk.shape == (seq_len, top_k)

        base_str = "n/a"
        if cudnn_dsa is not None:
            q4 = q.unsqueeze(0)
            k4 = k.unsqueeze(0).unsqueeze(2)
            w3 = w.unsqueeze(0).to(torch.bfloat16)
            for _ in range(3):
                sc_c = cudnn_dsa.indexer_forward_wrapper(
                    q4, k4, w3, ratio=1, qhead_per_kv_head=GLM5_INDEXER_HEADS, sm_scale=sm_scale
                )["scores"]
                _ = sc_c.topk(min(top_k, seq_len), dim=-1)
            torch.cuda.synchronize()
            s_ev.record()
            for _ in range(iters):
                sc_c = cudnn_dsa.indexer_forward_wrapper(
                    q4, k4, w3, ratio=1, qhead_per_kv_head=GLM5_INDEXER_HEADS, sm_scale=sm_scale
                )["scores"]
                _ = sc_c.topk(min(top_k, seq_len), dim=-1)
            e_ev.record()
            torch.cuda.synchronize()
            base_tot_ms = s_ev.elapsed_time(e_ev) / iters

            s_ev.record()
            for _ in range(iters):
                _ = cudnn_dsa.indexer_forward_wrapper(
                    q4, k4, w3, ratio=1, qhead_per_kv_head=GLM5_INDEXER_HEADS, sm_scale=sm_scale
                )["scores"]
            e_ev.record()
            torch.cuda.synchronize()
            base_sc_ms = s_ev.elapsed_time(e_ev) / iters
            base_str = (
                f"cudnn_total={base_tot_ms:.3f} ms (scores={base_sc_ms:.3f} ms), "
                f"speedup={base_tot_ms / our_ms:.2f}x"
            )
        print(f"  Prefill S={seq_len:5d} (top_k={top_k}): ours={our_ms:.3f} ms | {base_str}")

    s_kv = 8192
    block_size = 16
    for batch_size in (1, 16, 64):
        blks_per_req = s_kv // block_size
        total_blks = batch_size * blks_per_req
        k_cache = torch.randn(
            total_blks, block_size, GLM5_INDEXER_HEAD_DIM, device=device, dtype=torch.bfloat16
        )
        bt = torch.arange(total_blks, device=device, dtype=torch.int32).view(batch_size, blks_per_req)
        q_d, _, w_d = _make_inputs(batch_size, 1, device=device, seed=8192 + batch_size)
        seq_lens = torch.full((batch_size,), s_kv, device=device, dtype=torch.int32)
        for _ in range(5):
            tk_d = glm5_indexer_topk_paged(q_d, k_cache, w_d, bt, seq_lens, top_k=top_k)
        torch.cuda.synchronize()
        iters = 30
        s_ev, e_ev = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s_ev.record()
        for _ in range(iters):
            tk_d = glm5_indexer_topk_paged(q_d, k_cache, w_d, bt, seq_lens, top_k=top_k)
        e_ev.record()
        torch.cuda.synchronize()
        eager_us = s_ev.elapsed_time(e_ev) / iters * 1000.0

        # CUDA Graph replay device latency (matches vLLM FULL_AND_PIECEWISE decode regime)
        g_dec = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_dec):
            tk_g = glm5_indexer_topk_paged(q_d, k_cache, w_d, bt, seq_lens, top_k=top_k)
        for _ in range(5):
            g_dec.replay()
        torch.cuda.synchronize()
        s_ev.record()
        for _ in range(iters):
            g_dec.replay()
        e_ev.record()
        torch.cuda.synchronize()
        graph_us = s_ev.elapsed_time(e_ev) / iters * 1000.0
        assert torch.equal(tk_g, tk_d)
        assert tk_d.shape == (batch_size, top_k)
        print(
            f"  Decode  B={batch_size:2d}, S_kv={s_kv} (bs={block_size}): "
            f"graph={graph_us:5.1f} us | eager={eager_us:5.1f} us"
        )


@pytest.mark.gpu
@pytest.mark.kernel
@pytest.mark.gate1
def test_radix_topk_zero_and_min_bucket_no_underflow() -> None:
    """Regression: Pass 1/2/3 must not underflow Uint32 tau on min-bucket (u==0) or all-tie rows."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    device = torch.device("cuda", torch.cuda.current_device())
    from invariant_kernel.kernels.glm5.indexer import _run_radix_topk

    n_vis_len = 64
    top_k = 16
    # Row 0: all +0.0 / -0.0 ties
    # Row 1: all -inf
    # Row 2: min-bucket u == 0 (0xFFFFFFFF raw bits) mixed with positive scores (has_low10 == 0 in b1=0)
    # Row 3: min-bucket u in 0..1023 (has_low10 == 1 in prefix22 == 0, triggers Pass 3 tau == 0)
    # Row 4: exact bucket-boundary cnt1 == rem1 at b1 == 1 and b1 == 0x400
    raw = torch.zeros((5, n_vis_len), device=device, dtype=torch.int32)
    # Row 0: alternating +0.0 and -0.0
    raw[0, 1::2] = -2147483648  # 0x80000000 (-0.0)
    # Row 1: all -inf (0xFF800000)
    raw[1].fill_(-8388608)
    # Row 2: 6 finite positive floats + 58 min-bucket u==0 entries (0xFFFFFFFF -> -1 int32)
    raw[2].fill_(-1)
    pos_bits = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], device=device, dtype=torch.float32).view(torch.int32)
    raw[2, [3, 11, 19, 27, 35, 43]] = pos_bits
    # Row 3: 4 finite positive + 4 entries with u in {1, 2, 3, 4} (prefix22==0, low10!=0) + 56 entries u==0
    raw[3].fill_(-1)
    raw[3, [2, 10, 18, 26]] = pos_bits[:4]
    # ~u for u in {1, 2, 3, 4}: bits = -1 - u
    raw[3, [5, 13, 21, 29]] = torch.tensor([-2, -3, -4, -5], device=device, dtype=torch.int32)
    # Row 4: exact cnt1 == rem1 at b1=0x400 (16 positive 1.0 values) + 48 zeros
    raw[4].zero_()
    one_bits = torch.tensor([1.0], device=device, dtype=torch.float32).view(torch.int32).item()
    raw[4, 0:32:2] = one_bits

    scores = raw.view(torch.float32)
    n_vis = torch.full((5,), n_vis_len, device=device, dtype=torch.int32)
    out = torch.full((5, top_k), -99, device=device, dtype=torch.int32)
    _run_radix_topk(scores, n_vis, out, q_start=0, m_slab=5, top_k=top_k)

    # Verify against exact _f32_to_ordered_u32 reference ordering
    raw_cpu = raw.cpu().tolist()
    out_cpu = out.cpu().tolist()
    for r in range(5):
        keys = []
        for j, bits in enumerate(raw_cpu[r]):
            u32 = bits & 0xFFFFFFFF
            canon = 0 if (u32 & 0x7FFFFFFF) == 0 else u32
            ordered = ((~canon) & 0xFFFFFFFF) if (canon & 0x80000000) else (canon ^ 0x80000000)
            keys.append((-ordered, j))
        keys.sort()
        expected = sorted(j for _, j in keys[:top_k])
        assert out_cpu[r] == expected, f"Row {r} radix topk mismatch: got={out_cpu[r]} exp={expected}"


@pytest.mark.gpu
@pytest.mark.kernel
@pytest.mark.gate1
def test_packed_varlen_max_doc_kv_slab_0ulp() -> None:
    """Packed multi-doc return_scores=False uses max_doc_kv slab width and matches return_scores=True at 0-ULP."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    device = torch.device("cuda", torch.cuda.current_device())
    # 4 packed docs of lengths [2100, 1500, 2300, 1800] (total t_kv=7700, max_doc_kv=2300)
    doc_lens = [2100, 1500, 2300, 1800]
    t_total = sum(doc_lens)
    cu = torch.tensor([0, 2100, 3600, 5900, t_total], device=device, dtype=torch.int32)
    q, k, w = _make_inputs(t_total, t_total, device=device, seed=9101)
    top_k = 128

    _, tk_ref = glm5_indexer_scores_and_topk_contiguous(
        q, k, w, top_k=top_k, cu_seqlens_q=cu, cu_seqlens_k=cu, return_scores=True
    )
    _, tk_slab = glm5_indexer_scores_and_topk_contiguous(
        q, k, w, top_k=top_k, cu_seqlens_q=cu, cu_seqlens_k=cu, return_scores=False
    )
    _, tk_explicit = glm5_indexer_scores_and_topk_contiguous(
        q, k, w, top_k=top_k, cu_seqlens_q=cu, cu_seqlens_k=cu, return_scores=False, max_seqlen_k=max(doc_lens)
    )
    assert torch.equal(tk_slab, tk_ref), "Packed return_scores=False diverged from return_scores=True"
    assert torch.equal(tk_explicit, tk_ref), "Packed max_seqlen_k diverged from return_scores=True"

