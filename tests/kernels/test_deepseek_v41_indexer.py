# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Tests for DeepSeek-V4.1-Flash Two-Level Lightning Indexer, Compressor & kv_round.

Covers:
- Pure-CPU `@pytest.mark.contract` static hygiene, acyclic dependency, Decision 0011,
  64-bit addressing, license header, and CPU arithmetic/oracle contracts.
- Gate 1 (exact `0-ULP` P == D == F & `TP=1 == TP=2 == TP=4 == TP=8`):
  - `kv_round` (`round_window_kv_fp8`, `round_compress_kv_fp4`, `round_index_act_fp4`)
    exact `0-ULP` match vs independent pure-PyTorch IEEE oracles, `/tmp/dsv41_ref/kernel.py`,
    and VeOmni `kv_round` kernels (including all 7 E2M1 ties-to-even midpoints, `-0.0`
    signbit preservation, `>448` clamp, all-zero blocks, `enable_kv_round=False`, and STE
    autograd backward).
  - Softmax-Gated KV Compressor (`ratio=1` L20, `ratio=2` L2/8/14): `0-ULP` parity across
    full forward, packed multi-doc `cu_seqlens`/`position_ids` (odd + even doc lengths),
    arbitrary chunked prefill splits, single-token decode with partial-group state and `-1`
    padding slots, CUDA Graph capture + changed-input replay, and autograd backward vs
    independent FP64/FP32 PyTorch oracle.
  - Two-Level Lightning Indexer (L20 candidate source + L24/28/32/36 candidate-filtered):
    exact `0-ULP` parity across `T={1, 2, 17, 129, 513, 1025, 2049, 4097}`, `top_k={17, 129, 512}`,
    `compress_ratio={1, 2}`, `index_offset={0, 128}`, paged `block_size={16, 64, 256, 7}`,
    packed multi-doc `cu_seqlens` (with `range_starts % 8 != 0` doc-local candidate block
    alignment), Level-1 pruning at `S=17000 > 16384`, deliberate exact ties / `-0.0` /
    all-zero ReLU / `n_vis == 0`, canonical 8-leaf binary-tree reduction (`TP=1 == 2 == 4 == 8`
    single-GPU simulated + real 2-GPU `torch.distributed` NCCL/SymmP2P), CUDA Graph capture +
    changed-input replay for Level-1 & Level-2 paged decode, `uint16` Pass-2 activation
    checkpointing skip, and SM100 differentiable student-score backward vs FP64/FP32 oracle.
- Gate 2 fidelity vs independent FP32 PyTorch reference on tie-free inputs.
"""

from __future__ import annotations

import ast
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from invariant_kernel.kernels.common.arch import is_sm100
from invariant_kernel.kernels.deepseek_v41.compressor import (
    DSV41_COMPRESSOR_CHUNK_K,
    DSV41_COMPRESS_KV_FP4_BLOCK,
    DSV41_FP4_E4M3_AMAX_FLOOR,
    DSV41_FP4_MAX,
    DSV41_FP4_UE8M0_AMAX_FLOOR,
    DSV41_FP8_AMAX_FLOOR,
    DSV41_FP8_MAX,
    DSV41_INDEX_ACT_FP4_BLOCK,
    DSV41_NORM_EPS,
    DSV41_WINDOW_KV_FP8_BLOCK,
    dsv41_build_compressor_group_starts,
    dsv41_compressor_chunked_prefill_step,
    dsv41_compressor_decode_step,
    dsv41_compressor_forward,
    dsv41_compressor_linear,
    dsv41_compressor_pool_softmax,
    dsv41_compressor_rms_norm,
    round_compress_kv_fp4,
    round_index_act_fp4,
    round_window_kv_fp8,
)
from invariant_kernel.kernels.deepseek_v41.indexer import (
    DSV41_CANDIDATE_BLOCK_SIZE,
    DSV41_CANDIDATE_TOPK_BLOCKS,
    DSV41_INDEX_HEAD_DIM,
    DSV41_INDEX_N_HEADS,
    DSV41_INDEX_SOFTMAX_SCALE,
    DSV41_INDEX_TOPK,
    DSV41_INDEXER_UINT16_MAX_SEQ_LEN,
    DSV41_INDEXER_UINT16_SENTINEL,
    Dsv41IndexerPass2Cache,
    dsv41_can_pack_topk_uint16,
    dsv41_candidate_blocks_to_mask,
    dsv41_fp32_tree_reduce,
    dsv41_indexer_pass2_cache_context,
    dsv41_indexer_scores_and_topk_contiguous,
    dsv41_indexer_scores_paged,
    dsv41_indexer_student_scores,
    dsv41_indexer_topk_paged,
    dsv41_indexer_write_k_cache,
    dsv41_mask_to_candidate_blocks,
    dsv41_pack_topk_indices_uint16,
    dsv41_select_candidate_blocks,
    dsv41_unpack_topk_indices_int32,
    get_active_indexer_pass2_cache,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
COMPRESSOR_PATH = REPO_ROOT / "src/invariant_kernel/kernels/deepseek_v41/compressor.py"
INDEXER_PATH = REPO_ROOT / "src/invariant_kernel/kernels/deepseek_v41/indexer.py"
TEST_PATH = Path(__file__).resolve()


# ---------------------------------------------------------------------------
# Independent Pure-PyTorch Oracles & Helpers
# ---------------------------------------------------------------------------


def _diff_bits_bf16(a: torch.Tensor, b: torch.Tensor) -> int:
    assert a.shape == b.shape and a.dtype is torch.bfloat16 and b.dtype is torch.bfloat16
    return int((a.contiguous().view(torch.int16) != b.contiguous().view(torch.int16)).sum().item())


def _diff_bits_f32(a: torch.Tensor, b: torch.Tensor) -> int:
    assert a.shape == b.shape and a.dtype is torch.float32 and b.dtype is torch.float32
    return int((a.contiguous().view(torch.int32) != b.contiguous().view(torch.int32)).sum().item())


def _oracle_round_fp8_ue8m0(x: torch.Tensor, block_size: int = 32) -> torch.Tensor:
    """Independent pure-PyTorch oracle for 1x32 UE8M0 FP8 round-trip."""
    orig_dtype = x.dtype
    orig_shape = x.shape
    xf = x.reshape(-1, block_size).to(torch.float32)
    amax = xf.abs().amax(dim=-1, keepdim=True).clamp(min=DSV41_FP8_AMAX_FLOOR)
    scale = torch.pow(2.0, torch.ceil(torch.log2(amax / DSV41_FP8_MAX)))
    q = (xf / scale).clamp(-DSV41_FP8_MAX, DSV41_FP8_MAX).to(torch.float8_e4m3fn)
    return (q.to(torch.float32) * scale).to(orig_dtype).reshape(orig_shape)


def _oracle_quant_e2m1_ties_to_even(y: torch.Tensor) -> torch.Tensor:
    """Independent pure-PyTorch scalar-level IEEE round-to-nearest-even FP4 E2M1."""
    neg_sign = (y.contiguous().view(torch.int32) < 0)
    ay = y.abs()
    # Grid: {0, 0.5, 1, 1.5, 2, 3, 4, 6}
    # Even-mantissa ties: 0.25->0, 0.75->1, 1.25->1, 1.75->2, 2.5->2, 3.5->4, 5.0->4
    q = torch.where(ay <= 0.25, torch.zeros_like(ay),
        torch.where(ay < 0.75, torch.full_like(ay, 0.5),
        torch.where(ay <= 1.25, torch.ones_like(ay),
        torch.where(ay < 1.75, torch.full_like(ay, 1.5),
        torch.where(ay <= 2.5, torch.full_like(ay, 2.0),
        torch.where(ay < 3.5, torch.full_like(ay, 3.0),
        torch.where(ay <= 5.0, torch.full_like(ay, 4.0),
                    torch.full_like(ay, 6.0))))))))
    return torch.where(neg_sign, -q, q)


def _oracle_round_fp4(
    x: torch.Tensor, *, block_size: int, use_e4m3_scale: bool
) -> torch.Tensor:
    """Independent pure-PyTorch oracle for FP4 (E4M3 1x16 or UE8M0 1x32) round-trip."""
    orig_dtype = x.dtype
    orig_shape = x.shape
    xf = x.reshape(-1, block_size).to(torch.float32)
    if use_e4m3_scale:
        amax = xf.abs().amax(dim=-1, keepdim=True).clamp(min=DSV41_FP4_E4M3_AMAX_FLOOR)
        scale = (amax / DSV41_FP4_MAX).clamp(max=DSV41_FP8_MAX).to(torch.float8_e4m3fn).to(torch.float32)
    else:
        amax = xf.abs().amax(dim=-1, keepdim=True).clamp(min=DSV41_FP4_UE8M0_AMAX_FLOOR)
        raw_scale = amax / DSV41_FP4_MAX
        exp = torch.ceil(torch.log2(raw_scale)).clamp(min=-127.0, max=127.0)
        scale = torch.pow(2.0, exp)
    q = _oracle_quant_e2m1_ties_to_even(xf / scale)
    return (q * scale).to(orig_dtype).reshape(orig_shape)


def _oracle_compressor_packed(
    x: torch.Tensor,
    wkv: torch.Tensor,
    wgate: torch.Tensor | None,
    norm_w: torch.Tensor,
    cu_seqlens: torch.Tensor,
    *,
    ratio: int,
    eps: float = DSV41_NORM_EPS,
) -> torch.Tensor:
    """Independent pure-PyTorch FP64/FP32 oracle for packed compressor forward."""
    docs: list[torch.Tensor] = []
    cu = cu_seqlens.cpu().tolist()
    for d in range(len(cu) - 1):
        s, e = cu[d], cu[d + 1]
        xd = x[s:e]
        if ratio == 1:
            kv = F.linear(xd.to(torch.float64), wkv.to(torch.float64)).to(x.dtype)
            if kv.shape[0] > 0:
                yf = kv.to(torch.float64)
                rstd = torch.rsqrt(yf.pow(2).mean(dim=-1, keepdim=True) + eps)
                docs.append((yf * rstd * norm_w.to(torch.float64)).to(x.dtype))
        else:
            assert wgate is not None
            n_grp = (e - s) // ratio
            if n_grp == 0:
                continue
            xd_trim = xd[: n_grp * ratio].to(torch.float64)
            kv = F.linear(xd_trim, wkv.to(torch.float64)).view(n_grp, ratio, -1)
            sc = F.linear(xd_trim, wgate.to(torch.float64)).view(n_grp, ratio, -1)
            p = torch.softmax(sc, dim=1)
            pooled = (kv * p).sum(dim=1).to(x.dtype)
            pf = pooled.to(torch.float64)
            rstd = torch.rsqrt(pf.pow(2).mean(dim=-1, keepdim=True) + eps)
            docs.append((pf * rstd * norm_w.to(torch.float64)).to(x.dtype))
    if not docs:
        return torch.empty((0, int(wkv.shape[0])), device=x.device, dtype=x.dtype)
    return torch.cat(docs, dim=0)


def _oracle_indexer_scores_and_topk(
    q: torch.Tensor,
    k: torch.Tensor,
    weights: torch.Tensor,
    top_k: int,
    *,
    sm_scale: float = 1.0,
    weight_scale: float = 1.0,
    n_vis: torch.Tensor | None = None,
    doc_k_start: torch.Tensor | None = None,
    index_offset: int = 0,
    candidate_blocks: torch.Tensor | None = None,
    candidate_block_size: int = 8,
    is_candidate_source: bool = False,
    candidate_topk_blocks: int = DSV41_CANDIDATE_TOPK_BLOCKS,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Independent FP32 PyTorch + canonical deterministic tie-break oracle."""
    t_q = int(q.shape[0])
    t_kv = int(k.shape[0])
    if doc_k_start is None:
        dk = torch.zeros((t_q,), device=q.device, dtype=torch.int64)
    else:
        dk = doc_k_start.to(device=q.device, dtype=torch.int64)
    if n_vis is None:
        nv = (torch.arange(t_kv - t_q, t_kv, device=q.device, dtype=torch.int64) + 1).clamp(0, t_kv)
    else:
        nv = n_vis.to(device=q.device, dtype=torch.int64).clamp(0, t_kv)
    max_nv = int(nv.max().item()) if t_q > 0 else 0
    scores = torch.full((t_q, max(max_nv, 1)), float("-inf"), device=q.device, dtype=torch.float32)

    kf = k.float()
    qf = q.float()
    wf = weights.float() * float(weight_scale)

    for i in range(t_q):
        ni = int(nv[i].item())
        if ni <= 0:
            continue
        dki = int(dk[i].item())
        k_slice = kf[dki : dki + ni]  # [ni, D]
        dots = torch.einsum("hd,kd->hk", qf[i], k_slice) * float(sm_scale)
        sc = torch.einsum("h,hk->k", wf[i], torch.clamp(dots, min=0.0))
        scores[i, :ni] = sc

    if candidate_blocks is not None:
        cb_cpu = candidate_blocks.cpu().tolist()
        masked_scores = torch.full_like(scores, float("-inf"))
        for i in range(t_q):
            ni = int(nv[i].item())
            for b in cb_cpu[i]:
                if b < 0:
                    continue
                s0 = b * candidate_block_size
                s1 = min(ni, s0 + candidate_block_size)
                if s0 < s1:
                    masked_scores[i, s0:s1] = scores[i, s0:s1]
        scores_eff = masked_scores
    else:
        scores_eff = scores

    topk_out = torch.full((t_q, top_k), -1, dtype=torch.int32)
    scores_cpu = scores_eff.cpu()
    nv_cpu = nv.cpu().tolist()
    for i, ni in enumerate(nv_cpu):
        if ni <= 0:
            continue
        row = scores_cpu[i, :ni].tolist()
        valid_pairs = [
            (-(0.0 if v == 0.0 else v), j)
            for j, v in enumerate(row)
            if not (candidate_blocks is not None and math.isinf(v) and v < 0)
        ]
        valid_pairs.sort()
        sel = sorted(j + index_offset for _, j in valid_pairs[:top_k])
        if sel:
            topk_out[i, : len(sel)] = torch.tensor(sel, dtype=torch.int32)

    cand_out = None
    if is_candidate_source:
        cand_out = torch.full((t_q, candidate_topk_blocks), -1, dtype=torch.int32)
        for i, ni in enumerate(nv_cpu):
            if ni <= 0:
                continue
            n_blks = (ni + candidate_block_size - 1) // candidate_block_size
            if n_blks <= candidate_topk_blocks:
                cand_out[i, :n_blks] = torch.arange(n_blks, dtype=torch.int32)
            else:
                row = scores_cpu[i, :ni].tolist()
                blk_pairs = []
                last_blk = (ni - 1) // candidate_block_size
                for b in range(n_blks):
                    if b == last_blk:
                        v = float("inf")
                    else:
                        s0 = b * candidate_block_size
                        s1 = min(ni, s0 + candidate_block_size)
                        v = max(row[s0:s1])
                    blk_pairs.append((-(0.0 if v == 0.0 else v), b))
                blk_pairs.sort()
                sel_b = sorted(b for _, b in blk_pairs[:candidate_topk_blocks])
                cand_out[i, : len(sel_b)] = torch.tensor(sel_b, dtype=torch.int32)

    return scores_eff[:, :max_nv] if max_nv > 0 else scores[:, :0], topk_out.to(q.device), (
        cand_out.to(q.device) if cand_out is not None else None
    )


def _assert_canonical_topk(
    topk: torch.Tensor,
    max_valid_counts: torch.Tensor,
    top_k: int,
    *,
    index_offset: int = 0,
    max_index_exclusive: int | None = None,
) -> None:
    """Assert strictly ascending left-aligned valid indices followed strictly by -1."""
    assert topk.dtype is torch.int32
    assert topk.ndim == 2 and int(topk.shape[1]) == top_k
    tk_cpu = topk.cpu()
    cnt_cpu = max_valid_counts.cpu().tolist()
    for i, cnt in enumerate(cnt_cpu):
        row = tk_cpu[i]
        exp_n = min(max(int(cnt), 0), top_k)
        valid_part = row[:exp_n]
        pad_part = row[exp_n:]
        if exp_n > 0:
            assert int(valid_part[0].item()) >= index_offset, f"Row {i} min idx < offset"
            if max_index_exclusive is not None:
                assert int(valid_part[-1].item()) < max_index_exclusive + index_offset
            if exp_n > 1:
                assert bool((valid_part[1:] > valid_part[:-1]).all().item()), (
                    f"Row {i} valid indices not strictly ascending: {valid_part[:16].tolist()}"
                )
        if exp_n < top_k:
            assert bool((pad_part == -1).all().item()), (
                f"Row {i} trailing pad not all -1: {pad_part[:16].tolist()}"
            )


def _require_sm100() -> torch.device:
    if not (torch.cuda.is_available() and is_sm100(torch.device("cuda:0"))):
        pytest.skip("SM100/B200 CUDA required")
    return torch.device("cuda:0")


# ---------------------------------------------------------------------------
# 1. Pure-CPU Static Hygiene & Algorithmic Contracts
# ---------------------------------------------------------------------------


@pytest.mark.contract
class TestDsv41StaticHygieneContracts:
    """Pure-CPU AST & hygiene contracts for DeepSeek-V4.1 indexer & compressor."""

    @pytest.mark.parametrize("path", [COMPRESSOR_PATH, INDEXER_PATH, TEST_PATH])
    def test_license_headers_present(self, path: Path) -> None:
        lines = path.read_text(encoding="utf-8").splitlines()
        assert lines[0] == "# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates"
        assert lines[1] == "# SPDX-License-Identifier: MIT"

    @pytest.mark.parametrize("path", [COMPRESSOR_PATH, INDEXER_PATH])
    def test_zero_env_knobs_and_clean_imports(self, path: Path) -> None:
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src, str(path))
        assert "os.environ" not in src and "os.getenv" not in src
        assert "inline_asm" not in src
        assert "L2::cache_hint" not in src
        assert "torch.cuda.set_device(" not in src

        banned_model_pkgs = ("glm5", "qwen35", "qwen38", "gemma4", "llama")
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                for mp in banned_model_pkgs:
                    assert f"kernels.{mp}" not in node.module, (
                        f"Cross-model import {node.module} forbidden in {path.name}"
                    )
                if "kernels.common" in node.module:
                    for alias in node.names:
                        assert not alias.name.startswith("_"), (
                            f"Private import {alias.name} from {node.module} forbidden"
                        )
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for mp in banned_model_pkgs:
                        assert f"kernels.{mp}" not in alias.name

    def test_int64_and_device_assert_and_aot_guards(self) -> None:
        comp_src = COMPRESSOR_PATH.read_text(encoding="utf-8")
        idx_src = INDEXER_PATH.read_text(encoding="utf-8")
        assert "tl.int64" in comp_src and "tl.device_assert" in comp_src
        assert "tl.int64" in idx_src and "Int64(" in idx_src and "tl.device_assert" in idx_src
        assert "load_or_compile_cute_aot" in idx_src
        assert DSV41_INDEX_N_HEADS == 32
        assert DSV41_INDEX_HEAD_DIM == 128
        assert DSV41_INDEX_TOPK == 512
        assert DSV41_CANDIDATE_TOPK_BLOCKS == 2048
        assert DSV41_CANDIDATE_BLOCK_SIZE == 8
        assert math.isclose(DSV41_INDEX_SOFTMAX_SCALE, 128**-0.5 * 32**-0.5, rel_tol=0.0, abs_tol=0.0)
        assert DSV41_COMPRESSOR_CHUNK_K == 640
        assert DSV41_NORM_EPS == 1e-20


@pytest.mark.contract
class TestDsv41CpuLogicContracts:
    """Pure-CPU arithmetic, tie-break, TP tree, uint16 & Pass-2 cache contracts."""

    def test_cpu_kv_round_exact_ieee_and_ties_to_even(self) -> None:
        # Exact E2M1 tie midpoints scaled by 1.0 (block max = 6.0 -> scale = 1.0)
        row = torch.tensor(
            [
                6.0, 0.25, -0.25, 0.75, -0.75, 1.25, -1.25, 1.75,
                -1.75, 2.5, -2.5, 3.5, -3.5, 5.0, -5.0, -0.0,
            ],
            dtype=torch.float32,
        )
        y_c = round_compress_kv_fp4(row.unsqueeze(0))
        ref_c = _oracle_round_fp4(row.unsqueeze(0), block_size=16, use_e4m3_scale=True)
        assert _diff_bits_f32(y_c, ref_c) == 0
        expected = [6.0, 0.0, -0.0, 1.0, -1.0, 1.0, -1.0, 2.0, -2.0, 2.0, -2.0, 4.0, -4.0, 4.0, -4.0, -0.0]
        assert y_c[0].tolist() == expected
        # Signbit of -0.0 preserved
        assert int(y_c[0, -1].view(torch.int32).item()) == -0x80000000

        # Clamp above 448.0 * 6.0 and all-zero blocks
        extreme = torch.cat(
            [torch.full((1, 16), 1e5, dtype=torch.bfloat16), torch.zeros((1, 16), dtype=torch.bfloat16)],
            dim=0,
        )
        assert _diff_bits_bf16(
            round_compress_kv_fp4(extreme),
            _oracle_round_fp4(extreme, block_size=16, use_e4m3_scale=True),
        ) == 0

        # UE8M0 FP8 and FP4 (1x32)
        x32 = torch.randn(4, 64, dtype=torch.bfloat16)
        assert _diff_bits_bf16(round_window_kv_fp8(x32), _oracle_round_fp8_ue8m0(x32, 32)) == 0
        assert _diff_bits_bf16(
            round_index_act_fp4(x32),
            _oracle_round_fp4(x32, block_size=32, use_e4m3_scale=False),
        ) == 0

        # enable_kv_round=False identity + STE backward
        x_req = torch.randn(2, 32, dtype=torch.float32, requires_grad=True)
        assert round_window_kv_fp8(x_req, enable_kv_round=False) is x_req
        assert round_compress_kv_fp4(x_req, enable_kv_round=False) is x_req
        assert round_index_act_fp4(x_req, enable_kv_round=False) is x_req
        g_in = torch.randn_like(x_req)
        y = round_compress_kv_fp4(x_req)
        y.backward(g_in)
        assert torch.equal(x_req.grad, g_in)

    def test_cpu_compressor_packed_streaming_and_backward(self) -> None:
        torch.manual_seed(7)
        d_in, d_out = 64, 16
        doc_lens = [1, 2, 3, 7, 8]
        total_t = sum(doc_lens)
        cu = torch.tensor([0, 1, 3, 6, 13, 21], dtype=torch.int32)
        pos = torch.cat([torch.arange(L, dtype=torch.int32) for L in doc_lens])
        x = torch.randn(total_t, d_in, dtype=torch.float32, requires_grad=True)
        wkv = (torch.randn(d_out, d_in, dtype=torch.float32) * 0.1).requires_grad_(True)
        wgate = (torch.randn(d_out, d_in, dtype=torch.float32) * 0.1).requires_grad_(True)
        nw = torch.ones(d_out, dtype=torch.float32, requires_grad=True)

        starts_cu, cu_g_cu = dsv41_build_compressor_group_starts(
            total_t, ratio=2, device=x.device, cu_seqlens=cu
        )
        starts_pos, cu_g_pos = dsv41_build_compressor_group_starts(
            total_t, ratio=2, device=x.device, position_ids=pos
        )
        assert torch.equal(starts_cu, starts_pos)
        assert torch.equal(cu_g_cu, cu_g_pos)
        assert cu_g_cu.tolist() == [0, 0, 1, 2, 5, 9]

        y_cu = dsv41_compressor_forward(x, wkv, wgate, nw, ratio=2, cu_seqlens=cu)
        y_ref = _oracle_compressor_packed(x.detach(), wkv.detach(), wgate.detach(), nw.detach(), cu, ratio=2)
        assert (y_cu.detach() - y_ref).abs().max().item() < 1e-5

        # Autograd check vs independent oracle
        g_out = torch.randn_like(y_cu)
        y_cu.backward(g_out)
        x_ref = x.detach().clone().requires_grad_(True)
        wkv_ref = wkv.detach().clone().requires_grad_(True)
        wgate_ref = wgate.detach().clone().requires_grad_(True)
        nw_ref = nw.detach().clone().requires_grad_(True)
        y_ref_g = _oracle_compressor_packed(x_ref, wkv_ref, wgate_ref, nw_ref, cu, ratio=2)
        y_ref_g.backward(g_out)
        assert (x.grad - x_ref.grad).abs().max().item() < 1e-4
        assert (wkv.grad - wkv_ref.grad).abs().max().item() < 1e-4
        assert (wgate.grad - wgate_ref.grad).abs().max().item() < 1e-4
        assert (nw.grad - nw_ref.grad).abs().max().item() < 1e-4
        # Odd trailing tokens (doc 0 token 0, doc 2 token 5, doc 3 token 12) get exact 0 grad!
        for odd_idx in (0, 5, 12):
            assert float(x.grad[odd_idx].abs().max().item()) == 0.0

    def test_cpu_select_candidate_blocks_doc_local_and_nvis_zero(self) -> None:
        # Row 0: n_vis = 0 -> ALL -1 (must NOT pin block 0!)
        # Row 1: n_vis = 20 -> 3 blocks (0, 1, 2), topk_blocks = 2 -> block 2 pinned + max(blk 0, blk 1)
        # Row 2: n_vis = 25 -> 4 blocks (0..3), all equal scores -> block 3 pinned + ascending tie-break block 0!
        scores = torch.full((3, 32), float("-inf"), dtype=torch.float32)
        scores[1, :8] = 1.0
        scores[1, 8:16] = 5.0
        scores[1, 16:20] = -10.0  # newest partial block: pinned to +inf!
        scores[2, :25] = 2.0  # exact tie across blocks 0, 1, 2; block 3 pinned
        nv = torch.tensor([0, 20, 25], dtype=torch.int32)
        cb = dsv41_select_candidate_blocks(scores, nv, topk_blocks=2, block_size=8)
        assert cb[0].tolist() == [-1, -1]
        assert cb[1].tolist() == [1, 2]
        assert cb[2].tolist() == [0, 3]

        # Mask roundtrip
        mask = dsv41_candidate_blocks_to_mask(cb, num_blocks=4)
        assert mask.tolist() == [
            [False, False, False, False],
            [False, True, True, False],
            [True, False, False, True],
        ]
        cb_rt = dsv41_mask_to_candidate_blocks(mask, topk_blocks=2)
        assert torch.equal(cb_rt, cb)

    def test_cpu_fp32_canonical_tree_reduce_tp_invariance(self) -> None:
        torch.manual_seed(11)
        # 8 leaf tensors representing 8 TP=8 ranks (each 4 heads)
        leaves8 = torch.randn(8, 17, 33, dtype=torch.float32)
        r8 = dsv41_fp32_tree_reduce(leaves8)
        # Group into 4 pairs (TP=4, each 8 heads)
        leaves4 = torch.stack([leaves8[2 * i] + leaves8[2 * i + 1] for i in range(4)], dim=0)
        r4 = dsv41_fp32_tree_reduce(leaves4)
        # Group into 2 quads (TP=2, each 16 heads)
        leaves2 = torch.stack([leaves4[0] + leaves4[1], leaves4[2] + leaves4[3]], dim=0)
        r2 = dsv41_fp32_tree_reduce(leaves2)
        r1 = leaves2[0] + leaves2[1]
        assert _diff_bits_f32(r8, r4) == 0
        assert _diff_bits_f32(r8, r2) == 0
        assert _diff_bits_f32(r8, r1) == 0

    def test_cpu_uint16_pack_unpack_and_pass2_cache(self) -> None:
        assert dsv41_can_pack_topk_uint16(DSV41_INDEXER_UINT16_MAX_SEQ_LEN - 1) is True
        assert dsv41_can_pack_topk_uint16(DSV41_INDEXER_UINT16_MAX_SEQ_LEN) is False
        assert dsv41_can_pack_topk_uint16(None) is False

        idx_in = torch.tensor([[0, 7, 65533, -1], [-1, -1, -1, -1]], dtype=torch.int32)
        packed = dsv41_pack_topk_indices_uint16(idx_in, max_index_exclusive=65534)
        assert packed.dtype is torch.uint16
        assert int(packed[0, 3].item()) == DSV41_INDEXER_UINT16_SENTINEL
        unpacked = dsv41_unpack_topk_indices_int32(packed)
        assert torch.equal(unpacked, idx_in)

        # Fallback to int32 when max_index_exclusive > 65535
        idx_big = torch.tensor([[0, 65535, 131071, -1]], dtype=torch.int32)
        kept = dsv41_pack_topk_indices_uint16(idx_big, max_index_exclusive=131072)
        assert kept.dtype is torch.int32
        assert torch.equal(dsv41_unpack_topk_indices_int32(kept), idx_big)

        # Pass-2 activation checkpointing cache context
        assert get_active_indexer_pass2_cache() is None
        cache = Dsv41IndexerPass2Cache()
        with dsv41_indexer_pass2_cache_context(cache):
            assert get_active_indexer_pass2_cache() is cache
            cache.put(20, idx_in, max_index_exclusive=65534, candidate_blocks=idx_in[:, :2], max_num_blocks=65534)
            out_tk = cache.get_topk(20)
            out_cb = cache.get_candidates(20)
            assert out_tk is not None and torch.equal(out_tk, idx_in)
            assert out_cb is not None and torch.equal(out_cb, idx_in[:, :2])
            cache.clear()
            assert cache.get_topk(20) is None
            assert cache.get_candidates(20) is None
        assert get_active_indexer_pass2_cache() is None


# ---------------------------------------------------------------------------
# 2. SM100 GPU Gate 1 & Gate 2: kv_round
# ---------------------------------------------------------------------------


class TestDsv41KvRoundGpu:
    """Exact 0-ULP GPU verification of all 3 DeepSeek-V4.1 kv_round recipes."""

    @pytest.mark.parametrize("rows", [1, 17, 129, 513])
    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
    def test_kv_round_0ulp_vs_independent_oracle(self, rows: int, dtype: torch.dtype) -> None:
        dev = _require_sm100()
        torch.manual_seed(101 + rows)
        x = torch.randn(rows, 512, device=dev, dtype=dtype) * 3.5
        # Inject edge cases into row 0: exact E2M1 tie points, -0.0, huge values, zero block
        x[0, :16] = torch.tensor(
            [6.0, 0.25, -0.25, 0.75, -0.75, 1.25, -1.25, 1.75, -1.75, 2.5, -2.5, 3.5, -3.5, 5.0, -5.0, -0.0],
            device=dev,
            dtype=dtype,
        )
        x[0, 32:64] = 0.0
        x[0, 64:96] = 1e4

        diff_fn = _diff_bits_bf16 if dtype is torch.bfloat16 else _diff_bits_f32
        assert diff_fn(round_window_kv_fp8(x), _oracle_round_fp8_ue8m0(x, 32)) == 0
        assert diff_fn(
            round_compress_kv_fp4(x), _oracle_round_fp4(x, block_size=16, use_e4m3_scale=True)
        ) == 0
        assert diff_fn(
            round_index_act_fp4(x), _oracle_round_fp4(x, block_size=32, use_e4m3_scale=False)
        ) == 0

    def test_kv_round_strided_noncontig_and_ste_backward(self) -> None:
        dev = _require_sm100()
        torch.manual_seed(102)
        base = torch.randn(19, 640, device=dev, dtype=torch.bfloat16)
        x_slice = base[:, :512]  # non-contiguous outer stride
        assert not x_slice.is_contiguous()
        assert _diff_bits_bf16(
            round_compress_kv_fp4(x_slice), round_compress_kv_fp4(x_slice.contiguous())
        ) == 0
        assert _diff_bits_bf16(
            round_window_kv_fp8(x_slice), round_window_kv_fp8(x_slice.contiguous())
        ) == 0
        assert _diff_bits_bf16(
            round_index_act_fp4(x_slice), round_index_act_fp4(x_slice.contiguous())
        ) == 0

        # STE backward + enable_kv_round=False
        for fn in (round_window_kv_fp8, round_compress_kv_fp4, round_index_act_fp4):
            x = torch.randn(17, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
            assert fn(x, enable_kv_round=False) is x
            g = torch.randn_like(x)
            y = fn(x)
            y.backward(g)
            assert _diff_bits_bf16(x.grad, g) == 0

    def test_kv_round_0ulp_vs_veomni_triton(self) -> None:
        dev = _require_sm100()
        try:
            from veomni.ops.kernels.kv_round.fp4 import triton as veomni_fp4
            from veomni.ops.kernels.kv_round.standard import triton as veomni_fp8
        except Exception:
            pytest.skip("VeOmni kv_round reference unavailable")
        torch.manual_seed(103)
        x = torch.randn(257, 512, device=dev, dtype=torch.bfloat16) * 2.0
        assert _diff_bits_bf16(
            round_window_kv_fp8(x), veomni_fp8.triton_fp8_roundtrip(x, block_size=32)
        ) == 0
        assert _diff_bits_bf16(
            round_compress_kv_fp4(x),
            veomni_fp4.triton_fp4_roundtrip(x, block_size=16, scale_fmt="e4m3"),
        ) == 0
        assert _diff_bits_bf16(
            round_index_act_fp4(x),
            veomni_fp4.triton_fp4_roundtrip(x, block_size=32, scale_fmt="ue8m0"),
        ) == 0


# ---------------------------------------------------------------------------
# 3. SM100 GPU Gate 1 & Gate 2: Softmax-Gated KV Compressor
# ---------------------------------------------------------------------------


class TestDsv41CompressorGpu:
    """Exact 0-ULP P == D == F + CUDA Graph + Backward tests for KV Compressor."""

    def test_compressor_linear_0ulp_batch_invariance_and_mode_parity(self) -> None:
        dev = _require_sm100()
        torch.manual_seed(201)
        k_dim, n_dim = 5120, 512
        x_full = torch.randn(2049, k_dim, device=dev, dtype=torch.bfloat16)
        w_bf16 = torch.randn(n_dim, k_dim, device=dev, dtype=torch.bfloat16) * 0.02
        w_f32_from_bf16 = w_bf16.to(torch.float32)
        w_f32_full = torch.randn(n_dim, k_dim, device=dev, dtype=torch.float32) * 0.02

        y_full_bf16 = dsv41_compressor_linear(x_full, w_bf16, out_dtype=torch.float32)
        y_full_m1_exact = dsv41_compressor_linear(x_full, w_f32_from_bf16, out_dtype=torch.float32)
        y_full_f32 = dsv41_compressor_linear(x_full, w_f32_full, out_dtype=torch.float32)

        # Mode 0 (BF16xBF16) == Mode 1 (BF16xFP32 on BF16-valued weights) at 0-ULP!
        assert _diff_bits_f32(y_full_bf16, y_full_m1_exact) == 0

        # Cross all 3 SM100 tile specs (L_64x64, LT_128x128 m>192, Q_256x256 m>1536) & Triton split-K boundary at exact 0-ULP!
        for m in (1, 2, 17, 129, 193, 384, 385, 513, 1537, 2049):
            y_bf = dsv41_compressor_linear(x_full[:m], w_bf16, out_dtype=torch.float32)
            y_fp = dsv41_compressor_linear(x_full[:m], w_f32_full, out_dtype=torch.float32)
            assert _diff_bits_f32(y_bf, y_full_bf16[:m]) == 0, f"BF16 mismatch at M={m}"
            assert _diff_bits_f32(y_fp, y_full_f32[:m]) == 0, f"BF16xFP32 mismatch at M={m}"

    @pytest.mark.parametrize("ratio", [1, 2])
    def test_compressor_packed_multidoc_chunked_and_decode_0ulp(self, ratio: int) -> None:
        dev = _require_sm100()
        torch.manual_seed(202 + ratio)
        doc_lens = [1, 2, 3, 17, 64, 129]
        total_t = sum(doc_lens)
        cu = torch.tensor(
            [0] + [sum(doc_lens[: i + 1]) for i in range(len(doc_lens))],
            device=dev,
            dtype=torch.int32,
        )
        pos = torch.cat([torch.arange(L, device=dev, dtype=torch.int32) for L in doc_lens])

        x = torch.randn(total_t, 5120, device=dev, dtype=torch.bfloat16)
        wkv = (
            torch.randn(512, 5120, device=dev, dtype=torch.bfloat16 if ratio == 1 else torch.float32)
            * 0.02
        )
        wgate = (
            None
            if ratio == 1
            else torch.randn(512, 5120, device=dev, dtype=torch.float32) * 0.02
        )
        nw = torch.ones(512, device=dev, dtype=torch.bfloat16) + 0.1 * torch.randn(
            512, device=dev, dtype=torch.bfloat16
        )

        # Full packed forward via cu_seqlens vs position_ids vs per-doc independent forward
        y_cu = dsv41_compressor_forward(x, wkv, wgate, nw, ratio=ratio, cu_seqlens=cu)
        y_pos = dsv41_compressor_forward(x, wkv, wgate, nw, ratio=ratio, position_ids=pos)
        assert _diff_bits_bf16(y_cu, y_pos) == 0

        per_doc = []
        off = 0
        for L in doc_lens:
            per_doc.append(dsv41_compressor_forward(x[off : off + L], wkv, wgate, nw, ratio=ratio))
            off += L
        y_indep = torch.cat(per_doc, dim=0)
        assert _diff_bits_bf16(y_cu, y_indep) == 0

        # Streaming chunked prefill over irregular odd/even splits + single-token decode loop
        doc_t = doc_lens[-1]  # 129 tokens
        x_doc = x[-doc_t:]
        y_doc_full = per_doc[-1]
        splits = [0, 1, 2, 5, 12, 31, 64, 120, 129]
        kv_st = None if ratio == 1 else torch.zeros(4, ratio, 512, device=dev, dtype=torch.float32)
        sc_st = None if ratio == 1 else torch.zeros(4, ratio, 512, device=dev, dtype=torch.float32)
        chunk_emits = []
        for s0, s1 in zip(splits[:-1], splits[1:]):
            out_c, cu_c = dsv41_compressor_chunked_prefill_step(
                x_doc[s0:s1],
                wkv,
                wgate,
                nw,
                kv_st,
                sc_st,
                torch.tensor([s0], device=dev, dtype=torch.int32),
                state_slot_ids=torch.tensor([2], device=dev, dtype=torch.int32),
                ratio=ratio,
            )
            assert int(cu_c[-1].item()) == int(out_c.shape[0])
            if out_c.shape[0] > 0:
                chunk_emits.append(out_c)
        assert _diff_bits_bf16(torch.cat(chunk_emits, dim=0), y_doc_full) == 0

        # Single-token decode loop with mixed batch + -1 padding slot
        if ratio == 2:
            kv_st.zero_()
            sc_st.zero_()
        dec_emits = []
        for t in range(doc_t):
            # Batch of 2: slot 1 active, slot -1 padded
            xb = torch.stack([x_doc[t], torch.randn_like(x_doc[t])], dim=0)
            lat_b, em_b = dsv41_compressor_decode_step(
                xb,
                wkv,
                wgate,
                nw,
                kv_st,
                sc_st,
                torch.tensor([t, t], device=dev, dtype=torch.int32),
                state_slot_ids=torch.tensor([1, -1], device=dev, dtype=torch.int32),
                ratio=ratio,
            )
            assert bool(em_b[1].item()) is False
            if bool(em_b[0].item()):
                dec_emits.append(lat_b[0:1])
        assert _diff_bits_bf16(torch.cat(dec_emits, dim=0), y_doc_full) == 0

    def test_compressor_decode_cuda_graph_changed_input_0ulp(self) -> None:
        dev = _require_sm100()
        torch.manual_seed(204)
        bsz = 8
        wkv = torch.randn(512, 5120, device=dev, dtype=torch.float32) * 0.02
        wgate = torch.randn(512, 5120, device=dev, dtype=torch.float32) * 0.02
        nw = torch.ones(512, device=dev, dtype=torch.bfloat16)

        x_buf = torch.randn(bsz, 5120, device=dev, dtype=torch.bfloat16)
        pos_buf = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7], device=dev, dtype=torch.int32)
        slots_buf = torch.tensor([0, 1, 2, 3, -1, 5, 6, 7], device=dev, dtype=torch.int32)
        kv_st_g = torch.randn(bsz, 2, 512, device=dev, dtype=torch.float32)
        sc_st_g = torch.randn(bsz, 2, 512, device=dev, dtype=torch.float32)
        kv_st_e = kv_st_g.clone()
        sc_st_e = sc_st_g.clone()

        # Warmup on side stream
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                dsv41_compressor_decode_step(
                    x_buf, wkv, wgate, nw, kv_st_g.clone(), sc_st_g.clone(), pos_buf,
                    state_slot_ids=slots_buf, ratio=2,
                )
        torch.cuda.current_stream().wait_stream(s)

        kv_st_cap = kv_st_g.clone()
        sc_st_cap = sc_st_g.clone()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            lat_g, em_g = dsv41_compressor_decode_step(
                x_buf, wkv, wgate, nw, kv_st_cap, sc_st_cap, pos_buf,
                state_slot_ids=slots_buf, ratio=2,
            )

        # Replay with completely different inputs & positions!
        x_new = torch.randn_like(x_buf)
        pos_new = torch.tensor([1, 0, 3, 2, 5, 4, 7, 6], device=dev, dtype=torch.int32)
        kv_init = torch.randn_like(kv_st_g)
        sc_init = torch.randn_like(sc_st_g)
        x_buf.copy_(x_new)
        pos_buf.copy_(pos_new)
        kv_st_cap.copy_(kv_init)
        sc_st_cap.copy_(sc_init)
        g.replay()

        kv_st_e.copy_(kv_init)
        sc_st_e.copy_(sc_init)
        lat_e, em_e = dsv41_compressor_decode_step(
            x_new, wkv, wgate, nw, kv_st_e, sc_st_e, pos_new,
            state_slot_ids=slots_buf, ratio=2,
        )
        assert torch.equal(em_g, em_e)
        assert _diff_bits_bf16(lat_g, lat_e) == 0
        assert _diff_bits_f32(kv_st_cap, kv_st_e) == 0
        assert _diff_bits_f32(sc_st_cap, sc_st_e) == 0

    def test_compressor_autograd_backward_vs_fp64_oracle(self) -> None:
        dev = _require_sm100()
        torch.manual_seed(205)
        doc_lens = [1, 2, 5, 16, 19]
        cu = torch.tensor(
            [0] + [sum(doc_lens[: i + 1]) for i in range(len(doc_lens))],
            device=dev,
            dtype=torch.int32,
        )
        t_tot = sum(doc_lens)
        x = torch.randn(t_tot, 1280, device=dev, dtype=torch.bfloat16, requires_grad=True)
        wkv = (torch.randn(512, 1280, device=dev, dtype=torch.float32) * 0.05).requires_grad_(True)
        wgate = (torch.randn(512, 1280, device=dev, dtype=torch.float32) * 0.05).requires_grad_(True)
        nw = (torch.ones(512, device=dev, dtype=torch.bfloat16) + 0.05 * torch.randn(512, device=dev, dtype=torch.bfloat16)).requires_grad_(True)

        y = dsv41_compressor_forward(x, wkv, wgate, nw, ratio=2, cu_seqlens=cu)
        g_out = torch.randn_like(y)
        y.backward(g_out)

        x_r = x.detach().clone().requires_grad_(True)
        wkv_r = wkv.detach().clone().requires_grad_(True)
        wgate_r = wgate.detach().clone().requires_grad_(True)
        nw_r = nw.detach().clone().requires_grad_(True)
        y_r = _oracle_compressor_packed(x_r, wkv_r, wgate_r, nw_r, cu, ratio=2)
        y_r.backward(g_out)

        # Forward and all 4 parameter/activation grads match FP64 oracle closely
        assert (y.detach().float() - y_r.detach().float()).abs().max().item() < 5e-2
        assert F.cosine_similarity(x.grad.float().flatten(), x_r.grad.float().flatten(), dim=0).item() > 0.999
        assert F.cosine_similarity(wkv.grad.float().flatten(), wkv_r.grad.float().flatten(), dim=0).item() > 0.999
        assert F.cosine_similarity(wgate.grad.float().flatten(), wgate_r.grad.float().flatten(), dim=0).item() > 0.999
        assert F.cosine_similarity(nw.grad.float().flatten(), nw_r.grad.float().flatten(), dim=0).item() > 0.999
        # Unpaired trailing tokens in odd-length docs (idx 0, 7, 42) have exact 0.0 gradient
        for odd_idx in (0, 7, 42):
            assert float(x.grad[odd_idx].abs().max().item()) == 0.0


# ---------------------------------------------------------------------------
# 4. SM100 GPU Gate 1 & Gate 2: Two-Level Lightning Indexer
# ---------------------------------------------------------------------------


class TestDsv41IndexerGpu:
    """Exact 0-ULP P == D == F, Two-Level Filtering, TP=1==8, CUDA Graph & Backward tests."""

    @pytest.mark.parametrize("seq_len", [1, 2, 17, 129, 513, 1025, 2049])
    @pytest.mark.parametrize("top_k", [17, 512])
    def test_indexer_l1_l2_contig_paged_0ulp(self, seq_len: int, top_k: int) -> None:
        dev = _require_sm100()
        torch.manual_seed(300 + seq_len + top_k)
        q = torch.randn(seq_len, 32, 128, device=dev, dtype=torch.bfloat16)
        k = torch.randn(seq_len, 128, device=dev, dtype=torch.bfloat16)
        w = torch.randn(seq_len, 32, device=dev, dtype=torch.float32) * DSV41_INDEX_SOFTMAX_SCALE
        cand_blks = 64

        # Level-1: return_scores=True vs return_scores=False (slabbed)
        sc1, tk1_ret, cb1_ret = dsv41_indexer_scores_and_topk_contiguous(
            q, k, w, top_k=top_k,
            is_candidate_source=True, candidate_topk_blocks=cand_blks,
            return_scores=True,
        )
        _, tk1_fast, cb1_fast = dsv41_indexer_scores_and_topk_contiguous(
            q, k, w, top_k=top_k,
            is_candidate_source=True, candidate_topk_blocks=cand_blks,
            return_scores=False,
        )
        assert torch.equal(tk1_ret, tk1_fast)
        assert torch.equal(cb1_ret, cb1_fast)
        nv = torch.arange(1, seq_len + 1, device=dev, dtype=torch.int32)
        _assert_canonical_topk(tk1_ret, nv, top_k, max_index_exclusive=seq_len)

        # Level-2: return_scores=True vs return_scores=False (candidate-only CuTe scorer!)
        sc2, tk2_ret, _ = dsv41_indexer_scores_and_topk_contiguous(
            q, k, w, top_k=top_k, candidate_blocks=cb1_ret, return_scores=True,
        )
        _, tk2_fast, _ = dsv41_indexer_scores_and_topk_contiguous(
            q, k, w, top_k=top_k, candidate_blocks=cb1_ret, return_scores=False,
        )
        assert torch.equal(tk2_ret, tk2_fast)
        # Every finite Level-2 score must match Level-1 dense score at EXACT 0-ULP!
        finite_m = torch.isfinite(sc2)
        assert _diff_bits_f32(sc2[finite_m], sc1[finite_m]) == 0

        # Paged decode with shuffled block table (page_size=64) vs full contiguous
        page_size = 64
        n_pages = (seq_len + page_size - 1) // page_size + 4
        k_cache = torch.zeros(n_pages, page_size, 128, device=dev, dtype=torch.bfloat16)
        perm = torch.randperm(n_pages, device=dev, dtype=torch.int32)
        slot_map = torch.empty(seq_len, device=dev, dtype=torch.int32)
        for p_idx in range((seq_len + page_size - 1) // page_size):
            s0 = p_idx * page_size
            s1 = min(seq_len, s0 + page_size)
            slot_map[s0:s1] = perm[p_idx] * page_size + torch.arange(s1 - s0, device=dev, dtype=torch.int32)
        dsv41_indexer_write_k_cache(k, k_cache, slot_map)

        probe_pos = sorted(set([0, seq_len // 3, (2 * seq_len) // 3, seq_len - 1]))
        sl = torch.tensor([p + 1 for p in probe_pos], device=dev, dtype=torch.int32)
        q_dec = q[probe_pos].contiguous()
        w_dec = w[probe_pos].contiguous()
        max_blks = (seq_len + page_size - 1) // page_size
        bt = perm[:max_blks].unsqueeze(0).expand(len(probe_pos), max_blks).contiguous()

        sc_p = dsv41_indexer_scores_paged(q_dec, k_cache, w_dec, bt, sl)
        tk_p1, cb_p1 = dsv41_indexer_topk_paged(
            q_dec, k_cache, w_dec, bt, sl,
            top_k=top_k, is_candidate_source=True, candidate_topk_blocks=cand_blks,
        )
        tk_p2, _ = dsv41_indexer_topk_paged(
            q_dec, k_cache, w_dec, bt, sl, top_k=top_k, candidate_blocks=cb_p1,
        )
        for bi, p in enumerate(probe_pos):
            assert _diff_bits_f32(sc_p[bi, : p + 1], sc1[p, : p + 1]) == 0
        assert torch.equal(tk_p1, tk1_ret[probe_pos])
        assert torch.equal(cb_p1, cb1_ret[probe_pos])
        assert torch.equal(tk_p2, tk2_ret[probe_pos])

    @pytest.mark.parametrize("page_size", [16, 64, 256, 7])
    def test_indexer_paged_block_sizes_and_chunked_prefill_0ulp(self, page_size: int) -> None:
        dev = _require_sm100()
        torch.manual_seed(310 + page_size)
        seq_len = 777
        q = torch.randn(seq_len, 32, 128, device=dev, dtype=torch.bfloat16)
        k = torch.randn(seq_len, 128, device=dev, dtype=torch.bfloat16)
        w = torch.randn(seq_len, 32, device=dev, dtype=torch.float32) * DSV41_INDEX_SOFTMAX_SCALE

        _, tk_full, cb_full = dsv41_indexer_scores_and_topk_contiguous(
            q, k, w, top_k=512, is_candidate_source=True, candidate_topk_blocks=48, index_offset=128
        )
        _, tk2_full, _ = dsv41_indexer_scores_and_topk_contiguous(
            q, k, w, top_k=512, candidate_blocks=cb_full, index_offset=128
        )

        n_pages = (seq_len + page_size - 1) // page_size + 2
        k_cache = torch.zeros(n_pages, page_size, 128, device=dev, dtype=torch.bfloat16)
        perm = torch.randperm(n_pages, device=dev, dtype=torch.int32)
        slots = torch.tensor(
            [int(perm[i // page_size].item()) * page_size + (i % page_size) for i in range(seq_len)],
            device=dev,
            dtype=torch.int32,
        )
        dsv41_indexer_write_k_cache(k, k_cache, slots)

        max_blks = (seq_len + page_size - 1) // page_size
        bt = perm[:max_blks].unsqueeze(0).contiguous()
        sl = torch.tensor([seq_len], device=dev, dtype=torch.int32)

        # Chunked prefill across irregular splits
        splits = [0, 13, 129, 513, seq_len]
        for s0, s1 in zip(splits[:-1], splits[1:]):
            q_pos = torch.arange(s0, s1, device=dev, dtype=torch.int32)
            tk_c, cb_c = dsv41_indexer_topk_paged(
                q[s0:s1], k_cache, w[s0:s1], bt, sl, q_positions=q_pos,
                top_k=512, is_candidate_source=True, candidate_topk_blocks=48, index_offset=128,
            )
            tk2_c, _ = dsv41_indexer_topk_paged(
                q[s0:s1], k_cache, w[s0:s1], bt, sl, q_positions=q_pos,
                top_k=512, candidate_blocks=cb_c, index_offset=128,
            )
            assert torch.equal(tk_c, tk_full[s0:s1])
            assert torch.equal(cb_c, cb_full[s0:s1])
            assert torch.equal(tk2_c, tk2_full[s0:s1])

    def test_indexer_packed_multidoc_non8_aligned_and_compress_ratio2_0ulp(self) -> None:
        dev = _require_sm100()
        torch.manual_seed(320)
        # Doc lengths deliberately not divisible by 8 (5, 13, 27, 600, 1025)
        doc_lens_q = [5, 13, 27, 600, 1025]
        cu_q = torch.tensor(
            [0] + [sum(doc_lens_q[: i + 1]) for i in range(len(doc_lens_q))],
            device=dev,
            dtype=torch.int32,
        )
        t_q = sum(doc_lens_q)

        # Case A: compress_ratio = 1 (L20 -> L24)
        q = torch.randn(t_q, 32, 128, device=dev, dtype=torch.bfloat16)
        k = torch.randn(t_q, 128, device=dev, dtype=torch.bfloat16)
        w = torch.randn(t_q, 32, device=dev, dtype=torch.float32) * DSV41_INDEX_SOFTMAX_SCALE

        _, tk_pack, cb_pack = dsv41_indexer_scores_and_topk_contiguous(
            q, k, w, top_k=512, cu_seqlens_q=cu_q, cu_seqlens_k=cu_q,
            is_candidate_source=True, candidate_topk_blocks=64,
        )
        _, tk2_pack, _ = dsv41_indexer_scores_and_topk_contiguous(
            q, k, w, top_k=512, cu_seqlens_q=cu_q, cu_seqlens_k=cu_q,
            candidate_blocks=cb_pack,
        )

        # Must match per-doc independent execution at 0-ULP!
        off = 0
        for L in doc_lens_q:
            _, tk_d, cb_d = dsv41_indexer_scores_and_topk_contiguous(
                q[off : off + L], k[off : off + L], w[off : off + L], top_k=512,
                is_candidate_source=True, candidate_topk_blocks=64,
            )
            _, tk2_d, _ = dsv41_indexer_scores_and_topk_contiguous(
                q[off : off + L], k[off : off + L], w[off : off + L], top_k=512,
                candidate_blocks=cb_d,
            )
            assert torch.equal(tk_pack[off : off + L], tk_d)
            assert torch.equal(cb_pack[off : off + L], cb_d)
            assert torch.equal(tk2_pack[off : off + L], tk2_d)
            off += L

        # Case B: compress_ratio = 2 (compressed KV has floor(L/2) entries per doc!)
        doc_lens_k2 = [L // 2 for L in doc_lens_q]
        cu_k2 = torch.tensor(
            [0] + [sum(doc_lens_k2[: i + 1]) for i in range(len(doc_lens_k2))],
            device=dev,
            dtype=torch.int32,
        )
        k2 = torch.randn(sum(doc_lens_k2), 128, device=dev, dtype=torch.bfloat16)
        _, tk_r2, _ = dsv41_indexer_scores_and_topk_contiguous(
            q, k2, w, top_k=256, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k2, compress_ratio=2
        )
        # Position 0 of every doc has (0 + 1) // 2 = 0 visible compressed keys -> ALL -1!
        for d_start in cu_q[:-1].tolist():
            assert bool((tk_r2[d_start] == -1).all().item())
        # Verify per-doc match
        oq, ok = 0, 0
        for Lq, Lk in zip(doc_lens_q, doc_lens_k2):
            _, tk_d2, _ = dsv41_indexer_scores_and_topk_contiguous(
                q[oq : oq + Lq], k2[ok : ok + Lk], w[oq : oq + Lq], top_k=256, compress_ratio=2
            )
            assert torch.equal(tk_r2[oq : oq + Lq], tk_d2)
            oq += Lq
            ok += Lk

    def test_indexer_ties_negzero_allzero_and_nvis_zero(self) -> None:
        dev = _require_sm100()
        seq_len = 600
        # All-zero K -> every score is +0.0 (exact global tie!)
        q = torch.randn(seq_len, 32, 128, device=dev, dtype=torch.bfloat16)
        k = torch.zeros(seq_len, 128, device=dev, dtype=torch.bfloat16)
        w = torch.ones(seq_len, 32, device=dev, dtype=torch.float32)

        # Include n_vis = 0 row via explicit n_vis vector
        dk = torch.zeros(seq_len, device=dev, dtype=torch.int32)
        nv = torch.arange(seq_len, device=dev, dtype=torch.int32)  # row 0 has n_vis = 0!

        _, tk, cb = dsv41_indexer_scores_and_topk_contiguous(
            q, k, w, top_k=512, doc_k_start=dk, n_vis=nv,
            is_candidate_source=True, candidate_topk_blocks=32,
        )
        # Row 0 (n_vis=0) -> ALL -1
        assert bool((tk[0] == -1).all().item())
        assert bool((cb[0] == -1).all().item())
        # Row 599 (n_vis=599, all tied at 0.0) -> ascending tie-break picks [0..511]
        assert torch.equal(tk[599], torch.arange(512, device=dev, dtype=torch.int32))
        # Candidate blocks for n_vis=599 -> 75 blocks (0..74): block 74 pinned + ascending [0..30]
        expected_cb = torch.cat(
            [torch.arange(31, device=dev, dtype=torch.int32), torch.tensor([74], device=dev, dtype=torch.int32)]
        )
        assert torch.equal(cb[599], expected_cb)

    def test_indexer_tp1_eq_tp2_eq_tp4_eq_tp8_0ulp_simulated(self) -> None:
        """Verify canonical 8-leaf binary-tree head reduction gives exact 0-ULP TP=1==2==4==8."""
        dev = _require_sm100()
        torch.manual_seed(330)
        seq_len = 700
        q = torch.randn(seq_len, 32, 128, device=dev, dtype=torch.bfloat16)
        k = torch.randn(seq_len, 128, device=dev, dtype=torch.bfloat16)
        w = torch.randn(seq_len, 32, device=dev, dtype=torch.float32) * DSV41_INDEX_SOFTMAX_SCALE

        # Reference TP=1 (all 32 heads on 1 rank)
        sc1, tk1, cb1 = dsv41_indexer_scores_and_topk_contiguous(
            q, k, w, top_k=512, is_candidate_source=True, candidate_topk_blocks=48, return_scores=True
        )
        sc2_ref, tk2_ref, _ = dsv41_indexer_scores_and_topk_contiguous(
            q, k, w, top_k=512, candidate_blocks=cb1, return_scores=True
        )

        # Paged reference TP=1
        k_cache = torch.zeros(12, 64, 128, device=dev, dtype=torch.bfloat16)
        dsv41_indexer_write_k_cache(k, k_cache, torch.arange(seq_len, device=dev, dtype=torch.int32))
        bt = torch.arange(12, device=dev, dtype=torch.int32).unsqueeze(0).expand(4, 12).contiguous()
        sl = torch.tensor([17, 257, 513, 700], device=dev, dtype=torch.int32)
        q_p = q[sl - 1].contiguous()
        w_p = w[sl - 1].contiguous()
        sc_p1 = dsv41_indexer_scores_paged(q_p, k_cache, w_p, bt, sl)

        for tp in (2, 4, 8):
            h_loc = 32 // tp
            partials_contig = []
            partials_cand = []
            partials_paged = []
            for r in range(tp):
                h0, h1 = r * h_loc, (r + 1) * h_loc
                sr, _, _ = dsv41_indexer_scores_and_topk_contiguous(
                    q[:, h0:h1].contiguous(), k, w[:, h0:h1].contiguous(),
                    top_k=512, return_scores=True,
                )
                partials_contig.append(sr)
                sr_c, _, _ = dsv41_indexer_scores_and_topk_contiguous(
                    q[:, h0:h1].contiguous(), k, w[:, h0:h1].contiguous(),
                    top_k=512, candidate_blocks=cb1, return_scores=True,
                )
                partials_cand.append(sr_c)
                sr_p = dsv41_indexer_scores_paged(
                    q_p[:, h0:h1].contiguous(), k_cache, w_p[:, h0:h1].contiguous(), bt, sl
                )
                partials_paged.append(sr_p)

            red_contig = dsv41_fp32_tree_reduce(torch.stack(partials_contig, dim=0))
            red_cand = dsv41_fp32_tree_reduce(torch.stack(partials_cand, dim=0))
            red_paged = dsv41_fp32_tree_reduce(torch.stack(partials_paged, dim=0))

            # Mask visible entries (invisible entries are -inf on both)
            assert _diff_bits_f32(red_contig, sc1) == 0, f"Contig TP={tp} != TP=1!"
            assert _diff_bits_f32(red_cand, sc2_ref) == 0, f"Level-2 Cand TP={tp} != TP=1!"
            assert _diff_bits_f32(red_paged, sc_p1) == 0, f"Paged TP={tp} != TP=1!"

    def test_indexer_real_2gpu_p2p_tp2_eq_tp1_0ulp(self, tmp_path: Path) -> None:
        """Real 2-GPU torch.distributed NCCL + SymmP2P TP=2 == TP=1 0-ULP parity."""
        _require_sm100()
        if torch.cuda.device_count() < 2:
            pytest.skip("Need >= 2 SM100 GPUs for real multi-GPU TP=2 P2P test")
        worker_script = tmp_path / "dsv41_tp2_worker.py"
        worker_script.write_text(
            r"""
import os
import socket
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from invariant_kernel.kernels.deepseek_v41.indexer import (
    DSV41_INDEX_SOFTMAX_SCALE,
    dsv41_indexer_scores_and_topk_contiguous,
    dsv41_indexer_topk_paged,
    dsv41_indexer_write_k_cache,
)


def worker(rank, world_size, port):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    try:
        import torch.distributed._symmetric_memory as symm_mem
        symm_mem.enable_symm_mem_for_group(dist.group.WORLD.group_name)
    except Exception:
        pass
    dev = torch.device(f"cuda:{rank}")
    torch.manual_seed(777)
    S = 700
    q = torch.randn(S, 32, 128, device=dev, dtype=torch.bfloat16)
    k = torch.randn(S, 128, device=dev, dtype=torch.bfloat16)
    w = torch.randn(S, 32, device=dev, dtype=torch.float32) * DSV41_INDEX_SOFTMAX_SCALE

    # Single-GPU TP=1 reference
    sc1, tk1, cb1 = dsv41_indexer_scores_and_topk_contiguous(
        q, k, w, top_k=512, is_candidate_source=True, candidate_topk_blocks=48, return_scores=True
    )
    sc2_ref, tk2_ref, _ = dsv41_indexer_scores_and_topk_contiguous(
        q, k, w, top_k=512, candidate_blocks=cb1, return_scores=True
    )

    # Real 2-GPU TP=2 (16 heads per rank) with NVLink SymmP2P allreduce
    h0, h1 = rank * 16, (rank + 1) * 16
    sc_tp, tk_tp, cb_tp = dsv41_indexer_scores_and_topk_contiguous(
        q[:, h0:h1].contiguous(), k, w[:, h0:h1].contiguous(),
        top_k=512, is_candidate_source=True, candidate_topk_blocks=48,
        return_scores=True, tp_group=dist.group.WORLD,
    )
    sc2_tp, tk2_tp, _ = dsv41_indexer_scores_and_topk_contiguous(
        q[:, h0:h1].contiguous(), k, w[:, h0:h1].contiguous(),
        top_k=512, candidate_blocks=cb_tp, return_scores=True, tp_group=dist.group.WORLD,
    )
    assert int((sc_tp.view(torch.int32) != sc1.view(torch.int32)).sum().item()) == 0
    assert torch.equal(tk_tp, tk1)
    assert torch.equal(cb_tp, cb1)
    assert int((sc2_tp.view(torch.int32) != sc2_ref.view(torch.int32)).sum().item()) == 0
    assert torch.equal(tk2_tp, tk2_ref)

    # Paged TP=2
    kc = torch.zeros(12, 64, 128, device=dev, dtype=torch.bfloat16)
    dsv41_indexer_write_k_cache(k, kc, torch.arange(S, device=dev, dtype=torch.int32))
    bt = torch.arange(12, device=dev, dtype=torch.int32).unsqueeze(0).expand(4, 12).contiguous()
    sl = torch.tensor([17, 257, 513, 700], device=dev, dtype=torch.int32)
    tk_p, cb_p = dsv41_indexer_topk_paged(
        q[sl - 1, h0:h1].contiguous(), kc, w[sl - 1, h0:h1].contiguous(), bt, sl,
        top_k=512, is_candidate_source=True, candidate_topk_blocks=48, tp_group=dist.group.WORLD,
    )
    tk_p2, _ = dsv41_indexer_topk_paged(
        q[sl - 1, h0:h1].contiguous(), kc, w[sl - 1, h0:h1].contiguous(), bt, sl,
        top_k=512, candidate_blocks=cb_p, tp_group=dist.group.WORLD,
    )
    assert torch.equal(tk_p, tk1[sl - 1])
    assert torch.equal(cb_p, cb1[sl - 1])
    assert torch.equal(tk_p2, tk2_ref[sl - 1])
    from invariant_kernel.kernels.deepseek_v41.indexer import _FP32_P2P_RING_CACHE
    assert len(_FP32_P2P_RING_CACHE) > 0, "Expected NVLink SymmP2P ring to be active!"
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    mp.spawn(worker, args=(2, port), nprocs=2, join=True)
    print("REAL_2GPU_TP2_0ULP_OK")
""",
            encoding="utf-8",
        )
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        sub_env = os.environ.copy()
        for k_drop in ("NCCL_NET", "NCCL_TUNER_CONFIG_PATH", "NCCL_NET_PLUGIN"):
            sub_env.pop(k_drop, None)
        sub_env["NCCL_IB_DISABLE"] = "1"
        sub_env["NCCL_SOCKET_IFNAME"] = "lo"
        sub_env["NCCL_DEBUG"] = "WARN"
        proc = subprocess.run(
            [sys.executable, "-u", str(worker_script)],
            capture_output=True,
            text=True,
            timeout=90,
            env=sub_env,
        )
        assert proc.returncode == 0, f"2-GPU TP=2 failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        assert "REAL_2GPU_TP2_0ULP_OK" in proc.stdout

    def test_indexer_paged_l1_l2_cuda_graph_changed_input_0ulp(self) -> None:
        dev = _require_sm100()
        torch.manual_seed(340)
        bsz, s_kv, page_size = 8, 2048, 64
        n_pages = s_kv // page_size
        k_cache = torch.randn(n_pages, page_size, 128, device=dev, dtype=torch.bfloat16)
        bt = torch.arange(n_pages, device=dev, dtype=torch.int32).unsqueeze(0).expand(bsz, n_pages).contiguous()
        q_buf = torch.randn(bsz, 32, 128, device=dev, dtype=torch.bfloat16)
        w_buf = torch.randn(bsz, 32, device=dev, dtype=torch.float32) * DSV41_INDEX_SOFTMAX_SCALE
        sl_buf = torch.tensor([17, 129, 513, 600, 1024, 1500, 1999, 2048], device=dev, dtype=torch.int32)

        # Warmup on side stream
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                _, cb_w = dsv41_indexer_topk_paged(
                    q_buf, k_cache, w_buf, bt, sl_buf,
                    top_k=512, is_candidate_source=True, candidate_topk_blocks=64,
                )
                dsv41_indexer_topk_paged(
                    q_buf, k_cache, w_buf, bt, sl_buf, top_k=512, candidate_blocks=cb_w,
                )
        torch.cuda.current_stream().wait_stream(s)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            tk1_g, cb1_g = dsv41_indexer_topk_paged(
                q_buf, k_cache, w_buf, bt, sl_buf,
                top_k=512, is_candidate_source=True, candidate_topk_blocks=64,
            )
            tk2_g, _ = dsv41_indexer_topk_paged(
                q_buf, k_cache, w_buf, bt, sl_buf, top_k=512, candidate_blocks=cb1_g,
            )

        # Replay with completely new inputs and sequence lengths!
        q_new = torch.randn_like(q_buf)
        w_new = torch.randn_like(w_buf)
        sl_new = torch.tensor([2048, 700, 512, 1, 1333, 600, 999, 17], device=dev, dtype=torch.int32)
        q_buf.copy_(q_new)
        w_buf.copy_(w_new)
        sl_buf.copy_(sl_new)
        g.replay()

        tk1_e, cb1_e = dsv41_indexer_topk_paged(
            q_new, k_cache, w_new, bt, sl_new,
            top_k=512, is_candidate_source=True, candidate_topk_blocks=64,
        )
        tk2_e, _ = dsv41_indexer_topk_paged(
            q_new, k_cache, w_new, bt, sl_new, top_k=512, candidate_blocks=cb1_e,
        )
        assert torch.equal(tk1_g, tk1_e)
        assert torch.equal(cb1_g, cb1_e)
        assert torch.equal(tk2_g, tk2_e)

    def test_indexer_two_level_pruning_17k_and_long_context_65k_memory(self) -> None:
        dev = _require_sm100()
        torch.manual_seed(350)
        # S = 17000 > 2048 * 8 = 16384 -> Level-1 actually prunes blocks!
        seq_len = 17000
        q = torch.randn(seq_len, 32, 128, device=dev, dtype=torch.bfloat16)
        k = torch.randn(seq_len, 128, device=dev, dtype=torch.bfloat16)
        w = torch.randn(seq_len, 32, device=dev, dtype=torch.float32) * DSV41_INDEX_SOFTMAX_SCALE

        _, tk1, cb1 = dsv41_indexer_scores_and_topk_contiguous(
            q, k, w, top_k=512, is_candidate_source=True, candidate_topk_blocks=2048
        )
        _, tk2, _ = dsv41_indexer_scores_and_topk_contiguous(
            q, k, w, top_k=512, candidate_blocks=cb1
        )
        # Verify final token (n_vis=17000, 2125 blocks) selected 2048 blocks with newest block 2124 pinned!
        assert int(cb1[-1, -1].item()) == (seq_len - 1) // 8
        assert int((cb1[-1] >= 0).sum().item()) == 2048

        # Cross-check final row via paged decode at 0-ULP!
        page_size = 64
        n_pages = (seq_len + page_size - 1) // page_size
        kc = torch.zeros(n_pages, page_size, 128, device=dev, dtype=torch.bfloat16)
        dsv41_indexer_write_k_cache(k, kc, torch.arange(seq_len, device=dev, dtype=torch.int32))
        bt = torch.arange(n_pages, device=dev, dtype=torch.int32).unsqueeze(0)
        sl = torch.tensor([seq_len], device=dev, dtype=torch.int32)
        tk_p1, cb_p1 = dsv41_indexer_topk_paged(
            q[-1:].contiguous(), kc, w[-1:].contiguous(), bt, sl,
            top_k=512, is_candidate_source=True, candidate_topk_blocks=2048,
        )
        tk_p2, _ = dsv41_indexer_topk_paged(
            q[-1:].contiguous(), kc, w[-1:].contiguous(), bt, sl,
            top_k=512, candidate_blocks=cb_p1,
        )
        assert torch.equal(tk_p1[0], tk1[-1])
        assert torch.equal(cb_p1[0], cb1[-1])
        assert torch.equal(tk_p2[0], tk2[-1])

        # 65K+ long-context O(L) slab memory sanity + uint16 fallback
        del q, k, w, tk1, cb1, tk2, kc
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
        s_long = 65537
        q_l = torch.randn(s_long, 32, 128, device=dev, dtype=torch.bfloat16)
        k_l = torch.randn(s_long, 128, device=dev, dtype=torch.bfloat16)
        w_l = torch.randn(s_long, 32, device=dev, dtype=torch.float32) * DSV41_INDEX_SOFTMAX_SCALE
        _, tk_l, _ = dsv41_indexer_scores_and_topk_contiguous(
            q_l, k_l, w_l, top_k=512, pack_uint16=True
        )
        # > 65535 must auto-fallback to int32!
        assert tk_l.dtype is torch.int32
        peak_gb = torch.cuda.max_memory_allocated(dev) / (1024**3)
        assert peak_gb < 3.5, f"Peak memory {peak_gb:.2f} GiB exceeded O(L) slab budget!"

    def test_indexer_student_scores_0ulp_fwd_and_bwd_vs_fp64_oracle(self) -> None:
        dev = _require_sm100()
        torch.manual_seed(360)
        t_q, t_kv, top_k = 129, 257, 64
        q = torch.randn(t_q, 32, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
        k = torch.randn(t_kv, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
        w = (torch.randn(t_q, 32, device=dev, dtype=torch.float32) * DSV41_INDEX_SOFTMAX_SCALE).requires_grad_(True)

        sc_full, topk, _ = dsv41_indexer_scores_and_topk_contiguous(
            q.detach(), k.detach(), w.detach(), top_k=top_k, return_scores=True
        )
        # Forward student scores must match full scorer at EXACT 0-ULP on valid slots, -inf on -1 slots!
        st = dsv41_indexer_student_scores(q, k, w, topk)
        valid = topk >= 0
        gathered = sc_full.gather(1, topk.clamp_min(0).to(torch.int64))
        assert _diff_bits_f32(st.detach()[valid], gathered[valid]) == 0
        assert bool((st.detach()[~valid] == float("-inf")).all().item())

        # Backward with NaN/inf masked out of grad_output (and non-zero grad_output on -1 slots must be ignored!)
        g_out = torch.randn_like(st)
        g_out[~valid] = float("nan")  # kernel MUST zero grad on -1 slots (no NaN poisoning!)
        st.backward(g_out)
        assert not torch.isnan(q.grad).any()
        assert not torch.isnan(k.grad).any()
        assert not torch.isnan(w.grad).any()

        # Compare against independent FP64 PyTorch autograd oracle
        q_r = q.detach().to(torch.float64).requires_grad_(True)
        k_r = k.detach().to(torch.float64).requires_grad_(True)
        w_r = w.detach().to(torch.float64).requires_grad_(True)
        safe_idx = topk.clamp_min(0).to(torch.int64)
        k_sel = k_r[safe_idx]  # [T_q, top_k, D]
        dots = torch.einsum("qhd,qkd->qhk", q_r, k_sel)
        st_r = torch.einsum("qh,qhk->qk", w_r, torch.clamp(dots, min=0.0))
        g_clean = torch.where(valid, g_out.to(torch.float64), torch.zeros_like(st_r))
        (st_r * g_clean).sum().backward()

        assert F.cosine_similarity(q.grad.float().flatten(), q_r.grad.float().flatten(), dim=0).item() > 0.999
        assert F.cosine_similarity(k.grad.float().flatten(), k_r.grad.float().flatten(), dim=0).item() > 0.999
        assert F.cosine_similarity(w.grad.float().flatten(), w_r.grad.float().flatten(), dim=0).item() > 0.999

        # Non-contiguous / transposed Q, K, W + uint16 packed topk_idxs backward parity!
        q_nc = q.detach().transpose(0, 1).contiguous().transpose(0, 1).requires_grad_(True)
        k_nc = k.detach().transpose(0, 1).contiguous().transpose(0, 1).requires_grad_(True)
        w_nc = w.detach().transpose(0, 1).contiguous().transpose(0, 1).requires_grad_(True)
        assert not q_nc.is_contiguous() and not k_nc.is_contiguous() and not w_nc.is_contiguous()
        tk_u16 = dsv41_pack_topk_indices_uint16(topk, max_index_exclusive=t_kv)
        st_nc = dsv41_indexer_student_scores(q_nc, k_nc, w_nc, tk_u16)
        assert _diff_bits_f32(st_nc.detach()[valid], st.detach()[valid]) == 0
        st_nc.backward(g_out)
        assert _diff_bits_bf16(q_nc.grad.contiguous(), q.grad.contiguous()) == 0
        assert _diff_bits_f32(w_nc.grad.contiguous(), w.grad.contiguous()) == 0
        assert F.cosine_similarity(k_nc.grad.float().flatten(), k.grad.float().flatten(), dim=0).item() > 0.9999

    def test_indexer_gate2_fidelity_vs_fp32_oracle(self) -> None:
        dev = _require_sm100()
        torch.manual_seed(370)
        seq_len, top_k = 600, 128
        q = torch.randn(seq_len, 32, 128, device=dev, dtype=torch.bfloat16)
        k = torch.randn(seq_len, 128, device=dev, dtype=torch.bfloat16)
        w = torch.randn(seq_len, 32, device=dev, dtype=torch.float32) * DSV41_INDEX_SOFTMAX_SCALE

        sc, tk, cb = dsv41_indexer_scores_and_topk_contiguous(
            q, k, w, top_k=top_k, is_candidate_source=True, candidate_topk_blocks=48, return_scores=True
        )
        sc_ref, tk_ref, cb_ref = _oracle_indexer_scores_and_topk(
            q, k, w, top_k, is_candidate_source=True, candidate_topk_blocks=48
        )
        finite = torch.isfinite(sc_ref)
        max_err = (sc[finite] - sc_ref[finite]).abs().max().item()
        assert max_err < 1e-4, f"Gate 2 score diff {max_err} too large"
        # Tie-free random Gaussian scores should match >99.9% of top-k & candidate blocks
        tk_match = (tk == tk_ref).float().mean().item()
        cb_match = (cb == cb_ref).float().mean().item()
        assert tk_match >= 0.999, f"Gate 2 top-k match {tk_match:.4f} < 0.999"
        assert cb_match >= 0.999, f"Gate 2 cand-block match {cb_match:.4f} < 0.999"

    def test_packed_100plus_docs_zero_host_sync_and_0ulp(self) -> None:
        """Verify >64 packed docs (100 docs, Level-1 source + Level-2 filtered) stay 0-ULP with zero host sync."""
        dev = _require_sm100()
        torch.manual_seed(371)
        doc_lens = [(32 + (i * 13) % 97) if (i % 10 != 0) else (192 + (i // 10) * 16) for i in range(100)]
        t_total = sum(doc_lens)
        max_doc = max(doc_lens)
        offsets = [0]
        for dl in doc_lens:
            offsets.append(offsets[-1] + dl)
        cu = torch.tensor(offsets, device=dev, dtype=torch.int32)
        q = torch.randn(t_total, 32, 128, device=dev, dtype=torch.bfloat16)
        k = torch.randn(t_total, 128, device=dev, dtype=torch.bfloat16)
        w = torch.randn(t_total, 32, device=dev, dtype=torch.float32) * DSV41_INDEX_SOFTMAX_SCALE
        top_k = 128
        cand_topk_blocks = 24
        cand_block_size = 16

        _, tk_l1_ref, cb_ref = dsv41_indexer_scores_and_topk_contiguous(
            q,
            k,
            w,
            top_k=top_k,
            cu_seqlens_q=cu,
            cu_seqlens_k=cu,
            is_candidate_source=True,
            candidate_topk_blocks=cand_topk_blocks,
            candidate_block_size=cand_block_size,
            return_scores=True,
        )
        assert cb_ref is not None
        _, tk_l2_ref, _ = dsv41_indexer_scores_and_topk_contiguous(
            q,
            k,
            w,
            top_k=top_k,
            cu_seqlens_q=cu,
            cu_seqlens_k=cu,
            candidate_blocks=cb_ref,
            candidate_block_size=cand_block_size,
            return_scores=True,
        )

        # Warmup outside sync_debug_mode("error")
        _, tk_l1_w, cb_w = dsv41_indexer_scores_and_topk_contiguous(
            q,
            k,
            w,
            top_k=top_k,
            cu_seqlens_q=cu,
            cu_seqlens_k=cu,
            max_seqlen_k=max_doc,
            is_candidate_source=True,
            candidate_topk_blocks=cand_topk_blocks,
            candidate_block_size=cand_block_size,
            return_scores=False,
        )
        assert cb_w is not None and torch.equal(tk_l1_w, tk_l1_ref) and torch.equal(cb_w, cb_ref)
        _, tk_l2_w, _ = dsv41_indexer_scores_and_topk_contiguous(
            q,
            k,
            w,
            top_k=top_k,
            cu_seqlens_q=cu,
            cu_seqlens_k=cu,
            max_seqlen_k=max_doc,
            candidate_blocks=cb_w,
            candidate_block_size=cand_block_size,
            return_scores=False,
        )
        assert torch.equal(tk_l2_w, tk_l2_ref)
        torch.cuda.synchronize(dev)

        prev_mode = torch.cuda.get_sync_debug_mode()
        torch.cuda.set_sync_debug_mode("error")
        try:
            _, tk_l1, cb = dsv41_indexer_scores_and_topk_contiguous(
                q,
                k,
                w,
                top_k=top_k,
                cu_seqlens_q=cu,
                cu_seqlens_k=cu,
                max_seqlen_k=max_doc,
                is_candidate_source=True,
                candidate_topk_blocks=cand_topk_blocks,
                candidate_block_size=cand_block_size,
                return_scores=False,
            )
            assert cb is not None
            _, tk_l2, _ = dsv41_indexer_scores_and_topk_contiguous(
                q,
                k,
                w,
                top_k=top_k,
                cu_seqlens_q=cu,
                cu_seqlens_k=cu,
                max_seqlen_k=max_doc,
                candidate_blocks=cb,
                candidate_block_size=cand_block_size,
                return_scores=False,
            )
        finally:
            torch.cuda.set_sync_debug_mode(prev_mode)
        assert torch.equal(tk_l1, tk_l1_ref)
        assert torch.equal(cb, cb_ref)
        assert torch.equal(tk_l2, tk_l2_ref)
