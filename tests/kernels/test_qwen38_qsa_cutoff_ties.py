# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Regression for distinct native top-k memberships at an equal-score cutoff
and bit-exact unscaled QSA indexer score parity with vLLM 0.32."""
import math
from pathlib import Path
import struct

import pytest
import torch

from invariant_kernel.kernels.qwen38.qsa.topk import qwen38_qsa_resolve_cutoff_ties


def test_qsa_contiguous_score_kernel_has_no_irrational_divisor():
    """Lock vLLM 0.32 unscaled FP32 indexer scores (no /sqrt(128) false-tie collapse)."""
    root = Path(__file__).resolve().parents[2]
    source = (
        root / "src/invariant_kernel/kernels/qwen38/qsa/contiguous.py"
    ).read_text(encoding="utf-8")
    score_kernel = source[
        source.index("def _qwen38_qsa_contiguous_score_kernel(") : source.index(
            "def _qwen38_qsa_contiguous_qk_gate_kernel("
        )
    ]
    select_fn = source[
        source.index("def qwen38_qsa_select_contiguous_tokens(") : source.index(
            "def qwen38_qsa_contiguous_qk_gate("
        )
    ]
    assert "score_divisor" not in score_kernel
    assert "score_divisor" not in select_fn
    assert "math.sqrt" not in select_fn


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA arithmetic test")
def test_qsa_contiguous_scores_match_vllm_v32_unscaled_bitwise():
    """Verify 0-bit FP32 indexer score parity across ROW_BLOCK={1,4,16} vs vLLM 0.32."""
    triton = pytest.importorskip("triton")
    v32_idx = pytest.importorskip("vllm.models.qwen4_exp.nvidia.ops.qsa_indexer")
    from invariant_kernel.integrations.vllm.qwen3_8 import qsa as vllm_qsa_mod
    from invariant_kernel.kernels.qwen38.qsa.contiguous import (
        _qwen38_qsa_contiguous_score_kernel,
    )

    prev_mod = vllm_qsa_mod._NATIVE_INDEXER_MODULE
    vllm_qsa_mod._NATIVE_INDEXER_MODULE = v32_idx
    try:
        torch.manual_seed(42)
        page_size = 400  # vLLM 0.32 compressed K page_size (block_size=1600 // 4)
        num_pages = 8
        k_cache = (
            torch.randn((num_pages, page_size, 1, 128), device="cuda", dtype=torch.bfloat16)
            * 0.5
        )
        bt = torch.tensor([[3, 1, 6], [5, 0, 2]], device="cuda", dtype=torch.int32)
        k_dense = torch.stack(
            [
                torch.cat([k_cache[3, :, 0], k_cache[1, :, 0], k_cache[6, :, 0]], dim=0),
                torch.cat([k_cache[5, :, 0], k_cache[0, :, 0], k_cache[2, :, 0]], dim=0),
            ],
            dim=0,
        ).contiguous()

        q_dec = torch.randn((2, 4, 128), device="cuda", dtype=torch.bfloat16) * 0.5
        vis_dec = torch.tensor([573, 900], device="cuda", dtype=torch.int32)
        cols = bt.shape[1] * page_size
        logits_v32_dec = torch.full(
            (2, cols), -float("inf"), device="cuda", dtype=torch.float32
        )
        v32_idx._qsa_mqa_paged_uniform_kernel[(2, triton.cdiv(cols, 64))](
            q_dec,
            k_cache,
            bt,
            vis_dec,
            logits_v32_dec,
            q_dec.stride(0),
            q_dec.stride(1),
            k_cache.stride(0),
            k_cache.stride(1),
            bt.stride(0),
            logits_v32_dec.stride(0),
            PAGE_SIZE=page_size,
            PAGE_TABLE_WIDTH=bt.shape[1],
            NUM_HEADS=4,
            HEAD_DIM=128,
            DECODE_QUERY_LEN=1,
            BLOCK_N=64,
            TILES_PER_PROG=1,
            STAGES=2,
            num_warps=2,
        )

        slens = torch.tensor([4800, 4800], device="cuda", dtype=torch.int32)
        for rb in (1, 4, 16):
            if rb == 1:
                q_c = q_dec
                t2r = torch.tensor([0, 1], device="cuda", dtype=torch.int32)
                qpos = torch.tensor([573 * 4 - 1, 900 * 4 - 1], device="cuda", dtype=torch.int64)
            else:
                q_c = torch.cat(
                    [
                        q_dec[0:1].expand(rb, -1, -1),
                        q_dec[1:2].expand(rb, -1, -1),
                        q_dec,
                    ],
                    dim=0,
                ).contiguous()
                t2r = torch.cat(
                    [
                        torch.zeros(rb, dtype=torch.int32),
                        torch.ones(rb, dtype=torch.int32),
                        torch.tensor([0, 1], dtype=torch.int32),
                    ]
                ).cuda()
                qpos = torch.cat(
                    [
                        torch.full((rb,), 573 * 4 - 1, dtype=torch.int64),
                        torch.full((rb,), 900 * 4 - 1, dtype=torch.int64),
                        torch.tensor([573 * 4 - 1, 900 * 4 - 1], dtype=torch.int64),
                    ]
                ).cuda()
            vis_out = torch.empty((q_c.shape[0],), device="cuda", dtype=torch.int32)
            logits_c = torch.full(
                (q_c.shape[0], cols), -float("inf"), device="cuda", dtype=torch.float32
            )
            _qwen38_qsa_contiguous_score_kernel[
                (triton.cdiv(q_c.shape[0], rb), triton.cdiv(cols, 64))
            ](
                q_c,
                k_dense,
                t2r,
                qpos,
                slens,
                vis_out,
                logits_c,
                q_c.stride(0),
                q_c.stride(1),
                q_c.stride(2),
                k_dense.stride(0),
                k_dense.stride(1),
                k_dense.stride(2),
                logits_c.stride(0),
                cols,
                2,
                NUM_HEADS=4,
                HEAD_DIM=128,
                BLOCK_N=64,
                BLOCK_D=128,
                TILES_PER_PROG=1,
                STAGES=2,
                MAX_N=16,
                COMPRESS_RATIO=4,
                num_rows=q_c.shape[0],
                ROW_BLOCK=rb,
                num_warps=2,
            )
            assert torch.equal(
                logits_c[0, :573].view(torch.int32),
                logits_v32_dec[0, :573].view(torch.int32),
            )
            assert torch.equal(
                logits_c[rb if rb > 1 else 1, :900].view(torch.int32),
                logits_v32_dec[1, :900].view(torch.int32),
            )
            if rb > 1:
                assert torch.equal(
                    logits_c[2 * rb, :573].view(torch.int32),
                    logits_v32_dec[0, :573].view(torch.int32),
                )
                assert torch.equal(
                    logits_c[2 * rb + 1, :900].view(torch.int32),
                    logits_v32_dec[1, :900].view(torch.int32),
                )

        q_pref = torch.cat(
            [q_dec[0:1].expand(100, -1, -1), q_dec[1:2].expand(100, -1, -1)], dim=0
        ).contiguous()
        qsl = torch.tensor([0, 100, 200], device="cuda", dtype=torch.int32)
        vis_p = torch.cat(
            [
                torch.full((100,), 573, dtype=torch.int32),
                torch.full((100,), 900, dtype=torch.int32),
            ]
        ).cuda()
        ws = torch.empty((200 * cols,), device="cuda", dtype=torch.float32)
        logits_pref = vllm_qsa_mod._v32_fixed_prefill_logits(
            q_pref, k_cache, bt, qsl, vis_p, ws, 100, cols, 0, 200
        )
        assert torch.equal(
            logits_pref[0, :573].view(torch.int32),
            logits_v32_dec[0, :573].view(torch.int32),
        )
        assert torch.equal(
            logits_pref[100, :900].view(torch.int32),
            logits_v32_dec[1, :900].view(torch.int32),
        )
    finally:
        vllm_qsa_mod._NATIVE_INDEXER_MODULE = prev_mod


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA arithmetic test")
def test_qsa_contiguous_1ulp_cutoff_near_tie_matches_vllm_v32():
    """Construct a 1-ULP raw FP32 cutoff gap that collapses under /sqrt(128).

    Block 179 has raw FP32 score 1 ULP strictly greater than block 164, while
    float32(raw_164 / sqrt(128)) == float32(raw_179 / sqrt(128)). Without
    /sqrt(128), both vLLM 0.32 paged decode and contiguous selection must
    admit block 179 (tokens 716..719) and exclude block 164 (tokens 656..659).
    """
    v32_idx = pytest.importorskip("vllm.models.qwen4_exp.nvidia.ops.qsa_indexer")
    from invariant_kernel.integrations.vllm.qwen3_8.qsa_selection import (
        qwen38_qsa_v32_ordered_expand_block_indices,
    )
    from invariant_kernel.kernels.qwen38.qsa.contiguous import (
        qwen38_qsa_select_contiguous_tokens,
    )

    # In [sqrt(2), 2.0), dividing by sqrt(128) crosses the power-of-two boundary
    # 0.125 = 2^-3, so 1 ULP in [1.5, 2.0) maps to ~0.707 ULP in [0.125, 0.177),
    # collapsing ~29.3% of adjacent FP32 pairs into exact ties.
    base = 1.5
    sqrt128_f32 = struct.unpack("<f", struct.pack("<f", math.sqrt(128.0)))[0]
    chosen_pair = None
    for k_step in range(1, 200):
        v_lo = torch.tensor(k_step * (2.0**-23), dtype=torch.bfloat16)
        v_hi = torch.tensor((k_step + 1) * (2.0**-23), dtype=torch.bfloat16)
        raw_lo = struct.unpack("<f", struct.pack("<f", base + float(v_lo)))[0]
        raw_hi = struct.unpack("<f", struct.pack("<f", base + float(v_hi)))[0]
        if raw_hi <= raw_lo:
            continue
        div_lo = struct.unpack("<f", struct.pack("<f", raw_lo / sqrt128_f32))[0]
        div_hi = struct.unpack("<f", struct.pack("<f", raw_hi / sqrt128_f32))[0]
        if div_lo == div_hi:
            chosen_pair = (v_lo, v_hi, raw_lo, raw_hi)
            break
    assert chosen_pair is not None, "failed to find BF16-realizable 1-ULP /sqrt(128) collision"
    v_lo, v_hi, _, _ = chosen_pair

    # 573 visible blocks (seq_len=2295, q_pos=2294, matching Step 1 row=6).
    # 511 blocks get score 4.0 (strictly above cutoff), block 164 gets raw_lo,
    # block 179 gets raw_hi (> raw_lo), all remaining blocks get 0.0.
    page_size = 400
    num_pages = 2
    cols = num_pages * page_size  # 800 compressed blocks
    k_dense = torch.zeros((1, cols, 128), device="cuda", dtype=torch.bfloat16)
    high_blocks = [b for b in range(573) if b not in (164, 179)][:511]
    assert len(high_blocks) == 511
    k_dense[0, high_blocks, 0] = 4.0
    k_dense[0, 164, 0] = base
    k_dense[0, 164, 1] = v_lo.cuda()
    k_dense[0, 179, 0] = base
    k_dense[0, 179, 1] = v_hi.cuda()

    q_one = torch.zeros((1, 4, 128), device="cuda", dtype=torch.bfloat16)
    q_one[0, 0, 0] = 1.0
    q_one[0, 0, 1] = 1.0

    # Paged vLLM 0.32 cache matching k_dense
    k_cache = k_dense.view(num_pages, page_size, 1, 128).contiguous()
    bt = torch.tensor([[0, 1]], device="cuda", dtype=torch.int32)
    vis = torch.tensor([573], device="cuda", dtype=torch.int32)
    qpos_one = torch.tensor([2294], device="cuda", dtype=torch.int64)
    v32_blocks = torch.empty((1, 512), device="cuda", dtype=torch.int32)
    v32_idx.qsa_select_paged_decode(
        q_one, k_cache, bt, vis, 2048, 4, 1, v32_blocks
    )
    v32_out = torch.empty((1, 2052), device="cuda", dtype=torch.int32)
    qwen38_qsa_v32_ordered_expand_block_indices(
        v32_blocks, qpos_one, vis, 4, 2048, v32_out
    )
    v32_tokens = v32_out[0, :2051]

    # Contiguous selection across rows={1, 8, 64, 128} (ROW_BLOCK={1,4,16},
    # cooperative_topk & persistent_topk) must match vLLM 0.32 bit-for-bit!
    slens = torch.tensor([2295], device="cuda", dtype=torch.int32)
    for rows in (1, 8, 64, 128):
        q_batch = q_one.expand(rows, -1, -1).contiguous()
        t2r = torch.zeros((rows,), device="cuda", dtype=torch.int32)
        qpos = torch.full((rows,), 2294, device="cuda", dtype=torch.int64)
        cont_tokens = qwen38_qsa_select_contiguous_tokens(
            q_batch, k_dense, t2r, qpos, slens
        )
        assert torch.equal(cont_tokens[0], v32_tokens), (
            f"contiguous selection diverged from vLLM 0.32 at rows={rows}"
        )
        assert torch.equal(cont_tokens[-1], v32_tokens)
        selected_set = set(cont_tokens[0, :2048].tolist())
        assert 716 in selected_set and 656 not in selected_set


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA arithmetic test")
def test_distinct_native_cutoff_choices_resolve_to_same_membership():
    # Real DAPO failure had 1719 visible blocks and equal FP32 scores for
    # blocks 1137/1447. Either one was admitted as the 512th block by CUDA.
    scores = torch.zeros((2, 2099), device="cuda")
    scores[:, :511] = 10
    scores[:, [1137, 1447]] = 9.487264633178711
    visible = torch.full((2,), 1719, device="cuda", dtype=torch.int32)
    blocks = torch.arange(512, device="cuda", dtype=torch.int32).expand(2, -1).clone()
    blocks[0, -1], blocks[1, -1] = 1447, 1137
    blocks[1] = blocks[1].flip(0)

    result = qwen38_qsa_resolve_cutoff_ties(scores, visible, blocks)

    expected = torch.cat((torch.arange(511, device="cuda", dtype=torch.int32),
                          torch.tensor([1137], device="cuda", dtype=torch.int32)))
    assert torch.equal(result.sort(dim=-1).values, expected.expand(2, -1))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA arithmetic test")
def test_invisible_ties_and_short_history_do_not_change_native_output():
    scores = torch.ones((2, 2099), device="cuda")
    scores[0, :512] = torch.arange(512, device="cuda") + 2
    # Scores outside visibility must never enter the selected set.
    scores[:, 1719:] = 10000
    visible = torch.tensor([1719, 7], device="cuda", dtype=torch.int32)
    blocks = torch.arange(511, -1, -1, device="cuda", dtype=torch.int32).expand(2, -1).clone()
    blocks[1].fill_(-1)
    blocks[1, :7] = torch.arange(7, device="cuda", dtype=torch.int32)
    expected = blocks.clone()

    qwen38_qsa_resolve_cutoff_ties(scores, visible, blocks)

    assert torch.equal(blocks, expected)
