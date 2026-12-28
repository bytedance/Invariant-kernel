# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Tests for Inkling-2-Small 0-ULP Static/Dynamic ShortConv and Block AttnRes kernels.

CPU tests verify exact reference oracles, packed varlen / paged cache equivalence,
unpacked-tuple gradient checkpointing, and FP64 `torch.autograd.gradcheck` across
all static/dynamic ShortConv and Block AttnRes backward paths.

GPU (`@pytest.mark.gpu`) tests verify SM100 0-ULP `P == D == F` bitwise parity across
batch sizes `{1, 7, 129, 256, 257, 1025}`, TP=8 (`N=4`) == TP=1 (`N=32`) dynamic tap
projections, CUDA Graph changed-input replay, `int64`/varlen boundaries, and SM100
backward gradients.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
import torch.utils.checkpoint as ckpt

from invariant_kernel.kernels.common.arch import is_sm100
from invariant_kernel.kernels.common.linear import sm100_core
from invariant_kernel.kernels.inkling2.attn_res import (
    INKLING2_ATTN_RES_EPS,
    INKLING2_ATTN_RES_HIDDEN_SIZE,
    INKLING2_ATTN_RES_NORM_EPS,
    inkling2_attn_res,
    inkling2_attn_res_reference,
    inkling2_attn_res_stacked,
)
from invariant_kernel.kernels.inkling2.sconv import (
    ATTN_STREAM,
    INKLING2_DYNAMIC_SCONV_SCALE,
    INKLING2_SCONV_HEAD_DIM,
    INKLING2_SCONV_HIDDEN_SIZE,
    INKLING2_STATIC_SCONV_SCALE,
    K_STREAM,
    MLP_STREAM,
    V_STREAM,
    _select_dynamic_tap_proj_spec,
    fill_sconv_seq_metadata_inkling2,
    inkling2_dynamic_sconv_paged,
    inkling2_dynamic_sconv_reference,
    inkling2_dynamic_sconv_varlen,
    inkling2_dynamic_sconv_with_proj,
    inkling2_dynamic_tap_proj,
    inkling2_sconv_paged_reference,
    inkling2_static_sconv_paged,
    inkling2_static_sconv_reference,
    inkling2_static_sconv_varlen,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_INKLING2_KERNELS_DIR = _REPO_ROOT / "src" / "invariant_kernel" / "kernels" / "inkling2"

_BATCH_SIZES: tuple[int, ...] = (1, 7, 129, 256, 257, 1025)


def _require_sm100() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    dev = torch.device("cuda")
    if not is_sm100(dev):
        pytest.skip("SM100/B200 required")
    return dev


def _make_paged_conv_metadata(
    seq_lens: list[int],
    *,
    block_size: int,
    device: torch.device,
    perm_blocks: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Construct full-prefill vLLM `InklingSconvMetadata` for variable-length requests."""
    num_reqs = len(seq_lens)
    max_blocks = max(1, max((s + block_size - 1) // block_size for s in seq_lens))
    total_blocks = sum(max(1, (s + block_size - 1) // block_size) for s in seq_lens)
    if perm_blocks and total_blocks > 1:
        g = torch.Generator(device="cpu").manual_seed(42)
        phys_pool = torch.randperm(total_blocks, generator=g).tolist()
    else:
        phys_pool = list(range(total_blocks))

    block_table = torch.zeros((num_reqs, max_blocks), dtype=torch.int32)
    positions_list: list[int] = []
    seq_idx_list: list[int] = []
    slot_list: list[int] = []
    qstart_list: list[int] = []

    cursor_blk = 0
    cursor_tok = 0
    for req_i, slen in enumerate(seq_lens):
        n_blks = max(1, (slen + block_size - 1) // block_size)
        for lb in range(n_blks):
            block_table[req_i, lb] = phys_pool[cursor_blk + lb]
        for p in range(slen):
            pb = phys_pool[cursor_blk + (p // block_size)]
            positions_list.append(p)
            seq_idx_list.append(req_i)
            slot_list.append(pb * block_size + (p % block_size))
            qstart_list.append(cursor_tok)
        cursor_blk += n_blks
        cursor_tok += slen

    return (
        torch.tensor(positions_list, dtype=torch.int64, device=device),
        block_table.to(device=device),
        torch.tensor(seq_idx_list, dtype=torch.int32, device=device),
        torch.tensor(slot_list, dtype=torch.int64, device=device),
        torch.tensor(qstart_list, dtype=torch.int32, device=device),
        total_blocks,
    )


def _make_same_step_prefix_share_batch(
    *,
    ncomp: int = 256,
    nnew_r1: int = 144,
    block_size: int = 4,
    pad_tokens: int = 8,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Build same-step prefix-sharing metadata with `r1` BEFORE `r0` (reproduces `#216` P0).

    Layout:
      - `req 0` (`r1`): `ncomp` cached prefix tokens (`pos=0..ncomp-1`) sharing physical
        blocks `0 .. prefix_blocks-1`, computing `nnew_r1` suffix tokens (`pos=ncomp..total-1`)
        at `toff = 0 .. nnew_r1-1` (`qstart = 0`) into private suffix blocks.
      - `req 1` (`r0`): cold prefill (`ncomp=0`), computing all `total = ncomp + nnew_r1`
        tokens (`pos=0..total-1`) at `toff = nnew_r1 .. nnew_r1+total-1` (`qstart = nnew_r1`),
        writing the shared prefix physical blocks `0 .. prefix_blocks-1` in this very step.
      - Optional trailing CUDA-Graph padding rows (`slot = -1`).
    """
    assert ncomp > 0 and (ncomp % block_size) == 0
    assert nnew_r1 > 0 and (nnew_r1 % block_size) == 0
    total_len = ncomp + nnew_r1
    prefix_blocks = ncomp // block_size
    suffix_blocks = nnew_r1 // block_size
    max_blocks = total_len // block_size
    total_blocks = prefix_blocks + 2 * suffix_blocks

    # Shared prefix blocks [0..prefix_blocks-1]; r0 suffix [prefix_blocks..prefix_blocks+suffix_blocks-1];
    # r1 suffix [prefix_blocks+suffix_blocks..total_blocks-1].
    block_table = torch.zeros((2, max_blocks), dtype=torch.int32)
    for lb in range(prefix_blocks):
        block_table[0, lb] = lb
        block_table[1, lb] = lb
    for sb in range(suffix_blocks):
        block_table[0, prefix_blocks + sb] = prefix_blocks + suffix_blocks + sb
        block_table[1, prefix_blocks + sb] = prefix_blocks + sb

    positions_list: list[int] = []
    seq_idx_list: list[int] = []
    slot_list: list[int] = []
    qstart_list: list[int] = []

    # r1 (seq_idx=0) first: pos=ncomp..total_len-1, qstart=0
    for p in range(ncomp, total_len):
        pb = int(block_table[0, p // block_size].item())
        positions_list.append(p)
        seq_idx_list.append(0)
        slot_list.append(pb * block_size + (p % block_size))
        qstart_list.append(0)

    # r0 (seq_idx=1) second: pos=0..total_len-1, qstart=nnew_r1
    qstart_r0 = nnew_r1
    for p in range(total_len):
        pb = int(block_table[1, p // block_size].item())
        positions_list.append(p)
        seq_idx_list.append(1)
        slot_list.append(pb * block_size + (p % block_size))
        qstart_list.append(qstart_r0)

    for _ in range(pad_tokens):
        positions_list.append(0)
        seq_idx_list.append(0)
        slot_list.append(-1)
        qstart_list.append(0)

    return (
        torch.tensor(positions_list, dtype=torch.int64, device=device),
        block_table.to(device=device),
        torch.tensor(seq_idx_list, dtype=torch.int32, device=device),
        torch.tensor(slot_list, dtype=torch.int64, device=device),
        torch.tensor(qstart_list, dtype=torch.int32, device=device),
        total_blocks,
    )


def _run_paged_chunked_or_decode(
    x: torch.Tensor,
    weight: torch.Tensor,
    seq_lens: list[int],
    *,
    chunk_size: int,
    num_heads: int,
    stream_offset: int,
    stream_width: int,
    packed_d: int,
    block_size: int = 4,
    dyn: torch.Tensor | None = None,
    head_dim: int = INKLING2_SCONV_HEAD_DIM,
    addend: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
) -> torch.Tensor:
    """Simulate vLLM chunked prefill (`chunk_size > 1`) or decode (`chunk_size == 1`) over paged cache."""
    device = x.device
    positions_all, block_table, seq_idx_all, slot_all, _, total_blocks = _make_paged_conv_metadata(
        seq_lens, block_size=block_size, device=device, perm_blocks=True
    )
    cache = torch.zeros(
        (total_blocks, num_heads, block_size, packed_d),
        dtype=torch.bfloat16,
        device=device,
    )
    # Build per-request token ranges.
    req_offsets: list[int] = [0]
    for slen in seq_lens:
        req_offsets.append(req_offsets[-1] + slen)

    out = torch.empty_like(x, dtype=torch.bfloat16)
    max_len = max(seq_lens) if seq_lens else 0
    for step_start in range(0, max_len, chunk_size):
        step_rows: list[int] = []
        step_qstarts: list[int] = []
        cur_local = 0
        for req_i, slen in enumerate(seq_lens):
            lo = step_start
            hi = min(step_start + chunk_size, slen)
            if lo >= hi:
                continue
            base = req_offsets[req_i]
            for pos in range(lo, hi):
                step_rows.append(base + pos)
                step_qstarts.append(cur_local)
            cur_local += hi - lo
        if not step_rows:
            continue
        row_idx = torch.tensor(step_rows, dtype=torch.int64, device=device)
        x_step = x.index_select(0, row_idx).contiguous()
        pos_step = positions_all.index_select(0, row_idx)
        seq_step = seq_idx_all.index_select(0, row_idx)
        slot_step = slot_all.index_select(0, row_idx)
        qstart_step = torch.tensor(step_qstarts, dtype=torch.int32, device=device)

        if dyn is not None:
            dyn_step = dyn.index_select(0, row_idx).contiguous()
            y_step = inkling2_dynamic_sconv_paged(
                x_step,
                weight,
                dyn_step,
                cache,
                pos_step,
                block_table,
                seq_step,
                slot_step,
                qstart_step,
                stream_offset,
                stream_width,
                head_dim=head_dim,
            )
        else:
            add_step = addend.index_select(0, row_idx).contiguous() if addend is not None else None
            res_step = (
                residual.index_select(0, row_idx).contiguous() if residual is not None else None
            )
            y_step = inkling2_static_sconv_paged(
                x_step,
                weight,
                cache,
                pos_step,
                block_table,
                seq_step,
                slot_step,
                qstart_step,
                stream_offset,
                stream_width,
                addend=add_step,
                residual=res_step,
            )
        out.index_copy_(0, row_idx, y_step)
    return out


# ============================================================================
# CPU Tests: Static k=4 ShortConv Oracle, Paged Equivalence & Autograd Gradcheck
# ============================================================================


@pytest.mark.kernel
class TestInkling2StaticSconvCpu:
    def test_static_sconv_exact_formula_and_bf16_weight_rounding(self) -> None:
        torch.manual_seed(0)
        t_len, channels = 11, 32
        x = torch.randn(t_len, channels, dtype=torch.bfloat16)
        w_f32 = torch.randn(channels, 4, dtype=torch.float32) * 0.25
        w_bf16 = w_f32.to(torch.bfloat16)
        cu = torch.tensor([0, 1, 3, 6, 11], dtype=torch.int32)

        y_from_f32 = inkling2_static_sconv_reference(x, w_f32, cu_seqlens=cu)
        y_from_bf16 = inkling2_static_sconv_reference(x, w_bf16, cu_seqlens=cu)
        y_from_3d = inkling2_static_sconv_reference(x, w_bf16.unsqueeze(1), cu_seqlens=cu)

        # FP32 master weight must round to BF16 before tap accumulation -> 0-ULP vs BF16 weight.
        assert torch.equal(y_from_f32, y_from_bf16)
        assert torch.equal(y_from_3d, y_from_bf16)

        # Verify scalar oldest-tap-first formula directly.
        x_f64 = x.to(torch.float64)
        w_f64 = w_bf16.to(torch.float64)
        scale_f32 = torch.tensor(INKLING2_STATIC_SCONV_SCALE, dtype=torch.float32)
        for s0, s1 in [(0, 1), (1, 3), (3, 6), (6, 11)]:
            for t in range(s0, s1):
                acc = torch.zeros(channels, dtype=torch.float32)
                for k in range(4):
                    lag = 3 - k
                    xt = x_f64[t - lag] if (t - lag) >= s0 else torch.zeros(channels, dtype=torch.float64)
                    acc = (xt * w_f64[:, k] + acc.to(torch.float64)).to(torch.float32)
                expected = ((acc + x[t].to(torch.float32)) * scale_f32).to(torch.bfloat16)
                assert torch.equal(y_from_bf16[t], expected)

    def test_static_sconv_varlen_vs_paged_prefill_chunked_decode_and_padding(self) -> None:
        torch.manual_seed(1)
        seq_lens = [1, 2, 3, 4, 7, 13]
        t_len = sum(seq_lens)
        num_heads, stream_width = 2, 64
        channels = num_heads * stream_width
        packed_d = 256
        stream_offset = 16

        x = torch.randn(t_len, channels, dtype=torch.bfloat16)
        w = torch.randn(channels, 4, dtype=torch.bfloat16) * 0.3
        addend = torch.randn(t_len, channels, dtype=torch.bfloat16)
        residual = torch.randn(t_len, channels, dtype=torch.bfloat16)
        cu = torch.tensor([0, 1, 3, 6, 10, 17, 30], dtype=torch.int32)

        for use_add, use_res in ((False, False), (True, False), (True, True)):
            add_arg = addend if use_add else None
            res_arg = residual if use_res else None
            y_varlen = inkling2_static_sconv_varlen(
                x, w, cu_seqlens=cu, addend=add_arg, residual=res_arg
            )
            y_prefill = _run_paged_chunked_or_decode(
                x,
                w,
                seq_lens,
                chunk_size=max(seq_lens),
                num_heads=num_heads,
                stream_offset=stream_offset,
                stream_width=stream_width,
                packed_d=packed_d,
                addend=add_arg,
                residual=res_arg,
            )
            y_chunk3 = _run_paged_chunked_or_decode(
                x,
                w,
                seq_lens,
                chunk_size=3,
                num_heads=num_heads,
                stream_offset=stream_offset,
                stream_width=stream_width,
                packed_d=packed_d,
                addend=add_arg,
                residual=res_arg,
            )
            y_decode = _run_paged_chunked_or_decode(
                x,
                w,
                seq_lens,
                chunk_size=1,
                num_heads=num_heads,
                stream_offset=stream_offset,
                stream_width=stream_width,
                packed_d=packed_d,
                addend=add_arg,
                residual=res_arg,
            )
            assert torch.equal(y_prefill, y_varlen)
            assert torch.equal(y_chunk3, y_varlen)
            assert torch.equal(y_decode, y_varlen)

        # Verify padding tokens (slot_mapping < 0) do not mutate cache and residual may alias out.
        pos, bt, sidx, slots, qstart, n_blks = _make_paged_conv_metadata(
            [4], block_size=4, device=torch.device("cpu")
        )
        cache = torch.full((n_blks, num_heads, 4, packed_d), 7.0, dtype=torch.bfloat16)
        slots_pad = torch.cat([slots, torch.tensor([-1, -1], dtype=torch.int64)])
        pos_pad = torch.cat([pos, torch.tensor([99, 100], dtype=torch.int64)])
        sidx_pad = torch.cat([sidx, torch.tensor([0, 0], dtype=torch.int32)])
        qstart_pad = torch.cat([qstart, torch.tensor([0, 0], dtype=torch.int32)])
        x_pad = torch.randn(6, channels, dtype=torch.bfloat16)
        add_pad = torch.randn(6, channels, dtype=torch.bfloat16)
        res_alias = torch.randn(6, channels, dtype=torch.bfloat16)
        res_orig = res_alias.clone()
        y_alias = inkling2_static_sconv_paged(
            x_pad,
            w,
            cache,
            pos_pad,
            bt,
            sidx_pad,
            slots_pad,
            qstart_pad,
            stream_offset,
            stream_width,
            addend=add_pad,
            residual=res_alias,
            out=res_alias,
        )
        assert y_alias.data_ptr() == res_alias.data_ptr()
        y_exp_4 = inkling2_static_sconv_reference(
            x_pad[:4], w, addend=add_pad[:4], residual=res_orig[:4]
        )
        assert torch.equal(y_alias[:4], y_exp_4)
        assert (K_STREAM, V_STREAM, ATTN_STREAM, MLP_STREAM) == (0, 1, 2, 3)
        y_paged_ref = inkling2_sconv_paged_reference(
            x_pad[:4],
            w,
            torch.zeros((n_blks, num_heads, 4, packed_d), dtype=torch.bfloat16),
            pos,
            bt,
            sidx,
            slots,
            qstart,
            stream_offset,
            stream_width,
            addend=add_pad[:4],
            residual=res_orig[:4],
        )
        assert torch.equal(y_paged_ref, y_exp_4)
        # Unused cache slices outside stream_offset..stream_offset+stream_width stay untouched.
        assert torch.all(cache[:, :, :, :stream_offset] == 7.0)

        # Verify unified runtime cache_block_size=16 and non-contiguous row-strided x (qkvr slice).
        x_wide = torch.randn(t_len, channels + 96, dtype=torch.bfloat16)
        x_strided = x_wide[:, 32 : 32 + channels]
        assert not x_strided.is_contiguous() and x_strided.stride(1) == 1
        y_strided_varlen = inkling2_static_sconv_varlen(x_strided, w, cu_seqlens=cu)
        y_strided_blk16 = _run_paged_chunked_or_decode(
            x_strided,
            w,
            seq_lens,
            chunk_size=5,
            num_heads=num_heads,
            stream_offset=stream_offset,
            stream_width=stream_width,
            packed_d=packed_d,
            block_size=16,
        )
        assert torch.equal(y_strided_varlen, inkling2_static_sconv_varlen(x_strided.contiguous(), w, cu_seqlens=cu))
        assert torch.equal(y_strided_blk16, y_strided_varlen)

    def test_static_sconv_same_step_prefix_share_r1_before_r0_poisoned_cache(self) -> None:
        """Regression for `#216` P0: same-step prefix sharing (`r1` before `r0`, NaN cache) + 2-pass AST guardrail."""
        # 1. Structural AST guardrail: Pass 1 writes cache, Pass 2 is pure-read (zero cache_ptr stores),
        #    and both static & dynamic paged launchers invoke Pass 1 before Pass 2.
        sconv_src = (_INKLING2_KERNELS_DIR / "sconv.py").read_text(encoding="utf-8")
        tree = ast.parse(sconv_src)
        fn_map = {
            node.name: node
            for node in tree.body
            if isinstance(node, ast.FunctionDef)
        }
        assert "_inkling2_sconv_cache_write_kernel" in fn_map
        assert "_inkling2_sconv_paged_fwd_kernel" in fn_map
        assert "_launch_sconv_paged_cache_write" in fn_map

        # Pass 2 must ONLY store to out_ptr (never write cache_ptr inline).
        fwd_stores = [
            ast.unparse(node)
            for node in ast.walk(fn_map["_inkling2_sconv_paged_fwd_kernel"])
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "store"
        ]
        assert len(fwd_stores) == 1 and "out_ptr" in fwd_stores[0]
        assert not any("cache_ptr" in s or "dst" in s for s in fwd_stores)

        # Both paged launchers must call Pass 1 before Pass 2.
        for launcher in ("inkling2_static_sconv_paged", "inkling2_dynamic_sconv_paged"):
            calls = [
                node.func.id if isinstance(node.func, ast.Name) else ast.unparse(node.func)
                for node in ast.walk(fn_map[launcher])
                if isinstance(node, ast.Call)
            ]
            idx_write = next(
                (i for i, c in enumerate(calls) if c == "_launch_sconv_paged_cache_write"),
                -1,
            )
            idx_fwd = next(
                (i for i, c in enumerate(calls) if "_inkling2_sconv_paged_fwd_kernel" in c),
                -1,
            )
            assert 0 <= idx_write < idx_fwd, f"{launcher} must invoke cache write before paged fwd"

        # 2. Functional CPU check: r1 (ncomp=256, nnew=144) BEFORE r0 (ncomp=0, nnew=400) on NaN cache.
        torch.manual_seed(216)
        ncomp, nnew_r1, pad_n = 256, 144, 4
        total_len = ncomp + nnew_r1
        num_heads, stream_width, stream_offset, packed_d = 1, 32, 16, 64
        channels = num_heads * stream_width

        x_prefix = torch.randn(ncomp, channels, dtype=torch.bfloat16)
        x_r0_suffix = torch.randn(nnew_r1, channels, dtype=torch.bfloat16)
        x_r1_suffix = torch.randn(nnew_r1, channels, dtype=torch.bfloat16)
        x_r0_full = torch.cat([x_prefix, x_r0_suffix], dim=0)
        x_r1_full = torch.cat([x_prefix, x_r1_suffix], dim=0)

        w = torch.randn(channels, 4, dtype=torch.bfloat16) * 0.25
        add_r0 = torch.randn(total_len, channels, dtype=torch.bfloat16)
        add_r1 = torch.randn(total_len, channels, dtype=torch.bfloat16)
        res_r0 = torch.randn(total_len, channels, dtype=torch.bfloat16)
        res_r1 = torch.randn(total_len, channels, dtype=torch.bfloat16)

        y_r0_ref = inkling2_static_sconv_varlen(x_r0_full, w, addend=add_r0, residual=res_r0)
        y_r1_ref = inkling2_static_sconv_varlen(x_r1_full, w, addend=add_r1, residual=res_r1)

        pos, bt, sidx, slots, qstart, n_blks = _make_same_step_prefix_share_batch(
            ncomp=ncomp,
            nnew_r1=nnew_r1,
            block_size=4,
            pad_tokens=pad_n,
            device=torch.device("cpu"),
        )
        x_pad = torch.randn(pad_n, channels, dtype=torch.bfloat16)
        add_pad = torch.randn(pad_n, channels, dtype=torch.bfloat16)
        res_pad = torch.randn(pad_n, channels, dtype=torch.bfloat16)
        x_batch = torch.cat([x_r1_suffix, x_r0_full, x_pad], dim=0)
        add_batch = torch.cat([add_r1[ncomp:], add_r0, add_pad], dim=0)
        res_batch = torch.cat([res_r1[ncomp:], res_r0, res_pad], dim=0)

        # Poison entire cache with NaN: any RAW race reading uncommitted block 63 produces NaN!
        cache = torch.full((n_blks, num_heads, 4, packed_d), float("nan"), dtype=torch.bfloat16)
        y_batch = inkling2_static_sconv_paged(
            x_batch,
            w,
            cache,
            pos,
            bt,
            sidx,
            slots,
            qstart,
            stream_offset,
            stream_width,
            addend=add_batch,
            residual=res_batch,
        )
        assert torch.isfinite(y_batch[: nnew_r1 + total_len]).all()
        assert torch.equal(y_batch[:nnew_r1], y_r1_ref[ncomp:])
        assert torch.equal(y_batch[nnew_r1 : nnew_r1 + total_len], y_r0_ref)
        # Unused cache slices remain untouched (NaN).
        assert torch.isnan(cache[:, :, :, :stream_offset]).all()

    def test_static_sconv_empty_sequences_and_zero_tokens(self) -> None:
        torch.manual_seed(2)
        x = torch.randn(8, 16, dtype=torch.bfloat16)
        w = torch.randn(16, 4, dtype=torch.bfloat16)
        cu_empty = torch.tensor([0, 0, 3, 3, 8, 8], dtype=torch.int32)
        cu_clean = torch.tensor([0, 3, 8], dtype=torch.int32)
        assert torch.equal(
            inkling2_static_sconv_varlen(x, w, cu_seqlens=cu_empty),
            inkling2_static_sconv_varlen(x, w, cu_seqlens=cu_clean),
        )
        x0 = torch.empty(0, 16, dtype=torch.bfloat16, requires_grad=True)
        w0 = w.clone().requires_grad_(True)
        y0 = inkling2_static_sconv_varlen(x0, w0)
        assert y0.shape == (0, 16)
        y0.sum().backward()
        assert x0.grad is not None and x0.grad.shape == (0, 16)
        assert w0.grad is not None and torch.all(w0.grad == 0)

    def test_static_sconv_autograd_gradcheck_fp64(self) -> None:
        from invariant_kernel.kernels.inkling2.sconv import _static_sconv_bwd_cpu

        torch.manual_seed(3)
        cu = torch.tensor([0, 1, 3, 6, 11], dtype=torch.int32)

        class _StaticSconvFp64Check(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x_in, w_in):
                ctx.save_for_backward(x_in, w_in)
                scale = INKLING2_STATIC_SCONV_SCALE
                ys = []
                for s0, s1 in [(0, 1), (1, 3), (3, 6), (6, 11)]:
                    seg = x_in[s0:s1]
                    seg_len = s1 - s0
                    acc = torch.zeros_like(seg)
                    for k in range(4):
                        lag = 3 - k
                        if lag == 0:
                            xt = seg
                        elif lag >= seg_len:
                            xt = torch.zeros_like(seg)
                        else:
                            xt = torch.cat([torch.zeros_like(seg[:lag]), seg[:-lag]], dim=0)
                        acc = acc + xt * w_in[:, k].unsqueeze(0)
                    ys.append((acc + seg) * scale)
                return torch.cat(ys, dim=0)

            @staticmethod
            def backward(ctx, grad_out):
                x_in, w_in = ctx.saved_tensors
                return _static_sconv_bwd_cpu(
                    grad_out, x_in, w_in, cu, need_dx=True, need_dw=True
                )

        x = torch.randn(11, 6, dtype=torch.float64, requires_grad=True)
        w = torch.randn(6, 4, dtype=torch.float64, requires_grad=True)
        assert torch.autograd.gradcheck(_StaticSconvFp64Check.apply, (x, w), eps=1e-6, atol=1e-5)

    def test_static_sconv_autograd_bf16_with_residual_and_3d_weight(self) -> None:
        torch.manual_seed(4)
        cu = torch.tensor([0, 2, 7, 12], dtype=torch.int32)
        x = torch.randn(12, 16, dtype=torch.bfloat16, requires_grad=True)
        w = (torch.randn(16, 1, 4, dtype=torch.float32) * 0.25).requires_grad_(True)
        addend = torch.randn(12, 16, dtype=torch.bfloat16, requires_grad=True)
        residual = torch.randn(12, 16, dtype=torch.bfloat16, requires_grad=True)
        dy = torch.randn(12, 16, dtype=torch.bfloat16)

        y = inkling2_static_sconv_varlen(x, w, cu_seqlens=cu, addend=addend, residual=residual)
        y.backward(dy)

        # Compare against smooth FP32 PyTorch autodiff oracle.
        x_ref = x.detach().float().requires_grad_(True)
        w_ref = w.detach().to(torch.bfloat16).float().requires_grad_(True)
        add_ref = addend.detach().float().requires_grad_(True)
        res_ref = residual.detach().float().requires_grad_(True)
        ys = []
        for s0, s1 in [(0, 2), (2, 7), (7, 12)]:
            seg = x_ref[s0:s1].transpose(0, 1).unsqueeze(0)
            y_seg = F.conv1d(seg, w_ref, padding=3, groups=16)[..., : s1 - s0].squeeze(0).transpose(0, 1)
            ys.append((y_seg + x_ref[s0:s1]) * INKLING2_STATIC_SCONV_SCALE)
        y_ref = res_ref + add_ref + torch.cat(ys, dim=0)
        y_ref.backward(dy.float())

        torch.testing.assert_close(x.grad.float(), x_ref.grad, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(w.grad, w_ref.grad, atol=1e-5, rtol=1e-5)
        assert torch.equal(addend.grad, dy)
        assert torch.equal(residual.grad, dy)


# ============================================================================
# CPU Tests: Dynamic k=4 ShortConv Oracle, Tap Proj, Paged Equivalence & Gradcheck
# ============================================================================


@pytest.mark.kernel
class TestInkling2DynamicSconvCpu:
    def test_dynamic_sconv_exact_formula_and_tp_tap_proj_invariance(self) -> None:
        torch.manual_seed(10)
        t_len, num_heads, head_dim = 13, 4, 32
        channels = num_heads * head_dim
        h_in = 64

        x_in = torch.randn(t_len, h_in, dtype=torch.bfloat16)
        w_proj_full = torch.randn(num_heads * 4, h_in, dtype=torch.bfloat16) * 0.2
        dyn_full = inkling2_dynamic_tap_proj(x_in, w_proj_full)
        # TP-sliced N=4 rows must match corresponding slice of full projection bit-for-bit.
        for h in range(num_heads):
            dyn_shard = inkling2_dynamic_tap_proj(x_in, w_proj_full[h * 4 : (h + 1) * 4])
            assert torch.equal(dyn_shard, dyn_full[:, h * 4 : (h + 1) * 4])

        x = torch.randn(t_len, channels, dtype=torch.bfloat16)
        ws = torch.randn(4, channels, dtype=torch.float32) * 0.2
        cu = torch.tensor([0, 1, 4, 13], dtype=torch.int32)
        y_2d = inkling2_dynamic_sconv_reference(x, ws, dyn_full, cu_seqlens=cu, head_dim=head_dim)
        y_3d = inkling2_dynamic_sconv_reference(
            x,
            ws.to(torch.bfloat16),
            dyn_full.view(t_len, num_heads, 4),
            cu_seqlens=cu,
            head_dim=head_dim,
        )
        assert torch.equal(y_2d, y_3d)

        # Verify newest-tap-first (lag=0 -> t, lag=3 -> t-3) against scalar formula.
        ws_bf16 = ws.to(torch.bfloat16).to(torch.float32)
        dyn_f32 = dyn_full.to(torch.bfloat16).to(torch.float32).view(t_len, num_heads, 4)
        scale_f32 = torch.tensor(INKLING2_DYNAMIC_SCONV_SCALE, dtype=torch.float32)
        for s0, s1 in [(0, 1), (1, 4), (4, 13)]:
            for t in range(s0, s1):
                acc = None
                for lag in range(4):
                    xt = x[t - lag].to(torch.float32) if (t - lag) >= s0 else torch.zeros(channels)
                    d_lag = dyn_f32[t, :, lag].unsqueeze(-1).expand(num_heads, head_dim).reshape(channels)
                    w_eff = ws_bf16[lag] + d_lag
                    if lag == 0:
                        acc = xt * w_eff
                    else:
                        assert acc is not None
                        acc = (xt.double() * w_eff.double() + acc.double()).float()
                assert acc is not None
                expected = ((acc + x[t].to(torch.float32)) * scale_f32).to(torch.bfloat16)
                assert torch.equal(y_2d[t], expected)

    def test_dynamic_sconv_varlen_vs_paged_prefill_chunked_decode(self) -> None:
        torch.manual_seed(11)
        seq_lens = [1, 2, 5, 9]
        t_len = sum(seq_lens)
        num_heads, head_dim = 2, 64
        channels = num_heads * head_dim
        packed_d = 256

        x = torch.randn(t_len, channels, dtype=torch.bfloat16)
        ws = torch.randn(4, channels, dtype=torch.bfloat16) * 0.25
        dyn = torch.randn(t_len, num_heads * 4, dtype=torch.bfloat16) * 0.25
        cu = torch.tensor([0, 1, 3, 8, 17], dtype=torch.int32)

        y_varlen = inkling2_dynamic_sconv_varlen(x, ws, dyn, cu_seqlens=cu, head_dim=head_dim)
        for chunk in (max(seq_lens), 2, 1):
            y_paged = _run_paged_chunked_or_decode(
                x,
                ws,
                seq_lens,
                chunk_size=chunk,
                num_heads=num_heads,
                stream_offset=0,
                stream_width=head_dim,
                packed_d=packed_d,
                dyn=dyn,
                head_dim=head_dim,
            )
            assert torch.equal(y_paged, y_varlen)

    def test_dynamic_sconv_same_step_prefix_share_r1_before_r0_poisoned_cache(self) -> None:
        """Regression for `#216` P0: dynamic paged sconv with `r1` before `r0` on NaN-poisoned cache."""
        torch.manual_seed(217)
        ncomp, nnew_r1, pad_n = 256, 144, 4
        total_len = ncomp + nnew_r1
        num_heads, head_dim, stream_offset, packed_d = 1, 32, 0, 64
        channels = num_heads * head_dim

        x_prefix = torch.randn(ncomp, channels, dtype=torch.bfloat16)
        x_r0_suffix = torch.randn(nnew_r1, channels, dtype=torch.bfloat16)
        x_r1_suffix = torch.randn(nnew_r1, channels, dtype=torch.bfloat16)
        x_r0_full = torch.cat([x_prefix, x_r0_suffix], dim=0)
        x_r1_full = torch.cat([x_prefix, x_r1_suffix], dim=0)

        ws = torch.randn(4, channels, dtype=torch.bfloat16) * 0.25
        dyn_prefix = torch.randn(ncomp, num_heads * 4, dtype=torch.bfloat16) * 0.25
        dyn_r0_suffix = torch.randn(nnew_r1, num_heads * 4, dtype=torch.bfloat16) * 0.25
        dyn_r1_suffix = torch.randn(nnew_r1, num_heads * 4, dtype=torch.bfloat16) * 0.25
        dyn_r0_full = torch.cat([dyn_prefix, dyn_r0_suffix], dim=0)
        dyn_r1_full = torch.cat([dyn_prefix, dyn_r1_suffix], dim=0)

        y_r0_ref = inkling2_dynamic_sconv_varlen(x_r0_full, ws, dyn_r0_full, head_dim=head_dim)
        y_r1_ref = inkling2_dynamic_sconv_varlen(x_r1_full, ws, dyn_r1_full, head_dim=head_dim)

        pos, bt, sidx, slots, qstart, n_blks = _make_same_step_prefix_share_batch(
            ncomp=ncomp,
            nnew_r1=nnew_r1,
            block_size=4,
            pad_tokens=pad_n,
            device=torch.device("cpu"),
        )
        x_batch = torch.cat(
            [x_r1_suffix, x_r0_full, torch.randn(pad_n, channels, dtype=torch.bfloat16)], dim=0
        )
        dyn_batch = torch.cat(
            [
                dyn_r1_suffix,
                dyn_r0_full,
                torch.randn(pad_n, num_heads * 4, dtype=torch.bfloat16),
            ],
            dim=0,
        )
        cache = torch.full((n_blks, num_heads, 4, packed_d), float("nan"), dtype=torch.bfloat16)
        y_batch = inkling2_dynamic_sconv_paged(
            x_batch,
            ws,
            dyn_batch,
            cache,
            pos,
            bt,
            sidx,
            slots,
            qstart,
            stream_offset,
            head_dim,
            head_dim=head_dim,
        )
        assert torch.isfinite(y_batch[: nnew_r1 + total_len]).all()
        assert torch.equal(y_batch[:nnew_r1], y_r1_ref[ncomp:])
        assert torch.equal(y_batch[nnew_r1 : nnew_r1 + total_len], y_r0_ref)

    def test_dynamic_sconv_autograd_gradcheck_fp64(self) -> None:
        from invariant_kernel.kernels.inkling2.sconv import _dynamic_sconv_bwd_cpu

        torch.manual_seed(12)
        num_heads, head_dim = 2, 4
        channels = num_heads * head_dim
        cu = torch.tensor([0, 1, 3, 6, 10], dtype=torch.int32)

        class _DynamicSconvFp64Check(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x_in, ws_in, dyn_in):
                ctx.save_for_backward(x_in, ws_in, dyn_in)
                scale = INKLING2_DYNAMIC_SCONV_SCALE
                dyn_v = dyn_in.view(-1, num_heads, 4)
                ys = []
                for s0, s1 in [(0, 1), (1, 3), (3, 6), (6, 10)]:
                    seg = x_in[s0:s1]
                    d_seg = dyn_v[s0:s1]
                    seg_len = s1 - s0
                    acc = torch.zeros_like(seg)
                    for lag in range(4):
                        if lag == 0:
                            xt = seg
                        elif lag >= seg_len:
                            xt = torch.zeros_like(seg)
                        else:
                            xt = torch.cat([torch.zeros_like(seg[:lag]), seg[:-lag]], dim=0)
                        dl = d_seg[:, :, lag].unsqueeze(-1).expand(seg_len, num_heads, head_dim)
                        w_eff = ws_in[lag].unsqueeze(0) + dl.reshape(seg_len, channels)
                        acc = acc + xt * w_eff
                    ys.append((acc + seg) * scale)
                return torch.cat(ys, dim=0)

            @staticmethod
            def backward(ctx, grad_out):
                x_in, ws_in, dyn_in = ctx.saved_tensors
                return _dynamic_sconv_bwd_cpu(
                    grad_out,
                    x_in,
                    ws_in,
                    dyn_in,
                    cu,
                    head_dim=head_dim,
                    need_dx=True,
                    need_dw=True,
                    need_ddyn=True,
                )

        x = torch.randn(10, channels, dtype=torch.float64, requires_grad=True)
        ws = torch.randn(4, channels, dtype=torch.float64, requires_grad=True)
        dyn = torch.randn(10, num_heads * 4, dtype=torch.float64, requires_grad=True)
        assert torch.autograd.gradcheck(
            _DynamicSconvFp64Check.apply, (x, ws, dyn), eps=1e-6, atol=1e-5
        )

    def test_dynamic_sconv_with_proj_end_to_end_autograd(self) -> None:
        torch.manual_seed(13)
        t_len, num_heads, head_dim, h_in = 9, 2, 16, 32
        channels = num_heads * head_dim
        cu = torch.tensor([0, 4, 9], dtype=torch.int32)

        x = torch.randn(t_len, channels, dtype=torch.bfloat16, requires_grad=True)
        x_in = torch.randn(t_len, h_in, dtype=torch.bfloat16, requires_grad=True)
        ws = (torch.randn(4, channels, dtype=torch.bfloat16) * 0.2).requires_grad_(True)
        w_proj = (torch.randn(num_heads * 4, h_in, dtype=torch.bfloat16) * 0.2).requires_grad_(True)
        dy = torch.randn(t_len, channels, dtype=torch.bfloat16)

        y = inkling2_dynamic_sconv_with_proj(
            x, x_in, ws, w_proj, cu_seqlens=cu, head_dim=head_dim
        )
        y.backward(dy)

        # Smooth FP32 PyTorch reference.
        x_r = x.detach().float().requires_grad_(True)
        xin_r = x_in.detach().float().requires_grad_(True)
        ws_r = ws.detach().float().requires_grad_(True)
        wp_r = w_proj.detach().float().requires_grad_(True)
        dyn_r = F.linear(xin_r, wp_r).view(t_len, num_heads, 4)
        ys = []
        for s0, s1 in [(0, 4), (4, 9)]:
            seg = x_r[s0:s1]
            d_seg = dyn_r[s0:s1]
            acc = torch.zeros_like(seg)
            for lag in range(4):
                xt = seg if lag == 0 else torch.cat([torch.zeros_like(seg[:lag]), seg[:-lag]], dim=0)
                dl = d_seg[:, :, lag].unsqueeze(-1).expand(s1 - s0, num_heads, head_dim).reshape(s1 - s0, channels)
                acc = acc + xt * (ws_r[lag].unsqueeze(0) + dl)
            ys.append((acc + seg) * INKLING2_DYNAMIC_SCONV_SCALE)
        y_ref = torch.cat(ys, dim=0)
        y_ref.backward(dy.float())

        torch.testing.assert_close(x.grad.float(), x_r.grad, atol=3e-2, rtol=3e-2)
        torch.testing.assert_close(ws.grad.float(), ws_r.grad, atol=3e-2, rtol=3e-2)
        torch.testing.assert_close(x_in.grad.float(), xin_r.grad, atol=3e-2, rtol=3e-2)
        torch.testing.assert_close(w_proj.grad.float(), wp_r.grad, atol=3e-2, rtol=3e-2)


# ============================================================================
# CPU Tests: Block AttnRes (5-Slice Ordered 1024-Wide Tree) + Fused RMSNorm
# ============================================================================


@pytest.mark.kernel
class TestInkling2AttnResCpu:
    def test_attn_res_5slice_production_width_batch_invariance_and_no_bf16_round(self) -> None:
        torch.manual_seed(20)
        hidden = INKLING2_ATTN_RES_HIDDEN_SIZE  # 4608 = 4 * 1024 + 512 (exact 5 slices)
        t_full = 12
        sources = tuple(torch.randn(t_full, hidden, dtype=torch.bfloat16) for _ in range(9))
        addend = torch.randn(t_full, hidden, dtype=torch.bfloat16)
        q_raw = torch.randn(3, hidden, dtype=torch.float32) * 0.2
        q_prescaled = q_raw * torch.tensor(hidden**-0.5, dtype=torch.float32)
        norm_w = torch.randn(3, hidden, dtype=torch.bfloat16)

        y_full = inkling2_attn_res(
            sources, q_raw, norm_w, last_addend=addend, query_prescaled=False
        )
        y_pre = inkling2_attn_res(
            sources, q_prescaled, norm_w, last_addend=addend, query_prescaled=True
        )
        assert y_full.shape == (3, t_full, hidden)
        assert y_full.dtype == torch.bfloat16
        # query_prescaled=False vs True must be bit-identical.
        assert torch.equal(y_full, y_pre)

        # Unpacked tuple vs stacked zero-copy adapter must be bit-identical.
        stack = torch.stack(sources[:-1], dim=0)
        y_stacked = inkling2_attn_res_stacked(
            stack, sources[-1], addend, q_prescaled, norm_w, query_prescaled=True
        )
        assert torch.equal(y_stacked, y_full)

        # Batch-size invariance: slicing T=1 and T=5 must match T=12 bit-for-bit.
        for t_sub in (1, 5):
            sub_sources = tuple(s[:t_sub] for s in sources)
            y_sub = inkling2_attn_res(
                sub_sources, q_raw, norm_w, last_addend=addend[:t_sub], query_prescaled=False
            )
            assert torch.equal(y_sub, y_full[:, :t_sub])

        # Verify NO intermediate BF16 round between AttnRes FP32 mix and fused sublayer RMSNorm.
        mix_f32 = inkling2_attn_res(
            sources, q_raw, norm_weight=None, last_addend=addend, query_prescaled=False
        )
        assert mix_f32.dtype == torch.float32
        # Applying RMSNorm directly to FP32 mix matches fused output; rounding mix to BF16 first drifts!
        inv_rstd_f32 = torch.rsqrt((mix_f32 * mix_f32).mean(dim=-1, keepdim=True) + INKLING2_ATTN_RES_NORM_EPS)
        y_from_f32_mix = (mix_f32 * inv_rstd_f32 * norm_w.float().unsqueeze(1)).to(torch.bfloat16)
        mix_bf16 = mix_f32.to(torch.bfloat16).float()
        inv_rstd_bf16 = torch.rsqrt((mix_bf16 * mix_bf16).mean(dim=-1, keepdim=True) + INKLING2_ATTN_RES_NORM_EPS)
        y_from_bf16_mix = (mix_bf16 * inv_rstd_bf16 * norm_w.float().unsqueeze(1)).to(torch.bfloat16)
        assert (y_full.float() - y_from_f32_mix.float()).abs().max() <= 1e-2
        assert not torch.equal(y_full, y_from_bf16_mix)

    @pytest.mark.parametrize("num_q", [1, 3])
    @pytest.mark.parametrize("apply_norm", [True, False])
    @pytest.mark.parametrize("normalize_values", [True, False])
    @pytest.mark.parametrize("with_addend", [False, True])
    def test_attn_res_autograd_gradcheck_fp64(
        self,
        num_q: int,
        apply_norm: bool,
        normalize_values: bool,
        with_addend: bool,
    ) -> None:
        torch.manual_seed(30 + num_q * 10 + int(apply_norm) * 4 + int(normalize_values) * 2 + int(with_addend))
        t_len, hidden, n_sources = 4, 12, 3
        sources = tuple(
            torch.randn(t_len, hidden, dtype=torch.float64, requires_grad=True)
            for _ in range(n_sources)
        )
        queries = (
            torch.randn(hidden, dtype=torch.float64, requires_grad=True)
            if num_q == 1
            else torch.randn(num_q, hidden, dtype=torch.float64, requires_grad=True)
        )
        norm_w = (
            (
                torch.randn(hidden, dtype=torch.float64, requires_grad=True)
                if num_q == 1
                else torch.randn(num_q, hidden, dtype=torch.float64, requires_grad=True)
            )
            if apply_norm
            else None
        )
        addend = (
            torch.randn(t_len, hidden, dtype=torch.float64, requires_grad=True)
            if with_addend
            else None
        )

        def _fn(*tensors):
            idx = 0
            q_t = tensors[idx]
            idx += 1
            nw_t = tensors[idx] if apply_norm else None
            if apply_norm:
                idx += 1
            add_t = tensors[idx] if with_addend else None
            if with_addend:
                idx += 1
            srcs = tensors[idx:]
            return inkling2_attn_res(
                srcs,
                q_t,
                nw_t,
                last_addend=add_t,
                eps=INKLING2_ATTN_RES_EPS,
                norm_eps=INKLING2_ATTN_RES_NORM_EPS,
                normalize_values=normalize_values,
                query_prescaled=False,
                out_dtype=torch.float64,
            )

        inputs: list[torch.Tensor] = [queries]
        if norm_w is not None:
            inputs.append(norm_w)
        if addend is not None:
            inputs.append(addend)
        inputs.extend(sources)
        assert torch.autograd.gradcheck(_fn, tuple(inputs), eps=1e-6, atol=1e-5, rtol=1e-4)

    def test_attn_res_unpacked_tuple_grad_checkpointing(self) -> None:
        torch.manual_seed(40)
        t_len, hidden = 5, 64
        blocks = tuple(torch.randn(t_len, hidden, dtype=torch.bfloat16, requires_grad=True) for _ in range(4))
        partial = torch.randn(t_len, hidden, dtype=torch.bfloat16, requires_grad=True)
        query = torch.randn(hidden, dtype=torch.float32, requires_grad=True)
        norm_w = torch.randn(hidden, dtype=torch.bfloat16, requires_grad=True)

        def _layer_step(q_in, nw_in, *unpacked_sources):
            return inkling2_attn_res(unpacked_sources, q_in, nw_in)

        out = ckpt.checkpoint(_layer_step, query, norm_w, *blocks, partial, use_reentrant=False)
        assert out.shape == (t_len, hidden)
        out.float().sum().backward()

        assert query.grad is not None and torch.isfinite(query.grad).all()
        assert norm_w.grad is not None and torch.isfinite(norm_w.grad).all()
        assert partial.grad is not None and torch.isfinite(partial.grad).all()
        for blk in blocks:
            assert blk.grad is not None and torch.isfinite(blk.grad).all()

    def test_attn_res_validation_and_zero_tokens(self) -> None:
        q = torch.zeros(32, dtype=torch.float32)
        with pytest.raises(ValueError, match="1 <= N <= 9"):
            inkling2_attn_res((), q)
        with pytest.raises(ValueError, match="1 <= N <= 9"):
            inkling2_attn_res(tuple(torch.zeros(2, 32) for _ in range(10)), q)

        s0 = torch.empty(0, 32, dtype=torch.bfloat16, requires_grad=True)
        q_req = torch.zeros(32, dtype=torch.float32, requires_grad=True)
        nw = torch.ones(32, dtype=torch.bfloat16, requires_grad=True)
        y0 = inkling2_attn_res((s0,), q_req, nw)
        assert y0.shape == (0, 32)
        y0.sum().backward()
        assert s0.grad is not None and s0.grad.shape == (0, 32)
        assert q_req.grad is not None and torch.all(q_req.grad == 0)
        assert nw.grad is not None and torch.all(nw.grad == 0)

    def test_dynamic_tap_proj_spec_invariant_across_m(self) -> None:
        m_values = (1, 7, 32, 33, 64, 128, 129, 256, 4096, 327_680)
        for k in (512, 4608):
            specs = {_select_dynamic_tap_proj_spec(m, k) for m in m_values}
            assert specs == {"L_64x32_c11_xLast_wFirst"}
            lean = sm100_core._LEAN_SPECS[next(iter(specs))]
            assert lean.swap_ab is False
            assert lean.cluster_shape_mn == (1, 1)
            assert lean.mma_tiler_mnk[:2] == (64, 32)
        for k in (64, 192):
            specs = {_select_dynamic_tap_proj_spec(m, k) for m in m_values}
            assert specs == {"L_64x32_k64_c11_occ2"}
            lean = sm100_core._LEAN_SPECS[next(iter(specs))]
            assert lean.swap_ab is False
            assert lean.cluster_shape_mn == (1, 1)
            assert lean.mma_tiler_mnk[:2] == (64, 32)

    @pytest.mark.parametrize("idx_dtype", [torch.int32, torch.int64])
    def test_fill_sconv_seq_metadata_cpu(self, idx_dtype: torch.dtype) -> None:
        # Multi-request with leading/middle/trailing empty requests and padded tail.
        qsl = torch.tensor([0, 0, 3, 3, 8, 8], dtype=idx_dtype)
        seq_idx = torch.full((12,), 99, dtype=idx_dtype)
        qstart = torch.full((12,), 99, dtype=idx_dtype)
        fill_sconv_seq_metadata_inkling2(qsl, 5, 8, seq_idx, qstart, 12)
        expected_seq = torch.tensor([1, 1, 1, 3, 3, 3, 3, 3, 0, 0, 0, 0], dtype=idx_dtype)
        expected_qs = torch.tensor([0, 0, 0, 3, 3, 3, 3, 3, 0, 0, 0, 0], dtype=idx_dtype)
        assert torch.equal(seq_idx, expected_seq)
        assert torch.equal(qstart, expected_qs)

        # Zero actual tokens with padded tail still zeroes tail safely.
        seq_idx2 = torch.full((4,), 7, dtype=idx_dtype)
        qstart2 = torch.full((4,), 7, dtype=idx_dtype)
        fill_sconv_seq_metadata_inkling2(torch.tensor([0], dtype=idx_dtype), 0, 0, seq_idx2, qstart2, 4)
        assert torch.all(seq_idx2 == 0)
        assert torch.all(qstart2 == 0)

        # Zero padded tokens is a no-op.
        seq_idx3 = torch.full((2,), 5, dtype=idx_dtype)
        qstart3 = torch.full((2,), 5, dtype=idx_dtype)
        fill_sconv_seq_metadata_inkling2(qsl, 5, 0, seq_idx3, qstart3, 0)
        assert torch.all(seq_idx3 == 5)
        assert torch.all(qstart3 == 5)

    def test_attn_res_and_sconv_grid_x_and_cuda_device_hygiene(self) -> None:
        attn_res_src = (_INKLING2_KERNELS_DIR / "attn_res.py").read_text()
        assert "_inkling2_attn_res_fwd_kernel[(num_tokens, num_q)]" in attn_res_src
        assert "_inkling2_attn_res_fwd_kernel[(num_q, num_tokens)]" not in attn_res_src
        assert "t_idx = tl.program_id(0).to(tl.int64)" in attn_res_src
        assert "q_idx = tl.program_id(1).to(tl.int64)" in attn_res_src

        # Every Triton kernel subscript launch in attn_res.py & sconv.py must live inside `with torch.cuda.device(...)`.
        for fname in ("attn_res.py", "sconv.py"):
            tree = ast.parse((_INKLING2_KERNELS_DIR / fname).read_text())
            launches_outside: list[tuple[int, str]] = []

            def _visit(node: ast.AST, in_cuda_device: bool) -> None:
                next_in = in_cuda_device
                if isinstance(node, ast.With):
                    for item in node.items:
                        ctx = item.context_expr
                        if (
                            isinstance(ctx, ast.Call)
                            and isinstance(ctx.func, ast.Attribute)
                            and ctx.func.attr == "device"
                        ):
                            next_in = True
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Subscript)
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id.endswith("_kernel")
                    and not in_cuda_device
                ):
                    launches_outside.append((node.lineno, node.func.value.id))
                for child in ast.iter_child_nodes(node):
                    _visit(child, next_in)

            _visit(tree, False)
            assert not launches_outside, f"{fname} has kernel launches outside torch.cuda.device: {launches_outside}"

    def test_attn_res_bwd_stage1_sm100_zero_barrier_and_zero_spill_contract(self) -> None:
        """Offline SM100 CUBIN/PTX contract: bwd_stage1 stays 1-warp, 0-barrier, 0-spill, 128-bit."""
        import re
        import shutil
        import subprocess
        import tempfile

        import triton
        from triton.backends.compiler import GPUTarget
        from triton.compiler.compiler import ASTSource

        from invariant_kernel.kernels.inkling2.attn_res import (
            INKLING2_ATTN_RES_BWD_BLOCK_D,
            _inkling2_attn_res_bwd_stage1_kernel,
        )

        attn_res_src = (_INKLING2_KERNELS_DIR / "attn_res.py").read_text()
        assert "INKLING2_ATTN_RES_BWD_BLOCK_D: int = 256" in attn_res_src
        assert "num_groups = min(num_tokens, sm_count(sources[0].device) * 8)" in attn_res_src

        target = GPUTarget("cuda", 100, 32)
        sig = {
            **{f"S{i}": "*bf16" for i in range(9)},
            "Addend": "*bf16",
            "Queries": "*fp32",
            "NormW": "*bf16",
            "GOut": "*bf16",
            **{f"DX{i}": "*bf16" for i in range(9)},
            "DQPart": "*fp32",
            "DWPart": "*fp32",
            "GYScratch": "*fp32",
            "T": "i32",
            "num_groups": "i32",
            "eps": "fp32",
            "norm_eps": "fp32",
            "q_scale": "fp32",
        }
        attrs = {(i,): [["tt.divisibility", 16]] for i in range(25)}
        cuobjdump = shutil.which("cuobjdump") or "/usr/local/cuda/bin/cuobjdump"
        has_cuobjdump = Path(cuobjdump).is_file()

        for num_q, n_sources, max_regs in ((1, 5, 128), (1, 9, 176), (3, 9, 256)):
            consts = {
                "D": INKLING2_ATTN_RES_HIDDEN_SIZE,
                "Q": num_q,
                "N_SOURCES": n_sources,
                "N_SLICES": triton.cdiv(INKLING2_ATTN_RES_HIDDEN_SIZE, INKLING2_ATTN_RES_BWD_BLOCK_D),
                "HAS_ADDEND": True,
                "NORMALIZE": True,
                "APPLY_NORM": True,
                "QUERY_PRESCALED": False,
                "NEED_DX_MASK": (1 << n_sources) - 1,
                "NEED_DQ": True,
                "NEED_DW": True,
                "BLOCK_D": INKLING2_ATTN_RES_BWD_BLOCK_D,
            }
            compiled = triton.compile(
                ASTSource(fn=_inkling2_attn_res_bwd_stage1_kernel, signature=sig, constexprs=consts, attrs=attrs),
                target=target,
                options={"num_warps": 1, "num_stages": 2},
            )
            ptx = compiled.asm["ptx"]
            assert len(re.findall(r"\bbar\.sync\b", ptx)) == 0, f"bar.sync regressed for Q={num_q}, N={n_sources}"
            assert len(re.findall(r"ld\.global[^\n]*\.v4\.(?:b32|u32|f32)", ptx)) > 0
            assert len(re.findall(r"ld\.global[^\n]*\.v2\.(?:b32|u32|f32)", ptx)) == 0
            assert len(re.findall(r"st\.global[^\n]*\.v4\.(?:b32|u32|f32)", ptx)) > 0
            assert len(re.findall(r"st\.global[^\n]*\.v2\.(?:b32|u32|f32)", ptx)) == 0
            if has_cuobjdump:
                with tempfile.NamedTemporaryFile(suffix=".cubin") as tmp:
                    tmp.write(compiled.asm["cubin"])
                    tmp.flush()
                    out = subprocess.check_output([cuobjdump, "--dump-resource-usage", tmp.name], text=True)
                res_line = next(line.strip() for line in out.splitlines() if "REG:" in line)
                reg_match = re.search(r"REG:(\d+)", res_line)
                stk_match = re.search(r"STACK:(\d+)", res_line)
                shm_match = re.search(r"SHARED:(\d+)", res_line)
                loc_match = re.search(r"LOCAL:(\d+)", res_line)
                assert reg_match and stk_match and shm_match and loc_match
                assert int(reg_match.group(1)) <= max_regs, f"REG regression for Q={num_q},N={n_sources}: {res_line}"
                assert int(stk_match.group(1)) == 0, f"STACK spill for Q={num_q},N={n_sources}: {res_line}"
                assert int(shm_match.group(1)) == 0, f"SMEM regression for Q={num_q},N={n_sources}: {res_line}"
                assert int(loc_match.group(1)) == 0, f"LOCAL spill for Q={num_q},N={n_sources}: {res_line}"


# ============================================================================
# GPU / SM100 Tests: 0-ULP P == D == F, CUDA Graph Replay, int64 & Backward
# ============================================================================


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.kernel
@pytest.mark.gate1
class TestInkling2SconvAttnResSm100Gpu:
    @pytest.mark.parametrize("channels", [128, 1024, INKLING2_SCONV_HIDDEN_SIZE])
    @pytest.mark.parametrize("batch_t", _BATCH_SIZES)
    def test_static_sconv_sm100_0ulp_p_d_f_and_oracle(self, channels: int, batch_t: int) -> None:
        dev = _require_sm100()
        torch.manual_seed(100 + channels + batch_t)
        x = torch.randn(batch_t, channels, device=dev, dtype=torch.bfloat16)
        w_f32 = torch.randn(channels, 4, device=dev, dtype=torch.float32) * 0.25
        w_bf16 = w_f32.to(torch.bfloat16)
        addend = torch.randn(batch_t, channels, device=dev, dtype=torch.bfloat16)
        residual = torch.randn(batch_t, channels, device=dev, dtype=torch.bfloat16)

        # Multi-sequence packed split with non-power-of-2 boundaries.
        if batch_t == 1:
            seq_lens = [1]
        elif batch_t <= 16:
            seq_lens = [1, 2, batch_t - 3]
        else:
            s0 = 1
            s1 = 5
            s2 = batch_t // 3
            s3 = batch_t - (s0 + s1 + s2)
            seq_lens = [s0, s1, s2, s3]
        cu_vals = [0]
        for s in seq_lens:
            cu_vals.append(cu_vals[-1] + s)
        cu = torch.tensor(cu_vals, dtype=torch.int32, device=dev)

        # Training packed varlen F (both BF16 and FP32 master weights must be 0-ULP identical).
        y_f = inkling2_static_sconv_varlen(x, w_bf16, cu_seqlens=cu, addend=addend, residual=residual)
        y_f_fp32w = inkling2_static_sconv_varlen(x, w_f32, cu_seqlens=cu, addend=addend, residual=residual)
        assert torch.equal(y_f, y_f_fp32w)

        # Paged prefill P and chunked prefill on vLLM InklingConvState layout.
        num_heads = 1 if channels == INKLING2_SCONV_HIDDEN_SIZE else max(1, channels // 128)
        stream_width = channels // num_heads
        packed_d = 1 << (2 * 128 + 2 * stream_width - 1).bit_length()
        stream_offset = 0 if channels != INKLING2_SCONV_HIDDEN_SIZE else 256
        y_p = _run_paged_chunked_or_decode(
            x,
            w_bf16,
            seq_lens,
            chunk_size=max(seq_lens),
            num_heads=num_heads,
            stream_offset=stream_offset,
            stream_width=stream_width,
            packed_d=packed_d,
            addend=addend,
            residual=residual,
        )
        assert torch.equal(y_p, y_f)

        # Chunked prefill & step-by-step decode D (verify 1-token decode on smaller T, chunked on large T).
        y_chunk = _run_paged_chunked_or_decode(
            x,
            w_bf16,
            seq_lens,
            chunk_size=1 if batch_t <= 129 else 17,
            num_heads=num_heads,
            stream_offset=stream_offset,
            stream_width=stream_width,
            packed_d=packed_d,
            addend=addend,
            residual=residual,
        )
        assert torch.equal(y_chunk, y_f)

        # Exact 0-ULP parity vs CPU reference oracle on representative batches.
        if batch_t <= 257:
            y_cpu = inkling2_static_sconv_reference(
                x.cpu(), w_bf16.cpu(), cu_seqlens=cu.cpu(), addend=addend.cpu(), residual=residual.cpu()
            )
            assert torch.equal(y_f.cpu(), y_cpu)

    @pytest.mark.parametrize("batch_t", _BATCH_SIZES)
    def test_dynamic_sconv_sm100_0ulp_tp8_vs_tp1_and_p_d_f(self, batch_t: int) -> None:
        dev = _require_sm100()
        torch.manual_seed(200 + batch_t)
        num_heads = 8
        head_dim = INKLING2_SCONV_HEAD_DIM
        channels = num_heads * head_dim  # 1024
        h_in = INKLING2_SCONV_HIDDEN_SIZE  # 4608

        x_in = torch.randn(batch_t, h_in, device=dev, dtype=torch.bfloat16)
        w_proj_tp1 = torch.randn(num_heads * 4, h_in, device=dev, dtype=torch.bfloat16) * 0.1
        dyn_tp1 = inkling2_dynamic_tap_proj(x_in, w_proj_tp1)
        # Critical TP=8 (N=4) vs TP=1 (N=32) 0-ULP column parity check via sm100_core!
        for rank in (0, 3, 7):
            w_proj_tp8 = w_proj_tp1[rank * 4 : (rank + 1) * 4].contiguous()
            dyn_tp8 = inkling2_dynamic_tap_proj(x_in, w_proj_tp8)
            assert torch.equal(dyn_tp8, dyn_tp1[:, rank * 4 : (rank + 1) * 4])

        x = torch.randn(batch_t, channels, device=dev, dtype=torch.bfloat16)
        ws = torch.randn(4, channels, device=dev, dtype=torch.bfloat16) * 0.25
        seq_lens = [batch_t] if batch_t <= 3 else [2, batch_t // 2, batch_t - 2 - batch_t // 2]
        cu_vals = [0]
        for s in seq_lens:
            cu_vals.append(cu_vals[-1] + s)
        cu = torch.tensor(cu_vals, dtype=torch.int32, device=dev)

        y_f = inkling2_dynamic_sconv_varlen(x, ws, dyn_tp1, cu_seqlens=cu, head_dim=head_dim)
        y_p = _run_paged_chunked_or_decode(
            x,
            ws,
            seq_lens,
            chunk_size=max(seq_lens),
            num_heads=num_heads,
            stream_offset=0,
            stream_width=head_dim,
            packed_d=2048,
            dyn=dyn_tp1,
            head_dim=head_dim,
        )
        y_d = _run_paged_chunked_or_decode(
            x,
            ws,
            seq_lens,
            chunk_size=1 if batch_t <= 129 else 19,
            num_heads=num_heads,
            stream_offset=0,
            stream_width=head_dim,
            packed_d=2048,
            dyn=dyn_tp1,
            head_dim=head_dim,
        )
        assert torch.equal(y_p, y_f)
        assert torch.equal(y_d, y_f)
        if batch_t <= 257:
            y_cpu = inkling2_dynamic_sconv_reference(
                x.cpu(), ws.cpu(), dyn_tp1.cpu(), cu_seqlens=cu.cpu(), head_dim=head_dim
            )
            assert torch.equal(y_f.cpu(), y_cpu)

    @pytest.mark.parametrize("num_q", [1, 3])
    @pytest.mark.parametrize("n_sources", [1, 5, 9])
    @pytest.mark.parametrize("apply_norm", [True, False])
    def test_attn_res_sm100_0ulp_across_all_batch_sizes(
        self,
        num_q: int,
        n_sources: int,
        apply_norm: bool,
    ) -> None:
        """Verify ONE fixed 5-slice ordered 1024-wide tree is 0-ULP across T={1,7,129,256,257,1025}."""
        dev = _require_sm100()
        torch.manual_seed(300 + num_q * 31 + n_sources * 7 + int(apply_norm))
        hidden = INKLING2_ATTN_RES_HIDDEN_SIZE
        t_max = max(_BATCH_SIZES)

        sources_full = tuple(
            torch.randn(t_max, hidden, device=dev, dtype=torch.bfloat16) for _ in range(n_sources)
        )
        addend_full = torch.randn(t_max, hidden, device=dev, dtype=torch.bfloat16)
        q_raw = torch.randn(num_q, hidden, device=dev, dtype=torch.float32) * 0.2
        q_pre = q_raw * torch.tensor(hidden**-0.5, device=dev, dtype=torch.float32)
        norm_w = torch.randn(num_q, hidden, device=dev, dtype=torch.bfloat16) if apply_norm else None

        y_ref_max = inkling2_attn_res(
            sources_full, q_raw, norm_w, last_addend=addend_full, query_prescaled=False
        )
        y_pre_max = inkling2_attn_res(
            sources_full, q_pre, norm_w, last_addend=addend_full, query_prescaled=True
        )
        assert torch.equal(y_ref_max, y_pre_max)

        # Unpacked tuple == stacked adapter 0-ULP.
        stack = (
            torch.stack(sources_full[:-1], dim=0)
            if n_sources > 1
            else torch.empty((0, t_max, hidden), device=dev, dtype=torch.bfloat16)
        )
        y_stacked = inkling2_attn_res_stacked(
            stack, sources_full[-1], addend_full, q_pre, norm_w, query_prescaled=True
        )
        assert torch.equal(y_stacked, y_ref_max)

        # Every batch size (specifically spanning T*Q <= 256 vs > 256!) must be 0-ULP identical!
        for batch_t in _BATCH_SIZES:
            sub_srcs = tuple(s[:batch_t].contiguous() for s in sources_full)
            y_t = inkling2_attn_res(
                sub_srcs,
                q_raw,
                norm_w,
                last_addend=addend_full[:batch_t].contiguous(),
                query_prescaled=False,
            )
            assert torch.equal(y_t, y_ref_max[:, :batch_t]), (
                f"AttnRes 0-ULP drift at Q={num_q}, N={n_sources}, apply_norm={apply_norm}, T={batch_t}"
            )

    def test_cuda_graph_changed_input_replay_sconv_and_attn_res(self) -> None:
        dev = _require_sm100()
        torch.manual_seed(400)

        # 1. Static sconv varlen CUDA Graph with changed x AND changed cu_seqlens!
        t_len, channels = 64, 1024
        x_buf = torch.randn(t_len, channels, device=dev, dtype=torch.bfloat16)
        w = torch.randn(channels, 4, device=dev, dtype=torch.bfloat16) * 0.25
        cu_buf = torch.tensor([0, 16, 32, 48, 64], dtype=torch.int32, device=dev)

        # Warmup
        _ = inkling2_static_sconv_varlen(x_buf, w, cu_seqlens=cu_buf)
        torch.cuda.synchronize(dev)

        g_varlen = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_varlen):
            y_varlen_g = inkling2_static_sconv_varlen(x_buf, w, cu_seqlens=cu_buf)

        # Replay with completely different inputs AND different sequence boundaries!
        x_buf.copy_(torch.randn(t_len, channels, device=dev, dtype=torch.bfloat16))
        cu_buf.copy_(torch.tensor([0, 1, 7, 33, 64], dtype=torch.int32, device=dev))
        g_varlen.replay()
        y_varlen_eager = inkling2_static_sconv_varlen(x_buf, w, cu_seqlens=cu_buf)
        assert torch.equal(y_varlen_g, y_varlen_eager)

        # 2. Paged sconv CUDA Graph with changed inputs and padding slots (-1)!
        pos_buf, bt_buf, sidx_buf, slot_buf, qstart_buf, n_blks = _make_paged_conv_metadata(
            [12, 20], block_size=4, device=dev
        )
        t_pad = 40
        pad_n = t_pad - pos_buf.shape[0]
        pos_buf = torch.cat([pos_buf, torch.zeros(pad_n, dtype=torch.int64, device=dev)])
        sidx_buf = torch.cat([sidx_buf, torch.zeros(pad_n, dtype=torch.int32, device=dev)])
        slot_buf = torch.cat([slot_buf, torch.full((pad_n,), -1, dtype=torch.int64, device=dev)])
        qstart_buf = torch.cat([qstart_buf, torch.zeros(pad_n, dtype=torch.int32, device=dev)])
        x_p_buf = torch.randn(t_pad, channels, device=dev, dtype=torch.bfloat16)
        cache_g = torch.zeros((n_blks, 8, 4, 2048), dtype=torch.bfloat16, device=dev)
        out_p_buf = torch.empty_like(x_p_buf)

        _ = inkling2_static_sconv_paged(
            x_p_buf, w, cache_g, pos_buf, bt_buf, sidx_buf, slot_buf, qstart_buf, 0, 128, out=out_p_buf
        )
        torch.cuda.synchronize(dev)
        cache_g.zero_()

        g_paged = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_paged):
            inkling2_static_sconv_paged(
                x_p_buf, w, cache_g, pos_buf, bt_buf, sidx_buf, slot_buf, qstart_buf, 0, 128, out=out_p_buf
            )

        x_p_buf.copy_(torch.randn(t_pad, channels, device=dev, dtype=torch.bfloat16))
        cache_g.zero_()
        cache_e = torch.zeros_like(cache_g)
        g_paged.replay()
        out_p_eager = inkling2_static_sconv_paged(
            x_p_buf, w, cache_e, pos_buf, bt_buf, sidx_buf, slot_buf, qstart_buf, 0, 128
        )
        assert torch.equal(out_p_buf, out_p_eager)
        assert torch.equal(cache_g, cache_e)

        # 3. AttnRes (Q=3, N=9, H=4608) CUDA Graph with changed source inputs!
        hidden = INKLING2_ATTN_RES_HIDDEN_SIZE
        srcs_buf = tuple(torch.randn(32, hidden, device=dev, dtype=torch.bfloat16) for _ in range(9))
        q_buf = torch.randn(3, hidden, device=dev, dtype=torch.float32) * 0.2
        nw_buf = torch.randn(3, hidden, device=dev, dtype=torch.bfloat16)

        _ = inkling2_attn_res(srcs_buf, q_buf, nw_buf)
        torch.cuda.synchronize(dev)

        g_ar = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_ar):
            y_ar_g = inkling2_attn_res(srcs_buf, q_buf, nw_buf)

        for s in srcs_buf:
            s.copy_(torch.randn_like(s))
        g_ar.replay()
        y_ar_eager = inkling2_attn_res(srcs_buf, q_buf, nw_buf)
        assert torch.equal(y_ar_g, y_ar_eager)

    def test_sm100_backward_accuracy_and_determinism(self) -> None:
        dev = _require_sm100()
        torch.manual_seed(500)

        # 1. Static sconv backward vs FP32 autodiff + 2-run deterministic dw
        cu = torch.tensor([0, 1, 7, 130, 263], dtype=torch.int32, device=dev)
        x = torch.randn(263, 1024, device=dev, dtype=torch.bfloat16, requires_grad=True)
        w = (torch.randn(1024, 4, device=dev, dtype=torch.float32) * 0.25).requires_grad_(True)
        dy = torch.randn(263, 1024, device=dev, dtype=torch.bfloat16)
        inkling2_static_sconv_varlen(x, w, cu_seqlens=cu).backward(dy)
        dx1, dw1 = x.grad.clone(), w.grad.clone()
        x.grad = None
        w.grad = None
        inkling2_static_sconv_varlen(x, w, cu_seqlens=cu).backward(dy)
        assert torch.equal(x.grad, dx1)
        assert torch.equal(w.grad, dw1)

        # 2. Dynamic sconv backward determinism + accuracy vs CPU analytical oracle
        x_d = torch.randn(129, 1024, device=dev, dtype=torch.bfloat16, requires_grad=True)
        ws_d = (torch.randn(4, 1024, device=dev, dtype=torch.bfloat16) * 0.2).requires_grad_(True)
        dyn_d = (torch.randn(129, 32, device=dev, dtype=torch.bfloat16) * 0.2).requires_grad_(True)
        dy_d = torch.randn(129, 1024, device=dev, dtype=torch.bfloat16)
        cu_d = torch.tensor([0, 3, 64, 129], dtype=torch.int32, device=dev)
        inkling2_dynamic_sconv_varlen(x_d, ws_d, dyn_d, cu_seqlens=cu_d).backward(dy_d)
        dx_d1, dw_d1, ddyn_d1 = x_d.grad.clone(), ws_d.grad.clone(), dyn_d.grad.clone()
        x_d.grad = ws_d.grad = dyn_d.grad = None
        inkling2_dynamic_sconv_varlen(x_d, ws_d, dyn_d, cu_seqlens=cu_d).backward(dy_d)
        assert torch.equal(x_d.grad, dx_d1)
        assert torch.equal(ws_d.grad, dw_d1)
        assert torch.equal(dyn_d.grad, ddyn_d1)

        # 3. AttnRes Q=3, N=9, H=4608 backward vs CPU FP64 analytical oracle + determinism
        hidden = INKLING2_ATTN_RES_HIDDEN_SIZE
        t_ar = 19
        srcs = tuple(
            torch.randn(t_ar, hidden, device=dev, dtype=torch.bfloat16, requires_grad=True)
            for _ in range(9)
        )
        add_ar = torch.randn(t_ar, hidden, device=dev, dtype=torch.bfloat16, requires_grad=True)
        q_ar = (torch.randn(3, hidden, device=dev, dtype=torch.float32) * 0.2).requires_grad_(True)
        nw_ar = torch.randn(3, hidden, device=dev, dtype=torch.bfloat16, requires_grad=True)
        g_ar = torch.randn(3, t_ar, hidden, device=dev, dtype=torch.bfloat16)

        inkling2_attn_res(srcs, q_ar, nw_ar, last_addend=add_ar).backward(g_ar)
        dq1, dw1_ar = q_ar.grad.clone(), nw_ar.grad.clone()
        dsrcs1 = tuple(s.grad.clone() for s in srcs)
        dadd1 = add_ar.grad.clone()

        q_ar.grad = nw_ar.grad = add_ar.grad = None
        for s in srcs:
            s.grad = None
        inkling2_attn_res(srcs, q_ar, nw_ar, last_addend=add_ar).backward(g_ar)
        assert torch.equal(q_ar.grad, dq1)
        assert torch.equal(nw_ar.grad, dw1_ar)
        assert torch.equal(add_ar.grad, dadd1)
        for g1, s in zip(dsrcs1, srcs):
            assert torch.equal(s.grad, g1)

        # Numerical verification against FP64 CPU reference.
        srcs_cpu = tuple(s.detach().cpu().double().requires_grad_(True) for s in srcs)
        add_cpu = add_ar.detach().cpu().double().requires_grad_(True)
        q_cpu = q_ar.detach().cpu().double().requires_grad_(True)
        nw_cpu = nw_ar.detach().cpu().double().requires_grad_(True)
        inkling2_attn_res_reference(
            srcs_cpu, q_cpu, nw_cpu, last_addend=add_cpu, out_dtype=torch.float64
        ).backward(g_ar.detach().cpu().double())
        torch.testing.assert_close(dq1.cpu().double(), q_cpu.grad, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(dw1_ar.cpu().double(), nw_cpu.grad, atol=5e-2, rtol=5e-2)
        torch.testing.assert_close(dadd1.cpu().double(), add_cpu.grad, atol=3e-2, rtol=3e-2)
        for ds_gpu, s_cpu in zip(dsrcs1, srcs_cpu):
            torch.testing.assert_close(ds_gpu.cpu().double(), s_cpu.grad, atol=3e-2, rtol=3e-2)

    def test_int64_large_token_boundary_no_overflow(self) -> None:
        """Verify large-T (> 65K) addressing stays free of int32 overflow on SM100."""
        dev = _require_sm100()
        # T=70000, C=1024 -> 71.6M elems; also test non-contiguous strided view > 2^31 if memory allows.
        t_large = 70_000
        x = torch.randn(t_large, 128, device=dev, dtype=torch.bfloat16)
        w = torch.randn(128, 4, device=dev, dtype=torch.bfloat16) * 0.2
        cu = torch.tensor([0, 35_001, t_large], dtype=torch.int32, device=dev)
        y = inkling2_static_sconv_varlen(x, w, cu_seqlens=cu)
        assert y.shape == (t_large, 128)
        assert torch.isfinite(y).all()
        # Tail tokens must match standalone slice of the second sequence at 0-ULP!
        y_tail = inkling2_static_sconv_varlen(x[35_001:].contiguous(), w)
        assert torch.equal(y[35_001:], y_tail)

        # AttnRes at T=65_537 (> 65535 gridDim.y hardware limit) verifies grid=(num_tokens, num_q)!
        t_ar = 65_537
        s0 = torch.randn(t_ar, 128, device=dev, dtype=torch.bfloat16)
        s1 = torch.randn(t_ar, 128, device=dev, dtype=torch.bfloat16)
        q_ar = torch.randn(3, 128, device=dev, dtype=torch.float32) * 0.2
        nw_ar = torch.randn(3, 128, device=dev, dtype=torch.bfloat16)
        y_ar = inkling2_attn_res((s0, s1), q_ar, nw_ar)
        assert y_ar.shape == (3, t_ar, 128)
        assert torch.isfinite(y_ar).all()
        y_ar_tail = inkling2_attn_res((s0[-17:].contiguous(), s1[-17:].contiguous()), q_ar, nw_ar)
        assert torch.equal(y_ar[:, -17:], y_ar_tail)

    def test_dynamic_tap_proj_sm100_0ulp_across_m_boundaries(self) -> None:
        """Verify 0-ULP invariance across M={1, 32, 33, 128, 129} for both TP8 (N=4) and TP1 (N=32)."""
        dev = _require_sm100()
        torch.manual_seed(601)
        h_in = INKLING2_SCONV_HIDDEN_SIZE  # 4608
        m_full = 129
        x_full = torch.randn(m_full, h_in, device=dev, dtype=torch.bfloat16)
        w_tp1 = torch.randn(32, h_in, device=dev, dtype=torch.bfloat16) * 0.1
        w_tp8 = w_tp1[12:16].contiguous()  # rank 3 shard (N=4 -> N_pad=8)

        dyn_tp1_full = inkling2_dynamic_tap_proj(x_full, w_tp1)
        dyn_tp8_full = inkling2_dynamic_tap_proj(x_full, w_tp8)
        assert torch.equal(dyn_tp8_full, dyn_tp1_full[:, 12:16])

        for m in (1, 32, 33, 128, 129):
            xm = x_full[:m].contiguous()
            dm_tp1 = inkling2_dynamic_tap_proj(xm, w_tp1)
            dm_tp8 = inkling2_dynamic_tap_proj(xm, w_tp8)
            assert torch.equal(dm_tp1, dyn_tp1_full[:m])
            assert torch.equal(dm_tp8, dyn_tp8_full[:m])
            assert torch.equal(dm_tp8, dm_tp1[:, 12:16])

    def test_fill_sconv_seq_metadata_sm100_and_cuda_graph(self) -> None:
        dev = _require_sm100()
        qsl_cpu = torch.tensor([0, 0, 5, 5, 19, 19, 257], dtype=torch.int32)
        num_reqs = 6
        num_actual = 257
        num_padded = 320

        seq_ref = torch.full((num_padded,), -1, dtype=torch.int32)
        qs_ref = torch.full((num_padded,), -1, dtype=torch.int32)
        fill_sconv_seq_metadata_inkling2(qsl_cpu, num_reqs, num_actual, seq_ref, qs_ref, num_padded)

        qsl_gpu = qsl_cpu.to(dev)
        seq_gpu = torch.full((num_padded,), 99, dtype=torch.int32, device=dev)
        qs_gpu = torch.full((num_padded,), 99, dtype=torch.int32, device=dev)
        fill_sconv_seq_metadata_inkling2(qsl_gpu, num_reqs, num_actual, seq_gpu, qs_gpu, num_padded)
        assert torch.equal(seq_gpu.cpu(), seq_ref)
        assert torch.equal(qs_gpu.cpu(), qs_ref)

        # CUDA Graph capture + changed query_start_loc replay
        torch.cuda.synchronize(dev)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fill_sconv_seq_metadata_inkling2(qsl_gpu, num_reqs, num_actual, seq_gpu, qs_gpu, num_padded)
        qsl_new = torch.tensor([0, 1, 10, 100, 100, 200, 257], dtype=torch.int32)
        qsl_gpu.copy_(qsl_new.to(dev))
        seq_gpu.fill_(77)
        qs_gpu.fill_(77)
        g.replay()
        seq_ref2 = torch.empty(num_padded, dtype=torch.int32)
        qs_ref2 = torch.empty(num_padded, dtype=torch.int32)
        fill_sconv_seq_metadata_inkling2(qsl_new, num_reqs, num_actual, seq_ref2, qs_ref2, num_padded)
        assert torch.equal(seq_gpu.cpu(), seq_ref2)
        assert torch.equal(qs_gpu.cpu(), qs_ref2)

    @pytest.mark.parametrize(
        ("dynamic", "tp8_hidden"),
        [(False, False), (False, True), (True, False)],
    )
    def test_paged_sconv_same_step_prefix_share_r1_before_r0_nan_cache_sm100(
        self,
        dynamic: bool,
        tp8_hidden: bool,
    ) -> None:
        """SM100 regression for `#216` P0: `r1 (ncomp=256, nnew=144)` BEFORE `r0 (ncomp=0, nnew=400)` on NaN cache."""
        dev = _require_sm100()
        torch.manual_seed(700 + int(dynamic) * 17 + int(tp8_hidden) * 31)

        ncomp, nnew_r1, pad_n = 256, 144, 16
        total_len = ncomp + nnew_r1  # 400; total batch = 560 > 256 (SKIP_IDLE_CACHE=True)
        num_heads = 1  # TP=8 Inkling2InvariantConvState geometry
        if tp8_hidden:
            stream_width, stream_offset, packed_d = INKLING2_SCONV_HIDDEN_SIZE, 256, 16384
        else:
            stream_width, stream_offset, packed_d = INKLING2_SCONV_HEAD_DIM, 0, 16384
        channels = num_heads * stream_width

        x_prefix = torch.randn(ncomp, channels, device=dev, dtype=torch.bfloat16)
        x_r0_suffix = torch.randn(nnew_r1, channels, device=dev, dtype=torch.bfloat16)
        x_r1_suffix = torch.randn(nnew_r1, channels, device=dev, dtype=torch.bfloat16)
        x_r0_full = torch.cat([x_prefix, x_r0_suffix], dim=0)
        x_r1_full = torch.cat([x_prefix, x_r1_suffix], dim=0)
        x_batch = torch.cat(
            [x_r1_suffix, x_r0_full, torch.randn(pad_n, channels, device=dev, dtype=torch.bfloat16)],
            dim=0,
        )

        pos, bt, sidx, slots, qstart, n_blks = _make_same_step_prefix_share_batch(
            ncomp=ncomp,
            nnew_r1=nnew_r1,
            block_size=4,
            pad_tokens=pad_n,
            device=dev,
        )

        if dynamic:
            ws = torch.randn(4, channels, device=dev, dtype=torch.bfloat16) * 0.25
            dyn_prefix = torch.randn(ncomp, num_heads * 4, device=dev, dtype=torch.bfloat16) * 0.25
            dyn_r0_suffix = torch.randn(nnew_r1, num_heads * 4, device=dev, dtype=torch.bfloat16) * 0.25
            dyn_r1_suffix = torch.randn(nnew_r1, num_heads * 4, device=dev, dtype=torch.bfloat16) * 0.25
            dyn_r0_full = torch.cat([dyn_prefix, dyn_r0_suffix], dim=0)
            dyn_r1_full = torch.cat([dyn_prefix, dyn_r1_suffix], dim=0)
            dyn_batch = torch.cat(
                [
                    dyn_r1_suffix,
                    dyn_r0_full,
                    torch.randn(pad_n, num_heads * 4, device=dev, dtype=torch.bfloat16),
                ],
                dim=0,
            )
            y_r0_ref = inkling2_dynamic_sconv_varlen(
                x_r0_full, ws, dyn_r0_full, head_dim=INKLING2_SCONV_HEAD_DIM
            )
            y_r1_ref = inkling2_dynamic_sconv_varlen(
                x_r1_full, ws, dyn_r1_full, head_dim=INKLING2_SCONV_HEAD_DIM
            )
            # Repeat 4x on freshly NaN-poisoned caches to rule out any CTA scheduling race.
            for _ in range(4):
                cache = torch.full(
                    (n_blks, num_heads, 4, packed_d), float("nan"), device=dev, dtype=torch.bfloat16
                )
                y_batch = inkling2_dynamic_sconv_paged(
                    x_batch,
                    ws,
                    dyn_batch,
                    cache,
                    pos,
                    bt,
                    sidx,
                    slots,
                    qstart,
                    stream_offset,
                    stream_width,
                    head_dim=INKLING2_SCONV_HEAD_DIM,
                )
                assert torch.isfinite(y_batch[: nnew_r1 + total_len]).all()
                assert torch.equal(y_batch[:nnew_r1], y_r1_ref[ncomp:])
                assert torch.equal(y_batch[nnew_r1 : nnew_r1 + total_len], y_r0_ref)
        else:
            w = torch.randn(channels, 4, device=dev, dtype=torch.bfloat16) * 0.25
            add_r0 = torch.randn(total_len, channels, device=dev, dtype=torch.bfloat16) if tp8_hidden else None
            add_r1 = torch.randn(total_len, channels, device=dev, dtype=torch.bfloat16) if tp8_hidden else None
            res_r0 = torch.randn(total_len, channels, device=dev, dtype=torch.bfloat16) if tp8_hidden else None
            res_r1 = torch.randn(total_len, channels, device=dev, dtype=torch.bfloat16) if tp8_hidden else None
            add_batch = (
                torch.cat(
                    [add_r1[ncomp:], add_r0, torch.randn(pad_n, channels, device=dev, dtype=torch.bfloat16)],
                    dim=0,
                )
                if tp8_hidden
                else None
            )
            res_batch = (
                torch.cat(
                    [res_r1[ncomp:], res_r0, torch.randn(pad_n, channels, device=dev, dtype=torch.bfloat16)],
                    dim=0,
                )
                if tp8_hidden
                else None
            )
            y_r0_ref = inkling2_static_sconv_varlen(x_r0_full, w, addend=add_r0, residual=res_r0)
            y_r1_ref = inkling2_static_sconv_varlen(x_r1_full, w, addend=add_r1, residual=res_r1)
            for _ in range(4):
                cache = torch.full(
                    (n_blks, num_heads, 4, packed_d), float("nan"), device=dev, dtype=torch.bfloat16
                )
                y_batch = inkling2_static_sconv_paged(
                    x_batch,
                    w,
                    cache,
                    pos,
                    bt,
                    sidx,
                    slots,
                    qstart,
                    stream_offset,
                    stream_width,
                    addend=add_batch,
                    residual=res_batch,
                )
                assert torch.isfinite(y_batch[: nnew_r1 + total_len]).all()
                assert torch.equal(y_batch[:nnew_r1], y_r1_ref[ncomp:])
                assert torch.equal(y_batch[nnew_r1 : nnew_r1 + total_len], y_r0_ref)

            # CUDA Graph replay of 2-pass paged sconv on NaN-poisoned cache.
            cache_g = torch.full(
                (n_blks, num_heads, 4, packed_d), float("nan"), device=dev, dtype=torch.bfloat16
            )
            out_g = torch.empty_like(x_batch)
            torch.cuda.synchronize(dev)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                inkling2_static_sconv_paged(
                    x_batch,
                    w,
                    cache_g,
                    pos,
                    bt,
                    sidx,
                    slots,
                    qstart,
                    stream_offset,
                    stream_width,
                    addend=add_batch,
                    residual=res_batch,
                    out=out_g,
                )
            cache_g.fill_(float("nan"))
            out_g.fill_(float("nan"))
            g.replay()
            assert torch.isfinite(out_g[: nnew_r1 + total_len]).all()
            assert torch.equal(out_g[:nnew_r1], y_r1_ref[ncomp:])
            assert torch.equal(out_g[nnew_r1 : nnew_r1 + total_len], y_r0_ref)
