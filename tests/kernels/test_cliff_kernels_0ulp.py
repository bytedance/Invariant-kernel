# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Wave-2 kernel cliff 0-ULP boundary tests & CPU contracts (P0-1, P0-2, P0-3, P0-4, P1-2).

Covers:
- P0-1: SM100 RMSNorm ``H in {128, 256, 512}``, ``has_weight in {True, False}``,
  ``rows in {1, 256, 2048, 2049, 524288}`` (and ``> 1M`` for ``H=512``) FP32-output
  reduction-tree ``0-ULP`` parity + PTX butterfly/barrier invariants.
- P0-2: Qwen3.8/4 QSA ``_run_vllm_qsa_pre_indexer`` ``TILE_T_Q=2, TILE_H_Q=2``
  invariance across ``num_tokens in {1, 4096, 4097}`` (CPU dispatch + GPU ``0-ULP``).
- P0-3: DeepSeek-V4.1 mHC TMEM split-K vs single-pass boundary ``M in {2048, 2049}``
  exact FP32 ``0-ULP`` parity (both BF16 and FP32 ``hc_fn``).
- P0-4: DeepSeek-V4.1 router ``gemm_mode=1`` (BF16 ``x`` x FP32 ``w``) 3-backend
  boundaries ``M in {384, 385, 6144, 6145}`` exact FP32 ``0-ULP`` + top-6 routing parity.
- P1-2: SM100 selected-logprob general ``_resolve_split_tile_cfg`` across
  ``V in {129280, 154880, 200058, 248320, 100003}``, ``M in {1, 16, 64, 4096}``,
  untempered + tempered, forward + backward, CUDA Graph changed-input replay, and
  deterministic extreme-value edge rows (``bfloat16.min``, ``±inf``, ``peak=30.5 @ T=1e-8``).
"""

from __future__ import annotations

import contextlib
import inspect
import sys
import types

import pytest
import torch
import triton

from invariant_kernel.kernels.common.arch import is_sm100
from invariant_kernel.kernels.common.logprob import sm100_selected as sel
from invariant_kernel.kernels.common.rms_norm import (
    _norm_sum,
    _sm100_rms_norm_block_2d_direct,
    _sm100_rms_norm_resident_fast,
    sm100_rms_norm_forward,
)
from invariant_kernel.kernels.qwen38.qsa import contiguous as qsa_contig


def _require_sm100() -> torch.device:
    if not torch.cuda.is_available() or not is_sm100(torch.device("cuda:0")):
        pytest.skip("SM100 CUDA required")
    return torch.device("cuda:0")


def _diff_bits_bf16(a: torch.Tensor, b: torch.Tensor) -> int:
    return int(
        (a.contiguous().view(torch.uint16) != b.contiguous().view(torch.uint16)).sum().item()
    )


def _diff_bits_f32(a: torch.Tensor, b: torch.Tensor) -> int:
    return int(
        (a.contiguous().view(torch.uint32) != b.contiguous().view(torch.uint32)).sum().item()
    )


# ---------------------------------------------------------------------------
# Pure-CPU Contract Tests (run unconditionally under `pytest --contract`)
# ---------------------------------------------------------------------------


@pytest.mark.kernel
@pytest.mark.contract
def test_p0_1_rms_norm_explicit_inner_tile_reshape_contract_cpu() -> None:
    """Verify H=128/256/512 use explicit inner-tile reshapes in both 1D and 2D kernels."""
    src_1d = inspect.getsource(_norm_sum.fn)
    src_2d = inspect.getsource(_sm100_rms_norm_block_2d_direct.fn)

    assert "tl.reshape(v, (2, 32, 8))" in src_1d
    assert "tl.reshape(v, (32, 8))" in src_1d
    assert "tl.reshape(v, (32, 4))" in src_1d

    assert "tl.reshape(sq, (BLOCK_R, 2, 32, 8))" in src_2d
    assert "tl.reshape(sq, (BLOCK_R, 32, 8))" in src_2d
    assert "tl.reshape(sq, (BLOCK_R, 32, 4))" in src_2d


@pytest.mark.kernel
@pytest.mark.contract
def test_p0_2_qsa_pre_indexer_freezes_tile_2x2_across_4096_boundary_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify _run_vllm_qsa_pre_indexer never switches TILE_H_Q=2 -> 4 at num_tokens > 4096."""
    recorded: list[tuple[int, int, int]] = []

    class _SpyPrepareKernel:
        def __getitem__(self, _grid):
            def _launcher(*_args, **kwargs) -> None:
                recorded.append(
                    (int(kwargs["TILE_T_Q"]), int(kwargs["TILE_H_Q"]), int(kwargs["num_warps"]))
                )

            return _launcher

    # Force fallback branch (no qsa_pre_indexer) with a synthetic qsa_prepare module.
    fake_ops = types.ModuleType("vllm.models.qwen4_exp.nvidia.ops")
    fake_prep = types.ModuleType("vllm.models.qwen4_exp.nvidia.ops.qsa_prepare")
    fake_prep._qsa_prepare_kernel = _SpyPrepareKernel()  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "vllm.models.qwen4_exp.nvidia.ops.qsa_pre_indexer", None)
    monkeypatch.setitem(sys.modules, "vllm.models.qwen4_exp.nvidia.ops.qsa_prepare", fake_prep)
    monkeypatch.setitem(sys.modules, "vllm.models.qwen4_exp.nvidia.ops", fake_ops)

    for num_tokens in (1, 4096, 4097):
        q = torch.empty((num_tokens, 512), dtype=torch.bfloat16)
        k = torch.empty((num_tokens, 128), dtype=torch.bfloat16)
        positions = torch.zeros((3, num_tokens), dtype=torch.int64)
        cos_sin = torch.zeros((num_tokens, 64), dtype=torch.bfloat16)
        w = torch.zeros((128,), dtype=torch.bfloat16)
        q_out = torch.empty((num_tokens, 4, 128), dtype=torch.bfloat16)
        raw_state = torch.zeros((1, 4, 140), dtype=torch.bfloat16)
        slots = torch.zeros((num_tokens,), dtype=torch.int64)
        table = torch.zeros((1, 1), dtype=torch.int32)
        qsl = torch.tensor([0, num_tokens], dtype=torch.int32)
        lpos = torch.arange(num_tokens, dtype=torch.int64)
        comp = torch.zeros((1, 1, 1, 128), dtype=torch.bfloat16)
        cslots = torch.full((num_tokens,), -1, dtype=torch.int64)
        k_work = torch.zeros((1, 2), dtype=torch.int32)

        qsa_contig._run_vllm_qsa_pre_indexer(
            q,
            k,
            positions,
            cos_sin,
            w,
            w,
            1e-6,
            q_out,
            raw_state,
            slots,
            table,
            qsl,
            lpos,
            comp,
            cslots,
            k_work,
            compress_ratio=4,
            mrope_section=(11, 11, 10),
            rope_pos_offset=128,
        )

    assert recorded == [(2, 2, 1), (2, 2, 1), (2, 2, 1)]


@pytest.mark.kernel
@pytest.mark.contract
def test_p1_2_resolve_split_tile_cfg_general_and_dispatch_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify _resolve_split_tile_cfg covers arbitrary vocabs (incl. prime V=129280) and routes split-tile."""
    for small_v in (1, 128, 1002, 1024):
        assert sel._resolve_split_tile_cfg(small_v) is None

    # Historical vocabs keep exact tuned tuples.
    assert sel._resolve_split_tile_cfg(248_320) == (243, 81, 3, 128, 27, 9, 32)
    assert sel._resolve_split_tile_cfg(154_880) == (152, 76, 2, 128, 19, 8, 32)
    assert sel._resolve_split_tile_cfg(200_058) == (196, 49, 4, 64, 28, 7, 32)

    # DeepSeek-V4.1 (prime 127 tiles) and arbitrary vocabs resolve valid multi-CTA split configs.
    assert sel._resolve_split_tile_cfg(129_280) == (127, 64, 2, 64, 16, 8, 16)
    for vocab in (1025, 2034, 32_000, 100_003, 129_280, 151_936, 154_880, 200_058, 248_320, 262_144):
        cfg = sel._resolve_split_tile_cfg(vocab)
        assert cfg is not None, f"expected split-tile cfg for V={vocab}"
        nt, sg, st, sp, lg, lt, lp = cfg
        assert nt == (vocab + 1023) // 1024
        assert sg * st >= nt and (sg - 1) * st < nt
        assert lg * lt >= nt and (lg - 1) * lt < nt
        assert sp >= sg and (sp & (sp - 1)) == 0
        assert lp >= lg and (lp & (lp - 1)) == 0

    # Dispatch spy confirming V=129280 (aligned) and V=100003 (unaligned) hit split-tile kernels.
    calls: list[str] = []

    class _SpyKernel:
        def __init__(self, name: str) -> None:
            self.name = name

        def __getitem__(self, _grid):
            def _launch(*_args, **_kwargs) -> None:
                calls.append(self.name)

            return _launch

    monkeypatch.setattr(torch.cuda, "device", lambda _d: contextlib.nullcontext())
    for attr in (
        "_sm100_tile_max_kernel",
        "_sm100_fold_max_kernel",
        "_sm100_tile_exp_sum_kernel",
        "_sm100_tile_exp_sum_unaligned_stride_kernel",
        "_sm100_fold_selected_logprob_vec_kernel",
        "_sm100_selected_logprob_kernel",
        "_sm100_selected_logprob_unaligned_stride_kernel",
        "_sm100_tempered_tile_max_kernel",
        "_sm100_tempered_tile_exp_sum_kernel",
        "_sm100_tempered_tile_exp_sum_unaligned_stride_kernel",
        "_sm100_tempered_fold_selected_logprob_vec_kernel",
        "_sm100_tempered_selected_logprob_kernel",
        "_sm100_tempered_selected_logprob_unaligned_stride_kernel",
    ):
        monkeypatch.setattr(sel, attr, _SpyKernel(attr))

    for vocab, expected_exp, expected_texp in (
        (129_280, "_sm100_tile_exp_sum_kernel", "_sm100_tempered_tile_exp_sum_kernel"),
        (
            100_003,
            "_sm100_tile_exp_sum_unaligned_stride_kernel",
            "_sm100_tempered_tile_exp_sum_unaligned_stride_kernel",
        ),
    ):
        for rows in (1, 16, 64, 128):
            logits = torch.empty((rows, vocab), dtype=torch.bfloat16)
            ids = torch.zeros((rows,), dtype=torch.int64)
            temps = torch.ones((rows,), dtype=torch.float32)
            out = torch.empty((rows,), dtype=torch.float32)

            calls.clear()
            sel.launch_sm100_selected_logprobs(
                logits, ids, out, num_token_ids=1, max_contiguous_4=True, scalar_topk=True
            )
            assert expected_exp in calls and "_sm100_fold_selected_logprob_vec_kernel" in calls
            assert "_sm100_selected_logprob_kernel" not in calls

            calls.clear()
            sel.launch_sm100_tempered_selected_logprobs(logits, ids, temps, out)
            assert expected_texp in calls and "_sm100_tempered_fold_selected_logprob_vec_kernel" in calls
            assert "_sm100_tempered_selected_logprob_kernel" not in calls


# ---------------------------------------------------------------------------
# SM100 GPU 0-ULP Boundary Tests
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.sm100
def test_p0_1_rms_norm_h128_256_512_fp32_0ulp_and_ptx_gpu() -> None:
    """P0-1: Verify H in {128, 256, 512}, has_weight in {True, False}, rows in {1..524288+} FP32 0-ULP & PTX."""
    dev = _require_sm100()
    torch.manual_seed(101)

    # 1. Exact FP32-output reduction-tree parity across every (BLOCK_R, num_warps, HAS_WEIGHT) schedule + PTX checks.
    schedule_table = (
        (128, 1, ((2, 2, True), (4, 4, True), (8, 8, True))),
        (256, 1, ((2, 2, True), (4, 4, True), (8, 2, True), (8, 4, True))),
        (512, 2, ((2, 4, True), (4, 4, True), (4, 2, False), (8, 4, False), (16, 8, False))),
    )
    for width, ref_nw, schedules in schedule_table:
        m = 256
        x = torch.randn(m, width, device=dev, dtype=torch.bfloat16)
        w = torch.randn(width, device=dev, dtype=torch.bfloat16)
        for has_weight in (True, False):
            w_arg = w if has_weight else x
            ref_f32 = torch.empty((m, width), device=dev, dtype=torch.float32)
            _sm100_rms_norm_resident_fast[(m,)](
                x,
                w_arg,
                ref_f32,
                1e-20,
                width,
                width,
                H=width,
                HAS_WEIGHT=has_weight,
                B=width,
                ZERO_CENTERED=False,
                USE_RSQRT=True,
                USE_GEMMA_SUM=True,
                IS_CONTIG=True,
                HEADS=0,
                USE_INT32=True,
                EVICT_W=False,
                num_warps=ref_nw,
            )
            for br, nw, direct_w in schedules:
                out_f32 = torch.empty((m, width), device=dev, dtype=torch.float32)
                _sm100_rms_norm_block_2d_direct[(triton.cdiv(m, br),)](
                    x,
                    w_arg,
                    out_f32,
                    m,
                    1e-20,
                    width,
                    width,
                    H=width,
                    HAS_WEIGHT=has_weight,
                    ZERO_CENTERED=False,
                    USE_RSQRT=True,
                    IS_CONTIG=True,
                    HEADS=0,
                    BLOCK_R=br,
                    USE_INT32=True,
                    ALIGNED=True,
                    EVICT_W=True,
                    DIRECT_W=direct_w,
                    num_warps=nw,
                )
                assert _diff_bits_f32(out_f32, ref_f32) == 0, (
                    f"FP32 0-ULP drift: H={width} has_weight={has_weight} br={br} nw={nw} dw={direct_w}"
                )

                # Production BF16 PTX check: zero SMEM/bar.sync regressions on H=128/256 & exact warp butterfly.
                out_bf16 = torch.empty((m, width), device=dev, dtype=torch.bfloat16)
                compiled = _sm100_rms_norm_block_2d_direct[(triton.cdiv(m, br),)](
                    x,
                    w_arg,
                    out_bf16,
                    m,
                    1e-20,
                    width,
                    width,
                    H=width,
                    HAS_WEIGHT=has_weight,
                    ZERO_CENTERED=False,
                    USE_RSQRT=True,
                    IS_CONTIG=True,
                    HEADS=0,
                    BLOCK_R=br,
                    USE_INT32=True,
                    ALIGNED=True,
                    EVICT_W=True,
                    DIRECT_W=direct_w,
                    num_warps=nw,
                )
                ptx = compiled.asm["ptx"]
                bfly_cnt = sum(1 for ln in ptx.splitlines() if "shfl.sync.bfly" in ln)
                bar_cnt = sum(1 for ln in ptx.splitlines() if "bar.sync" in ln)
                if width in (128, 256):
                    expected_bfly = 5 * (br // nw)
                    assert bfly_cnt == expected_bfly and bar_cnt == 0, (
                        f"H={width} hw={has_weight} br={br} nw={nw}: "
                        f"expected bfly={expected_bfly}, bar=0, got bfly={bfly_cnt}, bar={bar_cnt}"
                    )
                else:
                    # H=512 uses 2 warps/row (5 intra-warp + 1 inter-warp butterfly per row-group).
                    assert bfly_cnt >= 6 and (bfly_cnt % 6) == 0, (
                        f"H=512 hw={has_weight} br={br} nw={nw}: unexpected bfly={bfly_cnt}"
                    )

    # 2. End-to-end sm100_rms_norm_forward across rows in {1, 256, 2048, 2049, 524288} (+ >1M on H=512).
    for width in (128, 256, 512):
        max_rows = 1_048_577 if width == 512 else 524_288
        x_big = torch.randn(max_rows, width, device=dev, dtype=torch.bfloat16)
        w = torch.randn(width, device=dev, dtype=torch.bfloat16)
        row_list = (1, 256, 2048, 2049, 524_288) + ((1_048_577,) if width == 512 else ())
        for has_weight in (True, False):
            w_arg = w if has_weight else None
            ref1 = sm100_rms_norm_forward(x_big[:1], w_arg, 1e-20)
            ref256 = sm100_rms_norm_forward(x_big[:256], w_arg, 1e-20)
            for rows in row_list:
                y = sm100_rms_norm_forward(x_big[:rows], w_arg, 1e-20)
                assert _diff_bits_bf16(y[:1], ref1) == 0, (
                    f"H={width} hw={has_weight} rows={rows} drifted vs rows=1"
                )
                if rows >= 256:
                    assert _diff_bits_bf16(y[:256], ref256) == 0, (
                        f"H={width} hw={has_weight} rows={rows} drifted vs rows=256"
                    )
        del x_big


@pytest.mark.gpu
@pytest.mark.sm100
def test_p0_2_qsa_contiguous_q_norm_4096_boundary_0ulp_gpu() -> None:
    """P0-2: Verify qwen38_qsa_contiguous_pre_indexer q_out is 0-ULP across num_tokens in {1, 4096, 4097}."""
    dev = _require_sm100()
    torch.manual_seed(202)

    t_max = 4097
    proj_q = torch.randn((1, t_max, 512), device=dev, dtype=torch.bfloat16)
    raw_k = torch.randn((1, t_max, 128), device=dev, dtype=torch.bfloat16)
    cos = torch.randn((1, t_max, 64), device=dev, dtype=torch.bfloat16)
    sin = torch.randn((1, t_max, 64), device=dev, dtype=torch.bfloat16)
    q_w = torch.randn((128,), device=dev, dtype=torch.bfloat16)
    k_w = torch.randn((128,), device=dev, dtype=torch.bfloat16)

    outs: dict[int, torch.Tensor] = {}
    for t in (1, 4096, 4097):
        seqlens = torch.tensor([t], dtype=torch.int32, device=dev)
        q_out, _ = qsa_contig.qwen38_qsa_contiguous_pre_indexer(
            proj_q[:, :t].contiguous(),
            raw_k[:, :t].contiguous(),
            cos[:, :t].contiguous(),
            sin[:, :t].contiguous(),
            q_w,
            k_w,
            seqlens,
            eps=1e-6,
        )
        outs[t] = q_out

    assert _diff_bits_bf16(outs[1], outs[4096][:1]) == 0
    assert _diff_bits_bf16(outs[1], outs[4097][:1]) == 0
    assert _diff_bits_bf16(outs[4096], outs[4097][:4096]) == 0


@pytest.mark.gpu
@pytest.mark.sm100
def test_p0_3_mhc_mixes_splitk_to_single_2048_boundary_0ulp_gpu() -> None:
    """P0-3: Verify DeepSeek-V4.1 mhc_mixes is FP32 0-ULP across M in {1, 2048, 2049} (split-K vs single)."""
    dev = _require_sm100()
    from invariant_kernel.kernels.deepseek_v41.mhc import mhc_mixes

    torch.manual_seed(303)
    hc_mult, d = 4, 5120
    hc_dim = hc_mult * d
    mix_dim = (2 + hc_mult) * hc_mult
    x = torch.randn((2049, hc_mult, d), device=dev, dtype=torch.bfloat16) * 0.5
    hc_scale = torch.tensor([0.1, 0.1, 0.1], device=dev, dtype=torch.float32)
    hc_base = torch.randn((mix_dim,), device=dev, dtype=torch.float32) * 0.05

    for fn_dtype in (torch.bfloat16, torch.float32):
        hc_fn = torch.randn((mix_dim, hc_dim), device=dev, dtype=fn_dtype) * 0.02
        p1, o1, c1 = mhc_mixes(x[:1], hc_fn, hc_scale, hc_base)
        p2048, o2048, c2048 = mhc_mixes(x[:2048], hc_fn, hc_scale, hc_base)
        p2049, o2049, c2049 = mhc_mixes(x[:2049], hc_fn, hc_scale, hc_base)

        for name, a, b in (
            ("pre_1_vs_2048", p1, p2048[:1]),
            ("post_1_vs_2048", o1, o2048[:1]),
            ("comb_1_vs_2048", c1, c2048[:1]),
            ("pre_2048_vs_2049", p2048, p2049[:2048]),
            ("post_2048_vs_2049", o2048, o2049[:2048]),
            ("comb_2048_vs_2049", c2048, c2049[:2048]),
        ):
            assert _diff_bits_f32(a, b) == 0, f"mHC {fn_dtype} {name} drifted across M=2048/2049"


@pytest.mark.gpu
@pytest.mark.sm100
def test_p0_4_router_rope_gemm_mode1_boundaries_0ulp_gpu() -> None:
    """P0-4: Verify dsv41_router_logits gemm_mode=1 is FP32 0-ULP across M in {1, 384, 385, 6144, 6145}."""
    dev = _require_sm100()
    from invariant_kernel.kernels.deepseek_v41.router_rope import (
        dsv41_noaux_tc_routing,
        dsv41_router_logits,
    )

    torch.manual_seed(404)
    k, e = 5120, 384
    x = torch.randn((6145, k), device=dev, dtype=torch.bfloat16) * 0.5
    w = torch.randn((e, k), device=dev, dtype=torch.float32) * 0.02
    bias = torch.randn((e,), device=dev, dtype=torch.float32) * 0.01

    ref1 = dsv41_router_logits(x[:1], w)
    ref384 = dsv41_router_logits(x[:384], w)
    out385 = dsv41_router_logits(x[:385], w)
    out6144 = dsv41_router_logits(x[:6144], w)
    out6145 = dsv41_router_logits(x[:6145], w)

    for label, a, b in (
        ("1_vs_384", ref1, ref384[:1]),
        ("384_vs_385", ref384, out385[:384]),
        ("385_vs_6144", out385, out6144[:385]),
        ("6144_vs_6145", out6144, out6145[:6144]),
    ):
        assert _diff_bits_f32(a, b) == 0, f"router_logits gemm_mode=1 {label} drifted!"

    # Confirm top-6 routing indices and weights match bit-for-bit across all boundaries.
    idx384, wt384 = dsv41_noaux_tc_routing(ref384, bias)
    idx6145, wt6145 = dsv41_noaux_tc_routing(out6145, bias)
    assert torch.equal(idx384, idx6145[:384])
    assert _diff_bits_f32(wt384, wt6145[:384]) == 0


@pytest.mark.gpu
@pytest.mark.sm100
def test_p1_2_sm100_selected_multi_vocab_fwd_bwd_0ulp_gpu() -> None:
    """P1-2: Verify split-tile vs 1-CTA & M-invariance 0-ULP across V in {129280, 154880, 200058, 248320, 100003}."""
    dev = _require_sm100()
    from invariant_kernel.kernels.common.logprob.softmax_backward import (
        selected_logprob_logits_vjp_fast,
        selected_logprob_tempered_vjp_fast,
    )

    torch.manual_seed(505)
    vocabs = (129_280, 154_880, 200_058, 248_320, 100_003)

    for vocab in vocabs:
        # Allocate 4096 rows once per vocab (~2 GiB max for V=248320) and free immediately after.
        logits_full = torch.randn((4096, vocab), device=dev, dtype=torch.bfloat16) * 2.0
        ids_full = torch.randint(0, vocab, (4096,), device=dev, dtype=torch.int64)
        temps_full = torch.linspace(0.6, 1.4, 4096, device=dev, dtype=torch.float32)

        # Reference 1-CTA output on full 4096 rows (untempered mc4=True, untempered mc4=False, tempered).
        ref_u_mc4 = torch.empty((4096,), device=dev, dtype=torch.float32)
        sel.launch_sm100_selected_logprobs(
            logits_full,
            ids_full,
            ref_u_mc4,
            num_token_ids=1,
            max_contiguous_4=True,
            scalar_topk=True,
            split_max_rows=0,
        )
        ref_t = torch.empty((4096,), device=dev, dtype=torch.float32)
        sel.launch_sm100_tempered_selected_logprobs(
            logits_full, ids_full, temps_full, ref_t, split_max_rows=0
        )

        # Split-tile across small (1, 16, 64) and large (4096) M regimes must be exact 0-ULP vs 1-CTA.
        for m in (1, 16, 64, 4096):
            out_u = torch.empty((m,), device=dev, dtype=torch.float32)
            sel.launch_sm100_selected_logprobs(
                logits_full[:m],
                ids_full[:m],
                out_u,
                num_token_ids=1,
                max_contiguous_4=True,
                scalar_topk=True,
                split_max_rows=4096,
            )
            assert _diff_bits_f32(out_u, ref_u_mc4[:m]) == 0, (
                f"untempered mc4=True split-tile drifted at V={vocab} M={m}"
            )

            out_t = torch.empty((m,), device=dev, dtype=torch.float32)
            sel.launch_sm100_tempered_selected_logprobs(
                logits_full[:m], ids_full[:m], temps_full[:m], out_t, split_max_rows=4096
            )
            assert _diff_bits_f32(out_t, ref_t[:m]) == 0, (
                f"tempered split-tile drifted at V={vocab} M={m}"
            )

        # Also check mc4=False, scalar_topk=False (topk=4), and softcap=30.0 on M=16 & M=128.
        topk_ids = torch.randint(0, vocab, (128, 4), device=dev, dtype=torch.int64)
        for m in (16, 128):
            out_sp = torch.empty((m, 4), device=dev, dtype=torch.float32)
            out_1c = torch.empty((m, 4), device=dev, dtype=torch.float32)
            sel.launch_sm100_selected_logprobs(
                logits_full[:m],
                topk_ids[:m],
                out_sp,
                num_token_ids=4,
                max_contiguous_4=False,
                scalar_topk=False,
                split_max_rows=4096,
            )
            sel.launch_sm100_selected_logprobs(
                logits_full[:m],
                topk_ids[:m],
                out_1c,
                num_token_ids=4,
                max_contiguous_4=False,
                scalar_topk=False,
                split_max_rows=0,
            )
            assert _diff_bits_f32(out_sp, out_1c) == 0, (
                f"untempered mc4=False topk=4 drifted at V={vocab} M={m}"
            )

            if vocab in (129_280, 200_058):
                sc_sp = torch.empty((m,), device=dev, dtype=torch.float32)
                sc_1c = torch.empty((m,), device=dev, dtype=torch.float32)
                sel.launch_sm100_tempered_selected_logprobs(
                    logits_full[:m],
                    ids_full[:m],
                    temps_full[:m],
                    sc_sp,
                    split_max_rows=4096,
                    softcap=30.0,
                )
                sel.launch_sm100_tempered_selected_logprobs(
                    logits_full[:m],
                    ids_full[:m],
                    temps_full[:m],
                    sc_1c,
                    split_max_rows=0,
                    softcap=30.0,
                )
                assert _diff_bits_f32(sc_sp, sc_1c) == 0, (
                    f"softcap tempered split-tile drifted at V={vocab} M={m}"
                )

        # Independent pure-PyTorch FP32 oracle check (forward + backward) on M=16.
        x16 = logits_full[:16].float()
        ids16 = ids_full[:16]
        t16 = temps_full[:16]
        py_u = x16.log_softmax(dim=-1).gather(-1, ids16[:, None]).squeeze(-1)
        py_t = (x16 / t16[:, None]).log_softmax(dim=-1).gather(-1, ids16[:, None]).squeeze(-1)
        torch.testing.assert_close(ref_u_mc4[:16], py_u, atol=2e-6, rtol=1e-6)
        torch.testing.assert_close(ref_t[:16], py_t, atol=2e-6, rtol=1e-6)

        if vocab in (129_280, 100_003):
            grad_sel = torch.randn((16,), device=dev, dtype=torch.float32)
            g_u = selected_logprob_logits_vjp_fast(logits_full[:16], ids16, grad_sel)
            probs_u = torch.softmax(x16, dim=-1)
            ref_gu = -probs_u * grad_sel[:, None]
            ref_gu.scatter_add_(1, ids16[:, None], grad_sel[:, None])
            torch.testing.assert_close(g_u.float(), ref_gu, atol=2e-2, rtol=2e-2)

            g_t = selected_logprob_tempered_vjp_fast(logits_full[:16], ids16, grad_sel, t16)
            probs_t = torch.softmax(x16 / t16[:, None], dim=-1)
            g_scaled = grad_sel[:, None] / t16[:, None]
            ref_gt = -probs_t * g_scaled
            ref_gt.scatter_add_(1, ids16[:, None], g_scaled)
            torch.testing.assert_close(g_t.float(), ref_gt, atol=2e-2, rtol=2e-2)

        del logits_full, ids_full, temps_full, ref_u_mc4, ref_t


@pytest.mark.gpu
@pytest.mark.sm100
def test_p1_2_sm100_selected_cudagraph_and_extreme_rows_0ulp_gpu() -> None:
    """P1-2: Verify CUDA Graph changed-input replay & deterministic extreme-value rows at V=129280 & V=100003."""
    dev = _require_sm100()
    torch.manual_seed(606)

    for vocab in (129_280, 100_003):
        # 1. CUDA Graph capture + changed-input replay in BOTH small (M=16) and large (M=128) split regimes.
        for m in (16, 128):
            logits_buf = torch.randn((m, vocab), device=dev, dtype=torch.bfloat16) * 2.0
            ids_buf = torch.randint(0, vocab, (m,), device=dev, dtype=torch.int64)
            temps_buf = torch.linspace(0.7, 1.3, m, device=dev, dtype=torch.float32)
            out_u_buf = torch.empty((m,), device=dev, dtype=torch.float32)
            out_t_buf = torch.empty((m,), device=dev, dtype=torch.float32)
            ws: dict[str, torch.Tensor] = {}

            # Warmup outside graph capture.
            sel.launch_sm100_selected_logprobs(
                logits_buf,
                ids_buf,
                out_u_buf,
                num_token_ids=1,
                max_contiguous_4=True,
                scalar_topk=True,
                workspace=ws,
            )
            sel.launch_sm100_tempered_selected_logprobs(
                logits_buf, ids_buf, temps_buf, out_t_buf, workspace=ws
            )
            torch.cuda.synchronize()

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                sel.launch_sm100_selected_logprobs(
                    logits_buf,
                    ids_buf,
                    out_u_buf,
                    num_token_ids=1,
                    max_contiguous_4=True,
                    scalar_topk=True,
                    workspace=ws,
                )
                sel.launch_sm100_tempered_selected_logprobs(
                    logits_buf, ids_buf, temps_buf, out_t_buf, workspace=ws
                )

            # Replay with completely new inputs.
            logits_new = torch.randn((m, vocab), device=dev, dtype=torch.bfloat16) * 3.0
            ids_new = torch.randint(0, vocab, (m,), device=dev, dtype=torch.int64)
            temps_new = torch.linspace(0.5, 1.8, m, device=dev, dtype=torch.float32)
            logits_buf.copy_(logits_new)
            ids_buf.copy_(ids_new)
            temps_buf.copy_(temps_new)
            g.replay()
            torch.cuda.synchronize()

            eager_u = torch.empty((m,), device=dev, dtype=torch.float32)
            eager_t = torch.empty((m,), device=dev, dtype=torch.float32)
            sel.launch_sm100_selected_logprobs(
                logits_new, ids_new, eager_u, num_token_ids=1, max_contiguous_4=True, scalar_topk=True
            )
            sel.launch_sm100_tempered_selected_logprobs(logits_new, ids_new, temps_new, eager_t)
            assert _diff_bits_f32(out_u_buf, eager_u) == 0, (
                f"CUDAGraph untempered replay mismatch at V={vocab} M={m}"
            )
            assert _diff_bits_f32(out_t_buf, eager_t) == 0, (
                f"CUDAGraph tempered replay mismatch at V={vocab} M={m}"
            )

        # 2. Deterministic extreme-value edge rows: bfloat16.min, ±inf, peak=30.5 @ T=1e-8.
        bf16_min = torch.finfo(torch.bfloat16).min
        ext_logits = torch.zeros((6, vocab), device=dev, dtype=torch.bfloat16)
        ext_ids = torch.tensor([0, vocab - 1, vocab - 1, 7, 13, 0], device=dev, dtype=torch.int64)
        ext_temps = torch.tensor([1.0, 1e-8, 0.7, 1.0, 1.0, 1e-8], device=dev, dtype=torch.float32)

        # Row 0: all bfloat16.min (finite uniform logprob = -log(V)).
        ext_logits[0].fill_(bf16_min)
        # Row 1: peak=30.5 at very last column (tail tile!), rest bfloat16.min, T=1e-8 -> exact 0.0.
        ext_logits[1].fill_(bf16_min)
        ext_logits[1, vocab - 1] = 30.5
        # Row 2: mix of finite logits + -inf masked columns (including tail tile).
        ext_logits[2].fill_(float("-inf"))
        ext_logits[2, 0] = -1.5
        ext_logits[2, vocab // 2] = 2.0
        ext_logits[2, vocab - 1] = 4.25
        # Row 3: +inf entry (split-tile and 1-CTA must agree bit-for-bit).
        ext_logits[3].fill_(0.0)
        ext_logits[3, 7] = float("inf")
        # Row 4: all -inf (split-tile and 1-CTA must agree bit-for-bit).
        ext_logits[4].fill_(float("-inf"))
        # Row 5: peak=30.5 at col 0 vs 30.0 everywhere else, T=1e-8 -> exact 0.0.
        ext_logits[5].fill_(30.0)
        ext_logits[5, 0] = 30.5

        sp_u = torch.empty((6,), device=dev, dtype=torch.float32)
        c1_u = torch.empty((6,), device=dev, dtype=torch.float32)
        sel.launch_sm100_selected_logprobs(
            ext_logits, ext_ids, sp_u, num_token_ids=1, max_contiguous_4=True, scalar_topk=True, split_max_rows=4096
        )
        sel.launch_sm100_selected_logprobs(
            ext_logits, ext_ids, c1_u, num_token_ids=1, max_contiguous_4=True, scalar_topk=True, split_max_rows=0
        )
        assert _diff_bits_f32(sp_u, c1_u) == 0, f"extreme untempered split vs 1-CTA drift at V={vocab}"
        assert torch.isfinite(sp_u[:3]).all() and torch.isfinite(sp_u[5])

        sp_t = torch.empty((6,), device=dev, dtype=torch.float32)
        c1_t = torch.empty((6,), device=dev, dtype=torch.float32)
        sel.launch_sm100_tempered_selected_logprobs(
            ext_logits, ext_ids, ext_temps, sp_t, split_max_rows=4096
        )
        sel.launch_sm100_tempered_selected_logprobs(
            ext_logits, ext_ids, ext_temps, c1_t, split_max_rows=0
        )
        assert _diff_bits_f32(sp_t, c1_t) == 0, f"extreme tempered split vs 1-CTA drift at V={vocab}"
        assert sp_t[1].item() == 0.0 and sp_t[5].item() == 0.0, (
            f"peak=30.5 @ T=1e-8 expected exact 0.0 logprob, got row1={sp_t[1].item()}, row5={sp_t[5].item()}"
        )
        assert torch.isfinite(sp_t[0]) and torch.isfinite(sp_t[2])
