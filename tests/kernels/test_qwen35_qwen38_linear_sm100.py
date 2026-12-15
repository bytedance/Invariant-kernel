# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Gate 1 0-ULP parity, P-D-F slice relocation, strided K-view, and CUDA Graph tests
for calibrated SM100 Qwen3.5 and Qwen3.8 BF16 dense linear dispatch.
"""

from __future__ import annotations

import inspect
import threading
import warnings

import pytest
import torch
import triton

from invariant_kernel.kernels.qwen35 import linear_sm100 as qwen35_sm100
from invariant_kernel.kernels.qwen38 import linear_sm100 as qwen38_sm100
from invariant_kernel.kernels.common.linear import sm100_core
from invariant_kernel.kernels.qwen35.linear import (
    QWEN35_BF16_LINEAR_SHAPES,
    _fixed_matmul,
    _qwen35_fixed_matmul_kernel,
    qwen35_bf16_linear_forward,
)
from invariant_kernel.kernels.qwen38.linear import (
    QWEN38_ATTENTION_BF16_LINEAR_SHAPES,
    QWEN38_ATTN_LOCAL_WIDTH,
    QWEN38_ATTN_TOTAL_WIDTH,
    QWEN38_HIDDEN_SIZE,
    qwen38_bf16_linear_forward,
)

_PARITY_MS = (1, 7, 8, 16, 64, 128, 257, 1024, 4096, 16384)


from _shared.cuda import require_sm100 as _require_sm100
from _shared.refs import deepgemm_nk_ref as _deepgemm_nk_ref
from _shared.numerics import diff_bits as _diff_bits
from _shared.refs import reference_bk64_n1 as _reference_bk64_n1

def test_qwen35_and_qwen38_dispatch_tables_and_signatures() -> None:
    q35_expected = {s for s in QWEN35_BF16_LINEAR_SHAPES if s[0] != 1}
    assert len(q35_expected) == 9
    assert set(qwen35_sm100.QWEN35_SM100_DISPATCH) == q35_expected
    for nk, buckets in qwen35_sm100.QWEN35_SM100_DISPATCH.items():
        assert buckets[-1][0] == sm100_core._INF, nk
        for _, key in buckets:
            assert key in sm100_core.CANDIDATE_SPEC_KEYS, (nk, key)

    assert len(QWEN38_ATTENTION_BF16_LINEAR_SHAPES) == 10
    assert set(qwen38_sm100.QWEN38_SM100_DISPATCH) == set(QWEN38_ATTENTION_BF16_LINEAR_SHAPES)
    for nk, buckets in qwen38_sm100.QWEN38_SM100_DISPATCH.items():
        assert buckets[-1][0] == sm100_core._INF, nk
        for _, key in buckets:
            assert key in sm100_core.CANDIDATE_SPEC_KEYS, (nk, key)

    assert list(inspect.signature(qwen35_bf16_linear_forward).parameters) == [
        "hidden_states",
        "weight",
    ]


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.gate1
def test_qwen35_zero_ulp_parity_all_shapes_and_distributions() -> None:
    _require_sm100()
    torch.manual_seed(2026)

    for n, k in sorted(qwen35_sm100.QWEN35_SM100_DISPATCH):
        w = torch.randn((n, k), dtype=torch.bfloat16, device="cuda")
        for m in _PARITY_MS:
            x = torch.randn((m, k), dtype=torch.bfloat16, device="cuda")
            ref = _deepgemm_nk_ref(x, w)
            cand = qwen35_bf16_linear_forward(x, w)
            assert _diff_bits(cand, ref) == 0, f"Qwen3.5 0-ULP mismatch at {(n, k)}, m={m}"
            del x, ref, cand

        # Adversarial cancellation, powers-of-2, and zero inputs on decode/prefill edges.
        w_cancel = torch.randn((n, k), dtype=torch.bfloat16, device="cuda") * 16.0
        for m in (1, 7, 16, 128, 1024):
            x_cancel = torch.randn((m, k), dtype=torch.bfloat16, device="cuda") * 16.0
            x_cancel[:, 0::4] += 1024.0
            x_cancel[:, 2::4] -= 1024.0
            assert _diff_bits(qwen35_bf16_linear_forward(x_cancel, w_cancel), _deepgemm_nk_ref(x_cancel, w_cancel)) == 0

            exps = torch.randint(-12, 5, (m, k), device="cuda", dtype=torch.int32)
            x_pow2 = (2.0 ** exps.float()).to(torch.bfloat16)
            w_pow2 = torch.full((n, k), 0.125, dtype=torch.bfloat16, device="cuda")
            assert _diff_bits(qwen35_bf16_linear_forward(x_pow2, w_pow2), _deepgemm_nk_ref(x_pow2, w_pow2)) == 0

            x_zero = torch.zeros((m, k), dtype=torch.bfloat16, device="cuda")
            assert _diff_bits(qwen35_bf16_linear_forward(x_zero, w), torch.zeros((m, n), dtype=torch.bfloat16, device="cuda")) == 0
        del w, w_cancel
        torch.cuda.empty_cache()


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.gate1
def test_qwen38_zero_ulp_parity_all_shapes_and_strided_views() -> None:
    _require_sm100()
    torch.manual_seed(2027)

    for n, k in sorted(qwen38_sm100.QWEN38_SM100_DISPATCH):
        w = torch.randn((n, k), dtype=torch.bfloat16, device="cuda")
        for m in _PARITY_MS:
            x = torch.randn((m, k), dtype=torch.bfloat16, device="cuda")
            ref = _deepgemm_nk_ref(x, w)
            cand = qwen38_bf16_linear_forward(x, w)
            assert _diff_bits(cand, ref) == 0, f"Qwen3.8 0-ULP mismatch at {(n, k)}, m={m}"
        del w

    # Strided (2560, 1536) rank-local K-views (stride=(6144, 1)) across all 4 TP slices.
    full_w = torch.randn((QWEN38_HIDDEN_SIZE, QWEN38_ATTN_TOTAL_WIDTH), dtype=torch.bfloat16, device="cuda")
    full_x_max = torch.randn((max(_PARITY_MS), QWEN38_ATTN_TOTAL_WIDTH), dtype=torch.bfloat16, device="cuda")
    for rank in range(4):
        s = rank * QWEN38_ATTN_LOCAL_WIDTH
        e = s + QWEN38_ATTN_LOCAL_WIDTH
        w_view = full_w[:, s:e]
        assert not w_view.is_contiguous()
        ms = _PARITY_MS if rank == 0 else (1, 7, 16, 128, 1024, 4096)
        for m in ms:
            x_view = full_x_max[:m, s:e]
            assert x_view.stride() == (QWEN38_ATTN_TOTAL_WIDTH, 1)
            if m > 1:
                assert not x_view.is_contiguous()
            ref = _deepgemm_nk_ref(x_view, w_view)
            cand = qwen38_bf16_linear_forward(x_view, w_view)
            assert _diff_bits(cand, ref) == 0, f"Qwen3.8 strided K-view rank={rank} m={m} mismatch"

    # Unaligned strided views must still be rejected cleanly.
    with pytest.raises(RuntimeError, match="contiguous tensors or aligned"):
        qwen38_bf16_linear_forward(full_x_max[:4, 1 : 1 + QWEN38_ATTN_LOCAL_WIDTH], full_w[:, :QWEN38_ATTN_LOCAL_WIDTH])


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.gate1
def test_qwen35_qwen38_slice_and_batch_relocation_invariance() -> None:
    _require_sm100()
    torch.manual_seed(7)

    pairs = ((1, 7), (8, 9), (16, 48), (128, 1024))
    for n, k in ((12352, 2048), (8192, 2048), (32, 2048), (248320, 2048)):
        w = torch.randn((n, k), dtype=torch.bfloat16, device="cuda")
        for m1, m2 in pairs:
            x1 = torch.randn((m1, k), dtype=torch.bfloat16, device="cuda")
            x2 = torch.randn((m2, k), dtype=torch.bfloat16, device="cuda")
            y1 = qwen35_bf16_linear_forward(x1, w)
            y2 = qwen35_bf16_linear_forward(x2, w)
            y_cat = qwen35_bf16_linear_forward(torch.cat([x1, x2], dim=0), w)
            assert _diff_bits(y_cat, torch.cat([y1, y2], dim=0)) == 0

        big_x = torch.randn((256, k), dtype=torch.bfloat16, device="cuda")
        big_x[:13] = float("nan")
        big_x[13 + 97 :] = float("inf")
        sub_x = big_x[13 : 13 + 97].contiguous()
        sub_y = qwen35_bf16_linear_forward(sub_x, w)
        assert _diff_bits(sub_y, _deepgemm_nk_ref(sub_x, w)) == 0
        del w
        torch.cuda.empty_cache()

    for n, k in ((3584, 2560), (24, 2560), (12288, 2560)):
        w = torch.randn((n, k), dtype=torch.bfloat16, device="cuda")
        for m1, m2 in pairs:
            x1 = torch.randn((m1, k), dtype=torch.bfloat16, device="cuda")
            x2 = torch.randn((m2, k), dtype=torch.bfloat16, device="cuda")
            y1 = qwen38_bf16_linear_forward(x1, w)
            y2 = qwen38_bf16_linear_forward(x2, w)
            y_cat = qwen38_bf16_linear_forward(torch.cat([x1, x2], dim=0), w)
            assert _diff_bits(y_cat, torch.cat([y1, y2], dim=0)) == 0

    # Strided (2560, 1536) slice relocation invariance with NaN/Inf sentinels.
    full_w = torch.randn((QWEN38_HIDDEN_SIZE, QWEN38_ATTN_TOTAL_WIDTH), dtype=torch.bfloat16, device="cuda")
    w_kview = full_w[:, 1536:3072]
    full_x = torch.randn((256, QWEN38_ATTN_TOTAL_WIDTH), dtype=torch.bfloat16, device="cuda")
    full_x[:13] = float("nan")
    full_x[13 + 64 :] = float("inf")
    x_reloc = full_x[13 : 13 + 64, 1536:3072]
    y_reloc = qwen38_bf16_linear_forward(x_reloc, w_kview)
    assert _diff_bits(y_reloc, _deepgemm_nk_ref(x_reloc, w_kview)) == 0


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.gate1
def test_qwen35_qwen38_changed_input_cudagraph_replay_and_thread_safety() -> None:
    _require_sm100()
    torch.manual_seed(99)

    for n, k in ((12352, 2048), (8192, 2048), (32, 2048), (2048, 512)):
        for m in (1, 8, 32, 128, 1024, 4096):
            x_buf = torch.randn((m, k), dtype=torch.bfloat16, device="cuda")
            w_buf = torch.randn((n, k), dtype=torch.bfloat16, device="cuda")
            _ = qwen35_bf16_linear_forward(x_buf, w_buf)
            torch.cuda.synchronize()

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                y_buf = qwen35_bf16_linear_forward(x_buf, w_buf)

            for scale in (1.0, 7.5):
                x_new = torch.randn((m, k), dtype=torch.bfloat16, device="cuda") * scale
                w_new = torch.randn((n, k), dtype=torch.bfloat16, device="cuda") * (1.0 / scale)
                x_buf.copy_(x_new)
                w_buf.copy_(w_new)
                g.replay()
                torch.cuda.synchronize()
                assert _diff_bits(y_buf, _deepgemm_nk_ref(x_new, w_new)) == 0

    # Qwen3.8 contiguous + strided (2560, 1536) CUDA Graph replay with preallocated output.
    for n, k, strided in ((3584, 2560, False), (24, 2560, False), (2560, 1536, True)):
        for m in (1, 16, 128, 1024, 4096):
            if strided:
                full_x = torch.randn((m, QWEN38_ATTN_TOTAL_WIDTH), dtype=torch.bfloat16, device="cuda")
                full_w = torch.randn((n, QWEN38_ATTN_TOTAL_WIDTH), dtype=torch.bfloat16, device="cuda")
                x_buf = full_x[:, 1536:3072]
                w_buf = full_w[:, 1536:3072]
            else:
                x_buf = torch.randn((m, k), dtype=torch.bfloat16, device="cuda")
                w_buf = torch.randn((n, k), dtype=torch.bfloat16, device="cuda")
            out_buf = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
            qwen38_bf16_linear_forward(x_buf, w_buf, output=out_buf)
            torch.cuda.synchronize()

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                qwen38_bf16_linear_forward(x_buf, w_buf, output=out_buf)

            for scale in (1.0, 5.5):
                x_new = torch.randn((m, k), dtype=torch.bfloat16, device="cuda") * scale
                w_new = torch.randn((n, k), dtype=torch.bfloat16, device="cuda") * (1.0 / scale)
                x_buf.copy_(x_new)
                w_buf.copy_(w_new)
                g.replay()
                torch.cuda.synchronize()
                assert _diff_bits(out_buf, _deepgemm_nk_ref(x_buf, w_buf)) == 0

    # Graph capture without preallocated output still raises on Qwen3.8.
    x_tmp = torch.randn((4, 2560), dtype=torch.bfloat16, device="cuda")
    w_tmp = torch.randn((640, 2560), dtype=torch.bfloat16, device="cuda")
    g_err = torch.cuda.CUDAGraph()
    with pytest.raises(RuntimeError, match="prepared before graph capture"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            with torch.cuda.graph(g_err):
                qwen38_bf16_linear_forward(x_tmp, w_tmp)

    # Worker-thread CUDA context initialization safety.
    errors: list[Exception] = []
    out_holder: list[torch.Tensor] = []

    def _worker() -> None:
        try:
            out_holder.append(qwen35_bf16_linear_forward(torch.ones((16, 2048), dtype=torch.bfloat16, device="cuda"), torch.ones((512, 2048), dtype=torch.bfloat16, device="cuda")))
            out_holder.append(qwen38_bf16_linear_forward(torch.ones((16, 2560), dtype=torch.bfloat16, device="cuda"), torch.ones((640, 2560), dtype=torch.bfloat16, device="cuda")))
        except Exception as exc:  # pragma: no cover - diagnostic capture
            errors.append(exc)

    th = threading.Thread(target=_worker)
    th.start()
    th.join()
    assert not errors, f"Worker thread failed: {errors[0]}"
    assert len(out_holder) == 2


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.gate1
def test_qwen35_scalar_gate_n1_zero_ulp_vs_fixed_bk64() -> None:
    _require_sm100()
    torch.manual_seed(2028)

    # K=2048 (Qwen3.5 shared_expert_scalar_gate) and K=2560 (Qwen3.8 MoE scalar gate)
    for k, fn in ((2048, qwen35_bf16_linear_forward), (2560, lambda x, w: _fixed_matmul(x, w, output_dtype=torch.bfloat16))):
        w = torch.randn((1, k), dtype=torch.bfloat16, device="cuda")
        for m in (1, 7, 8, 16, 64, 128, 257, 1024, 1025, 2048, 4096, 8192, 16384, 65536):
            x = torch.randn((m, k), dtype=torch.bfloat16, device="cuda")
            cand = fn(x, w)
            ref = _reference_bk64_n1(x, w)
            assert _diff_bits(cand, ref) == 0, f"N=1 K={k} M={m} mismatch vs block_k=64"

        if k == 2048:
            # Verify 64-bit row addressing at 320K tokens (327680) across SM100 N=1 GEMV.
            x_320k = torch.randn((327680, k), dtype=torch.bfloat16, device="cuda")
            cand_320k = fn(x_320k, w)
            ref_tail = _reference_bk64_n1(x_320k[-64:].contiguous(), w)
            ref_head = _reference_bk64_n1(x_320k[:64].contiguous(), w)
            assert _diff_bits(cand_320k[:64], ref_head) == 0
            assert _diff_bits(cand_320k[-64:], ref_tail) == 0
            del x_320k, cand_320k

        # Adversarial cancellation distances across K=2048 / K=2560
        rows = []
        for dist in (4, 8, 16, 32, 64, 128, 256, 512, 1024, 1536):
            if dist >= k:
                continue
            row = torch.full((k,), 1e-4, dtype=torch.bfloat16, device="cuda")
            row[0] = 65504.0
            row[dist] = -65504.0
            rows.append(row)
        x_adv = torch.stack(rows)
        w_ones = torch.ones((1, k), dtype=torch.bfloat16, device="cuda")
        assert _diff_bits(fn(x_adv, w_ones), _reference_bk64_n1(x_adv, w_ones)) == 0
        assert _diff_bits(fn(x_adv, w), _reference_bk64_n1(x_adv, w)) == 0

    # CUDA Graph replay for N=1, K=2048 across decode and prefill schedule buckets
    for m_cg in (1, 16, 4096):
        x_buf = torch.randn((m_cg, 2048), dtype=torch.bfloat16, device="cuda")
        w_buf = torch.randn((1, 2048), dtype=torch.bfloat16, device="cuda")
        _ = qwen35_bf16_linear_forward(x_buf, w_buf)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            y_buf = qwen35_bf16_linear_forward(x_buf, w_buf)
        for scale in (1.0, 9.0):
            x_new = torch.randn((m_cg, 2048), dtype=torch.bfloat16, device="cuda") * scale
            w_new = torch.randn((1, 2048), dtype=torch.bfloat16, device="cuda") * (1.0 / scale)
            x_buf.copy_(x_new)
            w_buf.copy_(w_new)
            g.replay()
            torch.cuda.synchronize()
            assert _diff_bits(y_buf, _reference_bk64_n1(x_new, w_new)) == 0
