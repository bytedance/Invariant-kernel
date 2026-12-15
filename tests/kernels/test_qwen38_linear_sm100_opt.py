# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Contract, 0-ULP parity, int64 (327680), strided-view, and CUDA Graph tests
for optimized Qwen3.8 SM100 dense/MoE-shared/N=1 linear dispatch.
"""

from __future__ import annotations

import pytest
import torch
import triton

from invariant_kernel.kernels.common.linear import sm100_core
from invariant_kernel.kernels.common.linear.fixed_matmul import _qwen35_fixed_matmul_kernel
from invariant_kernel.kernels.qwen38 import (
    linear as q38_linear,
    linear_sm100 as q38_sm100,
    moe_complete as q38_moe,
)


from _shared.numerics import diff_bits as _diff_bits
from _shared.refs import deepgemm_nk_ref as _deepgemm_nk_ref
from _shared.refs import reference_bk64_n1 as _reference_bk64_n1

def test_qwen38_opt_dispatch_tables_and_head_invariants() -> None:
    """CPU contract: core dispatch stays in sm100_core keys, custom/MoE/N=1 tables are well-formed, LM head untouched."""
    valid_core = set(sm100_core.CANDIDATE_SPEC_KEYS)
    valid_custom = set(q38_sm100._QWEN38_CUSTOM_LEAN_SPECS) | set(q38_sm100._QWEN38_CUSTOM_QUACK_SPECS)

    assert set(q38_sm100.QWEN38_SM100_DISPATCH) == set(q38_linear.QWEN38_ATTENTION_BF16_LINEAR_SHAPES)
    for nk, buckets in q38_sm100.QWEN38_SM100_DISPATCH.items():
        assert buckets[-1][0] == sm100_core._INF, nk
        for _, key in buckets:
            assert key in valid_core, (nk, key)

    for nk, ranges in q38_sm100._QWEN38_ATTN_CUSTOM_OVERRIDES.items():
        assert nk in q38_sm100.QWEN38_SM100_DISPATCH
        for lo, hi, key in ranges:
            assert 0 < lo <= hi
            assert key in valid_custom, (nk, key)

    assert set(q38_sm100.QWEN38_MOE_SHARED_SM100_DISPATCH) == {(160, 2560), (320, 2560), (2560, 160)}
    for nk, buckets in q38_sm100.QWEN38_MOE_SHARED_SM100_DISPATCH.items():
        assert buckets[-1][0] == sm100_core._INF, nk
        for _, key in buckets:
            assert key in valid_core or key in valid_custom, (nk, key)

    assert q38_moe._QWEN38_MOE_SHARED_SM100_DISPATCH is q38_sm100.QWEN38_MOE_SHARED_SM100_DISPATCH

    assert set(q38_sm100.QWEN38_N1_SM100_DISPATCH) == {(1, 2560)}
    for m in (0, 1, 8, 128, 129, 1024, 8192, 8193, 65536, 327680):
        assert q38_sm100.select_qwen38_n1_spec(m) in q38_sm100._QWEN38_N1_LEAN_SPECS
    with pytest.raises(ValueError, match="M >= 0"):
        q38_sm100.select_qwen38_n1_spec(-1)

    # Verify QWEN38_HEAD_SM100_DISPATCH (from 3542e57) is preserved unchanged.
    assert q38_sm100.QWEN38_HEAD_SM100_DISPATCH == (
        (8, "L_64x8_s12_t2"),
        (16, "L_64x16_s11_t1"),
        (32, "L_sw_128x32_c21"),
        (64, "deep_gemm"),
        (128, "Q_sw_256x128_c21_clc_wLast"),
        (256, "Q_sw_256x256_c21_clc_z4M"),
        (1024, "Q_256x256_c21_clc_z8H_s7e1_wLast"),
        (2048, "Q_sw_256x256_k64_c21_clc_z8N_s6e2"),
        (sm100_core._INF, "Q_sw_256x256_c21_clc_z16H_s6e2"),
    )
    assert q38_sm100.select_qwen38_spec(640, 2560, 32) == "L_sw_64x32_c11"

    # Verify PLE value_proj (2560, 2560) and TP4 lm_head (62080, 2560) SM100 tables and boundaries.
    assert q38_sm100.QWEN38_PLE_VALUE_SHAPE == (2560, 2560)
    assert q38_sm100.QWEN38_TP4_HEAD_SHAPE == (62080, 2560)
    for table_name, table in (
        ("ple_value", q38_sm100.QWEN38_PLE_VALUE_SM100_DISPATCH),
        ("tp4_head", q38_sm100.QWEN38_TP4_HEAD_SM100_DISPATCH),
    ):
        assert table[-1][0] == sm100_core._INF, table_name
        bounds = [m_max for m_max, _ in table]
        assert bounds == sorted(bounds) and len(set(bounds)) == len(bounds), table_name
        for m_max, key in table:
            assert key in valid_core or key in valid_custom, (table_name, key)
            assert m_max not in (1024, 8192, 16384), f"{table_name} splits on power-of-2 boundary {m_max}"

    for m in (0, 1, 8, 32, 128, 193, 512, 513, 1024, 1025, 4096, 8192, 8193, 16384, 16385, 32768, 131072, 327680):
        assert q38_sm100.select_qwen38_ple_value_spec(m) in (valid_core | valid_custom)
        assert q38_sm100.select_qwen38_tp4_head_spec(m) in (valid_core | valid_custom)
    assert q38_sm100.select_qwen38_tp4_head_spec(1025) == "Q38Q_sw_256x160_c21_clc_s7e1_wL"
    with pytest.raises(ValueError, match="M >= 0"):
        q38_sm100.select_qwen38_ple_value_spec(-1)
    with pytest.raises(ValueError, match="M >= 0"):
        q38_sm100.select_qwen38_tp4_head_spec(-1)

    # Verify vLLM 0.32 merged Qwen3.8 dispatch schedules ((4224, 2560), (12800, 2560)) and complete TP4 shape set.
    assert set(q38_sm100.QWEN38_VLLM_EXTRA_SM100_DISPATCH) == {(4224, 2560), (12800, 2560)}
    for nk, buckets in q38_sm100.QWEN38_VLLM_EXTRA_SM100_DISPATCH.items():
        assert buckets[-1][0] == sm100_core._INF, nk
        bounds = [m_max for m_max, _ in buckets]
        assert bounds == sorted(bounds) and len(set(bounds)) == len(bounds), nk
        for _, key in buckets:
            assert key in valid_core or key in valid_custom, (nk, key)

    expected_tp4_vllm_shapes = {
        (4096, 2560),
        (24, 2560),
        (4224, 2560),
        (12800, 2560),
        (62080, 2560),
    }
    assert expected_tp4_vllm_shapes <= q38_sm100.QWEN38_VLLM_SM100_SHAPES
    for n, k in q38_sm100.QWEN38_VLLM_SM100_SHAPES:
        assert n % 8 == 0 and k % 16 == 0, (n, k)
        for m in (0, 1, 16, 32, 64, 96, 128, 256, 512, 1024, 1025, 4096, 32768):
            assert q38_sm100.select_qwen38_vllm_spec(n, k, m) in (valid_core | valid_custom)
    with pytest.raises(ValueError, match="M >= 0"):
        q38_sm100.select_qwen38_vllm_spec(4224, 2560, -1)
    with pytest.raises(ValueError, match="Unsupported Qwen3.8 vLLM SM100 linear shape"):
        q38_sm100.select_qwen38_vllm_spec(123, 456, 16)


@pytest.mark.full
@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.gate1
def test_qwen38_opt_attention_and_moe_shared_zero_ulp_all_buckets() -> None:
    """Verify exact 0-ULP parity across all optimized attention, MoE-shared, strided, and M=327680 buckets."""
    torch.manual_seed(3801)
    # Cover every custom override and tuned bucket across attention shapes.
    attn_ms_by_nk = {
        (3584, 2560): (1, 128, 192, 256, 1024, 1025, 4096, 8192, 8193, 16384, 16385),
        (640, 2560): (1, 32, 128, 256, 1024, 4096),
        (4096, 2560): (1, 128, 192, 256, 1024, 4096, 8192, 16384),
        (24, 2560): (1, 128, 1024, 4096, 8192, 16384),
        (2560, 1536): (1, 128, 192, 256, 1024, 4096, 16384),
        (12288, 2560): (1, 128, 192, 256, 1024, 1025, 8192, 16384),
        (512, 2560): (1, 128, 1024, 4096, 8192),
        (10240, 2560): (1, 128, 192, 256, 1024, 4096, 8192, 65536),
        (6144, 2560): (1, 128, 192, 256, 1024, 8192),
        (48, 2560): (1, 128, 4096, 8192, 8193, 16384, 16385),
    }
    for (n, k), ms in attn_ms_by_nk.items():
        w = torch.randn((n, k), dtype=torch.bfloat16, device="cuda")
        for m in ms:
            x = torch.randn((m, k), dtype=torch.bfloat16, device="cuda")
            cand = q38_linear.qwen38_bf16_linear_forward(x, w)
            ref = _deepgemm_nk_ref(x, w)
            torch.cuda.synchronize()
            assert _diff_bits(cand, ref) == 0, f"attn 0-ULP mismatch {(n, k)} m={m}"
            del x, cand, ref
        del w
        torch.cuda.empty_cache()

    # MoE shared-expert projections across all buckets (including M=0 and strided (2560, 160)).
    moe_ms_by_nk = {
        (160, 2560): (0, 1, 8, 16, 128, 193, 1024, 2048, 4096, 8192, 16384, 32768, 65536),
        (320, 2560): (0, 1, 8, 128, 1024, 4096, 8192, 16384),
        (2560, 160): (0, 1, 8, 128, 193, 1024, 2048, 4096, 8192, 16384, 32768, 65536),
    }
    for (n, k), ms in moe_ms_by_nk.items():
        w = torch.randn((n, k), dtype=torch.bfloat16, device="cuda")
        for m in ms:
            x = torch.randn((m, k), dtype=torch.bfloat16, device="cuda")
            cand = q38_moe.qwen38_moe_linear(x, w)
            if m == 0:
                assert cand.shape == (0, n)
                continue
            ref = _deepgemm_nk_ref(x, w)
            torch.cuda.synchronize()
            assert _diff_bits(cand, ref) == 0, f"moe_shared 0-ULP mismatch {(n, k)} m={m}"
            del x, cand, ref
        del w
        torch.cuda.empty_cache()

    # Strided EP4 weight views for (2560, 160) with stride=(640, 1).
    full_down = torch.randn((2560, 640), dtype=torch.bfloat16, device="cuda")
    for ep_rank in range(4):
        w_view = full_down[:, ep_rank * 160 : (ep_rank + 1) * 160]
        assert w_view.stride() == (640, 1)
        for m in (1, 128, 1024, 4096, 8192, 16384, 32768):
            x = torch.randn((m, 160), dtype=torch.bfloat16, device="cuda")
            cand = q38_moe.qwen38_moe_linear(x, w_view)
            ref = _deepgemm_nk_ref(x, w_view)
            torch.cuda.synchronize()
            assert _diff_bits(cand, ref) == 0, f"strided (2560,160) ep={ep_rank} m={m}"
            del x, cand, ref
    del full_down
    torch.cuda.empty_cache()


@pytest.mark.full
@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.gate1
def test_qwen38_opt_n1_scalar_gate_zero_ulp_and_int64_327680() -> None:
    """Verify exact 0-ULP parity for SM100 tcgen05 N=1, K=2560 up to M=327680 + adversarial cancellations."""
    torch.manual_seed(3802)
    w = torch.randn((1, 2560), dtype=torch.bfloat16, device="cuda")
    for m in (0, 1, 7, 8, 16, 64, 128, 129, 193, 513, 1024, 1025, 2048, 4096, 8192, 8193, 16384, 65536, 327680):
        x = torch.randn((m, 2560), dtype=torch.bfloat16, device="cuda")
        out_pre = torch.empty((m, 1), dtype=torch.bfloat16, device="cuda")
        cand = q38_moe.qwen38_moe_linear(x, w)
        cand_pre = q38_moe.qwen38_moe_linear(x, w, output=out_pre)
        assert cand_pre is out_pre
        if m == 0:
            assert cand.shape == (0, 1)
            continue
        ref = _reference_bk64_n1(x, w)
        torch.cuda.synchronize()
        assert _diff_bits(cand, ref) == 0, f"N=1 K=2560 0-ULP mismatch at M={m}"
        assert _diff_bits(cand_pre, ref) == 0, f"N=1 K=2560 prealloc 0-ULP mismatch at M={m}"
        del x, cand, cand_pre, out_pre, ref

    # Adversarial cancellation distances across K=2560.
    rows = []
    for dist in (4, 8, 16, 32, 64, 128, 256, 512, 1024, 1536, 2048):
        row = torch.full((2560,), 1e-4, dtype=torch.bfloat16, device="cuda")
        row[0] = 65504.0
        row[dist] = -65504.0
        rows.append(row)
    x_adv = torch.stack(rows)
    w_ones = torch.ones((1, 2560), dtype=torch.bfloat16, device="cuda")
    assert _diff_bits(q38_moe.qwen38_moe_linear(x_adv, w_ones), _reference_bk64_n1(x_adv, w_ones)) == 0
    assert _diff_bits(q38_moe.qwen38_moe_linear(x_adv, w), _reference_bk64_n1(x_adv, w)) == 0

    # Int64 addressing check at M=327680 on (160, 2560), (2560, 160), and (512, 2560).
    for n, k, fn in (
        (160, 2560, q38_moe.qwen38_moe_linear),
        (2560, 160, q38_moe.qwen38_moe_linear),
        (512, 2560, q38_linear.qwen38_bf16_linear_forward),
    ):
        x_big = torch.randn((327680, k), dtype=torch.bfloat16, device="cuda")
        w_big = torch.randn((n, k), dtype=torch.bfloat16, device="cuda")
        cand_big = fn(x_big, w_big)
        ref_big = _deepgemm_nk_ref(x_big, w_big)
        torch.cuda.synchronize()
        assert _diff_bits(cand_big, ref_big) == 0, f"M=327680 int64 0-ULP mismatch at {(n, k)}"
        del x_big, w_big, cand_big, ref_big
        torch.cuda.empty_cache()


@pytest.mark.full
@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.gate1
def test_qwen38_opt_changed_input_cudagraph_replay() -> None:
    """Verify changed-input CUDA Graph replay stays exact 0-ULP across custom attention, MoE shared, and N=1."""
    torch.manual_seed(3803)
    cases = (
        (10240, 2560, 128, "attn"),
        (10240, 2560, 256, "attn"),
        (12288, 2560, 128, "attn"),
        (12288, 2560, 256, "attn"),
        (6144, 2560, 128, "attn"),
        (6144, 2560, 256, "attn"),
        (3584, 2560, 256, "attn"),
        (3584, 2560, 4096, "attn"),
        (2560, 1536, 192, "attn"),
        (2560, 1536, 256, "attn"),
        (48, 2560, 8192, "attn"),
        (160, 2560, 4096, "moe"),
        (160, 2560, 32768, "moe"),
        (2560, 160, 128, "moe"),
        (2560, 160, 256, "moe"),
        (2560, 160, 1024, "moe"),
        (2560, 160, 16384, "moe"),
        (1, 2560, 1, "n1"),
        (1, 2560, 128, "n1"),
        (1, 2560, 1024, "n1"),
        (1, 2560, 16384, "n1"),
    )
    for n, k, m, kind in cases:
        x_buf = torch.randn((m, k), dtype=torch.bfloat16, device="cuda")
        w_buf = torch.randn((n, k), dtype=torch.bfloat16, device="cuda")
        out_buf = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")

        def _call() -> None:
            if kind == "attn":
                q38_linear.qwen38_bf16_linear_forward(x_buf, w_buf, output=out_buf)
            else:
                q38_moe.qwen38_moe_linear(x_buf, w_buf, output=out_buf)

        _call()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            _call()
        for scale in (1.0, 6.25):
            x_new = torch.randn((m, k), dtype=torch.bfloat16, device="cuda") * scale
            w_new = torch.randn((n, k), dtype=torch.bfloat16, device="cuda") * (1.0 / scale)
            x_buf.copy_(x_new)
            w_buf.copy_(w_new)
            g.replay()
            torch.cuda.synchronize()
            ref = _reference_bk64_n1(x_new, w_new) if kind == "n1" else _deepgemm_nk_ref(x_new, w_new)
            assert _diff_bits(out_buf, ref) == 0, f"CUDA Graph 0-ULP mismatch {kind} {(n, k)} m={m}"
        del g, x_buf, w_buf, out_buf
        torch.cuda.empty_cache()


@pytest.mark.full
@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.gate1
def test_qwen38_opt_ple_value_and_tp4_head_zero_ulp_cudagraph_and_int64() -> None:
    """Verify exact 0-ULP parity, TP4 slice parity, PLE HF/vLLM wiring, int64 (320K/131K), and CUDA Graph replay."""
    from invariant_kernel.integrations.transformers.qwen3_8.ple import install_qwen38_ple_hf_forward
    from invariant_kernel.integrations.vllm.qwen3_8.ple import _ple_value_proj_vllm
    from invariant_kernel.kernels.common.training_vision import (
        matmul_kernel_persistent,
        matmul_persistent,
    )
    from invariant_kernel.kernels.qwen38.linear_configs import qwen38_linear_config

    def _run_cfg_triton(a: torch.Tensor, w: torch.Tensor, n: int, k: int) -> torch.Tensor:
        b = w.t()
        m = int(a.shape[0])
        cfg = qwen38_linear_config(m, n, k)
        c = torch.empty((m, n), device=a.device, dtype=a.dtype)
        num_sms = int(torch.cuda.get_device_properties(a.device).multi_processor_count)
        bm, bn = cfg["BLOCK_SIZE_M"], cfg["BLOCK_SIZE_N"]
        grid = (min(num_sms, ((m + bm - 1) // bm) * ((n + bn - 1) // bn)),)
        matmul_kernel_persistent[grid](
            a, b, c, None, m, n, k,
            a.stride(0), a.stride(1), b.stride(0), b.stride(1), c.stride(0), c.stride(1),
            NUM_SMS=num_sms, A_LARGE=a.numel() > 2**31, B_LARGE=b.numel() > 2**31,
            C_LARGE=c.numel() > 2**31, HAS_BIAS=False, **cfg,
        )
        return c

    torch.manual_seed(3804)
    # 1. PLE value_proj (2560, 2560): 0-ULP vs Triton BLOCK_K=256 & DeepGEMM across all buckets + 320K int64.
    w_ple = torch.randn((2560, 2560), dtype=torch.bfloat16, device="cuda")
    for m in (0, 1, 8, 32, 128, 193, 512, 513, 1024, 1025, 4096, 8192, 8193, 16384, 16385, 32768):
        x = torch.randn((m, 2560), dtype=torch.bfloat16, device="cuda")
        out = torch.empty((m, 2560), dtype=torch.bfloat16, device="cuda")
        q38_sm100.run_qwen38_ple_value_sm100_linear_into(x, w_ple, out)
        if m == 0:
            assert out.shape == (0, 2560)
            continue
        ref_cfg = _run_cfg_triton(x, w_ple, 2560, 2560)
        ref_dg = _deepgemm_nk_ref(x, w_ple)
        torch.cuda.synchronize()
        assert _diff_bits(out, ref_cfg) == 0, f"PLE (2560,2560) vs Triton BK=256 mismatch at M={m}"
        assert _diff_bits(out, ref_dg) == 0, f"PLE (2560,2560) vs DeepGEMM mismatch at M={m}"
        del x, out, ref_cfg, ref_dg

    # 320K int64 addressing check on (2560, 2560).
    x_320k = torch.randn((327680, 2560), dtype=torch.bfloat16, device="cuda")
    out_320k = torch.empty((327680, 2560), dtype=torch.bfloat16, device="cuda")
    q38_sm100.run_qwen38_ple_value_sm100_linear_into(x_320k, w_ple, out_320k)
    ref_320k = _deepgemm_nk_ref(x_320k, w_ple)
    torch.cuda.synchronize()
    assert _diff_bits(out_320k, ref_320k) == 0, "PLE (2560,2560) 320K int64 0-ULP mismatch"
    del x_320k, out_320k, ref_320k

    # HF/FSDP verl/qwen3_8/ple.py value_proj forward 0-ULP + autograd & vLLM _ple_value_proj_vllm 0-ULP.
    class _DummyNorm(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.group_size = 2560
            self.eps = 1e-6
            self.weight = torch.nn.Parameter(torch.zeros(10240, dtype=torch.bfloat16, device="cuda"))

    class Qwen4ExpTextPLELayer(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.norm_key = _DummyNorm()
            self.norm_query = _DummyNorm()
            self.norm_conv = _DummyNorm()
            self.value_proj = torch.nn.Linear(2560, 2560, bias=False, device="cuda", dtype=torch.bfloat16)

    ple_mod = Qwen4ExpTextPLELayer()
    with torch.no_grad():
        ple_mod.value_proj.weight.copy_(w_ple)
    install_qwen38_ple_hf_forward(ple_mod, strict=True)
    x_ple_3d = torch.randn((2, 513, 2560), dtype=torch.bfloat16, device="cuda", requires_grad=True)
    y_hf = ple_mod.value_proj(x_ple_3d)
    y_hf.float().sum().backward()
    assert x_ple_3d.grad is not None and torch.isfinite(x_ple_3d.grad).all()
    assert ple_mod.value_proj.weight.grad is not None and torch.isfinite(ple_mod.value_proj.weight.grad).all()
    y_vllm = _ple_value_proj_vllm(ple_mod.value_proj, x_ple_3d.detach())
    ref_3d = _run_cfg_triton(x_ple_3d.detach().reshape(-1, 2560), w_ple, 2560, 2560).view(2, 513, 2560)
    torch.cuda.synchronize()
    assert _diff_bits(y_hf.detach(), ref_3d) == 0
    assert _diff_bits(y_vllm, ref_3d) == 0
    del ple_mod, x_ple_3d, y_hf, y_vllm, ref_3d, w_ple
    torch.cuda.empty_cache()

    # 2. TP4 lm_head shard (62080, 2560): 0-ULP vs Triton BLOCK_K=128, DeepGEMM & (248320, 2560) full head.
    w_tp4 = torch.randn((62080, 2560), dtype=torch.bfloat16, device="cuda")
    for m in (0, 1, 8, 32, 128, 193, 512, 513, 1024, 1025, 4096, 8192, 8193, 16384, 16385, 32768):
        x = torch.randn((m, 2560), dtype=torch.bfloat16, device="cuda")
        out = torch.empty((m, 62080), dtype=torch.bfloat16, device="cuda")
        q38_sm100.run_qwen38_tp4_head_sm100_linear_into(x, w_tp4, out)
        if m == 0:
            assert out.shape == (0, 62080)
            continue
        ref_dg = _deepgemm_nk_ref(x, w_tp4)
        torch.cuda.synchronize()
        assert _diff_bits(out, ref_dg) == 0, f"TP4 head (62080,2560) vs DeepGEMM mismatch at M={m}"
        if m <= 4096:
            ref_mp = matmul_persistent(x, w_tp4.t(), block_k=128)
            ref_cfg = _run_cfg_triton(x, w_tp4, 62080, 2560)
            torch.cuda.synchronize()
            assert _diff_bits(out, ref_mp) == 0, f"TP4 head vs matmul_persistent(bk=128) mismatch at M={m}"
            assert _diff_bits(out, ref_cfg) == 0, f"TP4 head vs configured Triton mismatch at M={m}"
            del ref_mp, ref_cfg
        del x, out, ref_dg

    # 131K int64 check on (62080, 2560).
    x_131k = torch.randn((131072, 2560), dtype=torch.bfloat16, device="cuda")
    out_131k = torch.empty((131072, 62080), dtype=torch.bfloat16, device="cuda")
    q38_sm100.run_qwen38_tp4_head_sm100_linear_into(x_131k, w_tp4, out_131k)
    ref_head = _deepgemm_nk_ref(x_131k[:64].contiguous(), w_tp4)
    ref_tail = _deepgemm_nk_ref(x_131k[-64:].contiguous(), w_tp4)
    torch.cuda.synchronize()
    assert _diff_bits(out_131k[:64], ref_head) == 0
    assert _diff_bits(out_131k[-64:], ref_tail) == 0
    del x_131k, out_131k, ref_head, ref_tail, w_tp4
    torch.cuda.empty_cache()

    # 4-rank TP4 slice parity vs full (248320, 2560) SM100 head.
    w_full = torch.randn((248320, 2560), dtype=torch.bfloat16, device="cuda")
    x_sh = torch.randn((1025, 2560), dtype=torch.bfloat16, device="cuda")
    out_full = torch.empty((1025, 248320), dtype=torch.bfloat16, device="cuda")
    q38_sm100.run_qwen38_head_sm100_linear_into(x_sh, w_full, out_full)
    for rank in range(4):
        w_slice = w_full[rank * 62080 : (rank + 1) * 62080].contiguous()
        out_slice = torch.empty((1025, 62080), dtype=torch.bfloat16, device="cuda")
        q38_sm100.run_qwen38_tp4_head_sm100_linear_into(x_sh, w_slice, out_slice)
        torch.cuda.synchronize()
        assert _diff_bits(out_slice, out_full[:, rank * 62080 : (rank + 1) * 62080].contiguous()) == 0
    del w_full, x_sh, out_full
    torch.cuda.empty_cache()

    # 3. Changed-input CUDA Graph replay (0-ULP) across PLE value_proj & TP4 lm_head.
    for n, runner in (
        (2560, q38_sm100.run_qwen38_ple_value_sm100_linear_into),
        (62080, q38_sm100.run_qwen38_tp4_head_sm100_linear_into),
    ):
        for m in (1, 8, 128, 1024, 1025, 4096, 16384):
            x_buf = torch.randn((m, 2560), dtype=torch.bfloat16, device="cuda")
            w_buf = torch.randn((n, 2560), dtype=torch.bfloat16, device="cuda")
            out_buf = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
            runner(x_buf, w_buf, out_buf)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                runner(x_buf, w_buf, out_buf)
            for scale in (1.0, 4.5):
                x_new = torch.randn((m, 2560), dtype=torch.bfloat16, device="cuda") * scale
                w_new = torch.randn((n, 2560), dtype=torch.bfloat16, device="cuda") * (1.0 / scale)
                x_buf.copy_(x_new)
                w_buf.copy_(w_new)
                g.replay()
                torch.cuda.synchronize()
                assert _diff_bits(out_buf, _deepgemm_nk_ref(x_new, w_new)) == 0, f"CG ({n},2560) M={m}"
            del g, x_buf, w_buf, out_buf
            torch.cuda.empty_cache()


@pytest.mark.full
@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.gate1
def test_qwen38_vllm_merged_linear_zero_ulp_and_cudagraph() -> None:
    """Verify exact 0-ULP parity (vs DeepGEMM & Triton matmul_persistent) and CUDA Graph replay
    across all 5 vLLM 0.32 Qwen3.8 TP4 linear shapes routed off Triton."""
    from invariant_kernel.kernels.common.training_vision import matmul_persistent

    torch.manual_seed(3805)
    shapes = (
        (4224, 2560),
        (12800, 2560),
        (4096, 2560),
        (24, 2560),
        (62080, 2560),
    )
    for n, k in shapes:
        w = torch.randn((n, k), dtype=torch.bfloat16, device="cuda")
        for m in (0, 1, 7, 16, 32, 64, 96, 128, 256, 512, 1024, 1025, 4096):
            x = torch.randn((m, k), dtype=torch.bfloat16, device="cuda")
            out = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
            q38_sm100.run_qwen38_vllm_sm100_linear_into(x, w, out)
            if m == 0:
                assert out.shape == (0, n)
                continue
            ref_dg = _deepgemm_nk_ref(x, w)
            torch.cuda.synchronize()
            assert _diff_bits(out, ref_dg) == 0, f"vLLM SM100 vs DeepGEMM mismatch {(n, k)} M={m}"
            if m in (1, 64, 96, 1025):
                ref_triton = matmul_persistent(x, w.t(), block_k=128)
                torch.cuda.synchronize()
                assert _diff_bits(out, ref_triton) == 0, (
                    f"vLLM SM100 vs Triton matmul_persistent mismatch {(n, k)} M={m}"
                )
                del ref_triton
            del x, out, ref_dg

        # Changed-input CUDA Graph replay at decode widths M=64 and M=96.
        for m in (64, 96):
            x_buf = torch.randn((m, k), dtype=torch.bfloat16, device="cuda")
            out_buf = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
            q38_sm100.run_qwen38_vllm_sm100_linear_into(x_buf, w, out_buf)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                q38_sm100.run_qwen38_vllm_sm100_linear_into(x_buf, w, out_buf)
            for scale in (1.0, 3.25):
                x_new = torch.randn((m, k), dtype=torch.bfloat16, device="cuda") * scale
                x_buf.copy_(x_new)
                g.replay()
                torch.cuda.synchronize()
                assert _diff_bits(out_buf, _deepgemm_nk_ref(x_new, w)) == 0, (
                    f"vLLM SM100 CG mismatch {(n, k)} M={m}"
                )
            del g, x_buf, out_buf
        del w
        torch.cuda.empty_cache()
