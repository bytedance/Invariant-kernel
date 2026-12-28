# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU contract + SM100 GPU accuracy, +1 edge, int64, and timing tests for pure-FP8 dense backward."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
import triton

from invariant_kernel.kernels.common.arch import is_sm100
from invariant_kernel.kernels.common.fp8.backward import (
    fp8_quantize_col_128x1_packed,
    fp8_quantize_col_128x1_transposed_packed,
    fp8_quantize_row_and_col_t_packed,
    fp8_quantize_weight_128x128_nn,
    fp8_quantize_weight_128x128_transposed,
    fp8_transpose_weight_128x128,
    fp8_weight_scale_to_nn,
    sm100_fp8_dgrad,
    sm100_fp8_dgrad_eligible,
    sm100_fp8_linear_backward,
    sm100_fp8_swiglu_mlp_backward,
    sm100_fp8_wgrad,
    sm100_fp8_wgrad_eligible,
)
from invariant_kernel.kernels.common.fp8.linear import (
    sm100_fp8_linear_autograd,
    sm100_fp8_linear_forward,
)
from invariant_kernel.kernels.common.fp8.quant import (
    FP8_BWD_SCALE_FLOOR,
    _SCALE_FLOOR,
    _fp8_quantize_act_1x128_packed_sm100_fast,
    ceil_to_ue8m0_tensor,
    fp8_quantize_act_1x128,
    fp8_quantize_weight_128x128,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
FP8_COMMON_DIR = REPO_ROOT / "src" / "invariant_kernel" / "kernels" / "common" / "fp8"


def _require_sm100() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("SM100 CUDA required")
    device = torch.device("cuda")
    if not is_sm100(device):
        pytest.skip("SM100 CUDA required")
    return device


def _cos_and_rel_l2(actual: torch.Tensor, expected: torch.Tensor) -> tuple[float, float]:
    a = actual.float().reshape(-1)
    b = expected.float().reshape(-1)
    cos = float(F.cosine_similarity(a, b, dim=0).item())
    rel_l2 = float((a - b).norm().item() / max(b.norm().item(), 1e-12))
    return cos, rel_l2


# ---------------------------------------------------------------------------
# CPU Contract Tests (no GPU required)
# ---------------------------------------------------------------------------


def test_fp8_backward_acyclicity_and_hygiene_contracts() -> None:
    """``backward.py`` & ``linear.py`` stay acyclic, env-knob-free, inline-PTX-SSoT, and AOT-wired."""
    forbidden_imports = ("qwen35", "qwen38", "gemma4", "glm5", "integrations")
    for name in ("backward.py", "linear.py"):
        py_path = FP8_COMMON_DIR / name
        src = py_path.read_text(encoding="utf-8")
        assert "Copyright (c)" in src and "SPDX-License-Identifier: MIT" in src
        assert "os.environ" not in src and "os.getenv" not in src
        if "cute.compile(" in src:
            assert "load_or_compile_cute_aot(" in src
        tree = ast.parse(src, filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for bad in forbidden_imports:
                        assert bad not in alias.name, f"{py_path} imports forbidden {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                for bad in forbidden_imports:
                    assert bad not in mod, f"{py_path} imports forbidden {mod}"
            elif isinstance(node, ast.Attribute):
                assert node.attr not in ("environ", "getenv", "inline_asm", "inline_ptx"), (
                    f"Forbidden attribute {node.attr} in {py_path.name}"
                )


def test_sm100_fp8_linear_cute_prepare_forward_only_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """``sm100_fp8_linear_cute_prepare(..., forward_only=True)`` skips backward AOT compilation."""
    import contextlib

    import invariant_kernel.kernels.common.fp8.linear as fp8_lin

    calls: list[str] = []
    monkeypatch.setattr(fp8_lin, "_is_sm100_cached", lambda _dev: True)
    monkeypatch.setattr(torch.cuda, "device", lambda _dev: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _dev=None: None)
    monkeypatch.setattr(fp8_lin, "_get_small_m_act_quant_runner", lambda: calls.append("small_m"))
    monkeypatch.setattr(fp8_lin, "_get_sm100_act_quant_packed_runner", lambda: calls.append("act_quant"))
    monkeypatch.setattr(
        fp8_lin,
        "_get_sm100_lean_fp8_gemm_runner",
        lambda spec: calls.append(f"lean:{spec}"),
    )
    monkeypatch.setattr(
        fp8_lin,
        "sm100_fp8_backward_cute_prepare",
        lambda _dev: calls.append("backward") or {"kernels": ("k_bwd_0", "k_bwd_1")},
    )

    info_fwd = fp8_lin.sm100_fp8_linear_cute_prepare(torch.device("cuda", 0), forward_only=True)
    assert "backward" not in calls
    assert info_fwd["backward_kernels"] == ()
    assert "small_m" in calls and "act_quant" in calls

    calls.clear()
    info_full = fp8_lin.sm100_fp8_linear_cute_prepare(torch.device("cuda", 0), forward_only=False)
    assert "backward" in calls
    assert info_full["backward_kernels"] == ("k_bwd_0", "k_bwd_1")


def test_fp8_backward_cpu_quant_transpose_repack_and_fallbacks() -> None:
    """CPU reference contracts for col-quant, transposed weight quant, scale repack, and fallbacks."""
    torch.manual_seed(101)

    # Eligibility bounds
    assert sm100_fp8_dgrad_eligible(2048, 6144)
    assert sm100_fp8_dgrad_eligible(128, 64)
    assert not sm100_fp8_dgrad_eligible(64, 6144)
    assert not sm100_fp8_dgrad_eligible(2048, 32)
    assert sm100_fp8_wgrad_eligible(64, 64)
    assert sm100_fp8_wgrad_eligible(24576, 6144)
    assert not sm100_fp8_wgrad_eligible(32, 64)

    # 2D and 3D weight quant transpose parity
    for shape in ((256, 512), (3, 256, 384)):
        w = torch.randn(shape, dtype=torch.bfloat16) * 0.1
        q, s = fp8_quantize_weight_128x128(w, use_ue8m0=True, transform_for_deepgemm=False)
        qt, st = fp8_quantize_weight_128x128_transposed(w, use_ue8m0=True, transform_for_deepgemm=False)
        assert torch.equal(qt.view(torch.uint8), q.transpose(-2, -1).contiguous().view(torch.uint8))
        assert torch.equal(st, s.transpose(-2, -1).contiguous())

        qt2, st2 = fp8_transpose_weight_128x128(q, s, transform_for_deepgemm=False)
        assert torch.equal(qt2.view(torch.uint8), qt.view(torch.uint8))
        assert torch.equal(st2, st)

        s_nn = fp8_weight_scale_to_nn(s, n=shape[-2], k=shape[-1])
        expected_np = ((shape[-2] // 128) + 3) // 4
        assert s_nn.dtype is torch.int32
        assert tuple(s_nn.shape[-2:]) == (expected_np, shape[-1])

    # Column-wise 128x1 quant (M=0, 1, 17, 129, 257)
    q0, s0 = fp8_quantize_col_128x1_packed(torch.empty((0, 64), dtype=torch.bfloat16))
    assert q0.shape == (0, 64) and s0.shape == (0, 64)
    qt0, st0 = fp8_quantize_col_128x1_transposed_packed(torch.empty((0, 64), dtype=torch.bfloat16))
    assert qt0.shape == (64, 0) and st0.shape == (64, 0)

    for m in (1, 17, 129, 257):
        x = torch.randn((m, 96), dtype=torch.bfloat16) * 2.0
        q, s = fp8_quantize_col_128x1_packed(x, use_ue8m0=True)
        qt, st = fp8_quantize_col_128x1_transposed_packed(x, use_ue8m0=True)
        m_pad = ((m + 127) // 128) * 128
        assert q.shape == (m_pad, 96) and qt.shape == (96, m_pad)
        assert torch.equal(qt.view(torch.uint8), q.t().contiguous().view(torch.uint8))
        assert torch.equal(st, s.t())
        if m_pad > m:
            assert (q[m:].view(torch.uint8) == 0).all()

    # CPU linear & SwiGLU MLP backward fallback (M=0 and M=7, including dx_accum & act=None)
    w_lin = torch.randn((128, 128), dtype=torch.bfloat16) * 0.05
    dx0, dw0 = sm100_fp8_linear_backward(
        torch.empty((0, 128), dtype=torch.bfloat16),
        torch.empty((0, 128), dtype=torch.bfloat16),
        w_lin,
    )
    assert dx0 is not None and dx0.shape == (0, 128)
    assert dw0 is not None and dw0.shape == (128, 128) and (dw0 == 0).all()

    x7 = torch.randn((7, 128), dtype=torch.bfloat16)
    g7 = torch.randn((7, 128), dtype=torch.bfloat16)
    acc = torch.ones((7, 128), dtype=torch.bfloat16)
    dx7, dw7 = sm100_fp8_linear_backward(g7, x7, w_lin, dx_accum=acc.clone())
    assert dx7 is not None and dw7 is not None
    assert torch.equal(dx7, torch.addmm(acc, g7, w_lin))
    assert torch.allclose(
        dx7.float(),
        acc.float() + torch.mm(g7.float(), w_lin.float()),
        atol=2e-2,
        rtol=2e-2,
    )
    assert torch.allclose(dw7.float(), torch.mm(g7.t(), x7).float(), atol=2e-2, rtol=2e-2)

    wg = torch.randn((128, 128), dtype=torch.bfloat16) * 0.05
    wu = torch.randn((128, 128), dtype=torch.bfloat16) * 0.05
    wd = torch.randn((128, 128), dtype=torch.bfloat16) * 0.05
    gate7 = torch.randn((7, 128), dtype=torch.bfloat16)
    up7 = torch.randn((7, 128), dtype=torch.bfloat16)
    mdx, mdg, mdu, mdd = sm100_fp8_swiglu_mlp_backward(g7, x7, gate7, up7, None, wg, wu, wd)
    for t in (mdx, mdg, mdu, mdd):
        assert t is not None and torch.isfinite(t).all()


@pytest.mark.contract
def test_fp8_backward_amax_floor_1e12_and_fwd_1e4_contracts_cpu() -> None:
    """Verify backward UE8M0 quantizers use 1e-12 (0f2B8CBCCC) while Pass-1 forward stays 1e-4 (0f38D1B717)."""
    import struct

    # 1. Exact IEEE-754 float32 hex verification & PTX helper defaults/overrides.
    assert _SCALE_FLOOR == 1e-4
    assert FP8_BWD_SCALE_FLOOR == 1e-12
    assert f"0f{struct.unpack('<I', struct.pack('<f', 1e-4))[0]:08X}" == "0f38D1B717"
    assert f"0f{struct.unpack('<I', struct.pack('<f', 1e-12))[0]:08X}" == "0f2B8CBCCC"

    ptx_src = (REPO_ROOT / "src" / "invariant_kernel" / "kernels" / "common" / "cute_ptx_math.py").read_text(
        encoding="utf-8"
    )
    assert 'UE8M0_AMAX_FLOOR_FWD_HEX: str = "0f38D1B717"' in ptx_src
    assert 'UE8M0_AMAX_FLOOR_BWD_HEX: str = "0f2B8CBCCC"' in ptx_src

    # 2. Backward-only files must have zero remaining 1e-4 / _SCALE_FLOOR floors; forward quant.py stays at 1e-4.
    for bwd_name in ("backward.py", "moe_backward.py"):
        bwd_path = FP8_COMMON_DIR / bwd_name
        bwd_src = bwd_path.read_text(encoding="utf-8")
        assert "1e-4" not in bwd_src, f"Unexpected 1e-4 literal in {bwd_name}"
        bwd_tree = ast.parse(bwd_src, filename=str(bwd_path))
        for node in ast.walk(bwd_tree):
            if isinstance(node, ast.Name):
                assert node.id != "_SCALE_FLOOR", f"Unexpected _SCALE_FLOOR ref in {bwd_name}"
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    assert alias.name != "_SCALE_FLOOR", f"Unexpected _SCALE_FLOOR import in {bwd_name}"
            elif isinstance(node, ast.Constant) and isinstance(node.value, float):
                assert node.value != 1e-4, f"Unexpected 1e-4 float constant in {bwd_name}"
    quant_src = (FP8_COMMON_DIR / "quant.py").read_text(encoding="utf-8")
    assert "_SCALE_FLOOR: float = 1e-4" in quant_src

    # 3. CPU quantizer behavior on RL-scale tiny gradients (|dy| ~ 1e-8 and 1e-9):
    #    - Forward default (1e-4) keeps Pass-1 2^-22 scale byte (105).
    #    - Backward quantizers (1e-12) produce accurate non-zero values (cos >= 0.99).
    torch.manual_seed(404)
    for mag in (1e-8, 1e-9):
        dy_tiny = (torch.randn((128, 256), dtype=torch.float32) * mag).to(torch.bfloat16)

        q_fwd, s_fwd = fp8_quantize_act_1x128(dy_tiny, use_ue8m0=True, pack_ue8m0=True)
        # Every block's packed byte must equal 105 (ceil_po2(1e-4 / 448) = 2^-22).
        assert torch.equal(s_fwd & 0xFF, torch.full_like(s_fwd, 105))
        if mag == 1e-9:
            # At 1e-9 under 1e-4 floor, |dy| / 2^-22 ~ 0.004 < E4M3 min subnormal -> flushed near zero!
            assert (q_fwd.float().abs().max().item() * (2.0 ** -22)) <= 1e-8

        q_bwd_r, s_bwd_r = fp8_quantize_act_1x128(
            dy_tiny, use_ue8m0=True, pack_ue8m0=True, amax_floor=FP8_BWD_SCALE_FLOOR
        )
        # Unpack 1x128 scales and verify accurate non-zero reconstruction.
        exp_r = torch.stack([(s_bwd_r >> (8 * i)) & 0xFF for i in range(4)], dim=-1).reshape(128, -1)[:, :2]
        assert (exp_r < 105).all(), f"Expected backward UE8M0 exp < 105 at mag={mag}, got {exp_r}"
        sc_r = (exp_r.to(torch.int32) << 23).view(torch.float32)
        deq_r = q_bwd_r.float().view(128, 2, 128) * sc_r.unsqueeze(-1)
        cos_r = float(
            F.cosine_similarity(
                deq_r.double().reshape(-1), dy_tiny.double().reshape(-1), dim=0, eps=1e-30
            ).item()
        )
        assert deq_r.abs().max().item() > 0.0 and cos_r >= 0.995, f"row bwd tiny mag={mag}: cos={cos_r}"

        q_col, s_col = fp8_quantize_col_128x1_packed(dy_tiny, use_ue8m0=True)
        exp_c = (s_col & 0xFF).to(torch.int32)
        assert (exp_c < 105).all()
        sc_c = (exp_c << 23).view(torch.float32)
        deq_c = q_col.float() * sc_c
        cos_c = float(
            F.cosine_similarity(
                deq_c.double().reshape(-1), dy_tiny.double().reshape(-1), dim=0, eps=1e-30
            ).item()
        )
        assert deq_c.abs().max().item() > 0.0 and cos_c >= 0.995, f"col bwd tiny mag={mag}: cos={cos_c}"


# ---------------------------------------------------------------------------
# SM100 GPU Verification Tests
# ---------------------------------------------------------------------------


@pytest.mark.gpu
def test_sm100_fp8_backward_quantizers_and_weight_transpose_bit_exact() -> None:
    """Bit-exact SM100 GPU checks for col-quant, dual-quant, weight NN/T quant, and uint8 transpose."""
    device = _require_sm100()
    torch.manual_seed(202)

    # 1. Column quant (transposed & non-transposed) + DualRowColT across +1 edge shapes
    for m, c in ((1, 128), (17, 256), (129, 384), (513, 640), (1025, 2048)):
        x = torch.randn((m, c), device=device, dtype=torch.bfloat16) * 2.0
        m_pad = ((m + 127) // 128) * 128
        m_blks = m_pad // 128
        s_cols = (m_blks + 3) // 4

        qt, st = fp8_quantize_col_128x1_transposed_packed(x, use_ue8m0=True)
        q, s = fp8_quantize_col_128x1_packed(x, use_ue8m0=True)
        qr_d, sr_d, qt_d, st_d = fp8_quantize_row_and_col_t_packed(x)

        # Reference in FP32
        x_pad = torch.zeros((m_pad, c), device=device, dtype=torch.float32)
        x_pad[:m] = x.float()
        xb = x_pad.view(m_blks, 128, c)
        sc = ceil_to_ue8m0_tensor(xb.abs().amax(dim=1).clamp(min=1e-12) / 448.0)
        q_ref = (xb / sc[:, None, :]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(m_pad, c)
        exp = (sc.view(torch.int32) >> 23) & 0xFF
        pad_b = s_cols * 4 - m_blks
        if pad_b:
            exp = F.pad(exp, (0, 0, 0, pad_b), value=0)
        exp4 = exp.view(s_cols, 4, c)
        s_ref = (exp4[:, 0] | (exp4[:, 1] << 8) | (exp4[:, 2] << 16) | (exp4[:, 3] << 24)).to(torch.int32)

        assert torch.equal(q.view(torch.uint8), q_ref.view(torch.uint8)), f"col_nt mismatch ({m},{c})"
        assert torch.equal(s, s_ref), f"col_nt scale mismatch ({m},{c})"
        assert torch.equal(qt.view(torch.uint8), q_ref.t().contiguous().view(torch.uint8)), f"col_t mismatch ({m},{c})"
        assert torch.equal(st, s_ref.t()), f"col_t scale mismatch ({m},{c})"
        assert torch.equal(qt_d.view(torch.uint8), qt.view(torch.uint8)), f"dual qt mismatch ({m},{c})"
        assert torch.equal(st_d, st), f"dual st mismatch ({m},{c})"

        qr_ref, sr_ref = _fp8_quantize_act_1x128_packed_sm100_fast(x, amax_floor=FP8_BWD_SCALE_FLOOR)
        assert torch.equal(qr_d.view(torch.uint8), qr_ref.view(torch.uint8)), f"dual qr mismatch ({m},{c})"
        assert torch.equal(sr_d, sr_ref), f"dual sr mismatch ({m},{c})"

    # Triton fallback path (FP32 input & non-8-aligned C)
    x_f32 = torch.randn((129, 70), device=device, dtype=torch.float32) * 1.5
    qt_f32, st_f32 = fp8_quantize_col_128x1_transposed_packed(x_f32)
    q_f32, s_f32 = fp8_quantize_col_128x1_packed(x_f32)
    assert torch.equal(qt_f32.view(torch.uint8), q_f32.t().contiguous().view(torch.uint8))
    assert torch.equal(st_f32, s_f32.t())

    # 2. Weight 128x128 transposed quant, NN quant, and byte-exact uint8 transpose (2D & 3D, BF16 & FP32)
    for shape in ((256, 640), (384, 512), (4, 256, 384)):
        for dtype in (torch.bfloat16, torch.float32):
            w = torch.randn(shape, device=device, dtype=dtype) * 0.05
            q_fwd, s_f32_ref = fp8_quantize_weight_128x128(
                w, use_ue8m0=True, round_bf16=True, transform_for_deepgemm=False
            )
            _, s_i32_fwd = fp8_quantize_weight_128x128(
                w, use_ue8m0=True, round_bf16=True, transform_for_deepgemm=True
            )
            q_nn, s_nn = fp8_quantize_weight_128x128_nn(w, use_ue8m0=True, round_bf16=True)
            assert torch.equal(q_nn.view(torch.uint8), q_fwd.view(torch.uint8))
            assert torch.equal(s_nn, fp8_weight_scale_to_nn(s_f32_ref, n=shape[-2], k=shape[-1]))
            assert torch.equal(s_nn, fp8_weight_scale_to_nn(s_i32_fwd, n=shape[-2], k=shape[-1]))

            qt, st = fp8_quantize_weight_128x128_transposed(
                w, use_ue8m0=True, round_bf16=True, transform_for_deepgemm=True
            )
            assert torch.equal(qt.view(torch.uint8), q_fwd.transpose(-2, -1).contiguous().view(torch.uint8))
            assert torch.equal(st, s_nn.transpose(-2, -1))

            # Byte-exact zero-dequant transpose from both FP32 and packed INT32 scales
            qt_tr1, st_tr1 = fp8_transpose_weight_128x128(q_fwd, s_f32_ref, transform_for_deepgemm=True)
            qt_tr2, st_tr2 = fp8_transpose_weight_128x128(q_fwd, s_i32_fwd, transform_for_deepgemm=True)
            assert torch.equal(qt_tr1.view(torch.uint8), qt.view(torch.uint8))
            assert torch.equal(qt_tr2.view(torch.uint8), qt.view(torch.uint8))
            assert torch.equal(st_tr1, st)
            assert torch.equal(st_tr2, st)


@pytest.mark.gpu
def test_sm100_fp8_linear_backward_accuracy_c_accum_and_0ulp_fwd() -> None:
    """Verify 0-ULP fwd preservation, GLM-5.3 + edge accuracy, c= accum, carriers, and autograd."""
    device = _require_sm100()
    torch.manual_seed(303)

    # 1. Exact 0-ULP forward unchanged: fp8_backward=True vs fp8_backward=False vs direct forward
    w_0ulp = (torch.randn((2048, 6144), device=device, dtype=torch.bfloat16) * 0.02).requires_grad_(True)
    wq_0ulp, ws_0ulp = fp8_quantize_weight_128x128(w_0ulp.detach(), use_ue8m0=True, round_bf16=True)
    for m in (1, 17, 129, 513, 1025):
        x = (torch.randn((m, 6144), device=device, dtype=torch.bfloat16) * 0.5).requires_grad_(True)
        y_ref = sm100_fp8_linear_forward(x.detach(), wq_0ulp, ws_0ulp, use_ue8m0=True)
        y_bf16_bwd = sm100_fp8_linear_autograd(x, w_0ulp, use_ue8m0=True, fp8_backward=False)
        y_fp8_bwd = sm100_fp8_linear_autograd(x, w_0ulp, use_ue8m0=True, fp8_backward=True)
        assert torch.equal(y_bf16_bwd.view(torch.uint16), y_ref.view(torch.uint16)), f"0-ULP drift M={m}"
        assert torch.equal(y_fp8_bwd.view(torch.uint16), y_ref.view(torch.uint16)), f"0-ULP drift M={m}"

    # 2. Gradient fidelity on GLM-5.3 shapes + +1 edge shapes (force_fp8=True)
    shapes = (
        (1, 2048, 256),
        (17, 2048, 512),
        (129, 6144, 2048),
        (1025, 2048, 6144),
        (32768, 6144, 2048),
        (32768, 2048, 16384),
    )
    for m, k, n in shapes:
        dy = torch.randn((m, n), device=device, dtype=torch.bfloat16) * 0.5
        x = torch.randn((m, k), device=device, dtype=torch.bfloat16) * 0.5
        w = torch.randn((n, k), device=device, dtype=torch.bfloat16) * 0.02
        dx, dw = sm100_fp8_linear_backward(dy, x, w, force_fp8=True)
        assert dx is not None and dw is not None
        dx_ref = dy.float() @ w.float()
        dw_ref = dy.float().t() @ x.float()
        dx_cos, dx_rel = _cos_and_rel_l2(dx, dx_ref)
        dw_cos, dw_rel = _cos_and_rel_l2(dw, dw_ref)
        assert dx_cos >= 0.998 and dx_rel <= 0.05, f"dx ({m},{k},{n}): cos={dx_cos:.6f} rel={dx_rel:.5f}"
        assert dw_cos >= 0.998 and dw_rel <= 0.05, f"dw ({m},{k},{n}): cos={dw_cos:.6f} rel={dw_rel:.5f}"
        del dy, x, w, dx, dw, dx_ref, dw_ref

    # 3. Native c= accumulation (BF16 & FP32), FP32 master weights, duck-typed carriers, shared prequant_x_t
    m, k, n = 1025, 2048, 1024
    dy = torch.randn((m, n), device=device, dtype=torch.bfloat16) * 0.5
    x = torch.randn((m, k), device=device, dtype=torch.bfloat16) * 0.5
    w_bf16 = torch.randn((n, k), device=device, dtype=torch.bfloat16) * 0.02
    w_f32 = w_bf16.float()

    dx_ref = dy.float() @ w_bf16.float()
    dw_ref = dy.float().t() @ x.float()

    for acc_dtype in (torch.bfloat16, torch.float32):
        dx_init = torch.randn((m, k), device=device, dtype=acc_dtype) * 0.3
        dw_init = torch.randn((n, k), device=device, dtype=acc_dtype) * 0.3
        dx_acc = dx_init.clone()
        dw_acc = dw_init.clone()
        dx_out, dw_out = sm100_fp8_linear_backward(
            dy, x, w_bf16, dx_accum=dx_acc, dw_accum=dw_acc, force_fp8=True
        )
        assert dx_out is dx_acc and dw_out is dw_acc
        dx_cos, dx_rel = _cos_and_rel_l2(dx_acc, dx_init.float() + dx_ref)
        dw_cos, dw_rel = _cos_and_rel_l2(dw_acc, dw_init.float() + dw_ref)
        assert dx_cos >= 0.998 and dx_rel <= 0.05, f"c= dx {acc_dtype}: cos={dx_cos:.6f} rel={dx_rel:.5f}"
        assert dw_cos >= 0.998 and dw_rel <= 0.05, f"c= dw {acc_dtype}: cos={dw_cos:.6f} rel={dw_rel:.5f}"

    # FP32 master weight returns native FP32 dw directly from DeepGEMM epilogue
    dx_f32w, dw_f32w = sm100_fp8_linear_backward(dy, x, w_f32, force_fp8=True)
    assert dw_f32w is not None and dw_f32w.dtype is torch.float32
    dw_cos, dw_rel = _cos_and_rel_l2(dw_f32w, dw_ref)
    assert dw_cos >= 0.998 and dw_rel <= 0.05

    # Duck-typed Glm5Fp8Weight / FP8ExpertWeight carriers (.scale FP32 & .scale_packed INT32) + tuple
    wq, ws_f32 = fp8_quantize_weight_128x128(w_bf16, use_ue8m0=True, transform_for_deepgemm=False)
    _, ws_i32 = fp8_quantize_weight_128x128(w_bf16, use_ue8m0=True, transform_for_deepgemm=True)

    class _LazyScaleCarrier:
        """Simulates Glm5Fp8Weight: accessing .scale triggers lazy FP32 unpack and must be avoided."""

        def __init__(self, qdata: torch.Tensor, scale_packed: torch.Tensor):
            self.qdata = qdata
            self.scale_packed = scale_packed
            self.scale_req = scale_packed
            self.dtype = torch.bfloat16
            self.lazy_scale_accessed = False

        @property
        def scale(self) -> torch.Tensor:
            self.lazy_scale_accessed = True
            return ws_f32

    lazy_carrier = _LazyScaleCarrier(wq, ws_i32)
    for carrier in (
        SimpleNamespace(qdata=wq, scale=ws_f32, dtype=torch.bfloat16),
        SimpleNamespace(qdata=wq, scale_packed=ws_i32, dtype=torch.bfloat16),
        lazy_carrier,
        (wq, ws_f32),
    ):
        dx_c = sm100_fp8_dgrad(dy, carrier, force_fp8=True)
        c_cos, c_rel = _cos_and_rel_l2(dx_c, dx_ref)
        assert c_cos >= 0.998 and c_rel <= 0.05
    assert not lazy_carrier.lazy_scale_accessed, "dgrad must use .scale_packed directly without lazy .scale unpack"

    # Shared prequant_x_t across two wgrads (modeling _Glm5QKvAProjFn)
    x_tq, x_ts = fp8_quantize_col_128x1_transposed_packed(x)
    dw_preq = sm100_fp8_wgrad(dy, x, prequant_x_t=(x_tq, x_ts), force_fp8=True)
    p_cos, p_rel = _cos_and_rel_l2(dw_preq, dw_ref)
    assert p_cos >= 0.998 and p_rel <= 0.05

    # End-to-end autograd (3D tensor, needs masks, large shape engaging pure-FP8 path automatically)
    x_auto = (torch.randn((2, 1024, 6144), device=device, dtype=torch.bfloat16) * 0.5).requires_grad_(True)
    w_auto = (torch.randn((6144, 6144), device=device, dtype=torch.bfloat16) * 0.02).requires_grad_(True)
    # 2048 * 6144 * 6144 = 77.3B MACs >= 64B -> engages pure-FP8 backward automatically!
    out_auto = sm100_fp8_linear_autograd(x_auto, w_auto, use_ue8m0=True, fp8_backward=True)
    dy_auto = torch.randn_like(out_auto) * 0.5
    out_auto.backward(dy_auto)
    assert x_auto.grad is not None and w_auto.grad is not None
    dx_a_cos, dx_a_rel = _cos_and_rel_l2(x_auto.grad, dy_auto.reshape(-1, 6144).float() @ w_auto.detach().float())
    dw_a_cos, dw_a_rel = _cos_and_rel_l2(w_auto.grad, dy_auto.reshape(-1, 6144).float().t() @ x_auto.detach().reshape(-1, 6144).float())
    assert dx_a_cos >= 0.998 and dx_a_rel <= 0.05
    assert dw_a_cos >= 0.998 and dw_a_rel <= 0.05


@pytest.mark.gpu
def test_sm100_fp8_swiglu_mlp_backward_accuracy_needs_and_accum() -> None:
    """Verify fused pure-FP8 SwiGLU MLP backward across +1 edges, all needs masks, c= accum, and act=None."""
    device = _require_sm100()
    torch.manual_seed(404)

    # 1. Edge +1 shapes (M=0, 1, 17, 129, 1025) and GLM-5.3 shared-expert width (H=6144, I=2048)
    for m, h, i in ((0, 512, 256), (1, 512, 256), (17, 512, 256), (129, 1024, 512), (1025, 6144, 2048)):
        dy = torch.randn((m, h), device=device, dtype=torch.bfloat16) * 0.5
        x = torch.randn((m, h), device=device, dtype=torch.bfloat16) * 0.5
        gate = torch.randn((m, i), device=device, dtype=torch.bfloat16) * 0.5
        up = torch.randn((m, i), device=device, dtype=torch.bfloat16) * 0.5
        act = (F.silu(gate.float()) * up.float()).to(torch.bfloat16)
        wg = torch.randn((i, h), device=device, dtype=torch.bfloat16) * 0.02
        wu = torch.randn((i, h), device=device, dtype=torch.bfloat16) * 0.02
        wd = torch.randn((h, i), device=device, dtype=torch.bfloat16) * 0.02

        dx, dwg, dwu, dwd = sm100_fp8_swiglu_mlp_backward(
            dy, x, gate, up, act, wg, wu, wd, force_fp8=True
        )
        if m == 0:
            assert dx is not None and dx.shape == (0, h)
            for t, shp in ((dwg, (i, h)), (dwu, (i, h)), (dwd, (h, i))):
                assert t is not None and t.shape == shp and (t == 0).all()
            continue

        # Exact FP32 reference
        d_act_ref = dy.float() @ wd.float()
        sig = torch.sigmoid(gate.float())
        silu_g = gate.float() * sig
        dg_ref = d_act_ref * up.float() * sig * (1.0 + gate.float() * (1.0 - sig))
        du_ref = d_act_ref * silu_g
        dx_ref = dg_ref @ wg.float() + du_ref @ wu.float()
        dwg_ref = dg_ref.t() @ x.float()
        dwu_ref = du_ref.t() @ x.float()
        dwd_ref = dy.float().t() @ (silu_g * up.float())

        # Single-hop dw_down hits 1-GEMM floor (~0.0377 <= 0.05); 2-hop dx/dwg/dwu traverse
        # two chained FP8 E4M3 GEMMs (exact theoretical floor 2*sigma_E4M3 = 0.0532, cos >= 0.9985).
        dd_cos, dd_rel = _cos_and_rel_l2(dwd, dwd_ref)
        assert dd_cos >= 0.998 and dd_rel <= 0.05, f"M={m} dwd: cos={dd_cos:.6f} rel={dd_rel:.5f}"
        for nm, got, ref in (("dx", dx, dx_ref), ("dwg", dwg, dwg_ref), ("dwu", dwu, dwu_ref)):
            cos, rel = _cos_and_rel_l2(got, ref)
            assert cos >= 0.998 and rel <= 0.058, f"M={m} {nm}: cos={cos:.6f} rel={rel:.5f}"

    # 2. All 15 non-empty needs masks + zero input mutation check + act=None + dx_accum + FP32 weights
    m, h, i = 513, 1024, 512
    dy = torch.randn((m, h), device=device, dtype=torch.bfloat16) * 0.5
    x = torch.randn((m, h), device=device, dtype=torch.bfloat16) * 0.5
    gate = torch.randn((m, i), device=device, dtype=torch.bfloat16) * 0.5
    up = torch.randn((m, i), device=device, dtype=torch.bfloat16) * 0.5
    gate_orig = gate.clone()
    up_orig = up.clone()
    wg_f32 = torch.randn((i, h), device=device, dtype=torch.float32) * 0.02
    wu_f32 = torch.randn((i, h), device=device, dtype=torch.float32) * 0.02
    wd_f32 = torch.randn((h, i), device=device, dtype=torch.float32) * 0.02

    d_act_r = dy.float() @ wd_f32
    sig = torch.sigmoid(gate.float())
    silu_g = gate.float() * sig
    dg_r = d_act_r * up.float() * sig * (1.0 + gate.float() * (1.0 - sig))
    du_r = d_act_r * silu_g
    refs = (dg_r @ wg_f32 + du_r @ wu_f32, dg_r.t() @ x.float(), du_r.t() @ x.float(), dy.float().t() @ (silu_g * up.float()))

    for mask_bits in range(1, 16):
        needs = (bool(mask_bits & 1), bool(mask_bits & 2), bool(mask_bits & 4), bool(mask_bits & 8))
        outs = sm100_fp8_swiglu_mlp_backward(
            dy, x, gate, up, None, wg_f32, wu_f32, wd_f32, needs=needs, force_fp8=True
        )
        assert torch.equal(gate.view(torch.uint16), gate_orig.view(torch.uint16)), f"gate mutated needs={needs}"
        assert torch.equal(up.view(torch.uint16), up_orig.view(torch.uint16)), f"up mutated needs={needs}"
        for idx, (need, got, ref) in enumerate(zip(needs, outs, refs, strict=True)):
            if need:
                assert got is not None and torch.isfinite(got).all()
                if idx > 0:
                    assert got.dtype is torch.float32
                cos, _ = _cos_and_rel_l2(got, ref)
                assert cos >= 0.998, f"needs={needs} idx={idx} cos={cos:.6f}"
            else:
                assert got is None

    # dx_accum in-place check (both BF16 and FP32)
    for dt in (torch.bfloat16, torch.float32):
        init = torch.randn((m, h), device=device, dtype=dt) * 0.3
        acc = init.clone()
        dx_out, _, _, _ = sm100_fp8_swiglu_mlp_backward(
            dy, x, gate, up, None, wg_f32, wu_f32, wd_f32, needs=(True, False, False, False), dx_accum=acc, force_fp8=True
        )
        assert dx_out is acc
        cos, rel = _cos_and_rel_l2(acc, init.float() + refs[0])
        assert cos >= 0.998 and rel <= 0.058


@pytest.mark.gpu
def test_sm100_fp8_backward_int64_over_2e31_elements() -> None:
    """Verify int64 addressing for M=131073, C=16384 (> 2^31 elements = 4.00 GiB BF16)."""
    device = _require_sm100()
    free_bytes, _ = torch.cuda.mem_get_info(device)
    if free_bytes < 16 * 1024**3:
        pytest.skip("Requires >= 16 GiB free GPU memory for >2^31 element int64 test")

    m, c = 131073, 16384
    assert m * c > 2**31
    x = torch.zeros((m, c), device=device, dtype=torch.bfloat16)
    x[0, :128] = 1.5
    x[65536, -128:] = -2.25
    x[m - 1, -128:] = 3.5

    qt, st = fp8_quantize_col_128x1_transposed_packed(x)
    m_blk_last = (m - 1) // 128
    word = int(st[c - 1, m_blk_last // 4].item())
    exp = (word >> ((m_blk_last & 3) * 8)) & 0xFF
    sf = float(torch.tensor([exp << 23], dtype=torch.int32).view(torch.float32).item())
    assert abs(float(qt[c - 1, m - 1].float().item()) * sf - 3.5) < 0.2
    assert float(qt[c - 1, m].float().item()) == 0.0
    del qt, st

    q, s = fp8_quantize_col_128x1_packed(x)
    word2 = int(s[m_blk_last // 4, c - 1].item())
    exp2 = (word2 >> ((m_blk_last & 3) * 8)) & 0xFF
    sf2 = float(torch.tensor([exp2 << 23], dtype=torch.int32).view(torch.float32).item())
    assert abs(float(q[m - 1, c - 1].float().item()) * sf2 - 3.5) < 0.2
    assert float(q[m, c - 1].float().item()) == 0.0
    del q, s

    qr, sr, qt2, _ = fp8_quantize_row_and_col_t_packed(x)
    c_blk_last = (c - 1) // 128
    word_r = int(sr[m - 1, c_blk_last // 4].item())
    exp_r = (word_r >> ((c_blk_last & 3) * 8)) & 0xFF
    sf_r = float(torch.tensor([exp_r << 23], dtype=torch.int32).view(torch.float32).item())
    assert abs(float(qr[m - 1, c - 1].float().item()) * sf_r - 3.5) < 0.2
    assert float(qt2[c - 1, m].float().item()) == 0.0
    del x, qr, sr, qt2


@pytest.mark.gpu
def test_sm100_fp8_backward_beats_bf16_on_glm5_shapes() -> None:
    """Cold-L2 ABBA timing guard: pure-FP8 dense & SwiGLU MLP backward beat BF16 on GLM-5.3 shapes."""
    from invariant_kernel.kernels.common.moe.shared_expert_vjp import _shared_silu_mul_bwd_kernel

    device = _require_sm100()
    l2_flush = torch.empty((256 * 1024 * 1024 // 4,), dtype=torch.int32, device=device)

    def abba_median_ms(fn_a, fn_b, warmup=2, iters=6):
        for _ in range(warmup):
            fn_a()
            fn_b()
        torch.cuda.synchronize()
        ta, tb = [], []
        for _ in range(iters):
            l2_flush.zero_()
            sa, ea = torch.cuda.Event(True), torch.cuda.Event(True)
            sa.record(); fn_a(); ea.record(); torch.cuda.synchronize()
            ta.append(sa.elapsed_time(ea))
            l2_flush.zero_()
            sb, eb = torch.cuda.Event(True), torch.cuda.Event(True)
            sb.record(); fn_b(); eb.record(); torch.cuda.synchronize()
            tb.append(sb.elapsed_time(eb))
        ta.sort()
        tb.sort()
        return ta[len(ta) // 2], tb[len(tb) // 2]

    # 1. GLM-5.3 dense linear (32768, 16384, 6144)
    m, k, n = 32768, 16384, 6144
    dy = torch.randn((m, n), device=device, dtype=torch.bfloat16) * 0.5
    x = torch.randn((m, k), device=device, dtype=torch.bfloat16) * 0.5
    w = torch.randn((n, k), device=device, dtype=torch.bfloat16) * 0.02
    t_bf, t_fp8 = abba_median_ms(
        lambda: (torch.mm(dy, w), torch.mm(dy.t(), x)),
        lambda: sm100_fp8_linear_backward(dy, x, w),
    )
    assert t_bf / t_fp8 >= 1.45, f"Dense linear (32K,16K,6K) speedup {t_bf/t_fp8:.2f}x < 1.45x ({t_bf:.2f} vs {t_fp8:.2f}ms)"
    del dy, x, w

    # 2. GLM-5.3 Dense SwiGLU MLP (32768, 6144, 12288)
    m, h, i = 32768, 6144, 12288
    dy = torch.randn((m, h), device=device, dtype=torch.bfloat16) * 0.5
    x = torch.randn((m, h), device=device, dtype=torch.bfloat16) * 0.5
    gate = torch.randn((m, i), device=device, dtype=torch.bfloat16) * 0.5
    up = torch.randn((m, i), device=device, dtype=torch.bfloat16) * 0.5
    act = (F.silu(gate.float()) * up.float()).to(torch.bfloat16)
    wg = torch.randn((i, h), device=device, dtype=torch.bfloat16) * 0.02
    wu = torch.randn((i, h), device=device, dtype=torch.bfloat16) * 0.02
    wd = torch.randn((h, i), device=device, dtype=torch.bfloat16) * 0.02

    def bf16_mlp():
        dw_d = torch.mm(dy.t(), act)
        d_act = torch.mm(dy, wd)
        dg = torch.empty_like(gate)
        du = torch.empty_like(up)
        n_e = gate.numel()
        _shared_silu_mul_bwd_kernel[(triton.cdiv(n_e, 2048),)](
            gate, up, d_act, dg, du, n_e, BLOCK=2048, num_warps=8
        )
        del d_act
        dw_g = torch.mm(dg.t(), x)
        dw_u = torch.mm(du.t(), x)
        dx = torch.mm(dg, wg)
        torch.addmm(dx, du, wu, out=dx)
        return dx, dw_g, dw_u, dw_d

    t_bf_m, t_fp8_m = abba_median_ms(
        bf16_mlp,
        lambda: sm100_fp8_swiglu_mlp_backward(dy, x, gate, up, act, wg, wu, wd),
    )
    assert t_bf_m / t_fp8_m >= 1.45, (
        f"Dense SwiGLU MLP (32K,6K,12K) speedup {t_bf_m/t_fp8_m:.2f}x < 1.45x ({t_bf_m:.2f} vs {t_fp8_m:.2f}ms)"
    )
    del dy, x, gate, up, act, wg, wu, wd, l2_flush


@pytest.mark.gpu
def test_sm100_fp8_backward_tiny_rl_gradients_1e12_and_fwd_1e4_0ulp() -> None:
    """Anti-regression: tiny RL gradients (1e-8/1e-9) stay accurate (cos>=0.99) while Pass-1 fwd stays 1e-4 0-ULP."""
    device = _require_sm100()
    torch.manual_seed(606)

    m, h, inter = 513, 512, 512
    x = torch.randn((m, h), device=device, dtype=torch.bfloat16) * 0.5
    w = torch.randn((inter, h), device=device, dtype=torch.bfloat16) * 0.05
    wg = torch.randn((inter, h), device=device, dtype=torch.bfloat16) * 0.05
    wu = torch.randn((inter, h), device=device, dtype=torch.bfloat16) * 0.05
    wd = torch.randn((h, inter), device=device, dtype=torch.bfloat16) * 0.05
    gate = torch.randn((m, inter), device=device, dtype=torch.bfloat16) * 0.5
    up = torch.randn((m, inter), device=device, dtype=torch.bfloat16) * 0.5
    act = (F.silu(gate.float()) * up.float()).to(torch.bfloat16)

    def _cos_tiny(a: torch.Tensor, b: torch.Tensor) -> float:
        return float(
            F.cosine_similarity(a.double().reshape(-1), b.double().reshape(-1), dim=0, eps=1e-30).item()
        )

    for mag in (1e-8, 1e-9):
        dy = (torch.randn((m, inter), device=device, dtype=torch.float32) * mag).to(torch.bfloat16)

        # 1. Dense linear dgrad + wgrad (CuTe + DeepGEMM pure-FP8 path).
        dx, dw = sm100_fp8_linear_backward(dy, x, w, force_fp8=True)
        assert dx is not None and dw is not None
        assert torch.isfinite(dx).all() and torch.isfinite(dw).all()
        assert dx.abs().max().item() > 0.0 and dw.abs().max().item() > 0.0
        dx_ref = dy.float() @ w.float()
        dw_ref = dy.float().t() @ x.float()
        dx_cos = _cos_tiny(dx, dx_ref)
        dw_cos = _cos_tiny(dw, dw_ref)
        assert dx_cos >= 0.99, f"dense tiny mag={mag} dx cos={dx_cos:.6f}"
        assert dw_cos >= 0.99, f"dense tiny mag={mag} dw cos={dw_cos:.6f}"

        # 2. Fused SwiGLU MLP backward (d_act + fused dSwiGLU + dgate/dup row/col quant + wgrad/dgrad).
        dy_mlp = (torch.randn((m, h), device=device, dtype=torch.float32) * mag).to(torch.bfloat16)
        mdx, mdg, mdu, mdd = sm100_fp8_swiglu_mlp_backward(
            dy_mlp, x, gate, up, act, wg, wu, wd, force_fp8=True
        )
        # FP32 exact reference for SwiGLU MLP backward.
        d_act_ref = dy_mlp.float() @ wd.float()
        sig = torch.sigmoid(gate.float())
        dg_ref = d_act_ref * up.float() * sig * (1.0 + gate.float() * (1.0 - sig))
        du_ref = d_act_ref * gate.float() * sig
        mdx_ref = dg_ref @ wg.float() + du_ref @ wu.float()
        mdg_ref = dg_ref.t() @ x.float()
        mdu_ref = du_ref.t() @ x.float()
        mdd_ref = dy_mlp.float().t() @ act.float()
        for name, got, ref in (
            ("dx", mdx, mdx_ref),
            ("dw_gate", mdg, mdg_ref),
            ("dw_up", mdu, mdu_ref),
            ("dw_down", mdd, mdd_ref),
        ):
            assert got is not None and torch.isfinite(got).all()
            assert got.abs().max().item() > 0.0, f"SwiGLU tiny mag={mag} {name} flushed to 0!"
            cos_v = _cos_tiny(got, ref)
            assert cos_v >= 0.99, f"SwiGLU tiny mag={mag} {name} cos={cos_v:.6f}"

        # 3. Dual row+col_t quantizer preserves tiny gradients with exponent < 105 (1e-12 floor).
        qr_d, sr_d, qt_d, st_d = fp8_quantize_row_and_col_t_packed(dy)
        assert (qr_d.float().abs().max().item() > 0.0) and (qt_d.float().abs().max().item() > 0.0)
        assert ((sr_d & 0xFF) < 105).all() and ((st_d & 0xFF) < 105).all()

    # 4. Pass-1 forward quantizer & forward linear MUST stay strictly at 1e-4 (0-ULP untouched!).
    x_tiny = (torch.randn((64, h), device=device, dtype=torch.float32) * 1e-8).to(torch.bfloat16)
    _, s_fwd = fp8_quantize_act_1x128(x_tiny, use_ue8m0=True, pack_ue8m0=True)
    assert torch.equal(s_fwd, torch.full_like(s_fwd, 0x69696969)), (
        f"Pass-1 forward UE8M0 scale must remain 1e-4 floor (0x69 = 105), got {s_fwd[:2, :2]}"
    )
    wq_f, ws_f = fp8_quantize_weight_128x128(w, use_ue8m0=True, round_bf16=True)
    y_dir = sm100_fp8_linear_forward(x_tiny, wq_f, ws_f, use_ue8m0=True)
    y_ag_bf = sm100_fp8_linear_autograd(x_tiny.clone().requires_grad_(True), w.clone().requires_grad_(True), use_ue8m0=True, fp8_backward=False)
    y_ag_fp8 = sm100_fp8_linear_autograd(x_tiny.clone().requires_grad_(True), w.clone().requires_grad_(True), use_ue8m0=True, fp8_backward=True)
    assert torch.equal(y_ag_bf.view(torch.uint16), y_dir.view(torch.uint16))
    assert torch.equal(y_ag_fp8.view(torch.uint16), y_dir.view(torch.uint16))
