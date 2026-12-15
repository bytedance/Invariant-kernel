# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU contract + SM100 GPU verification tests for FP8 W8A8 0-ULP kernels and wiring."""

from __future__ import annotations

import ast
import importlib
from pathlib import Path
import sys

import pytest
import torch
import torch.nn.functional as F

from types import SimpleNamespace

from invariant_kernel.kernels.common.arch import is_sm100
from invariant_kernel.kernels.common.fp8.linear import (
    sm100_fp8_linear_autograd,
    sm100_fp8_linear_eligible,
    sm100_fp8_linear_forward,
)
from invariant_kernel.kernels.common.fp8.moe import (
    _dequant_fp8_weight_blocks,
    fp8_moe_prepare_expert_weights,
    sm100_fp8_swiglu_moe_autograd,
    sm100_fp8_swiglu_moe_forward,
    sm100_fp8_swiglu_moe_forward_with_state,
)
from invariant_kernel.kernels.common.fp8.quant import (
    ceil_to_ue8m0_tensor,
    fp8_quantize_act_1x128,
    fp8_quantize_weight_128x128,
)
from invariant_kernel.kernels.qwen35.moe_fp8 import (
    qwen35_fp8_complete_moe_autograd,
    qwen35_fp8_complete_moe_from_weights,
    qwen35_is_fp8_linear_name,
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


def test_fp8_common_package_acyclicity() -> None:
    """``kernels/common/fp8`` must never import model-specific kernels or integrations."""
    forbidden_substrings = (
        "qwen35",
        "qwen38",
        "gemma4",
        "integrations",
    )
    for py_path in sorted(FP8_COMMON_DIR.glob("*.py")):
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for bad in forbidden_substrings:
                        assert bad not in alias.name, f"{py_path} imports forbidden {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                for bad in forbidden_substrings:
                    assert bad not in mod, f"{py_path} imports forbidden {mod}"


def _ref_ceil_pow2_f32(t: torch.Tensor) -> torch.Tensor:
    """Pure-PyTorch exact IEEE754 power-of-two ceiling oracle via ``torch.frexp``/``ldexp``."""
    mant, exp = torch.frexp(t.to(torch.float32))
    out_mant = torch.where(mant > 0.5, torch.ones_like(mant), torch.full_like(mant, 0.5))
    return torch.ldexp(out_mant, exp)


def _ref_pack_ue8m0_i32(scales: torch.Tensor) -> torch.Tensor:
    """Pure-PyTorch UE8M0 biased-exponent packer via ``torch.frexp`` (4 scales/INT32)."""
    _, exp = torch.frexp(scales.to(torch.float64))
    biased = (exp.to(torch.int32) + 126) & 0xFF
    k_tiles = int(biased.shape[-1])
    k_packed = (k_tiles + 3) // 4
    pad = k_packed * 4 - k_tiles
    if pad:
        biased = F.pad(biased, (0, pad), value=0)
    b4 = biased.reshape(*biased.shape[:-1], k_packed, 4)
    return (
        b4[..., 0] | (b4[..., 1] << 8) | (b4[..., 2] << 16) | (b4[..., 3] << 24)
    ).to(torch.int32)


def _ref_quant_act_1x128_ue8m0(
    x: torch.Tensor, *, pack_ue8m0: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent pure-PyTorch 1x128 UE8M0 E4M3 activation quantization oracle."""
    m, k = x.shape
    if m == 0:
        s_cols = (k + 511) // 512 if pack_ue8m0 else (k + 127) // 128
        s_dt = torch.int32 if pack_ue8m0 else torch.float32
        return (
            torch.empty((0, k), dtype=torch.float8_e4m3fn, device=x.device),
            torch.empty((0, s_cols), dtype=s_dt, device=x.device),
        )
    k_tiles = (k + 127) // 128
    x_f32 = x.to(torch.float32)
    if k_tiles * 128 != k:
        x_f32 = F.pad(x_f32, (0, k_tiles * 128 - k), value=0.0)
    blocks = x_f32.reshape(m, k_tiles, 128)
    amax = blocks.abs().amax(dim=-1).clamp(min=1e-4)
    scale = _ref_ceil_pow2_f32((amax.to(torch.float64) / 448.0).to(torch.float32))
    q = (
        (blocks / scale.unsqueeze(-1))
        .clamp(-448.0, 448.0)
        .to(torch.float8_e4m3fn)
        .reshape(m, k_tiles * 128)[:, :k]
        .contiguous()
    )
    return (q, _ref_pack_ue8m0_i32(scale)) if pack_ue8m0 else (q, scale)


def _ref_quant_weight_128x128_ue8m0(
    w: torch.Tensor,
    *,
    use_ue8m0: bool = True,
    round_bf16: bool = True,
    pack_deepgemm: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent pure-PyTorch 128x128 E4M3 weight quantization oracle."""
    is_2d = w.ndim == 2
    w3 = w.unsqueeze(0) if is_2d else w
    b, n, k = w3.shape
    n_tiles = (n + 127) // 128
    k_tiles = (k + 127) // 128
    w_work = w3.to(torch.bfloat16) if (round_bf16 and w3.dtype != torch.bfloat16) else w3
    w_f32 = w_work.to(torch.float32)
    if n_tiles * 128 != n or k_tiles * 128 != k:
        w_f32 = F.pad(w_f32, (0, k_tiles * 128 - k, 0, n_tiles * 128 - n), value=0.0)
    tiled = w_f32.reshape(b, n_tiles, 128, k_tiles, 128)
    amax = tiled.abs().amax(dim=(2, 4)).clamp(min=1e-4)
    raw_scale = (amax.to(torch.float64) / 448.0).to(torch.float32)
    scale = _ref_ceil_pow2_f32(raw_scale) if use_ue8m0 else raw_scale
    q = (
        (tiled / scale[:, :, None, :, None])
        .clamp(-448.0, 448.0)
        .to(torch.float8_e4m3fn)
        .reshape(b, n_tiles * 128, k_tiles * 128)[:, :n, :k]
        .contiguous()
    )
    if pack_deepgemm:
        s_rows = scale.repeat_interleave(128, dim=1)[:, :n, :]
        s_out = _ref_pack_ue8m0_i32(s_rows)
    else:
        s_out = scale
    if is_2d:
        return q.squeeze(0), s_out.squeeze(0)
    return q, s_out


def _ref_fp8_linear_ue8m0(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Independent pure-PyTorch block-dequantized FP8 W8A8 matmul reference."""
    qx, sx = _ref_quant_act_1x128_ue8m0(x, pack_ue8m0=False)
    qw, sw = _ref_quant_weight_128x128_ue8m0(w, use_ue8m0=True, pack_deepgemm=False)
    m, k = x.shape
    n = w.shape[0]
    x_deq = (qx.to(torch.float32).reshape(m, k // 128, 128) * sx.unsqueeze(-1)).reshape(m, k)
    w_deq = (
        qw.to(torch.float32).reshape(n // 128, 128, k // 128, 128)
        * sw[:, None, :, None]
    ).reshape(n, k)
    return x_deq @ w_deq.t()


def test_fp8_cpu_act_quant_row_independence_and_ue8m0() -> None:
    torch.manual_seed(0)
    x = torch.randn((7, 512), dtype=torch.bfloat16) * 3.0
    x[2, :128] = 0.0  # sub-floor block exercises amax clamp(min=1e-4)
    x[4, 128] = 448.0  # exact E4M3 max boundary
    q1, s1 = fp8_quantize_act_1x128(x[:1], use_ue8m0=True)
    qm, sm = fp8_quantize_act_1x128(x, use_ue8m0=True)
    ref_q, ref_s = _ref_quant_act_1x128_ue8m0(x, pack_ue8m0=False)
    assert q1.dtype == torch.float8_e4m3fn
    assert sm.shape == (7, 4)
    assert torch.equal(q1.view(torch.uint8), qm[:1].view(torch.uint8))
    assert torch.equal(s1, sm[:1])
    assert torch.equal(qm.view(torch.uint8), ref_q.view(torch.uint8))
    assert torch.equal(sm, ref_s)
    # Power-of-two UE8M0 check: zero mantissa bits in IEEE754 FP32.
    assert ((sm.view(torch.int32) & 0x007FFFFF) == 0).all()

    qp, sp = fp8_quantize_act_1x128(x, use_ue8m0=True, pack_ue8m0=True)
    ref_qp, ref_sp = _ref_quant_act_1x128_ue8m0(x, pack_ue8m0=True)
    assert torch.equal(qp.view(torch.uint8), ref_qp.view(torch.uint8))
    assert torch.equal(sp, ref_sp)

    # Non-128-aligned K tail vs independent pure-PyTorch oracle.
    x_tail = torch.randn((5, 300), dtype=torch.bfloat16) * 2.5
    qt, st = fp8_quantize_act_1x128(x_tail, use_ue8m0=True, pack_ue8m0=True)
    ref_qt, ref_st = _ref_quant_act_1x128_ue8m0(x_tail, pack_ue8m0=True)
    assert torch.equal(qt.view(torch.uint8), ref_qt.view(torch.uint8))
    assert torch.equal(st, ref_st)

    q_empty, s_empty = fp8_quantize_act_1x128(torch.empty((0, 256), dtype=torch.bfloat16))
    assert q_empty.shape == (0, 256)
    assert s_empty.shape == (0, 2)


def test_fp8_cpu_weight_quant_shapes_and_eligibility() -> None:
    torch.manual_seed(1)
    w2d = torch.randn((512, 2048), dtype=torch.bfloat16)
    w2d[:128, :128] = 0.0  # sub-floor block
    w2d[128, 128] = -448.0  # exact E4M3 saturation boundary
    q2d, s2d = fp8_quantize_weight_128x128(w2d, use_ue8m0=True, transform_for_deepgemm=False)
    ref_q2d, ref_s2d = _ref_quant_weight_128x128_ue8m0(
        w2d, use_ue8m0=True, pack_deepgemm=False
    )
    assert q2d.shape == (512, 2048)
    assert q2d.dtype == torch.float8_e4m3fn
    assert s2d.shape == (4, 16)
    assert torch.equal(q2d.view(torch.uint8), ref_q2d.view(torch.uint8))
    assert torch.equal(s2d, ref_s2d)

    w3d = torch.randn((4, 1024, 2048), dtype=torch.float32)
    q3d, s3d = fp8_quantize_weight_128x128(w3d, use_ue8m0=False, transform_for_deepgemm=False)
    ref_q3d, ref_s3d = _ref_quant_weight_128x128_ue8m0(
        w3d, use_ue8m0=False, round_bf16=True, pack_deepgemm=False
    )
    assert q3d.shape == (4, 1024, 2048)
    assert s3d.shape == (4, 8, 16)
    assert torch.equal(q3d.view(torch.uint8), ref_q3d.view(torch.uint8))
    torch.testing.assert_close(s3d, ref_s3d, atol=0.0, rtol=1e-6)

    q3d_ue, s3d_ue = fp8_quantize_weight_128x128(
        w3d, use_ue8m0=True, transform_for_deepgemm=False
    )
    ref_q3d_ue, ref_s3d_ue = _ref_quant_weight_128x128_ue8m0(
        w3d, use_ue8m0=True, round_bf16=True, pack_deepgemm=False
    )
    assert torch.equal(q3d_ue.view(torch.uint8), ref_q3d_ue.view(torch.uint8))
    assert torch.equal(s3d_ue, ref_s3d_ue)

    assert sm100_fp8_linear_eligible(2048, 8192)
    assert sm100_fp8_linear_eligible(512, 2048)
    assert not sm100_fp8_linear_eligible(2048, 32)
    assert not sm100_fp8_linear_eligible(2048, 1)
    assert not sm100_fp8_linear_eligible(192, 256)

    s_po2 = ceil_to_ue8m0_tensor(torch.tensor([0.1, 1.0, 3.5], dtype=torch.float32))
    assert ((s_po2.view(torch.int32) & 0x007FFFFF) == 0).all()
    assert torch.equal(s_po2, torch.tensor([0.125, 1.0, 4.0], dtype=torch.float32))


def test_qwen35_fp8_layer_precision_policy() -> None:
    assert qwen35_is_fp8_linear_name("model.layers.3.self_attn.q_proj", (8192, 2048))
    assert qwen35_is_fp8_linear_name("model.layers.3.self_attn.k_proj", (512, 2048))
    assert qwen35_is_fp8_linear_name("model.layers.3.self_attn.v_proj", (512, 2048))
    assert qwen35_is_fp8_linear_name("model.layers.3.self_attn.o_proj", (2048, 4096))
    assert qwen35_is_fp8_linear_name("model.layers.0.mlp.shared_expert.gate_proj", (512, 2048))
    assert qwen35_is_fp8_linear_name("model.layers.0.mlp.shared_expert.up_proj", (512, 2048))
    assert qwen35_is_fp8_linear_name("model.layers.0.mlp.shared_expert.down_proj", (2048, 512))

    # GDN, router, scalar gate, lm_head stay BF16 by default.
    assert not qwen35_is_fp8_linear_name("model.layers.0.linear_attn.in_proj_qkv", (8192, 2048))
    assert not qwen35_is_fp8_linear_name("model.layers.0.linear_attn.out_proj", (2048, 4096))
    assert not qwen35_is_fp8_linear_name("model.layers.0.linear_attn.in_proj_b", (32, 2048))
    assert not qwen35_is_fp8_linear_name("model.layers.0.mlp.gate", (256, 2048))
    assert not qwen35_is_fp8_linear_name("model.layers.0.mlp.shared_expert_gate", (1, 2048))
    assert not qwen35_is_fp8_linear_name("lm_head", (248320, 2048))

    assert qwen35_is_fp8_linear_name("model.layers.0.linear_attn.out_proj", (2048, 4096), include_gdn=True)
    assert not qwen35_is_fp8_linear_name("model.layers.0.linear_attn.in_proj_a", (32, 2048), include_gdn=True)
    assert qwen35_is_fp8_linear_name("lm_head", (248320, 2048), include_lm_head=True)
    assert not qwen35_is_fp8_linear_name("model.visual.blocks.0.self_attn.q_proj", (8192, 2048))
    assert not qwen35_is_fp8_linear_name(
        "model.visual.blocks.0.self_attn.q_proj",
        (8192, 2048),
        include_gdn=True,
        include_lm_head=True,
    )


def test_fp8_cpu_moe_weight_prepare_dequant_and_error_guards() -> None:
    torch.manual_seed(3)
    w13 = torch.randn((2, 256, 256), dtype=torch.bfloat16) * 0.1
    w2 = torch.randn((2, 256, 128), dtype=torch.bfloat16) * 0.1

    (w13_q, w13_s), (w2_q, w2_s) = fp8_moe_prepare_expert_weights(w13, w2, use_ue8m0=True)
    assert w13_q.shape == (2, 256, 256) and w13_q.dtype == torch.float8_e4m3fn
    assert w13_s.shape == (2, 2, 2) and w13_s.dtype == torch.float32
    assert w2_q.shape == (2, 256, 128) and w2_q.dtype == torch.float8_e4m3fn
    assert w2_s.shape == (2, 2, 1) and w2_s.dtype == torch.float32

    # VeOmni FP8ExpertWeight duck-typed carrier (qdata + scale) passes through cleanly.
    carrier_13 = SimpleNamespace(qdata=w13_q, scale=w13_s)
    carrier_2 = SimpleNamespace(qdata=w2_q, scale=w2_s)
    (c13_q, c13_s), (c2_q, c2_s) = fp8_moe_prepare_expert_weights(
        carrier_13, carrier_2, use_ue8m0=True
    )
    assert torch.equal(c13_q.view(torch.uint8), w13_q.view(torch.uint8))
    assert torch.equal(c13_s, w13_s)
    assert torch.equal(c2_q.view(torch.uint8), w2_q.view(torch.uint8))
    assert torch.equal(c2_s, w2_s)

    with pytest.raises(TypeError, match="Unsupported expert weight type"):
        fp8_moe_prepare_expert_weights(object(), w2)

    # STE dequant round-trip stays closely aligned with original BF16 weights.
    deq = _dequant_fp8_weight_blocks(w13_q, w13_s, dtype=torch.bfloat16)
    assert deq.shape == w13.shape and deq.dtype == torch.bfloat16
    rel_err = (deq.float() - w13.float()).norm() / w13.float().norm()
    assert float(rel_err.item()) < 0.1
    with pytest.raises(ValueError, match="Unexpected FP8 scale shape"):
        _dequant_fp8_weight_blocks(w13_q, torch.ones((2, 1, 1), dtype=torch.float32))

    # Forward CPU/shape fail-closed checks.
    x_cpu = torch.randn((4, 256), dtype=torch.bfloat16)
    w_cpu_q, w_cpu_s = fp8_quantize_weight_128x128(
        torch.randn((128, 256), dtype=torch.bfloat16), transform_for_deepgemm=False
    )
    with pytest.raises(RuntimeError, match="SM100 CUDA"):
        sm100_fp8_linear_forward(x_cpu, w_cpu_q, w_cpu_s)
    with pytest.raises(ValueError, match="ineligible"):
        sm100_fp8_linear_forward(
            x_cpu,
            torch.empty((32, 256), dtype=torch.float8_e4m3fn),
            torch.ones((1, 2), dtype=torch.float32),
        )
    with pytest.raises(RuntimeError, match="SM100 CUDA"):
        sm100_fp8_swiglu_moe_forward(
            x_cpu,
            w13_q,
            w13_s,
            w2_q,
            w2_s,
            torch.ones((4, 2), dtype=torch.float32),
            torch.zeros((4, 2), dtype=torch.int32),
        )

    # Shared gate/up joint vs split quantization 0-ULP alignment guard (shared_gate.shape[0] % 128 == 0).
    from invariant_kernel.kernels.qwen35.moe_fp8 import _pack_shared_gate_up_live

    bad_q = torch.empty((64, 2048), dtype=torch.float8_e4m3fn)
    bad_s = torch.ones((64, 4), dtype=torch.int32)
    with pytest.raises(ValueError, match="multiple of 128"):
        _pack_shared_gate_up_live(bad_q, bad_s, bad_q, bad_s)
    with pytest.raises(ValueError, match="multiple of 128"):
        qwen35_fp8_complete_moe_from_weights(
            torch.empty((2, 2048), dtype=torch.bfloat16),
            torch.empty((16, 2048), dtype=torch.bfloat16),
            w13,
            w2,
            torch.empty((64, 2048), dtype=torch.bfloat16),
            torch.empty((64, 2048), dtype=torch.bfloat16),
            torch.empty((2048, 64), dtype=torch.bfloat16),
            torch.empty((1, 2048), dtype=torch.bfloat16),
        )


def test_veomni_fp8_entrypoint_imports(monkeypatch: pytest.MonkeyPatch) -> None:
    import invariant_kernel.integrations.veomni.qwen3_5 as veomni_q35

    recorded_apply: list[dict[str, object]] = []
    monkeypatch.setattr(
        veomni_q35,
        "apply_qwen35_veomni_verl_patches",
        lambda **kw: recorded_apply.append(kw),
    )
    sys.modules.pop("invariant_kernel.integrations.veomni.verl_qwen3_5_fp8", None)
    try:
        mod = importlib.import_module("invariant_kernel.integrations.veomni.verl_qwen3_5_fp8")
        assert mod is not None
        assert recorded_apply == [{"fp8_w8a8": True}]
    finally:
        sys.modules.pop("invariant_kernel.integrations.veomni.verl_qwen3_5_fp8", None)


@pytest.mark.gpu
def test_sm100_fp8_linear_0ulp_and_packed_qkv_parity() -> None:
    device = _require_sm100()
    use_ue8m0 = True
    torch.manual_seed(11)
    wq = torch.randn((8192, 2048), dtype=torch.bfloat16, device=device) * 0.02
    wk = torch.randn((512, 2048), dtype=torch.bfloat16, device=device) * 0.02
    wv = torch.randn((512, 2048), dtype=torch.bfloat16, device=device) * 0.02
    w_cat = torch.cat([wq, wk, wv], dim=0)

    wcat_fp8, wcat_s = fp8_quantize_weight_128x128(w_cat, use_ue8m0=use_ue8m0)
    wq_fp8, wq_s = fp8_quantize_weight_128x128(wq, use_ue8m0=use_ue8m0)
    wk_fp8, wk_s = fp8_quantize_weight_128x128(wk, use_ue8m0=use_ue8m0)
    wv_fp8, wv_s = fp8_quantize_weight_128x128(wv, use_ue8m0=use_ue8m0)

    x_full = torch.randn((513, 2048), dtype=torch.bfloat16, device=device)
    ref = sm100_fp8_linear_forward(x_full[:1], wcat_fp8, wcat_s, use_ue8m0=use_ue8m0)
    for m in (1, 7, 16, 128, 129, 256, 513):
        out = sm100_fp8_linear_forward(x_full[:m], wcat_fp8, wcat_s, use_ue8m0=use_ue8m0)
        assert torch.equal(out[:1].view(torch.uint16), ref.view(torch.uint16)), f"0-ULP failed at M={m}"

    out_split = torch.cat(
        [
            sm100_fp8_linear_forward(x_full[:129], wq_fp8, wq_s, use_ue8m0=use_ue8m0),
            sm100_fp8_linear_forward(x_full[:129], wk_fp8, wk_s, use_ue8m0=use_ue8m0),
            sm100_fp8_linear_forward(x_full[:129], wv_fp8, wv_s, use_ue8m0=use_ue8m0),
        ],
        dim=-1,
    )
    out_packed = sm100_fp8_linear_forward(x_full[:129], wcat_fp8, wcat_s, use_ue8m0=use_ue8m0)
    assert torch.equal(out_packed.view(torch.uint16), out_split.view(torch.uint16))

    with pytest.raises(ValueError, match="UE8M0"):
        sm100_fp8_linear_forward(x_full[:4], wcat_fp8, wcat_s, use_ue8m0=False)


@pytest.mark.gpu
def test_sm100_fp8_linear_ste_backward_and_cudagraph() -> None:
    device = _require_sm100()
    torch.manual_seed(17)
    x_base = torch.randn((32, 2048), dtype=torch.bfloat16, device=device) * 0.5
    w_base = torch.randn((512, 2048), dtype=torch.bfloat16, device=device) * 0.02

    # Independent pure-PyTorch UE8M0 E4M3 quantization & matmul checks on SM100 GPU.
    for m_check in (17, 300):
        x_chk = torch.randn((m_check, 2048), dtype=torch.bfloat16, device=device) * 1.5
        qx_u, sx_u = fp8_quantize_act_1x128(x_chk, use_ue8m0=True, pack_ue8m0=False)
        qx_p, sx_p = fp8_quantize_act_1x128(x_chk, use_ue8m0=True, pack_ue8m0=True)
        rq_u, rs_u = _ref_quant_act_1x128_ue8m0(x_chk, pack_ue8m0=False)
        rq_p, rs_p = _ref_quant_act_1x128_ue8m0(x_chk, pack_ue8m0=True)
        assert torch.equal(qx_u.view(torch.uint8), rq_u.view(torch.uint8))
        assert torch.equal(sx_u, rs_u)
        assert torch.equal(qx_p.view(torch.uint8), rq_p.view(torch.uint8))
        assert torch.equal(sx_p.contiguous(), rs_p)

    qw_2d, sw_2d = fp8_quantize_weight_128x128(w_base, use_ue8m0=True)
    rqw_2d, rsw_2d = _ref_quant_weight_128x128_ue8m0(w_base, use_ue8m0=True, pack_deepgemm=True)
    assert torch.equal(qw_2d.view(torch.uint8), rqw_2d.view(torch.uint8))
    assert torch.equal(sw_2d.contiguous(), rsw_2d)

    w3_chk = torch.randn((4, 256, 512), dtype=torch.bfloat16, device=device) * 0.05
    qw_3d, sw_3d = fp8_quantize_weight_128x128(w3_chk, use_ue8m0=True)
    rqw_3d, rsw_3d = _ref_quant_weight_128x128_ue8m0(w3_chk, use_ue8m0=True, pack_deepgemm=True)
    assert torch.equal(qw_3d.view(torch.uint8), rqw_3d.view(torch.uint8))
    assert torch.equal(sw_3d.contiguous(), rsw_3d)

    x = x_base.detach().clone().requires_grad_(True)
    w = w_base.detach().clone().requires_grad_(True)
    out = sm100_fp8_linear_autograd(x, w, use_ue8m0=True)
    ref_out = _ref_fp8_linear_ue8m0(x_base, w_base)
    assert (
        F.cosine_similarity(out.detach().float().flatten(), ref_out.flatten(), dim=0) > 0.9999
    )

    dy = torch.randn((32, 512), dtype=torch.bfloat16, device=device) * 0.25
    out.backward(dy)
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert w.grad is not None and torch.isfinite(w.grad).all()
    ref_dx = dy.float() @ w_base.float()
    ref_dw = dy.float().t() @ x_base.float()
    assert F.cosine_similarity(x.grad.float().flatten(), ref_dx.flatten(), dim=0) > 0.9999
    assert F.cosine_similarity(w.grad.float().flatten(), ref_dw.flatten(), dim=0) > 0.9999

    # Non-contiguous strided dy (dy_wide[:, ::2] with poisoned odd columns) must match cleanly.
    dy_wide = torch.full((32, 1024), float("nan"), dtype=torch.bfloat16, device=device)
    dy_strided = dy_wide[:, ::2]
    dy_strided.copy_(dy)
    assert not dy_strided.is_contiguous()
    x_nc = x_base.detach().clone().requires_grad_(True)
    w_nc = w_base.detach().clone().requires_grad_(True)
    out_nc = sm100_fp8_linear_autograd(x_nc, w_nc, use_ue8m0=True)
    out_nc.backward(dy_strided)
    assert x_nc.grad is not None and torch.isfinite(x_nc.grad).all()
    assert w_nc.grad is not None and torch.isfinite(w_nc.grad).all()
    assert torch.equal(x_nc.grad.view(torch.uint16), x.grad.view(torch.uint16))
    assert torch.equal(w_nc.grad.view(torch.uint16), w.grad.view(torch.uint16))
    assert F.cosine_similarity(x_nc.grad.float().flatten(), ref_dx.flatten(), dim=0) > 0.9999
    assert F.cosine_similarity(w_nc.grad.float().flatten(), ref_dw.flatten(), dim=0) > 0.9999

    w_fp8, w_s = fp8_quantize_weight_128x128(w.detach(), use_ue8m0=True)
    gx = torch.randn((17, 2048), dtype=torch.bfloat16, device=device)
    static_out = torch.empty((17, 512), dtype=torch.bfloat16, device=device)
    for _ in range(3):
        sm100_fp8_linear_forward(gx, w_fp8, w_s, out=static_out)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        sm100_fp8_linear_forward(gx, w_fp8, w_s, out=static_out)
    static_out.zero_()
    graph.replay()
    ref = sm100_fp8_linear_forward(gx, w_fp8, w_s)
    assert torch.equal(static_out.view(torch.uint16), ref.view(torch.uint16))

    # Changed-input CUDA Graph replay must track gx mutations bit-exactly.
    gx.copy_(torch.randn_like(gx) * 0.75 + 0.1)
    static_out.zero_()
    graph.replay()
    ref2 = sm100_fp8_linear_forward(gx, w_fp8, w_s)
    assert torch.equal(static_out.view(torch.uint16), ref2.view(torch.uint16))
    assert not torch.equal(ref.view(torch.uint16), ref2.view(torch.uint16))


@pytest.mark.gpu
def test_sm100_fp8_moe_0ulp_cudagraph_and_ste_backward() -> None:
    device = _require_sm100()
    use_ue8m0 = True
    torch.manual_seed(29)
    num_experts, hidden, inter = 16, 2048, 512
    w13 = (torch.randn((num_experts, 2 * inter, hidden), dtype=torch.bfloat16, device=device) * 0.02).requires_grad_(True)
    w2 = (torch.randn((num_experts, hidden, inter), dtype=torch.bfloat16, device=device) * 0.02).requires_grad_(True)
    (w13_q, w13_s), (w2_q, w2_s) = fp8_moe_prepare_expert_weights(w13.detach(), w2.detach(), use_ue8m0=use_ue8m0)

    max_m = 513
    x_full = torch.randn((max_m, hidden), dtype=torch.bfloat16, device=device)
    logits = torch.randn((max_m, num_experts), dtype=torch.float32, device=device)
    topk_vals, topk_ids = torch.topk(logits, k=8, dim=-1)
    topk_w = torch.softmax(topk_vals, dim=-1)
    topk_ids_i32 = topk_ids.to(torch.int32)

    ref = sm100_fp8_swiglu_moe_forward(
        x_full[:1], w13_q, w13_s, w2_q, w2_s, topk_w[:1], topk_ids_i32[:1], use_ue8m0=use_ue8m0
    )
    # Covers sort_mode=1 (M<=192) and sort_mode=2 (M=513 -> 4104 slots > 1536),
    # plus cross-alignment-regime parity (M=1 align=16 vs M=513 align=128 for E=16).
    for m in (1, 7, 64, 65, 513):
        out = sm100_fp8_swiglu_moe_forward(
            x_full[:m], w13_q, w13_s, w2_q, w2_s, topk_w[:m], topk_ids_i32[:m], use_ue8m0=use_ue8m0
        )
        assert torch.equal(out[:1].view(torch.uint16), ref.view(torch.uint16)), f"MoE 0-ULP failed at M={m}"

    # CUDA Graph replay test (zero host sync + changed-input replay).
    gx = x_full[:9].clone()
    gw = topk_w[:9].clone()
    gi = topk_ids_i32[:9].clone()
    for _ in range(3):
        _ = sm100_fp8_swiglu_moe_forward(gx, w13_q, w13_s, w2_q, w2_s, gw, gi, use_ue8m0=use_ue8m0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        g_out = sm100_fp8_swiglu_moe_forward(gx, w13_q, w13_s, w2_q, w2_s, gw, gi, use_ue8m0=use_ue8m0)
    g_out.zero_()
    graph.replay()
    ref9 = sm100_fp8_swiglu_moe_forward(gx, w13_q, w13_s, w2_q, w2_s, gw, gi, use_ue8m0=use_ue8m0)
    assert torch.equal(g_out.view(torch.uint16), ref9.view(torch.uint16))

    # Mutate static inputs in place and verify replayed output matches eager 0-ULP.
    gx.copy_(x_full[10:19])
    gw.copy_(topk_w[10:19])
    gi.copy_(topk_ids_i32[10:19])
    g_out.zero_()
    graph.replay()
    ref9_b = sm100_fp8_swiglu_moe_forward(gx, w13_q, w13_s, w2_q, w2_s, gw, gi, use_ue8m0=use_ue8m0)
    assert torch.equal(g_out.view(torch.uint16), ref9_b.view(torch.uint16))
    assert not torch.equal(ref9.view(torch.uint16), ref9_b.view(torch.uint16))

    # Full Qwen3.5 complete MoE autograd check.
    e_full = 256
    router_w = (torch.randn((e_full, hidden), dtype=torch.bfloat16, device=device) * 0.02).requires_grad_(True)
    w13_f = (torch.randn((e_full, 2 * inter, hidden), dtype=torch.bfloat16, device=device) * 0.02).requires_grad_(True)
    w2_f = (torch.randn((e_full, hidden, inter), dtype=torch.bfloat16, device=device) * 0.02).requires_grad_(True)
    sg = (torch.randn((inter, hidden), dtype=torch.bfloat16, device=device) * 0.02).requires_grad_(True)
    su = (torch.randn((inter, hidden), dtype=torch.bfloat16, device=device) * 0.02).requires_grad_(True)
    sd = (torch.randn((hidden, inter), dtype=torch.bfloat16, device=device) * 0.02).requires_grad_(True)
    ss = (torch.randn((1, hidden), dtype=torch.bfloat16, device=device) * 0.02).requires_grad_(True)
    xh = (torch.randn((8, hidden), dtype=torch.bfloat16, device=device) * 0.5).requires_grad_(True)
    complete_out = qwen35_fp8_complete_moe_autograd(
        xh, router_w, w13_f, w2_f, sg, su, sd, ss, use_ue8m0=use_ue8m0
    )
    complete_out.float().square().sum().backward()
    for p in (xh, router_w, w13_f, w2_f, sg, su, sd, ss):
        assert p.grad is not None and torch.isfinite(p.grad).all()

    with pytest.raises(ValueError, match="UE8M0"):
        sm100_fp8_swiglu_moe_forward(
            x_full[:2], w13_q, w13_s, w2_q, w2_s, topk_w[:2], topk_ids_i32[:2], use_ue8m0=False
        )


def _grad_cosine(actual: torch.Tensor, expected: torch.Tensor) -> float:
    a = actual.float().reshape(-1)
    b = expected.float().reshape(-1)
    return float(torch.nn.functional.cosine_similarity(a, b, dim=0).item())


@pytest.mark.gpu
def test_sm100_fp8_moe_forward_with_state_0ulp_and_ste_fidelity() -> None:
    """Verify state-capturing FP8 routed MoE preserves 0-ULP forward and BF16 STE backward fidelity."""
    from invariant_kernel.kernels.common.moe.sm100_swiglu import (
        sm100_swiglu_moe_forward_with_state,
    )
    from invariant_kernel.kernels.common.moe.sm100_swiglu_backward import (
        sm100_swiglu_moe_backward_from_state,
    )

    device = _require_sm100()
    torch.manual_seed(41)

    num_experts, hidden, inter, top_k = 32, 2048, 512, 8
    w13_base = torch.randn((num_experts, 2 * inter, hidden), dtype=torch.bfloat16, device=device) * 0.02
    w2_base = torch.randn((num_experts, hidden, inter), dtype=torch.bfloat16, device=device) * 0.02
    (w13_q, w13_s), (w2_q, w2_s) = fp8_moe_prepare_expert_weights(w13_base, w2_base, use_ue8m0=True)

    # 1. Exact 0-ULP parity: forward_with_state vs forward across M=0, 1, 129, 513.
    for m in (0, 1, 129, 513):
        x = torch.randn((m, hidden), dtype=torch.bfloat16, device=device) * 0.5
        logits = torch.randn((m, num_experts), dtype=torch.float32, device=device)
        vals, ids = torch.topk(logits, k=top_k, dim=-1)
        w = torch.softmax(vals, dim=-1)
        ids_i32 = ids.to(torch.int32)

        y_ref = sm100_fp8_swiglu_moe_forward(
            x, w13_q, w13_s, w2_q, w2_s, w, ids_i32, use_ue8m0=True
        )
        y_st, _ = sm100_fp8_swiglu_moe_forward_with_state(
            x,
            w13_q,
            w13_s,
            w2_q,
            w2_s,
            w,
            ids_i32,
            use_ue8m0=True,
            w13_bf16=w13_base,
            w2_bf16=w2_base,
        )
        assert torch.equal(y_st.view(torch.uint16), y_ref.view(torch.uint16)), f"0-ULP mismatch M={m}"

        # 2. STE backward fidelity vs canonical BF16 forward_with_state + backward_from_state.
        dy = torch.randn((m, hidden), dtype=torch.bfloat16, device=device) * 0.5
        x_in = x.detach().clone().requires_grad_(True)
        w13_in = w13_base.detach().clone().requires_grad_(True)
        w2_in = w2_base.detach().clone().requires_grad_(True)
        w_in = w.detach().clone().requires_grad_(True)
        y_auto = sm100_fp8_swiglu_moe_autograd(x_in, w13_in, w2_in, w_in, ids_i32, use_ue8m0=True)
        assert torch.equal(y_auto.view(torch.uint16), y_ref.view(torch.uint16))
        y_auto.backward(dy)

        if m == 0:
            for g in (x_in.grad, w13_in.grad, w2_in.grad, w_in.grad):
                assert g is not None and torch.isfinite(g).all() and (g == 0).all()
            continue

        _, bf16_state = sm100_swiglu_moe_forward_with_state(x, w13_base, w2_base, w, ids_i32)
        ref_dx, ref_dw13, ref_dw2, ref_dw = sm100_swiglu_moe_backward_from_state(
            bf16_state, dy, needs=(True, True, True, True), release_state=True
        )
        for name, actual, expected in (
            ("dx", x_in.grad, ref_dx),
            ("dw13", w13_in.grad, ref_dw13),
            ("dw2", w2_in.grad, ref_dw2),
            ("droute", w_in.grad, ref_dw),
        ):
            assert actual is not None and torch.isfinite(actual).all(), f"non-finite {name} M={m}"
            assert torch.count_nonzero(actual) > 0, f"zero {name} M={m}"
            cos = _grad_cosine(actual, expected)
            assert cos > 0.99, f"routed STE {name} cosine={cos:.6f} at M={m}"

    # 3. Tail intermediate (I=640, I % 512 != 0) + non-zero expert_offset=16 parity & STE check.
    inter_tail = 640
    w13_t = torch.randn((16, 2 * inter_tail, hidden), dtype=torch.bfloat16, device=device) * 0.02
    w2_t = torch.randn((16, hidden, inter_tail), dtype=torch.bfloat16, device=device) * 0.02
    (w13_tq, w13_ts), (w2_tq, w2_ts) = fp8_moe_prepare_expert_weights(w13_t, w2_t, use_ue8m0=True)
    x_t = torch.randn((65, hidden), dtype=torch.bfloat16, device=device) * 0.5
    logits_t = torch.randn((65, 32), dtype=torch.float32, device=device)
    vals_t, ids_t = torch.topk(logits_t, k=top_k, dim=-1)
    wt = torch.softmax(vals_t, dim=-1)
    ids_t32 = ids_t.to(torch.int32)
    y_t_ref = sm100_fp8_swiglu_moe_forward(
        x_t, w13_tq, w13_ts, w2_tq, w2_ts, wt, ids_t32, use_ue8m0=True, expert_offset=16
    )
    x_tg = x_t.detach().clone().requires_grad_(True)
    w13_tg = w13_t.detach().clone().requires_grad_(True)
    w2_tg = w2_t.detach().clone().requires_grad_(True)
    wt_g = wt.detach().clone().requires_grad_(True)
    y_t_auto = sm100_fp8_swiglu_moe_autograd(
        x_tg, w13_tg, w2_tg, wt_g, ids_t32, use_ue8m0=True, expert_offset=16
    )
    assert torch.equal(y_t_auto.view(torch.uint16), y_t_ref.view(torch.uint16))
    dy_t = torch.randn_like(x_t) * 0.5
    y_t_auto.backward(dy_t)
    _, bf16_t_state = sm100_swiglu_moe_forward_with_state(
        x_t, w13_t, w2_t, wt, ids_t32, expert_offset=16
    )
    rt_dx, rt_dw13, rt_dw2, rt_dw = sm100_swiglu_moe_backward_from_state(
        bf16_t_state, dy_t, needs=(True, True, True, True), release_state=True
    )
    for name, actual, expected in (
        ("dx", x_tg.grad, rt_dx),
        ("dw13", w13_tg.grad, rt_dw13),
        ("dw2", w2_tg.grad, rt_dw2),
        ("droute", wt_g.grad, rt_dw),
    ):
        assert actual is not None and torch.isfinite(actual).all()
        assert _grad_cosine(actual, expected) > 0.99, f"tail+offset {name} mismatch"

    # 4. FP32 weights + needs permutations + duck-typed FP8ExpertWeight carrier.
    x_p = torch.randn((33, hidden), dtype=torch.bfloat16, device=device) * 0.5
    logits_p = torch.randn((33, num_experts), dtype=torch.float32, device=device)
    vals_p, ids_p = torch.topk(logits_p, k=top_k, dim=-1)
    w_p = torch.softmax(vals_p, dim=-1)
    ids_p32 = ids_p.to(torch.int32)
    dy_p = torch.randn_like(x_p) * 0.5
    w13_f32 = w13_base.float()
    w2_f32 = w2_base.float()
    _, bf16_p_state = sm100_swiglu_moe_forward_with_state(x_p, w13_base, w2_base, w_p, ids_p32)
    rp_grads = sm100_swiglu_moe_backward_from_state(
        bf16_p_state, dy_p, needs=(True, True, True, True), release_state=True
    )
    for needs_mask in (
        (True, False, False, False),
        (False, True, False, False),
        (False, False, True, False),
        (False, False, False, True),
        (True, True, False, True),
        (False, False, True, True),
    ):
        in_x = x_p.detach().clone().requires_grad_(needs_mask[0])
        in_w13 = w13_f32.detach().clone().requires_grad_(needs_mask[1])
        in_w2 = w2_f32.detach().clone().requires_grad_(needs_mask[2])
        in_w = w_p.detach().clone().requires_grad_(needs_mask[3])
        y_p = sm100_fp8_swiglu_moe_autograd(in_x, in_w13, in_w2, in_w, ids_p32, use_ue8m0=True)
        y_p.backward(dy_p)
        for idx, (inp, need, ref_g) in enumerate(
            zip((in_x, in_w13, in_w2, in_w), needs_mask, rp_grads, strict=True)
        ):
            if need:
                assert inp.grad is not None and inp.grad.dtype == inp.dtype
                assert torch.isfinite(inp.grad).all() and torch.count_nonzero(inp.grad) > 0
                assert _grad_cosine(inp.grad, ref_g) > 0.99, f"needs={needs_mask} idx={idx}"
            else:
                assert inp.grad is None

    # Duck-typed FP8ExpertWeight carrier (non-Tensor w13/w2) with x & route grads.
    w13_raw_q, w13_raw_s = fp8_quantize_weight_128x128(
        w13_base, use_ue8m0=True, transform_for_deepgemm=False
    )
    w2_raw_q, w2_raw_s = fp8_quantize_weight_128x128(
        w2_base, use_ue8m0=True, transform_for_deepgemm=False
    )
    c_w13 = SimpleNamespace(qdata=w13_raw_q, scale=w13_raw_s)
    c_w2 = SimpleNamespace(qdata=w2_raw_q, scale=w2_raw_s)
    cx = x_p.detach().clone().requires_grad_(True)
    cw = w_p.detach().clone().requires_grad_(True)
    cy = sm100_fp8_swiglu_moe_autograd(cx, c_w13, c_w2, cw, ids_p32, use_ue8m0=True)
    cy.backward(dy_p)
    assert cx.grad is not None and _grad_cosine(cx.grad, rp_grads[0]) > 0.99
    assert cw.grad is not None and _grad_cosine(cw.grad, rp_grads[3]) > 0.99


@pytest.mark.gpu
def test_qwen35_fp8_complete_moe_ste_fidelity_and_needs_permutations() -> None:
    """Verify Qwen3.5 complete FP8 MoE preserves 0-ULP forward and matches BF16 VJP across all needs."""
    from invariant_kernel.integrations.transformers.moe_native_backward import native_moe_vjp
    from invariant_kernel.kernels.qwen35.moe_cute import (
        qwen35_canonical_moe_forward_with_state,
    )

    device = _require_sm100()
    torch.manual_seed(43)
    num_experts, hidden, inter = 256, 2048, 512

    router_w = torch.randn((num_experts, hidden), dtype=torch.bfloat16, device=device) * 0.02
    w13_w = torch.randn((num_experts, 2 * inter, hidden), dtype=torch.bfloat16, device=device) * 0.02
    w2_w = torch.randn((num_experts, hidden, inter), dtype=torch.bfloat16, device=device) * 0.02
    sg_w = torch.randn((inter, hidden), dtype=torch.bfloat16, device=device) * 0.02
    su_w = torch.randn((inter, hidden), dtype=torch.bfloat16, device=device) * 0.02
    sd_w = torch.randn((hidden, inter), dtype=torch.bfloat16, device=device) * 0.02
    ss_w = torch.randn((1, hidden), dtype=torch.bfloat16, device=device) * 0.02

    grad_names = ("dx", "drouter", "dw13", "dw2", "dsg", "dsu", "dsd", "dss")

    # 1. M=0, 1, 129, 513: 0-ULP forward parity + full 8-gradient STE fidelity vs BF16 native_moe_vjp.
    for m in (0, 1, 129, 513):
        x = torch.randn((m, hidden), dtype=torch.bfloat16, device=device) * 0.5
        dy = torch.randn((m, hidden), dtype=torch.bfloat16, device=device) * 0.5
        ref_out, _, _, _ = qwen35_fp8_complete_moe_from_weights(
            x, router_w, w13_w, w2_w, sg_w, su_w, sd_w, ss_w, use_ue8m0=True
        )

        inputs = [t.detach().clone().requires_grad_(True) for t in (x, router_w, w13_w, w2_w, sg_w, su_w, sd_w, ss_w)]
        out = qwen35_fp8_complete_moe_autograd(*inputs, use_ue8m0=True)
        assert torch.equal(out.view(torch.uint16), ref_out.view(torch.uint16)), f"0-ULP failed M={m}"
        out.backward(dy)

        if m == 0:
            for name, inp in zip(grad_names, inputs, strict=True):
                assert inp.grad is not None and inp.grad.shape == inp.shape, f"M=0 {name}"
                assert torch.isfinite(inp.grad).all() and (inp.grad == 0).all()
            continue

        _, _, _, bf16_ids, bf16_state = qwen35_canonical_moe_forward_with_state(
            x, router_w, w13_w, w2_w, sg_w, su_w, sd_w, ss_w
        )
        ref_grads = native_moe_vjp(
            (x, router_w, w13_w, w2_w, sg_w, su_w, sd_w, ss_w),
            (True,) * 8,
            dy,
            bf16_ids,
            routed_state=bf16_state,
        )
        for name, inp, ref_g in zip(grad_names, inputs, ref_grads, strict=True):
            assert inp.grad is not None and torch.isfinite(inp.grad).all(), f"non-finite {name} M={m}"
            assert torch.count_nonzero(inp.grad) > 0, f"zero {name} M={m}"
            cos = _grad_cosine(inp.grad, ref_g)
            assert cos > 0.99, f"complete STE {name} cosine={cos:.6f} at M={m}"

    # 2. Needs permutations (covering router, routed experts, all 4 shared weights, hidden_states) + FP32 weights.
    x_p = torch.randn((33, hidden), dtype=torch.bfloat16, device=device) * 0.5
    dy_p = torch.randn_like(x_p) * 0.5
    _, _, _, bf16_p_ids, bf16_p_state = qwen35_canonical_moe_forward_with_state(
        x_p, router_w, w13_w, w2_w, sg_w, su_w, sd_w, ss_w
    )
    ref_p_grads = native_moe_vjp(
        (x_p, router_w, w13_w, w2_w, sg_w, su_w, sd_w, ss_w),
        (True,) * 8,
        dy_p,
        bf16_p_ids,
        routed_state=bf16_p_state,
    )
    base_fp32 = (
        x_p,
        router_w.float(),
        w13_w.float(),
        w2_w.float(),
        sg_w.float(),
        su_w.float(),
        sd_w.float(),
        ss_w.float(),
    )
    needs_cases = (
        (True, False, False, False, False, False, False, False),   # hidden_states only
        (False, True, False, False, False, False, False, False),   # router_weight only
        (False, False, True, True, False, False, False, False),    # routed w13+w2 only
        (False, False, False, False, True, True, True, True),      # all 4 shared weights only
        (False, False, False, False, True, False, False, False),   # shared_gate only
        (False, False, False, False, False, True, False, False),   # shared_up only
        (False, False, False, False, False, False, True, False),   # shared_down only
        (False, False, False, False, False, False, False, True),   # shared_scalar only
        (True, True, False, True, True, False, True, False),       # mixed subset
    )
    for needs_mask in needs_cases:
        inps = [
            t.detach().clone().requires_grad_(need)
            for t, need in zip(base_fp32, needs_mask, strict=True)
        ]
        out_p = qwen35_fp8_complete_moe_autograd(*inps, use_ue8m0=True)
        out_p.backward(dy_p)
        for name, inp, need, ref_g in zip(grad_names, inps, needs_mask, ref_p_grads, strict=True):
            if need:
                assert inp.grad is not None and inp.grad.dtype == inp.dtype
                assert torch.isfinite(inp.grad).all() and torch.count_nonzero(inp.grad) > 0
                cos = _grad_cosine(inp.grad, ref_g)
                assert cos > 0.99, f"needs={needs_mask} {name} cosine={cos:.6f}"
            else:
                assert inp.grad is None, f"unexpected grad for {name} under needs={needs_mask}"


def test_small_m_cute_schedule_cliffs_cpu() -> None:
    """CPU unit checks for select_fp8_small_m_schedule and Cluster-2 +1 cliffs and EP density bounds."""
    from invariant_kernel.kernels.common.fp8.small_m_cute import (
        select_fp8_small_m_schedule,
        should_use_fp8_small_m_cluster2,
    )

    assert select_fp8_small_m_schedule(0, 128, 10) is None
    assert select_fp8_small_m_schedule(16385, 512, 1) is None

    # EP-sharded effective global expert count uses avg <= 1.5 (bn=8 up to M=76, bn=16 at M=77..614).
    assert select_fp8_small_m_schedule(64, 128, 10, expert_offset=128, num_total_experts=512) == (8, 6, True)
    assert select_fp8_small_m_schedule(76, 128, 10, expert_offset=128, num_total_experts=512) == (8, 6, True)
    assert select_fp8_small_m_schedule(77, 128, 10, expert_offset=128, num_total_experts=512) == (16, 6, True)
    assert select_fp8_small_m_schedule(96, 128, 10, expert_offset=128, num_total_experts=512) == (16, 6, True)
    assert select_fp8_small_m_schedule(128, 128, 10, expert_offset=128, num_total_experts=512) == (16, 6, True)
    assert select_fp8_small_m_schedule(256, 128, 10, expert_offset=128, num_total_experts=512) == (16, 6, True)
    assert select_fp8_small_m_schedule(614, 128, 10, expert_offset=128, num_total_experts=512) == (16, 6, True)
    assert select_fp8_small_m_schedule(615, 128, 10, expert_offset=128, num_total_experts=512) == (32, 5, True)
    assert select_fp8_small_m_schedule(1433, 128, 10, expert_offset=128, num_total_experts=512) == (32, 5, True)
    assert select_fp8_small_m_schedule(1434, 128, 10, expert_offset=128, num_total_experts=512) is None

    # Single-shot EP All-to-All padded top_k=1 path (expert_offset=0, num_total_experts=None).
    assert select_fp8_small_m_schedule(1024, 128, 1) == (8, 6, True)
    assert select_fp8_small_m_schedule(1025, 128, 1) == (16, 6, True)
    assert select_fp8_small_m_schedule(4609, 128, 1) == (32, 5, True)
    assert select_fp8_small_m_schedule(12289, 128, 1) is None

    # Cluster-2 ultra-low-M eligibility cliffs (bn=8, H % 256 == 0, avg <= 0.12 or top_k=1 avg <= 0.5).
    assert should_use_fp8_small_m_cluster2(1, 128, 10, 2560, expert_offset=128, num_total_experts=512)
    assert should_use_fp8_small_m_cluster2(6, 128, 10, 2560, expert_offset=128, num_total_experts=512)
    assert not should_use_fp8_small_m_cluster2(7, 128, 10, 2560, expert_offset=128, num_total_experts=512)
    assert not should_use_fp8_small_m_cluster2(1, 128, 10, 384, expert_offset=128, num_total_experts=512)
    assert not should_use_fp8_small_m_cluster2(1, 128, 10, 2560, num_total_experts=512, bn=16)
    assert should_use_fp8_small_m_cluster2(1, 128, 8, 2560)
    assert not should_use_fp8_small_m_cluster2(2, 128, 8, 2560)
    assert should_use_fp8_small_m_cluster2(64, 128, 1, 2560)
    assert not should_use_fp8_small_m_cluster2(65, 128, 1, 2560)


@pytest.mark.gpu
def test_sm100_lean_gemm_small_m_cute_and_use256ld_0ulp() -> None:
    """0-ULP checks for _LeanSm100Fp8Gemm (eager + CUDA Graph), small_m_cute, and 256-bit w_quant."""
    device = _require_sm100()
    torch.manual_seed(303)

    from invariant_kernel.kernels.common.fp8.linear import _run_lean_fp8_gemm
    import invariant_kernel.kernels.common.fp8.moe as moe_mod
    from invariant_kernel.kernels.common.fp8.moe import (
        fp8_moe_prepare_expert_weights,
        sm100_fp8_swiglu_moe_forward_routed,
    )
    from invariant_kernel.kernels.common.fp8.quant import (
        _get_sm100_weight_quant_runner,
        _load_fp8_deep_gemm,
    )
    from invariant_kernel.kernels.common.fp8.small_m_cute import sm100_fp8_small_m_routed_cute

    dg = _load_fp8_deep_gemm()

    # 1. _LeanSm100Fp8Gemm vs DeepGEMM across M boundaries and N buckets + CUDA Graph replay.
    k = 1536
    max_m = 257
    max_n = 12288
    x_full = torch.randn((max_m, k), dtype=torch.bfloat16, device=device) * 0.5
    w_full = torch.randn((max_n, k), dtype=torch.bfloat16, device=device) * 0.02
    for n in (64, 4736, 4800, 12288):
        w_q, w_s = fp8_quantize_weight_128x128(w_full[:n].contiguous(), use_ue8m0=True)
        for m in (1, 15, 16, 17, 128, 129, 256, 257):
            xm = x_full[:m].contiguous()
            x_q, x_s = fp8_quantize_act_1x128(xm, use_ue8m0=True, pack_ue8m0=True)
            ref = torch.empty((m, n), dtype=torch.bfloat16, device=device)
            dg.fp8_gemm_nt((x_q, x_s), (w_q, w_s), ref)
            actual = sm100_fp8_linear_forward(xm, w_q, w_s, use_ue8m0=True)
            assert torch.equal(actual.view(torch.uint16), ref.view(torch.uint16)), (
                f"Lean GEMM 0-ULP mismatch at M={m}, N={n}"
            )
            if m <= 256:
                out_preq = torch.empty_like(ref)
                _run_lean_fp8_gemm(x_q, x_s, w_q, w_s, out_preq, m, n)
                assert torch.equal(out_preq.view(torch.uint16), ref.view(torch.uint16))

    # Changed-input CUDA Graph replay on sw_16_s11 (M=16), ns_32_s10 (M=64, N=2560), ns_64_s8 (M=256, N=6144).
    for m_g, n_g in ((16, 4736), (64, 2560), (256, 6144)):
        wg_q, wg_s = fp8_quantize_weight_128x128(w_full[:n_g].contiguous(), use_ue8m0=True)
        x_stat = torch.randn((m_g, k), dtype=torch.bfloat16, device=device) * 0.5
        out_stat = torch.empty((m_g, n_g), dtype=torch.bfloat16, device=device)
        _ = sm100_fp8_linear_forward(x_stat, wg_q, wg_s, out=out_stat, use_ue8m0=True)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            sm100_fp8_linear_forward(x_stat, wg_q, wg_s, out=out_stat, use_ue8m0=True)
        new_x = torch.randn((m_g, k), dtype=torch.bfloat16, device=device) * 0.75
        x_stat.copy_(new_x)
        g.replay()
        xq_g, xs_g = fp8_quantize_act_1x128(new_x, use_ue8m0=True, pack_ue8m0=True)
        ref_g = torch.empty((m_g, n_g), dtype=torch.bfloat16, device=device)
        dg.fp8_gemm_nt((xq_g, xs_g), (wg_q, wg_s), ref_g)
        assert torch.equal(out_stat.view(torch.uint16), ref_g.view(torch.uint16)), (
            f"Lean GEMM CUDA Graph 0-ULP mismatch at M={m_g}, N={n_g}"
        )

    # Fallback tile_k=128 when K % 256 != 0 (e.g. K=384) vs DeepGEMM across small M.
    k_odd = 384
    w_odd_q, w_odd_s = fp8_quantize_weight_128x128(
        torch.randn((256, k_odd), dtype=torch.bfloat16, device=device) * 0.02, use_ue8m0=True
    )
    for m_odd in (1, 17, 64):
        x_odd = torch.randn((m_odd, k_odd), dtype=torch.bfloat16, device=device) * 0.5
        xq_o, xs_o = fp8_quantize_act_1x128(x_odd, use_ue8m0=True, pack_ue8m0=True)
        ref_odd = torch.empty((m_odd, 256), dtype=torch.bfloat16, device=device)
        dg.fp8_gemm_nt((xq_o, xs_o), (w_odd_q, w_odd_s), ref_odd)
        act_odd = sm100_fp8_linear_forward(x_odd, w_odd_q, w_odd_s, use_ue8m0=True)
        assert torch.equal(act_odd.view(torch.uint16), ref_odd.view(torch.uint16))

    # 2. small_m_cute.py 0-ULP vs DeepGEMM routed reference across bn, top_k, odd H/128, prequant_x, all -1.
    e_loc = 16
    for h_dim, i_dim in ((384, 256), (512, 256)):
        w13 = torch.randn((e_loc, 2 * i_dim, h_dim), dtype=torch.bfloat16, device=device) * 0.02
        w2 = torch.randn((e_loc, h_dim, i_dim), dtype=torch.bfloat16, device=device) * 0.02
        (w13_q, w13_s), (w2_q, w2_s) = fp8_moe_prepare_expert_weights(w13, w2, use_ue8m0=True)
        for top_k in (1, 8, 10):
            m_tok = 9
            x_m = torch.randn((m_tok, h_dim), dtype=torch.bfloat16, device=device) * 0.5
            ids = torch.randint(0, e_loc, (m_tok, top_k), dtype=torch.int32, device=device)
            ids[0, 0] = -1
            if top_k > 1:
                ids[3, top_k - 1] = -1
            # Force DeepGEMM reference path instead of auto-selecting small_m_cute.
            orig_select = moe_mod.select_fp8_small_m_schedule
            moe_mod.select_fp8_small_m_schedule = lambda *args, **kwargs: None
            try:
                ref_routed = sm100_fp8_swiglu_moe_forward_routed(
                    x_m, w13_q, w13_s, w2_q, w2_s, ids, use_ue8m0=True
                )
            finally:
                moe_mod.select_fp8_small_m_schedule = orig_select
            xpq = fp8_quantize_act_1x128(x_m, use_ue8m0=True, pack_ue8m0=True)
            for bn in (8, 16, 32):
                for preq in (None, xpq):
                    routed_c, inv_c = sm100_fp8_small_m_routed_cute(
                        x_m,
                        w13_q,
                        w13_s,
                        w2_q,
                        w2_s,
                        ids.contiguous(),
                        prequant_x=preq,
                        zero_invalid_routed=True,
                        schedule_override=(bn, 5 if bn == 32 else 6, True),
                    )
                    valid = (ids.view(-1) >= 0) & (ids.view(-1) < e_loc)
                    assert torch.equal(
                        routed_c[valid].view(torch.uint16),
                        ref_routed.view(m_tok * top_k, h_dim)[valid].view(torch.uint16),
                    ), f"small_m_cute H={h_dim} K={top_k} bn={bn} 0-ULP mismatch"
                    assert (inv_c >= 0).sum().item() == int(valid.sum().item())

        # All -1 routing -> num_active_tiles == 0 -> exact zero routed output.
        x_empty = torch.randn((5, h_dim), dtype=torch.bfloat16, device=device) * 0.5
        ids_none = torch.full((5, 8), -1, dtype=torch.int32, device=device)
        routed_zero, inv_zero = sm100_fp8_small_m_routed_cute(
            x_empty,
            w13_q,
            w13_s,
            w2_q,
            w2_s,
            ids_none,
            zero_invalid_routed=True,
        )
        assert torch.count_nonzero(routed_zero) == 0
        assert (inv_zero == -1).all()

    # 3. quant.py use_256ld=True (32B-aligned) vs use_256ld=False and 16B-only slice.
    w3_big = torch.randn((4, 256, 512 + 8), dtype=torch.bfloat16, device=device)
    w3_32 = w3_big[:, :, :512].clone()  # 256*512*2 even -> data_ptr % 32 == 0
    assert (w3_32.data_ptr() & 31) == 0
    q256, s256 = fp8_quantize_weight_128x128(w3_32, use_ue8m0=True)
    q128 = torch.empty_like(q256)
    s128 = torch.empty_like(s256)
    _get_sm100_weight_quant_runner(False, use_256ld=False)(w3_32, q128, s128)
    assert torch.equal(q256.view(torch.uint8), q128.view(torch.uint8))
    assert torch.equal(s256, s128)

    base16 = torch.randn((4 * 256 * 512 + 8,), dtype=torch.bfloat16, device=device)
    w3_16only = base16[8:].view(4, 256, 512)
    if (w3_16only.data_ptr() & 31) == 16:
        q16, s16 = fp8_quantize_weight_128x128(w3_16only, use_ue8m0=True)
        q_ref = torch.empty_like(q16)
        s_ref = torch.empty_like(s16)
        _get_sm100_weight_quant_runner(False, use_256ld=False)(w3_16only, q_ref, s_ref)
        assert torch.equal(q16.view(torch.uint8), q_ref.view(torch.uint8))
        assert torch.equal(s16, s_ref)


@pytest.mark.gpu
def test_sm100_fp8_small_m_wave4_cluster2_fused_zero_and_cudagraph_0ulp() -> None:
    """0-ULP checks for Wave 4 Cluster-2 Adaptive W2, fused SortQuantZero, avg<=1.5, and CUDA Graphs."""
    device = _require_sm100()
    torch.manual_seed(404)

    import invariant_kernel.kernels.common.fp8.moe as moe_mod
    from invariant_kernel.kernels.common.fp8.moe import (
        fp8_moe_prepare_expert_weights,
        sm100_fp8_swiglu_moe_forward,
        sm100_fp8_swiglu_moe_forward_routed,
    )
    from invariant_kernel.kernels.common.fp8.small_m_cute import (
        sm100_fp8_small_m_routed_cute,
    )

    def _deepgemm_routed_ref(
        x_in: torch.Tensor,
        w13_q_in: torch.Tensor,
        w13_s_in: torch.Tensor,
        w2_q_in: torch.Tensor,
        w2_s_in: torch.Tensor,
        ids_in: torch.Tensor,
        *,
        expert_offset: int = 0,
        num_total_experts: int | None = None,
    ) -> torch.Tensor:
        orig_select = moe_mod.select_fp8_small_m_schedule
        moe_mod.select_fp8_small_m_schedule = lambda *args, **kwargs: None
        try:
            return sm100_fp8_swiglu_moe_forward_routed(
                x_in,
                w13_q_in,
                w13_s_in,
                w2_q_in,
                w2_s_in,
                ids_in,
                use_ue8m0=True,
                expert_offset=expert_offset,
                mask_invalid=True,
                num_total_experts=num_total_experts,
            )
        finally:
            moe_mod.select_fp8_small_m_schedule = orig_select

    def _deepgemm_fwd_ref(
        x_in: torch.Tensor,
        w13_q_in: torch.Tensor,
        w13_s_in: torch.Tensor,
        w2_q_in: torch.Tensor,
        w2_s_in: torch.Tensor,
        wts_in: torch.Tensor,
        ids_in: torch.Tensor,
        *,
        expert_offset: int = 0,
        num_total_experts: int | None = None,
    ) -> torch.Tensor:
        orig_select = moe_mod.select_fp8_small_m_schedule
        moe_mod.select_fp8_small_m_schedule = lambda *args, **kwargs: None
        try:
            return sm100_fp8_swiglu_moe_forward(
                x_in,
                w13_q_in,
                w13_s_in,
                w2_q_in,
                w2_s_in,
                wts_in,
                ids_in,
                use_ue8m0=True,
                expert_offset=expert_offset,
                num_total_experts=num_total_experts,
            )
        finally:
            moe_mod.select_fp8_small_m_schedule = orig_select

    def _make_skewed_ids(m_tok: int, top_k: int, e_total: int, offset: int) -> torch.Tensor:
        # Heavy Zipf-like skew concentrated on the first 16 local experts + remote/padded slots.
        ids = torch.randint(0, e_total, (m_tok, top_k), dtype=torch.int32, device=device)
        hot = torch.randint(offset, offset + 16, (m_tok, top_k // 2), dtype=torch.int32, device=device)
        ids[:, : top_k // 2] = hot
        ids[0, -1] = -1
        return ids

    # 1. Qwen3.8-like EP4 geometry (E_local=128, E_total=512, top_k=10, H=512, I=256):
    # exercises Cluster-2 Single-N (M=1), Cluster-2 Dual-N (M=4), 1-CTA bn=8 (M=16), 1-CTA bn=16 (M=96, 128),
    # uniform + skewed + expert_offset=128 + poisoned out buffer fused invalid-slot zeroing!
    e_local, e_total, h_dim, i_dim, top_k = 128, 512, 512, 256, 10
    w13 = torch.randn((e_local, 2 * i_dim, h_dim), dtype=torch.bfloat16, device=device) * 0.02
    w2 = torch.randn((e_local, h_dim, i_dim), dtype=torch.bfloat16, device=device) * 0.02
    (w13_q, w13_s), (w2_q, w2_s) = fp8_moe_prepare_expert_weights(w13, w2, use_ue8m0=True)

    for m_tok in (1, 4, 16, 96, 128):
        x = torch.randn((m_tok, h_dim), dtype=torch.bfloat16, device=device) * 0.5
        for mode, off in (("uniform", 0), ("skewed", 128)):
            ids = (
                torch.randint(0, e_total, (m_tok, top_k), dtype=torch.int32, device=device)
                if mode == "uniform"
                else _make_skewed_ids(m_tok, top_k, e_total, off)
            )
            ref_r = _deepgemm_routed_ref(
                x, w13_q, w13_s, w2_q, w2_s, ids, expert_offset=off, num_total_experts=e_total
            )
            poisoned = torch.full((m_tok, top_k, h_dim), 77.5, dtype=torch.bfloat16, device=device)
            got_r = sm100_fp8_swiglu_moe_forward_routed(
                x,
                w13_q,
                w13_s,
                w2_q,
                w2_s,
                ids,
                out=poisoned,
                use_ue8m0=True,
                expert_offset=off,
                mask_invalid=True,
                num_total_experts=e_total,
            )
            assert torch.equal(got_r.view(torch.uint16), ref_r.view(torch.uint16)), (
                f"0-ULP mismatch M={m_tok} mode={mode} off={off}"
            )

    # 2. Explicit Cluster-2 Single-N (actE=2), Dual-N (actE=12), multi-wave (actE=20), empty (actE=0),
    # and prequant_x with poisoned buffer + E_local=192 (>128 2-barrier scan path).
    for act_e in (0, 2, 12, 20):
        m_c = max(1, (act_e + top_k - 1) // top_k)
        x_c = torch.randn((m_c, h_dim), dtype=torch.bfloat16, device=device) * 0.5
        ids_c = torch.full((m_c, top_k), -1, dtype=torch.int32, device=device)
        for idx in range(act_e):
            ids_c.view(-1)[idx] = idx
        ref_c = _deepgemm_routed_ref(x_c, w13_q, w13_s, w2_q, w2_s, ids_c, num_total_experts=e_total)
        xpq_c = fp8_quantize_act_1x128(x_c, use_ue8m0=True, pack_ue8m0=True)
        for preq in (None, xpq_c):
            buf = torch.full((m_c * top_k, h_dim), -42.0, dtype=torch.bfloat16, device=device)
            got_c, inv_c = sm100_fp8_small_m_routed_cute(
                x_c,
                w13_q,
                w13_s,
                w2_q,
                w2_s,
                ids_c,
                num_total_experts=e_total,
                prequant_x=preq,
                routed_out=buf,
                zero_invalid_routed=True,
                schedule_override=(8, 6, True),
                cluster_override=True,
            )
            assert torch.equal(got_c.view(torch.uint16), ref_c.view(m_c * top_k, h_dim).view(torch.uint16)), (
                f"Cluster-2 actE={act_e} prequant={preq is not None} 0-ULP mismatch"
            )
            assert int((inv_c >= 0).sum().item()) == act_e

    # E_local = 192 (> 128) exercises the 2-barrier 16-warp SortQuantZero path.
    w13_192 = torch.randn((192, 256, 256), dtype=torch.bfloat16, device=device) * 0.02
    w2_192 = torch.randn((192, 256, 128), dtype=torch.bfloat16, device=device) * 0.02
    (w13q_192, w13s_192), (w2q_192, w2s_192) = fp8_moe_prepare_expert_weights(
        w13_192, w2_192, use_ue8m0=True
    )
    x_192 = torch.randn((4, 256), dtype=torch.bfloat16, device=device) * 0.5
    ids_192 = torch.randint(-8, 200, (4, 8), dtype=torch.int32, device=device)
    ref_192 = _deepgemm_routed_ref(x_192, w13q_192, w13s_192, w2q_192, w2s_192, ids_192)
    out_192 = torch.full((4, 8, 256), 19.0, dtype=torch.bfloat16, device=device)
    got_192 = sm100_fp8_swiglu_moe_forward_routed(
        x_192, w13q_192, w13s_192, w2q_192, w2s_192, ids_192, out=out_192, use_ue8m0=True, mask_invalid=True
    )
    assert torch.equal(got_192.view(torch.uint16), ref_192.view(torch.uint16))

    # 3. Changed-input CUDA Graph capture & replay across Cluster-2 (M=4), 1-CTA bn=8 (M=16),
    # and 1-CTA bn=16 (M=96), mutating x, ids (toggling valid <-> -1), and topk_weights!
    for m_g in (4, 16, 96):
        x_stat = torch.randn((m_g, h_dim), dtype=torch.bfloat16, device=device) * 0.5
        ids_stat = _make_skewed_ids(m_g, top_k, e_total, 0)
        wts_stat = torch.softmax(torch.randn((m_g, top_k), dtype=torch.float32, device=device), dim=-1)
        out_r_stat = torch.full((m_g, top_k, h_dim), 33.0, dtype=torch.bfloat16, device=device)
        out_f_stat = torch.empty((m_g, h_dim), dtype=torch.bfloat16, device=device)

        # Warmup before capture
        sm100_fp8_swiglu_moe_forward_routed(
            x_stat, w13_q, w13_s, w2_q, w2_s, ids_stat,
            out=out_r_stat, use_ue8m0=True, mask_invalid=True, num_total_experts=e_total,
        )
        sm100_fp8_swiglu_moe_forward(
            x_stat, w13_q, w13_s, w2_q, w2_s, wts_stat, ids_stat,
            out=out_f_stat, use_ue8m0=True, num_total_experts=e_total,
        )
        torch.cuda.synchronize()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            sm100_fp8_swiglu_moe_forward_routed(
                x_stat, w13_q, w13_s, w2_q, w2_s, ids_stat,
                out=out_r_stat, use_ue8m0=True, mask_invalid=True, num_total_experts=e_total,
            )
            sm100_fp8_swiglu_moe_forward(
                x_stat, w13_q, w13_s, w2_q, w2_s, wts_stat, ids_stat,
                out=out_f_stat, use_ue8m0=True, num_total_experts=e_total,
            )

        # Mutate inputs: poison out_r_stat, flip routing pattern (different valid/invalid slots), replay!
        new_x = torch.randn((m_g, h_dim), dtype=torch.bfloat16, device=device) * 0.7
        new_ids = torch.randint(0, e_total, (m_g, top_k), dtype=torch.int32, device=device)
        new_ids[:, 0] = -1  # previously valid slots now invalid -> must be zeroed on replay!
        new_wts = torch.softmax(torch.randn((m_g, top_k), dtype=torch.float32, device=device), dim=-1)
        x_stat.copy_(new_x)
        ids_stat.copy_(new_ids)
        wts_stat.copy_(new_wts)
        out_r_stat.fill_(55.0)
        g.replay()
        torch.cuda.synchronize()

        ref_rg = _deepgemm_routed_ref(x_stat, w13_q, w13_s, w2_q, w2_s, ids_stat, num_total_experts=e_total)
        ref_fg = _deepgemm_fwd_ref(
            x_stat, w13_q, w13_s, w2_q, w2_s, wts_stat, ids_stat, num_total_experts=e_total
        )
        assert torch.equal(out_r_stat.view(torch.uint16), ref_rg.view(torch.uint16)), (
            f"CUDA Graph routed 0-ULP mismatch at M={m_g}"
        )
        assert torch.equal(out_f_stat.view(torch.uint16), ref_fg.view(torch.uint16)), (
            f"CUDA Graph forward 0-ULP mismatch at M={m_g}"
        )


def test_fp8_moe_sort_quant_pdl_ordering_contract() -> None:
    """CPU AST contract: _Sm100Fp8MoeSortQuant waits before releasing dependents or reading mIds."""
    import ast
    from pathlib import Path

    small_m_py = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "invariant_kernel"
        / "kernels"
        / "common"
        / "fp8"
        / "small_m_cute.py"
    )
    tree = ast.parse(small_m_py.read_text(encoding="utf-8"))
    prep_cls = next(
        n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == "_Sm100Fp8MoeSortQuant"
    )
    methods = {n.name: n for n in prep_cls.body if isinstance(n, ast.FunctionDef)}
    assert "kernel" in methods

    def _call_lines(fn: ast.FunctionDef, target: str) -> list[int]:
        lines: list[int] = []
        for node in ast.walk(fn):
            if isinstance(node, ast.Call):
                name = (
                    node.func.id
                    if isinstance(node.func, ast.Name)
                    else (node.func.attr if isinstance(node.func, ast.Attribute) else "")
                )
                if name == target:
                    lines.append(node.lineno)
        return sorted(lines)

    # _Sm100Fp8MoeSortQuant.kernel: griddepcontrol_wait must precede both
    # griddepcontrol_launch_dependents (early PDL) and every ld_global_s32 on mIds.
    waits = _call_lines(methods["kernel"], "griddepcontrol_wait")
    launches = _call_lines(methods["kernel"], "griddepcontrol_launch_dependents")
    loads = _call_lines(methods["kernel"], "ld_global_s32")
    assert waits and launches and loads
    assert waits[0] < launches[0], "_Sm100Fp8MoeSortQuant must wait before releasing dependents"
    assert waits[0] < loads[0], "_Sm100Fp8MoeSortQuant must wait before reading mIds"
