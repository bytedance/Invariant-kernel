# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Tests for SM100 GDN causal_conv1d forward (0-ULP) and fused backward kernels."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from invariant_kernel.integrations.transformers.qwen3_5.native_backward import (
    _NativeConvBackward,
    gdn_native_conv_fla_backward,
    native_conv_vjp,
)
from invariant_kernel.kernels.common.arch import is_sm100
from invariant_kernel.kernels.gdn.causal_conv1d_sm100 import (
    sm100_causal_conv1d_bwd,
    sm100_causal_conv1d_fwd,
)
from invariant_kernel.kernels.gdn.ops import _GdnNativeConvAutograd, gdn_native_conv


def _require_sm100() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    dev = torch.device("cuda")
    if not is_sm100(dev):
        pytest.skip("SM100/B200 required")
    return dev


def _fp32_conv1d_ref(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    cu_seqlens: torch.Tensor,
    activation: str | None,
    dy: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Exact FP32 autograd reference for packed varlen causal_conv1d."""
    x_ref = x.detach().float().requires_grad_(True)
    w_ref = weight.detach().to(x.dtype).float().requires_grad_(True)
    b_ref = bias.detach().to(x.dtype).float().requires_grad_(True) if bias is not None else None
    D, W = w_ref.shape
    bounds = cu_seqlens.tolist()
    ys = []
    for s0, s1 in zip(bounds[:-1], bounds[1:]):
        if s1 <= s0:
            continue
        seg = x_ref[s0:s1].transpose(0, 1).unsqueeze(0)  # [1, D, L]
        y_seg = F.conv1d(seg, w_ref.unsqueeze(1), b_ref, padding=W - 1, groups=D)[..., : s1 - s0]
        if activation in ("silu", "swish"):
            y_seg = F.silu(y_seg)
        ys.append(y_seg.squeeze(0).transpose(0, 1))
    y_ref = torch.cat(ys, dim=0) if ys else x_ref.new_empty((0, D))
    leaves = [x_ref, w_ref] + ([b_ref] if b_ref is not None else [])
    grads = torch.autograd.grad(y_ref, leaves, dy.float())
    dx_ref = grads[0]
    dw_ref = grads[1]
    db_ref = grads[2] if b_ref is not None else None
    return y_ref, dx_ref, dw_ref, db_ref


def _vllm_conv1d_fn_ref(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    cu_seqlens: torch.Tensor,
    activation: str | None,
) -> torch.Tensor:
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_fn

    T, D = x.shape
    W = weight.shape[-1]
    N = int(cu_seqlens.numel()) - 1
    scratch = x.new_zeros(N + 1, D, W - 1)
    idx = torch.arange(1, N + 1, dtype=torch.int32, device=x.device)
    has0 = torch.zeros(N, dtype=torch.bool, device=x.device)
    return causal_conv1d_fn(
        x.contiguous().transpose(0, 1),
        weight.contiguous(),
        bias.contiguous() if bias is not None else None,
        conv_states=scratch,
        query_start_loc=cu_seqlens.to(torch.int32).contiguous(),
        cache_indices=idx,
        has_initial_state=has0,
        activation=activation,
    ).transpose(0, 1)


def _vllm_conv1d_update_ref(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    cu_seqlens: torch.Tensor,
    activation: str | None,
) -> torch.Tensor:
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_update

    D, W = weight.shape
    state_idx = torch.tensor([1], dtype=torch.int32, device=x.device)
    ys = []
    bounds = cu_seqlens.tolist()
    for s0, s1 in zip(bounds[:-1], bounds[1:]):
        state = torch.zeros(2, D, W - 1, device=x.device, dtype=x.dtype)
        for t in range(s0, s1):
            xt = x[t : t + 1].contiguous()
            ot = torch.empty_like(xt)
            causal_conv1d_update(
                xt,
                state,
                weight,
                bias,
                activation=activation,
                conv_state_indices=state_idx,
                out=ot,
            )
            ys.append(ot)
    return torch.cat(ys, dim=0)


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a.double().reshape(1, -1), b.double().reshape(1, -1)).item())


def test_cpu_fallback_and_contracts():
    x = torch.randn(8, 256, dtype=torch.bfloat16)
    dy = torch.randn_like(x)
    w = torch.randn(256, 4, dtype=torch.bfloat16)
    b = torch.randn(256, dtype=torch.bfloat16)
    cu = torch.tensor([0, 8], dtype=torch.int32)
    assert sm100_causal_conv1d_fwd(x, w, b, cu_seqlens=cu, activation="silu") is None
    assert sm100_causal_conv1d_bwd(dy, x, w, b, cu_seqlens=cu, activation="silu") is None
    assert _NativeConvBackward.forward is _GdnNativeConvAutograd.forward
    with pytest.raises(ValueError, match="unsupported convolution activation"):
        sm100_causal_conv1d_bwd(dy, x, w, b, cu_seqlens=cu, activation="relu")


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.parametrize("has_bias", [False, True])
@pytest.mark.parametrize("activation", ["silu", "swish", None])
def test_sm100_fwd_strict_0ulp_vs_vllm_fn_and_update(has_bias: bool, activation: str | None):
    dev = _require_sm100()
    torch.manual_seed(123)
    lens = [0, 1, 2, 3, 4, 5, 17, 0, 129, 257]
    T, D = sum(lens), 512
    x = torch.randn(T, D, device=dev, dtype=torch.bfloat16)
    # Inject subnormals, signed zero, and extreme magnitudes into row 0
    x[0, :16] = torch.tensor(
        [0.0, -0.0, 1e-38, -1e-38, 1e-6, -1e-6, 1.0, -1.0, 10.0, -10.0, 88.0, -88.0, 1e3, -1e3, 3e4, -3e4],
        device=dev,
        dtype=torch.bfloat16,
    )
    w = torch.randn(D, 4, device=dev, dtype=torch.bfloat16)
    b = torch.randn(D, device=dev, dtype=torch.bfloat16) if has_bias else None
    cu_list = [0]
    for ln in lens:
        cu_list.append(cu_list[-1] + ln)
    cu = torch.tensor(cu_list, device=dev, dtype=torch.int32)

    y_sm100 = sm100_causal_conv1d_fwd(x, w, b, cu_seqlens=cu, activation=activation)
    assert y_sm100 is not None
    y_vllm_fn = _vllm_conv1d_fn_ref(x, w, b, cu, activation)
    y_vllm_upd = _vllm_conv1d_update_ref(x, w, b, cu, activation)
    assert torch.equal(y_sm100.view(torch.int16), y_vllm_fn.view(torch.int16))
    assert torch.equal(y_sm100.view(torch.int16), y_vllm_upd.view(torch.int16))

    # Also verify int64 cu_seqlens produces identical bits
    y_cu64 = sm100_causal_conv1d_fwd(x, w, b, cu_seqlens=cu.to(torch.int64), activation=activation)
    assert y_cu64 is not None
    assert torch.equal(y_cu64.view(torch.int16), y_sm100.view(torch.int16))


@pytest.mark.gpu
@pytest.mark.sm100
def test_sm100_fwd_exhaustive_all_65536_bf16_and_fp32_weight_fallback():
    dev = _require_sm100()
    all_u16 = torch.arange(0, 65536, dtype=torch.int32, device=dev).to(torch.uint16).view(torch.bfloat16)
    vals = all_u16.clone()
    vals[torch.isnan(vals)] = 0.0
    x_ex = vals.view(256, 256).contiguous()
    w_one = torch.zeros(256, 4, dtype=torch.bfloat16, device=dev)
    w_one[:, 3] = 1.0
    b_zero = torch.zeros(256, dtype=torch.bfloat16, device=dev)
    cu = torch.tensor([0, 256], dtype=torch.int32, device=dev)

    for act in ("silu", None):
        y_sm100 = sm100_causal_conv1d_fwd(x_ex, w_one, b_zero, cu_seqlens=cu, activation=act)
        assert y_sm100 is not None
        y_fn = _vllm_conv1d_fn_ref(x_ex, w_one, b_zero, cu, act)
        both_nan = torch.isnan(y_sm100) & torch.isnan(y_fn)
        diff = ((y_sm100.view(torch.int16) != y_fn.view(torch.int16)) & ~both_nan).sum().item()
        assert diff == 0

    # FP32 weight must fall back cleanly (returns None from sm100_causal_conv1d_fwd)
    w_f32 = w_one.float()
    assert sm100_causal_conv1d_fwd(x_ex, w_f32, b_zero, cu_seqlens=cu, activation="silu") is None
    with torch.no_grad():
        y_fb = gdn_native_conv(x_ex, w_f32, b_zero, cu_seqlens=cu, activation="silu")
        y_ref = _vllm_conv1d_fn_ref(x_ex, w_f32, b_zero, cu, "silu")
    both_nan = torch.isnan(y_fb) & torch.isnan(y_ref)
    assert ((y_fb.view(torch.int16) != y_ref.view(torch.int16)) & ~both_nan).sum().item() == 0


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.parametrize(
    ("T", "D", "W", "has_bias", "activation", "w_dtype"),
    [
        (1025, 8192, 4, True, "silu", torch.bfloat16),
        (1025, 8192, 4, False, "silu", torch.bfloat16),
        (1025, 8192, 4, True, None, torch.bfloat16),
        (8193, 8192, 4, True, "silu", torch.bfloat16),
        (8193, 10240, 4, True, "swish", torch.float32),
        (35841, 10240, 4, True, "silu", torch.bfloat16),
        (513, 257, 4, True, "silu", torch.bfloat16),
        (513, 257, 3, True, "silu", torch.float32),
        (513, 256, 2, False, None, torch.bfloat16),
    ],
)
def test_sm100_bwd_gate2_accuracy_vs_fp32_ref(
    T: int, D: int, W: int, has_bias: bool, activation: str | None, w_dtype: torch.dtype
):
    dev = _require_sm100()
    torch.manual_seed(42)
    lens = [1, 2, 3, 4, 17, 129, T - 156]
    cu = torch.tensor([0] + [sum(lens[: i + 1]) for i in range(len(lens))], device=dev, dtype=torch.int32)
    x = torch.randn(T, D, device=dev, dtype=torch.bfloat16) * 0.5
    dy = torch.randn(T, D, device=dev, dtype=torch.bfloat16) * 0.5
    w = torch.randn(D, W, device=dev, dtype=w_dtype) * 0.5
    b = torch.randn(D, device=dev, dtype=w_dtype) * 0.5 if has_bias else None

    out = sm100_causal_conv1d_bwd(dy, x, w, b, cu_seqlens=cu, activation=activation)
    assert out is not None
    dx, dw, db = out
    assert dx.shape == x.shape and dx.dtype == x.dtype
    assert dw.shape == w.shape and dw.dtype == w.dtype
    if has_bias:
        assert db is not None and db.shape == b.shape and db.dtype == b.dtype
    else:
        assert db is None

    _, dx_ref, dw_ref, db_ref = _fp32_conv1d_ref(x, w, b, cu, activation, dy)
    assert _cos(dx, dx_ref) >= 0.99999
    assert _cos(dw, dw_ref) >= 0.99999
    if has_bias:
        assert _cos(db, db_ref) >= 0.99999

    # Repeated execution bit-exact determinism
    dx2, dw2, db2 = sm100_causal_conv1d_bwd(dy, x, w, b, cu_seqlens=cu, activation=activation)
    assert torch.equal(dx, dx2)
    assert torch.equal(dw, dw2)
    if has_bias:
        assert torch.equal(db, db2)


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.parametrize("D", [257, 8192, 10240])
@pytest.mark.parametrize("w_dtype", [torch.bfloat16, torch.float32])
def test_sm100_packed_vs_split_subsequence_isolation(D: int, w_dtype: torch.dtype):
    """Packed vs split subsequence isolation: dx & y are 0-ULP bit-exact; dw/db Gate 2 exact."""
    dev = _require_sm100()
    torch.manual_seed(77)
    lens = [1, 3, 17, 257, 1025]
    xs = [torch.randn(L, D, device=dev, dtype=torch.bfloat16) * 0.5 for L in lens]
    dys = [torch.randn(L, D, device=dev, dtype=torch.bfloat16) * 0.5 for L in lens]
    w = torch.randn(D, 4, device=dev, dtype=w_dtype) * 0.5
    b = torch.randn(D, device=dev, dtype=w_dtype) * 0.5

    x_pack = torch.cat(xs, dim=0)
    dy_pack = torch.cat(dys, dim=0)
    cu_pack = torch.tensor([0] + [sum(lens[: i + 1]) for i in range(len(lens))], device=dev, dtype=torch.int32)

    dx_pack, dw_pack, db_pack = native_conv_vjp(dy_pack, x_pack, w, b, cu_pack, "silu")
    check_fwd = (D % 256 == 0) and (w_dtype == torch.bfloat16)
    if check_fwd:
        y_pack = sm100_causal_conv1d_fwd(x_pack, w, b, cu_seqlens=cu_pack, activation="silu")
        assert y_pack is not None

    dw_sum = torch.zeros_like(w, dtype=torch.float32)
    db_sum = torch.zeros_like(b, dtype=torch.float32)
    off = 0
    for xi, dyi in zip(xs, dys):
        L = xi.shape[0]
        cui = torch.tensor([0, L], device=dev, dtype=torch.int32)
        dxi, dwi, dbi = native_conv_vjp(dyi, xi, w, b, cui, "silu")
        # dx must be 0-ULP bit-identical between packed and standalone execution!
        assert torch.equal(dx_pack[off : off + L], dxi)
        if check_fwd:
            yi = sm100_causal_conv1d_fwd(xi, w, b, cu_seqlens=cui, activation="silu")
            assert yi is not None
            assert torch.equal(y_pack[off : off + L], yi)
        dw_sum += dwi.float()
        db_sum += dbi.float()
        off += L

    # FP32 master grads match to 7 nines; BF16 per-subseq rounding floor is ~0.999997
    tol = 0.9999999 if w_dtype == torch.float32 else 0.99999
    assert _cos(dw_pack, dw_sum) >= tol
    assert _cos(db_pack, db_sum) >= tol


@pytest.mark.gpu
@pytest.mark.sm100
def test_sm100_cuda_graph_changed_input_replay_0ulp():
    """CUDA Graph capture and changed-input replay (including changed cu_seqlens) must be 0-ULP."""
    dev = _require_sm100()
    torch.manual_seed(314)
    T, D = 4096, 8192
    x_buf = torch.randn(T, D, device=dev, dtype=torch.bfloat16) * 0.5
    dy_buf = torch.randn(T, D, device=dev, dtype=torch.bfloat16) * 0.5
    w_buf = torch.randn(D, 4, device=dev, dtype=torch.bfloat16) * 0.5
    b_buf = torch.randn(D, device=dev, dtype=torch.bfloat16) * 0.5
    cu_buf = torch.tensor([0, 1024, 2048, 3072, 4096], device=dev, dtype=torch.int32)

    # Warmup outside capture so AOT kernels are loaded
    y_warm = sm100_causal_conv1d_fwd(x_buf, w_buf, b_buf, cu_seqlens=cu_buf, activation="silu")
    dx_warm, dw_warm, db_warm = sm100_causal_conv1d_bwd(
        dy_buf, x_buf, w_buf, b_buf, cu_seqlens=cu_buf, activation="silu"
    )
    assert y_warm is not None and dx_warm is not None
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        y_g = sm100_causal_conv1d_fwd(x_buf, w_buf, b_buf, cu_seqlens=cu_buf, activation="silu")
        dx_g, dw_g, db_g = sm100_causal_conv1d_bwd(
            dy_buf, x_buf, w_buf, b_buf, cu_seqlens=cu_buf, activation="silu"
        )

    # Replay with completely new x, dy, and different cu_seqlens boundaries
    x_new = torch.randn(T, D, device=dev, dtype=torch.bfloat16) * 0.5
    dy_new = torch.randn(T, D, device=dev, dtype=torch.bfloat16) * 0.5
    cu_new = torch.tensor([0, 17, 513, 2049, 4096], device=dev, dtype=torch.int32)
    x_buf.copy_(x_new)
    dy_buf.copy_(dy_new)
    cu_buf.copy_(cu_new)
    g.replay()
    torch.cuda.synchronize()

    y_eager = sm100_causal_conv1d_fwd(x_new, w_buf, b_buf, cu_seqlens=cu_new, activation="silu")
    dx_eager, dw_eager, db_eager = sm100_causal_conv1d_bwd(
        dy_new, x_new, w_buf, b_buf, cu_seqlens=cu_new, activation="silu"
    )
    assert torch.equal(y_g, y_eager)
    assert torch.equal(dx_g, dx_eager)
    assert torch.equal(dw_g, dw_eager)
    assert torch.equal(db_g, db_eager)


@pytest.mark.gpu
@pytest.mark.sm100
def test_sm100_int64_262k_addressing_and_e2e_autograd():
    """Verify T=262144, D=10240 (T*D = 2.68e9 > 2^31-1) has zero int32 overflow in fwd & bwd."""
    dev = _require_sm100()
    torch.manual_seed(999)
    T, D = 262144, 10240
    assert T * D > (1 << 31) - 1

    # Construct x with distinctive tail tokens beyond the 2^31 element boundary
    x = torch.zeros(T, D, device=dev, dtype=torch.bfloat16)
    x[:64] = torch.randn(64, D, device=dev, dtype=torch.bfloat16) * 0.25
    x[-64:] = torch.randn(64, D, device=dev, dtype=torch.bfloat16) * 0.25
    dy = torch.zeros(T, D, device=dev, dtype=torch.bfloat16)
    dy[:64] = torch.randn(64, D, device=dev, dtype=torch.bfloat16) * 0.25
    dy[-64:] = torch.randn(64, D, device=dev, dtype=torch.bfloat16) * 0.25
    w = torch.randn(D, 4, device=dev, dtype=torch.bfloat16) * 0.5
    b = torch.randn(D, device=dev, dtype=torch.bfloat16) * 0.25
    cu = torch.tensor([0, 262144 - 64, 262144], device=dev, dtype=torch.int32)

    x_leaf = x.clone().requires_grad_(True)
    w_leaf = w.clone().requires_grad_(True)
    b_leaf = b.clone().requires_grad_(True)
    y = gdn_native_conv_fla_backward(x_leaf, w_leaf, b_leaf, cu_seqlens=cu, activation="silu")
    y.backward(dy)

    assert torch.isfinite(y).all()
    assert torch.isfinite(x_leaf.grad).all()
    assert torch.isfinite(w_leaf.grad).all()
    assert torch.isfinite(b_leaf.grad).all()

    # Compare the tail 64-token sequence (beyond element index 2^31!) bit-exactly vs standalone!
    cu_tail = torch.tensor([0, 64], device=dev, dtype=torch.int32)
    y_tail_ref = _vllm_conv1d_fn_ref(x[-64:], w, b, cu_tail, "silu")
    assert torch.equal(y[-64:].view(torch.int16), y_tail_ref.view(torch.int16))
    _, dx_tail_ref, _, _ = _fp32_conv1d_ref(x[-64:], w, b, cu_tail, "silu", dy[-64:])
    assert _cos(x_leaf.grad[-64:], dx_tail_ref) >= 0.99999
