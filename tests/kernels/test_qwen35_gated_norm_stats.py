# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""Native reduction schedule is part of the gated-norm auxiliary contract."""
from types import SimpleNamespace
import os

import pytest
import torch
import triton

from invariant_kernel.integrations.transformers.qwen3_5.native_backward import _native_gated_norm_statistics
from invariant_kernel.kernels.gdn.gated_norm_stats import native_gated_rms_rstd


KEYS = ["D", "NB", "IS_RMS_NORM", "STORE_RESIDUAL_OUT", "HAS_RESIDUAL", "HAS_WEIGHT"]


def _key(rows):
    return (128, (rows + 65535) // 65536, True, False, False, True,
            *([str(torch.bfloat16)] * 4), str(torch.float32))


@pytest.mark.parametrize("rows", [65535, 65536, 65537])
def test_schedule_comes_from_exact_key_not_last_used_config(monkeypatch, rows):
    from invariant_kernel.kernels.gdn import gated_norm_stats as qwen35_gated_norm_stats

    selected = SimpleNamespace(kwargs={"BT": 16}, num_warps=16)
    tuner = SimpleNamespace(keys=KEYS, cache={_key(rows): selected},
                            best_config=SimpleNamespace(kwargs={"BT": 64}, num_warps=4))
    native = SimpleNamespace(layer_norm_gated_fwd_kernel=SimpleNamespace(fn=tuner))
    x = SimpleNamespace(is_cuda=True, dtype=torch.bfloat16, shape=(rows, 128))
    sentinel = object()
    def stats(actual, eps, *, block_rows, num_warps):
        assert actual is x and eps == 1e-6
        assert (block_rows, num_warps) == (16, 16)
        return sentinel
    monkeypatch.setattr(qwen35_gated_norm_stats, "native_gated_rms_rstd", stats)
    assert _native_gated_norm_statistics(native, x, x, x, 1e-6) == (None, sentinel)


@pytest.mark.parametrize("kind", ["cold", "unknown_keys", "unknown_tile", "other_width"])
def test_unknown_or_cold_provider_preserves_native_forward(kind):
    config = SimpleNamespace(kwargs={"BT": 32 if kind != "unknown_tile" else 128}, num_warps=4)
    tuner = SimpleNamespace(keys=KEYS if kind != "unknown_keys" else ["different"],
                            cache={} if kind == "cold" else {_key(33): config})
    result = object()
    calls = []
    def forward(**kwargs):
        calls.append(kwargs)
        return None, None, result, None
    native = SimpleNamespace(layer_norm_gated_fwd_kernel=SimpleNamespace(fn=tuner),
                             layer_norm_gated_fwd=forward)
    x = SimpleNamespace(is_cuda=True, dtype=torch.bfloat16,
                        shape=(33, 256 if kind == "other_width" else 128))
    assert _native_gated_norm_statistics(native, x, x, x, 1e-6) == (None, result)
    assert len(calls) == 1 and calls[0]["x"] is x and calls[0]["is_rms_norm"]


def test_rejects_wrong_stats_tensor():
    with pytest.raises(ValueError, match="CUDA BF16"):
        native_gated_rms_rstd(torch.empty(8, 128), 1e-6, block_rows=32, num_warps=4)


def test_qwen38_sigmoid_norm_statistics_uses_rstd_only_kernel(monkeypatch):
    from invariant_kernel.integrations.transformers.qwen3_8.native_backward import (
        _native_sigmoid_norm_statistics,
    )
    from invariant_kernel.kernels.gdn import gated_norm_stats as qwen35_gated_norm_stats

    selected = SimpleNamespace(kwargs={"BT": 32}, num_warps=8)
    tuner = SimpleNamespace(keys=KEYS, cache={_key(192): selected})
    native = SimpleNamespace(layer_norm_gated_fwd_kernel=SimpleNamespace(fn=tuner))
    x = SimpleNamespace(is_cuda=True, dtype=torch.bfloat16, shape=(192, 128))
    sentinel = object()

    def stats(actual, eps, *, block_rows, num_warps):
        assert actual is x and eps == 1e-6
        assert (block_rows, num_warps) == (32, 8)
        return sentinel

    monkeypatch.setattr(qwen35_gated_norm_stats, "native_gated_rms_rstd", stats)
    assert _native_sigmoid_norm_statistics(native, x, x, x, 1e-6) == (None, sentinel)


from invariant_kernel.kernels.gdn.fla_backward import _fla_source

@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available() or not _fla_source(),
                    reason="CUDA and the pinned FLA source required")
@pytest.mark.parametrize("block_rows", [16, 32, 64])
@pytest.mark.parametrize("num_warps", [4, 8, 16])
def test_all_native_schedules_and_changed_input_graph(block_rows, num_warps):
    from invariant_kernel.kernels.gdn.fla_backward import get_fla_auxiliary_backward

    native = get_fla_auxiliary_backward("gated_norm")
    torch.manual_seed(37)
    x = torch.randn((1031, 128), device="cuda", dtype=torch.bfloat16)
    gate, y, weight = torch.ones_like(x), torch.empty_like(x), torch.ones(128, device="cuda", dtype=x.dtype)
    ref = torch.empty(1031, device="cuda")
    jit = native.layer_norm_gated_fwd_kernel.fn.fn
    def reference():
        jit[(triton.cdiv(1031, block_rows),)](
            x, gate, y, weight, None, None, None, None, ref, 1e-6, 1031,
            D=128, BT=block_rows, BD=128, NB=1, ACTIVATION="swish", IS_RMS_NORM=True,
            STORE_RESIDUAL_OUT=False, HAS_RESIDUAL=False, HAS_WEIGHT=True, HAS_BIAS=False,
            num_warps=num_warps)
        return ref
    actual = native_gated_rms_rstd(x, 1e-6, block_rows=block_rows, num_warps=num_warps)
    assert torch.equal(actual.view(torch.int32), reference().view(torch.int32))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = native_gated_rms_rstd(x, 1e-6, block_rows=block_rows, num_warps=num_warps)
    for scale in (0.01, 17.0):
        x.mul_(scale)
        graph.replay()
        assert torch.equal(actual.view(torch.int32), reference().view(torch.int32))
    wrong = native_gated_rms_rstd(x, 0.1, block_rows=block_rows, num_warps=num_warps)
    assert not torch.equal(wrong.view(torch.int32), actual.view(torch.int32))


@pytest.mark.gpu
@pytest.mark.skipif(
    not torch.cuda.is_available() or not _fla_source(),
    reason="CUDA and the pinned FLA source required",
)
@pytest.mark.parametrize("activation", ["swish", "sigmoid"])
def test_sm100_gdn_gated_rms_norm_backward_parity_and_graph(activation):
    from invariant_kernel.kernels.common.arch import is_sm100
    from invariant_kernel.kernels.gdn.gated_norm_stats import sm100_gdn_gated_rms_norm_backward
    from invariant_kernel.kernels.gdn.fla_backward import get_fla_auxiliary_backward

    if not is_sm100("cuda"):
        empty = torch.empty((0, 32, 128), device="cuda", dtype=torch.bfloat16)
        w_fp32 = torch.randn((128,), device="cuda", dtype=torch.float32)
        assert sm100_gdn_gated_rms_norm_backward(
            empty, empty, w_fp32, empty, 1e-6, activation=activation,
        ) is None
        return
    native = get_fla_auxiliary_backward("gated_norm")
    torch.manual_seed(113)

    # Empty edge case
    empty = torch.empty((0, 32, 128), device="cuda", dtype=torch.bfloat16)
    w_fp32 = torch.randn((128,), device="cuda", dtype=torch.float32)
    dx0, dg0, dw0 = sm100_gdn_gated_rms_norm_backward(
        empty, empty, w_fp32, empty, 1e-6, activation=activation,
    )
    assert dx0.shape == (0, 32, 128) and dg0.shape == (0, 32, 128)
    assert dw0.shape == (128,) and dw0.dtype == torch.float32 and dw0.abs().max().item() == 0.0

    # Non-multiple-of-64 rows, partial needs, and FLA parity
    x = torch.randn((1031, 128), device="cuda", dtype=torch.bfloat16)
    g = torch.randn((1031, 128), device="cuda", dtype=torch.bfloat16)
    dy = torch.randn((1031, 128), device="cuda", dtype=torch.bfloat16)
    ww = w_fp32.to(torch.bfloat16).contiguous()
    y_ref = torch.empty_like(x)
    rstd = torch.empty(1031, dtype=torch.float32, device="cuda")
    native.layer_norm_gated_fwd_kernel.fn.fn[(triton.cdiv(1031, 64),)](
        x=x,
        g=g,
        y=y_ref,
        w=ww,
        b=None,
        residual=None,
        residual_out=None,
        mean=None,
        rstd=rstd,
        eps=1e-6,
        T=1031,
        D=128,
        BT=64,
        BD=128,
        NB=1,
        ACTIVATION=activation,
        IS_RMS_NORM=True,
        STORE_RESIDUAL_OUT=False,
        HAS_RESIDUAL=False,
        HAS_WEIGHT=True,
        HAS_BIAS=False,
        num_warps=16,
    )
    ns = min(torch.cuda.get_device_properties(x.device).multi_processor_count, 1031)
    bs = triton.cdiv(1031, ns)
    dx_ref = torch.empty_like(x)
    dg_ref = torch.empty_like(g)
    dw_part_ref = torch.empty((ns, 128), dtype=torch.float32, device="cuda")
    native.layer_norm_gated_bwd_kernel.fn.fn[(ns,)](
        x=x,
        g=g,
        w=ww,
        b=None,
        y=None,
        dy=dy,
        dx=dx_ref,
        dg=dg_ref,
        dw=dw_part_ref,
        db=None,
        dresidual=None,
        dresidual_in=None,
        mean=None,
        rstd=rstd,
        T=1031,
        BS=bs,
        D=128,
        BT=64,
        BD=128,
        NB=1,
        ACTIVATION=activation,
        IS_RMS_NORM=True,
        STORE_DRESIDUAL=False,
        HAS_DRESIDUAL=False,
        HAS_WEIGHT=True,
        HAS_BIAS=False,
        RECOMPUTE_OUTPUT=False,
        num_warps=16,
    )
    dw_ref = dw_part_ref.sum(0).to(ww.dtype)
    dx, dg, dw = sm100_gdn_gated_rms_norm_backward(x, g, w_fp32, dy, 1e-6, activation=activation)
    assert torch.equal(dx.view(torch.int16), dx_ref.view(torch.int16))
    assert torch.equal(dg.view(torch.int16), dg_ref.view(torch.int16))
    cos_dw = torch.nn.functional.cosine_similarity(
        dw.float().view(1, -1), dw_ref.float().view(1, -1),
    ).item()
    assert cos_dw > 0.9999

    # Partial needs mask
    p_dx, p_dg, p_dw = sm100_gdn_gated_rms_norm_backward(
        x, g, w_fp32, dy, 1e-6, activation=activation, needs=(True, False, False),
    )
    assert p_dx is not None and p_dg is None and p_dw is None
    assert torch.equal(p_dx.view(torch.int16), dx.view(torch.int16))

    # Changed-input CUDA Graph capture & replay determinism
    xg, gg, dyg = x.clone(), g.clone(), dy.clone()
    _ = sm100_gdn_gated_rms_norm_backward(xg, gg, w_fp32, dyg, 1e-6, activation=activation)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        dxg, dgg, dwg = sm100_gdn_gated_rms_norm_backward(
            xg, gg, w_fp32, dyg, 1e-6, activation=activation,
        )
    xg.copy_(torch.randn_like(xg) * 1.4)
    gg.copy_(torch.randn_like(gg) - 0.5)
    dyg.copy_(torch.randn_like(dyg) * 0.8)
    graph.replay()
    torch.cuda.synchronize()
    dxe, dge, dwe = sm100_gdn_gated_rms_norm_backward(
        xg, gg, w_fp32, dyg, 1e-6, activation=activation,
    )
    assert torch.equal(dxg.view(torch.int16), dxe.view(torch.int16))
    assert torch.equal(dgg.view(torch.int16), dge.view(torch.int16))
    assert torch.equal(dwg.view(torch.int32), dwe.view(torch.int32))
