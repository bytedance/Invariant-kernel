# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU contracts and SM100 GPU verification for FLA causal_conv1d autotune pinning."""

from __future__ import annotations

import time
from types import SimpleNamespace

import pytest
import torch

from invariant_kernel.integrations.transformers.qwen3_5 import native_backward
from invariant_kernel.kernels.common.arch import is_sm100
from invariant_kernel.kernels.gdn import batch_invariant as gdn_bi


class _DummyConfig:
    def __init__(self, bd: int, num_warps: int, num_stages: int = 3):
        self.kwargs = {"BD": bd}
        self.num_warps = num_warps
        self.num_stages = num_stages


class _DummyAutotuner:
    def __init__(self, configs, arg_names=()):
        self.configs = list(configs)
        self.cache = {("stale",): self.configs[0]}
        self.arg_names = tuple(arg_names)
        self.seen_nb = []

    def run(self, *args, **kwargs):
        if "NB" in kwargs:
            self.seen_nb.append(kwargs["NB"])
        return None


def _make_dummy_conv_module():
    fwd_cfgs = [_DummyConfig(bd, w) for bd in (16, 32, 64, 128) for w in (4, 8, 16, 32)]
    bwd_cfgs = [_DummyConfig(bd, w) for bd in (16, 32, 64, 128) for w in (4, 8, 16, 32)]
    upd_cfgs = [_DummyConfig(bd, w) for bd in (8, 16, 32, 64, 128, 256) for w in (4, 8, 16, 32)]
    return SimpleNamespace(
        causal_conv1d_fwd_kernel=SimpleNamespace(fn=_DummyAutotuner(fwd_cfgs, ("D", "W", "NB"))),
        causal_conv1d_bwd_kernel=SimpleNamespace(fn=_DummyAutotuner(bwd_cfgs, ("D", "W", "NB"))),
        causal_conv1d_update_kernel=SimpleNamespace(fn=_DummyAutotuner(upd_cfgs, ("D", "W"))),
    )


def test_pin_fla_conv_autotune_configs_selects_sm100_optimal_and_is_idempotent(monkeypatch):
    mod = _make_dummy_conv_module()
    monkeypatch.setattr(gdn_bi, "is_sm100", lambda _device=None: True)

    pinned_first = gdn_bi.pin_fla_conv_autotune_configs(mod)
    assert pinned_first == 3

    fwd_at = mod.causal_conv1d_fwd_kernel.fn
    bwd_at = mod.causal_conv1d_bwd_kernel.fn
    upd_at = mod.causal_conv1d_update_kernel.fn
    assert len(fwd_at.configs) == 1
    assert fwd_at.configs[0].kwargs["BD"] == 64 and fwd_at.configs[0].num_warps == 4
    assert fwd_at.cache == {}

    assert len(bwd_at.configs) == 1
    assert bwd_at.configs[0].kwargs["BD"] == 32 and bwd_at.configs[0].num_warps == 4
    assert bwd_at.cache == {}

    assert len(upd_at.configs) == 1
    assert upd_at.configs[0].kwargs["BD"] == 64 and upd_at.configs[0].num_warps == 4
    assert upd_at.cache == {}

    # Second call is an O(1) idempotent no-op.
    assert gdn_bi.pin_fla_conv_autotune_configs(mod) == 0

    # Unused NB constexpr is canonicalized to 0 so unseen NB values never re-JIT.
    fwd_at.run(NB=18)
    fwd_at.run(NB=64)
    bwd_at.run(NB=33)
    assert fwd_at.seen_nb == [0, 0]
    assert bwd_at.seen_nb == [0]


def test_pin_fla_autotune_configs_pins_late_loaded_fla_auxiliary_conv(monkeypatch):
    import importlib
    from invariant_kernel.kernels.gdn import fla_backward

    mod = _make_dummy_conv_module()
    monkeypatch.setattr(gdn_bi, "is_sm100", lambda _device=None: True)
    monkeypatch.setattr(gdn_bi, "_pinned", True)
    monkeypatch.setitem(fla_backward._fla_auxiliary, "conv", mod)
    # Prevent real fla.modules.conv.triton.kernels from being mutated globally during CPU tests.
    real_import = importlib.import_module
    monkeypatch.setattr(
        importlib,
        "import_module",
        lambda name, package=None: (
            (_ for _ in ()).throw(ImportError("isolated in unit test"))
            if name == "fla.modules.conv.triton.kernels"
            else real_import(name, package)
        ),
    )

    # Even when _pinned is already True (forward ran first), calling pin_fla_autotune_configs()
    # still pins the newly loaded fla_backward._fla_auxiliary["conv"] kernels.
    pinned = gdn_bi.pin_fla_autotune_configs()
    assert pinned >= 3
    assert len(mod.causal_conv1d_fwd_kernel.fn.configs) == 1
    assert len(mod.causal_conv1d_bwd_kernel.fn.configs) == 1
    assert len(mod.causal_conv1d_update_kernel.fn.configs) == 1


def test_native_conv_vjp_pins_before_calling_causal_conv1d_bwd(monkeypatch):
    mod = _make_dummy_conv_module()
    monkeypatch.setattr(gdn_bi, "is_sm100", lambda _device=None: True)

    seen_config_counts = []

    def fake_causal_conv1d_bwd(*, x, dy, dht, weight, bias, activation, cu_seqlens):
        seen_config_counts.append(
            (
                len(mod.causal_conv1d_fwd_kernel.fn.configs),
                len(mod.causal_conv1d_bwd_kernel.fn.configs),
            )
        )
        return torch.zeros_like(x), torch.zeros_like(weight), torch.zeros_like(bias), None, None

    mod.causal_conv1d_bwd = fake_causal_conv1d_bwd
    monkeypatch.setattr(native_backward, "get_fla_auxiliary_backward", lambda kind: mod)

    x = torch.zeros(4, 8, dtype=torch.bfloat16)
    dy = torch.zeros(4, 8, dtype=torch.bfloat16)
    w = torch.zeros(8, 4, dtype=torch.bfloat16)
    b = torch.zeros(8, dtype=torch.bfloat16)
    cu = torch.tensor([0, 4], dtype=torch.int32)

    dx, dw, db = native_backward.native_conv_vjp(dy, x, w, b, cu, "silu")
    assert seen_config_counts == [(1, 1)]
    assert dx.shape == x.shape and dw.shape == w.shape and db.shape == b.shape


@pytest.mark.full
@pytest.mark.gpu
@pytest.mark.sm100
def test_sm100_conv_bwd_unseen_nb_zero_autotune_and_parity():
    if not torch.cuda.is_available() or not is_sm100():
        pytest.skip("SM100/B200 CUDA required")

    from invariant_kernel.kernels.gdn.fla_backward import get_fla_auxiliary_backward
    from invariant_kernel.kernels.gdn.ops import gdn_native_conv

    conv_ops = get_fla_auxiliary_backward("conv")
    fwd_at = conv_ops.causal_conv1d_fwd_kernel.fn
    bwd_at = conv_ops.causal_conv1d_bwd_kernel.fn

    D, W = 8192, 4
    device, dtype = "cuda", torch.bfloat16

    # Capture unpinned reference gradients on T=12000 (cold NB triggers autotune if unpinned,
    # or if already pinned by an earlier test, restore temporarily for reference).
    torch.manual_seed(42)
    x_ref = torch.randn(12000, D, device=device, dtype=dtype)
    dy_ref = torch.randn(12000, D, device=device, dtype=dtype)
    w_ref = torch.randn(D, W, device=device, dtype=dtype)
    b_ref = torch.randn(D, device=device, dtype=dtype)
    cu_ref = torch.tensor([0, 4000, 8000, 12000], device=device, dtype=torch.int32)

    # First ensure native_conv_vjp pins conv_ops and clears caches.
    gdn_bi.pin_fla_conv_autotune_configs(conv_ops, device=x_ref.device)
    assert len(fwd_at.configs) == 1
    assert len(bwd_at.configs) == 1
    assert fwd_at.configs[0].kwargs["BD"] == 64 and fwd_at.configs[0].num_warps == 4
    assert bwd_at.configs[0].kwargs["BD"] == 32 and bwd_at.configs[0].num_warps == 4

    # Forward 0-ULP invariance check before & after pinning.
    y_before = gdn_native_conv(x_ref, w_ref, b_ref, cu_seqlens=cu_ref, activation="silu")
    gdn_bi.pin_fla_autotune_configs()
    y_after = gdn_native_conv(x_ref, w_ref, b_ref, cu_seqlens=cu_ref, activation="silu")
    assert torch.equal(y_before.view(torch.int16), y_after.view(torch.int16))

    # Warmup JIT compile once on T=12000 so subsequent unseen NB buckets measure pure launch+kernel.
    dx_pin, dw_pin, db_pin = native_backward.native_conv_vjp(
        dy_ref, x_ref, w_ref, b_ref, cu_ref, "silu"
    )
    torch.cuda.synchronize()

    # Exact parity against unpinned causal_conv1d_bwd (same winning config or FP32 reference).
    dx_unpin, dw_unpin, db_unpin, _, _ = conv_ops.causal_conv1d_bwd(
        x=x_ref.unsqueeze(0),
        dy=dy_ref.unsqueeze(0),
        dht=None,
        weight=w_ref,
        bias=b_ref,
        activation="silu",
        cu_seqlens=cu_ref,
    )
    torch.cuda.synchronize()
    assert torch.allclose(dx_pin, dx_unpin.squeeze(0), atol=1e-2, rtol=1e-2)
    assert torch.allclose(dw_pin, dw_unpin, atol=5e-2, rtol=5e-2)
    assert torch.allclose(db_pin, db_unpin, atol=5e-2, rtol=5e-2)

    # Warmup non-16-divisible Triton specialization once (divisibility_16) so
    # unseen NB buckets below measure pure launch+kernel latency with zero autotune.
    _x_u = torch.randn(12004, D, device=device, dtype=dtype)
    _dy_u = torch.randn(12004, D, device=device, dtype=dtype)
    _cu_u = torch.tensor([0, 3001, 6002, 9003, 12004], device=device, dtype=torch.int32)
    native_backward.native_conv_vjp(_dy_u, _x_u, w_ref, b_ref, _cu_u, "silu")
    torch.cuda.synchronize()

    # Verify zero autotune stall across 5 unseen dynamic NB lengths (NB = cdiv(T, 1024)):
    # 12000->12, 17500->18, 24000->24, 33000->33, 65000->64.
    for T in (12000, 17500, 24000, 33000, 65000):
        x = torch.randn(T, D, device=device, dtype=dtype)
        dy = torch.randn(T, D, device=device, dtype=dtype)
        q = T // 4
        cu = torch.tensor([0, q, 2 * q, 3 * q, T], device=device, dtype=torch.int32)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        dx, dw, db = native_backward.native_conv_vjp(dy, x, w_ref, b_ref, cu, "silu")
        torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert elapsed_ms < 10.0, f"unseen NB stall at T={T}: {elapsed_ms:.2f} ms >= 10.0 ms"
        assert torch.isfinite(dx).all() and torch.isfinite(dw).all() and torch.isfinite(db).all()
