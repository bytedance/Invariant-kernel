# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU unit tests and SM100 GPU negative-control self-tests for the generic
context-differential ``at::native::`` silent-eager-fallback profiler gate.
"""

from __future__ import annotations

import gc
import inspect
from types import SimpleNamespace

import pytest
import torch
from torch.autograd import DeviceType

from _abi.tiny_models import GEMMA4_TINY_SPEC, REGISTERED_SPECS
from _shared.loaders import load_test_module

e2e_lifecycle = load_test_module("verl/test_e2e_tiny_model_lifecycle.py")


def _ev(name: str, count: int, *, device_type: DeviceType = DeviceType.CUDA) -> SimpleNamespace:
    return SimpleNamespace(key=name, count=count, device_type=device_type)


# ---------------------------------------------------------------------------
# Fast CPU Contract Self-Tests (run under default `pytest --contract`)
# ---------------------------------------------------------------------------


def test_count_native_cuda_launches_filters_device_type_and_namespace() -> None:
    events = [
        _ev("void at::native::vectorized_elementwise_kernel<8, add>", 12, device_type=DeviceType.CUDA),
        _ev("void at::native::vectorized_elementwise_kernel<8, add>", 3, device_type=DeviceType.CUDA),
        _ev("void at::native::reduce_kernel<512>", 5, device_type=DeviceType.CUDA),
        _ev("void at::native::ignored_zero_count", 0, device_type=DeviceType.CUDA),
        # Non-at::native:: CUDA kernels (custom SM100 Triton / CuTe / cuBLAS) must not be counted.
        _ev("sm100_rms_norm_fwd_kernel", 40, device_type=DeviceType.CUDA),
        _ev("nvjet_tst_128x128_bf16", 30, device_type=DeviceType.CUDA),
        # CPU events mentioning at::native:: must never be counted.
        _ev("at::native::vectorized_elementwise_kernel<cpu>", 99, device_type=DeviceType.CPU),
        _ev("aten::add", 50, device_type=DeviceType.CPU),
    ]
    total, counts = e2e_lifecycle.count_native_cuda_launches(events)
    assert total == 20
    assert counts == {
        "void at::native::vectorized_elementwise_kernel<8, add>": 15,
        "void at::native::reduce_kernel<512>": 5,
    }


def test_assert_no_silent_eager_fallback_exact_budget_boundary() -> None:
    counts_a = {
        "void at::native::kernel_a": 80,
        "void at::native::kernel_b": 40,
    }
    # N_A = 120 -> int(120 * 1.15) + 5 == 143 (exact in IEEE-754 float64).
    expected_limit = int(120 * 1.15) + 5
    assert expected_limit == 143

    n_a, n_b, limit = e2e_lifecycle.assert_no_silent_eager_fallback(
        counts_a,
        {"void at::native::kernel_a": 80, "void at::native::kernel_b": 40},
        label="matched",
    )
    assert (n_a, n_b, limit) == (120, 120, expected_limit)

    n_a, n_b, limit = e2e_lifecycle.assert_no_silent_eager_fallback(
        counts_a,
        {"void at::native::kernel_a": 103, "void at::native::kernel_b": 40},
        label="at_boundary",
    )
    assert (n_a, n_b, limit) == (120, 143, expected_limit)

    with pytest.raises(AssertionError) as exc_info:
        e2e_lifecycle.assert_no_silent_eager_fallback(
            counts_a,
            {"void at::native::kernel_a": 104, "void at::native::kernel_b": 40},
            label="over_by_one",
        )
    msg = str(exc_info.value)
    assert "over_by_one" in msg
    assert "N_A=120" in msg
    assert "N_B=144" in msg
    assert f"= {expected_limit}" in msg
    assert "void at::native::kernel_a" in msg


def test_assert_no_silent_eager_fallback_fails_with_sorted_diff_report() -> None:
    events_a = [
        _ev("void at::native::fill_kernel", 4),
        _ev("void at::native::copy_kernel", 6),
        _ev("void at::native::unchanged_kernel", 10),
        _ev("void at::native::shrunk_kernel", 5),
        _ev("custom_fused_sm100_kernel", 200),
    ]
    events_b = [
        _ev("void at::native::fill_kernel", 12),      # +8
        _ev("void at::native::copy_kernel", 26),      # +20
        _ev("void at::native::unchanged_kernel", 10), #  0
        _ev("void at::native::shrunk_kernel", 2),     # -3
        _ev("void at::native::cat_kernel", 14),       # +14
        _ev("custom_fused_sm100_kernel", 200),
    ]
    _, counts_a = e2e_lifecycle.count_native_cuda_launches(events_a)
    _, counts_b = e2e_lifecycle.count_native_cuda_launches(events_b)

    with pytest.raises(AssertionError) as exc_info:
        e2e_lifecycle.assert_no_silent_eager_fallback(
            counts_a, counts_b, label="synthetic_fallback"
        )
    msg = str(exc_info.value)
    assert "N_A=25" in msg
    assert "N_B=64" in msg
    assert "void at::native::copy_kernel" in msg
    assert "void at::native::cat_kernel" in msg
    assert "void at::native::fill_kernel" in msg
    assert "void at::native::unchanged_kernel" not in msg
    assert "void at::native::shrunk_kernel" not in msg
    # Verify descending delta order: copy (+20) before cat (+14) before fill (+8).
    assert (
        msg.index("void at::native::copy_kernel")
        < msg.index("void at::native::cat_kernel")
        < msg.index("void at::native::fill_kernel")
    )


def test_profiler_gate_is_generic_and_specs_are_declarative() -> None:
    """Confirm zero hardcoded model/operator names in the generic profiler gate helpers."""
    for fn in (
        e2e_lifecycle.count_native_cuda_launches,
        e2e_lifecycle.format_native_launch_diff,
        e2e_lifecycle.assert_no_silent_eager_fallback,
        e2e_lifecycle.build_context_differential_batches,
    ):
        src = inspect.getsource(fn)
        for forbidden in ("qwen35", "qwen38", "gemma4", "rope", "swiglu", "rmsnorm", "head"):
            assert forbidden not in src.lower(), (
                f"{fn.__name__} must stay 100% generic (found {forbidden!r})"
            )

    assert REGISTERED_SPECS
    for spec in REGISTERED_SPECS:
        assert isinstance(spec.use_remove_padding, bool), (
            f"{spec.name}: TinyModelSpec.use_remove_padding must be a bool"
        )
        assert spec.scoring_kwarg, f"{spec.name}: missing TinyModelSpec.scoring_kwarg"
        assert spec.scoring_result_key, f"{spec.name}: missing TinyModelSpec.scoring_result_key"


# ---------------------------------------------------------------------------
# SM100 GPU Negative-Control Self-Test (proves real silent fallbacks fail gate)
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.stack
@pytest.mark.full
def test_gpu_negative_control_injected_eager_fallback_fails_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Inject real fast-path guard regressions on Gemma 4 and verify the generic gate FAILS."""
    if not GEMMA4_TINY_SPEC.is_available():
        pytest.skip("gemma4 upstream model classes are not available")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")

    major, _ = torch.cuda.get_device_capability(0)
    if major < 10:
        pytest.skip("SM100/B200 GPU required")

    from invariant_kernel.integrations.transformers.gemma4 import (
        direct_rope,
        fused_attention_glue,
        fused_head,
        invariant_rope,
    )

    e2e_lifecycle._apply_lifecycle_cache_env(monkeypatch)
    device = torch.device("cuda:0")
    model, cfg = e2e_lifecycle.build_prepared_tiny_training_model(GEMMA4_TINY_SPEC, device)
    try:
        # Control 1: Broadcast cos/sin (1, S, D) guard regression (reproduces real pre-9840b6c
        # silent eager RoPE fallback on B=2 broadcast position_ids while B=1 Context A stays fast).
        orig_can_fuse = fused_attention_glue._can_use_fused_attention
        orig_supports_direct = direct_rope._supports_direct
        orig_invariant_rope = invariant_rope._gemma4_invariant_apply_rotary_pos_emb

        def _reject_broadcast_fused_attn(mod, hs, pe, pkv, kw):
            if isinstance(pe, (tuple, list)) and len(pe) == 2 and pe[0].shape[0] != hs.shape[0]:
                return False
            return orig_can_fuse(mod, hs, pe, pkv, kw)

        def _reject_broadcast_direct_rope(x, cos, sin, unsqueeze_dim):
            if cos.shape[0] != x.shape[0]:
                return False
            return orig_supports_direct(x, cos, sin, unsqueeze_dim)

        def _reject_broadcast_invariant_rope(x, cos, sin, unsqueeze_dim=1):
            if cos.shape[0] != x.shape[0]:
                return invariant_rope._ORIGINAL_APPLY_ROTARY(
                    x, cos, sin, unsqueeze_dim=unsqueeze_dim
                )
            return orig_invariant_rope(x, cos, sin, unsqueeze_dim=unsqueeze_dim)

        import dataclasses

        dense_gemma4_spec = dataclasses.replace(GEMMA4_TINY_SPEC, use_remove_padding=False)
        with monkeypatch.context() as mp:
            mp.setattr(
                fused_attention_glue,
                "_can_use_fused_attention",
                _reject_broadcast_fused_attn,
            )
            mp.setattr(direct_rope, "_supports_direct", _reject_broadcast_direct_rope)
            mp.setattr(
                invariant_rope,
                "_gemma4_invariant_apply_rotary_pos_emb",
                _reject_broadcast_invariant_rope,
            )
            with pytest.raises(AssertionError) as rope_exc:
                e2e_lifecycle.run_tiny_model_eager_fallback_check(
                    dense_gemma4_spec, device=device, model=model, cfg=cfg
                )
        rope_msg = str(rope_exc.value)
        assert "Silent eager fallback detected" in rope_msg
        assert "at::native::" in rope_msg

        # Control 2: Missing outer torch.autocast guard regression on fused_head._scoring_vjp
        # (reproduces real pre-9840b6c silent eager VJP fallback under VeOmni FSDP2 BF16).
        orig_scoring_vjp = fused_head._scoring_vjp

        def _autocast_only_scoring_vjp(
            logits,
            labels,
            temperatures,
            softcap,
            entropy,
            sum_pi_squared,
            gradients,
            autocast_options,
            *,
            out=None,
            row_chunk=128,
            workspace=None,
        ):
            if autocast_options == (True, torch.bfloat16):
                return orig_scoring_vjp(
                    logits,
                    labels,
                    temperatures,
                    softcap,
                    entropy,
                    sum_pi_squared,
                    gradients,
                    autocast_options,
                    out=out,
                    row_chunk=row_chunk,
                    workspace=workspace,
                )
            return fused_head._autograd_scoring_vjp(
                logits,
                labels,
                temperatures,
                softcap,
                entropy,
                sum_pi_squared,
                gradients,
                autocast_options,
            )

        with monkeypatch.context() as mp:
            mp.setattr(fused_head, "_scoring_vjp", _autocast_only_scoring_vjp)
            with pytest.raises(AssertionError) as head_exc:
                e2e_lifecycle.run_tiny_model_eager_fallback_check(
                    dense_gemma4_spec, device=device, model=model, cfg=cfg
                )
        head_msg = str(head_exc.value)
        assert "Silent eager fallback detected" in head_msg
        assert "at::native::" in head_msg
    finally:
        model.zero_grad(set_to_none=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
