# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Contract & unit tests for DeepSeek-V4.1 EP streaming ``save_x_uniq`` token cap."""

from __future__ import annotations

import pytest
import torch

from invariant_kernel.kernels.common.moe import ep_all2all as _ep_all2all

_GIB = 1024 ** 3


def test_dsv41_ep_save_uniq_cap_policy_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify 1M ``save_x_uniq`` cap applies strictly to >=140 GiB FP8 K<=6 while preserving 655360 base."""
    assert _ep_all2all._STREAM_MAX_SAVE_UNIQ_TOKENS == 655360
    assert _ep_all2all._STREAM_MAX_SAVE_UNIQ_TOKENS_FP8_K6 == 1048576

    # DeepSeek-V4.1 (K=6, FP8 forward+backward) on B200 (~178 GiB) -> 1,048,576 (131072 * 8)
    assert (
        _ep_all2all._effective_stream_max_save_uniq_tokens(
            fp8_w8a8=True,
            fp8_backward=True,
            top_k=6,
            total_memory_bytes=178 * _GIB,
        )
        == 1048576
    )
    # Boundary at exactly 140 GiB and K<=6 (e.g., K=4)
    assert (
        _ep_all2all._effective_stream_max_save_uniq_tokens(
            fp8_w8a8=True,
            fp8_backward=True,
            top_k=4,
            total_memory_bytes=140 * _GIB,
        )
        == 1048576
    )

    # K > 6 (GLM-5.3 / Inkling-2 / Qwen3.5) stays strictly at 655360
    for top_k in (7, 8, 10):
        assert (
            _ep_all2all._effective_stream_max_save_uniq_tokens(
                fp8_w8a8=True,
                fp8_backward=True,
                top_k=top_k,
                total_memory_bytes=178 * _GIB,
            )
            == 655360
        )

    # BF16 forward or STE backward stays strictly at 655360
    for fp8_fwd, fp8_bwd in ((False, False), (True, False), (False, True)):
        assert (
            _ep_all2all._effective_stream_max_save_uniq_tokens(
                fp8_w8a8=fp8_fwd,
                fp8_backward=fp8_bwd,
                top_k=6,
                total_memory_bytes=178 * _GIB,
            )
            == 655360
        )

    # Smaller-HBM devices (< 140 GiB, e.g., 80 GiB H100/A100) and CPU stay at 655360
    assert (
        _ep_all2all._effective_stream_max_save_uniq_tokens(
            fp8_w8a8=True,
            fp8_backward=True,
            top_k=6,
            total_memory_bytes=80 * _GIB,
        )
        == 655360
    )
    assert (
        _ep_all2all._effective_stream_max_save_uniq_tokens(
            fp8_w8a8=True,
            fp8_backward=True,
            top_k=6,
            device=torch.device("cpu"),
        )
        == 655360
    )

    # Explicit monkeypatch of _STREAM_MAX_SAVE_UNIQ_TOKENS (used by recompute-in-backward tests)
    # must always take precedence over the FP8 K<=6 cap.
    monkeypatch.setattr(_ep_all2all, "_STREAM_MAX_SAVE_UNIQ_TOKENS", 64)
    assert (
        _ep_all2all._effective_stream_max_save_uniq_tokens(
            fp8_w8a8=True,
            fp8_backward=True,
            top_k=6,
            total_memory_bytes=178 * _GIB,
        )
        == 64
    )


def test_dsv41_ep_save_uniq_cap_active_device() -> None:
    """Verify real CUDA device HBM query when a GPU is present (or CPU fallback otherwise)."""
    if not torch.cuda.is_available():
        assert (
            _ep_all2all._effective_stream_max_save_uniq_tokens(
                fp8_w8a8=True,
                fp8_backward=True,
                top_k=6,
                device=None,
            )
            == 655360
        )
        return
    dev = torch.device("cuda", torch.cuda.current_device())
    total_mem = int(torch.cuda.get_device_properties(dev).total_memory)
    expected = 1048576 if total_mem >= 140 * _GIB else 655360
    assert (
        _ep_all2all._effective_stream_max_save_uniq_tokens(
            fp8_w8a8=True,
            fp8_backward=True,
            top_k=6,
            device=dev,
        )
        == expected
    )
    assert (
        _ep_all2all._effective_stream_max_save_uniq_tokens(
            fp8_w8a8=True,
            fp8_backward=True,
            top_k=8,
            device=dev,
        )
        == 655360
    )
