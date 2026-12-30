# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Fail-closed CUDA capability checks for the public kernel package."""

from __future__ import annotations
from invariant_kernel.kernels.common.arch import (
    UnsupportedArchitectureError,
    get_arch_profile,
    registered_sms,
    sm_capability,
)

from typing import Any

import torch


TARGET_CUDA_SM = 100
BLACKWELL_CUDA_SMS: frozenset[int] = frozenset({100, 103})
SUPPORTED_CUDA_SMS: frozenset[int] = registered_sms()


def _device_index(device: torch.device | str | int | None = None) -> int:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available; invariant kernels require CUDA")
    if device is None:
        return int(torch.cuda.current_device())
    if isinstance(device, int):
        return int(device)
    resolved = torch.device(device)
    if resolved.type != "cuda":
        raise RuntimeError(f"invariant kernels require CUDA, got {resolved}")
    return (
        int(torch.cuda.current_device())
        if resolved.index is None
        else int(resolved.index)
    )


def effective_cuda_sm(device: torch.device | str | int | None = None) -> int:
    """Return the actual device capability; diagnostic overrides are forbidden."""
    major, minor = sm_capability(_device_index(device))
    return int(major) * 10 + int(minor)


def require_supported_cuda_device(
    device: torch.device | str | int | None = None,
    *,
    allowed_sms: frozenset[int] | tuple[int, ...] | None = None,
) -> dict[str, Any]:
    """Return actual device identity or reject anything outside ``allowed_sms``.

    Defaults to Blackwell SM100/SM103 (intersected with registered profiles) so
    registering a new architecture plugin (e.g. SM90) never silently bypasses
    fail-closed guards in SM100-only kernels. Multi-arch callers can pass
    ``allowed_sms=registered_sms()`` explicitly.
    """
    index = _device_index(device)
    sm = effective_cuda_sm(index)
    allowed = (
        frozenset(int(s) for s in allowed_sms)
        if allowed_sms is not None
        else (BLACKWELL_CUDA_SMS & registered_sms())
    )
    if sm not in allowed:
        labels = ", ".join(f"sm_{s}" for s in sorted(allowed))
        raise UnsupportedArchitectureError(
            f"invariant kernels support only CUDA architectures ({labels}); "
            f"detected cuda:{index} ({torch.cuda.get_device_name(index)}, sm_{sm})",
            current_sm=sm,
            supported_sms=tuple(sorted(allowed)),
        )
    return {
        "index": index,
        "name": torch.cuda.get_device_name(index),
        "sm": sm,
        "supported": True,
    }


def select_gqa_kernel_config(
    phase: str,
    *,
    device: torch.device | str | int | None = None,
    head_dim: int,
    n_q_heads: int,
    n_kv_heads: int,
    seq_len: int | None = None,
    batch: int = 1,
    grid_dependent_dkv: bool = True,
) -> dict[str, Any]:
    """Select the production SM100 launch parameters used by training backward."""
    dev_info = require_supported_cuda_device(device)
    sm = int(dev_info["sm"])
    phase = phase.strip().lower()
    if phase not in {"backward_dq", "backward_dkv"}:
        raise ValueError("phase must be 'backward_dq' or 'backward_dkv'")

    D = int(head_dim)
    H_Q = int(n_q_heads)
    H_KV = int(n_kv_heads)
    expected_heads = {256: (16, 8), 512: (16, 2)}
    if D not in expected_heads or (H_Q, H_KV) != expected_heads[D]:
        raise ValueError(
            "training attention selector supports only the Gemma 4 26B-A4B "
            f"shapes, got D={D}, H_Q={H_Q}, H_KV={H_KV}"
        )

    prof = get_arch_profile(sm)
    config: dict[str, Any] = {
        "phase": phase,
        "sm": sm,
        "arch": f"sm_{sm}",
        "architecture": prof.label if prof is not None else f"sm_{sm}",
        "head_dim": D,
        "n_q_heads": H_Q,
        "n_kv_heads": H_KV,
        "gqa_ratio": H_Q // H_KV,
        "batch": int(batch),
    }
    if seq_len is not None:
        config["seq_len"] = int(seq_len)

    if phase == "backward_dq":
        if D == 512:
            config.update(
                BLOCK_Q=32,
                BLOCK_KV=64,
                num_warps=4,
                num_stages=2,
                profile="backward_dq_d512_sm100_measured",
            )
        else:
            config.update(
                BLOCK_Q=128,
                BLOCK_KV=32,
                num_warps=8,
                num_stages=2,
                profile="backward_dq_d256_sm100_measured",
            )
        return config

    if D == 512:
        config.update(
            BLOCK_KV=32,
            BLOCK_Q=16,
            num_warps=8,
            num_stages=1,
            profile="backward_dkv_d512_sm100_measured",
        )
        return config

    if grid_dependent_dkv:
        if seq_len is None:
            raise ValueError("seq_len is required for grid-dependent D256 dKV config")
        grid_at_bkv64 = ((int(seq_len) + 63) // 64) * int(batch) * H_KV
        if grid_at_bkv64 >= 128 or grid_at_bkv64 <= 16:
            config.update(
                BLOCK_KV=64,
                BLOCK_Q=128,
                num_warps=8,
                num_stages=1,
                grid_at_bkv64=grid_at_bkv64,
                profile="backward_dkv_d256_grid_big_tile",
            )
        else:
            config.update(
                BLOCK_KV=32,
                BLOCK_Q=64,
                num_warps=4,
                num_stages=2,
                grid_at_bkv64=grid_at_bkv64,
                profile="backward_dkv_d256_grid_mid_sm100",
            )
    else:
        config.update(
            BLOCK_KV=64,
            BLOCK_Q=128,
            num_warps=8,
            num_stages=1,
            profile="backward_dkv_d256_static_big_tile",
        )
    return config


__all__ = [
    "BLACKWELL_CUDA_SMS",
    "SUPPORTED_CUDA_SMS",
    "TARGET_CUDA_SM",
    "effective_cuda_sm",
    "require_supported_cuda_device",
    "select_gqa_kernel_config",
]
