# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""Native SM100 D=256 zero-carrier split-K/V sparse backward for Qwen3.8 QSA.

No Parameters or activations are cached. Compilation is dynamic in B/S and
persisted to local NVMe via ``_cute_aot_cache``; each invocation allocates only
compact per-KV-group FP32 scratch (``2.125 KiB/tok``). First-order only.
"""
from __future__ import annotations

from .._cute_common import QWEN38_QSA_SUPPORTED_HEAD_PAIRS


def qsa_backward(q, k, v, out, dout, lse, routes, counts, *, scale: float = 1.0 / 16.0):
    import torch

    if q.ndim != 4 or q.shape[3] != 256:
        raise ValueError("QSA backward requires Q [B,S,Hq,256]")
    b, s, hq, _ = q.shape
    if s == 0 or b == 0:
        raise ValueError("QSA backward does not accept empty batch/sequence dimensions")
    if k.ndim != 4 or k.shape[:2] != (b, s) or k.shape[3] != 256 or v.shape != k.shape:
        raise ValueError("QSA backward requires split K/V [B,S,Hkv,256]")
    hkv = k.shape[2]
    if (hq, hkv) not in QWEN38_QSA_SUPPORTED_HEAD_PAIRS:
        raise ValueError(
            f"QSA backward unsupported head pair ({hq}, {hkv}); expected (24, 2), (16, 2), (8, 1), or (6, 1)"
        )
    if routes.shape != (b, s, 2051) or counts.shape != (b, s):
        raise ValueError("QSA backward requires route width 2051 and per-row counts")
    from ....common.arch import is_sm100

    if not is_sm100(q.device):
        raise ValueError("QSA CuTe backward requires B200/SM100")
    if out.shape != q.shape or dout.shape != q.shape or lse.shape != q.shape[:-1]:
        raise ValueError("QSA backward O/dO/LSE shape mismatch")
    if any(t.dtype != torch.bfloat16 or t.device != q.device for t in (q, k, v, out, dout)):
        raise ValueError("QSA backward requires BF16 activations on one CUDA device")
    if lse.dtype != torch.float32 or lse.device != q.device:
        raise ValueError("QSA backward requires FP32 natural-log LSE")
    if any(t.dtype != torch.int32 or t.device != q.device for t in (routes, counts)):
        raise ValueError("QSA backward requires CUDA int32 routes/counts")
    if s == 1:
        dv = dout.reshape(b, 1, hkv, hq // hkv, 256).float().sum(3).to(v.dtype)
        return torch.zeros_like(q), torch.zeros_like(k), dv * (counts > 0)[..., None, None]
    from ._bridge import run_qsa_d256_backward

    return run_qsa_d256_backward(q, k, v, out, dout, lse, routes, counts, scale=scale)
