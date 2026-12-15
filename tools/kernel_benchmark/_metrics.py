# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Bounded, full-population byte and numerical tensor comparison helpers."""

from __future__ import annotations

import json
import math
from typing import Any


def byte_metrics(actual: Any, expected: Any) -> dict[str, Any]:
    import torch

    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        return {
            "exact": False,
            "shape_dtype_match": False,
            "actual_shape": list(actual.shape),
            "expected_shape": list(expected.shape),
            "actual_dtype": str(actual.dtype),
            "expected_dtype": str(expected.dtype),
        }
    a = actual.detach().contiguous().view(torch.uint8).reshape(-1)
    b = expected.detach().contiguous().view(torch.uint8).reshape(-1)
    equal, first = 0, None
    for start in range(0, a.numel(), 1 << 22):
        mask = a[start : start + (1 << 22)] == b[start : start + (1 << 22)]
        equal += int(mask.sum().item())
        if first is None and not bool(mask.all()):
            offset = int((~mask).nonzero()[0].item())
            first = {
                "byte_index": start + offset,
                "actual": int(a[start + offset]),
                "expected": int(b[start + offset]),
            }
    return {
        "exact": equal == a.numel(),
        "shape_dtype_match": True,
        "equal": equal,
        "total": a.numel(),
        "unit": "bytes",
        "first_mismatch": first,
    }


def numerical_metrics(actual: Any, expected: Any) -> dict[str, Any]:
    import torch

    if actual.shape != expected.shape:
        raise ValueError(f"comparison shape mismatch: {actual.shape} != {expected.shape}")
    a, b = actual.detach().reshape(-1), expected.detach().reshape(-1)
    sae = dot = aa = bb = 0.0
    maximum, maximum_index, finite = 0.0, None, True
    for start in range(0, a.numel(), 1 << 20):
        x = a[start : start + (1 << 20)].double()
        y = b[start : start + (1 << 20)].double()
        valid = bool((torch.isfinite(x) & torch.isfinite(y)).all())
        finite = finite and valid
        diff = (x - y).abs()
        sae += float(diff.sum())
        dot += float((x * y).sum())
        aa += float((x * x).sum())
        bb += float((y * y).sum())
        if diff.numel():
            mx, ix = diff.max(0)
            if float(mx) > maximum:
                maximum, maximum_index = float(mx), start + int(ix)
    # Zero-vs-zero is correct; a zero vector against a nonzero vector is not.
    cosine = dot / math.sqrt(aa * bb) if aa and bb else (1.0 if aa == bb == 0 else 0.0)
    return {
        "mae": sae / max(a.numel(), 1),
        "cosine": min(1.0, cosine),
        "finite": finite,
        "max_abs": maximum,
        "max_abs_index": maximum_index,
        "count": a.numel(),
        "actual_l2": math.sqrt(aa),
        "expected_l2": math.sqrt(bb),
    }


def require_numerical(
    actual: Any,
    expected: Any,
    *,
    mae: float,
    cosine: float,
    label: str,
) -> dict[str, Any]:
    metrics = numerical_metrics(actual, expected)
    metrics.update(label=label, thresholds={"mae": mae, "cosine": cosine})
    metrics["passed"] = (
        metrics["finite"]
        and math.isfinite(metrics["mae"])
        and metrics["mae"] <= mae
        and metrics["cosine"] >= cosine
    )
    if not metrics["passed"]:
        raise AssertionError(json.dumps(metrics, allow_nan=True))
    return metrics


__all__ = [
    "byte_metrics",
    "numerical_metrics",
    "require_numerical",
]
