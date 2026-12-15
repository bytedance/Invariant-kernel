# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""Paired process bootstrap: samples within one process are not independent rounds."""
import math
import random
import statistics


def checked_samples(values):
    if len(values) < 3 or any(isinstance(v, bool) or not isinstance(v, (float, int))
                              or not math.isfinite(v) or v <= 0 for v in values):
        raise ValueError("need at least three finite positive device samples")
    return values


def checked_difference_samples(values):
    """Raw graph-difference samples: (full - eviction-only) / K.

    Individual samples of a kernel near the eviction jitter can be <= 0; the
    difference estimator is still unbiased, so only a non-positive process
    median (kernel below timing resolution) is rejected.
    """
    if len(values) < 3 or any(isinstance(v, bool) or not isinstance(v, (float, int))
                              or not math.isfinite(v) for v in values):
        raise ValueError("need at least three finite device samples")
    if statistics.median(values) <= 0:
        raise ValueError("graph-difference median is not positive: kernel below timing resolution")
    return values


def stability(samples, *, cv_limit, drift_limit):
    checked_difference_samples(samples)
    cv = statistics.stdev(samples) / statistics.mean(samples)
    n = max(1, len(samples) // 3)
    first = statistics.median(samples[:n])
    drift = abs(statistics.median(samples[-n:]) / first - 1) if first > 0 else float("inf")
    return {"cv": cv, "drift": drift,
            "retest_reasons": (["sample_cv"] if cv > cv_limit else []) +
                              (["within_process_drift"] if drift > drift_limit else [])}


def ratio_summary(pairs, *, draws=5000, seed=0, cv_limit=0.05, drift_limit=0.05, min_pairs=4):
    if type(min_pairs) is not int or min_pairs < 3:
        raise ValueError("min_pairs must be an integer >= 3")
    if len(pairs) < min_pairs or draws < 100:
        raise ValueError(f"need >={min_pairs} complete process pairs and >=100 bootstrap draws")
    candidate, baseline, reasons = [], [], set()
    for a, b in pairs:
        candidate.append(statistics.median(checked_difference_samples(a)))
        baseline.append(statistics.median(checked_difference_samples(b)))
        for samples in (a, b):
            reasons.update(stability(samples, cv_limit=cv_limit, drift_limit=drift_limit)["retest_reasons"])
    for samples in (candidate, baseline):
        s = stability(samples, cv_limit=cv_limit, drift_limit=drift_limit)
        reasons.update("process_" + r for r in s["retest_reasons"])
    # Mean log ratio keeps each AB/BA process pair equally weighted. The decision
    # interval is a paired Student-t interval over process pairs: with few pairs a
    # percentile bootstrap under-covers (A/A RMS32K, 6 pairs, 2026-11-06: bootstrap
    # [0.9886, 0.9994] excluded 1 for identical kernels; t gave [0.986, 1.002]).
    # The bootstrap is kept only as a diagnostic.
    logs = [math.log(a / b) for a, b in zip(candidate, baseline)]
    n = len(logs)
    mean = statistics.mean(logs)
    half = t_quantile_975(n - 1) * statistics.stdev(logs) / math.sqrt(n)
    lo, hi = math.exp(mean - half), math.exp(mean + half)
    rng = random.Random(seed)
    boot = sorted(math.exp(statistics.mean(rng.choices(logs, k=n))) for _ in range(draws))
    ratio = math.exp(mean)
    return {"candidate_over_baseline": ratio, "slowdown_percent": 100 * (ratio - 1),
            "confidence_95": [lo, hi], "interval": "paired Student-t on log process-median ratios",
            "resolution": "unresolved" if lo <= 1 <= hi else
            ("candidate_slower" if lo > 1 else "candidate_faster"),
            "non_inferior_1p5": bool(ratio < 1.015 or lo <= 1.015),
            "strict_non_slower": bool(ratio <= 1.0 or lo <= 1.0),
            "bootstrap_confidence_95_diagnostic": [boot[int(0.025 * (draws - 1))], boot[int(0.975 * (draws - 1))]],
            "estimator": "geometric mean of paired process-median ratios",
            "interval_unit": "complete AB/BA process pair", "bootstrap_draws": draws,
            "process_pairs": n, "candidate_process_medians_ms": candidate,
            "baseline_process_medians_ms": baseline, "retest_reasons": sorted(reasons)}


# Two-sided 95% Student-t quantiles (0.975) for df = 1..30; beyond that the
# normal approximation is within 0.02 of the exact value.
_T975 = (12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
         2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
         2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042)


def t_quantile_975(df):
    if type(df) is not int or df < 1:
        raise ValueError("need at least two process pairs for an interval")
    return _T975[df - 1] if df <= 30 else 1.96 + 2.4 / df
