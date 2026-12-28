# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""One-shot structured fast-path degradation telemetry (zero env knobs, zero fast-path cost).

Fallback / degraded branches across ``kernels/`` and ``integrations/`` call
:func:`record_degradation` *only* after taking a degraded path (0 ns overhead on
the fast path). The first occurrence per unique ``(category, code, bucket)``
emits a single structured ``logger.warning`` (or ``logger.info`` for intentional
informational guards) and increments an in-process counter; subsequent hits
only increment the counter without log spam.

Benchmark and qualification harnesses (e.g. ``tools/bench_veomni_train_standalone.py``)
call :func:`reset_degradations` / :func:`snapshot_degradations` to surface every
degradation in JSON reports, Markdown summaries, and ``--fail-on-anomalies``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
import threading
from typing import Any

logger = logging.getLogger(__name__)

_SEVERITY_RANK: dict[str, int] = {
    "info": 0,
    "warning": 1,
    "critical": 2,
}


@dataclass(frozen=True)
class DegradationKey:
    """Unique deduplication key for one-shot degradation logging and counting."""

    category: str
    code: str
    bucket: str = "default"


@dataclass
class DegradationRecord:
    """Aggregated counter and first-occurrence details for a degraded fallback."""

    category: str
    code: str
    bucket: str
    severity: str
    first_message: str
    count: int = 1
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def full_code(self) -> str:
        return f"{self.category}/{self.code}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "category": self.category,
            "code": self.code,
            "full_code": self.full_code,
            "bucket": self.bucket,
            "severity": self.severity,
            "count": int(self.count),
            "message": self.first_message,
            "metadata": dict(self.metadata),
        }


_LOCK = threading.Lock()
_RECORDS: dict[DegradationKey, DegradationRecord] = {}


def _normalize_severity(severity: str) -> str:
    sev = str(severity).strip().lower()
    if sev not in _SEVERITY_RANK:
        raise ValueError(
            f"severity must be one of {tuple(_SEVERITY_RANK)}, got {severity!r}"
        )
    return sev


def _json_safe_value(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        return [_json_safe_value(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _json_safe_value(v) for k, v in value.items()}
    return str(value)


def record_degradation(
    category: str,
    code: str,
    message: str,
    *,
    bucket: str = "default",
    severity: str = "warning",
    **metadata: Any,
) -> None:
    """Record a degraded fast-path fallback and log once per ``(category, code, bucket)``.

    Must be called *only* on host dispatch paths (outside CUDA Graph capture)
    inside an already-taken fallback branch so the fast path pays zero overhead.
    """
    sev = _normalize_severity(severity)
    cat = str(category).strip()
    cod = str(code).strip()
    bkt = str(bucket).strip() or "default"
    msg = str(message)
    key = DegradationKey(category=cat, code=cod, bucket=bkt)

    emit_log = False
    with _LOCK:
        rec = _RECORDS.get(key)
        if rec is None:
            safe_meta = {str(k): _json_safe_value(v) for k, v in metadata.items()}
            _RECORDS[key] = DegradationRecord(
                category=cat,
                code=cod,
                bucket=bkt,
                severity=sev,
                first_message=msg,
                count=1,
                metadata=safe_meta,
            )
            emit_log = True
        else:
            rec.count += 1
            if _SEVERITY_RANK[sev] > _SEVERITY_RANK[rec.severity]:
                rec.severity = sev
                rec.first_message = msg
                emit_log = True

    if emit_log:
        if sev == "info":
            logger.info("[invrl-degrade][%s/%s][%s] %s", cat, cod, bkt, msg)
        else:
            logger.warning("[invrl-degrade][%s/%s][%s] %s", cat, cod, bkt, msg)


def snapshot_degradations(*, min_severity: str | None = None) -> list[dict[str, Any]]:
    """Return a deterministic JSON-serializable snapshot of all recorded degradations."""
    min_rank = -1 if min_severity is None else _SEVERITY_RANK[_normalize_severity(min_severity)]
    with _LOCK:
        items = [
            rec.to_dict()
            for rec in _RECORDS.values()
            if _SEVERITY_RANK[rec.severity] >= min_rank
        ]
    items.sort(
        key=lambda d: (
            -_SEVERITY_RANK[d["severity"]],
            d["category"],
            d["code"],
            d["bucket"],
        )
    )
    return items


def degradation_count(
    *,
    category: str | None = None,
    code: str | None = None,
    min_severity: str | None = None,
) -> int:
    """Return cumulative hit count across matching recorded degradations."""
    min_rank = -1 if min_severity is None else _SEVERITY_RANK[_normalize_severity(min_severity)]
    with _LOCK:
        total = 0
        for rec in _RECORDS.values():
            if _SEVERITY_RANK[rec.severity] < min_rank:
                continue
            if category is not None and rec.category != category:
                continue
            if code is not None and rec.code != code:
                continue
            total += int(rec.count)
    return total


def reset_degradations() -> None:
    """Clear all recorded degradation counters and one-shot log latches."""
    with _LOCK:
        _RECORDS.clear()


__all__ = [
    "DegradationKey",
    "DegradationRecord",
    "degradation_count",
    "record_degradation",
    "reset_degradations",
    "snapshot_degradations",
]
