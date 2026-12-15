# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

from __future__ import annotations

from entry.rl.datasets import geo3k


def test_original_format_reward_requires_thinking_and_boxed_answer() -> None:
    assert geo3k.format_reward(r"<think>reason</think>final \\boxed{3}") == 1.0
    assert geo3k.format_reward(r"final \\boxed{3}") == 0.0


def test_compute_score_preserves_geo3k_components(monkeypatch) -> None:
    monkeypatch.setattr(
        geo3k,
        "_load_mathruler_grader",
        lambda: (lambda value: "3", lambda answer, truth: answer == truth),
    )
    result = geo3k.compute_score(
        "hiyouga/geometry3k",
        r"<think>reason</think>final \\boxed{3}",
        "3",
    )
    assert result == {"score": 1.0, "acc": 1.0, "format": 1.0}


def test_concise_boxed_score_does_not_require_thinking(monkeypatch) -> None:
    monkeypatch.setattr(
        geo3k,
        "_load_mathruler_grader",
        lambda: (lambda value: "3", lambda answer, truth: answer == truth),
    )
    result = geo3k.compute_boxed_score(
        "hiyouga/geometry3k",
        r"final \\boxed{3}",
        "3",
    )
    assert result == {"score": 1.0, "acc": 1.0, "format": 1.0}
