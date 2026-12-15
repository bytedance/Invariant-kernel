# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Geo3K rule rewards for upstream VeRL.

This is the portable reward boundary from the recorded Gemma 4 experiment.
It intentionally depends only on the public ``mathruler`` package and VeRL's
documented custom-reward call signature.
"""

from __future__ import annotations

import re
from typing import Any


def _load_mathruler_grader():
    try:
        from mathruler.grader import extract_boxed_content, grade_answer
    except ImportError as exc:  # pragma: no cover - depends on runtime extras
        raise RuntimeError(
            "Geo3K reward requires mathruler==0.1.0; initialize the frozen RL "
            "environment with tools/init_rl_node.sh"
        ) from exc
    return extract_boxed_content, grade_answer


def format_reward(solution_str: str) -> float:
    pattern = re.compile(r"<think>.*</think>.*\\boxed\{.*\}.*", re.DOTALL)
    return 1.0 if re.fullmatch(pattern, str(solution_str)) else 0.0


def boxed_format_reward(solution_str: str) -> float:
    pattern = re.compile(r".*\\boxed\{.*\}.*", re.DOTALL)
    return 1.0 if re.fullmatch(pattern, str(solution_str)) else 0.0


def acc_reward(solution_str: str, ground_truth: Any, use_boxed: bool = True) -> float:
    extract_boxed_content, grade_answer = _load_mathruler_grader()
    answer = extract_boxed_content(str(solution_str)) if use_boxed else str(solution_str)
    return 1.0 if grade_answer(answer, str(ground_truth)) else 0.0


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: Any,
    extra_info: dict[str, Any] | None = None,
    use_boxed: bool = True,
    format_score: float = 0.1,
) -> dict[str, float]:
    """Score the original Geo3K thinking-plus-boxed response format."""

    del data_source, extra_info
    format_part = format_reward(solution_str)
    acc_part = acc_reward(solution_str, ground_truth, use_boxed=use_boxed)
    score = (1.0 - float(format_score)) * acc_part + float(format_score) * format_part
    return {
        "score": float(score),
        "acc": float(acc_part),
        "format": float(format_part),
    }


def compute_boxed_score(
    data_source: str,
    solution_str: str,
    ground_truth: Any,
    extra_info: dict[str, Any] | None = None,
    use_boxed: bool = True,
    format_score: float = 0.1,
) -> dict[str, float]:
    """Score a concise Geo3K response without requiring thinking tags."""

    del data_source, extra_info
    format_part = boxed_format_reward(solution_str)
    acc_part = acc_reward(solution_str, ground_truth, use_boxed=use_boxed)
    score = (1.0 - float(format_score)) * acc_part + float(format_score) * format_part
    return {
        "score": float(score),
        "acc": float(acc_part),
        "format": float(format_part),
    }
