# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

import math
from typing import Any


def compute_fps_sample_indices(
    num_frames: int,
    source_total_frames: int | None,
    source_fps: float | None,
    sample_fps: float | None,
) -> list[int]:
    if num_frames <= 0:
        return []
    if sample_fps is None or sample_fps <= 0:
        return list(range(num_frames))

    total_frames = int(source_total_frames or num_frames)
    total_frames = num_frames if total_frames <= 0 else total_frames
    fps = float(source_fps or 1.0)
    fps = 1.0 if fps <= 0 else fps

    target_num_frames = math.floor(total_frames / fps * sample_fps)
    min_num_frames = 2 if num_frames >= 2 else 1
    target_num_frames = max(1, min(int(target_num_frames), num_frames))
    target_num_frames = max(min_num_frames, target_num_frames)
    if target_num_frames >= num_frames:
        return list(range(num_frames))

    return [min(num_frames - 1, int(i * fps / sample_fps)) for i in range(target_num_frames)]


def parse_optional_float(value: Any) -> float | None:
    if value in (None, ""):
        return None
    parsed = float(value)
    return parsed if parsed > 0 else None
