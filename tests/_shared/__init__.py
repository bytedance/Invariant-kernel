# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Shared test utilities for bitwise invariance, CUDA Graph, loaders, and references."""

from __future__ import annotations

from .cuda import has_sm100, make_paged_kv, require_sm100
from .loaders import (
    REPO_ROOT,
    SRC_ROOT,
    TESTS_ROOT,
    TOOLS_DIR,
    cpu_env,
    free_port,
    load_module_from_path,
    load_test_module,
    load_tool_module,
    read_lines_cached,
    read_text_cached,
)
from .numerics import (
    assert_cuda_graph_changed_input_0ulp,
    assert_cudagraph_replay_zero_ulp,
    assert_zero_host_sync,
    assert_zero_ulp,
    cos_sim,
    cosine_f64,
    diff_bits,
    rel_l2,
)
from .refs import (
    deepgemm_nk_ref,
    reference_bk64_n1,
    segment_slices,
    tiny_qwen38_ple_model,
)

__all__ = [
    "REPO_ROOT",
    "SRC_ROOT",
    "TESTS_ROOT",
    "TOOLS_DIR",
    "assert_cuda_graph_changed_input_0ulp",
    "assert_cudagraph_replay_zero_ulp",
    "assert_zero_host_sync",
    "assert_zero_ulp",
    "cos_sim",
    "cosine_f64",
    "cpu_env",
    "deepgemm_nk_ref",
    "diff_bits",
    "free_port",
    "has_sm100",
    "load_module_from_path",
    "load_test_module",
    "load_tool_module",
    "make_paged_kv",
    "read_lines_cached",
    "read_text_cached",
    "reference_bk64_n1",
    "rel_l2",
    "require_sm100",
    "segment_slices",
    "tiny_qwen38_ple_model",
]
