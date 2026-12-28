# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from invariant_kernel.integrations.transformers.gemma4.attention import (
    validate_gemma4_triton_sequence_packing_compatibility,
)
from invariant_kernel.models.gemma4_26b_a4b import validate_config


ROOT = Path(__file__).resolve().parents[2]


def _target_config(**overrides):
    values = {
        "hidden_size": 2816,
        "num_hidden_layers": 30,
        "num_attention_heads": 16,
        "num_experts": 128,
        "top_k_experts": 8,
        "sliding_window": 1024,
        "hidden_size_per_layer_input": 0,
        "num_kv_shared_layers": 0,
        "attention_k_eq_v": True,
        "attention_bias": False,
        "layer_types": tuple(
            "full_attention" if (index + 1) % 6 == 0 else "sliding_attention"
            for index in range(30)
        ),
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_target_graph_rejects_shared_kv_and_ple() -> None:
    validate_config(_target_config())
    with pytest.raises(RuntimeError, match="num_kv_shared_layers"):
        validate_config(_target_config(num_kv_shared_layers=1))
    with pytest.raises(RuntimeError, match="hidden_size_per_layer_input"):
        validate_config(_target_config(hidden_size_per_layer_input=256))


def test_training_sequence_packing_fails_closed() -> None:
    with pytest.raises(RuntimeError, match="excludes sequence packing"):
        validate_gemma4_triton_sequence_packing_compatibility(
            _target_config(),
            "triton_gqa",
            True,
        )


def test_public_runtime_has_no_private_namespace_or_packing_state() -> None:
    from _shared.repo_ast_cache import iter_repo_python_files, read_text_cached

    forbidden = (
        "super" + "foundation",
        "gemma_" + "triton_flash_attn",
        "from " + "verl_patch",
        "import " + "verl_patch",
        "from " + "models.",
        "_packed_" + "segment_state",
        "tile_" + "packing",
        "request_" + "fingerprint",
        "vision_" + "timing",
        "WRAP_" + "TIMING",
        "SKYRL_" + "ISOEXEC",
    )
    violations = []
    for path in iter_repo_python_files(ROOT / "src"):
        text = read_text_cached(path)
        for token in forbidden:
            if token in text:
                violations.append(f"{path.relative_to(ROOT)}: {token}")
    assert violations == []


def test_public_tree_has_no_private_source_product_path() -> None:
    import os
    import subprocess

    forbidden_path_tokens = (
        "super" + "foundation",
        "vidi_" + "super_" + "foundation",
    )
    pruned_dirs = {
        ".git", "__pycache__", ".pytest_cache", ".venv",
        "build", "dist", "results", "worklog", "profiles", "outputs",
    }
    try:
        listed = subprocess.run(
            ["git", "-C", str(ROOT), "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
            check=True,
            capture_output=True,
            env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"},
        )
        rel_paths = [
            Path(raw.decode("utf-8", errors="replace"))
            for raw in listed.stdout.split(b"\0")
            if raw
        ]
    except (OSError, subprocess.CalledProcessError):
        rel_paths = []
        for dirpath, dirnames, filenames in os.walk(ROOT):
            dirnames[:] = [d for d in dirnames if d not in pruned_dirs]
            base = Path(dirpath)
            rel_dir = base.relative_to(ROOT)
            if rel_dir != Path("."):
                rel_paths.append(rel_dir)
            for fn in filenames:
                rel_paths.append((base / fn).relative_to(ROOT))

    violations = []
    seen: set[str] = set()
    for relative in rel_paths:
        rel_str = str(relative)
        if rel_str in seen:
            continue
        seen.add(rel_str)
        for part in relative.parts:
            lowered = part.lower()
            for token in forbidden_path_tokens:
                if token in lowered:
                    violations.append(rel_str)
    assert violations == []
