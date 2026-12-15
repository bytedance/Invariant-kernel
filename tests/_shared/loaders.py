# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Shared repository-root, module-loading, and CPU environment helpers for tests."""

from __future__ import annotations

import functools
import importlib.util
import os
from pathlib import Path
import socket
import sys
import types

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
TOOLS_DIR = REPO_ROOT / "tools"
TESTS_ROOT = REPO_ROOT / "tests"


def load_module_from_path(module_name: str, file_path: str | Path) -> types.ModuleType:
    """Load a Python module from ``file_path`` with ``REPO_ROOT`` on ``sys.path``."""
    repo_str = str(REPO_ROOT)
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)
    resolved = Path(file_path)
    if not resolved.is_absolute():
        resolved = REPO_ROOT / resolved
    spec = importlib.util.spec_from_file_location(module_name, resolved)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module {module_name!r} from {resolved}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def load_tool_module(module_name: str, tool_path: str | Path) -> types.ModuleType:
    """Import a script under ``tools/`` by file path with ``REPO_ROOT`` on ``sys.path``."""
    return load_module_from_path(module_name, tool_path)


def load_test_module(rel_path: str | Path, *, module_name: str | None = None) -> types.ModuleType:
    """Import a test module under ``tests/`` by path relative to ``TESTS_ROOT``."""
    path = Path(rel_path)
    if not path.is_absolute():
        path = TESTS_ROOT / path
    name = module_name or f"_loaded_test_{path.stem}"
    if name in sys.modules:
        return sys.modules[name]
    return load_module_from_path(name, path)


def cpu_env() -> dict[str, str]:
    """Return a copy of ``os.environ`` pinned to CPU-only, bytecode-free execution."""
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def free_port() -> int:
    """Return an ephemeral loopback TCP port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@functools.lru_cache(maxsize=None)
def read_text_cached(path: Path) -> str:
    """Read and cache UTF-8 file contents."""
    return path.read_text(encoding="utf-8")


@functools.lru_cache(maxsize=None)
def read_lines_cached(path: Path) -> tuple[str, ...]:
    """Read and cache file lines."""
    return tuple(read_text_cached(path).splitlines())
