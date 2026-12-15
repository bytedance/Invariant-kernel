# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Process/session-scoped repository file-list, source-text, and AST cache.

Eliminates redundant ``rglob`` / ``read_text`` / ``ast.parse`` passes across CPU
contract tests while keeping temporary directories (e.g. pytest ``tmp_path``)
completely isolated from the repository cache.

Design guarantees:
- All cache entries are keyed by ``(resolved_repo_root, ...)``.
- Paths outside ``resolved_repo_root`` or inside system/pytest temporary
  directories bypass the cache completely so synthetic negative-control tests
  never pollute the repo cache or observe stale writes.
- Directory walks use ``os.scandir`` with in-place pruning of ignored
  directories (``__pycache__``, ``.git``, ``.pytest_cache``, ``.venv``, etc.)
  and reuse already-walked ancestor subtrees in memory.
- Raw UTF-8 text is read once per file and shared with ``read_lines_cached``
  and ``parse_ast_cached``; syntax errors are recorded on ``ParsedPythonFile``
  so repeat queries do not re-read or re-parse failing files.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
import fnmatch
import os
from pathlib import Path, PurePosixPath
import tempfile

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
_RESOLVED_REPO_ROOT: Path = REPO_ROOT.resolve()
_TEMP_ROOT: Path = Path(tempfile.gettempdir()).resolve()
_REPO_IN_TEMP: bool = _RESOLVED_REPO_ROOT.is_relative_to(_TEMP_ROOT)

DEFAULT_SKIP_DIRS: frozenset[str] = frozenset(
    {
        "__pycache__",
        ".git",
        ".pytest_cache",
        ".venv",
        ".mypy_cache",
        ".ruff_cache",
    }
)


@dataclass(frozen=True)
class ParsedPythonFile:
    """Cached raw source text and parsed AST (or recorded ``SyntaxError``)."""

    path: Path
    source: str
    tree: ast.Module | None
    syntax_error: SyntaxError | None = None


_TREE_FILES_CACHE: dict[tuple[Path, Path, frozenset[str]], tuple[Path, ...]] = {}
_GLOB_FILES_CACHE: dict[
    tuple[Path, Path, str, frozenset[str] | None, frozenset[str]],
    tuple[Path, ...],
] = {}
_TEXT_CACHE: dict[tuple[Path, Path], str] = {}
_LINES_CACHE: dict[tuple[Path, Path], tuple[str, ...]] = {}
_AST_CACHE: dict[tuple[Path, Path], ParsedPythonFile] = {}


def _resolve_cache_scope(
    path: Path,
    repo_root: Path | None = None,
) -> tuple[bool, Path, Path]:
    """Return ``(cacheable, resolved_repo_root, resolved_path)``.

    Paths inside pytest/system temporary directories or outside the active
    repository root return ``cacheable=False`` so synthetic tests bypass the
    shared caches without collision or pollution.
    """
    resolved_path = path.resolve()
    effective_root = repo_root.resolve() if repo_root is not None else _RESOLVED_REPO_ROOT

    if any(part.startswith("pytest-of-") or part == ".pytest_tmp" for part in resolved_path.parts):
        return False, effective_root, resolved_path

    if not resolved_path.is_relative_to(effective_root):
        return False, effective_root, resolved_path

    if effective_root == _RESOLVED_REPO_ROOT:
        if not _REPO_IN_TEMP and resolved_path.is_relative_to(_TEMP_ROOT):
            return False, effective_root, resolved_path
    elif effective_root.is_relative_to(_TEMP_ROOT):
        return False, effective_root, resolved_path

    return True, effective_root, resolved_path


def is_cacheable_repo_path(path: Path, *, repo_root: Path | None = None) -> bool:
    """Return True iff ``path`` belongs to the repository cache (never temp dirs)."""
    cacheable, _, _ = _resolve_cache_scope(path, repo_root)
    return cacheable


def _scan_regular_files(root: Path, skip_dirs: frozenset[str]) -> tuple[Path, ...]:
    """Enumerate all regular files under ``root`` using ``os.scandir`` with dir pruning."""
    found: list[Path] = []
    stack: list[Path] = [root]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as entries:
                for entry in entries:
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            if entry.name not in skip_dirs:
                                stack.append(Path(entry.path))
                        elif entry.is_file(follow_symlinks=True):
                            found.append(Path(entry.path))
                    except OSError:
                        continue
        except OSError:
            continue
    found.sort()
    return tuple(found)


def _walk_regular_files_cached(
    root: Path,
    skip_dirs: frozenset[str],
    repo_root: Path | None,
) -> tuple[Path, ...]:
    if not root.is_dir():
        return ()

    cacheable, effective_root, resolved_dir = _resolve_cache_scope(root, repo_root)
    if not cacheable:
        return _scan_regular_files(root, skip_dirs)

    tree_key = (effective_root, resolved_dir, skip_dirs)
    files = _TREE_FILES_CACHE.get(tree_key)
    if files is None:
        # Reuse any already-walked ancestor directory in the same repo with the same skip set.
        for anc in resolved_dir.parents:
            anc_files = _TREE_FILES_CACHE.get((effective_root, anc, skip_dirs))
            if anc_files is not None:
                rel_parts = resolved_dir.relative_to(anc).parts
                if not any(part in skip_dirs for part in rel_parts):
                    files = tuple(p for p in anc_files if p.is_relative_to(resolved_dir))
                    _TREE_FILES_CACHE[tree_key] = files
                    break
            if anc == effective_root:
                break

    if files is None:
        files = _scan_regular_files(resolved_dir, skip_dirs)
        _TREE_FILES_CACHE[tree_key] = files

    if root != resolved_dir:
        return tuple(root / p.relative_to(resolved_dir) for p in files)
    return files


def _filter_paths(
    files: tuple[Path, ...],
    base_dir: Path,
    pattern: str,
    suffixes: frozenset[str] | None,
) -> tuple[Path, ...]:
    if pattern == "*" and suffixes is None:
        return files

    simple_ext: str | None = None
    if (
        pattern != "*"
        and pattern.startswith("*.")
        and "/" not in pattern
        and not any(ch in pattern[2:] for ch in ("*", "?", "["))
    ):
        simple_ext = pattern[1:]

    has_slash = "/" in pattern
    out: list[Path] = []
    for path in files:
        if suffixes is not None and path.suffix not in suffixes:
            continue
        if pattern == "*":
            out.append(path)
        elif simple_ext is not None:
            if path.name.endswith(simple_ext):
                out.append(path)
        elif not has_slash:
            if fnmatch.fnmatchcase(path.name, pattern):
                out.append(path)
        else:
            if PurePosixPath(path.relative_to(base_dir).as_posix()).match(pattern):
                out.append(path)
    return tuple(out)


def iter_repo_files(
    root: Path,
    pattern: str = "*",
    *,
    suffixes: frozenset[str] | None = None,
    skip_dirs: frozenset[str] = DEFAULT_SKIP_DIRS,
    repo_root: Path | None = None,
) -> tuple[Path, ...]:
    """Return sorted regular files under ``root`` matching ``pattern`` and/or ``suffixes``.

    Results for repository paths are cached per
    ``(resolved_repo_root, resolved_dir, pattern, suffixes, skip_dirs)``.
    Paths outside the repo (e.g. pytest ``tmp_path``) bypass the cache.
    """
    if not root.is_dir():
        return ()

    cacheable, effective_root, resolved_dir = _resolve_cache_scope(root, repo_root)
    if not cacheable:
        raw = _scan_regular_files(root, skip_dirs)
        return _filter_paths(raw, root, pattern, suffixes)

    glob_key = (effective_root, resolved_dir, pattern, suffixes, skip_dirs)
    cached = _GLOB_FILES_CACHE.get(glob_key)
    if cached is None:
        all_files = _walk_regular_files_cached(resolved_dir, skip_dirs, effective_root)
        cached = _filter_paths(all_files, resolved_dir, pattern, suffixes)
        _GLOB_FILES_CACHE[glob_key] = cached

    if root != resolved_dir:
        return tuple(root / p.relative_to(resolved_dir) for p in cached)
    return cached


def iter_repo_python_files(
    root: Path,
    *,
    skip_dirs: frozenset[str] = DEFAULT_SKIP_DIRS,
    repo_root: Path | None = None,
) -> tuple[Path, ...]:
    """Return sorted ``*.py`` files under ``root`` (cached for repo paths)."""
    return iter_repo_files(root, "*.py", skip_dirs=skip_dirs, repo_root=repo_root)


def iter_repo_markdown_files(
    root: Path,
    *,
    skip_dirs: frozenset[str] = DEFAULT_SKIP_DIRS,
    repo_root: Path | None = None,
) -> tuple[Path, ...]:
    """Return sorted ``*.md`` files under ``root`` (cached for repo paths)."""
    return iter_repo_files(root, "*.md", skip_dirs=skip_dirs, repo_root=repo_root)


def read_text_cached(
    path: Path,
    *,
    encoding: str = "utf-8",
    errors: str = "strict",
    repo_root: Path | None = None,
) -> str:
    """Read and cache raw file text for repo paths; bypass cache for temp/external paths."""
    if encoding != "utf-8" or errors not in ("strict", "ignore"):
        return path.read_text(encoding=encoding, errors=errors)

    cacheable, effective_root, resolved_path = _resolve_cache_scope(path, repo_root)
    if not cacheable:
        return path.read_text(encoding=encoding, errors=errors)

    text_key = (effective_root, resolved_path)
    cached = _TEXT_CACHE.get(text_key)
    if cached is not None:
        return cached

    try:
        text = resolved_path.read_text(encoding="utf-8", errors="strict")
    except UnicodeDecodeError:
        if errors == "ignore":
            return resolved_path.read_text(encoding="utf-8", errors="ignore")
        raise
    _TEXT_CACHE[text_key] = text
    return text


def read_lines_cached(
    path: Path,
    *,
    repo_root: Path | None = None,
) -> tuple[str, ...]:
    """Read and cache split UTF-8 lines for repo paths; bypass cache for temp/external paths."""
    cacheable, effective_root, resolved_path = _resolve_cache_scope(path, repo_root)
    if not cacheable:
        return tuple(path.read_text(encoding="utf-8").splitlines())

    lines_key = (effective_root, resolved_path)
    cached = _LINES_CACHE.get(lines_key)
    if cached is None:
        cached = tuple(read_text_cached(resolved_path, repo_root=effective_root).splitlines())
        _LINES_CACHE[lines_key] = cached
    return cached


def get_parsed_python_file(
    path: Path,
    *,
    repo_root: Path | None = None,
) -> ParsedPythonFile:
    """Return ``ParsedPythonFile`` with cached raw text and AST (or recorded ``syntax_error``)."""
    cacheable, effective_root, resolved_path = _resolve_cache_scope(path, repo_root)
    if not cacheable:
        source = path.read_text(encoding="utf-8")
        try:
            tree = ast.parse(source, filename=str(path))
            return ParsedPythonFile(path=path, source=source, tree=tree, syntax_error=None)
        except SyntaxError as exc:
            return ParsedPythonFile(path=path, source=source, tree=None, syntax_error=exc)

    ast_key = (effective_root, resolved_path)
    cached = _AST_CACHE.get(ast_key)
    if cached is not None:
        return cached

    source = read_text_cached(resolved_path, repo_root=effective_root)
    try:
        tree = ast.parse(source, filename=str(resolved_path))
        entry = ParsedPythonFile(path=resolved_path, source=source, tree=tree, syntax_error=None)
    except SyntaxError as exc:
        entry = ParsedPythonFile(path=resolved_path, source=source, tree=None, syntax_error=exc)
    _AST_CACHE[ast_key] = entry
    return entry


def parse_ast_cached(
    path: Path,
    *,
    repo_root: Path | None = None,
) -> ast.Module:
    """Return cached ``ast.Module`` for ``path``, re-raising any recorded ``SyntaxError``."""
    entry = get_parsed_python_file(path, repo_root=repo_root)
    if entry.syntax_error is not None:
        raise entry.syntax_error
    assert entry.tree is not None
    return entry.tree


def parse_ast_or_none(
    path: Path,
    *,
    repo_root: Path | None = None,
) -> ast.Module | None:
    """Return cached ``ast.Module`` for ``path``, or ``None`` if a ``SyntaxError`` was recorded."""
    return get_parsed_python_file(path, repo_root=repo_root).tree


def load_repo_python_sources(
    root: Path,
    *,
    relative_to: Path | None = None,
    skip_dirs: frozenset[str] = DEFAULT_SKIP_DIRS,
    repo_root: Path | None = None,
) -> dict[str, tuple[str, Path]]:
    """Return ``{rel_posix: (source, path)}`` for all ``*.py`` files under ``root``."""
    base = relative_to if relative_to is not None else (repo_root if repo_root is not None else REPO_ROOT)
    out: dict[str, tuple[str, Path]] = {}
    for py_path in iter_repo_python_files(root, skip_dirs=skip_dirs, repo_root=repo_root):
        rel = py_path.relative_to(base).as_posix()
        out[rel] = (read_text_cached(py_path, repo_root=repo_root), py_path)
    return out


def clear_repo_ast_cache(repo_root: Path | None = None) -> None:
    """Clear all cached entries, or only those scoped to ``repo_root``."""
    if repo_root is None:
        _TREE_FILES_CACHE.clear()
        _GLOB_FILES_CACHE.clear()
        _TEXT_CACHE.clear()
        _LINES_CACHE.clear()
        _AST_CACHE.clear()
        return

    resolved = repo_root.resolve()
    for cache in (_TREE_FILES_CACHE, _GLOB_FILES_CACHE, _TEXT_CACHE, _LINES_CACHE, _AST_CACHE):
        for key in [k for k in cache if k[0] == resolved]:
            del cache[key]


def repo_ast_cache_stats() -> dict[str, int]:
    """Return current entry counts across all repo AST cache tables."""
    return {
        "tree_dirs": len(_TREE_FILES_CACHE),
        "glob_queries": len(_GLOB_FILES_CACHE),
        "texts": len(_TEXT_CACHE),
        "lines": len(_LINES_CACHE),
        "asts": len(_AST_CACHE),
    }
