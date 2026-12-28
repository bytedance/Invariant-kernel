# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Pre-release CPU contract test suite (`< 3s` CPU, zero GPU/network required).

Covers four release-readiness pillars without duplicating checks already owned by
``test_docs_and_reuse_contract.py`` or ``test_code_hygiene_and_deadcode_contracts.py``:

1. Packaging, entry-points, ``[test]`` extra import closure, ``uv.lock`` public purity,
   and shell-script mode/syntax.
2. Security: public URL allowlist, real RFC1918/CGNAT/ULA IP and secret scanning, and
   repository tree hygiene (binaries, huge files, symlinks/submodules, empty files,
   conflict markers).
3. Syntax & structural integrity: tracked YAML (including duplicate keys), JSON
   (including ``src/**/provenance.json`` path existence), TOML, Python AST, patch
   manifest integrity + optional SHA-256 verification, GitHub Actions workflow path
   resolution, and CPU composition/validation of every RL recipe.
4. Architecture & release currency: cross-model subpackage isolation DAG,
   7-model parity matrix, ``experiments/`` Markdown relative links/anchors, and strict
   ``tests/expected_skips.txt`` hygiene.
"""

from __future__ import annotations

import ast
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import fnmatch
import functools
import gc
import hashlib
import ipaddress
import json
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import stat
import subprocess
import sys
import tomllib
from typing import Any
from urllib.parse import urlparse

import yaml

from _shared.repo_ast_cache import REPO_ROOT, read_lines_cached, read_text_cached
from entry.rl.main import CONFIGS_RL_ROOT, compose_recipe
from entry.rl.validate import KNOWN_ARMS, validate_rl_config

SRC_ROOT = REPO_ROOT / "src" / "invariant_kernel"
PYPROJECT_PATH = REPO_ROOT / "pyproject.toml"
UV_LOCK_PATH = REPO_ROOT / "uv.lock"
PATCHES_ROOT = REPO_ROOT / "patches"
SOURCES_TOML_PATH = REPO_ROOT / "provenance" / "sources.toml"
EXPECTED_SKIPS_PATH = REPO_ROOT / "tests" / "expected_skips.txt"

_THIS_TEST_REL = "tests/contracts/test_release_readiness_contracts.py"


# ---------------------------------------------------------------------------
# Cached repository metadata helpers
# ---------------------------------------------------------------------------


_FALLBACK_SKIP_DIRS_ANY_DEPTH: frozenset[str] = frozenset(
    {
        ".git",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".venv",
        "venv",
    }
)
_FALLBACK_SKIP_ROOT_DIRS: frozenset[str] = frozenset(
    {
        "build",
        "dist",
        "outputs",
        "results",
        "models",
        "data",
    }
)


def _walk_repo_files_without_git(root: Path = REPO_ROOT) -> tuple[tuple[str, str], ...]:
    """Filesystem-walk fallback synthesizing `(git_mode, rel_posix)` for non-git release tarballs."""
    entries: list[tuple[str, str]] = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        base = Path(dirpath)
        is_top = base == root
        kept_dirs: list[str] = []
        for dname in sorted(dirnames):
            if (
                dname in _FALLBACK_SKIP_DIRS_ANY_DEPTH
                or (is_top and dname in _FALLBACK_SKIP_ROOT_DIRS)
                or dname.endswith(".egg-info")
            ):
                continue
            full_dir = base / dname
            if os.path.islink(full_dir):
                entries.append(("120000", full_dir.relative_to(root).as_posix()))
                continue
            kept_dirs.append(dname)
        dirnames[:] = kept_dirs
        for fname in sorted(filenames):
            full_file = base / fname
            rel = full_file.relative_to(root).as_posix()
            st = os.lstat(full_file)
            if stat.S_ISLNK(st.st_mode):
                mode = "120000"
            elif st.st_mode & 0o111:
                mode = "100755"
            else:
                mode = "100644"
            entries.append((mode, rel))
    entries.sort(key=lambda item: item[1])
    return tuple(entries)


@functools.lru_cache(maxsize=1)
def _git_ls_files_entries() -> tuple[tuple[str, str], ...]:
    """Return sorted ``(git_mode, rel_posix)`` tuples for all git-tracked files (with non-git tarball fallback)."""
    if not (REPO_ROOT / ".git").exists():
        return _walk_repo_files_without_git(REPO_ROOT)
    try:
        listed = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "ls-files", "-s", "-z"],
            check=True,
            capture_output=True,
            env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"},
        )
    except (OSError, subprocess.CalledProcessError):
        return _walk_repo_files_without_git(REPO_ROOT)
    entries: list[tuple[str, str]] = []
    for raw in listed.stdout.split(b"\0"):
        if not raw:
            continue
        meta_b, rel_b = raw.split(b"\t", 1)
        mode = meta_b.decode("ascii").split(" ", 1)[0]
        rel = rel_b.decode("utf-8", errors="surrogateescape")
        entries.append((mode, rel))
    entries.sort(key=lambda item: item[1])
    return tuple(entries)


@functools.lru_cache(maxsize=1)
def _tracked_rel_set() -> frozenset[str]:
    return frozenset(rel for _, rel in _git_ls_files_entries())


@functools.lru_cache(maxsize=1)
def _tracked_text_files_no_lock() -> dict[str, str]:
    """Read UTF-8 text once for every tracked non-lockfile file."""
    texts: dict[str, str] = {}
    for _, rel in _git_ls_files_entries():
        if rel == "uv.lock":
            continue
        path = REPO_ROOT / rel
        try:
            texts[rel] = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
    return texts


@functools.lru_cache(maxsize=1)
def _load_pyproject() -> dict[str, Any]:
    return tomllib.loads(read_text_cached(PYPROJECT_PATH))


@functools.lru_cache(maxsize=1)
def _load_uv_lock() -> dict[str, Any]:
    return tomllib.loads(read_text_cached(UV_LOCK_PATH))


@functools.lru_cache(maxsize=1)
def _load_sources_toml() -> dict[str, Any]:
    return tomllib.loads(read_text_cached(SOURCES_TOML_PATH))


# ---------------------------------------------------------------------------
# Single-pass Python AST summary (parses each tracked .py file once, freeing
# AST trees immediately to avoid cyclic GC overhead).
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _RepoPyAstSummary:
    py_file_count: int
    syntax_errors: tuple[str, ...]
    cross_model_violations: tuple[str, ...]


_ALREADY_PARSED_PY_OK: set[str] = set()


def _node_mentions_name(node: ast.expr | None, names: frozenset[str]) -> bool:
    """Return True if an AST expression references any identifier in ``names`` (without ``ast.unparse``)."""
    if node is None:
        return False
    stack: list[ast.AST] = [node]
    while stack:
        cur = stack.pop()
        if isinstance(cur, ast.Name) and cur.id in names:
            return True
        if isinstance(cur, ast.Attribute) and cur.attr in names:
            return True
        stack.extend(ast.iter_child_nodes(cur))
    return False


def _extract_unconditional_top_level_imports(tree: ast.Module) -> tuple[tuple[int, str], ...]:
    """Return ``(lineno, top_level_pkg)`` for module/class-body imports not guarded against ImportError."""
    found: list[tuple[int, str]] = []
    type_checking_names = frozenset({"TYPE_CHECKING"})
    import_exc_names = frozenset({"ImportError", "ModuleNotFoundError", "Exception"})

    def _visit(stmts: Sequence[ast.stmt]) -> None:
        for stmt in stmts:
            if isinstance(stmt, ast.Import):
                for alias in stmt.names:
                    found.append((stmt.lineno, alias.name.split(".", 1)[0]))
            elif isinstance(stmt, ast.ImportFrom):
                if stmt.level == 0 and stmt.module:
                    found.append((stmt.lineno, stmt.module.split(".", 1)[0]))
            elif isinstance(stmt, ast.ClassDef):
                _visit(stmt.body)
            elif isinstance(stmt, ast.If):
                if _node_mentions_name(stmt.test, type_checking_names):
                    continue
                _visit(stmt.body)
                _visit(stmt.orelse)
            elif isinstance(stmt, (ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith)):
                _visit(stmt.body)
                _visit(getattr(stmt, "orelse", ()))
            elif isinstance(stmt, ast.Try):
                catches_import = any(
                    handler.type is None or _node_mentions_name(handler.type, import_exc_names)
                    for handler in stmt.handlers
                )
                if not catches_import:
                    _visit(stmt.body)
                for handler in stmt.handlers:
                    _visit(handler.body)
                _visit(stmt.orelse)
                _visit(stmt.finalbody)

    _visit(tree.body)
    return tuple(found)


def _iter_import_nodes(stmts: Sequence[ast.stmt]) -> list[ast.Import | ast.ImportFrom]:
    """Collect all ``Import`` / ``ImportFrom`` nodes by descending only into compound statement blocks."""
    found: list[ast.Import | ast.ImportFrom] = []
    stack: list[Sequence[ast.stmt]] = [stmts]
    while stack:
        block = stack.pop()
        for stmt in block:
            if isinstance(stmt, (ast.Import, ast.ImportFrom)):
                found.append(stmt)
                continue
            body = getattr(stmt, "body", None)
            if body:
                stack.append(body)
            orelse = getattr(stmt, "orelse", None)
            if orelse:
                stack.append(orelse)
            finalbody = getattr(stmt, "finalbody", None)
            if finalbody:
                stack.append(finalbody)
            handlers = getattr(stmt, "handlers", None)
            if handlers:
                for handler in handlers:
                    if handler.body:
                        stack.append(handler.body)
            cases = getattr(stmt, "cases", None)
            if cases:
                for case in cases:
                    if case.body:
                        stack.append(case.body)
    return found


@functools.lru_cache(maxsize=1)
def _scan_all_tracked_py_once() -> _RepoPyAstSummary:
    """Parse every tracked ``*.py`` file once via ``ast.parse`` and extract compact summaries."""
    py_count = 0
    syntax_errors: list[str] = []
    cross_model: list[str] = []

    texts = _tracked_text_files_no_lock()
    was_gc_enabled = gc.isenabled()
    gc.disable()
    try:
        for _, rel in _git_ls_files_entries():
            if not rel.endswith(".py"):
                continue
            source = texts.get(rel)
            if source is None:
                path = REPO_ROOT / rel
                if not path.is_file():
                    continue
                source = path.read_text(encoding="utf-8")
            py_count += 1
            src_layer, src_fam = (
                _classify_src_module(rel) if rel.startswith("src/invariant_kernel/") else (None, None)
            )
            needs_cross_check = (
                src_layer is not None
                and src_fam is not None
                and ("invariant_kernel" in source or "from ." in source)
            )
            if rel in _ALREADY_PARSED_PY_OK and not needs_cross_check:
                continue
            try:
                tree = ast.parse(source, filename=rel)
            except SyntaxError as exc:
                syntax_errors.append(f"{rel}: Python syntax error: {exc}")
                continue
            _ALREADY_PARSED_PY_OK.add(rel)
            if needs_cross_check:
                assert src_layer is not None and src_fam is not None
                cross_model.extend(_check_tree_cross_model_imports(rel, src_layer, src_fam, tree))
    finally:
        if was_gc_enabled:
            gc.enable()

    return _RepoPyAstSummary(
        py_file_count=py_count,
        syntax_errors=tuple(syntax_errors),
        cross_model_violations=tuple(sorted(set(cross_model))),
    )


# ---------------------------------------------------------------------------
# Pillar 1 helpers: packaging, imports, uv.lock, shell scripts
# ---------------------------------------------------------------------------

_PEP508_NAME_RE = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)")

_DIST_TO_IMPORT_NAMES: dict[str, tuple[str, ...]] = {
    "pyyaml": ("yaml",),
    "pytest_xdist": ("xdist",),
    "pillow": ("PIL",),
    "scikit_learn": ("sklearn",),
    "typing_extensions": ("typing_extensions",),
    "pytorch_triton": ("triton",),
}

_UV_LOCK_ALLOWED_REGISTRY_HOSTS: frozenset[str] = frozenset(
    {"pypi.org", "files.pythonhosted.org", "download.pytorch.org"}
)
_UV_LOCK_ALLOWED_GIT_HOSTS: frozenset[str] = frozenset({"github.com"})
_UV_LOCK_ALLOWED_ARTIFACT_HOSTS: frozenset[str] = frozenset(
    {
        "files.pythonhosted.org",
        "pypi.org",
        "github.com",
        "objects.githubusercontent.com",
        "download.pytorch.org",
    }
)


def _normalize_dist_name(spec: str) -> str:
    match = _PEP508_NAME_RE.match(spec)
    assert match is not None, f"Could not parse PEP 508 distribution name from {spec!r}"
    return re.sub(r"[-_.]+", "_", match.group(1)).lower()


def _dist_import_aliases(dist_norm: str) -> set[str]:
    aliases = {dist_norm}
    if dist_norm in _DIST_TO_IMPORT_NAMES:
        aliases.update(_DIST_TO_IMPORT_NAMES[dist_norm])
    return aliases


def _pytest_direct_lock_deps(lock_data: Mapping[str, Any]) -> set[str]:
    """Return normalized unconditional non-Windows direct dependencies of ``pytest`` in ``uv.lock``."""
    deps: set[str] = set()
    for pkg in lock_data.get("package", ()):
        if pkg.get("name") != "pytest":
            continue
        for dep in pkg.get("dependencies", ()):
            marker = str(dep.get("marker", ""))
            if "win32" in marker:
                continue
            name = dep.get("name")
            if isinstance(name, str) and name:
                deps.add(_normalize_dist_name(name))
    return deps


def _file_adds_tools_to_sys_path(source: str) -> bool:
    return (
        'REPO_ROOT / "tools"' in source
        or "REPO_ROOT / 'tools'" in source
        or 'ROOT / "tools"' in source
    )


def _match_package_data_pattern(
    rel_posix: str,
    pkg_data: Mapping[str, Sequence[str]],
) -> list[tuple[str, str]]:
    """Return matching ``(pkg_key, glob)`` entries from ``[tool.setuptools.package-data]``."""
    matches: list[tuple[str, str]] = []
    file_name = PurePosixPath(rel_posix).name
    for pkg_key, patterns in pkg_data.items():
        if pkg_key == "*":
            for pat in patterns:
                if fnmatch.fnmatchcase(file_name, pat):
                    matches.append((pkg_key, pat))
            continue
        pkg_prefix = "src/" + pkg_key.replace(".", "/") + "/"
        if not rel_posix.startswith(pkg_prefix):
            continue
        tail = rel_posix[len(pkg_prefix) :]
        for pat in patterns:
            if "/" in pat:
                if PurePosixPath(tail).match(pat) or fnmatch.fnmatchcase(tail, pat):
                    matches.append((pkg_key, pat))
            elif "/" not in tail and fnmatch.fnmatchcase(tail, pat):
                matches.append((pkg_key, pat))
    return matches


# ---------------------------------------------------------------------------
# Pillar 2 helpers: public URL allowlist, cluster IP & secret scanners
# ---------------------------------------------------------------------------

_URL_RE = re.compile(r"https?://[^\s<>\"'`)\]},;]+")

_ALLOWED_PUBLIC_URL_HOSTS: frozenset[str] = frozenset(
    {
        "arxiv.org",
        "astral.sh",
        "developer.nvidia.com",
        "docs.nvidia.com",
        "docs.pytest.org",
        "docs.vllm.ai",
        "download.pytorch.org",
        "example.com",
        "example.invalid",
        "example.org",
        "files.pythonhosted.org",
        "ghcr.io",
        "gist.github.com",
        "github.com",
        "huggingface.co",
        "json-schema.org",
        "localhost",
        "127.0.0.1",
        "nvidia.com",
        "www.nvidia.com",
        "objects.githubusercontent.com",
        "pypi.org",
        "pytorch.org",
        "raw.githubusercontent.com",
        "security.bytedance.com",
        "spdx.org",
        "sustcsonglin.github.io",
        "thinkingmachines.ai",
        "vllm.ai",
        "yichuan-w.github.io",
    }
)

_ALLOWED_PUBLIC_URL_SUFFIXES: tuple[str, ...] = (
    "apache.org",
    "example.com",
    "example.invalid",
    "example.org",
    "python.org",
    "readthedocs.io",
)

# Files that intentionally construct synthetic forbidden-URL literals in negative-control tests.
_URL_SELF_LITERAL_FILES: frozenset[str] = frozenset(
    {
        _THIS_TEST_REL,
    }
)


def _is_allowed_public_host(host: str) -> bool:
    if host in _ALLOWED_PUBLIC_URL_HOSTS:
        return True
    return any(
        host == suffix or host.endswith("." + suffix) for suffix in _ALLOWED_PUBLIC_URL_SUFFIXES
    )


def _find_non_public_urls(file_texts: Mapping[str, str]) -> list[str]:
    violations: list[str] = []
    for rel, text in sorted(file_texts.items()):
        if "://" not in text:
            continue
        for match in _URL_RE.finditer(text):
            raw = match.group(0).rstrip(".,:!?*")
            if raw.startswith(("https://...", "http://...")):
                continue
            parsed = urlparse(raw)
            host = (parsed.hostname or "").lower()
            lineno = text.count("\n", 0, match.start()) + 1
            if not host:
                violations.append(f"{rel}:{lineno}: malformed URL {raw!r} (empty host)")
                continue
            if parsed.username or parsed.password:
                violations.append(f"{rel}:{lineno}: embedded credentials in URL {raw!r}")
                continue
            if not _is_allowed_public_host(host):
                violations.append(f"{rel}:{lineno}: non-public/unknown URL host {host!r} ({raw})")
    return violations


# Literal-prefixed IPv4 regexes allow C Boyer-Moore skipping across megabytes of source text.
_IPV4_PREFIX_REGEXES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("10.", re.compile(r"10\.\d{1,3}\.\d{1,3}\.\d{1,3}(?:/\d{1,2})?")),
    ("172.", re.compile(r"172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}(?:/\d{1,2})?")),
    ("192.168.", re.compile(r"192\.168\.\d{1,3}\.\d{1,3}(?:/\d{1,2})?")),
    ("100.", re.compile(r"100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}(?:/\d{1,2})?")),
)
_IPV6_ULA_REGEXES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("fc", re.compile(r"fc[0-9a-f]{2}:[0-9a-f:]*:[0-9a-f:]*(?:/\d{1,3})?")),
    ("fd", re.compile(r"fd[0-9a-f]{2}:[0-9a-f:]*:[0-9a-f:]*(?:/\d{1,3})?")),
)

_ALLOWED_SYNTHETIC_IPV4_NETWORKS: tuple[ipaddress.IPv4Network, ...] = (
    ipaddress.ip_network("10.0.0.0/24"),
    ipaddress.ip_network("192.168.0.0/24"),
    ipaddress.ip_network("127.0.0.0/24"),
)
_IPV6_ULA_NET = ipaddress.ip_network("fc00::/7")

# Secret regexes + literal fast-prefilter tokens (split so this file never triggers itself).
_SECRET_PATTERNS: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    ("github_classic_token", "ghp" + "_", re.compile(r"\b" + "ghp" + r"_[A-Za-z0-9]{20,}\b")),
    (
        "github_fine_grained_pat",
        "github_pat" + "_",
        re.compile(r"\b" + "github_pat" + r"_[A-Za-z0-9_]{20,}\b"),
    ),
    ("huggingface_token", "hf" + "_", re.compile(r"\b" + "hf" + r"_[A-Za-z0-9]{20,}\b")),
    ("api_sk_token", "sk" + "-", re.compile(r"\b" + "sk" + r"-[A-Za-z0-9]{20,}\b")),
    ("aws_access_key_id", "AKIA", re.compile(r"\b" + "AKIA" + r"[0-9A-Z]{16}\b")),
    ("private_key_block", "PRIVATE" + " KEY", re.compile("BEGIN " + r"[A-Z0-9 ]*" + "PRIVATE KEY")),
    ("wandb_v1_token", "wandb_v1" + "_", re.compile(r"\b" + "wandb_v1" + r"_[A-Za-z0-9_]{10,}\b")),
)


def _is_ip_boundary_char(ch: str) -> bool:
    return ch.isdigit() or ch == "."


def _is_hex_colon_char(ch: str) -> bool:
    return ch in "0123456789abcdefABCDEF:"


def _find_cluster_ips_or_secrets(file_texts: Mapping[str, str]) -> list[str]:
    violations: list[str] = []
    for rel, text in sorted(file_texts.items()):
        text_len = len(text)
        for prefix, pattern in _IPV4_PREFIX_REGEXES:
            if prefix not in text:
                continue
            for match in pattern.finditer(text):
                start, end = match.start(), match.end()
                if start > 0 and _is_ip_boundary_char(text[start - 1]):
                    continue
                if end < text_len and _is_ip_boundary_char(text[end]):
                    continue
                raw = match.group(0)
                ip_str, _, cidr = raw.partition("/")
                try:
                    addr = ipaddress.IPv4Address(ip_str)
                except ipaddress.AddressValueError:
                    continue
                if any(addr in allowed for allowed in _ALLOWED_SYNTHETIC_IPV4_NETWORKS):
                    continue
                if cidr:
                    try:
                        ipaddress.ip_network(raw, strict=True)
                        continue
                    except ValueError:
                        pass
                lineno = text.count("\n", 0, start) + 1
                violations.append(f"{rel}:{lineno}: non-synthetic RFC1918/CGNAT IP {raw!r}")

        if ":" in text:
            low = text.lower()
            for prefix, pattern in _IPV6_ULA_REGEXES:
                if prefix not in low:
                    continue
                for match in pattern.finditer(low):
                    start, end = match.start(), match.end()
                    if start > 0 and _is_hex_colon_char(low[start - 1]):
                        continue
                    if end < text_len and _is_hex_colon_char(low[end]):
                        continue
                    raw = match.group(0)
                    addr_str, _, cidr = raw.partition("/")
                    if cidr:
                        try:
                            ipaddress.ip_network(raw, strict=True)
                            continue
                        except ValueError:
                            pass
                    try:
                        v6 = ipaddress.IPv6Address(addr_str)
                    except ipaddress.AddressValueError:
                        continue
                    if v6 in _IPV6_ULA_NET:
                        lineno = text.count("\n", 0, start) + 1
                        violations.append(f"{rel}:{lineno}: IPv6 ULA cluster address {raw!r}")

        for label, needle, pattern in _SECRET_PATTERNS:
            if needle not in text:
                continue
            for match in pattern.finditer(text):
                lineno = text.count("\n", 0, match.start()) + 1
                violations.append(f"{rel}:{lineno}: secret/token pattern `{label}` detected")
    return violations


# ---------------------------------------------------------------------------
# Pillar 3 helpers: strict YAML duplicate-key loader, patch manifest, workflows
# ---------------------------------------------------------------------------

_YAML_BASE_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)


class _UniqueKeySafeLoader(_YAML_BASE_LOADER):
    """YAML SafeLoader that fails closed on duplicate mapping keys."""


def _construct_unique_mapping(
    loader: _UniqueKeySafeLoader,
    node: yaml.MappingNode,
    deep: bool = False,
) -> dict[Any, Any]:
    mapping: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in mapping:
            raise ValueError(
                f"duplicate YAML key {key!r} at line {key_node.start_mark.line + 1}"
            )
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


_UniqueKeySafeLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_unique_mapping,
)


def _load_yaml_unique_keys(text: str) -> list[Any]:
    return list(yaml.load_all(text, Loader=_UniqueKeySafeLoader))


def _collect_provenance_json_missing_paths(prov_path: Path, data: Any) -> list[str]:
    """Verify every repo-relative or local relative file path recorded in ``provenance.json`` exists and matches its SHA-256 digest."""
    missing: list[str] = []
    rel_prov = prov_path.relative_to(REPO_ROOT).as_posix()

    def _check_digest(label: str, target: Path, raw_sha: Any) -> None:
        if isinstance(raw_sha, str) and len(raw_sha) == 64 and all(c in "0123456789abcdef" for c in raw_sha):
            actual = hashlib.sha256(target.read_bytes()).hexdigest()
            if actual != raw_sha:
                missing.append(f"{rel_prov}: SHA-256 mismatch for {label}: recorded={raw_sha} disk={actual}")

    def _walk(obj: Any) -> None:
        if isinstance(obj, dict):
            for key, value in obj.items():
                if isinstance(key, str) and key.startswith("src/"):
                    target = REPO_ROOT / key
                    if not target.is_file():
                        missing.append(f"{rel_prov}: missing repo path {key!r}")
                    else:
                        _check_digest(repr(key), target, value)
                _walk(value)
        elif isinstance(obj, list):
            for item in obj:
                _walk(item)

    _walk(data)

    if isinstance(data, dict) and isinstance(data.get("files"), dict):
        for fname, meta in data["files"].items():
            if not isinstance(fname, str):
                continue
            target = (REPO_ROOT / fname) if fname.startswith("src/") else (prov_path.parent / fname)
            if not target.is_file():
                missing.append(f"{rel_prov}: missing local provenance file {fname!r}")
            else:
                expected = meta.get("sha256") if isinstance(meta, dict) else meta
                _check_digest(f"local provenance file {fname!r}", target, expected)

    return missing


_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_PATCH_ORDER_PREFIX_RE = re.compile(r"^(\d{4})-.*\.patch$")


def _validate_patch_manifest_data(
    manifest_data: Mapping[str, Any],
    patches_root: Path,
    sources_data: Mapping[str, Any] | None = None,
) -> list[str]:
    """Validate ``patches/manifest.toml`` schema, patch files on disk, and optional SHA-256 digests."""
    errors: list[str] = []
    if manifest_data.get("schema_version") != 1:
        errors.append(f"Expected schema_version=1, got {manifest_data.get('schema_version')!r}")

    series_list = manifest_data.get("series")
    if not isinstance(series_list, list) or not series_list:
        return [*errors, "patches/manifest.toml must declare a non-empty [[series]] list"]

    upstream_sources = (sources_data or {}).get("upstream", {})
    seen_names: set[str] = set()
    for idx, entry in enumerate(series_list):
        if not isinstance(entry, dict):
            errors.append(f"series[{idx}] is not a TOML table")
            continue
        for req_key in ("name", "upstream", "revision", "directory", "reason", "delete_when"):
            val = entry.get(req_key)
            if not isinstance(val, str) or not val.strip():
                errors.append(f"series[{idx}] missing non-empty string field {req_key!r}")
        name = str(entry.get("name", f"series[{idx}]"))
        if name in seen_names:
            errors.append(f"duplicate series name {name!r}")
        seen_names.add(name)

        rev = str(entry.get("revision", ""))
        if not _HEX40_RE.match(rev):
            errors.append(f"{name}: revision must be 40-char lowercase hex SHA-1, got {rev!r}")
        upstream = str(entry.get("upstream", ""))
        if not upstream.startswith("https://github.com/"):
            errors.append(f"{name}: upstream must be a public https://github.com/ URL, got {upstream!r}")

        if isinstance(upstream_sources, Mapping) and name in upstream_sources:
            src_rev = upstream_sources[name].get("revision")
            if src_rev != rev:
                errors.append(
                    f"{name}: manifest revision {rev!r} disagrees with provenance/sources.toml {src_rev!r}"
                )

        dir_rel = str(entry.get("directory", ""))
        series_dir = (patches_root / dir_rel).resolve()
        try:
            series_dir.relative_to(patches_root.resolve())
        except ValueError:
            errors.append(f"{name}: directory {dir_rel!r} escapes patches/")
            continue
        if not series_dir.is_dir():
            errors.append(f"{name}: missing patch directory patches/{dir_rel}")
            continue

        disk_patches = sorted(series_dir.glob("*.patch"))
        if not disk_patches:
            errors.append(f"{name}: no *.patch files found under patches/{dir_rel}")
            continue

        order_nums: list[int] = []
        for patch_path in disk_patches:
            m = _PATCH_ORDER_PREFIX_RE.match(patch_path.name)
            if not m:
                errors.append(f"{name}: patch filename lacks NNNN- prefix: {patch_path.name}")
            else:
                order_nums.append(int(m.group(1)))
            patch_text = patch_path.read_text(encoding="utf-8")
            if "diff --git " not in patch_text or "--- " not in patch_text or "+++ " not in patch_text:
                errors.append(f"{name}: malformed unified diff in {patch_path.name}")

        if order_nums and order_nums != sorted(set(order_nums)):
            errors.append(f"{name}: patch numeric prefixes are not strictly increasing: {order_nums}")

        # Verify explicit patch list and/or SHA-256 digests whenever recorded in manifest.toml.
        recorded_hashes: dict[str, str] = {}
        raw_sha_map = entry.get("patch_sha256") or entry.get("sha256")
        if isinstance(raw_sha_map, dict):
            for k, v in raw_sha_map.items():
                recorded_hashes[str(k)] = str(v)
        raw_patches = entry.get("patches")
        if isinstance(raw_patches, list):
            for pitem in raw_patches:
                if isinstance(pitem, str):
                    if not (series_dir / pitem).is_file():
                        errors.append(f"{name}: listed patch does not exist: patches/{dir_rel}/{pitem}")
                elif isinstance(pitem, dict):
                    pname = str(pitem.get("file") or pitem.get("path") or pitem.get("name") or "")
                    if not pname:
                        errors.append(f"{name}: patch entry missing file/path key: {pitem!r}")
                        continue
                    if not (series_dir / pname).is_file():
                        errors.append(f"{name}: listed patch does not exist: patches/{dir_rel}/{pname}")
                        continue
                    if "sha256" in pitem:
                        recorded_hashes[pname] = str(pitem["sha256"])

        for pname, expected_hex in sorted(recorded_hashes.items()):
            target = series_dir / pname
            if not target.is_file():
                errors.append(f"{name}: SHA-256 entry references missing patch patches/{dir_rel}/{pname}")
                continue
            if not _HEX64_RE.match(expected_hex):
                errors.append(f"{name}: invalid SHA-256 format for {pname}: {expected_hex!r}")
                continue
            actual_hex = hashlib.sha256(target.read_bytes()).hexdigest()
            if actual_hex != expected_hex:
                errors.append(
                    f"{name}: SHA-256 mismatch for patches/{dir_rel}/{pname}: "
                    f"manifest={expected_hex} disk={actual_hex}"
                )

    return errors


_WORKFLOW_REPO_DIR_PREFIXES: tuple[str, ...] = (
    "tools/",
    "entry/",
    "configs/",
    "tests/",
    "src/",
    "patches/",
    "provenance/",
    "docs/",
    "experiments/",
    ".github/",
)
_WORKFLOW_ROOT_FILES: frozenset[str] = frozenset(
    {"pyproject.toml", "uv.lock", "README.md", "ARCHITECTURE.md", "LICENSE.md"}
)


def _find_workflow_missing_paths(
    workflow_rel: str,
    workflow_doc: Mapping[str, Any],
    repo_root: Path,
) -> list[str]:
    """Validate local paths, local actions, and first-party ``-m`` modules referenced by a GitHub workflow."""
    errors: list[str] = []
    jobs = workflow_doc.get("jobs")
    if not isinstance(jobs, dict) or not jobs:
        return [f"{workflow_rel}: missing non-empty top-level 'jobs' mapping"]

    for job_name, job_cfg in jobs.items():
        if not isinstance(job_cfg, dict):
            continue
        steps = job_cfg.get("steps") or ()
        if not isinstance(steps, list):
            continue
        for step_idx, step in enumerate(steps):
            if not isinstance(step, dict):
                continue
            uses = step.get("uses")
            if isinstance(uses, str) and uses.startswith("./"):
                if not (repo_root / uses[2:]).exists():
                    errors.append(
                        f"{workflow_rel}: job `{job_name}` step[{step_idx}] "
                        f"local action {uses!r} does not exist"
                    )
            run_cmd = step.get("run")
            if not isinstance(run_cmd, str):
                continue
            for line in run_cmd.splitlines():
                stripped = line.strip()
                if not stripped or stripped.startswith("#"):
                    continue
                try:
                    tokens = shlex.split(stripped, comments=True)
                except ValueError:
                    tokens = stripped.split()
                for tok_idx, raw_tok in enumerate(tokens):
                    tok = raw_tok.strip("\"'").rstrip(";|&,)")
                    # Verify first-party `python -m <module>` targets before skipping flags.
                    if tok == "-m" and tok_idx + 1 < len(tokens):
                        mod = tokens[tok_idx + 1].strip("\"'")
                        if mod.startswith(("invariant_kernel.", "entry.", "tools.")):
                            mod_rel = mod.replace(".", "/")
                            base = (
                                (repo_root / "src")
                                if mod.startswith("invariant_kernel.")
                                else repo_root
                            )
                            if not (base / f"{mod_rel}.py").is_file() and not (
                                base / mod_rel / "__init__.py"
                            ).is_file():
                                errors.append(
                                    f"{workflow_rel}: job `{job_name}` step[{step_idx}] "
                                    f"`-m {mod}` does not resolve to a repo module"
                                )
                        continue
                    if not tok or tok.startswith("-") or "://" in tok or "$" in tok:
                        continue
                    if any(ch in tok for ch in ("*", "?", "[")):
                        continue
                    candidates = [tok]
                    if "=" in tok:
                        _, rhs = tok.split("=", 1)
                        if rhs:
                            candidates.append(rhs.strip("\"'"))
                    for cand in candidates:
                        norm = cand[2:] if cand.startswith("./") else cand
                        if norm in _WORKFLOW_ROOT_FILES or norm.startswith(_WORKFLOW_REPO_DIR_PREFIXES):
                            if not (repo_root / norm).exists():
                                errors.append(
                                    f"{workflow_rel}: job `{job_name}` step[{step_idx}] "
                                    f"references missing path {norm!r}"
                                )
    return errors


# ---------------------------------------------------------------------------
# Pillar 4 helpers: cross-model DAG, stale branches, Markdown links
# ---------------------------------------------------------------------------

_ISOLATED_FAMILIES: dict[str, str] = {
    "deepseek_v41": "deepseek_v41",
    "gemma4": "gemma4",
    "glm5": "glm5",
    "inkling2": "inkling2",
    "qwen35": "qwen35",
    "qwen3_5": "qwen35",
    "qwen38": "qwen38",
    "qwen3_8": "qwen38",
}

_ISOLATION_INTEGRATION_STACKS: frozenset[str] = frozenset(
    {"transformers", "vllm", "verl", "veomni"}
)


def _match_isolated_family(token: str) -> str | None:
    """Map a package/module segment to one of the 6 isolated model families, or None."""
    if token in _ISOLATED_FAMILIES:
        return _ISOLATED_FAMILIES[token]
    if token.startswith("verl_"):
        rest = token[len("verl_") :]
        if rest.endswith("_fp8"):
            rest = rest[: -len("_fp8")]
        return _ISOLATED_FAMILIES.get(rest)
    return None


def _classify_src_module(rel_posix: str) -> tuple[str | None, str | None]:
    """Return ``(layer_key, model_family)`` for a path under ``src/invariant_kernel/``."""
    parts = PurePosixPath(rel_posix).parts
    if len(parts) < 4 or parts[:2] != ("src", "invariant_kernel"):
        return None, None
    top = parts[2]
    if top == "kernels":
        fam = _match_isolated_family(PurePosixPath(parts[3]).stem)
        return ("kernels", fam) if fam else (None, None)
    if top == "integrations" and len(parts) >= 5 and parts[3] in _ISOLATION_INTEGRATION_STACKS:
        stack = parts[3]
        fam = _match_isolated_family(PurePosixPath(parts[4]).stem)
        return (f"integrations.{stack}", fam) if fam else (None, None)
    return None, None


def _classify_import_target(dotted: str) -> tuple[str | None, str | None, bool]:
    """Return ``(layer_key, model_family, touches_private_segment)`` for a dotted import target."""
    if not dotted.startswith("invariant_kernel."):
        return None, None, False
    parts = dotted.split(".")
    if len(parts) >= 3 and parts[1] == "kernels":
        fam = _match_isolated_family(parts[2])
        if fam is None:
            return None, None, False
        is_priv = any(seg.startswith("_") for seg in parts[3:])
        return "kernels", fam, is_priv
    if len(parts) >= 4 and parts[1] == "integrations" and parts[2] in _ISOLATION_INTEGRATION_STACKS:
        fam = _match_isolated_family(parts[3])
        if fam is None:
            return None, None, False
        is_priv = any(seg.startswith("_") for seg in parts[4:])
        return f"integrations.{parts[2]}", fam, is_priv
    return None, None, False


def _resolve_relative_import(rel_posix: str, node: ast.ImportFrom) -> str:
    if node.level == 0:
        return node.module or ""
    rel_src = PurePosixPath(rel_posix).relative_to("src")
    pkg_parts = list(rel_src.parent.parts)
    ascend = node.level - 1
    if ascend > len(pkg_parts):
        return node.module or ""
    base = pkg_parts[: len(pkg_parts) - ascend]
    if node.module:
        base.extend(node.module.split("."))
    return ".".join(base)


def _check_tree_cross_model_imports(
    rel: str,
    src_layer: str,
    src_fam: str,
    tree: ast.Module,
) -> list[str]:
    violations: list[str] = []

    def _record_if_forbidden(lineno: int, target: str, priv_symbol: bool) -> bool:
        tgt_layer, tgt_fam, priv_seg = _classify_import_target(target)
        if tgt_fam is None:
            return False
        if tgt_fam == src_fam:
            return True
        allowed_exception = (
            src_layer in {"integrations.transformers", "integrations.vllm"}
            and tgt_layer == src_layer
            and src_fam == "qwen38"
            and tgt_fam == "qwen35"
            and not priv_seg
            and not priv_symbol
        )
        if not allowed_exception:
            violations.append(
                f"{rel}:{lineno}: forbidden cross-model import "
                f"({src_layer}:{src_fam} -> {tgt_layer}:{tgt_fam} via `{target}`)"
            )
        return True

    for node in _iter_import_nodes(tree.body):
        if isinstance(node, ast.Import):
            for alias in node.names:
                _record_if_forbidden(node.lineno, alias.name, False)
        else:
            resolved = _resolve_relative_import(rel, node)
            priv_symbol = any(a.name.startswith("_") for a in node.names)
            if resolved and _record_if_forbidden(node.lineno, resolved, priv_symbol):
                continue
            for alias in node.names:
                if alias.name == "*":
                    continue
                sub_target = f"{resolved}.{alias.name}" if resolved else alias.name
                _record_if_forbidden(node.lineno, sub_target, alias.name.startswith("_"))
    return violations


def _find_cross_model_import_violations(module_sources: Mapping[str, str]) -> list[str]:
    """Check cross-model import isolation across ``kernels/`` and ``integrations/{transformers,vllm,verl,veomni}/``."""
    violations: list[str] = []
    for rel, source in sorted(module_sources.items()):
        src_layer, src_fam = _classify_src_module(rel)
        if src_layer is None or src_fam is None:
            continue
        tree = ast.parse(source, filename=rel)
        violations.extend(_check_tree_cross_model_imports(rel, src_layer, src_fam, tree))
    return sorted(set(violations))


_EXPECTED_SEVEN_MODELS: frozenset[str] = frozenset(
    {"gemma4", "qwen35", "qwen38", "qwen4_35b", "glm5", "inkling2", "deepseek_v41"}
)
_EXPECTED_BENCHMARK_DOCS: frozenset[str] = frozenset(
    {"kernel.md", "inference.md", "sft.md", "rl.md"}
)

_INLINE_CODE_RE = re.compile(r"`[^`]*`")
_MD_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
_LINE_FRAG_RE = re.compile(r"^L(\d+)(?:-L?(\d+))?$")
_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+(.*)$")


@functools.lru_cache(maxsize=None)
def _gfm_heading_slugs(path: Path) -> frozenset[str]:
    """Compute GitHub-flavored Markdown heading anchor slugs for ``path``."""
    counts: dict[str, int] = {}
    slugs: set[str] = set()
    in_fence = False
    for line in read_lines_cached(path):
        stripped = line.strip()
        if stripped.startswith(("```", "~~~")):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        match = _HEADING_RE.match(line)
        if not match:
            continue
        raw = match.group(1).strip().rstrip("#").strip().lower()
        raw = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", raw)
        raw = re.sub(r"[`*_~]", "", raw)
        raw = re.sub(r"[^\w\s-]", "", raw)
        base = raw.replace(" ", "-")
        seen = counts.get(base, 0)
        slugs.add(base if seen == 0 else f"{base}-{seen}")
        counts[base] = seen + 1
    return frozenset(slugs)


# ===========================================================================
# Pillar 1: Packaging, Entry-Points & uv.lock Public Purity
# ===========================================================================


def test_pyproject_entry_points_resolve_in_ast() -> None:
    """Every [project.entry-points] target in pyproject.toml resolves in AST to a tracked function."""
    pyproject = _load_pyproject()
    tracked = _tracked_rel_set()
    entry_points = pyproject.get("project", {}).get("entry-points", {})
    assert isinstance(entry_points, dict) and entry_points, (
        "pyproject.toml must declare non-empty [project.entry-points]"
    )

    errors: list[str] = []
    checked = 0
    for group, mapping in sorted(entry_points.items()):
        assert isinstance(mapping, dict) and mapping, f"Empty entry-point group {group!r}"
        for ep_name, target in sorted(mapping.items()):
            checked += 1
            if not isinstance(target, str) or ":" not in target:
                errors.append(f"{group}.{ep_name}: invalid target {target!r} (expected 'module:func')")
                continue
            mod_name, attr_name = target.split(":", 1)
            if not mod_name.startswith("invariant_kernel."):
                errors.append(
                    f"{group}.{ep_name}: target module {mod_name!r} must live under invariant_kernel"
                )
                continue
            mod_rel_base = "src/" + mod_name.replace(".", "/")
            candidates = (f"{mod_rel_base}.py", f"{mod_rel_base}/__init__.py")
            matched_rel = next(
                (c for c in candidates if c in tracked and (REPO_ROOT / c).is_file()), None
            )
            if matched_rel is None:
                errors.append(
                    f"{group}.{ep_name}: target {target!r} does not resolve to a tracked module "
                    f"(checked {candidates})"
                )
                continue
            tree = ast.parse((REPO_ROOT / matched_rel).read_text(encoding="utf-8"), filename=matched_rel)
            _ALREADY_PARSED_PY_OK.add(matched_rel)
            top_funcs = {
                node.name
                for node in tree.body
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            }
            if attr_name not in top_funcs:
                errors.append(
                    f"{group}.{ep_name}: top-level function {attr_name!r} not defined in {matched_rel}"
                )

    assert checked > 0, "Expected at least one configured entry point"
    assert not errors, "Broken pyproject.toml entry-point(s):\n" + "\n".join(
        f"  - {e}" for e in errors
    )


def test_pyproject_package_data_covers_all_src_non_py_files() -> None:
    """Every tracked non-.py file under src/invariant_kernel/ is covered by [tool.setuptools.package-data]."""
    pyproject = _load_pyproject()
    pkg_data = pyproject.get("tool", {}).get("setuptools", {}).get("package-data", {})
    assert isinstance(pkg_data, dict) and pkg_data, (
        "pyproject.toml must declare [tool.setuptools.package-data]"
    )

    non_py_files = [
        rel
        for _, rel in _git_ls_files_entries()
        if rel.startswith("src/invariant_kernel/") and not rel.endswith(".py")
    ]
    assert non_py_files, "Expected tracked non-.py package-data files under src/invariant_kernel/"

    uncovered: list[str] = []
    used_globs: set[tuple[str, str]] = set()
    for rel in non_py_files:
        matched = _match_package_data_pattern(rel, pkg_data)
        if not matched:
            uncovered.append(rel)
        else:
            used_globs.update(matched)

    stale_globs = [
        f"{pkg}: {pat!r}"
        for pkg, patterns in sorted(pkg_data.items())
        for pat in patterns
        if (pkg, pat) not in used_globs
    ]

    assert not uncovered, (
        "Tracked non-.py file(s) under src/invariant_kernel/ omitted from [tool.setuptools.package-data]:\n"
        + "\n".join(f"  - {p}" for p in uncovered)
    )
    assert not stale_globs, (
        "Stale [tool.setuptools.package-data] glob(s) matching zero tracked files:\n"
        + "\n".join(f"  - {g}" for g in stale_globs)
    )


def test_pyproject_test_extra_covers_contract_third_party_imports() -> None:
    """Every unconditional top-level 3p import in tests/contracts/*.py is covered by [project.dependencies] + [test]."""
    pyproject = _load_pyproject()
    project = pyproject.get("project", {})
    direct_specs: list[str] = [
        *project.get("dependencies", ()),
        *project.get("optional-dependencies", {}).get("test", ()),
    ]
    assert direct_specs, "Expected [project.dependencies] and [project.optional-dependencies].test"

    allowed_third_party: set[str] = set()
    for spec in direct_specs:
        allowed_third_party.update(_dist_import_aliases(_normalize_dist_name(spec)))
    # pytest's own direct unconditional dependencies (e.g. pluggy) are guaranteed present with pytest.
    for dep_norm in _pytest_direct_lock_deps(_load_uv_lock()):
        allowed_third_party.update(_dist_import_aliases(dep_norm))

    test_top_modules = {
        p.stem if p.is_file() else p.name
        for p in (REPO_ROOT / "tests").iterdir()
        if not p.name.startswith(".") and p.name != "__pycache__"
    }
    tools_top_modules = {
        p.stem if p.is_file() else p.name
        for p in (REPO_ROOT / "tools").iterdir()
        if not p.name.startswith(".") and p.name != "__pycache__"
    }
    first_party = {"invariant_kernel", "entry", "tools", "tests"} | test_top_modules
    stdlib = sys.stdlib_module_names

    contract_files = sorted((REPO_ROOT / "tests" / "contracts").glob("*.py"))
    assert contract_files, "Expected contract test files under tests/contracts/"

    missing: list[str] = []
    for py_path in contract_files:
        rel = py_path.relative_to(REPO_ROOT).as_posix()
        source = py_path.read_text(encoding="utf-8")
        imports = _extract_unconditional_top_level_imports(ast.parse(source, filename=rel))
        _ALREADY_PARSED_PY_OK.add(rel)
        local_allowed = first_party | (
            tools_top_modules if _file_adds_tools_to_sys_path(source) else set()
        )
        for lineno, mod in imports:
            if mod in stdlib or mod in local_allowed or mod in allowed_third_party:
                continue
            missing.append(
                f"{rel}:{lineno}: unconditional import `{mod}` is not in "
                "pyproject.toml [project.dependencies] or [project.optional-dependencies].test"
            )

    assert not missing, (
        "Contract test(s) unconditionally import undeclared third-party package(s):\n"
        + "\n".join(f"  - {m}" for m in missing)
    )


def test_uv_lock_uses_only_public_registries_and_repos() -> None:
    """uv.lock must contain only public PyPI/GitHub sources with zero private URLs, credentials, or local paths."""
    raw_text = read_text_cached(UV_LOCK_PATH)
    lock_data = _load_uv_lock()
    packages = lock_data.get("package", ())
    assert isinstance(packages, list) and packages, "uv.lock must contain [[package]] entries"

    violations: list[str] = []
    if "file://" in raw_text:
        violations.append("uv.lock contains a forbidden 'file://' URL")
    if re.search(r"https?://[^/\s@\"']+:[^/\s@\"']+@", raw_text):
        violations.append("uv.lock contains embedded URL credentials")

    def _check_url(pkg_name: str, field: str, url_str: str, allowed_hosts: frozenset[str]) -> None:
        parsed = urlparse(url_str)
        host = (parsed.hostname or "").lower()
        if parsed.scheme != "https":
            violations.append(f"{pkg_name}.{field}: non-HTTPS URL {url_str!r}")
        if parsed.username or parsed.password or "@" in (parsed.netloc or ""):
            violations.append(f"{pkg_name}.{field}: credentials in URL {url_str!r}")
        if host not in allowed_hosts:
            violations.append(f"{pkg_name}.{field}: non-public host {host!r} ({url_str!r})")

    for pkg in packages:
        pkg_name = str(pkg.get("name", "<unknown>"))
        source = pkg.get("source")
        if not isinstance(source, dict) or not source:
            violations.append(f"{pkg_name}: missing source table")
            continue

        for local_key in ("path", "directory", "editable", "virtual"):
            if local_key in source:
                if not (pkg_name == "invariant-kernel" and source == {"editable": "."}):
                    violations.append(f"{pkg_name}: forbidden local source {source!r}")

        if "registry" in source:
            _check_url(
                pkg_name,
                "source.registry",
                str(source["registry"]),
                _UV_LOCK_ALLOWED_REGISTRY_HOSTS,
            )
        if "git" in source:
            _check_url(pkg_name, "source.git", str(source["git"]), _UV_LOCK_ALLOWED_GIT_HOSTS)
        if "url" in source:
            _check_url(pkg_name, "source.url", str(source["url"]), _UV_LOCK_ALLOWED_ARTIFACT_HOSTS)

        sdist = pkg.get("sdist")
        if isinstance(sdist, dict) and "url" in sdist:
            _check_url(pkg_name, "sdist.url", str(sdist["url"]), _UV_LOCK_ALLOWED_ARTIFACT_HOSTS)
        for wheel in pkg.get("wheels", ()):
            if isinstance(wheel, dict) and "url" in wheel:
                _check_url(
                    pkg_name, "wheels.url", str(wheel["url"]), _UV_LOCK_ALLOWED_ARTIFACT_HOSTS
                )

    assert not violations, (
        "Non-public or impure uv.lock source(s) detected:\n"
        + "\n".join(f"  - {v}" for v in violations)
    )


def test_shell_scripts_executable_and_valid_bash_syntax() -> None:
    """Every tracked *.sh file must have git mode 100755, executable bit, and pass `bash -n`."""
    sh_entries = [(mode, rel) for mode, rel in _git_ls_files_entries() if rel.endswith(".sh")]
    assert sh_entries, "Expected at least one tracked *.sh script"

    errors: list[str] = []
    for mode, rel in sh_entries:
        path = REPO_ROOT / rel
        if mode != "100755":
            errors.append(f"{rel}: expected git executable mode 100755, got {mode}")
        if not path.is_file():
            errors.append(f"{rel}: missing on disk")
            continue
        if not os.access(path, os.X_OK):
            errors.append(f"{rel}: missing filesystem executable (+x) bit")
        proc = subprocess.run(
            ["bash", "-n", str(path)],
            check=False,
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout).strip()
            errors.append(f"{rel}: `bash -n` failed (rc={proc.returncode}): {detail}")

    assert not errors, "Shell script hygiene failure(s):\n" + "\n".join(f"  - {e}" for e in errors)


# ===========================================================================
# Pillar 2: Security, URLs, Cluster IPs, Secrets & Repo Binary/Tree Hygiene
# ===========================================================================


def test_no_non_public_urls_in_tracked_files() -> None:
    """Every http(s) URL in tracked files (excl. uv.lock) must use an allowlisted public host."""
    syn_bad = _find_non_public_urls(
        {
            "docs/bad.md": (
                "https://internal-registry.corp.private/simple\n"
                "https://user:pass@github.com/org/repo\n"
            ),
            "docs/ok.md": (
                "https://github.com/bytedance/Invariant-kernel\n"
                "https://github.com/vllm-project/vllm\n"
                "https://www.nvidia.com/\n"
                "https://docs.python.org/3/\n"
                "https://wandb.example.invalid/run/1\n"
            ),
        }
    )
    assert len(syn_bad) == 2 and all(v.startswith("docs/bad.md:") for v in syn_bad), syn_bad

    file_texts = {
        rel: text
        for rel, text in _tracked_text_files_no_lock().items()
        if rel not in _URL_SELF_LITERAL_FILES
    }
    violations = _find_non_public_urls(file_texts)
    assert not violations, (
        "Non-public or unknown URL host(s) found in tracked files:\n"
        + "\n".join(f"  - {v}" for v in violations)
    )


def test_no_real_cluster_ips_or_secrets_in_tracked_files() -> None:
    """Tracked files (excl. uv.lock) must not contain real RFC1918/CGNAT/ULA cluster IPs or secrets."""
    syn_bad_text = "\n".join(
        [
            "cluster_node=" + ".".join(("10", "24", "118", "42")),
            "mesh_node=" + ".".join(("172", "18", "5", "9")),
            "lan_node=" + ".".join(("192", "168", "42", "7")),
            "cgnat_node=" + ".".join(("100", "64", "12", "34")),
            "ula_node=" + ":".join(("fd12", "3456", "789a", "", "1")),
            "tok1=" + "ghp" + "_" + "a" * 36,
            "tok2=" + "github_pat" + "_" + "b" * 24,
            "tok3=" + "hf" + "_" + "c" * 24,
            "tok4=" + "sk" + "-" + "d" * 24,
            "tok5=" + "AKIA" + "0123456789ABCDEF",
            "-----" + "BEGIN RSA " + "PRIVATE KEY-----",
            "tok7=" + "wandb_v1" + "_" + "e" * 20,
        ]
    )
    syn_ok_text = "\n".join(
        [
            "ray_address=10.0.0.10:36379",
            "local_dev=192.168.0.1",
            "loopback=127.0.0.1",
            "no_proxy=10.0.0.0/8,172.16.0.0/12,192.168.0.0/16",
            "version=10.24.118.999",
        ]
    )
    syn_hits = _find_cluster_ips_or_secrets({"bad.txt": syn_bad_text, "ok.txt": syn_ok_text})
    assert len(syn_hits) == 12 and all(h.startswith("bad.txt:") for h in syn_hits), syn_hits

    violations = _find_cluster_ips_or_secrets(_tracked_text_files_no_lock())
    assert not violations, (
        "Real cluster IP(s) or secret/token pattern(s) found in tracked files:\n"
        + "\n".join(f"  - {v}" for v in violations)
    )


def test_repo_tree_hygiene_no_binaries_huge_files_symlinks_or_conflict_markers() -> None:
    """Zero symlinks/submodules, zero files > 2 MiB, zero stray 0-byte files, zero conflict markers, zero binary artifacts."""
    max_bytes = 2 * 1024 * 1024
    forbidden_suffixes = frozenset(
        {
            ".pyc",
            ".pyo",
            ".cubin",
            ".pt",
            ".pth",
            ".safetensors",
            ".log",
            ".so",
            ".o",
            ".a",
            ".whl",
            ".tar",
            ".gz",
            ".zip",
            ".ckpt",
        }
    )
    conflict_a = "<" * 7 + " "
    conflict_b = ">" * 7 + " "
    texts = _tracked_text_files_no_lock()

    violations: list[str] = []
    for mode, rel in _git_ls_files_entries():
        if mode == "120000":
            violations.append(f"{rel}: tracked symlink (mode 120000) is forbidden")
            continue
        if mode == "160000":
            violations.append(f"{rel}: tracked git submodule (mode 160000) is forbidden")
            continue
        path = REPO_ROOT / rel
        if not path.is_file():
            violations.append(f"{rel}: tracked file missing on disk")
            continue

        size = path.stat().st_size
        if size > max_bytes:
            violations.append(f"{rel}: file size {size:,} bytes exceeds 2 MiB limit ({max_bytes:,})")
        if size == 0 and path.name not in {"__init__.py", ".gitkeep"}:
            violations.append(f"{rel}: empty 0-byte tracked file")
        if path.suffix.lower() in forbidden_suffixes:
            violations.append(f"{rel}: forbidden binary/artifact extension {path.suffix!r}")

        text = texts.get(rel)
        if text is not None and (conflict_a in text or conflict_b in text):
            for lineno, line in enumerate(text.splitlines(), 1):
                if line.startswith((conflict_a, conflict_b)):
                    violations.append(f"{rel}:{lineno}: git merge-conflict marker detected")

    assert not violations, (
        "Repository tree hygiene violation(s):\n" + "\n".join(f"  - {v}" for v in violations)
    )


# ===========================================================================
# Pillar 3: Config, JSON, TOML, Patch SHA-256, Workflows & Python Integrity
# ===========================================================================


def test_all_tracked_yaml_json_toml_and_py_files_parse_cleanly() -> None:
    """Every tracked YAML (no duplicate keys), JSON (+ provenance.json paths), TOML, and Python file parses cleanly."""
    try:
        _load_yaml_unique_keys("a: 1\na: 2\n")
    except ValueError as exc:
        assert "duplicate YAML key" in str(exc)
    else:
        raise AssertionError("_load_yaml_unique_keys failed to reject duplicate YAML keys")

    py_summary = _scan_all_tracked_py_once()
    errors: list[str] = list(py_summary.syntax_errors)
    counts = {
        "yaml": 0,
        "json": 0,
        "toml": 0,
        "py": py_summary.py_file_count,
        "provenance_json": 0,
    }
    texts = _tracked_text_files_no_lock()

    for _, rel in _git_ls_files_entries():
        path = REPO_ROOT / rel
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        if suffix in {".yaml", ".yml"}:
            counts["yaml"] += 1
            try:
                _load_yaml_unique_keys(texts.get(rel) or read_text_cached(path))
            except Exception as exc:
                errors.append(f"{rel}: YAML parse error: {exc}")
        elif suffix == ".json":
            counts["json"] += 1
            try:
                data = json.loads(texts.get(rel) or read_text_cached(path))
            except Exception as exc:
                errors.append(f"{rel}: JSON parse error: {exc}")
                continue
            if rel.startswith("src/") and path.name == "provenance.json":
                counts["provenance_json"] += 1
                errors.extend(_collect_provenance_json_missing_paths(path, data))
        elif suffix == ".toml":
            counts["toml"] += 1
            try:
                tomllib.loads(texts.get(rel) or read_text_cached(path))
            except Exception as exc:
                errors.append(f"{rel}: TOML parse error: {exc}")

    assert all(count > 0 for count in counts.values()), (
        f"Expected all file categories > 0, got {counts}"
    )
    assert not errors, "Tracked file syntax/schema error(s):\n" + "\n".join(
        f"  - {e}" for e in errors
    )


def test_patches_manifest_sha256_matches_disk(tmp_path: Path) -> None:
    """Every series in patches/manifest.toml exists on disk, aligns with sources.toml, and matches any recorded SHA-256."""
    syn_dir = tmp_path / "demo"
    syn_dir.mkdir()
    syn_patch = syn_dir / "0001-demo.patch"
    syn_patch.write_text(
        "diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -1 +1 @@\n-a\n+b\n",
        encoding="utf-8",
    )
    syn_manifest = {
        "schema_version": 1,
        "series": [
            {
                "name": "demo",
                "upstream": "https://github.com/example/demo.git",
                "revision": "a" * 40,
                "directory": "demo",
                "reason": "test",
                "delete_when": "upstream merges",
                "patch_sha256": {"0001-demo.patch": "0" * 64},
            }
        ],
    }
    syn_errors = _validate_patch_manifest_data(syn_manifest, tmp_path)
    assert any("SHA-256 mismatch" in err for err in syn_errors), syn_errors

    manifest_data = tomllib.loads(read_text_cached(PATCHES_ROOT / "manifest.toml"))
    errors = _validate_patch_manifest_data(manifest_data, PATCHES_ROOT, _load_sources_toml())
    assert not errors, "patches/manifest.toml integrity error(s):\n" + "\n".join(
        f"  - {e}" for e in errors
    )


def test_github_workflows_reference_existing_repo_paths(tmp_path: Path) -> None:
    """Every .github/workflows/*.yml parses cleanly and all referenced local repo paths/modules exist."""
    syn_wf = {
        "name": "BadCI",
        "jobs": {
            "check": {
                "steps": [
                    {"uses": "./.github/actions/missing-action"},
                    {"run": "python3 tools/does_not_exist_12345.py --check"},
                    {"run": "python3 -m entry.rl.nonexistent_module"},
                ]
            }
        },
    }
    syn_errors = _find_workflow_missing_paths(".github/workflows/bad.yml", syn_wf, tmp_path)
    assert len(syn_errors) == 3, syn_errors

    workflow_files = [
        rel
        for _, rel in _git_ls_files_entries()
        if rel.startswith(".github/workflows/") and rel.endswith((".yml", ".yaml"))
    ]
    assert workflow_files, "Expected at least one GitHub Actions workflow under .github/workflows/"

    errors: list[str] = []
    for rel in workflow_files:
        docs = _load_yaml_unique_keys(read_text_cached(REPO_ROOT / rel))
        if len(docs) != 1 or not isinstance(docs[0], dict):
            errors.append(f"{rel}: expected single YAML mapping document")
            continue
        errors.extend(_find_workflow_missing_paths(rel, docs[0], REPO_ROOT))

    assert not errors, "GitHub workflow path/syntax error(s):\n" + "\n".join(
        f"  - {e}" for e in errors
    )


def test_all_rl_recipes_validate_on_cpu() -> None:
    """Every recipe in configs/rl/recipes/*.yaml (and every arm overlay) composes and validates cleanly on CPU."""
    recipe_paths = sorted((CONFIGS_RL_ROOT / "recipes").glob("*.yaml"))
    assert recipe_paths, "Expected RL recipe YAML files under configs/rl/recipes/"

    errors: list[str] = []
    covered_arms: set[str] = set()
    first_non_gemma_recipe: Path | None = None
    first_hf_capable_recipe: Path | None = None

    for recipe_path in recipe_paths:
        rel = recipe_path.relative_to(REPO_ROOT).as_posix()
        stem = recipe_path.stem
        if first_non_gemma_recipe is None and not stem.startswith("gemma4"):
            first_non_gemma_recipe = recipe_path
        if first_hf_capable_recipe is None and not stem.startswith(
            ("glm5", "qwen4_35b", "inkling2", "deepseek_v41")
        ):
            first_hf_capable_recipe = recipe_path

        try:
            composed = compose_recipe(recipe_path)
        except Exception as exc:
            errors.append(f"{rel}: compose_recipe() failed: {exc}")
            continue

        covered_arms.add(composed.arm)
        report = validate_rl_config(
            composed.config,
            arm=composed.arm,
            check_paths=False,
            check_reward_exists=True,
            check_verl_schema=False,
        )
        if not report["ok"]:
            errors.append(f"{rel} (default arm={composed.arm}): {report['errors']}")

    for arm in KNOWN_ARMS:
        if arm in covered_arms:
            continue
        target_recipe = (
            first_hf_capable_recipe
            if arm == "invariant_hf"
            else (first_non_gemma_recipe if arm == "invariant_veomni_fp8" else recipe_paths[0])
        )
        assert target_recipe is not None
        try:
            composed = compose_recipe(target_recipe, arm=arm)
            report = validate_rl_config(
                composed.config,
                arm=arm,
                check_paths=False,
                check_reward_exists=True,
                check_verl_schema=False,
            )
            if not report["ok"]:
                errors.append(f"{target_recipe.name} (arm={arm}): {report['errors']}")
        except Exception as exc:
            errors.append(f"{target_recipe.name} (arm={arm}): {exc}")

    assert not errors, "RL recipe CPU validation failure(s):\n" + "\n".join(
        f"  - {e}" for e in errors
    )


# ===========================================================================
# Pillar 4: Cross-Model Isolation DAG & Stale Branch / Matrix / Link Currency
# ===========================================================================


def test_model_subpackage_isolation_dag() -> None:
    """No cross-model imports across {deepseek_v41, gemma4, glm5, inkling2, qwen35/qwen3_5, qwen38/qwen3_8} except qwen3_8->qwen3_5 public reuse in transformers/vllm."""
    syn_violations = _find_cross_model_import_violations(
        {
            "src/invariant_kernel/kernels/glm5/bad.py": (
                "from invariant_kernel.kernels.gemma4 import linear\n"
            ),
            "src/invariant_kernel/integrations/verl/gemma4/bad.py": (
                "from invariant_kernel.integrations.verl.qwen3_5 import policy\n"
            ),
            "src/invariant_kernel/integrations/vllm/qwen3_8/bad_kernel.py": (
                "from invariant_kernel.kernels.qwen35 import fa4\n"
            ),
            "src/invariant_kernel/integrations/vllm/qwen3_8/bad_priv.py": (
                "from invariant_kernel.integrations.vllm.qwen3_5 import _private_helper\n"
            ),
            "src/invariant_kernel/integrations/vllm/qwen3_8/ok_public.py": (
                "from invariant_kernel.integrations.vllm.qwen3_5.gdn_runtime import Helper\n"
            ),
            "src/invariant_kernel/integrations/transformers/qwen3_8/ok_public.py": (
                "from invariant_kernel.integrations.transformers.qwen3_5 import native_backward\n"
            ),
        }
    )
    assert len(syn_violations) == 4 and all("ok_public.py" not in v for v in syn_violations), (
        syn_violations
    )

    violations = _scan_all_tracked_py_once().cross_model_violations
    assert not violations, (
        "Cross-model isolation DAG violation(s):\n" + "\n".join(f"  - {v}" for v in violations)
    )


def test_seven_model_matrix_parity_across_repo() -> None:
    """Exact 7-model parity across configs/rl/models/, campaigns/, and docs/benchmarks/<model>/{kernel,inference,sft,rl}.md."""
    tracked = _tracked_rel_set()

    rl_models = {
        PurePosixPath(rel).stem
        for rel in tracked
        if rel.startswith("configs/rl/models/") and rel.endswith(".yaml") and rel.count("/") == 3
    }
    campaign_models = {
        PurePosixPath(rel).stem
        for rel in tracked
        if rel.startswith("tools/kernel_benchmark/campaigns/")
        and rel.endswith(".toml")
        and rel.count("/") == 3
    }
    benchmark_dirs = {
        rel.split("/", 3)[2]
        for rel in tracked
        if rel.startswith("docs/benchmarks/") and rel.count("/") >= 3 and rel.endswith(".md")
    }
    history_models = {
        PurePosixPath(rel).stem
        for rel in tracked
        if rel.startswith("docs/benchmarks/history/")
        and rel.endswith(".jsonl")
        and rel.count("/") == 3
    }

    assert rl_models == _EXPECTED_SEVEN_MODELS, (
        f"configs/rl/models/*.yaml mismatch: got {sorted(rl_models)}, expected {sorted(_EXPECTED_SEVEN_MODELS)}"
    )
    assert campaign_models == _EXPECTED_SEVEN_MODELS, (
        f"tools/kernel_benchmark/campaigns/*.toml mismatch: "
        f"got {sorted(campaign_models)}, expected {sorted(_EXPECTED_SEVEN_MODELS)}"
    )
    assert benchmark_dirs == _EXPECTED_SEVEN_MODELS, (
        f"docs/benchmarks/<model>/ mismatch: got {sorted(benchmark_dirs)}, expected {sorted(_EXPECTED_SEVEN_MODELS)}"
    )
    assert history_models == _EXPECTED_SEVEN_MODELS, (
        f"docs/benchmarks/history/*.jsonl mismatch: got {sorted(history_models)}, expected {sorted(_EXPECTED_SEVEN_MODELS)}"
    )

    doc_errors: list[str] = []
    for model in sorted(_EXPECTED_SEVEN_MODELS):
        prefix = f"docs/benchmarks/{model}/"
        found_docs = {
            PurePosixPath(rel).name
            for rel in tracked
            if rel.startswith(prefix) and rel.endswith(".md") and rel.count("/") == 3
        }
        if found_docs != _EXPECTED_BENCHMARK_DOCS:
            doc_errors.append(
                f"{prefix}: got {sorted(found_docs)}, expected {sorted(_EXPECTED_BENCHMARK_DOCS)}"
            )
        for doc_name in sorted(found_docs & _EXPECTED_BENCHMARK_DOCS):
            doc_path = REPO_ROOT / prefix / doc_name
            if not read_text_cached(doc_path).strip():
                doc_errors.append(f"{prefix}{doc_name}: benchmark doc is empty")

    assert not doc_errors, "Seven-model benchmark doc parity failure(s):\n" + "\n".join(
        f"  - {e}" for e in doc_errors
    )


def test_experiments_and_agents_markdown_relative_links_resolve() -> None:
    """Every relative Markdown link and anchor/line-range in experiments/**/*.md must resolve."""
    md_rels = [
        rel
        for _, rel in _git_ls_files_entries()
        if rel.startswith("experiments/")
        and rel.endswith(".md")
        and (REPO_ROOT / rel).is_file()
    ]
    assert md_rels, "Expected tracked Markdown files under experiments/"

    errors: list[str] = []
    for rel in md_rels:
        doc_path = REPO_ROOT / rel
        in_fence = False
        for lineno, line in enumerate(read_lines_cached(doc_path), 1):
            if line.strip().startswith(("```", "~~~")):
                in_fence = not in_fence
                continue
            if in_fence:
                continue
            clean_line = _INLINE_CODE_RE.sub("", line)
            for match in _MD_LINK_RE.finditer(clean_line):
                raw_target = match.group(1).strip().split()[0].strip("<>")
                if not raw_target or raw_target.startswith(("http://", "https://", "mailto:")):
                    continue
                path_part, _, fragment = raw_target.partition("#")
                if not path_part:
                    target = doc_path
                else:
                    target = Path(os.path.normpath(str(doc_path.parent / path_part)))
                if not target.exists():
                    shown = (
                        target.relative_to(REPO_ROOT).as_posix()
                        if target.is_relative_to(REPO_ROOT)
                        else str(target)
                    )
                    errors.append(
                        f"{rel}:{lineno}: broken relative link ({raw_target}) -> missing {shown}"
                    )
                    continue
                if not target.resolve().is_relative_to(REPO_ROOT.resolve()):
                    errors.append(f"{rel}:{lineno}: relative link escapes repo root ({raw_target})")
                    continue
                if not fragment:
                    continue
                line_match = _LINE_FRAG_RE.match(fragment)
                if line_match:
                    if not target.is_file():
                        errors.append(
                            f"{rel}:{lineno}: line range #{fragment} on non-file target {raw_target}"
                        )
                        continue
                    start_line = int(line_match.group(1))
                    end_line = int(line_match.group(2)) if line_match.group(2) else start_line
                    nlines = len(read_lines_cached(target))
                    if start_line < 1 or end_line < start_line or end_line > nlines:
                        errors.append(
                            f"{rel}:{lineno}: out-of-bounds line range ({raw_target}); "
                            f"requested L{start_line}-L{end_line}, target has {nlines} lines"
                        )
                elif target.is_file() and target.suffix == ".md":
                    if fragment not in _gfm_heading_slugs(target):
                        errors.append(
                            f"{rel}:{lineno}: missing heading anchor #{fragment} in {raw_target}"
                        )

    assert not errors, (
        "Broken relative Markdown link(s) under experiments/:\n"
        + "\n".join(f"  - {e}" for e in errors)
    )


def test_expected_skips_strict_hygiene() -> None:
    """tests/expected_skips.txt must be strictly sorted, deduplicated, tab-formatted, and reference existing tracked tests."""
    assert EXPECTED_SKIPS_PATH.is_file(), "Missing tests/expected_skips.txt"
    raw = read_text_cached(EXPECTED_SKIPS_PATH)
    assert raw.endswith("\n"), "tests/expected_skips.txt must end with a trailing newline"

    tracked = _tracked_rel_set()
    errors: list[str] = []
    body_lines: list[str] = []

    for lineno, line in enumerate(raw.splitlines(), 1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if line != stripped:
            errors.append(f"line {lineno}: leading/trailing whitespace: {line!r}")
        if line.count("\t") != 1:
            errors.append(
                f"line {lineno}: expected exact `<path>\\t<reason>` (1 tab), got {line!r}"
            )
            continue
        test_path, reason = line.split("\t")
        if not test_path or test_path != test_path.strip():
            errors.append(f"line {lineno}: malformed test path field {test_path!r}")
        elif not test_path.startswith("tests/") or not test_path.endswith(".py"):
            errors.append(f"line {lineno}: test path must be under tests/*.py, got {test_path!r}")
        elif not (REPO_ROOT / test_path).is_file() or test_path not in tracked:
            errors.append(
                f"line {lineno}: test path does not exist as a tracked file: {test_path!r}"
            )
        if not reason or reason != reason.strip():
            errors.append(f"line {lineno}: malformed skip reason field {reason!r}")
        body_lines.append(line)

    seen: set[str] = set()
    duplicates = sorted({line for line in body_lines if line in seen or seen.add(line)})
    if duplicates:
        errors.append(f"duplicate line(s) in tests/expected_skips.txt: {duplicates}")

    sorted_body = sorted(body_lines)
    if body_lines != sorted_body:
        for idx, (actual, expected) in enumerate(zip(body_lines, sorted_body)):
            if actual != expected:
                errors.append(
                    f"tests/expected_skips.txt is not strictly sorted at body entry {idx}: "
                    f"got {actual!r}, expected {expected!r}"
                )
                break

    assert not errors, "tests/expected_skips.txt hygiene violation(s):\n" + "\n".join(
        f"  - {e}" for e in errors
    )
