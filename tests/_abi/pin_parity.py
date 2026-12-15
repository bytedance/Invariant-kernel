# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Single-source-of-truth pin parity verifier across pyproject/uv.lock/sources/venv."""

from __future__ import annotations

import json
import re
import tomllib
from dataclasses import dataclass
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from packaging.requirements import Requirement


@dataclass(frozen=True)
class PinSpec:
    """A single exact version or VCS commit pin parsed from pyproject.toml."""

    name: str
    group: str
    exact_version: str | None = None
    git_url: str | None = None
    git_rev: str | None = None


def _norm_pkg_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _parse_exact_pin(req_str: str, group: str) -> PinSpec | None:
    req = Requirement(req_str)
    name = _norm_pkg_name(req.name)
    if req.url and req.url.startswith("git+"):
        # Format: git+https://...git@<rev>
        url_body = req.url[len("git+") :]
        if "@" in url_body:
            repo_url, rev = url_body.rsplit("@", 1)
            return PinSpec(name=name, group=group, git_url=repo_url, git_rev=rev)
        return PinSpec(name=name, group=group, git_url=url_body)

    exact_versions = [spec.version for spec in req.specifier if spec.operator == "=="]
    if len(exact_versions) == 1:
        return PinSpec(name=name, group=group, exact_version=exact_versions[0])
    return None


def collect_pyproject_pins(pyproject_path: Path) -> list[PinSpec]:
    """Parse exact ``==`` and ``@ git+...@<rev>`` pins from ``pyproject.toml``."""
    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    pins: dict[str, PinSpec] = {}

    opt_deps = data.get("project", {}).get("optional-dependencies", {})
    for group, deps in opt_deps.items():
        for raw_dep in deps:
            spec = _parse_exact_pin(raw_dep, f"optional.{group}")
            if spec is not None:
                pins.setdefault(spec.name, spec)

    overrides = data.get("tool", {}).get("uv", {}).get("override-dependencies", [])
    for raw_dep in overrides:
        spec = _parse_exact_pin(raw_dep, "tool.uv.override-dependencies")
        if spec is not None:
            pins[spec.name] = spec

    return list(pins.values())


def _extract_uv_git_rev(source: Any) -> str | None:
    if not isinstance(source, dict):
        return None
    git_str = source.get("git")
    if not isinstance(git_str, str):
        return None
    if "#" in git_str:
        return git_str.split("#", 1)[1]
    parsed = urlparse(git_str)
    if "rev=" in parsed.query:
        for part in parsed.query.split("&"):
            if part.startswith("rev="):
                return part.split("=", 1)[1]
    return None


def _normalize_sources_toml_versions(
    sources_data: dict[str, Any],
) -> tuple[dict[str, str], dict[str, str]]:
    """Extract normalized ``pkg -> version`` and ``pkg -> revision`` maps from sources.toml."""
    versions: dict[str, str] = {}
    revisions: dict[str, str] = {}

    # Alias map only for short section/key names used in sources.toml [environment]/[upstream.*]
    # Derived structurally by suffix/substring matching against pyproject pin names later, plus
    # well-known short forms (cutlass_dsl -> nvidia-cutlass-dsl, flashinfer -> flashinfer-python).
    def _record(raw_key: str, ver: str | None, rev: str | None) -> None:
        norm = _norm_pkg_name(raw_key)
        if ver:
            versions[norm] = str(ver)
        if rev:
            revisions[norm] = str(rev)

    for key, val in sources_data.get("upstream", {}).items():
        if isinstance(val, dict):
            _record(key, val.get("version"), val.get("revision"))

    for key, val in sources_data.get("environment", {}).items():
        if not isinstance(val, str):
            continue
        if key.endswith("_revision"):
            base = key[: -len("_revision")]
            _record(base, None, val)
        elif key != "python":
            _record(key, val, None)

    return versions, revisions


def _match_source_key(pkg_name: str, mapping: dict[str, str]) -> str | None:
    if pkg_name in mapping:
        return mapping[pkg_name]
    # Handle suffix/prefix shorthand in sources.toml (e.g. cutlass-dsl in nvidia-cutlass-dsl,
    # flashinfer in flashinfer-python) without hardcoding specific version numbers.
    pkg_tokens = set(pkg_name.split("-"))
    for key, val in mapping.items():
        key_tokens = set(key.split("-"))
        if key_tokens and key_tokens.issubset(pkg_tokens) and len(key) >= 6:
            return val
        if pkg_tokens and pkg_tokens.issubset(key_tokens) and len(pkg_name) >= 6:
            return val
    return None


def verify_pin_parity(
    repo_root: Path,
    *,
    check_installed_venv: bool = True,
) -> list[str]:
    """Verify 4-way consistency across pyproject.toml, uv.lock, provenance/sources.toml, and venv.

    Returns a list of human-readable violation strings (empty means 100% consistent).
    """
    violations: list[str] = []
    pyproject_path = repo_root / "pyproject.toml"
    uv_lock_path = repo_root / "uv.lock"
    sources_path = repo_root / "provenance" / "sources.toml"
    manifest_path = repo_root / "patches" / "manifest.toml"

    pins = collect_pyproject_pins(pyproject_path)
    if not pins:
        violations.append("No exact package pins discovered in pyproject.toml")
        return violations

    uv_data = tomllib.loads(uv_lock_path.read_text(encoding="utf-8"))
    uv_packages: dict[str, dict[str, Any]] = {
        _norm_pkg_name(pkg["name"]): pkg
        for pkg in uv_data.get("package", [])
        if isinstance(pkg, dict) and "name" in pkg
    }

    sources_data = tomllib.loads(sources_path.read_text(encoding="utf-8"))
    src_versions, src_revisions = _normalize_sources_toml_versions(sources_data)

    for pin in pins:
        uv_pkg = uv_packages.get(pin.name)
        if uv_pkg is None:
            violations.append(
                f"{pin.name} ({pin.group}) pinned in pyproject.toml is missing from uv.lock"
            )
            continue

        uv_ver = str(uv_pkg.get("version", ""))
        uv_rev = _extract_uv_git_rev(uv_pkg.get("source"))

        # 1. pyproject.toml <-> uv.lock
        if pin.exact_version is not None and uv_ver != pin.exact_version:
            violations.append(
                f"{pin.name}: pyproject.toml pins =={pin.exact_version} but uv.lock has {uv_ver}"
            )
        if pin.git_rev is not None and uv_rev != pin.git_rev:
            violations.append(
                f"{pin.name}: pyproject.toml pins git@{pin.git_rev} but uv.lock has {uv_rev}"
            )

        # 2. pyproject.toml / uv.lock <-> provenance/sources.toml
        src_ver = _match_source_key(pin.name, src_versions)
        if src_ver is not None:
            expected_ver = pin.exact_version or uv_ver
            if src_ver != expected_ver:
                violations.append(
                    f"{pin.name}: provenance/sources.toml records {src_ver!r} "
                    f"but pyproject/uv.lock has {expected_ver!r}"
                )
        src_rev = _match_source_key(pin.name, src_revisions)
        if src_rev is not None and pin.git_rev is not None and src_rev != pin.git_rev:
            violations.append(
                f"{pin.name}: provenance/sources.toml records revision {src_rev} "
                f"but pyproject.toml pins {pin.git_rev}"
            )

        # 3. pyproject.toml / uv.lock <-> active venv importlib.metadata
        if not check_installed_venv:
            continue
        try:
            dist = importlib_metadata.distribution(pin.name)
        except importlib_metadata.PackageNotFoundError:
            # Optional extra not installed in minimal container; skip dist check for this pkg.
            continue

        installed_base = dist.version.split("+", 1)[0]
        expected_base = (pin.exact_version or uv_ver).split("+", 1)[0]
        if installed_base != expected_base:
            violations.append(
                f"{pin.name}: installed dist version {dist.version!r} (base {installed_base!r}) "
                f"!= expected {expected_base!r}"
            )

        if pin.git_rev is not None:
            raw_direct = dist.read_text("direct_url.json")
            if raw_direct:
                direct = json.loads(raw_direct)
                url = str(direct.get("url", ""))
                vcs_info = direct.get("vcs_info")
                # Skip VCS commit match when built as local source wheel (file://)
                if isinstance(vcs_info, dict) and not url.startswith("file://"):
                    commit_id = vcs_info.get("commit_id")
                    if commit_id and commit_id != pin.git_rev:
                        violations.append(
                            f"{pin.name}: installed VCS commit {commit_id} != pinned {pin.git_rev}"
                        )

    # 4. Patch manifest consistency check
    if manifest_path.is_file():
        manifest = tomllib.loads(manifest_path.read_text(encoding="utf-8"))
        for series in manifest.get("series", []):
            name = series.get("name", "<unknown>")
            rev = series.get("revision")
            directory = series.get("directory")
            if directory and not (repo_root / "patches" / directory).is_dir():
                violations.append(
                    f"patches/manifest.toml series {name!r} references missing directory patches/{directory}"
                )
            src_rev = _match_source_key(_norm_pkg_name(name), src_revisions)
            if rev and src_rev and rev != src_rev:
                violations.append(
                    f"patches/manifest.toml series {name!r} revision {rev} "
                    f"!= provenance/sources.toml {src_rev}"
                )

    return violations
